"""Orchestrator Agent coordinating Inventory, Quoting, and Sales agents."""

from datetime import datetime
import re
from typing import Any, Dict, List, Optional

from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.agents.inventory import _resolve_effective_deadline
from sales_team.agents.sales import (
    FORBIDDEN_CUSTOMER_TERMS,
    UnresolvedSaleError,
    build_receipt_from_context,
)
from sales_team.catalog import (
    extract_deadline_date,
    extract_request_date,
    normalize_date_str,
    resolve_catalog_item,
)
from sales_team.schemas import (
    FulfillmentReceipt,
    InventoryAssessment,
    OrderContext,
    PaperCompanyBackend,
    QuoteProposal,
    RequestedOrderLine,
)

# Extra internal/error/secret markers that must never appear in customer responses.
EXTRA_FORBIDDEN_ORCHESTRATOR_TOKENS = (
    "modelretry",
    "unexpectedmodelbehavior",
    "unresolvedsaleerror",
    "modelhttperror",
    "voc-",
    "sk-",
)

DEFINITIVE_CONFIRM_PHRASES = (
    "order is confirmed",
    "order has been finalized",
    "has been charged",
    "payment was processed",
    "we charged you",
    "confirmed!",
    "fulfilled!",
)

DEFINITIVE_REJECT_PHRASES = (
    "no charge was made",
    "order has been rejected",
)

_DOLLAR_AMOUNT_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)")

ORCHESTRATOR_SYSTEM_PROMPT = """
You are the Orchestrator Agent (customer coordinator) for Beaver's Choice Paper Company
(Munder Difflin). You coordinate three specialist agents using your delegation tools:
1. `delegate_inventory_check` (Inventory Agent)
2. `delegate_quote_generation` (Quoting Agent)
3. `delegate_sales_fulfillment` (Sales / Fulfillment Agent)

Follow this exact workflow for every customer inquiry:
1. Parse EVERY line item the customer requested into `requested_lines`. Preserve exact
   packaging units verbatim in `requested_text` (e.g., "500 reams of printer paper",
   "50 packets of 100% recycled kraft paper envelopes", "300 poster boards (24\" x 36\")",
   "a box of A4 paper"). Include exact positive quantities.
   Call `delegate_inventory_check(requested_lines=..., deadline_date=...)` FIRST,
   passing the customer's requested delivery deadline as `YYYY-MM-DD` (if specified).
2. Inspect the returned `InventoryAssessment` and `approved_quote_quantities`:
   - If `approved_quote_quantities` is EMPTY (nothing is fulfillable), skip quoting and
     sales and write a brief, polite customer-safe closing message explaining that we
     could not fulfill the request.
   - If `approved_quote_quantities` is NON-EMPTY, call
     `delegate_quote_generation(customer_context=...)` next.
3. After `delegate_quote_generation` returns a `QuoteProposal`, call
   `delegate_sales_fulfillment()` to verify operational health and finalize the approved
   lines.
4. Provide a brief, polite, customer-safe summary strictly faithful to tool outputs:
   - Do NOT invent or alter any amounts, dates, or order statuses; factual order details
     are derived deterministically from verified tool state.
   - If `pending_verification` is True: state that verification is pending and do NOT
     mention any dollar charges or definitive confirmation/rejection.
   - If `service_error` is True with zero committed sales: explain there was a temporary
     service interruption and do NOT claim the customer order was rejected.
5. Strictly protect internal information: NEVER disclose cash balance, inventory value,
   total assets, profit margins, supplier costs, database details, agent/tool internals,
   API keys, or raw error messages. Do not echo unnecessary PII.
""".strip()


def _format_date_variants(iso_date: str) -> List[str]:
    """Return acceptable customer-facing representations of a ``YYYY-MM-DD`` date."""
    variants = [iso_date]
    try:
        dt = datetime.strptime(iso_date, "%Y-%m-%d")
        day = str(dt.day)
        variants.extend(
            [
                dt.strftime(f"%B {day}, %Y"),
                dt.strftime(f"%b {day}, %Y"),
                dt.strftime(f"%B {day}"),
                dt.strftime(f"%b {day}"),
            ]
        )
    except ValueError:
        pass
    return variants


def _allowed_customer_amounts(ctx: OrderContext) -> set[float]:
    """Return dollar figures legitimately visible to the customer for this request."""
    allowed: set[float] = set()
    if ctx.quote_proposal is not None:
        q = ctx.quote_proposal
        for v in (q.subtotal, q.discount_amount, q.final_total):
            allowed.add(round(float(v), 2))
        for item in q.items:
            allowed.add(round(float(item.line_subtotal), 2))
            allowed.add(round(float(item.discounted_line_total), 2))
            allowed.add(round(float(item.unit_price), 2))
    if ctx.fulfillment_receipt is not None:
        r = ctx.fulfillment_receipt
        allowed.add(round(float(r.total_charged), 2))
        for line in r.lines:
            allowed.add(round(float(line.total_price), 2))
    return allowed


def _find_unsafe_token(text: str, ctx: OrderContext) -> Optional[str]:
    """Return the first forbidden term or leaked internal dollar figure, if any."""
    lower = text.lower()
    for term in FORBIDDEN_CUSTOMER_TERMS + EXTRA_FORBIDDEN_ORCHESTRATOR_TOKENS:
        if term in lower:
            return term

    snap = ctx.financial_health_snapshot
    if snap:
        allowed_amounts = _allowed_customer_amounts(ctx)
        for key in ("cash_balance", "full_inventory_value", "full_total_assets"):
            val = snap.get(key)
            if val is None:
                continue
            val_r = round(float(val), 2)
            if val_r <= 0 or val_r in allowed_amounts:
                continue
            for token in (f"{val_r:,.2f}", f"{val_r:.2f}"):
                if token in text:
                    return "internal financial figure"
    return None


def _is_text_customer_safe(text: str, ctx: OrderContext) -> bool:
    """Return True if ``text`` contains no internal terms, raw errors, or balances."""
    return _find_unsafe_token(text, ctx) is None


def _check_orchestrator_privacy(ctx: RunContext[OrderContext], output: str) -> None:
    """Reject internal financial terms, raw error tokens, secrets, or balances."""
    found = _find_unsafe_token(output, ctx.deps)
    if found is not None:
        raise ModelRetry(
            f"Customer-facing response must not contain '{found}'. "
            "Rewrite politely using only customer-safe order details."
        )


def _safe_inventory_decline_reason(status: str, canonical_item_name: Optional[str]) -> str:
    """Return a deterministic, customer-safe reason for an inventory-stage blocker."""
    if status == "ambiguous_unit":
        return "Packaging unit requires clarification before this item can be quoted or ordered."
    if status == "deadline_missed":
        return "Cannot be supplied by the requested delivery deadline."
    if canonical_item_name is None:
        return "Not carried in our catalog."
    return "Currently unavailable to fulfill in the requested quantity by the deadline."


def validate_orchestrator_output(
    ctx: RunContext[OrderContext], output: str
) -> str:
    """Verify required delegations ran, claims match validated state, and text is safe."""
    text = (output or "").strip()
    if not text:
        raise ModelRetry("Customer-facing response must not be empty.")

    if ctx.deps.inventory_assessment is None:
        raise ModelRetry(
            "You must call delegate_inventory_check before responding to the customer."
        )

    approved_quotes = ctx.deps.approved_quote_quantities or {}
    if approved_quotes and not ctx.deps.service_error:
        if ctx.deps.quote_proposal is None:
            raise ModelRetry(
                "Fulfillable items exist; call delegate_quote_generation before responding."
            )
        if ctx.deps.fulfillment_receipt is None and not ctx.deps.pending_verification:
            raise ModelRetry(
                "A quote was generated; call delegate_sales_fulfillment before responding."
            )

    lower = text.lower()
    if ctx.deps.pending_verification or ctx.deps.uncertain_sales:
        if "pending" not in lower and "verif" not in lower:
            raise ModelRetry(
                "Order finalization is pending verification. Clearly state that "
                "verification is pending."
            )
        if _DOLLAR_AMOUNT_RE.search(text):
            raise ModelRetry(
                "Do not state dollar charges while order verification is pending."
            )
        for phrase in DEFINITIVE_CONFIRM_PHRASES + DEFINITIVE_REJECT_PHRASES:
            if phrase in lower:
                raise ModelRetry(
                    "Do not promise a definitive confirmation, charge, or rejection "
                    f"while verification is pending (avoid '{phrase}')."
                )
        _check_orchestrator_privacy(ctx, text)
        return text

    receipt = ctx.deps.fulfillment_receipt
    if receipt is not None and receipt.status in {"fulfilled", "partially_fulfilled"}:
        allowed_amounts = _allowed_customer_amounts(ctx.deps)
        for match in _DOLLAR_AMOUNT_RE.finditer(text):
            parsed = round(float(match.group(1).replace(",", "")), 2)
            if parsed not in allowed_amounts:
                raise ModelRetry(
                    f"Unverified dollar amount '${match.group(1)}' does not match "
                    f"the validated receipt total (${receipt.total_charged:.2f})."
                )
        total_val = round(float(receipt.total_charged), 2)
        if f"{total_val:.2f}" not in text and f"{total_val:,.2f}" not in text:
            raise ModelRetry(
                f"Response must include the exact charged total (${total_val:.2f})."
            )
        if receipt.expected_delivery_date:
            date_variants = _format_date_variants(receipt.expected_delivery_date)
            if not any(v.lower() in lower for v in date_variants):
                raise ModelRetry(
                    "Response must include the expected delivery date "
                    f"({receipt.expected_delivery_date})."
                )
    else:
        for phrase in DEFINITIVE_CONFIRM_PHRASES:
            if phrase in lower:
                raise ModelRetry(
                    "No sales were committed; do not claim the order was confirmed "
                    f"or charged (avoid '{phrase}')."
                )

    _check_orchestrator_privacy(ctx, text)
    return text


def build_customer_response_from_context(ctx: OrderContext) -> str:
    """Deterministically build the factual, customer-safe response from validated state.

    Guarantees that order status, itemized quantities, pricing, discount rationale,
    total charged, delivery date, unfulfilled/ambiguous/non-catalog lines, and
    pending/service-error messaging strictly reflect verified tool and DB state
    (and never leak internal balances, tracebacks, or raw error strings).
    """
    if ctx.pending_verification:
        return (
            "Order Status: Pending Verification\n"
            "Thank you for your request. Your order finalization is currently pending "
            "verification, so we are not yet confirming a final charge or rejection. "
            "We will follow up once verification is complete."
        )

    receipt = ctx.fulfillment_receipt
    if receipt is None and (
        ctx.uncertain_sales or ctx.committed_sales or ctx.approved_sale_lines
    ):
        try:
            receipt = build_receipt_from_context(ctx)
            ctx.fulfillment_receipt = receipt
        except UnresolvedSaleError:
            ctx.pending_verification = True
            return (
                "Order Status: Pending Verification\n"
                "Thank you for your request. Your order finalization is currently pending "
                "verification, so we are not yet confirming a final charge or rejection. "
                "We will follow up once verification is complete."
            )

    # Collect inventory-stage declines, ambiguous-unit lines, and preserved non-catalog lines.
    unfulfilled_lines: List[str] = []
    seen_unfulfilled_text: set[str] = set()
    committed_names = (
        {line.item_name for line in receipt.lines if line.committed}
        if receipt is not None
        else set()
    )

    if ctx.inventory_assessment is not None:
        for item in ctx.inventory_assessment.items:
            if item.status in {"unavailable", "deadline_missed", "ambiguous_unit"}:
                label = item.canonical_item_name or item.requested_text
                safe_reason = _safe_inventory_decline_reason(
                    item.status, item.canonical_item_name
                )
                status_label = item.status.replace("_", " ")
                unfulfilled_lines.append(
                    f"- {item.quantity} x {label} ({status_label}): {safe_reason}"
                )
                seen_unfulfilled_text.add(item.requested_text.strip().lower())
                if item.canonical_item_name:
                    seen_unfulfilled_text.add(item.canonical_item_name.strip().lower())

    # Preserve unmatched non-catalog requests even if inventory_agent omitted them.
    for raw_nc in ctx.non_catalog_requests:
        req_txt = str(raw_nc.get("requested_text", "")).strip()
        if not req_txt:
            continue
        if req_txt.lower() not in seen_unfulfilled_text:
            qty = int(raw_nc.get("quantity", 1))
            unfulfilled_lines.append(
                f"- {qty} x {req_txt} (unavailable): Not carried in our catalog."
            )
            seen_unfulfilled_text.add(req_txt.lower())

    # Add sales-stage declined / unattempted lines with safe sanitized reasons.
    if receipt is not None:
        for line in receipt.lines:
            if not line.committed and line.item_name not in committed_names:
                raw_reason = (line.reason or "").strip()
                safe_reason = (
                    raw_reason
                    if raw_reason and _is_text_customer_safe(raw_reason, ctx)
                    else "Unable to finalize this item at this time."
                )
                unfulfilled_lines.append(
                    f"- {line.quantity} x {line.item_name}: {safe_reason}"
                )

    has_committed = receipt is not None and bool(committed_names)
    lines: List[str] = []

    if has_committed and receipt is not None:
        is_partial = receipt.status == "partially_fulfilled" or bool(unfulfilled_lines)
        lines.append(
            "Order Status: Partially Fulfilled"
            if is_partial
            else "Order Status: Fulfilled"
        )
        lines.append("Confirmed items:")
        unit_price_map = (
            {qi.item_name: qi.unit_price for qi in ctx.quote_proposal.items}
            if ctx.quote_proposal is not None
            else {}
        )
        for line in receipt.lines:
            if line.committed:
                if line.item_name in unit_price_map:
                    lines.append(
                        f"- {line.quantity} x {line.item_name} "
                        f"(${unit_price_map[line.item_name]:.2f}/unit): ${line.total_price:.2f}"
                    )
                else:
                    lines.append(
                        f"- {line.quantity} x {line.item_name}: ${line.total_price:.2f}"
                    )
        if ctx.quote_proposal is not None:
            q = ctx.quote_proposal
            raw_rationale = (q.discount_rationale or "").strip()
            if raw_rationale and _is_text_customer_safe(raw_rationale, ctx):
                pricing_note = raw_rationale
            elif q.discount_pct > 0:
                pricing_note = (
                    f"Subtotal ${q.subtotal:.2f}; {q.discount_pct:.0f}% bulk discount "
                    f"(-${q.discount_amount:.2f}) applied for total ${q.final_total:.2f}."
                )
            else:
                pricing_note = f"Standard catalog pricing applied (subtotal ${q.subtotal:.2f})."
            lines.append(f"Pricing note: {pricing_note}")
        lines.append(f"Total charged: ${receipt.total_charged:.2f}")
        if receipt.expected_delivery_date:
            lines.append(f"Expected delivery date: {receipt.expected_delivery_date}")
        if ctx.service_error:
            lines.append(
                "Note: A temporary service interruption occurred while processing "
                "this request; the confirmed items above reflect recorded transactions."
            )
    elif ctx.service_error:
        lines.append("Order Status: Service Unavailable")
        lines.append(
            "We experienced a temporary service interruption before completing your "
            "request. No sales were committed. Please try again shortly."
        )
    else:
        lines.append("Order Status: Unable to Fulfill")
        lines.append("No items were committed and no charge was made.")

    if unfulfilled_lines:
        lines.append("Unfulfilled items / clarifications needed:")
        lines.extend(unfulfilled_lines)

    # Final defense-in-depth privacy check across every assembled line.
    safe_lines = [
        ln if _is_text_customer_safe(ln, ctx) else "- Item details redacted for safety."
        for ln in lines
    ]
    return "\n".join(safe_lines)


def create_orchestrator_agent(
    model: OpenAIChatModel,
    inventory_agent: Agent[OrderContext, InventoryAssessment],
    quoting_agent: Agent[OrderContext, QuoteProposal],
    sales_fulfillment_agent: Agent[OrderContext, FulfillmentReceipt],
) -> Agent[OrderContext, str]:
    """Build the Orchestrator Agent wired to the three specialist worker agents."""
    agent = Agent(
        model,
        deps_type=OrderContext,
        output_type=str,
        retries=3,
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
    )

    @agent.tool(sequential=True)
    async def delegate_inventory_check(
        ctx: RunContext[OrderContext],
        requested_lines: List[RequestedOrderLine],
        deadline_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Delegate catalog resolution, stock checks, and restocking to Inventory Agent."""
        if not requested_lines:
            raise ModelRetry(
                "requested_lines must contain at least one customer-requested item."
            )

        if ctx.deps.inventory_assessment is not None:
            assessment = ctx.deps.inventory_assessment
            return {
                "has_fulfillable_items": assessment.has_fulfillable_items,
                "approved_quote_quantities": dict(
                    ctx.deps.approved_quote_quantities or {}
                ),
                "assessment": assessment.model_dump(),
            }

        effective_deadline = _resolve_effective_deadline(ctx, deadline_date)
        ctx.deps.deadline_date = effective_deadline

        catalog = ctx.deps.backend.catalog_by_name
        req_quantities: Dict[str, int] = {}
        ambig_quantities: Dict[str, int] = {}
        non_catalog_lines: List[str] = []
        non_catalog_records: List[Dict[str, Any]] = []

        for line in requested_lines:
            match = resolve_catalog_item(line.requested_text, catalog)
            if match.get("matched") and match.get("item_name"):
                canon = str(match["item_name"])
                if match.get("ambiguous_unit"):
                    ambig_quantities[canon] = ambig_quantities.get(canon, 0) + int(
                        line.quantity
                    )
                else:
                    req_quantities[canon] = req_quantities.get(canon, 0) + int(
                        line.quantity
                    )
            else:
                non_catalog_lines.append(
                    f"{line.quantity} x {line.requested_text}"
                )
                non_catalog_records.append(
                    {
                        "requested_text": line.requested_text,
                        "quantity": int(line.quantity),
                    }
                )

        ctx.deps.requested_quantities = req_quantities
        ctx.deps.ambiguous_unit_items = ambig_quantities
        ctx.deps.non_catalog_requests = non_catalog_records

        lines_desc = "\n".join(
            f"- {line.quantity} | {line.requested_text}" for line in requested_lines
        )
        inv_prompt = (
            f"Request Date: {ctx.deps.request_date}\n"
            f"Delivery Deadline: {effective_deadline or 'None specified'}\n"
            f"Customer Context: {ctx.deps.customer_context or 'N/A'}\n"
            f"Requested Lines (quantity | verbatim phrase):\n{lines_desc}\n"
            f"Authorized unambiguous catalog quantities: {req_quantities}\n"
            f"Ambiguous packaging-unit catalog items (report as status='ambiguous_unit', do NOT restock): {ambig_quantities}\n"
            f"Unmatched non-catalog lines (set canonical_item_name=None, status='unavailable'): {non_catalog_lines}\n"
            "Assess every requested line accurately."
        )

        try:
            assessment: InventoryAssessment = (
                await inventory_agent.run(inv_prompt, deps=ctx.deps)
            ).output
        except Exception:
            ctx.deps.service_error = True
            raise

        ctx.deps.inventory_assessment = assessment

        approved_quote: Dict[str, int] = {}
        for item in assessment.items:
            if item.status in {"in_stock", "restocked"} and item.canonical_item_name:
                approved_quote[item.canonical_item_name] = (
                    approved_quote.get(item.canonical_item_name, 0)
                    + int(item.quantity)
                )
        ctx.deps.approved_quote_quantities = approved_quote

        return {
            "has_fulfillable_items": assessment.has_fulfillable_items,
            "approved_quote_quantities": dict(approved_quote),
            "assessment": assessment.model_dump(),
        }

    @agent.tool(sequential=True)
    async def delegate_quote_generation(
        ctx: RunContext[OrderContext],
        customer_context: str = "",
    ) -> Dict[str, Any]:
        """Delegate pricing, history lookup, and bulk discounts to Quoting Agent."""
        if ctx.deps.inventory_assessment is None:
            raise ModelRetry(
                "Call delegate_inventory_check before delegate_quote_generation."
            )
        approved_quote = ctx.deps.approved_quote_quantities or {}
        if not approved_quote:
            return {
                "quoted": False,
                "reason": (
                    "No fulfillable items available to quote; respond directly "
                    "explaining why the order cannot be fulfilled."
                ),
            }

        if ctx.deps.quote_proposal is not None:
            return {"quoted": True, "quote": ctx.deps.quote_proposal.model_dump()}

        effective_context = customer_context.strip() or ctx.deps.customer_context
        quo_prompt = (
            f"Request Date: {ctx.deps.request_date}\n"
            f"Customer Context: {effective_context or 'N/A'}\n"
            f"Approved Fulfillable Quantities (exact canonical names): {approved_quote}\n"
            "Check historical quotes and compute the exact itemized quote."
        )
        try:
            quote: QuoteProposal = (
                await quoting_agent.run(quo_prompt, deps=ctx.deps)
            ).output
        except Exception:
            ctx.deps.service_error = True
            raise

        ctx.deps.quote_proposal = quote
        ctx.deps.approved_sale_lines = {
            item.item_name: {
                "quantity": int(item.quantity),
                "total_price": round(float(item.discounted_line_total), 2),
            }
            for item in quote.items
        }
        return {"quoted": True, "quote": quote.model_dump()}

    @agent.tool(sequential=True)
    async def delegate_sales_fulfillment(ctx: RunContext[OrderContext]) -> Dict[str, Any]:
        """Delegate health check and transaction commits to Sales / Fulfillment Agent."""
        if ctx.deps.inventory_assessment is None:
            raise ModelRetry(
                "Call delegate_inventory_check before delegate_sales_fulfillment."
            )
        approved_quote = ctx.deps.approved_quote_quantities or {}
        if not approved_quote:
            return {
                "fulfilled": False,
                "pending_verification": False,
                "receipt": None,
                "reason": "No fulfillable items to finalize.",
            }
        if ctx.deps.quote_proposal is None or not ctx.deps.approved_sale_lines:
            raise ModelRetry(
                "Call delegate_quote_generation before delegate_sales_fulfillment."
            )
        if ctx.deps.pending_verification:
            return {
                "fulfilled": False,
                "pending_verification": True,
                "receipt": None,
                "reason": (
                    "Order finalization is pending verification; do not promise "
                    "a definitive charge or rejection until resolved."
                ),
            }
        if ctx.deps.fulfillment_receipt is not None:
            receipt = ctx.deps.fulfillment_receipt
            return {
                "fulfilled": receipt.status != "rejected",
                "pending_verification": False,
                "receipt": receipt.model_dump(),
            }

        sal_prompt = (
            f"Request Date: {ctx.deps.request_date}\n"
            f"Delivery Deadline: {ctx.deps.deadline_date or 'None specified'}\n"
            f"Approved Sale Lines (exact canonical name, qty, discounted total): "
            f"{ctx.deps.approved_sale_lines}\n"
            "Call review_financial_health first, then finalize every approved line "
            "and return a truthful FulfillmentReceipt."
        )
        try:
            receipt: FulfillmentReceipt = (
                await sales_fulfillment_agent.run(sal_prompt, deps=ctx.deps)
            ).output
        except UnresolvedSaleError:
            ctx.deps.pending_verification = True
            return {
                "fulfilled": False,
                "pending_verification": True,
                "receipt": None,
                "reason": (
                    "Order finalization is pending verification; do not promise "
                    "a definitive charge or rejection until resolved."
                ),
            }
        except Exception:
            # Reconcile any committed or uncertain writes after retry exhaustion,
            # ModelHTTPError, or transport failures without replaying DB writes.
            try:
                receipt = build_receipt_from_context(ctx.deps)
            except UnresolvedSaleError:
                ctx.deps.pending_verification = True
                return {
                    "fulfilled": False,
                    "pending_verification": True,
                    "receipt": None,
                    "reason": (
                        "Order finalization is pending verification; do not promise "
                        "a definitive charge or rejection until resolved."
                    ),
                }
            if ctx.deps.committed_sales:
                ctx.deps.service_error = True
                ctx.deps.fulfillment_receipt = receipt
                return {
                    "fulfilled": True,
                    "pending_verification": False,
                    "service_error": True,
                    "receipt": receipt.model_dump(),
                    "reason": (
                        "One or more items were committed before a temporary service "
                        "interruption; receipt reconciled from recorded transactions."
                    ),
                }
            ctx.deps.service_error = True
            return {
                "fulfilled": False,
                "pending_verification": False,
                "service_error": True,
                "receipt": None,
                "reason": (
                    "Temporary service interruption occurred before finalizing "
                    "the order; no sales were committed."
                ),
            }

        ctx.deps.fulfillment_receipt = receipt
        return {
            "fulfilled": receipt.status != "rejected",
            "pending_verification": False,
            "receipt": receipt.model_dump(),
        }

    agent.output_validator(validate_orchestrator_output)
    return agent


def handle_customer_request(
    backend: PaperCompanyBackend,
    orchestrator_agent: Agent[OrderContext, str],
    request_text: str,
    request_date: Optional[str] = None,
    deadline_date: Optional[str] = None,
    customer_context: str = "",
) -> str:
    """Process one customer inquiry end-to-end and return a deterministic safe response."""
    raw_req_date = request_date or extract_request_date(request_text)
    if not raw_req_date:
        raise ValueError(
            "request_date is required (pass explicitly or include '(Date of request: YYYY-MM-DD)')."
        )
    norm_req_date = normalize_date_str(raw_req_date)

    raw_deadline = deadline_date or extract_deadline_date(request_text)
    norm_deadline = normalize_date_str(raw_deadline) if raw_deadline else None

    ctx = OrderContext(
        backend=backend,
        request_date=norm_req_date,
        deadline_date=norm_deadline,
        customer_context=customer_context,
    )
    prompt = (
        f"Request Date: {norm_req_date}\n"
        f"Extracted Delivery Deadline: {norm_deadline or 'None specified'}\n"
        f"Customer Context: {customer_context or 'N/A'}\n"
        f"Customer Request:\n{request_text}"
    )
    try:
        orchestrator_agent.run_sync(prompt, deps=ctx)
    except (UnexpectedModelBehavior, UnresolvedSaleError):
        return build_customer_response_from_context(ctx)
    except Exception:
        ctx.service_error = True
        return build_customer_response_from_context(ctx)

    # Always derive factual customer output deterministically from validated state.
    return build_customer_response_from_context(ctx)
