"""Orchestrator Agent coordinating Inventory, Quoting, and Sales agents."""

from collections import Counter
from datetime import datetime
import re
from typing import Any, Callable, Dict, List, Optional

from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.agents.inventory import _resolve_effective_deadline
from sales_team.agents.sales import (
    FORBIDDEN_CUSTOMER_TERMS,
    UnresolvedSaleError,
    build_receipt_from_context,
)
from sales_team.catalog import (
    NON_CATALOG_KEYWORDS,
    detect_ambiguous_unit,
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

# Contact / PII / multi-line injection detectors for customer-safe output.
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
)
_NON_CATALOG_DISPLAY_NAMES = {
    "balloon": "balloons",
    "ticket": "tickets",
    "cardboard": "cardboard",
    "sticker": "stickers",
    "vinyl": "vinyl supplies",
    "frame": "frames",
    "magazine": "magazines",
    "straw": "straws",
    "paper clip": "paper clips",
    "paperclip": "paper clips",
}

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
    """Return the first forbidden term, PII pattern, or leaked internal figure."""
    lower = text.lower()
    for term in FORBIDDEN_CUSTOMER_TERMS + EXTRA_FORBIDDEN_ORCHESTRATOR_TOKENS:
        if term in lower:
            return term

    if _EMAIL_RE.search(text):
        return "email address"
    if _PHONE_RE.search(text):
        return "phone number"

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


def _emit_progress(
    ctx: OrderContext, stage: str, status: str, message: str = ""
) -> None:
    """Emit a customer-safe stage event to ``ctx.progress_callback`` if configured."""
    cb = ctx.progress_callback
    if cb is None:
        return
    clean = re.sub(r"\s+", " ", str(message or "")).strip()
    if clean and not _is_text_customer_safe(clean, ctx):
        clean = "Processing update"
    try:
        cb(stage, status, clean)
    except Exception:
        # Never allow a UI/animation callback error to abort order handling.
        pass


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


def _build_deterministic_pricing_note(
    ctx: OrderContext, receipt: FulfillmentReceipt
) -> str:
    """Derive a pricing and discount summary strictly from committed lines.

    Never renders unchecked worker prose (such as LLM ``discount_rationale``),
    excludes declined items, and separates bulk tier vs. rounding adjustments.
    """
    committed = [line for line in receipt.lines if line.committed]
    if not committed:
        return ""
    unit_price_map = (
        {qi.item_name: float(qi.unit_price) for qi in ctx.quote_proposal.items}
        if ctx.quote_proposal is not None
        else {
            name: float(meta["unit_price"])
            for name, meta in ctx.backend.catalog_by_name.items()
        }
    )
    committed_units = sum(int(line.quantity) for line in committed)
    committed_subtotal = round(
        sum(
            float(unit_price_map.get(line.item_name, 0.0)) * int(line.quantity)
            for line in committed
        ),
        2,
    )
    committed_total = round(sum(float(line.total_price) for line in committed), 2)
    q_pct = (
        float(ctx.quote_proposal.discount_pct)
        if ctx.quote_proposal is not None
        else 0.0
    )

    if q_pct > 0.0 and committed_subtotal > committed_total:
        total_savings = round(committed_subtotal - committed_total, 2)
        raw_tier = round(committed_subtotal * (q_pct / 100.0), 2)
        tier_savings = min(raw_tier, total_savings)
        rounding_savings = round(total_savings - tier_savings, 2)
        if rounding_savings > 0.0:
            return (
                f"Applied {q_pct:.0f}% bulk discount on fulfilled items "
                f"({committed_units} units, ${committed_subtotal:.2f} subtotal): "
                f"${tier_savings:.2f} bulk discount plus ${rounding_savings:.2f} "
                f"whole-dollar rounding adjustment, saving ${total_savings:.2f} total."
            )
        return (
            f"Applied {q_pct:.0f}% bulk discount on fulfilled items "
            f"({committed_units} units, ${committed_subtotal:.2f} subtotal): "
            f"${tier_savings:.2f} saved (total ${committed_total:.2f})."
        )
    if committed_subtotal > committed_total:
        total_savings = round(committed_subtotal - committed_total, 2)
        return (
            f"Fulfilled items subtotal ${committed_subtotal:.2f} with "
            f"${total_savings:.2f} discount applied (total ${committed_total:.2f})."
        )
    return (
        f"Standard catalog pricing applied to fulfilled items "
        f"({committed_units} units, ${committed_subtotal:.2f} subtotal)."
    )


def _strip_leading_quantity(text: str, quantity: int) -> str:
    """Strip a redundant leading quantity prefix matching ``quantity`` from display labels."""
    cleaned = (text or "").strip()
    if not cleaned:
        return cleaned
    qty_int = int(quantity)
    # Match exact plain or comma-formatted integer (never strip percentages or dimensions).
    variants = sorted({str(qty_int), f"{qty_int:,}"}, key=len, reverse=True)
    for token in variants:
        pattern = re.compile(
            rf"^\s*{re.escape(token)}(?!\s*%|\s*x\s*\d)(?:\s+x\s+|\s+)(?=[A-Za-z])",
            re.IGNORECASE,
        )
        updated = pattern.sub("", cleaned, count=1).strip()
        if updated and updated != cleaned:
            return updated
    return cleaned


def _normalize_raw_non_catalog_key(raw_text: str, quantity: int) -> tuple[str, int]:
    """Return a canonical identity/quantity key for matching raw non-catalog lines."""
    single_line = re.sub(r"\s+", " ", (raw_text or "")).strip()
    stripped = _strip_leading_quantity(single_line, quantity).strip(" .,;:-")
    return (stripped.lower(), int(quantity))


def _sanitize_non_catalog_label(
    raw_text: str, quantity: int, ctx: OrderContext
) -> str:
    """Return a strict allowlist product-only label without echoing untrusted text."""
    del ctx  # Kept for signature compatibility with callers such as negotiation.py.
    single_line = re.sub(r"\s+", " ", (raw_text or "")).strip()
    cleaned = _strip_leading_quantity(single_line, quantity)
    low = cleaned.lower()

    for kw in NON_CATALOG_KEYWORDS:
        if kw in low:
            return _NON_CATALOG_DISPLAY_NAMES.get(kw, kw)
    if re.search(r"\ba3\b", low) and any(
        tok in low for tok in ("paper", "sheet", "glossy", "matte", "colored")
    ):
        return "A3 paper"
    if re.search(r"\ba5\b", low) and any(
        tok in low for tok in ("paper", "sheet", "glossy", "matte", "colored")
    ):
        return "A5 paper"
    if re.search(r"\bbags?\b", low) and "party" not in low:
        return "paper bags"
    return "requested non-catalog item"


def _safe_inventory_decline_reason(
    status: str,
    canonical_item_name: Optional[str],
    ctx: Optional[OrderContext] = None,
    requested_text: str = "",
) -> str:
    """Return a deterministic, customer-safe reason for an inventory-stage blocker."""
    if status == "ambiguous_unit":
        unit = detect_ambiguous_unit(requested_text)
        if not unit and ctx is not None and canonical_item_name:
            unit = ctx.ambiguous_unit_labels.get(canonical_item_name)
        if unit:
            return (
                f"Packaging unit ('{unit}') requires clarification before this item "
                "can be quoted or ordered."
            )
        return "Packaging unit requires clarification before this item can be quoted or ordered."
    if status == "needs_approval":
        if ctx is not None and canonical_item_name:
            rec_reason = (ctx.substitution_reasons.get(canonical_item_name) or "").strip()
            if rec_reason and _is_text_customer_safe(rec_reason, ctx):
                return rec_reason
        return (
            "Requested material specification is not carried verbatim; substitute "
            "requires customer approval before purchase or charging."
        )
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
    reported_non_catalog_counts: Counter[tuple[str, int]] = Counter()
    committed_names = (
        {line.item_name for line in receipt.lines if line.committed}
        if receipt is not None
        else set()
    )

    if ctx.inventory_assessment is not None:
        for item in ctx.inventory_assessment.items:
            if item.status in {
                "unavailable",
                "deadline_missed",
                "ambiguous_unit",
                "needs_approval",
            }:
                if item.canonical_item_name:
                    label = item.canonical_item_name
                else:
                    label = _sanitize_non_catalog_label(
                        item.requested_text, item.quantity, ctx
                    )
                    reported_non_catalog_counts[
                        _normalize_raw_non_catalog_key(
                            item.requested_text, int(item.quantity)
                        )
                    ] += 1
                safe_reason = _safe_inventory_decline_reason(
                    item.status,
                    item.canonical_item_name,
                    ctx=ctx,
                    requested_text=item.requested_text,
                )
                status_label = item.status.replace("_", " ")
                unfulfilled_lines.append(
                    f"- {item.quantity} x {label} ({status_label}): {safe_reason}"
                )

    # Preserve unmatched non-catalog requests even if inventory_agent omitted them.
    # Match by raw line identity/quantity occurrence counts, never redacted labels.
    for raw_nc in ctx.non_catalog_requests:
        req_txt = str(raw_nc.get("requested_text", "")).strip()
        if not req_txt:
            continue
        qty = int(raw_nc.get("quantity", 1))
        raw_key = _normalize_raw_non_catalog_key(req_txt, qty)
        if reported_non_catalog_counts[raw_key] > 0:
            reported_non_catalog_counts[raw_key] -= 1
            continue
        display_txt = _sanitize_non_catalog_label(req_txt, qty, ctx)
        unfulfilled_lines.append(
            f"- {qty} x {display_txt} (unavailable): Not carried in our catalog."
        )

    # Add sales-stage declined / unattempted lines using tool-recorded reasons (never model prose).
    if receipt is not None:
        for line in receipt.lines:
            if not line.committed and line.item_name not in committed_names:
                rec = ctx.declined_sales.get(line.item_name)
                if rec is not None:
                    recorded_reason = str(rec.get("reason") or "").strip()
                    safe_reason = (
                        recorded_reason
                        if recorded_reason and _is_text_customer_safe(recorded_reason, ctx)
                        else "Unable to finalize this item at this time."
                    )
                elif line.item_name in ctx.uncertain_sales:
                    safe_reason = (
                        "Item could not be confirmed before processing ended; "
                        "no additional charge was requested."
                    )
                else:
                    safe_reason = (
                        "Item was not finalized before processing ended; no charge was made."
                    )
                unfulfilled_lines.append(
                    f"- {line.quantity} x {line.item_name}: {safe_reason}"
                )

    has_committed = receipt is not None and bool(committed_names)
    workflow_incomplete = ctx.inventory_assessment is None or (
        bool(ctx.approved_quote_quantities) and receipt is None
    )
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
        pricing_note = _build_deterministic_pricing_note(ctx, receipt)
        if pricing_note:
            lines.append(f"Pricing note: {pricing_note}")
        lines.append(f"Total charged: ${receipt.total_charged:.2f}")
        if receipt.expected_delivery_date:
            lines.append(f"Expected delivery date: {receipt.expected_delivery_date}")
        if ctx.service_error:
            lines.append(
                "Note: A temporary service interruption occurred while processing "
                "this request; the confirmed items above reflect recorded transactions."
            )
    elif ctx.service_error or workflow_incomplete:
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

        effective_deadline = (
            ctx.deps.accepted_offer_deadline
            if ctx.deps.accepted_offer_deadline is not None
            else _resolve_effective_deadline(ctx, deadline_date)
        )
        ctx.deps.deadline_date = effective_deadline

        catalog = ctx.deps.backend.catalog_by_name
        req_quantities: Dict[str, int] = {}
        ambig_quantities: Dict[str, int] = {}
        ambig_labels: Dict[str, str] = {}
        sub_quantities: Dict[str, int] = {}
        sub_reasons: Dict[str, str] = {}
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
                    if match.get("detected_unit"):
                        ambig_labels[canon] = str(match["detected_unit"])
                elif match.get("substitution_required") and not (
                    ctx.deps.approved_substitutes
                    and canon.lower()
                    in {s.strip().lower() for s in ctx.deps.approved_substitutes}
                ):
                    sub_quantities[canon] = sub_quantities.get(canon, 0) + int(
                        line.quantity
                    )
                    if match.get("substitution_reason"):
                        sub_reasons[canon] = str(match["substitution_reason"])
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

        if ctx.deps.accepted_offer_quantities is not None:
            if (
                req_quantities != ctx.deps.accepted_offer_quantities
                or ambig_quantities
                or sub_quantities
            ):
                raise ModelRetry(
                    "Delegated items must exactly match the accepted offer quantities "
                    f"({ctx.deps.accepted_offer_quantities}) with no ambiguous units or "
                    "unapproved substitutes."
                )

        ctx.deps.requested_quantities = req_quantities
        ctx.deps.ambiguous_unit_items = ambig_quantities
        ctx.deps.ambiguous_unit_labels = ambig_labels
        ctx.deps.substitution_approval_items = sub_quantities
        ctx.deps.substitution_reasons = sub_reasons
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
            f"Material substitutions requiring customer approval (report as status='needs_approval', do NOT restock): {sub_quantities}\n"
            f"Unmatched non-catalog lines (set canonical_item_name=None, status='unavailable'): {non_catalog_lines}\n"
            "Assess every requested line accurately."
        )

        _emit_progress(
            ctx.deps,
            "inventory",
            "started",
            f"Checking {len(requested_lines)} requested line(s)",
        )
        try:
            assessment: InventoryAssessment = (
                await inventory_agent.run(inv_prompt, deps=ctx.deps)
            ).output
        except Exception:
            ctx.deps.service_error = True
            _emit_progress(
                ctx.deps,
                "inventory",
                "error",
                "Inventory check interrupted",
            )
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
        _emit_progress(
            ctx.deps,
            "inventory",
            "done",
            (
                f"{len(approved_quote)} catalog item(s) ready to quote"
                if approved_quote
                else "No fulfillable items available"
            ),
        )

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
            _emit_progress(ctx.deps, "quoting", "skipped", "No fulfillable items")
            return {
                "quoted": False,
                "reason": (
                    "No fulfillable items available to quote; respond directly "
                    "explaining why the order cannot be fulfilled."
                ),
            }

        if (
            ctx.deps.accepted_offer_quantities is not None
            and approved_quote != ctx.deps.accepted_offer_quantities
        ):
            ctx.deps.service_error = True
            _emit_progress(
                ctx.deps,
                "quoting",
                "error",
                "Available items diverged from accepted offer",
            )
            return {
                "quoted": False,
                "service_error": True,
                "reason": (
                    "Available inventory diverged from accepted offer quantities; "
                    "aborting before quoting or charging."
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
        _emit_progress(
            ctx.deps,
            "quoting",
            "started",
            f"Pricing {len(approved_quote)} item(s)",
        )
        try:
            quote: QuoteProposal = (
                await quoting_agent.run(quo_prompt, deps=ctx.deps)
            ).output
        except Exception:
            ctx.deps.service_error = True
            _emit_progress(
                ctx.deps, "quoting", "error", "Quote preparation interrupted"
            )
            raise

        ctx.deps.quote_proposal = quote
        ctx.deps.approved_sale_lines = {
            item.item_name: {
                "quantity": int(item.quantity),
                "total_price": round(float(item.discounted_line_total), 2),
            }
            for item in quote.items
        }
        _emit_progress(
            ctx.deps,
            "quoting",
            "done",
            f"Quote ready (${quote.final_total:.2f})",
        )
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
            _emit_progress(ctx.deps, "sales", "skipped", "No fulfillable items")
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
        if ctx.deps.accepted_offer_quantities is not None:
            approved_qty_map = {
                k: int(v["quantity"])
                for k, v in (ctx.deps.approved_sale_lines or {}).items()
            }
            if approved_qty_map != ctx.deps.accepted_offer_quantities:
                ctx.deps.service_error = True
                _emit_progress(
                    ctx.deps,
                    "sales",
                    "error",
                    "Order quantities diverged from accepted offer",
                )
                return {
                    "fulfilled": False,
                    "pending_verification": False,
                    "service_error": True,
                    "receipt": None,
                    "reason": (
                        "Quoted items diverged from accepted offer quantities; "
                        "sale aborted before DB writes."
                    ),
                }
        if (
            ctx.deps.accepted_offer_total is not None
            and ctx.deps.quote_proposal is not None
            and abs(
                round(float(ctx.deps.quote_proposal.final_total), 2)
                - round(float(ctx.deps.accepted_offer_total), 2)
            )
            > 0.01
        ):
            ctx.deps.service_error = True
            _emit_progress(
                ctx.deps,
                "sales",
                "error",
                "Order total diverged from accepted offer",
            )
            return {
                "fulfilled": False,
                "pending_verification": False,
                "service_error": True,
                "receipt": None,
                "reason": (
                    "Quoted total diverged from accepted offer total; "
                    "sale aborted before DB writes."
                ),
            }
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
        _emit_progress(
            ctx.deps,
            "sales",
            "started",
            f"Verifying and finalizing {len(approved_quote)} item(s)",
        )
        try:
            receipt: FulfillmentReceipt = (
                await sales_fulfillment_agent.run(sal_prompt, deps=ctx.deps)
            ).output
        except UnresolvedSaleError:
            ctx.deps.pending_verification = True
            _emit_progress(
                ctx.deps, "sales", "pending", "Order pending verification"
            )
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
                _emit_progress(
                    ctx.deps, "sales", "pending", "Order pending verification"
                )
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
                _emit_progress(
                    ctx.deps,
                    "sales",
                    "done",
                    f"Reconciled order (${receipt.total_charged:.2f})",
                )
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
            _emit_progress(
                ctx.deps, "sales", "error", "Order finalization interrupted"
            )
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
        _emit_progress(
            ctx.deps,
            "sales",
            "done",
            (
                f"Order finalized (${receipt.total_charged:.2f})"
                if receipt.status != "rejected"
                else "No sales committed"
            ),
        )
        return {
            "fulfilled": receipt.status != "rejected",
            "pending_verification": False,
            "receipt": receipt.model_dump(),
        }

    agent.output_validator(validate_orchestrator_output)
    return agent


def handle_customer_request_with_context(
    backend: PaperCompanyBackend,
    orchestrator_agent: Agent[OrderContext, str],
    request_text: str,
    request_date: Optional[str] = None,
    deadline_date: Optional[str] = None,
    customer_context: str = "",
    progress_callback: Optional[Callable[[str, str, str], None]] = None,
    approved_substitutes: Optional[set[str]] = None,
    accepted_offer_quantities: Optional[Dict[str, int]] = None,
    accepted_offer_total: Optional[float] = None,
    accepted_offer_deadline: Optional[str] = None,
) -> tuple[str, OrderContext]:
    """Process one customer inquiry end-to-end and return ``(response, context)``."""
    raw_req_date = request_date or extract_request_date(request_text)
    if not raw_req_date:
        raise ValueError(
            "request_date is required (pass explicitly or include '(Date of request: YYYY-MM-DD)')."
        )
    norm_req_date = normalize_date_str(raw_req_date)

    raw_deadline = deadline_date or extract_deadline_date(request_text)
    norm_deadline = normalize_date_str(raw_deadline) if raw_deadline else None
    norm_accepted_dl = (
        normalize_date_str(accepted_offer_deadline)
        if accepted_offer_deadline is not None
        else None
    )

    ctx = OrderContext(
        backend=backend,
        request_date=norm_req_date,
        deadline_date=norm_accepted_dl if norm_accepted_dl is not None else norm_deadline,
        customer_context=customer_context,
        approved_substitutes=(
            set(approved_substitutes) if approved_substitutes is not None else None
        ),
        accepted_offer_quantities=(
            dict(accepted_offer_quantities)
            if accepted_offer_quantities is not None
            else None
        ),
        accepted_offer_total=(
            round(float(accepted_offer_total), 2)
            if accepted_offer_total is not None
            else None
        ),
        accepted_offer_deadline=norm_accepted_dl,
        progress_callback=progress_callback,
    )
    _emit_progress(ctx, "intake", "done", f"Request date {norm_req_date}")
    prompt = (
        f"Request Date: {norm_req_date}\n"
        f"Extracted Delivery Deadline: {ctx.deadline_date or 'None specified'}\n"
        f"Customer Context: {customer_context or 'N/A'}\n"
        f"Customer Request:\n{request_text}"
    )
    try:
        orchestrator_agent.run_sync(prompt, deps=ctx)
    except UnresolvedSaleError:
        ctx.pending_verification = True
    except UnexpectedModelBehavior:
        if ctx.inventory_assessment is None or (
            bool(ctx.approved_quote_quantities)
            and ctx.fulfillment_receipt is None
            and not ctx.pending_verification
            and not ctx.committed_sales
            and not ctx.uncertain_sales
        ):
            ctx.service_error = True
    except Exception:
        ctx.service_error = True

    # Always derive factual customer output deterministically from validated state.
    response = build_customer_response_from_context(ctx)
    if ctx.inventory_assessment is not None and not (ctx.approved_quote_quantities or {}):
        # Emit explicit skips when orchestrator bypassed quoting/sales cleanly.
        if ctx.quote_proposal is None:
            _emit_progress(ctx, "quoting", "skipped", "No fulfillable items")
        if ctx.fulfillment_receipt is None:
            _emit_progress(ctx, "sales", "skipped", "No fulfillable items")

    if ctx.pending_verification:
        _emit_progress(ctx, "complete", "pending", "Pending verification")
    elif ctx.service_error and not ctx.committed_sales:
        _emit_progress(ctx, "complete", "error", "Service unavailable")
    elif ctx.fulfillment_receipt is not None and ctx.fulfillment_receipt.status != "rejected":
        _emit_progress(ctx, "complete", "done", "Response ready")
    else:
        _emit_progress(ctx, "complete", "done", "Order declined")
    return response, ctx


def handle_customer_request(
    backend: PaperCompanyBackend,
    orchestrator_agent: Agent[OrderContext, str],
    request_text: str,
    request_date: Optional[str] = None,
    deadline_date: Optional[str] = None,
    customer_context: str = "",
    progress_callback: Optional[Callable[[str, str, str], None]] = None,
    approved_substitutes: Optional[set[str]] = None,
    accepted_offer_quantities: Optional[Dict[str, int]] = None,
    accepted_offer_total: Optional[float] = None,
    accepted_offer_deadline: Optional[str] = None,
) -> str:
    """Process one customer inquiry end-to-end and return a deterministic safe response."""
    response, _ = handle_customer_request_with_context(
        backend=backend,
        orchestrator_agent=orchestrator_agent,
        request_text=request_text,
        request_date=request_date,
        deadline_date=deadline_date,
        customer_context=customer_context,
        progress_callback=progress_callback,
        approved_substitutes=approved_substitutes,
        accepted_offer_quantities=accepted_offer_quantities,
        accepted_offer_total=accepted_offer_total,
        accepted_offer_deadline=accepted_offer_deadline,
    )
    return response
