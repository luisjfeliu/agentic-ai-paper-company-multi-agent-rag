"""Sales / Fulfillment Agent and tools for health checks and committing sales."""

import math
import threading
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from sqlalchemy import text

from sales_team.agents.inventory import (
    _parse_date_or_retry,
    _resolve_effective_deadline,
    evaluate_post_restock_availability,
    get_cumulative_sales_units,
    get_in_transit_stock_info,
)
from sales_team.catalog import find_canonical_name
from sales_team.schemas import (
    FulfillmentLineResult,
    FulfillmentReceipt,
    OrderContext,
    PaperCompanyBackend,
)

# Serialize sale verification and DB commit operations across concurrent calls.
_SALES_LOCK = threading.Lock()

# Tracks unresolved uncertain sale writes keyed by (db_key, item_name, tx_date)
# so no concurrent or subsequent request can commit a matching sale until the
# original writer's outcome is reconciled against the database.
_UNRESOLVED_SALES: Dict[tuple[str, str, str], Dict[str, Any]] = {}


class UnresolvedSaleError(RuntimeError):
    """Raised when a prior uncertain sale write cannot be reconciled with the DB."""

# Internal financial and diagnostic terms that must never appear in customer-facing text.
FORBIDDEN_CUSTOMER_TERMS = (
    "cash balance",
    "funds on hand",
    "cash on hand",
    "solvency",
    "net worth",
    "inventory value",
    "total assets",
    "financial report",
    "profit margin",
    "supplier cost",
    "traceback",
    "sqlite",
)

SALES_SYSTEM_PROMPT = """
You are the Sales / Fulfillment Agent for Munder Difflin / Beaver's Choice Paper Company.
Your sole responsibilities are running internal financial health checks and committing
approved customer sales transactions to the database after verifying stock and delivery
timelines.

Follow this exact workflow for every request:
1. Call `review_financial_health` FIRST as an internal solvency and inventory check.
   You will receive only an operational status (`health_ok`). If `health_ok` is False,
   do not commit sales and return a polite rejection.
2. Attempt `finalize_sale_transaction(item_name=..., quantity=..., price=<discounted_line_total>)`
   for EVERY approved catalog line item using the exact canonical `paper_supplies` name,
   positive quantity, and exact discounted total price allocated for that line. Do NOT
   omit any approved item.
3. Build your `FulfillmentReceipt` strictly from tool results:
   - Include EVERY attempted item in `lines` with exact `item_name`, `quantity`,
     `total_price`, `committed` (True only if `finalize_sale_transaction` returned
     `committed=True`), exact `remaining_stock` returned by the tool, and a clear
     customer-safe `reason`.
   - Never fabricate a committed sale or omit a sale that was committed.
   - Set `total_charged` to the exact sum of `total_price` for lines with `committed=True`.
   - Set `expected_delivery_date` to the EXACT latest `confirmed_delivery_date` among
     committed lines (or `None` when zero lines were committed).
   - Set `status`:
     - `"fulfilled"` if all approved lines committed and nothing was declined,
     - `"partially_fulfilled"` if some lines committed and some were declined,
     - `"rejected"` if zero lines committed (and explain why clearly).
4. Keep `customer_summary`, `declined_items_summary`, and every line `reason`
   transparent, polite, and strictly customer-safe (no internal cash, funds, assets,
   margins, supplier costs, or database/error details).
""".strip()


def compute_full_inventory_value(
    backend: PaperCompanyBackend,
    as_of_date: str,
    seeded_names: Optional[set[str]] = None,
) -> tuple[float, float]:
    """Return ``(full_inventory_value, unseeded_inventory_value)`` across all 46 SKUs."""
    catalog = backend.catalog_by_name
    all_stock = backend.get_all_inventory(as_of_date)
    seeded = seeded_names or set()
    full_val = 0.0
    unseeded_val = 0.0
    for name, qty in all_stock.items():
        if name in catalog and qty > 0:
            val = float(qty) * float(catalog[name]["unit_price"])
            full_val += val
            if name not in seeded:
                unseeded_val += val
    return round(full_val, 2), round(unseeded_val, 2)


def review_financial_health(ctx: RunContext[OrderContext]) -> Dict[str, Any]:
    """Run an internal cash and full-catalog inventory health check (never customer-facing).

    Wraps starter helpers ``get_cash_balance(as_of_date)``,
    ``generate_financial_report(as_of_date)``, and ``get_all_inventory(as_of_date)``
    to value all 46 ``paper_supplies`` SKUs (including initially unseeded items).

    Stores the detailed numeric snapshot on ``ctx.deps.financial_health_snapshot``
    and returns only the minimal operational decision flag to the model to prevent
    accidental disclosure of internal balances to customers.
    """
    backend = ctx.deps.backend
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    cash_balance = round(float(backend.get_cash_balance(as_of_date)), 2)
    starter_report = backend.generate_financial_report(as_of_date)

    # Supplement starter inventory_value across all 46 catalog SKUs using transactions.
    seeded_names = {
        row["item_name"] for row in starter_report.get("inventory_summary", [])
    }
    full_inventory_value, unseeded_inventory_value = compute_full_inventory_value(
        backend, as_of_date, seeded_names=seeded_names
    )
    full_total_assets = round(cash_balance + full_inventory_value, 2)

    # Exclude the item_name=None $50,000 initial cash seed dummy sale.
    top_products = [
        p
        for p in starter_report.get("top_selling_products", [])
        if p.get("item_name") is not None
    ]

    health_ok = cash_balance >= 0.0
    ctx.deps.financial_health_checked = True
    ctx.deps.financial_health_ok = health_ok
    ctx.deps.financial_health_snapshot = {
        "as_of_date": as_of_date,
        "cash_balance": cash_balance,
        "starter_inventory_value": round(
            float(starter_report.get("inventory_value", 0.0)), 2
        ),
        "unseeded_inventory_value": unseeded_inventory_value,
        "full_inventory_value": full_inventory_value,
        "full_total_assets": full_total_assets,
        "top_selling_products": top_products,
        "health_ok": health_ok,
        "internal_only": True,
    }

    # Minimize sensitive data returned to the LLM context.
    return {
        "as_of_date": as_of_date,
        "health_ok": health_ok,
        "status": "ok" if health_ok else "hold_for_review",
        "note": (
            "Internal operational health check passed."
            if health_ok
            else "Order finalization is paused pending internal review."
        ),
    }


def _record_decline(
    ctx: RunContext[OrderContext],
    item_name: str,
    quantity: int,
    reason: str,
    remaining_stock: Optional[int] = None,
) -> Dict[str, Any]:
    """Record a declined sale attempt in ``ctx.deps.declined_sales`` and return payload."""
    if item_name not in ctx.deps.committed_sales:
        ctx.deps.declined_sales[item_name] = {
            "quantity": max(1, int(quantity)),
            "total_price": 0.0,
            "remaining_stock": remaining_stock,
            "reason": reason,
        }
    return {
        "committed": False,
        "item_name": item_name,
        "quantity": int(quantity),
        "total_price": 0.0,
        "remaining_stock": remaining_stock,
        "confirmed_delivery_date": None,
        "reason": reason,
    }


def _db_identity_key(db_engine: Any) -> str:
    """Return a stable key identifying the target database across engines."""
    url = str(getattr(db_engine, "url", ""))
    if not url or url.endswith(":memory:"):
        return f"mem:{id(db_engine)}"
    return url


def _count_matching_sales(
    db_engine: Any, item_name: str, quantity: int, price: float, tx_date: str
) -> int:
    """Count exact matching ``sales`` rows in ``transactions`` for idempotency checks."""
    with db_engine.connect() as conn:
        result = conn.execute(
            text(
                """
                SELECT COUNT(*)
                FROM transactions
                WHERE item_name = :item_name
                  AND transaction_type = 'sales'
                  AND units = :units
                  AND ABS(price - :price) < 1e-6
                  AND transaction_date = :tx_date
                """
            ),
            {
                "item_name": item_name,
                "units": int(quantity),
                "price": float(price),
                "tx_date": tx_date,
            },
        )
        return int(result.scalar() or 0)


def _finalize_commit_record(
    order_ctx: OrderContext,
    canonical_name: str,
    qty: int,
    price_f: float,
    tx_date: str,
    confirmed_delivery: str,
    fallback_remaining_stock: int,
    recovered: bool = False,
) -> Dict[str, Any]:
    """Record a committed sale on ``order_ctx`` immediately and refresh stock safely."""
    order_ctx.uncertain_sales.pop(canonical_name, None)
    order_ctx.declined_sales.pop(canonical_name, None)
    _UNRESOLVED_SALES.pop(
        (_db_identity_key(order_ctx.backend.db_engine), canonical_name, tx_date),
        None,
    )
    remaining_stock = max(0, int(fallback_remaining_stock))
    order_ctx.committed_sales[canonical_name] = {
        "quantity": qty,
        "total_price": price_f,
        "remaining_stock": remaining_stock,
        "confirmed_delivery_date": confirmed_delivery,
    }
    try:
        post_df = order_ctx.backend.get_stock_level(canonical_name, tx_date)
        raw_post = (
            post_df["current_stock"].iloc[0] if not post_df.empty else remaining_stock
        )
        remaining_stock = (
            max(0, int(raw_post)) if not pd.isna(raw_post) else remaining_stock
        )
        order_ctx.committed_sales[canonical_name]["remaining_stock"] = remaining_stock
    except Exception:
        # Keep the already-recorded idempotent commit and computed stock fallback.
        pass

    prefix = (
        "Recovered previously committed sale" if recovered else "Order finalized"
    )
    return {
        "committed": True,
        "item_name": canonical_name,
        "quantity": qty,
        "total_price": price_f,
        "remaining_stock": remaining_stock,
        "confirmed_delivery_date": confirmed_delivery,
        "reason": (
            f"{prefix} for {qty} units of {canonical_name}; "
            f"estimated delivery {confirmed_delivery}."
        ),
    }


def _reconcile_unresolved_entry(
    key: tuple[str, str, str],
) -> Optional[tuple[OrderContext, Dict[str, Any]]]:
    """Attempt to reconcile a registered unresolved sale write (caller holds ``_SALES_LOCK``).

    Returns ``(owner_ctx, result_dict)`` if the write was confirmed committed, or
    ``None`` if it was confirmed uncommitted (and cleared). Raises
    ``UnresolvedSaleError`` if the database read fails so the lock entry stays
    protected and no other request can race past or steal the commit.
    """
    entry = _UNRESOLVED_SALES.get(key)
    if entry is None:
        return None
    owner_ctx: OrderContext = entry["owner_ctx"]
    item_name: str = entry["item_name"]
    qty: int = int(entry["quantity"])
    price_f: float = round(float(entry["total_price"]), 2)
    tx_date: str = str(entry["tx_date"])
    pre_count: int = int(entry["pre_count"])
    confirmed_delivery: str = str(entry["confirmed_delivery_date"])
    fallback_remaining: int = int(entry["fallback_remaining_stock"])

    try:
        post_count = _count_matching_sales(
            owner_ctx.backend.db_engine, item_name, qty, price_f, tx_date
        )
    except Exception as exc:
        raise UnresolvedSaleError(
            f"Cannot safely proceed for '{item_name}' on {tx_date}: "
            "a prior sale write outcome could not be verified."
        ) from exc

    if post_count > pre_count:
        result = _finalize_commit_record(
            owner_ctx,
            item_name,
            qty,
            price_f,
            tx_date,
            confirmed_delivery,
            fallback_remaining,
            recovered=True,
        )
        return owner_ctx, result

    owner_ctx.uncertain_sales.pop(item_name, None)
    _UNRESOLVED_SALES.pop(key, None)
    return None


def finalize_sale_transaction(
    ctx: RunContext[OrderContext],
    item_name: str,
    quantity: int,
    price: float,
    delivery_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Re-verify health, approval, availability, and deadline, then commit a sale.

    Wraps starter helpers ``get_stock_level(item_name, as_of_date)`` and
    ``create_transaction(item_name, "sales", quantity, price, date)``, and reuses
    ``evaluate_post_restock_availability()`` (adjusted for any intervening sales)
    for items restocked during the current request.
    """
    backend = ctx.deps.backend
    catalog = backend.catalog_by_name
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    effective_deadline = _resolve_effective_deadline(ctx, None)

    if not ctx.deps.financial_health_checked:
        return {
            "committed": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "total_price": 0.0,
            "remaining_stock": None,
            "confirmed_delivery_date": None,
            "reason": "Rejected sale: review_financial_health must be called before finalizing sales.",
        }

    canonical_name = find_canonical_name(item_name, catalog)
    if canonical_name is None:
        return {
            "committed": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "total_price": 0.0,
            "remaining_stock": None,
            "confirmed_delivery_date": None,
            "reason": "Rejected sale: item is not in the paper_supplies catalog.",
        }

    qty = int(quantity)
    if qty <= 0:
        raise ModelRetry("Invalid sale argument: quantity must be positive.")

    if ctx.deps.financial_health_ok is not True:
        return _record_decline(
            ctx,
            canonical_name,
            qty,
            "Unable to finalize this order at this time; held for internal review.",
        )

    try:
        price_f = round(float(price), 2)
    except (TypeError, ValueError) as exc:
        raise ModelRetry(
            "Invalid sale argument: price must be a valid finite positive number."
        ) from exc
    if not math.isfinite(price_f) or price_f <= 0.0:
        raise ModelRetry(
            "Invalid sale argument: price must be a positive finite amount."
        )

    req_delivery = _parse_date_or_retry(delivery_date) if delivery_date else None

    with _SALES_LOCK:
        # Idempotency guard: never commit the same item twice in one request.
        if canonical_name in ctx.deps.committed_sales:
            existing = ctx.deps.committed_sales[canonical_name]
            return {
                "committed": False,
                "item_name": canonical_name,
                "quantity": 0,
                "total_price": 0.0,
                "remaining_stock": existing.get("remaining_stock"),
                "confirmed_delivery_date": existing.get("confirmed_delivery_date"),
                "reason": "Skipped duplicate sale: item was already committed in this request.",
            }

        # Reconcile any unresolved write for this (db, item, date) — owned by this
        # context OR another request — BEFORE checking stock or attempting a write.
        unresolved_key = (_db_identity_key(backend.db_engine), canonical_name, as_of_date)
        if unresolved_key in _UNRESOLVED_SALES:
            reconciled = _reconcile_unresolved_entry(unresolved_key)
            if reconciled is not None and reconciled[0] is ctx.deps:
                return reconciled[1]
        elif canonical_name in ctx.deps.uncertain_sales:
            # Defensive fallback if context state alone still records an uncertain write.
            pending = ctx.deps.uncertain_sales[canonical_name]
            fallback_key = (
                _db_identity_key(backend.db_engine),
                canonical_name,
                str(pending["tx_date"]),
            )
            _UNRESOLVED_SALES[fallback_key] = {
                "owner_ctx": ctx.deps,
                "item_name": canonical_name,
                **pending,
            }
            reconciled = _reconcile_unresolved_entry(fallback_key)
            if reconciled is not None and reconciled[0] is ctx.deps:
                return reconciled[1]

        # Require explicit approved_sale_lines derived from a validated QuoteProposal.
        if not ctx.deps.approved_sale_lines:
            return {
                "committed": False,
                "item_name": canonical_name,
                "quantity": qty,
                "total_price": 0.0,
                "remaining_stock": None,
                "confirmed_delivery_date": None,
                "reason": (
                    "Rejected sale: approved_sale_lines from a validated quote are "
                    "required before committing sales."
                ),
            }

        approved = ctx.deps.approved_sale_lines.get(canonical_name)
        if approved is None:
            raise ModelRetry(
                f"Invalid sale argument: '{canonical_name}' is not in approved sale lines."
            )
        exp_qty = int(approved["quantity"])
        exp_price = round(float(approved["total_price"]), 2)
        if qty != exp_qty or abs(price_f - exp_price) > 1e-6:
            raise ModelRetry(
                f"Invalid sale argument: quantity/price ({qty}, ${price_f:.2f}) does not "
                f"match approved quote ({exp_qty}, ${exp_price:.2f})."
            )

        stock_df = backend.get_stock_level(canonical_name, as_of_date)
        raw_stock = stock_df["current_stock"].iloc[0] if not stock_df.empty else 0
        ledger_stock = int(raw_stock) if not pd.isna(raw_stock) else 0

        if canonical_name in ctx.deps.restock_receipts:
            receipt = ctx.deps.restock_receipts[canonical_name]
            current_sales = get_cumulative_sales_units(
                backend.db_engine, canonical_name, as_of_date
            )
            intervening = max(
                0, current_sales - int(receipt.get("pre_restock_sales_total", 0))
            )
            available_for_sale, earliest_date = evaluate_post_restock_availability(
                receipt,
                as_of_date,
                effective_deadline,
                needed_qty=qty,
                intervening_sales=intervening,
            )
        else:
            info = get_in_transit_stock_info(
                backend,
                canonical_name,
                as_of_date,
                effective_deadline,
                needed_qty=qty,
            )
            available_for_sale = int(info["available_by_deadline"])
            earliest_date = info["earliest_fulfillment_date"]

        if ledger_stock < qty or available_for_sale < qty or earliest_date is None:
            return _record_decline(
                ctx,
                canonical_name,
                qty,
                (
                    f"Unable to fulfill {qty} units of '{canonical_name}': "
                    "insufficient available stock by the requested deadline."
                ),
                remaining_stock=max(0, ledger_stock),
            )

        confirmed_delivery = (
            max(earliest_date, req_delivery) if req_delivery else earliest_date
        )
        if effective_deadline is not None and confirmed_delivery > effective_deadline:
            return _record_decline(
                ctx,
                canonical_name,
                qty,
                (
                    f"Unable to fulfill '{canonical_name}' by {effective_deadline}: "
                    f"earliest delivery is {confirmed_delivery}."
                ),
                remaining_stock=max(0, ledger_stock),
            )

        # Snapshot pre-write row count and register both context and global
        # unresolved markers BEFORE create_transaction so an error after to_sql
        # commits can be reconciled without double-charging or cross-request theft.
        pre_count = _count_matching_sales(
            backend.db_engine, canonical_name, qty, price_f, as_of_date
        )
        fallback_remaining = max(0, ledger_stock - qty)
        pending_record = {
            "quantity": qty,
            "total_price": price_f,
            "tx_date": as_of_date,
            "pre_count": pre_count,
            "confirmed_delivery_date": confirmed_delivery,
            "fallback_remaining_stock": fallback_remaining,
        }
        ctx.deps.uncertain_sales[canonical_name] = pending_record
        _UNRESOLVED_SALES[unresolved_key] = {
            "owner_ctx": ctx.deps,
            "item_name": canonical_name,
            **pending_record,
        }
        try:
            backend.create_transaction(
                canonical_name, "sales", qty, price_f, as_of_date
            )
        except Exception:
            reconciled = _reconcile_unresolved_entry(unresolved_key)
            if reconciled is not None:
                return reconciled[1]
            raise

        return _finalize_commit_record(
            ctx.deps,
            canonical_name,
            qty,
            price_f,
            as_of_date,
            confirmed_delivery,
            fallback_remaining,
            recovered=False,
        )


def build_receipt_from_context(
    ctx: OrderContext,
    customer_summary: str = "",
    declined_items_summary: str = "",
) -> FulfillmentReceipt:
    """Deterministically build a DB-consistent ``FulfillmentReceipt`` from context state.

    Reconciles any unresolved ``uncertain_sales`` against the database first.
    Raises ``UnresolvedSaleError`` instead of emitting a misleading definitive
    receipt if any uncertain write still cannot be verified.
    """
    with _SALES_LOCK:
        for item_name, pending in list(ctx.uncertain_sales.items()):
            key = (
                _db_identity_key(ctx.backend.db_engine),
                item_name,
                str(pending["tx_date"]),
            )
            if key not in _UNRESOLVED_SALES:
                _UNRESOLVED_SALES[key] = {
                    "owner_ctx": ctx,
                    "item_name": item_name,
                    **pending,
                }
            _reconcile_unresolved_entry(key)

        if ctx.uncertain_sales:
            unresolved = sorted(ctx.uncertain_sales.keys())
            raise UnresolvedSaleError(
                f"Cannot issue a definitive FulfillmentReceipt while sale writes "
                f"remain unresolved for: {unresolved}."
            )

    lines: List[FulfillmentLineResult] = []
    for name, rec in ctx.committed_sales.items():
        lines.append(
            FulfillmentLineResult(
                item_name=name,
                quantity=int(rec["quantity"]),
                total_price=round(float(rec["total_price"]), 2),
                committed=True,
                remaining_stock=rec.get("remaining_stock"),
                reason=(
                    f"Order finalized for {int(rec['quantity'])} units of {name}; "
                    f"estimated delivery {rec['confirmed_delivery_date']}."
                ),
            )
        )

    active_declines = {
        name: rec
        for name, rec in ctx.declined_sales.items()
        if name not in ctx.committed_sales
    }
    for name, rec in active_declines.items():
        lines.append(
            FulfillmentLineResult(
                item_name=name,
                quantity=int(rec["quantity"]),
                total_price=0.0,
                committed=False,
                remaining_stock=rec.get("remaining_stock"),
                reason=str(rec.get("reason") or "Unable to fulfill item."),
            )
        )

    unattempted_lines: Dict[str, str] = {}
    if ctx.approved_sale_lines:
        for name, approved in ctx.approved_sale_lines.items():
            if name in ctx.committed_sales or name in active_declines:
                continue
            reason = (
                "Item could not be confirmed before processing ended; no additional charge was requested."
                if name in ctx.uncertain_sales
                else "Item was not finalized before processing ended; no charge was made."
            )
            unattempted_lines[name] = reason
            lines.append(
                FulfillmentLineResult(
                    item_name=name,
                    quantity=int(approved["quantity"]),
                    total_price=0.0,
                    committed=False,
                    remaining_stock=None,
                    reason=reason,
                )
            )

    total_charged = round(
        sum(float(rec["total_price"]) for rec in ctx.committed_sales.values()), 2
    )
    has_unfulfilled = (
        bool(active_declines)
        or bool(unattempted_lines)
        or bool(declined_items_summary.strip())
    )
    if not ctx.committed_sales:
        status = "rejected"
        expected_delivery = None
    elif has_unfulfilled:
        status = "partially_fulfilled"
        expected_delivery = max(
            str(rec["confirmed_delivery_date"]) for rec in ctx.committed_sales.values()
        )
    else:
        status = "fulfilled"
        expected_delivery = max(
            str(rec["confirmed_delivery_date"]) for rec in ctx.committed_sales.values()
        )

    if not customer_summary.strip():
        if status == "rejected":
            customer_summary = (
                "We were unable to fulfill this order, so no items were committed and no charge was made."
            )
        elif status == "partially_fulfilled":
            customer_summary = (
                f"Your order was partially fulfilled for a total of ${total_charged:.2f}, "
                f"with expected delivery on {expected_delivery}."
            )
        else:
            customer_summary = (
                f"Your order has been finalized for a total of ${total_charged:.2f}, "
                f"with expected delivery on {expected_delivery}."
            )

    if not declined_items_summary.strip() and (active_declines or unattempted_lines):
        parts = [
            f"{name}: {rec.get('reason', 'Unable to fulfill.')}"
            for name, rec in active_declines.items()
        ]
        parts.extend(
            f"{name}: {reason}" for name, reason in unattempted_lines.items()
        )
        declined_items_summary = "; ".join(parts)

    return FulfillmentReceipt(
        status=status,
        lines=lines,
        total_charged=total_charged,
        expected_delivery_date=expected_delivery,
        customer_summary=customer_summary,
        declined_items_summary=declined_items_summary,
    )


def _check_customer_privacy(
    ctx: RunContext[OrderContext],
    output: FulfillmentReceipt,
) -> None:
    """Reject internal financial terms or internal snapshot balances in any customer text."""
    text_blobs = [output.customer_summary, output.declined_items_summary] + [
        line.reason for line in output.lines
    ]
    combined = " ".join(text_blobs)
    lower = combined.lower()

    for term in FORBIDDEN_CUSTOMER_TERMS:
        if term in lower:
            raise ModelRetry(
                f"Customer-facing output must not contain internal term '{term}'. "
                "Rewrite summaries and line reasons safely."
            )

    snap = ctx.deps.financial_health_snapshot
    if snap:
        allowed_amounts = {round(float(output.total_charged), 2)} | {
            round(float(line.total_price), 2) for line in output.lines
        }
        for key in ("cash_balance", "full_inventory_value", "full_total_assets"):
            val = snap.get(key)
            if val is None:
                continue
            val_r = round(float(val), 2)
            if val_r <= 0 or val_r in allowed_amounts:
                continue
            for token in (f"{val_r:,.2f}", f"{val_r:.2f}"):
                if token in combined:
                    raise ModelRetry(
                        "Customer-facing output must not reveal internal financial figures."
                    )


def validate_fulfillment_output(
    ctx: RunContext[OrderContext], output: FulfillmentReceipt
) -> FulfillmentReceipt:
    """Validate ``FulfillmentReceipt`` matches tool outcomes, facts, dates, and privacy."""
    if not ctx.deps.financial_health_checked:
        raise ModelRetry(
            "You must call review_financial_health before returning a FulfillmentReceipt."
        )
    if ctx.deps.uncertain_sales:
        raise ModelRetry(
            "Cannot return a final FulfillmentReceipt while uncertain sale writes remain "
            f"unresolved: {sorted(ctx.deps.uncertain_sales.keys())}."
        )

    effective_deadline = _resolve_effective_deadline(ctx, None)

    seen_items = set()
    committed_in_output: Dict[str, tuple[int, float, Optional[int]]] = {}
    declined_in_output: Dict[str, tuple[int, float, Optional[int]]] = {}
    declined_reasons: Dict[str, str] = {}
    for line in output.lines:
        if line.item_name in seen_items:
            raise ModelRetry(
                f"Duplicate item line '{line.item_name}' is not allowed in FulfillmentReceipt."
            )
        seen_items.add(line.item_name)
        if line.committed:
            committed_in_output[line.item_name] = (
                int(line.quantity),
                round(float(line.total_price), 2),
                line.remaining_stock,
            )
        else:
            declined_in_output[line.item_name] = (
                int(line.quantity),
                round(float(line.total_price), 2),
                line.remaining_stock,
            )
            declined_reasons[line.item_name] = line.reason

    expected_committed = {
        name: (
            int(rec["quantity"]),
            round(float(rec["total_price"]), 2),
            rec.get("remaining_stock"),
        )
        for name, rec in ctx.deps.committed_sales.items()
    }
    if committed_in_output != expected_committed:
        raise ModelRetry(
            "Committed lines in FulfillmentReceipt must match actual committed sales "
            f"(item, quantity, total_price, remaining_stock): {expected_committed}."
        )

    # Ensure every approved line was attempted and accounted for.
    if ctx.deps.approved_sale_lines is not None:
        approved_keys = set(ctx.deps.approved_sale_lines.keys())
        attempted_keys = set(ctx.deps.committed_sales.keys()) | set(
            ctx.deps.declined_sales.keys()
        )
        missing_attempts = sorted(approved_keys - attempted_keys)
        if missing_attempts:
            raise ModelRetry(
                f"Every approved line must be attempted via finalize_sale_transaction. "
                f"Missing attempts for: {missing_attempts}."
            )
        reported_keys = set(committed_in_output.keys()) | set(declined_in_output.keys())
        missing_in_output = sorted(approved_keys - reported_keys)
        if missing_in_output:
            raise ModelRetry(
                f"FulfillmentReceipt must report outcomes for every approved item. "
                f"Missing lines for: {missing_in_output}."
            )

    # Unconditionally validate declined lines match recorded declines exactly.
    expected_declined = {
        name: (
            int(rec["quantity"]),
            0.0,
            rec.get("remaining_stock"),
        )
        for name, rec in ctx.deps.declined_sales.items()
        if name not in ctx.deps.committed_sales
    }
    if declined_in_output != expected_declined:
        raise ModelRetry(
            "Declined lines in FulfillmentReceipt must match actual recorded declines "
            f"(item, quantity, total_price=0.0, remaining_stock): {expected_declined}."
        )
    for name, reason in declined_reasons.items():
        if not reason.strip():
            raise ModelRetry(
                f"Declined line '{name}' must include a clear customer-facing reason."
            )

    expected_total = round(sum(p for _, p, _ in expected_committed.values()), 2)
    if (
        not math.isfinite(output.total_charged)
        or abs(output.total_charged - expected_total) > 1e-6
    ):
        raise ModelRetry(
            f"total_charged must equal {expected_total:.2f} (sum of committed line prices)."
        )

    if not expected_committed:
        if output.status != "rejected":
            raise ModelRetry("status must be 'rejected' when zero sales were committed.")
        if output.expected_delivery_date is not None:
            raise ModelRetry(
                "expected_delivery_date must be None when zero sales were committed."
            )
        has_reason = bool(output.declined_items_summary.strip()) or any(
            bool(line.reason.strip()) for line in output.lines if not line.committed
        )
        if not has_reason:
            raise ModelRetry(
                "Rejected orders must include a clear customer-facing rejection reason."
            )
    else:
        latest_delivery = max(
            str(rec["confirmed_delivery_date"])
            for rec in ctx.deps.committed_sales.values()
        )
        if not output.expected_delivery_date:
            raise ModelRetry(
                "expected_delivery_date is required when at least one sale is committed."
            )
        promised = _parse_date_or_retry(output.expected_delivery_date)
        if promised != latest_delivery:
            raise ModelRetry(
                f"expected_delivery_date must equal the latest confirmed delivery date "
                f"({latest_delivery}), not {promised}."
            )
        if effective_deadline is not None and promised > effective_deadline:
            raise ModelRetry(
                f"expected_delivery_date ({promised}) exceeds deadline ({effective_deadline})."
            )
        has_decline = bool(declined_in_output) or bool(
            output.declined_items_summary.strip()
        )
        if has_decline and output.status != "partially_fulfilled":
            raise ModelRetry(
                "status must be 'partially_fulfilled' when some items were committed and others declined."
            )
        if not has_decline and output.status != "fulfilled":
            raise ModelRetry(
                "status must be 'fulfilled' when all items were committed with no declines."
            )

    _check_customer_privacy(ctx, output)
    return output


def create_sales_fulfillment_agent(
    model: OpenAIChatModel,
) -> Agent[OrderContext, FulfillmentReceipt]:
    """Build and return the configured Sales / Fulfillment Agent."""
    agent = Agent(
        model,
        deps_type=OrderContext,
        output_type=FulfillmentReceipt,
        retries=3,
        system_prompt=SALES_SYSTEM_PROMPT,
    )
    agent.tool(review_financial_health)
    agent.tool(finalize_sale_transaction, sequential=True)
    agent.output_validator(validate_fulfillment_output)
    return agent
