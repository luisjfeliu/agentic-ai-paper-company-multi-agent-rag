"""Sales / Fulfillment Agent and tools for health checks and committing sales."""

import math
import threading
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.agents.inventory import (
    _parse_date_or_retry,
    _resolve_effective_deadline,
    evaluate_post_restock_availability,
    get_in_transit_stock_info,
)
from sales_team.catalog import find_canonical_name
from sales_team.schemas import FulfillmentReceipt, OrderContext

# Serialize sale verification and DB commit operations across concurrent calls.
_SALES_LOCK = threading.Lock()

# Internal financial and diagnostic terms that must never appear in customer-facing text.
FORBIDDEN_CUSTOMER_TERMS = (
    "cash balance",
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
   NEVER reveal any cash balance, inventory value, total assets, or raw financial report
   details in customer-facing summaries.
2. For each approved catalog line item to fulfill, call
   `finalize_sale_transaction(item_name=..., quantity=..., price=<discounted_line_total>)`
   using the exact canonical `paper_supplies` name, positive quantity, and exact
   discounted total price allocated for that line.
3. Build your `FulfillmentReceipt` strictly from tool results:
   - Include each attempted item in `lines` with exact `item_name`, `quantity`,
     `total_price`, `committed` (True only if `finalize_sale_transaction` returned
     `committed=True`), `remaining_stock`, and a clear customer-safe `reason`.
   - Never fabricate a committed sale or omit a sale that was committed.
   - Set `total_charged` to the exact sum of `total_price` for lines with `committed=True`.
   - Set `expected_delivery_date` to the latest `confirmed_delivery_date` among committed
     lines (or None if zero lines were committed).
   - Set `status`:
     - `"fulfilled"` if all lines committed and nothing was declined,
     - `"partially_fulfilled"` if some lines committed and some were declined,
     - `"rejected"` if zero lines committed.
4. Keep `customer_summary` and `declined_items_summary` transparent, polite, and
   strictly customer-safe (no internal cash balance, inventory value, total assets,
   margins, supplier costs, or database/error details).
""".strip()


def review_financial_health(ctx: RunContext[OrderContext]) -> Dict[str, Any]:
    """Run an internal cash and full-catalog inventory health check (never customer-facing).

    Wraps starter helpers ``get_cash_balance(as_of_date)`` and
    ``generate_financial_report(as_of_date)``, and supplements inventory valuation
    across all 46 ``paper_supplies`` items (including the 28 initially unseeded SKUs
    omitted by the starter ``inventory`` table).
    """
    backend = ctx.deps.backend
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    cash_balance = round(float(backend.get_cash_balance(as_of_date)), 2)
    starter_report = backend.generate_financial_report(as_of_date)

    # Supplement starter inventory_value across all 46 catalog SKUs using transactions.
    catalog = backend.catalog_by_name
    all_stock = backend.get_all_inventory(as_of_date)
    seeded_names = {
        row["item_name"] for row in starter_report.get("inventory_summary", [])
    }

    full_inventory_value = 0.0
    unseeded_inventory_value = 0.0
    for name, qty in all_stock.items():
        if name in catalog and qty > 0:
            val = float(qty) * float(catalog[name]["unit_price"])
            full_inventory_value += val
            if name not in seeded_names:
                unseeded_inventory_value += val

    full_inventory_value = round(full_inventory_value, 2)
    unseeded_inventory_value = round(unseeded_inventory_value, 2)
    full_total_assets = round(cash_balance + full_inventory_value, 2)

    # Exclude the item_name=None $50,000 initial cash seed dummy sale.
    top_products = [
        p
        for p in starter_report.get("top_selling_products", [])
        if p.get("item_name") is not None
    ]

    ctx.deps.financial_health_checked = True
    return {
        "as_of_date": as_of_date,
        "cash_balance": cash_balance,
        "starter_inventory_value": round(
            float(starter_report.get("inventory_value", 0.0)), 2
        ),
        "unseeded_inventory_value": unseeded_inventory_value,
        "full_inventory_value": full_inventory_value,
        "full_total_assets": full_total_assets,
        "top_selling_products": top_products,
        "health_ok": cash_balance >= 0.0,
        "internal_only": True,
    }


def finalize_sale_transaction(
    ctx: RunContext[OrderContext],
    item_name: str,
    quantity: int,
    price: float,
    delivery_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Re-verify availability and deadline, then commit one ``sales`` transaction.

    Wraps starter helpers ``get_stock_level(item_name, as_of_date)`` and
    ``create_transaction(item_name, "sales", quantity, price, date)``.
    Reuses ``evaluate_post_restock_availability()`` for items restocked in this
    request so overlapping faster deliveries and mixed arrival dates stay consistent.
    """
    backend = ctx.deps.backend
    catalog = backend.catalog_by_name
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    effective_deadline = _resolve_effective_deadline(ctx, None)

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
        return {
            "committed": False,
            "item_name": canonical_name,
            "quantity": qty,
            "total_price": 0.0,
            "remaining_stock": None,
            "confirmed_delivery_date": None,
            "reason": "Rejected sale: quantity must be positive.",
        }

    try:
        price_f = round(float(price), 2)
    except (TypeError, ValueError):
        return {
            "committed": False,
            "item_name": canonical_name,
            "quantity": qty,
            "total_price": 0.0,
            "remaining_stock": None,
            "confirmed_delivery_date": None,
            "reason": "Rejected sale: price must be a valid number.",
        }
    if not math.isfinite(price_f) or price_f <= 0.0:
        return {
            "committed": False,
            "item_name": canonical_name,
            "quantity": qty,
            "total_price": 0.0,
            "remaining_stock": None,
            "confirmed_delivery_date": None,
            "reason": "Rejected sale: price must be a positive finite amount.",
        }

    req_delivery = _parse_date_or_retry(delivery_date) if delivery_date else None

    with _SALES_LOCK:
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

        # Enforce authoritative approved sale lines when supplied by Orchestrator/tests.
        if ctx.deps.approved_sale_lines is not None:
            approved = ctx.deps.approved_sale_lines.get(canonical_name)
            if approved is None:
                return {
                    "committed": False,
                    "item_name": canonical_name,
                    "quantity": qty,
                    "total_price": 0.0,
                    "remaining_stock": None,
                    "confirmed_delivery_date": None,
                    "reason": (
                        f"Rejected sale: '{canonical_name}' is not in approved sale lines."
                    ),
                }
            exp_qty = int(approved["quantity"])
            exp_price = round(float(approved["total_price"]), 2)
            if qty != exp_qty or abs(price_f - exp_price) > 1e-6:
                return {
                    "committed": False,
                    "item_name": canonical_name,
                    "quantity": qty,
                    "total_price": 0.0,
                    "remaining_stock": None,
                    "confirmed_delivery_date": None,
                    "reason": (
                        f"Rejected sale: quantity/price ({qty}, ${price_f:.2f}) does not "
                        f"match approved quote ({exp_qty}, ${exp_price:.2f})."
                    ),
                }

        stock_df = backend.get_stock_level(canonical_name, as_of_date)
        raw_stock = stock_df["current_stock"].iloc[0] if not stock_df.empty else 0
        ledger_stock = int(raw_stock) if not pd.isna(raw_stock) else 0

        if canonical_name in ctx.deps.restock_receipts:
            available_for_sale, earliest_date = evaluate_post_restock_availability(
                ctx.deps.restock_receipts[canonical_name],
                as_of_date,
                effective_deadline,
                needed_qty=qty,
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
            return {
                "committed": False,
                "item_name": canonical_name,
                "quantity": qty,
                "total_price": 0.0,
                "remaining_stock": max(0, ledger_stock),
                "confirmed_delivery_date": None,
                "reason": (
                    f"Unable to fulfill {qty} units of '{canonical_name}': "
                    f"insufficient available stock by the requested deadline."
                ),
            }

        confirmed_delivery = (
            max(earliest_date, req_delivery) if req_delivery else earliest_date
        )
        if effective_deadline is not None and confirmed_delivery > effective_deadline:
            return {
                "committed": False,
                "item_name": canonical_name,
                "quantity": qty,
                "total_price": 0.0,
                "remaining_stock": max(0, ledger_stock),
                "confirmed_delivery_date": confirmed_delivery,
                "reason": (
                    f"Unable to fulfill '{canonical_name}' by {effective_deadline}: "
                    f"earliest delivery is {confirmed_delivery}."
                ),
            }

        backend.create_transaction(
            canonical_name, "sales", qty, price_f, as_of_date
        )
        post_df = backend.get_stock_level(canonical_name, as_of_date)
        raw_post = post_df["current_stock"].iloc[0] if not post_df.empty else 0
        remaining_stock = int(raw_post) if not pd.isna(raw_post) else 0

        ctx.deps.committed_sales[canonical_name] = {
            "quantity": qty,
            "total_price": price_f,
            "remaining_stock": remaining_stock,
            "confirmed_delivery_date": confirmed_delivery,
        }
        return {
            "committed": True,
            "item_name": canonical_name,
            "quantity": qty,
            "total_price": price_f,
            "remaining_stock": remaining_stock,
            "confirmed_delivery_date": confirmed_delivery,
            "reason": (
                f"Order finalized for {qty} units of {canonical_name}; "
                f"estimated delivery {confirmed_delivery}."
            ),
        }


def validate_fulfillment_output(
    ctx: RunContext[OrderContext], output: FulfillmentReceipt
) -> FulfillmentReceipt:
    """Validate ``FulfillmentReceipt`` matches tool calls, math, dates, and privacy."""
    if not ctx.deps.financial_health_checked:
        raise ModelRetry(
            "You must call review_financial_health before returning a FulfillmentReceipt."
        )

    effective_deadline = _resolve_effective_deadline(ctx, None)

    seen_items = set()
    committed_in_output: Dict[str, tuple[int, float]] = {}
    has_declined_line = False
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
            )
        else:
            has_declined_line = True

    expected_committed = {
        name: (int(rec["quantity"]), round(float(rec["total_price"]), 2))
        for name, rec in ctx.deps.committed_sales.items()
    }
    if committed_in_output != expected_committed:
        raise ModelRetry(
            "Committed lines in FulfillmentReceipt must match actual committed sales "
            f"from finalize_sale_transaction: {expected_committed}."
        )

    expected_total = round(sum(p for _, p in expected_committed.values()), 2)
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
        if promised < latest_delivery:
            raise ModelRetry(
                f"expected_delivery_date ({promised}) cannot be earlier than "
                f"confirmed delivery ({latest_delivery})."
            )
        if effective_deadline is not None and promised > effective_deadline:
            raise ModelRetry(
                f"expected_delivery_date ({promised}) exceeds deadline ({effective_deadline})."
            )
        has_decline = has_declined_line or bool(output.declined_items_summary.strip())
        if has_decline and output.status != "partially_fulfilled":
            raise ModelRetry(
                "status must be 'partially_fulfilled' when some items were committed and others declined."
            )
        if not has_decline and output.status != "fulfilled":
            raise ModelRetry(
                "status must be 'fulfilled' when all items were committed with no declines."
            )

    # Customer-safe output check: block internal financial or diagnostic leaks.
    customer_text = (
        f"{output.customer_summary} {output.declined_items_summary}"
    ).lower()
    for term in FORBIDDEN_CUSTOMER_TERMS:
        if term in customer_text:
            raise ModelRetry(
                f"Customer-facing output must not contain internal term '{term}'. "
                "Rewrite customer_summary and declined_items_summary safely."
            )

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
