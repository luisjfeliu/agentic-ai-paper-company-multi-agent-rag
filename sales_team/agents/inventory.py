"""Inventory Agent and tools for catalog lookup, stock checks, and restocking."""

from datetime import datetime
import math
import threading
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.catalog import (
    get_min_stock_level,
    normalize_date_str,
    resolve_catalog_item,
)
from sales_team.schemas import InventoryAssessment, OrderContext

# Serialize restock check-and-write operations across concurrent threads/calls.
_RESTOCK_LOCK = threading.Lock()

INVENTORY_SYSTEM_PROMPT = """
You are the Inventory Agent for Munder Difflin / Beaver's Choice Paper Company.
Your sole responsibilities are catalog resolution, stock checks, supplier lead-time
estimation, and placing cash-checked supplier restock orders (stock_orders).

Follow this exact workflow for every request:
1. Call `lookup_catalog_and_inventory` with all customer-requested item phrases.
   ALWAYS preserve packaging units verbatim in those phrases (e.g., "500 reams of
   printer paper", "50 packets of envelopes", "a box of A4 paper") so unit
   ambiguity detection works reliably.
   If `duplicate_canonical_items` is non-empty, combine the quantities for lines
   that resolve to the same catalog item before checking stock or restocking.
2. For each item where `matched` is False, do NOT substitute an unrelated product.
   Record `canonical_item_name=None`, `status="unavailable"`, `restock_ordered=False`,
   and copy the reason into `note`.
3. For each item where `matched` is True:
   - If `ambiguous_unit` is True (e.g., "reams", "packets", "boxes", "box"), flag it
     with `status="ambiguous_unit"`, explain the unit clarification needed in `note`,
     and do NOT place a restock order for an ambiguous unit quantity.
   - If `substitution_required` is True (e.g., recycled cardstock, rigid poster board,
     or unverified biodegradable tableware), flag it with `status="needs_approval"`,
     explain the substitute requiring customer approval in `note`, and do NOT place
     a restock order until the customer approves the substitute.
   - Otherwise, call `check_item_stock(item_name=..., requested_quantity=<total_qty>)`
     with the exact catalog `item_name` and total requested quantity.
     Use `available_by_deadline` (not raw `current_stock` alone!) to verify whether
     existing arrived stock plus incoming restocks arriving on or before the
     deadline can cover the requested quantity.
   - If `available_by_deadline >= requested_quantity`:
     mark `status="in_stock"`, `restock_qty=0`, `restock_ordered=False`, and set
     `estimated_delivery_date` to `earliest_fulfillment_date` (which may be later
     than `request_date` if part of the quantity relies on an incoming delivery).
     If `below_min_stock` is True, you may optionally call `place_restock_order`
     with `is_replenishment=True` to replenish low stock independently of the
     customer deadline.
   - If `available_by_deadline < requested_quantity`:
     compute `shortfall = requested_quantity - available_by_deadline`.
     Call `estimate_restock_delivery(quantity=shortfall, min_stock_buffer=min_stock_level)`
     to check the required shortfall FIRST and see whether adding a safety buffer
     still meets the deadline (`recommended_order_quantity`).
     - If `meets_deadline` is True:
       call `place_restock_order(item_name=..., quantity=recommended_order_quantity,
       customer_requested_quantity=<total_qty>)`.
       If `ordered` is True, mark `status="restocked"`, `restock_ordered=True`,
       `restock_qty=<actual quantity ordered>`, and record `estimated_delivery_date`.
       If `ordered` is False (e.g., insufficient cash), mark `status="unavailable"`
       with the reason in `note`.
     - If `meets_deadline` is False:
       do NOT call `place_restock_order`. Mark `status="deadline_missed"`,
       `restock_ordered=False`, `restock_qty=0`, and record `estimated_delivery_date`.
4. Copy exact catalog `unit_price` values from tool output. Never invent SKUs or
   prices, never claim `in_stock` or `restocked` without matching tool evidence,
   and never set `restock_ordered=True` unless `place_restock_order` returned
   `ordered=True` with that exact `restock_qty`.
5. Set `has_fulfillable_items` to True only if at least one item has
   `status` in {"in_stock", "restocked"}.
6. Never expose internal cash balances inside customer-facing wording. Always use
   exact `paper_supplies` item names and `YYYY-MM-DD` date strings.
""".strip()


def _parse_date_or_retry(date_value: str) -> str:
    """Normalize a date string to ``YYYY-MM-DD`` or raise ``ModelRetry``."""
    try:
        return normalize_date_str(date_value)
    except (ValueError, TypeError) as exc:
        raise ModelRetry(
            f"Invalid date format '{date_value}'. Please pass dates as YYYY-MM-DD."
        ) from exc


def _resolve_effective_deadline(
    ctx: RunContext[OrderContext], deadline_date: Optional[str]
) -> Optional[str]:
    """Return the authoritative deadline, preventing tool arguments from loosening it."""
    ctx_deadline = (
        _parse_date_or_retry(ctx.deps.deadline_date) if ctx.deps.deadline_date else None
    )
    arg_deadline = _parse_date_or_retry(deadline_date) if deadline_date else None
    if ctx_deadline and arg_deadline:
        return min(ctx_deadline, arg_deadline)
    return ctx_deadline or arg_deadline


def get_in_transit_stock_info(
    backend: Any,
    item_name: str,
    as_of_date: str,
    deadline_date: Optional[str] = None,
    needed_qty: int = 1,
) -> Dict[str, Any]:
    """Compute cumulative availability and earliest full-order delivery date.

    Initial seeded stock (dated ``2025-01-01``) is treated as already on hand.
    For subsequent ``stock_orders``, availability as of any date ``D`` equals
    ``max(0, current_stock - sum(qty for orders arriving > D))`` so already-sold
    incoming stock can never be promised to a second customer.
    """
    stock_df = backend.get_stock_level(item_name, as_of_date)
    raw_stock = stock_df["current_stock"].iloc[0] if not stock_df.empty else 0
    current_stock = int(raw_stock) if not pd.isna(raw_stock) else 0

    orders_df = pd.read_sql(
        """
        SELECT units, transaction_date
        FROM transactions
        WHERE item_name = :item_name
          AND transaction_type = 'stock_orders'
          AND transaction_date <= :as_of_date
          AND transaction_date > '2025-01-01T23:59:59'
        ORDER BY transaction_date ASC
        """,
        backend.db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

    in_transit_stock = 0
    pending_deliveries: List[Dict[str, Any]] = []

    for _, row in orders_df.iterrows():
        qty = int(row["units"]) if not pd.isna(row["units"]) else 0
        if qty <= 0:
            continue
        tx_date = normalize_date_str(str(row["transaction_date"]))
        arrival_date = backend.get_supplier_delivery_date(tx_date, qty)
        if arrival_date > as_of_date:
            in_transit_stock += qty
            pending_deliveries.append(
                {
                    "ordered_date": tx_date,
                    "quantity": qty,
                    "arrival_date": arrival_date,
                }
            )

    def _available_on(date_str: str) -> int:
        arriving_after = sum(
            p["quantity"] for p in pending_deliveries if p["arrival_date"] > date_str
        )
        return max(0, current_stock - arriving_after)

    arrived_stock = _available_on(as_of_date)
    available_by_deadline = (
        _available_on(deadline_date) if deadline_date is not None else max(0, current_stock)
    )

    target_qty = max(1, int(needed_qty))
    candidate_dates = [as_of_date] + sorted(
        {p["arrival_date"] for p in pending_deliveries}
    )
    earliest_fulfillment_date: Optional[str] = None
    for cand in candidate_dates:
        if _available_on(cand) >= target_qty:
            earliest_fulfillment_date = cand
            break

    return {
        "current_stock": current_stock,
        "arrived_stock": arrived_stock,
        "in_transit_stock": in_transit_stock,
        "pending_deliveries": pending_deliveries,
        "available_by_deadline": available_by_deadline,
        "earliest_fulfillment_date": earliest_fulfillment_date,
        "available_from_date": earliest_fulfillment_date or as_of_date,
    }


def get_cumulative_sales_units(
    db_engine: Any, item_name: str, as_of_date: str
) -> int:
    """Return total ``sales`` units recorded for ``item_name`` on or before ``as_of_date``."""
    df = pd.read_sql(
        """
        SELECT COALESCE(SUM(units), 0) AS total_sold
        FROM transactions
        WHERE item_name = :item_name
          AND transaction_type = 'sales'
          AND transaction_date <= :as_of_date
        """,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )
    if df.empty or pd.isna(df["total_sold"].iloc[0]):
        return 0
    return int(df["total_sold"].iloc[0])


def evaluate_post_restock_availability(
    receipt: Dict[str, Any],
    as_of_date: str,
    deadline_date: Optional[str],
    needed_qty: int,
    intervening_sales: int = 0,
) -> tuple[int, Optional[str]]:
    """Compute dated availability and earliest fulfillment date after a restock.

    Combines the pre-restock pending delivery schedule with the newly placed
    purchase and subtracts any ``intervening_sales`` committed after the receipt
    was created so that:
    - mixed arrival dates never promise the full order before the last needed batch,
    - faster overlapping restocks are not invalidated by earlier slower sales,
    - subsequent sales cannot leave a stale receipt overselling inventory, and
    - optional low-stock top-ups arriving after a deadline do not block in-stock orders.
    """
    pre_current = int(receipt["pre_restock_current_stock"])
    intervening = max(0, int(intervening_sales))
    pre_pending = list(receipt["pre_restock_pending_deliveries"])
    ordered_qty = int(receipt["quantity_ordered"])
    ordered_arrival = str(receipt["arrival_date"])

    def _total_avail_on(date_str: str) -> int:
        arriving_after = sum(
            int(p["quantity"]) for p in pre_pending if str(p["arrival_date"]) > date_str
        )
        base_avail = max(0, pre_current - arriving_after)
        new_avail = ordered_qty if date_str >= ordered_arrival else 0
        # Subtract intervening sales from combined dated availability so a
        # clamped negative prior balance cannot make the new batch reusable.
        return max(0, base_avail + new_avail - intervening)

    available_by_deadline = (
        _total_avail_on(deadline_date)
        if deadline_date is not None
        else max(0, max(0, pre_current) + ordered_qty - intervening)
    )

    candidate_dates = sorted(
        {as_of_date, ordered_arrival}
        | {str(p["arrival_date"]) for p in pre_pending}
    )
    target_qty = max(1, int(needed_qty))
    earliest: Optional[str] = None
    for cand in candidate_dates:
        if cand >= as_of_date and _total_avail_on(cand) >= target_qty:
            earliest = cand
            break

    return available_by_deadline, earliest


def lookup_catalog_and_inventory(
    ctx: RunContext[OrderContext], item_queries: List[str]
) -> Dict[str, Any]:
    """Resolve requested item phrases against ``paper_supplies`` and snapshot stock.

    Wraps starter helper ``get_all_inventory(as_of_date)``.
    """
    backend = ctx.deps.backend
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    matches = [resolve_catalog_item(q, backend.catalog_by_name) for q in item_queries]
    stock_snapshot = backend.get_all_inventory(as_of_date)

    counts: Dict[str, int] = {}
    for m in matches:
        name = m.get("item_name")
        if name:
            counts[str(name)] = counts.get(str(name), 0) + 1
    duplicates = [name for name, cnt in counts.items() if cnt > 1]

    return {
        "as_of_date": as_of_date,
        "catalog_matches": matches,
        "duplicate_canonical_items": duplicates,
        "stock_map": {k: int(v) for k, v in stock_snapshot.items()},
    }


def check_item_stock(
    ctx: RunContext[OrderContext],
    item_name: str,
    requested_quantity: Optional[int] = None,
) -> Dict[str, Any]:
    """Return exact stock, cumulative availability, and earliest fulfillment date.

    Wraps starter helper ``get_stock_level(item_name, as_of_date)``.
    """
    backend = ctx.deps.backend
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    effective_deadline = _resolve_effective_deadline(ctx, None)

    if item_name not in backend.catalog_by_name:
        return {
            "item_name": item_name,
            "in_catalog": False,
            "as_of_date": as_of_date,
            "current_stock": 0,
            "arrived_stock": 0,
            "in_transit_stock": 0,
            "available_by_deadline": 0,
            "earliest_fulfillment_date": None,
            "available_from_date": as_of_date,
            "pending_deliveries": [],
            "min_stock_level": 0,
            "below_min_stock": False,
            "note": "Exact item name not found in paper_supplies catalog.",
        }

    explicit_needed: Optional[int] = None
    if (
        ctx.deps.requested_quantities is not None
        and item_name in ctx.deps.requested_quantities
    ):
        explicit_needed = int(ctx.deps.requested_quantities[item_name])
    elif requested_quantity is not None:
        explicit_needed = max(1, int(requested_quantity))

    needed = explicit_needed if explicit_needed is not None else 1

    transit = get_in_transit_stock_info(
        backend, item_name, as_of_date, effective_deadline, needed_qty=needed
    )
    min_level = get_min_stock_level(backend.db_engine, item_name)
    result = {
        "item_name": item_name,
        "in_catalog": True,
        "as_of_date": as_of_date,
        "deadline_date": effective_deadline,
        "requested_quantity_checked": explicit_needed,
        **transit,
        "min_stock_level": min_level,
        "below_min_stock": bool(min_level > 0 and transit["current_stock"] < min_level),
    }
    ctx.deps.checked_items[item_name] = result
    return result


def estimate_restock_delivery(
    ctx: RunContext[OrderContext],
    quantity: int,
    deadline_date: Optional[str] = None,
    min_stock_buffer: int = 0,
) -> Dict[str, Any]:
    """Estimate supplier arrival for required shortfall first, then optional buffer.

    Wraps starter helper ``get_supplier_delivery_date(input_date_str, quantity)``.
    Uses the authoritative context deadline so a tool argument cannot loosen it.
    """
    backend = ctx.deps.backend
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    norm_deadline = _resolve_effective_deadline(ctx, deadline_date)
    req_qty = int(quantity)
    buffer_qty = max(0, int(min_stock_buffer))

    if req_qty <= 0:
        return {
            "request_date": as_of_date,
            "quantity": req_qty,
            "estimated_delivery_date": as_of_date,
            "lead_time_days": 0,
            "deadline_date": norm_deadline,
            "meets_deadline": True,
            "recommended_order_quantity": 0,
            "buffer_included": False,
        }

    estimated = backend.get_supplier_delivery_date(as_of_date, req_qty)
    lead_days = (
        datetime.strptime(estimated, "%Y-%m-%d")
        - datetime.strptime(as_of_date, "%Y-%m-%d")
    ).days
    meets = True if norm_deadline is None else (estimated <= norm_deadline)

    recommended_qty = req_qty
    buffer_included = False
    if meets and buffer_qty > 0:
        buffered_qty = req_qty + buffer_qty
        buffered_est = backend.get_supplier_delivery_date(as_of_date, buffered_qty)
        if norm_deadline is None or buffered_est <= norm_deadline:
            recommended_qty = buffered_qty
            estimated = buffered_est
            lead_days = (
                datetime.strptime(buffered_est, "%Y-%m-%d")
                - datetime.strptime(as_of_date, "%Y-%m-%d")
            ).days
            buffer_included = True

    return {
        "request_date": as_of_date,
        "quantity": req_qty,
        "estimated_delivery_date": estimated,
        "lead_time_days": int(lead_days),
        "deadline_date": norm_deadline,
        "meets_deadline": bool(meets),
        "recommended_order_quantity": recommended_qty,
        "buffer_included": buffer_included,
    }


def place_restock_order(
    ctx: RunContext[OrderContext],
    item_name: str,
    quantity: int,
    deadline_date: Optional[str] = None,
    customer_requested_quantity: Optional[int] = None,
    is_replenishment: bool = False,
) -> Dict[str, Any]:
    """Verify deadline, true shortfall, and cash balance, then record ``stock_orders``.

    Wraps starter helpers ``get_cash_balance(as_of_date)``,
    ``get_supplier_delivery_date(input_date_str, quantity)``,
    ``get_stock_level(item_name, as_of_date)``, and
    ``create_transaction(item_name, "stock_orders", quantity, cost, date)``.
    Serialized via ``sequential=True`` and ``_RESTOCK_LOCK`` to prevent double orders.
    """
    backend = ctx.deps.backend
    catalog = backend.catalog_by_name
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    norm_deadline = _resolve_effective_deadline(ctx, deadline_date)

    if item_name not in catalog:
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": 0.0,
            "new_stock": 0,
            "estimated_delivery_date": None,
            "reason": "Rejected restock: item is not in paper_supplies catalog.",
        }

    order_qty = int(quantity)
    if order_qty <= 0:
        current = int(
            backend.get_stock_level(item_name, as_of_date)["current_stock"].iloc[0]
        )
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": order_qty,
            "cost": 0.0,
            "new_stock": current,
            "estimated_delivery_date": None,
            "reason": "Rejected restock: quantity must be positive.",
        }

    with _RESTOCK_LOCK:
        transit = get_in_transit_stock_info(
            backend, item_name, as_of_date, norm_deadline
        )
        current = transit["current_stock"]
        available_by_deadline = transit["available_by_deadline"]
        min_level = get_min_stock_level(backend.db_engine, item_name)

        if item_name in ctx.deps.restocked_items:
            return {
                "ordered": False,
                "item_name": item_name,
                "quantity": 0,
                "cost": 0.0,
                "new_stock": current,
                "estimated_delivery_date": backend.get_supplier_delivery_date(
                    as_of_date, ctx.deps.restocked_items[item_name]
                ),
                "reason": "Skipped duplicate restock: item was already restocked in this request.",
            }

        true_shortfall = order_qty
        if is_replenishment:
            if min_level <= 0 or current >= min_level:
                return {
                    "ordered": False,
                    "item_name": item_name,
                    "quantity": 0,
                    "cost": 0.0,
                    "new_stock": current,
                    "estimated_delivery_date": None,
                    "reason": "Skipped replenishment: stock is already at or above minimum level.",
                }
            target_qty = min_level - current
            order_qty = min(order_qty, target_qty * 2) if order_qty > 0 else target_qty
            true_shortfall = target_qty
            estimated = backend.get_supplier_delivery_date(as_of_date, order_qty)
        else:
            # Require authoritative demand for customer-driven purchases.
            # Distinguish None (uninitialized direct call) from {} (explicitly empty order).
            if ctx.deps.requested_quantities is not None:
                if item_name not in ctx.deps.requested_quantities:
                    if (
                        ctx.deps.ambiguous_unit_items
                        and item_name in ctx.deps.ambiguous_unit_items
                    ):
                        return {
                            "ordered": False,
                            "item_name": item_name,
                            "quantity": 0,
                            "cost": 0.0,
                            "new_stock": current,
                            "estimated_delivery_date": None,
                            "reason": (
                                f"Rejected restock: '{item_name}' has an ambiguous packaging "
                                "unit and requires unit clarification before ordering."
                            ),
                        }
                    if (
                        ctx.deps.substitution_approval_items
                        and item_name in ctx.deps.substitution_approval_items
                    ):
                        return {
                            "ordered": False,
                            "item_name": item_name,
                            "quantity": 0,
                            "cost": 0.0,
                            "new_stock": current,
                            "estimated_delivery_date": None,
                            "reason": (
                                f"Rejected restock: '{item_name}' requires customer "
                                "approval for an unsupported material requirement before ordering."
                            ),
                        }
                    return {
                        "ordered": False,
                        "item_name": item_name,
                        "quantity": 0,
                        "cost": 0.0,
                        "new_stock": current,
                        "estimated_delivery_date": None,
                        "reason": (
                            f"Rejected restock: '{item_name}' is not part of the "
                            "authorized customer request."
                        ),
                    }
                demand_qty: Optional[int] = int(ctx.deps.requested_quantities[item_name])
            else:
                checked = ctx.deps.checked_items.get(item_name, {})
                checked_qty = checked.get("requested_quantity_checked")
                if checked_qty is not None and customer_requested_quantity is not None:
                    demand_qty = max(int(checked_qty), int(customer_requested_quantity))
                elif checked_qty is not None:
                    demand_qty = int(checked_qty)
                elif customer_requested_quantity is not None:
                    demand_qty = int(customer_requested_quantity)
                else:
                    demand_qty = None

            if demand_qty is not None:
                true_shortfall = max(0, demand_qty - available_by_deadline)
                if true_shortfall == 0:
                    return {
                        "ordered": False,
                        "item_name": item_name,
                        "quantity": 0,
                        "cost": 0.0,
                        "new_stock": current,
                        "estimated_delivery_date": transit["available_from_date"],
                        "reason": "Skipped restock: sufficient stock already available for demand.",
                    }
                if order_qty < true_shortfall:
                    return {
                        "ordered": False,
                        "item_name": item_name,
                        "quantity": 0,
                        "cost": 0.0,
                        "new_stock": current,
                        "estimated_delivery_date": None,
                        "reason": (
                            f"Rejected restock: quantity ({order_qty}) is smaller than "
                            f"required shortfall ({true_shortfall})."
                        ),
                    }
                max_allowed = true_shortfall + max(0, min_level)
                order_qty = min(order_qty, max_allowed)
            elif available_by_deadline > 0:
                return {
                    "ordered": False,
                    "item_name": item_name,
                    "quantity": 0,
                    "cost": 0.0,
                    "new_stock": current,
                    "estimated_delivery_date": transit["available_from_date"],
                    "reason": (
                        "Rejected restock: customer_requested_quantity is required to "
                        "verify a shortfall when stock is already available."
                    ),
                }

            # 1. Deadline check with shortfall-only fallback
            estimated = backend.get_supplier_delivery_date(as_of_date, order_qty)
            if norm_deadline is not None and estimated > norm_deadline:
                if 0 < true_shortfall < order_qty:
                    fallback_est = backend.get_supplier_delivery_date(
                        as_of_date, true_shortfall
                    )
                    if fallback_est <= norm_deadline:
                        order_qty = true_shortfall
                        estimated = fallback_est
                    else:
                        return {
                            "ordered": False,
                            "item_name": item_name,
                            "quantity": order_qty,
                            "cost": 0.0,
                            "new_stock": current,
                            "estimated_delivery_date": fallback_est,
                            "reason": f"Restock delivery ({fallback_est}) misses deadline ({norm_deadline}).",
                        }
                else:
                    return {
                        "ordered": False,
                        "item_name": item_name,
                        "quantity": order_qty,
                        "cost": 0.0,
                        "new_stock": current,
                        "estimated_delivery_date": estimated,
                        "reason": f"Restock delivery ({estimated}) misses deadline ({norm_deadline}).",
                    }

        # 2. Cash affordability check with shortfall-only fallback
        unit_price = float(catalog[item_name]["unit_price"])
        total_cost = round(unit_price * order_qty, 2)
        available_cash = float(backend.get_cash_balance(as_of_date))
        if available_cash < total_cost:
            if 0 < true_shortfall < order_qty:
                fallback_cost = round(unit_price * true_shortfall, 2)
                fallback_est = backend.get_supplier_delivery_date(
                    as_of_date, true_shortfall
                )
                if available_cash >= fallback_cost and (
                    is_replenishment
                    or norm_deadline is None
                    or fallback_est <= norm_deadline
                ):
                    order_qty = true_shortfall
                    total_cost = fallback_cost
                    estimated = fallback_est
                else:
                    return {
                        "ordered": False,
                        "item_name": item_name,
                        "quantity": order_qty,
                        "cost": total_cost,
                        "new_stock": current,
                        "estimated_delivery_date": estimated,
                        "reason": "Insufficient company cash balance to place restock order.",
                    }
            else:
                return {
                    "ordered": False,
                    "item_name": item_name,
                    "quantity": order_qty,
                    "cost": total_cost,
                    "new_stock": current,
                    "estimated_delivery_date": estimated,
                    "reason": "Insufficient company cash balance to place restock order.",
                }

        backend.create_transaction(
            item_name, "stock_orders", order_qty, total_cost, as_of_date
        )
        ctx.deps.restocked_items[item_name] = order_qty
        ctx.deps.restock_receipts[item_name] = {
            "pre_restock_current_stock": current,
            "pre_restock_sales_total": get_cumulative_sales_units(
                backend.db_engine, item_name, as_of_date
            ),
            "pre_restock_pending_deliveries": list(transit["pending_deliveries"]),
            "pre_restock_available_by_deadline": available_by_deadline,
            "pre_restock_arrived_stock": transit["arrived_stock"],
            "quantity_ordered": order_qty,
            "arrival_date": estimated,
            "cost": total_cost,
            "is_replenishment": bool(is_replenishment),
        }
        new_stock_df = backend.get_stock_level(item_name, as_of_date)
        new_stock = (
            int(new_stock_df["current_stock"].iloc[0]) if not new_stock_df.empty else 0
        )
        return {
            "ordered": True,
            "item_name": item_name,
            "quantity": order_qty,
            "cost": total_cost,
            "new_stock": new_stock,
            "estimated_delivery_date": estimated,
            "is_replenishment": bool(is_replenishment),
            "reason": f"Restock order placed for {order_qty} units arriving {estimated}.",
        }


def validate_inventory_output(
    ctx: RunContext[OrderContext], output: InventoryAssessment
) -> InventoryAssessment:
    """Validate ``InventoryAssessment`` against catalog prices, tool checks, and stock."""
    backend = ctx.deps.backend
    catalog = backend.catalog_by_name
    as_of_date = _parse_date_or_retry(ctx.deps.request_date)
    effective_deadline = _resolve_effective_deadline(ctx, None)

    fulfillable_totals: Dict[str, int] = {}
    fulfillable_dates: Dict[str, List[Optional[str]]] = {}

    for line in output.items:
        if line.canonical_item_name is not None:
            if line.canonical_item_name not in catalog:
                raise ModelRetry(
                    f"Item '{line.canonical_item_name}' is not an exact catalog name. "
                    "Use an exact paper_supplies name or set canonical_item_name=None."
                )
            expected_price = float(catalog[line.canonical_item_name]["unit_price"])
            if (
                line.unit_price is None
                or not math.isfinite(line.unit_price)
                or abs(line.unit_price - expected_price) > 1e-6
            ):
                raise ModelRetry(
                    f"Unit price for '{line.canonical_item_name}' must be {expected_price:.2f}, "
                    f"not {line.unit_price}."
                )
            if (
                line.status not in {"ambiguous_unit", "needs_approval"}
                and line.canonical_item_name not in ctx.deps.checked_items
            ):
                raise ModelRetry(
                    f"You must call check_item_stock for '{line.canonical_item_name}' "
                    "before returning its inventory assessment."
                )
        elif line.status in {"in_stock", "restocked"}:
            raise ModelRetry(
                f"Line '{line.requested_text}' cannot have status '{line.status}' "
                "without a valid canonical_item_name."
            )

        if line.status in {"ambiguous_unit", "needs_approval"} and (
            line.restock_ordered or line.restock_qty != 0
        ):
            raise ModelRetry(
                f"Line '{line.requested_text}' with status='{line.status}' must not "
                "have restock_ordered=True or non-zero restock_qty."
            )

        if line.status == "restocked":
            if (
                not line.restock_ordered
                or line.canonical_item_name not in ctx.deps.restocked_items
                or line.restock_qty != ctx.deps.restocked_items[line.canonical_item_name]
                or line.restock_qty <= 0
            ):
                raise ModelRetry(
                    f"Line '{line.requested_text}' claims status='restocked', but "
                    "place_restock_order was not recorded with matching restock_qty."
                )
        elif line.restock_ordered:
            if (
                line.canonical_item_name is None
                or line.canonical_item_name not in ctx.deps.restocked_items
                or line.restock_qty != ctx.deps.restocked_items[line.canonical_item_name]
            ):
                raise ModelRetry(
                    f"Line '{line.requested_text}' claims restock_ordered=True, "
                    "but no matching restock order was placed via place_restock_order."
                )

        if line.status in {"in_stock", "restocked"} and line.canonical_item_name:
            name = line.canonical_item_name
            fulfillable_totals[name] = fulfillable_totals.get(name, 0) + int(
                line.quantity
            )
            fulfillable_dates.setdefault(name, []).append(line.estimated_delivery_date)

    # Verify aggregated canonical quantities and delivery dates using dated availability.
    for item_name, total_qty in fulfillable_totals.items():
        if item_name in ctx.deps.restock_receipts:
            available_for_request, earliest = evaluate_post_restock_availability(
                ctx.deps.restock_receipts[item_name],
                as_of_date,
                effective_deadline,
                needed_qty=total_qty,
            )
        else:
            info = get_in_transit_stock_info(
                backend, item_name, as_of_date, effective_deadline, needed_qty=total_qty
            )
            available_for_request = int(info["available_by_deadline"])
            earliest = info["earliest_fulfillment_date"]

        if available_for_request < total_qty:
            raise ModelRetry(
                f"Insufficient available stock for '{item_name}': requested total "
                f"{total_qty} units, but only {available_for_request} units "
                "are available by the deadline."
            )
        for promised in fulfillable_dates[item_name]:
            if not promised:
                raise ModelRetry(
                    f"Fulfillable line for '{item_name}' must include estimated_delivery_date."
                )
            promised_norm = _parse_date_or_retry(promised)
            if earliest is not None and promised_norm < earliest:
                raise ModelRetry(
                    f"Promised delivery date ({promised_norm}) for '{item_name}' is earlier "
                    f"than earliest fulfillment date ({earliest}) for {total_qty} units."
                )
            if effective_deadline is not None and promised_norm > effective_deadline:
                raise ModelRetry(
                    f"Promised delivery date ({promised_norm}) for '{item_name}' misses "
                    f"deadline ({effective_deadline})."
                )

    # Reconcile output against authoritative requested_quantities (and
    # ambiguous_unit_items / substitution_approval_items when separated).
    if ctx.deps.requested_quantities is not None:
        output_totals_by_item: Dict[str, int] = {}
        ambiguous_totals_by_item: Dict[str, int] = {}
        substitution_totals_by_item: Dict[str, int] = {}
        declined_statuses_by_item: Dict[str, str] = {}
        separate_ambiguous = ctx.deps.ambiguous_unit_items is not None
        separate_substitutions = ctx.deps.substitution_approval_items is not None
        for line in output.items:
            if line.canonical_item_name:
                if separate_ambiguous and line.status == "ambiguous_unit":
                    if line.canonical_item_name not in ctx.deps.ambiguous_unit_items:
                        raise ModelRetry(
                            f"Item '{line.canonical_item_name}' is not listed as an "
                            "ambiguous-unit item in the customer request."
                        )
                    ambiguous_totals_by_item[line.canonical_item_name] = (
                        ambiguous_totals_by_item.get(line.canonical_item_name, 0)
                        + int(line.quantity)
                    )
                    continue

                if separate_substitutions and line.status == "needs_approval":
                    if (
                        line.canonical_item_name
                        not in ctx.deps.substitution_approval_items
                    ):
                        raise ModelRetry(
                            f"Item '{line.canonical_item_name}' is not listed as a "
                            "substitution requiring customer approval."
                        )
                    substitution_totals_by_item[line.canonical_item_name] = (
                        substitution_totals_by_item.get(line.canonical_item_name, 0)
                        + int(line.quantity)
                    )
                    continue

                if line.canonical_item_name not in ctx.deps.requested_quantities:
                    if (
                        separate_ambiguous
                        and line.canonical_item_name in ctx.deps.ambiguous_unit_items
                    ):
                        raise ModelRetry(
                            f"Item '{line.canonical_item_name}' has an ambiguous packaging "
                            "unit and must be reported with status='ambiguous_unit'."
                        )
                    if (
                        separate_substitutions
                        and line.canonical_item_name
                        in ctx.deps.substitution_approval_items
                    ):
                        raise ModelRetry(
                            f"Item '{line.canonical_item_name}' requires customer approval "
                            "for a material substitute and must be reported with status='needs_approval'."
                        )
                    raise ModelRetry(
                        f"Item '{line.canonical_item_name}' is not in the authorized "
                        "customer request. Only requested canonical items may appear "
                        "(use canonical_item_name=None for rejected non-catalog items)."
                    )
                output_totals_by_item[line.canonical_item_name] = (
                    output_totals_by_item.get(line.canonical_item_name, 0)
                    + int(line.quantity)
                )
                if line.status in {"unavailable", "deadline_missed"}:
                    declined_statuses_by_item[line.canonical_item_name] = line.status

        if separate_ambiguous:
            for amb_item, amb_qty in ctx.deps.ambiguous_unit_items.items():
                got_amb = ambiguous_totals_by_item.get(amb_item, 0)
                if got_amb != int(amb_qty):
                    raise ModelRetry(
                        f"Ambiguous-unit item '{amb_item}' requires {int(amb_qty)} units "
                        f"with status='ambiguous_unit', but output accounted for {got_amb}."
                    )

        if separate_substitutions:
            for sub_item, sub_qty in ctx.deps.substitution_approval_items.items():
                got_sub = substitution_totals_by_item.get(sub_item, 0)
                if got_sub != int(sub_qty):
                    raise ModelRetry(
                        f"Substitution-approval item '{sub_item}' requires {int(sub_qty)} units "
                        f"with status='needs_approval', but output accounted for {got_sub}."
                    )

        for req_item, req_qty in ctx.deps.requested_quantities.items():
            got_qty = output_totals_by_item.get(req_item, 0)
            if got_qty != int(req_qty):
                raise ModelRetry(
                    f"Authoritative request requires {int(req_qty)} units of '{req_item}', "
                    f"but output accounted for {got_qty}. Do not omit or alter requested quantities."
                )
            if req_item in declined_statuses_by_item:
                if req_item in ctx.deps.restock_receipts:
                    avail, _ = evaluate_post_restock_availability(
                        ctx.deps.restock_receipts[req_item],
                        as_of_date,
                        effective_deadline,
                        needed_qty=int(req_qty),
                    )
                else:
                    avail = int(
                        get_in_transit_stock_info(
                            backend,
                            req_item,
                            as_of_date,
                            effective_deadline,
                            needed_qty=int(req_qty),
                        )["available_by_deadline"]
                    )
                if avail >= int(req_qty):
                    bad_status = declined_statuses_by_item[req_item]
                    raise ModelRetry(
                        f"'{req_item}' has {avail} units available for {int(req_qty)} requested "
                        f"and cannot be marked '{bad_status}'."
                    )

    expected_fulfillable = any(
        item.status in {"in_stock", "restocked"} for item in output.items
    )
    if output.has_fulfillable_items != expected_fulfillable:
        raise ModelRetry(
            f"has_fulfillable_items must be {expected_fulfillable} based on item statuses."
        )
    return output


def create_inventory_agent(
    model: OpenAIChatModel,
) -> Agent[OrderContext, InventoryAssessment]:
    """Build and return the configured Inventory Agent with validated tools."""
    agent = Agent(
        model,
        deps_type=OrderContext,
        output_type=InventoryAssessment,
        retries=3,
        system_prompt=INVENTORY_SYSTEM_PROMPT,
    )
    agent.tool(lookup_catalog_and_inventory)
    agent.tool(check_item_stock)
    agent.tool(estimate_restock_delivery)
    agent.tool(place_restock_order, sequential=True)
    agent.output_validator(validate_inventory_output)
    return agent
