"""Inventory Agent and tools for catalog lookup, stock checks, and restocking."""

from datetime import datetime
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
   If `duplicate_canonical_items` is non-empty, combine the quantities for lines
   that resolve to the same catalog item before checking stock or restocking.
2. For each item where `matched` is False, do NOT substitute an unrelated product.
   Record `canonical_item_name=None`, `status="unavailable"`, `restock_ordered=False`,
   and copy the reason into `note`.
3. For each item where `matched` is True:
   - If `ambiguous_unit` is True (e.g., "reams", "packets", "boxes"), flag it with
     `status="ambiguous_unit"`, explain the unit clarification needed in `note`,
     and do NOT place a restock order for an ambiguous unit quantity.
   - Otherwise, call `check_item_stock` with the exact `item_name` from the catalog.
     Use `available_by_deadline` (not raw `current_stock` alone!) to verify whether
     existing arrived stock plus incoming restocks arriving on or before the
     deadline can cover the requested quantity.
   - If `available_by_deadline >= requested_quantity`:
     mark `status="in_stock"`, `restock_qty=0`, `restock_ordered=False`, and set
     `estimated_delivery_date` to `available_from_date` (usually `request_date`).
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
       required_shortfall=shortfall)`.
       If `ordered` is True, mark `status="restocked"`, `restock_ordered=True`,
       `restock_qty=<actual quantity ordered>`, and record `estimated_delivery_date`.
       If `ordered` is False (e.g., insufficient cash), mark `status="unavailable"`
       with the reason in `note`.
     - If `meets_deadline` is False:
       do NOT call `place_restock_order`. Mark `status="deadline_missed"`,
       `restock_ordered=False`, `restock_qty=0`, and record `estimated_delivery_date`.
4. Copy exact catalog `unit_price` values from tool output. Never invent SKUs or
   prices, and never set `restock_ordered=True` unless `place_restock_order`
   returned `ordered=True`.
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
) -> Dict[str, Any]:
    """Compute arrived vs. in-transit stock using recorded ``stock_orders`` dates.

    Initial seeded stock (dated ``2025-01-01``) is treated as already on hand.
    Subsequent ``stock_orders`` have their arrival date computed via
    ``get_supplier_delivery_date(transaction_date, units)`` so later requests
    never promise goods before they arrive.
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
    arriving_by_deadline = 0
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
            if deadline_date is None or arrival_date <= deadline_date:
                arriving_by_deadline += qty

    arrived_stock = max(0, current_stock - in_transit_stock)
    available_by_deadline = arrived_stock + arriving_by_deadline

    if arrived_stock > 0 or not pending_deliveries:
        available_from_date = as_of_date
    else:
        available_from_date = min(d["arrival_date"] for d in pending_deliveries)

    return {
        "current_stock": current_stock,
        "arrived_stock": arrived_stock,
        "in_transit_stock": in_transit_stock,
        "pending_deliveries": pending_deliveries,
        "available_by_deadline": available_by_deadline,
        "available_from_date": available_from_date,
    }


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
    ctx: RunContext[OrderContext], item_name: str
) -> Dict[str, Any]:
    """Return exact stock, in-transit breakdown, and ``min_stock_level`` for one item.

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
            "available_from_date": as_of_date,
            "pending_deliveries": [],
            "min_stock_level": 0,
            "below_min_stock": False,
            "note": "Exact item name not found in paper_supplies catalog.",
        }

    transit = get_in_transit_stock_info(
        backend, item_name, as_of_date, effective_deadline
    )
    min_level = get_min_stock_level(backend.db_engine, item_name)
    result = {
        "item_name": item_name,
        "in_catalog": True,
        "as_of_date": as_of_date,
        "deadline_date": effective_deadline,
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
    required_shortfall: Optional[int] = None,
    is_replenishment: bool = False,
) -> Dict[str, Any]:
    """Verify deadline, need, and cash balance, then record a ``stock_orders`` restock.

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
        stock_df = backend.get_stock_level(item_name, as_of_date)
        raw_stock = stock_df["current_stock"].iloc[0] if not stock_df.empty else 0
        current = int(raw_stock) if not pd.isna(raw_stock) else 0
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
            estimated = backend.get_supplier_delivery_date(as_of_date, order_qty)
        else:
            # Guard against unnecessary restocks when stock is already ample.
            if required_shortfall is not None and int(required_shortfall) <= 0:
                return {
                    "ordered": False,
                    "item_name": item_name,
                    "quantity": 0,
                    "cost": 0.0,
                    "new_stock": current,
                    "estimated_delivery_date": as_of_date,
                    "reason": "Skipped restock: required shortfall is zero (stock covers order).",
                }
            if required_shortfall is None and min_level > 0 and current >= min_level + order_qty:
                return {
                    "ordered": False,
                    "item_name": item_name,
                    "quantity": 0,
                    "cost": 0.0,
                    "new_stock": current,
                    "estimated_delivery_date": as_of_date,
                    "reason": "Skipped restock: existing stock already exceeds order and minimum threshold.",
                }

            # Enforce upper bound on buffered orders when required_shortfall is given.
            if required_shortfall is not None:
                req_sf = int(required_shortfall)
                max_allowed = req_sf + max(0, min_level)
                if order_qty > max_allowed:
                    order_qty = max_allowed

            estimated = backend.get_supplier_delivery_date(as_of_date, order_qty)
            if norm_deadline is not None and estimated > norm_deadline:
                # Fallback: retry with required shortfall only (no buffer) if it fits the deadline.
                if required_shortfall is not None and 0 < int(required_shortfall) < order_qty:
                    fallback_qty = int(required_shortfall)
                    fallback_est = backend.get_supplier_delivery_date(
                        as_of_date, fallback_qty
                    )
                    if fallback_est <= norm_deadline:
                        order_qty = fallback_qty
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

        unit_price = float(catalog[item_name]["unit_price"])
        total_cost = round(unit_price * order_qty, 2)
        available_cash = float(backend.get_cash_balance(as_of_date))
        if available_cash < total_cost:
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
    """Ensure ``InventoryAssessment`` matches catalog prices and real restock calls."""
    catalog = ctx.deps.backend.catalog_by_name
    for line in output.items:
        if line.canonical_item_name is not None:
            if line.canonical_item_name not in catalog:
                raise ModelRetry(
                    f"Item '{line.canonical_item_name}' is not an exact catalog name. "
                    "Use an exact paper_supplies name or set canonical_item_name=None."
                )
            expected_price = float(catalog[line.canonical_item_name]["unit_price"])
            if line.unit_price is None or abs(line.unit_price - expected_price) > 1e-6:
                raise ModelRetry(
                    f"Unit price for '{line.canonical_item_name}' must be {expected_price:.2f}, "
                    f"not {line.unit_price}."
                )
        elif line.status in {"in_stock", "restocked"}:
            raise ModelRetry(
                f"Line '{line.requested_text}' cannot have status '{line.status}' "
                "without a valid canonical_item_name."
            )

        if line.restock_ordered:
            if (
                line.canonical_item_name is None
                or line.canonical_item_name not in ctx.deps.restocked_items
            ):
                raise ModelRetry(
                    f"Line '{line.requested_text}' claims restock_ordered=True, "
                    "but no restock order was placed for it via place_restock_order."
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
        system_prompt=INVENTORY_SYSTEM_PROMPT,
    )
    agent.tool(lookup_catalog_and_inventory)
    agent.tool(check_item_stock)
    agent.tool(estimate_restock_delivery)
    agent.tool(place_restock_order, sequential=True)
    agent.output_validator(validate_inventory_output)
    return agent
