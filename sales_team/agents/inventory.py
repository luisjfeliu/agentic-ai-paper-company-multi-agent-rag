"""Inventory Agent and tools for catalog lookup, stock checks, and restocking."""

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.catalog import (
    get_min_stock_level,
    normalize_date_str,
    resolve_catalog_item,
)
from sales_team.schemas import InventoryAssessment, OrderContext

INVENTORY_SYSTEM_PROMPT = """
You are the Inventory Agent for Munder Difflin / Beaver's Choice Paper Company.
Your sole responsibilities are catalog resolution, stock checks, supplier lead-time
estimation, and placing cash-checked supplier restock orders (stock_orders).

Follow this exact workflow for every request:
1. Call `lookup_catalog_and_inventory` with all customer-requested item phrases.
2. For each item where `matched` is False, do NOT substitute an unrelated product.
   Record `canonical_item_name=None`, `status="unavailable"`, `restock_ordered=False`,
   and copy the reason into `note`.
3. For each item where `matched` is True, call `check_item_stock` with the exact
   `item_name` from the catalog.
   - If the request specifies an ambiguous unit like "reams" or "packets" without
     a clear sheet count, note it clearly in `note` (and use `status="ambiguous_unit"`
     if the exact unit count cannot be fulfilled cleanly).
   - If `current_stock >= requested_quantity`:
     mark `status="in_stock"`, `restock_qty=0`, `restock_ordered=False`,
     `estimated_delivery_date=request_date`.
   - If `current_stock < requested_quantity`:
     compute `shortfall = requested_quantity - current_stock`.
     If `min_stock_level > 0`, you may add buffer to leave `min_stock_level` on hand
     after fulfillment (`order_qty = shortfall + min_stock_level`), otherwise
     (`min_stock_level == 0`, unseeded item) set `order_qty = shortfall`.
     Call `estimate_restock_delivery` with `order_qty` and the customer `deadline_date`.
     - If `meets_deadline` is True (or no deadline was specified):
       call `place_restock_order` with exact `item_name`, `order_qty`, and `deadline_date`.
       If `ordered` is True, mark `status="restocked"`, `restock_ordered=True`,
       `restock_qty=order_qty`, and record `estimated_delivery_date`.
       If `ordered` is False (e.g., insufficient cash), mark `status="unavailable"`
       with the reason in `note`.
     - If `meets_deadline` is False:
       do NOT call `place_restock_order`. Mark `status="deadline_missed"`,
       `restock_ordered=False`, `restock_qty=0`, and record `estimated_delivery_date`.
4. Set `has_fulfillable_items` to True only if at least one item has
   `status` in {"in_stock", "restocked"}.
5. Never expose internal cash balances inside customer-facing wording; report factual
   stock/restock details cleanly in `InventoryAssessment`.
6. Always use exact `paper_supplies` item names and `YYYY-MM-DD` date strings.
""".strip()


def lookup_catalog_and_inventory(
    ctx: RunContext[OrderContext], item_queries: List[str]
) -> Dict[str, Any]:
    """Resolve requested item phrases against ``paper_supplies`` and snapshot stock.

    Wraps starter helper ``get_all_inventory(as_of_date)``.
    """
    backend = ctx.deps.backend
    as_of_date = normalize_date_str(ctx.deps.request_date)
    matches = [resolve_catalog_item(q, backend.catalog_by_name) for q in item_queries]
    stock_snapshot = backend.get_all_inventory(as_of_date)
    return {
        "as_of_date": as_of_date,
        "catalog_matches": matches,
        "stock_map": {k: int(v) for k, v in stock_snapshot.items()},
    }


def check_item_stock(
    ctx: RunContext[OrderContext], item_name: str
) -> Dict[str, Any]:
    """Return exact stock level and ``min_stock_level`` for one catalog item.

    Wraps starter helper ``get_stock_level(item_name, as_of_date)``.
    """
    backend = ctx.deps.backend
    as_of_date = normalize_date_str(ctx.deps.request_date)
    if item_name not in backend.catalog_by_name:
        return {
            "item_name": item_name,
            "in_catalog": False,
            "as_of_date": as_of_date,
            "current_stock": 0,
            "min_stock_level": 0,
            "note": "Exact item name not found in paper_supplies catalog.",
        }
    stock_df = backend.get_stock_level(item_name, as_of_date)
    raw_stock = stock_df["current_stock"].iloc[0] if not stock_df.empty else 0
    current_stock = int(raw_stock) if not pd.isna(raw_stock) else 0
    min_level = get_min_stock_level(backend.db_engine, item_name)
    return {
        "item_name": item_name,
        "in_catalog": True,
        "as_of_date": as_of_date,
        "current_stock": current_stock,
        "min_stock_level": min_level,
        "below_min_stock": bool(min_level > 0 and current_stock < min_level),
    }


def estimate_restock_delivery(
    ctx: RunContext[OrderContext],
    quantity: int,
    deadline_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Estimate supplier arrival date and compare against the customer deadline.

    Wraps starter helper ``get_supplier_delivery_date(input_date_str, quantity)``.
    """
    backend = ctx.deps.backend
    as_of_date = normalize_date_str(ctx.deps.request_date)
    if quantity <= 0:
        return {
            "request_date": as_of_date,
            "quantity": int(quantity),
            "estimated_delivery_date": as_of_date,
            "lead_time_days": 0,
            "deadline_date": normalize_date_str(deadline_date) if deadline_date else None,
            "meets_deadline": True,
        }
    estimated = backend.get_supplier_delivery_date(as_of_date, int(quantity))
    lead_days = (
        datetime.strptime(estimated, "%Y-%m-%d")
        - datetime.strptime(as_of_date, "%Y-%m-%d")
    ).days
    norm_deadline = (
        normalize_date_str(deadline_date)
        if deadline_date
        else (
            normalize_date_str(ctx.deps.deadline_date)
            if ctx.deps.deadline_date
            else None
        )
    )
    meets = True if norm_deadline is None else (estimated <= norm_deadline)
    return {
        "request_date": as_of_date,
        "quantity": int(quantity),
        "estimated_delivery_date": estimated,
        "lead_time_days": int(lead_days),
        "deadline_date": norm_deadline,
        "meets_deadline": bool(meets),
    }


def place_restock_order(
    ctx: RunContext[OrderContext],
    item_name: str,
    quantity: int,
    deadline_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify deadline and cash balance, then record a ``stock_orders`` restock.

    Wraps starter helpers ``get_cash_balance(as_of_date)``,
    ``get_supplier_delivery_date(input_date_str, quantity)``, and
    ``create_transaction(item_name, "stock_orders", quantity, cost, date)``.
    """
    backend = ctx.deps.backend
    catalog = backend.catalog_by_name
    as_of_date = normalize_date_str(ctx.deps.request_date)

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
    if quantity <= 0:
        current = int(
            backend.get_stock_level(item_name, as_of_date)["current_stock"].iloc[0]
        )
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": 0.0,
            "new_stock": current,
            "estimated_delivery_date": None,
            "reason": "Rejected restock: quantity must be positive.",
        }
    if item_name in ctx.deps.restocked_items:
        current = int(
            backend.get_stock_level(item_name, as_of_date)["current_stock"].iloc[0]
        )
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

    estimated = backend.get_supplier_delivery_date(as_of_date, int(quantity))
    norm_deadline = (
        normalize_date_str(deadline_date)
        if deadline_date
        else (
            normalize_date_str(ctx.deps.deadline_date)
            if ctx.deps.deadline_date
            else None
        )
    )
    if norm_deadline is not None and estimated > norm_deadline:
        current = int(
            backend.get_stock_level(item_name, as_of_date)["current_stock"].iloc[0]
        )
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": 0.0,
            "new_stock": current,
            "estimated_delivery_date": estimated,
            "reason": f"Restock delivery ({estimated}) misses deadline ({norm_deadline}).",
        }

    unit_price = float(catalog[item_name]["unit_price"])
    total_cost = round(unit_price * int(quantity), 2)
    available_cash = float(backend.get_cash_balance(as_of_date))
    if available_cash < total_cost:
        current = int(
            backend.get_stock_level(item_name, as_of_date)["current_stock"].iloc[0]
        )
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": total_cost,
            "new_stock": current,
            "estimated_delivery_date": estimated,
            "reason": "Insufficient company cash balance to place restock order.",
        }

    backend.create_transaction(
        item_name, "stock_orders", int(quantity), total_cost, as_of_date
    )
    ctx.deps.restocked_items[item_name] = int(quantity)
    new_stock_df = backend.get_stock_level(item_name, as_of_date)
    new_stock = (
        int(new_stock_df["current_stock"].iloc[0]) if not new_stock_df.empty else 0
    )
    return {
        "ordered": True,
        "item_name": item_name,
        "quantity": int(quantity),
        "cost": total_cost,
        "new_stock": new_stock,
        "estimated_delivery_date": estimated,
        "reason": f"Restock order placed for {int(quantity)} units arriving {estimated}.",
    }


def create_inventory_agent(
    model: OpenAIChatModel,
) -> Agent[OrderContext, InventoryAssessment]:
    """Build and return the configured Inventory Agent with all 4 tools."""
    agent = Agent(
        model,
        deps_type=OrderContext,
        output_type=InventoryAssessment,
        system_prompt=INVENTORY_SYSTEM_PROMPT,
    )
    agent.tool(lookup_catalog_and_inventory)
    agent.tool(check_item_stock)
    agent.tool(estimate_restock_delivery)
    agent.tool(place_restock_order)
    return agent
