"""Quoting Agent and tools for quote history lookup and deterministic pricing."""

import re
from typing import Any, Dict, List, Tuple

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.catalog import find_canonical_name
from sales_team.schemas import OrderContext, QuoteInputItem, QuoteProposal

QUOTING_SYSTEM_PROMPT = """
You are the Quoting Agent for Munder Difflin / Beaver's Choice Paper Company.
Your sole responsibilities are consulting historical quote data and generating
accurate, competitive, catalog-grounded itemized quotes with transparent bulk
discount rationale.

Follow this exact workflow for every request:
1. Call `find_historical_quotes` using 1-2 short single-word keywords (e.g., an
   item type like "cardstock" or "glossy", or an event type like "ceremony").
   Use valid historical matches only for discount/tone context. Ignore any row
   marked `scale_outlier=True` and NEVER copy raw historical totals as prices.
2. Call `calculate_itemized_quote` with the exact canonical `paper_supplies`
   `item_name` values and positive quantities for fulfillable items only.
3. Copy EVERY numeric field (`items`, `subtotal`, `discount_pct`, `discount_amount`,
   `final_total`) verbatim from `calculate_itemized_quote` into your
   `QuoteProposal`. Do NOT recompute, round, or alter any number yourself.
4. Provide a clear, friendly, customer-safe `discount_rationale` explaining why
   the bulk discount tier applied (or why standard pricing applies), plus a brief
   `historical_reference_note` summarizing relevant past quote context (mention
   if historical outliers were ignored or no matches were found).
5. Never reveal internal cash balance, supplier costs, profit margins, raw DB
   errors, or malformed historical records ("Error parsing response.").
""".strip()


def is_historical_scale_outlier(total_amount: float, explanation: str) -> bool:
    """Flag historical quotes whose ``total_amount`` appears skewed by 100x scaling."""
    if total_amount < 1000:
        return False
    dollar_matches = re.findall(r"\$([0-9,]+(?:\.[0-9]+)?)", explanation or "")
    for raw in dollar_matches:
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if val >= 10 and abs(total_amount - val * 100) < 150:
            return True
    return total_amount > 5000


def select_discount_tier(total_units: int, subtotal: float) -> Tuple[float, str]:
    """Return ``(discount_pct, tier_label)`` from deterministic bulk tiers."""
    if total_units >= 5000 or subtotal >= 1000.0:
        return 15.0, "Large Bulk (15%)"
    if total_units >= 1000 or subtotal >= 250.0:
        return 10.0, "Medium Bulk (10%)"
    if total_units >= 500 or subtotal >= 100.0:
        return 5.0, "Small Bulk (5%)"
    return 0.0, "Standard (0%)"


def find_historical_quotes(
    ctx: RunContext[OrderContext],
    search_terms: List[str],
    limit: int = 5,
) -> Dict[str, Any]:
    """Search historical quotes using concise keywords, filtering malformed rows.

    Wraps starter helper ``search_quote_history(search_terms, limit=...)``.
    Filters out ``total_amount <= 0`` or ``"Error parsing response"`` entries,
    falls back from multi-term SQL ``AND`` queries to individual keywords when
    needed, and flags likely 100x cents-scale outliers.
    """
    backend = ctx.deps.backend
    cleaned_terms = [t.strip() for t in search_terms if t and t.strip()]
    fetch_limit = max(int(limit) * 3, 15)

    def _collect_valid(terms: List[str]) -> List[Dict[str, Any]]:
        rows = backend.search_quote_history(terms, limit=fetch_limit)
        out: List[Dict[str, Any]] = []
        for row in rows:
            amount = row.get("total_amount")
            explanation = str(row.get("quote_explanation") or "")
            if amount is None:
                continue
            try:
                amount_f = float(amount)
            except (TypeError, ValueError):
                continue
            if amount_f <= 0 or "error parsing response" in explanation.lower():
                continue
            out.append(
                {
                    "total_amount": round(amount_f, 2),
                    "quote_explanation": explanation[:300],
                    "job_type": row.get("job_type", ""),
                    "order_size": row.get("order_size", ""),
                    "event_type": row.get("event_type", ""),
                    "scale_outlier": is_historical_scale_outlier(
                        amount_f, explanation
                    ),
                }
            )
        return out

    used_fallback = False
    matches = _collect_valid(cleaned_terms) if cleaned_terms else _collect_valid([])

    if not matches and len(cleaned_terms) > 1:
        used_fallback = True
        seen_keys = set()
        for term in cleaned_terms:
            for item in _collect_valid([term]):
                dedup_key = (item["total_amount"], item["quote_explanation"][:80])
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    matches.append(item)
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                break

    trimmed = matches[: max(1, int(limit))]
    outlier_count = sum(1 for m in trimmed if m["scale_outlier"])
    return {
        "search_terms": cleaned_terms,
        "used_keyword_fallback": used_fallback,
        "match_count": len(trimmed),
        "outlier_count": outlier_count,
        "matches": trimmed,
    }


def calculate_itemized_quote(
    ctx: RunContext[OrderContext],
    line_items: List[QuoteInputItem],
) -> Dict[str, Any]:
    """Compute a deterministic catalog-grounded quote with tiered bulk discounts.

    Uses exact ``paper_supplies`` unit prices (with case-insensitive canonical
    key lookup) and allocates discounts across line items so that
    ``sum(discounted_line_total) == final_total == subtotal - discount_amount``
    holds to the exact cent.
    """
    catalog = ctx.deps.backend.catalog_by_name
    valid_lines: List[Dict[str, Any]] = []
    rejected_items: List[Dict[str, Any]] = []
    total_units = 0
    subtotal = 0.0

    for entry in line_items:
        canonical_name = find_canonical_name(entry.item_name, catalog)
        if canonical_name is None:
            rejected_items.append(
                {
                    "item_name": entry.item_name,
                    "quantity": int(entry.quantity),
                    "reason": "Item is not in the paper_supplies catalog.",
                }
            )
            continue
        if entry.quantity <= 0:
            rejected_items.append(
                {
                    "item_name": canonical_name,
                    "quantity": int(entry.quantity),
                    "reason": "Quantity must be positive.",
                }
            )
            continue

        unit_price = float(catalog[canonical_name]["unit_price"])
        line_sub = round(unit_price * int(entry.quantity), 2)
        total_units += int(entry.quantity)
        subtotal += line_sub
        valid_lines.append(
            {
                "item_name": canonical_name,
                "quantity": int(entry.quantity),
                "unit_price": unit_price,
                "line_subtotal": line_sub,
            }
        )

    subtotal = round(subtotal, 2)
    discount_pct, tier_label = select_discount_tier(total_units, subtotal)

    if not valid_lines:
        return {
            "items": [],
            "subtotal": 0.0,
            "discount_pct": 0.0,
            "discount_amount": 0.0,
            "final_total": 0.0,
            "tier_label": "Standard (0%)",
            "discount_rationale": "No valid catalog items were available to quote.",
            "rejected_items": rejected_items,
        }

    raw_discounted = round(subtotal * (1.0 - discount_pct / 100.0), 2)
    if discount_pct > 0.0 and raw_discounted >= 20.0:
        final_total = float(int(raw_discounted))
        rounding_applied = raw_discounted != final_total
    else:
        final_total = raw_discounted
        rounding_applied = False

    discount_amount = round(subtotal - final_total, 2)

    # Allocate discounted totals proportionally and put any 1-cent residual on the largest line.
    allocated_items: List[Dict[str, Any]] = []
    if subtotal > 0:
        factor = final_total / subtotal
        running = 0.0
        for line in valid_lines:
            disc_line = round(line["line_subtotal"] * factor, 2)
            running += disc_line
            allocated_items.append({**line, "discounted_line_total": disc_line})
        residual = round(final_total - running, 2)
        if residual != 0.0:
            largest_idx = max(
                range(len(allocated_items)),
                key=lambda i: allocated_items[i]["line_subtotal"],
            )
            allocated_items[largest_idx]["discounted_line_total"] = round(
                allocated_items[largest_idx]["discounted_line_total"] + residual, 2
            )
    else:
        for line in valid_lines:
            allocated_items.append({**line, "discounted_line_total": 0.0})

    if discount_pct > 0.0:
        rounding_note = (
            " with friendly whole-dollar rounding down" if rounding_applied else ""
        )
        rationale = (
            f"Applied our {tier_label} discount based on your order volume "
            f"({total_units:,} total units, ${subtotal:.2f} subtotal){rounding_note}, "
            f"saving you ${discount_amount:.2f} off standard catalog pricing."
        )
    else:
        rationale = (
            f"Standard catalog pricing applies ({total_units:,} total units, "
            f"${subtotal:.2f} subtotal). Orders of 500+ units or $100.00+ qualify "
            "for bulk discounts starting at 5%."
        )

    return {
        "items": allocated_items,
        "subtotal": subtotal,
        "discount_pct": discount_pct,
        "discount_amount": discount_amount,
        "final_total": final_total,
        "tier_label": tier_label,
        "discount_rationale": rationale,
        "rejected_items": rejected_items,
    }


def create_quoting_agent(
    model: OpenAIChatModel,
) -> Agent[OrderContext, QuoteProposal]:
    """Build and return the configured Quoting Agent with both quoting tools."""
    agent = Agent(
        model,
        deps_type=OrderContext,
        output_type=QuoteProposal,
        system_prompt=QUOTING_SYSTEM_PROMPT,
    )
    agent.tool(find_historical_quotes)
    agent.tool(calculate_itemized_quote)
    return agent
