"""Quoting Agent and tools for quote history lookup and deterministic pricing."""

import math
import re
from typing import Any, Dict, List, Tuple

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.catalog import find_canonical_name
from sales_team.schemas import OrderContext, QuoteInputItem, QuoteProposal

# Generic filler words excluded when splitting multi-word phrases for history fallback.
_STOPWORDS = {
    "a",
    "an",
    "and",
    "for",
    "in",
    "of",
    "on",
    "or",
    "paper",
    "sheet",
    "sheets",
    "the",
    "to",
    "with",
}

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
4. Provide a clear, friendly, customer-safe `discount_rationale` explaining the
   bulk discount tier and any separate whole-dollar rounding savings (or why
   standard pricing applies), plus a brief `historical_reference_note`.
5. Never reveal internal cash balance, supplier costs, profit margins, raw DB
   errors, or malformed historical records ("Error parsing response.").
""".strip()


def is_historical_scale_outlier(total_amount: float, explanation: str) -> bool:
    """Flag historical quotes whose ``total_amount`` appears skewed by 100x scaling.

    Quotes whose text explicitly states a dollar amount matching ``total_amount``
    are treated as valid (avoiding false positives on legitimate large orders).
    """
    if total_amount < 1000:
        return False
    dollar_values: List[float] = []
    for raw in re.findall(r"\$([0-9,]+(?:\.[0-9]+)?)", explanation or ""):
        try:
            dollar_values.append(float(raw.replace(",", "")))
        except ValueError:
            continue

    # If the explanation explicitly states this exact total, it is not a scaling error.
    for val in dollar_values:
        if abs(total_amount - val) <= max(2.0, total_amount * 0.02):
            return False

    # Flag clear 100x / cents-scale mismatches.
    for val in dollar_values:
        if val >= 10 and abs(total_amount - val * 100) < 150:
            return True

    return total_amount > 10000


def select_discount_tier(total_units: int, subtotal: float) -> Tuple[float, str]:
    """Return ``(discount_pct, tier_label)`` from profit-conscious bulk tiers.

    Kept modest (max 10%) because the starter dataset uses a single price column
    for both procurement cost and catalog list price (trade-off documented in S09).
    """
    if total_units >= 5000 or subtotal >= 1000.0:
        return 10.0, "Large Bulk (10%)"
    if total_units >= 1000 or subtotal >= 250.0:
        return 8.0, "Medium Bulk (8%)"
    if total_units >= 500 or subtotal >= 100.0:
        return 5.0, "Small Bulk (5%)"
    return 0.0, "Standard (0%)"


def _expand_fallback_keywords(terms: List[str]) -> List[str]:
    """Split multi-word phrases into distinct meaningful fallback keywords."""
    expanded: List[str] = []
    seen = set()
    for phrase in terms:
        for word in re.findall(r"[a-zA-Z0-9]+", phrase.lower()):
            if len(word) < 3 or word in _STOPWORDS or word in seen:
                continue
            seen.add(word)
            expanded.append(word)
    return expanded


def find_historical_quotes(
    ctx: RunContext[OrderContext],
    search_terms: List[str],
    limit: int = 5,
) -> Dict[str, Any]:
    """Search historical quotes using concise keywords, filtering malformed rows.

    Wraps starter helper ``search_quote_history(search_terms, limit=...)``.
    Filters out ``total_amount <= 0`` or ``"Error parsing response"`` entries,
    falls back from multi-term SQL ``AND`` or multi-word phrases to individual
    keywords when needed, and flags likely 100x cents-scale outliers.
    """
    backend = ctx.deps.backend
    ctx.deps.historical_quotes_checked = True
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

    if not matches and cleaned_terms:
        fallback_terms = _expand_fallback_keywords(cleaned_terms)
        if fallback_terms:
            used_fallback = True
            seen_keys = set()
            for term in fallback_terms:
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
        result = {
            "items": [],
            "subtotal": 0.0,
            "discount_pct": 0.0,
            "discount_amount": 0.0,
            "tier_discount_amount": 0.0,
            "rounding_savings": 0.0,
            "final_total": 0.0,
            "tier_label": "Standard (0%)",
            "discount_rationale": "No valid catalog items were available to quote.",
            "rejected_items": rejected_items,
        }
        ctx.deps.last_quote_calculation = result
        return result

    tier_discount_amount = round(subtotal * (discount_pct / 100.0), 2)
    raw_discounted = round(subtotal - tier_discount_amount, 2)
    if discount_pct > 0.0 and raw_discounted >= 50.0:
        final_total = float(int(raw_discounted))
        rounding_savings = round(raw_discounted - final_total, 2)
    else:
        final_total = raw_discounted
        rounding_savings = 0.0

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
        if rounding_savings > 0.0:
            rationale = (
                f"Applied our {tier_label} volume discount based on your order "
                f"({total_units:,} total units, ${subtotal:.2f} subtotal): "
                f"${tier_discount_amount:.2f} bulk discount plus an extra "
                f"${rounding_savings:.2f} friendly whole-dollar rounding adjustment, "
                f"saving ${discount_amount:.2f} total."
            )
        else:
            rationale = (
                f"Applied our {tier_label} volume discount based on your order "
                f"({total_units:,} total units, ${subtotal:.2f} subtotal), "
                f"saving you ${discount_amount:.2f} off standard catalog pricing."
            )
    else:
        rationale = (
            f"Standard catalog pricing applies ({total_units:,} total units, "
            f"${subtotal:.2f} subtotal). Orders of 500+ units or $100.00+ qualify "
            "for bulk discounts starting at 5%."
        )

    result = {
        "items": allocated_items,
        "subtotal": subtotal,
        "discount_pct": discount_pct,
        "discount_amount": discount_amount,
        "tier_discount_amount": tier_discount_amount,
        "rounding_savings": rounding_savings,
        "final_total": final_total,
        "tier_label": tier_label,
        "discount_rationale": rationale,
        "rejected_items": rejected_items,
    }
    ctx.deps.last_quote_calculation = result
    return result


def validate_quote_output(
    ctx: RunContext[OrderContext], output: QuoteProposal
) -> QuoteProposal:
    """Ensure ``QuoteProposal`` ran history + calculator tools and matches exact math."""
    if not ctx.deps.historical_quotes_checked:
        raise ModelRetry(
            "You must call find_historical_quotes before returning a QuoteProposal."
        )
    calc = ctx.deps.last_quote_calculation
    if calc is None:
        raise ModelRetry(
            "You must call calculate_itemized_quote before returning a QuoteProposal."
        )

    if not all(
        math.isfinite(v)
        for v in (
            output.subtotal,
            output.discount_pct,
            output.discount_amount,
            output.final_total,
        )
    ):
        raise ModelRetry("Quote totals must be finite numbers.")

    if (
        abs(output.subtotal - calc["subtotal"]) > 1e-6
        or abs(output.discount_pct - calc["discount_pct"]) > 1e-6
        or abs(output.discount_amount - calc["discount_amount"]) > 1e-6
        or abs(output.final_total - calc["final_total"]) > 1e-6
    ):
        raise ModelRetry(
            "Numeric fields must match calculate_itemized_quote verbatim: "
            f"subtotal={calc['subtotal']}, discount_pct={calc['discount_pct']}, "
            f"discount_amount={calc['discount_amount']}, final_total={calc['final_total']}."
        )

    if len(output.items) != len(calc["items"]):
        raise ModelRetry(
            f"Expected {len(calc['items'])} line items matching calculate_itemized_quote, "
            f"got {len(output.items)}."
        )

    for got, exp in zip(output.items, calc["items"]):
        if (
            got.item_name != exp["item_name"]
            or got.quantity != exp["quantity"]
            or abs(got.unit_price - exp["unit_price"]) > 1e-6
            or abs(got.line_subtotal - exp["line_subtotal"]) > 1e-6
            or abs(got.discounted_line_total - exp["discounted_line_total"]) > 1e-6
        ):
            raise ModelRetry(
                f"Line item mismatch for '{exp['item_name']}'. Copy all line item fields "
                "verbatim from calculate_itemized_quote."
            )

    # Always reject duplicate canonical item lines regardless of approval context.
    quoted_map: Dict[str, int] = {}
    for item in output.items:
        if item.item_name in quoted_map:
            raise ModelRetry(
                f"Duplicate canonical item line '{item.item_name}' is not allowed in "
                "QuoteProposal; combine quantities per SKU."
            )
        quoted_map[item.item_name] = int(item.quantity)

    # Distinguish None (uninitialized direct call) from {} (explicitly empty approval).
    if ctx.deps.approved_quote_quantities is not None:
        if quoted_map != {
            k: int(v) for k, v in ctx.deps.approved_quote_quantities.items()
        }:
            raise ModelRetry(
                "Quoted items and quantities must match approved fulfillment quantities: "
                f"{dict(ctx.deps.approved_quote_quantities)}."
            )

    return output


def create_quoting_agent(
    model: OpenAIChatModel,
) -> Agent[OrderContext, QuoteProposal]:
    """Build and return the configured Quoting Agent with validated tools."""
    agent = Agent(
        model,
        deps_type=OrderContext,
        output_type=QuoteProposal,
        retries=3,
        system_prompt=QUOTING_SYSTEM_PROMPT,
    )
    agent.tool(find_historical_quotes)
    agent.tool(calculate_itemized_quote)
    agent.output_validator(validate_quote_output)
    return agent
