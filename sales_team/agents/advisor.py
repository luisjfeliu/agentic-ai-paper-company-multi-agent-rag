"""Stand Out S13 Business Advisor Agent (Agent #5 of 5) — read-only analytics."""

import json
import math
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from sales_team.agents.sales import compute_full_inventory_value
from sales_team.catalog import normalize_date_str
from sales_team.schemas import (
    AdvisorContext,
    BusinessAdvisoryReport,
    OperationalRecommendation,
    PaperCompanyBackend,
)

ADVISOR_SYSTEM_PROMPT = """
You are the proactive Business Advisor Agent (Agent #5) for Beaver's Choice Paper
Company (Munder Difflin). Your role is strictly READ-ONLY operational analysis —
never modify inventory, pricing, or transactions.

Workflow:
1. Call `analyze_financial_and_inventory_state` FIRST to inspect cash balance,
   full 46-SKU inventory value, total assets, and low/depleted stock items.
2. Call `analyze_transactions_and_unfulfilled_demand` SECOND to inspect SKU-level
   revenue, procurement cost, discounts/margins, and quantified unfulfilled demand
   (deadline missed, non-catalog unavailable, ambiguous packaging units, and
   material substitutions awaiting approval).
3. Return a `BusinessAdvisoryReport` with at least 3 distinct, concrete,
   data-grounded `OperationalRecommendation` entries. Every `evidence` field MUST
   cite real SKU names, dollar amounts, unit counts, or request counts from tool
   outputs — avoid generic boilerplate.
   When citing unfulfilled SKUs, take unit and request counts strictly per category
   from `unfulfilled_by_category` (never combine `needs approval` or `ambiguous unit`
   lines into `deadline missed`).
4. Copy `as_of_date` and ALL required `key_metrics` fields verbatim from tool
   results: `cash_balance`, `full_inventory_value`, `full_total_assets`,
   `real_sales_rows`, `real_sales_units`, `real_sales_revenue`,
   `total_discounts_given`, `post_seed_restock_rows`, `post_seed_restock_cost`,
   `total_requests_analyzed`, `total_unfulfilled_lines`, and
   `unfulfilled_line_counts`.
""".strip()


def analyze_financial_and_inventory_state(
    ctx: RunContext[AdvisorContext],
) -> Dict[str, Any]:
    """Read-only financial & 46-SKU inventory snapshot wrapping starter helpers.

    Wraps ``get_cash_balance(as_of_date)``, ``generate_financial_report(as_of_date)``,
    and ``get_all_inventory(as_of_date)``.
    """
    backend = ctx.deps.backend
    as_of_date = normalize_date_str(ctx.deps.as_of_date)
    cash_balance = round(float(backend.get_cash_balance(as_of_date)), 2)
    starter_report = backend.generate_financial_report(as_of_date)
    seeded_names = {
        row["item_name"] for row in starter_report.get("inventory_summary", [])
    }
    full_inv_value, unseeded_inv_value = compute_full_inventory_value(
        backend, as_of_date, seeded_names=seeded_names
    )
    all_stock = backend.get_all_inventory(as_of_date)

    inv_df = pd.read_sql(
        "SELECT item_name, min_stock_level FROM inventory", backend.db_engine
    )
    min_levels = {
        str(r["item_name"]): int(r["min_stock_level"])
        for _, r in inv_df.iterrows()
        if not pd.isna(r["min_stock_level"])
    }
    low_or_depleted = []
    for name, min_lvl in sorted(min_levels.items()):
        qty = int(all_stock.get(name, 0))
        if qty <= min_lvl:
            low_or_depleted.append(
                {"item_name": name, "current_stock": qty, "min_stock_level": min_lvl}
            )

    snapshot = {
        "as_of_date": as_of_date,
        "cash_balance": cash_balance,
        "starter_inventory_value": round(
            float(starter_report.get("inventory_value", 0.0)), 2
        ),
        "full_inventory_value": full_inv_value,
        "unseeded_inventory_value": unseeded_inv_value,
        "full_total_assets": round(cash_balance + full_inv_value, 2),
        "asset_change_vs_initial_50k": round(cash_balance + full_inv_value - 50000.0, 2),
        "low_or_depleted_seeded_items": low_or_depleted,
        "low_or_depleted_count": len(low_or_depleted),
        "positive_stock_sku_count": sum(1 for v in all_stock.values() if v > 0),
    }
    ctx.deps.financial_snapshot = snapshot
    ctx.deps.financials_checked = True
    return snapshot


def _parse_unfulfilled_demand(
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Quantify statuses and unfulfilled lines grouped by category AND SKU."""
    status_counts: Dict[str, int] = {}
    categories = ("deadline missed", "unavailable", "ambiguous unit", "needs approval")
    category_counts: Dict[str, int] = {cat: 0 for cat in categories}
    by_cat_item: Dict[str, Dict[str, Dict[str, int]]] = {cat: {} for cat in categories}
    total_charged = 0.0
    for row in results:
        resp = str(row.get("response", ""))
        sm = re.search(r"Order Status:\s*(.+)", resp)
        if sm:
            st = sm.group(1).strip()
            status_counts[st] = status_counts.get(st, 0) + 1
        tm = re.search(r"Total charged:\s*\$([0-9,]+\.[0-9]{2})", resp)
        if tm:
            total_charged += float(tm.group(1).replace(",", ""))
        for m in re.finditer(
            r"^- ([0-9]+) x (.+?)\s*\((deadline missed|unavailable|ambiguous unit|needs approval)\):",
            resp,
            flags=re.MULTILINE,
        ):
            qty = int(m.group(1))
            label = m.group(2).strip()
            cat = m.group(3).strip()
            category_counts[cat] = category_counts.get(cat, 0) + 1
            entry = by_cat_item[cat].setdefault(label, {"requests": 0, "units": 0})
            entry["requests"] += 1
            entry["units"] += qty

    unfulfilled_by_category: Dict[str, List[Dict[str, Any]]] = {
        cat: sorted(
            (
                {"item": item, "requests": v["requests"], "units": v["units"]}
                for item, v in by_cat_item[cat].items()
            ),
            key=lambda x: (-x["units"], -x["requests"], x["item"]),
        )
        for cat in categories
    }
    top_by_cat_and_sku = sorted(
        (
            {
                "category": cat,
                "item": item,
                "requests": v["requests"],
                "units": v["units"],
            }
            for cat in categories
            for item, v in by_cat_item[cat].items()
        ),
        key=lambda x: (-x["units"], -x["requests"], x["category"], x["item"]),
    )[:12]

    return {
        "total_requests_analyzed": len(results),
        "status_counts": status_counts,
        "total_charged_in_results": round(total_charged, 2),
        "total_unfulfilled_lines": sum(category_counts.values()),
        "unfulfilled_line_counts": category_counts,
        "unfulfilled_by_category": unfulfilled_by_category,
        "top_unfulfilled_by_category_and_sku": top_by_cat_and_sku,
    }


def _expected_key_metrics(
    fin: Dict[str, Any], tx: Dict[str, Any]
) -> Dict[str, Any]:
    """Return canonical required ``key_metrics`` derived strictly from tool snapshots."""
    demand = tx.get("unfulfilled_demand", {})
    counts = dict(demand.get("unfulfilled_line_counts", {}))
    return {
        "cash_balance": fin.get("cash_balance"),
        "full_inventory_value": fin.get("full_inventory_value"),
        "full_total_assets": fin.get("full_total_assets"),
        "real_sales_rows": tx.get("real_sales_rows"),
        "real_sales_units": tx.get("real_sales_units"),
        "real_sales_revenue": tx.get("real_sales_revenue"),
        "total_discounts_given": tx.get("total_discounts_given"),
        "post_seed_restock_rows": tx.get("post_seed_restock_rows"),
        "post_seed_restock_cost": tx.get("post_seed_restock_cost"),
        "total_requests_analyzed": demand.get("total_requests_analyzed"),
        "total_unfulfilled_lines": demand.get("total_unfulfilled_lines"),
        "unfulfilled_line_counts": counts,
    }


def _all_snapshot_metrics(
    fin: Dict[str, Any], tx: Dict[str, Any]
) -> Dict[str, Any]:
    """Return all recognized verified metrics across financial and transaction snapshots."""
    demand = tx.get("unfulfilled_demand", {})
    combined = {
        "starter_inventory_value": fin.get("starter_inventory_value"),
        "unseeded_inventory_value": fin.get("unseeded_inventory_value"),
        "asset_change_vs_initial_50k": fin.get("asset_change_vs_initial_50k"),
        "low_or_depleted_count": fin.get("low_or_depleted_count"),
        "positive_stock_sku_count": fin.get("positive_stock_sku_count"),
        "post_seed_restock_units": tx.get("post_seed_restock_units"),
        "total_charged_in_results": demand.get("total_charged_in_results"),
        "status_counts": demand.get("status_counts"),
    }
    combined.update(_expected_key_metrics(fin, tx))
    return combined


def analyze_transactions_and_unfulfilled_demand(
    ctx: RunContext[AdvisorContext],
) -> Dict[str, Any]:
    """Read-only SQL analysis over ``transactions`` plus unfulfilled demand as of date."""
    backend = ctx.deps.backend
    as_of_date = normalize_date_str(ctx.deps.as_of_date)
    tx = pd.read_sql("SELECT * FROM transactions", backend.db_engine)
    tx_dates = tx["transaction_date"].astype(str).str.slice(0, 10)
    tx = tx[tx_dates <= as_of_date].copy()
    filtered_dates = tx["transaction_date"].astype(str).str.slice(0, 10)
    real_sales = tx[(tx["transaction_type"] == "sales") & (tx["item_name"].notna())]
    post_seed_orders = tx[
        (tx["transaction_type"] == "stock_orders")
        & (filtered_dates > "2025-01-01")
    ]

    catalog = backend.catalog_by_name
    sku_stats: Dict[str, Dict[str, Any]] = {}
    for _, r in real_sales.iterrows():
        name = str(r["item_name"])
        qty = int(r["units"])
        rev = float(r["price"])
        list_val = qty * float(catalog.get(name, {}).get("unit_price", 0.0))
        s = sku_stats.setdefault(
            name,
            {"item_name": name, "sold_units": 0, "revenue": 0.0, "list_value": 0.0, "restock_units": 0, "restock_cost": 0.0},
        )
        s["sold_units"] += qty
        s["revenue"] += rev
        s["list_value"] += list_val
    for _, r in post_seed_orders.iterrows():
        name = str(r["item_name"])
        qty = int(r["units"])
        cost = float(r["price"])
        s = sku_stats.setdefault(
            name,
            {"item_name": name, "sold_units": 0, "revenue": 0.0, "list_value": 0.0, "restock_units": 0, "restock_cost": 0.0},
        )
        s["restock_units"] += qty
        s["restock_cost"] += cost

    sku_rows = []
    for s in sku_stats.values():
        discount = round(s["list_value"] - s["revenue"], 2)
        sku_rows.append(
            {
                "item_name": s["item_name"],
                "sold_units": s["sold_units"],
                "revenue": round(s["revenue"], 2),
                "discount_given": discount,
                "restock_units": s["restock_units"],
                "restock_cost": round(s["restock_cost"], 2),
                "net_cash_flow": round(s["revenue"] - s["restock_cost"], 2),
            }
        )
    sku_rows.sort(key=lambda x: (-x["discount_given"], -x["sold_units"]))

    raw_results: List[Dict[str, Any]] = []
    if ctx.deps.results is not None:
        raw_results = list(ctx.deps.results)
    elif ctx.deps.results_csv_path and os.path.exists(ctx.deps.results_csv_path):
        raw_results = pd.read_csv(ctx.deps.results_csv_path).to_dict(orient="records")

    filtered_results: List[Dict[str, Any]] = []
    for row in raw_results:
        raw_dt = row.get("request_date")
        if raw_dt is None or pd.isna(raw_dt) or not str(raw_dt).strip():
            filtered_results.append(row)
            continue
        if normalize_date_str(str(raw_dt)) <= as_of_date:
            filtered_results.append(row)

    demand_summary = _parse_unfulfilled_demand(filtered_results)
    snapshot = {
        "as_of_date": as_of_date,
        "real_sales_rows": int(len(real_sales)),
        "real_sales_units": int(real_sales["units"].sum()) if not real_sales.empty else 0,
        "real_sales_revenue": round(float(real_sales["price"].sum()), 2) if not real_sales.empty else 0.0,
        "total_discounts_given": round(sum(r["discount_given"] for r in sku_rows), 2),
        "post_seed_restock_rows": int(len(post_seed_orders)),
        "post_seed_restock_units": int(post_seed_orders["units"].sum()) if not post_seed_orders.empty else 0,
        "post_seed_restock_cost": round(float(post_seed_orders["price"].sum()), 2) if not post_seed_orders.empty else 0.0,
        "top_discount_and_volume_skus": sku_rows[:8],
        "unfulfilled_demand": demand_summary,
    }
    ctx.deps.transaction_snapshot = snapshot
    ctx.deps.transactions_checked = True
    return snapshot


def _values_match(actual: Any, expected: Any) -> bool:
    """Compare advisor-reported metric values strictly against verified snapshots."""
    if isinstance(expected, dict):
        if isinstance(actual, str):
            try:
                actual = json.loads(actual)
            except (json.JSONDecodeError, ValueError):
                return False
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_match(actual[k], expected[k]) for k in expected)
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, int):
        if isinstance(actual, bool):
            return False
        if isinstance(actual, int):
            return actual == expected
        if isinstance(actual, float):
            return math.isfinite(actual) and actual.is_integer() and int(actual) == expected
        return False
    if isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        if not math.isfinite(float(actual)):
            return False
        return round(float(actual) * 100) == round(expected * 100)
    return actual == expected


def _normalize_dict_metric(val: Any) -> Any:
    """Parse a JSON-stringified dict metric into a plain dict when possible."""
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    return val


def validate_advisor_output(
    ctx: RunContext[AdvisorContext], output: BusinessAdvisoryReport
) -> BusinessAdvisoryReport:
    """Require both read-only tools, verified metrics/date, and ≥3 recommendations."""
    if not ctx.deps.financials_checked or ctx.deps.financial_snapshot is None:
        raise ModelRetry(
            "Call analyze_financial_and_inventory_state before returning the report."
        )
    if not ctx.deps.transactions_checked or ctx.deps.transaction_snapshot is None:
        raise ModelRetry(
            "Call analyze_transactions_and_unfulfilled_demand before returning the report."
        )
    expected_date = normalize_date_str(ctx.deps.as_of_date)
    try:
        reported_date = normalize_date_str(output.as_of_date)
    except (ValueError, TypeError):
        raise ModelRetry(f"as_of_date must be '{expected_date}'.")
    if reported_date != expected_date:
        raise ModelRetry(
            f"as_of_date '{output.as_of_date}' does not match requested '{expected_date}'."
        )

    expected_metrics = _expected_key_metrics(
        ctx.deps.financial_snapshot, ctx.deps.transaction_snapshot
    )
    for key, exp_val in expected_metrics.items():
        if key not in output.key_metrics:
            raise ModelRetry(
                f"key_metrics is missing required verified field '{key}' ({exp_val})."
            )
        if not _values_match(output.key_metrics[key], exp_val):
            raise ModelRetry(
                f"key_metrics['{key}']={output.key_metrics[key]!r} does not match "
                f"verified tool value {exp_val!r}."
            )

    all_verified = _all_snapshot_metrics(
        ctx.deps.financial_snapshot, ctx.deps.transaction_snapshot
    )
    for key, act_val in list(output.key_metrics.items()):
        if key in all_verified:
            exp_val = all_verified[key]
            if not _values_match(act_val, exp_val):
                raise ModelRetry(
                    f"key_metrics['{key}']={act_val!r} does not match verified tool value "
                    f"{exp_val!r}."
                )
            if isinstance(exp_val, dict) and isinstance(act_val, str):
                output.key_metrics[key] = _normalize_dict_metric(act_val)

    if len(output.recommendations) < 3:
        raise ModelRetry("Provide at least 3 distinct data-grounded recommendations.")
    seen_titles = set()
    for rec in output.recommendations:
        key = rec.title.strip().lower()
        if not key or key in seen_titles:
            raise ModelRetry("Each recommendation must have a unique non-empty title.")
        if not rec.evidence.strip() or not rec.action.strip():
            raise ModelRetry("Each recommendation must include evidence and an action.")
        seen_titles.add(key)
    return output


def build_advisory_report_from_context(ctx: AdvisorContext) -> BusinessAdvisoryReport:
    """Deterministically build a grounded report if the advisor LLM exhausts retries."""
    fin = ctx.financial_snapshot or {}
    tx = ctx.transaction_snapshot or {}
    demand = tx.get("unfulfilled_demand", {})
    counts = demand.get("unfulfilled_line_counts", {})
    by_cat = demand.get("unfulfilled_by_category", {})
    top_skus = tx.get("top_discount_and_volume_skus", [])
    top_sku_str = (
        ", ".join(
            f"{s['item_name']} (${s['discount_given']:.2f} discount on {s['sold_units']} units)"
            for s in top_skus[:3]
        )
        or "no sales recorded"
    )
    missed_detail = (
        ", ".join(
            f"{row['item']} ({row['units']} units)"
            for row in by_cat.get("deadline missed", [])[:4]
        )
        or "none"
    )
    recs = [
        OperationalRecommendation(
            category="pricing",
            title="Separate wholesale cost from list price and add margin floor",
            evidence=(
                f"Total assets changed by ${fin.get('asset_change_vs_initial_50k', 0.0):+,.2f} "
                f"with ${tx.get('total_discounts_given', 0.0):,.2f} in discounts across "
                f"{tx.get('real_sales_rows', 0)} sales (largest: {top_sku_str})."
            ),
            action=(
                "Split catalog unit_price into wholesale_cost and retail list_price "
                "and cap bulk discounts on freshly restocked SKUs."
            ),
            expected_impact="Eliminate guaranteed per-unit losses on discounted restocked orders.",
            priority="high",
        ),
        OperationalRecommendation(
            category="inventory",
            title="Pre-stock high-velocity items to reduce missed deadlines",
            evidence=(
                f"{counts.get('deadline missed', 0)} requested line(s) missed delivery "
                f"deadlines (top: {missed_detail}) and "
                f"{fin.get('low_or_depleted_count', 0)} seeded SKU(s) are at or below "
                "min_stock_level."
            ),
            action=(
                "Raise reorder thresholds for frequently ordered SKUs (such as A4 paper, "
                "Colored paper, Cardstock, and Glossy paper) ahead of peak event windows."
            ),
            expected_impact="Convert tight-deadline rejections into same-day or 1-day fulfillments.",
            priority="high",
        ),
        OperationalRecommendation(
            category="catalog",
            title="Add interactive clarification and evaluate expansion SKUs",
            evidence=(
                f"Observed {counts.get('needs approval', 0)} substitution-approval holds, "
                f"{counts.get('ambiguous unit', 0)} ambiguous-unit holds, and "
                f"{counts.get('unavailable', 0)} non-catalog line(s) out of "
                f"{demand.get('total_unfulfilled_lines', 0)} total unfulfilled lines."
            ),
            action=(
                "Offer explicit unit-conversion/substitution approval replies and review "
                "high-demand uncarried specs (e.g., recycled cardstock, poster board, A3 paper)."
            ),
            expected_impact="Recover held demand without sacrificing catalog accuracy or customer trust.",
            priority="medium",
        ),
    ]
    key_metrics = _expected_key_metrics(fin, tx)
    return BusinessAdvisoryReport(
        as_of_date=normalize_date_str(ctx.as_of_date),
        executive_summary=(
            f"As of {normalize_date_str(ctx.as_of_date)}, cash is ${fin.get('cash_balance', 0.0):,.2f} and "
            f"full 46-SKU inventory value is ${fin.get('full_inventory_value', 0.0):,.2f} "
            f"across {tx.get('real_sales_rows', 0)} sales and "
            f"{tx.get('post_seed_restock_rows', 0)} restock orders."
        ),
        key_metrics=key_metrics,
        recommendations=recs,
    )


def create_business_advisor_agent(
    model: OpenAIChatModel,
) -> Agent[AdvisorContext, BusinessAdvisoryReport]:
    """Build and return the read-only Business Advisor Agent (Agent #5 of 5)."""
    agent = Agent(
        model,
        deps_type=AdvisorContext,
        output_type=BusinessAdvisoryReport,
        retries=3,
        system_prompt=ADVISOR_SYSTEM_PROMPT,
    )
    agent.tool(analyze_financial_and_inventory_state)
    agent.tool(analyze_transactions_and_unfulfilled_demand)
    agent.output_validator(validate_advisor_output)
    return agent


def run_business_advisory(
    backend: PaperCompanyBackend,
    advisor_agent: Agent[AdvisorContext, BusinessAdvisoryReport],
    as_of_date: str,
    results_csv_path: str = "test_results.csv",
    results: Optional[List[Dict[str, Any]]] = None,
) -> BusinessAdvisoryReport:
    """Execute read-only business advisory analysis and return structured report."""
    ctx = AdvisorContext(
        backend=backend,
        as_of_date=normalize_date_str(as_of_date),
        results_csv_path=results_csv_path,
        results=results,
    )
    prompt = (
        f"As-of Date: {ctx.as_of_date}\n"
        "Analyze financial health, inventory levels, SKU-level transactions, and "
        "unfulfilled customer demand, then recommend concrete operational improvements."
    )
    try:
        return advisor_agent.run_sync(prompt, deps=ctx).output
    except Exception:
        if not ctx.financials_checked:
            analyze_financial_and_inventory_state(type("C", (), {"deps": ctx})())
        if not ctx.transactions_checked:
            analyze_transactions_and_unfulfilled_demand(type("C", (), {"deps": ctx})())
        return build_advisory_report_from_context(ctx)


def format_advisory_report_markdown(report: BusinessAdvisoryReport) -> str:
    """Render a ``BusinessAdvisoryReport`` into clean Markdown."""
    lines = [
        f"# Business Advisory Report ({report.as_of_date})",
        "",
        "## Executive Summary",
        "",
        report.executive_summary,
        "",
        "## Key Metrics",
        "",
    ]
    for k, v in report.key_metrics.items():
        if isinstance(v, float):
            lines.append(f"- **{k}:** `${v:,.2f}`")
        else:
            lines.append(f"- **{k}:** `{v}`")
    lines.extend(["", "## Operational Recommendations", ""])
    for i, rec in enumerate(report.recommendations, start=1):
        lines.extend(
            [
                f"### {i}. [{rec.priority.upper()}] {rec.title} (`{rec.category}`)",
                f"- **Evidence:** {rec.evidence}",
                f"- **Recommended Action:** {rec.action}",
                f"- **Expected Impact:** {rec.expected_impact}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"
