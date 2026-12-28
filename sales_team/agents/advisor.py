"""Stand Out S13 Business Advisor Agent (Agent #5 of 5) — read-only analytics."""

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
4. Copy `as_of_date` and `key_metrics` accurately from tool results.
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
    """Quantify statuses and unfulfilled line categories from evaluation results."""
    status_counts: Dict[str, int] = {}
    category_counts: Dict[str, int] = {
        "deadline missed": 0,
        "unavailable": 0,
        "ambiguous unit": 0,
        "needs approval": 0,
    }
    item_mentions: Dict[str, Dict[str, int]] = {}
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
            r"^- ([0-9]+) x ([^()]+?)\s*\((deadline missed|unavailable|ambiguous unit|needs approval)\):",
            resp,
            flags=re.MULTILINE,
        ):
            qty = int(m.group(1))
            label = m.group(2).strip()
            cat = m.group(3).strip()
            category_counts[cat] = category_counts.get(cat, 0) + 1
            entry = item_mentions.setdefault(label, {"requests": 0, "units": 0})
            entry["requests"] += 1
            entry["units"] += qty

    top_missed = sorted(
        (
            {"item": k, "requests": v["requests"], "units": v["units"]}
            for k, v in item_mentions.items()
        ),
        key=lambda x: (-x["requests"], -x["units"], x["item"]),
    )[:8]

    return {
        "total_requests_analyzed": len(results),
        "status_counts": status_counts,
        "total_charged_in_results": round(total_charged, 2),
        "unfulfilled_line_counts": category_counts,
        "top_unfulfilled_items": top_missed,
    }


def analyze_transactions_and_unfulfilled_demand(
    ctx: RunContext[AdvisorContext],
) -> Dict[str, Any]:
    """Read-only SQL analysis over ``transactions`` plus unfulfilled request summary."""
    backend = ctx.deps.backend
    tx = pd.read_sql("SELECT * FROM transactions", backend.db_engine)
    real_sales = tx[(tx["transaction_type"] == "sales") & (tx["item_name"].notna())]
    post_seed_orders = tx[
        (tx["transaction_type"] == "stock_orders")
        & (tx["transaction_date"] > "2025-01-01T23:59:59")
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

    results: List[Dict[str, Any]] = []
    if ctx.deps.results is not None:
        results = list(ctx.deps.results)
    elif ctx.deps.results_csv_path and os.path.exists(ctx.deps.results_csv_path):
        results = pd.read_csv(ctx.deps.results_csv_path).to_dict(orient="records")

    demand_summary = _parse_unfulfilled_demand(results)
    snapshot = {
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


def validate_advisor_output(
    ctx: RunContext[AdvisorContext], output: BusinessAdvisoryReport
) -> BusinessAdvisoryReport:
    """Require both read-only tools and ≥3 distinct operational recommendations."""
    if not ctx.deps.financials_checked:
        raise ModelRetry(
            "Call analyze_financial_and_inventory_state before returning the report."
        )
    if not ctx.deps.transactions_checked:
        raise ModelRetry(
            "Call analyze_transactions_and_unfulfilled_demand before returning the report."
        )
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
    top_skus = tx.get("top_discount_and_volume_skus", [])
    top_sku_str = (
        ", ".join(
            f"{s['item_name']} (${s['discount_given']:.2f} discount on {s['sold_units']} units)"
            for s in top_skus[:3]
        )
        or "no sales recorded"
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
                f"deadlines and {fin.get('low_or_depleted_count', 0)} seeded SKU(s) are "
                "at or below min_stock_level."
            ),
            action=(
                "Raise reorder thresholds for frequently ordered SKUs (such as A4 paper, "
                "Cardstock, Colored paper, and Poster paper) ahead of peak event windows."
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
                f"{counts.get('unavailable', 0)} non-catalog line(s)."
            ),
            action=(
                "Offer explicit unit-conversion/substitution approval replies and review "
                "high-demand uncarried specs (e.g., recycled cardstock, poster board, A3 paper)."
            ),
            expected_impact="Recover held demand without sacrificing catalog accuracy or customer trust.",
            priority="medium",
        ),
    ]
    key_metrics = {
        "cash_balance": fin.get("cash_balance"),
        "full_inventory_value": fin.get("full_inventory_value"),
        "full_total_assets": fin.get("full_total_assets"),
        "real_sales_rows": tx.get("real_sales_rows"),
        "real_sales_revenue": tx.get("real_sales_revenue"),
        "total_discounts_given": tx.get("total_discounts_given"),
        "post_seed_restock_rows": tx.get("post_seed_restock_rows"),
        "post_seed_restock_cost": tx.get("post_seed_restock_cost"),
        "unfulfilled_line_counts": counts,
    }
    return BusinessAdvisoryReport(
        as_of_date=ctx.as_of_date,
        executive_summary=(
            f"As of {ctx.as_of_date}, cash is ${fin.get('cash_balance', 0.0):,.2f} and "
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
