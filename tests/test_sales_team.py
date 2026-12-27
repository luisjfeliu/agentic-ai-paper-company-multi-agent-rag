"""Offline regression test suite for S01–S05 (no live API calls required)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from sqlalchemy import create_engine

import project_starter as ps
from sales_team import (
    InventoryAssessment,
    OrderContext,
    PaperCompanyBackend,
    QuoteInputItem,
    QuoteProposal,
    ResolvedLineItem,
    create_inventory_agent,
    create_quoting_agent,
    resolve_catalog_item,
)
from sales_team.agents.inventory import (
    check_item_stock,
    estimate_restock_delivery,
    lookup_catalog_and_inventory,
    place_restock_order,
)
from sales_team.agents.quoting import (
    calculate_itemized_quote,
    find_historical_quotes,
    is_historical_scale_outlier,
)


def _make_isolated_backend() -> tuple[PaperCompanyBackend, str]:
    """Create a fresh temporary SQLite DB initialized with starter seed=137."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    engine = create_engine(f"sqlite:///{tmp.name}")

    orig_engine = ps.db_engine
    ps.db_engine = engine
    try:
        ps.init_database(engine, seed=137)
    finally:
        ps.db_engine = orig_engine

    def _wrap(fn):
        def inner(*args, **kwargs):
            prev = ps.db_engine
            ps.db_engine = engine
            try:
                return fn(*args, **kwargs)
            finally:
                ps.db_engine = prev

        return inner

    backend = PaperCompanyBackend(
        db_engine=engine,
        paper_supplies=ps.paper_supplies,
        create_transaction=_wrap(ps.create_transaction),
        get_all_inventory=_wrap(ps.get_all_inventory),
        get_stock_level=_wrap(ps.get_stock_level),
        get_supplier_delivery_date=ps.get_supplier_delivery_date,
        get_cash_balance=_wrap(ps.get_cash_balance),
        generate_financial_report=_wrap(ps.generate_financial_report),
        search_quote_history=_wrap(ps.search_quote_history),
    )
    return backend, tmp.name


class DummyCtx:
    """Minimal RunContext stub for direct tool unit tests."""

    def __init__(self, deps: OrderContext):
        self.deps = deps


class TestLazyImport(unittest.TestCase):
    def test_import_project_starter_without_api_key(self):
        env = {k: v for k, v in os.environ.items() if "OPENAI" not in k}
        # Avoid reading local .env during subprocess import check by running from /tmp with PYTHONPATH.
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = repo_root
        proc = subprocess.run(
            [sys.executable, "-c", "import project_starter; print('OK')"],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("OK", proc.stdout)


class TestCatalogResolver(unittest.TestCase):
    def setUp(self):
        self.catalog = {item["item_name"]: item for item in ps.paper_supplies}

    def test_all_resolver_cases(self):
        cases = [
            # Original 24 cases
            ("A4 glossy paper", True, "Glossy paper"),
            ("A3 glossy paper", True, "Glossy paper"),
            ("matte A3 paper", True, "Matte paper"),
            ('poster boards (24" x 36")', True, "Large poster paper (24x36 inches)"),
            ("colorful poster paper", True, "Poster paper"),
            ("heavy cardstock (white)", True, "Cardstock"),
            ("250 gsm cardstock", True, "250 gsm cardstock"),
            ("A4 white printer paper", True, "A4 paper"),
            ("standard printer paper", True, "Standard copy paper"),
            ("white printer paper", True, "Standard copy paper"),
            ("colorful construction paper", True, "Construction paper"),
            ("decorative washi tape", True, "Decorative adhesive tape (washi tape)"),
            ("streamers", True, "Party streamers"),
            ("100% recycled kraft paper envelopes", True, "Envelopes"),
            ("table napkins (white)", True, "Paper napkins"),
            ("paper cups (biodegradable)", True, "Paper cups"),
            ("paper plates (biodegradable)", True, "Paper plates"),
            ("flyers", True, "Flyers"),
            ('8.5"x11" colored paper', True, "Colored paper"),
            ("A4 recycled paper", True, "Recycled paper"),
            ("balloons", False, None),
            ("tickets", False, None),
            ("cardboard for signage", False, None),
            ("A3 paper", False, None),
            # Claude #11 cases
            ("matte cardstock", True, "Cardstock"),
            ("glossy cardstock", True, "Cardstock"),
            ("glossy poster paper", True, "Poster paper"),
            ("250gsm cardstock", True, "250 gsm cardstock"),
            ("poster boards 24 x 36", True, "Large poster paper (24x36 inches)"),
            ("poster boards (24\u201d x 36\u201d)", True, "Large poster paper (24x36 inches)"),
            ("recycled printer paper", True, "Recycled paper"),
            ("poster frames", False, None),
            ("glossy magazines", False, None),
            ("A4 size paper", True, "A4 paper"),
            ("A4 sheets", True, "A4 paper"),
            ("A3 cardstock", True, "Cardstock"),
            # Codex #8 cases
            ("Glossy stickers", False, None),
            ("Matte vinyl", False, None),
            ("A4 glossy cardstock", True, "Cardstock"),
            ("Poster board", True, "Poster paper"),
        ]
        for phrase, exp_matched, exp_name in cases:
            res = resolve_catalog_item(phrase, self.catalog)
            self.assertEqual(
                (res["matched"], res["item_name"]),
                (exp_matched, exp_name),
                f"Failed for {phrase!r}: {res}",
            )

    def test_material_substitution_and_ambiguous_units(self):
        board = resolve_catalog_item("Poster board", self.catalog)
        self.assertIn("substitution", board["match_note"].lower())

        reams = resolve_catalog_item("500 reams of printer paper", self.catalog)
        self.assertTrue(reams["ambiguous_unit"])
        self.assertEqual(reams["detected_unit"], "reams")

        packets = resolve_catalog_item("50 packets of envelopes", self.catalog)
        self.assertTrue(packets["ambiguous_unit"])
        self.assertEqual(packets["detected_unit"], "packets")

        sheets = resolve_catalog_item("200 sheets of A4 paper", self.catalog)
        self.assertFalse(sheets["ambiguous_unit"])


class TestInventoryHardening(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_duplicate_canonical_detection(self):
        ctx = DummyCtx(OrderContext(backend=self.backend, request_date="2025-04-01"))
        out = lookup_catalog_and_inventory(
            ctx, ["A4 glossy paper", "glossy paper sheets"]
        )
        self.assertEqual(out["duplicate_canonical_items"], ["Glossy paper"])

    def test_buffer_fallback_allows_feasible_next_day_order(self):
        # A4 paper starts at 272 (min_stock_level=135).
        # Request 322 -> shortfall=50 (1d lead time). Buffered 50+135=185 (4d lead time).
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-02",
            )
        )
        est = estimate_restock_delivery(ctx, quantity=50, min_stock_buffer=135)
        self.assertTrue(est["meets_deadline"])
        self.assertEqual(est["recommended_order_quantity"], 50)
        self.assertFalse(est["buffer_included"])

        res = place_restock_order(
            ctx, "A4 paper", quantity=185, required_shortfall=50
        )
        self.assertTrue(res["ordered"])
        self.assertEqual(res["quantity"], 50)
        self.assertEqual(res["estimated_delivery_date"], "2025-04-02")

    def test_in_transit_stock_not_counted_as_arrived(self):
        ctx1 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
            )
        )
        placed = place_restock_order(ctx1, "Poster paper", 500, required_shortfall=500)
        self.assertTrue(placed["ordered"])
        self.assertEqual(placed["estimated_delivery_date"], "2025-04-05")

        # Next day (Apr 2) with Apr 3 deadline: in-transit 500 arrives Apr 5 -> NOT available!
        ctx2 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-03",
            )
        )
        chk = check_item_stock(ctx2, "Poster paper")
        self.assertEqual(chk["current_stock"], 500)
        self.assertEqual(chk["arrived_stock"], 0)
        self.assertEqual(chk["in_transit_stock"], 500)
        self.assertEqual(chk["available_by_deadline"], 0)

        # Same Apr 2 request with Apr 5 deadline: arrives on time -> available!
        ctx3 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-05",
            )
        )
        chk3 = check_item_stock(ctx3, "Poster paper")
        self.assertEqual(chk3["available_by_deadline"], 500)

    def test_authoritative_deadline_cannot_be_loosened(self):
        cash_before = self.backend.get_cash_balance("2025-04-01")
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-02",
            )
        )
        res = place_restock_order(
            ctx, "Poster paper", 500, deadline_date="2025-04-15", required_shortfall=500
        )
        self.assertFalse(res["ordered"])
        self.assertEqual(self.backend.get_cash_balance("2025-04-01"), cash_before)

    def test_invalid_date_raises_model_retry(self):
        ctx = DummyCtx(OrderContext(backend=self.backend, request_date="2025-04-01"))
        with self.assertRaises(ModelRetry):
            estimate_restock_delivery(ctx, quantity=5, deadline_date="April 15")

    def test_unnecessary_restock_rejected_and_replenishment_allowed(self):
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
            )
        )
        # Table covers has 736 on hand (min_stock_level=77)
        unneeded = place_restock_order(ctx, "Table covers", 10)
        self.assertFalse(unneeded["ordered"])

        # Simulate A4 paper dropping below min_stock_level (272 - 200 = 72 < 135)
        self.backend.create_transaction("A4 paper", "sales", 200, 10.0, "2025-04-01")
        repl_ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-01",
            )
        )
        repl = place_restock_order(
            repl_ctx, "A4 paper", 63, is_replenishment=True
        )
        self.assertTrue(repl["ordered"])
        self.assertEqual(repl["quantity"], 63)

    def test_parallel_duplicate_and_competing_cash_restocks(self):
        # 1. Duplicate calls for same item in one turn -> only 1 purchase.
        step = {"n": 0}

        def dup_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Poster paper", "quantity": 500, "required_shortfall": 500},
                            tool_call_id="c1",
                        ),
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Poster paper", "quantity": 500, "required_shortfall": 500},
                            tool_call_id="c2",
                        ),
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-01",
                            "deadline_date": "2025-04-15",
                            "items": [
                                {
                                    "requested_text": "500 Poster paper",
                                    "canonical_item_name": "Poster paper",
                                    "quantity": 500,
                                    "unit_price": 0.25,
                                    "on_hand_stock": 0,
                                    "restock_qty": 500,
                                    "restock_ordered": True,
                                    "estimated_delivery_date": "2025-04-05",
                                    "status": "restocked",
                                    "note": "Ordered once.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "Restocked once.",
                        },
                    )
                ]
            )

        agent = create_inventory_agent(FunctionModel(dup_model))
        ctx = OrderContext(
            backend=self.backend, request_date="2025-04-01", deadline_date="2025-04-15"
        )
        out = agent.run_sync("500 Poster paper", deps=ctx).output
        self.assertTrue(out.has_fulfillable_items)
        rows = pd.read_sql(
            "SELECT units, price FROM transactions WHERE item_name='Poster paper' AND transaction_type='stock_orders'",
            self.backend.db_engine,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows["units"].iloc[0]), 500)

        # 2. Two distinct orders individually affordable (<$45k) but jointly exceed cash.
        step2 = {"n": 0}

        def cash_race_model(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            step2["n"] += 1
            if step2["n"] == 1:
                # 12000 * $2.50 = $30,000 each ($60,000 total > ~$44,934 cash)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Rolls of banner paper (36-inch width)", "quantity": 12000, "required_shortfall": 12000},
                            tool_call_id="r1",
                        ),
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Table covers", "quantity": 20000, "required_shortfall": 20000},
                            tool_call_id="r2",
                        ),
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-01",
                            "deadline_date": "2025-04-15",
                            "items": [],
                            "has_fulfillable_items": False,
                            "summary": "Done.",
                        },
                    )
                ]
            )

        agent2 = create_inventory_agent(FunctionModel(cash_race_model))
        ctx2 = OrderContext(
            backend=self.backend, request_date="2025-04-01", deadline_date="2025-04-15"
        )
        agent2.run_sync("Big competing orders", deps=ctx2)
        self.assertGreaterEqual(self.backend.get_cash_balance("2025-04-01"), 0.0)
        self.assertEqual(len(ctx2.restocked_items), 1)

    def test_inventory_output_validator_rejects_fabricated_sku_and_restock(self):
        attempts = {"n": 0}

        def fake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "request_date": "2025-04-01",
                                "deadline_date": "2025-04-15",
                                "items": [
                                    {
                                        "requested_text": "Fake item",
                                        "canonical_item_name": "Fake SKU",
                                        "quantity": 10,
                                        "unit_price": 0.01,
                                        "on_hand_stock": 0,
                                        "restock_qty": 10,
                                        "restock_ordered": True,
                                        "estimated_delivery_date": "2025-04-01",
                                        "status": "restocked",
                                        "note": "fabricated",
                                    }
                                ],
                                "has_fulfillable_items": True,
                                "summary": "bad",
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-01",
                            "deadline_date": "2025-04-15",
                            "items": [
                                {
                                    "requested_text": "Fake item",
                                    "canonical_item_name": None,
                                    "quantity": 10,
                                    "unit_price": None,
                                    "on_hand_stock": 0,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": None,
                                    "status": "unavailable",
                                    "note": "Not carried.",
                                }
                            ],
                            "has_fulfillable_items": False,
                            "summary": "Rejected.",
                        },
                    )
                ]
            )

        agent = create_inventory_agent(FunctionModel(fake_model))
        ctx = OrderContext(backend=self.backend, request_date="2025-04-01")
        out = agent.run_sync("Fake item", deps=ctx).output
        self.assertGreaterEqual(attempts["n"], 2)
        self.assertFalse(out.has_fulfillable_items)
        self.assertIsNone(out.items[0].canonical_item_name)


class TestQuotingHardening(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_historical_outlier_and_single_phrase_fallback(self):
        quotes_df = pd.read_csv("quotes.csv")
        # Rows 18, 21, 38, 64 state their own total in quote_explanation -> NOT outliers.
        for row_idx in (18, 21, 38, 64):
            row = quotes_df.iloc[row_idx]
            self.assertFalse(
                is_historical_scale_outlier(
                    float(row["total_amount"]), str(row["quote_explanation"])
                ),
                f"False positive outlier on quotes.csv row {row_idx}",
            )
        # Confirmed 100x scaling row 12 (total=6000, text="$60.00") -> IS outlier.
        r12 = quotes_df.iloc[12]
        self.assertTrue(
            is_historical_scale_outlier(
                float(r12["total_amount"]), str(r12["quote_explanation"])
            )
        )

        # Single multi-word phrase fallback: ["recycled cardstock"] -> matches found.
        ctx = DummyCtx(OrderContext(backend=self.backend, request_date="2025-04-01"))
        hist = find_historical_quotes(ctx, ["recycled cardstock"], limit=5)
        self.assertTrue(hist["used_keyword_fallback"])
        self.assertGreater(hist["match_count"], 0)
        for m in hist["matches"]:
            self.assertGreater(m["total_amount"], 0)
            self.assertNotIn("error parsing response", m["quote_explanation"].lower())

    def test_discount_tiers_cent_allocation_and_rounding_wording(self):
        ctx = DummyCtx(OrderContext(backend=self.backend, request_date="2025-04-01"))
        cases = [
            ([QuoteInputItem(item_name="A4 paper", quantity=100)], 0.0),
            ([QuoteInputItem(item_name="A4 paper", quantity=500)], 5.0),
            ([QuoteInputItem(item_name="Glossy paper", quantity=500), QuoteInputItem(item_name="Cardstock", quantity=300)], 5.0),
            ([QuoteInputItem(item_name="Glossy paper", quantity=1000), QuoteInputItem(item_name="Cardstock", quantity=300)], 8.0),
            ([QuoteInputItem(item_name="A4 paper", quantity=5000), QuoteInputItem(item_name="Poster paper", quantity=2000)], 10.0),
        ]
        for items, exp_pct in cases:
            q = calculate_itemized_quote(ctx, items)
            self.assertEqual(q["discount_pct"], exp_pct)
            self.assertEqual(round(q["subtotal"] - q["discount_amount"], 2), q["final_total"])
            self.assertEqual(
                round(sum(i["discounted_line_total"] for i in q["items"]), 2),
                q["final_total"],
            )

        # $25.00 order (500 A4 paper) at 5% -> $23.75 (NO aggressive rounding down to $23).
        small_bulk = calculate_itemized_quote(
            ctx, [QuoteInputItem(item_name="A4 paper", quantity=500)]
        )
        self.assertEqual(small_bulk["final_total"], 23.75)
        self.assertEqual(small_bulk["rounding_savings"], 0.0)

        # $145.00 order at 5% -> $7.25 tier discount + $0.75 rounding savings reported separately.
        med = calculate_itemized_quote(
            ctx,
            [
                QuoteInputItem(item_name="Glossy paper", quantity=500),
                QuoteInputItem(item_name="Cardstock", quantity=300),
            ],
        )
        self.assertEqual(med["tier_discount_amount"], 7.25)
        self.assertEqual(med["rounding_savings"], 0.75)
        self.assertEqual(med["final_total"], 137.0)
        self.assertIn("$7.25", med["discount_rationale"])
        self.assertIn("$0.75", med["discount_rationale"])

    def test_quoting_validator_rejects_skipped_tools_and_bad_total(self):
        attempts = {"n": 0}

        def bad_then_good(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            attempts["n"] += 1
            if attempts["n"] == 1:
                # Skips tools and hallucinates $999 final total.
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "items": [
                                    {
                                        "item_name": "A4 paper",
                                        "quantity": 100,
                                        "unit_price": 0.05,
                                        "line_subtotal": 5.0,
                                        "discounted_line_total": 5.0,
                                    }
                                ],
                                "subtotal": 5.0,
                                "discount_pct": 0.0,
                                "discount_amount": 0.0,
                                "final_total": 999.0,
                                "discount_rationale": "bad",
                                "historical_reference_note": "",
                            },
                        )
                    ]
                )
            if attempts["n"] == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="find_historical_quotes",
                            args={"search_terms": ["A4"]},
                            tool_call_id="h1",
                        ),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={"line_items": [{"item_name": "A4 paper", "quantity": 100}]},
                            tool_call_id="q1",
                        ),
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": [
                                {
                                    "item_name": "A4 paper",
                                    "quantity": 100,
                                    "unit_price": 0.05,
                                    "line_subtotal": 5.0,
                                    "discounted_line_total": 5.0,
                                }
                            ],
                            "subtotal": 5.0,
                            "discount_pct": 0.0,
                            "discount_amount": 0.0,
                            "final_total": 5.0,
                            "discount_rationale": "Standard catalog pricing applies.",
                            "historical_reference_note": "Checked historical A4 quotes.",
                        },
                    )
                ]
            )

        agent = create_quoting_agent(FunctionModel(bad_then_good))
        ctx = OrderContext(backend=self.backend, request_date="2025-04-01")
        out: QuoteProposal = agent.run_sync("100 A4 paper", deps=ctx).output
        self.assertGreaterEqual(attempts["n"], 3)
        self.assertEqual(out.final_total, 5.0)


if __name__ == "__main__":
    unittest.main()
