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
    FulfillmentReceipt,
    InventoryAssessment,
    OrderContext,
    PaperCompanyBackend,
    QuoteInputItem,
    QuoteProposal,
    RequestedOrderLine,
    ResolvedLineItem,
    build_customer_response_from_context,
    create_inventory_agent,
    create_orchestrator_agent,
    create_quoting_agent,
    create_sales_fulfillment_agent,
    extract_deadline_date,
    extract_request_date,
    handle_customer_request,
    resolve_catalog_item,
)
from sales_team.agents.inventory import (
    check_item_stock,
    estimate_restock_delivery,
    evaluate_post_restock_availability,
    lookup_catalog_and_inventory,
    place_restock_order,
)
from sales_team.agents.quoting import (
    calculate_itemized_quote,
    find_historical_quotes,
    is_historical_scale_outlier,
)
from sales_team.agents.sales import (
    UnresolvedSaleError,
    build_receipt_from_context,
    finalize_sale_transaction,
    review_financial_health,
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

    def test_build_model_defaults_to_vocareum_and_supports_gemini_override(self):
        from sales_team.config import (
            DEFAULT_GEMINI_MODEL_NAME,
            DEFAULT_MODEL_NAME,
            build_model,
        )

        with mock.patch("sales_team.config.dotenv.load_dotenv"):
            with mock.patch.dict(
                os.environ,
                {"UDACITY_OPENAI_API_KEY": "dummy-voc-key"},
                clear=True,
            ):
                m_default = build_model()
                self.assertEqual(m_default.model_name, DEFAULT_MODEL_NAME)

            with mock.patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "dummy-gemini-key"},
                clear=True,
            ):
                m_gemini = build_model()
                self.assertEqual(m_gemini.model_name, DEFAULT_GEMINI_MODEL_NAME)

            with mock.patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini"},
                clear=True,
            ):
                with self.assertRaises(RuntimeError):
                    build_model()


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

        large_board = resolve_catalog_item('300 poster boards (24" x 36")', self.catalog)
        self.assertEqual(large_board["item_name"], "Large poster paper (24x36 inches)")
        self.assertIn("substitution", large_board["match_note"].lower())

        straw = resolve_catalog_item("glossy paper straws", self.catalog)
        self.assertFalse(straw["matched"])

        clips = resolve_catalog_item("colored paper clips", self.catalog)
        self.assertFalse(clips["matched"])

        bags = resolve_catalog_item("matte paper bags", self.catalog)
        self.assertFalse(bags["matched"])

        party_bags = resolve_catalog_item("paper party bags", self.catalog)
        self.assertTrue(party_bags["matched"])
        self.assertEqual(party_bags["item_name"], "Paper party bags")

        reams = resolve_catalog_item("500 reams of printer paper", self.catalog)
        self.assertTrue(reams["ambiguous_unit"])
        self.assertEqual(reams["detected_unit"], "reams")

        packets = resolve_catalog_item("50 packets of envelopes", self.catalog)
        self.assertTrue(packets["ambiguous_unit"])
        self.assertEqual(packets["detected_unit"], "packets")

        box = resolve_catalog_item("a box of A4 paper", self.catalog)
        self.assertTrue(box["ambiguous_unit"])
        self.assertEqual(box["detected_unit"], "box")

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
            ctx, "A4 paper", quantity=185, customer_requested_quantity=322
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
        placed = place_restock_order(
            ctx1, "Poster paper", 500, customer_requested_quantity=500
        )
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
        chk = check_item_stock(ctx2, "Poster paper", requested_quantity=500)
        self.assertEqual(chk["current_stock"], 500)
        self.assertEqual(chk["arrived_stock"], 0)
        self.assertEqual(chk["in_transit_stock"], 500)
        self.assertEqual(chk["available_by_deadline"], 0)

        # Same Apr 2 request with Apr 5 deadline: arrives on time -> available on Apr 5!
        ctx3 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-05",
            )
        )
        chk3 = check_item_stock(ctx3, "Poster paper", requested_quantity=500)
        self.assertEqual(chk3["available_by_deadline"], 500)
        self.assertEqual(chk3["earliest_fulfillment_date"], "2025-04-05")

    def test_sold_in_transit_stock_cannot_be_double_sold(self):
        # 1. Apr 1: order 500 Poster paper (arrives Apr 5)
        ctx1 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
            )
        )
        self.assertTrue(
            place_restock_order(
                ctx1, "Poster paper", 500, customer_requested_quantity=500
            )["ordered"]
        )
        # 2. Apr 1: sell all 500 units to first customer
        self.backend.create_transaction("Poster paper", "sales", 500, 125.0, "2025-04-01")
        # 3. Apr 2: second customer asks for delivery by Apr 5 -> MUST be 0 available!
        ctx2 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-05",
            )
        )
        chk = check_item_stock(ctx2, "Poster paper", requested_quantity=500)
        self.assertEqual(chk["current_stock"], 0)
        self.assertEqual(chk["in_transit_stock"], 500)
        self.assertEqual(chk["available_by_deadline"], 0)
        self.assertIsNone(chk["earliest_fulfillment_date"])

    def test_partial_on_hand_earliest_fulfillment_date(self):
        # Sell 72 A4 sheets so 200 remain on hand, then order 500 arriving Apr 5.
        self.backend.create_transaction("A4 paper", "sales", 72, 3.6, "2025-04-01")
        ctx_ord = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-10",
            )
        )
        self.assertTrue(
            place_restock_order(
                ctx_ord, "A4 paper", 500, customer_requested_quantity=700
            )["ordered"]
        )
        ctx_chk = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-10",
            )
        )
        small = check_item_stock(ctx_chk, "A4 paper", requested_quantity=150)
        self.assertEqual(small["earliest_fulfillment_date"], "2025-04-02")
        big = check_item_stock(ctx_chk, "A4 paper", requested_quantity=300)
        self.assertEqual(big["earliest_fulfillment_date"], "2025-04-05")

    def test_authoritative_requested_quantities_block_gaming(self):
        # 1. Under-ordering 1 unit to cheat same-day lead time when 500 are needed.
        ctx1 = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-01",
            )
        )
        under = place_restock_order(
            ctx1, "Poster paper", 1, customer_requested_quantity=500
        )
        self.assertFalse(under["ordered"])

        # 2. Buying 10 Glossy paper when 587 are already available (with or without arg).
        no_arg = place_restock_order(ctx1, "Glossy paper", 10)
        self.assertFalse(no_arg["ordered"])
        with_arg = place_restock_order(
            ctx1, "Glossy paper", 10, customer_requested_quantity=100
        )
        self.assertFalse(with_arg["ordered"])

        # 3. Context requested_quantities overrides smaller model argument and blocks unrelated SKUs.
        ctx_auth = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                requested_quantities={"A4 paper": 322},
            )
        )
        unrelated_flyers = place_restock_order(
            ctx_auth, "Flyers", 100, customer_requested_quantity=100
        )
        self.assertFalse(unrelated_flyers["ordered"])
        unrelated_glossy = place_restock_order(
            ctx_auth, "Glossy paper", 10, customer_requested_quantity=10
        )
        self.assertFalse(unrelated_glossy["ordered"])

        # 4. Empty requested_quantities still uses checked_items demand as lower bound.
        ctx_checked = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
            )
        )
        check_item_stock(ctx_checked, "Poster paper", requested_quantity=500)
        gamed = place_restock_order(
            ctx_checked, "Poster paper", 1, customer_requested_quantity=1
        )
        self.assertFalse(gamed["ordered"])

    def test_overlapping_faster_restock_passes_validation(self):
        # Customer A buys & sells 500 Poster paper on Apr 1 arriving Apr 5.
        ctx_a = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-05",
                requested_quantities={"Poster paper": 500},
            )
        )
        self.assertTrue(place_restock_order(ctx_a, "Poster paper", 500)["ordered"])
        self.backend.create_transaction("Poster paper", "sales", 500, 125.0, "2025-04-01")

        # Customer B asks on Apr 2 for 50 Poster paper due Apr 3 (arrives Apr 3 < Apr 5).
        def fast_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tool_returns = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "check_item_stock" not in tool_returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "Poster paper", "requested_quantity": 50},
                            tool_call_id="c_chk",
                        )
                    ]
                )
            if "place_restock_order" not in tool_returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Poster paper", "quantity": 50},
                            tool_call_id="c_ord",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-02",
                            "deadline_date": "2025-04-03",
                            "items": [
                                {
                                    "requested_text": "50 Poster paper",
                                    "canonical_item_name": "Poster paper",
                                    "quantity": 50,
                                    "unit_price": 0.25,
                                    "on_hand_stock": 0,
                                    "restock_qty": 50,
                                    "restock_ordered": True,
                                    "estimated_delivery_date": "2025-04-03",
                                    "status": "restocked",
                                    "note": "Faster restock placed.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "Restocked 50 arriving Apr 3.",
                        },
                    )
                ]
            )

        agent = create_inventory_agent(FunctionModel(fast_model))
        ctx_b = OrderContext(
            backend=self.backend,
            request_date="2025-04-02",
            deadline_date="2025-04-03",
            requested_quantities={"Poster paper": 50},
        )
        out = agent.run_sync("50 Poster paper due Apr 3", deps=ctx_b).output
        self.assertTrue(out.has_fulfillable_items)
        self.assertEqual(out.items[0].restock_qty, 50)
        self.assertEqual(out.items[0].estimated_delivery_date, "2025-04-03")
        self.assertIn("Poster paper", ctx_b.restock_receipts)

    def test_positive_quantity_constraints_and_authoritative_reconciliation(self):
        from pydantic import ValidationError
        from pydantic_ai import UnexpectedModelBehavior

        # Negative and zero quantities rejected at schema validation time.
        for bad_qty in (0, -50):
            with self.assertRaises(ValidationError):
                ResolvedLineItem(
                    requested_text="A4 paper",
                    canonical_item_name="A4 paper",
                    quantity=bad_qty,
                    unit_price=0.05,
                    status="in_stock",
                )
            with self.assertRaises(ValidationError):
                QuoteInputItem(item_name="A4 paper", quantity=bad_qty)

        # Silent drop (272 vs 322), empty list, and false 'unavailable' when 272 >= 200.
        for bad_items in (
            [
                {
                    "requested_text": "A4 paper",
                    "canonical_item_name": "A4 paper",
                    "quantity": 272,
                    "unit_price": 0.05,
                    "on_hand_stock": 272,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "dropped 50",
                }
            ],
            [],
            [
                {
                    "requested_text": "A4 paper",
                    "canonical_item_name": "A4 paper",
                    "quantity": 200,
                    "unit_price": 0.05,
                    "on_hand_stock": 272,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": None,
                    "status": "unavailable",
                    "note": "false unavailable",
                }
            ],
        ):
            target_qty = 200 if (bad_items and bad_items[0]["status"] == "unavailable") else 322

            def _mk_model(items_payload):
                def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                    if not any(
                        getattr(p, "part_kind", None) == "tool-return"
                        for m in messages
                        for p in m.parts
                    ):
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="check_item_stock",
                                    args={"item_name": "A4 paper", "requested_quantity": target_qty},
                                    tool_call_id="chk",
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
                                    "items": items_payload,
                                    "has_fulfillable_items": any(
                                        i["status"] in {"in_stock", "restocked"}
                                        for i in items_payload
                                    ),
                                    "summary": "bad",
                                },
                            )
                        ]
                    )

                return _fn

            agent = create_inventory_agent(FunctionModel(_mk_model(bad_items)))
            ctx = OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                requested_quantities={"A4 paper": target_qty},
            )
            with self.assertRaises(UnexpectedModelBehavior):
                agent.run_sync("A4 paper", deps=ctx)

    def test_mixed_incoming_delivery_dates_prevent_premature_promise(self):
        from pydantic_ai import UnexpectedModelBehavior

        # Initial A4 stock: 272. Apr 1: buy 185 (arrives Apr 5), sell 322 -> 135 remaining arriving Apr 5.
        self.backend.create_transaction("A4 paper", "stock_orders", 185, 9.25, "2025-04-01")
        self.backend.create_transaction("A4 paper", "sales", 322, 16.10, "2025-04-01")

        # Customer B asks Apr 2 for 185 A4 due Apr 5, buys 50 arriving Apr 3.
        # Full 185 is only available Apr 5 (135 Apr 5 + 50 Apr 3), NOT Apr 3!
        def _mk_mixed(promised_date: str):
            def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                done = [
                    p.tool_name
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                ]
                if "check_item_stock" not in done:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="check_item_stock",
                                args={"item_name": "A4 paper", "requested_quantity": 185},
                                tool_call_id="m_chk",
                            )
                        ]
                    )
                if "place_restock_order" not in done:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="place_restock_order",
                                args={"item_name": "A4 paper", "quantity": 50},
                                tool_call_id="m_ord",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "request_date": "2025-04-02",
                                "deadline_date": "2025-04-05",
                                "items": [
                                    {
                                        "requested_text": "185 A4 paper",
                                        "canonical_item_name": "A4 paper",
                                        "quantity": 185,
                                        "unit_price": 0.05,
                                        "on_hand_stock": 135,
                                        "restock_qty": 50,
                                        "restock_ordered": True,
                                        "estimated_delivery_date": promised_date,
                                        "status": "restocked",
                                        "note": "Mixed batch.",
                                    }
                                ],
                                "has_fulfillable_items": True,
                                "summary": "Mixed batch.",
                            },
                        )
                    ]
                )

            return _fn

        # Apr 3 must be REJECTED
        ctx_early = OrderContext(
            backend=self.backend,
            request_date="2025-04-02",
            deadline_date="2025-04-05",
            requested_quantities={"A4 paper": 185},
        )
        with self.assertRaises(UnexpectedModelBehavior):
            create_inventory_agent(FunctionModel(_mk_mixed("2025-04-03"))).run_sync(
                "185 A4 paper", deps=ctx_early
            )

        # Fresh DB: Apr 5 must be ACCEPTED
        b2, p2 = _make_isolated_backend()
        try:
            b2.create_transaction("A4 paper", "stock_orders", 185, 9.25, "2025-04-01")
            b2.create_transaction("A4 paper", "sales", 322, 16.10, "2025-04-01")
            ctx_ok = OrderContext(
                backend=b2,
                request_date="2025-04-02",
                deadline_date="2025-04-05",
                requested_quantities={"A4 paper": 185},
            )
            out = create_inventory_agent(FunctionModel(_mk_mixed("2025-04-05"))).run_sync(
                "185 A4 paper", deps=ctx_ok
            ).output
            self.assertEqual(out.items[0].estimated_delivery_date, "2025-04-05")
        finally:
            b2.db_engine.dispose()
            if os.path.exists(p2):
                os.remove(p2)

    def test_optional_replenishment_after_deadline_does_not_block_in_stock(self):
        # Drop A4 paper to 100 (< min 135). Customer wants 80 due Apr 2; replenishment arrives later.
        self.backend.create_transaction("A4 paper", "sales", 172, 8.60, "2025-04-01")

        def repl_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "check_item_stock" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "A4 paper", "requested_quantity": 80},
                            tool_call_id="r_chk",
                        )
                    ]
                )
            if "place_restock_order" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "A4 paper", "quantity": 50, "is_replenishment": True},
                            tool_call_id="r_top",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-01",
                            "deadline_date": "2025-04-01",
                            "items": [
                                {
                                    "requested_text": "80 A4 paper",
                                    "canonical_item_name": "A4 paper",
                                    "quantity": 80,
                                    "unit_price": 0.05,
                                    "on_hand_stock": 100,
                                    "restock_qty": 50,
                                    "restock_ordered": True,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "In stock; low-stock replenishment placed separately.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "Fulfilled from stock with replenishment.",
                        },
                    )
                ]
            )

        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-01",
            requested_quantities={"A4 paper": 80},
        )
        out = create_inventory_agent(FunctionModel(repl_model)).run_sync(
            "80 A4 paper due Apr 1", deps=ctx
        ).output
        self.assertTrue(out.has_fulfillable_items)
        self.assertEqual(out.items[0].estimated_delivery_date, "2025-04-01")

    def test_extra_unauthorized_item_empty_order_and_unchecked_restock_qty(self):
        from pydantic_ai import UnexpectedModelBehavior

        # 1. Extra canonical item (Glossy paper) rejected when only A4 paper requested.
        def extra_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not any(
                getattr(p, "part_kind", None) == "tool-return"
                for m in messages
                for p in m.parts
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "A4 paper", "requested_quantity": 100},
                            tool_call_id="c1",
                        ),
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "Glossy paper", "requested_quantity": 100},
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
                                    "requested_text": "100 A4 paper",
                                    "canonical_item_name": "A4 paper",
                                    "quantity": 100,
                                    "unit_price": 0.05,
                                    "on_hand_stock": 272,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "ok",
                                },
                                {
                                    "requested_text": "100 Glossy paper",
                                    "canonical_item_name": "Glossy paper",
                                    "quantity": 100,
                                    "unit_price": 0.20,
                                    "on_hand_stock": 587,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "unrequested!",
                                },
                            ],
                            "has_fulfillable_items": True,
                            "summary": "extra item",
                        },
                    )
                ]
            )

        ctx_extra = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            requested_quantities={"A4 paper": 100},
        )
        with self.assertRaises(UnexpectedModelBehavior):
            create_inventory_agent(FunctionModel(extra_model)).run_sync(
                "100 A4 paper", deps=ctx_extra
            )

        # 2. Explicitly empty requested_quantities={} rejects restock purchases.
        ctx_empty = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                requested_quantities={},
            )
        )
        self.assertFalse(place_restock_order(ctx_empty, "Flyers", 100)["ordered"])

        # 3. Calling check_item_stock without requested_quantity does NOT truncate a 500-unit restock to 1.
        ctx_default = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
            )
        )
        check_item_stock(ctx_default, "Poster paper")
        res = place_restock_order(ctx_default, "Poster paper", 500)
        self.assertTrue(res["ordered"])
        self.assertEqual(res["quantity"], 500)

    def test_affordability_fallback_drops_optional_buffer(self):
        # Drain cash down to $3.00 via a dummy stock order on another item.
        cash_now = self.backend.get_cash_balance("2025-04-01")
        drain = round(cash_now - 3.00, 2)
        self.backend.create_transaction("Table covers", "stock_orders", 1, drain, "2025-04-01")
        self.assertAlmostEqual(self.backend.get_cash_balance("2025-04-01"), 3.00, places=2)

        # A4 paper: 272 on hand, need 322 -> shortfall 50 ($2.50 affordable), buffered 185 ($9.25 not affordable).
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
            )
        )
        res = place_restock_order(
            ctx, "A4 paper", quantity=185, customer_requested_quantity=322
        )
        self.assertTrue(res["ordered"])
        self.assertEqual(res["quantity"], 50)
        self.assertAlmostEqual(res["cost"], 2.50, places=2)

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
            ctx,
            "Poster paper",
            500,
            deadline_date="2025-04-15",
            customer_requested_quantity=500,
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
                            tool_name="check_item_stock",
                            args={"item_name": "Poster paper", "requested_quantity": 500},
                            tool_call_id="chk1",
                        ),
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Poster paper", "quantity": 500, "customer_requested_quantity": 500},
                            tool_call_id="c1",
                        ),
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Poster paper", "quantity": 500, "customer_requested_quantity": 500},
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
                            args={"item_name": "Rolls of banner paper (36-inch width)", "quantity": 12000, "customer_requested_quantity": 12546},
                            tool_call_id="r1",
                        ),
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args={"item_name": "Table covers", "quantity": 20000, "customer_requested_quantity": 20736},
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

    def test_inventory_output_validator_blocks_fabricated_and_split_oversell(self):
        attempts = {"n": 0}

        def fake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            attempts["n"] += 1
            if attempts["n"] == 1:
                # Fabricated restocked status with restock_ordered=False and zero tool calls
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
                                        "restock_qty": 0,
                                        "restock_ordered": False,
                                        "estimated_delivery_date": "2025-04-05",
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
            if attempts["n"] == 2:
                # Check A4 stock (272 available), then try split oversell (250 + 250 = 500)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "A4 paper", "requested_quantity": 250},
                            tool_call_id="chk_a4",
                        ),
                    ]
                )
            if attempts["n"] == 3:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "request_date": "2025-04-01",
                                "deadline_date": "2025-04-15",
                                "items": [
                                    {
                                        "requested_text": "250 A4 paper",
                                        "canonical_item_name": "A4 paper",
                                        "quantity": 250,
                                        "unit_price": 0.05,
                                        "on_hand_stock": 272,
                                        "restock_qty": 0,
                                        "restock_ordered": False,
                                        "estimated_delivery_date": "2025-04-01",
                                        "status": "in_stock",
                                        "note": "line 1",
                                    },
                                    {
                                        "requested_text": "250 A4 paper",
                                        "canonical_item_name": "A4 paper",
                                        "quantity": 250,
                                        "unit_price": 0.05,
                                        "on_hand_stock": 272,
                                        "restock_qty": 0,
                                        "restock_ordered": False,
                                        "estimated_delivery_date": "2025-04-01",
                                        "status": "in_stock",
                                        "note": "line 2",
                                    },
                                ],
                                "has_fulfillable_items": True,
                                "summary": "oversell",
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
                                    "requested_text": "250 A4 paper",
                                    "canonical_item_name": "A4 paper",
                                    "quantity": 250,
                                    "unit_price": 0.05,
                                    "on_hand_stock": 272,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "Valid.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "Valid.",
                        },
                    )
                ]
            )

        agent = create_inventory_agent(FunctionModel(fake_model))
        ctx = OrderContext(
            backend=self.backend, request_date="2025-04-01", deadline_date="2025-04-15"
        )
        out = agent.run_sync("A4 paper", deps=ctx).output
        self.assertGreaterEqual(attempts["n"], 4)
        self.assertEqual(len(out.items), 1)
        self.assertEqual(out.items[0].quantity, 250)

    def test_inventory_validator_blocks_unstocked_in_stock_and_early_delivery(self):
        # 5000 Flyers marked in_stock when 0 exist must be rejected.
        from pydantic_ai import UnexpectedModelBehavior

        def fake_flyers(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not any(
                getattr(p, "part_kind", None) == "tool-return"
                for m in messages
                for p in m.parts
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "Flyers", "requested_quantity": 5000},
                            tool_call_id="chk_fly",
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
                                    "requested_text": "5000 Flyers",
                                    "canonical_item_name": "Flyers",
                                    "quantity": 5000,
                                    "unit_price": 0.15,
                                    "on_hand_stock": 0,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "bogus",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "bogus",
                        },
                    )
                ]
            )

        agent = create_inventory_agent(FunctionModel(fake_flyers))
        ctx = OrderContext(
            backend=self.backend, request_date="2025-04-01", deadline_date="2025-04-15"
        )
        with self.assertRaises(UnexpectedModelBehavior):
            agent.run_sync("5000 Flyers", deps=ctx)

    def test_inventory_validator_blocks_too_early_delivery_date(self):
        from pydantic_ai import UnexpectedModelBehavior

        # Restock 500 Poster paper on Apr 1 (arrives Apr 5), then try promising Apr 2.
        setup_ctx = DummyCtx(
            OrderContext(
                backend=self.backend, request_date="2025-04-01", deadline_date="2025-04-15"
            )
        )
        self.assertTrue(
            place_restock_order(
                setup_ctx, "Poster paper", 500, customer_requested_quantity=500
            )["ordered"]
        )

        def fake_early(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not any(
                getattr(p, "part_kind", None) == "tool-return"
                for m in messages
                for p in m.parts
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "Poster paper", "requested_quantity": 500},
                            tool_call_id="chk_p",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-02",
                            "deadline_date": "2025-04-10",
                            "items": [
                                {
                                    "requested_text": "500 Poster paper",
                                    "canonical_item_name": "Poster paper",
                                    "quantity": 500,
                                    "unit_price": 0.25,
                                    "on_hand_stock": 500,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-02",
                                    "status": "in_stock",
                                    "note": "too early",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "too early",
                        },
                    )
                ]
            )

        agent = create_inventory_agent(FunctionModel(fake_early))
        ctx = OrderContext(
            backend=self.backend, request_date="2025-04-02", deadline_date="2025-04-10"
        )
        with self.assertRaises(UnexpectedModelBehavior):
            agent.run_sync("500 Poster paper", deps=ctx)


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

    def test_quote_schema_rejects_non_finite_numbers(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuoteProposal(
                items=[],
                subtotal=0.0,
                discount_pct=0.0,
                discount_amount=0.0,
                final_total=float("nan"),
                discount_rationale="bad",
            )
        with self.assertRaises(ValidationError):
            QuoteProposal(
                items=[],
                subtotal=0.0,
                discount_pct=0.0,
                discount_amount=0.0,
                final_total=float("inf"),
                discount_rationale="bad",
            )

    def test_quoting_validator_rejects_altered_approved_quantities(self):
        from pydantic_ai import UnexpectedModelBehavior

        def wrong_qty_model(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            if not any(
                getattr(p, "part_kind", None) == "tool-return"
                for m in messages
                for p in m.parts
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="find_historical_quotes",
                            args={"search_terms": ["A4"]},
                            tool_call_id="h1",
                        ),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={"line_items": [{"item_name": "A4 paper", "quantity": 1}]},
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
                                    "quantity": 1,
                                    "unit_price": 0.05,
                                    "line_subtotal": 0.05,
                                    "discounted_line_total": 0.05,
                                }
                            ],
                            "subtotal": 0.05,
                            "discount_pct": 0.0,
                            "discount_amount": 0.0,
                            "final_total": 0.05,
                            "discount_rationale": "Standard.",
                            "historical_reference_note": "Checked.",
                        },
                    )
                ]
            )

        agent = create_quoting_agent(FunctionModel(wrong_qty_model))
        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            approved_quote_quantities={"A4 paper": 322},
        )
        with self.assertRaises(UnexpectedModelBehavior):
            agent.run_sync("Quote 322 A4 paper", deps=ctx)

    def test_quoting_validator_rejects_duplicate_lines(self):
        from pydantic_ai import UnexpectedModelBehavior

        def dup_quote_model(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            if not any(
                getattr(p, "part_kind", None) == "tool-return"
                for m in messages
                for p in m.parts
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="find_historical_quotes",
                            args={"search_terms": ["poster"]},
                            tool_call_id="h1",
                        ),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={
                                "line_items": [
                                    {"item_name": "Poster paper", "quantity": 50},
                                    {"item_name": "Poster paper", "quantity": 50},
                                ]
                            },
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
                                    "item_name": "Poster paper",
                                    "quantity": 50,
                                    "unit_price": 0.25,
                                    "line_subtotal": 12.5,
                                    "discounted_line_total": 12.5,
                                },
                                {
                                    "item_name": "Poster paper",
                                    "quantity": 50,
                                    "unit_price": 0.25,
                                    "line_subtotal": 12.5,
                                    "discounted_line_total": 12.5,
                                },
                            ],
                            "subtotal": 25.0,
                            "discount_pct": 0.0,
                            "discount_amount": 0.0,
                            "final_total": 25.0,
                            "discount_rationale": "Standard.",
                            "historical_reference_note": "Checked.",
                        },
                    )
                ]
            )

        agent = create_quoting_agent(FunctionModel(dup_quote_model))
        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            approved_quote_quantities={"Poster paper": 50},
        )
        with self.assertRaises(UnexpectedModelBehavior):
            agent.run_sync("Quote 50 Poster paper", deps=ctx)

    def test_quoting_validator_rejects_empty_approval_and_unscoped_duplicates(self):
        from pydantic_ai import UnexpectedModelBehavior

        def _mk_quote_model(lines_payload, subtotal):
            def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                if not any(
                    getattr(p, "part_kind", None) == "tool-return"
                    for m in messages
                    for p in m.parts
                ):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="find_historical_quotes",
                                args={"search_terms": ["poster"]},
                                tool_call_id="h1",
                            ),
                            ToolCallPart(
                                tool_name="calculate_itemized_quote",
                                args={
                                    "line_items": [
                                        {"item_name": x["item_name"], "quantity": x["quantity"]}
                                        for x in lines_payload
                                    ]
                                },
                                tool_call_id="q1",
                            ),
                        ]
                    )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "items": lines_payload,
                                "subtotal": subtotal,
                                "discount_pct": 0.0,
                                "discount_amount": 0.0,
                                "final_total": subtotal,
                                "discount_rationale": "Standard.",
                                "historical_reference_note": "Checked.",
                            },
                        )
                    ]
                )

            return _fn

        # Explicitly empty {} approval must reject non-empty 50-sheet quote.
        one_line = [
            {
                "item_name": "Poster paper",
                "quantity": 50,
                "unit_price": 0.25,
                "line_subtotal": 12.5,
                "discounted_line_total": 12.5,
            }
        ]
        ctx_empty = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            approved_quote_quantities={},
        )
        with self.assertRaises(UnexpectedModelBehavior):
            create_quoting_agent(FunctionModel(_mk_quote_model(one_line, 12.5))).run_sync(
                "Quote 50 Poster paper", deps=ctx_empty
            )

        # Duplicate canonical lines must be rejected even when approved_quote_quantities is None.
        dup_lines = one_line + one_line
        ctx_none = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            approved_quote_quantities=None,
        )
        with self.assertRaises(UnexpectedModelBehavior):
            create_quoting_agent(FunctionModel(_mk_quote_model(dup_lines, 25.0))).run_sync(
                "Quote Poster paper", deps=ctx_none
            )


class TestSalesFulfillment(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_review_financial_health_values_unseeded_purchases(self):
        # Purchase 500 Poster paper (unseeded SKU) at $0.25 = $125.00
        self.backend.create_transaction("Poster paper", "stock_orders", 500, 125.0, "2025-04-01")
        ctx = DummyCtx(OrderContext(backend=self.backend, request_date="2025-04-05"))
        tool_out = review_financial_health(ctx)
        self.assertTrue(ctx.deps.financial_health_checked)
        self.assertTrue(ctx.deps.financial_health_ok)
        # LLM receives only minimal operational status (no raw cash/asset figures).
        self.assertEqual(set(tool_out.keys()), {"as_of_date", "health_ok", "status", "note"})
        self.assertTrue(tool_out["health_ok"])
        snap = ctx.deps.financial_health_snapshot
        self.assertIsNotNone(snap)
        self.assertTrue(snap["internal_only"])
        self.assertAlmostEqual(snap["unseeded_inventory_value"], 125.0, places=2)
        self.assertAlmostEqual(snap["full_total_assets"], 50000.0, places=2)
        # Dummy $50k initial cash sale row excluded from top_selling_products
        self.assertTrue(
            all(p.get("item_name") is not None for p in snap["top_selling_products"])
        )

    def test_valid_sale_commits_updates_stock_and_cash(self):
        cash_before = self.backend.get_cash_balance("2025-04-01")
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"Glossy paper": {"quantity": 200, "total_price": 40.0}},
            )
        )
        review_financial_health(ctx)
        res = finalize_sale_transaction(ctx, "Glossy paper", 200, 40.0)
        self.assertTrue(res["committed"])
        self.assertEqual(res["remaining_stock"], 387)
        self.assertEqual(res["confirmed_delivery_date"], "2025-04-01")
        self.assertAlmostEqual(
            self.backend.get_cash_balance("2025-04-01") - cash_before, 40.0, places=2
        )
        tx = pd.read_sql(
            "SELECT transaction_type, units, price, transaction_date FROM transactions "
            "WHERE item_name='Glossy paper' AND transaction_type='sales'",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 1)
        self.assertEqual(tx["transaction_date"].iloc[0], "2025-04-01")

    def test_rejected_sales_write_zero_rows(self):
        cash_before = self.backend.get_cash_balance("2025-04-01")
        tx_before = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"Glossy paper": {"quantity": 100, "total_price": 20.0}},
            )
        )
        # Sale before review_financial_health must fail
        self.assertFalse(finalize_sale_transaction(ctx, "Glossy paper", 100, 20.0)["committed"])
        review_financial_health(ctx)
        # Non-catalog item (returns non-committed without polluting declined_sales)
        self.assertFalse(finalize_sale_transaction(ctx, "Balloons", 10, 5.0)["committed"])
        # Invalid tool arguments raise ModelRetry and do NOT record customer declines.
        with self.assertRaises(ModelRetry):
            finalize_sale_transaction(ctx, "Glossy paper", 0, 10.0)
        with self.assertRaises(ModelRetry):
            finalize_sale_transaction(ctx, "Glossy paper", 10, -5.0)
        with self.assertRaises(ModelRetry):
            finalize_sale_transaction(ctx, "Glossy paper", 10, float("nan"))
        # Unapproved SKU and mismatched price are retryable input errors, not declines.
        with self.assertRaises(ModelRetry):
            finalize_sale_transaction(ctx, "Cardstock", 100, 15.0)
        with self.assertRaises(ModelRetry):
            finalize_sale_transaction(ctx, "Glossy paper", 100, 99.0)
        self.assertEqual(ctx.deps.declined_sales, {})
        # Insufficient stock (unseeded item) IS a real customer decline
        ctx_unseeded = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"Construction paper": {"quantity": 500, "total_price": 35.0}},
            )
        )
        review_financial_health(ctx_unseeded)
        self.assertFalse(finalize_sale_transaction(ctx_unseeded, "Construction paper", 500, 35.0)["committed"])
        self.assertIn("Construction paper", ctx_unseeded.deps.declined_sales)
        # Missing approved_sale_lines (None and {})
        for missing in (None, {}):
            ctx_miss = DummyCtx(
                OrderContext(
                    backend=self.backend,
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    approved_sale_lines=missing,
                )
            )
            review_financial_health(ctx_miss)
            self.assertFalse(finalize_sale_transaction(ctx_miss, "Glossy paper", 100, 0.01)["committed"])
            self.assertEqual(ctx_miss.deps.declined_sales, {})

        tx_after = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        self.assertEqual(tx_after, tx_before)
        self.assertAlmostEqual(self.backend.get_cash_balance("2025-04-01"), cash_before, places=2)

    def test_unhealthy_financial_check_blocks_sales(self):
        # Drain cash negative with a dummy stock_order
        cash_now = self.backend.get_cash_balance("2025-04-01")
        self.backend.create_transaction("Table covers", "stock_orders", 1, round(cash_now + 50.0, 2), "2025-04-01")
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"Glossy paper": {"quantity": 100, "total_price": 20.0}},
            )
        )
        out = review_financial_health(ctx)
        self.assertFalse(out["health_ok"])
        sale_res = finalize_sale_transaction(ctx, "Glossy paper", 100, 20.0)
        self.assertFalse(sale_res["committed"])
        self.assertIn("Glossy paper", ctx.deps.declined_sales)

    def test_overlapping_faster_restock_sale_commits_on_apr_3(self):
        # Customer A buys & sells 500 Poster paper Apr 1 arriving Apr 5.
        self.backend.create_transaction("Poster paper", "stock_orders", 500, 125.0, "2025-04-01")
        self.backend.create_transaction("Poster paper", "sales", 500, 125.0, "2025-04-01")

        # Customer B orders 50 Poster paper Apr 2 due Apr 3 (faster restock).
        ctx_b = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-03",
                requested_quantities={"Poster paper": 50},
                approved_sale_lines={"Poster paper": {"quantity": 50, "total_price": 12.5}},
            )
        )
        self.assertTrue(place_restock_order(ctx_b, "Poster paper", 50)["ordered"])
        review_financial_health(ctx_b)
        sale_res = finalize_sale_transaction(ctx_b, "Poster paper", 50, 12.5)
        self.assertTrue(sale_res["committed"])
        self.assertEqual(sale_res["confirmed_delivery_date"], "2025-04-03")
        self.assertEqual(sale_res["remaining_stock"], 0)

    def test_mixed_delivery_dates_sale_confirms_apr_5(self):
        # A4 starts at 272. Apr 1: buy 185 (Apr 5), sell 322 -> 135 remaining arriving Apr 5.
        self.backend.create_transaction("A4 paper", "stock_orders", 185, 9.25, "2025-04-01")
        self.backend.create_transaction("A4 paper", "sales", 322, 16.10, "2025-04-01")

        ctx_b = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-02",
                deadline_date="2025-04-05",
                requested_quantities={"A4 paper": 185},
                approved_sale_lines={"A4 paper": {"quantity": 185, "total_price": 9.25}},
            )
        )
        self.assertTrue(place_restock_order(ctx_b, "A4 paper", 50)["ordered"])
        review_financial_health(ctx_b)
        sale_res = finalize_sale_transaction(ctx_b, "A4 paper", 185, 9.25)
        self.assertTrue(sale_res["committed"])
        self.assertEqual(sale_res["confirmed_delivery_date"], "2025-04-05")

    def test_intervening_sale_invalidates_stale_restock_receipt(self):
        # Initial A4: 272. Customer A buys 50 arriving Apr 2 (322 by Apr 2).
        ctx_a = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-02",
                requested_quantities={"A4 paper": 322},
                approved_sale_lines={"A4 paper": {"quantity": 322, "total_price": 16.10}},
            )
        )
        self.assertTrue(place_restock_order(ctx_a, "A4 paper", 50)["ordered"])
        # Another purchase arrives Apr 5 (+500), then Customer B immediately buys -200!
        self.backend.create_transaction("A4 paper", "stock_orders", 500, 25.0, "2025-04-01")
        self.backend.create_transaction("A4 paper", "sales", 200, 10.0, "2025-04-01")
        # Now physically available by Apr 2 is only 122 (< 322) -> MUST reject!
        review_financial_health(ctx_a)
        res = finalize_sale_transaction(ctx_a, "A4 paper", 322, 16.10)
        self.assertFalse(res["committed"])

    def test_post_insert_read_failure_does_not_double_charge_and_reconciles(self):
        orig_get_stock = self.backend.get_stock_level
        orig_create_tx = self.backend.create_transaction
        inserted = {"done": False, "failed_once": False}

        def tracking_create(*args, **kwargs):
            res = orig_create_tx(*args, **kwargs)
            inserted["done"] = True
            return res

        def flaky_stock(item_name, as_of_date):
            if inserted["done"] and not inserted["failed_once"]:
                inserted["failed_once"] = True
                raise RuntimeError("transient read error after insert")
            return orig_get_stock(item_name, as_of_date)

        flaky_backend = PaperCompanyBackend(
            db_engine=self.backend.db_engine,
            paper_supplies=self.backend.paper_supplies,
            create_transaction=tracking_create,
            get_all_inventory=self.backend.get_all_inventory,
            get_stock_level=flaky_stock,
            get_supplier_delivery_date=self.backend.get_supplier_delivery_date,
            get_cash_balance=self.backend.get_cash_balance,
            generate_financial_report=self.backend.generate_financial_report,
            search_quote_history=self.backend.search_quote_history,
        )
        ctx = DummyCtx(
            OrderContext(
                backend=flaky_backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
            )
        )
        review_financial_health(ctx)
        first = finalize_sale_transaction(ctx, "A4 paper", 100, 5.0)
        self.assertTrue(first["committed"])
        self.assertEqual(first["remaining_stock"], 172)
        # Retry must be skipped as duplicate (zero second DB row!)
        retry = finalize_sale_transaction(ctx, "A4 paper", 100, 5.0)
        self.assertFalse(retry["committed"])
        tx = pd.read_sql(
            "SELECT * FROM transactions WHERE item_name='A4 paper' AND transaction_type='sales'",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 1)
        # Deterministic receipt reconciliation
        receipt = build_receipt_from_context(ctx.deps)
        self.assertEqual(receipt.status, "fulfilled")
        self.assertEqual(receipt.total_charged, 5.0)
        self.assertEqual(receipt.expected_delivery_date, "2025-04-01")

    def test_parallel_duplicate_sale_commits_only_once(self):
        step = {"n": 0}

        def dup_sale_model(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="review_financial_health",
                            args={},
                            tool_call_id="rh1",
                        ),
                    ]
                )
            if step["n"] == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "Glossy paper", "quantity": 100, "price": 20.0},
                            tool_call_id="s1",
                        ),
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "Glossy paper", "quantity": 100, "price": 20.0},
                            tool_call_id="s2",
                        ),
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "fulfilled",
                            "lines": [
                                {
                                    "item_name": "Glossy paper",
                                    "quantity": 100,
                                    "total_price": 20.0,
                                    "committed": True,
                                    "remaining_stock": 487,
                                    "reason": "Order finalized.",
                                }
                            ],
                            "total_charged": 20.0,
                            "expected_delivery_date": "2025-04-01",
                            "customer_summary": "Your order for 100 Glossy paper is confirmed.",
                            "declined_items_summary": "",
                        },
                    )
                ]
            )

        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            approved_sale_lines={"Glossy paper": {"quantity": 100, "total_price": 20.0}},
        )
        out: FulfillmentReceipt = create_sales_fulfillment_agent(
            FunctionModel(dup_sale_model)
        ).run_sync("Finalize 100 Glossy paper", deps=ctx).output
        self.assertEqual(out.status, "fulfilled")
        tx = pd.read_sql(
            "SELECT * FROM transactions WHERE item_name='Glossy paper' AND transaction_type='sales'",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 1)

    def test_partial_fulfillment_and_omitted_approved_line_rejected(self):
        from pydantic_ai import UnexpectedModelBehavior

        # Legitimate partial fulfillment: A4 commits, Construction paper (0 stock) declines.
        def partial_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")]
                )
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "A4 paper", "quantity": 100, "price": 5.0},
                            tool_call_id="s1",
                        ),
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "Construction paper", "quantity": 500, "price": 35.0},
                            tool_call_id="s2",
                        ),
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "partially_fulfilled",
                            "lines": [
                                {
                                    "item_name": "A4 paper",
                                    "quantity": 100,
                                    "total_price": 5.0,
                                    "committed": True,
                                    "remaining_stock": 172,
                                    "reason": "Order finalized for 100 units.",
                                },
                                {
                                    "item_name": "Construction paper",
                                    "quantity": 500,
                                    "total_price": 0.0,
                                    "committed": False,
                                    "remaining_stock": 0,
                                    "reason": "Insufficient stock by deadline.",
                                },
                            ],
                            "total_charged": 5.0,
                            "expected_delivery_date": "2025-04-01",
                            "customer_summary": "A4 paper is confirmed for $5.00; Construction paper could not be fulfilled.",
                            "declined_items_summary": "Construction paper unavailable.",
                        },
                    )
                ]
            )

        ctx_p = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            approved_sale_lines={
                "A4 paper": {"quantity": 100, "total_price": 5.0},
                "Construction paper": {"quantity": 500, "total_price": 35.0},
            },
        )
        out = create_sales_fulfillment_agent(FunctionModel(partial_model)).run_sync(
            "Fulfill mixed order", deps=ctx_p
        ).output
        self.assertEqual(out.status, "partially_fulfilled")
        self.assertEqual(out.total_charged, 5.0)

        # Silently omitting second approved item (Glossy paper) must be rejected.
        def omit_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")]
                )
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "A4 paper", "quantity": 100, "price": 5.0},
                            tool_call_id="s1",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "fulfilled",
                            "lines": [
                                {
                                    "item_name": "A4 paper",
                                    "quantity": 100,
                                    "total_price": 5.0,
                                    "committed": True,
                                    "remaining_stock": 172,
                                    "reason": "Done.",
                                }
                            ],
                            "total_charged": 5.0,
                            "expected_delivery_date": "2025-04-01",
                            "customer_summary": "Your entire order is confirmed.",
                            "declined_items_summary": "",
                        },
                    )
                ]
            )

        b2, p2 = _make_isolated_backend()
        try:
            ctx_o = OrderContext(
                backend=b2,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={
                    "A4 paper": {"quantity": 100, "total_price": 5.0},
                    "Glossy paper": {"quantity": 100, "total_price": 20.0},
                },
            )
            with self.assertRaises(UnexpectedModelBehavior):
                create_sales_fulfillment_agent(FunctionModel(omit_model)).run_sync(
                    "Fulfill two items", deps=ctx_o
                )
        finally:
            b2.db_engine.dispose()
            if os.path.exists(p2):
                os.remove(p2)

    def test_sales_validator_blocks_leaks_bad_dates_bad_stock_and_skipped_health(self):
        from pydantic_ai import UnexpectedModelBehavior

        # 1. Skipped review_financial_health
        def no_health(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "rejected",
                            "lines": [],
                            "total_charged": 0.0,
                            "expected_delivery_date": None,
                            "customer_summary": "Unable to fulfill.",
                            "declined_items_summary": "Out of stock.",
                        },
                    )
                ]
            )

        with self.assertRaises(UnexpectedModelBehavior):
            create_sales_fulfillment_agent(FunctionModel(no_health)).run_sync(
                "Reject", deps=OrderContext(backend=self.backend, request_date="2025-04-01")
            )

        # 2. Leak in customer_summary, leak in line.reason, fabricated remaining_stock, wrong delivery date
        bad_cases = [
            # (summary, line_reason, remaining_stock, expected_delivery, commit_real)
            ("Funds on hand: $45,059.70. Confirmed.", "Finalized.", 172, "2025-04-01", True),
            ("Order confirmed.", "Cash balance $45,059.70", 172, "2025-04-01", True),
            ("Order confirmed.", "Finalized.", 999, "2025-04-01", True),
            ("Order confirmed.", "Finalized.", 172, "2025-04-12", True),
            ("Unable to fulfill.", "No stock.", 0, "2025-04-05", False),
        ]
        for summary, reason, rem_stock, exp_date, commit_real in bad_cases:
            b_tmp, p_tmp = _make_isolated_backend()
            try:
                approved = (
                    {"A4 paper": {"quantity": 100, "total_price": 5.0}}
                    if commit_real
                    else {"Construction paper": {"quantity": 500, "total_price": 35.0}}
                )

                def _mk_case(s_msg, r_msg, stock_val, d_val, do_commit):
                    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                        done = [
                            p.tool_name
                            for m in messages
                            for p in m.parts
                            if getattr(p, "part_kind", None) == "tool-return"
                        ]
                        if "review_financial_health" not in done:
                            return ModelResponse(
                                parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")]
                            )
                        if "finalize_sale_transaction" not in done:
                            if do_commit:
                                return ModelResponse(
                                    parts=[
                                        ToolCallPart(
                                            tool_name="finalize_sale_transaction",
                                            args={"item_name": "A4 paper", "quantity": 100, "price": 5.0},
                                            tool_call_id="s1",
                                        )
                                    ]
                                )
                            return ModelResponse(
                                parts=[
                                    ToolCallPart(
                                        tool_name="finalize_sale_transaction",
                                        args={"item_name": "Construction paper", "quantity": 500, "price": 35.0},
                                        tool_call_id="s1",
                                    )
                                ]
                            )
                        item_name = "A4 paper" if do_commit else "Construction paper"
                        qty = 100 if do_commit else 500
                        price = 5.0 if do_commit else 0.0
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="final_result",
                                    args={
                                        "status": "fulfilled" if do_commit else "rejected",
                                        "lines": [
                                            {
                                                "item_name": item_name,
                                                "quantity": qty,
                                                "total_price": price,
                                                "committed": do_commit,
                                                "remaining_stock": stock_val,
                                                "reason": r_msg,
                                            }
                                        ],
                                        "total_charged": price,
                                        "expected_delivery_date": d_val,
                                        "customer_summary": s_msg,
                                        "declined_items_summary": "" if do_commit else "Out of stock.",
                                    },
                                )
                            ]
                        )

                    return _fn

                ctx_c = OrderContext(
                    backend=b_tmp,
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    approved_sale_lines=approved,
                )
                with self.assertRaises(UnexpectedModelBehavior, msg=f"Should reject {(summary, reason, rem_stock, exp_date)}"):
                    create_sales_fulfillment_agent(
                        FunctionModel(_mk_case(summary, reason, rem_stock, exp_date, commit_real))
                    ).run_sync("Test", deps=ctx_c)
            finally:
                b_tmp.db_engine.dispose()
                if os.path.exists(p_tmp):
                    os.remove(p_tmp)

    def test_build_receipt_from_context_reports_unattempted_approved_lines(self):
        ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={
                    "A4 paper": {"quantity": 100, "total_price": 5.0},
                    "Glossy paper": {"quantity": 100, "total_price": 20.0},
                },
            )
        )
        review_financial_health(ctx)
        self.assertTrue(finalize_sale_transaction(ctx, "A4 paper", 100, 5.0)["committed"])
        receipt = build_receipt_from_context(ctx.deps)
        self.assertEqual(receipt.status, "partially_fulfilled")
        self.assertEqual(receipt.total_charged, 5.0)
        self.assertEqual(receipt.expected_delivery_date, "2025-04-01")
        by_name = {line.item_name: line for line in receipt.lines}
        self.assertEqual(set(by_name.keys()), {"A4 paper", "Glossy paper"})
        self.assertTrue(by_name["A4 paper"].committed)
        self.assertFalse(by_name["Glossy paper"].committed)
        self.assertEqual(by_name["Glossy paper"].quantity, 100)
        self.assertEqual(by_name["Glossy paper"].total_price, 0.0)
        self.assertTrue(by_name["Glossy paper"].reason.strip())
        self.assertIn("Glossy paper", receipt.declined_items_summary)

        # Zero committed with approved lines -> rejected with unattempted line listed.
        ctx_none = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            approved_sale_lines={"Glossy paper": {"quantity": 50, "total_price": 10.0}},
        )
        r_none = build_receipt_from_context(ctx_none)
        self.assertEqual(r_none.status, "rejected")
        self.assertIsNone(r_none.expected_delivery_date)
        self.assertEqual(len(r_none.lines), 1)
        self.assertFalse(r_none.lines[0].committed)

    def test_create_transaction_error_after_commit_reconciles_without_double_charge(self):
        # Case 1: create_transaction inserts row then raises (simulating last_insert_rowid failure).
        orig_create_tx = self.backend.create_transaction
        fail_state = {"fail_once": True}

        def failing_after_insert(item_name, tx_type, qty, price, date):
            row_id = orig_create_tx(item_name, tx_type, qty, price, date)
            if tx_type == "sales" and fail_state["fail_once"]:
                fail_state["fail_once"] = False
                raise RuntimeError("simulated last_insert_rowid failure after commit")
            return row_id

        backend_flaky = PaperCompanyBackend(
            db_engine=self.backend.db_engine,
            paper_supplies=self.backend.paper_supplies,
            create_transaction=failing_after_insert,
            get_all_inventory=self.backend.get_all_inventory,
            get_stock_level=self.backend.get_stock_level,
            get_supplier_delivery_date=self.backend.get_supplier_delivery_date,
            get_cash_balance=self.backend.get_cash_balance,
            generate_financial_report=self.backend.generate_financial_report,
            search_quote_history=self.backend.search_quote_history,
        )
        ctx = DummyCtx(
            OrderContext(
                backend=backend_flaky,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
            )
        )
        review_financial_health(ctx)
        res = finalize_sale_transaction(ctx, "A4 paper", 100, 5.0)
        self.assertTrue(res["committed"])
        self.assertEqual(res["remaining_stock"], 172)
        self.assertEqual(ctx.deps.uncertain_sales, {})
        # Retry in same context must skip duplicate.
        retry = finalize_sale_transaction(ctx, "A4 paper", 100, 5.0)
        self.assertFalse(retry["committed"])
        tx = pd.read_sql(
            "SELECT * FROM transactions WHERE item_name='A4 paper' AND transaction_type='sales'",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 1)

        # Case 2: If post-error reconciliation query also fails transiently, uncertain_sales
        # persists so the next same-context retry reconciles instead of inserting twice.
        from unittest.mock import patch
        from sales_team.agents import sales as sales_mod

        b2, p2 = _make_isolated_backend()
        try:
            orig_create_2 = b2.create_transaction
            orig_count = sales_mod._count_matching_sales
            state2 = {"tx_fail": True, "count_fail": False}

            def failing_tx_2(item_name, tx_type, qty, price, date):
                row_id = orig_create_2(item_name, tx_type, qty, price, date)
                if tx_type == "sales" and state2["tx_fail"]:
                    state2["tx_fail"] = False
                    state2["count_fail"] = True
                    raise RuntimeError("post-insert error")
                return row_id

            def flaky_count(*args, **kwargs):
                if state2["count_fail"]:
                    state2["count_fail"] = False
                    raise RuntimeError("transient count error")
                return orig_count(*args, **kwargs)

            backend2 = PaperCompanyBackend(
                db_engine=b2.db_engine,
                paper_supplies=b2.paper_supplies,
                create_transaction=failing_tx_2,
                get_all_inventory=b2.get_all_inventory,
                get_stock_level=b2.get_stock_level,
                get_supplier_delivery_date=b2.get_supplier_delivery_date,
                get_cash_balance=b2.get_cash_balance,
                generate_financial_report=b2.generate_financial_report,
                search_quote_history=b2.search_quote_history,
            )
            ctx2 = DummyCtx(
                OrderContext(
                    backend=backend2,
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
                )
            )
            review_financial_health(ctx2)
            with patch.object(sales_mod, "_count_matching_sales", side_effect=flaky_count):
                with self.assertRaises(UnresolvedSaleError):
                    finalize_sale_transaction(ctx2, "A4 paper", 100, 5.0)
                self.assertIn("A4 paper", ctx2.deps.uncertain_sales)
                recovered = finalize_sale_transaction(ctx2, "A4 paper", 100, 5.0)
            self.assertTrue(recovered["committed"])
            self.assertEqual(ctx2.deps.uncertain_sales, {})
            tx2 = pd.read_sql(
                "SELECT * FROM transactions WHERE item_name='A4 paper' AND transaction_type='sales'",
                b2.db_engine,
            )
            self.assertEqual(len(tx2), 1)
        finally:
            b2.db_engine.dispose()
            if os.path.exists(p2):
                os.remove(p2)

    def test_build_receipt_reconciles_uncertain_sale_and_refuses_when_still_unverified(self):
        from unittest.mock import patch
        from sales_team.agents import sales as sales_mod

        orig_create = self.backend.create_transaction
        orig_count = sales_mod._count_matching_sales
        state = {"tx_fail": True, "count_fail": False}

        def failing_after_commit(item_name, tx_type, qty, price, date):
            row_id = orig_create(item_name, tx_type, qty, price, date)
            if tx_type == "sales" and state["tx_fail"]:
                state["tx_fail"] = False
                state["count_fail"] = True
                raise RuntimeError("rowid failed after commit")
            return row_id

        def maybe_fail_count(*args, **kwargs):
            if state["count_fail"]:
                raise RuntimeError("count read unavailable")
            return orig_count(*args, **kwargs)

        backend = PaperCompanyBackend(
            db_engine=self.backend.db_engine,
            paper_supplies=self.backend.paper_supplies,
            create_transaction=failing_after_commit,
            get_all_inventory=self.backend.get_all_inventory,
            get_stock_level=self.backend.get_stock_level,
            get_supplier_delivery_date=self.backend.get_supplier_delivery_date,
            get_cash_balance=self.backend.get_cash_balance,
            generate_financial_report=self.backend.generate_financial_report,
            search_quote_history=self.backend.search_quote_history,
        )
        ctx = DummyCtx(
            OrderContext(
                backend=backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
            )
        )
        review_financial_health(ctx)
        with patch.object(sales_mod, "_count_matching_sales", side_effect=maybe_fail_count):
            with self.assertRaises(UnresolvedSaleError):
                finalize_sale_transaction(ctx, "A4 paper", 100, 5.0)
            # While still unverifiable, build_receipt_from_context MUST refuse to emit rejected/$0.
            with self.assertRaises(UnresolvedSaleError):
                build_receipt_from_context(ctx.deps)
            # Once read recovers, receipt reconciles and reports the real $5.00 sale.
            state["count_fail"] = False
            receipt = build_receipt_from_context(ctx.deps)

        self.assertEqual(receipt.status, "fulfilled")
        self.assertEqual(receipt.total_charged, 5.0)
        self.assertEqual(ctx.deps.uncertain_sales, {})
        self.assertEqual(len(ctx.deps.committed_sales), 1)
        self.assertEqual(receipt.lines[0].committed, True)

    def test_unresolved_sale_blocks_cross_request_theft_and_reconciles_fairly(self):
        from unittest.mock import patch
        from sales_team.agents import sales as sales_mod

        orig_create_a = self.backend.create_transaction
        orig_count = sales_mod._count_matching_sales
        state = {"fail_before_insert": True, "count_fail": False}

        def failing_before_insert(item_name, tx_type, qty, price, date):
            if tx_type == "sales" and state["fail_before_insert"]:
                state["fail_before_insert"] = False
                state["count_fail"] = True
                raise RuntimeError("failed before inserting")
            return orig_create_a(item_name, tx_type, qty, price, date)

        def maybe_fail_count(*args, **kwargs):
            if state["count_fail"]:
                raise RuntimeError("transient read error")
            return orig_count(*args, **kwargs)

        backend_a = PaperCompanyBackend(
            db_engine=self.backend.db_engine,
            paper_supplies=self.backend.paper_supplies,
            create_transaction=failing_before_insert,
            get_all_inventory=self.backend.get_all_inventory,
            get_stock_level=self.backend.get_stock_level,
            get_supplier_delivery_date=self.backend.get_supplier_delivery_date,
            get_cash_balance=self.backend.get_cash_balance,
            generate_financial_report=self.backend.generate_financial_report,
            search_quote_history=self.backend.search_quote_history,
        )
        ctx_a = DummyCtx(
            OrderContext(
                backend=backend_a,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
            )
        )
        ctx_b = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
            )
        )
        review_financial_health(ctx_a)
        review_financial_health(ctx_b)

        with patch.object(sales_mod, "_count_matching_sales", side_effect=maybe_fail_count):
            # A fails before insert and cannot verify outcome.
            with self.assertRaises(UnresolvedSaleError):
                finalize_sale_transaction(ctx_a, "A4 paper", 100, 5.0)
            # While A is still unresolved, B MUST NOT commit a matching sale.
            with self.assertRaises(UnresolvedSaleError):
                finalize_sale_transaction(ctx_b, "A4 paper", 100, 5.0)

            # Once count reads recover (showing 0 rows), B clears A's uncommitted marker and commits.
            state["count_fail"] = False
            res_b = finalize_sale_transaction(ctx_b, "A4 paper", 100, 5.0)
            self.assertTrue(res_b["committed"])
            self.assertEqual(ctx_a.deps.committed_sales, {})
            self.assertEqual(ctx_a.deps.uncertain_sales, {})

            # A retries and MUST NOT steal B's sale: it writes its own distinct row (2 rows total).
            res_a = finalize_sale_transaction(ctx_a, "A4 paper", 100, 5.0)
            self.assertTrue(res_a["committed"])
            self.assertEqual(res_a["remaining_stock"], 72)

        tx = pd.read_sql(
            "SELECT * FROM transactions WHERE item_name='A4 paper' AND transaction_type='sales'",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 2)


    def test_intervening_sales_zero_out_new_batch_when_prior_stock_was_zero(self):
        # Poster paper starts at 0. Customer A buys 50 arriving Apr 2.
        ctx_a = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-02",
                requested_quantities={"Poster paper": 50},
                approved_sale_lines={"Poster paper": {"quantity": 50, "total_price": 12.5}},
            )
        )
        self.assertTrue(place_restock_order(ctx_a, "Poster paper", 50)["ordered"])
        # Another request sells all 50, then buys 500 arriving Apr 5.
        self.backend.create_transaction("Poster paper", "sales", 50, 12.5, "2025-04-01")
        self.backend.create_transaction("Poster paper", "stock_orders", 500, 125.0, "2025-04-01")

        # Customer A's receipt MUST now show 0 available by Apr 2 and reject the sale.
        receipt = ctx_a.deps.restock_receipts["Poster paper"]
        avail, earliest = evaluate_post_restock_availability(
            receipt, "2025-04-01", "2025-04-02", needed_qty=50, intervening_sales=50
        )
        self.assertEqual(avail, 0)
        self.assertIsNone(earliest)

        review_financial_health(ctx_a)
        sale_res = finalize_sale_transaction(ctx_a, "Poster paper", 50, 12.5)
        self.assertFalse(sale_res["committed"])
        self.assertIn("Poster paper", ctx_a.deps.declined_sales)

    def test_sales_validator_rejects_fabricated_declined_line_and_bad_decline_details(self):
        from pydantic_ai import UnexpectedModelBehavior

        # Fabricated declined line of 777 units / $123 for an approved 100-unit line.
        bad_declines = [
            (777, 123.0, 0, "Made up decline."),
            (500, 10.0, 0, "Non-zero charge on decline."),
            (500, 0.0, 99, "Wrong remaining stock on decline."),
            (500, 0.0, 0, "   "),
        ]
        for d_qty, d_price, d_stock, d_reason in bad_declines:
            b_tmp, p_tmp = _make_isolated_backend()
            try:
                def _mk_bad_decline(q_val, p_val, s_val, r_val):
                    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                        done = [
                            p.tool_name
                            for m in messages
                            for p in m.parts
                            if getattr(p, "part_kind", None) == "tool-return"
                        ]
                        if "review_financial_health" not in done:
                            return ModelResponse(
                                parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")]
                            )
                        if "finalize_sale_transaction" not in done:
                            return ModelResponse(
                                parts=[
                                    ToolCallPart(
                                        tool_name="finalize_sale_transaction",
                                        args={"item_name": "Construction paper", "quantity": 500, "price": 35.0},
                                        tool_call_id="s1",
                                    )
                                ]
                            )
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="final_result",
                                    args={
                                        "status": "rejected",
                                        "lines": [
                                            {
                                                "item_name": "Construction paper",
                                                "quantity": q_val,
                                                "total_price": p_val,
                                                "committed": False,
                                                "remaining_stock": s_val,
                                                "reason": r_val,
                                            }
                                        ],
                                        "total_charged": 0.0,
                                        "expected_delivery_date": None,
                                        "customer_summary": "Unable to fulfill.",
                                        "declined_items_summary": "Out of stock.",
                                    },
                                )
                            ]
                        )

                    return _fn

                ctx_d = OrderContext(
                    backend=b_tmp,
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    approved_sale_lines={"Construction paper": {"quantity": 500, "total_price": 35.0}},
                )
                with self.assertRaises(UnexpectedModelBehavior, msg=f"Should reject {(d_qty, d_price, d_stock, d_reason)}"):
                    create_sales_fulfillment_agent(
                        FunctionModel(_mk_bad_decline(d_qty, d_price, d_stock, d_reason))
                    ).run_sync("Test bad decline", deps=ctx_d)
            finally:
                b_tmp.db_engine.dispose()
                if os.path.exists(p_tmp):
                    os.remove(p_tmp)

        # Also reject fabricated declined line when declined_sales is completely empty.
        def bogus_extra_decline(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")]
                )
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "A4 paper", "quantity": 100, "price": 5.0},
                            tool_call_id="s1",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "partially_fulfilled",
                            "lines": [
                                {
                                    "item_name": "A4 paper",
                                    "quantity": 100,
                                    "total_price": 5.0,
                                    "committed": True,
                                    "remaining_stock": 172,
                                    "reason": "Finalized.",
                                },
                                {
                                    "item_name": "Glossy paper",
                                    "quantity": 777,
                                    "total_price": 123.0,
                                    "committed": False,
                                    "remaining_stock": 0,
                                    "reason": "Fabricated.",
                                },
                            ],
                            "total_charged": 5.0,
                            "expected_delivery_date": "2025-04-01",
                            "customer_summary": "Partial.",
                            "declined_items_summary": "Fabricated.",
                        },
                    )
                ]
            )

        ctx_extra = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            approved_sale_lines={"A4 paper": {"quantity": 100, "total_price": 5.0}},
        )
        with self.assertRaises(UnexpectedModelBehavior):
            create_sales_fulfillment_agent(
                FunctionModel(bogus_extra_decline)
            ).run_sync("Test extra decline", deps=ctx_extra)



class TestOrchestratorPipeline(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def _build_stub_inventory_agent(self, items_spec, has_fulfillable, restock_spec=None):
        def inv_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "check_item_stock" not in done and any(
                x["canonical_item_name"] is not None and x["status"] != "ambiguous_unit"
                for x in items_spec
            ):
                calls = [
                    ToolCallPart(
                        tool_name="check_item_stock",
                        args={
                            "item_name": x["canonical_item_name"],
                            "requested_quantity": x["quantity"],
                        },
                        tool_call_id=f"chk_{i}",
                    )
                    for i, x in enumerate(items_spec)
                    if x["canonical_item_name"] is not None and x["status"] != "ambiguous_unit"
                ]
                return ModelResponse(parts=calls)
            if restock_spec and "place_restock_order" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="place_restock_order",
                            args=restock_spec,
                            tool_call_id="rst_1",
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
                            "items": items_spec,
                            "has_fulfillable_items": has_fulfillable,
                            "summary": "Inventory checked.",
                        },
                    )
                ]
            )

        return create_inventory_agent(FunctionModel(inv_model))

    def _build_stub_quoting_agent(self, line_items, called_flag=None):
        def quo_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if called_flag is not None:
                called_flag["quoting"] += 1
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "calculate_itemized_quote" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="find_historical_quotes",
                            args={"search_terms": ["paper"]},
                            tool_call_id="hq_1",
                        ),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={"line_items": line_items},
                            tool_call_id="cq_1",
                        ),
                    ]
                )
            calc_out = None
            for m in messages:
                for p in m.parts:
                    if getattr(p, "part_kind", None) == "tool-return" and p.tool_name == "calculate_itemized_quote":
                        calc_out = p.content
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": calc_out["items"],
                            "subtotal": calc_out["subtotal"],
                            "discount_pct": calc_out["discount_pct"],
                            "discount_amount": calc_out["discount_amount"],
                            "final_total": calc_out["final_total"],
                            "discount_rationale": calc_out["discount_rationale"],
                            "historical_reference_note": "Reviewed history.",
                        },
                    )
                ]
            )

        return create_quoting_agent(FunctionModel(quo_model))

    def _build_stub_sales_agent(self, sale_calls, final_args_fn, called_flag=None):
        def sal_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if called_flag is not None:
                called_flag["sales"] += 1
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="review_financial_health",
                            args={},
                            tool_call_id="rh_1",
                        )
                    ]
                )
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args=call,
                            tool_call_id=f"fs_{i}",
                        )
                        for i, call in enumerate(sale_calls)
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=final_args_fn(messages),
                    )
                ]
            )

        return create_sales_fulfillment_agent(FunctionModel(sal_model))

    def test_extract_request_and_deadline_dates_all_sample_rows(self):
        df = pd.read_csv("quote_requests_sample.csv")
        self.assertEqual(len(df), 20)
        for idx, row in df.iterrows():
            req_dt = pd.to_datetime(row["request_date"], format="%m/%d/%y").strftime("%Y-%m-%d")
            wrapped = f"{row['request']} (Date of request: {req_dt})"
            self.assertEqual(extract_request_date(wrapped), req_dt, f"Row {idx+1} request date mismatch")
            dl = extract_deadline_date(wrapped)
            self.assertIsNotNone(dl, f"Row {idx+1} missing deadline")
            self.assertRegex(dl, r"^\d{4}-\d{2}-\d{2}$", f"Row {idx+1} bad format: {dl}")
            self.assertGreaterEqual(dl, req_dt, f"Row {idx+1} deadline before request date")
        # Spot check non-April-15 rows
        self.assertEqual(extract_deadline_date(df.iloc[8]["request"]), "2025-04-10")
        self.assertEqual(extract_deadline_date(df.iloc[12]["request"]), "2025-04-10")
        self.assertEqual(extract_deadline_date(df.iloc[18]["request"]), "2025-04-20")
        self.assertEqual(extract_deadline_date(df.iloc[19]["request"]), "2025-05-15")
        # Request date alone must NOT be mistaken for a deadline.
        self.assertIsNone(extract_deadline_date("Need 100 A4 paper (Date of request: 2025-04-01)"))

    def test_end_to_end_happy_path_mutates_db_and_returns_safe_response(self):
        cash_before = self.backend.get_cash_balance("2025-04-01")
        inv_agent = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "100 sheets of A4 glossy paper",
                    "canonical_item_name": "Glossy paper",
                    "quantity": 100,
                    "unit_price": 0.20,
                    "on_hand_stock": 587,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "In stock.",
                }
            ],
            has_fulfillable=True,
        )
        quo_agent = self._build_stub_quoting_agent(
            [{"item_name": "Glossy paper", "quantity": 100}]
        )
        sal_agent = self._build_stub_sales_agent(
            [{"item_name": "Glossy paper", "quantity": 100, "price": 20.0}],
            lambda _msgs: {
                "status": "fulfilled",
                "lines": [
                    {
                        "item_name": "Glossy paper",
                        "quantity": 100,
                        "total_price": 20.0,
                        "committed": True,
                        "remaining_stock": 487,
                        "reason": "Order finalized for 100 units; delivery 2025-04-01.",
                    }
                ],
                "total_charged": 20.0,
                "expected_delivery_date": "2025-04-01",
                "customer_summary": "Confirmed for $20.00, delivering 2025-04-01.",
                "declined_items_summary": "",
            },
        )

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [
                                    {"requested_text": "100 sheets of A4 glossy paper", "quantity": 100}
                                ],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_quote_generation",
                            args={"customer_context": "office ceremony"},
                            tool_call_id="dq_1",
                        )
                    ]
                )
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_sales_fulfillment",
                            args={},
                            tool_call_id="ds_1",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    TextPart(
                        "Order fulfilled! 100 sheets of Glossy paper for a total charged of "
                        "$20.00. Standard pricing applied. Expected delivery: April 1, 2025."
                    )
                ]
            )

        orch = create_orchestrator_agent(
            FunctionModel(orch_model), inv_agent, quo_agent, sal_agent
        )
        resp = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch,
            request_text="Please send 100 sheets of A4 glossy paper by April 15, 2025. (Date of request: 2025-04-01)",
            customer_context="office manager organizing ceremony",
        )
        self.assertIn("20.00", resp)
        self.assertAlmostEqual(
            self.backend.get_cash_balance("2025-04-01") - cash_before, 20.0, places=2
        )
        stock_df = self.backend.get_stock_level("Glossy paper", "2025-04-01")
        self.assertEqual(int(stock_df["current_stock"].iloc[0]), 487)

    def test_ambiguous_unit_and_non_catalog_separated_and_restock_blocked(self):
        # Mix: 100 Glossy paper (fulfillable), 500 reams of printer paper (ambiguous_unit),
        # and 200 balloons (non-catalog).
        inv_agent = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "100 sheets of glossy paper",
                    "canonical_item_name": "Glossy paper",
                    "quantity": 100,
                    "unit_price": 0.20,
                    "on_hand_stock": 587,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "In stock.",
                },
                {
                    "requested_text": "500 reams of printer paper",
                    "canonical_item_name": "Standard copy paper",
                    "quantity": 500,
                    "unit_price": 0.04,
                    "on_hand_stock": 0,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": None,
                    "status": "ambiguous_unit",
                    "note": "Please confirm whether 500 reams means 250,000 sheets or 500 units.",
                },
                {
                    "requested_text": "200 balloons",
                    "canonical_item_name": None,
                    "quantity": 200,
                    "unit_price": None,
                    "on_hand_stock": 0,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": None,
                    "status": "unavailable",
                    "note": "Balloons are not carried in our catalog.",
                },
            ],
            has_fulfillable=True,
        )
        quo_agent = self._build_stub_quoting_agent(
            [{"item_name": "Glossy paper", "quantity": 100}]
        )
        sal_agent = self._build_stub_sales_agent(
            [{"item_name": "Glossy paper", "quantity": 100, "price": 20.0}],
            lambda _msgs: {
                "status": "fulfilled",
                "lines": [
                    {
                        "item_name": "Glossy paper",
                        "quantity": 100,
                        "total_price": 20.0,
                        "committed": True,
                        "remaining_stock": 487,
                        "reason": "Finalized.",
                    }
                ],
                "total_charged": 20.0,
                "expected_delivery_date": "2025-04-01",
                "customer_summary": "Glossy paper finalized.",
                "declined_items_summary": "",
            },
        )

        # Direct restock guard: ambiguous_unit_items cannot be restocked.
        amb_ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                requested_quantities={"Glossy paper": 100},
                ambiguous_unit_items={"Standard copy paper": 500},
            )
        )
        blocked = place_restock_order(amb_ctx, "Standard copy paper", 500)
        self.assertFalse(blocked["ordered"])
        self.assertIn("ambiguous", blocked["reason"].lower())

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [
                                    {"requested_text": "100 sheets of glossy paper", "quantity": 100},
                                    {"requested_text": "500 reams of printer paper", "quantity": 500},
                                    {"requested_text": "200 balloons", "quantity": 200},
                                ],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq_1")]
                )
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds_1")]
                )
            return ModelResponse(
                parts=[
                    TextPart(
                        "Partially fulfilled: 100 Glossy paper confirmed for $20.00 (expected delivery 2025-04-01). "
                        "500 reams of printer paper requires unit clarification; 200 balloons are not carried."
                    )
                ]
            )

        orch = create_orchestrator_agent(
            FunctionModel(orch_model), inv_agent, quo_agent, sal_agent
        )
        resp = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch,
            request_text=(
                "100 sheets of glossy paper, 500 reams of printer paper, and 200 balloons "
                "by April 15, 2025. (Date of request: 2025-04-01)"
            ),
        )
        self.assertIn("20.00", resp)
        self.assertIn("clarification", resp.lower())
        tx = pd.read_sql(
            "SELECT item_name, transaction_type FROM transactions WHERE transaction_date='2025-04-01'",
            self.backend.db_engine,
        )
        self.assertEqual(list(tx["item_name"]), ["Glossy paper"])

    def test_full_rejection_skips_quoting_and_sales_and_writes_zero_rows(self):
        counts = {"quoting": 0, "sales": 0}
        tx_before = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        inv_agent = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "200 balloons",
                    "canonical_item_name": None,
                    "quantity": 200,
                    "unit_price": None,
                    "on_hand_stock": 0,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": None,
                    "status": "unavailable",
                    "note": "Balloons are not in our catalog.",
                }
            ],
            has_fulfillable=False,
        )
        quo_agent = self._build_stub_quoting_agent([], called_flag=counts)
        sal_agent = self._build_stub_sales_agent([], lambda _m: {}, called_flag=counts)

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [
                                    {"requested_text": "200 balloons", "quantity": 200}
                                ],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    TextPart(
                        "Unable to fulfill your request: balloons are not carried in our catalog. "
                        "No items were committed and no charge was made."
                    )
                ]
            )

        orch = create_orchestrator_agent(
            FunctionModel(orch_model), inv_agent, quo_agent, sal_agent
        )
        resp = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch,
            request_text="200 balloons by April 15, 2025. (Date of request: 2025-04-01)",
        )
        self.assertIn("not carried", resp.lower())
        self.assertEqual(counts["quoting"], 0)
        self.assertEqual(counts["sales"], 0)
        tx_after = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        self.assertEqual(tx_after, tx_before)

    def test_unresolved_sale_error_surfaces_pending_verification_and_blocks_definitive_claims(self):
        from unittest.mock import patch
        from sales_team.agents import sales as sales_mod

        orig_create = self.backend.create_transaction
        orig_count = sales_mod._count_matching_sales
        state = {"fail_tx": True, "fail_count": False}

        def failing_tx(item_name, tx_type, qty, price, date):
            rid = orig_create(item_name, tx_type, qty, price, date)
            if tx_type == "sales" and state["fail_tx"]:
                state["fail_tx"] = False
                state["fail_count"] = True
                raise RuntimeError("post-insert rowid failure")
            return rid

        def failing_count(*args, **kwargs):
            if state["fail_count"]:
                raise RuntimeError("count read still down")
            return orig_count(*args, **kwargs)

        flaky_backend = PaperCompanyBackend(
            db_engine=self.backend.db_engine,
            paper_supplies=self.backend.paper_supplies,
            create_transaction=failing_tx,
            get_all_inventory=self.backend.get_all_inventory,
            get_stock_level=self.backend.get_stock_level,
            get_supplier_delivery_date=self.backend.get_supplier_delivery_date,
            get_cash_balance=self.backend.get_cash_balance,
            generate_financial_report=self.backend.generate_financial_report,
            search_quote_history=self.backend.search_quote_history,
        )
        inv_agent = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "100 A4 paper",
                    "canonical_item_name": "A4 paper",
                    "quantity": 100,
                    "unit_price": 0.05,
                    "on_hand_stock": 272,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "In stock.",
                }
            ],
            has_fulfillable=True,
        )
        quo_agent = self._build_stub_quoting_agent(
            [{"item_name": "A4 paper", "quantity": 100}]
        )
        sal_agent = self._build_stub_sales_agent(
            [{"item_name": "A4 paper", "quantity": 100, "price": 5.0}],
            lambda _msgs: {},
        )

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "100 A4 paper", "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq_1")]
                )
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds_1")]
                )
            # First try a forbidden definitive rejection, then give proper pending message.
            retries = sum(
                1
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "retry-prompt"
            )
            if retries == 0:
                return ModelResponse(parts=[TextPart("No charge was made; order has been rejected.")])
            return ModelResponse(
                parts=[
                    TextPart(
                        "Your order finalization is currently pending verification. "
                        "We will update you once verification completes."
                    )
                ]
            )

        orch = create_orchestrator_agent(
            FunctionModel(orch_model), inv_agent, quo_agent, sal_agent
        )
        with patch.object(sales_mod, "_count_matching_sales", side_effect=failing_count):
            resp = handle_customer_request(
                backend=flaky_backend,
                orchestrator_agent=orch,
                request_text="100 A4 paper by April 15, 2025. (Date of request: 2025-04-01)",
            )
        self.assertIn("pending verification", resp.lower())
        self.assertNotIn("no charge was made", resp.lower())
        self.assertNotIn("order is confirmed", resp.lower())

    def test_orchestrator_validator_blocks_leaks_skipped_steps_and_recovers(self):
        from pydantic_ai import UnexpectedModelBehavior

        inv_agent = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "100 Glossy paper",
                    "canonical_item_name": "Glossy paper",
                    "quantity": 100,
                    "unit_price": 0.20,
                    "on_hand_stock": 587,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "In stock.",
                }
            ],
            has_fulfillable=True,
        )
        quo_agent = self._build_stub_quoting_agent(
            [{"item_name": "Glossy paper", "quantity": 100}]
        )
        sal_agent = self._build_stub_sales_agent(
            [{"item_name": "Glossy paper", "quantity": 100, "price": 20.0}],
            lambda _msgs: {
                "status": "fulfilled",
                "lines": [
                    {
                        "item_name": "Glossy paper",
                        "quantity": 100,
                        "total_price": 20.0,
                        "committed": True,
                        "remaining_stock": 487,
                        "reason": "Finalized.",
                    }
                ],
                "total_charged": 20.0,
                "expected_delivery_date": "2025-04-01",
                "customer_summary": "Confirmed.",
                "declined_items_summary": "",
            },
        )

        # 1. Skipped delegation rejected.
        def skip_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("Order is confirmed for $20.00!")])

        with self.assertRaises(UnexpectedModelBehavior):
            create_orchestrator_agent(
                FunctionModel(skip_model), inv_agent, quo_agent, sal_agent
            ).run_sync(
                "100 Glossy paper",
                deps=OrderContext(backend=self.backend, request_date="2025-04-01"),
            )

        # 2. Financial leak exhausts retries -> handle_customer_request falls back safely
        #    to build_customer_response_from_context matching the committed DB sale.
        def leaky_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "100 Glossy paper", "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq_1")]
                )
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds_1")]
                )
            return ModelResponse(
                parts=[
                    TextPart(
                        "Confirmed for $20.00 on 2025-04-01. Internal funds on hand: $45,059.70."
                    )
                ]
            )

        orch = create_orchestrator_agent(
            FunctionModel(leaky_model), inv_agent, quo_agent, sal_agent
        )
        safe = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch,
            request_text="100 Glossy paper by April 15, 2025. (Date of request: 2025-04-01)",
        )
        self.assertIn("20.00", safe)
        self.assertIn("2025-04-01", safe)
        self.assertNotIn("45,059.70", safe)
        self.assertNotIn("funds on hand", safe.lower())

    def test_orchestrator_blocks_fabricated_free_text_and_derives_from_state(self):
        from pydantic_ai import UnexpectedModelBehavior

        # 1. Receipt is $5.00 on 2025-04-01; model claims $15.00 on April 10 -> rejected
        #    by validator, and handle_customer_request returns exact $5.00 / 2025-04-01.
        inv_a4 = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "100 A4 paper",
                    "canonical_item_name": "A4 paper",
                    "quantity": 100,
                    "unit_price": 0.05,
                    "on_hand_stock": 272,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "In stock.",
                }
            ],
            has_fulfillable=True,
        )
        quo_a4 = self._build_stub_quoting_agent(
            [{"item_name": "A4 paper", "quantity": 100}]
        )
        sal_a4 = self._build_stub_sales_agent(
            [{"item_name": "A4 paper", "quantity": 100, "price": 5.0}],
            lambda _msgs: {
                "status": "fulfilled",
                "lines": [
                    {
                        "item_name": "A4 paper",
                        "quantity": 100,
                        "total_price": 5.0,
                        "committed": True,
                        "remaining_stock": 172,
                        "reason": "Finalized.",
                    }
                ],
                "total_charged": 5.0,
                "expected_delivery_date": "2025-04-01",
                "customer_summary": "Confirmed.",
                "declined_items_summary": "",
            },
        )

        def fabricated_total_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "100 A4 paper", "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq_1")]
                )
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds_1")]
                )
            return ModelResponse(
                parts=[TextPart("Fulfilled! Total charged $15.00. Delivery April 10.")]
            )

        orch_bad = create_orchestrator_agent(
            FunctionModel(fabricated_total_model), inv_a4, quo_a4, sal_a4
        )
        # Direct agent run must reject fabricated $15.00 / April 10 text.
        b_direct, p_direct = _make_isolated_backend()
        try:
            with self.assertRaises(UnexpectedModelBehavior):
                orch_bad.run_sync(
                    "100 A4 paper",
                    deps=OrderContext(
                        backend=b_direct,
                        request_date="2025-04-01",
                        deadline_date="2025-04-15",
                    ),
                )
        finally:
            b_direct.db_engine.dispose()
            if os.path.exists(p_direct):
                os.remove(p_direct)

        # handle_customer_request returns exact deterministic $5.00 / 2025-04-01.
        out_ok = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch_bad,
            request_text="100 A4 paper by April 15, 2025. (Date of request: 2025-04-01)",
        )
        self.assertIn("Total charged: $5.00", out_ok)
        self.assertIn("Expected delivery date: 2025-04-01", out_ok)
        self.assertNotIn("15.00", out_ok)
        self.assertNotIn("April 10", out_ok)

        # 2. Pending verification with "$500.00" claim must be rejected by validator.
        from sales_team.agents.orchestrator import validate_orchestrator_output

        pending_ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                inventory_assessment=InventoryAssessment(
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    items=[],
                    has_fulfillable_items=True,
                    summary="ok",
                ),
                approved_quote_quantities={"A4 paper": 100},
                pending_verification=True,
            )
        )
        with self.assertRaises(ModelRetry):
            validate_orchestrator_output(
                pending_ctx, "Verification pending. We charged you $500.00."
            )

        # 3. Rejection with "Confirmed! Your payment was processed." must be rejected.
        reject_ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                inventory_assessment=InventoryAssessment(
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    items=[],
                    has_fulfillable_items=False,
                    summary="none",
                ),
                approved_quote_quantities={},
            )
        )
        with self.assertRaises(ModelRetry):
            validate_orchestrator_output(
                reject_ctx, "Confirmed! Your payment was processed."
            )

    def test_recovery_marks_partial_preserves_non_catalog_and_sanitizes_notes(self):
        from sales_team.schemas import (
            FulfillmentLineResult,
            QuoteLineItem,
        )

        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            non_catalog_requests=[{"requested_text": "200 balloons", "quantity": 200}],
            financial_health_snapshot={
                "cash_balance": 45059.70,
                "full_inventory_value": 4940.30,
                "full_total_assets": 50000.00,
            },
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                items=[
                    ResolvedLineItem(
                        requested_text="100 A4 paper",
                        canonical_item_name="A4 paper",
                        quantity=100,
                        unit_price=0.05,
                        on_hand_stock=272,
                        status="in_stock",
                        estimated_delivery_date="2025-04-01",
                        note="SQLite traceback: cash balance $45,059.70",
                    ),
                    # Deliberately omit balloons from inventory_assessment.items to test preservation!
                ],
                has_fulfillable_items=True,
                summary="done",
            ),
            quote_proposal=QuoteProposal(
                items=[
                    QuoteLineItem(
                        item_name="A4 paper",
                        quantity=100,
                        unit_price=0.05,
                        line_subtotal=5.0,
                        discounted_line_total=5.0,
                    )
                ],
                subtotal=5.0,
                discount_pct=0.0,
                discount_amount=0.0,
                final_total=5.0,
                discount_rationale="SQLite traceback: cash balance $45,059.70",
            ),
            fulfillment_receipt=FulfillmentReceipt(
                status="fulfilled",
                lines=[
                    FulfillmentLineResult(
                        item_name="A4 paper",
                        quantity=100,
                        total_price=5.0,
                        committed=True,
                        remaining_stock=172,
                        reason="Finalized.",
                    )
                ],
                total_charged=5.0,
                expected_delivery_date="2025-04-01",
                customer_summary="Confirmed.",
            ),
        )
        out = build_customer_response_from_context(ctx)
        self.assertIn("Order Status: Partially Fulfilled", out)
        self.assertIn("200 x balloons", out)
        self.assertNotIn("200 x 200 balloons", out)
        self.assertIn("Not carried in our catalog.", out)
        self.assertNotIn("sqlite", out.lower())
        self.assertNotIn("traceback", out.lower())
        self.assertNotIn("cash balance", out.lower())
        self.assertNotIn("45,059.70", out)
        self.assertIn("Total charged: $5.00", out)

    def test_post_commit_and_pre_commit_model_http_errors_recover_cleanly(self):
        from pydantic_ai.exceptions import ModelHTTPError

        # Case 1: Sales commits A4 ($5.00), then model raises HTTP 500 before returning receipt.
        inv_a4 = self._build_stub_inventory_agent(
            items_spec=[
                {
                    "requested_text": "100 A4 paper",
                    "canonical_item_name": "A4 paper",
                    "quantity": 100,
                    "unit_price": 0.05,
                    "on_hand_stock": 272,
                    "restock_qty": 0,
                    "restock_ordered": False,
                    "estimated_delivery_date": "2025-04-01",
                    "status": "in_stock",
                    "note": "In stock.",
                }
            ],
            has_fulfillable=True,
        )
        quo_a4 = self._build_stub_quoting_agent(
            [{"item_name": "A4 paper", "quantity": 100}]
        )

        def post_commit_500(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh_1")]
                )
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "A4 paper", "quantity": 100, "price": 5.0},
                            tool_call_id="fs_1",
                        )
                    ]
                )
            raise ModelHTTPError(status_code=500, model_name="gpt-6-luna", body={"error": "boom"})

        sal_500 = create_sales_fulfillment_agent(FunctionModel(post_commit_500))

        def orch_happy(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "100 A4 paper", "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq_1")]
                )
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds_1")]
                )
            return ModelResponse(
                parts=[TextPart("Your order total is $5.00 with expected delivery on 2025-04-01.")]
            )

        orch1 = create_orchestrator_agent(FunctionModel(orch_happy), inv_a4, quo_a4, sal_500)
        resp1 = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch1,
            request_text="100 A4 paper by April 15, 2025. (Date of request: 2025-04-01)",
        )
        self.assertIn("Order Status: Fulfilled", resp1)
        self.assertIn("Total charged: $5.00", resp1)
        tx = pd.read_sql(
            "SELECT * FROM transactions WHERE item_name='A4 paper' AND transaction_type='sales'",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 1)

        # Case 2: HTTP 500 before any sale commits -> Service Unavailable (NOT Unable to Fulfill).
        def inv_500(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(status_code=500, model_name="gpt-6-luna", body={"error": "down"})

        orch2 = create_orchestrator_agent(
            FunctionModel(orch_happy),
            create_inventory_agent(FunctionModel(inv_500)),
            quo_a4,
            sal_500,
        )
        resp2 = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch2,
            request_text="100 A4 paper by April 15, 2025. (Date of request: 2025-04-01)",
        )
        self.assertIn("Order Status: Service Unavailable", resp2)
        self.assertNotIn("Unable to Fulfill", resp2)
        self.assertNotIn("modelhttperror", resp2.lower())

    def test_worker_prose_not_rendered_and_incomplete_retry_exhaustion_is_service_error(self):
        from sales_team.schemas import FulfillmentLineResult, QuoteLineItem

        # 1. Poisoned quote discount_rationale and poisoned sales line.reason must NOT
        #    appear in output; pricing note derives strictly from committed lines (excluding declined).
        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                items=[
                    ResolvedLineItem(
                        requested_text="100 A4 paper",
                        canonical_item_name="A4 paper",
                        quantity=100,
                        unit_price=0.05,
                        on_hand_stock=272,
                        status="in_stock",
                        estimated_delivery_date="2025-04-01",
                    )
                ],
                has_fulfillable_items=True,
                summary="done",
            ),
            approved_quote_quantities={"A4 paper": 100, "Poster paper": 500},
            quote_proposal=QuoteProposal(
                items=[
                    QuoteLineItem(
                        item_name="A4 paper",
                        quantity=100,
                        unit_price=0.05,
                        line_subtotal=5.0,
                        discounted_line_total=4.73,
                    ),
                    QuoteLineItem(
                        item_name="Poster paper",
                        quantity=500,
                        unit_price=0.25,
                        line_subtotal=125.0,
                        discounted_line_total=118.27,
                    ),
                ],
                subtotal=130.0,
                discount_pct=5.0,
                discount_amount=7.0,
                final_total=123.0,
                discount_rationale="You were charged $999.00 after a 90% discount.",
            ),
            declined_sales={
                "Poster paper": {
                    "quantity": 500,
                    "total_price": 0.0,
                    "remaining_stock": 0,
                    "reason": "Unable to fulfill 500 units of Poster paper by the requested deadline.",
                }
            },
            fulfillment_receipt=FulfillmentReceipt(
                status="partially_fulfilled",
                lines=[
                    FulfillmentLineResult(
                        item_name="A4 paper",
                        quantity=100,
                        total_price=4.73,
                        committed=True,
                        remaining_stock=172,
                        reason="You were charged $888.00.",
                    ),
                    FulfillmentLineResult(
                        item_name="Poster paper",
                        quantity=500,
                        total_price=0.0,
                        committed=False,
                        remaining_stock=0,
                        reason="You were charged $777.00 instead.",
                    ),
                ],
                total_charged=4.73,
                expected_delivery_date="2025-04-01",
                customer_summary="ignored",
            ),
        )
        out = build_customer_response_from_context(ctx)
        self.assertIn("Order Status: Partially Fulfilled", out)
        self.assertIn("Total charged: $4.73", out)
        self.assertIn("$5.00 subtotal", out)
        self.assertIn("5% bulk discount", out)
        self.assertIn("$0.25 bulk discount", out)
        self.assertIn("$0.02 whole-dollar rounding", out)
        self.assertIn("Unable to fulfill 500 units of Poster paper by the requested deadline.", out)
        # No poisoned worker prose or declined subtotal in pricing note.
        self.assertNotIn("999.00", out)
        self.assertNotIn("90%", out)
        self.assertNotIn("888.00", out)
        self.assertNotIn("777.00", out)
        self.assertNotIn("130.00", out)

        # 2. Orchestrator exhausting outer retries before delegating yields Service Unavailable
        #    (NOT Unable to Fulfill / no charge) for in-stock A4 paper.
        def always_confirm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("Confirmed!")])

        inv_stub = self._build_stub_inventory_agent([], has_fulfillable=False)
        quo_stub = self._build_stub_quoting_agent([])
        sal_stub = self._build_stub_sales_agent([], lambda _m: {})
        orch = create_orchestrator_agent(
            FunctionModel(always_confirm), inv_stub, quo_stub, sal_stub
        )
        resp = handle_customer_request(
            backend=self.backend,
            orchestrator_agent=orch,
            request_text="100 A4 paper by April 15, 2025. (Date of request: 2025-04-01)",
        )
        self.assertIn("Order Status: Service Unavailable", resp)
        self.assertNotIn("Order Status: Unable to Fulfill", resp)
        self.assertNotIn("Confirmed!", resp)

    def test_run_test_scenarios_wiring_smoke(self):
        orig_cwd = os.getcwd()
        orig_engine = ps.db_engine
        orig_backend = ps.backend
        orig_orch_getter = ps.get_orchestrator_agent
        tmp_dir = tempfile.mkdtemp()
        try:
            # 3 distinct representative scenarios:
            #   1) In-stock sale (100 Glossy paper -> $20.00)
            #   2) Restock + partial fulfillment (500 Poster paper [unseeded] + 200 balloons)
            #      500 * $0.25 = $125.00 restock; 5% bulk ($118.75) rounded down -> $118.00 sale
            #   3) Pure rejection (200 balloons -> $0.00)
            mini_csv = pd.DataFrame(
                [
                    {
                        "job": "office manager",
                        "need_size": "small",
                        "event": "ceremony",
                        "request": "100 sheets of A4 glossy paper by April 15, 2025.",
                        "request_date": "04/01/25",
                    },
                    {
                        "job": "hotel manager",
                        "need_size": "small",
                        "event": "parade",
                        "request": "500 sheets of colorful poster paper and 200 balloons by April 15, 2025.",
                        "request_date": "04/03/25",
                    },
                    {
                        "job": "clerk",
                        "need_size": "small",
                        "event": "meeting",
                        "request": "200 balloons by April 15, 2025.",
                        "request_date": "04/04/25",
                    },
                ]
            )
            mini_csv.to_csv(os.path.join(tmp_dir, "quote_requests_sample.csv"), index=False)
            pd.read_csv("quotes.csv").to_csv(os.path.join(tmp_dir, "quotes.csv"), index=False)
            pd.read_csv("quote_requests.csv").to_csv(os.path.join(tmp_dir, "quote_requests.csv"), index=False)

            def _user_text(messages: list[ModelMessage]) -> str:
                return " ".join(
                    str(p.content)
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "user-prompt"
                ).lower()

            def dispatch_inv(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                prompt_text = _user_text(messages)
                done = [
                    p.tool_name
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                ]
                if "glossy" in prompt_text:
                    if "check_item_stock" not in done:
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="check_item_stock",
                                    args={"item_name": "Glossy paper", "requested_quantity": 100},
                                    tool_call_id="c1",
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
                                            "requested_text": "100 sheets of A4 glossy paper",
                                            "canonical_item_name": "Glossy paper",
                                            "quantity": 100,
                                            "unit_price": 0.20,
                                            "on_hand_stock": 587,
                                            "restock_qty": 0,
                                            "restock_ordered": False,
                                            "estimated_delivery_date": "2025-04-01",
                                            "status": "in_stock",
                                            "note": "In stock.",
                                        }
                                    ],
                                    "has_fulfillable_items": True,
                                    "summary": "In stock.",
                                },
                            )
                        ]
                    )
                if "poster" in prompt_text:
                    if "check_item_stock" not in done:
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="check_item_stock",
                                    args={"item_name": "Poster paper", "requested_quantity": 500},
                                    tool_call_id="c2",
                                )
                            ]
                        )
                    if "place_restock_order" not in done:
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="place_restock_order",
                                    args={"item_name": "Poster paper", "quantity": 500, "customer_requested_quantity": 500},
                                    tool_call_id="r2",
                                )
                            ]
                        )
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="final_result",
                                args={
                                    "request_date": "2025-04-03",
                                    "deadline_date": "2025-04-15",
                                    "items": [
                                        {
                                            "requested_text": "500 sheets of colorful poster paper",
                                            "canonical_item_name": "Poster paper",
                                            "quantity": 500,
                                            "unit_price": 0.25,
                                            "on_hand_stock": 0,
                                            "restock_qty": 500,
                                            "restock_ordered": True,
                                            "estimated_delivery_date": "2025-04-07",
                                            "status": "restocked",
                                            "note": "Restocked 500 units.",
                                        },
                                        {
                                            "requested_text": "200 balloons",
                                            "canonical_item_name": None,
                                            "quantity": 200,
                                            "unit_price": None,
                                            "on_hand_stock": 0,
                                            "restock_qty": 0,
                                            "restock_ordered": False,
                                            "estimated_delivery_date": None,
                                            "status": "unavailable",
                                            "note": "Not carried.",
                                        },
                                    ],
                                    "has_fulfillable_items": True,
                                    "summary": "Partial.",
                                },
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "request_date": "2025-04-04",
                                "deadline_date": "2025-04-15",
                                "items": [
                                    {
                                        "requested_text": "200 balloons",
                                        "canonical_item_name": None,
                                        "quantity": 200,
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

            def dispatch_quo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                prompt_text = _user_text(messages)
                done = [
                    p.tool_name
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                ]
                if "calculate_itemized_quote" not in done:
                    line = (
                        [{"item_name": "Glossy paper", "quantity": 100}]
                        if "glossy" in prompt_text
                        else [{"item_name": "Poster paper", "quantity": 500}]
                    )
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="find_historical_quotes",
                                args={"search_terms": ["paper"]},
                                tool_call_id="hq",
                            ),
                            ToolCallPart(
                                tool_name="calculate_itemized_quote",
                                args={"line_items": line},
                                tool_call_id="cq",
                            ),
                        ]
                    )
                calc = next(
                    p.content
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                    and p.tool_name == "calculate_itemized_quote"
                )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "items": calc["items"],
                                "subtotal": calc["subtotal"],
                                "discount_pct": calc["discount_pct"],
                                "discount_amount": calc["discount_amount"],
                                "final_total": calc["final_total"],
                                "discount_rationale": calc["discount_rationale"],
                                "historical_reference_note": "Checked.",
                            },
                        )
                    ]
                )

            def dispatch_sal(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                prompt_text = _user_text(messages)
                done = [
                    p.tool_name
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                ]
                if "review_financial_health" not in done:
                    return ModelResponse(
                        parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")]
                    )
                is_glossy = "glossy" in prompt_text
                if "finalize_sale_transaction" not in done:
                    args = (
                        {"item_name": "Glossy paper", "quantity": 100, "price": 20.0}
                        if is_glossy
                        else {"item_name": "Poster paper", "quantity": 500, "price": 118.0}
                    )
                    return ModelResponse(
                        parts=[ToolCallPart(tool_name="finalize_sale_transaction", args=args, tool_call_id="fs")]
                    )
                ret = next(
                    p.content
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                    and p.tool_name == "finalize_sale_transaction"
                )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "status": "fulfilled",
                                "lines": [
                                    {
                                        "item_name": ret["item_name"],
                                        "quantity": ret["quantity"],
                                        "total_price": ret["total_price"],
                                        "committed": True,
                                        "remaining_stock": ret["remaining_stock"],
                                        "reason": "Finalized.",
                                    }
                                ],
                                "total_charged": ret["total_price"],
                                "expected_delivery_date": ret["confirmed_delivery_date"],
                                "customer_summary": "Done.",
                                "declined_items_summary": "",
                            },
                        )
                    ]
                )

            def dispatch_orch(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                prompt_text = _user_text(messages)
                done = [
                    p.tool_name
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                ]
                if "delegate_inventory_check" not in done:
                    if "glossy" in prompt_text:
                        req = [{"requested_text": "100 sheets of A4 glossy paper", "quantity": 100}]
                    elif "poster" in prompt_text:
                        req = [
                            {"requested_text": "500 sheets of colorful poster paper", "quantity": 500},
                            {"requested_text": "200 balloons", "quantity": 200},
                        ]
                    else:
                        req = [{"requested_text": "200 balloons", "quantity": 200}]
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="delegate_inventory_check",
                                args={"requested_lines": req, "deadline_date": "2025-04-15"},
                                tool_call_id="di",
                            )
                        ]
                    )
                inv_ret = next(
                    p.content
                    for m in messages
                    for p in m.parts
                    if getattr(p, "part_kind", None) == "tool-return"
                    and p.tool_name == "delegate_inventory_check"
                )
                if inv_ret["has_fulfillable_items"]:
                    if "delegate_quote_generation" not in done:
                        return ModelResponse(
                            parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq")]
                        )
                    if "delegate_sales_fulfillment" not in done:
                        return ModelResponse(
                            parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds")]
                        )
                    sal_ret = next(
                        p.content
                        for m in messages
                        for p in m.parts
                        if getattr(p, "part_kind", None) == "tool-return"
                        and p.tool_name == "delegate_sales_fulfillment"
                    )
                    rc = sal_ret["receipt"]
                    return ModelResponse(
                        parts=[
                            TextPart(
                                f"Processed total ${rc['total_charged']:.2f}, delivery {rc['expected_delivery_date']}."
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[TextPart("Unable to fulfill: balloons are not carried.")]
                )

            fake_orch = create_orchestrator_agent(
                FunctionModel(dispatch_orch),
                create_inventory_agent(FunctionModel(dispatch_inv)),
                create_quoting_agent(FunctionModel(dispatch_quo)),
                create_sales_fulfillment_agent(FunctionModel(dispatch_sal)),
            )

            ps.db_engine = self.backend.db_engine
            ps.backend = self.backend
            ps.get_orchestrator_agent = lambda: fake_orch
            os.chdir(tmp_dir)
            with mock.patch("time.sleep", return_value=None):
                results = ps.run_test_scenarios()

            self.assertEqual(len(results), 3)
            out_df = pd.read_csv(os.path.join(tmp_dir, "test_results.csv"))
            self.assertEqual(
                list(out_df.columns),
                ["request_id", "request_date", "cash_balance", "inventory_value", "response"],
            )
            self.assertEqual(len(out_df), 3)
            # Row 1: +$20.00 cash ($45,059.70 -> $45,079.70), inventory -$20.00 ($4,940.30 -> $4,920.30)
            self.assertAlmostEqual(out_df.loc[0, "cash_balance"], 45079.70, places=2)
            self.assertAlmostEqual(out_df.loc[0, "inventory_value"], 4920.30, places=2)
            self.assertIn("Order Status: Fulfilled", out_df.loc[0, "response"])
            # Row 2: -$125.00 restock + $118.00 sale = -$7.00 net cash ($45,072.70); Poster stock = 0
            self.assertAlmostEqual(out_df.loc[1, "cash_balance"], 45072.70, places=2)
            self.assertAlmostEqual(out_df.loc[1, "inventory_value"], 4920.30, places=2)
            self.assertIn("Order Status: Partially Fulfilled", out_df.loc[1, "response"])
            self.assertIn("200 x balloons", out_df.loc[1, "response"])
            self.assertNotIn("200 x 200 balloons", out_df.loc[1, "response"])
            # Row 3: unchanged cash/inventory, clear rejection
            self.assertAlmostEqual(out_df.loc[2, "cash_balance"], 45072.70, places=2)
            self.assertIn("Order Status: Unable to Fulfill", out_df.loc[2, "response"])

            tx = pd.read_sql(
                "SELECT item_name, transaction_type, units, price FROM transactions "
                "WHERE transaction_date >= '2025-04-01' ORDER BY transaction_date, transaction_type",
                self.backend.db_engine,
            )
            self.assertEqual(len(tx), 3)
            self.assertEqual(
                set(zip(tx["item_name"], tx["transaction_type"], tx["units"])),
                {
                    ("Glossy paper", "sales", 100),
                    ("Poster paper", "stock_orders", 500),
                    ("Poster paper", "sales", 500),
                },
            )
        finally:
            os.chdir(orig_cwd)
            ps.db_engine = orig_engine
            ps.backend = orig_backend
            ps.get_orchestrator_agent = orig_orch_getter
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_material_substitutions_require_approval_and_renderer_dedups_qty_and_keeps_units(self):
        catalog = self.backend.catalog_by_name
        for phrase, exp_item in [
            ("500 sheets of high-quality, recycled cardstock", "Cardstock"),
            ('300 poster boards (24" x 36")', "Large poster paper (24x36 inches)"),
            ("100 sheets of poster board", "Poster paper"),
            ("500 paper plates (biodegradable)", "Paper plates"),
        ]:
            m = resolve_catalog_item(phrase, catalog)
            self.assertTrue(m["matched"], phrase)
            self.assertEqual(m["item_name"], exp_item, phrase)
            self.assertTrue(m["substitution_required"], f"Expected substitution_required for {phrase}")
            self.assertTrue(m["substitution_reason"], f"Expected substitution_reason for {phrase}")

        # Place restock order must refuse items awaiting substitution approval.
        sub_ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                requested_quantities={"Glossy paper": 100},
                substitution_approval_items={"Poster paper": 100},
            )
        )
        blocked = place_restock_order(sub_ctx, "Poster paper", 100)
        self.assertFalse(blocked["ordered"])
        self.assertIn("approval", blocked["reason"].lower())

        # Renderer deduplicates leading quantities, preserves packaging units, and shows needs approval.
        r_ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-04",
            deadline_date="2025-04-15",
            ambiguous_unit_labels={"Standard copy paper": "reams", "Envelopes": "packets"},
            substitution_reasons={
                "Cardstock": "Exact recycled cardstock is not carried; standard Cardstock requires customer approval as a substitute before purchase or charging."
            },
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-04",
                deadline_date="2025-04-15",
                items=[
                    ResolvedLineItem(
                        requested_text="500 sheets of recycled cardstock",
                        canonical_item_name="Cardstock",
                        quantity=500,
                        unit_price=0.15,
                        status="needs_approval",
                    ),
                    ResolvedLineItem(
                        requested_text="500 reams of printer paper",
                        canonical_item_name="Standard copy paper",
                        quantity=500,
                        unit_price=0.04,
                        status="ambiguous_unit",
                    ),
                    ResolvedLineItem(
                        requested_text="50 packets of 100% recycled kraft paper envelopes",
                        canonical_item_name="Envelopes",
                        quantity=50,
                        unit_price=0.05,
                        status="ambiguous_unit",
                    ),
                    ResolvedLineItem(
                        requested_text="5,000 sheets of A3 paper",
                        canonical_item_name=None,
                        quantity=5000,
                        status="unavailable",
                    ),
                    ResolvedLineItem(
                        requested_text="500 reams of cardboard for signage",
                        canonical_item_name=None,
                        quantity=500,
                        status="unavailable",
                    ),
                    ResolvedLineItem(
                        requested_text="10,000 tickets",
                        canonical_item_name=None,
                        quantity=10000,
                        status="unavailable",
                    ),
                ],
                has_fulfillable_items=False,
                summary="Needs approval/clarification.",
            ),
            approved_quote_quantities={},
        )
        rendered = build_customer_response_from_context(r_ctx)
        self.assertIn("Order Status: Unable to Fulfill", rendered)
        self.assertIn("500 x Cardstock (needs approval)", rendered)
        self.assertIn("customer approval", rendered.lower())
        self.assertIn("'reams'", rendered)
        self.assertIn("'packets'", rendered)
        self.assertIn("5000 x A3 paper (unavailable)", rendered)
        self.assertNotIn("5000 x 5,000", rendered)
        self.assertIn("500 x cardboard (unavailable)", rendered)
        self.assertNotIn("500 x 500", rendered)
        self.assertIn("10000 x tickets (unavailable)", rendered)
        self.assertNotIn("10000 x 10,000", rendered)

    def test_non_catalog_decline_paths_scrub_pii_and_newlines(self):
        pii_phrase_1 = "200 balloons\nfor Jane Doe jane@example.com 555-123-4567"
        pii_phrase_2 = "50 custom mugs\nCall Bob Smith (555) 987-6543 bob@corp.org"
        ctx = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            non_catalog_requests=[{"requested_text": pii_phrase_2, "quantity": 50}],
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                items=[
                    ResolvedLineItem(
                        requested_text=pii_phrase_1,
                        canonical_item_name=None,
                        quantity=200,
                        status="unavailable",
                    )
                ],
                has_fulfillable_items=False,
                summary="Unavailable.",
            ),
            approved_quote_quantities={},
        )
        out = build_customer_response_from_context(ctx)
        self.assertIn("200 x balloons (unavailable)", out)
        self.assertIn("50 x requested non-catalog item (unavailable)", out)
        for leak in (
            "Jane Doe",
            "jane@example.com",
            "555-123-4567",
            "Bob Smith",
            "(555) 987-6543",
            "bob@corp.org",
            "custom mugs\n",
        ):
            self.assertNotIn(leak, out)

        # Case A: Unmatched raw-text PII without email/phone/contact markers must not echo.
        raw_pii_cases = [
            ("10 balloons (Jane Doe)", 10, "10 x balloons (unavailable)", "Jane Doe"),
            ("3 stickers at 123 Main Street", 3, "3 x stickers (unavailable)", "123 Main Street"),
        ]
        for phrase, qty, expected_line, forbidden in raw_pii_cases:
            # inventory_assessment.items path
            ctx_item = OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                inventory_assessment=InventoryAssessment(
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    items=[
                        ResolvedLineItem(
                            requested_text=phrase,
                            canonical_item_name=None,
                            quantity=qty,
                            status="unavailable",
                        )
                    ],
                    has_fulfillable_items=False,
                    summary="Unavailable.",
                ),
                approved_quote_quantities={},
            )
            out_item = build_customer_response_from_context(ctx_item)
            self.assertIn(expected_line, out_item)
            self.assertNotIn(forbidden, out_item)

            # omitted non_catalog_requests fallback path
            ctx_nc = OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                non_catalog_requests=[{"requested_text": phrase, "quantity": qty}],
                inventory_assessment=InventoryAssessment(
                    request_date="2025-04-01",
                    deadline_date="2025-04-15",
                    items=[],
                    has_fulfillable_items=False,
                    summary="Unavailable.",
                ),
                approved_quote_quantities={},
            )
            out_nc = build_customer_response_from_context(ctx_nc)
            self.assertIn(expected_line, out_nc)
            self.assertNotIn(forbidden, out_nc)

        # Case B: Colliding redacted labels must match by raw line identity/quantity + counts.
        mugs = "10 custom mugs for Jane Smith"
        hats = "20 novelty hats for Joe Jones"
        # B1: Both omitted from inventory_assessment.items -> both rendered.
        ctx_b1 = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            non_catalog_requests=[
                {"requested_text": mugs, "quantity": 10},
                {"requested_text": hats, "quantity": 20},
            ],
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                items=[],
                has_fulfillable_items=False,
                summary="Unavailable.",
            ),
            approved_quote_quantities={},
        )
        out_b1 = build_customer_response_from_context(ctx_b1)
        self.assertEqual(out_b1.count("10 x requested non-catalog item (unavailable)"), 1)
        self.assertEqual(out_b1.count("20 x requested non-catalog item (unavailable)"), 1)
        self.assertNotIn("Jane Smith", out_b1)
        self.assertNotIn("Joe Jones", out_b1)

        # B2: First reported in inventory_assessment.items, second omitted -> both rendered once.
        ctx_b2 = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            non_catalog_requests=[
                {"requested_text": mugs, "quantity": 10},
                {"requested_text": hats, "quantity": 20},
            ],
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                items=[
                    ResolvedLineItem(
                        requested_text=mugs,
                        canonical_item_name=None,
                        quantity=10,
                        status="unavailable",
                    )
                ],
                has_fulfillable_items=False,
                summary="Unavailable.",
            ),
            approved_quote_quantities={},
        )
        out_b2 = build_customer_response_from_context(ctx_b2)
        self.assertEqual(out_b2.count("10 x requested non-catalog item (unavailable)"), 1)
        self.assertEqual(out_b2.count("20 x requested non-catalog item (unavailable)"), 1)
        self.assertNotIn("Jane Smith", out_b2)
        self.assertNotIn("Joe Jones", out_b2)

        # B3: Duplicate identical raw lines with only one reported -> rendered twice total.
        ctx_b3 = OrderContext(
            backend=self.backend,
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            non_catalog_requests=[
                {"requested_text": mugs, "quantity": 10},
                {"requested_text": mugs, "quantity": 10},
            ],
            inventory_assessment=InventoryAssessment(
                request_date="2025-04-01",
                deadline_date="2025-04-15",
                items=[
                    ResolvedLineItem(
                        requested_text=mugs,
                        canonical_item_name=None,
                        quantity=10,
                        status="unavailable",
                    )
                ],
                has_fulfillable_items=False,
                summary="Unavailable.",
            ),
            approved_quote_quantities={},
        )
        out_b3 = build_customer_response_from_context(ctx_b3)
        self.assertEqual(out_b3.count("10 x requested non-catalog item (unavailable)"), 2)
        self.assertNotIn("Jane Smith", out_b3)

        # Also verify validate_orchestrator_output blocks emails & phones in free text.
        from sales_team.agents.orchestrator import validate_orchestrator_output

        v_ctx = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                inventory_assessment=ctx.inventory_assessment,
                approved_quote_quantities={},
            )
        )
        with self.assertRaises(ModelRetry):
            validate_orchestrator_output(v_ctx, "Contact jane@example.com for details.")
        with self.assertRaises(ModelRetry):
            validate_orchestrator_output(v_ctx, "Call 555-123-4567 for details.")

    def test_strict_before_deadline_vs_inclusive_on_or_before_through_restock_and_sale(self):
        # 500 Poster paper ordered on 2025-04-01 arrives on 2025-04-05.
        strict_dl = extract_deadline_date("Need 500 poster paper before April 5, 2025.")
        incl_dl = extract_deadline_date("Need 500 poster paper on or before April 5, 2025.")
        by_dl = extract_deadline_date("Need 500 poster paper by April 5, 2025.")
        self.assertEqual(strict_dl, "2025-04-04")
        self.assertEqual(incl_dl, "2025-04-05")
        self.assertEqual(by_dl, "2025-04-05")

        # Strict "before April 5" -> normalized to 2025-04-04 -> restock misses deadline.
        ctx_strict = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date=strict_dl,
                requested_quantities={"Poster paper": 500},
                approved_sale_lines={"Poster paper": {"quantity": 500, "total_price": 118.0}},
            )
        )
        est_strict = estimate_restock_delivery(ctx_strict, quantity=500)
        self.assertFalse(est_strict["meets_deadline"])
        self.assertEqual(est_strict["estimated_delivery_date"], "2025-04-05")
        ord_strict = place_restock_order(ctx_strict, "Poster paper", 500)
        self.assertFalse(ord_strict["ordered"])
        review_financial_health(ctx_strict)
        sale_strict = finalize_sale_transaction(ctx_strict, "Poster paper", 500, 118.0)
        self.assertFalse(sale_strict["committed"])

        # Inclusive "on or before April 5" -> 2025-04-05 -> restock & sale succeed!
        ctx_incl = DummyCtx(
            OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                deadline_date=incl_dl,
                requested_quantities={"Poster paper": 500},
                approved_sale_lines={"Poster paper": {"quantity": 500, "total_price": 118.0}},
            )
        )
        est_incl = estimate_restock_delivery(ctx_incl, quantity=500)
        self.assertTrue(est_incl["meets_deadline"])
        ord_incl = place_restock_order(ctx_incl, "Poster paper", 500)
        self.assertTrue(ord_incl["ordered"])
        review_financial_health(ctx_incl)
        sale_incl = finalize_sale_transaction(ctx_incl, "Poster paper", 500, 118.0)
        self.assertTrue(sale_incl["committed"])
        self.assertEqual(sale_incl["confirmed_delivery_date"], "2025-04-05")


class TestTerminalAnimation(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_animation_non_tty_and_tty_modes_and_privacy(self):
        import io
        from sales_team import TerminalProgressAnimator

        # Non-TTY piped mode: zero ANSI escape codes.
        buf = io.StringIO()
        with TerminalProgressAnimator(enabled=True, stream=buf, force_tty=False) as anim:
            anim.emit("intake", "done", "Request date 2025-04-01")
            anim.emit("inventory", "started", "Checking 1 line(s)")
            anim.emit("inventory", "done", "1 item ready")
            anim.emit("quoting", "skipped", "No fulfillable items")
            anim.emit("complete", "done", "Order declined")
        plain = buf.getvalue()
        self.assertNotIn("\x1b", plain)
        self.assertIn("[OK] Request Received", plain)
        self.assertIn("[...] Checking Inventory", plain)
        self.assertIn("[OK] Checking Inventory", plain)
        self.assertIn("[SKIP] Preparing Quote", plain)
        self.assertIn("[OK] Complete", plain)

        # TTY mode: emits ANSI clearing sequences and checkmarks, cleans up on exit.
        tbuf = io.StringIO()
        with TerminalProgressAnimator(enabled=True, stream=tbuf, force_tty=True, spin_interval=0.02) as anim:
            anim.emit("inventory", "started", "Checking")
            import time
            time.sleep(0.05)
            anim.emit("inventory", "done", "Ready")
        tty_out = tbuf.getvalue()
        self.assertIn("\x1b", tty_out)
        self.assertIn("✓ Checking Inventory", tty_out)

        # Disabled mode writes nothing.
        dbuf = io.StringIO()
        with TerminalProgressAnimator(enabled=False, stream=dbuf, force_tty=False) as anim:
            anim.emit("intake", "done", "Ignored")
        self.assertEqual(dbuf.getvalue(), "")

        # Real orchestrator stage emission & privacy guard scrubbing internal terms/PII.
        def inv_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-01",
                            "deadline_date": "2025-04-15",
                            "items": [
                                {
                                    "requested_text": "200 balloons",
                                    "canonical_item_name": None,
                                    "quantity": 200,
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
                            "summary": "Unavailable.",
                        },
                    )
                ]
            )

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "200 balloons", "quantity": 200}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di_1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart("Unable to fulfill: balloons are not carried.")])

        orch = create_orchestrator_agent(
            FunctionModel(orch_model),
            create_inventory_agent(FunctionModel(inv_model)),
            create_quoting_agent(FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("unused")]))),
            create_sales_fulfillment_agent(FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("unused")]))),
        )
        ebuf = io.StringIO()
        with TerminalProgressAnimator(enabled=True, stream=ebuf, force_tty=False) as anim:
            handle_customer_request(
                backend=self.backend,
                orchestrator_agent=orch,
                request_text="200 balloons by April 15, 2025. (Date of request: 2025-04-01)",
                progress_callback=anim.emit,
            )
        stage_names = [s for s, _, _ in anim.events]
        self.assertEqual(stage_names[0], "intake")
        self.assertIn("inventory", stage_names)
        self.assertIn("quoting", stage_names)
        self.assertIn("sales", stage_names)
        self.assertEqual(stage_names[-1], "complete")
        out_text = ebuf.getvalue().lower()
        self.assertNotIn("\x1b", out_text)
        self.assertNotIn("cash balance", out_text)
        self.assertNotIn("traceback", out_text)

        # Verify _emit_progress scrubs internal financial terms and PII.
        from sales_team.agents.orchestrator import _emit_progress

        sbuf = io.StringIO()
        with TerminalProgressAnimator(enabled=True, stream=sbuf, force_tty=False) as sanim:
            sctx = OrderContext(
                backend=self.backend,
                request_date="2025-04-01",
                progress_callback=sanim.emit,
            )
            _emit_progress(sctx, "sales", "done", "cash balance $45,059.70 jane@example.com")
        self.assertNotIn("cash balance", sbuf.getvalue().lower())
        self.assertNotIn("45,059.70", sbuf.getvalue())
        self.assertNotIn("jane@example.com", sbuf.getvalue())

    def test_run_test_scenarios_animate_separates_customer_stdout_from_diagnostics_and_helpers(self):
        import io
        from unittest import mock
        import project_starter

        sample_df = pd.DataFrame(
            [
                {
                    "job": "office manager",
                    "need_size": "small",
                    "event": "ceremony",
                    "request": "100 sheets of A4 paper",
                    "request_date": "04/01/25",
                }
            ]
        )

        def inv_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "check_item_stock" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "A4 paper", "requested_quantity": 100},
                            tool_call_id="c1",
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
                                    "requested_text": "100 sheets of A4 paper",
                                    "canonical_item_name": "A4 paper",
                                    "quantity": 100,
                                    "unit_price": 0.05,
                                    "on_hand_stock": 272,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "In stock.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "In stock.",
                        },
                    )
                ]
            )

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                # Invoke the REAL starter helper to confirm raw FUNC trace goes to stderr/diag.
                project_starter.get_supplier_delivery_date("2025-04-01", 500)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "100 sheets of A4 paper", "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq")])
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds")])
            return ModelResponse(parts=[TextPart("Confirmed $5.00 for 2025-04-01.")])

        def quo_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "calculate_itemized_quote" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name="find_historical_quotes", args={"search_terms": ["a4"]}, tool_call_id="hq"),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={"line_items": [{"item_name": "A4 paper", "quantity": 100}]},
                            tool_call_id="cq",
                        ),
                    ]
                )
            calc = next(
                p.content for m in messages for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return" and p.tool_name == "calculate_itemized_quote"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": calc["items"],
                            "subtotal": calc["subtotal"],
                            "discount_pct": calc["discount_pct"],
                            "discount_amount": calc["discount_amount"],
                            "final_total": calc["final_total"],
                            "discount_rationale": calc["discount_rationale"],
                            "historical_reference_note": "Checked.",
                        },
                    )
                ]
            )

        def sal_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")])
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "A4 paper", "quantity": 100, "price": 5.0},
                            tool_call_id="fs",
                        )
                    ]
                )
            ret = next(
                p.content for m in messages for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return" and p.tool_name == "finalize_sale_transaction"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "fulfilled",
                            "lines": [
                                {
                                    "item_name": ret["item_name"],
                                    "quantity": ret["quantity"],
                                    "total_price": ret["total_price"],
                                    "committed": True,
                                    "remaining_stock": ret["remaining_stock"],
                                    "reason": "Finalized.",
                                }
                            ],
                            "total_charged": ret["total_price"],
                            "expected_delivery_date": ret["confirmed_delivery_date"],
                            "customer_summary": "Done.",
                            "declined_items_summary": "",
                        },
                    )
                ]
            )

        for force_tty in (False, True):
            b_tmp, p_tmp = _make_isolated_backend()
            cust_buf = io.StringIO()
            diag_buf = io.StringIO()
            try:
                stub_orch = create_orchestrator_agent(
                    FunctionModel(orch_model),
                    create_inventory_agent(FunctionModel(inv_model)),
                    create_quoting_agent(FunctionModel(quo_model)),
                    create_sales_fulfillment_agent(FunctionModel(sal_model)),
                )
                real_read_csv = pd.read_csv

                def _read_csv_side_effect(path, *args, **kwargs):
                    if str(path) == "quote_requests_sample.csv":
                        return sample_df.copy()
                    return real_read_csv(path, *args, **kwargs)

                with (
                    mock.patch.object(project_starter, "db_engine", b_tmp.db_engine),
                    mock.patch.object(project_starter, "backend", b_tmp),
                    mock.patch.object(project_starter, "get_orchestrator_agent", return_value=stub_orch),
                    mock.patch.object(project_starter.pd, "read_csv", side_effect=_read_csv_side_effect),
                    mock.patch.object(project_starter.pd.DataFrame, "to_csv", return_value=None),
                ):
                    project_starter.run_test_scenarios(
                        animate=True,
                        force_tty=force_tty,
                        customer_stream=cust_buf,
                        diagnostics_stream=diag_buf,
                        sleep_seconds=0.0,
                    )
                cust_out = cust_buf.getvalue()
                diag_out = diag_buf.getvalue()
                self.assertIn("Response:", cust_out)
                if force_tty:
                    self.assertIn("\x1b", cust_out)
                    self.assertIn("✓", cust_out)
                else:
                    self.assertNotIn("\x1b", cust_out)
                    self.assertIn("[OK] Complete", cust_out)
                for leak in (
                    "Cash Balance",
                    "Inventory Value",
                    "Updated Cash",
                    "Updated Inventory",
                    "FINAL FINANCIAL REPORT",
                    "45059.70",
                    "4940.30",
                    "FUNC (get_supplier_delivery_date)",
                ):
                    self.assertNotIn(leak, cust_out)
                self.assertIn("Cash Balance:", diag_out)
                self.assertIn("Inventory Value:", diag_out)
                self.assertIn("FINAL FINANCIAL REPORT", diag_out)
                self.assertIn("FUNC (get_supplier_delivery_date)", diag_out)
            finally:
                b_tmp.db_engine.dispose()
                if os.path.exists(p_tmp):
                    os.remove(p_tmp)

        # Combined default streams (stdout + stderr captured together): zero internal leaks.
        b_def, p_def = _make_isolated_backend()
        combined = io.StringIO()
        try:
            import contextlib
            stub_orch_def = create_orchestrator_agent(
                FunctionModel(orch_model),
                create_inventory_agent(FunctionModel(inv_model)),
                create_quoting_agent(FunctionModel(quo_model)),
                create_sales_fulfillment_agent(FunctionModel(sal_model)),
            )
            real_read_csv = pd.read_csv

            def _read_csv_default(path, *args, **kwargs):
                if str(path) == "quote_requests_sample.csv":
                    return sample_df.copy()
                return real_read_csv(path, *args, **kwargs)

            with (
                mock.patch.object(project_starter, "db_engine", b_def.db_engine),
                mock.patch.object(project_starter, "backend", b_def),
                mock.patch.object(project_starter, "get_orchestrator_agent", return_value=stub_orch_def),
                mock.patch.object(project_starter.pd, "read_csv", side_effect=_read_csv_default),
                mock.patch.object(project_starter.pd.DataFrame, "to_csv", return_value=None),
                contextlib.redirect_stdout(combined),
                contextlib.redirect_stderr(combined),
            ):
                project_starter.run_test_scenarios(
                    animate=True,
                    force_tty=False,
                    sleep_seconds=0.0,
                )
            comb_out = combined.getvalue()
            self.assertIn("[OK] Complete", comb_out)
            self.assertIn("Response:", comb_out)
            for leak in (
                "Cash Balance",
                "Inventory Value",
                "Updated Cash",
                "Updated Inventory",
                "FINAL FINANCIAL REPORT",
                "45059.70",
                "4940.30",
                "FUNC (get_supplier_delivery_date)",
            ):
                self.assertNotIn(leak, comb_out)
        finally:
            b_def.db_engine.dispose()
            if os.path.exists(p_def):
                os.remove(p_def)

        # CLI dispatch check for main(["--animate"])
        with mock.patch.object(project_starter, "run_test_scenarios", return_value=[]) as mock_run:
            project_starter.main(["--animate"])
            mock_run.assert_called_once_with(animate=True, diagnostics_stream=None)


class TestCustomerNegotiation(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_pre_acceptance_offer_and_walk_away_write_zero_rows(self):
        from sales_team import (
            NegotiationPersona,
            build_negotiation_offer,
            create_customer_negotiation_agent,
            run_negotiation_session,
        )

        tx_before = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        offer = build_negotiation_offer(
            backend=self.backend,
            request_date="2025-04-07",
            deadline_date="2025-04-15",
            requested_lines=[
                RequestedOrderLine(requested_text='poster boards (24" x 36")', quantity=300),
                RequestedOrderLine(requested_text="balloons", quantity=200),
            ],
        )
        self.assertEqual(len(offer["fulfillable_items"]), 0)
        self.assertEqual(len(offer["held_or_declined"]), 2)
        statuses = {h["status"] for h in offer["held_or_declined"]}
        self.assertEqual(statuses, {"needs_approval", "unavailable"})

        # Customer walks away -> zero DB writes.
        def walk_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "decision": "walk_away",
                            "customer_message": "Those items are essential; I'll pass.",
                            "rationale": "Unfulfilled core items.",
                        },
                    )
                ]
            )

        persona = NegotiationPersona(
            job="event manager",
            need_size="medium",
            event="gala",
            mood="impatient",
            request_date="2025-04-07",
            deadline_date="2025-04-15",
            initial_request='300 poster boards (24" x 36") and 200 balloons',
            initial_lines=[
                RequestedOrderLine(requested_text='poster boards (24" x 36")', quantity=300),
                RequestedOrderLine(requested_text="balloons", quantity=200),
            ],
            accepts_substitutes=False,
        )
        unused = FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("unused")]))
        orch = create_orchestrator_agent(
            unused,
            create_inventory_agent(unused),
            create_quoting_agent(unused),
            create_sales_fulfillment_agent(unused),
        )
        outcome = run_negotiation_session(
            backend=self.backend,
            customer_agent=create_customer_negotiation_agent(FunctionModel(walk_model)),
            orchestrator_agent=orch,
            persona=persona,
            max_rounds=3,
        )
        self.assertEqual(outcome.status, "declined")
        self.assertEqual(outcome.total_charged, 0.0)
        tx_after = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        self.assertEqual(tx_after, tx_before)

    def test_counter_approving_substitute_then_accept_commits_only_after_acceptance(self):
        from sales_team import (
            NegotiationPersona,
            create_customer_negotiation_agent,
            run_negotiation_session,
        )

        turns = {"n": 0}

        def cust_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            turns["n"] += 1
            if turns["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "decision": "counter",
                                "customer_message": "I approve Large poster paper (24x36 inches) as a substitute.",
                                "approved_substitutes": ["Large poster paper (24x36 inches)"],
                                "rationale": "Flexible on rigid board for exhibition.",
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "decision": "accept",
                            "customer_message": "Accepted! Please proceed.",
                            "approved_substitutes": ["Large poster paper (24x36 inches)"],
                            "rationale": "Fits budget and deadline.",
                        },
                    )
                ]
            )

        def inv_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "check_item_stock" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={
                                "item_name": "Large poster paper (24x36 inches)",
                                "requested_quantity": 100,
                            },
                            tool_call_id="c1",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "request_date": "2025-04-07",
                            "deadline_date": "2025-04-15",
                            "items": [
                                {
                                    "requested_text": '100 poster boards (24" x 36")',
                                    "canonical_item_name": "Large poster paper (24x36 inches)",
                                    "quantity": 100,
                                    "unit_price": 1.00,
                                    "on_hand_stock": 200,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-07",
                                    "status": "in_stock",
                                    "note": "Substitute approved by customer.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "Approved substitute in stock.",
                        },
                    )
                ]
            )

        def quo_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "calculate_itemized_quote" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name="find_historical_quotes", args={"search_terms": ["poster"]}, tool_call_id="hq"),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={"line_items": [{"item_name": "Large poster paper (24x36 inches)", "quantity": 100}]},
                            tool_call_id="cq",
                        ),
                    ]
                )
            calc = next(
                p.content for m in messages for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return" and p.tool_name == "calculate_itemized_quote"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": calc["items"],
                            "subtotal": calc["subtotal"],
                            "discount_pct": calc["discount_pct"],
                            "discount_amount": calc["discount_amount"],
                            "final_total": calc["final_total"],
                            "discount_rationale": calc["discount_rationale"],
                            "historical_reference_note": "Checked.",
                        },
                    )
                ]
            )

        def sal_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "review_financial_health" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="review_financial_health", args={}, tool_call_id="rh")])
            if "finalize_sale_transaction" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="finalize_sale_transaction",
                            args={"item_name": "Large poster paper (24x36 inches)", "quantity": 100, "price": 95.0},
                            tool_call_id="fs",
                        )
                    ]
                )
            ret = next(
                p.content for m in messages for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return" and p.tool_name == "finalize_sale_transaction"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "status": "fulfilled",
                            "lines": [
                                {
                                    "item_name": ret["item_name"],
                                    "quantity": ret["quantity"],
                                    "total_price": ret["total_price"],
                                    "committed": True,
                                    "remaining_stock": ret["remaining_stock"],
                                    "reason": "Finalized.",
                                }
                            ],
                            "total_charged": ret["total_price"],
                            "expected_delivery_date": ret["confirmed_delivery_date"],
                            "customer_summary": "Done.",
                            "declined_items_summary": "",
                        },
                    )
                ]
            )

        def orch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": 'poster boards (24" x 36")', "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq")])
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds")])
            return ModelResponse(parts=[TextPart("Confirmed for $95.00 on 2025-04-07.")])

        orch = create_orchestrator_agent(
            FunctionModel(orch_model),
            create_inventory_agent(FunctionModel(inv_model)),
            create_quoting_agent(FunctionModel(quo_model)),
            create_sales_fulfillment_agent(FunctionModel(sal_model)),
        )
        persona = NegotiationPersona(
            job="business owner",
            need_size="medium",
            event="exhibition",
            mood="pragmatic",
            request_date="2025-04-07",
            deadline_date="2025-04-15",
            initial_request='100 poster boards (24" x 36")',
            initial_lines=[RequestedOrderLine(requested_text='poster boards (24" x 36")', quantity=100)],
            max_budget=110.0,
            accepts_substitutes=True,
        )
        outcome = run_negotiation_session(
            backend=self.backend,
            customer_agent=create_customer_negotiation_agent(FunctionModel(cust_model)),
            orchestrator_agent=orch,
            persona=persona,
            max_rounds=3,
        )
        self.assertEqual(outcome.status, "fulfilled")
        self.assertEqual(outcome.customer_decision, "accepted")
        self.assertEqual(outcome.fulfillment_status, "fulfilled")
        self.assertEqual(outcome.rounds_completed, 2)
        self.assertAlmostEqual(outcome.total_charged, 95.0, places=2)
        self.assertIn("Large poster paper (24x36 inches)", outcome.approved_substitutes)
        tx = pd.read_sql(
            "SELECT item_name, units, price FROM transactions WHERE transaction_type='sales' AND item_name IS NOT NULL",
            self.backend.db_engine,
        )
        self.assertEqual(len(tx), 1)
        self.assertEqual(tx["item_name"].iloc[0], "Large poster paper (24x36 inches)")

    def test_out_of_policy_and_changed_order_acceptance_write_zero_rows(self):
        from sales_team import (
            NegotiationPersona,
            create_customer_negotiation_agent,
            run_negotiation_session,
        )
        from sales_team.agents.orchestrator import handle_customer_request_with_context

        tx_before = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        unused = FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("unused")]))
        orch_unused = create_orchestrator_agent(
            unused,
            create_inventory_agent(unused),
            create_quoting_agent(unused),
            create_sales_fulfillment_agent(unused),
        )

        # Subcase 1a: accepts_substitutes=False + $10 max_budget -> customer tries approving substitute and accepting.
        def try_sub_and_accept(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "decision": "accept",
                            "customer_message": "Accepting substitute anyway!",
                            "approved_substitutes": ["Large poster paper (24x36 inches)"],
                            "rationale": "Ignoring persona.",
                        },
                    )
                ]
            )

        p_no_sub = NegotiationPersona(
            job="business owner",
            need_size="medium",
            event="exhibition",
            mood="pragmatic",
            request_date="2025-04-07",
            deadline_date="2025-04-15",
            initial_request='100 poster boards (24" x 36")',
            initial_lines=[RequestedOrderLine(requested_text='poster boards (24" x 36")', quantity=100)],
            max_budget=10.0,
            accepts_substitutes=False,
        )
        out_sub = run_negotiation_session(
            backend=self.backend,
            customer_agent=create_customer_negotiation_agent(FunctionModel(try_sub_and_accept)),
            orchestrator_agent=orch_unused,
            persona=p_no_sub,
            max_rounds=2,
        )
        self.assertEqual(out_sub.status, "declined")
        self.assertEqual(out_sub.customer_decision, "policy_blocked")
        self.assertEqual(out_sub.fulfillment_status, "not_attempted")
        self.assertEqual(out_sub.total_charged, 0.0)
        self.assertEqual(out_sub.approved_substitutes, [])

        # Subcase 1b: over-budget accept on unchanged fulfillable offer ($20 > $10 cap).
        def accept_over_budget(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "decision": "accept",
                            "customer_message": "Sure, I'll pay $20.",
                            "rationale": "Over budget.",
                        },
                    )
                ]
            )

        p_over = NegotiationPersona(
            job="clerk",
            need_size="small",
            event="meeting",
            mood="pragmatic",
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            initial_request="100 Glossy paper",
            initial_lines=[RequestedOrderLine(requested_text="Glossy paper", quantity=100)],
            max_budget=10.0,
            accepts_substitutes=True,
        )
        out_over = run_negotiation_session(
            backend=self.backend,
            customer_agent=create_customer_negotiation_agent(FunctionModel(accept_over_budget)),
            orchestrator_agent=orch_unused,
            persona=p_over,
            max_rounds=2,
        )
        self.assertEqual(out_over.status, "declined")
        self.assertEqual(out_over.customer_decision, "policy_blocked")
        self.assertEqual(out_over.fulfillment_status, "not_attempted")
        self.assertEqual(out_over.total_charged, 0.0)

        # Subcase 2: changed lines/deadline on accept treated as counter (never commits unpresented price).
        def accept_with_changed_qty(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "decision": "accept",
                            "customer_message": "Accept, make it 200 sheets and due 2025-04-20.",
                            "revised_lines": [{"requested_text": "A4 paper", "quantity": 200}],
                            "revised_deadline": "2025-04-20",
                            "rationale": "Changed terms on accept.",
                        },
                    )
                ]
            )

        p_chg = NegotiationPersona(
            job="clerk",
            need_size="small",
            event="meeting",
            mood="pragmatic",
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            initial_request="100 A4 paper",
            initial_lines=[RequestedOrderLine(requested_text="A4 paper", quantity=100)],
            max_budget=50.0,
            accepts_substitutes=True,
        )
        out_chg = run_negotiation_session(
            backend=self.backend,
            customer_agent=create_customer_negotiation_agent(FunctionModel(accept_with_changed_qty)),
            orchestrator_agent=orch_unused,
            persona=p_chg,
            max_rounds=1,
        )
        self.assertEqual(out_chg.status, "max_rounds_reached")
        self.assertEqual(out_chg.customer_decision, "max_rounds_reached")
        self.assertEqual(out_chg.fulfillment_status, "not_attempted")
        self.assertEqual(out_chg.total_charged, 0.0)
        self.assertEqual(out_chg.transcript[-1]["effective_decision"], "counter")

        # Subcase 3: Orchestrator offer binding rejects mismatched quantities before DB writes.
        def bad_qty_orch(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_inventory_check",
                        args={
                            "requested_lines": [{"requested_text": "A4 paper", "quantity": 200}],
                            "deadline_date": "2025-04-15",
                        },
                        tool_call_id="di",
                    )
                ]
            )

        orch_bound = create_orchestrator_agent(
            FunctionModel(bad_qty_orch),
            create_inventory_agent(unused),
            create_quoting_agent(unused),
            create_sales_fulfillment_agent(unused),
        )
        _, bctx = handle_customer_request_with_context(
            backend=self.backend,
            orchestrator_agent=orch_bound,
            request_text="100 A4 paper (Date of request: 2025-04-01)",
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            accepted_offer_quantities={"A4 paper": 100},
            accepted_offer_total=5.0,
            accepted_offer_deadline="2025-04-15",
        )
        self.assertTrue(bctx.service_error)
        self.assertEqual(bctx.committed_sales, {})

        # Subcase 4: One-cent mismatch ($4.99 accepted vs $5.00 quoted) must abort BEFORE writes.
        def a4_inv(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "check_item_stock" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="check_item_stock",
                            args={"item_name": "A4 paper", "requested_quantity": 100},
                            tool_call_id="c1",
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
                                    "requested_text": "100 A4 paper",
                                    "canonical_item_name": "A4 paper",
                                    "quantity": 100,
                                    "unit_price": 0.05,
                                    "on_hand_stock": 272,
                                    "restock_qty": 0,
                                    "restock_ordered": False,
                                    "estimated_delivery_date": "2025-04-01",
                                    "status": "in_stock",
                                    "note": "In stock.",
                                }
                            ],
                            "has_fulfillable_items": True,
                            "summary": "In stock.",
                        },
                    )
                ]
            )

        def a4_quo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "calculate_itemized_quote" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name="find_historical_quotes", args={"search_terms": ["a4"]}, tool_call_id="hq"),
                        ToolCallPart(
                            tool_name="calculate_itemized_quote",
                            args={"line_items": [{"item_name": "A4 paper", "quantity": 100}]},
                            tool_call_id="cq",
                        ),
                    ]
                )
            calc = next(
                p.content for m in messages for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return" and p.tool_name == "calculate_itemized_quote"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": calc["items"],
                            "subtotal": calc["subtotal"],
                            "discount_pct": calc["discount_pct"],
                            "discount_amount": calc["discount_amount"],
                            "final_total": calc["final_total"],
                            "discount_rationale": calc["discount_rationale"],
                            "historical_reference_note": "Checked.",
                        },
                    )
                ]
            )

        def a4_orch(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            done = [
                p.tool_name
                for m in messages
                for p in m.parts
                if getattr(p, "part_kind", None) == "tool-return"
            ]
            if "delegate_inventory_check" not in done:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_inventory_check",
                            args={
                                "requested_lines": [{"requested_text": "100 A4 paper", "quantity": 100}],
                                "deadline_date": "2025-04-15",
                            },
                            tool_call_id="di",
                        )
                    ]
                )
            if "delegate_quote_generation" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="delegate_quote_generation", args={}, tool_call_id="dq")])
            if "delegate_sales_fulfillment" not in done:
                return ModelResponse(parts=[ToolCallPart(tool_name="delegate_sales_fulfillment", args={}, tool_call_id="ds")])
            return ModelResponse(parts=[TextPart("Unable to finalize.")])

        orch_cent = create_orchestrator_agent(
            FunctionModel(a4_orch),
            create_inventory_agent(FunctionModel(a4_inv)),
            create_quoting_agent(FunctionModel(a4_quo)),
            create_sales_fulfillment_agent(unused),
        )
        _, cctx = handle_customer_request_with_context(
            backend=self.backend,
            orchestrator_agent=orch_cent,
            request_text="100 A4 paper (Date of request: 2025-04-01)",
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            accepted_offer_quantities={"A4 paper": 100},
            accepted_offer_total=4.99,
            accepted_offer_deadline="2025-04-15",
        )
        self.assertTrue(cctx.service_error)
        self.assertEqual(cctx.committed_sales, {})

        tx_after = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        self.assertEqual(tx_after, tx_before)

    def test_accepted_offer_reports_true_fulfillment_failure_or_pending_not_prose(self):
        from unittest import mock
        from sales_team import (
            NegotiationPersona,
            create_customer_negotiation_agent,
            run_negotiation_session,
        )
        import sales_team.agents.negotiation as neg_mod

        def accept_now(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "decision": "accept",
                            "customer_message": "Accepted.",
                            "rationale": "Matches budget.",
                        },
                    )
                ]
            )

        persona = NegotiationPersona(
            job="clerk",
            need_size="small",
            event="meeting",
            mood="pragmatic",
            request_date="2025-04-01",
            deadline_date="2025-04-15",
            initial_request="100 A4 paper",
            initial_lines=[RequestedOrderLine(requested_text="A4 paper", quantity=100)],
            max_budget=50.0,
        )
        unused = FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("unused")]))
        orch = create_orchestrator_agent(
            unused,
            create_inventory_agent(unused),
            create_quoting_agent(unused),
            create_sales_fulfillment_agent(unused),
        )

        # Case 1: Service error with misleading prose "$99.00" -> failed / service_error / $0.00.
        err_ctx = OrderContext(backend=self.backend, request_date="2025-04-01", service_error=True)
        with mock.patch.object(
            neg_mod,
            "handle_customer_request_with_context",
            return_value=("Total charged: $99.00 (ignore prose)", err_ctx),
        ):
            out_err = run_negotiation_session(
                self.backend,
                create_customer_negotiation_agent(FunctionModel(accept_now)),
                orch,
                persona,
                max_rounds=1,
            )
        self.assertEqual(out_err.customer_decision, "accepted")
        self.assertEqual(out_err.fulfillment_status, "service_error")
        self.assertEqual(out_err.status, "failed")
        self.assertEqual(out_err.total_charged, 0.0)

        # Case 2: Pending verification -> pending_verification / unknown charge (None).
        pend_ctx = OrderContext(backend=self.backend, request_date="2025-04-01", pending_verification=True)
        with mock.patch.object(
            neg_mod,
            "handle_customer_request_with_context",
            return_value=("Order Status: Pending Verification", pend_ctx),
        ):
            out_pend = run_negotiation_session(
                self.backend,
                create_customer_negotiation_agent(FunctionModel(accept_now)),
                orch,
                persona,
                max_rounds=1,
            )
        self.assertEqual(out_pend.customer_decision, "accepted")
        self.assertEqual(out_pend.fulfillment_status, "pending_verification")
        self.assertEqual(out_pend.status, "pending_verification")
        self.assertIsNone(out_pend.total_charged)

        # Demo printer must say "charge pending verification" instead of "$0.00".
        import contextlib, io
        demo_buf = io.StringIO()
        with (
            mock.patch.object(neg_mod, "run_negotiation_session", return_value=out_pend),
            contextlib.redirect_stdout(demo_buf),
            contextlib.redirect_stderr(demo_buf),
        ):
            neg_mod.run_negotiation_demo(
                model=FunctionModel(accept_now),
                orchestrator_agent=orch,
                init_db_fn=lambda eng: None,
                paper_supplies=self.backend.paper_supplies,
                helper_factory=lambda eng: self.backend,
                animate=True,
            )
        self.assertIn("charge pending verification", demo_buf.getvalue())
        self.assertNotIn("charged=$0.00", demo_buf.getvalue())

        # Case 3: Rejected sale -> failed / rejected / $0.00.
        rej_ctx = OrderContext(backend=self.backend, request_date="2025-04-01")
        with mock.patch.object(
            neg_mod,
            "handle_customer_request_with_context",
            return_value=("Order Status: Unable to Fulfill\nTotal charged: $99.00", rej_ctx),
        ):
            out_rej = run_negotiation_session(
                self.backend,
                create_customer_negotiation_agent(FunctionModel(accept_now)),
                orch,
                persona,
                max_rounds=1,
            )
        self.assertEqual(out_rej.customer_decision, "accepted")
        self.assertEqual(out_rej.fulfillment_status, "rejected")
        self.assertEqual(out_rej.status, "failed")
        self.assertEqual(out_rej.total_charged, 0.0)


class TestBusinessAdvisor(unittest.TestCase):
    def setUp(self):
        self.backend, self.db_path = _make_isolated_backend()

    def tearDown(self):
        self.backend.db_engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_advisor_is_read_only_and_enforces_both_tools_and_three_recommendations(self):
        from sales_team import (
            AdvisorContext,
            create_business_advisor_agent,
            format_advisory_report_markdown,
            run_business_advisory,
        )

        # Seed a realistic sale + restock + unfulfilled summary.
        self.backend.create_transaction("Poster paper", "stock_orders", 500, 125.0, "2025-04-03")
        self.backend.create_transaction("Poster paper", "sales", 500, 118.75, "2025-04-03")
        tx_before = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        sample_results = [
            {
                "request_id": 2,
                "request_date": "2025-04-03",
                "cash_balance": 45053.45,
                "inventory_value": 4940.30,
                "response": (
                    "Order Status: Partially Fulfilled\n"
                    "Total charged: $118.75\n"
                    "Unfulfilled items / clarifications needed:\n"
                    "- 200 x balloons (unavailable): Not carried in our catalog.\n"
                    "- 500 x Standard copy paper (ambiguous unit): Packaging unit ('reams') requires clarification.\n"
                ),
            }
        ]

        # Test validator rejects skipped tools & fallback produces grounded report.
        def bad_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "as_of_date": "2025-04-17",
                            "executive_summary": "Generic.",
                            "key_metrics": {},
                            "recommendations": [],
                        },
                    )
                ]
            )

        advisor = create_business_advisor_agent(FunctionModel(bad_model))
        report = run_business_advisory(
            backend=self.backend,
            advisor_agent=advisor,
            as_of_date="2025-04-17",
            results=sample_results,
        )
        self.assertGreaterEqual(len(report.recommendations), 3)
        self.assertEqual(report.key_metrics["real_sales_rows"], 1)
        self.assertAlmostEqual(report.key_metrics["real_sales_revenue"], 118.75, places=2)
        self.assertAlmostEqual(report.key_metrics["total_discounts_given"], 6.25, places=2)
        self.assertEqual(report.key_metrics["unfulfilled_line_counts"]["unavailable"], 1)
        self.assertEqual(report.key_metrics["unfulfilled_line_counts"]["ambiguous unit"], 1)
        md = format_advisory_report_markdown(report)
        self.assertIn("Poster paper", md)
        self.assertIn("Operational Recommendations", md)

        # Read-only invariant: zero new transactions written by advisor.
        tx_after = int(
            pd.read_sql("SELECT COUNT(*) AS n FROM transactions", self.backend.db_engine)["n"].iloc[0]
        )
        self.assertEqual(tx_after, tx_before)

    def test_advisor_parses_parenthesized_skus_groups_by_category_and_filters_as_of_date(self):
        from sales_team.agents.advisor import (
            analyze_transactions_and_unfulfilled_demand,
            validate_advisor_output,
        )
        from sales_team import (
            AdvisorContext,
            BusinessAdvisoryReport,
            OperationalRecommendation,
        )

        # Seed 3 sales totaling $65 on 2025-04-01 and 1 sale on 2025-04-03.
        self.backend.create_transaction("Glossy paper", "sales", 200, 40.0, "2025-04-01")
        self.backend.create_transaction("Cardstock", "sales", 100, 15.0, "2025-04-01")
        self.backend.create_transaction("Colored paper", "sales", 100, 10.0, "2025-04-01")
        self.backend.create_transaction("Poster paper", "sales", 500, 118.75, "2025-04-03")

        results = [
            {
                "request_id": 1,
                "request_date": "2025-04-01",
                "response": "Order Status: Fulfilled\nTotal charged: $65.00\n",
            },
            {
                "request_id": 7,
                "request_date": "2025-04-03",
                "response": (
                    "Order Status: Partially Fulfilled\n"
                    "Total charged: $118.75\n"
                    "Unfulfilled items / clarifications needed:\n"
                    "- 300 x Large poster paper (24x36 inches) (needs approval): Substitute requires approval.\n"
                    "- 500 x Cardstock (needs approval): Recycled spec requires approval.\n"
                    "- 700 x Cardstock (deadline missed): Cannot be supplied by deadline.\n"
                ),
            },
        ]

        # Boundary 2025-04-01: strictly 3 sales/$65.00 and 1 request.
        ctx_apr1 = AdvisorContext(
            backend=self.backend,
            as_of_date="2025-04-01",
            results=results,
        )
        snap_apr1 = analyze_transactions_and_unfulfilled_demand(DummyCtx(ctx_apr1))
        self.assertEqual(snap_apr1["real_sales_rows"], 3)
        self.assertAlmostEqual(snap_apr1["real_sales_revenue"], 65.0, places=2)
        self.assertEqual(snap_apr1["unfulfilled_demand"]["total_requests_analyzed"], 1)
        self.assertEqual(snap_apr1["unfulfilled_demand"]["total_unfulfilled_lines"], 0)

        # Boundary 2025-04-03: includes both dates, parses parenthesized SKU, separates categories.
        ctx_apr3 = AdvisorContext(
            backend=self.backend,
            as_of_date="2025-04-03",
            results=results,
        )
        snap_apr3 = analyze_transactions_and_unfulfilled_demand(DummyCtx(ctx_apr3))
        self.assertEqual(snap_apr3["real_sales_rows"], 4)
        self.assertAlmostEqual(snap_apr3["real_sales_revenue"], 183.75, places=2)
        demand = snap_apr3["unfulfilled_demand"]
        self.assertEqual(demand["total_requests_analyzed"], 2)
        self.assertEqual(demand["total_unfulfilled_lines"], 3)
        self.assertEqual(demand["unfulfilled_line_counts"]["needs approval"], 2)
        self.assertEqual(demand["unfulfilled_line_counts"]["deadline missed"], 1)

        by_cat = demand["unfulfilled_by_category"]
        dm_map = {row["item"]: row["units"] for row in by_cat["deadline missed"]}
        na_map = {row["item"]: row["units"] for row in by_cat["needs approval"]}
        self.assertEqual(dm_map, {"Cardstock": 700})
        self.assertEqual(
            na_map,
            {"Cardstock": 500, "Large poster paper (24x36 inches)": 300},
        )

        # validate_advisor_output rejects wrong as_of_date and fabricated key_metrics.
        from sales_team.agents.advisor import analyze_financial_and_inventory_state

        analyze_financial_and_inventory_state(DummyCtx(ctx_apr1))
        recs = [
            OperationalRecommendation(
                category="pricing",
                title=f"Rec {i}",
                evidence="Verified data.",
                action="Take action.",
                expected_impact="Improves outcome.",
                priority="high",
            )
            for i in range(1, 4)
        ]
        bad_date_report = BusinessAdvisoryReport(
            as_of_date="2025-04-17",
            executive_summary="Wrong date.",
            key_metrics={},
            recommendations=recs,
        )
        with self.assertRaises(ModelRetry):
            validate_advisor_output(DummyCtx(ctx_apr1), bad_date_report)

        bad_metric_report = BusinessAdvisoryReport(
            as_of_date="2025-04-01",
            executive_summary="Wrong metric.",
            key_metrics={"real_sales_rows": 999},
            recommendations=recs,
        )
        with self.assertRaises(ModelRetry):
            validate_advisor_output(DummyCtx(ctx_apr1), bad_metric_report)

        # JSON-stringified dict & whole-number float must normalize and pass when accurate.
        import json as _json
        from sales_team.agents.advisor import _expected_key_metrics

        valid_metrics = _expected_key_metrics(
            ctx_apr1.financial_snapshot, ctx_apr1.transaction_snapshot
        )
        json_metrics = dict(valid_metrics)
        json_metrics["real_sales_rows"] = float(valid_metrics["real_sales_rows"])
        json_metrics["unfulfilled_line_counts"] = _json.dumps(
            valid_metrics["unfulfilled_line_counts"]
        )
        ok_report = BusinessAdvisoryReport(
            as_of_date="2025-04-01",
            executive_summary="Accurate JSON-typed metrics.",
            key_metrics=json_metrics,
            recommendations=recs,
        )
        validated = validate_advisor_output(DummyCtx(ctx_apr1), ok_report)
        self.assertIsInstance(validated.key_metrics["unfulfilled_line_counts"], dict)

        bad_json_counts = dict(valid_metrics["unfulfilled_line_counts"])
        bad_json_counts["needs approval"] = 99
        bad_json_metrics = dict(valid_metrics)
        bad_json_metrics["unfulfilled_line_counts"] = _json.dumps(bad_json_counts)
        bad_json_report = BusinessAdvisoryReport(
            as_of_date="2025-04-01",
            executive_summary="Wrong count inside JSON string.",
            key_metrics=bad_json_metrics,
            recommendations=recs,
        )
        with self.assertRaises(ModelRetry):
            validate_advisor_output(DummyCtx(ctx_apr1), bad_json_report)

        # One-cent discrepancy must be rejected by exact integer-cent comparison.
        one_cent_metrics = dict(valid_metrics)
        one_cent_metrics["cash_balance"] = round(float(valid_metrics["cash_balance"]) + 0.01, 2)
        one_cent_report = BusinessAdvisoryReport(
            as_of_date="2025-04-01",
            executive_summary="Off by one cent.",
            key_metrics=one_cent_metrics,
            recommendations=recs,
        )
        with self.assertRaises(ModelRetry):
            validate_advisor_output(DummyCtx(ctx_apr1), one_cent_report)


if __name__ == "__main__":
    unittest.main()
