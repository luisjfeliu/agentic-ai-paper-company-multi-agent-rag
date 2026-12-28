# Reflection Report — Beaver's Choice Paper Company Multi-Agent System

## 1. System Architecture & Workflow Explanation

The system is built with **`pydantic-ai` (`2.84.0`)** and uses **5 agents** (4 core transaction agents plus Agent #5, the read-only Business Advisor Agent — within the 5-agent maximum) with strict, non-overlapping responsibilities coordinated through shared typed contexts (`OrderContext` / `AdvisorContext` passed via `RunContext`). While `project_starter.py` retains all original starter database helpers untouched and exposes the evaluation entry point (`run_test_scenarios()`), the multi-agent implementation is organized cleanly inside the modular `sales_team/` package (`config.py`, `schemas.py`, `catalog.py`, `animation.py`, `agents/inventory.py`, `agents/quoting.py`, `agents/sales.py`, `agents/orchestrator.py`, `agents/advisor.py`, and the separate optional demo `agents/negotiation.py`) and injected via a frozen `PaperCompanyBackend` dependency container.

### Agent Roles & Non-Overlapping Responsibilities

| # | Agent | Module | Responsibility&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Output Contract |
|---:|:---|:---|:---|:---|
| 1 | **Orchestrator Agent** (`orchestrator_agent`) | `sales_team/agents/orchestrator.py` | Parses customer line items and dates (`YYYY-MM-DD`), delegates sequentially (`Inventory → Quoting → Sales`), skips quoting/sales when nothing is fulfillable, handles error/pending-verification recovery, and returns a deterministic, customer-safe final response. | `str` (synthesized deterministically via `build_customer_response_from_context`) |
| 2 | **Inventory Agent** (`inventory_agent`) | `sales_team/agents/inventory.py` | Resolves free-text item phrases to exact `paper_supplies` names, flags non-catalog items, ambiguous packaging units (`ambiguous_unit`), and unsupported material substitutions (`needs_approval`), checks cumulative dated stock (including in-transit orders), estimates supplier lead times, and places cash- and deadline-checked `stock_orders`. | `InventoryAssessment` |
| 3 | **Quoting Agent** (`quoting_agent`) | `sales_team/agents/quoting.py` | Consults historical quotes (filtering invalid `-1` / error rows and flagging 100x scaling outliers) and computes deterministic catalog-grounded line subtotals, tiered bulk discounts (`0% / 5% / 8% / 10%`), and whole-dollar rounding adjustments when a positive discount applies and the post-tier total is `>= $50`. | `QuoteProposal` |
| 4 | **Sales / Fulfillment Agent** (`sales_fulfillment_agent`) | `sales_team/agents/sales.py` | Runs internal cash and full 46-SKU inventory health checks before any customer sale transaction, re-verifies approved sale lines and dated availability (reconciling intervening sales against restock receipts), commits idempotent `sales` rows under `_SALES_LOCK`, and keeps internal financial figures out of customer text. | `FulfillmentReceipt` |
| 5 | **Business Advisor Agent** (`business_advisor_agent`) | `sales_team/agents/advisor.py` | Strictly read-only post-evaluation analytics over cash, full 46-SKU stock, inclusive `as_of_date`-filtered transactions, and unfulfilled demand grouped by `(category, item)`; produces verified, data-grounded operational recommendations. | `BusinessAdvisoryReport` |

### End-to-End Orchestration & Data Flow

1. **Request intake (`handle_customer_request`)**: Normalizes `request_date` (explicit or parsed from `(Date of request: ...)`) and extracts the authoritative delivery deadline (`extract_deadline_date`) strictly as `YYYY-MM-DD`, stripping any request-date clause so request dates are never mistaken for deadlines.
2. **Inventory & restocking (`delegate_inventory_check`)**: Resolves every `RequestedOrderLine` deterministically via `resolve_catalog_item()`, separating:
   - Unambiguous matched SKUs → `OrderContext.requested_quantities` (eligible for stock checks and restocking).
   - Ambiguous packaging-unit SKUs (e.g., `reams`, `packets`, `box`/`boxes`) → `OrderContext.ambiguous_unit_items` (reported as `status="ambiguous_unit"`; blocked from restocking).
   - Unsupported material substitutions (recycled cardstock, rigid poster board, biodegradable/compostable tableware) → `OrderContext.substitution_approval_items` (reported as `status="needs_approval"`; blocked from restocking or charging without customer approval).
   - Unmatched non-catalog lines → `OrderContext.non_catalog_requests` (preserved even if an agent omits them).
   The tool runs `await inventory_agent.run(...)` sequentially and derives `approved_quote_quantities` strictly from items with `status` in `{"in_stock", "restocked"}`.
3. **Quoting (`delegate_quote_generation`)**: If `approved_quote_quantities` is empty, quoting and sales are skipped immediately. Otherwise `await quoting_agent.run(...)` queries filtered history, computes deterministic pricing, and populates `OrderContext.approved_sale_lines` directly from each line's `discounted_line_total`.
4. **Sales fulfillment (`delegate_sales_fulfillment`)**: `await sales_fulfillment_agent.run(...)` must call `review_financial_health()` first (receiving only `{as_of_date, health_ok, status, note}` in LLM context while storing full figures on `ctx.deps.financial_health_snapshot`), then attempts `finalize_sale_transaction()` for every approved SKU. If a transient error occurs after `create_transaction()` calls `to_sql`, `_UNRESOLVED_SALES` serializes matching `(db, item_name, tx_date)` writes through `_reconcile_unresolved_entry()` so no request can double-charge or claim another request's sale. If an outcome still cannot be verified, `UnresolvedSaleError` marks `pending_verification=True` rather than issuing a misleading charge or rejection.
5. **Deterministic customer response (`build_customer_response_from_context`)**: Rather than trusting free-text LLM output, the final response is composed deterministically from validated `OrderContext` state — deriving order status (`Fulfilled`, `Partially Fulfilled`, `Unable to Fulfill`, `Pending Verification`, or `Service Unavailable`), itemized committed quantities and unit prices, a committed-lines-only pricing/discount note (never rendering unchecked worker prose such as `discount_rationale` or `line.reason`), total charged, expected delivery date, stripped non-duplicate item labels, and customer-safe reasons preserving packaging units (`'reams'`, `'packets'`) and material-substitution approval notices.

### Complete Tool-to-Starter-Helper Mapping (7 of 7 Required Helpers Used)

| Agent | Tool | Purpose | Starter Helper(s) / Source | Key Inputs → Outputs |
|---|---|---|---|---|
| Orchestrator | `delegate_inventory_check` | Parse lines, classify catalog/unit/substitution status, run Inventory Agent | `resolve_catalog_item` + `inventory_agent` | `(requested_lines, deadline_date)` → `InventoryAssessment`, `approved_quote_quantities` |
| Orchestrator | `delegate_quote_generation` | Run Quoting Agent on fulfillable items only | `quoting_agent` | `(customer_context)` → `QuoteProposal`, `approved_sale_lines` |
| Orchestrator | `delegate_sales_fulfillment` | Run Sales Agent & handle retry/error/pending reconciliation | `sales_fulfillment_agent`, `build_receipt_from_context` | `()` → `FulfillmentReceipt` or pending/service status |
| Inventory | `lookup_catalog_and_inventory` | Resolve free-text phrases & snapshot stock | **`get_all_inventory(as_of_date)`** + `paper_supplies` | `(item_queries)` → `{catalog_matches, duplicate_canonical_items, stock_map}` |
| Inventory | `check_item_stock` | Cumulative dated availability & min-stock threshold | **`get_stock_level(item_name, as_of_date)`**, **`get_supplier_delivery_date(date, qty)`** | `(item_name, requested_quantity)` → `{current_stock, available_by_deadline, earliest_fulfillment_date, min_stock_level}` |
| Inventory | `estimate_restock_delivery` | Check shortfall-first supplier lead time & buffer fallback | **`get_supplier_delivery_date(date, qty)`** | `(quantity, min_stock_buffer, deadline_date)` → `{recommended_order_quantity, meets_deadline}` |
| Inventory | `place_restock_order` | Serialized cash-/deadline-/approval-checked restock order | **`get_cash_balance`**, **`get_supplier_delivery_date`**, **`get_stock_level`**, **`create_transaction('stock_orders')`** | `(item_name, quantity, is_replenishment)` → `{ordered, cost, new_stock, estimated_delivery_date}` |
| Quoting | `find_historical_quotes` | Keyword search with fallback, drop `-1`/error rows, flag 100x outliers | **`search_quote_history(search_terms, limit)`** | `(search_terms, limit)` → `{match_count, outlier_count, matches}` |
| Quoting | `calculate_itemized_quote` | Deterministic catalog pricing, bulk tiers (`0/5/8/10%`), rounding & exact cent allocation | `paper_supplies` (`unit_price`) | `(line_items)` → `{items, subtotal, discount_pct, discount_amount, final_total}` |
| Sales | `review_financial_health` | Internal solvency & 46-SKU valuation (drops `$50k` dummy seed sale) | **`get_cash_balance`**, **`generate_financial_report`**, **`get_all_inventory(as_of_date)`** | `()` → `{as_of_date, health_ok, status, note}` (totals stored internally) |
| Sales | `finalize_sale_transaction` | Re-verify health/approval/dated stock (with intervening sales) & commit sale idempotently | **`get_stock_level`**, **`get_supplier_delivery_date`**, **`create_transaction('sales')`** | `(item_name, quantity, price, delivery_date)` → `{committed, remaining_stock, confirmed_delivery_date}` |
| Business Advisor | `analyze_financial_and_inventory_state` | Read-only solvency, 46-SKU valuation & low/depleted SKU snapshot | **`get_cash_balance`**, **`generate_financial_report`**, **`get_all_inventory(as_of_date)`** | `()` → `{cash_balance, full_inventory_value, low_or_depleted_seeded_items}` |
| Business Advisor | `analyze_transactions_and_unfulfilled_demand` | Inclusive `as_of_date` SQL over `transactions` & `(category, item)` demand parsing | SQLite `transactions` + `test_results.csv` | `()` → `{real_sales_*, post_seed_restock_*, unfulfilled_demand.unfulfilled_by_category}` |

All **7 required starter helper functions** (`create_transaction`, `get_all_inventory`, `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance`, `generate_financial_report`, `search_quote_history`) are actively wired into agent tools.

### Key Architectural & Engineering Decisions

- **Framework & model configuration (`pydantic-ai` 2.x):** Chosen for strongly typed Pydantic output validation, `ModelRetry` self-correction loops, `RunContext` dependency injection, and offline deterministic testing with `FunctionModel`. The default configuration in `sales_team/config.py` targets Udacity/Vocareum **`gpt-6-luna`** (`https://openai.vocareum.com/v1`, `UDACITY_OPENAI_API_KEY`) with `thinking=False` and `extra_body={"reasoning_effort": "none"}` to avoid Chat Completions tool-call rejections.
- **Evaluation model override & provenance:** During S08 evaluation on 2026-12-27, `https://openai.vocareum.com/v1/chat/completions` returned empty-body HTTP `500` errors across all models (`gpt-6-luna`, `gpt-4o-mini`, `gpt-5-mini`). A temporary external OpenAI-compatible override (`gemini-helium`) was used with explicit user approval to generate the committed `test_results.csv` (commit `ba0510b`) from a fresh `seed=137` SQLite database (`munder_difflin.db`). That temporary override (including its URL and API key variable) was removed before final submission so `sales_team/config.py` defaults to `gpt-6-luna` via Udacity/Vocareum (`OPENAI_BASE_URL` and the explicit `build_model(model_name=...)` argument remain configurable). Note that behavior under `gpt-6-luna` (latency, phrasing, retry frequency) was verified on earlier S04–S06 smoke tests prior to the proxy outage, whereas the final 20-request CSV reflects `gemini-helium`.
- **SQLite `YYYY-MM-DD` date normalization:** Because SQLite evaluates `transaction_date <= as_of_date` lexicographically, all dates passed into starter helpers and written to `transactions` are normalized strictly to `YYYY-MM-DD` (avoiding `T00:00:00` mismatches on same-day queries).
- **Full 46-SKU inventory valuation:** The starter `generate_financial_report()` values only the 18 seeded rows in the `inventory` table and includes the `item_name=None` `$50,000` cash seed row in `top_selling_products`. Both `review_financial_health()` and `run_test_scenarios()` supplement it with `compute_full_inventory_value()` using `get_all_inventory(as_of_date)` across all 46 `paper_supplies` SKUs.
- **Single-price-column profitability trade-off:** The starter catalog stores one `unit_price` column used for both supplier procurement cost (`stock_orders`) and customer list price (`sales`). Consequently, any bulk discount on a restocked item creates a negative margin on those restocked units. Discounts are intentionally capped at `10%` (`0% / 5% / 8% / 10%`, plus whole-dollar rounding down when a positive discount applies and the post-tier total is `>= $50`) to honor realistic B2B volume pricing while bounding net losses.
- **Privacy & safety boundaries:** Detailed balances are never returned to the Sales Agent LLM context; forbidden financial/diagnostic terms, raw error class names, secret prefixes, and snapshot balances are blocked across validators and fallback renderers.

---

## 2. Evaluation Results Discussion (`test_results.csv`)

### Quantitative Summary

The full evaluation processed all **20 sample requests** from `quote_requests_sample.csv` chronologically (`2025-04-01` → `2025-04-17`) starting from a freshly initialized `seed=137` database (note: `sort_values("request_date")` ordered the four `2025-04-08` requests as `#13, #12, #10, #11`):

| Metric | Value | Rubric Target / Check |
|---|---|---|
| Total requests evaluated | **20** (0 null, 0 crashed, 0 `Service Unavailable`, 0 `Pending Verification`) | All 20 requests |
| Outcome breakdown | **7 Fulfilled · 9 Partially Fulfilled · 4 Unable to Fulfill** | ≥ 3 fulfilled & ≥ 1 rejected |
| Requests changing `cash_balance` | **14** | ≥ 3 requests |
| Starting / ending `cash_balance` | **$45,059.70 → $44,968.80** (`-$90.90` net cash) | Rounded to exact cents |
| Starting / ending full 46-SKU `inventory_value` | **$4,940.30 → $4,699.60** (`-$240.70` inventory drawn down) | Full-catalog valuation |
| Starting / ending total assets (`cash + inventory`) | **$50,000.00 → $49,668.40** (`-$331.60` net) | Equals total discounts given |
| Total customer subtotal (list value) | **$3,825.50** | Exact sum of fulfilled list totals |
| Total customer revenue (`transaction_type='sales'` in `transactions` & CSV) | **$3,493.90** (`33` rows, `32,850` units) | 100% matched CSV ↔ SQLite |
| Total discounts granted (`subtotal - revenue`) | **$331.60** | Exact match to `-$331.60` asset delta |
| Post-seed supplier restocks (`stock_orders`) | **28 rows** (`31,038` units, **$3,584.80** cost) | All cash- & deadline-checked |
| Negative stock occurrences (all 46 SKUs × all dates) | **0** | Zero overselling |
| Post-seed non-`YYYY-MM-DD` transaction dates | **0** | Strict ISO date format |
| Duplicate quantity prefixes / privacy or secret leaks | **0 / 0** | Clean customer-safe output |

### Complete 20-Request Outcome Table (Execution Order)

| Request | Date | Status | Total Charged | Delivery Date | Closing Cash (`Δ`) | Closing Inventory |
|---|---|---|---:|---:|---:|---:|
| #1 | 2025-04-01 | Fulfilled | $65.00 | 2025-04-01 | $45,124.70 (+$65.00) | $4,875.30 |
| #2 | 2025-04-03 | Partially Fulfilled | $133.00 | 2025-04-15 | $45,117.70 (-$7.00) | $4,875.30 |
| #3 | 2025-04-04 | Partially Fulfilled | $450.00 | 2025-04-15 | $45,074.55 (-$43.15) | $4,868.45 |
| #4 | 2025-04-05 | Partially Fulfilled | $12.50 | 2025-04-15 | $45,074.55 (+$0.00) | $4,868.45 |
| #5 | 2025-04-05 | Fulfilled | $124.00 | 2025-04-09 | $45,158.55 (+$84.00) | $4,773.45 |
| #6 | 2025-04-06 | Fulfilled | $70.00 | 2025-04-10 | $45,158.60 (+$0.05) | $4,766.40 |
| #7 | 2025-04-07 | Partially Fulfilled | $285.00 | 2025-04-15 | $45,181.60 (+$23.00) | $4,718.40 |
| #8 | 2025-04-07 | Fulfilled | $648.00 | 2025-04-14 | $45,114.10 (-$67.50) | $4,713.90 |
| #9 | 2025-04-07 | Partially Fulfilled | $20.00 | 2025-04-10 | $45,114.10 (+$0.00) | $4,713.90 |
| #13 | 2025-04-08 | Unable to Fulfill | $0.00 | — | $45,114.10 (+$0.00) | $4,713.90 |
| #12 | 2025-04-08 | Fulfilled | $49.40 | 2025-04-15 | $45,111.50 (-$2.60) | $4,713.90 |
| #10 | 2025-04-08 | Fulfilled | $137.00 | 2025-04-15 | $45,103.50 (-$8.00) | $4,713.90 |
| #11 | 2025-04-08 | Fulfilled | $146.00 | 2025-04-15 | $45,095.50 (-$8.00) | $4,713.90 |
| #14 | 2025-04-09 | Partially Fulfilled | $71.00 | 2025-04-15 | $45,091.50 (-$4.00) | $4,713.90 |
| #15 | 2025-04-12 | Unable to Fulfill | $0.00 | — | $45,091.50 (+$0.00) | $4,713.90 |
| #16 | 2025-04-13 | Unable to Fulfill | $0.00 | — | $45,091.50 (+$0.00) | $4,713.90 |
| #17 | 2025-04-14 | Unable to Fulfill | $0.00 | — | $45,091.50 (+$0.00) | $4,713.90 |
| #18 | 2025-04-14 | Partially Fulfilled | $20.00 | 2025-04-15 | $45,105.80 (+$14.30) | $4,699.60 |
| #19 | 2025-04-15 | Partially Fulfilled | $138.00 | 2025-04-20 | $45,093.80 (-$12.00) | $4,699.60 |
| #20 | 2025-04-17 | Partially Fulfilled | $1,125.00 | 2025-04-24 | $44,968.80 (-$125.00) | $4,699.60 |

### Notable Case Studies

- **In-stock fulfillment (`#1`, `2025-04-01`):** `200 Glossy paper`, `100 Cardstock`, and `100 Colored paper` fulfilled same-day from seeded stock for `$65.00` standard pricing (no unnecessary restocks).
- **Mixed restock + non-catalog + ambiguous unit (`#2`, `#3`):** `#2` restocked and sold `500 Poster paper` and `300 Party streamers` (`$133.00`, 5% discount) while declining `200 x balloons` as not carried. `#3` restocked `9,863 A4 paper` (covering the `10,000` order minus existing stock plus the `135` safety buffer) for `$450.00` (10% discount), rejected `5000 x sheets of A3 paper`, and paused `500 x Standard copy paper` for `'reams'` unit clarification without placing an erroneous 500-sheet restock.
- **Material-substitution approval gating (`#4`, `#7`, `#16`, `#17`):** Following S08 review hardening, unsupported requirements are never silently purchased or billed. `#4` fulfilled `250 A4 paper` (`$12.50`) while holding `500 Cardstock` for recycled-spec approval; `#7` fulfilled `$285.00` of paper/cardstock while holding `300 Large poster paper (24x36 inches)` for rigid poster-board approval; `#16` and `#17` cleanly declined unapproved poster-board and biodegradable tableware substitutions with `$0.00` charged.
- **Tight deadline & supplier lead-time boundaries (`#9`, `#13`, `#15`, `#19`):** `#9` fulfilled `100 Glossy paper` by `2025-04-10` while flagging `200 A4 paper` as deadline missed and `50 Envelopes` for `'packets'` clarification. `#13` (`2025-04-08`, due `2025-04-10`) and `#15` (`2025-04-12`, due `2025-04-15` including `500 x reams of cardboard for signage`) were cleanly rejected at `$0.00`. `#19` (`2025-04-15`, due `2025-04-20`) accurately fulfilled `1,000 Cardstock` (4-day tier) while rejecting `2,000 Glossy` and `1,500 Matte` (7-day tier exceeds deadline).
- **Large-order discount loss under single-price catalog (`#20`, `2025-04-17`):** Fulfilled `5,000 Flyers` and `2,000 Poster paper` (`$1,250.00` subtotal, 10% bulk discount → `$1,125.00`, promised for `2025-04-24` well ahead of `2025-05-15`) while rejecting `10,000 x tickets`. Because both procurement cost and list price equal `unit_price`, this single order drove `-$125.00` of the `-$331.60` total asset decline.

### Strengths & Candid Limitations

- **Strengths:** Every dollar charge and sold unit reconciles identically between `test_results.csv` and `munder_difflin.db`, and every promised delivery date was checked against supplier lead times (`get_supplier_delivery_date`) and customer deadlines (the starter `transactions` schema records transaction dates rather than carrier delivery confirmations). Zero overselling occurred across all 46 SKUs; customer-safe rendering produced zero internal financial or error leaks; bulk discounts and whole-dollar rounding adjustments are itemized transparently; and non-catalog items, ambiguous units, and unapproved material substitutions are handled explicitly.
- **Limitations:**
  1. **Zero wholesale margin in starter schema:** Because `paper_supplies` has no separate procurement-cost column, granting up to 10% bulk discounts on restocked units produced a `-$331.60` total asset decline across the 20 requests (`$50,000.00 → $49,668.40`), even though 16 requests recorded sales (14 changed net `cash_balance`, while `#4` and `#9` broke even on cash after same-day restocks).
  2. **Single-process concurrency scope:** `_RESTOCK_LOCK`, `_SALES_LOCK`, and `_UNRESOLVED_SALES` protect thread safety within one Python process, but do not coordinate across multiple workers or replicas sharing the same SQLite file.
  3. **No interactive clarification turn:** In batch evaluation mode, items flagged `ambiguous_unit` (`#3`, `#9`) or `needs_approval` (`#4`, `#7`, `#16`, `#17`) must be held rather than resolved via a multi-turn customer reply.
  4. **Same-day ordering & lead-time slack:** pandas `sort_values("request_date")` used unstable ordering for `2025-04-08` (`#13, #12, #10, #11`), and the model occasionally confirmed a requested deadline later than the earliest feasible supplier arrival (still safely `>=` lead time and `<=` deadline).
  5. **Model override provenance:** Because Vocareum's proxy returned HTTP `500` during S08, `test_results.csv` was produced by `gemini-helium` rather than the default `gpt-6-luna` endpoint.

---

## 3. Suggestions for Further Improvements

1. **Separate Wholesale Cost from Retail List Price + Margin-Aware Discount Gating**
   - *Finding:* Total assets dropped by exactly `$331.60` (equal to total bulk/rounding discounts granted), led by `#20` (`-$125.00`: `$1,250.00 − $1,125.00`) and `#8` (`-$72.00`: `$720.00 − $648.00`; cash fell `$67.50` and inventory fell `$4.50`), because starter `unit_price` serves as both cost and list price.
   - *Improvement:* Add distinct `wholesale_cost` and `list_price` columns to the catalog and enforce a minimum gross-margin floor inside `calculate_itemized_quote()` and `place_restock_order()` (e.g., cap discounts on freshly restocked items so every fulfilled line remains contribution-positive).
   - *Expected impact:* Turns volume discounts into sustainable B2B revenue growth instead of guaranteed per-unit losses on restocked orders.

2. **Persistent Dated Reservation Ledger & Transactional Idempotency Keys**
   - *Finding:* In-process locks (`_SALES_LOCK`, `_RESTOCK_LOCK`, `_UNRESOLVED_SALES`) cannot prevent cross-process races, and starter `transactions` lacks both an autoincrement primary key (`id` is `NULL`) and per-order delivery-commitment dates.
   - *Improvement:* Add a `reservations` table linking each committed sale to its promised delivery date and a unique `(request_id, item_name)` idempotency key inside a single SQLite `BEGIN IMMEDIATE` transaction (or PostgreSQL in production), eliminating both `last_insert_rowid()` uncertainty and stale-receipt edge cases.
   - *Expected impact:* Full ACID safety across horizontal workers, exact earliest-date scheduling for overlapping orders, and crash-safe retries without heuristic row-count reconciliation.

3. **Interactive Clarification & Hybrid Semantic Catalog Matching**
   - *Finding:* Batch evaluation correctly halted ambiguous packaging units (`#3` reams, `#9` packets) and unsupported material specs (`#4` recycled cardstock, `#7`/`#16` rigid poster board, `#17` biodegradable tableware), leaving otherwise potentially recoverable revenue uncaptured.
   - *Improvement:* Pair the deterministic catalog guardrails with a multi-turn customer clarification workflow (asking exact pack-size conversions or explicit yes/no substitution approval, then resuming fulfillment) and optional vector/embedding retrieval over catalog descriptions to surface close alternatives with confidence scores.
   - *Expected impact:* Recovers legitimate partial/held revenue while preserving zero unauthorized substitutions and zero unit-multiplier mistakes.

4. **Stable Chronological Sorting & Earliest-Available Delivery Defaults**
   - *Finding:* `run_test_scenarios()` sorted `2025-04-08` requests in unstable order (`#13, #12, #10, #11`), and `finalize_sale_transaction` occasionally used the customer's latest deadline (e.g., `2025-04-15`) instead of the earlier feasible supplier arrival date (e.g., `2025-04-07` on `#2`).
   - *Improvement:* Use `sort_values("request_date", kind="mergesort")` for reproducible tie-breaking and default confirmed delivery dates to `earliest_fulfillment_date` unless the customer specifically requests a deferred ship date.
   - *Expected impact:* Deterministic replay order and tighter, more competitive customer delivery commitments.

---

## 4. Stand Out Extensions Implemented (S11–S13)

All three optional Stand Out extensions were implemented while preserving the **≤ 5 agents** limit for the core+advisor system and keeping `run_test_scenarios()` / `test_results.csv` reproducible:

- **S11 — Customer Negotiation Agent (`sales_team/agents/negotiation.py`, `--negotiate-demo`):** Runs a separate bounded multi-turn simulator (1–3 rounds) driven by customer persona context (`job`, `need_size`, `event`, `mood`, `max_budget`, `accepts_substitutes`). Pre-acceptance offers are strictly read-only (`build_negotiation_offer`), writing zero `stock_orders` or `sales` rows during counteroffers, walk-aways, or round exhaustion. Persona constraints (`max_budget`, `accepts_substitutes`) are enforced in code with exact integer-cent budget checks, changed lines/deadlines/substitutes on an `accept` turn are converted to counter-offers so revised prices are always presented before commitment, accepted terms are recorded before inventory, and the quoted total is checked to the cent before recording sales, and `NegotiationOutcome` reports `customer_decision` separately from verified `fulfillment_status` (setting `total_charged=None` and displaying `"charge pending verification"` when `fulfillment_status == "pending_verification"`). In the live `gemini-helium` demo on an isolated temp DB:
  1. *Exhibition business owner (`pragmatic`, `$420` budget):* Round 1 held `300 poster boards (24" x 36")` for substitution approval (`$123.00`, 5% tier). Customer countered approving `Large poster paper (24x36 inches)`. Round 2 returned `$395.00` (8% tier, under budget, delivered before April 15), and the customer accepted and finalized (`$395.00` charged).
  2. *Urgent gala event manager (`impatient`, due April 15):* Walked away in Round 1 when `1,000 A4 paper` could not arrive until April 18 and `200 balloons` were not carried (`$0.00` charged, zero DB writes).
- **S12 — Terminal Processing Animation (`sales_team/animation.py`, `--animate`):** Stdlib-only `TerminalProgressAnimator` driven by live `OrderContext.progress_callback` events (`intake → inventory → quoting → sales → complete`). Interactive TTYs render an ANSI spinner and checkmarks; non-TTY stdout degrades cleanly to plain-text status lines with zero ANSI escape sequences. All progress text passes `_is_text_customer_safe` (no cash balances, margins, PII, or tracebacks), and `--animate` suppresses internal evaluation diagnostics and starter helper `print(...)` traces by default (so neither `stdout` nor `stderr` leaks internal balances or `FUNC` traces), with an opt-in `--diagnostics-log <path>` file flag.
- **S13 — Business Advisor Agent (`sales_team/agents/advisor.py`, `--advisor` → `advisory_report.md`):** Agent **#5 of 5** — strictly read-only post-evaluation analytics wrapping `get_cash_balance`, `generate_financial_report`, `get_all_inventory`, inclusive `as_of_date`-filtered SQL over `transactions`, and `test_results.csv` unfulfilled-demand parsing grouped by `(category, item)` (including parenthesized SKU names), with output validation verifying `as_of_date` and `key_metrics` against tool snapshots using exact integer-cent float checks (normalizing JSON-stringified dicts and whole-number floats). On the S08 evaluation snapshot (`2025-04-17`), it produced 5 evidence-grounded recommendations citing the exact `-$331.60` discount-driven asset delta, 4 depleted/min-stock SKUs (`Colored paper` `0/143`, `A4 paper` `135/135`, `Cardstock` `148/148`, `Glossy paper` `147/147`), and all `27` unfulfilled lines: `16` deadline-missed lines (e.g., `Cardstock` `700` units, `Standard copy paper` `1,000` units), `5` substitution-approval holds (including `Large poster paper (24x36 inches)` `300` units and `Cardstock` `500` units), `4` non-catalog lines (`15,700` total requested units, of which `tickets` + `A3 paper` account for `15,000`), and `2` ambiguous-unit holds.

*(Note: Core review hardening also enforced allowlist-only non-catalog decline labels with `Counter`-based raw `(normalized_text, quantity)` occurrence matching (`d47439c`) to prevent PII/contact/newline echo or lost duplicate lines, and updated `extract_deadline_date()` to treat strict `"before <date>"` as `date − 1 day` while keeping `"on or before"` / `"by"` / `"due"` inclusive.)*
