# Beaver's Choice (Munder Difflin) Multi-Agent Sales & Inventory System

A modular **5-agent** sales, inventory, quoting, fulfillment, and business-advisory system built with **`pydantic-ai` (`2.84.0`)** for the Udacity Agentic AI NanoDegree (Course 4 of 4: Multi-Agent Systems), plus an optional customer negotiation simulator demo and live terminal animation.

## Deliverables

| Deliverable | File | Summary |
|---|---|---|
| Workflow diagram | [`workflow_diagram.png`](workflow_diagram.png) ([`workflow_diagram.mmd`](workflow_diagram.mmd)) | Dark-/light-mode diagram showing all 5 agents, orchestrator-mediated flow, conditional restocking, tool I/O, and all 7 starter helpers |
| Implementation | [`project_starter.py`](project_starter.py) + [`sales_team/`](sales_team/) | Starter database helpers untouched in `project_starter.py`; modular agents, catalog resolver, animation, negotiation demo, advisor, and schemas in `sales_team/` |
| Evaluation output | [`test_results.csv`](test_results.csv) | Full 20-request evaluation across `quote_requests_sample.csv` (`7` Fulfilled, `9` Partially Fulfilled, `4` Unable to Fulfill; `16` with sales, `14` changing net cash) |
| Reflection report | [`reflection_report.md`](reflection_report.md) | Full self-contained architecture walkthrough, helper mappings, quantitative evaluation analysis, case studies, limitations, Stand Out extensions, and 4 concrete improvements |
| Business Advisory report | [`advisory_report.md`](advisory_report.md) | Read-only post-evaluation operational report produced by Agent #5 (`business_advisor_agent`, `--advisor`) |
| Offline test suite | [`tests/test_sales_team.py`](tests/test_sales_team.py) | 65 offline regression tests covering catalog resolution, strict `"before"` deadlines, PII scrubbing, stock/in-transit math, quoting, sales idempotency, unresolved-write recovery, substitution approval, orchestration, animation, negotiation, and advisory analytics |

---

## Architecture

The system uses **5 agents** (within the 5-agent maximum) sharing typed Pydantic contracts and injected with the starter database helpers through `PaperCompanyBackend`:

1. **`orchestrator_agent`** (`sales_team/agents/orchestrator.py`) — parses requested line items and `YYYY-MM-DD` dates/deadlines (strict `"before <date>"` normalized to `date − 1 day`), separates unambiguous catalog items, ambiguous packaging units (`reams`, `packets`, `box`/`boxes`), unsupported material substitutions (`needs_approval`), and non-catalog items; delegates sequentially (`Inventory → Quoting → Sales`); skips quoting/sales when nothing is fulfillable; scrubs PII/contact details; and synthesizes deterministic, customer-safe responses.
2. **`inventory_agent`** (`sales_team/agents/inventory.py`) — resolves items against `paper_supplies`, checks cumulative dated stock (including in-transit `stock_orders`), estimates shortfall-first supplier lead times, and places serialized cash-/deadline-checked restock orders (blocking unapproved substitutes and ambiguous units).
3. **`quoting_agent`** (`sales_team/agents/quoting.py`) — consults filtered historical quotes (`search_quote_history`, dropping `-1`/error rows and flagging 100x scaling outliers) and computes deterministic catalog-grounded quotes with tiered bulk discounts (`0% / 5% / 8% / 10%`) and whole-dollar rounding down when a positive discount applies and the post-tier total is `>= $50`.
4. **`sales_fulfillment_agent`** (`sales_team/agents/sales.py`) — runs internal cash and full 46-SKU inventory health checks before customer sales, re-verifies approved quote lines and dated post-restock availability (accounting for intervening sales), and commits idempotent `sales` rows serialized across unresolved writes.
5. **`business_advisor_agent`** (`sales_team/agents/advisor.py`) — read-only post-evaluation analytics agent (`--advisor`) analyzing cash, 46-SKU stock, SKU margins/discounts, and unfulfilled demand in `test_results.csv` to generate [`advisory_report.md`](advisory_report.md).

Optional standalone demo mode (separate from the 5-agent evaluation workflow): `customer_negotiation_agent` (`sales_team/agents/negotiation.py`, `--negotiate-demo`) simulates a bounded 1–3 turn customer negotiation on an isolated temporary SQLite database, committing orders only after explicit customer acceptance.

![Multi-Agent Workflow Diagram](workflow_diagram.png)

All **7 required starter helper functions** are actively used in tool definitions: `create_transaction`, `get_all_inventory`, `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance`, `generate_financial_report`, and `search_quote_history`.

---

## Project Layout

- `project_starter.py` — Original starter helpers untouched, plus thin `PaperCompanyBackend` wiring, lazy agent getters, `call_multi_agent_system()`, and `run_test_scenarios()` (fixed `init_database(db_engine)`, full 46-SKU inventory valuation, and cent-rounded CSV reporting).
- `sales_team/` — Modular package:
  - `config.py` — Environment loading and `build_model()` factory (defaults to Vocareum `gpt-6-luna`; optional `LLM_PROVIDER=gemini` override).
  - `schemas.py` — `PaperCompanyBackend`, `OrderContext`, and strict Pydantic contracts (`allow_inf_nan=False`, `Field(gt=0)`).
  - `catalog.py` — `YYYY-MM-DD` date normalization/extraction, deterministic alias resolver, packaging-unit detection, and material-substitution flagging.
  - `agents/inventory.py`, `agents/quoting.py`, `agents/sales.py`, `agents/orchestrator.py` — All 4 agents, tools, and output validators.
- `tests/test_sales_team.py` — 59 offline regression tests using isolated temp SQLite DBs and `FunctionModel`.
- `quotes.csv`, `quote_requests.csv`, `quote_requests_sample.csv` — Starter datasets.

---

## Local Setup

1. Create a Python 3.11+ environment (tested on **Python 3.12**) and install dependencies:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

Or with standard `pip`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Create a `.env` file (or copy [`.env.example`](.env.example)):

```bash
# Default (Udacity / Vocareum OpenAI-compatible endpoint)
UDACITY_OPENAI_API_KEY=your_vocareum_key_here
OPENAI_BASE_URL=https://openai.vocareum.com/v1
```

By default, `build_model()` targets **`gpt-6-luna`** via `https://openai.vocareum.com/v1` with `thinking=False` and `extra_body={"reasoning_effort": "none"}` (required for tool calls over Chat Completions in `pydantic-ai` 2.x).

### Optional Gemini Helium Override & Evaluation Provenance

`sales_team/config.py` also supports an opt-in Gemini OpenAI-compatible override when Vocareum is unavailable:

```bash
LLM_PROVIDER=gemini
LLM_MODEL=gemini-helium
GEMINI_API_KEY=your_gemini_api_key_here
```

During S08 evaluation (2026-12-27), `https://openai.vocareum.com/v1/chat/completions` returned empty-body HTTP `500` errors across all models. With explicit user approval, the committed [`test_results.csv`](test_results.csv) (commit `ba0510b`) was generated live end-to-end using `LLM_PROVIDER=gemini LLM_MODEL=gemini-helium` from a fresh `seed=137` SQLite database. See [`reflection_report.md`](reflection_report.md) for full provenance and limitations.

---

## How to Run

Run the offline regression suite (no API key required):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Run the full 20-request evaluation to regenerate `test_results.csv` (optionally add `--animate` for live progress):

```bash
.venv/bin/python project_starter.py
.venv/bin/python project_starter.py --animate
```

Run the optional Stand Out demos (neither modifies `test_results.csv` or `munder_difflin.db`):

```bash
# S11: Multi-turn customer negotiation demo on an isolated temp DB (S12 animation supported)
.venv/bin/python project_starter.py --negotiate-demo --animate

# S13: Read-only Business Advisor Agent analyzing munder_difflin.db + test_results.csv
.venv/bin/python project_starter.py --advisor --advisor-date 2025-04-17 --advisor-output advisory_report.md
```

> **Note:** Default `run_test_scenarios()` calls `init_database(db_engine)`, which resets the database tables in `munder_difflin.db` to the initial `seed=137` snapshot and overwrites `test_results.csv`. (Prefix `LLM_PROVIDER=gemini LLM_MODEL=gemini-helium` when using the optional Gemini override.)

---

## Submission Summary

- **Rubric compliance:** 5 agents (≤ 5 max), all 7 starter helpers wrapped in active tools, modular well-documented architecture, `test_results.csv` with all 20 requests (`16` with sales, `14` changing net cash, `7` Fulfilled, `9` Partially Fulfilled, `4` Unable to Fulfill), zero overselling, zero privacy/secret leaks, self-contained [`reflection_report.md`](reflection_report.md), plus all 3 optional Stand Out extensions (S11 negotiation demo, S12 terminal animation, S13 Business Advisor [`advisory_report.md`](advisory_report.md)).
- **Latest evaluation metrics:** cash `$45,059.70 → $44,968.80` (`-$90.90`), full 46-SKU inventory `$4,940.30 → $4,699.60` (`-$240.70`), total assets `$50,000.00 → $49,668.40` (`-$331.60`, matching total bulk/rounding discounts under the starter single-price-column model).
- **Architecture decision:** Keeps original starter helpers untouched in `project_starter.py` while organizing new agent/tool logic cleanly in the modular `sales_team/` package.
- **Secrets hygiene:** `.env` and `munder_difflin.db*` are git-ignored; zero API keys appear in tracked files or git history.
