# Beaver's Choice (Munder Difflin) Multi-Agent Sales & Inventory System

A modular **4-agent** sales, inventory, quoting, and order-fulfillment system built with **`pydantic-ai` (`2.84.0`)** for the Udacity Agentic AI NanoDegree (Course 4 of 4: Multi-Agent Systems).

## Deliverables

| Deliverable | File | Summary |
|---|---|---|
| Workflow diagram | [`workflow_diagram.png`](workflow_diagram.png) ([`workflow_diagram.mmd`](workflow_diagram.mmd)) | Dark-/light-mode diagram showing all 4 agents, orchestration flow, tools, and all 7 starter helpers |
| Implementation | [`project_starter.py`](project_starter.py) + [`sales_team/`](sales_team/) | Starter database helpers untouched in `project_starter.py`; modular agents, catalog resolver, and schemas in `sales_team/` |
| Evaluation output | [`test_results.csv`](test_results.csv) | Full 20-request evaluation across `quote_requests_sample.csv` (`7` Fulfilled, `9` Partially Fulfilled, `4` Unable to Fulfill; `16` with sales, `14` changing net cash) |
| Reflection report | [`reflection_report.md`](reflection_report.md) | Full self-contained architecture walkthrough, helper mappings, quantitative evaluation analysis, case studies, limitations, and 4 concrete improvements |
| Offline test suite | [`tests/test_sales_team.py`](tests/test_sales_team.py) | 59 offline regression tests covering catalog resolution, stock/in-transit math, quoting, sales idempotency, unresolved-write recovery, substitution approval, and orchestration |

---

## Architecture

The system uses **4 agents** (within the 5-agent maximum) sharing a typed `OrderContext` via `RunContext` and injected with the starter database helpers through `PaperCompanyBackend`:

1. **`orchestrator_agent`** (`sales_team/agents/orchestrator.py`) — parses requested line items and `YYYY-MM-DD` dates/deadlines, separates unambiguous catalog items, ambiguous packaging units (`reams`, `packets`, `box`/`boxes`), unsupported material substitutions (`needs_approval`), and non-catalog items; delegates sequentially (`Inventory → Quoting → Sales`); skips quoting/sales when nothing is fulfillable; and synthesizes deterministic, customer-safe responses from validated state.
2. **`inventory_agent`** (`sales_team/agents/inventory.py`) — resolves items against `paper_supplies`, checks cumulative dated stock (including in-transit `stock_orders`), estimates shortfall-first supplier lead times, and places serialized cash-/deadline-checked restock orders (blocking unapproved substitutes and ambiguous units).
3. **`quoting_agent`** (`sales_team/agents/quoting.py`) — consults filtered historical quotes (`search_quote_history`, dropping `-1`/error rows and flagging 100x scaling outliers) and computes deterministic catalog-grounded quotes with tiered bulk discounts (`0% / 5% / 8% / 10%`) and whole-dollar rounding down when a positive discount applies and the post-tier total is `>= $50`.
4. **`sales_fulfillment_agent`** (`sales_team/agents/sales.py`) — runs internal cash and full 46-SKU inventory health checks before customer sales, re-verifies approved quote lines and dated post-restock availability (accounting for intervening sales), and commits idempotent `sales` rows serialized across unresolved writes.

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

Run the full 20-request evaluation to regenerate `test_results.csv`:

```bash
.venv/bin/python project_starter.py
```

> **Note:** `run_test_scenarios()` calls `init_database(db_engine)`, which resets the database tables in `munder_difflin.db` to the initial `seed=137` snapshot and overwrites `test_results.csv`. (Or prefix `LLM_PROVIDER=gemini LLM_MODEL=gemini-helium` when using the optional Gemini override.)

---

## Submission Summary

- **Rubric compliance:** 4 agents (≤ 5 max), all 7 starter helpers wrapped in active tools, modular well-documented architecture, `test_results.csv` with all 20 requests (`16` with sales, `14` changing net cash, `7` Fulfilled, `9` Partially Fulfilled, `4` Unable to Fulfill), zero overselling, zero privacy/secret leaks, and self-contained [`reflection_report.md`](reflection_report.md).
- **Latest evaluation metrics:** cash `$45,059.70 → $44,968.80` (`-$90.90`), full 46-SKU inventory `$4,940.30 → $4,699.60` (`-$240.70`), total assets `$50,000.00 → $49,668.40` (`-$331.60`, matching total bulk/rounding discounts under the starter single-price-column model).
- **Architecture decision:** Keeps original starter helpers untouched in `project_starter.py` while organizing new agent/tool logic in `sales_team/` (following the rubric's modularity guidance). Note that this intentionally deviates from the *Project Overview* (p. 2) wording requesting a single Python file; verify the submission portal accepts the `sales_team/` package alongside `project_starter.py`.
- **Secrets hygiene:** `.env` and `munder_difflin.db*` are git-ignored; zero API keys appear in tracked files or git history.
