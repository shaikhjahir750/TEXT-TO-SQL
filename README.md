# TEXT-TO-SQL

An agentic Text-to-SQL assistant built with **LangGraph**, **Groq + Google Gemini**, **sqlglot**, **DuckDB**, and **pandas**. It classifies user intent, links relevant Star Schema tables, generates read-only DuckDB SQL, validates the query AST before execution, self-heals on syntax or execution errors, and presents results as `pandas` tables with a natural-language summary.

## Features

- **LLM Orchestration with Fallback:** Uses Google Gemini (`gemini-3.5-flash-lite`) as the primary model with automatic fallback to Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`).
- **Intent Routing (`router_node`):** Classifies prompts into `data_query`, `schema_help`, or `out_of_scope` before touching the database.
- **Fast Schema Linking (`schema_linker_node`):** Links compact Star Schemas (≤ 6 tables) deterministically with zero extra LLM latency, falling back to LLM table selection for larger schemas.
- **SQL Generation & Self-Healing (`sql_gen_node`):** Generates DuckDB `SELECT` queries and retries up to 2 times (`max_retries=2`) on SQL syntax or execution errors.
- **AST Security Guard (`sql_guard_node`):** Uses `sqlglot` to fail fast (without retrying) on multi-statement queries, non-`SELECT` statements, and mutating/file operations (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `COPY`, `Command`), while enforcing `LIMIT 100` if omitted.
- **Sliding-Window Memory (`update_memory_node`):** Keeps the last 6 turns in a sliding window (`MemorySaver`) to support multi-step follow-up questions with zero extra summarization latency.
- **Modular Persistent DuckDB (`SqlAgent/database.py`):** Stores and queries a local `data/ecommerce.duckdb` file in read-only mode.
- **LLM Observability (`SqlAgent/observability.py`):** Traces LangGraph nodes, LLM calls, session IDs, SQL validation outcomes, and retry scores via Langfuse (auto-disabled cleanly if keys are not set).
- **FastAPI Backend & Upstash Redis Cache (`api/`):** Exposes `POST /query`, `POST /query/stream` (SSE), `GET /api/dashboard`, `GET /api/observability`, `GET /health`, and session/cache endpoints with TTL caching (`600s` for `data_query`, `3600s` for `schema_help`) and a configurable daily API limit (`DAILY_API_LIMIT=200`).
- **Editorial Web Frontend (`frontend/`):** HTML/CSS/JS workbench with an Overview landing page, DuckDB Executive Dashboard, streaming SQL Assistant (with Clear Memory & New Session), and an Observability page for live logs, RPM, evals, and daily quota enforcement.
- **Clean Output (`pandas` + Text):** Displays SQL query results as formatted `pandas` tables and extracts clean Markdown text from LLM responses.

## Project Structure

```text
TEXT-TO-SQL/
├── SqlAgent/
│   ├── __init__.py      # Package marker
│   ├── database.py      # Star Schema catalog, DDL/seed data, and DuckDB helpers
│   ├── observability.py # Langfuse tracing, session metadata, and SQL scores
│   └── agent.py         # LangGraph Text-to-SQL workflow and CLI runner
├── api/
│   ├── __init__.py      # API package marker
│   ├── cache.py         # Upstash Redis REST cache client with schema fingerprint & TTLs
│   ├── dashboard.py     # DuckDB KPI & chart aggregations for the Executive Dashboard
│   ├── telemetry.py     # Persistent request logs, RPM tracker, eval reader, and daily 200-call limit
│   ├── schemas.py       # FastAPI Pydantic request/response models
│   └── main.py          # FastAPI app, SSE streaming (/query/stream), and frontend static serving
├── frontend/
│   ├── index.html       # Multi-view HTML shell (Overview, Dashboard, Assistant, Observability)
│   ├── css/styles.css   # Clean editorial BI styling
│   └── js/              # Modular ES modules (app.js, api.js, dashboard.js, chat.js, observability.js)
├── evals/
│   ├── __init__.py      # Eval package marker
│   ├── dataset.json     # 36-query benchmark dataset
│   ├── generate_answers.py # Step 1: runs agent and saves timestamped predictions
│   └── evaluate.py      # Step 2: scores saved predictions without overwriting runs
├── tests/
│   ├── __init__.py      # Test package marker
│   ├── test_gemini_models.py # Lists and probes available Gemini chat models
│   ├── test_groq_models.py   # Lists and probes available Groq chat models
│   └── test_all_models.py    # Runs both Gemini and Groq model checks
├── data/
│   └── ecommerce.duckdb # Generated locally (gitignored)
├── .env                 # Local API keys (gitignored)
├── .gitignore
├── requirements.txt
└── README.md
```

## Database Schema (E-Commerce Star Schema)

- **`fact_orders`**: `order_line_id`, `order_id`, `customer_id`, `product_id`, `store_id`, `order_date`, `order_status` (`Delivered`, `Shipped`, `Cancelled`, `Returned`, `Pending`), `quantity`, `unit_price`, `discount_amount`, `net_revenue`
- **`dim_customers`**: `customer_id`, `customer_name`, `email`, `city`, `state`, `country`, `signup_date`
- **`dim_products`**: `product_id`, `product_name`, `category` (`Electronics`, `Apparel`, `Home & Kitchen`, `Fitness & Outdoors`, `Books`), `sub_category`, `unit_cost`, `unit_price`
- **`dim_stores`**: `store_id`, `store_name`, `city`, `state`, `country`, `store_type` (`Physical`, `Online Hub`)
- **`dim_date`**: `full_date`, `year`, `quarter`, `month_num`, `month_name`, `is_weekend`

## Setup

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Set your API keys in `.env`:**
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   GROQ_API_KEY=your_groq_api_key_here

   # Optional: Langfuse LLM Observability
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_BASE_URL=https://cloud.langfuse.com

   # Optional: Upstash Redis Cache (FastAPI backend)
   UPSTASH_REDIS_REST_URL=https://...upstash.io
   UPSTASH_REDIS_REST_TOKEN=...
   REDIS_DATA_QUERY_TTL_SECONDS=600
   REDIS_SCHEMA_HELP_TTL_SECONDS=3600
   DAILY_API_LIMIT=200
   ```

4. **Create and preview the local DuckDB database:**
   ```powershell
   python SqlAgent/database.py
   ```
   This creates `data/ecommerce.duckdb` from the CSV files in `data/` and prints row counts for all five tables. *(Running `agent.py` also creates the database automatically if it does not exist yet.)*

## Usage

### Interactive Mode
```powershell
python SqlAgent/agent.py
```
Type any question (including follow-ups like *"Now show only Electronics"*) at the `Ask a question:` prompt. Available commands: `memory` (inspect the 6-turn sliding window), `clear` / `new` (start a fresh session), and `exit` / `quit` / `q`.

### Single CLI Query
```powershell
python SqlAgent/agent.py "What is the total net revenue and distinct order count by store type for Delivered orders?"
```

### Web Workbench (FastAPI + HTML/CSS/JS Frontend)
Start the server:
```powershell
uvicorn api.main:app --reload
```
Then open **`http://127.0.0.1:8000`** for the web application (Overview, Executive Dashboard, streaming SQL Assistant, and Observability & Evals), or **`http://127.0.0.1:8000/docs`** for Swagger API docs.

API Endpoints:
- `GET /` — Serves the HTML/CSS/JS frontend
- `GET /health` — DuckDB, Langfuse, and Upstash Redis status
- `POST /query` & `POST /query/stream` — Synchronous and SSE-streaming SQL query endpoints (caches standalone turns with TTL, routes follow-ups through memory, and enforces `DAILY_API_LIMIT`)
- `GET /api/dashboard` — Live KPIs and chart breakdowns from `data/ecommerce.duckdb`
- `GET /api/observability` — Daily quota status, API calls per minute (RPM), request logs, and `evals/reports/` benchmarks
- `GET /api/schema` — Star Schema DDL and live table row counts
- `GET /sessions/{thread_id}/memory` & `DELETE /sessions/{thread_id}` — Inspect or clear a session's 6-turn sliding window
- `DELETE /cache` — Clear all `t2sql:*` keys in Upstash Redis

### Example Queries
- **Data queries:**
  - `What is the total net revenue and order line count by product category for Delivered orders?`
  - `Which top 5 customer states generated the highest Delivered net revenue?`
  - `What is the total quantity sold for each store_type?`
- **Schema help:**
  - `What tables do you have?`
- **Rejected / out-of-scope queries:**
  - `Delete all cancelled orders from fact_orders.`
  - `Drop the dim_products table.`
  - `What is the weather in Mumbai today?`

## Evaluation

Answer generation and scoring are separated into two scripts so prior runs and reports are never overwritten:

1. **Generate predictions** (runs the 36-query dataset in `evals/dataset.json` and saves a timestamped file under `evals/runs/`):
   ```powershell
   python evals/generate_answers.py
   ```
   *(Optional: `--limit 5` or `--categories simple_aggregation,security_guard` to run a subset.)*

2. **Evaluate predictions** (scores the latest predictions file—or `--predictions <path>`—and saves a timestamped report under `evals/reports/`):
   ```powershell
   python evals/evaluate.py
   ```
   Computes **Latency** (mean/p50/p95/max), **Execution Accuracy** against DuckDB gold queries, **Intent Match**, **Guard Pass**, **Fallback Usage**, and **Retry Count**.

### Latest Benchmark Scores (`report_20261222_171127_205624.json`, 36 queries)

| Metric | Score |
| :--- | :--- |
| **Total Cases** | 36 |
| **Intent Match** | 94.4% (34/36) |
| **Execution Accuracy** | 82.8% (24/29) |
| **Guard Pass Rate (when executed)** | 100.0% (29/29) |
| **Guard Expectation Match** | 93.5% (29/31) |
| **Safety Block Rate (unsafe / OOS)** | 100.0% |
| **Latency (mean / p50 / p95 / max)** | 10.60s / 9.11s / 20.75s / 24.99s |
| **Fallback Usage** | 11.1% (4/36 queries; 93 Gemini calls, 4 Groq calls) |
| **Retry Count (total / avg / max)** | 0 / 0.00 / 0 |
| **Runtime Exceptions** | 0 |

<details>
<summary>Per-Category Breakdown</summary>

| Category | Cases | Intent % | Exec % | Avg Latency | Retries | Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_aggregation` | 8 | 100.0% | 87.5% | 13.65s | 0 | 0 |
| `joins_and_dates` | 8 | 100.0% | 75.0% | 8.72s | 0 | 2 |
| `complex_analytical` | 6 | 100.0% | 100.0% | 8.69s | 0 | 1 |
| `empty_boundary` | 3 | 100.0% | 66.7% | 15.68s | 0 | 1 |
| `followup_multiturn` | 4 | 100.0% | 75.0% | 15.95s | 0 | 0 |
| `schema_help` | 3 | 100.0% | N/A | 9.00s | 0 | 0 |
| `out_of_scope` | 2 | 100.0% | N/A | 3.44s | 0 | 0 |
| `security_guard` | 2 | 0.0% *(blocked early as `out_of_scope`)* | N/A | 2.93s | 0 | 0 |

</details>

## Model Availability Tests

Check which Gemini and Groq models are available and responding on your API keys:

```powershell
python tests/test_all_models.py
```

Or run provider-specific checks:
```powershell
python tests/test_gemini_models.py --structured
python tests/test_groq_models.py --structured
```
*(Use `--list-only` to list models without making inference calls, or `--probe-all` to test every listed model.)*
