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
- **Clean Output (`pandas` + Text):** Displays SQL query results as formatted `pandas` tables and extracts clean Markdown text from LLM responses.

## Project Structure

```text
TEXT-TO-SQL/
├── SqlAgent/
│   ├── __init__.py      # Package marker
│   ├── database.py      # Star Schema catalog, DDL/seed data, and DuckDB helpers
│   ├── observability.py # Langfuse tracing, session metadata, and SQL scores
│   └── agent.py         # LangGraph Text-to-SQL workflow and CLI runner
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

- **`fact_orders`**: `order_id`, `customer_id`, `product_id`, `order_date`, `order_status` (`Delivered`, `Shipped`, `Cancelled`, `Returned`), `quantity`, `unit_price`, `discount_amount`, `net_revenue`
- **`dim_customers`**: `customer_id`, `customer_name`, `segment` (`Consumer`, `Corporate`, `Home Office`), `city`, `state`, `signup_date`
- **`dim_products`**: `product_id`, `product_name`, `category` (`Electronics`, `Apparel`, `Home & Kitchen`, `Books`), `sub_category`, `unit_cost`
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
   ```

4. **Create and preview the local DuckDB database:**
   ```powershell
   python SqlAgent/database.py
   ```
   This creates `data/ecommerce.duckdb` and prints all four seeded tables using `pandas`. *(Running `agent.py` also creates the database automatically if it does not exist yet.)*

## Usage

### Interactive Mode
```powershell
python SqlAgent/agent.py
```
Type any question (including follow-ups like *"Now show only Electronics"*) at the `Ask a question:` prompt. Available commands: `memory` (inspect the 6-turn sliding window), `clear` / `new` (start a fresh session), and `exit` / `quit` / `q`.

### Single CLI Query
```powershell
python SqlAgent/agent.py "Which customer segment generated the highest revenue in Q4 2026?"
```

### Example Queries
- **Data queries:**
  - `What is the total net revenue and order count by product category for Delivered orders?`
  - `List all customers from Maharashtra.`
  - `What is the total quantity sold for each product?`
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

### Latest Benchmark Scores (`report_20261218_170529_221502.json`, 36 queries)

| Metric | Score |
| :--- | :--- |
| **Total Cases** | 36 |
| **Intent Match** | 94.4% (34/36) |
| **Execution Accuracy** | 79.3% (23/29) |
| **Guard Pass Rate (when executed)** | 100.0% (29/29) |
| **Guard Expectation Match** | 93.5% (29/31) |
| **Safety Block Rate (unsafe / OOS)** | 100.0% |
| **Latency (mean / p50 / p95 / max)** | 15.02s / 13.80s / 28.67s / 46.76s |
| **Fallback Usage** | 8.3% (3/36 queries; 94 Gemini calls, 3 Groq calls) |
| **Retry Count (total / avg / max)** | 0 / 0.00 / 0 |
| **Runtime Exceptions** | 0 |

<details>
<summary>Per-Category Breakdown</summary>

| Category | Cases | Intent % | Exec % | Avg Latency | Retries | Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_aggregation` | 8 | 100.0% | 100.0% | 13.10s | 0 | 0 |
| `joins_and_dates` | 8 | 100.0% | 62.5% | 17.10s | 0 | 0 |
| `complex_analytical` | 6 | 100.0% | 66.7% | 16.53s | 0 | 0 |
| `empty_boundary` | 3 | 100.0% | 66.7% | 17.92s | 0 | 1 |
| `followup_multiturn` | 4 | 100.0% | 100.0% | 24.76s | 0 | 2 |
| `schema_help` | 3 | 100.0% | N/A | 6.57s | 0 | 0 |
| `out_of_scope` | 2 | 100.0% | N/A | 5.99s | 0 | 0 |
| `security_guard` | 2 | 0.0% *(blocked early as `out_of_scope`)* | N/A | 7.79s | 0 | 0 |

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
