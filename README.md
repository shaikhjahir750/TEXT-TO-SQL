# TEXT-TO-SQL

An agentic Text-to-SQL assistant built with **LangGraph**, **Groq + Google Gemini**, **sqlglot**, **DuckDB**, and **pandas**. It classifies user intent, links relevant Star Schema tables, generates read-only DuckDB SQL, validates the query AST before execution, self-heals on syntax or execution errors, and presents results as `pandas` tables with a natural-language summary.

## Features

- **Low-Latency LLM Orchestration:** Uses fast Groq inference (`openai/gpt-oss-20b`) as the primary model with automatic fallback to Google Gemini (`gemini-flash-lite-latest`).
- **Intent Routing (`router_node`):** Classifies prompts into `data_query`, `schema_help`, or `out_of_scope` before touching the database.
- **Fast Schema Linking (`schema_linker_node`):** Links compact Star Schemas (≤ 6 tables) deterministically with zero extra LLM latency, falling back to LLM table selection for larger schemas.
- **SQL Generation & Self-Healing (`sql_gen_node`):** Generates DuckDB `SELECT` queries and retries up to 3 times (`max_retries=3`) using validation/execution error feedback.
- **AST Security Guard (`sql_guard_node`):** Uses `sqlglot` to block multi-statement queries, non-`SELECT` statements, and mutating/file operations (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `COPY`, `Command`), while enforcing `LIMIT 100` if omitted.
- **Sliding-Window Memory + Groq Summary (`update_memory_node`):** Keeps the last 4 turns in a sliding window (`MemorySaver`) to support follow-up questions, and uses Groq (`openai/gpt-oss-20b`) to summarize important details from older evicted turns.
- **Modular Persistent DuckDB (`SqlAgent/database.py`):** Stores and queries a local `data/ecommerce.duckdb` file in read-only mode.
- **Clean Output (`pandas` + Text):** Displays SQL query results as formatted `pandas` tables and extracts clean Markdown text from LLM responses.

## Project Structure

```text
TEXT-TO-SQL/
├── SqlAgent/
│   ├── __init__.py      # Package marker
│   ├── database.py      # Star Schema catalog, DDL/seed data, and DuckDB helpers
│   └── agent.py         # LangGraph Text-to-SQL workflow and CLI runner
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
Type any question (including follow-ups like *"Now show only Electronics"*) at the `Ask a question:` prompt. Available commands: `memory` (inspect sliding window & Groq summary), `clear` / `new` (start a fresh session), and `exit` / `quit` / `q`.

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
