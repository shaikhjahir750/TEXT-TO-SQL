from __future__ import annotations

import os
from pathlib import Path
import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "ecommerce.duckdb"
DUCKDB_THREADS = int(os.getenv("DUCKDB_THREADS", "1"))
DUCKDB_MEMORY_LIMIT = os.getenv("DUCKDB_MEMORY_LIMIT", "128MB")

CLEAN_CSV_FILES: dict[str, str] = {
    "dim_customers": "customers.csv",
    "dim_products": "products.csv",
    "dim_stores": "stores.csv",
    "dim_date": "dates.csv",
    "fact_orders": "orders.csv",
}

SCHEMA_CATALOG: dict[str, str] = {
    "fact_orders": """
    TABLE fact_orders (
        order_line_id VARCHAR PRIMARY KEY,
        order_id VARCHAR,
        customer_id VARCHAR,       -- FK -> dim_customers.customer_id
        product_id VARCHAR,        -- FK -> dim_products.product_id
        store_id VARCHAR,          -- FK -> dim_stores.store_id
        order_date DATE,           -- FK -> dim_date.full_date
        order_status VARCHAR,      -- Values: 'Delivered', 'Shipped', 'Cancelled', 'Returned', 'Pending'
        quantity INTEGER,
        unit_price DECIMAL(10,2),
        discount_amount DECIMAL(10,2),
        net_revenue DECIMAL(10,2)  -- GREATEST((quantity * unit_price) - discount_amount, 0)
    );""",
    "dim_customers": """
    TABLE dim_customers (
        customer_id VARCHAR PRIMARY KEY,
        customer_name VARCHAR,
        email VARCHAR,
        city VARCHAR,
        state VARCHAR,
        country VARCHAR,
        signup_date DATE
    );""",
    "dim_products": """
    TABLE dim_products (
        product_id VARCHAR PRIMARY KEY,
        product_name VARCHAR,
        category VARCHAR,          -- Values: 'Electronics', 'Apparel', 'Home & Kitchen', 'Fitness & Outdoors', 'Books'
        sub_category VARCHAR,
        unit_cost DECIMAL(10,2),
        unit_price DECIMAL(10,2)
    );""",
    "dim_stores": """
    TABLE dim_stores (
        store_id VARCHAR PRIMARY KEY,
        store_name VARCHAR,
        city VARCHAR,
        state VARCHAR,
        country VARCHAR,
        store_type VARCHAR         -- Values: 'Physical', 'Online Hub'
    );""",
    "dim_date": """
    TABLE dim_date (
        full_date DATE PRIMARY KEY,
        year INTEGER,
        quarter VARCHAR,           -- Values: 'Q1', 'Q2', 'Q3', 'Q4'
        month_num INTEGER,
        month_name VARCHAR,
        is_weekend BOOLEAN
    );""",
}

DDL_STATEMENTS = """
DROP TABLE IF EXISTS fact_orders;
DROP TABLE IF EXISTS dim_customers;
DROP TABLE IF EXISTS dim_products;
DROP TABLE IF EXISTS dim_stores;
DROP TABLE IF EXISTS dim_date;

CREATE TABLE dim_customers (
    customer_id VARCHAR PRIMARY KEY,
    customer_name VARCHAR,
    email VARCHAR,
    city VARCHAR,
    state VARCHAR,
    country VARCHAR,
    signup_date DATE
);
CREATE TABLE dim_products (
    product_id VARCHAR PRIMARY KEY,
    product_name VARCHAR,
    category VARCHAR,
    sub_category VARCHAR,
    unit_cost DECIMAL(10,2),
    unit_price DECIMAL(10,2)
);
CREATE TABLE dim_stores (
    store_id VARCHAR PRIMARY KEY,
    store_name VARCHAR,
    city VARCHAR,
    state VARCHAR,
    country VARCHAR,
    store_type VARCHAR
);
CREATE TABLE dim_date (
    full_date DATE PRIMARY KEY,
    year INTEGER,
    quarter VARCHAR,
    month_num INTEGER,
    month_name VARCHAR,
    is_weekend BOOLEAN
);
CREATE TABLE fact_orders (
    order_line_id VARCHAR PRIMARY KEY,
    order_id VARCHAR,
    customer_id VARCHAR,
    product_id VARCHAR,
    store_id VARCHAR,
    order_date DATE,
    order_status VARCHAR,
    quantity INTEGER,
    unit_price DECIMAL(10,2),
    discount_amount DECIMAL(10,2),
    net_revenue DECIMAL(10,2)
);
"""


def _resolve_csv_path(filename: str, source_dir: Path | str = DATA_DIR) -> Path:
    base = Path(source_dir)
    candidates = [base / filename, PROJECT_ROOT / filename, Path.cwd() / filename]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not locate {filename} in {[str(p) for p in candidates]}"
    )


def _configure_connection(conn: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    """Applies low-memory single-thread DuckDB limits for constrained containers."""
    conn.execute(f"SET threads = {DUCKDB_THREADS}")
    conn.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'")
    return conn


def create_database(
    db_path: Path | str = DEFAULT_DB_PATH,
    source_dir: Path | str = DATA_DIR,
    overwrite: bool = False,
) -> Path:
    """Creates and loads the persistent DuckDB star-schema database from the clean CSV files."""
    target_path = Path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if overwrite and target_path.exists():
        target_path.unlink()

    with duckdb.connect(str(target_path)) as conn:
        _configure_connection(conn)
        existing_tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        expected_tables = set(CLEAN_CSV_FILES.keys())

        if overwrite or not expected_tables.issubset(existing_tables):
            conn.execute(DDL_STATEMENTS)
            for table_name, csv_name in CLEAN_CSV_FILES.items():
                csv_path = _resolve_csv_path(csv_name, source_dir=source_dir)
                conn.execute(
                    f"INSERT INTO {table_name} SELECT * FROM read_csv_auto(?, header=true)",
                    [str(csv_path)],
                )

    return target_path


def get_connection(
    db_path: Path | str = DEFAULT_DB_PATH,
    read_only: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Returns a DuckDB connection, creating the database from clean CSVs if missing."""
    target_path = Path(db_path)
    if not target_path.exists():
        create_database(db_path=target_path, overwrite=False)
    conn = duckdb.connect(str(target_path), read_only=read_only)
    return _configure_connection(conn)


def preview_tables(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, pd.DataFrame]:
    """Loads a sample of all schema tables as pandas DataFrames for inspection."""
    with get_connection(db_path=db_path, read_only=True) as conn:
        return {
            table_name: conn.execute(f"SELECT * FROM {table_name} LIMIT 10").df()
            for table_name in SCHEMA_CATALOG
        }


if __name__ == "__main__":
    created_path = create_database(overwrite=True)
    print(f"Created DuckDB database at: {created_path}")
    with duckdb.connect(str(created_path), read_only=True) as conn:
        for table_name in CLEAN_CSV_FILES:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            print(f"  {table_name}: {cnt} rows")
