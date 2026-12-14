from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "ecommerce.duckdb"

SCHEMA_CATALOG: dict[str, str] = {
    "fact_orders": """
    TABLE fact_orders (
        order_id VARCHAR PRIMARY KEY,
        customer_id VARCHAR,       -- FK -> dim_customers.customer_id
        product_id VARCHAR,        -- FK -> dim_products.product_id
        order_date DATE,           -- FK -> dim_date.full_date
        order_status VARCHAR,      -- Values: 'Delivered', 'Shipped', 'Cancelled', 'Returned'
        quantity INTEGER,
        unit_price DECIMAL(10,2),
        discount_amount DECIMAL(10,2),
        net_revenue DECIMAL(10,2)  -- (quantity * unit_price) - discount_amount
    );""",
    "dim_customers": """
    TABLE dim_customers (
        customer_id VARCHAR PRIMARY KEY,
        customer_name VARCHAR,
        segment VARCHAR,           -- Values: 'Consumer', 'Corporate', 'Home Office'
        city VARCHAR,
        state VARCHAR,
        signup_date DATE
    );""",
    "dim_products": """
    TABLE dim_products (
        product_id VARCHAR PRIMARY KEY,
        product_name VARCHAR,
        category VARCHAR,          -- Values: 'Electronics', 'Apparel', 'Home & Kitchen', 'Books'
        sub_category VARCHAR,
        unit_cost DECIMAL(10,2)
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
CREATE TABLE dim_customers (
    customer_id VARCHAR PRIMARY KEY,
    customer_name VARCHAR,
    segment VARCHAR,
    city VARCHAR,
    state VARCHAR,
    signup_date DATE
);
CREATE TABLE dim_products (
    product_id VARCHAR PRIMARY KEY,
    product_name VARCHAR,
    category VARCHAR,
    sub_category VARCHAR,
    unit_cost DECIMAL(10,2)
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
    order_id VARCHAR PRIMARY KEY,
    customer_id VARCHAR,
    product_id VARCHAR,
    order_date DATE,
    order_status VARCHAR,
    quantity INTEGER,
    unit_price DECIMAL(10,2),
    discount_amount DECIMAL(10,2),
    net_revenue DECIMAL(10,2)
);
"""

SEED_STATEMENTS = """
INSERT INTO dim_customers VALUES
    ('C001', 'Aarav Kulkarni', 'Corporate', 'Pune', 'Maharashtra', '2025-02-10'),
    ('C002', 'Sneha Deshmukh', 'Consumer', 'Mumbai', 'Maharashtra', '2025-04-15'),
    ('C003', 'Rohan Verma', 'Home Office', 'Bengaluru', 'Karnataka', '2025-06-01'),
    ('C004', 'Priya Nair', 'Consumer', 'Hyderabad', 'Telangana', '2025-08-20');

INSERT INTO dim_products VALUES
    ('P001', 'Noise-Cancelling Headphones', 'Electronics', 'Audio', 4500.00),
    ('P002', 'Mechanical Keyboard', 'Electronics', 'Peripherals', 3200.00),
    ('P003', 'Ergonomic Desk Lamp', 'Home & Kitchen', 'Lighting', 1100.00),
    ('P004', 'System Design Handbook', 'Books', 'Tech', 650.00);

INSERT INTO dim_date VALUES
    ('2026-10-05', 2026, 'Q4', 10, 'October', FALSE),
    ('2026-10-18', 2026, 'Q4', 10, 'October', TRUE),
    ('2026-11-02', 2026, 'Q4', 11, 'November', FALSE),
    ('2026-11-21', 2026, 'Q4', 11, 'November', TRUE),
    ('2026-12-04', 2026, 'Q4', 12, 'December', FALSE);

INSERT INTO fact_orders VALUES
    ('ORD-101', 'C001', 'P001', '2026-10-05', 'Delivered', 2, 7500.00, 1000.00, 14000.00),
    ('ORD-102', 'C002', 'P002', '2026-10-18', 'Delivered', 1, 5200.00, 200.00, 5000.00),
    ('ORD-103', 'C001', 'P002', '2026-11-02', 'Delivered', 3, 5200.00, 600.00, 15000.00),
    ('ORD-104', 'C003', 'P003', '2026-11-21', 'Returned', 2, 2000.00, 0.00, 4000.00),
    ('ORD-105', 'C004', 'P004', '2026-12-04', 'Delivered', 4, 1200.00, 300.00, 4500.00),
    ('ORD-106', 'C002', 'P001', '2026-12-04', 'Cancelled', 1, 7500.00, 0.00, 7500.00);
"""


def create_database(
    db_path: Path | str = DEFAULT_DB_PATH,
    overwrite: bool = False,
) -> Path:
    """Creates and seeds the persistent DuckDB e-commerce database file."""
    target_path = Path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if overwrite and target_path.exists():
        target_path.unlink()

    with duckdb.connect(str(target_path)) as conn:
        existing_tables = {
            row[0]
            for row in conn.execute("SHOW TABLES").fetchall()
        }
        expected_tables = set(SCHEMA_CATALOG.keys())

        if not expected_tables.issubset(existing_tables):
            for table in expected_tables & existing_tables:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute(DDL_STATEMENTS)
            conn.execute(SEED_STATEMENTS)

    return target_path


def get_connection(
    db_path: Path | str = DEFAULT_DB_PATH,
    read_only: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Returns a DuckDB connection to the persistent database, creating it if needed."""
    target_path = create_database(db_path=db_path, overwrite=False)
    return duckdb.connect(str(target_path), read_only=read_only)


def preview_tables(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, pd.DataFrame]:
    """Loads all schema tables as pandas DataFrames for inspection."""
    with get_connection(db_path=db_path, read_only=True) as conn:
        return {
            table_name: conn.execute(f"SELECT * FROM {table_name}").df()
            for table_name in SCHEMA_CATALOG
        }


if __name__ == "__main__":
    created_path = create_database(overwrite=True)
    print(f"Created DuckDB database at: {created_path}")
    for table_name, df in preview_tables(created_path).items():
        print(f"\n--- {table_name} ({len(df)} rows) ---")
        print(df.to_string(index=False))
