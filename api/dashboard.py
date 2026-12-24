from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from SqlAgent.database import DEFAULT_DB_PATH, get_connection


def get_dashboard_data(
    year: Optional[int] = None,
    order_status: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Queries DuckDB in read-only mode to power the Executive Dashboard KPIs and charts."""
    conditions: list[str] = []
    params: list[Any] = []

    if year is not None:
        conditions.append("d.year = ?")
        params.append(year)
    if order_status and order_status.lower() != "all":
        conditions.append("f.order_status = ?")
        params.append(order_status)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with get_connection(db_path=db_path, read_only=True) as conn:
        years = [
            int(r[0])
            for r in conn.execute("SELECT DISTINCT year FROM dim_date ORDER BY year").fetchall()
        ]
        statuses = [
            str(r[0])
            for r in conn.execute("SELECT DISTINCT order_status FROM fact_orders ORDER BY order_status").fetchall()
        ]

        kpi_row = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(f.net_revenue), 0) AS net_revenue,
                COALESCE(SUM(f.quantity * f.unit_price), 0) AS gross_revenue,
                COALESCE(SUM(f.net_revenue - (f.quantity * p.unit_cost)), 0) AS total_profit,
                COUNT(DISTINCT f.order_id) AS distinct_orders,
                COUNT(f.order_line_id) AS order_lines,
                COALESCE(SUM(f.quantity), 0) AS total_units,
                COALESCE(SUM(f.discount_amount), 0) AS total_discount,
                COUNT(CASE WHEN f.order_status = 'Delivered' THEN 1 END) AS delivered_lines
            FROM fact_orders AS f
            JOIN dim_products AS p ON f.product_id = p.product_id
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            """,
            params,
        ).fetchone()

        net_rev = float(kpi_row[0])
        gross_rev = float(kpi_row[1])
        total_profit = float(kpi_row[2])
        distinct_orders = int(kpi_row[3])
        order_lines = int(kpi_row[4])
        total_units = int(kpi_row[5])
        total_discount = float(kpi_row[6])
        delivered_lines = int(kpi_row[7])

        kpis = {
            "net_revenue": round(net_rev, 2),
            "gross_revenue": round(gross_rev, 2),
            "total_profit": round(total_profit, 2),
            "profit_margin_pct": round((total_profit / net_rev) * 100, 2) if net_rev > 0 else 0.0,
            "distinct_orders": distinct_orders,
            "order_lines": order_lines,
            "total_units": total_units,
            "avg_order_value": round(net_rev / distinct_orders, 2) if distinct_orders > 0 else 0.0,
            "total_discount": round(total_discount, 2),
            "delivered_share_pct": round((delivered_lines / order_lines) * 100, 2) if order_lines > 0 else 0.0,
        }

        monthly_rows = conn.execute(
            f"""
            SELECT
                d.year,
                d.month_num,
                d.month_name,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                COUNT(DISTINCT f.order_id) AS orders
            FROM fact_orders AS f
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            GROUP BY d.year, d.month_num, d.month_name
            ORDER BY d.year, d.month_num
            """,
            params,
        ).fetchall()
        monthly_trend = [
            {
                "period": f"{int(r[0])}-{int(r[1]):02d}",
                "label": f"{str(r[2])[:3]} {int(r[0])}",
                "net_revenue": float(r[3]),
                "orders": int(r[4]),
            }
            for r in monthly_rows
        ]

        cat_rows = conn.execute(
            f"""
            SELECT
                p.category,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                ROUND(SUM(f.net_revenue - (f.quantity * p.unit_cost)), 2) AS profit,
                COUNT(DISTINCT f.order_id) AS orders,
                SUM(f.quantity) AS units
            FROM fact_orders AS f
            JOIN dim_products AS p ON f.product_id = p.product_id
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            GROUP BY p.category
            ORDER BY net_revenue DESC
            """,
            params,
        ).fetchall()
        by_category = [
            {
                "category": str(r[0]),
                "net_revenue": float(r[1]),
                "profit": float(r[2]),
                "orders": int(r[3]),
                "units": int(r[4]),
            }
            for r in cat_rows
        ]

        store_type_rows = conn.execute(
            f"""
            SELECT
                s.store_type,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                COUNT(DISTINCT f.order_id) AS orders,
                COUNT(DISTINCT s.store_id) AS store_count
            FROM fact_orders AS f
            JOIN dim_stores AS s ON f.store_id = s.store_id
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            GROUP BY s.store_type
            ORDER BY net_revenue DESC
            """,
            params,
        ).fetchall()
        by_store_type = [
            {
                "store_type": str(r[0]),
                "net_revenue": float(r[1]),
                "orders": int(r[2]),
                "store_count": int(r[3]),
            }
            for r in store_type_rows
        ]

        # Status breakdown always respects year filter so users see status mix for that year
        status_where = "WHERE d.year = ?" if year is not None else ""
        status_params = [year] if year is not None else []
        status_rows = conn.execute(
            f"""
            SELECT
                f.order_status,
                COUNT(DISTINCT f.order_id) AS orders,
                COUNT(f.order_line_id) AS line_items,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue
            FROM fact_orders AS f
            JOIN dim_date AS d ON f.order_date = d.full_date
            {status_where}
            GROUP BY f.order_status
            ORDER BY net_revenue DESC
            """,
            status_params,
        ).fetchall()
        by_status = [
            {
                "order_status": str(r[0]),
                "orders": int(r[1]),
                "line_items": int(r[2]),
                "net_revenue": float(r[3]),
            }
            for r in status_rows
        ]

        state_rows = conn.execute(
            f"""
            SELECT
                c.state,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                COUNT(DISTINCT f.order_id) AS orders
            FROM fact_orders AS f
            JOIN dim_customers AS c ON f.customer_id = c.customer_id
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            GROUP BY c.state
            ORDER BY net_revenue DESC
            LIMIT 8
            """,
            params,
        ).fetchall()
        top_states = [
            {"state": str(r[0]), "net_revenue": float(r[1]), "orders": int(r[2])}
            for r in state_rows
        ]

        top_store_rows = conn.execute(
            f"""
            SELECT
                s.store_name,
                s.store_type,
                s.state,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                COUNT(DISTINCT f.order_id) AS orders
            FROM fact_orders AS f
            JOIN dim_stores AS s ON f.store_id = s.store_id
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            GROUP BY s.store_name, s.store_type, s.state
            ORDER BY net_revenue DESC
            LIMIT 8
            """,
            params,
        ).fetchall()
        top_stores = [
            {
                "store_name": str(r[0]),
                "store_type": str(r[1]),
                "state": str(r[2]),
                "net_revenue": float(r[3]),
                "orders": int(r[4]),
            }
            for r in top_store_rows
        ]

        top_product_rows = conn.execute(
            f"""
            SELECT
                p.product_name,
                p.category,
                ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                ROUND(SUM(f.net_revenue - (f.quantity * p.unit_cost)), 2) AS profit,
                SUM(f.quantity) AS units
            FROM fact_orders AS f
            JOIN dim_products AS p ON f.product_id = p.product_id
            JOIN dim_date AS d ON f.order_date = d.full_date
            {where_sql}
            GROUP BY p.product_name, p.category
            ORDER BY net_revenue DESC
            LIMIT 8
            """,
            params,
        ).fetchall()
        top_products = [
            {
                "product_name": str(r[0]),
                "category": str(r[1]),
                "net_revenue": float(r[2]),
                "profit": float(r[3]),
                "units": int(r[4]),
            }
            for r in top_product_rows
        ]

    return {
        "filters": {
            "years": years,
            "statuses": statuses,
            "active_year": year,
            "active_status": order_status or "all",
        },
        "kpis": kpis,
        "monthly_trend": monthly_trend,
        "by_category": by_category,
        "by_store_type": by_store_type,
        "by_status": by_status,
        "top_states": top_states,
        "top_stores": top_stores,
        "top_products": top_products,
    }
