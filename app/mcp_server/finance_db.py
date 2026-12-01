import re
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/finops.db")

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def init_finops_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Create and seed the local FinOps SQLite database idempotently."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS quarterly_financials (
                quarter TEXT PRIMARY KEY,
                fiscal_year INTEGER NOT NULL,
                revenue_musd REAL NOT NULL,
                gross_margin_pct REAL NOT NULL,
                operating_income_musd REAL NOT NULL,
                cloud_spend_musd REAL NOT NULL,
                fcf_musd REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cloud_spend_by_service (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quarter TEXT NOT NULL,
                provider TEXT NOT NULL,
                service_name TEXT NOT NULL,
                environment TEXT NOT NULL,
                spend_usd REAL NOT NULL,
                UNIQUE(quarter, provider, service_name, environment)
            );
            """
        )

        quarterly_rows = [
            ("2025-Q1", 2025, 325.0, 73.6, 41.2, 56.8, 58.0),
            ("2025-Q2", 2025, 344.0, 74.2, 46.5, 59.4, 63.5),
            ("2025-Q3", 2025, 366.0, 75.1, 52.8, 62.1, 68.5),
            ("2025-Q4", 2025, 385.0, 76.1, 58.3, 63.2, 74.0),
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO quarterly_financials
            (quarter, fiscal_year, revenue_musd, gross_margin_pct,
             operating_income_musd, cloud_spend_musd, fcf_musd)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            quarterly_rows,
        )

        cloud_rows = [
            ("2025-Q3", "AWS", "EC2 GPU Inference", "prod", 18_400_000.0),
            ("2025-Q3", "Snowflake", "Analytics Warehouse", "prod", 14_200_000.0),
            ("2025-Q3", "Anthropic", "LLM API Frontier", "prod", 6_100_000.0),
            ("2025-Q3", "AWS", "EKS & Streaming", "prod", 23_400_000.0),
            ("2025-Q4", "AWS", "EC2 GPU Inference", "prod", 19_100_000.0),
            ("2025-Q4", "Snowflake", "Analytics Warehouse", "prod", 14_800_000.0),
            ("2025-Q4", "Anthropic", "LLM API Tiered + Cache", "prod", 4_500_000.0),
            ("2025-Q4", "AWS", "EKS & Streaming", "prod", 24_800_000.0),
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO cloud_spend_by_service
            (quarter, provider, service_name, environment, spend_usd)
            VALUES (?, ?, ?, ?, ?)
            """,
            cloud_rows,
        )
        conn.commit()

    return path


def ensure_database(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    if not path.exists():
        init_finops_db(path)
    return path


def validate_read_only_sql(sql: str) -> str:
    """Validate that a SQL query is a single read-only SELECT or CTE statement."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Write, DDL, or administrative SQL keywords are blocked.")
    return cleaned


def get_schema_summary(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, list[dict[str, str]]]:
    """Return table names and column definitions for dynamic agent discovery."""
    path = ensure_database(db_path)
    schema: dict[str, list[dict[str, str]]] = {}
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for (table_name,) in tables:
            cols = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            schema[table_name] = [{"column": c[1], "type": c[2]} for c in cols]
    return schema


def execute_read_only_query(
    sql: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    max_rows: int = 50,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query and return structured rows."""
    cleaned_sql = validate_read_only_sql(sql)
    path = ensure_database(db_path)

    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(cleaned_sql)
        rows = cursor.fetchmany(max_rows + 1)

    truncated = len(rows) > max_rows
    records = [dict(r) for r in rows[:max_rows]]
    return {
        "row_count": len(records),
        "truncated": truncated,
        "rows": records,
    }


if __name__ == "__main__":
    db = init_finops_db()
    print(f"Seeded {db}")
    print("Schema:", get_schema_summary(db))