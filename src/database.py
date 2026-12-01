"""DuckDB analytical warehouse builder and SQL query runner for GridSense AI."""

from pathlib import Path
from typing import Dict
import duckdb
import pandas as pd

from src.config import PROCESSED_DIR, SQL_DIR, get_logger

logger = get_logger(__name__)
DEFAULT_DB_PATH = PROCESSED_DIR / "gridsense.duckdb"
DEFAULT_SQL_PATH = SQL_DIR / "energy_queries.sql"


def build_duckdb(
    processed_dir: Path = PROCESSED_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> Path:
    """Create DuckDB database backed by processed Parquet tables."""
    if db_path.exists():
        db_path.unlink()

    with duckdb.connect(str(db_path)) as conn:
        for tbl in ["hourly_grid", "hourly_panel", "daily_grid", "client_summary"]:
            pq = processed_dir / f"{tbl}.parquet"
            if pq.exists():
                conn.execute(
                    f"CREATE TABLE {tbl} AS SELECT * FROM read_parquet('{pq.as_posix()}');"
                )
    logger.info("Built DuckDB warehouse at %s", db_path)
    return db_path


def parse_named_queries(sql_path: Path = DEFAULT_SQL_PATH) -> Dict[str, str]:
    """Parse SQL queries marked with '-- name: <query_name>'."""
    queries: Dict[str, str] = {}
    current = None
    buf = []
    for line in sql_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("-- name:"):
            if current and buf:
                queries[current] = "\n".join(buf).strip()
                buf = []
            current = line.split(":", 1)[1].strip()
        else:
            buf.append(line)
    if current and buf:
        queries[current] = "\n".join(buf).strip()
    return queries


def run_analytical_queries(
    db_path: Path = DEFAULT_DB_PATH, sql_path: Path = DEFAULT_SQL_PATH
) -> Dict[str, pd.DataFrame]:
    """Execute all analytical DuckDB SQL queries."""
    queries = parse_named_queries(sql_path)
    out: Dict[str, pd.DataFrame] = {}
    with duckdb.connect(str(db_path), read_only=True) as conn:
        for name, sql in queries.items():
            out[name] = conn.execute(sql).df()
    return out
