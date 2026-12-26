"""Loads the named queries in sql/analytics.sql and runs them into DataFrames."""
import re
from functools import lru_cache

import pandas as pd
from sqlalchemy import bindparam, text

from .config import SQL_DIR


@lru_cache(maxsize=1)
def load_queries() -> dict:
    queries, name, buf = {}, None, []
    for line in (SQL_DIR / "analytics.sql").read_text().splitlines():
        m = re.match(r"--\s*name:\s*(\w+)", line)
        if m:
            if name:
                queries[name] = "\n".join(buf).strip().rstrip(";")
            name, buf = m.group(1), []
        elif name:
            buf.append(line)
    if name:
        queries[name] = "\n".join(buf).strip().rstrip(";")
    return queries


def run_query(engine, name: str, **params) -> pd.DataFrame:
    """Run a named query. List/tuple params are bound as expanding IN-lists."""
    sql = load_queries()[name]
    stmt = text(sql)
    list_params = [k for k, v in params.items() if isinstance(v, (list, tuple))]
    if list_params:
        stmt = stmt.bindparams(*[bindparam(k, expanding=True) for k in list_params])
    with engine.connect() as conn:
        return pd.read_sql_query(stmt, conn, params=params)


def latest_run_id(engine):
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT run_id FROM model_runs WHERE kind = 'pipeline' ORDER BY created_at DESC LIMIT 1")).fetchone()
    return row[0] if row else None
