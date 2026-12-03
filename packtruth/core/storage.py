"""
PackTruth Part 1 – SQLite Storage Layer
Persists processed datasets, audit logs, and analysis results.
Keeps original and cleaned data separate; never overwrites the original.
"""

from __future__ import annotations

import os
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


def _resolve_db_path() -> Path:
    """Return the SQLite DB path.

    Priority:
    1. PACKTRUTH_DB_PATH environment variable (supports Docker volumes / deployment).
    2. Default: <workspace_root>/packtruth/data/packtruth.db
    """
    env_path = os.environ.get("PACKTRUTH_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[2] / "packtruth" / "data" / "packtruth.db"


DB_PATH: Path = _resolve_db_path()


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def initialise_database(db_path: Path | str = DB_PATH) -> None:
    """Create all tables if they don't exist."""
    conn = get_connection(db_path)
    with conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS upload_sessions (
            session_id    TEXT PRIMARY KEY,
            filename      TEXT,
            upload_ts     TEXT,
            raw_rows      INTEGER,
            raw_cols      INTEGER,
            file_format   TEXT,
            quality_score REAL,
            meta_json     TEXT
        );

        CREATE TABLE IF NOT EXISTS raw_data (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS cleaned_data (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS analysis_results (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS audit_log (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            column_name   TEXT,
            operation     TEXT,
            rows_affected INTEGER,
            before_example TEXT,
            after_example  TEXT,
            note          TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS insights (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            insight_text  TEXT,
            created_ts    TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        -- Part 3 tables (added via IF NOT EXISTS migration — backward compatible)
        CREATE TABLE IF NOT EXISTS part3_brand_intel (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS part3_category_intel (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS part3_consumer_impact (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS part3_advanced_insights (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            insight_json  TEXT,
            created_ts    TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        -- Part 4 tables (IF NOT EXISTS — backward compatible)
        CREATE TABLE IF NOT EXISTS part4_anomalies (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS part4_alerts (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS part4_ai_insights (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    TEXT,
            row_index     INTEGER,
            data_json     TEXT,
            FOREIGN KEY (session_id) REFERENCES upload_sessions(session_id)
        );
        """)
    conn.close()


# ── Session management ─────────────────────────────────────────────────────────

def create_session(
    session_id: str,
    filename: str,
    raw_rows: int,
    raw_cols: int,
    file_format: str,
    quality_score: float,
    extra_meta: dict | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    initialise_database(db_path)
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """INSERT OR REPLACE INTO upload_sessions
               (session_id, filename, upload_ts, raw_rows, raw_cols, file_format, quality_score, meta_json)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                session_id,
                filename,
                datetime.utcnow().isoformat(),
                raw_rows,
                raw_cols,
                file_format,
                quality_score,
                json.dumps(extra_meta or {}),
            ),
        )
    conn.close()


# ── DataFrame storage ──────────────────────────────────────────────────────────

# Allowed table names — prevents SQL injection via table parameter
_ALLOWED_TABLES = frozenset({
    "raw_data", "cleaned_data", "analysis_results",
    # Part 3 tables
    "part3_brand_intel", "part3_category_intel", "part3_consumer_impact",
    # Part 4 tables
    "part4_anomalies", "part4_alerts", "part4_ai_insights",
})


def _store_df(table: str, session_id: str, df: pd.DataFrame, db_path: Path | str) -> None:
    """Store a DataFrame row-by-row as JSON records (transaction-safe)."""
    if table not in _ALLOWED_TABLES:
        raise ValueError(f"Invalid table name: '{table}'. Allowed: {_ALLOWED_TABLES}")
    initialise_database(db_path)
    conn = get_connection(db_path)
    rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        rows.append((session_id, i, row.to_json()))
    try:
        with conn:
            # Clear existing rows for this session in this table
            conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))
            conn.executemany(
                f"INSERT INTO {table} (session_id, row_index, data_json) VALUES (?,?,?)", rows
            )
    finally:
        conn.close()


def store_raw_data(session_id: str, df: pd.DataFrame, db_path: Path | str = DB_PATH) -> None:
    _store_df("raw_data", session_id, df, db_path)


def store_cleaned_data(session_id: str, df: pd.DataFrame, db_path: Path | str = DB_PATH) -> None:
    _store_df("cleaned_data", session_id, df, db_path)


def store_analysis_results(session_id: str, df: pd.DataFrame, db_path: Path | str = DB_PATH) -> None:
    _store_df("analysis_results", session_id, df, db_path)


def _load_df(table: str, session_id: str, db_path: Path | str) -> pd.DataFrame:
    """Retrieve a stored DataFrame from JSON records."""
    initialise_database(db_path)
    conn = get_connection(db_path)
    rows = conn.execute(
        f"SELECT data_json FROM {table} WHERE session_id = ? ORDER BY row_index",
        (session_id,),
    ).fetchall()
    conn.close()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(r[0]) for r in rows])


def load_raw_data(session_id: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    return _load_df("raw_data", session_id, db_path)


def load_cleaned_data(session_id: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    return _load_df("cleaned_data", session_id, db_path)


def load_analysis_results(session_id: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    return _load_df("analysis_results", session_id, db_path)


# ── Audit log storage ──────────────────────────────────────────────────────────

def store_audit_log(session_id: str, audit_df: pd.DataFrame, db_path: Path | str = DB_PATH) -> None:
    initialise_database(db_path)
    rows = []
    for _, row in audit_df.iterrows():
        rows.append((
            session_id,
            str(row.get("column", "")),
            str(row.get("operation", "")),
            int(row.get("rows_affected", 0)),
            str(row.get("before_example", "")),
            str(row.get("after_example", "")),
            str(row.get("note", "")),
        ))
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM audit_log WHERE session_id = ?", (session_id,))
            conn.executemany(
                "INSERT INTO audit_log "
                "(session_id, column_name, operation, rows_affected, before_example, after_example, note) "
                "VALUES (?,?,?,?,?,?,?)",
                rows,
            )
    finally:
        conn.close()


# ── Insights storage ───────────────────────────────────────────────────────────

def store_insights(session_id: str, insights: list[str], db_path: Path | str = DB_PATH) -> None:
    initialise_database(db_path)
    ts = datetime.utcnow().isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM insights WHERE session_id = ?", (session_id,))
            conn.executemany(
                "INSERT INTO insights (session_id, insight_text, created_ts) VALUES (?,?,?)",
                [(session_id, text, ts) for text in insights],
            )
    finally:
        conn.close()


def list_sessions(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return all upload sessions as a DataFrame."""
    initialise_database(db_path)
    conn = get_connection(db_path)
    df = pd.read_sql_query(
        "SELECT session_id, filename, upload_ts, raw_rows, file_format, quality_score FROM upload_sessions ORDER BY upload_ts DESC",
        conn,
    )
    conn.close()
    return df


# ── Part 3 storage ─────────────────────────────────────────────────────────────

_ALLOWED_TABLES_P3 = frozenset({
    "part3_brand_intel", "part3_category_intel", "part3_consumer_impact",
    # Part 4 tables also routed through store_part3_df for convenience
    "part4_anomalies", "part4_alerts", "part4_ai_insights",
})


def store_part3_df(table: str, session_id: str, df: "pd.DataFrame", db_path: "Path | str" = DB_PATH) -> None:
    """Store a Part 3 or Part 4 DataFrame by name.

    Allowed tables: part3_brand_intel, part3_category_intel, part3_consumer_impact,
                    part4_anomalies, part4_alerts, part4_ai_insights.
    """
    if table not in _ALLOWED_TABLES_P3:
        raise ValueError(f"Invalid table: '{table}'. Allowed: {_ALLOWED_TABLES_P3}")
    _store_df(table, session_id, df, db_path)


def store_part3_insights(session_id: str, insights: list[dict], db_path: "Path | str" = DB_PATH) -> None:
    """Store Part 3 structured insights as JSON records."""
    import json as _json
    initialise_database(db_path)
    ts = datetime.utcnow().isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM part3_advanced_insights WHERE session_id = ?", (session_id,))
            conn.executemany(
                "INSERT INTO part3_advanced_insights (session_id, insight_json, created_ts) VALUES (?,?,?)",
                [(session_id, _json.dumps(ins), ts) for ins in insights],
            )
    finally:
        conn.close()
