"""SQLite helpers for storing scan history."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "database" / "scans.db"


def get_connection():
    DB_PATH.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with closing(get_connection()) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                label TEXT NOT NULL,
                risk_score REAL NOT NULL,
                ml_score REAL,
                rule_score REAL NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_scan(text, result):
    details = json.dumps({
        "reasons": result["reasons"],
        "influential_words": result["influential_words"],
        "ml_available": result["ml_available"],
    })
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    with closing(get_connection()) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO scans (text, label, risk_score, ml_score, rule_score, details, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (text, result["label"], result["risk_score"], result["ml_score"],
             result["rule_score"], details, created_at),
        )
        return cursor.lastrowid


def get_history(limit=30):
    with closing(get_connection()) as connection:
        rows = connection.execute(
            "SELECT id, label, risk_score, substr(text, 1, 90) AS snippet, created_at "
            "FROM scans ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_scan(scan_id):
    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT * FROM scans WHERE id = ?", (scan_id,)
        ).fetchone()
    if row is None:
        return None

    scan = dict(row)
    scan.update(json.loads(scan.pop("details")))
    return scan


def delete_scan(scan_id):
    with closing(get_connection()) as connection, connection:
        cursor = connection.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        return cursor.rowcount > 0


def clear_history():
    with closing(get_connection()) as connection, connection:
        connection.execute("DELETE FROM scans")
