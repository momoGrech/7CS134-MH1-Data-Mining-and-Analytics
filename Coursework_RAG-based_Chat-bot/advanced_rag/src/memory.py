"""Persistent completed-turn memory; initialization is explicit."""

import datetime
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager

from . import config as cfg
from .validator import validate_question, validate_session_id


@contextmanager
def _memory_connection():
    cfg.SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(cfg.SQLITE_PATH), timeout=30)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        yield connection


def init_memory():
    with _memory_connection() as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS rag_turns_v1 (
                turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_question TEXT NOT NULL,
                standalone_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                trace_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS rag_turns_v1_session_turn_idx
            ON rag_turns_v1 (session_id, turn_id)
        """)
    return cfg.SQLITE_PATH


def new_session():
    return uuid.uuid4().hex


def get_history(session_id, limit=3):
    session_id = validate_session_id(session_id)
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("History limit must be an integer from 1 to 10")
    with _memory_connection() as connection:
        rows = connection.execute("""
            SELECT user_question, standalone_question, answer
            FROM rag_turns_v1 WHERE session_id = ?
            ORDER BY turn_id DESC LIMIT ?
        """, (session_id, limit)).fetchall()
    return [dict(row) for row in reversed(rows)]


def save_turn(session_id, question, standalone, answer, sources, trace):
    session_id = validate_session_id(session_id)
    question = validate_question(question)
    standalone = validate_question(standalone)
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Only a completed nonempty answer can be saved")
    if not isinstance(sources, list) or not all(
        isinstance(source, dict) for source in sources
    ):
        raise TypeError("sources must be a list of source dictionaries")
    if not isinstance(trace, dict):
        raise TypeError("trace must be a dictionary")

    # Serialize before starting a transaction; reject NaN and non-JSON values.
    sources_json = json.dumps(sources, ensure_ascii=False, allow_nan=False)
    trace_json = json.dumps(trace, ensure_ascii=False, allow_nan=False)
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with _memory_connection() as connection, connection:
        cursor = connection.execute("""
            INSERT INTO rag_turns_v1
            (session_id, user_question, standalone_question, answer,
             sources_json, trace_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id, question, standalone, answer.strip(),
            sources_json, trace_json, created_at,
        ))
        turn_id = int(cursor.lastrowid)
    return turn_id


def clear_session(session_id):
    session_id = validate_session_id(session_id)
    with _memory_connection() as connection, connection:
        cursor = connection.execute(
            "DELETE FROM rag_turns_v1 WHERE session_id = ?", (session_id,)
        )
        deleted_count = cursor.rowcount
    return int(deleted_count)
