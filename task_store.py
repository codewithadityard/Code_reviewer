import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = os.environ.get("AUTODEV_DB_PATH", "autodev_state.db")


class SQLiteTaskStore:
    """
    Lightweight persistent SQLite store for AutoDev tasks, PR metadata,
    AST pruning metrics, and Human-in-the-Loop feedback.
    Survives FastAPI server restarts.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, task_id: str, task_data: Dict[str, Any]) -> None:
        now = time.time()
        status = task_data.get("status", "CREATED")
        payload = json.dumps(task_data, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (task_id, status, data_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status = excluded.status,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (task_id, status, payload, now, now),
            )
            conn.commit()

    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["data_json"])

    def exists(self, task_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            return row is not None

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT data_json FROM tasks ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(r["data_json"]) for r in rows]


task_store = SQLiteTaskStore()
