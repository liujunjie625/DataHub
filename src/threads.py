"""会话线程：把完整消息历史快照持久化到 SQLite。

借鉴 SQLsaber 的 threads/storage.py：
  - 每一轮结束后，用完整消息快照覆盖写入 messages_json；
  - 记录标题、数据库、模型、最后活跃时间；
  - 重启后可以按 id 恢复，继续聊。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from src.config import THREADS_DB_PATH

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    title TEXT,
    database_name TEXT,
    model_name TEXT,
    created_at REAL NOT NULL,
    last_activity_at REAL NOT NULL,
    messages_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_threads_activity ON threads(last_activity_at);
"""


@dataclass
class Thread:
    id: str
    title: str | None
    database_name: str | None
    model_name: str | None
    created_at: float
    last_activity_at: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "database_name": self.database_name,
            "model_name": self.model_name,
            "created_at": self.created_at,
            "last_activity_at": self.last_activity_at,
        }


def _guess_title(messages) -> str:
    """从消息里猜一个标题：取第一条用户消息的前 40 个字。"""
    try:
        items = json.loads(messages) if isinstance(messages, str) else messages
    except (ValueError, TypeError):
        items = None

    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            role = item.get("role") or item.get("kind")
            if role not in ("user", "request"):
                continue
            content = item.get("content") or item.get("parts")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = " ".join(
                    str(part.get("content", "")) if isinstance(part, dict) else str(part)
                    for part in content
                )
            else:
                text = str(content or "")
            text = " ".join(text.split())
            if text:
                return text[:40]
    return "未命名会话"


class ThreadStore:
    """SQLite 会话存储。每次操作独立开连接，避免线程问题。"""

    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path or THREADS_DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def create(
        self,
        title: str | None = None,
        database_name: str | None = None,
        model_name: str | None = None,
    ) -> Thread:
        thread_id = f"th_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, database_name, model_name, "
                "created_at, last_activity_at, messages_json) VALUES (?,?,?,?,?,?,?)",
                (thread_id, title, database_name, model_name, now, now, "[]"),
            )
        return Thread(thread_id, title, database_name, model_name, now, now)

    def save(
        self,
        thread_id: str,
        messages,
        *,
        title: str | None = None,
        database_name: str | None = None,
        model_name: str | None = None,
    ) -> None:
        """用完整消息快照覆盖写入。"""
        if isinstance(messages, str):
            payload = messages
        else:
            payload = json.dumps(messages, ensure_ascii=False, default=str)

        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT title, database_name, model_name FROM threads WHERE id=?",
                (thread_id,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO threads (id, title, database_name, model_name, "
                    "created_at, last_activity_at, messages_json) VALUES (?,?,?,?,?,?,?)",
                    (
                        thread_id,
                        title or _guess_title(payload),
                        database_name,
                        model_name,
                        now,
                        now,
                        payload,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE threads SET messages_json=?, last_activity_at=?, "
                    "title=COALESCE(?, title, ?), database_name=COALESCE(?, database_name), "
                    "model_name=COALESCE(?, model_name) WHERE id=?",
                    (
                        payload,
                        now,
                        title,
                        _guess_title(payload),
                        database_name,
                        model_name,
                        thread_id,
                    ),
                )

    def load(self, thread_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM threads WHERE id=?", (thread_id,)
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        try:
            data["messages"] = json.loads(data.pop("messages_json"))
        except (ValueError, TypeError):
            data["messages"] = []
            data.pop("messages_json", None)
        return data

    def load_raw(self, thread_id: str) -> dict | None:
        """返回原始 JSON 文本（pydantic-ai 消息需要原样反序列化）。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM threads WHERE id=?", (thread_id,)
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list(self, limit: int = 50) -> list[Thread]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM threads ORDER BY last_activity_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            Thread(
                r["id"],
                r["title"],
                r["database_name"],
                r["model_name"],
                r["created_at"],
                r["last_activity_at"],
            )
            for r in rows
        ]

    def delete(self, thread_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM threads WHERE id=?", (thread_id,))
        return cur.rowcount > 0


_STORE: ThreadStore | None = None


def get_thread_store() -> ThreadStore:
    global _STORE
    if _STORE is None:
        _STORE = ThreadStore()
    return _STORE
