"""结构化业务知识库。

和"文档切块"不同，这里一条知识就是一条可维护的记录：
    名称 / 描述 / 示例 SQL / 来源 / 所属数据库

例如：
    名称：营收口径
    描述：只统计已发货订单的金额
    SQL：SELECT SUM(amount) FROM orders WHERE status='shipped'
    来源：财务口径文档
    数据库：analytics

检索时按关键词匹配并打分，且默认只查当前数据库的条目，避免串库。
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from src.config import KNOWLEDGE_DB_PATH

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS knowledge (
    id TEXT PRIMARY KEY,
    database_name TEXT,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    sql TEXT,
    source TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_db ON knowledge(database_name);
"""


@dataclass
class KnowledgeEntry:
    id: str
    database_name: str | None
    name: str
    description: str
    sql: str | None
    source: str | None
    created_at: float
    updated_at: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "database_name": self.database_name,
            "name": self.name,
            "description": self.description,
            "sql": self.sql,
            "source": self.source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_text(self) -> str:
        lines = [f"[{self.name}] {self.description}"]
        if self.sql:
            lines.append(f"示例 SQL：{self.sql}")
        if self.source:
            lines.append(f"来源：{self.source}")
        return "\n".join(lines)


def _terms(query: str) -> list[str]:
    return [t for t in re.split(r"[\s,，。;；、]+", query or "") if t]


class KnowledgeStore:
    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path or KNOWLEDGE_DB_PATH)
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

    def add(
        self,
        name: str,
        description: str,
        *,
        database_name: str | None = None,
        sql: str | None = None,
        source: str | None = None,
    ) -> KnowledgeEntry:
        name = (name or "").strip()
        description = (description or "").strip()
        if not name or not description:
            raise ValueError("name 和 description 不能为空")

        now = time.time()
        entry = KnowledgeEntry(
            id=f"kn_{uuid.uuid4().hex[:12]}",
            database_name=(database_name or "").strip() or None,
            name=name,
            description=description,
            sql=(sql or "").strip() or None,
            source=(source or "").strip() or None,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO knowledge (id, database_name, name, description, sql, "
                "source, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    entry.id,
                    entry.database_name,
                    entry.name,
                    entry.description,
                    entry.sql,
                    entry.source,
                    entry.created_at,
                    entry.updated_at,
                ),
            )
        return entry

    def search(
        self, query: str, *, database_name: str | None = None, limit: int = 10
    ) -> list[KnowledgeEntry]:
        """按关键词做 LIKE 匹配，并按命中词数量打分。"""
        terms = _terms(query)
        with self._connect() as conn:
            if database_name:
                rows = conn.execute(
                    "SELECT * FROM knowledge WHERE database_name=? OR database_name IS NULL",
                    (database_name,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM knowledge").fetchall()

        scored: list[tuple[int, KnowledgeEntry]] = []
        for row in rows:
            entry = KnowledgeEntry(
                row["id"],
                row["database_name"],
                row["name"],
                row["description"],
                row["sql"],
                row["source"],
                row["created_at"],
                row["updated_at"],
            )
            haystack = " ".join(
                filter(None, [entry.name, entry.description, entry.sql or ""])
            ).lower()
            score = sum(1 for term in terms if term.lower() in haystack)
            if not terms:
                score = 1
            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [entry for _, entry in scored[: max(1, int(limit))]]

    def list_all(self, database_name: str | None = None) -> list[KnowledgeEntry]:
        with self._connect() as conn:
            if database_name:
                rows = conn.execute(
                    "SELECT * FROM knowledge WHERE database_name=? OR database_name IS NULL "
                    "ORDER BY updated_at DESC",
                    (database_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM knowledge ORDER BY updated_at DESC"
                ).fetchall()
        return [
            KnowledgeEntry(
                r["id"],
                r["database_name"],
                r["name"],
                r["description"],
                r["sql"],
                r["source"],
                r["created_at"],
                r["updated_at"],
            )
            for r in rows
        ]

    def get(self, entry_id: str) -> KnowledgeEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge WHERE id=?", (entry_id,)
            ).fetchone()
        if row is None:
            return None
        return KnowledgeEntry(
            row["id"],
            row["database_name"],
            row["name"],
            row["description"],
            row["sql"],
            row["source"],
            row["created_at"],
            row["updated_at"],
        )

    def delete(self, entry_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM knowledge WHERE id=?", (entry_id,))
        return cur.rowcount > 0

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM knowledge").fetchone()
        return int(row["c"]) if row else 0


_STORE: KnowledgeStore | None = None


def get_knowledge_store() -> KnowledgeStore:
    global _STORE
    if _STORE is None:
        _STORE = KnowledgeStore()
    return _STORE
