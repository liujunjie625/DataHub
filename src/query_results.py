"""查询结果治理：完整结果落盘，模型只看小预览。

借鉴 SQLsaber 的 query_results.py：
  - 完整结果（最多 100MB）写入本地文件；
  - 回传给模型的是"投影"：列名 + 总行数 + 前 N 行（默认 ≤12KB）；
  - 模型需要更多数据时，用 read_result_page 按页取。

这样即使查询返回几十万行，也不会把上下文撑爆。
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import (
    MODEL_PREVIEW_BYTES,
    MODEL_PREVIEW_ROWS,
    RESULT_DIR,
    RESULT_RETENTION_DAYS,
)

logger = logging.getLogger(__name__)

MAX_CANONICAL_BYTES = 100 * 1024 * 1024  # 单个结果文件上限 100MB

# 用户明确要求继续查看上一轮结果时，才允许读取旧的 result_id。
# 注意：这里只匹配明确的指代，避免把“之前的订单数据”这类正常查询误判。
_PREVIOUS_RESULT_HINTS = (
    "上一轮结果", "上一轮查询结果", "上一轮的结果", "上一轮查询的结果",
    "上一次结果", "上一次查询结果", "上一次的结果", "上一次查询的结果",
    "上次结果", "上次查询结果", "上次的结果", "上次查询的结果",
    "刚才的结果", "刚才查询结果", "刚才查询的结果",
    "之前的结果", "之前查询结果", "之前查询的结果",
    "上一条结果", "上一条查询结果", "上一条的结果",
    "继续看上一轮", "继续查看上一轮", "继续分页",
    "沿用上次结果", "沿用上一次结果", "沿用上一轮结果",
    "基于上次结果", "基于上一次结果", "基于上一轮结果",
    "接着上次结果", "接着上一次结果", "接着上一轮结果",
    # 文件生成/导出请求天然指向前一轮数据（查完直接说"生成word"就该复用）
    "生成word", "生成文档", "生成excel", "生成表格文件", "生成报告",
    "导出word", "导出excel", "导出文档", "导出表格", "做成报告", "写份报告",
)


def allows_previous_results(question: str) -> bool:
    """判断用户是否明确允许读取上一轮保存的查询结果（含"生成word/excel"类延续请求）。"""
    text = (question or "").strip().lower()
    if not text:
        return False
    return any(hint.lower() in text for hint in _PREVIOUS_RESULT_HINTS)


@dataclass
class ResultDescriptor:
    """一条查询结果的元信息（不含数据本身）。"""

    result_id: str
    file: str
    columns: list[str]
    row_count: int
    created_at: float

    def to_dict(self) -> dict:
        return {
            "result_id": self.result_id,
            "file": self.file,
            "columns": self.columns,
            "row_count": self.row_count,
            "created_at": self.created_at,
        }


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def build_preview(
    rows: list,
    columns: list[str],
    max_bytes: int = MODEL_PREVIEW_BYTES,
    max_rows: int = MODEL_PREVIEW_ROWS,
) -> dict:
    """生成给模型看的预览：优先保证字节数不超限。"""
    rows = list(rows or [])
    columns = list(columns or [])
    take = min(len(rows), max(1, max_rows))

    while take > 0:
        preview = [list(row)[: len(columns)] if columns else list(row) for row in rows[:take]]
        payload = {
            "columns": columns,
            "row_count": len(rows),
            "preview": preview,
        }
        if _json_bytes(payload) <= max_bytes or take == 1:
            return payload
        take = max(1, take // 2)

    return {"columns": columns, "row_count": len(rows), "preview": []}


class QueryResultStore:
    """把完整结果写到本地 JSON 文件，并支持按页读取。"""

    def __init__(
        self,
        root: str | None = None,
        retention_days: int | None = None,
    ) -> None:
        self.root = Path(root or RESULT_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention_days = (
            retention_days if retention_days is not None else RESULT_RETENTION_DAYS
        )
        self.cleanup()

    def _path(self, result_id: str) -> Path:
        # 只允许合法的 id，防止路径穿越
        if not result_id.startswith("qr_") or not result_id.replace("_", "").isalnum():
            raise ValueError(f"非法的 result_id: {result_id}")
        return self.root / f"{result_id}.json"

    def save(self, rows: list, columns: list[str], sql: str = "") -> ResultDescriptor:
        result_id = f"qr_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        data = {
            "result_id": result_id,
            "columns": list(columns or []),
            "row_count": len(rows),
            "sql": sql,
            "created_at": time.time(),
            "rows": [list(row) for row in rows],
        }
        encoded = json.dumps(data, ensure_ascii=False, default=str)
        if len(encoded.encode("utf-8")) > MAX_CANONICAL_BYTES:
            raise ValueError(
                f"结果超过 {MAX_CANONICAL_BYTES // (1024 * 1024)}MB，已拒绝落盘。"
                "请在 SQL 中增加 WHERE 或 LIMIT。"
            )

        path = self._path(result_id)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(encoded)
        os.replace(tmp, path)

        return ResultDescriptor(
            result_id=result_id,
            file=str(path),
            columns=list(columns or []),
            row_count=len(rows),
            created_at=data["created_at"],
        )

    def load(self, result_id: str) -> dict:
        path = self._path(result_id)
        if not path.exists():
            raise FileNotFoundError(f"结果 {result_id} 不存在或已过期。")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def list_files(self) -> list[dict]:
        """列出已保存的结果文件。

        只读取文件元信息，不解析 JSON，避免结果很大时卡住界面。
        """
        items = []
        for path in self.root.glob("qr_*.json"):
            try:
                stat = path.stat()
            except OSError:
                continue
            items.append({
                "result_id": path.stem,
                "file": str(path),
                "size": stat.st_size,
                "modified_at": stat.st_mtime,
            })
        items.sort(key=lambda item: item["modified_at"], reverse=True)
        return items

    def delete(self, result_id: str) -> bool:
        """删除指定结果文件；不存在时返回 False。"""
        path = self._path(result_id)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False

    def load_page(self, result_id: str, offset: int = 0, limit: int = 100) -> dict:
        data = self.load(result_id)
        rows = data.get("rows", [])
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), 1000))
        page = rows[offset : offset + limit]
        return {
            "result_id": result_id,
            "columns": data.get("columns", []),
            "row_count": len(rows),
            "offset": offset,
            "limit": limit,
            "rows": page,
            "has_more": offset + limit < len(rows),
        }

    def cleanup(self) -> None:
        """删除超过保留期的结果文件。"""
        cutoff = time.time() - self.retention_days * 86400
        for path in self.root.glob("qr_*.json"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass


_STORE: QueryResultStore | None = None


def get_result_store() -> QueryResultStore:
    global _STORE
    if _STORE is None:
        _STORE = QueryResultStore()
    return _STORE
