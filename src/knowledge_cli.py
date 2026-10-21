"""结构化知识库的命令行工具。

用法：
    python -m src.knowledge_cli add "营收口径" "只统计已发货订单金额" --db sales --sql "SELECT SUM(amount) FROM orders WHERE status='shipped'"
    python -m src.knowledge_cli search "营收" --db sales
    python -m src.knowledge_cli list --db sales
    python -m src.knowledge_cli delete kn_xxx
"""

from __future__ import annotations

import argparse
import sys

from src.knowledge_entries import get_knowledge_store


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="T2S 结构化知识库管理")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="新增一条知识")
    add.add_argument("name", help="名称，例如：营收口径")
    add.add_argument("description", help="描述，例如：只统计已发货订单金额")
    add.add_argument("--db", default=None, help="所属数据库（不填表示通用）")
    add.add_argument("--sql", default=None, help="示例 SQL")
    add.add_argument("--source", default=None, help="来源")

    search = sub.add_parser("search", help="搜索知识")
    search.add_argument("query", help="关键词")
    search.add_argument("--db", default=None)
    search.add_argument("--limit", type=int, default=10)

    list_cmd = sub.add_parser("list", help="列出知识")
    list_cmd.add_argument("--db", default=None)

    delete = sub.add_parser("delete", help="删除知识")
    delete.add_argument("id")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = get_knowledge_store()

    if args.command == "add":
        entry = store.add(
            args.name,
            args.description,
            database_name=args.db,
            sql=args.sql,
            source=args.source,
        )
        print(f"已新增：{entry.id}  {entry.name}")
        return 0

    if args.command == "search":
        entries = store.search(args.query, database_name=args.db, limit=args.limit)
        if not entries:
            print("没有匹配的知识。")
        for entry in entries:
            print("-" * 60)
            print(entry.to_text())
        return 0

    if args.command == "list":
        entries = store.list_all(args.db)
        print(f"共 {len(entries)} 条")
        for entry in entries:
            print(f"{entry.id}  [{entry.database_name or '通用'}]  {entry.name}：{entry.description}")
        return 0

    if args.command == "delete":
        ok = store.delete(args.id)
        print("已删除。" if ok else "未找到该条目。")
        return 0 if ok else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
