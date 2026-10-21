"""SQL 安全守卫：用 sqlglot 把 SQL 解析成语法树（AST）再判断。

思路借鉴 SQLsaber 的 tools/sql_guard：
  1. 默认只读，只允许 SELECT / UNION / EXCEPT / INTERSECT；
  2. 写操作必须显式开启危险模式；
  3. DROP / TRUNCATE / GRANT 等永远拒绝；
  4. UPDATE / DELETE 必须带 WHERE；
  5. 读查询没有 LIMIT 时自动补一个。

和"正则黑名单"相比，AST 能看懂 SQL 的结构，不会因为字符串里出现
delete 就误杀，也不容易被注释、大小写、换行绕过。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

logger = logging.getLogger(__name__)

DEFAULT_DIALECT = "mysql"
DEFAULT_MAX_ROWS = 1000

# 只读语句：这些是"看数据"，可以放行
READ_ONLY_ROOTS = (exp.Select, exp.Union, exp.Except, exp.Intersect)

# 无论如何都禁止的语句（哪怕开了危险模式）
ALWAYS_BLOCKED_NODES = (
    exp.Drop,
    exp.TruncateTable,
    exp.Grant,
    exp.Revoke,
    exp.Set,
    exp.Use,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Kill,
    exp.Transaction,
    exp.Command,
    exp.Copy,
    exp.LoadData,
    exp.Analyze,
    exp.Lock,
)

# 危险模式下才允许的写操作
WRITE_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Replace,
    exp.Create,
    exp.Alter,
    exp.AlterRename,
)

# 危险模式下，CREATE 只允许这三种对象
ALLOWED_CREATE_KINDS = {"TABLE", "VIEW", "INDEX"}


@dataclass
class GuardResult:
    """守卫的判定结果。"""

    allowed: bool
    reason: str | None
    query_type: str
    sql: str
    risk_level: str = "safe"  # safe / write / blocked
    auto_limit_applied: bool = False


def _unwrap(node: exp.Expression) -> exp.Expression:
    """剥掉最外层的括号/子查询包装，拿到真正的语句节点。"""
    while isinstance(node, (exp.Subquery, exp.Paren)) and node.this is not None:
        node = node.this
    return node


def check_sql(
    sql: str,
    *,
    dialect: str = DEFAULT_DIALECT,
    allow_dangerous: bool = False,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> GuardResult:
    """检查一条 SQL，返回是否允许执行以及处理后的 SQL。"""
    if sql is None or not str(sql).strip():
        return GuardResult(False, "SQL 为空。", "empty", "", "blocked")

    text = str(sql).strip()

    # 1) 语法解析
    try:
        statements = [s for s in sqlglot.parse(text, read=dialect) if s is not None]
    except ParseError as exc:
        return GuardResult(
            False, f"SQL 语法解析失败：{exc}", "invalid", text, "blocked"
        )

    if not statements:
        return GuardResult(False, "没有解析到任何 SQL 语句。", "empty", text, "blocked")
    if len(statements) > 1:
        return GuardResult(
            False,
            "一次只允许执行一条 SQL 语句（检测到多条，已拒绝）。",
            "multi",
            text,
            "blocked",
        )

    ast = _unwrap(statements[0])
    query_type = type(ast).__name__.lower()

    # 2) 永远禁止的语句
    if isinstance(ast, ALWAYS_BLOCKED_NODES):
        return GuardResult(
            False,
            f"安全拦截：禁止执行 {query_type.upper()} 操作。",
            query_type,
            text,
            "blocked",
        )

    # 3) 写操作：需要危险模式
    if isinstance(ast, WRITE_NODES):
        if not allow_dangerous:
            return GuardResult(
                False,
                (
                    f"安全拦截：检测到 {query_type.upper()} 写操作。"
                    "默认只允许 SELECT；如确需修改数据，请显式开启危险模式。"
                ),
                query_type,
                text,
                "blocked",
            )

        # UPDATE / DELETE 必须带 WHERE，避免全表误改
        if isinstance(ast, (exp.Update, exp.Delete)):
            if ast.args.get("where") is None:
                return GuardResult(
                    False,
                    "安全拦截：UPDATE / DELETE 必须带 WHERE 条件。",
                    query_type,
                    text,
                    "blocked",
                )

        # CREATE 只允许表 / 视图 / 索引
        if isinstance(ast, exp.Create):
            kind = str(ast.args.get("kind") or "").upper()
            if kind not in ALLOWED_CREATE_KINDS:
                return GuardResult(
                    False,
                    f"安全拦截：只允许 CREATE TABLE / VIEW / INDEX，当前为 {kind or '未知'}。",
                    query_type,
                    text,
                    "blocked",
                )

        return GuardResult(True, None, query_type, text, "write")

    # 4) 只读语句：可选自动补 LIMIT
    if isinstance(ast, READ_ONLY_ROOTS):
        auto_limit = False
        guarded_sql = text
        if max_rows and max_rows > 0:
            has_limit = ast.args.get("limit") is not None or ast.args.get("fetch") is not None
            if not has_limit:
                try:
                    guarded_sql = ast.limit(max_rows).sql(dialect=dialect)
                    auto_limit = True
                except Exception as exc:  # noqa: BLE001 - 补 LIMIT 失败不影响主流程
                    logger.warning("自动补 LIMIT 失败：%s", exc)
        return GuardResult(
            True, None, query_type, guarded_sql, "safe", auto_limit
        )

    # 5) 其它未知类型：一律拒绝（fail-closed）
    return GuardResult(
        False,
        f"安全拦截：不支持或不允许的语句类型 {query_type.upper()}。",
        query_type,
        text,
        "blocked",
    )


def is_read_only(sql: str, dialect: str = DEFAULT_DIALECT) -> bool:
    """快速判断一条 SQL 是不是只读查询。"""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
        if len(statements) != 1:
            return False
        return isinstance(_unwrap(statements[0]), READ_ONLY_ROOTS)
    except ParseError:
        return False
