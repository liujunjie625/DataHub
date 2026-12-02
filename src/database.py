# database.py
import logging
import os
import re
from collections import deque
from urllib.parse import quote_plus
from sqlalchemy import create_engine, inspect, MetaData, text, func
from sqlalchemy.exc import SQLAlchemyError

from src import sql_guard
from src.config import ALLOW_DANGEROUS_SQL, MAX_RESULT_ROWS, QUERY_TIMEOUT_SEC

logger = logging.getLogger(__name__)


# ==================================================================
# Single-database connection
# ==================================================================

class Database:
    """Connection to a single database (MySQL server or a SQLite file)."""

    def __init__(self, host="localhost", port="3306", user="root",
                 password="", database="", name=None,
                 engine="mysql", path=None):
        self.engine_name = (engine or "mysql").strip().lower()
        if self.engine_name not in ("mysql", "sqlite"):
            raise ValueError(f"不支持的数据库引擎: {engine!r}（支持 mysql / sqlite）")
        self.dialect = "sqlite" if self.engine_name == "sqlite" else "mysql"
        self.path = str(path or "")

        if self.engine_name == "sqlite":
            self.database = os.path.basename(self.path)
            self.db_name = name or os.path.splitext(self.database)[0] or self.database
            self.host = ""
            self.port = ""
            self.user = ""
            self.password = ""
        else:
            self.db_name = name or database   # logical alias for the agent
            self.host = host
            self.port = str(port)
            self.user = user
            self.password = password
            self.database = database          # actual MySQL db name

        self.allow_dangerous = ALLOW_DANGEROUS_SQL
        self.max_rows = MAX_RESULT_ROWS
        self.timeout_sec = QUERY_TIMEOUT_SEC
        self.engine = None
        self.metadata = None
        self.connected = False
        self.connect_error = None

        if self.engine_name == "sqlite" and not os.path.isfile(self.path):
            self.connect_error = f"SQLite 文件不存在: {self.path}"
            logger.error("Database [%s] %s", self.db_name, self.connect_error)
            return

        self.engine = self._create_engine()
        self.metadata = MetaData()
        try:
            self.metadata.reflect(bind=self.engine)
            self.connected = True
            logger.info("Database connected: %s (%s)", self.db_name, self.location)
        except SQLAlchemyError as e:
            self.connect_error = str(e)
            logger.error("Database [%s] connection failed: %s", self.db_name, e)

    @property
    def location(self) -> str:
        """人类可读的连接目标（日志与 schema 文本里显示）。"""
        if self.engine_name == "sqlite":
            return f"SQLite 文件 {self.path}"
        return f"MySQL @ {self.host}:{self.port}/{self.database}"

    def _create_engine(self):
        if self.engine_name == "sqlite":
            from pathlib import Path as _P
            posix = _P(self.path).as_posix()
            if "%" in posix:  # URL 里百分号必须转义为 %25
                posix = posix.replace("%", "%25")
            return create_engine(f"sqlite:///{posix}")
        url = (
            f"mysql+pymysql://{self.user}:{quote_plus(self.password)}"
            f"@{self.host}:{self.port}/{self.database}"
            f"?charset=utf8mb4"
        )
        return create_engine(
            url,
            connect_args={
                "connect_timeout": 5,
                "read_timeout": QUERY_TIMEOUT_SEC,
                "write_timeout": QUERY_TIMEOUT_SEC,
            },
            pool_pre_ping=True,
        )

    # ------------------------------------------------------------------
    # 方言适配：别名前缀还原 / 执行超时
    # ------------------------------------------------------------------

    def _strip_alias_prefix(self, sql: str) -> str:
        """执行前把 MultiDatabase 的别名限定还原成裸表名（仅 SQLite）。

        SQLite 跨文件查询依赖 ATTACH（守卫里永远禁止），路由已选定目标
        文件，因此 ``别名`.`表`` / 别名.表 直接去掉即可。
        """
        if self.engine_name != "sqlite":
            return sql
        alias = re.escape(self.db_name)
        return re.sub(rf"`{alias}`\.|\b{alias}\.", "", sql)

    def _arm_sqlite_timeout(self, conn):
        """给 SQLite 连接挂 progress handler 超时（长查询可中断）。

        SQLite 驱动没有 pymysql 那样的 read_timeout；progress handler
        每执行 N 条虚拟机指令回调一次，返回非 0 即中断当前语句。
        """
        if self.engine_name != "sqlite":
            return None
        import time as _time
        raw = conn.connection.dbapi_connection
        deadline = _time.monotonic() + max(1, int(self.timeout_sec or 30))

        def _handler():
            return 1 if _time.monotonic() > deadline else 0

        raw.set_progress_handler(_handler, 2000)
        return raw

    @staticmethod
    def _disarm_sqlite_timeout(raw):
        if raw is not None:
            try:
                raw.set_progress_handler(None, 0)
            except Exception:  # noqa: BLE001 - 解除失败不应影响主流程
                pass

    def close(self) -> None:
        """释放当前数据库的连接池。

        重连数据库时旧实例如果一直不释放，会留下无用的连接池；
        关闭后 ``connected`` 置为 False，避免被误认为仍可用。
        """
        if self.engine is None:
            self.connected = False
            return
        try:
            self.engine.dispose()
        except Exception as exc:  # noqa: BLE001 - 关闭失败不应阻塞重连
            logger.warning("关闭数据库连接池失败（%s）：%s", self.db_name, exc)
        self.connected = False

    # ==================================================================
    # Schema Methods
    # ==================================================================

    def get_schema_with_values(self, max_samples=10):
        """Get full schema with sample values and value ranges."""
        if not self.connected:
            return f"Database not connected: {self.connect_error}"
        inspector = inspect(self.engine)
        schema_text = ""
        for table_name in inspector.get_table_names():
            columns = inspector.get_columns(table_name)
            col_defs = ", ".join([f"{col['name']} ({col['type']})" for col in columns])

            # Foreign keys
            fks = inspector.get_foreign_keys(table_name)
            fk_text = ""
            if fks:
                fk_text = ", FOREIGN KEYS: " + ", ".join(
                    [f"{fk['constrained_columns']} -> {fk['referred_table']}.{fk['referred_columns']}" for fk in fks]
                )

            schema_text += f"\nTable {table_name}: {col_defs}{fk_text}\n"

            # Sample values + value ranges for each column
            for col in columns:
                col_name = col['name']
                col_type = str(col['type']).upper()
                try:
                    with self.engine.connect() as conn:
                        # Text columns: distinct samples
                        if any(t in col_type for t in ['VARCHAR', 'CHAR', 'TEXT', 'ENUM']):
                            result = conn.execute(
                                text(f"SELECT DISTINCT `{col_name}` FROM `{table_name}` WHERE `{col_name}` IS NOT NULL LIMIT {max_samples}")
                            )
                            values = [str(row[0]) for row in result.fetchall()]
                            if values:
                                schema_text += f"  {col_name} samples: {', '.join(values[:8])}\n"

                        # Numeric columns: min/max range
                        elif any(t in col_type for t in ['INT', 'DECIMAL', 'FLOAT', 'DOUBLE', 'TINYINT', 'BIGINT', 'REAL', 'NUMERIC']):
                            if col_name.endswith('_id'):
                                continue  # skip ID columns
                            result = conn.execute(
                                text(f"SELECT MIN(`{col_name}`), MAX(`{col_name}`), AVG(`{col_name}`) FROM `{table_name}` WHERE `{col_name}` IS NOT NULL")
                            )
                            row = result.fetchone()
                            if row and row[0] is not None:
                                schema_text += f"  {col_name} range: [{row[0]}, {row[1]}], avg={row[2]:.2f}\n"

                        # DateTime columns: range
                        elif 'DATETIME' in col_type or 'DATE' in col_type:
                            result = conn.execute(
                                text(f"SELECT MIN(`{col_name}`), MAX(`{col_name}`) FROM `{table_name}` WHERE `{col_name}` IS NOT NULL")
                            )
                            row = result.fetchone()
                            if row and row[0] is not None:
                                schema_text += f"  {col_name} range: {row[0]} ~ {row[1]}\n"
                except Exception:
                    pass
        return schema_text

    def get_table_names(self):
        inspector = inspect(self.engine)
        return inspector.get_table_names()

    def get_columns(self, table_name):
        inspector = inspect(self.engine)
        return inspector.get_columns(table_name)

    # ==================================================================
    # Value Linking: find DB values matching user keywords
    # ==================================================================

    def search_values(self, keyword, max_results=10):
        """Search across all text columns for a keyword.
        Returns list of {table, column, value, count}.
        Used for Value Linking - mapping NL entities to DB values."""
        if not self.connected:
            return []
        inspector = inspect(self.engine)
        results = []
        for table_name in inspector.get_table_names():
            columns = inspector.get_columns(table_name)
            for col in columns:
                col_type = str(col['type']).upper()
                if any(t in col_type for t in ['VARCHAR', 'CHAR', 'TEXT', 'ENUM']):
                    col_name = col['name']
                    try:
                        with self.engine.connect() as conn:
                            query = text(
                                f"SELECT `{col_name}`, COUNT(*) as cnt "
                                f"FROM `{table_name}` "
                                f"WHERE `{col_name}` LIKE :kw "
                                f"GROUP BY `{col_name}` "
                                f"ORDER BY cnt DESC LIMIT {max_results}"
                            )
                            result = conn.execute(query, {"kw": f"%{keyword}%"})
                            for row in result:
                                if row[0] is not None:
                                    results.append({
                                        "table": table_name,
                                        "column": col_name,
                                        "value": str(row[0]),
                                        "count": row[1]
                                    })
                    except Exception:
                        pass
        return results[:max_results]

    def get_enum_values(self, table_name, column_name):
        """Get all distinct values for an ENUM or low-cardinality column."""
        if not self.connected:
            return []
        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(f"SELECT DISTINCT `{column_name}` FROM `{table_name}` WHERE `{column_name}` IS NOT NULL")
                )
                return [str(row[0]) for row in result.fetchall()]
        except Exception:
            return []

    # ==================================================================
    # SQL Execution
    # ==================================================================

    @staticmethod
    def _split_statements(sql):
        return [s.strip() for s in sql.split(';') if s.strip()]

    
    # ==================================================================
    # SQL Safety Firewall
    # ==================================================================

    DANGEROUS_KEYWORDS = [
        'DELETE', 'DROP', 'ALTER', 'TRUNCATE', 'CREATE', 'GRANT',
        'REVOKE', 'RENAME', 'REPLACE',
    ]

    SAFE_DML = ['INSERT', 'UPDATE']  # allowed with warning

    def check_sql_safety(self, sql):
        """用 AST 守卫检查 SQL（保留旧的 (is_safe, message) 接口）。"""
        guard = sql_guard.check_sql(
            sql, dialect=self.dialect,
            allow_dangerous=self.allow_dangerous, max_rows=self.max_rows,
        )
        if not guard.allowed:
            return False, guard.reason
        if guard.risk_level == "write":
            return True, "警告：检测到写操作（危险模式已开启）。"
        return True, None

    def execute_sql(self, sql):
        sql = self._strip_alias_prefix(sql)
        # --- AST 安全守卫（默认只读 + 自动补 LIMIT）---
        guard = sql_guard.check_sql(
            sql, dialect=self.dialect,
            allow_dangerous=self.allow_dangerous, max_rows=self.max_rows,
        )
        if not guard.allowed:
            logger.warning("SQL BLOCKED: %s", guard.reason)
            return {"success": False, "error": guard.reason, "blocked": True}
        safe_sql = guard.sql

        try:
            with self.engine.connect() as conn:
                raw = self._arm_sqlite_timeout(conn)
                try:
                    statements = self._split_statements(safe_sql)
                    all_rows, all_columns = [], []
                    for stmt in statements:
                        result = conn.execute(text(stmt))
                        if result.returns_rows:
                            rows = result.fetchall()
                            all_rows.extend(rows)
                            if not all_columns:
                                all_columns = list(result.keys())
                    conn.commit()
                finally:
                    self._disarm_sqlite_timeout(raw)
                result = {"success": True}
                if all_rows:
                    result["rows"] = all_rows
                    result["columns"] = all_columns
                else:
                    result["message"] = "Query executed successfully."
                result["applied_sql"] = safe_sql
                if guard.auto_limit_applied:
                    result["auto_limit_applied"] = True
                if guard.risk_level == "write":
                    result["warning"] = "已执行写操作（危险模式已开启）。"
                return result
        except SQLAlchemyError as e:
            msg = str(e)
            if self.engine_name == "sqlite" and "interrupted" in msg:
                msg = f"查询执行超时（超过 {self.timeout_sec} 秒）被中断：{msg}"
            logger.error(f"SQL execution error: {msg}")
            return {"success": False, "error": msg}

    def test_sql(self, sql):
        """Test SQL in transaction, auto-rollback."""
        sql = self._strip_alias_prefix(sql)
        guard = sql_guard.check_sql(
            sql, dialect=self.dialect,
            allow_dangerous=self.allow_dangerous, max_rows=self.max_rows,
        )
        if not guard.allowed:
            return False, guard.reason
        try:
            with self.engine.connect() as conn:
                trans = conn.begin()
                try:
                    for stmt in self._split_statements(guard.sql):
                        conn.execute(text(stmt))
                    trans.rollback()
                    return True, None
                except Exception as e:
                    trans.rollback()
                    return False, str(e)
        except Exception as e:
            return False, str(e)

    def validate_sql_syntax(self, sql):
        """Validate SQL syntax using EXPLAIN."""
        sql = self._strip_alias_prefix(sql)
        guard = sql_guard.check_sql(
            sql, dialect=self.dialect,
            allow_dangerous=self.allow_dangerous, max_rows=self.max_rows,
        )
        if not guard.allowed:
            return False, guard.reason
        try:
            with self.engine.connect() as conn:
                for stmt in self._split_statements(guard.sql):
                    conn.execute(text(f"EXPLAIN {stmt}"))
            return True, None
        except SQLAlchemyError as e:
            return False, str(e)

    # ==================================================================
    # Result Quality Check (for self-correction)
    # ==================================================================

    def check_result_quality(self, sql, rows, columns):
        """Analyze query results for potential issues.
        Returns dict with quality assessment and suggestions."""
        issues = []
        suggestions = []

        # Check 1: Empty result set
        if not rows:
            issues.append("Query returned 0 rows.")
            suggestions.append("Check if WHERE conditions are too restrictive or if column values match the query intent.")

        # Check 2: Too many rows (> 1000)
        if rows and len(rows) > 1000:
            issues.append(f"Result set is very large ({len(rows)} rows).")
            suggestions.append("Consider adding LIMIT or more specific WHERE conditions.")

        # Check 3: All NULL columns
        if rows and columns:
            null_cols = []
            for col in columns:
                if all(row[columns.index(col)] is None for row in rows):
                    null_cols.append(col)
            if null_cols:
                issues.append(f"Columns with all NULL values: {', '.join(null_cols)}.")

        # Check 4: Check if SQL is a SELECT
        sql_upper = sql.strip().upper()
        if not sql_upper.startswith('SELECT'):
            issues.append("Non-SELECT statement; verify intent (INSERT/UPDATE/DELETE have side effects).")

        quality = "good" if not issues else "needs_review"
        return {
            "quality": quality,
            "row_count": len(rows) if rows else 0,
            "issues": issues,
            "suggestions": suggestions,
        }


    # ==================================================================
    # Foreign Key Graph — for wide-table construction
    # ==================================================================

    def get_foreign_key_graph(self) -> dict:
        """Build a directed graph of FK relationships for this database.

        Returns:
            {
                "table_a": [
                    {"from_col": "customer_id", "to_table": "customers", "to_col": "id"},
                    ...
                ],
                ...
            }
        """
        if not self.connected:
            return {}
        inspector = inspect(self.engine)
        graph = {}
        for table_name in inspector.get_table_names():
            fks = inspector.get_foreign_keys(table_name)
            edges = []
            for fk in fks:
                constrained = fk.get("constrained_columns", [])
                referred = fk.get("referred_columns", [])
                referred_table = fk.get("referred_table", "")
                for i, col in enumerate(constrained):
                    ref_col = referred[i] if i < len(referred) else "id"
                    edges.append({
                        "from_col": col,
                        "to_table": referred_table,
                        "to_col": ref_col,
                    })
            graph[table_name] = edges
        return graph

    def discover_related_tables(self, center_table: str, max_depth: int = 2) -> dict:
        """BFS traversal of FK graph to find tables related to *center_table*.

        Args:
            center_table: The table to start from.
            max_depth: Maximum depth of FK traversal (1-3 recommended).

        Returns:
            {
                "center_table": str,
                "relations": [
                    {
                        "from_table": str,
                        "from_col": str,
                        "to_table": str,
                        "to_col": str,
                        "depth": int,
                        "direction": "fk" | "reverse_fk",
                    },
                    ...
                ],
                "related_tables": [str, ...],   # all tables in the subgraph
                "join_path": str,                 # human-readable join path
            }
        """
        if not self.connected:
            return {"center_table": center_table, "relations": [], "related_tables": [], "join_path": "数据库未连接"}
        import json as _json
        fk_graph = self.get_foreign_key_graph()
        if not fk_graph:
            return {
                "center_table": center_table,
                "relations": [],
                "related_tables": [center_table] if center_table in self.get_table_names() else [],
                "join_path": "（该数据库未定义外键关系，请手动指定关联字段）",
            }

        # Verify center_table exists
        all_tables = set(fk_graph.keys())
        if center_table not in all_tables:
            return {
                "center_table": center_table,
                "relations": [],
                "related_tables": [],
                "join_path": f"表 '{center_table}' 不存在。可用表: {sorted(all_tables)}",
            }

        visited = {center_table}
        queue = deque([(center_table, 0)])
        relations = []

        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue

            # Outgoing FKs: current -> other
            for edge in fk_graph.get(current, []):
                ref_table = edge["to_table"]
                if ref_table not in visited and ref_table in all_tables:
                    visited.add(ref_table)
                    queue.append((ref_table, depth + 1))
                    relations.append({
                        "from_table": current,
                        "from_col": edge["from_col"],
                        "to_table": ref_table,
                        "to_col": edge["to_col"],
                        "depth": depth + 1,
                        "direction": "fk",
                    })

            # Incoming FKs: other -> current (reverse lookup)
            for other_table, edges in fk_graph.items():
                if other_table == current or other_table not in all_tables:
                    continue
                for edge in edges:
                    if edge["to_table"] == current and other_table not in visited:
                        visited.add(other_table)
                        queue.append((other_table, depth + 1))
                        relations.append({
                            "from_table": other_table,
                            "from_col": edge["from_col"],
                            "to_table": current,
                            "to_col": edge["to_col"],
                            "depth": depth + 1,
                            "direction": "reverse_fk",
                        })

        # Build human-readable join path
        join_lines = [f"中心表: {center_table}"]
        for r in relations:
            arrow = "→" if r["direction"] == "fk" else "←"
            join_lines.append(
                f"  {r['from_table']}.{r['from_col']} {arrow} {r['to_table']}.{r['to_col']}  (深度 {r['depth']})"
            )

        return {
            "center_table": center_table,
            "relations": relations,
            "related_tables": sorted(visited),
            "join_path": "\n".join(join_lines),
        }

    def build_wide_table_query(self, center_table: str, max_depth: int = 2,
                                include_columns: list | None = None,
                                exclude_columns: list | None = None) -> dict:
        """Generate a JOIN query that creates a wide/flat table centered on *center_table*.

        Args:
            center_table: The central table for the wide view.
            max_depth: How many FK levels to traverse (1-3).
            include_columns: If provided, only include these columns (qualified as table.col).
            exclude_columns: Columns to exclude (qualified as table.col).  Useful for
                             skipping *_id FK columns or sensitive fields.

        Returns:
            {
                "sql": str,              # the generated SELECT ... LEFT JOIN ... query
                "center_table": str,
                "table_count": int,
                "total_columns": int,
                "columns_by_table": {table: [col, ...]},
                "join_chain": str,        # description of the joins
            }
        """
        if not self.connected:
            return {"error": "数据库未连接", "sql": "", "center_table": center_table}

        inspector = inspect(self.engine)
        all_table_names = set(inspector.get_table_names())
        if center_table not in all_table_names:
            return {
                "error": f"中心表 '{center_table}' 不存在。可用表: {sorted(all_table_names)}",
                "sql": "",
                "center_table": center_table,
            }

        # Discover related tables
        discovery = self.discover_related_tables(center_table, max_depth)
        related = discovery.get("related_tables", [center_table])

        # Build a set of tables actually reachable
        reachable = set(related)

        # Collect columns for each table
        columns_by_table = {}
        for tbl in sorted(reachable):
            cols_info = inspector.get_columns(tbl)
            col_names = [c["name"] for c in cols_info]
            # Apply include/exclude filters
            filtered = []
            for cn in col_names:
                qualified = f"{tbl}.{cn}"
                if exclude_columns and (cn in exclude_columns or qualified in exclude_columns):
                    continue
                if include_columns and qualified not in include_columns:
                    continue
                filtered.append(cn)
            columns_by_table[tbl] = filtered

        # Build the FROM/JOIN chain — start with center_table, then add others
        center_cols = columns_by_table.get(center_table, [])
        select_parts = [f"  `{center_table}`.`{c}` AS `{center_table}_{c}`" for c in center_cols]

        join_clauses = []
        joined = {center_table}
        join_chain_desc = []

        # BFS order: relations closest to center_table first
        for r in discovery.get("relations", []):
            from_t, to_t = r["from_table"], r["to_table"]
            # Determine which table to join
            if from_t in joined and to_t not in joined:
                join_table = to_t
                join_clause = (
                    f"LEFT JOIN `{join_table}` "
                    f"ON `{from_t}`.`{r['from_col']}` = `{to_t}`.`{r['to_col']}`"
                )
                join_clauses.append(join_clause)
                joined.add(join_table)
                join_chain_desc.append(
                    f"{from_t} ──({r['from_col']})──▶ {to_t}"
                )
                # Add columns
                for c in columns_by_table.get(join_table, []):
                    select_parts.append(f"  `{join_table}`.`{c}` AS `{join_table}_{c}`")
            elif to_t in joined and from_t not in joined:
                join_table = from_t
                join_clause = (
                    f"LEFT JOIN `{join_table}` "
                    f"ON `{join_table}`.`{r['from_col']}` = `{to_t}`.`{r['to_col']}`"
                )
                join_clauses.append(join_clause)
                joined.add(join_table)
                join_chain_desc.append(
                    f"{join_table} ──({r['from_col']})──▶ {to_t}"
                )
                # Add columns
                for c in columns_by_table.get(join_table, []):
                    select_parts.append(f"  `{join_table}`.`{c}` AS `{join_table}_{c}`")

        # Handle tables that were discovered but not yet joined (fallback)
        for tbl in sorted(reachable - joined):
            join_clauses.append(f"-- 表 {tbl} 无法通过 FK 路径自动关联，已省略")
            join_chain_desc.append(f"⚠ 表 {tbl} 无直接 FK 路径，跳过")

        if not join_clauses:
            # Only the center table — simple SELECT
            select_str = ",\n".join(select_parts)
            sql = f"SELECT\n{select_str}\nFROM `{center_table}`\nLIMIT 100"
        else:
            select_str = ",\n".join(select_parts)
            join_str = "\n".join(join_clauses)
            sql = (
                f"SELECT\n{select_str}\n"
                f"FROM `{center_table}`\n"
                f"{join_str}\n"
                f"LIMIT 100"
            )

        total_cols = sum(len(v) for v in columns_by_table.values())

        return {
            "sql": sql,
            "center_table": center_table,
            "table_count": len(joined),
            "total_columns": total_cols,
            "columns_by_table": columns_by_table,
            "join_chain": "\n".join(join_chain_desc) if join_chain_desc else "（单表，无需关联）",
            "related_tables": sorted(joined),
        }


# ==================================================================
# Multi-database manager
# ==================================================================

class MultiDatabase:
    """Manages multiple :class:`Database` connections simultaneously.

    Exposes the same core API as ``Database`` (schema, value search,
    SQL execution, safety checks) so that tools and agents can treat
    it as a drop-in replacement.  Methods that aggregate across
    databases (schema, value search) prefix table names with the
    database alias so the LLM can generate fully-qualified SQL
    (``database.table``) when needed.

    Instantiate with a list of config dicts (see
    :func:`src.config.get_database_configs`)::

        from src.config import DATABASES
        mdb = MultiDatabase(DATABASES)
    """

    def __init__(self, configs=None):
        self.databases = {}   # alias -> Database
        self._db_list = []    # ordered list of Database instances
        self.connected = False
        self.connect_error = None

        if configs is None:
            # Backward-compatible fallback: use defaults from config
            from src.config import DATABASES as _defaults
            configs = _defaults

        if not configs:
            logger.warning("MultiDatabase: no database configs provided. "
                           "Use the GUI connection dialog or set env vars "
                           "(DATABASES / MYSQL_DATABASES / MYSQL_DATABASE).")

        for cfg in configs:
            engine_name = str(cfg.get("engine", "mysql") or "mysql").lower()
            if engine_name == "sqlite":
                db = Database(engine="sqlite", path=cfg.get("path", ""),
                              name=cfg.get("name") or None)
            else:
                db = Database(
                    host=cfg.get("host", "localhost"),
                    port=cfg.get("port", "3306"),
                    user=cfg.get("user", "root"),
                    password=cfg.get("password", ""),
                    database=cfg.get("database", ""),
                    name=cfg.get("name", cfg.get("database", "")),
                    engine="mysql",
                )
            alias, bump = db.db_name, 2
            while alias in self.databases:  # 别名撞车时自动加后缀
                alias, bump = f"{db.db_name}_{bump}", bump + 1
            db.db_name = alias
            self.databases[alias] = db
            self._db_list.append(db)

        self.connected = any(db.connected for db in self._db_list)
        if not self.connected:
            errors = [
                f"{db.db_name}: {db.connect_error}"
                for db in self._db_list if db.connect_error
            ]
            self.connect_error = "; ".join(errors) if errors else "No databases configured."

        if self.connected:
            logger.info("MultiDatabase: %d/%d database(s) connected.",
                        sum(1 for d in self._db_list if d.connected),
                        len(self._db_list))

    def close(self) -> None:
        """关闭所有底层数据库连接池。重连时由 GUI 调用。"""
        for db in self._db_list:
            db.close()
        self.databases.clear()
        self._db_list.clear()
        self.connected = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def default_db(self) -> Database | None:
        """Return the *first* connected database (convenience fallback)."""
        for db in self._db_list:
            if db.connected:
                return db
        return None

    def get_database(self, name: str) -> Database | None:
        """Look up a single :class:`Database` by its logical alias."""
        return self.databases.get(name)

    def _parse_table_ref(self, table_ref: str) -> tuple[str | None, str]:
        """Split ``db.table`` → (db_alias, table_name)."""
        if "." in table_ref:
            parts = table_ref.split(".", 1)
            if parts[0] in self.databases:
                return parts[0], parts[1]
        return None, table_ref

    def _infer_database(self, sql: str) -> Database | None:
        """Guess which database a SQL statement targets by scanning for
        ``database.table`` references."""
        matches = re.findall(
            r'(?:FROM|JOIN|INTO|UPDATE|TABLE|INSERT\s+INTO)\s+`?(\w+)`?\.',
            sql, re.IGNORECASE
        )
        if matches:
            for name in matches:
                db = self.databases.get(name)
                if db and db.connected:
                    return db
        return None

    # ------------------------------------------------------------------
    # 运行时按需挂载（免 .env 预配置）
    # ------------------------------------------------------------------

    def attach_sqlite(self, path: str, name: str | None = None) -> dict:
        """用户现场给出 SQLite 路径时挂载它（幂等：重复挂载返回既有别名）。"""
        import os as _os
        p = str(path or "").strip().strip('"').strip("'")
        if not p:
            return {"success": False, "error": "请提供 SQLite 文件路径"}
        if not _os.path.isfile(p):
            return {"success": False, "error": f"文件不存在：{p}（请给 .sqlite/.db 文件的完整路径）"}
        for db in self._db_list:
            if db.engine_name == "sqlite" and \
                    _os.path.normcase(str(db.path)) == _os.path.normcase(p):
                return {"success": True, "already_attached": True, "name": db.db_name,
                        "tables": db.get_table_names() if db.connected else []}
        db = Database(engine="sqlite", path=p, name=name or None)
        if not db.connected:
            return {"success": False,
                    "error": f"挂载失败：{db.connect_error or '无法打开该文件（可能不是 SQLite 数据库）'}"}
        self._db_list.append(db)
        self.databases[db.db_name] = db
        self.connected = any(d.connected for d in self._db_list)
        return {"success": True, "name": db.db_name,
                "tables": db.get_table_names(),
                "hint": "已挂载，可直接 list_tables/introspect_schema/execute_sql 查询这个库"}

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_databases(self) -> list[dict]:
        """Return summary of all configured databases."""
        return [
            {
                "name": db.db_name,
                "database": db.database,
                "host": db.host,
                "port": db.port,
                "connected": db.connected,
                "engine": db.engine_name,
                "path": db.path,
                "tables": db.get_table_names() if db.connected else [],
                "error": db.connect_error if not db.connected else None,
            }
            for db in self._db_list
        ]

    # ------------------------------------------------------------------
    # Schema (aggregated)
    # ------------------------------------------------------------------

    def get_schema_with_values(self, max_samples=10) -> str:
        """Return schema from **all** databases, with ``database.`` prefix
        on every table reference."""
        parts = []
        multi = sum(1 for d in self._db_list if d.connected) > 1
        for db in self._db_list:
            if not db.connected:
                continue
            schema = db.get_schema_with_values(max_samples)
            if multi:
                # 多库才需要 ``库别名.表`` 限定；单库（如评测挂的单个
                # SQLite 文件）加前缀反而会诱导模型写出 MySQL 风格 SQL
                schema = self._prefix_table_refs(schema, db.db_name)
            parts.append(f"\n{'='*60}\n--- Database: {db.db_name} ({db.location})\n"
                         f"{'='*60}\n{schema}")
        return "\n".join(parts) if parts else "No connected databases."

    @staticmethod
    def _prefix_table_refs(schema_text: str, db_name: str) -> str:
        """Rewrite ``Table foo:`` → ``Table db.foo:`` in schema text."""
        return re.sub(r'(?m)^Table (\w+):', f'Table {db_name}.\\1:', schema_text)

    # ------------------------------------------------------------------
    # Table / column listing (aggregated)
    # ------------------------------------------------------------------

    def get_table_names(self) -> list[str]:
        """Return all tables across all databases.

        多库时返回 ``db.table``（供路由）；单库时返回裸表名，避免模型
        在 SQLite 上学出 ``库名.表名`` 这种跑不了的写法。
        """
        multi = sum(1 for d in self._db_list if d.connected) > 1
        result = []
        for db in self._db_list:
            if db.connected:
                for t in db.get_table_names():
                    result.append(f"{db.db_name}.{t}" if multi else t)
        return result

    def get_columns(self, table_ref: str) -> list[dict]:
        """Return column metadata for *table_ref*.

        *table_ref* may be ``db.table`` (preferred) or bare ``table``
        (searched across all databases; first match wins).
        """
        db_alias, table_name = self._parse_table_ref(table_ref)
        if db_alias:
            db = self.databases.get(db_alias)
            if db and db.connected:
                return db.get_columns(table_name)
            return []
        # Bare name — search all databases
        for db in self._db_list:
            if not db.connected:
                continue
            try:
                inspector = inspect(db.engine)
                if table_name in inspector.get_table_names():
                    return db.get_columns(table_name)
            except Exception:
                continue
        return []

    # ------------------------------------------------------------------
    # Value linking (aggregated)
    # ------------------------------------------------------------------

    def search_values(self, keyword: str, max_results=10) -> list[dict]:
        """Search across **all** connected databases."""
        all_results = []
        for db in self._db_list:
            if not db.connected:
                continue
            for r in db.search_values(keyword, max_results):
                r["database"] = db.db_name
                all_results.append(r)
        return all_results[:max_results]

    def get_enum_values(self, table_ref: str, column_name: str) -> list[str]:
        """Get distinct values for a column, resolving ``db.table`` refs."""
        db_alias, table_name = self._parse_table_ref(table_ref)
        if db_alias:
            db = self.databases.get(db_alias)
            return db.get_enum_values(table_name, column_name) if db else []
        # Bare name — try each database
        for db in self._db_list:
            if not db.connected:
                continue
            vals = db.get_enum_values(table_ref, column_name)
            if vals:
                return vals
        return []

    # ------------------------------------------------------------------
    # SQL execution (routed)
    # ------------------------------------------------------------------

    def execute_sql(self, sql: str) -> dict:
        """Execute SQL, routing to the database inferred from table
        references, falling back to :attr:`default_db`."""
        target = self._infer_database(sql) or self.default_db
        if target is None:
            return {"success": False, "error": "No connected database available."}
        return target.execute_sql(sql)

    def test_sql(self, sql: str) -> tuple[bool, str | None]:
        """Test SQL in a rolled-back transaction."""
        target = self._infer_database(sql) or self.default_db
        if target is None:
            return False, "No connected database available."
        return target.test_sql(sql)

    def validate_sql_syntax(self, sql: str) -> tuple[bool, str | None]:
        """Validate SQL syntax via EXPLAIN."""
        target = self._infer_database(sql) or self.default_db
        if target is None:
            return False, "No connected database available."
        return target.validate_sql_syntax(sql)

    def check_result_quality(self, sql: str, rows: list, columns: list) -> dict:
        """Delegate quality check to the default database."""
        if self.default_db is None:
            return {
                "quality": "needs_review", "row_count": 0,
                "issues": ["No database connection."],
                "suggestions": ["Reconnect to a database first."],
            }
        return self.default_db.check_result_quality(sql, rows, columns)

    # ------------------------------------------------------------------
    # Safety (delegated to default db — same rules apply everywhere)
    # ------------------------------------------------------------------

    def check_sql_safety(self, sql: str) -> tuple[bool, str | None]:
        """Forward safety check.  Rules are identical across databases."""
        if self.default_db is None:
            return False, "No connected database."
        return self.default_db.check_sql_safety(sql)

    DANGEROUS_KEYWORDS = Database.DANGEROUS_KEYWORDS
    SAFE_DML = Database.SAFE_DML

    # ------------------------------------------------------------------
    # Foreign Key Graph & Wide Table (Multi-DB aware)
    # ------------------------------------------------------------------

    def get_foreign_key_graph(self, database: str | None = None) -> dict:
        """Build a FK graph for a specific database or all databases.

        When *database* is None, returns the graph for the default database.
        """
        if database:
            db = self.databases.get(database)
            if db and db.connected:
                return db.get_foreign_key_graph()
            return {}
        if self.default_db:
            return self.default_db.get_foreign_key_graph()
        return {}

    def discover_related_tables(self, table_ref: str, max_depth: int = 2) -> dict:
        """Discover tables related to *table_ref* via FK relationships.

        *table_ref* may be ``db.table`` (preferred) or bare ``table``
        (searched across all databases).
        """
        db_alias, table_name = self._parse_table_ref(table_ref)
        if db_alias:
            db = self.databases.get(db_alias)
            if db and db.connected:
                result = db.discover_related_tables(table_name, max_depth)
                result["database"] = db_alias
                return result
            return {"center_table": table_ref, "relations": [], "related_tables": [], "join_path": f"数据库 '{db_alias}' 未连接"}
        # Bare table name — search all databases
        for db in self._db_list:
            if not db.connected:
                continue
            if table_name in db.get_table_names():
                result = db.discover_related_tables(table_name, max_depth)
                result["database"] = db.db_name
                return result
        return {
            "center_table": table_ref,
            "relations": [],
            "related_tables": [],
            "join_path": f"表 '{table_ref}' 在所有数据库中均未找到",
        }

    def build_wide_table_query(self, table_ref: str, max_depth: int = 2,
                                include_columns: list | None = None,
                                exclude_columns: list | None = None) -> dict:
        """Generate a wide-table JOIN query centered on *table_ref*.

        *table_ref* may be ``db.table`` or bare ``table``.  FK
        relationships only work within the same database, so the
        result is scoped to whichever database owns the center table.
        """
        db_alias, table_name = self._parse_table_ref(table_ref)
        if db_alias:
            db = self.databases.get(db_alias)
            if db and db.connected:
                result = db.build_wide_table_query(table_name, max_depth, include_columns, exclude_columns)
                # Qualify table names in the result SQL with the database prefix
                if result.get("sql"):
                    result["sql"] = self._prefix_sql_tables(result["sql"], db_alias)
                result["database"] = db_alias
                return result
            return {"error": f"数据库 '{db_alias}' 未连接", "sql": "", "center_table": table_ref}

        # Bare name — search for the table across all databases
        for db in self._db_list:
            if not db.connected:
                continue
            if table_name in db.get_table_names():
                result = db.build_wide_table_query(table_name, max_depth, include_columns, exclude_columns)
                if result.get("sql"):
                    result["sql"] = self._prefix_sql_tables(result["sql"], db.db_name)
                result["database"] = db.db_name
                return result

        return {
            "error": f"表 '{table_ref}' 在所有数据库中均未找到",
            "sql": "",
            "center_table": table_ref,
        }

    @staticmethod
    def _prefix_sql_tables(sql: str, db_name: str) -> str:
        """Rewrite bare table references in SQL to db-qualified form.

        Only touches table names that appear after FROM, JOIN, or
        that are NOT already qualified with a database prefix.
        """
        import re as _re
        keywords = r'(?:FROM|JOIN|INTO|UPDATE|TABLE|INSERT\s+INTO)'
        # Add database prefix to table names in FROM/JOIN clauses
        pattern = _re.compile(
            rf'({keywords})\s+`?(?!{_re.escape(db_name)}\.)(\w+)`?',
            _re.IGNORECASE
        )
        return pattern.sub(rf'\1 `{db_name}`.`\2`', sql)

    # ------------------------------------------------------------------
    # Factory: discover + connect to all databases on a server
    # ------------------------------------------------------------------

    @staticmethod
    def discover_databases(host: str, port: str | int, user: str,
                           password: str) -> list[str]:
        """Connect to a MySQL **server** (no specific database) and return
        every database name visible to *user*.

        Databases named ``information_schema``, ``mysql``,
        ``performance_schema``, and ``sys`` are filtered out by default
        (they are MySQL internals).

        Returns a plain list of database name strings.
        """
        url = (
            f"mysql+pymysql://{user}:{quote_plus(password)}"
            f"@{host}:{port}?charset=utf8mb4"
        )
        engine = create_engine(url, connect_args={"connect_timeout": 5})
        try:
            with engine.connect() as conn:
                result = conn.execute(text("SHOW DATABASES"))
                all_dbs = [row[0] for row in result.fetchall()]
        finally:
            engine.dispose()

        # Filter out MySQL system databases
        skip = {"information_schema", "mysql", "performance_schema", "sys"}
        user_dbs = [db for db in all_dbs if db not in skip]
        logger.info("Discovered %d user database(s) on %s:%s: %s",
                    len(user_dbs), host, port, user_dbs)
        return user_dbs

    @classmethod
    def from_server(cls, host: str, port: str | int, user: str,
                    password: str, databases: list[str] | None = None):
        """One-shot factory: discover databases on *host*, then connect to
        all of them (or only those in *databases* if given).

        Returns a ready-to-use :class:`MultiDatabase` instance.
        """
        if databases is None:
            databases = cls.discover_databases(host, port, user, password)

        if not databases:
            logger.warning("No user databases found on %s:%s.", host, port)

        configs = [
            {
                "name": db_name,
                "host": host,
                "port": str(port),
                "user": user,
                "password": password,
                "database": db_name,
            }
            for db_name in databases
        ]
        return cls(configs)
