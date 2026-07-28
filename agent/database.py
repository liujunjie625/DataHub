# database.py
import logging
import re
from urllib.parse import quote_plus
from sqlalchemy import create_engine, inspect, MetaData, text, func
from sqlalchemy.exc import SQLAlchemyError
from agent.config import MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE

logger = logging.getLogger(__name__)

class Database:
    def __init__(self):
        self.engine = self._create_engine()
        self.metadata = MetaData()
        self.connected = False
        self.connect_error = None
        try:
            self.metadata.reflect(bind=self.engine)
            self.connected = True
            logger.info("Database connected: MySQL")
        except SQLAlchemyError as e:
            self.connect_error = str(e)
            logger.error(f"Database connection failed: {e}")

    def _create_engine(self):
        url = (
            f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
            f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
            f"?charset=utf8mb4"
        )
        return create_engine(url)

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
                        elif any(t in col_type for t in ['INT', 'DECIMAL', 'FLOAT', 'DOUBLE', 'TINYINT', 'BIGINT']):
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
        """Check if SQL contains dangerous operations.
        Returns (is_safe, warning_message)."""
        sql_upper = sql.strip().upper()

        for kw in self.DANGEROUS_KEYWORDS:
            # Match as whole word at start or after whitespace/semicolon
            if re.search(r'(?:^|\s|;)\s*' + kw + r'\s', sql_upper):
                return False, f"安全拦截：禁止执行 {kw} 操作。仅允许 SELECT 查询。如需修改数据，请联系管理员。"

        for kw in self.SAFE_DML:
            if re.search(r'(?:^|\s|;)\s*' + kw + r'\s', sql_upper):
                return True, (
                    f"警告：检测到 {kw} 操作。仅允许 SELECT 查询。"
                    f"如需写入数据，请确认后手动执行。"
                )

        return True, None
    def execute_sql(self, sql):
        # --- SAFETY CHECK ---
        is_safe, warning = self.check_sql_safety(sql)
        if not is_safe:
            logger.warning("SQL BLOCKED: %s", warning)
            return {"success": False, "error": warning, "blocked": True}

        try:
            with self.engine.connect() as conn:
                statements = self._split_statements(sql)
                all_rows, all_columns = [], []
                for stmt in statements:
                    result = conn.execute(text(stmt))
                    if result.returns_rows:
                        rows = result.fetchall()
                        all_rows.extend(rows)
                        if not all_columns:
                            all_columns = list(result.keys())
                conn.commit()
                result = {"success": True}
                if all_rows:
                    result["rows"] = all_rows
                    result["columns"] = all_columns
                else:
                    result["message"] = "Query executed successfully."
                if warning:
                    result["warning"] = warning
                return result
        except SQLAlchemyError as e:
            logger.error(f"SQL execution error: {e}")
            return {"success": False, "error": str(e)}

    def test_sql(self, sql):
        """Test SQL in transaction, auto-rollback."""
        try:
            with self.engine.connect() as conn:
                trans = conn.begin()
                try:
                    for stmt in self._split_statements(sql):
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
        try:
            with self.engine.connect() as conn:
                for stmt in self._split_statements(sql):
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