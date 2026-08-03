# database.py
import logging
import re
from urllib.parse import quote_plus
from sqlalchemy import create_engine, inspect, MetaData, text, func
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


# ==================================================================
# Single-database connection
# ==================================================================

class Database:
    """Connection to a single MySQL database."""

    def __init__(self, host="localhost", port="3306", user="root",
                 password="", database="", name=None):
        self.db_name = name or database   # logical alias for the agent
        self.host = host
        self.port = str(port)
        self.user = user
        self.password = password
        self.database = database          # actual MySQL db name
        self.engine = self._create_engine()
        self.metadata = MetaData()
        self.connected = False
        self.connect_error = None
        try:
            self.metadata.reflect(bind=self.engine)
            self.connected = True
            logger.info("Database connected: %s (MySQL @ %s:%s/%s)",
                        self.db_name, self.host, self.port, self.database)
        except SQLAlchemyError as e:
            self.connect_error = str(e)
            logger.error("Database [%s] connection failed: %s", self.db_name, e)

    def _create_engine(self):
        url = (
            f"mysql+pymysql://{self.user}:{quote_plus(self.password)}"
            f"@{self.host}:{self.port}/{self.database}"
            f"?charset=utf8mb4"
        )
        return create_engine(
            url,
            connect_args={"connect_timeout": 5},
            pool_pre_ping=True,
        )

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
            db = Database(
                host=cfg.get("host", "localhost"),
                port=cfg.get("port", "3306"),
                user=cfg.get("user", "root"),
                password=cfg.get("password", ""),
                database=cfg.get("database", ""),
                name=cfg.get("name", cfg.get("database", "")),
            )
            self.databases[db.db_name] = db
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
        for db in self._db_list:
            if not db.connected:
                continue
            schema = db.get_schema_with_values(max_samples)
            schema = self._prefix_table_refs(schema, db.db_name)
            parts.append(f"\n{'='*60}\n--- Database: {db.db_name} ({db.database})  "
                         f"@{db.host}:{db.port}\n{'='*60}\n{schema}")
        return "\n".join(parts) if parts else "No connected databases."

    @staticmethod
    def _prefix_table_refs(schema_text: str, db_name: str) -> str:
        """Rewrite ``Table foo:`` → ``Table db.foo:`` in schema text."""
        return re.sub(r'(?m)^Table (\w+):', f'Table {db_name}.\\1:', schema_text)

    # ------------------------------------------------------------------
    # Table / column listing (aggregated)
    # ------------------------------------------------------------------

    def get_table_names(self) -> list[str]:
        """Return all tables across all databases as ``db.table``."""
        result = []
        for db in self._db_list:
            if db.connected:
                for t in db.get_table_names():
                    result.append(f"{db.db_name}.{t}")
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