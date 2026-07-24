# database.py
import logging
from urllib.parse import quote_plus
from sqlalchemy import create_engine, inspect, MetaData, text
from sqlalchemy.exc import SQLAlchemyError
from config import MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE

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
            logger.info(f"数据库连接成功: MySQL")
        except SQLAlchemyError as e:
            self.connect_error = str(e)
            logger.error(f"数据库连接失败: {e}")

    def _create_engine(self):
        url = (
            f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
            f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
            f"?charset=utf8mb4"
        )
        return create_engine(url)

    # ---------- 以下方法 ----------
    def get_schema(self):
        inspector = inspect(self.engine)
        schema_text = ""
        for table_name in inspector.get_table_names():
            columns = inspector.get_columns(table_name)
            col_defs = ", ".join([f"{col['name']} ({col['type']})" for col in columns])
            fks = inspector.get_foreign_keys(table_name)
            fk_text = ""
            if fks:
                fk_text = ", foreign keys: " + ", ".join(
                    [f"{fk['constrained_columns']} -> {fk['referred_table']}.{fk['referred_columns']}" for fk in fks]
                )
            schema_text += f"Table {table_name}: {col_defs}{fk_text}\n"
        return schema_text

    def get_schema_with_values(self, max_samples=10):
        """获取 Schema，附带每列 distinct 样本值（仅字符串类型列），让 LLM 了解数据域。"""
        if not self.connected:
            return f"数据库未连接: {self.connect_error}"
        inspector = inspect(self.engine)
        schema_text = ""
        for table_name in inspector.get_table_names():
            columns = inspector.get_columns(table_name)
            col_defs = ", ".join([f"{col['name']} ({col['type']})" for col in columns])
            fks = inspector.get_foreign_keys(table_name)
            fk_text = ""
            if fks:
                fk_text = ", foreign keys: " + ", ".join(
                    [f"{fk['constrained_columns']} -> {fk['referred_table']}.{fk['referred_columns']}" for fk in fks]
                )
            schema_text += f"Table {table_name}: {col_defs}{fk_text}\n"
            # 对字符串类型列采样 distinct 值
            for col in columns:
                col_name = col['name']
                col_type = str(col['type']).upper()
                if any(t in col_type for t in ['VARCHAR', 'CHAR', 'TEXT', 'ENUM']):
                    try:
                        with self.engine.connect() as conn:
                            result = conn.execute(
                                text(f"SELECT DISTINCT `{col_name}` FROM `{table_name}` LIMIT {max_samples}")
                            )
                            values = [str(row[0]) for row in result.fetchall() if row[0] is not None]
                            if values:
                                schema_text += f"  示例值: {col_name} = {', '.join(values)}\n"
                    except Exception:
                        pass
        return schema_text

    def get_table_names(self):
        inspector = inspect(self.engine)
        return inspector.get_table_names()

    def get_columns(self, table_name):
        inspector = inspect(self.engine)
        return inspector.get_columns(table_name)

    @staticmethod
    def _split_statements(sql):
        """将多语句 SQL 拆分为独立语句列表。"""
        return [s.strip() for s in sql.split(';') if s.strip()]

    def execute_sql(self, sql):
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
                if all_rows:
                    return {"success": True, "rows": all_rows, "columns": all_columns}
                else:
                    return {"success": True, "message": "Query executed successfully."}
        except SQLAlchemyError as e:
            logger.error(f"SQL execution error: {e}")
            return {"success": False, "error": str(e)}

    def test_sql(self, sql):
        """在事务中测试执行 SQL 并立即回滚，用于纠错器验证而无副作用。"""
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
        """逐条验证多语句 SQL 的语法。"""
        try:
            with self.engine.connect() as conn:
                for stmt in self._split_statements(sql):
                    conn.execute(text(f"EXPLAIN {stmt}"))
            return True, None
        except SQLAlchemyError as e:
            return False, str(e)