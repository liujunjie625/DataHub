# database.py
import logging
from urllib.parse import quote_plus
from sqlalchemy import create_engine, inspect, MetaData, text
from sqlalchemy.exc import SQLAlchemyError
from config import DB_TYPE, DB_PATH, MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE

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
            logger.info(f"数据库连接成功: {DB_TYPE}")
        except SQLAlchemyError as e:
            self.connect_error = str(e)
            logger.error(f"数据库连接失败: {e}")
        self._ensure_sample_data()

    def _create_engine(self):
        if DB_TYPE == "sqlite":
            return create_engine(f"sqlite:///{DB_PATH}")
        elif DB_TYPE == "mysql":
            url = (
                f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
                f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
                f"?charset=utf8mb4"
            )
            return create_engine(url)
        else:
            raise ValueError(f"不支持的数据库类型: {DB_TYPE}，可选 sqlite 或 mysql")

    def _ensure_sample_data(self):
        """仅在 SQLite 模式下自动创建示例数据，MySQL 连接已有数据库跳过。"""
        if DB_TYPE != "sqlite":
            logger.info(f"MySQL 模式：连接已有数据库 {MYSQL_DATABASE}，跳过示例数据创建。")
            return
        inspector = inspect(self.engine)
        tables = inspector.get_table_names()
        if "student" not in tables or "score" not in tables or "course" not in tables:
            logger.info("创建多表示例数据库...")
            with self.engine.connect() as conn:
                # 1. 学生表
                conn.execute(text("""
                    CREATE TABLE student (
                        id INTEGER PRIMARY KEY,
                        name TEXT NOT NULL,
                        gender TEXT,
                        age INTEGER,
                        class TEXT
                    )
                """))
                # 2. 课程表
                conn.execute(text("""
                    CREATE TABLE course (
                        id INTEGER PRIMARY KEY,
                        name TEXT NOT NULL,
                        teacher TEXT
                    )
                """))
                # 3. 成绩表
                conn.execute(text("""
                    CREATE TABLE score (
                        student_id INTEGER,
                        course_id INTEGER,
                        score INTEGER,
                        FOREIGN KEY (student_id) REFERENCES student(id),
                        FOREIGN KEY (course_id) REFERENCES course(id)
                    )
                """))
                # 插入学生数据
                conn.execute(text("""
                    INSERT INTO student (id, name, gender, age, class) VALUES
                    (1, '张伟', '男', 18, '高一1班'),
                    (2, '李娜', '女', 17, '高一2班'),
                    (3, '王强', '男', 18, '高一1班'),
                    (4, '赵敏', '女', 17, '高一2班'),
                    (5, '刘洋', '男', 19, '高二1班'),
                    (6, '陈静', '女', 18, '高二2班')
                """))
                # 插入课程数据
                conn.execute(text("""
                    INSERT INTO course (id, name, teacher) VALUES
                    (1, '数学', '王老师'),
                    (2, '英语', '李老师'),
                    (3, '物理', '张老师')
                """))
                # 插入成绩数据
                conn.execute(text("""
                    INSERT INTO score (student_id, course_id, score) VALUES
                    (1, 1, 95), (1, 2, 88), (1, 3, 92),
                    (2, 1, 78), (2, 2, 96), (2, 3, 85),
                    (3, 1, 82), (3, 2, 74), (3, 3, 91),
                    (4, 1, 65), (4, 2, 79), (4, 3, 88),
                    (5, 1, 92), (5, 2, 87), (5, 3, 95),
                    (6, 1, 70), (6, 2, 82), (6, 3, 79)
                """))
                conn.commit()
                logger.info("多表示例数据创建成功。")

    # ---------- 以下方法保持不变 ----------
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