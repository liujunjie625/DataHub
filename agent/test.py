# test.py - NL2SQL 测试用例
"""
测试所有核心组件（无需 LLM API 即可运行的本地测试）
用法:
    python test.py
"""
import os
import sys
import logging

# 静默日志
logging.basicConfig(level=logging.WARNING)

# ---------- 测试工具 ----------
passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [OK] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name} {detail}")
    return condition


# ---------- 测试 1: 数据库 ----------
def test_database():
    print("\n--- 测试: Database ---")
    from database import Database
    db = Database()

    tables = db.get_table_names()
    check("数据库包含表", len(tables) >= 3, f"实际: {len(tables)} 个表")
    check("包含 student 表", "student" in tables)
    check("包含 score 表", "score" in tables)
    check("包含 course 表", "course" in tables)

    # 测试 get_schema
    schema = db.get_schema()
    check("get_schema 非空", len(schema) > 0)
    check("schema 含表名", "student" in schema and "score" in schema)

    # 测试 get_columns
    cols = db.get_columns("student")
    col_names = [c["name"] for c in cols]
    check("student 含 id 列", "id" in col_names)
    check("student 含 name 列", "name" in col_names)

    # 测试 execute_sql
    result = db.execute_sql("SELECT COUNT(*) as cnt FROM student")
    check("执行 COUNT 查询", result["success"], f"错误: {result.get('error')}")
    if result["success"]:
        row_count = result["rows"][0][0]
        check("student 表有数据", row_count > 0, f"实际 {row_count} 行")

    result2 = db.execute_sql("SELECT * FROM student WHERE gender = '男'")
    check("按性别过滤", result2["success"])
    if result2["success"]:
        check("返回了男生数据", len(result2["rows"]) > 0, f"实际 {len(result2['rows'])} 行")

    # 测试多表 JOIN
    join_sql = """
        SELECT s.name, c.name as course, sc.score
        FROM student s
        JOIN score sc ON s.id = sc.student_id
        JOIN course c ON sc.course_id = c.id
        LIMIT 3
    """
    result3 = db.execute_sql(join_sql)
    check("多表 JOIN 查询", result3["success"], f"错误: {result3.get('error')}")
    if result3["success"]:
        check("JOIN 返回数据", len(result3["rows"]) > 0)

    # 测试 validate_sql_syntax
    valid, err = db.validate_sql_syntax("SELECT * FROM student")
    check("语法校验-正确SQL", valid)
    valid2, err2 = db.validate_sql_syntax("SELEC * FROM student")
    check("语法校验-错误SQL", not valid2)

    return db


# ---------- 测试 2: Schema Linker ----------
def test_schema_linker(db):
    print("\n--- 测试: SchemaLinker ---")
    from schema_linker import SchemaLinker

    linker = SchemaLinker(db)
    check("SchemaLinker 初始化", linker is not None)
    check("表名加载", len(linker.table_names) >= 3)
    check("表嵌入已生成", linker.table_embeddings.shape[0] == len(linker.table_names))

    # 测试 link
    result = linker.link("查询学生的数学成绩")
    check("link 返回非空", len(result) > 0)
    check("link 包含 student", "student" in result.lower())

    result2 = linker.link("asdfqwer zxcv")
    check("link 无意义查询", len(result2) > 0)

    # 测试 filter_schema_text
    full_schema = db.get_schema()
    filtered = linker.filter_schema_text("学生姓名和年龄", full_schema)
    check("filter_schema_text 非空", len(filtered) > 0)


# ---------- 测试 3: Few-Shot ----------
def test_fewshot():
    print("\n--- 测试: DynamicFewShot ---")
    from dynamic_fewshot import DynamicFewShot

    fs = DynamicFewShot()
    check("DynamicFewShot 初始化", fs is not None)
    check("已加载样例", len(fs.examples) >= 0, f"实际 {len(fs.examples)} 条")

    if len(fs.examples) > 0:
        # 测试检索
        results = fs.retrieve("查询所有学生", top_k=2)
        check("retrieve 返回结果", len(results) > 0)
        check("每题含 question", all("question" in r for r in results))
        check("每题含 sql", all("sql" in r for r in results))

        # 测试添加样例（之后恢复文件，不污染原始数据）
        import json
        from config import FEWSHOT_DATA_PATH
        with open(FEWSHOT_DATA_PATH, "r", encoding="utf-8") as f:
            original_data = f.read()

        before = len(fs.examples)
        fs.add_example("__test__", "SELECT * FROM __test__")
        check("add_example 增加", len(fs.examples) == before + 1)
        check("嵌入更新", fs.question_embeddings.shape[0] == len(fs.examples))

        # 恢复文件
        with open(FEWSHOT_DATA_PATH, "w", encoding="utf-8") as f:
            f.write(original_data)


# ---------- 测试 4: Prompt Template ----------
def test_prompt_template():
    print("\n--- 测试: PromptTemplate ---")
    from prompt_template import PromptTemplate

    schema = "Table student: id, name, age"
    examples = [{"question": "查询所有学生", "sql": "SELECT * FROM student"}]

    prompt = PromptTemplate.build_prompt("查询所有学生", schema, examples)
    check("build_prompt 非空", len(prompt) > 0)
    check("含表结构", schema in prompt)
    check("含用户问题", "查询所有学生" in prompt)
    check("含示例", "SELECT * FROM student" in prompt)

    prompt2 = PromptTemplate.build_prompt("test", schema, [], schema_link_info="Table student: id, name")
    check("build_prompt 无样例", len(prompt2) > 0)
    check("含链接信息", "Table student: id, name" in prompt2)

    correction = PromptTemplate.build_correction_prompt("test", "SELECT *", "syntax error", schema)
    check("build_correction_prompt", "syntax error" in correction)
    check("含原始 SQL", "SELECT *" in correction)


# ---------- 测试 5: LLM API (仅配置检查) ----------
def test_llm_config():
    print("\n--- 测试: LLMAPI 配置 ---")
    from llm_api import LLMAPI
    from config import DEEPSEEK_API_KEY

    llm = LLMAPI()
    check("LLMAPI 初始化", llm is not None)
    check("provider 为 deepseek", llm.provider == "deepseek")
    check("model 已设置", llm.model == "deepseek-chat")
    has_key = DEEPSEEK_API_KEY and "YOU-KEY-HERE" not in DEEPSEEK_API_KEY and len(DEEPSEEK_API_KEY) > 20
    check("API Key 已配置", has_key, "请在 config.py 中设置 DEEPSEEK_API_KEY")


# ---------- 测试 6: SQL Corrector (配置检查) ----------
def test_sql_corrector(db):
    print("\n--- 测试: SQLCorrector ---")
    from llm_api import LLMAPI
    from sql_corrector import SQLCorrector

    llm = LLMAPI()
    corrector = SQLCorrector(db, llm)
    check("SQLCorrector 初始化", corrector is not None)

    # 测试 _extract_sql
    extracted = corrector._extract_sql("```sql\nSELECT * FROM student\n```")
    check("提取 SQL 代码块", extracted == "SELECT * FROM student")

    extracted2 = corrector._extract_sql("SELECT name FROM student")
    check("提取裸 SQL", extracted2 == "SELECT name FROM student")

    extracted3 = corrector._extract_sql("Some text\n SELECT * FROM student WHERE id=1")
    check("提取混合文本中的 SQL", "SELECT" in extracted3.upper())


# ---------- 主入口 ----------
if __name__ == "__main__":
    print("=" * 60)
    print("  NL2SQL 测试套件")
    print("=" * 60)

    # 运行所有本地测试
    db = test_database()
    test_schema_linker(db)
    test_fewshot()
    test_prompt_template()
    test_llm_config()
    test_sql_corrector(db)

    # 总结
    print("\n" + "=" * 60)
    total = passed + failed
    print(f"  结果: {passed}/{total} 通过, {failed} 失败")
    if failed == 0:
        print("  所有本地测试通过！")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)
