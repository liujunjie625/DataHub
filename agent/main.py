# main.py - NL2SQL 命令行入口
"""
自然语言转 SQL 命令行工具
用法:
    python main.py                      交互模式
    python main.py "查询数学最高分的学生"   单次查询
"""
import sys
import logging
from database import Database
from llm_api import LLMAPI
from dynamic_fewshot import DynamicFewShot
from schema_linker import SchemaLinker
from sql_corrector import SQLCorrector
from prompt_template import PromptTemplate
from clarifier import Clarifier

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class NL2SQL:
    """NL2SQL 引擎：自然语言 → SQL → 执行"""

    def __init__(self):
        logger.info("初始化 NL2SQL 引擎...")
        self.db = Database()
        self.llm = LLMAPI()
        self.fewshot = DynamicFewShot()
        self.linker = SchemaLinker(self.db)
        self.corrector = SQLCorrector(self.db, self.llm)
        self.clarifier = Clarifier(self.llm)
        logger.info("初始化完成。")

    def _is_show_all_query(self, question: str) -> bool:
        """Detect if user wants to see all tables' content."""
        patterns = [
            "显示所有表", "查看所有表", "所有表的内容", "全部表",
            "显示全部数据", "查看全部数据", "所有数据", "全部数据",
            "列出所有", "展示所有表", "show all tables",
            "所有表的数据", "每个表", "每张表",
        ]
        q = question.lower().replace(" ", "")
        return any(p.lower().replace(" ", "") in q for p in patterns)

    def _execute_multi_table_query(self):
        """Execute SELECT * on all tables and display results."""
        tables = self.db.get_table_names()
        for table in tables:
            sql = f"SELECT * FROM {table}"
            print(f"\n--- Table: {table} ---")
            print(f"SQL: {sql}")
            result = self.db.execute_sql(sql)
            if result["success"] and "rows" in result and result["rows"]:
                cols = list(result["columns"])
                rows = result["rows"]
                header = " | ".join(str(c) for c in cols)
                print(f"  {header}")
                print(f"  {'-' * len(header)}")
                for row in rows:
                    print(f"  {' | '.join(str(v) for v in row)}")
                print(f"  ({len(rows)} rows)")
            else:
                print("  (empty)")
        print()

    def query(self, question: str) -> dict:
        """
        完整的 NL2SQL 流水线
        返回: {sql, success, result, error}
        """
        print(f"\n{'='*60}")
        print(f"查询需求: {question}")

        # Multi-table query shortcut
        if self._is_show_all_query(question):
            self._execute_multi_table_query()
            return {
                "sql": "; ".join([f"SELECT * FROM {t}" for t in self.db.get_table_names()]),
                "success": True,
                "result": {"message": "Multi-table query completed."},
            }

        # 步骤 1: 获取 Schema
        full_schema = self.db.get_schema_with_values()
        print(f"\n[1/6] 数据库 Schema:\n{full_schema}")

        # 步骤 2: Schema 链接 — 筛选相关表/列（仅作提示，主Schema始终用完整版）
        linked = self.linker.filter_schema_text(question, full_schema)
        print(f"[2/6] 相关表/列:\n{linked}")

        # 步骤 3: 歧义检测与澄清 (NEW)
        refined_question = question
        ambiguity = self.clarifier.check_ambiguity(question, full_schema)
        if ambiguity["is_ambiguous"] and ambiguity["clarifications"]:
            print(f"\n[3/6] ⚠ 检测到查询存在歧义，需要确认：")
            answers = self._resolve_clarifications_cli(ambiguity["clarifications"])
            if answers:
                refined_question = self.clarifier.apply_clarification(question, answers)
                print(f"\n  明确后的查询: {refined_question}")
            else:
                print("   用户跳过澄清，使用原始查询。")
        else:
            print(f"[3/6] 查询含义清晰，无需澄清。")

        # 步骤 4: Few-Shot 检索 + 构建 Prompt
        examples = self.fewshot.retrieve(refined_question, top_k=3)
        prompt = PromptTemplate.build_prompt(refined_question, full_schema, examples, schema_link_info=linked)
        print(f"[4/6] 检索到 {len(examples)} 条相似样例")

        # 步骤 5: LLM 生成 SQL
        raw_sql = self.llm.generate(prompt)
        if not raw_sql:
            return {"sql": "", "success": False, "error": "LLM 生成失败，请检查 API Key 或网络。"}
        sql = raw_sql.replace("```sql", "").replace("```", "").strip()
        print(f"[5/6] 生成 SQL: {sql}")

        # 步骤 6: 自纠错 + 执行
        corrected_sql, ok, msg = self.corrector.correct(refined_question, sql, full_schema)
        if ok:
            result = self.db.execute_sql(corrected_sql)
            print(f"[6/6] 纠错后 SQL: {corrected_sql}")
            if result["success"]:
                # 存入样例库
                self.fewshot.add_example(question, corrected_sql)
                print(f"\n{'='*60}")
                print("查询结果:")
                if "rows" in result and result["rows"]:
                    cols = list(result["columns"])
                    rows = result["rows"]
                    # 打印表头
                    header = " | ".join(str(c) for c in cols)
                    print(f"  {header}")
                    print(f"  {'-' * len(header)}")
                    for row in rows:
                        print(f"  {' | '.join(str(v) for v in row)}")
                    print(f"\n共 {len(rows)} 行")
                else:
                    print("  (空结果)")
                return {"sql": corrected_sql, "success": True, "result": result}
            else:
                print(f"\n执行失败: {result.get('error', '未知错误')}")
                return {"sql": corrected_sql, "success": False, "error": result.get("error")}
        else:
            print(f"[6/6] 纠错失败: {msg}")
            return {"sql": corrected_sql, "success": False, "error": msg}

    # ------------------------------------------------------------------
    # CLI clarification helper
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_clarifications_cli(clarifications: list) -> list:
        """Present clarification options in CLI and collect user answers.

        Returns a list of (prompt, chosen_option) tuples, or empty list
        if user chooses to skip.
        """
        answers = []
        for i, cl in enumerate(clarifications, 1):
            print(f"\n  澄清 {i}: {cl['prompt']}")
            for j, opt in enumerate(cl["options"]):
                label = chr(ord("A") + j)
                print(f"    {label}. {opt}")
            print(f"    S. 跳过此条澄清")

            while True:
                try:
                    choice = input(f"  请选择 (A-{chr(ord('A') + len(cl['options']) - 1)} 或 S): ").strip().upper()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return answers

                if choice == "S":
                    break
                idx = ord(choice) - ord("A")
                if 0 <= idx < len(cl["options"]):
                    answers.append((cl["prompt"], cl["options"][idx]))
                    break
                print(f"  无效选择，请输入 A-{chr(ord('A') + len(cl['options']) - 1)} 或 S")
        return answers


def main():
    engine = NL2SQL()

    if len(sys.argv) > 1:
        # 单次查询模式
        question = " ".join(sys.argv[1:])
        engine.query(question)
    else:
        # 交互模式
        print("\n" + "=" * 60)
        print("  NL2SQL 自然语言转 SQL 命令行工具")
        print("  输入自然语言查询，输入 quit/exit 退出")
        print("=" * 60)
        print("\n示例查询:")
        print("  - 查询所有学生的姓名和年龄")
        print("  - 找出平均分大于80分的课程名称")
        print("  - 数学成绩最高的是谁\n")

        while True:
            try:
                question = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break

            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("再见！")
                break

            engine.query(question)


if __name__ == "__main__":
    main()
