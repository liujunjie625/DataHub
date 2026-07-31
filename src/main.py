# main.py - NL2SQL Agent 命令行入口
"""
ReAct Agent 模式的自然语言转 SQL 工具。
Agent 自主调用工具（schema 搜索、歧义检测、SQL 验证执行等）完成查询。

用法:
    python main.py                      交互模式
    python main.py "查询数学最高分的学生"   单次查询
"""
import sys
import logging
from src.database import MultiDatabase
from src.config import DATABASES
from src.llm_api import LLMAPI
from src.dynamic_fewshot import DynamicFewShot
from src.schema_linker import SchemaLinker
from src.clarifier import Clarifier
from src.agent import Agent

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ====================================================================
# CLI 澄清回调
# ====================================================================

def _cli_clarification_callback(prompt: str, options: list) -> str | None:
    """CLI 下的澄清回调：打印选项并阻塞等待用户输入。"""
    print(f"\n  [Agent needs clarification] {prompt}")
    for i, opt in enumerate(options):
        print(f"    {chr(ord('A') + i)}. {opt}")
    print("    S. Skip clarification")

    while True:
        try:
            choice = input("  Your choice: ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if choice == "S":
            return None
        idx = ord(choice) - ord("A")
        if 0 <= idx < len(options):
            return options[idx]
        print(f"  Invalid. Choose A-{chr(ord('A') + len(options) - 1)} or S.")


# ====================================================================
# Agent 查询入口
# ====================================================================

def run_agent_query(question: str, db=None, llm=None, linker=None,
                    fewshot=None, clarifier=None):
    """运行一次 Agent 查询，返回结果 dict。"""
    db = db or MultiDatabase(DATABASES)
    llm = llm or LLMAPI()
    linker = linker or SchemaLinker(db)
    fewshot = fewshot or DynamicFewShot()
    clarifier = clarifier or Clarifier(llm)

    agent = Agent(db, llm, linker, fewshot, clarifier)
    return agent.run(question, clarification_callback=_cli_clarification_callback)


def print_result(result: dict):
    """格式化打印 Agent 结果。"""
    print(f"\n{'='*60}")
    print(f"Agent done ({result['iterations']} iterations)")
    print(f"{'='*60}")

    if result["success"]:
        if result.get("sql"):
            print(f"SQL: {result['sql']}")
        msg = result.get("result", {}).get("message", "Done.")
        print(f"\nResult:\n{msg}")
    else:
        print(f"Failed: {result.get('error', 'Unknown error')}")


# ====================================================================
# 主入口
# ====================================================================

def main():
    args = sys.argv[1:]

    if len(args) > 0:
        # 单次查询模式
        question = " ".join(args)
        result = run_agent_query(question)
        print_result(result)
        return

    # 交互模式
    db = MultiDatabase(DATABASES)
    llm = LLMAPI()
    linker = SchemaLinker(db)
    fewshot = DynamicFewShot()
    clarifier = Clarifier(llm)

    print("\n" + "=" * 60)
    print("  NL2SQL Agent (ReAct)")
    print(f"  Connected to {sum(1 for d in db.list_databases() if d['connected'])}/{len(db.databases)} database(s)")
    print("  Agent autonomously uses tools to understand schema,")
    print("  detect ambiguity, generate & validate SQL.")
    print("  Type quit/exit to quit")
    print("=" * 60)
    print("\nExamples:")
    print("  - Show all student names and ages")
    print("  - List courses with avg score > 80")
    print("  - Who got the highest math score?\n")

    while True:
        try:
            question = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        result = run_agent_query(question, db=db, llm=llm, linker=linker,
                                 fewshot=fewshot, clarifier=clarifier)
        print_result(result)


if __name__ == "__main__":
    main()
