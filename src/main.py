# main.py - NL2SQL Agent CLI 入口
"""
ReAct Agent 模式的自然语言转 SQL 工具。
Agent 自主调用工具（schema 搜索、歧义检测、SQL 验证执行等）完成查询。

用法:
    python src/main.py                      交互模式
    python src/main.py "查询数学最高分"         单次查询
    python src/main.py --topic 学生           宽表模式（以学生为中心构建宽表）
    python src/main.py --gui                  启动 GUI
"""
import sys
import os
import argparse
import logging
import time
import textwrap

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.database import MultiDatabase
from src.config import DATABASES
from src.llm_api import LLMAPI
from src.dynamic_fewshot import DynamicFewShot
from src.schema_linker import SchemaLinker
from src.clarifier import Clarifier
from src.agent_factory import create_agent
from src.threads import get_thread_store

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ====================================================================
# 终端颜色工具
# ====================================================================

class TermColor:
    """ANSI terminal colors (auto-disabled when output is piped)."""
    _active = sys.stdout.isatty()

    HEADER = '\033[95m' if _active else ''
    BLUE = '\033[94m' if _active else ''
    CYAN = '\033[96m' if _active else ''
    GREEN = '\033[92m' if _active else ''
    YELLOW = '\033[93m' if _active else ''
    RED = '\033[91m' if _active else ''
    BOLD = '\033[1m' if _active else ''
    DIM = '\033[2m' if _active else ''
    RESET = '\033[0m' if _active else ''
    CLEAR_LINE = '\033[2K\r' if _active else ''


def _c(text: str, color: str) -> str:
    """Wrap text with color."""
    return f"{color}{text}{TermColor.RESET}"


# ====================================================================
# CLI thinking display (终端思考步骤显示)
# ====================================================================

_THINK_ICONS = {
    "done": "✅",
    "error": "❌",
    "info": "📌",
}

_SPINNER_CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_spinner_idx = 0
_spinner_active = False
_last_step_time = 0


def _cli_thinking_callback(icon: str, title: str, detail: str = "", status: str = "info"):
    """Print agent thinking steps to the terminal in a readable format."""
    global _last_step_time

    now = time.time()
    elapsed = ""
    if _last_step_time > 0:
        elapsed = f" {_c(f'(+{now - _last_step_time:.1f}s)', TermColor.DIM)}"
    _last_step_time = now

    status_icon = _THINK_ICONS.get(status, icon)
    color = {"done": TermColor.GREEN, "error": TermColor.RED}.get(status, TermColor.CYAN)

    # Clear spinner if active
    if _spinner_active:
        print(TermColor.CLEAR_LINE, end="")

    print(f"  {status_icon} {_c(title, color)}{elapsed}")

    if detail:
        # Indent and wrap long detail lines
        wrapped = textwrap.fill(detail, width=min(100, os.get_terminal_size().columns - 8),
                                initial_indent="     ", subsequent_indent="     ")
        print(_c(wrapped, TermColor.DIM))

    sys.stdout.flush()


def _start_spinner(message="思考中"):
    """Start a simple spinner in the terminal (not thread-safe, for simple use)."""
    global _spinner_active
    _spinner_active = True

    def _spin():
        global _spinner_idx
        while _spinner_active:
            char = _SPINNER_CHARS[_spinner_idx % len(_SPINNER_CHARS)]
            _spinner_idx += 1
            sys.stdout.write(f"\r  {char} {message}...")
            sys.stdout.flush()
            time.sleep(0.1)

    import threading
    t = threading.Thread(target=_spin, daemon=True)
    t.start()
    return t


def _stop_spinner():
    """Stop the spinner."""
    global _spinner_active
    _spinner_active = False
    sys.stdout.write(TermColor.CLEAR_LINE)
    sys.stdout.flush()


# ====================================================================
# CLI 澄清回调
# ====================================================================

def _cli_clarification_callback(prompt: str, options: list) -> str | None:
    """CLI 下的澄清回调：打印选项并阻塞等待用户输入。"""
    print(f"\n  {_c('[需要澄清]', TermColor.YELLOW)} {prompt}")
    for i, opt in enumerate(options):
        print(f"    {_c(chr(ord('A') + i), TermColor.BOLD)}. {opt}")
    print(f"    {_c('S', TermColor.DIM)}. 跳过，让 AI 自行判断")

    while True:
        try:
            choice = input(f"  {_c('你的选择', TermColor.CYAN)} [A-{chr(ord('A') + len(options) - 1)}/S]: ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if choice == "S":
            return None
        idx = ord(choice) - ord("A")
        if 0 <= idx < len(options):
            return options[idx]
        print(f"  {_c('无效选择', TermColor.RED)}，请输入 A-{chr(ord('A') + len(options) - 1)} 或 S")


# ====================================================================
# CLI 数据库连接（和 GUI 的连接弹窗功能一致）
# ====================================================================

def _cli_connect_database() -> MultiDatabase | None:
    """终端交互式连接数据库，流程和 GUI 弹窗一致：
    输入连接参数 → 发现数据库 → 勾选 → 连接。
    """

    def _read_password(prompt: str) -> str:
        """跨平台密码输入（不回显），兼容 Windows Git Bash / Cmd / IDE 终端。"""
        # 优先用 msvcrt（Windows 原生）
        try:
            import msvcrt
            sys.stdout.write(prompt)
            sys.stdout.flush()
            chars = []
            while True:
                ch = msvcrt.getwch()
                if ch in ('\r', '\n'):
                    sys.stdout.write('\n')
                    break
                if ch == '\x08':  # backspace
                    if chars:
                        chars.pop()
                        sys.stdout.write('\b \b')
                elif ch == '\x03':  # Ctrl+C
                    sys.stdout.write('\n')
                    raise KeyboardInterrupt
                else:
                    chars.append(ch)
                    sys.stdout.write('*')
                sys.stdout.flush()
            return ''.join(chars).strip()
        except ImportError:
            pass

        # 备选：termios（Unix）
        try:
            import termios
            import tty
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setraw(fd)
                sys.stdout.write(prompt)
                sys.stdout.flush()
                chars = []
                while True:
                    ch = sys.stdin.read(1)
                    if ch in ('\r', '\n'):
                        sys.stdout.write('\n')
                        break
                    if ch == '\x7f':  # backspace
                        if chars:
                            chars.pop()
                            sys.stdout.write('\b \b')
                    elif ch == '\x03':  # Ctrl+C
                        sys.stdout.write('\n')
                        raise KeyboardInterrupt
                    else:
                        chars.append(ch)
                        sys.stdout.write('*')
                    sys.stdout.flush()
                return ''.join(chars).strip()
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except (ImportError, termios.error, tty.error):
            pass

        # 最终兜底：明文输入
        try:
            return input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return ""

    print()
    print(_c("  ╔" + "═" * 50 + "╗", TermColor.BOLD))
    print(_c("  ║", TermColor.BOLD) + "  🔗  连接数据库（MySQL / SQLite）" + " " * 10 + _c("║", TermColor.BOLD))
    print(_c("  ╚" + "═" * 50 + "╝", TermColor.BOLD))
    print(_c("  （输入回车使用默认值）", TermColor.DIM))
    print()

    def _ask(label: str, default: str = "") -> str:
        d = f" [{default}]" if default else ""
        while True:
            try:
                val = input(f"  {label}{d}: ").strip()
            except (EOFError, KeyboardInterrupt):
                print(); return ""
            if val:
                return val
            if default:
                return default

    kind = _ask("数据库类型 mysql / sqlite", "mysql").strip().lower()
    if kind.startswith("s"):
        pth = _ask("SQLite 文件路径").strip().strip(chr(34))
        if not pth:
            print(_c("  ✗ 已取消", TermColor.RED))
            return None
        mdb = MultiDatabase([{"engine": "sqlite", "path": pth}])
        if not mdb.connected:
            print(_c(f"  ✗ 打开失败: {mdb.connect_error}", TermColor.RED))
            return None
        info = mdb.list_databases()[0]
        print(_c(f"  ✓ 已连接 SQLite「{info['name']}」（{len(info['tables'])} 张表）\n",
                 TermColor.GREEN))
        return mdb

    host = _ask("主机地址", "localhost")
    port = _ask("端口", "3306")
    user = _ask("用户名", "root")
    pwd = _read_password("  密码: ")

    if not host or not user:
        print(_c("  ✗ 已取消", TermColor.RED))
        return None

    print(f"\n  {_c('🔍 正在连接服务器并发现数据库……', TermColor.CYAN)}")
    try:
        discovered = MultiDatabase.discover_databases(host, port, user, pwd)
    except Exception as e:
        print(_c(f"\n  ✗ 连接失败: {e}", TermColor.RED))
        return None

    if not discovered:
        print(_c("  ✗ 未发现用户数据库", TermColor.YELLOW))
        return None

    print(_c(f"\n  ✓ 发现 {len(discovered)} 个数据库:", TermColor.GREEN))
    for i, db_name in enumerate(discovered):
        print(f"    {_c(str(i + 1), TermColor.BOLD)}. {db_name}")

    print(_c(f"\n  输入编号选择（逗号分隔，回车=全选）:", TermColor.DIM))
    try:
        choice = input("  >>> ").strip()
    except (EOFError, KeyboardInterrupt):
        print(); return None

    if not choice:
        selected = discovered
    else:
        selected = []
        for part in choice.split(","):
            try:
                idx = int(part.strip()) - 1
                if 0 <= idx < len(discovered):
                    selected.append(discovered[idx])
            except ValueError:
                pass

    if not selected:
        print(_c("  未选择任何数据库", TermColor.YELLOW))
        return None

    print(_c(f"\n  正在连接 {len(selected)} 个数据库……", TermColor.CYAN))
    try:
        mdb = MultiDatabase.from_server(host, port, user, pwd, selected)
    except Exception as e:
        print(_c(f"  ✗ 连接失败: {e}", TermColor.RED))
        return None

    connected = sum(1 for d in mdb.list_databases() if d['connected'])
    print(_c(f"  ✓ 已连接 {connected}/{len(selected)} 个数据库\n", TermColor.GREEN))
    return mdb


def _get_or_connect_db() -> MultiDatabase | None:
    """获取数据库连接：优先用环境变量，否则走交互式连接。"""
    db = MultiDatabase(DATABASES)
    if db.connected:
        return db
    # 环境变量没配 → 和 GUI 一样弹"连接弹窗"（终端版）
    print(_c("\n  ⚠ 未检测到数据库连接配置", TermColor.YELLOW))
    return _cli_connect_database()


# ====================================================================
# Agent 查询入口
# ====================================================================

def run_agent_query(question: str, db=None, llm=None, linker=None,
                    fewshot=None, clarifier=None, show_thinking=True,
                    conversation_context: list | None = None,
                    agent_instance=None,
                    thread_id: str | None = None) -> dict:
    """运行一次 Agent 查询，返回结果 dict。

    Args:
        question: 自然语言查询
        show_thinking: 是否在终端显示思考步骤
    """
    db = db or MultiDatabase(DATABASES)
    llm = llm or LLMAPI()
    linker = linker or SchemaLinker(db)
    fewshot = fewshot or DynamicFewShot()
    clarifier = clarifier or Clarifier(llm)

    thinking_cb = _cli_thinking_callback if show_thinking else None

    if agent_instance is not None:
        agent = agent_instance
    else:
        agent = create_agent(
            db, llm, linker, fewshot, clarifier,
            thinking_callback=thinking_cb,
            thread_id=thread_id,
            database_name=getattr(db, "db_name", None),
        )
    global _last_step_time
    _last_step_time = time.time()
    return agent.run(question, clarification_callback=_cli_clarification_callback,
                     conversation_context=conversation_context)


def print_result(result: dict):
    """格式化打印 Agent 结果。"""
    print()
    print(_c("─" * 60, TermColor.DIM))
    summary = f"Agent 完成 ({result.get('iterations', '?')} 步)"
    if result["success"]:
        print(f"  {_c(summary, TermColor.GREEN)}")
    else:
        print(f"  {_c(summary, TermColor.RED)}")
    print(_c("─" * 60, TermColor.DIM))

    if result["success"]:
        if result.get("sql"):
            print(f"\n  {_c('SQL:', TermColor.BOLD)}")
            sql_text = result['sql']
            # Simple syntax highlighting for SQL keywords
            for kw in ['SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT JOIN', 'ON',
                        'GROUP BY', 'ORDER BY', 'LIMIT', 'AS', 'AND', 'OR']:
                sql_text = sql_text.replace(kw, _c(kw, TermColor.BLUE))
            print(f"  {sql_text}")

        msg = result.get("result", {}).get("message", "完成。")
        rows = result.get("result", {}).get("rows")
        columns = result.get("result", {}).get("columns")
        col_trans = result.get("result", {}).get("column_translations") or {}
        if col_trans and columns:
            columns = [col_trans.get(c, c) for c in columns]

        if rows is not None and columns is not None and len(rows) > 0:
            _print_table(rows, columns)
        else:
            print(f"\n  {msg}")
    else:
        print(f"\n  {_c('失败:', TermColor.RED)} {result.get('error', '未知错误')}")


def _print_table(rows: list, columns: list):
    """Print a formatted text table in the terminal."""
    if not rows or not columns:
        return

    col_strs = [str(c) for c in columns]
    all_data = [col_strs] + [[str(v) for v in row] for row in rows]

    # Calculate column widths
    col_widths = []
    for ci in range(len(col_strs)):
        max_w = max(len(row[ci]) for row in all_data)
        # Account for CJK character width (approximate)
        for row in all_data:
            w = 0
            for ch in row[ci]:
                w += 2 if '一' <= ch <= '鿿' or '　' <= ch <= '〿' else 1
            max_w = max(max_w, len(row[ci]) + (w - len(row[ci])))
        col_widths.append(min(max_w + 2, 40))  # cap at 40 chars

    # Build separator
    sep = "─" * (sum(col_widths) + len(col_widths) * 3 + 1)

    print(f"\n  {_c(f'结果: {len(rows)} 条记录, {len(columns)} 列', TermColor.GREEN)}")
    print(f"  {_c(sep, TermColor.DIM)}")

    for ri, row in enumerate(all_data):
        cells = []
        for ci, val in enumerate(row):
            truncated = val[:col_widths[ci] - 1] + "…" if len(val) >= col_widths[ci] else val
            cells.append(truncated.ljust(col_widths[ci]))
        line = "  │ " + " │ ".join(cells) + " │"
        if ri == 0:
            print(_c(line, TermColor.BOLD))
            print(f"  {_c(sep, TermColor.DIM)}")
        else:
            print(f"  {_c(line, TermColor.DIM)}")

    print(f"  {_c(sep, TermColor.DIM)}")


# ====================================================================
# 宽表模式（以某个主题为中心构建宽表）
# ====================================================================

def run_wide_table(topic: str, db=None, llm=None, linker=None, depth: int = 2) -> dict:
    """以 *topic* 为中心自动构建并查询宽表。

    流程：
        1. 语义搜索确定中心表
        2. 发现外键关联的表
        3. 生成宽表 JOIN SQL
        4. 执行并返回结果
    """
    db = db or MultiDatabase(DATABASES)
    llm = llm or LLMAPI()
    linker = linker or SchemaLinker(db)

    print(f"\n  {_c('🕸️ 宽表模式', TermColor.BOLD)} — 以 "
          f"「{_c(topic, TermColor.YELLOW)}」为中心构建宽表")
    print(f"  {_c('─' * 50, TermColor.DIM)}")

    # Step 1: Find relevant tables via semantic search
    print(f"  {_c('1.', TermColor.BOLD)} 语义搜索相关表……")
    linked = linker.link(topic)
    if not linked or linked == "未找到相关表。" or "不可用" in linked:
        print(f"  {_c('✗ 未找到与「{topic}」相关的表', TermColor.RED)}")
        return {"success": False, "error": f"未找到与「{topic}」相关的表"}

    # Extract first table from linked schema
    import re
    table_match = re.search(r'Table (\S+):', linked)
    if not table_match:
        print(f"  {_c('✗ 无法确定中心表', TermColor.RED)}")
        return {"success": False, "error": "无法确定中心表"}
    center_table = table_match.group(1)
    print(f"  {_c('  → 中心表:', TermColor.DIM)} {_c(center_table, TermColor.CYAN)}")

    # Step 2: Discover related tables
    print(f"  {_c('2.', TermColor.BOLD)} 发现外键关联（深度 {depth}）……")
    relations = db.discover_related_tables(center_table, depth)
    related = relations.get("related_tables", [center_table])
    if len(related) <= 1:
        print(f"  {_c('  ⚠ 未发现外键关联，仅使用中心表', TermColor.YELLOW)}")

    print(f"  {_c('  → 发现', TermColor.DIM)} {_c(str(len(related)), TermColor.GREEN)} "
          f"{_c('个关联表:', TermColor.DIM)} {', '.join(related[:10])}")
    if relations.get("join_path"):
        for line in relations["join_path"].split("\n")[1:6]:
            print(f"     {_c(line, TermColor.DIM)}")

    # Step 3: Build wide table SQL
    print(f"  {_c('3.', TermColor.BOLD)} 生成宽表 JOIN SQL……")
    wide = db.build_wide_table_query(center_table, depth)
    if wide.get("error"):
        print(f"  {_c('✗ 宽表生成失败:', TermColor.RED)} {wide['error']}")
        return {"success": False, "error": wide["error"]}

    sql = wide.get("sql", "")
    print(f"  {_c('  →', TermColor.DIM)} {wide.get('table_count', 0)} 个表, "
          f"{wide.get('total_columns', 0)} 个字段")
    print(f"  {_c('  SQL:', TermColor.DIM)} {sql[:200].replace(chr(10), ' ')}……")

    # Step 4: Execute
    print(f"  {_c('4.', TermColor.BOLD)} 执行宽表查询……")
    result = db.execute_sql(sql)

    if result.get("success") and "rows" in result:
        rows = result["rows"]
        columns = result["columns"]
        print(f"  {_c(f'✓ 返回 {len(rows)} 条记录, {len(columns)} 列', TermColor.GREEN)}")
        return {
            "success": True,
            "sql": sql,
            "result": {
                "message": f"宽表「{topic}」查询完成，共 {len(rows)} 条记录",
                "rows": rows,
                "columns": columns,
            },
            "wide_table_info": {
                "center_table": center_table,
                "related_tables": related,
                "table_count": wide.get("table_count", 0),
                "total_columns": wide.get("total_columns", 0),
            },
            "iterations": 1,
        }
    else:
        error = result.get("error", "未知错误")
        print(f"  {_c(f'✗ 执行失败: {error}', TermColor.RED)}")
        return {"success": False, "sql": sql, "error": error}


# ====================================================================
# 主入口
# ====================================================================

def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="NL2SQL Agent — 自然语言转 SQL 智能查询助手",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            示例:
              python -m src.main                              # 交互模式
              python -m src.main "查看所有客户"                  # 单次查询
              python -m src.main --topic 学生                   # 宽表模式
              python -m src.main --topic 客户 --depth 3         # 深层次宽表
              python -m src.main --gui                          # 启动图形界面
              python -m src.main --model custom                 # 自定义兼容接口（默认）
              python -m src.main --model ollama                 # 本地 Ollama
        """),
    )

    parser.add_argument(
        "question", nargs="*",
        help="自然语言查询（不提供则进入交互模式）",
    )
    parser.add_argument(
        "--topic", "-t", type=str, default=None,
        help="宽表模式：以指定主题为中心，自动关联构建宽表",
    )
    parser.add_argument(
        "--depth", "-d", type=int, default=2,
        help="宽表外键遍历深度 (1-3, 默认 2)",
    )
    parser.add_argument(
        "--gui", "-g", action="store_true",
        help="启动图形界面（GUI）",
    )
    parser.add_argument(
        "--model", "-m", type=str, default=None,
        choices=["custom", "ollama"],
        help="选择 LLM 服务商 (custom=自定义兼容接口 / ollama=本地)",
    )
    parser.add_argument(
        "--thread", type=str, default=None,
        help="恢复指定会话 id（用 --list-threads 查看已有会话）",
    )
    parser.add_argument(
        "--list-threads", action="store_true",
        help="列出历史会话后退出",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="安静模式：不显示思考步骤",
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="禁用终端颜色输出",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # 全局配置
    if args.no_color:
        TermColor._active = False
        # Recompute all color attributes
        for attr in ['HEADER', 'BLUE', 'CYAN', 'GREEN', 'YELLOW', 'RED', 'BOLD', 'DIM', 'RESET', 'CLEAR_LINE']:
            setattr(TermColor, attr, '')

    if args.model:
        import src.config as cfg
        cfg.LLM_PROVIDER = args.model
        os.environ["LLM_PROVIDER"] = args.model

    # 列出历史会话
    if args.list_threads:
        threads = get_thread_store().list(50)
        if not threads:
            print("还没有历史会话。")
        for t in threads:
            stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(t.last_activity_at))
            print(f"{t.id}  {stamp}  {t.title or '未命名'}")
        return

    # GUI 模式
    if args.gui:
        print(f"{_c('🖥️  启动图形界面……', TermColor.CYAN)}")
        try:
            from src.gui import Text2SQLGUI
            import tkinter as tk
            root = tk.Tk()
            app = Text2SQLGUI(root)
            root.mainloop()
        except ImportError as e:
            print(f"{_c('✗ 无法启动 GUI:', TermColor.RED)} {e}")
            print(f"  请确保已安装 tkinter: pip install tk")
            sys.exit(1)
        return

    # 宽表模式
    if args.topic:
        db = _get_or_connect_db()
        if db is None or not db.connected:
            print(_c("✗ 无法连接数据库，退出", TermColor.RED))
            return
        result = run_wide_table(args.topic, db=db, depth=args.depth)
        if result.get("success"):
            print_result(result)
            # Also print table if rows are available
            rows = result.get("result", {}).get("rows")
            columns = result.get("result", {}).get("columns")
            if rows and columns:
                _print_table(rows, columns)
        else:
            print(f"\n{_c('✗ 宽表构建失败', TermColor.RED)}: {result.get('error', '')}")
        return

    # 单次查询模式
    if args.question:
        db = _get_or_connect_db()
        if db is None or not db.connected:
            print(_c("✗ 无法连接数据库，退出", TermColor.RED))
            return
        question = " ".join(args.question)
        result = run_agent_query(
            question, db=db, show_thinking=not args.quiet, thread_id=args.thread
        )
        print_result(result)
        return

    # 交互模式
    db = _get_or_connect_db()
    if db is None or not db.connected:
        print(_c("✗ 无法连接数据库，退出", TermColor.RED))
        return
    llm = LLMAPI()
    linker = SchemaLinker(db)
    fewshot = DynamicFewShot()
    clarifier = Clarifier(llm)

    # Create shared Agent instance for multi-turn conversation
    agent = create_agent(
        db, llm, linker, fewshot, clarifier,
        thinking_callback=_cli_thinking_callback,
        thread_id=args.thread,
        database_name=getattr(db, "db_name", None),
    )

    print()
    print(_c("╔" + "═" * 58 + "╗", TermColor.BOLD))
    print(_c("║", TermColor.BOLD) + "  🧠 NL2SQL Agent (ReAct) — 自然语言转 SQL 智能助手"
          + " " * 4 + _c("║", TermColor.BOLD))
    print(_c("╚" + "═" * 58 + "╝", TermColor.BOLD))

    connected = sum(1 for d in db.list_databases() if d['connected'])
    total = len(db.databases)
    print(f"  {_c('数据库:', TermColor.DIM)} {_c(str(connected), TermColor.GREEN)}"
          f"/{total} 已连接")
    print(f"  {_c('LLM:', TermColor.DIM)} {_c(llm.provider, TermColor.CYAN)}")
    if linker.is_ready:
        print(f"  {_c('语义模型:', TermColor.DIM)} {_c('已就绪', TermColor.GREEN)}")
    else:
        print(f"  {_c('语义模型:', TermColor.DIM)} {_c('未加载（降级模式）', TermColor.YELLOW)}")

    print(f"\n  {_c('Agent 会自动理解表结构、检测歧义、生成并验证 SQL。', TermColor.DIM)}")
    print(f"  {_c('输入 quit / exit / q 退出', TermColor.DIM)}")
    print()

    # 示例命令
    print(f"  {_c('示例:', TermColor.BOLD)}")
    examples = [
        "查看所有客户信息",
        "消费最高的客户是谁？",
        "--topic 学生              (宽表模式)",
        "--topic 产品 --depth 3   (深层宽表)",
    ]
    for ex in examples:
        print(f"    {_c('▸', TermColor.DIM)} {ex}")
    print()

    while True:
        try:
            question = input(f"{_c('>>>', TermColor.CYAN)} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{_c('再见！', TermColor.GREEN)}")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print(f"{_c('再见！', TermColor.GREEN)}")
            break

        # Check for --topic shortcut in interactive mode
        if question.startswith("--topic "):
            parts = question.split()
            topic = parts[1] if len(parts) > 1 else ""
            depth = 2
            if "--depth" in question:
                try:
                    di = parts.index("--depth")
                    depth = int(parts[di + 1])
                except (ValueError, IndexError):
                    pass
            if topic:
                result = run_wide_table(topic, db=db, llm=llm, linker=linker, depth=depth)
                if result.get("success"):
                    print_result(result)
                    rows = result.get("result", {}).get("rows")
                    columns = result.get("result", {}).get("columns")
                    if rows and columns:
                        _print_table(rows, columns)
                continue

        # Handle context clearing command
        if question.lower() in ("/clear", "/reset"):
            agent.conversation_history.clear()
            print(f"  {_c('????????', TermColor.GREEN)}")
            continue

        result = run_agent_query(question, db=db, llm=llm, linker=linker,
                                 fewshot=fewshot, clarifier=clarifier,
                                 show_thinking=not args.quiet,
                                 agent_instance=agent,
                                 conversation_context=agent.conversation_history)
        print_result(result)


if __name__ == "__main__":
    main()
