# run.py - 项目根目录入口
"""数桥 DataBridge — 多平台数据助手（原 T2S NL2SQL 引擎升级为 数据库/Excel·CSV/HTTP 一体取数）

直接运行本文件即可：

    python run.py          # Windows 也可以双击 / 用 py run.py

换到别人的电脑时不需要任何安装脚本：

1. 检查当前 Python 是否已装齐依赖；
2. 缺依赖时直接用当前 Python 执行 pip install -r requirements.txt
   （安装到系统环境，不创建虚拟环境）；
3. 安装完成后在当前解释器中启动 GUI。

前提：电脑上已安装 Python 3.10+（推荐 3.12），且自带 tkinter。
"""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"

# 只要其中任何一个缺失，就认为当前环境不完整
REQUIRED_MODULES = (
    "sqlglot",
    "sqlalchemy",
    "pymysql",
    "openai",
    "requests",
    "httpx",
    "numpy",
    "sklearn",
    "sentence_transformers",
    "huggingface_hub",
    "matplotlib",
    "PIL",
    "pydantic_ai",
)


# ---------------------------------------------------------------------------
# 环境检测与安装
# ---------------------------------------------------------------------------

def _missing_modules() -> list[str]:
    """返回当前解释器缺失的依赖模块名。"""
    missing = []
    for name in REQUIRED_MODULES:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):
            missing.append(name)
    return missing


def _fail(message: str) -> None:
    print(f"\n[错误] {message}")
    try:
        if sys.stdin and sys.stdin.isatty():
            input("按回车键退出...")
    except Exception:
        pass
    raise SystemExit(1)


def _install_requirements() -> None:
    if not REQUIREMENTS.is_file():
        _fail(f"找不到依赖清单：{REQUIREMENTS}")

    print("首次运行需要安装依赖，可能需要几分钟到几十分钟（含 PyTorch），请耐心等待 ...")
    sys.stdout.flush()
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade", "pip"]
        )
    except (subprocess.CalledProcessError, OSError):
        print("[提示] pip 升级失败，继续尝试安装依赖 ...")

    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)]
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        _fail(
            f"依赖安装失败：{exc}\n"
            "常见原因与处理：\n"
            "  1. 网络超时：检查网络连接后重新运行本文件；\n"
            "  2. 提示 WinError 32 / 另一个程序正在使用此文件：\n"
            "     先关闭正在运行的 T2S 窗口及其他 Python 程序（包括 Jupyter、Spyder）；\n"
            "  3. 提示没有写入权限：改用下面的命令安装到当前用户目录：\n"
            f"     {sys.executable} -m pip install --user -r {REQUIREMENTS}"
        )


def _ensure_environment() -> None:
    """确保依赖齐全：缺什么就直接安装到当前 Python 环境。"""
    missing = _missing_modules()
    if not missing:
        return  # 当前解释器已经装齐依赖，直接用

    print("检测到当前 Python 缺少依赖：" + ", ".join(missing))
    _install_requirements()

    # pip 在子进程中安装，清掉导入缓存后再检查一遍
    importlib.invalidate_caches()
    still_missing = _missing_modules()
    if still_missing:
        _fail("依赖安装后仍然缺失：" + ", ".join(still_missing))


def _ensure_env_file() -> None:
    """首次运行时根据 .env.example 生成 .env，避免用户手动复制。"""
    env_path = ROOT / ".env"
    example = ROOT / ".env.example"
    if env_path.exists() or not example.is_file():
        return
    try:
        env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        print("[提示] 已自动创建 .env，请填写 LLM_API_KEY 等配置后再查询。")
    except OSError:
        pass  # 只读目录等情况下不阻塞启动


def main() -> int:
    if sys.version_info < (3, 10):
        print(f"需要 Python 3.10 或更高版本，当前为 {sys.version.split()[0]}")
        return 1

    _ensure_env_file()
    _ensure_environment()

    try:
        import tkinter  # noqa: F401 - 仅检查 GUI 依赖是否可用
    except ImportError:
        _fail(
            "当前 Python 缺少 tkinter（GUI 必需）。\n"
            "Windows / macOS 请使用官方 Python 安装包；"
            "Linux 可执行 sudo apt install python3-tk。"
        )

    from src.gui import gui

    return gui()


if __name__ == "__main__":
    sys.exit(main())
