# run.py - 项目根目录入口
"""T2S (Test to SQL) — 自然语言转 SQL 智能查询助手

直接运行本文件即可：

    python run.py          # Windows 也可以双击 / 用 py run.py

换到别人的电脑时不需要任何安装脚本：

1. 检查当前 Python 是否已装齐依赖；
2. 缺依赖时自动创建项目内的 .venv 并安装 requirements.txt；
3. 自动切换到 .venv 解释器启动 GUI；
4. 如果当前 Python 依赖完整，则直接使用它，不额外创建环境。

前提：电脑上已安装 Python 3.10+（推荐 3.12），且自带 tkinter。
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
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
# 环境检测与自动安装
# ---------------------------------------------------------------------------

def _venv_python() -> Path:
    """返回虚拟环境里的 Python 路径（兼容 Windows / macOS / Linux）。"""
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _missing_modules(python: str | None = None) -> list[str]:
    """返回缺失的依赖模块名。

    不传 python 时检查当前解释器；传入路径时启动该解释器检查。
    """
    if python is None:
        missing = []
        for name in REQUIRED_MODULES:
            try:
                if importlib.util.find_spec(name) is None:
                    missing.append(name)
            except (ImportError, ValueError):
                missing.append(name)
        return missing

    code = (
        "import importlib.util\n"
        f"mods = {REQUIRED_MODULES!r}\n"
        "out = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        if importlib.util.find_spec(m) is None:\n"
        "            out.append(m)\n"
        "    except Exception:\n"
        "        out.append(m)\n"
        "print('\\n'.join(out))\n"
    )
    try:
        result = subprocess.run(
            [python, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return list(REQUIRED_MODULES)
    if result.returncode != 0:
        return list(REQUIRED_MODULES)
    return [line for line in result.stdout.splitlines() if line.strip()]


def _fail(message: str) -> None:
    print(f"\n[错误] {message}")
    try:
        if sys.stdin and sys.stdin.isatty():
            input("按回车键退出...")
    except Exception:
        pass
    raise SystemExit(1)


def _venv_usable(python: Path) -> bool:
    """检查虚拟环境的解释器能不能真正运行（防止拷贝自其他电脑）。"""
    if not python.is_file():
        return False
    try:
        result = subprocess.run(
            [str(python), "-c", "import sys"],
            capture_output=True,
            timeout=60,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _create_venv() -> None:
    print("正在创建虚拟环境 .venv ...")
    try:
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])
    except (subprocess.CalledProcessError, OSError) as exc:
        _fail(
            f"创建虚拟环境失败：{exc}\n"
            "请确认已安装 Python 3.10+，并且项目目录有写入权限。\n"
            "Linux 可能还需要安装 python3-venv。"
        )


def _rebuild_venv() -> None:
    """旧 .venv 无法使用时（例如整个文件夹从别的电脑拷贝过来）重建。"""
    backup = VENV_DIR.with_name(".venv.broken")
    print("检测到 .venv 在当前电脑不可用（可能拷贝自其他电脑），正在重建 ...")
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    try:
        VENV_DIR.rename(backup)
    except OSError:
        shutil.rmtree(VENV_DIR, ignore_errors=True)
    _create_venv()


def _install_requirements(venv_python: Path) -> None:
    if not REQUIREMENTS.is_file():
        _fail(f"找不到依赖清单：{REQUIREMENTS}")

    print("首次运行需要安装依赖，可能需要几分钟到几十分钟（含 PyTorch），请耐心等待 ...")
    sys.stdout.flush()
    try:
        subprocess.check_call(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"]
        )
    except (subprocess.CalledProcessError, OSError):
        print("[提示] pip 升级失败，继续尝试安装依赖 ...")

    try:
        subprocess.check_call(
            [str(venv_python), "-m", "pip", "install", "-r", str(REQUIREMENTS)]
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        _fail(
            f"依赖安装失败：{exc}\n"
            "请检查网络连接后重新运行本文件。"
        )


def _reexec(python: Path) -> None:
    """用指定解释器重新启动本脚本（安装完依赖后切到 .venv）。"""
    print(f"已切换到虚拟环境解释器：{python}")
    sys.stdout.flush()
    code = subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(code)


def _ensure_environment() -> None:
    """确保依赖齐全：能直接用就直用，否则自动建 .venv 并安装。"""
    if not _missing_modules():
        return  # 当前解释器已经装齐依赖，直接用

    venv_python = _venv_python()

    if _venv_usable(venv_python):
        if not _missing_modules(str(venv_python)):
            # 已有可用的 .venv，直接切过去
            if Path(sys.executable).resolve() != venv_python.resolve():
                _reexec(venv_python)
            return
    elif VENV_DIR.exists():
        # .venv 存在但解释器跑不起来：多为从别的电脑整体拷贝导致
        _rebuild_venv()
    else:
        _create_venv()

    _install_requirements(venv_python)

    still_missing = _missing_modules(str(venv_python))
    if still_missing:
        _fail("依赖安装后仍然缺失：" + ", ".join(still_missing))

    backup = VENV_DIR.with_name(".venv.broken")
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

    if Path(sys.executable).resolve() == venv_python.resolve():
        return
    _reexec(venv_python)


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
