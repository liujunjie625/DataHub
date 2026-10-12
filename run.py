# run.py - 项目根目录入口
"""T2S (Test to SQL) — 自然语言转 SQL 智能查询助手

点「运行」按钮或执行 `python run.py`，直接展开图形界面。

本文件放在项目根目录，因此 `from src.gui import ...` 可直接解析
（运行脚本时 Python 会把脚本所在目录放进 sys.path[0]）。

命令行模式请改用:
    python -m src.main                      交互模式
    python -m src.main "查询数学最高分"        单次查询
    python -m src.main --topic 学生           宽表模式
"""
import sys

from src.gui import gui

if __name__ == "__main__":
    sys.exit(gui())
 