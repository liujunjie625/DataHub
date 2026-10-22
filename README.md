# T2S
Test To SQL
# <ins>青岛大学最牛逼的团队准备进行一项名为开发Test To SQL方向agent的雷霆运动</ins> 

## 快速开始（换电脑也能跑）

**要求**：电脑上装有 Python 3.10+（推荐 3.12，需自带 tkinter）。除此之外不需要安装任何脚本。

直接运行：
```bash
python run.py        # Windows 也可以用 py run.py
```
（Windows 上如果 `python` 指向应用商店的占位符，请改用 `py run.py`。）

`run.py` 会自动识别环境：

1. 当前 Python 依赖齐全 → 直接启动 GUI；
2. 依赖不全 → 自动创建项目内的 `.venv`，安装 [requirements.txt](requirements.txt)，然后切换到 `.venv` 启动；
3. 已有可用的 `.venv` → 直接使用，不重复安装；
4. `.env` 不存在时，自动根据 `.env.example` 生成。

> 首次在别人电脑上运行需要联网安装依赖（含 PyTorch，体积较大，可能耗时较久）。之后启动就不会再安装。

> **拷贝项目时**：建议不要拷贝 `.venv/`（体积大且绑定了本机 Python 路径）；即使一起拷贝了，`run.py` 也会检测到它失效并自动重建。`.env` 含密钥，建议在新电脑上重新填写。两者均已加入 `.gitignore`。

**配置**：首次运行会自动生成 `.env`，填写以下内容后即可查询：
```
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
```
系统环境变量优先于 `.env`；也可以直接设置同名环境变量而不创建文件。

**VS Code**：按 `Ctrl+Shift+P` → `Python: Select Interpreter` → 选择项目下的 `.venv`（首次运行 `run.py` 后自动生成）。
`.vscode/settings.json` 使用 `${workspaceFolder}/.venv` 相对路径，不依赖具体电脑的安装位置。

**运行测试**：`pip install -r requirements-dev.txt`，然后 `.venv/Scripts/python -m pytest`。

## 架构升级（对齐 SQLsaber 的工程实践）

- **Agent 后端**：默认 `pydantic-ai`（`AGENT_BACKEND=pydantic`）；依赖不可用时自动回退旧实现（`AGENT_BACKEND=legacy`）。
- **模型配置**：只需改 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` 三项，即可切换任意 OpenAI 兼容服务。
- **会话线程**：每轮结束把完整消息快照覆盖写入 SQLite（`src/threads.db`）。
  - `python -m src.main --list-threads`
  - `python -m src.main --thread th_xxx "继续分析"`
  - GUI 右上角「会话」按钮可直接打开历史会话。
- **SQL 安全**：`sqlglot` AST 守卫，默认只读、自动补 LIMIT；写操作需显式 `ALLOW_DANGEROUS_SQL=1`，且 UPDATE/DELETE 必须带 WHERE。
- **结果治理**：完整结果落盘到 `src/results/`，模型只看到 12KB 预览，需要更多行用 `read_result_page` 分页读取。
- **结构化知识库**：
  - `python -m src.knowledge_cli add "营收口径" "只统计已发货订单" --db sales --sql "SELECT SUM(amount) FROM orders WHERE status='shipped'"`
  - `python -m src.knowledge_cli search "营收" --db sales`
- **工具按意图装配**：每次只发 4~6 个工具（见 `src/tools.py` 的 `TOOLSETS`）。
- **测试**：`python -m pytest`（覆盖 SQL 守卫、结果治理、会话、知识库、工具集）。
