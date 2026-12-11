# T2S
Test To SQL
# <ins>青岛大学最牛逼的团队准备进行一项名为开发Test To SQL方向agent之后又进化成获取所有数据的DataHub的雷霆运动</ins> 

## 快速开始（换电脑也能跑）

**要求**：电脑上装有 Python 3.10+（推荐 3.12，需自带 tkinter）。除此之外不需要安装任何脚本。

直接运行：
```bash
python run.py        # Windows 也可以用 py run.py
```
（Windows 上如果 `python` 指向应用商店的占位符，请改用 `py run.py`。）

`run.py` 会自动识别环境：

1. 当前 Python 依赖齐全 → 直接启动 GUI；
2. 依赖不全 → 直接用当前 Python 执行 `pip install -r requirements.txt`（安装到系统环境，**不创建虚拟环境**），装完继续启动；
3. `.env` 不存在时，自动根据 `.env.example` 生成。

> 首次在别人电脑上运行需要联网安装依赖（含 PyTorch，体积较大，可能耗时较久）。之后启动就不会再安装。

> **拷贝项目时**：不需要拷贝 `.venv/`（`run.py` 不使用它；如需虚拟环境请自行创建并安装依赖）。`.env` 含密钥，建议在新电脑上重新填写。两者均已加入 `.gitignore`。

**配置**：首次运行会自动生成 `.env`，填写以下内容后即可查询：
```
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```
系统环境变量优先于 `.env`；也可以直接设置同名环境变量而不创建文件。

**VS Code**：按 `Ctrl+Shift+P` → `Python: Select Interpreter` → 选择运行 `run.py` 时所用的系统 Python（如需隔离环境，可自行创建 `.venv` 并在其中安装依赖）。

**运行测试**：`pip install -r requirements-dev.txt`，然后 `python -m pytest`。

## 架构升级（对齐 SQLsaber 的工程实践）

- **数据源**：除 MySQL 外支持 SQLite 文件——`SQLITE_DATABASE` / `SQLITE_DATABASES`（分号分隔）
  或在 `DATABASES` JSON 里指定 `"engine":"sqlite"`；CLI 连接对话框也可选 sqlite。
  Spider / BIRD 等公开基准就是 SQLite 文件，可直接挂上评测。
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
- **长期记忆（few-shot 案例库）**：每题开始前用 embedding 检索最相似的 top-K 历史成功
  问答注入 system prompt（"参考案例"区，仅作写法参考、禁止照抄表/列/值）；答完自动把
  `问题→SQL` 沉淀到 `src/fewshot_auto.json`（自动学习），**Git 里的种子文件
  `src/fewshot_examples.json` 运行时只读、永不被改**。自动案例去重 + FIFO 上限。
  环境变量：`FEWSHOT_AUTO_INJECT`（注入开关，默认开）、`FEWSHOT_AUTO_LEARN`
  （沉淀开关，默认开；评测脚本自动置 0 防跨题污染）、`FEWSHOT_TOP_K`（默认 3）、
  `FEWSHOT_MIN_SIM`（相似度阈值，默认 0.35）、`FEWSHOT_MAX_AUTO`（自动案例上限，默认 500）。
- **工具按意图装配**：每次只发 4~6 个工具（见 `src/tools.py` 的 `TOOLSETS`）。
- **测试**：`python -m pytest`（覆盖 SQL 守卫、结果治理、会话、知识库、工具集）。
