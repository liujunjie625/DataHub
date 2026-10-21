# T2S
Test To SQL
# <ins>青岛大学最牛逼的团队准备进行一项名为开发Test To SQL方向agent的雷霆运动</ins> 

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
