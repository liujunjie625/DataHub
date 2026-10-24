"""pydantic-ai 版 Agent 后端。

和旧的 agent.py 相比，这里的循环交给 pydantic-ai 框架，模型按需探索：
    list_tables → introspect_schema → execute_sql
工具不再一次全发，而是按意图装配 4~6 个（见 tools.TOOLSETS）。

会话历史用 pydantic-ai 的 ModelMessagesTypeAdapter 序列化成 JSON，
每轮结束覆盖写入 SQLite（threads 表），重启后可恢复。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from src.config import (
    AGENT_MAX_ITERATIONS,
    AGENT_TOOL_TIMEOUT,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)
from src.query_results import allows_previous_results, get_result_store
from src.threads import ThreadStore, get_thread_store
from src.tools import get_tool_definitions, TOOLSETS
from src.trace_logger import save_trace

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是 T2S，一个中文 NL2SQL 数据分析助手。你的任务是把用户的问题
变成 SQL，执行并解释结果。

## 工作方式：先探索，再查询
1. 先调用 `list_tables` 看数据库里有哪些表。
2. 只对相关的表调用 `introspect_schema`，不要盲目看全部结构。
3. 如果问题涉及业务口径（例如"营收""活跃用户"），先调用
   `search_knowledge_base` 查已保存的定义。
4. 字段名、表名必须来自工具返回的结构，禁止凭空猜测。
5. 写出 SQL 后调用 `execute_sql`。工具默认只读，并会自动补 LIMIT。SQL 方言跟随实际连接的库（MySQL 或 SQLite），优先用两者通用的写法。
6. `execute_sql` 只返回小预览和 `result_id`；需要更多行时调用
   `read_result_page(result_id, offset, limit)`。
7. 用户要统计/趋势时调用 `analyze_data`；明确要图时调用 `generate_chart`。

## 查询规则
- 列表类问题（"有哪些产品""列出客户"）必须一行一个实体，
  使用 GROUP BY 实体 ID + 名称，禁止只返回一个总数。
- 默认只允许 SELECT；INSERT/UPDATE/DELETE 会被安全守卫拦截。
- 不确定时调用 `ask_user_clarification` 问用户，不要猜。
- 每个新问题都必须重新调用 `execute_sql` 查询，不能直接复用上一轮的
  `result_id`。只有用户明确说“继续看上一轮结果 / 继续分页 /
  基于上次结果”时，才允许用 `read_result_page` 读取旧结果。
- 最终回答用中文，先说结论，再给关键数字，不要复述工具调用过程。
"""


@dataclass
class AgentContext:
    """一次运行内的共享状态（工具通过闭包访问它）。"""

    tool_map: dict
    clarification_callback: Callable[[str, list], str | None] | None = None
    thinking_callback: Callable[..., None] | None = None
    last_sql: str | None = None
    last_result_id: str | None = None
    chart_images: list[str] = field(default_factory=list)
    # 本轮 execute_sql 生成的结果；read_result_page 默认只能读这些。
    current_result_ids: set[str] = field(default_factory=set)
    allow_previous_results: bool = False

    def think(self, icon: str, title: str, detail: str = "", status: str = "info") -> None:
        if self.thinking_callback:
            try:
                self.thinking_callback(icon, title, detail, status)
            except Exception:  # noqa: BLE001 - 界面回调失败不影响查询
                pass

    def call(self, name: str, args: dict) -> dict:
        if name == "read_result_page":
            result_id = args.get("result_id")
            if (
                result_id
                and result_id not in self.current_result_ids
                and not self.allow_previous_results
            ):
                return {
                    "error": (
                        "该 result_id 来自之前的查询，当前是新的问题。"
                        "请重新调用 execute_sql 查询最新结果。"
                    ),
                    "hint": (
                        "只有用户明确要求“继续看上一轮结果 / 继续分页 / "
                        "基于上次结果”时，才允许读取旧结果。"
                    ),
                }

        self.think("🔧", f"调用工具：{name}", _brief(args))
        fn = self.tool_map.get(name)
        if fn is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            result = fn(**args)
        except Exception as exc:  # noqa: BLE001 - 工具异常转为可读错误
            logger.error("Tool %s failed: %s", name, exc, exc_info=True)
            return {"error": f"工具执行失败：{exc}"}

        if name == "execute_sql":
            self.last_sql = args.get("sql")
            if isinstance(result, dict) and result.get("result_id"):
                self.last_result_id = result["result_id"]
                self.current_result_ids.add(result["result_id"])
        if name == "generate_chart" and isinstance(result, dict):
            if result.get("success") and result.get("image_path"):
                self.chart_images.append(result["image_path"])
        if name == "ask_user_clarification":
            return result

        self.think("📤", f"工具返回：{name}", _brief_result(result))
        return _jsonable(result)


def _brief(args: dict) -> str:
    try:
        text = json.dumps(args, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        text = str(args)
    return text[:300] + ("……" if len(text) > 300 else "")


def _brief_result(result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)[:300]
    if "error" in result:
        return f"错误：{result['error']}"[:300]
    for key in ("row_count", "count", "message", "hint", "formatted_context"):
        if key in result:
            return str(result[key])[:300]
    return _brief(result)


def _jsonable(value: Any) -> Any:
    """把 Decimal/date/Row 等转成可序列化的结构。"""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:  # noqa: BLE001
        return {"result": str(value)}


def _build_tools(runtime: AgentContext) -> list:
    """按当前意图生成工具函数（pydantic-ai 用函数签名生成 schema）。"""

    def list_databases() -> dict:
        """列出所有数据库及其表。只在用户问"有哪些库/表结构"时使用。"""
        return runtime.call("list_databases", {})

    def list_tables() -> dict:
        """列出数据库中的全部表名。探索新问题时先调用它。"""
        return runtime.call("list_tables", {})

    def introspect_schema(table: str) -> dict:
        """查看一张表的字段、类型、是否可空、主键。table 例如 orders 或 sales_db.orders。"""
        return runtime.call("introspect_schema", {"table": table})

    def search_relevant_schema(query: str) -> dict:
        """用语义检索找出与问题相关的表和字段（适合中英文混合的描述）。"""
        return runtime.call("search_relevant_schema", {"query": query})

    def execute_sql(sql: str) -> dict:
        """执行一条只读 SQL。工具会自动补 LIMIT，并且只返回小预览和 result_id。"""
        return runtime.call("execute_sql", {"sql": sql})

    def read_result_page(result_id: str, offset: int = 0, limit: int = 100) -> dict:
        """读取完整查询结果的某一页。offset 从 0 开始，limit 最大 1000。"""
        return runtime.call(
            "read_result_page",
            {"result_id": result_id, "offset": offset, "limit": limit},
        )

    def analyze_data(columns: str, rows_json: str) -> dict:
        """对查询结果做统计分析：均值、中位数、分位数、异常值、相关性、趋势。"""
        return runtime.call(
            "analyze_data", {"columns": columns, "rows_json": rows_json}
        )

    def generate_chart(
        columns: str,
        rows_json: str,
        chart_type: str = "bar",
        title: str = "",
    ) -> dict:
        """根据查询结果画图，chart_type 可选 bar / line / pie / scatter。"""
        return runtime.call(
            "generate_chart",
            {
                "columns": columns,
                "rows_json": rows_json,
                "chart_type": chart_type,
                "title": title,
            },
        )

    def search_knowledge_base(query: str) -> dict:
        """检索已保存的业务口径、指标定义和 SQL 模式。"""
        return runtime.call("search_knowledge_base", {"query": query})

    def discover_table_relations(table: str, depth: int = 2) -> dict:
        """沿外键关系找出与某张表相关的表（深度 1-3）。"""
        return runtime.call(
            "discover_table_relations", {"table": table, "depth": depth}
        )

    def build_wide_table(table: str, depth: int = 2) -> dict:
        """以某张表为中心生成宽表 JOIN SQL。"""
        return runtime.call("build_wide_table", {"table": table, "depth": depth})

    def ask_user_clarification(clarification_question: str, options: str) -> dict:
        """向用户提问澄清。options 是 JSON 数组字符串，提供 2-3 个互斥选项。"""
        if runtime.clarification_callback:
            try:
                opts = json.loads(options) if isinstance(options, str) else list(options)
            except (ValueError, TypeError):
                opts = []
            choice = runtime.clarification_callback(clarification_question, opts)
            if choice:
                return {"user_choice": choice}
            return {
                "user_skipped": True,
                "message": "用户选择跳过澄清，请基于现有信息做出最合理的判断并继续。",
            }
        return {
            "user_skipped": True,
            "message": "无法获取用户输入，请基于现有信息继续。",
        }

    available = {
        "list_databases": list_databases,
        "list_tables": list_tables,
        "introspect_schema": introspect_schema,
        "search_relevant_schema": search_relevant_schema,
        "execute_sql": execute_sql,
        "read_result_page": read_result_page,
        "analyze_data": analyze_data,
        "generate_chart": generate_chart,
        "search_knowledge_base": search_knowledge_base,
        "discover_table_relations": discover_table_relations,
        "build_wide_table": build_wide_table,
        "ask_user_clarification": ask_user_clarification,
    }
    return available


class PydanticAgent:
    """与旧 Agent 保持相同 run() 接口的 pydantic-ai 实现。"""

    def __init__(
        self,
        db,
        llm=None,
        linker=None,
        fewshot=None,
        clarifier=None,
        thinking_callback=None,
        max_history_turns: int = 5,
        thread_store: ThreadStore | None = None,
        thread_id: str | None = None,
        database_name: str | None = None,
    ) -> None:
        from src.tools import create_tool_map

        self.db = db
        self.llm = llm
        self.linker = linker
        self.fewshot = fewshot
        self.clarifier = clarifier
        self._thinking_callback = thinking_callback
        self.max_history_turns = max_history_turns
        self.tool_map = create_tool_map(db, linker, fewshot, clarifier, llm)
        self.conversation_history: list[dict] = []
        self.thread_store = thread_store or get_thread_store()
        self.thread_id = thread_id
        self.database_name = database_name
        self._history_loaded = False
        self._message_history: list = []

    # ------------------------------------------------------------------
    # 会话历史
    # ------------------------------------------------------------------
    def _load_thread(self) -> list:
        if self._history_loaded:
            return self._message_history
        self._history_loaded = True
        if not self.thread_id:
            return []
        raw = self.thread_store.load_raw(self.thread_id)
        if not raw:
            return []
        try:
            self._message_history = list(
                ModelMessagesTypeAdapter.validate_json(raw["messages_json"])
            )
            logger.info(
                "恢复会话 %s：%d 条历史消息", self.thread_id, len(self._message_history)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("恢复会话失败（%s），将开始新会话：%s", self.thread_id, exc)
            self._message_history = []
        return self._message_history

    def _persist(self, messages: list, summary: str, question: str = "") -> None:
        try:
            if not self.thread_id:
                # 会话标题用用户问题，而不是模型回答；列表里更容易辨认。
                title = " ".join((question or summary or "新会话").split())[:40]
                created = self.thread_store.create(
                    title=title,
                    database_name=self.database_name,
                    model_name=LLM_MODEL,
                )
                self.thread_id = created.id
            payload = ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8")
            self.thread_store.save(
                self.thread_id,
                payload,
                database_name=self.database_name,
                model_name=LLM_MODEL,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("保存会话失败：%s", exc)

    def new_thread(self) -> str:
        created = self.thread_store.create(
            database_name=self.database_name, model_name=LLM_MODEL
        )
        self.thread_id = created.id
        self._message_history = []
        self._history_loaded = True
        return created.id

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def run(
        self,
        question: str,
        clarification_callback=None,
        conversation_context: list | None = None,
        intent: str | None = None,
    ) -> dict:
        started = time.time()
        runtime = AgentContext(
            tool_map=self.tool_map,
            clarification_callback=clarification_callback,
            thinking_callback=self._thinking_callback,
            allow_previous_results=allows_previous_results(question),
        )

        intent = intent or self._guess_intent(question)
        tool_defs = get_tool_definitions(intent)
        tool_names = {t["function"]["name"] for t in tool_defs}
        all_tools = _build_tools(runtime)
        tools = [fn for name, fn in all_tools.items() if name in tool_names]

        runtime.think(
            "🚀",
            "开始处理查询",
            f"意图：{intent}；本次加载 {len(tools)} 个工具",
        )

        try:
            model = self._build_model()
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "sql": None,
                "result": None,
                "error": f"模型初始化失败：{exc}",
                "iterations": 0,
            }

        agent = Agent(
            model,
            system_prompt=SYSTEM_PROMPT,
            tools=tools,
            retries=1,
            tool_timeout=AGENT_TOOL_TIMEOUT,
        )

        history = self._load_thread()
        try:
            result = agent.run_sync(
                question,
                message_history=history or None,
                usage_limits=UsageLimits(request_limit=AGENT_MAX_ITERATIONS),
                timeout=120,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("pydantic-ai run failed: %s", exc, exc_info=True)
            runtime.think("❌", "查询失败", str(exc)[:300], status="error")
            save_trace(
                question=question,
                sql=runtime.last_sql,
                schema_used="",
                result_summary=None,
                success=False,
                error=str(exc),
                iterations=0,
            )
            return {
                "success": False,
                "sql": runtime.last_sql,
                "result": None,
                "error": str(exc),
                "iterations": 0,
            }

        answer = result.output if isinstance(result.output, str) else str(result.output)
        messages = list(result.all_messages())
        self._message_history = messages
        self._persist(messages, answer, question)

        # 完整结果从落盘文件里取回，供界面展示
        rows = None
        columns = None
        if runtime.last_result_id:
            try:
                data = get_result_store().load(runtime.last_result_id)
                rows = data.get("rows")
                columns = data.get("columns")
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取完整结果失败：%s", exc)

        self.conversation_history.append(
            {"question": question, "summary": answer[:300], "sql": runtime.last_sql or ""}
        )
        if len(self.conversation_history) > self.max_history_turns * 2:
            self.conversation_history = self.conversation_history[-self.max_history_turns:]

        runtime.think("✨", "查询处理完成", "已生成最终结果", status="done")
        save_trace(
            question=question,
            sql=runtime.last_sql,
            schema_used="",
            result_summary=answer,
            success=True,
            error=None,
            iterations=len(result.new_messages()),
        )

        return {
            "success": True,
            "sql": runtime.last_sql,
            "result": {
                "message": answer,
                "rows": rows,
                "columns": columns,
                "chart_images": runtime.chart_images or None,
                "column_translations": None,
            },
            "error": None,
            "iterations": len(result.new_messages()),
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _build_model(self) -> OpenAIChatModel:
        import os

        api_key = os.getenv("LLM_API_KEY", LLM_API_KEY)
        base_url = os.getenv("LLM_BASE_URL", LLM_BASE_URL)
        model_name = os.getenv("LLM_MODEL", LLM_MODEL)
        if not api_key or not base_url or not model_name:
            raise RuntimeError(
                "缺少 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，请先配置。"
            )
        provider = OpenAIProvider(base_url=base_url, api_key=api_key)
        return OpenAIChatModel(model_name, provider=provider)

    @staticmethod
    def _guess_intent(question: str) -> str:
        """和旧版一致的轻量意图判断：只用于选择工具集，不影响回答。"""
        q = question or ""
        if any(k in q for k in ("有哪些数据库", "有哪些表", "所有表", "表结构", "库结构")):
            return "schema"
        if any(k in q for k in ("所有信息", "完整视图", "全部数据", "关联起来", "宽表")):
            return "wide"
        if any(k in q for k in ("图表", "画图", "折线", "柱状", "饼图", "可视化")):
            return "chart"
        if any(k in q for k in ("有哪些", "列出", "显示所有", "都有什么")):
            return "listing"
        if any(k in q for k in ("什么是", "解释", "定义", "口径")):
            return "knowledge"
        return "analytics"
