# agent.py — ReAct Agent 核心
"""
ReAct 模式的 NL2SQL Agent。
LLM 在循环中自主决定调用哪些工具，直到给出最终答案。
"""
import json
import logging
from tools import TOOL_DEFINITIONS, create_tool_map
from config import AGENT_MAX_ITERATIONS

logger = logging.getLogger(__name__)

# ====================================================================
# System Prompt
# ====================================================================

SYSTEM_PROMPT = """你是一个智能 SQL 生成助手，能够自主使用工具来完成自然语言到 SQL 的转换。

## 你的能力
你拥有一组工具，可以：
- search_relevant_schema: 语义搜索与查询相关的表和列（推荐优先使用，比完整 schema 更高效）
- get_full_schema: 获取完整的数据库结构（含外键和文本列的示例值）
- detect_ambiguity: 检测用户查询是否存在歧义
- ask_user_clarification: 向用户询问以澄清歧义
- retrieve_examples: 检索类似的 Q&A-SQL 示例作为参考
- validate_and_test_sql: 验证 SQL 语法并在回滚事务中测试执行（无副作用）
- execute_sql: 真实执行 SQL（INSERT/UPDATE/DELETE 会生效）
- add_example_to_memory: 保存成功的 Q-SQL 对到示例库

## 推荐工作流程
1. 用 search_relevant_schema 了解涉及哪些表和列
2. 如果查询可能有多重理解，用 detect_ambiguity 检查歧义
3. 如果存在歧义，用 ask_user_clarification 向用户确认
4. 用 retrieve_examples 获取类似示例作为参考
5. 基于 schema 和示例生成 SQL
6. 用 validate_and_test_sql 验证并测试 SQL
7. 如果验证或测试失败，分析错误并修正（可多次尝试验证）
8. 确认无误后用 execute_sql 执行

## 关键规则
- 始终先验证再执行 SQL，不要跳过 validate_and_test_sql
- 涉及字符串过滤时，检查 schema 中的示例值，匹配数据库中真实存在的数据
- 涉及多表查询时使用 JOIN，注意外键关系
- DELETE/UPDATE 之前特别注意外键约束，先操作子表再操作父表
- 如果 SQL 执行返回了错误，仔细阅读错误信息并修正 SQL
- 最终回复用户时用中文，简洁清晰地呈现查询结果
- 你可以灵活跳过不必要的步骤（如简单查询无需检索示例、明确查询无需澄清）"""

# ====================================================================
# 消息序列化工具
# ====================================================================


def _message_to_dict(msg) -> dict:
    """将 OpenAI message 对象转为可追加到 messages 列表的 dict。"""
    d = {"role": msg.role}
    if msg.content:
        d["content"] = msg.content
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return d


# ====================================================================
# Agent 类
# ====================================================================


class Agent:
    """ReAct NL2SQL Agent。"""

    def __init__(self, db, llm, linker, fewshot, clarifier):
        """初始化 Agent。

        Args:
            db: Database 实例
            llm: LLMAPI 实例
            linker: SchemaLinker 实例
            fewshot: DynamicFewShot 实例
            clarifier: Clarifier 实例
        """
        self.db = db
        self.llm = llm
        self.linker = linker
        self.fewshot = fewshot
        self.clarifier = clarifier
        self.max_iterations = AGENT_MAX_ITERATIONS
        self.tools = TOOL_DEFINITIONS
        self.tool_map = create_tool_map(db, linker, fewshot, clarifier)
        self._clarification_callback = None

    def run(self, question: str, clarification_callback=None) -> dict:
        """运行 Agent 处理用户查询。

        Args:
            question: 用户的自然语言查询
            clarification_callback: callable(prompt, options) -> user_choice | None
                用于暂停循环并获取用户输入。
                CLI 模式: 包装 input()
                GUI 模式: 包装 _show_clarification_dialog()

        Returns:
            dict: {
                success: bool,
                sql: str | None,
                result: dict | None,   # {message, rows, columns} —
                                       # rows/columns 来自 execute_sql 的实际返回数据
                error: str | None,
                iterations: int,
            }
        """
        self._clarification_callback = clarification_callback

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        last_sql = None
        last_execution_result = None   # 保存最后一次 execute_sql 的结果（含 rows/columns）
        iteration = 0

        logger.info("Agent start: '%s'", question)

        while iteration < self.max_iterations:
            iteration += 1
            logger.info("--- Agent iteration %d/%d ---",
                        iteration, self.max_iterations)

            try:
                response = self.llm.chat(
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                )
            except Exception as e:
                logger.error("LLM chat error at iteration %d: %s", iteration, e)
                return {
                    "success": False,
                    "sql": last_sql,
                    "result": None,
                    "error": f"LLM 调用失败: {e}",
                    "iterations": iteration,
                }

            msg = response.choices[0].message

            # 将 assistant 的消息追加到历史
            messages.append(_message_to_dict(msg))

            # Case 1: LLM 返回文本内容（无 tool_calls）— 最终答案
            if msg.content and not msg.tool_calls:
                logger.info("Agent finished with text response after %d iterations.",
                            iteration)
                return {
                    "success": True,
                    "sql": last_sql,
                    "result": {
                        "message": msg.content,
                        "rows": last_execution_result.get("rows") if last_execution_result else None,
                        "columns": last_execution_result.get("columns") if last_execution_result else None,
                    },
                    "error": None,
                    "iterations": iteration,
                }

            # Case 2: LLM 请求调用工具
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    logger.info("Tool called: %s(%s)", tool_name,
                                json.dumps(tool_args, ensure_ascii=False)[:200])

                    # --- 特殊处理：ask_user_clarification ---
                    if tool_name == "ask_user_clarification":
                        tool_result = self._handle_clarification(tool_args)
                    else:
                        tool_result = self._execute_tool(tool_name, tool_args)

                    # 跟踪最后生成的 SQL
                    if tool_name in ("execute_sql", "validate_and_test_sql"):
                        last_sql = tool_args.get("sql")

                    # 保存 execute_sql 的实际查询结果（含 rows/columns）
                    if tool_name == "execute_sql" and tool_result.get("success"):
                        last_execution_result = tool_result

                    # 执行成功后自动保存示例
                    if tool_name == "execute_sql" and tool_result.get("success"):
                        self.fewshot.add_example(question,
                                                 tool_args.get("sql", ""))

                    # 将工具结果追加到消息历史
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result,
                                              ensure_ascii=False,
                                              default=str),
                    })

                # 循环继续 — LLM 获取工具结果后自行决定下一步
                continue

            # Case 3: 既无 content 也无 tool_calls（不应发生）
            logger.warning("LLM returned empty message without tool calls.")
            return {
                "success": False,
                "sql": last_sql,
                "result": None,
                "error": "LLM 返回了空响应。",
                "iterations": iteration,
            }

        # 超出最大迭代次数
        logger.warning("Agent exceeded max iterations (%d).", self.max_iterations)
        return {
            "success": False,
            "sql": last_sql,
            "result": None,
            "error": f"Agent 超过 {self.max_iterations} 次迭代仍未完成。",
            "iterations": iteration,
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _execute_tool(self, name: str, args: dict):
        """执行非特殊的工具调用。"""
        tool_fn = self.tool_map.get(name)
        if tool_fn is None:
            return {"error": f"未知工具: {name}"}
        try:
            return tool_fn(**args)
        except Exception as e:
            logger.error("Tool %s error: %s", name, e, exc_info=True)
            return {"error": f"工具执行失败: {str(e)}"}

    def _handle_clarification(self, args: dict) -> dict:
        """处理 ask_user_clarification 特殊工具：暂停循环获取用户输入。"""
        prompt = args.get("clarification_question", "")
        try:
            options = json.loads(args.get("options", "[]"))
        except json.JSONDecodeError:
            options = []

        logger.info("Clarification requested: '%s' options=%s", prompt, options)

        if self._clarification_callback:
            user_choice = self._clarification_callback(prompt, options)
            if user_choice:
                return {"user_choice": user_choice}
            else:
                return {"user_skipped": True,
                        "message": "用户选择跳过澄清。"}
        else:
            # 无回调注册：告知 LLM 无法获取用户输入
            return {
                "user_skipped": True,
                "message": "无可用的澄清回调。请基于现有信息做出最佳推测。",
            }
