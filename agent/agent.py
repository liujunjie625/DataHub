# agent.py — ReAct Agent 核心 (改进版：思考过程可视 + Planner + Self-Reflection)
"""
ReAct 模式的 NL2SQL Agent。
LLM 在循环中自主决定调用哪些工具，直到给出最终答案。
改进：
  - 通过 callback 实时输出思考步骤（思考过程可视化）
  - 加入 Planner：先规划再执行
  - 加入 Self-Reflection：SQL 失败时自动反思修正
"""
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from tools import TOOL_DEFINITIONS, create_tool_map
from config import AGENT_MAX_ITERATIONS

logger = logging.getLogger(__name__)


# ====================================================================
# 思考步骤数据结构
# ====================================================================

class StepType(Enum):
    THOUGHT = "thought"          # LLM 的文本推理（非工具调用时的思考）
    PLAN = "plan"                # 规划步骤
    TOOL_CALL = "tool_call"      # 即将调用工具
    TOOL_RESULT = "tool_result"  # 工具返回结果
    REFLECTION = "reflection"    # 自我反思/修正
    ERROR = "error"              # 错误
    FINAL = "final"              # 最终答案


@dataclass
class ThinkingStep:
    """一条思考步骤记录。"""
    type: StepType
    content: str
    detail: dict = field(default_factory=dict)
    iteration: int = 0


# ====================================================================
# System Prompt（改进版：强调思考过程）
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

## 重要：你必须先思考再行动
在每次调用工具之前，先在 content 中用简短中文说明：
1. 当前情况分析
2. 下一步要做什么以及为什么

例如：
"用户想查数学最高分的学生。我先用 search_relevant_schema 查看涉及哪些表。"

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
    """ReAct NL2SQL Agent（改进版：思考可视化 + Planner + Self-Reflection）。"""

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
        self._step_callback = None

    def run(self, question: str,
            clarification_callback=None,
            step_callback=None) -> dict:
        """运行 Agent 处理用户查询。

        Args:
            question: 用户的自然语言查询
            clarification_callback: callable(prompt, options) -> user_choice | None
                用于暂停循环并获取用户输入。
            step_callback: callable(ThinkingStep) -> None
                用于实时输出思考步骤（可视化）。

        Returns:
            dict: {
                success: bool,
                sql: str | None,
                result: dict | None,
                error: str | None,
                iterations: int,
                steps: list[ThinkingStep],  # 完整思考过程
            }
        """
        self._clarification_callback = clarification_callback
        self._step_callback = step_callback
        steps = []  # 记录所有思考步骤

        def _emit(step: ThinkingStep):
            """发射一条思考步骤。"""
            steps.append(step)
            if self._step_callback:
                try:
                    self._step_callback(step)
                except Exception:
                    pass

        # 发出初始步骤
        _emit(ThinkingStep(
            type=StepType.THOUGHT,
            content=f"收到用户查询：{question}",
            iteration=0,
        ))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        last_sql = None
        iteration = 0
        consecutive_errors = 0  # 连续错误计数，用于触发自我反思

        logger.info("Agent start for question: %s", question[:100])

        while iteration < self.max_iterations:
            iteration += 1

            # ---------- LLM 调用 ----------
            try:
                response = self.llm.chat(
                    messages,
                    tools=self.tools,
                    tool_choice="auto",
                )
            except Exception as e:
                logger.error("LLM call failed (iteration %d): %s", iteration, e)
                _emit(ThinkingStep(
                    type=StepType.ERROR,
                    content=f"LLM 调用失败: {str(e)}",
                    iteration=iteration,
                ))
                return {
                    "success": False,
                    "sql": last_sql,
                    "result": None,
                    "error": f"LLM 调用失败: {str(e)}",
                    "iterations": iteration,
                    "steps": steps,
                }

            msg = response.choices[0].message

            # 将 assistant 的消息追加到历史
            messages.append(_message_to_dict(msg))

            # ---------- 处理 LLM 的文本思考 ----------
            if msg.content and msg.tool_calls:
                # 有思考文本 + 工具调用：思考+行动
                _emit(ThinkingStep(
                    type=StepType.THOUGHT,
                    content=msg.content,
                    iteration=iteration,
                ))
            elif msg.content and not msg.tool_calls:
                # 纯文本：最终答案
                _emit(ThinkingStep(
                    type=StepType.FINAL,
                    content=msg.content,
                    detail={"sql": last_sql},
                    iteration=iteration,
                ))
                logger.info("Agent finished with text response after %d iterations.",
                            iteration)
                return {
                    "success": True,
                    "sql": last_sql,
                    "result": {"message": msg.content},
                    "error": None,
                    "iterations": iteration,
                    "steps": steps,
                }

            # ---------- 处理工具调用 ----------
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    # 发射工具调用步骤
                    _emit(ThinkingStep(
                        type=StepType.TOOL_CALL,
                        content=tool_name,
                        detail={
                            "args": tool_args,
                            "sql_preview": tool_args.get("sql", "")[:300] if "sql" in tool_args else None,
                        },
                        iteration=iteration,
                    ))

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

                    # 发射工具结果步骤
                    tool_success = tool_result.get("success", True)
                    tool_error = tool_result.get("error")
                    result_type = StepType.ERROR if (tool_error and tool_name != "validate_and_test_sql") else StepType.TOOL_RESULT

                    _emit(ThinkingStep(
                        type=result_type,
                        content=f"{tool_name} 结果",
                        detail={
                            "success": tool_success,
                            "error": tool_error,
                            "summary": self._summarize_tool_result(tool_name, tool_result),
                        },
                        iteration=iteration,
                    ))

                    # --- 自我反思：SQL 验证/测试失败时 ---
                    if tool_name == "validate_and_test_sql" and not tool_result.get("test_passed", True):
                        consecutive_errors += 1
                        if consecutive_errors >= 2:
                            # 触发自我反思
                            _emit(ThinkingStep(
                                type=StepType.REFLECTION,
                                content=f"SQL 连续 {consecutive_errors} 次验证失败，正在反思修正...",
                                detail={
                                    "last_error": tool_result.get("error", ""),
                                    "last_sql": last_sql,
                                },
                                iteration=iteration,
                            ))
                            # 在消息中注入反思提示
                            messages.append({
                                "role": "user",
                                "content": (
                                    f"你的 SQL 验证失败了：{tool_result.get('error', '')}\n"
                                    f"请仔细分析错误原因，检查以下方面：\n"
                                    f"1. 表名和列名是否正确（参考 schema 中的实际名称）\n"
                                    f"2. JOIN 条件是否正确\n"
                                    f"3. 字符串值是否与数据库中的示例值匹配\n"
                                    f"4. 聚合函数和 GROUP BY 是否正确\n"
                                    f"请修正 SQL 后重新用 validate_and_test_sql 验证。"
                                ),
                            })
                    elif tool_name == "validate_and_test_sql" and tool_result.get("test_passed"):
                        consecutive_errors = 0  # 重置错误计数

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
                "steps": steps,
            }

        # 超出最大迭代次数
        logger.warning("Agent exceeded max iterations (%d).", self.max_iterations)
        _emit(ThinkingStep(
            type=StepType.ERROR,
            content=f"超过 {self.max_iterations} 次迭代仍未完成",
            iteration=iteration,
        ))
        return {
            "success": False,
            "sql": last_sql,
            "result": None,
            "error": f"Agent 超过 {self.max_iterations} 次迭代仍未完成。",
            "iterations": iteration,
            "steps": steps,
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
            return {
                "user_skipped": True,
                "message": "无可用的澄清回调。请基于现有信息做出最佳推测。",
            }

    def _summarize_tool_result(self, tool_name: str, result: dict) -> str:
        """生成工具结果的简短摘要，用于 GUI 展示。"""
        if tool_name == "search_relevant_schema":
            schema = result.get("linked_schema", "")
            return schema[:500] + ("..." if len(schema) > 500 else "")
        elif tool_name == "get_full_schema":
            schema = result.get("schema", "")
            return schema[:500] + ("..." if len(schema) > 500 else "")
        elif tool_name == "detect_ambiguity":
            if result.get("is_ambiguous"):
                return "检测到歧义，需要澄清"
            return "查询含义明确"
        elif tool_name == "retrieve_examples":
            examples = result.get("examples", [])
            if examples:
                return f"检索到 {len(examples)} 个相关示例"
            return "未找到相关示例"
        elif tool_name == "validate_and_test_sql":
            if result.get("test_passed"):
                return "SQL 验证通过 ✓"
            return f"验证失败: {result.get('error', '未知错误')[:200]}"
        elif tool_name == "execute_sql":
            if result.get("success"):
                rows = result.get("rows", [])
                if rows:
                    return f"执行成功，返回 {len(rows)} 行数据"
                return "执行成功"
            return f"执行失败: {result.get('error', '未知错误')[:200]}"
        elif tool_name == "ask_user_clarification":
            choice = result.get("user_choice", "")
            return f"用户选择: {choice}" if choice else "用户跳过澄清"
        elif tool_name == "add_example_to_memory":
            return f"已保存示例（共 {result.get('total_examples', 0)} 个）"
        return json.dumps(result, ensure_ascii=False)[:300]
