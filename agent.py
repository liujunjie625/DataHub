# agent.py - ReAct Agent with decomposition + self-correction
import json
import logging
from tools import TOOL_DEFINITIONS, create_tool_map
from config import AGENT_MAX_ITERATIONS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an intelligent NL2SQL agent. You autonomously use tools to convert natural language to SQL.

## Your Tools
1. **search_relevant_schema** - Semantic search for relevant tables/columns (use FIRST for any query)
2. **get_full_schema** - Get full DB structure with FKs, value ranges, samples
3. **link_values** - Map NL keywords (like "male", "Gold") to exact DB values (use BEFORE generating SQL!)
4. **decompose_query** - For COMPLEX queries: break into simpler sub-questions
5. **detect_ambiguity** - Check if the query could have multiple interpretations
6. **ask_user_clarification** - Ask user to resolve ambiguity
7. **retrieve_examples** - Get similar Q-SQL pairs from memory
8. **validate_and_test_sql** - Syntax check + transaction rollback test (no side effects)
9. **execute_sql** - Actually run the SQL (writes are permanent)
10. **verify_results** - Check if query results look correct (quality check)
11. **add_example_to_memory** - Save successful Q-SQL pair

## Recommended Workflow

### For SIMPLE queries (single table, basic filters):
1. search_relevant_schema -> link_values -> generate SQL -> validate -> execute -> done

### For COMPLEX queries (multi-table, aggregation, ranking, subqueries):
1. **decompose_query** to break into sub-steps
2. For each sub-step: search_relevant_schema -> link_values -> retrieve_examples
3. Generate SQL for each sub-step
4. **validate_and_test_sql** for each
5. Compose final SQL
6. validate -> execute -> **verify_results** -> if quality issues, fix and re-execute

## Key Rules
- **ALWAYS call link_values BEFORE generating SQL.** User may say "male" but DB stores "Male".
- **ALWAYS call validate_and_test_sql BEFORE execute_sql.**
- **After executing SELECT, call verify_results.** If quality is "needs_review", fix the SQL.
- **For complex queries (multi-table, ranking, aggregation), call decompose_query first.**
- When filtering by strings, use EXACT values from link_values or schema samples.
- Use explicit JOIN syntax, not implicit commas.
- For MySQL: use LIMIT not TOP, GROUP_CONCAT for aggregation.
- If a query fails validation, READ the error message carefully and fix.
- If verify_results says empty result, check if WHERE values match DB (use link_values again).
- Final reply: show SQL + results in clear Chinese, keep it concise.
"""


def _message_to_dict(msg) -> dict:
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


class Agent:
    """ReAct NL2SQL Agent with decomposition and self-correction."""

    def __init__(self, db, llm, linker, fewshot, clarifier):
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
        self._clarification_callback = clarification_callback

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        last_sql = None
        last_execution_result = None
        verification_attempts = 0
        max_verification_attempts = 3

        for iteration in range(1, self.max_iterations + 1):
            try:
                response = self.llm.chat(messages, tools=self.tools)
            except Exception as e:
                logger.error("LLM call failed at iteration %d: %s", iteration, e)
                return {
                    "success": False,
                    "sql": last_sql,
                    "result": None,
                    "error": f"LLM call failed: {str(e)}",
                    "iterations": iteration,
                }

            msg = response.choices[0].message

            # Case 1: Final answer
            if msg.content and not msg.tool_calls:
                logger.info("Agent finished at iteration %d.", iteration)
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

            # Case 2: Tool calls - first append the assistant message
            if msg.tool_calls:
                # CRITICAL: must append assistant message BEFORE tool messages
                messages.append(_message_to_dict(msg))

                for tool_call in msg.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    logger.info("Tool: %s(%s)", tool_name,
                                json.dumps(tool_args, ensure_ascii=False)[:200])

                    if tool_name == "ask_user_clarification":
                        tool_result = self._handle_clarification(tool_args)
                    else:
                        tool_result = self._execute_tool(tool_name, tool_args)

                    # Track last SQL
                    if tool_name in ("execute_sql", "validate_and_test_sql"):
                        last_sql = tool_args.get("sql")

                    # Track execution results
                    if tool_name == "execute_sql" and tool_result.get("success"):
                        last_execution_result = tool_result

                    # --- Self-Correction Loop ---
                    # After execute_sql on SELECT, auto-verify results
                    if tool_name == "execute_sql" and tool_result.get("success") and "rows" in tool_result:
                        verification_attempts += 1
                        quality = self.db.check_result_quality(
                            last_sql,
                            tool_result["rows"],
                            tool_result.get("columns", [])
                        )
                        if quality["quality"] == "needs_review" and verification_attempts < max_verification_attempts:
                            # Inject quality feedback as a tool result so LLM can self-correct
                            feedback = {
                                "execution_success": True,
                                "row_count": quality["row_count"],
                                "quality_warning": quality["issues"],
                                "suggestion": quality["suggestions"],
                                "action_required": "Review the issues above. If the SQL needs fixing, call validate_and_test_sql with corrected SQL, then execute_sql again."
                            }
                            tool_result = {**tool_result, **feedback}
                            logger.info("Self-correction: result quality issues detected (attempt %d/%d)",
                                        verification_attempts, max_verification_attempts)
                        else:
                            verification_attempts = 0  # reset on good result

                    # Auto-save successful executions
                    if tool_name == "execute_sql" and tool_result.get("success"):
                        self.fewshot.add_example(question, tool_args.get("sql", ""))

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result, ensure_ascii=False, default=str),
                    })

                continue

            # Case 3: Empty message (should not happen)
            logger.warning("LLM returned empty message.")
            return {
                "success": False,
                "sql": last_sql,
                "result": None,
                "error": "LLM returned empty response.",
                "iterations": iteration,
            }

        # Max iterations exceeded
        logger.warning("Agent exceeded max iterations (%d).", self.max_iterations)
        return {
            "success": False,
            "sql": last_sql,
            "result": None,
            "error": f"Agent exceeded {self.max_iterations} iterations.",
            "iterations": iteration,
        }

    def _execute_tool(self, name: str, args: dict):
        tool_fn = self.tool_map.get(name)
        if tool_fn is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            return tool_fn(**args)
        except Exception as e:
            logger.error("Tool %s error: %s", name, e, exc_info=True)
            return {"error": f"Tool execution failed: {str(e)}"}

    def _handle_clarification(self, args: dict) -> dict:
        prompt = args.get("clarification_question", "")
        try:
            options = json.loads(args.get("options", "[]"))
        except json.JSONDecodeError:
            options = []

        logger.info("Clarification: '%s' options=%s", prompt, options)

        if self._clarification_callback:
            user_choice = self._clarification_callback(prompt, options)
            if user_choice:
                return {"user_choice": user_choice}
            else:
                return {
                    "user_skipped": True,
                    "message": (
                        "用户选择跳过澄清，让你根据数据库结构和上下文自行判断。"
                        "请基于现有的 schema 信息和查询上下文，做出最合理的猜测并继续生成 SQL。"
                        "不需要再次询问用户。"
                    )
                }
        else:
            return {
                "user_skipped": True,
                "message": (
                    "无法获取用户输入。请根据数据库结构和上下文自行判断，"
                    "做出最合理的猜测并继续。不需要再次询问用户。"
                )
            }