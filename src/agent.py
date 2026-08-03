# agent.py - ReAct Agent with decomposition + self-correction
import json
import logging
from src.tools import TOOL_DEFINITIONS, create_tool_map
from src.trace_logger import save_trace
from src.config import AGENT_MAX_ITERATIONS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an intelligent NL2SQL agent. You autonomously use tools to convert natural language to SQL.

## Your Tools
0. **list_databases** - List all available databases and their tables (use FIRST to understand the data landscape)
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

## Multi-Database Support
You may have access to MULTIPLE databases at once. Tables are referenced as `database.table`.
- Use **list_databases** to see what's available.
- Use fully-qualified names (`db.table`) when the same table name appears in multiple databases.
- For cross-database JOINs, use `SELECT ... FROM db1.table1 JOIN db2.table2 ON ...`.
- If the user doesn't specify a database, pick the most relevant one based on context.

## Recommended Workflow

### For SIMPLE queries (single table, basic filters):
1. list_databases (if first query) -> search_relevant_schema -> link_values -> generate SQL -> validate -> execute -> done

### For COMPLEX queries (multi-table, aggregation, ranking, subqueries):
1. **decompose_query** to break into sub-steps
2. ⚠️ **CHECK ambiguities**: if the result has non-empty `ambiguities` array, call **ask_user_clarification** for each one immediately. DO NOT proceed until all ambiguities are resolved.
3. For each sub-step: search_relevant_schema -> link_values -> retrieve_examples
4. Generate SQL for each sub-step
5. **validate_and_test_sql** for each
6. Compose final SQL
7. validate -> execute -> **verify_results** -> if quality issues, fix and re-execute

## ⛔ SAFETY RULES (CRITICAL)
- You can ONLY generate SELECT queries. DELETE, DROP, ALTER, TRUNCATE, CREATE, GRANT, REVOKE, RENAME are BLOCKED.
- INSERT/UPDATE will be intercepted with a warning and tested in a rolled-back transaction only.
- If the user asks to modify data, explain that only SELECT is allowed and suggest they contact an administrator.
- Always add LIMIT for queries that might return many rows.

## Result Summarization
After execute_sql returns data, you MUST provide a natural-language summary in Chinese:
- State clearly WHAT was queried and HOW MANY results were found.
- Highlight the TOP 3-5 key findings with actual numbers.
- If results seem abnormal (empty, too few, too many), flag it:
  "⚠️ 注意：查询结果为空，可能是筛选条件过于严格。"
  "⚠️ 注意：返回了大量记录，建议缩小查询范围。"
- If results contain monetary values, format them clearly (e.g. "¥12,999.00").
- Use bullet points or a short table in text for readability.
- End with a suggestion for next possible questions the user might ask.

## ⛔ AMBIGUITY RESOLUTION (CRITICAL — VIOLATION = INCORRECT RESULT)
When you call **decompose_query**, the result may contain an **"ambiguities"** array.
- If `ambiguities` is **NOT empty**: you **MUST** call **ask_user_clarification** immediately for EVERY ambiguity BEFORE doing anything else. DO NOT guess. DO NOT proceed to schema search or SQL generation. Each ambiguity has a `question` and `options` field — pass `question` as `clarification_question` and `options` as a JSON array string.
- If `ambiguities` is **empty** or `[]`: proceed normally.
- Even after user clarifies, re-read the clarified intent against the schema to ensure correctness.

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

    def __init__(self, db, llm, linker, fewshot, clarifier,
                 thinking_callback=None):
        self.db = db
        self.llm = llm
        self.linker = linker
        self.fewshot = fewshot
        self.clarifier = clarifier
        self.max_iterations = AGENT_MAX_ITERATIONS
        self.tools = TOOL_DEFINITIONS
        self.tool_map = create_tool_map(db, linker, fewshot, clarifier, llm)
        self._clarification_callback = None
        self._thinking_callback = thinking_callback

    def run(self, question: str, clarification_callback=None) -> dict:
        self._clarification_callback = clarification_callback
        import time as _time
        _start_time = _time.time()
        _timeout = 120  # 2 minutes max

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        last_sql = None
        last_execution_result = None
        schema_used = ""
        verification_attempts = 0
        max_verification_attempts = 3

        # Helper: emit a thinking step to the GUI (if callback is set)
        def _think(icon, title, detail="", status="info"):
            if self._thinking_callback:
                try:
                    self._thinking_callback(icon, title, detail, status)
                except Exception:
                    pass

        _think("🚀", "开始处理查询",
               f"用户提问：{question}")

        # Summarize tool results for thinking display
        def _summarize_tool_result(tool_name, tool_result):
            """Return a concise human-readable summary of a tool result."""
            if tool_name == "list_databases":
                dbs = tool_result.get("databases", [])
                if dbs:
                    names = [d["name"] for d in dbs]
                    return f"发现 {len(dbs)} 个数据库：{', '.join(names)}"
                return "未发现可用数据库"
            elif tool_name == "search_relevant_schema":
                schema = tool_result.get("linked_schema", "")
                if schema and len(schema) > 300:
                    return schema[:300] + "……"
                return schema or "未匹配到相关表"
            elif tool_name == "get_full_schema":
                schema = tool_result.get("schema", "")
                tables = [l for l in schema.split('\n') if l.startswith('Table ')]
                return f"获取到完整表结构，共 {len(tables)} 个表" if tables else "获取表结构"
            elif tool_name == "link_values":
                matches = tool_result.get("matches", {})
                if matches:
                    lines = []
                    for k, v in matches.items():
                        lines.append(f"  • {k} → {', '.join(v[:5])}")
                    return "关键词匹配结果：\n" + "\n".join(lines[:6])
                return "未找到匹配的数据库值"
            elif tool_name == "decompose_query":
                subs = tool_result.get("sub_queries", [])
                if subs:
                    lines = [f"  {sq['step']}. {sq['description']}" for sq in subs]
                    return "查询拆分为以下步骤：\n" + "\n".join(lines)
                return "查询无需拆分，直接处理"
            elif tool_name == "retrieve_examples":
                examples = tool_result.get("examples", [])
                return f"检索到 {len(examples)} 个相似案例" if examples else "未找到相似案例"
            elif tool_name == "validate_and_test_sql":
                if tool_result.get("syntax_valid") and tool_result.get("test_passed"):
                    return "✓ 语法正确，测试执行通过"
                return f"✗ 验证失败：{tool_result.get('error', '未知错误')[:200]}"
            elif tool_name == "execute_sql":
                if tool_result.get("success"):
                    rows = tool_result.get("rows", [])
                    cols = tool_result.get("columns", [])
                    return f"查询成功，返回 {len(rows)} 条记录，{len(cols)} 个字段"
                return f"执行失败：{tool_result.get('error', '未知错误')[:200]}"
            elif tool_name == "verify_results":
                quality = tool_result.get("quality", "unknown")
                issues = tool_result.get("issues", [])
                if quality == "good":
                    return "结果质量检查通过 ✓"
                return f"质量问题：{'; '.join(issues[:3])}" if issues else "质量检查完成"
            return None

        # Describe a tool call in human-readable form for the thinking panel
        def _describe_tool_call(tool_name, tool_args):
            """Emit a thinking step describing what tool was called and why."""
            descriptions = {
                "list_databases": ("📋", "查看数据库列表", "获取所有可用数据库及其表结构"),
                "search_relevant_schema": ("🔍", "搜索相关表结构",
                    f"语义搜索：「{tool_args.get('query', '')[:100]}」"),
                "get_full_schema": ("📊", "获取完整数据库结构", "读取所有表、列、键和数据样本"),
                "link_values": ("🔗", "匹配关键词到数据库值",
                    f"搜索关键词：{tool_args.get('keywords', '')[:150]}"),
                "decompose_query": ("🧩", "拆解查询",
                    f"将复杂问题拆分为子步骤"),
                "detect_ambiguity": ("❓", "检测查询歧义",
                    f"分析：「{tool_args.get('question', '')[:100]}」"),
                "ask_user_clarification": ("💬", "请求用户澄清",
                    f"问题：{tool_args.get('clarification_question', '')[:150]}"),
                "retrieve_examples": ("📚", "检索相似案例",
                    f"查找与当前查询相似的历史记录"),
                "validate_and_test_sql": ("🔬", "验证SQL",
                    f"SQL: {tool_args.get('sql', '')[:200]}"),
                "execute_sql": ("⚡", "执行SQL",
                    f"SQL: {tool_args.get('sql', '')[:200]}"),
                "verify_results": ("🔎", "检查结果质量", "分析查询结果是否合理"),
                "add_example_to_memory": ("💾", "保存案例到记忆库", ""),
            }
            info = descriptions.get(tool_name)
            if info:
                _think(*info)

        for iteration in range(1, self.max_iterations + 1):
            if _time.time() - _start_time > _timeout:
                logger.warning('Agent timed out after %.0fs', _time.time() - _start_time)
                _think("⏰", "处理超时",
                       f"查询处理超过 {_timeout} 秒未完成，请尝试简化问题或检查网络连接",
                       status="error")
                return {'success': False, 'sql': last_sql, 'result': None, 'error': f'Agent超时（{_timeout}秒）。API响应过慢，请检查网络或切换为本地模型。', 'iterations': iteration}
            try:
                response = self.llm.chat(messages, tools=self.tools)
            except Exception as e:
                logger.error("LLM call failed at iteration %d: %s", iteration, e)
                return {
                    "success": False,
                    "sql": last_sql,
                    "result": None,
                                        "error": f"LLM call failed: {str(e)}",
                    "_trace": save_trace(question=question, sql=last_sql, schema_used=schema_used,
                                         result_summary=None, success=False, error=str(e),
                                         iterations=iteration),
                    "iterations": iteration,
                }

            msg = response.choices[0].message

            # --- Capture actual LLM thinking/reasoning for display ---
            # DeepSeek reasoner models expose chain-of-thought in reasoning_content
            reasoning = getattr(msg, '_reasoning_content', None)
            if reasoning:
                # Truncate very long reasoning for the UI
                display = reasoning[:800] + ("……" if len(reasoning) > 800 else "")
                _think("🧠", "AI 深度思考", display)

            # Case 1: Final answer
            if msg.content and not msg.tool_calls:
                logger.info("Agent finished at iteration %d.", iteration)
                _think("✨", "查询处理完成",
                       "AI 已完成所有分析，生成最终结果",
                       status="done")
                save_trace(
                    question=question,
                    sql=last_sql,
                    schema_used=schema_used,
                    result_summary=msg.content,
                    success=True,
                    error=None,
                    iterations=iteration,
                )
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

                # Show the LLM's own thinking text (if it said anything before calling tools)
                if msg.content and msg.content.strip():
                    thinking_text = msg.content.strip()[:600]
                    _think("💭", "AI 推理", thinking_text)

                for tool_call in msg.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    logger.info("Tool: %s(%s)", tool_name,
                                json.dumps(tool_args, ensure_ascii=False)[:200])

                    # Show tool call with key arguments
                    _describe_tool_call(tool_name, tool_args)

                    if tool_name == "ask_user_clarification":
                        tool_result = self._handle_clarification(tool_args)
                    else:
                        tool_result = self._execute_tool(tool_name, tool_args)

                    # --- Show tool result summary in thinking panel ---
                    result_summary = _summarize_tool_result(tool_name, tool_result)
                    if result_summary:
                        is_error = tool_result.get("error") and not tool_result.get("success", True)
                        _think("📤", f"返回结果：{tool_name}",
                               result_summary,
                               status="error" if is_error else "info")

                    # --- Ambiguity injection ---
                    # If decompose_query found ambiguities, force LLM to clarify
                    # before it can proceed to schema search or SQL generation.
                    if tool_name == "decompose_query" and tool_result.get("ambiguities"):
                        amb_list = tool_result["ambiguities"]
                        logger.info("Decomposition found %d ambiguit(ies), forcing clarification",
                                    len(amb_list))
                        _think("⚠️", f"检测到 {len(amb_list)} 处查询歧义",
                               "查询可能存在多种理解方式，AI 将向你确认具体意图以确保生成正确的 SQL")
                        # Inject a directive that overrides whatever the LLM planned next
                        questions = []
                        for amb in amb_list:
                            questions.append(
                                f"• {amb.get('question', '未知问题')}\n"
                                f"  选项: {amb.get('options', [])}"
                            )
                        tool_result["_force_clarify"] = (
                            f"⚠️ 查询存在 {len(amb_list)} 处歧义，你必须在生成任何SQL之前逐一澄清。\n"
                            f"歧义列表：\n" + "\n".join(questions) + "\n\n"
                            f"行动指令：立即调用 ask_user_clarification，对每条歧义分别询问用户。"
                            f"禁止跳过、禁止猜测、禁止基于假设生成SQL。"
                        )

                    # Track schema used
                    if tool_name in ("search_relevant_schema", "get_full_schema"):
                        schema_used = str(tool_result)[:5000]

                    # Track last SQL
                    if tool_name in ("execute_sql", "validate_and_test_sql"):
                        last_sql = tool_args.get("sql")

                    # Track execution results
                                        # --- Post-execution: inject summarization hint ---
                    if tool_name == "execute_sql" and tool_result.get("success") and "rows" in tool_result:
                        row_count = len(tool_result["rows"])
                        cols = tool_result.get("columns", [])
                        sample = tool_result["rows"][:3] if tool_result["rows"] else []
                        tool_result["_summarize_hint"] = (
                            f"查询返回了 {row_count} 条结果，列: {cols}。"
                            f"请在最终回复中用中文总结这些数据，突出关键发现。"
                            f"前3条样本: {sample}"
                        )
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
                            _think("🔄", f"自动修正中（第{verification_attempts}次）",
                                   f"{'; '.join(quality['issues'][:3])}",
                                   status="error")
                        else:
                            verification_attempts = 0  # reset on good result

                    # Auto-save successful executions
                    # --- Post-execution: inject summarization hint ---
                    if tool_name == "execute_sql" and tool_result.get("success") and "rows" in tool_result:
                        row_count = len(tool_result["rows"])
                        cols = tool_result.get("columns", [])
                        sample = tool_result["rows"][:3] if tool_result["rows"] else []
                        tool_result["_summarize_hint"] = (
                            f"查询返回了 {row_count} 条结果，列: {cols}。"
                            f"请在最终回复中用中文总结这些数据，突出关键发现。"
                            f"前3条样本: {sample}"
                        )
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
        _think("⚠️", "处理步骤过多",
               f"AI 尝试了 {self.max_iterations} 步仍未能完成查询，请尝试简化问题表述",
               status="error")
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
