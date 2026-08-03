# tools.py - Agent tool definitions & implementations
import json
import logging

logger = logging.getLogger(__name__)

# ====================================================================
# Tool Schema Definitions (OpenAI function-calling format)
# ====================================================================

TOOL_DEFINITIONS = [
    # --- Database discovery ---
    {
        "type": "function",
        "function": {
            "name": "list_databases",
            "description": (
                "List all available databases, their connection status, and the "
                "tables each one contains. Use this FIRST when you need to know "
                "which databases are available or when a user's question might "
                "span multiple databases."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # --- Schema tools ---
    {
        "type": "function",
        "function": {
            "name": "search_relevant_schema",
            "description": (
                "Semantically search for tables and columns most relevant to the NL query. "
                "Returns a filtered schema view showing only matched tables/columns. "
                "Always call this FIRST for any new query (more efficient than full schema)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "NL query or keywords for searching, e.g. 'student math score' or 'course teacher name'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_schema",
            "description": (
                "Return the COMPLETE database structure: all tables, columns (with types), "
                "foreign key relationships, sample values for text columns, and value ranges "
                "for numeric columns. Use when search_relevant_schema is insufficient or "
                "you need to see FK relationships and data samples."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },

    # --- Value Linking (NEW) ---
    {
        "type": "function",
        "function": {
            "name": "link_values",
            "description": (
                "Map natural-language keywords to actual values in the database. "
                "For example, 'male' -> 'Male' in customers.gender, 'phone' -> '手机' in categories.category_name. "
                "CRITICAL: call this BEFORE generating SQL to ensure WHERE conditions use exact DB values."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "string",
                        "description": "JSON array of keywords from the user's question to search in DB, e.g. '[\"male\", \"Gold\", \"phone\"]'.",
                    },
                },
                "required": ["keywords"],
            },
        },
    },

    # --- Decomposition (NEW) ---
    {
        "type": "function",
        "function": {
            "name": "decompose_query",
            "description": (
                "For COMPLEX queries involving multiple tables, aggregations, subqueries, or rankings: "
                "decompose the user question into 2-5 simpler sub-questions that can be answered independently, "
                "then compose the final answer. This dramatically improves accuracy on complex queries. "
                "Use this when: multi-table JOINs, nested aggregations, ranking + filtering, "
                "comparative analysis, or time-window analysis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The original user question to decompose.",
                    },
                },
                "required": ["question"],
            },
        },
    },

    # --- Ambiguity tools ---
    {
        "type": "function",
        "function": {
            "name": "detect_ambiguity",
            "description": (
                "Check if a query is ambiguous (e.g., 'highest score' could mean highest-scoring student, "
                "highest course score, etc.). Returns ambiguity flag and clarification options. "
                "Call BEFORE generating SQL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The original user query to analyze."},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user_clarification",
            "description": (
                "Pause processing and ask the user to clarify an ambiguity. "
                "Provide a question and 2-3 mutually exclusive options. "
                "ONLY call after detect_ambiguity returns is_ambiguous=true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clarification_question": {"type": "string", "description": "Question to show the user."},
                    "options": {
                        "type": "string",
                        "description": "JSON array of 2-3 option strings, e.g. '[\"highest math score student\", \"highest avg course score\", \"highest single exam score\"]'.",
                    },
                },
                "required": ["clarification_question", "options"],
            },
        },
    },

    # --- Few-shot retrieval ---
    {
        "type": "function",
        "function": {
            "name": "retrieve_examples",
            "description": (
                "Retrieve similar NL->SQL examples from memory to guide SQL generation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The user question to find similar examples for."},
                    "top_k": {"type": "integer", "description": "Number of examples to retrieve (1-5)."},
                },
                "required": ["query"],
            },
        },
    },

    # --- SQL validation & execution ---
    {
        "type": "function",
        "function": {
            "name": "validate_and_test_sql",
            "description": (
                "Validate SQL syntax AND test-execute in a rolled-back transaction. "
                "Always call BEFORE execute_sql to catch errors safely. "
                "If validation fails, analyze the error and fix the SQL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "The SQL statement to validate."},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": (
                "Actually EXECUTE the SQL against the database. "
                "WARNING: INSERT/UPDATE/DELETE will have permanent side effects. "
                "Only call AFTER validate_and_test_sql passes. "
                "For SELECT queries, returns the result rows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "The validated SQL statement to execute."},
                },
                "required": ["sql"],
            },
        },
    },

    # --- Result Verification (NEW) ---
    {
        "type": "function",
        "function": {
            "name": "verify_results",
            "description": (
                "After executing a SELECT query, analyze the results for quality issues: "
                "empty result set, too many rows, all-NULL columns, etc. "
                "If issues found, use the suggestions to refine and re-execute the SQL. "
                "Call this AFTER execute_sql for SELECT queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "The executed SQL statement."},
                    "columns": {
                        "type": "string",
                        "description": "JSON array of column names returned, e.g. '[\"name\", \"score\"]'.",
                    },
                    "row_count": {
                        "type": "integer",
                        "description": "Number of rows returned by the query.",
                    },
                },
                "required": ["sql"],
            },
        },
    },

    # --- Memory ---
    {
        "type": "function",
        "function": {
            "name": "add_example_to_memory",
            "description": (
                "Save a successful question->SQL pair to the example library for future retrieval."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The user's NL question."},
                    "sql": {"type": "string", "description": "The correct SQL."},
                },
                "required": ["question", "sql"],
            },
        },
    },
]

# ====================================================================
# Tool Implementation Factory
# ====================================================================

def create_tool_map(db, linker, fewshot, clarifier, llm=None):
    """Create {tool_name: callable} mapping."""

    def _list_databases() -> dict:
        db_list = db.list_databases()
        return {
            "databases": db_list,
            "total": len(db_list),
            "connected_count": sum(1 for d in db_list if d["connected"]),
            "hint": (
                "Tables are referenced as `database.table`. "
                "When querying across databases, use fully qualified names."
            ),
        }

    def _search_relevant_schema(query: str) -> dict:
        linked = linker.link(query)
        return {"linked_schema": linked}

    def _get_full_schema() -> dict:
        schema = db.get_schema_with_values()
        return {"schema": schema}

    # --- NEW: Value Linking ---
    def _link_values(keywords: str) -> dict:
        try:
            kw_list = json.loads(keywords)
        except json.JSONDecodeError:
            kw_list = [keywords]
        all_matches = {}
        for kw in kw_list:
            matches = db.search_values(kw, max_results=5)
            if matches:
                all_matches[kw] = matches
        if not all_matches:
            return {"matches": {}, "hint": "No exact matches found. Use LIKE '%keyword%' in SQL or broaden search."}
        # Build a concise mapping: keyword -> {table.column: [values]}
        mapping = {}
        for kw, matches in all_matches.items():
            for m in matches:
                key = f"{m['table']}.{m['column']}"
                if key not in mapping:
                    mapping[key] = set()
                mapping[key].add(m['value'])
        return {
            "matches": {k: list(v) for k, v in mapping.items()},
            "hint": f"Use exact values above in WHERE conditions."
        }

    # --- Query Decomposition (LLM-driven + heuristic fallback) ---
    DECOMPOSE_PROMPT = """你是一个SQL查询分析专家。请分析用户的自然语言查询，完成两件事：拆解 + 歧义检测。

数据库相关表和列（只列出了与查询语义相关的部分）：
{schema_context}

用户查询：{question}

## 任务一：查询拆解
1. 简单查询（单表筛选/列出数据/直接统计）→ is_complex=false，sub_queries 只含1步
2. 复杂查询（多表JOIN、聚合+条件筛选、子查询、窗口函数排名、对比分析、时间范围）→ 拆为2-5步
3. 每步必须指明：description（中文描述）、approach（SQL模式如GROUP BY/JOIN/子查询/窗口函数/CTE）、tables（涉及的表名数组）
4. depends_on 标注依赖（null=独立执行，[1]=依赖第1步结果）

## 任务二：歧义检测 ⚠️ 重要！
仔细检查用户查询中是否存在以下歧义，如果存在必须列为 ambiguity：
- 指代不明："最高分"是指最高分的学生？最高分的科目？单次考试最高分？
- 范围模糊："最近"是近7天？30天？本周？本月？
- 条件冲突或缺失：没说按什么排序、没说筛选哪个字段的值
- 一词多义：字段名有多种理解（如"成绩"可能指单科/平均/总分）
- 表名/列名有歧义：schema里存在可互相替代的相似字段
只需要标记真正存在歧义的地方，不要过度标记。

严格只输出JSON（不要markdown代码块标记）：
{{"is_complex": false, "sub_queries": [{{"step": 1, "description": "...", "approach": "...", "tables": ["..."], "depends_on": null}}], "ambiguities": [{{"term": "最高分", "question": "你指的'最高分'是关于什么？", "options": ["单科成绩最高的学生", "平均分最高的学生", "一次考试中的最高得分记录"]}}], "reasoning": "拆解和歧义判断依据"}}

如果没有任何歧义，ambiguities 为空数组 []。"""

    def _llm_decompose(question: str) -> dict | None:
        """Attempt LLM-based decomposition.  Returns None on any failure."""
        if llm is None:
            return None

        # Get semantically relevant schema as context
        schema_context = "（无schema信息，请根据常识推断）"
        try:
            if linker is not None:
                linked = linker.link(question)
                if linked and linked != "未找到相关表。" and "不可用" not in linked:
                    schema_context = linked
        except Exception:
            pass

        prompt = DECOMPOSE_PROMPT.format(
            schema_context=schema_context,
            question=question,
        )

        try:
            raw = llm.generate(prompt)
        except Exception as e:
            logger.warning("LLM decomposition call failed: %s", e)
            return None

        if not raw:
            return None

        # Extract JSON from response (robust against markdown fences / extra text)
        import re as _re
        json_match = _re.search(r'\{[\s\S]*\}', raw.strip())
        if not json_match:
            logger.warning("LLM decomposition: no JSON found in response")
            return None

        try:
            parsed = json.loads(json_match.group())
        except json.JSONDecodeError as e:
            logger.warning("LLM decomposition: JSON parse error: %s", e)
            return None

        sub_queries = parsed.get("sub_queries", [])
        if not sub_queries:
            return None

        # Ensure each sub_query has step number
        for i, sq in enumerate(sub_queries):
            sq.setdefault("step", i + 1)
            sq.setdefault("depends_on", None)

        return {
            "original_question": question,
            "sub_queries": sub_queries,
            "total_steps": len(sub_queries),
            "reasoning": parsed.get("reasoning", ""),
            "is_complex": parsed.get("is_complex", len(sub_queries) > 1),
            "ambiguities": parsed.get("ambiguities", []),
            "method": "llm",
            "suggestion": (
                "按步骤逐一生成SQL，注意 depends_on 标注的依赖关系。"
                "无依赖的步骤可并行查询，有依赖的需先完成前置步骤。"
            ),
        }

    def _heuristic_decompose(question: str) -> dict:
        """Keyword-pattern fallback when LLM is unavailable."""
        sub_queries = []

        # GROUP BY pattern
        if any(w in question for w in ['每个', '每种', '各', '每类', '各个', '分别', '统计']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "按维度分组聚合",
                "approach": "GROUP BY 维度列 + 聚合函数(COUNT/SUM/AVG/MAX/MIN)",
                "tables": [],
                "depends_on": None,
            })

        # Ranking / Top-N pattern
        if any(w in question for w in ['排序', '排名', '最高', '最低', '前', 'top', '最大', '最小']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "排序或取Top-N",
                "approach": "ORDER BY + LIMIT，或使用窗口函数 RANK()/ROW_NUMBER()",
                "tables": [],
                "depends_on": max(len(sub_queries) - 1, 0) if sub_queries else None,
            })

        # Comparison against baseline
        if any(w in question for w in ['平均', '超过', '高于', '低于', '大于']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "计算基准值再与个体比较",
                "approach": "子查询或CTE(WITH)计算基准(如AVG)，外层WHERE筛选比较",
                "tables": [],
                "depends_on": None,
            })

        # Time-window analysis
        if any(w in question for w in ['最近', '本月', '上月', '今年', '近', '过去']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "确定时间筛选范围",
                "approach": "WHERE date_col BETWEEN ... 或 DATE_SUB/CURDATE 函数",
                "tables": [],
                "depends_on": None,
            })

        if not sub_queries:
            sub_queries.append({
                "step": 1,
                "description": "直接查询",
                "approach": "SELECT + 必要的JOIN + WHERE筛选 + 适当LIMIT",
                "tables": [],
                "depends_on": None,
            })

        return {
            "original_question": question,
            "sub_queries": sub_queries,
            "total_steps": len(sub_queries),
            "reasoning": "基于关键词规则拆解（LLM不可用时的降级方案）",
            "is_complex": len(sub_queries) > 1,
            "ambiguities": [],
            "method": "heuristic",
            "suggestion": "按步骤逐一生成SQL。",
        }

    def _decompose_query(question: str) -> dict:
        """Decompose a complex NL query into sub-steps.

        Uses LLM for semantic decomposition when available; falls back to
        keyword-pattern heuristics otherwise.
        """
        result = _llm_decompose(question)
        if result is not None:
            logger.info("Query decomposed via LLM: %d steps", result["total_steps"])
            return result

        logger.info("LLM decomposition unavailable, using heuristic fallback")
        return _heuristic_decompose(question)

    def _detect_ambiguity(question: str) -> dict:
        schema_text = db.get_schema_with_values()
        return clarifier.check_ambiguity(question, schema_text)

    def _retrieve_examples(query: str, top_k: int = 3) -> dict:
        top_k = max(1, min(top_k, 5))
        examples = fewshot.retrieve(query, top_k=top_k)
        return {
            "examples": [
                {"question": ex["question"], "sql": ex["sql"]}
                for ex in examples
            ]
        }

    def _validate_and_test_sql(sql: str) -> dict:
        valid, syntax_err = db.validate_sql_syntax(sql)
        if not valid:
            return {"syntax_valid": False, "test_passed": False, "error": syntax_err}
        test_ok, test_err = db.test_sql(sql)
        if test_ok:
            return {"syntax_valid": True, "test_passed": True, "error": None}
        else:
            return {"syntax_valid": True, "test_passed": False, "error": test_err}

    def _execute_sql(sql: str) -> dict:
        result = db.execute_sql(sql)
        if result.get("success") and "rows" in result and result["rows"]:
            # No truncation — return all rows.  The LLM sees everything.
            if len(result["rows"]) > 2000:
                result["truncated"] = True
                result["truncated_message"] = (
                    f"Result has {len(result['rows'])} rows — consider adding LIMIT."
                )
        return result

    # --- NEW: Result Verification ---
    def _verify_results(sql: str, columns: str = "[]", row_count: int = 0) -> dict:
        try:
            col_list = json.loads(columns)
        except (json.JSONDecodeError, TypeError):
            col_list = []

        # Create a minimal row structure for quality check
        dummy_rows = [[None] * len(col_list)] * min(row_count, 1) if row_count > 0 else []
        quality = db.check_result_quality(sql, dummy_rows, col_list)
        quality["action"] = (
            "retry" if quality["quality"] != "good"
            else "proceed"
        )
        quality["hint"] = (
            "If quality is 'needs_review', analyze issues and suggestions, "
            "then refine the SQL and re-execute."
        )
        return quality

    def _add_example_to_memory(question: str, sql: str) -> dict:
        fewshot.add_example(question, sql)
        return {"added": True, "total_examples": len(fewshot.examples)}

    def _ask_user_clarification(clarification_question: str, options: str) -> dict:
        return {
            "error": "ask_user_clarification must be handled by the Agent loop, not called directly."
        }

    return {
        "list_databases": _list_databases,
        "search_relevant_schema": _search_relevant_schema,
        "get_full_schema": _get_full_schema,
        "link_values": _link_values,
        "decompose_query": _decompose_query,
        "detect_ambiguity": _detect_ambiguity,
        "ask_user_clarification": _ask_user_clarification,
        "retrieve_examples": _retrieve_examples,
        "validate_and_test_sql": _validate_and_test_sql,
        "execute_sql": _execute_sql,
        "verify_results": _verify_results,
        "add_example_to_memory": _add_example_to_memory,
    }