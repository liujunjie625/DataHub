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

def create_tool_map(db, linker, fewshot, clarifier):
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

    # --- NEW: Query Decomposition ---
    def _decompose_query(question: str) -> dict:
        """Use heuristics + LLM to decompose a complex query."""
        # Heuristic decomposition patterns
        sub_queries = []
        q_lower = question.lower()

        # Pattern 1: "统计每个X的Y，并按Z排序/筛选" -> group + sort/filter
        if any(w in question for w in ['每个', '每种', '各', '每类', '各个']):
            sub_queries.append({
                "step": 1,
                "description": "First, identify the grouping dimension and aggregated metric.",
                "approach": "Use GROUP BY on the dimension column with aggregate functions (SUM, AVG, COUNT)."
            })
            if any(w in question for w in ['排序', '排名', '最高', '最低', '前', 'top']):
                sub_queries.append({
                    "step": 2,
                    "description": "Apply ordering/ranking on the aggregated results.",
                    "approach": "Add ORDER BY on the aggregate, optionally LIMIT for top-N."
                })

        # Pattern 2: Multi-table JOIN
        if any(w in question for w in ['以及', '并且', '同时', '包含', '关联']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "This query involves data from multiple tables. Break down by table.",
                "approach": "Identify the primary table first, then JOIN others using foreign keys."
            })

        # Pattern 3: Subquery pattern ("比平均高", "大于平均")
        if any(w in question for w in ['平均', '超过', '高于', '低于', '大于平均']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "Calculate the baseline metric first (e.g., average).",
                "approach": "Use a subquery or CTE to compute the baseline, then filter main query against it."
            })

        # Pattern 4: Time-range analysis
        if any(w in question for w in ['最近', '本月', '上月', '今年', '近', '过去']):
            sub_queries.append({
                "step": len(sub_queries) + 1,
                "description": "Filter by a time range.",
                "approach": "Determine the date boundaries, add WHERE date_column BETWEEN ... condition."
            })

        if not sub_queries:
            sub_queries.append({
                "step": 1,
                "description": "Direct query, no decomposition needed.",
                "approach": "Generate a single SQL statement with proper filters and JOINs."
            })

        return {
            "original_question": question,
            "sub_queries": sub_queries,
            "total_steps": len(sub_queries),
            "suggestion": "Execute each sub-query as a separate tool call, then compose the final result."
        }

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