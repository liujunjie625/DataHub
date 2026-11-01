# tools.py - Agent tool definitions & implementations
import json
import logging
from src.analyzer import analyze_data as _analyze_data_fn, generate_chart as _generate_chart_fn
from src.knowledge_base import get_knowledge_base
from src.knowledge_entries import get_knowledge_store
from src.query_results import build_preview, get_result_store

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
                "List all available databases and their tables. "
                "ONLY use this when the user asks about database/table structure "
                "(e.g., '有哪些数据库', '查看所有表', 'base_db有哪些表'). "
                "Do NOT call this for data queries — use search_relevant_schema instead."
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
                "for numeric columns. ONLY use when search_relevant_schema returns insufficient "
                "results. For most queries, search_relevant_schema is enough."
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
                "For GENUINELY COMPLEX queries only (3+ table JOINs, nested subqueries, "
                "window functions with ranking, multi-level aggregation). "
                "Do NOT use for simple queries, listing queries, or basic aggregations. "
                "These are NOT complex: single-table SELECT, GROUP BY with one JOIN, "
                "simple COUNT/SUM/AVG, ORDER BY + LIMIT."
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

    # --- Data Analysis ---
    {
        "type": "function",
        "function": {
            "name": "analyze_data",
            "description": (
                "Perform statistical analysis on query results. Computes mean, median, std, "
                "min, max, quartiles for numeric columns; value distributions for categorical "
                "columns; detects trends, outliers, and correlations between columns. "
                "Call this AFTER execute_sql returns data when the user wants deeper insights."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "string",
                        "description": "JSON array of column names from the query result, e.g. [\"name\", \"sales\", \"profit\"].",
                    },
                    "rows_json": {
                        "type": "string",
                        "description": "JSON array of row arrays (first 200 rows max), e.g. [[\"A\",100,20],[\"B\",200,45]].",
                    },
                },
                "required": ["columns", "rows_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_chart",
            "description": (
                "Generate a chart (bar/line/pie/scatter) from query results. "
                "Saves as PNG image. Call after execute_sql when user wants to visualize data. "
                "The image path will be displayed in the UI."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "string",
                        "description": "JSON array of column names from query result, e.g. [\"name\", \"sales\"].",
                    },
                    "rows_json": {
                        "type": "string",
                        "description": "JSON array of row arrays (first 100 rows max), e.g. [[\"A\",100],[\"B\",200]].",
                    },
                    "chart_type": {
                        "type": "string",
                        "description": "Chart type: 'bar', 'line', 'pie', or 'scatter'.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Chart title (Chinese OK).",
                    },
                    "x_col": {
                        "type": "string",
                        "description": "Column name for x-axis (auto-detected if omitted).",
                    },
                    "y_col": {
                        "type": "string",
                        "description": "Column name for y-axis (auto-detected if omitted).",
                    },
                },
                "required": ["columns", "rows_json", "chart_type", "title"],
            },
        },
    },

    # --- Knowledge Base ---
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search domain knowledge documents for information related to the query. "
                "Use this when the user asks about database concepts, business rules, "
                "data dictionary definitions, or any domain-specific knowledge. "
                "Returns relevant document chunks with relevance scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to find relevant knowledge, e.g. 'database schema conventions' or 'sales metric definition'.",
                    },
                },
                "required": ["query"],
            },
        },
    },

    # --- Column Translation ---
    {
        "type": "function",
        "function": {
            "name": "translate_columns",
            "description": "Translate English column names to Chinese for display. Provide JSON array of column names, get Chinese translations back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "columns_json": {
                        "type": "string",
                        "description": "JSON array of English column names, e.g. [\"customer_name\", \"total_sales\", \"order_count\"].",
                    },
                },
                "required": ["columns_json"],
            },
        },
    },

    # --- Wide Table Tools ---
    {
        "type": "function",
        "function": {
            "name": "discover_table_relations",
            "description": (
                "Discover all tables related to a given table via foreign key relationships. "
                "Traverses FK graph up to specified depth (default 2). "
                "Use this to understand the data landscape around a topic BEFORE building a wide table. "
                "Returns the join paths and all related table names. "
                "Table name can be 'table' or 'database.table' for multi-DB setups."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {
                        "type": "string",
                        "description": "The central table name (e.g. 'student' or 'base_db.student').",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "How many FK levels to traverse (1-3, default 2).",
                    },
                },
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_wide_table",
            "description": (
                "Build a wide/flat denormalized table by JOINing a central table with all its "
                "FK-related tables. This creates one wide result set where each row from the center "
                "table is enriched with columns from related tables. Useful when a user asks for "
                "'all information about X' or wants to explore a topic comprehensively. "
                "Returns the generated SQL query and column mapping. "
                "Use discover_table_relations FIRST to understand the FK landscape, "
                "then call build_wide_table to generate the actual SQL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {
                        "type": "string",
                        "description": "The central table to build the wide view around (e.g. 'student' or 'base_db.student').",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "FK traversal depth (1-3, default 2). 1 = direct relations only.",
                    },
                },
                "required": ["table"],
            },
        },
    },

    # --- 探索型工具（先列表，再按需内省）---
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": (
                "List all available tables (names only). Use this FIRST to see what exists, "
                "then call introspect_schema only for the tables you actually need."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "introspect_schema",
            "description": (
                "Inspect ONE table: columns, types, nullability and primary key. "
                "Prefer this over dumping the whole schema."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {
                        "type": "string",
                        "description": "Table name, e.g. 'orders' or 'sales_db.orders'.",
                    },
                },
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_result_page",
            "description": (
                "Read more rows from a previous execute_sql result. execute_sql returns "
                "a small preview plus a result_id; use this tool to page through the full data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "result_id": {"type": "string", "description": "The result_id from execute_sql."},
                    "offset": {"type": "integer", "description": "Start row, 0-based. Default 0."},
                    "limit": {"type": "integer", "description": "Rows to return (1-1000). Default 100."},
                },
                "required": ["result_id"],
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
            return {"matches": {}, "hint": "No exact matches found. The value may genuinely not exist: keep querying it as col = 'value' — an empty result IS the answer. Do NOT switch to LIKE or TRIM to rescue it."}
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

## ⛔ 第一步：先判断是否需要拆解！

以下情况 **不需要拆解** (is_complex=false)：
- 查看数据库/表结构 → 直接 list_databases
- 列表查询（"有哪些X"、"显示所有Y"、"列出Z"）→ 直接 SELECT + GROUP BY 维度列
- 简单统计（"各分类下有多少产品"、"本月销售额"）→ 直接 GROUP BY
- 条件筛选（"500元以上的产品"、"数学成绩>80的学生"）→ 直接 SELECT + WHERE
- 单一聚合（"平均评分"、"最高分"、"总金额"）→ 直接 SELECT + 聚合函数

以下情况 **需要拆解** (is_complex=true)：
- 3个以上表的 JOIN + 聚合 + 排序
- 嵌套子查询（先算基准再比较）
- 窗口函数排名（每个班级平均分最高的学生）
- 对比分析（去年同期对比、多维度对比）
- 时间范围分析（各月趋势 + 累计 + 环比）

## 任务一：查询拆解
1. 先判断类型（上面5种不需要拆解的类型直接 is_complex=false）
2. 需要拆解时：拆为2-5步，每步指明 description/approach/tables/depends_on
3. **列表类查询使用 GROUP BY 维度列（产品名/客户名等）+ 聚合函数，确保每行代表一个实体**

## 任务二：歧义检测 ⚠️ 重要！
仔细检查用户查询中是否存在以下歧义：
- 指代不明："最高分"是指最高分的学生？最高分的科目？单次考试最高分？
- 范围模糊："最近"是近7天？30天？本周？本月？
- 条件冲突或缺失：没说按什么排序、没说筛选哪个字段的值
- 一词多义：字段名有多种理解（如"成绩"可能指单科/平均/总分）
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

        # ⛔ Listing query pattern (HIGHEST PRIORITY)
        # "有哪些X"、"显示所有X"、"列出X" — must return per-item rows
        _listing_keywords = ['有哪些', '显示所有', '列出', '什么产品', '哪些商品',
                             '哪些客户', '哪些订单', '有什么', '都有哪些', '都有什么']
        if any(w in question for w in _listing_keywords):
            sub_queries.append({
                "step": 1,
                "description": "列表查询 — 返回每个实体的逐条记录",
                "approach": (
                    "SELECT 中包含实体名称列 + 相关指标聚合。"
                    "使用 LEFT JOIN 关联相关表，GROUP BY 实体ID和名称。"
                    "⚠️ 绝对不能只返回聚合总计，每行必须是一个实体（产品/客户等）。"
                    "例如：SELECT p.name, SUM(o.num) FROM product p LEFT JOIN ... GROUP BY p.id, p.name"
                ),
                "tables": [],
                "depends_on": None,
            })
            return {
                "original_question": question,
                "sub_queries": sub_queries,
                "total_steps": 1,
                "reasoning": "列表类查询 — 直接返回逐条实体记录，不拆分",
                "is_complex": False,
                "ambiguities": [],
                "method": "heuristic",
                "suggestion": (
                    "这是一个列表类查询，直接用一条 SELECT 返回每个实体的记录。"
                    "GROUP BY 必须包含主键和名称列。不要拆分为多步。"
                ),
            }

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
        if not result.get("success"):
            return result

        rows = result.get("rows") or []
        columns = result.get("columns") or []
        # 完整结果落盘，模型只看小预览（学 SQLsaber 的结果治理）。
        # 空集同样落盘：给 result_id，让界面/回放能追溯到"答题 SQL 的
        # 空结果"，而不是把后续核验查询的行数误当成答案展示。
        descriptor = get_result_store().save(
            rows, columns, result.get("applied_sql", sql)
        )
        if not rows:
            return {
                "success": True,
                "row_count": 0,
                "columns": columns,
                "preview": [],
                "message": result.get("message", "查询成功，但没有返回数据。"),
                "result_id": descriptor.result_id,
                "auto_limit_applied": result.get("auto_limit_applied", False),
            }

        preview = build_preview(rows, columns)

        return {
            "success": True,
            "row_count": descriptor.row_count,
            "columns": columns,
            "preview": preview["preview"],
            "truncated": descriptor.row_count > len(preview["preview"]),
            "result_id": descriptor.result_id,
            "auto_limit_applied": result.get("auto_limit_applied", False),
            "hint": (
                "完整结果已落盘，你只看到预览。需要更多行时调用 "
                "read_result_page(result_id, offset, limit)。"
            ),
        }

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
        added = fewshot.add_example(question, sql)
        return {"added": added, "total_examples": len(fewshot.examples)}

    # --- Knowledge Base ---
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search domain knowledge documents for information related to the query. "
                "Use this when the user asks about database concepts, business rules, "
                "data dictionary definitions, or any domain-specific knowledge. "
                "Returns relevant document chunks with relevance scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to find relevant knowledge, e.g. 'database schema conventions' or 'sales metric definition'.",
                    },
                },
                "required": ["query"],
            },
        },
    },

    # --- Column Translation ---
    {
        "type": "function",
        "function": {
            "name": "translate_columns",
            "description": "Translate English column names to Chinese for display. Provide JSON array of column names, get Chinese translations back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "columns_json": {
                        "type": "string",
                        "description": "JSON array of English column names, e.g. [\"customer_name\", \"total_sales\", \"order_count\"].",
                    },
                },
                "required": ["columns_json"],
            },
        },
    },

    # --- Wide Table Tools ---
    def _discover_table_relations(table: str, depth: int = 2) -> dict:
        depth = max(1, min(depth, 3))
        return db.discover_related_tables(table, depth)

    def _build_wide_table(table: str, depth: int = 2) -> dict:
        depth = max(1, min(depth, 3))
        result = db.build_wide_table_query(table, depth)
        if result.get("error"):
            return result
        return {
            "sql": result.get("sql", ""),
            "center_table": result.get("center_table", table),
            "table_count": result.get("table_count", 0),
            "total_columns": result.get("total_columns", 0),
            "columns_by_table": result.get("columns_by_table", {}),
            "join_chain": result.get("join_chain", ""),
            "related_tables": result.get("related_tables", []),
            "hint": (
                "宽表 SQL 已生成。你可以：\n"
                "1. 直接执行此 SQL 获取完整的宽表数据\n"
                "2. 如需筛选/排序，在 WHERE/ORDER BY 中添加条件后执行\n"
                "3. 建议先用 validate_and_test_sql 验证语法"
            ),
        }

    def _analyze_data(columns: str, rows_json: str) -> dict:
        """Analyze query result data statistically."""
        try:
            cols = json.loads(columns)
            rows = json.loads(rows_json)
        except (json.JSONDecodeError, TypeError) as e:
            return {"error": f"Failed to parse input: {e}"}
        if not rows:
            return {"error": "No data to analyze", "summary": "empty"}
        # Limit to 500 rows for performance
        rows = rows[:500]
        return _analyze_data_fn(cols, rows)

    def _generate_chart(columns: str, rows_json: str, chart_type: str = "bar",
                         title: str = "", x_col: str = "", y_col: str = "") -> dict:
        """Generate a chart image from query results."""
        try:
            cols = json.loads(columns)
            rows = json.loads(rows_json)
        except (json.JSONDecodeError, TypeError) as e:
            return {"error": f"Failed to parse input: {e}"}
        rows = rows[:100]
        if not x_col:
            x_col = None
        if not y_col:
            y_col = None
        return _generate_chart_fn(
            cols, rows, chart_type=chart_type, title=title,
            x_col=x_col, y_col=y_col
        )

    def _translate_columns(columns_json: str) -> dict:
        """Translate column names to Chinese."""
        try:
            cols = json.loads(columns_json)
        except (json.JSONDecodeError, TypeError) as e:
            return {"error": f"Failed to parse: {e}", "mapping": {}}
        common = {
            "id": "??", "name": "??", "age": "??", "gender": "??",
            "phone": "??", "email": "??", "address": "??",
            "price": "??", "cost": "??", "total": "??", "sum": "??",
            "count": "??", "amount": "??", "quantity": "??",
            "date": "??", "time": "??", "year": "??", "month": "??",
            "status": "??", "type": "??", "category": "??",
            "score": "??", "grade": "??", "level": "??",
            "sales": "???", "profit": "??", "revenue": "??",
            "customer": "??", "product": "??", "order": "??",
            "avg": "??", "max": "??", "min": "??",
            "created_at": "????", "updated_at": "????",
            "description": "??", "note": "??", "comment": "??",
            "title": "??", "content": "??", "rating": "??",
            "discount": "??", "tax": "??", "shipping": "??",
            "stock": "??", "weight": "??", "size": "??",
            "color": "??", "brand": "??", "model": "??",
            "city": "??", "country": "??", "region": "??",
            "department": "??", "position": "??", "salary": "??",
            "start_date": "????", "end_date": "????",
        }
        mapping = {}
        for col in cols:
            if col in common:
                mapping[col] = common[col]
            else:
                parts = []
                for word in col.lower().split("_"):
                    parts.append(common.get(word, word))
                translated = "".join(parts)
                mapping[col] = translated if translated != col.lower() else col
        # Use LLM for any still-untranslated columns
        untranslated = [c for c in cols if mapping.get(c) == c]
        if untranslated and llm is not None:
            try:
                prompt = (
                    "Translate these English database column names to Chinese. "
                    "Return ONLY a JSON object, no explanation.\n"
                    "Columns: " + json.dumps(untranslated) + "\n"
                    'Example: {"customer_name": "\u5ba2\u6237\u59d3\u540d"}'
                )
                result = llm.generate(prompt)
                if result:
                    json_match = _re.search(r'\{[^}]+\}', result)
                    if json_match:
                        llm_map = json.loads(json_match.group())
                        for k, v in llm_map.items():
                            if k in mapping:
                                mapping[k] = v
            except Exception as e:
                logger.warning("LLM column translation failed: %s", e)
        return {
            "mapping": mapping,
            "columns": cols,
            "translated": [mapping.get(c, c) for c in cols],
        }

    def _search_knowledge_base(query: str) -> dict:
        db_name = getattr(db, "db_name", None) or getattr(db, "database", None)

        entries = []
        try:
            entries = get_knowledge_store().search(
                query, database_name=db_name, limit=5
            )
        except Exception as exc:  # noqa: BLE001 - 知识库失败不应影响查询
            logger.warning("结构化知识库检索失败：%s", exc)

        doc_context = ""
        try:
            kb = get_knowledge_base()
            if kb.is_ready:
                doc_context = kb.search_formatted(query, top_k=3)
        except Exception as exc:  # noqa: BLE001
            logger.warning("文档知识库检索失败：%s", exc)

        parts = [entry.to_text() for entry in entries]
        if doc_context:
            parts.append(doc_context)

        return {
            "entries": [entry.to_dict() for entry in entries],
            "count": len(entries),
            "formatted_context": "\n\n".join(parts),
            "message": (
                f"找到 {len(entries)} 条结构化知识"
                + ("，另有相关文档片段。" if doc_context else "。")
            ),
        }

    # --- 探索型工具 ---
    def _list_tables() -> dict:
        tables = db.get_table_names()
        return {"tables": tables, "count": len(tables)}

    def _introspect_schema(table: str) -> dict:
        try:
            columns = db.get_columns(table)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"无法读取表 {table} 的结构：{exc}"}
        if not columns:
            return {"error": f"表 {table} 不存在或没有字段。", "table": table}
        return {
            "table": table,
            "columns": [
                {
                    "name": col.get("name"),
                    "type": str(col.get("type", "")),
                    "nullable": col.get("nullable", True),
                    "default": col.get("default"),
                    "primary_key": bool(col.get("primary_key")),
                }
                for col in columns
            ],
        }

    def _read_result_page(
        result_id: str, offset: int = 0, limit: int = 100
    ) -> dict:
        try:
            return get_result_store().load_page(result_id, offset, limit)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def _ask_user_clarification(clarification_question: str, options: str) -> dict:
        return {
            "error": "ask_user_clarification must be handled by the Agent loop, not called directly."
        }

    return {
        "list_databases": _list_databases,
        "list_tables": _list_tables,
        "introspect_schema": _introspect_schema,
        "search_relevant_schema": _search_relevant_schema,
        "get_full_schema": _get_full_schema,
        "link_values": _link_values,
        "decompose_query": _decompose_query,
        "detect_ambiguity": _detect_ambiguity,
        "ask_user_clarification": _ask_user_clarification,
        "retrieve_examples": _retrieve_examples,
        "validate_and_test_sql": _validate_and_test_sql,
        "execute_sql": _execute_sql,
        "read_result_page": _read_result_page,
        "verify_results": _verify_results,
        "add_example_to_memory": _add_example_to_memory,
        "discover_table_relations": _discover_table_relations,
        "build_wide_table": _build_wide_table,
        "analyze_data": _analyze_data,
        "generate_chart": _generate_chart,
        "translate_columns": _translate_columns,
        "search_knowledge_base": _search_knowledge_base,
    }


# ====================================================================
# 按意图装配工具集（学 SQLsaber 的"窄腰"：每次只发 4~6 个）
# ====================================================================
TOOLSETS = {
    "schema": [
        "list_databases",
        "list_tables",
        "introspect_schema",
        "ask_user_clarification",
    ],
    "listing": [
        "list_tables",
        "introspect_schema",
        "search_relevant_schema",
        "execute_sql",
        "read_result_page",
        "ask_user_clarification",
    ],
    "analytics": [
        "list_tables",
        "introspect_schema",
        "execute_sql",
        "read_result_page",
        "analyze_data",
        "ask_user_clarification",
    ],
    "chart": [
        "list_tables",
        "introspect_schema",
        "execute_sql",
        "analyze_data",
        "generate_chart",
        "ask_user_clarification",
    ],
    "wide": [
        "list_tables",
        "introspect_schema",
        "discover_table_relations",
        "build_wide_table",
        "execute_sql",
        "read_result_page",
    ],
    "knowledge": [
        "search_knowledge_base",
        "list_tables",
        "introspect_schema",
        "execute_sql",
        "ask_user_clarification",
    ],
    "default": [
        "list_tables",
        "introspect_schema",
        "search_relevant_schema",
        "execute_sql",
        "search_knowledge_base",
        "ask_user_clarification",
    ],
}

_TOOL_BY_NAME = {t["function"]["name"]: t for t in TOOL_DEFINITIONS}


def get_tool_definitions(intent: str) -> list:
    """按意图返回工具定义（不含未实现的工具）。"""
    names = TOOLSETS.get(intent) or TOOLSETS["default"]
    return [_TOOL_BY_NAME[name] for name in names if name in _TOOL_BY_NAME]
