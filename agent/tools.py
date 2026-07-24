# tools.py — Agent 工具定义 & 实现
"""
为 ReAct Agent 提供 8 个工具的 OpenAI function-calling schema 定义
以及封装现有模块的工具实现函数。
"""
import json
import logging

logger = logging.getLogger(__name__)

# ====================================================================
# 工具 Schema 定义（OpenAI function-calling 格式）
# ====================================================================

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_relevant_schema",
            "description": (
                "语义搜索与自然语言查询最相关的数据库表和列。"
                "返回筛选后的 schema 视图，只显示匹配的表及其列。"
                "收到新查询时应优先使用此工具（比获取完整 schema 更高效）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用于搜索的自然语言查询或关键概念，如 '学生数学成绩' 或 '课程老师姓名'。",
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
                "返回完整的数据库结构：所有表、列（含类型）、外键关系、"
                "以及文本列的示例值。当 search_relevant_schema 不够详细，"
                "或需要查看外键关系和数据样本时使用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_ambiguity",
            "description": (
                "检测用户查询是否存在歧义（如 '最高分' 可能指最高分的学生、"
                "最高分的课程等）。返回是否歧义及澄清选项列表。"
                "在生成 SQL 之前调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "要分析歧义的用户原始查询。",
                    }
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
                "暂停处理并向用户询问以澄清查询中的歧义。"
                "提供问题和 2-3 个互斥选项。返回用户的选择。"
                "重要：仅在 detect_ambiguity 返回 is_ambiguous=true 后调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clarification_question": {
                        "type": "string",
                        "description": "向用户展示的问题，如 '你指的「最高分」是关于什么的？'",
                    },
                    "options": {
                        "type": "string",
                        "description": (
                            "JSON 数组格式的 2-3 个选项字符串，"
                            "如 '[\"数学成绩最高的学生姓名\", \"平均分最高的课程\", \"所有成绩中最高的单次分数\"]'"
                        ),
                    },
                },
                "required": ["clarification_question", "options"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_examples",
            "description": (
                "通过语义搜索从示例库中检索相似的自然语言→SQL 示例对。"
                "这些示例可帮助指导 SQL 生成。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "描述你想要什么类型的示例，如 'join student and score tables to get averages'。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "要检索的示例数量（1-5）。默认：3。",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_and_test_sql",
            "description": (
                "先通过 EXPLAIN 验证 SQL 语法，然后在回滚事务中测试执行。"
                "不会修改任何数据。在调用 execute_sql 之前使用以提前捕获错误。"
                "返回验证结果、测试结果及错误信息。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "要验证和测试的 SQL 语句。",
                    }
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
                "在真实数据库上执行 SQL 语句。INSERT/UPDATE/DELETE 会真实生效。"
                "仅在 validate_and_test_sql 通过后调用。"
                "返回查询结果（行和列）或成功消息。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "已验证通过的 SQL 语句。",
                    }
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_example_to_memory",
            "description": (
                "将成功的 问题→SQL 对保存到示例库以供将来检索。"
                "在成功生成并执行 SQL 后调用，以便 Agent 从此次交互中学习。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "用户的自然语言问题。",
                    },
                    "sql": {
                        "type": "string",
                        "description": "回答该问题的正确 SQL。",
                    },
                },
                "required": ["question", "sql"],
            },
        },
    },
]

# ====================================================================
# 工具实现工厂
# ====================================================================


def create_tool_map(db, linker, fewshot, clarifier):
    """创建工具名称 → 可调用对象的映射。

    使用闭包捕获模块实例，使工具实现与 Agent 循环解耦。
    所有工具函数返回可 JSON 序列化的 dict 或字符串。

    Args:
        db: Database 实例
        linker: SchemaLinker 实例
        fewshot: DynamicFewShot 实例
        clarifier: Clarifier 实例

    Returns:
        dict: {tool_name: callable(**kwargs) -> dict|str}
    """

    def _search_relevant_schema(query: str) -> dict:
        linked = linker.link(query)
        return {"linked_schema": linked}

    def _get_full_schema() -> dict:
        schema = db.get_schema_with_values()
        return {"schema": schema}

    def _detect_ambiguity(question: str) -> dict:
        schema_text = db.get_schema_with_values()
        result = clarifier.check_ambiguity(question, schema_text)
        return result

    def _retrieve_examples(query: str, top_k: int = 3) -> dict:
        top_k = max(1, min(top_k, 5))  # clamp to [1, 5]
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
            return {
                "syntax_valid": False,
                "test_passed": False,
                "error": syntax_err,
            }
        test_ok, test_err = db.test_sql(sql)
        if test_ok:
            return {
                "syntax_valid": True,
                "test_passed": True,
                "error": None,
            }
        else:
            return {
                "syntax_valid": True,
                "test_passed": False,
                "error": test_err,
            }

    def _execute_sql(sql: str) -> dict:
        result = db.execute_sql(sql)
        # 截断大结果集以避免撑爆上下文
        if result.get("success") and "rows" in result and result["rows"]:
            if len(result["rows"]) > 50:
                result["rows"] = result["rows"][:50]
                result["truncated"] = True
                result["truncated_message"] = (
                    f"结果被截断，仅显示前 50 行（共 {len(result.get('rows', []))} 行）。"
                )
        return result

    def _add_example_to_memory(question: str, sql: str) -> dict:
        fewshot.add_example(question, sql)
        return {
            "added": True,
            "total_examples": len(fewshot.examples),
        }

    # ask_user_clarification 在此处仅为占位——实际处理在 Agent 循环中
    def _ask_user_clarification(clarification_question: str, options: str) -> dict:
        return {
            "error": "ask_user_clarification 必须通过 Agent 循环处理，不能直接调用。",
        }

    return {
        "search_relevant_schema": _search_relevant_schema,
        "get_full_schema": _get_full_schema,
        "detect_ambiguity": _detect_ambiguity,
        "ask_user_clarification": _ask_user_clarification,
        "retrieve_examples": _retrieve_examples,
        "validate_and_test_sql": _validate_and_test_sql,
        "execute_sql": _execute_sql,
        "add_example_to_memory": _add_example_to_memory,
    }
