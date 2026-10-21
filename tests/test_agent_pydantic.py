"""pydantic-ai 后端的静态装配检查（不访问网络）。"""

import pytest

from src.agent_pydantic import AgentContext, PydanticAgent, _build_tools, _jsonable


def test_intent_guessing():
    assert PydanticAgent._guess_intent("有哪些产品") == "listing"
    assert PydanticAgent._guess_intent("查看所有表") == "schema"
    assert PydanticAgent._guess_intent("把所有信息关联起来") == "wide"
    assert PydanticAgent._guess_intent("画个柱状图") == "chart"
    assert PydanticAgent._guess_intent("消费最高的客户是谁") == "analytics"


def test_tool_functions_exist():
    runtime = AgentContext(tool_map={})
    tools = _build_tools(runtime)
    assert "list_tables" in tools
    assert "introspect_schema" in tools
    assert "execute_sql" in tools
    assert "read_result_page" in tools


def test_jsonable_handles_decimal_and_dates():
    from datetime import date
    from decimal import Decimal

    value = _jsonable({"a": Decimal("1.5"), "b": date(2026, 1, 2)})
    assert value == {"a": "1.5", "b": "2026-01-02"}


def test_agent_can_be_built_with_tools():
    """用 TestModel 验证工具 schema 能被 pydantic-ai 接受（不发请求）。"""
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    runtime = AgentContext(tool_map={})
    tools = list(_build_tools(runtime).values())[:3]
    agent = Agent(TestModel(), system_prompt="test", tools=tools)
    assert agent is not None
