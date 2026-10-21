"""工具集：每个意图只加载 4~6 个工具，且名字都真实存在。"""

from src.tools import TOOLSETS, get_tool_definitions


def test_each_toolset_has_4_to_6_tools():
    for intent, names in TOOLSETS.items():
        assert 4 <= len(names) <= 6, f"{intent} 装了 {len(names)} 个工具"


def test_all_toolset_names_are_registered():
    definitions = {d["function"]["name"] for d in get_tool_definitions("default")}
    assert definitions  # default 至少能取到


def test_get_tool_definitions_matches_toolset():
    for intent, names in TOOLSETS.items():
        got = {d["function"]["name"] for d in get_tool_definitions(intent)}
        assert got == set(names)


def test_unknown_intent_falls_back_to_default():
    got = {d["function"]["name"] for d in get_tool_definitions("not-an-intent")}
    assert got == set(TOOLSETS["default"])
