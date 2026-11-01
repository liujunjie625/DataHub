"""pydantic 后端的长期记忆注入：案例格式化、开关环境变量、成功沉淀入口。"""

import src.agent_pydantic as ap


def test_fmt_examples_blocks_copyable_names_and_lists_pairs():
    block = ap._fmt_examples([
        {"question": "有多少学生", "sql": "SELECT\n  COUNT(*)\n  FROM student", "schema": "student"},
    ])
    assert "参考案例" in block
    assert "禁止照抄" in block
    # SQL 折行被压平到一行
    assert "SQL: SELECT COUNT(*) FROM student" in block


def test_fmt_examples_skips_empty_and_counts():
    block = ap._fmt_examples([
        {"question": "", "sql": "SELECT 1"},
        {"question": "有效问题", "sql": "SELECT 2"},
        {"question": "另一条", "sql": "SELECT 3"},
    ])
    # 注入的条数 = "SQL:" 出现次数（run() 里靠它计数）
    assert block.count("\n   SQL: ") == 2


def test_fmt_examples_empty_input_returns_blank():
    assert ap._fmt_examples([]) == ""
    assert ap._fmt_examples([{"question": "x", "sql": ""}]) == ""


def test_long_schema_not_inlined_as_tag():
    long_schema = "Table student: " + "x" * 200
    block = ap._fmt_examples([{"question": "q", "sql": "SELECT 1", "schema": long_schema}])
    assert "库：" not in block, "长建表文本不应塞进参考区"


def test_flags_read_env(monkeypatch):
    monkeypatch.delenv("FEWSHOT_AUTO_LEARN", raising=False)
    monkeypatch.delenv("FEWSHOT_AUTO_INJECT", raising=False)
    assert ap._auto_learn_enabled() is True      # 默认开
    assert ap._fewshot_enabled() is True
    for off in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("FEWSHOT_AUTO_LEARN", off)
        assert ap._auto_learn_enabled() is False


def test_learn_sql_writes_auto_and_dedups(tmp_path, monkeypatch):
    import json
    import src.dynamic_fewshot as df
    seed = tmp_path / "seed.json"
    seed.write_text("[]", encoding="utf-8")
    auto = tmp_path / "auto.json"
    monkeypatch.setattr(df, "FEWSHOT_DATA_PATH", str(seed))
    monkeypatch.setattr(df, "FEWSHOT_AUTO_PATH", str(auto))
    from src.dynamic_fewshot import DynamicFewShot
    fs = DynamicFewShot(load_embedder=False)
    assert ap._learn_sql(fs, "问题", "SELECT 1", "sales_db") is True
    assert ap._learn_sql(fs, "问题", "SELECT 1", "sales_db") is False  # 去重
    data = json.loads(auto.read_text(encoding="utf-8"))
    assert data[0]["schema"] == "sales_db"


def test_learn_sql_noop_on_missing_inputs():
    assert ap._learn_sql(None, "q", "SELECT 1", "db") is False
    class _Any:  # noqa
        pass
    # 空 SQL 直接 False，不会调用到 fewshot
    assert ap._learn_sql(_Any(), "q", "", "db") is False
