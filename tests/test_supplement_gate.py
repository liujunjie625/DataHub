"""业务补充规则的门控：默认开，ALLOW_EMPTY_SUPPLEMENT=0（评测）时关。"""

import src.agent_pydantic as ap


def test_supplement_enabled_default_on(monkeypatch):
    monkeypatch.delenv("ALLOW_EMPTY_SUPPLEMENT", raising=False)
    assert ap._supplement_enabled() is True


def test_supplement_disabled_values(monkeypatch):
    for off in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("ALLOW_EMPTY_SUPPLEMENT", off)
        assert ap._supplement_enabled() is False


def test_supplement_rule_requires_strict_first_and_labels():
    r = ap._SUPPLEMENT_RULE
    assert "拿到空集之后才可" in r
    assert "仅供参考" in r
    assert "禁止用补充" in r          # final_sql 不许被顶替
    assert "多少/有没有" in r          # 计数/存在性问题不跑补充


def test_auto_learn_gate(monkeypatch):
    """FEWSHOT_AUTO_LEARN：默认开，0/false/no/off 关（两个后端共用此口径）。"""
    monkeypatch.delenv("FEWSHOT_AUTO_LEARN", raising=False)
    assert ap._auto_learn_enabled() is True
    for off in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("FEWSHOT_AUTO_LEARN", off)
        assert ap._auto_learn_enabled() is False
