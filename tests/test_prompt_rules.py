"""SYSTEM_PROMPT 关键行为规则的存在性守卫（防止重构时被顺手删掉）。"""

import src.agent_pydantic as ap


def test_condition_fidelity_rule_present():
    p = ap.SYSTEM_PROMPT
    assert "条件保真" in p
    assert "原样" in p
    assert "凑出结果" in p          # 明确禁止平移邻近值顶数


def test_pre_submit_self_check_covers_columns_and_conditions():
    p = ap.SYSTEM_PROMPT
    assert "交卷前自检" in p
    assert "每个时间/类别/阈值/主体条件" in p


def test_empty_result_rule_bars_condition_migration():
    p = ap.SYSTEM_PROMPT
    assert "邻近时间/邻近" in p     # 空集挽救禁令覆盖"挪条件"形态
