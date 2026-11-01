"""交卷门禁单元测试：假 db/假 runtime 直接裁决 output_validator，不碰 LLM。

覆盖两层判定：
  可执行性门禁——final_sql 必须本轮成功执行过，否则验证执行/打回；
  ①空集矛盾——执行结果 0 行时，回答必须结论先行，禁止无标注地展示数据表。
"""

import types

import pytest
from pydantic_ai import ModelRetry

import src.agent_pydantic as ap


def _rt():
    return types.SimpleNamespace(
        executed_sqls=[], gate_rejects=0, think=lambda *a, **k: None)


def _db(result):
    calls = []

    def execute_sql(sql):
        calls.append(sql)
        return dict(result)

    return types.SimpleNamespace(execute_sql=execute_sql), calls


def _out(sql, answer="测试回答"):
    return ap.FinalAnswer(answer=answer, final_sql=sql)


# ------------------------------------------------------------
# 归一化与检测辅助函数
# ------------------------------------------------------------
def test_sql_norm():
    assert ap._sql_norm("  SELECT   a FROM t ;  ") == "SELECT a FROM t"
    assert ap._sql_norm(None) == ""
    # 大小写敏感：字面值不同不能被当成同一条
    assert ap._sql_norm("SELECT 'A'") != ap._sql_norm("SELECT 'a'")


def test_conclusion_markers():
    assert ap._concludes_no_data("没有 2026 年 10 月的工资记录")
    assert ap._concludes_no_data("未找到问题所述情形；以下为放宽条件的相近记录，仅供参考")
    assert ap._concludes_no_data("公司未发生过重伤事故")
    assert not ap._concludes_no_data("2026 年 9 月共有 3 名员工有工资记录")
    # 数据内容里的"无伤亡"不算结论
    assert not ap._concludes_no_data("| 2026-05-02 | 未遂事件 | 无伤亡 |")


def test_data_table_detection():
    assert ap._looks_like_data_table("| 员工 | 工资 |\n|---|---|\n| 张伟 | 12000 |")
    assert ap._looks_like_data_table("|a|b|\n|c|d|\n|e|f|")
    assert not ap._looks_like_data_table("张伟工资 12000 元，李娜 8000 元")
    assert not ap._looks_like_data_table("")


def test_emptyset_conflict_matrix():
    table = "| 员工 | 工资 |\n|---|---|\n| 张伟 | 12000 |"
    # 空集 + 表格 + 无结论 → 违规
    assert ap._emptyset_conflict(0, table) is not None
    # 空集 + 表格 + 结论先行（合法补充）→ 放行
    assert ap._emptyset_conflict(
        0, "结论：未找到 2026 年 10 月的记录。\n未找到问题所述情形；"
           "以下为放宽条件的相近记录，仅供参考：\n" + table) is None
    # 空集 + 纯文字（无表格）→ 不属本检测范畴
    assert ap._emptyset_conflict(0, "张伟工资 12000 元") is None
    # 非空集 / 行数未知 → 放行
    assert ap._emptyset_conflict(5, table) is None
    assert ap._emptyset_conflict(None, table) is None


# ------------------------------------------------------------
# 可执行性门禁
# ------------------------------------------------------------
def test_gate_passes_executed_sql_without_rerun():
    """本轮成功执行过的 SQL：直接放行，绝不重跑（省一次查询）。"""
    rt = _rt()
    rt.executed_sqls.append({"norm": ap._sql_norm("SELECT a FROM t"),
                             "ok": True, "row_count": 3})
    db, calls = _db({"success": False, "error": "不该被调用"})
    out = ap._make_output_gate(rt, db)(_out("SELECT a FROM t ;"))
    assert isinstance(out, ap.FinalAnswer)
    assert calls == []


def test_gate_reruns_unexecuted_sql_and_passes_if_ok():
    """没执行过 → 代码原样验证执行；成功即放行并记入账本。"""
    rt = _rt()
    db, calls = _db({"success": True, "rows": [(1,), (2,)]})
    ap._make_output_gate(rt, db)(_out("SELECT b FROM t"))
    assert calls == ["SELECT b FROM t"]
    assert rt.executed_sqls[-1] == {"norm": "SELECT b FROM t",
                                    "ok": True, "row_count": 2}
    assert rt.gate_rejects == 0


def test_gate_rejects_once_when_execution_fails():
    """未执行 + 验证也报错 → ModelRetry，理由带上数据库原始错误。"""
    rt = _rt()
    db, _ = _db({"success": False, "error": "no such table: nope"})
    with pytest.raises(ModelRetry) as excinfo:
        ap._make_output_gate(rt, db)(_out("SELECT c FROM nope"))
    assert "no such table" in str(excinfo.value)
    assert rt.gate_rejects == 1


def test_gate_rejects_only_once_then_passes():
    """打回一次后仍不合格 → 带缺陷放行，防验证风暴烧光轮次。"""
    rt = _rt()
    db, _ = _db({"success": False, "error": "syntax error"})
    gate = ap._make_output_gate(rt, db)
    with pytest.raises(ModelRetry):
        gate(_out("SELECT 1x"))
    assert isinstance(gate(_out("SELECT 1x")), ap.FinalAnswer)


def test_gate_executed_but_failed_revalidates():
    """跑过但当时报错的 SQL：交卷时再验证一次，仍失败 → 打回。"""
    rt = _rt()
    rt.executed_sqls.append({"norm": "SELECT d FROM t", "ok": False,
                             "row_count": None})
    db, calls = _db({"success": False, "error": "ambiguous column"})
    with pytest.raises(ModelRetry):
        ap._make_output_gate(rt, db)(_out("SELECT d FROM t"))
    assert calls == ["SELECT d FROM t"]


def test_gate_skips_answer_without_sql():
    """澄清/拒答（无 final_sql）不触发任何执行。"""
    rt = _rt()
    db, calls = _db({"success": True})
    gate = ap._make_output_gate(rt, db)
    gate(ap.FinalAnswer(answer="请澄清一下", final_sql=None))
    gate(ap.FinalAnswer(answer="纯文本", final_sql="   "))
    assert calls == []


def test_gate_db_crash_passes():
    """门禁自身异常（连接炸了）不能拦死答题——放行。"""
    rt = _rt()

    def boom(sql):
        raise RuntimeError("connection lost")

    db = types.SimpleNamespace(execute_sql=boom)
    out = ap._make_output_gate(rt, db)(_out("SELECT 1"))
    assert isinstance(out, ap.FinalAnswer)


def test_gate_env_switch(monkeypatch):
    monkeypatch.delenv("ANSWER_GATE", raising=False)
    assert ap._gate_enabled() is True
    for off in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("ANSWER_GATE", off)
        assert ap._gate_enabled() is False


# ------------------------------------------------------------
# ①空集矛盾：门禁端到端行为
# ------------------------------------------------------------
_TABLE = "| 员工 | 2026年8月工资 |\n|---|---|\n| 张伟 | 12000 |\n| 李娜 | 8000 |"


def test_gate_rejects_emptyset_with_unlabeled_table():
    """核心场景：查询 0 行、回答直接贴 8/9 月数据表、零结论 → 打回。"""
    rt = _rt()
    rt.executed_sqls.append({"norm": "SELECT e FROM s WHERE m = '2026-10'",
                             "ok": True, "row_count": 0})
    db, calls = _db({"success": True})
    with pytest.raises(ModelRetry) as excinfo:
        ap._make_output_gate(rt, db)(
            _out("SELECT e FROM s WHERE m = '2026-10'", answer="各员工工资如下：\n" + _TABLE))
    assert "空集" in str(excinfo.value)
    assert calls == []          # 已执行过，不该重跑
    assert rt.gate_rejects == 1


def test_gate_passes_emptyset_with_conclusion_first():
    """结论先行 + 标注补充（业务模式合法形态）→ 放行。"""
    rt = _rt()
    rt.executed_sqls.append({"norm": "SELECT e FROM s WHERE m = '2026-10'",
                             "ok": True, "row_count": 0})
    db, calls = _db({"success": True})
    answer = ("结论：未找到 2026 年 10 月的工资记录。\n"
              "未找到问题所述情形；以下为放宽条件的相近记录，仅供参考：\n" + _TABLE)
    out = ap._make_output_gate(rt, db)(
        _out("SELECT e FROM s WHERE m = '2026-10'", answer=answer))
    assert isinstance(out, ap.FinalAnswer)
    assert calls == [] and rt.gate_rejects == 0


def test_gate_second_emptyset_conflict_passes_through():
    """打回一次后模型仍不改 → 带缺陷放行，不死循环。"""
    rt = _rt()
    rt.executed_sqls.append({"norm": "SELECT z FROM t", "ok": True, "row_count": 0})
    db, _ = _db({"success": True})
    gate = ap._make_output_gate(rt, db)
    with pytest.raises(ModelRetry):
        gate(_out("SELECT z FROM t", answer="结果如下：\n" + _TABLE))
    assert isinstance(gate(_out("SELECT z FROM t", answer="结果如下：\n" + _TABLE)),
                      ap.FinalAnswer)


def test_gate_conflict_also_checked_after_rerun_validation():
    """没执行过 + 验证执行返回空集 + 回答贴表 → 同样打回。"""
    rt = _rt()
    db, calls = _db({"success": True, "rows": []})
    with pytest.raises(ModelRetry):
        ap._make_output_gate(rt, db)(
            _out("SELECT w FROM t", answer="明细：\n" + _TABLE))
    assert calls == ["SELECT w FROM t"]
    assert rt.executed_sqls[-1]["row_count"] == 0


# ------------------------------------------------------------
# 真实 pydantic-ai 执行图集成：ModelRetry 预算 = retries=1，恰好吃得下一次打回
# ------------------------------------------------------------
def test_real_agent_bounces_rejection_without_crash():
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel
    rt = _rt()
    rt.executed_sqls.append({"norm": "SELECT bad", "ok": True, "row_count": 0})
    db, _ = _db({"success": True})
    bad_answer = "明细：\n| a | b |\n|---|---|\n| 1 | 2 |"
    agent = Agent(
        TestModel(custom_output_args={"answer": bad_answer, "final_sql": "SELECT bad"}),
        output_type=ap.FinalAnswer, retries=1)
    agent.output_validator(ap._make_output_gate(rt, db))
    result = agent.run_sync("q")
    # 违规交卷被拦下重试，重试仍违规 → 带缺陷放行，整条链不崩
    assert isinstance(result.output, ap.FinalAnswer)
    assert rt.gate_rejects == 1


def test_real_agent_passes_clean_submission():
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel
    rt = _rt()
    rt.executed_sqls.append({"norm": "SELECT good", "ok": True, "row_count": 2})
    db, calls = _db({"success": True})
    agent = Agent(
        TestModel(custom_output_args={"answer": "共 2 条", "final_sql": "SELECT good"}),
        output_type=ap.FinalAnswer, retries=1)
    agent.output_validator(ap._make_output_gate(rt, db))
    result = agent.run_sync("q")
    assert result.output.final_sql == "SELECT good"
    assert calls == [] and rt.gate_rejects == 0


# ------------------------------------------------------------
# 账本记录
# ------------------------------------------------------------
def test_ledger_records_success_error_and_rowcount():
    """runtime.call 记账：成败与行数都要正确落账。"""
    rt = ap.AgentContext(tool_map={
        "execute_sql": lambda sql: (
            {"success": True, "row_count": 7} if "good" in sql
            else {"success": True, "row_count": 0} if "empty" in sql
            else {"success": False, "error": "no such table"}),
    })
    rt.call("execute_sql", {"sql": "SELECT good FROM t"})
    rt.call("execute_sql", {"sql": "SELECT empty FROM t"})
    rt.call("execute_sql", {"sql": "SELECT bad FROM t"})
    assert [(e["ok"], e["row_count"]) for e in rt.executed_sqls] == [
        (True, 7), (True, 0), (False, None)]
