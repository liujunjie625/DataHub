"""结果治理：预览大小、落盘、分页。"""

import json

import pytest

from src.query_results import (
    QueryResultStore,
    allows_previous_results,
    build_preview,
)


def test_export_followups_count_as_previous_results():
    """"生成word/excel"类请求 = 延续上一轮结果（大小写混写也要认）。"""
    assert allows_previous_results("生成word")
    assert allows_previous_results("生成Word报告")
    assert allows_previous_results("导出EXCEL")
    assert allows_previous_results("把刚才的结果做成报告")
    assert not allows_previous_results("查一下各区域销售额")
    assert not allows_previous_results("")


def test_preview_is_smaller_than_limit():
    rows = [[i, "x" * 200] for i in range(500)]
    preview = build_preview(rows, ["id", "name"], max_bytes=2048, max_rows=50)
    assert preview["row_count"] == 500
    assert len(preview["preview"]) < 50
    assert len(json.dumps(preview, ensure_ascii=False)) < 4096


def test_save_and_page(tmp_path):
    store = QueryResultStore(root=str(tmp_path))
    descriptor = store.save(
        [[1, "a"], [2, "b"], [3, "c"]], ["id", "name"], "SELECT * FROM t"
    )
    assert descriptor.row_count == 3

    page = store.load_page(descriptor.result_id, offset=1, limit=1)
    assert page["rows"] == [[2, "b"]]
    assert page["has_more"] is True
    assert page["row_count"] == 3


def test_invalid_result_id_rejected(tmp_path):
    store = QueryResultStore(root=str(tmp_path))
    with pytest.raises(ValueError):
        store.load("../../etc/passwd")


def test_list_and_delete_result_files(tmp_path):
    store = QueryResultStore(root=str(tmp_path))
    descriptor = store.save([[1, "a"]], ["id", "name"], "SELECT 1")

    items = store.list_files()
    assert len(items) == 1
    assert items[0]["result_id"] == descriptor.result_id
    assert items[0]["size"] > 0

    assert store.delete(descriptor.result_id) is True
    assert store.list_files() == []
    assert store.delete(descriptor.result_id) is False


def test_previous_results_require_explicit_wording():
    assert allows_previous_results("继续看上一轮结果")
    assert allows_previous_results("基于上次结果再分析一下")
    assert allows_previous_results("继续分页")
    assert allows_previous_results("用上次查询的结果画图")

    # 普通的新问题不应被误判为允许读取旧结果
    assert not allows_previous_results("最近订单情况如何")
    assert not allows_previous_results("之前的订单数据有多少")
