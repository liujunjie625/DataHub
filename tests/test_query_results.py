"""结果治理：预览大小、落盘、分页。"""

import json

import pytest

from src.query_results import QueryResultStore, build_preview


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
