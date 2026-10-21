"""结构化知识库：增删查、按库隔离。"""

from src.knowledge_entries import KnowledgeStore


def test_add_and_search(tmp_path):
    store = KnowledgeStore(str(tmp_path / "k.db"))
    entry = store.add(
        "营收口径",
        "只统计已发货订单的金额",
        database_name="sales",
        sql="SELECT SUM(amount) FROM orders WHERE status='shipped'",
        source="财务文档",
    )
    results = store.search("营收 已发货", database_name="sales")
    assert [item.id for item in results] == [entry.id]


def test_database_scoping(tmp_path):
    store = KnowledgeStore(str(tmp_path / "k.db"))
    store.add("A", "alpha", database_name="db1")
    store.add("B", "beta", database_name="db2")
    names = {item.name for item in store.search("", database_name="db1")}
    assert names == {"A"}


def test_generic_entry_visible_everywhere(tmp_path):
    store = KnowledgeStore(str(tmp_path / "k.db"))
    store.add("通用", "所有库都适用的说明")
    assert len(store.search("通用", database_name="any_db")) == 1


def test_delete_and_count(tmp_path):
    store = KnowledgeStore(str(tmp_path / "k.db"))
    entry = store.add("临时", "待删除")
    assert store.count() == 1
    assert store.delete(entry.id)
    assert store.count() == 0
