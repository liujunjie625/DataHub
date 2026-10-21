"""会话线程：完整快照覆盖写入、恢复。"""

from src.threads import ThreadStore


def test_save_and_load_roundtrip(tmp_path):
    store = ThreadStore(str(tmp_path / "threads.db"))
    thread = store.create(title="测试会话")
    messages = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"},
    ]
    store.save(thread.id, messages)

    loaded = store.load(thread.id)
    assert loaded["messages"] == messages
    assert loaded["title"] == "测试会话"


def test_snapshot_is_overwritten_not_appended(tmp_path):
    store = ThreadStore(str(tmp_path / "threads.db"))
    thread = store.create()
    store.save(thread.id, [{"role": "user", "content": "第一轮"}])
    store.save(
        thread.id,
        [
            {"role": "user", "content": "第一轮"},
            {"role": "assistant", "content": "回答"},
        ],
    )
    assert len(store.load(thread.id)["messages"]) == 2


def test_resume_by_id_and_list_order(tmp_path):
    store = ThreadStore(str(tmp_path / "threads.db"))
    first = store.create(title="A")
    second = store.create(title="B")
    store.save(first.id, [{"role": "user", "content": "a"}])
    store.save(second.id, [{"role": "user", "content": "b"}])

    assert store.list()[0].id == second.id
    assert store.load(first.id)["title"] == "A"


def test_title_is_guessed_from_first_user_message(tmp_path):
    store = ThreadStore(str(tmp_path / "threads.db"))
    thread = store.create()
    store.save(thread.id, [{"role": "user", "content": "统计每个业务员的客户数"}])
    assert store.load(thread.id)["title"].startswith("统计每个业务员")


def test_delete(tmp_path):
    store = ThreadStore(str(tmp_path / "threads.db"))
    thread = store.create()
    assert store.delete(thread.id)
    assert store.load(thread.id) is None
