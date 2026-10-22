"""GUI 查询生命周期回归测试（无显示器环境自动跳过）。"""

import threading
import time

import pytest

tk = pytest.importorskip("tkinter")

import src.gui as gui


class _FakeDB:
    connected = True
    db_name = "fake"

    def __init__(self):
        self.closed = False

    def list_databases(self):
        return []

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def app():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("当前环境没有可用的 Tk 显示器")
    root.withdraw()

    try:
        application = gui.Text2SQLGUI(root)
    except tk.TclError:
        root.destroy()
        pytest.skip("无法创建 Tk 窗口")

    # 测试中不弹出连接框，也不访问真实数据库。
    application._connect_databases = lambda: None
    application._show_connection_dialog = lambda callback: None
    application._update_status = lambda: None
    application._refresh_dynamic_examples = lambda: None
    application._reload_linker = lambda: None

    yield application
    root.destroy()


@pytest.fixture(autouse=True)
def _reset_query_state(app):
    """每个测试前把上一轮可能残留的查询状态清掉。"""
    app._processing = False
    app._active_query_id = 0
    app._set_input_enabled(True)
    app.input_text.delete("1.0", tk.END)
    app.agent_instance = None
    app._pending_history = []
    app._resume_thread_id = None
    yield


def test_reconnect_resets_agent_and_closes_old_connection(app, monkeypatch):
    old_db = _FakeDB()
    new_db = _FakeDB()
    app.db = old_db
    app.agent_instance = object()
    app._pending_history = [{"question": "old"}]
    app._resume_thread_id = "th_old"

    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)
    app._show_connection_dialog = lambda callback: callback(new_db)

    app._reset_db()

    assert old_db.closed is True
    assert app.db is new_db
    assert app.agent_instance is None
    assert app._pending_history == []
    assert app._resume_thread_id is None


def test_send_is_ignored_while_processing(app, monkeypatch):
    app.db = _FakeDB()
    calls = []
    started = threading.Event()
    gate = threading.Event()

    def fake_process(question, context, block, query_id):
        calls.append(question)
        started.set()
        gate.wait(2)

    monkeypatch.setattr(app, "_process", fake_process)

    app.input_text.insert("1.0", "q1")
    app._send_message()
    assert started.wait(1)

    # 模拟用户在“思考中”又按了一次 Enter。
    app.input_text.insert("1.0", "q2")
    app._send_message()
    assert calls == ["q1"]
    assert str(app.input_text.cget("state")) == "disabled"

    app._finish_query(app._active_query_id)
    gate.set()
    assert str(app.input_text.cget("state")) == "normal"


def test_current_result_updates_block_and_finishes(app):
    app._processing = True
    app._active_query_id = 3

    block = gui.QueryBlock(app.chat_frame, "q", app)
    shown = []
    block.show_result = lambda *a, **k: shown.append((a, k))

    app._show_result(
        "q",
        {
            "success": True,
            "sql": "SELECT 1",
            "result": {"message": "ok", "rows": [[1]], "columns": ["x"]},
        },
        block,
        3,
    )

    assert app._processing is False
    assert str(app.input_text.cget("state")) == "normal"
    assert shown and shown[0][1]["success"] is True


def test_stale_result_does_not_touch_ui(app):
    app._processing = True
    app._active_query_id = 2

    block = gui.QueryBlock(app.chat_frame, "q", app)
    shown = []
    block.show_result = lambda *a, **k: shown.append(a)

    # 旧 query_id 的结果必须被忽略。
    app._show_result(
        "q", {"success": True, "result": {"message": "old"}}, block, 1
    )
    assert shown == []
    assert app._processing is True

    # 当前 query 的超时错误可以结束本轮并恢复输入。
    app._show_error("q", "timeout", block, 2)
    assert app._processing is False
    assert str(app.input_text.cget("state")) == "normal"


def test_timeout_suppresses_late_thinking_steps(app, monkeypatch):
    app.db = _FakeDB()
    app.agent_instance = None
    app.AGENT_TIMEOUT = 0.1

    class SlowAgent:
        thread_id = None
        conversation_history = []

        def __init__(self, thinking_callback=None):
            self.thinking_callback = thinking_callback

        def run(self, *args, **kwargs):
            time.sleep(0.5)
            self.thinking_callback("🧠", "迟到的思考步骤", "不应显示")
            return {
                "success": True,
                "sql": "SELECT 1",
                "result": {"message": "late"},
                "error": None,
            }

    monkeypatch.setattr(
        gui,
        "create_agent",
        lambda *a, **k: SlowAgent(thinking_callback=k.get("thinking_callback")),
    )

    app._processing = True
    app._active_query_id = 1
    block = gui.QueryBlock(app.chat_frame, "slow", app)
    app.active_block = block

    app._process("slow", "slow", block, 1)
    for _ in range(10):
        app.root.update()
        time.sleep(0.01)

    assert app._processing is False
    assert str(app.input_text.cget("state")) == "normal"

    # 慢线程结束后，迟到的回调不能写进该查询块。
    time.sleep(0.6)
    app.root.update()
    text = block.thinking_text.get("1.0", tk.END)
    assert "迟到的思考步骤" not in text
