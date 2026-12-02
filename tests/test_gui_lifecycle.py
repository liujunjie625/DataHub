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
    """新版 _reset_db：无弹窗，按 .env 配置后台重连（MultiDatabase 打桩）。"""
    app.root.after_cancel(app._startup_connect_job)   # 不让启动定时器干扰本用例
    old_db = _FakeDB()
    new_db = _FakeDB()
    app.db = old_db
    app.agent_instance = object()
    app._pending_history = [{"question": "old"}]
    app._resume_thread_id = "th_old"

    import src.config as config_mod
    import src.database as db_mod
    monkeypatch.setattr(config_mod, "DATABASES", [{"engine": "sqlite", "path": "x"}])
    monkeypatch.setattr(db_mod, "MultiDatabase", lambda cfg: new_db)

    app._reset_db()

    # 重连在工作线程完成、结果回投 Tk 事件队列：泵一下事件循环等落地
    deadline = time.time() + 3
    while app.db is old_db and time.time() < deadline:
        app.root.update()
        time.sleep(0.02)

    assert old_db.closed is True
    assert app.db is new_db
    assert app.agent_instance is None
    assert app._pending_history == []
    assert app._resume_thread_id is None


class _FakeMDB:
    """按需取数模式的空注册表替身。"""
    connected = False

    def __init__(self, configs=None):
        self.databases = {}

    def list_databases(self):
        return []

    def close(self):
        pass


def _patch_empty_backend(app, monkeypatch):
    import src.config as config_mod
    import src.database as db_mod
    monkeypatch.setattr(config_mod, "DATABASES", [])
    monkeypatch.setattr(config_mod, "PLATFORM_SOURCES", [])
    monkeypatch.setenv("MODEL_API_KEY", "k")   # 凭证走 get_llm_credentials 实时读环境
    monkeypatch.setattr(db_mod, "MultiDatabase", _FakeMDB)


def test_send_never_blocked_without_any_source(app, monkeypatch):
    """按需取数模式：没有预配置源也能发送（空 db 会自动补注册表供 attach 使用）。"""
    app.root.after_cancel(app._startup_connect_job)
    _patch_empty_backend(app, monkeypatch)
    app.db = None
    calls = []
    monkeypatch.setattr(app, "_process", lambda q, c, b, qi: calls.append(q))

    app.input_text.insert("1.0", "帮我查个网站的数据")
    app._send_message()
    assert app._processing is True and app.db is not None

    deadline = time.time() + 2
    while not calls and time.time() < deadline:
        app.root.update()
        time.sleep(0.02)
    assert calls == ["帮我查个网站的数据"]
    app._finish_query(app._active_query_id)


def test_boot_shows_on_demand_guidance(app, monkeypatch):
    """无库无平台源启动：状态栏"按需取数模式" + 聊天区 💡 引导气泡（同步核心直测）。"""
    app.root.after_cancel(app._startup_connect_job)
    _patch_empty_backend(app, monkeypatch)
    app.db = None
    monkeypatch.setattr(app, "_reload_linker", lambda: None)
    monkeypatch.setattr(app, "_load_embedding", lambda: None)
    monkeypatch.setattr(app, "_poll_embedding", lambda: None)

    app._apply_connected(_FakeMDB())   # 线程+after 的时序交给生产，测试直达核心

    assert app.db is not None
    assert "按需取数" in str(app.status_label.cget("text"))
    bubbles = [w.cget("text") for f in app.chat_frame.winfo_children()
               for w in f.winfo_children() if isinstance(w, tk.Label)]
    assert any("💡" in b for b in bubbles)


def test_boot_missing_key_status_hint(app, monkeypatch):
    """缺 MODEL_API_KEY：只占状态栏一行（不再弹配置教学气泡）。"""
    app.root.after_cancel(app._startup_connect_job)
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(app, "_reload_linker", lambda: None)
    monkeypatch.setattr(app, "_load_embedding", lambda: None)
    monkeypatch.setattr(app, "_poll_embedding", lambda: None)
    app._apply_connected(_FakeMDB())
    assert "MODEL_API_KEY" in str(app.status_label.cget("text"))
    bubbles = [w.cget("text") for f in app.chat_frame.winfo_children()
               for w in f.winfo_children() if isinstance(w, tk.Label)]
    assert not any("MODEL_API_KEY" in b for b in bubbles)


def test_normalize_clarifications_cleans_options():
    """澄清条目归一：JSON 提取人话、dict 取 label、SQL/超长/重复剔除、question 兼容。"""
    from src.gui import normalize_clarifications
    items = [
        {"prompt": '{"question": "统计哪个时间范围？", "type": "clarify"}',
         "options": ['{"label": "最近7天", "value": "7d"}',
                     "最近30天", "最近30天",
                     "SELECT created_at >= now()-7d",
                     "长" * 60]},
        {"prompt": "营收口径是什么？", "options": None},
        {"question": "要输出什么形式？"},
        "随口一句需要确认的话",
    ]
    out = normalize_clarifications(items)
    assert len(out) == 4
    assert out[0]["prompt"] == "统计哪个时间范围？"
    assert out[0]["options"] == ["最近7天", "最近30天"]
    assert out[1] == {"prompt": "营收口径是什么？", "options": []}
    assert out[2]["prompt"] == "要输出什么形式？"
    assert out[3]["prompt"] == "随口一句需要确认的话"


def test_reconnect_without_config_builds_empty_registry(app, monkeypatch):
    """重连按钮：无配置也重建空注册表（保住 attach 入口）并丢弃旧 Agent。"""
    app.root.after_cancel(app._startup_connect_job)
    import src.database as db_mod
    _patch_empty_backend(app, monkeypatch)
    made = {}

    def factory(cfgs):
        m = _FakeMDB()
        made["m"] = m
        return m
    monkeypatch.setattr(db_mod, "MultiDatabase", factory)
    app.agent_instance = object()
    monkeypatch.setattr(app, "_reload_linker", lambda: None)

    app._reset_db()
    deadline = time.time() + 2
    while app.agent_instance is not None and time.time() < deadline:
        app.root.update()
        time.sleep(0.02)

    assert made.get("m") is not None and app.db is made["m"]
    assert app.agent_instance is None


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
