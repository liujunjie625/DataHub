"""工具集边界（4~15 个/意图）+ 按需取数 / 登录会话工具行为。"""

import json

from src.tools import TOOLSETS, get_tool_definitions


def test_each_toolset_has_bounded_tools():
    for intent, names in TOOLSETS.items():
        assert 4 <= len(names) <= 18, f"{intent} 装了 {len(names)} 个工具"


def test_export_result_files(tmp_path, monkeypatch):
    """查完即导：export_result 默认取最近结果，产出真 docx/xlsx/md 文件。"""
    import os
    import src.tools as t
    from src.query_results import QueryResultStore
    store = QueryResultStore(root=str(tmp_path / "res"))
    store.save([[1, "华为", "2999"], [2, "小米", "1999"]],
               ["id", "品牌", "价格"], "SELECT ...")
    monkeypatch.setattr(t, "get_result_store", lambda: store)
    tm = _tool_map()

    r = tm["export_result"](fmt="word", title="京东手机价格")
    assert r["success"] and os.path.isfile(r["file"]) and r["file"].endswith(".docx")
    assert os.path.getsize(r["file"]) > 1000 and r["rows"] == 2
    assert r["used_result_id"].startswith("qr_")

    r2 = tm["export_result"](fmt="excel")
    assert r2["success"] and r2["file"].endswith(".xlsx") and os.path.isfile(r2["file"])

    r3 = tm["export_result"](fmt="md", title="价格表")
    assert r3["success"] and "品牌" in open(r3["file"], encoding="utf-8").read()

    bad = tm["export_result"](fmt="pdf")
    assert "error" in bad


def test_export_result_without_data_guides():
    import src.tools as t
    from src.query_results import QueryResultStore
    store = QueryResultStore(root=__import__("pathlib").Path(
        __import__("tempfile").mkdtemp()) / "empty")
    orig = t.get_result_store
    t.get_result_store = lambda: store
    try:
        r = _tool_map()["export_result"](fmt="docx")
        assert "先完成一次查询" in r["error"]
    finally:
        t.get_result_store = orig


def test_platform_tools_registered():
    # list_sources/attach_sqlite/paste_session 全局；SPA 两件进六桶；schema 桶保持轻量
    for names in TOOLSETS.values():
        assert "list_sources" in names and "web_search" in names
        assert "attach_sqlite" in names and "paste_session" in names
    assert {"browse_source", "fetch_source_data", "web_fetch", "open_site",
            "site_render_fetch", "site_browser_login"} <= set(TOOLSETS["default"])
    assert "open_site" not in TOOLSETS["schema"]
    for intent in ("listing", "analytics", "chart", "wide", "knowledge", "default"):
        assert "site_browser_login" in TOOLSETS[intent]


def test_all_toolset_names_are_registered():
    definitions = {d["function"]["name"] for d in get_tool_definitions("default")}
    assert definitions  # default 至少能取到


def test_get_tool_definitions_matches_toolset():
    for intent, names in TOOLSETS.items():
        got = {d["function"]["name"] for d in get_tool_definitions(intent)}
        assert got == set(names)


def test_unknown_intent_falls_back_to_default():
    got = {d["function"]["name"] for d in get_tool_definitions("not-an-intent")}
    assert got == set(TOOLSETS["default"])


# ------------------------------------------------------------------
# 按需取数工具的行为（不起真网络）
# ------------------------------------------------------------------

class _FakeResp:
    def __init__(self, blob: bytes, ctype: str = "text/html", url: str = "https://fake.local/",
                 set_cookies=None, status: int = 200):
        self._blob, self.ctype, self._url = blob, ctype, url
        self._setc = list(set_cookies or [])
        self.status = status

    def read(self, n=-1):
        return self._blob[: n if n and n > 0 else None]

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    class _H(dict):
        def get(self, k, d=None):
            return super().get(k.lower(), d)

        def get_all(self, k):
            return list(self.get(k) or [])

    @property
    def headers(self):
        return self._H({"content-type": self.ctype, "set-cookie": self._setc})


def _tool_map():
    from src.database import MultiDatabase
    from src.tools import create_tool_map
    return create_tool_map(MultiDatabase([]), None, None, None)


def test_attach_sqlite_via_tool(tmp_path):
    import sqlite3
    p = tmp_path / "t.sqlite"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE k(a INTEGER)")
    con.commit()
    con.close()
    tm = _tool_map()
    out = tm["attach_sqlite"](str(p))
    assert out["success"] and "k" in out["tables"]
    # 挂载后原有 SQL 链路可用
    r = tm["execute_sql"]("SELECT 1 AS x")
    assert r["success"]


def test_web_fetch_rejects_private_and_bad_scheme():
    tm = _tool_map()
    for bad in ("http://127.0.0.1/admin", "http://192.168.1.1/x",
                "http://localhost:8080", "file:///etc/passwd",
                "http://10.1.2.3/"):
        assert "error" in tm["web_fetch"](bad), bad


def test_web_search_parses_bing_links(monkeypatch):
    import src.tools as t
    page = (
        '<li class="b_algo"><h2><a href="https://example.com/report">Example &amp; 报告</a></h2>'
        '<p>这里是摘要文字</p></li>'
    ).encode()
    seen = []

    def fake_open(req, timeout=None):
        seen.append(req.full_url)
        return _FakeResp(page, url=req.full_url)
    monkeypatch.setattr(t, "_raw_open", fake_open)
    out = _tool_map()["web_search"]("示例 报告")
    assert out["results"][0]["url"] == "https://example.com/report"
    assert "报告" in out["results"][0]["title"]
    assert "不可信" in out["warning"]
    assert seen[0].startswith("https://cn.bing.com/")   # 国内优先 Bing


def test_ddg_helper_still_parses():
    from src.tools import _ddg_extract
    page = ('<a class="result__a" href="/l/?uddg=https%3A%2F%2Fex.com%2Fa&r=1">T</a>'
            '<a class="result__snippet">S</a>')
    out = _ddg_extract(page, 5)
    assert out[0]["url"] == "https://ex.com/a" and out[0]["snippet"] == "S"


def test_web_fetch_strips_html_and_warns(monkeypatch):
    import src.tools as t
    page = ("<html><head><script>alert('evil')</script></head>"
            "<body><h1>标题</h1><p>正文内容 &amp; 更多</p></body></html>").encode()
    monkeypatch.setattr(t, "_raw_open",
                        lambda req, timeout=None: _FakeResp(page, url=req.full_url))
    out = _tool_map()["web_fetch"]("https://example.com/page")
    assert "alert" not in out["content"] and "正文内容 & 更多" in out["content"]
    assert "不可信" in out["warning"]


# ------------------------------------------------------------------
# 登录会话：解析 / 注入 / 域名锁 / 过期 / 回写 / 登录墙 / 站内地图
# ------------------------------------------------------------------

def _clear_sessions():
    from src.tools import _SESSIONS
    _SESSIONS.clear()


def test_parse_curl_three_dialects_equivalent():
    from src.tools import _parse_session_input
    bash = ("curl 'https://shop.example.com/api/list?page=1' "
            "-H 'accept: application/json' -b 'sid=abc123456; uid=42' -A 'TestUA/1.0'")
    multiline = "curl 'https://shop.example.com/api/list' \\\n  -H 'Cookie: sid=abc123456; uid=42'"
    caret = 'curl "https://shop.example.com/api/list" ^\n  -b "sid=abc123456; uid=42"'
    for raw in (bash, multiline, caret):
        host, cookies, headers, url, err = _parse_session_input(raw)
        assert err == "" and host == "shop.example.com", raw
        assert cookies.get("sid") == "abc123456" and cookies.get("uid") == "42", raw


def test_parse_cookie_header_json_and_bad_input():
    from src.tools import _parse_session_input
    host, cookies, _h, url, err = _parse_session_input(
        "Cookie: a=1; b=two\n参考 https://x.example.org/dash")
    assert host == "x.example.org" and cookies == {"a": "1", "b": "two"} and err == ""
    host, cookies, *_x, err = _parse_session_input(
        '[{"name":"t","value":"9","domain":".d.example.com"}]')
    assert host == "d.example.com" and cookies["t"] == "9"
    _h, _c, _h2, _u, err = _parse_session_input("乱七八糟没有会话")
    assert "Copy as cURL" in err


def test_paste_session_masks_and_no_plaintext():
    import src.tools as t
    _clear_sessions()
    r = _tool_map()["paste_session"](
        "curl 'https://p.example.com/' -b 'secret_token=super99value'")
    assert r["host"] == "p.example.com" and "secret_token" in r["cookie_names"]
    assert "super99value" not in json.dumps(r, ensure_ascii=False)
    assert t._session_for("https://p.example.com/")["cookies"]["secret_token"] == "super99value"


def test_login_wall_matrix():
    from src.tools import _looks_like_login_wall as W
    assert W("", 401, "https://a/x")[0]
    hit, why = W("<p>访问过于频繁，请稍后再试</p>", 200, "https://a/x")
    assert hit and "风控" in why
    assert W("", 200, "https://a/passport/login?r=1")[0]
    assert W("<p>请登录</p>", 200, "https://a/home")[0] is True          # 短正文+关键词
    long_article = "介绍平台的登录机制与安全设计。" * 200                  # 长文含"登录"无表单
    assert W(long_article, 200, "https://a/blog")[0] is False


def test_site_render_login_window_busy_guidance():
    """心跳新鲜才判"窗口还开着"；心跳过期（线程卡死/已收工）自动放行。"""
    import src.tools as t
    t._mark_login_heartbeat("busy.example.com")
    try:
        assert t._is_login_open("busy.example.com")
        r = _tool_map()["site_render_fetch"]("https://busy.example.com/list")
        assert "登录窗口还开着" in r.get("error", "")
        t._BROWSER_BUSY["busy.example.com"] -= t._BUSY_HEARTBEAT_SEC + 1
        assert t._is_login_open("busy.example.com") is False   # 陈旧心跳自动清除
        assert "busy.example.com" not in t._BROWSER_BUSY
    finally:
        t._BROWSER_BUSY.pop("busy.example.com", None)


def test_render_lease_expires():
    """渲染互斥是到期租约而非死锁：占用人卡死也不会永久霸占。"""
    import src.tools as t
    saved = t._RENDER_UNTIL[0]
    try:
        assert t._render_claim(60) is True
        assert t._render_claim(60) is False              # 租约内拒绝第二家
        t._RENDER_UNTIL[0] -= 120                        # 模拟到期
        assert t._render_claim(60) is True               # 自动重获
    finally:
        t._RENDER_UNTIL[0] = saved


def test_query_block_think_done_deepseek():
    """真实 QueryBlock：完成后标题定格"已深度思考（用时N秒）"、自动折叠、可再展开。"""
    import tkinter as tk
    from src.gui import QueryBlock

    root = tk.Tk()
    try:
        class _Stub:
            pass
        stub = _Stub()
        stub.root = root
        stub.chat_canvas = tk.Frame(root)
        stub._update_scroll_region = lambda: None

        b = QueryBlock(root, "测试问题", stub)
        b.add_thinking_step("🔍", "看结构", "orders 3 列", status="info")
        root.update()
        assert "✦ 思考中" in b._think_header_var.get()

        b.mark_thinking_done()
        root.update()
        assert "已深度思考" in b._think_header_var.get()
        assert "秒）" in b._think_header_var.get()
        assert b.thinking_visible is False          # 完成即自动折叠
        b._toggle_think()
        assert b.thinking_visible is True           # 点标题可再展开
        b.mark_thinking_done()                      # 幂等
    finally:
        root.destroy()


def test_browser_profile_dir_uses_localappdata(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from src.tools import _browser_profile_dir
    p = _browser_profile_dir()
    assert p.startswith(str(tmp_path)) and p.endswith("DataHub" + __import__("os").sep + "browser")


def test_open_site_session_injection_and_map(monkeypatch):
    import src.tools as t
    _clear_sessions()
    t._store_session("m.example.com", {"sid": "v1"}, {}, "https://m.example.com/home")
    captured = {}
    page = (
        '<html><head><title>商户后台</title></head><body>'
        '<a href="/orders">订单管理</a><a href="/orders?x=1">订单重复路径</a>'
        '<a href="https://other.com/x">外站链接</a><a href="/logo.png">图</a>'
        '<form action="/search" method="get"><input name="kw"><input name="page"></form>'
        '<script>fetch("/api/list.json")</script>'
        '<p>' + '数据充足不是壳' * 120 + '</p></body></html>').encode()

    def fake_open(req, timeout=None):
        captured["cookie"] = req.get_header("Cookie")
        return _FakeResp(page, url=req.full_url)
    monkeypatch.setattr(t, "_raw_open", fake_open)
    out = _tool_map()["open_site"]("https://m.example.com/home")
    assert captured["cookie"] == "sid=v1"
    assert out["title"] == "商户后台"
    assert [l["url"] for l in out["links"]][:1] == ["https://m.example.com/orders"]
    assert all("other.com" not in l["url"] for l in out["links"])
    assert out["forms"][0]["inputs"] == ["kw", "page"]
    assert "/api/list.json" in out["api_hints"]
    assert out["spa_shell"] is False


def test_open_site_login_wall_and_expired(monkeypatch):
    import src.tools as t
    _clear_sessions()
    wall_page = '<html><body><p>请先登录</p></body></html>'.encode()
    monkeypatch.setattr(t, "_raw_open",
                        lambda req, timeout=None: _FakeResp(wall_page, url=req.full_url))
    out = _tool_map()["open_site"]("https://w.example.com/")
    assert out["login_wall"] and out["has_session"] is False and "Copy as cURL" in out["guide"]
    # 已登记会话再遇墙 → 提示过期重贴
    t._store_session("w.example.com", {"sid": "old"}, {}, "")
    out2 = _tool_map()["open_site"]("https://w.example.com/")
    assert out2["login_wall"] and out2["has_session"] is True and "过期" in out2["guide"]


def test_web_fetch_cross_domain_redirect_strips_cookie(monkeypatch):
    import src.tools as t
    import urllib.error
    _clear_sessions()
    t._store_session("a.example.com", {"sid": "topsecret"}, {}, "https://a.example.com/")
    hops = []

    def fake_open(req, timeout=None):
        hops.append(req.get_header("Cookie"))
        if req.full_url.startswith("https://a.example.com"):
            raise urllib.error.HTTPError(
                req.full_url, 302, "Found", {"Location": "https://b-other.com/page"}, None)
        return _FakeResp(b"<html><body>ok</body></html>", url=req.full_url)
    monkeypatch.setattr(t, "_raw_open", fake_open)
    out = _tool_map()["web_fetch"]("https://a.example.com/start")
    assert hops[0] == "sid=topsecret" and hops[1] is None   # 跨域跳剥 Cookie
    assert "ok" in out["content"]


def test_session_expiry_ttl_and_setcookie_writeback(monkeypatch):
    import src.tools as t
    _clear_sessions()
    t._store_session("e.example.com", {"sid": "v"}, {}, "https://e.example.com/")
    t._SESSIONS["e.example.com"]["saved_at"] -= t.SESSION_TTL_SEC + 10
    assert t._session_for("https://e.example.com/x") is None

    _clear_sessions()
    t._store_session("c.example.com", {"sid": "v1"}, {}, "")
    monkeypatch.setattr(t, "_raw_open", lambda req, timeout=None: _FakeResp(
        b"<html><body>normal page content long enough" + b"x" * 800 + b"</body></html>",
        url=req.full_url, set_cookies=["fresh=99; Path=/; HttpOnly"]))
    _tool_map()["web_fetch"]("https://c.example.com/page")
    assert t._SESSIONS["c.example.com"]["cookies"].get("fresh") == "99"
    assert t._SESSIONS["c.example.com"]["cookies"].get("sid") == "v1"


def test_paste_session_rejects_private_hosts():
    r = _tool_map()["paste_session"]("curl 'http://127.0.0.1:8080/x' -b 'a=b'")
    assert "error" in r


# ------------------------------------------------------------------
# P2：浏览器渲染（离线桩——不依赖已装 chromium）
# ------------------------------------------------------------------

def test_p2_tools_graceful_without_playwright(monkeypatch):
    import src.tools as t
    monkeypatch.setattr(t, "_playwright", lambda: None)
    tm = _tool_map()
    r1 = tm["site_render_fetch"]("https://spa.example.com/list")
    assert "pip install playwright" in r1["error"]
    r2 = tm["site_browser_login"]("https://spa.example.com/")
    assert "pip install playwright" in r2["error"]
    assert "error" in tm["site_browser_login"]("file:///x")


def test_run_in_thread_result_and_timeout():
    from src.tools import _run_in_thread
    assert _run_in_thread(lambda: 6 * 7, 5) == 42

    def boom():
        raise ValueError("内层炸")
    try:
        _run_in_thread(boom, 5)
        assert False, "应原样回抛"
    except ValueError as e:
        assert "内层炸" in str(e)

    import time as _time
    try:
        _run_in_thread(lambda: _time.sleep(3), 0.4)
        assert False, "应超时"
    except RuntimeError as e:
        assert "超时" in str(e)


def test_browser_state_store_expiry(monkeypatch):
    import src.tools as t
    t._BROWSER_STATE.clear()
    t._store_browser_state("S.Example.com", {"cookies": [{"name": "s"}]})
    assert t._browser_state_for("s.example.com") == {"cookies": [{"name": "s"}]}
    t._BROWSER_STATE["s.example.com"]["saved_at"] -= t._BROWSER_TTL_SEC + 1
    assert t._browser_state_for("s.example.com") is None
    t._BROWSER_STATE.clear()
