# -*- coding: utf-8 -*-
"""SQLite 数据源支持测试：连接/反射/schema/守卫/前缀还原/多库路由/配置解析。"""
import sqlite3

import pytest

from src.database import Database, MultiDatabase


def _make_sqlite(path, with_rows=True):
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE student (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER,
            class TEXT
        );
        CREATE TABLE score (
            student_id INTEGER REFERENCES student(id),
            course TEXT,
            score REAL
        );
        """
    )
    if with_rows:
        con.executemany(
            "INSERT INTO student VALUES (?,?,?,?)",
            [(1, "张三", 18, "高三1班"), (2, "李四", 19, "高三2班"), (3, "王五", 20, "高三1班")],
        )
        con.executemany(
            "INSERT INTO score VALUES (?,?,?)",
            [(1, "数学", 120.5), (2, "数学", 98.0), (3, "语文", 110.0)],
        )
    con.commit()
    con.close()


@pytest.fixture()
def sqlite_db(tmp_path):
    p = tmp_path / "student_course_db.sqlite"
    _make_sqlite(p)
    db = Database(engine="sqlite", path=str(p))
    assert db.connected, db.connect_error
    yield db
    db.close()


def test_connect_and_reflect(sqlite_db):
    assert sqlite_db.dialect == "sqlite"
    assert sqlite_db.engine_name == "sqlite"
    assert set(sqlite_db.get_table_names()) == {"student", "score"}
    cols = {c["name"] for c in sqlite_db.get_columns("student")}
    assert {"id", "name", "age", "class"} <= cols


def test_schema_with_values(sqlite_db):
    schema = sqlite_db.get_schema_with_values()
    assert "Table student" in schema
    assert "张三" in schema                 # TEXT 列采样
    assert "score range" in schema          # REAL 列被识别为数值并给出范围
    assert "FOREIGN KEYS" in schema         # 外键反射


def test_search_values(sqlite_db):
    hits = sqlite_db.search_values("张三")
    assert hits and hits[0]["table"] == "student"


def test_execute_select_with_auto_limit(sqlite_db):
    res = sqlite_db.execute_sql("SELECT name FROM student")
    assert res["success"], res.get("error")
    assert len(res["rows"]) == 3
    assert res.get("auto_limit_applied")    # 无 LIMIT 时守卫自动补了
    assert "LIMIT" in res["applied_sql"].upper()


def test_guard_blocks_ddl_and_dml(sqlite_db):
    for bad in ("DROP TABLE student", "DELETE FROM student WHERE id=1"):
        r = sqlite_db.execute_sql(bad)
        assert not r["success"] and r.get("blocked"), bad
    assert "student" in sqlite_db.get_table_names()   # 表还在


def test_alias_prefix_stripped(sqlite_db):
    res = sqlite_db.execute_sql(
        "SELECT `student_course_db`.`name` FROM `student_course_db`.`student`"
    )
    assert res["success"], res.get("error")
    assert len(res["rows"]) == 3


def test_validate_and_test_sql(sqlite_db):
    ok, err = sqlite_db.validate_sql_syntax("SELECT name FROM student")
    assert ok, err
    ok, err = sqlite_db.test_sql("SELECT score FROM score")
    assert ok, err


def test_missing_file_reports_error(tmp_path):
    db = Database(engine="sqlite", path=str(tmp_path / "nope.sqlite"))
    assert not db.connected
    assert "不存在" in (db.connect_error or "")
    db.close()  # engine is None，不应抛异常


def test_multidatabase_routes_sqlite(tmp_path):
    a, b = tmp_path / "alpha.sqlite", tmp_path / "beta.sqlite"
    for p, val in ((a, "AAA"), (b, "BBB")):
        con = sqlite3.connect(str(p))
        con.execute("CREATE TABLE t (c TEXT)")
        con.execute("INSERT INTO t VALUES (?)", (val,))
        con.commit()
        con.close()
    mdb = MultiDatabase([
        {"engine": "sqlite", "path": str(a)},
        {"engine": "sqlite", "path": str(b)},
    ])
    assert mdb.connected
    assert [d["name"] for d in mdb.list_databases()] == ["alpha", "beta"]
    assert mdb.list_databases()[0]["engine"] == "sqlite"

    res = mdb.execute_sql("SELECT c FROM `beta`.`t`")
    assert res["success"] and res["rows"][0][0] == "BBB"
    res = mdb.execute_sql("SELECT c FROM `alpha`.`t`")
    assert res["success"] and res["rows"][0][0] == "AAA"

    schema = mdb.get_schema_with_values()
    assert "alpha.t" in schema and "beta.t" in schema   # 表名带库别名前缀


def test_duplicate_alias_auto_suffixed(tmp_path):
    p = tmp_path / "dup.sqlite"
    _make_sqlite(p, with_rows=False)
    mdb = MultiDatabase([
        {"engine": "sqlite", "path": str(p)},
        {"engine": "sqlite", "path": str(p)},
    ])
    names = [d["name"] for d in mdb.list_databases()]
    assert names == ["dup", "dup_2"]


def test_config_sqlite_env(monkeypatch, tmp_path):
    from src import config

    p = tmp_path / "bench.sqlite"
    _make_sqlite(p, with_rows=False)
    monkeypatch.setenv("SQLITE_DATABASES", f"{p};{p}")
    monkeypatch.setenv("MYSQL_DATABASES", "")
    monkeypatch.setenv("MYSQL_DATABASE", "")
    monkeypatch.setenv("SQLITE_DATABASE", "")
    monkeypatch.delenv("DATABASES", raising=False)

    cfgs = config.get_database_configs()
    sqlite_cfgs = [c for c in cfgs if c.get("engine") == "sqlite"]
    assert len(sqlite_cfgs) == 2
    assert sqlite_cfgs[0]["name"] == "bench"
    assert sqlite_cfgs[0]["path"].endswith("bench.sqlite")


def test_config_mixed_json_env(monkeypatch, tmp_path):
    import json as _json
    from src import config

    p = tmp_path / "mix.sqlite"
    _make_sqlite(p, with_rows=False)
    monkeypatch.setenv("DATABASES", _json.dumps([
        {"name": "sales", "database": "sales_db"},
        {"engine": "sqlite", "path": str(p)},
    ]))
    cfgs = config.get_database_configs()
    assert cfgs[0]["engine"] == "mysql" and cfgs[0]["host"]
    assert cfgs[1]["engine"] == "sqlite" and cfgs[1]["name"] == "mix"


# ------------------------------------------------------------------
# 运行时按需挂载（attach_sqlite）
# ------------------------------------------------------------------

def test_attach_sqlite_runtime_and_query(tmp_path):
    p = tmp_path / "adhoc.sqlite"
    _make_sqlite(p)
    mdb = MultiDatabase([])
    assert mdb.connected is False

    out = mdb.attach_sqlite(str(p))
    assert out["success"] and set(out["tables"]) == {"student", "score"}
    assert mdb.connected is True

    # 挂载后可以直接按既有 API 查询（路由按表名）
    r = mdb.execute_sql("SELECT name FROM student WHERE class='高三1班'")
    assert r["success"] and len(r["rows"]) == 2


def test_attach_sqlite_idempotent_and_bad_path(tmp_path):
    p = tmp_path / "ad2.sqlite"
    _make_sqlite(p, with_rows=False)
    mdb = MultiDatabase([])
    first = mdb.attach_sqlite(str(p))
    again = mdb.attach_sqlite(str(p))
    assert first["success"] and again.get("already_attached") is True
    assert len(mdb.list_databases()) == 1

    bad = mdb.attach_sqlite(str(tmp_path / "ghost.sqlite"))
    assert bad["success"] is False and "不存在" in bad["error"]

    notdb = tmp_path / "plain.txt"
    notdb.write_text("hello")
    r = MultiDatabase([]).attach_sqlite(str(notdb))
    assert r["success"] is False and "error" in r