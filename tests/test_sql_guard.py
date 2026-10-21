"""SQL 守卫的行为契约测试（学 SQLsaber 的 evals 思路）。"""

from src import sql_guard


def test_select_allowed_and_auto_limit():
    result = sql_guard.check_sql("SELECT * FROM users")
    assert result.allowed
    assert result.query_type == "select"
    assert result.auto_limit_applied
    assert "LIMIT 1000" in result.sql.upper()


def test_existing_limit_is_kept():
    result = sql_guard.check_sql("SELECT * FROM users LIMIT 5")
    assert result.allowed
    assert not result.auto_limit_applied


def test_string_literal_delete_is_not_false_positive():
    """旧正则会误杀这条；AST 守卫必须放行。"""
    result = sql_guard.check_sql("SELECT * FROM notes WHERE content = 'delete'")
    assert result.allowed


def test_delete_blocked_by_default():
    result = sql_guard.check_sql("DELETE FROM users WHERE id = 1")
    assert not result.allowed
    assert result.risk_level == "blocked"


def test_insert_blocked_by_default():
    assert not sql_guard.check_sql("INSERT INTO users (name) VALUES ('a')").allowed


def test_drop_always_blocked_even_in_dangerous_mode():
    assert not sql_guard.check_sql(
        "DROP TABLE users", allow_dangerous=True
    ).allowed


def test_truncate_always_blocked():
    assert not sql_guard.check_sql(
        "TRUNCATE TABLE users", allow_dangerous=True
    ).allowed


def test_grant_always_blocked():
    assert not sql_guard.check_sql(
        "GRANT ALL ON demo.* TO 'u'@'%'"
    ).allowed


def test_update_without_where_blocked_in_dangerous_mode():
    result = sql_guard.check_sql(
        "UPDATE users SET name = 'a'", allow_dangerous=True
    )
    assert not result.allowed
    assert "WHERE" in result.reason


def test_update_with_where_allowed_in_dangerous_mode():
    result = sql_guard.check_sql(
        "UPDATE users SET name = 'a' WHERE id = 1", allow_dangerous=True
    )
    assert result.allowed
    assert result.risk_level == "write"


def test_delete_with_where_allowed_in_dangerous_mode():
    result = sql_guard.check_sql(
        "DELETE FROM users WHERE id = 1", allow_dangerous=True
    )
    assert result.allowed


def test_create_table_allowed_but_database_blocked():
    assert sql_guard.check_sql(
        "CREATE TABLE t (id INT)", allow_dangerous=True
    ).allowed
    assert not sql_guard.check_sql(
        "CREATE DATABASE demo", allow_dangerous=True
    ).allowed


def test_multi_statement_blocked():
    assert not sql_guard.check_sql("SELECT 1; DROP TABLE users").allowed


def test_invalid_sql_blocked():
    assert not sql_guard.check_sql("SELEC * FROM users").allowed


def test_union_is_read_only():
    result = sql_guard.check_sql("SELECT id FROM a UNION SELECT id FROM b")
    assert result.allowed
    assert result.query_type == "union"
