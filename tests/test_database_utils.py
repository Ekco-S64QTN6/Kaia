import unittest
import sys
import os
os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "test_signing_secret_key_2026")

# Add parent and core directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, "core"))

import database_utils

class TestDatabaseUtils(unittest.TestCase):
    def test_normalize_query(self):
        self.assertEqual(database_utils.normalize_query("Hello World!"), "hello world")
        self.assertEqual(database_utils.normalize_query("  TESTing...  "), "testing")

    def test_match_query_category(self):
        self.assertEqual(database_utils.match_query_category("tell me about myself"), "about_me")
        self.assertEqual(database_utils.match_query_category("what are my preferences"), "preferences")
        self.assertEqual(database_utils.match_query_category("facts you remember"), "facts")
        self.assertEqual(database_utils.match_query_category("show our history"), "history")
        self.assertEqual(database_utils.match_query_category("random query"), "unknown")


def test_postgres_connection_uses_url_object_and_logs_no_password(monkeypatch, caplog):
    import logging
    from unittest.mock import Mock
    db = database_utils
    url = db.URL.create("postgresql", username="test", password="test:/@ private", database="db")
    monkeypatch.setattr(db, "DB_URL_OBJECT", url)
    monkeypatch.setattr(db, "engine", None)
    monkeypatch.setattr(db, "Session", None)
    factory = Mock()
    monkeypatch.setattr(db, "create_engine", factory)
    monkeypatch.setattr(db.metadata, "create_all", lambda engine: None)
    with caplog.at_level(logging.INFO):
        assert db.initialize_db()
    assert factory.call_args.args[0] is url
    assert "private" not in caplog.text


def test_unavailable_postgres_does_not_publish_a_broken_session(monkeypatch):
    from unittest.mock import Mock
    db = database_utils
    monkeypatch.setattr(db, "engine", None)
    monkeypatch.setattr(db, "Session", None)
    factory = Mock()
    monkeypatch.setattr(db, "create_engine", factory)
    monkeypatch.setattr(db.time, "sleep", lambda t: None)
    monkeypatch.setattr(db.metadata, "create_all", Mock(side_effect=db.OperationalError("", {}, Exception())))
    assert not db.initialize_db()
    assert db.engine is None and db.Session is None
    assert factory.return_value.dispose.call_count == 3


def test_memory_queries_are_bounded_literal_and_scoped_to_the_current_user(monkeypatch):
    import pytest
    db = database_utils
    engine = db.create_engine("sqlite://")
    db.metadata.create_all(engine)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "Session", db.sessionmaker(bind=engine))
    with engine.begin() as conn:
        conn.execute(db.facts_table.insert(), [
            {"user_id": "me", "fact_text": "one"}, {"user_id": "me", "fact_text": "100% local"},
            {"user_id": "other", "fact_text": "100% private"},
        ])
    try:
        for proposal in ({"source": "users"}, {"source": "facts", "user_id": "other"},
                         {"source": "facts", "limit": 1000}, {"source": "facts", "limit": True},
                         {"source": "facts", "sql": "unused"}, {"source": "facts", "operation": "edit"}):
            with pytest.raises(ValueError):
                db.query_memory("me", proposal)
        assert db.query_memory("me", {"source": "facts", "operation": "count"}) == "Facts: 2"
        result = db.query_memory("me", {"source": "facts", "contains": "%"})
        assert "100% local" in result and "100% private" not in result and "one" not in result
        assert "one" not in db.query_memory("me", {"source": "facts", "limit": 1})
    finally:
        engine.dispose()


def test_memory_identity_does_not_depend_on_terminal_or_environment(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("USER", "someone-else")
    monkeypatch.setattr(database_utils.pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name="local"))
    assert database_utils.get_current_user() == "local"

    def unknown(uid):
        raise KeyError(uid)

    monkeypatch.setattr(database_utils.pwd, "getpwuid", unknown)
    assert database_utils.get_current_user() == f"uid:{os.getuid()}"


if __name__ == '__main__':
    unittest.main()
