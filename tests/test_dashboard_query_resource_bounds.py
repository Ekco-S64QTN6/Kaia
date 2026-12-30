"""Tests for bounded dashboard queries over append-only security history."""

import os
import sqlite3

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "test-dashboard-query-secret")

from kaia_dashboard import _get_honeypot_trigger_summary


def test_honeypot_summary_aggregates_count_and_fetches_only_latest_match(tmp_path):
    db_path = tmp_path / "events.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE security_events (
                timestamp TEXT NOT NULL,
                type TEXT NOT NULL,
                actor TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO security_events(timestamp, type, actor) VALUES (?, ?, ?)",
            [
                (f"2026-10-22T00:00:{i % 60:02d}Z", "honeypot_port_trigger", f"Port {i}")
                for i in range(5000)
            ]
            + [
                ("2026-10-22T23:59:59Z", "unrelated_event", "ignore me"),
                ("2026-10-22T23:59:58Z", "honeypot_file_access", "attacker (PID 1234)"),
            ],
        )
        conn.commit()

        total, actor, timestamp = _get_honeypot_trigger_summary(conn)

        assert total == 5001
        assert actor == "attacker (PID 1234)"
        assert timestamp == "2026-10-22T23:59:58Z"
    finally:
        conn.close()


def test_honeypot_summary_handles_empty_history(tmp_path):
    conn = sqlite3.connect(tmp_path / "empty.db")
    try:
        conn.execute(
            "CREATE TABLE security_events(timestamp TEXT, type TEXT, actor TEXT)"
        )
        total, actor, timestamp = _get_honeypot_trigger_summary(conn)
        assert (total, actor, timestamp) == (0, "None", "None")
    finally:
        conn.close()


def test_recent_blocks_are_limited_to_five_distinct_approved_targets(tmp_path):
    from contextlib import closing
    from kaia_dashboard import _recent_block_ips

    with closing(sqlite3.connect(tmp_path / "db")) as conn:
        conn.execute("CREATE TABLE security_events (actor, timestamp, type, disposition)")
        conn.executemany("INSERT INTO security_events VALUES (?,?,?,?)", [
            (str(i), f"10:{i:02}", "block_ip", "approved") for i in range(10)
        ] + [("first", "12:31", "block_ip", "approved")] * 1000 + [
            ("x", "12:34", "unblock_ip", "approved"), ("y", "12:35", "block_ip", "denied")
        ])
        assert _recent_block_ips(conn, "10:00") == [
            ("first", "12:31"), ("9", "10:09"), ("8", "10:08"), ("7", "10:07"), ("6", "10:06")]
        assert _recent_block_ips(conn, "12:00") == [("first", "12:31")]


def test_an_address_that_was_released_again_is_not_shown_as_blocked(tmp_path):
    """The self-test blocks 192.0.2.1 and frees it; the radar kept it as BLOCKED for a day."""
    from contextlib import closing
    from kaia_dashboard import _recent_block_ips

    with closing(sqlite3.connect(tmp_path / "db")) as conn:
        conn.execute("CREATE TABLE security_events (actor, timestamp, type, disposition)")
        conn.executemany("INSERT INTO security_events VALUES (?,?,?,?)", [
            ("2001:DB8:0::7", "10:01", "block_ip", "approved"), ("203.0.113.9", "10:02", "block_ip", "approved"),
        ] + [(f"192.0.2.{i}", "10:03", "block_ip", "approved") for i in range(9)])
        in_force = {"203.0.113.9", "2001:db8::7"}
        assert _recent_block_ips(conn, "10:00", in_force) == [("203.0.113.9", "10:02"), ("2001:DB8:0::7", "10:01")]
        assert _recent_block_ips(conn, "10:00", set()) == []
        # Firewall unreadable: what was asked for is shown, never "nothing is blocked".
        assert len(_recent_block_ips(conn, "10:00", None)) == 5


def test_dashboard_db_reader_never_creates_or_writes_history(tmp_path):
    import pytest
    from core.utils import read_only_db

    path = tmp_path / "a?b.db"
    with pytest.raises(sqlite3.OperationalError), read_only_db(path):
        pass
    assert not path.exists()
    path.touch()
    with read_only_db(path) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("CREATE TABLE writes (name TEXT)")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
