"""HUD start: history is shown, not counted as live activity; the ledger is followed, not re-read.

Every HUD start replayed the event database from row 0 and the whole ledger
(18 MB on the host), 50 rows per 250 ms, all counted as live log rate: the HUD
showed AuditSurge / ELEVATED for minutes (seen in a headless screenshot,
2026-11-09). The ledger was also re-read in full on every change.
"""

import json
import os
import sqlite3

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import threading

from kaia_dashboard import AuditLogCollector


def _row(i, action="diagnostics"):
    return json.dumps({"timestamp": f"2026-11-09T10:00:{i % 60:02d}Z", "result": "approved",
                       "request": {"action": action}, "reason": f"r{i}"}) + "\n"


def _collector(tmp_path, ledger_lines=0, db_rows=0):
    ledger = tmp_path / "audit.json"
    ledger.write_text("".join(_row(i) for i in range(ledger_lines)))
    db = tmp_path / "events.db"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE security_events (event_id TEXT PRIMARY KEY, timestamp TEXT, type TEXT,
            source TEXT, actor TEXT, payload_hash TEXT, disposition TEXT, session_id TEXT)""")
        for i in range(db_rows):
            conn.execute("INSERT INTO security_events VALUES (?,?,?,?,?,?,?,?)",
                         (f"e{i}", "2026-11-09T10:00:00Z", "block_ip", "g", "a", "", "approved", "s"))
    c = AuditLogCollector(threading.Event())
    c._audit_ledger_path, c._security_db_path = str(ledger), str(db)
    return c, ledger


def test_first_poll_shows_a_bounded_tail_then_only_new_lines(tmp_path):
    c, ledger = _collector(tmp_path, ledger_lines=5000)
    first = c._poll_audit_ledger()
    assert len(first) == 50 and c._backlog and c._ledger_offset == ledger.stat().st_size
    assert c._poll_audit_ledger() == []
    with open(ledger, "a") as f:
        f.write(_row(1, "block_ip") + _row(2, "unblock_ip")[:20])      # one full line, one partial
    (entry,) = c._poll_audit_ledger()
    assert "BLOCK_IP" in entry.message
    with open(ledger, "a") as f:
        f.write(_row(2, "unblock_ip")[20:])
    (entry,) = c._poll_audit_ledger()
    assert "UNBLOCK_IP" in entry.message


def test_rotation_is_followed_from_the_new_file_start(tmp_path):
    c, ledger = _collector(tmp_path, ledger_lines=10)
    c._poll_audit_ledger()
    rotated = tmp_path / "new.json"
    rotated.write_text(_row(1, "restart_service"))
    os.replace(rotated, ledger)
    (entry,) = c._poll_audit_ledger()
    assert "RESTART_SERVICE" in entry.message


def test_event_db_starts_near_the_end(tmp_path):
    c, _ = _collector(tmp_path, db_rows=400)
    assert len(c._poll_security_db()) == 50 and c._backlog
    assert c._poll_security_db() == []


def test_backlog_is_not_counted_as_live_log_rate(tmp_path):
    c, ledger = _collector(tmp_path, ledger_lines=3000, db_rows=400)
    polls = iter(range(3))

    class Stop:
        def is_set(self):
            return False

        def wait(self, _):
            if next(polls, None) is None:
                Stop.is_set = lambda self: True

    c._stop = Stop()
    c._run()
    assert len(c._logs) == 100                      # 50 rows + 50 ledger lines displayed
    assert c._calculate_logs_per_second() == 0      # none counted as activity


def test_feed_shows_local_time_and_orders_startup_history(tmp_path, monkeypatch):
    import time as _time
    from kaia_dashboard import local_clock
    monkeypatch.setenv("TZ", "America/Chicago")
    _time.tzset()
    try:
        assert local_clock("2026-11-10T01:38:32.1Z") == "19:38:32"
        c, ledger = _collector(tmp_path, ledger_lines=0, db_rows=0)
        ledger.write_text(json.dumps({"timestamp": "2026-11-09T10:00:05Z", "result": "approved",
                                      "request": {"action": "block_ip"}}) + "\n")
        with sqlite3.connect(c._security_db_path) as conn:
            for i, ts in enumerate(("2026-11-09T10:00:01Z", "2026-11-09T10:00:09Z")):
                conn.execute("INSERT INTO security_events VALUES (?,?,?,?,?,?,?,?)",
                             (f"x{i}", ts, "tamper_detected", "t", "a", "", "blocked", "s"))
        polls = iter(range(1))

        class Stop:
            def is_set(self):
                return False

            def wait(self, _):
                if next(polls, None) is None:
                    Stop.is_set = lambda self: True

        c._stop = Stop()
        c._run()
        assert [e.iso for e in c._logs] == ["2026-11-09T10:00:01Z", "2026-11-09T10:00:05Z", "2026-11-09T10:00:09Z"]
        assert c._logs[0].timestamp == "04:00:01"
    finally:
        monkeypatch.delenv("TZ")
        _time.tzset()


def test_first_poll_keeps_a_partially_written_ledger_record(tmp_path):
    c, ledger = _collector(tmp_path)
    row = _row(1, "restart_service")
    ledger.write_text(_row(0) + row[:35])
    assert len(c._poll_audit_ledger()) == 1
    with ledger.open("a") as stream:
        stream.write(row[35:])
    (entry,) = c._poll_audit_ledger()
    assert "RESTART_SERVICE" in entry.message
    assert c._poll_audit_ledger() == []


def test_first_poll_does_not_reopen_a_rotating_ledger(tmp_path, monkeypatch):
    import kaia_dashboard
    c, ledger = _collector(tmp_path, ledger_lines=1)
    original = kaia_dashboard._open_ledger
    replacement = tmp_path / "replacement"
    replacement.write_text(_row(2, "restart_service"))

    def rotate_after_open(path):
        fd = original(path)
        if replacement.exists():
            os.replace(replacement, ledger)
        return fd

    monkeypatch.setattr(kaia_dashboard, "_open_ledger", rotate_after_open)
    entries = c._poll_audit_ledger() + c._poll_audit_ledger()
    assert len(entries) == 2
    assert "DIAGNOSTICS" in entries[0].message and "RESTART_SERVICE" in entries[1].message


def test_sparse_history_and_replaced_database_are_followed(tmp_path):
    c, _ = _collector(tmp_path, db_rows=140)
    with sqlite3.connect(c._security_db_path) as conn:
        conn.execute("DELETE FROM security_events WHERE rowid % 2 = 0")
    assert len(c._poll_security_db()) == 50
    other = tmp_path / "new"
    other.mkdir()
    replacement, _ = _collector(other, db_rows=200)
    os.replace(replacement._security_db_path, c._security_db_path)
    assert len(c._poll_security_db()) == 50
    assert c._last_seen_rowid == 200
    assert c._poll_security_db() == []


def test_pause_freezes_display_without_losing_new_events(tmp_path):
    c, ledger = _collector(tmp_path, db_rows=1)
    c._logs.extend(c._poll_security_db())
    c.paused = True
    ledger.write_text(_row(2, "block_ip"))
    stop = threading.Event()
    stop.wait = lambda _: stop.set()
    c._stop = stop
    c._run()
    assert len(c.get_data()[0]) == 1
    c.paused = False
    assert len(c.get_data()[0]) == 2


def test_late_ledger_history_does_not_hide_live_db_activity(tmp_path):
    c, _ = _collector(tmp_path, ledger_lines=50)
    c._poll_security_db()
    c._backlog = False
    with sqlite3.connect(c._security_db_path) as conn:
        conn.execute("INSERT INTO security_events VALUES ('e','2026-11-09T10:01:00Z','block_ip','g','a','','approved','s')")
    stop = threading.Event()
    stop.wait = lambda _: stop.set()
    c._stop = stop
    c._run()
    assert len(c._logs) == 51
    assert len(c._lps_timestamps) == 1
