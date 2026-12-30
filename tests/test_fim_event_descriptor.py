"""Tests that FIM scans bytes from the original fanotify event descriptor."""

import hashlib
import os
import sqlite3

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "test_signing_secret_key_2026")

from security.fim_daemon import FIMDaemon, FAN_CLOSE_WRITE


class FakeYaraScanner:
    def __init__(self):
        self.scanned = []

    def match(self, *, data):
        self.scanned.append(data)
        return []


def _init_fim_db(path):
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE fim_events (
                timestamp TEXT, event_type TEXT, pid INTEGER, comm TEXT,
                path TEXT, yara_matches TEXT, sha256 TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def test_fim_scans_and_hashes_original_event_fd_not_replacement_path(tmp_path, monkeypatch):
    original = tmp_path / "original.sh"
    replacement = tmp_path / "replacement.sh"
    original_bytes = b"#!/bin/sh\necho original-inode\n"
    replacement.write_bytes(b"#!/bin/sh\necho replacement-path\n")
    original.write_bytes(original_bytes)

    scanner = FakeYaraScanner()
    fim = FIMDaemon(yara_scanner=scanner)
    fim.db_path = str(tmp_path / "fim.db")
    fim.exclude_prefixes = []  # tmp_path is intentionally outside the exclusion policy for this unit test
    _init_fim_db(fim.db_path)
    monkeypatch.setattr("security.fim_daemon.log_security_event", lambda **kwargs: None)

    event_fd = os.open(original, os.O_RDONLY)
    try:
        # A different current pathname models rename/path replacement after
        # notification; scan content must still come from the event descriptor.
        fim._handle_event(str(replacement), 12345, FAN_CLOSE_WRITE, event_fd)
    finally:
        os.close(event_fd)

    assert scanner.scanned == [original_bytes]
    conn = sqlite3.connect(fim.db_path)
    try:
        event_type, logged_path, sha = conn.execute(
            "SELECT event_type, path, sha256 FROM fim_events"
        ).fetchone()
    finally:
        conn.close()
    assert event_type == "close_write"
    assert logged_path == str(replacement)
    assert sha == hashlib.sha256(original_bytes).hexdigest()
    assert sha != hashlib.sha256(replacement.read_bytes()).hexdigest()


def test_fim_bounds_memory_for_large_file_and_records_scan_skip(tmp_path, monkeypatch):
    target = tmp_path / "large.bin"
    target.write_bytes(b"X" * 8192)
    scanner = FakeYaraScanner()
    fim = FIMDaemon(yara_scanner=scanner)
    fim.db_path = str(tmp_path / "fim.db")
    fim.exclude_prefixes = []  # tmp_path is intentionally outside the exclusion policy for this unit test
    _init_fim_db(fim.db_path)
    monkeypatch.setattr("security.fim_daemon.MAX_FIM_SCAN_BYTES", 1024)
    events = []
    monkeypatch.setattr("security.fim_daemon.log_security_event", lambda **kwargs: events.append(kwargs))

    fd = os.open(target, os.O_RDONLY)
    try:
        fim._handle_event(str(target), 4321, FAN_CLOSE_WRITE, fd)
    finally:
        os.close(fd)

    assert scanner.scanned == []
    assert events and events[0]["event_type"] == "fim_scan_skipped"
    conn = sqlite3.connect(fim.db_path)
    try:
        event_type, sha = conn.execute("SELECT event_type, sha256 FROM fim_events").fetchone()
    finally:
        conn.close()
    assert event_type == "scan_skipped_size_limit_exceeded"
    assert sha == ""


def test_fim_does_not_audit_its_own_sqlite_writes(tmp_path, monkeypatch):
    fim = FIMDaemon()
    fim.db_path = str(tmp_path / "fim.db")
    _init_fim_db(fim.db_path)
    fim.exclude_prefixes = []
    fd = os.open(fim.db_path, os.O_RDONLY)
    try:
        for suffix in ("", "-journal (deleted)", "-wal", "-shm"):
            fim._handle_event(fim.db_path + suffix, os.getpid(), FAN_CLOSE_WRITE, fd)
        assert fim.get_recent_alerts() == []
        fim._handle_event(fim.db_path, os.getpid() + 1, FAN_CLOSE_WRITE, fd)
        assert len(fim.get_recent_alerts()) == 1
    finally:
        os.close(fd)


def test_scan_error_and_rule_named_scan_error_are_distinct(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from security import fim_daemon
    scanner = Mock()
    scanner.match.side_effect = [RuntimeError("failed"), [SimpleNamespace(rule="SCAN_ERROR")]]
    fim = FIMDaemon(yara_scanner=scanner)
    fim.exclude_prefixes = []
    fim.db_path = str(tmp_path / "fim.db")
    _init_fim_db(fim.db_path)
    events = []
    monkeypatch.setattr(fim_daemon, "log_security_event", lambda **kw: events.append(kw["event_type"]))
    path = tmp_path / "script"
    path.write_bytes(b"#!/bin/sh\n")
    with path.open("rb") as stream:
        for _ in range(2):
            fim._handle_event(str(path), 1234, FAN_CLOSE_WRITE, stream.fileno())
    assert events == ["fim_yara_scan_error", "fim_yara_match"]


def test_fanotify_reports_lost_events_and_terminal_read_failure(monkeypatch):
    from security import fim_daemon as mod
    fim = FIMDaemon()
    overflow = mod.FanotifyEventMetadata(mask=0x4000, fd=-1, vers=3)
    overflow.event_len = overflow.metadata_len = len(bytes(overflow))
    health, events = [], []
    monkeypatch.setattr(mod.control_health, "report", lambda name, state, *a, **k: health.append(state))
    monkeypatch.setattr(mod.control_health, "heartbeat", lambda name: None)
    monkeypatch.setattr(mod, "log_security_event", lambda **kw: events.append(kw["event_type"]))
    fim.fan_fd, writer = os.pipe()
    try:
        os.write(writer, bytes(overflow))
        reads = 0

        def read(fd, n):
            nonlocal reads
            reads += 1
            if reads == 1:
                return bytes(overflow)
            raise OSError("device failure")

        monkeypatch.setattr(mod.os, "read", read)
        fim._run()
    finally:
        os.close(writer)
        fim.stop()
    assert health == ["degraded", "failed"]
    assert events == ["fim_queue_overflow", "fim_daemon_crash"]


def test_rule_reload_updates_health_and_rolls_back_failed_activation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from security import control_health, rule_engine
    from unittest.mock import Mock
    import config

    monkeypatch.setattr(config, "YARA_RULES_DIR", str(tmp_path))
    health = control_health.ControlHealth()
    monkeypatch.setattr(control_health, "_registry", health)
    monkeypatch.setattr(rule_engine, "HAS_YARA", True)
    compile_rules = Mock(side_effect=lambda filepaths: tuple(sorted(filepaths)))
    monkeypatch.setattr(rule_engine, "yara", SimpleNamespace(compile=compile_rules), raising=False)
    engine = rule_engine.RuleEngine()
    monkeypatch.setattr(engine, "validate_rule", lambda text: (True, ""))
    fim = FIMDaemon()
    engine.register_reload_callback(fim.reload_rules)
    assert health.snapshot()["controls"]["yara"]["state"] == "off"
    assert engine.add_rule("one", "test", "example rule", "example")[0]
    assert fim.yara_scanner == ("one",)
    assert health.snapshot()["controls"]["yara"]["state"] == "active"

    def reject_new_scanner(scanner):
        if scanner and "two" in scanner:
            raise RuntimeError("consumer unavailable")

    engine.register_reload_callback(reject_new_scanner)
    assert not engine.add_rule("two", "test", "example rule", "example")[0]
    assert not (tmp_path / "two.yar").exists()
    assert engine.scanner == fim.yara_scanner == ("one",)
    assert health.snapshot()["controls"]["yara"]["state"] == "active"
    (tmp_path / "one.yar").unlink()
    engine.reload_rules()
    assert engine.scanner is None and fim.yara_scanner is None
    assert health.snapshot()["controls"]["yara"]["state"] == "off"


def test_rule_storage_error_does_not_remove_another_writers_file(tmp_path, monkeypatch):
    from security import rule_engine
    import config
    monkeypatch.setattr(config, "YARA_RULES_DIR", str(tmp_path))
    engine = rule_engine.RuleEngine()
    monkeypatch.setattr(rule_engine, "HAS_YARA", True)
    monkeypatch.setattr(engine, "validate_rule", lambda text: (True, ""))
    sibling = tmp_path / "example.yar"

    def fail(*args, **kwargs):
        sibling.write_text("existing")
        raise OSError("no space")

    monkeypatch.setattr(rule_engine.tempfile, "mkstemp", fail)
    assert not engine.add_rule("example", "test", "example rule", "example")[0]
    assert sibling.read_text() == "existing"
