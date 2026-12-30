"""First-seen outbound (process, port) pairs; shells and interpreters are high."""

import os

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import behaviour_baseline as bb
from security.alert_levels import level_of


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _b(tmp_path, events, clock):
    return bb.ConnBaseline(str(tmp_path / bb.CONN_FILE_NAME), log_event=lambda **kw: events.append(kw),
                           clock=clock, learning_seconds=10)


def test_pairs_are_learned_then_new_ones_reported_and_addresses_not_learned(tmp_path):
    events, clock = [], Clock()
    b = _b(tmp_path, events, clock)
    b.observe(bb.ConnBaseline.describe("firefox", "198.51.100.1", 443))
    clock.t += 11
    assert b.observe(bb.ConnBaseline.describe("firefox", "203.0.113.50", 443)) is None   # new IP, known pair
    assert b.observe(bb.ConnBaseline.describe("firefox", "203.0.113.50", 8443)) == bb.EVENT_NET_FIRST_SEEN
    assert events[0]["payload_hash"] == "firefox|8443|203.0.113.50"


@pytest.mark.parametrize("comm", ["bash", "sh", "zsh", "nc", "ncat", "socat", "python3", "python3.14", "perl", "php8", "node"])
def test_shells_and_interpreters_on_a_new_port_are_high(tmp_path, comm):
    events, clock = [], Clock()
    b = _b(tmp_path, events, clock)
    clock.t += 11
    assert b.observe(bb.ConnBaseline.describe(comm, "203.0.113.9", 4444)) == bb.EVENT_NET_SHELL
    assert level_of(bb.EVENT_NET_SHELL)[0] == "high" and level_of(bb.EVENT_NET_FIRST_SEEN)[0] == "low"


def test_ordinary_programs_are_low(tmp_path):
    for comm in ("firefox", "pacman", "ollama", "sshd", "bashful"):
        assert bb.ConnBaseline(None).judge(bb.ConnBaseline.describe(comm, "203.0.113.9", 1)) == bb.EVENT_NET_FIRST_SEEN


def test_an_upgraded_program_is_not_new_on_every_port(tmp_path):
    events, clock = [], Clock()
    b = _b(tmp_path, events, clock)
    b.observe(bb.ConnBaseline.describe("python3.13", "198.51.100.1", 443))
    clock.t += 11
    assert b.observe(bb.ConnBaseline.describe("python3.14", "198.51.100.1", 443)) is None
    assert b.observe(bb.ConnBaseline.describe("python3.14", "198.51.100.1", 4444)) == bb.EVENT_NET_SHELL
    assert events[0]["payload_hash"].startswith("python3.14|4444|")     # reported by its real name


def test_a_baseline_learned_by_the_old_probe_is_not_trusted(tmp_path):
    """Version 1 only ever learned "<thread name>:0", and then was done learning."""
    import json
    clock = Clock()
    (tmp_path / bb.CONN_FILE_NAME).write_text(json.dumps({"started_at": 1.0, "known": ["bash:0", "MainThread:0"]}))
    b = _b(tmp_path, [], clock)
    assert b.known == set() and b.started_at == clock.t and b.learning
    b.observe(bb.ConnBaseline.describe("curl", "198.51.100.1", 443))
    b.persist(force=True)
    clock.t += 11
    assert not _b(tmp_path, [], clock).learning       # its own file is read back


def test_gate_wires_the_baseline():
    from pathlib import Path
    gate = Path("security/policy_gate.py").read_text()
    assert "ebpf.conn_baseline = ConnBaseline(" in gate


def test_connect_attempts_and_execs_keep_utc_time_in_other_timezones(monkeypatch):
    import time
    from types import SimpleNamespace
    from security import ebpf_telemetry, telemetry_daemon

    engine = SimpleNamespace(
        get_recent_connections=lambda: [dict(pid=3, comm="test", daddr="192.0.2.1", dport=80, timestamp=0)],
        get_recent_execs=lambda: [dict(pid=3, comm="test", filename="foo", timestamp=0)],
    )
    monkeypatch.setattr(ebpf_telemetry, "HAS_BCC", True)
    monkeypatch.setattr(ebpf_telemetry.EBPFTelemetryEngine, "get_instance", lambda: engine)
    try:
        with monkeypatch.context() as m:
            m.setenv("TZ", "UTC+6")
            time.tzset()
            conn = telemetry_daemon.get_network_connections()[0]
            assert conn["state"] == "CONNECT_ATTEMPT"
            assert conn["timestamp"] == "1970-01-01T00:00:00Z"
            assert telemetry_daemon.get_process_lifecycle_events()[0]["timestamp"] == conn["timestamp"]
    finally:
        time.tzset()
