"""An event says what happened, not what one would wish had happened.

Decoy reads were recorded as "blocked". Nothing had been: the read had already
succeeded, and on the installed unit no reader can be tied to an address, so no
block followed either.
"""

import os
import threading

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import honeypot
from security.honeypot import HoneypotCoordinator, can_see_peers, describe_hit


@pytest.fixture
def events(monkeypatch):
    seen = []
    monkeypatch.setattr(honeypot, "log_security_event", lambda **kw: seen.append(kw))
    return seen


def _run_once(coordinator, hits):
    class Engine:
        def get_honeypot_hits(self):
            coordinator.stop_event.set()
            return hits
    coordinator.stop_event.clear()
    coordinator._check_ebpf_honeypots(Engine())


def test_a_canary_read_is_observed_and_names_file_user_and_ancestors(events, monkeypatch):
    monkeypatch.setattr(honeypot, "get_remote_ip_for_pid", lambda pid: "127.0.0.1")
    monkeypatch.setattr(honeypot.time, "sleep", lambda s: None)
    coordinator = HoneypotCoordinator()
    coordinator.active_canary_paths = ["/home/u/flag.txt"]
    _run_once(coordinator, [{"pid": 41, "comm": "cat", "filename": "/home/u/flag.txt", "uid": 0,
                             "parents": ["bash", "agent"], "peer": "203.0.113.9 port 443"}])
    (event,) = events
    assert event["event_type"] == "honeypot_canary_read" and event["disposition"] == "observed"
    assert event["actor"] == "cat (PID 41, user root)"
    assert event["payload_hash"] == ("/home/u/flag.txt; started by bash < agent; "
                                     "last connected to 203.0.113.9 port 443")


def test_a_block_is_its_own_event(events, monkeypatch):
    monkeypatch.setattr(honeypot, "get_remote_ip_for_pid", lambda pid: "203.0.113.9")
    monkeypatch.setattr(honeypot.time, "sleep", lambda s: None)
    asked, done = [], threading.Event()
    coordinator = HoneypotCoordinator()
    monkeypatch.setattr(coordinator, "_dispatch_block_ip", lambda ip: (asked.append(ip), done.set()))
    _run_once(coordinator, [{"pid": 41, "comm": "cat", "filename": "/etc/api_keys.json"}])
    assert done.wait(5) and asked == ["203.0.113.9"]
    assert [(e["event_type"], e["disposition"]) for e in events] == [("honeypot_file_access", "observed")]


def test_a_decoy_port_event_names_the_address(events, monkeypatch):
    coordinator = HoneypotCoordinator()
    monkeypatch.setattr(coordinator, "_dispatch_block_ip", lambda ip: None)
    coordinator._handle_port_trigger(3306, "192.0.2.8")
    assert events[0]["actor"] == "192.0.2.8" and "3306" in events[0]["payload_hash"]
    assert events[0]["disposition"] == "observed"


def test_long_details_are_bounded():
    actor, detail = describe_hit({"pid": 1, "comm": "x" * 300, "filename": "/f", "parents": ["p" * 200] * 5})
    assert len(actor) <= 200 and len(detail) <= 300 and detail.startswith("/f")


def test_health_says_when_no_reader_can_be_blocked(tmp_path, monkeypatch):
    (tmp_path / "1" / "fd").mkdir(parents=True)
    assert can_see_peers(str(tmp_path)) is True

    def denied(path):
        raise PermissionError(path)
    monkeypatch.setattr(honeypot.os, "readlink", denied)
    assert can_see_peers() is False

    reports = {}
    monkeypatch.setattr(honeypot.control_health, "report",
                        lambda name, state, detail="", heartbeat_interval=None: reports.__setitem__(name, (state, detail)))
    coordinator = HoneypotCoordinator()
    coordinator.decoys, coordinator.canary_paths = {"/a": ""}, []
    coordinator._watched = {"/a": (1, 2)}
    engine = type("E", (), {"bpf": object(), "missing_probes": {}})()
    coordinator._report_health(engine, ["/a"], 1)
    state, detail = reports["honeypot"]
    assert state == "active" and "alert only" in detail
