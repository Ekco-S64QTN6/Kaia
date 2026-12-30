"""Checks that used to say "fine" when they had not looked, one test each."""

import os
import struct

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import firewall_state as fw
from security import secret_exposure as se
from security.honeypot import HoneypotCoordinator
from security.network_discovery import PassiveDiscoveryEngine
from security.privilege_watch import PrivilegeConfigWatcher

GUARDED = """table inet filter {
	chain input {
		type filter hook input priority filter; policy drop;
	}
}
"""
KAIA_ONLY = """table inet kaia_block {
	chain input {
		type filter hook input priority filter - 10; policy accept;
	}
}
"""


# --- the host firewall ---

def test_a_firewall_that_stopped_refusing_is_told_once_and_shown(tmp_path, monkeypatch):
    seen, told, rules = {}, [], [GUARDED + KAIA_ONLY]
    monkeypatch.setattr(fw.control_health, "report", lambda name, state, detail="", **kw: seen.update({name: (state, detail)}))
    path = str(tmp_path / "f.json")

    def monitor():
        return fw.FirewallStateMonitor(path, lambda: (True, rules[0], ""), log_event=lambda **e: told.append(e["event_type"]))
    one = monitor()
    one.run_once()
    assert seen["firewall"][0] == "active" and "refused unless" in seen["firewall"][1]
    rules[0] = KAIA_ONLY
    one.run_once()
    assert told == []                              # a restart empties it for a moment
    one.run_once()
    one.run_once()
    assert told == ["host_firewall_down"] and seen["firewall"][0] == "degraded"
    after_restart = monitor()
    after_restart.run_once()
    after_restart.run_once()
    assert told == ["host_firewall_down"] * 2


def test_kaias_own_tables_are_not_a_host_firewall():
    lockdown = "table inet kaia_lockdown {\n chain input {\n  type filter hook input priority 0; policy drop;\n }\n}\n"
    assert fw.input_default(lockdown) == "accept" and fw.input_default(GUARDED) == "drop"


# --- secrets ---

def test_what_the_secret_scan_did_not_read_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "MAX_FILE_BYTES", 100)
    (tmp_path / "big.log").write_bytes(b"x" * 200)
    (tmp_path / "small.log").write_bytes(b"x")
    report = se.scan([str(tmp_path), str(tmp_path / "missing")])
    assert sorted(report["unread"]) == [str(tmp_path / "big.log"), str(tmp_path / "missing")]
    reports = []
    monkeypatch.setattr("security.control_health.report", lambda *a, **kw: reports.append(a))
    se.SecretExposureMonitor([str(tmp_path)], "s" * 40).run_once()
    assert reports[-1][1] == "degraded" and "could not read 1" in reports[-1][2]


# --- bait files ---

def test_a_replaced_bait_file_is_watched_again_and_a_removed_one_is_said(tmp_path, monkeypatch):
    told, registered = [], []
    monkeypatch.setattr("security.honeypot.log_security_event", lambda **e: told.append(e["payload_hash"]))
    monkeypatch.setattr("security.honeypot.control_health.report", lambda *a, **kw: None)
    bait = tmp_path / "bait"
    bait.write_text("a")
    pot = HoneypotCoordinator()
    engine = type("E", (), {"bpf": object(), "missing_probes": {},
                            "register_honeypot_inodes": lambda self, paths: registered.extend(paths) or len(paths)})()
    pot._watched, pot._health_args = {str(bait): pot._identity(str(bait))}, (engine, [str(bait)], 1)
    pot._recheck_watched(engine)
    assert told == [] and registered == []
    new = tmp_path / "new"
    new.write_text("b")
    new.rename(bait)
    pot._recheck_watched(engine)
    assert registered == [str(bait)] and "watched now" in told[0]
    bait.unlink()
    pot._recheck_watched(engine)
    pot._recheck_watched(engine)
    assert len(told) == 2 and "restart" in told[1]


# --- sudoers and accounts ---

@pytest.mark.parametrize("name, before, line, says", [
    ("sudoers", "", "#1001 ALL=(ALL) NOPASSWD: ALL", "passwordless"),       # a user number, not a comment
    ("sudoers", "", "Defaults:ekco !authenticate", "passwordless"),
    ("sudoers", "", "#includedir /tmp/rules", "another place"),
    ("sudoers", "", "@include /home/x/rules", "another place"),
    ("passwd", "", "toor:x:00:0::/root:/bin/bash", "uid-0"),
    ("passwd", "", "guest::1005:1005::/:/bin/bash", "without a password"),
    ("group", "", "docker:x:970:guest", "docker"),
    ("group", "", "games2:x:0:guest", "games2"),
])
def test_other_ways_to_write_the_same_grant_are_critical(tmp_path, name, before, line, says):
    events, path = [], tmp_path / name
    path.write_text(before)
    watch = PrivilegeConfigWatcher(tmp_path / "s.json", files=(str(path),), dirs=(), log_event=lambda **e: events.append(e))
    watch.start()
    path.write_text(before + line + "\n")
    watch.check()
    assert events[0]["event_type"] == "privilege_config_critical" and says in events[0]["payload_hash"]


@pytest.mark.parametrize("line", ["# ekco ALL=(ALL) NOPASSWD: ALL", "#includedir /etc/sudoers.d", "@includedir /etc/sudoers.d"])
def test_ordinary_sudoers_lines_stay_ordinary(tmp_path, line):
    events, path = [], tmp_path / "sudoers"
    path.write_text("")
    watch = PrivilegeConfigWatcher(tmp_path / "s.json", files=(str(path),), dirs=(), log_event=lambda **e: events.append(e))
    watch.start()
    path.write_text(line + "\n")
    watch.check()
    assert events[0]["event_type"] == "privilege_config_changed" and events[0]["payload_hash"] == f"added: {line}"


# --- names on the network ---

def _name(text):
    return b"".join(bytes([len(p)]) + p.encode() for p in text.split(".")) + b"\0"


def _dns(flags, questions=(), records=()):
    out = struct.pack("!6H", 0, flags, len(questions), len(records), 0, 0)
    for q in questions:
        out += _name(q) + struct.pack("!HH", 12, 1)
    for name, kind, data in records:
        out += _name(name) + struct.pack("!HHIH", kind, 1, 120, len(data)) + data
    return out


def test_a_device_is_named_by_its_own_answer_not_by_what_it_looks_for():
    name = PassiveDiscoveryEngine._announced_name
    assert name(_dns(0, ["_ipp._tcp.local"])) == "Unknown"
    assert name(_dns(0x8400, [], [("_ipp._tcp.local", 12, _name("x.local")), ("printer.local", 1, bytes(4))])) == "printer.local"
    assert name(_dns(0x8400, ["a.local"], [("phone.local", 28, bytes(16))])) == "phone.local"
    assert name(b"\0" * 12) == "Unknown" and name(b"\x00\x00\x84\x00\xff\xff\xff\xff\xff\xff\xff\xff") == "Unknown"
    assert PassiveDiscoveryEngine._says_little("_googlecast._tcp.local")


def test_another_device_answering_for_the_router_is_reported(monkeypatch):
    told, now = [], [1000.0]
    monkeypatch.setattr("security.network_discovery.log_security_event", lambda **e: told.append(e["payload_hash"]))
    monkeypatch.setattr("security.network_discovery.time.time", lambda: now[0])
    engine = PassiveDiscoveryEngine()
    monkeypatch.setattr(engine, "_gateway_ip", lambda now: "192.0.2.1")
    router, other = "aa:aa:aa:00:00:01", "bb:bb:bb:00:00:02"
    engine._check_gateway("192.0.2.9", other)
    engine._check_gateway("192.0.2.1", router)
    engine._check_gateway("192.0.2.1", other)
    engine._check_gateway("192.0.2.1", router)
    engine._check_gateway("192.0.2.1", other)
    assert told == [f"was {router}, now {other}"]
    now[0] += 700                                  # the old one is silent: a new router
    engine._check_gateway("192.0.2.1", other)
    engine._check_gateway("192.0.2.1", other)
    assert engine._gateway["mac"] == other and len(told) == 1


# --- planted Python modules ---

def test_a_file_that_would_be_loaded_instead_of_a_system_module_is_reported(tmp_path, monkeypatch):
    from security import tamper_detection as td
    told = []
    monkeypatch.setattr(td, "log_security_event", lambda **e: told.append(e["actor"]))
    monkeypatch.setattr(td.config, "WORKSPACE_DIR", str(tmp_path))
    (tmp_path / "core").mkdir()
    (tmp_path / "security").mkdir()
    (tmp_path / "core/utils.py").write_text("")
    detector = td.TamperDetector.__new__(td.TamperDetector)
    detector._shadows = set()
    detector._look_for_shadows()
    assert told == []
    (tmp_path / "core/json.py").write_text("")
    (tmp_path / "security/hashlib.cpython-314-x86_64-linux-gnu.so").write_text("")
    (tmp_path / "pydantic").mkdir()
    detector._look_for_shadows()
    detector._look_for_shadows()
    assert sorted(os.path.relpath(p, tmp_path) for p in told) == [
        "core/json.py", "pydantic", "security/hashlib.cpython-314-x86_64-linux-gnu.so"]


def test_nothing_in_the_real_tree_hides_a_system_module(monkeypatch):
    from security import tamper_detection as td
    told = []
    monkeypatch.setattr(td, "log_security_event", lambda **e: told.append(e["actor"]))
    detector = td.TamperDetector.__new__(td.TamperDetector)
    detector._shadows = set()
    detector._look_for_shadows()
    assert told == []
