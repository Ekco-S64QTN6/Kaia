"""Integration checks with private history, mock systemd and no InternetDB traffic."""

import os
import sqlite3
import sys
import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import config
from security import db, telemetry_daemon, threat_intel
from security.host_executor import HostExecutor, SYSTEM_BINARIES
from security.policy_gate import PolicyGate, generate_capability_token


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SECURITY_DB_PATH", str(tmp_path / "events.db"))
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    db.initialize_db()


@pytest.mark.parametrize("allowed", [False, True])
def test_lattice_intersection(history, monkeypatch, allowed):
    monkeypatch.setattr(config, "GLOBAL_LATTICE_LEVEL", "bwrap")
    monkeypatch.setattr(config, "WORKSPACE_LATTICE_LEVEL", "none")
    monkeypatch.setattr(config, "GLOBAL_PERMISSIONS", {"diagnostics", "restart_service"})
    perms = {"diagnostics", "restart_service"} if allowed else {"diagnostics"}
    monkeypatch.setattr(config, "WORKSPACE_PERMISSIONS", perms)
    monkeypatch.setattr(config, "SERVICE_RESTART_ALLOWLIST", ["nginx"])
    execute = Mock(return_value=(True, "Restarted", ""))
    monkeypatch.setattr(HostExecutor, "execute_service_control", execute)
    monkeypatch.setattr(telemetry_daemon, "get_systemd_unit_status", lambda unit: {
        "load_state": "loaded", "active_state": "inactive", "sub_state": "dead",
    })
    result = PolicyGate().evaluate_and_execute({
        "action": "restart_service", "service_name": "nginx", "justification": "Test lattice",
        "capability_token": generate_capability_token("restart_service", "nginx"),
        "session_id": "test_lattice",
    })
    if allowed:
        assert result["status"] == "success"
        execute.assert_called_once_with("nginx")
    else:
        assert result["status"] == "denied" and "Lattice violation" in result["message"]
        execute.assert_not_called()


def test_cgroup_wrapper_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("KAIA_CAPABILITY_TOKEN_SECRET", "test-only")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    binary = tmp_path / "systemd-run"
    binary.touch(mode=0o700)
    monkeypatch.setitem(SYSTEM_BINARIES, "systemd-run", str(binary))
    (tmp_path / "music.sh").touch()
    run = Mock(return_value=(True, "Mocked output", ""))
    monkeypatch.setattr(HostExecutor, "_run_cmd", run)
    assert HostExecutor.execute_script("music.sh", effective_level="none")[0]
    argv = run.call_args.args[0]
    assert argv[:3] == [str(binary), "--user", "--scope"]
    assert f"CPUQuota={config.CGROUP_CPU_QUOTA}" in argv
    assert "KAIA_CAPABILITY_TOKEN_SECRET" not in HostExecutor._build_child_environment()


def test_dbus_unavailable_uses_systemctl_properties(monkeypatch):
    monkeypatch.setitem(sys.modules, "gi.repository", None)
    output = "LoadState=loaded\nActiveState=active\nSubState=running\n"
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=output))
    monkeypatch.setattr(telemetry_daemon.subprocess, "run", run)
    result = telemetry_daemon.get_systemd_unit_status("example.service")
    assert result["active_state"] == "active" and result["sub_state"] == "running"
    assert run.call_args.args[0][:3] == ["/usr/bin/systemctl", "show", "example.service"]


def test_script_sentinel_watchdog(history, tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(config, "WORKSPACE_DIR", str(workspace))
    recorded = threading.Event()

    def record(**event):
        db.log_security_event(**event)
        recorded.set()

    monkeypatch.setattr(telemetry_daemon, "log_security_event", record)
    telemetry_daemon.start_script_sentinel()
    try:
        script = workspace / "example.sh"
        script.write_text("#!/bin/sh\n")
        assert recorded.wait(5)
    finally:
        telemetry_daemon.stop_script_sentinel()
    with closing(sqlite3.connect(config.SECURITY_DB_PATH)) as conn:
        assert conn.execute("SELECT 1 FROM security_events WHERE type=? AND actor=?",
                            ("telemetry_script_sentinel_alert", str(script))).fetchone()


def test_threat_intel_local_db(tmp_path, monkeypatch):
    for name in ("REPUTATION_DB_PATH", "INTERNETDB_PATH", "CVE_DB_PATH"):
        monkeypatch.setattr(threat_intel, name, str(tmp_path / name))
    monkeypatch.setattr(threat_intel, "THREAT_INTEL_DIR", str(tmp_path))
    monkeypatch.setattr(threat_intel.requests, "get", lambda *a, **kw: pytest.fail("network access"))
    ip = "203.0.113.42"
    assert not threat_intel.get_ip_reputation(ip)["cached"]
    threat_intel.update_ip_reputation(ip, 60, ["test"])
    assert threat_intel.get_ip_reputation(ip)["score"] == 60
    result = threat_intel.lookup_internetdb(ip)
    assert result["source"] == "non-global" and not result["found"]
    assert threat_intel.lookup_cve_details("CVE-2026-1234")["cvss"] == "N/A"
