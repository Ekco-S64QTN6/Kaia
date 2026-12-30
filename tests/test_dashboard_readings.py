"""The dashboards show readings, not guesses."""

import os
import subprocess
import threading
from types import SimpleNamespace

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

import kaia_dashboard as kd


@pytest.mark.parametrize("cmdline,program,expected", [
    (["/usr/bin/python3", "/opt/kaia/security/policy_gate.py"], "policy_gate.py", True),
    (["python3.14", "-I", "-s", "security/policy_gate.py"], "policy_gate.py", True),
    (["vim", "security/policy_gate.py"], "policy_gate.py", False),
    (["grep", "-n", "policy_gate.py", "x"], "policy_gate.py", False),
    (["python3", "-m", "pytest", "tests/test_policy_gate.py"], "policy_gate.py", False),
    (["/usr/bin/ollama", "serve"], "ollama", True),
    (["postgres: writer process"], "postgres", True),
    (["less", "/var/log/ollama"], "ollama", False),
    ([], "ollama", False),
])
def test_a_service_is_its_program_not_a_word_on_a_command_line(cmdline, program, expected):
    assert kd.runs_program(cmdline, program) is expected


def test_the_gate_is_asked_about_by_its_unit_name(monkeypatch):
    asked = []

    def run(cmd, **kw):
        asked.append(cmd)
        return SimpleNamespace(returncode=0, stdout=f"ActiveState=active\nSubState=running\nMainPID={os.getpid()}\nNRestarts=2\n")
    monkeypatch.setattr(kd.subprocess, "run", run)
    collector = kd.ServiceCollector(threading.Event())
    collector._poll_service("PolicyGate")
    assert "kaia-policy-gate.service" in asked[0]
    state = next(s for s in collector.get_data() if s.name == "PolicyGate")
    assert state.active and state.pid == os.getpid() and state.restarts == 2


def test_service_cpu_is_measured_between_polls(monkeypatch):
    """A new psutil.Process each poll always answers 0.0 %."""
    child = subprocess.Popen(["sh", "-c", "while :; do :; done"])
    try:
        monkeypatch.setattr(kd.subprocess, "run", lambda cmd, **kw: SimpleNamespace(
            returncode=0, stdout=f"ActiveState=active\nSubState=running\nMainPID={child.pid}\nNRestarts=0\n"))
        collector = kd.ServiceCollector(threading.Event())
        collector._poll_service("ollama.service")
        threading.Event().wait(0.4)
        collector._poll_service("ollama.service")
        cpu = next(s.cpu for s in collector.get_data() if s.name == "ollama.service")
        assert cpu > 5.0
    finally:
        child.kill()
        child.wait()


def test_unreadable_power_sensor_is_missing_not_estimated(tmp_path):
    collector = kd.TelemetryCollector(threading.Event())
    collector._rapl_path, collector._rapl_is_energy = str(tmp_path / "energy_uj"), True
    assert collector._read_cpu_power() == 0.0
    collector._rapl_path = None
    assert collector._read_cpu_power() == 0.0


def test_the_process_sampler_only_stands_in_for_missing_probes():
    from core import web_bridge

    class Sampler:
        calls = 0

        def sample(self):
            self.calls += 1
            return [{"syscall": "sys_enter_execve", "pid": 7, "comm": "ls", "filename": "/usr/bin/ls", "timestamp": 1.0}]

    class Engine:
        def __init__(self, live):
            self.bpf = live

        def get_recent_execs(self, n):
            return [{"pid": 7, "comm": "ls", "filename": "/usr/bin/ls", "timestamp": 1.0}] if self.bpf else []

        def get_recent_opens(self, n):
            return []
        get_recent_deletes = get_recent_opens

    snap = kd.KaiamonSnapshot()
    for live, expected in ((True, ["ebpf"]), (False, ["sampler"])):
        sampler = Sampler()
        out = web_bridge.serialize_snapshot(snap, ebpf_engine=Engine(live), proc_sampler=sampler)
        assert [e["source"] for e in out["ebpf_waterfall"]] == expected
        assert sampler.calls == (0 if live else 1)


def test_gpu_memory_is_computed_from_fields_nvidia_smi_has(monkeypatch):
    from core import kaia_cli
    asked = []

    def run(cmd, **kw):
        asked.append(cmd)
        if cmd[0] != "nvidia-smi":
            raise FileNotFoundError(cmd[0])
        return SimpleNamespace(returncode=0, stdout="NVIDIA GeForce RTX 3060, 595.10, 12288, 3072\n", stderr="")
    monkeypatch.setattr(kaia_cli.subprocess, "run", run)
    gpus = kaia_cli.KaiaCLI.__new__(kaia_cli.KaiaCLI)._get_gpu_details()
    assert "memory.utilization" not in " ".join(asked[0])
    assert gpus[0]["memory_percent"] == 25.0 and gpus[0]["memory_total"] == "12.00 GB"


def test_events_that_cannot_be_read_are_not_shown_as_none(tmp_path, monkeypatch):
    broken = tmp_path / "security_events.db"
    broken.write_text("not a database, however often it is asked")
    monkeypatch.setattr(kd.config, "SECURITY_DB_PATH", str(broken))
    monkeypatch.setattr(kd.config, "ASSETS_DB_PATH", str(tmp_path / "none.db"))
    monkeypatch.setattr(kd, "query_ruleset", lambda: (False, ""))

    class Once(threading.Event):             # one round of the collector's loop
        rounds = 0

        def is_set(self):
            self.rounds += 1
            return self.rounds > 1

        def wait(self, timeout=None):
            return True

    intel, containment = kd.ThreatIntelCollector(Once()), kd.ContainmentCollector(Once())
    intel.run()
    containment.run()
    assert intel.get_data()["honeypot_status"]["total_triggers"] is None
    assert containment.get_data()["sentinel_alerts"] is None
