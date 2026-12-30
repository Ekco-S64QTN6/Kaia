"""What the engine makes of the events its probes send.

The probes used to report every *attempt* to execute something, and to name a
process by the comm its thread had chosen. The baselines then learned PATH
candidates that never existed, and thread names like "pool-17"; Python 3.14
calls its main thread "MainThread", so a Python reverse shell was no longer
recognised as an interpreter.
"""

import os
import socket
import struct
from types import SimpleNamespace

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import behaviour_baseline as bb
from security import ebpf_telemetry
from security.ebpf_telemetry import EBPFTelemetryEngine, ancestry


class _Table:
    def __init__(self, event):
        self._event = event

    def event(self, _data):
        return self._event


@pytest.fixture
def engine():
    eng = EBPFTelemetryEngine()
    eng.reported = []

    def log(**kw):
        eng.reported.append(kw)

    eng.exec_baseline = bb.ExecBaseline(None, log_event=log, learning_seconds=0)
    eng.conn_baseline = bb.ConnBaseline(None, log_event=log, learning_seconds=0)
    eng.delete_baseline = bb.DeletionRateBaseline(None, log_event=log, learning_seconds=0)
    return eng


def _send(eng, table, handler, **fields):
    eng.bpf = {table: _Table(SimpleNamespace(**fields))}
    getattr(eng, handler)(0, b"", 0)


def _connect(eng, address, port, comm=b"MainThread", program=b"python3.14\0junk", pid=50):
    v6 = ":" in address
    _send(eng, "tcp_connect_events", "_handle_tcp_connect", pid=pid, comm=comm, program=program,
          daddr=0 if v6 else struct.unpack("=I", socket.inet_aton(address))[0],
          daddr6=socket.inet_pton(socket.AF_INET6, address) if v6 else bytes(16),
          is_v6=int(v6), dport=port)


def test_execs_are_observed_after_they_succeed_not_when_attempted():
    program = ebpf_telemetry.bpf_text
    assert "TRACEPOINT_PROBE(sched, sched_process_exec)" in program
    assert "sys_enter_execve)" not in program


def test_an_exec_event_says_what_ran_and_what_started_it(engine):
    _send(engine, "exec_events", "_handle_exec_event", pid=9, uid=1000, ppid=8, comm=b"dropper",
          pcomm=b"curl", filename=b"/tmp/dropper")
    assert engine.get_recent_execs()[-1]["parent"] == "curl"
    event = engine.reported[-1]
    assert event["event_type"] == bb.EVENT_UNUSUAL and event["payload_hash"] == "/tmp/dropper"
    assert event["actor"] == "dropper (PID 9, started by curl)"


def test_an_interpreter_is_recognised_whatever_its_thread_is_called(engine):
    _connect(engine, "203.0.113.9", 4444, comm=b"MainThread")
    assert engine.reported[-1]["event_type"] == bb.EVENT_NET_SHELL
    assert engine.reported[-1]["payload_hash"] == "python3.14|4444|203.0.113.9"
    before = len(engine.reported)
    _connect(engine, "203.0.113.9", 4444, comm=b"firefox")       # prctl(PR_SET_NAME) changes nothing
    assert len(engine.reported) == before


def test_ipv6_connections_are_seen(engine):
    _connect(engine, "2001:db8::9", 4444)
    assert engine.reported[-1]["payload_hash"] == "python3.14|4444|2001:db8::9"
    assert engine.get_recent_connections()[-1]["daddr"] == "2001:db8::9"


@pytest.mark.parametrize("address", ["127.0.0.1", "127.8.0.1", "::1"])
def test_loopback_is_not_outbound(engine, address):
    _connect(engine, address, 4444)
    assert engine.reported == [] and engine._last_peer == {}


def test_a_failing_baseline_never_loses_the_event(engine, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("disk on fire")
    for baseline in (engine.exec_baseline, engine.conn_baseline, engine.delete_baseline):
        monkeypatch.setattr(baseline, "observe", boom)
    _connect(engine, "203.0.113.9", 4444)
    _send(engine, "exec_events", "_handle_exec_event", pid=9, uid=0, ppid=1, comm=b"x", pcomm=b"y", filename=b"/x")
    _send(engine, "delete_events", "_handle_delete_event", pid=9, comm=b"x", program=b"rm", filename=b"/x")
    assert engine.get_recent_connections() and engine.get_recent_execs() and engine.get_recent_deletes()


def test_deletions_count_per_program_not_per_worker_thread(engine):
    """Forty workers at 250 files each are one program deleting ten thousand."""
    for i in range(bb.DELETE_FLOOR):
        _send(engine, "delete_events", "_handle_delete_event", pid=9, comm=b"pool-%d" % (i % 40),
              program=b"wiper", filename=b"/home/u/doc")
    assert [e["actor"] for e in engine.reported] == ["wiper (PID 9)"]


def test_last_peers_are_bounded(engine, monkeypatch):
    monkeypatch.setattr(ebpf_telemetry, "LAST_PEER_MAX_ENTRIES", 3)
    for pid in range(10, 20):
        _connect(engine, "203.0.113.9", 443, pid=pid)
    assert list(engine._last_peer) == [17, 18, 19]


def _proc(tmp_path, pid, name, parent):
    (tmp_path / str(pid)).mkdir()
    (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) S {parent} 1 1 0 -1 4194304\n")


def test_ancestry_reads_awkward_names_and_stops_at_init(tmp_path):
    _proc(tmp_path, 30, "tmux: server) x", 20)
    _proc(tmp_path, 20, "bash", 1)
    _proc(tmp_path, 1, "systemd", 0)
    assert ancestry(30, str(tmp_path)) == ["tmux: server) x", "bash"]
    assert ancestry(99, str(tmp_path)) == []


def test_a_decoy_hit_carries_its_user_ancestors_and_last_peer(engine, monkeypatch):
    monkeypatch.setattr(ebpf_telemetry, "ancestry", lambda pid: ["bash", "agent"] if pid == 40 else [])
    engine.honeypot_inode_paths = ["/home/u/flag.txt"]
    _connect(engine, "203.0.113.9", 443, pid=40)
    _send(engine, "honeypot_events", "_handle_honeypot_event", pid=41, comm=b"cat", filename=b"flag.txt",
          flags=0x80000000, uid=1000, ppid=40, pcomm=b"bash")
    hit = engine.get_honeypot_hits()[0]
    assert (hit["filename"], hit["uid"], hit["parents"]) == ("/home/u/flag.txt", 1000, ["bash", "agent"])
    assert hit["peer"] == "203.0.113.9 port 443"
