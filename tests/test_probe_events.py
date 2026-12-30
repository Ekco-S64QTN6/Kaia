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


def _directory(*innermost_first):
    return b"".join(name.encode().ljust(ebpf_telemetry.DIR_PART_LEN, b"\0") for name in innermost_first)


def _exec(eng, filename, *, exe=None, links=1, kind=0, parts=(), cut=False, dev=0, comm=b"x", parent=b"bash", pid=9):
    exe = filename.rsplit(b"/", 1)[-1] if exe is None else exe
    _send(eng, "exec_events", "_handle_exec_event", pid=pid, uid=1000, ppid=8, comm=comm, pcomm=parent,
          filename=filename, exe_name=exe, exe_links=links, dir_kind=kind,
          dir_count=len(parts) | (ebpf_telemetry.DIR_CUT if cut else 0), dir=_directory(*parts), dir_dev=dev)


def _mounts(tmp_path, *lines):
    table = tmp_path / "mountinfo"
    table.write_text("".join(line + "\n" for line in lines))
    return ebpf_telemetry.MountTable(str(table))


def test_execs_are_observed_after_they_succeed_not_when_attempted():
    program = ebpf_telemetry.bpf_text
    assert "TRACEPOINT_PROBE(sched, sched_process_exec)" in program
    assert "sys_enter_execve)" not in program


def test_an_exec_event_says_what_ran_and_what_started_it(engine):
    _exec(engine, b"/tmp/dropper", comm=b"dropper", parent=b"curl")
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
    _exec(engine, b"/x")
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


# --- where a program is ---

def test_a_relative_path_is_reported_as_the_place_it_is(engine, tmp_path):
    engine.mounts = _mounts(tmp_path, "22 1 0:31 / /tmp rw - tmpfs t rw", "23 1 259:2 / / rw - btrfs d rw")
    _exec(engine, b"./run", kind=ebpf_telemetry.DIR_CWD, parts=("b", "a"), dev=31)
    assert engine.reported[-1]["payload_hash"] == "/tmp/a/b/run"
    # The same words in another directory are another program.
    _exec(engine, b"./run", kind=ebpf_telemetry.DIR_CWD, parts=("c",), dev=31)
    assert engine.reported[-1]["payload_hash"] == "/tmp/c/run"
    _exec(engine, b"../../bin/ls", kind=ebpf_telemetry.DIR_CWD, parts=("share", "usr"), dev=(259 << 20) | 2)
    assert engine.reported[-1]["payload_hash"] == "/bin/ls"
    assert engine.reported[-1]["event_type"] == bb.EVENT_FIRST_SEEN


def test_a_file_run_through_proc_is_named_by_where_it_is(engine, tmp_path):
    engine.mounts = _mounts(tmp_path, "23 1 259:2 / / rw - btrfs d rw")
    _exec(engine, b"/proc/self/exe", exe=b"code", kind=ebpf_telemetry.DIR_EXE, parts=("code", "bin", "usr"),
          dev=(259 << 20) | 2)
    assert engine.reported[-1]["payload_hash"] == "/usr/bin/code"


def test_a_place_that_is_not_in_the_mount_table_is_unusual(engine, tmp_path):
    engine.mounts = _mounts(tmp_path, "23 1 259:2 / / rw - btrfs d rw")
    _exec(engine, b"./ls", kind=ebpf_telemetry.DIR_CWD, parts=("bin", "usr"), dev=77)
    assert engine.reported[-1]["payload_hash"] == ".../usr/bin/ls"
    assert engine.reported[-1]["event_type"] == bb.EVENT_UNUSUAL
    # Deeper than the probe looks: the start of the path is missing, so it cannot be placed.
    _exec(engine, b"./x", kind=ebpf_telemetry.DIR_CWD, parts=tuple("hgfedcba"), cut=True, dev=(259 << 20) | 2)
    assert engine.reported[-1]["payload_hash"] == ".../a/b/c/d/e/f/g/h/x"


def test_the_mount_table_knows_subvolumes_bind_mounts_and_escapes(tmp_path):
    table = _mounts(tmp_path,
                    "26 1 0:25 /@ / rw - btrfs /dev/nvme0n1p2 rw",
                    "27 26 0:25 /@home /home rw - btrfs /dev/nvme0n1p2 rw",
                    "28 26 0:25 /@home/me/data /srv/with\\040space rw - btrfs /dev/nvme0n1p2 rw")
    assert table.locate(25, "/@/usr/bin/ls") == "/usr/bin/ls"
    assert table.locate(25, "/@home/me/x") == "/home/me/x"
    assert table.locate(25, "/@home/me/data/x") == "/srv/with space/x"
    assert table.locate(25, "/@homework/x") is None
    assert table.locate(99, "/x") is None


def test_the_mount_table_is_read_again_for_an_unknown_device(tmp_path):
    now = [100.0]
    path = tmp_path / "mountinfo"
    path.write_text("26 1 0:25 / / rw - btrfs d rw\n")
    table = ebpf_telemetry.MountTable(str(path), clock=lambda: now[0])
    assert table.locate(25, "/a") == "/a" and table.locate(30, "/a") is None
    path.write_text("26 1 0:25 / / rw - btrfs d rw\n27 26 0:30 / /mnt rw - tmpfs t rw\n")
    now[0] += 2
    assert table.locate(30, "/a") == "/mnt/a"


def test_an_odd_character_never_makes_a_path_look_known(engine):
    _exec(engine, b"/usr/bin/ls")
    _exec(engine, b"/usr/bin/l\x01s")
    assert engine.reported[-1]["payload_hash"] == "/usr/bin/l\\x01s"
    assert engine.reported[-1]["event_type"] == bb.EVENT_UNUSUAL
    _exec(engine, b"/usr/bin/g++")
    assert engine.reported[-1]["payload_hash"] == "/usr/bin/g++"
    assert engine.reported[-1]["event_type"] == bb.EVENT_FIRST_SEEN


# --- programs without a file ---

def test_a_program_that_runs_from_memory_is_reported_even_while_learning(engine):
    engine.exec_baseline = bb.ExecBaseline(None, log_event=lambda **kw: engine.reported.append(kw))
    engine.rare_alerts = bb.RareAlerts(log_event=lambda **kw: engine.reported.append(kw))
    for _ in range(2):      # fexecve: the name given is a descriptor, the file is a memfd
        _exec(engine, b"/dev/fd/4", exe=b"memfd:evil", links=0, kind=ebpf_telemetry.DIR_EXE, comm=b"4", parent=b"python3")
    assert [e["event_type"] for e in engine.reported] == ["exec_fileless"]
    assert "memfd:evil" in engine.reported[0]["payload_hash"] and "started by python3" in engine.reported[0]["actor"]
    _exec(engine, b"/proc/self/fd/9", exe=b"bash", kind=ebpf_telemetry.DIR_EXE, parts=("bash", "bin", "usr"))
    assert engine.reported[-1]["event_type"] == "exec_fileless" and "a script given to bash" in engine.reported[-1]["payload_hash"]
    assert len(engine.reported) == 2


def test_a_program_updated_while_it_ran_is_not_called_fileless(engine, tmp_path):
    engine.mounts = _mounts(tmp_path, "23 1 259:2 / / rw - btrfs d rw")
    engine.rare_alerts = bb.RareAlerts(log_event=lambda **kw: engine.reported.append(kw))
    _exec(engine, b"/proc/self/exe", exe=b"chrome", links=0, kind=ebpf_telemetry.DIR_EXE,
          parts=("chrome", "bin", "usr"), dev=(259 << 20) | 2)
    assert engine.reported[-1]["payload_hash"] == "/usr/bin/chrome (deleted)"
    assert engine.reported[-1]["event_type"] == bb.EVENT_FIRST_SEEN


# --- the kernel and listeners ---

def _kernel(eng, kind, value=0, name=b"", address="", program=b"prog", comm=b"prog", pid=77):
    v6 = ":" in address
    addr = (socket.inet_pton(socket.AF_INET6, address) if v6
            else socket.inet_aton(address or "0.0.0.0") + bytes(12))
    _send(eng, "kernel_events", "_handle_kernel_event", pid=pid, uid=0, kind=kind, value=value, is_v6=int(v6),
          comm=comm, program=program, name=name, addr=addr)


@pytest.fixture
def kernel(engine):
    engine.kernel_baseline = bb.KernelBaseline(None, log_event=lambda **kw: engine.reported.append(kw), learning_seconds=0)
    engine.kernel_baseline.know_modules(["nvidia"])
    return engine


@pytest.mark.parametrize("send, event", [
    (dict(kind=ebpf_telemetry.KERNEL_MODULE, name=b"rootkit", value=1 << 12), "kernel_module_foreign"),
    (dict(kind=ebpf_telemetry.KERNEL_MODULE, name=b"dummy"), "kernel_module_first_seen"),
    (dict(kind=ebpf_telemetry.KERNEL_BPF, value=2), "bpf_program_first_seen"),
    (dict(kind=ebpf_telemetry.KERNEL_IO_URING), "io_uring_first_seen"),
    (dict(kind=ebpf_telemetry.KERNEL_LISTEN, value=8000, address="0.0.0.0"), "listen_first_seen"),
    (dict(kind=ebpf_telemetry.KERNEL_LISTEN, value=4444, address="::", program=b"python3.14"), "listen_shell_first_seen"),
])
def test_what_is_new_in_the_kernel_is_reported_once(kernel, send, event):
    _kernel(kernel, **send)
    _kernel(kernel, **send)
    assert [e["event_type"] for e in kernel.reported] == [event]


def test_what_is_known_local_or_our_own_is_not_reported(kernel):
    _kernel(kernel, ebpf_telemetry.KERNEL_MODULE, name=b"nvidia", value=1 << 12)
    _kernel(kernel, ebpf_telemetry.KERNEL_LISTEN, value=9000, address="127.0.0.1")
    _kernel(kernel, ebpf_telemetry.KERNEL_LISTEN, value=9000, address="::1")
    _kernel(kernel, ebpf_telemetry.KERNEL_LISTEN, value=9000, address="::ffff:127.0.0.1")
    _kernel(kernel, ebpf_telemetry.KERNEL_BPF, value=2, pid=os.getpid())
    assert kernel.reported == []


def test_a_program_on_a_changing_high_port_is_reported_once(kernel):
    for port in (40001, 51234, 33333):
        _kernel(kernel, ebpf_telemetry.KERNEL_LISTEN, value=port, address="0.0.0.0", program=b"steam")
    assert len(kernel.reported) == 1


def test_a_foreign_module_is_reported_while_the_rest_is_learned(engine):
    engine.kernel_baseline = bb.KernelBaseline(None, log_event=lambda **kw: engine.reported.append(kw))
    _kernel(engine, ebpf_telemetry.KERNEL_MODULE, name=b"dummy")
    _kernel(engine, ebpf_telemetry.KERNEL_MODULE, name=b"rootkit", value=1 << 13)
    assert [e["event_type"] for e in engine.reported] == ["kernel_module_foreign"]


def test_rare_alerts_come_again_after_a_day_and_never_in_a_flood():
    now, told = [1000.0], []
    alerts = bb.RareAlerts(log_event=lambda **kw: told.append(kw), clock=lambda: now[0])
    assert alerts.report("exec_fileless", "a", "x", "y") and not alerts.report("exec_fileless", "a", "x", "y")
    now[0] += 86401
    assert alerts.report("exec_fileless", "a", "x", "y")
    for i in range(500):
        alerts.report("exec_fileless", f"k{i}", "x", "y")
    assert len(told) <= 2 + bb.MAX_REPORTS_PER_MINUTE and alerts.suppressed
