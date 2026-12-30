"""Asking the kernel the same thing twice, and noticing when the answers differ."""

import os

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import kernel_watch as kw


@pytest.fixture
def host(tmp_path, monkeypatch):
    proc, sysmod, bpf = tmp_path / "proc", tmp_path / "module", tmp_path / "bpf"
    for pid in (1, 40):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "status").write_text(f"Name:\tx\nTgid:\t{pid}\n")
        (proc / str(pid) / "comm").write_text("x\n")
    (proc / "sys/kernel").mkdir(parents=True)
    (proc / "sys/kernel/tainted").write_text(f"{(1 << 12) | (1 << 13)}\n")
    (proc / "loadavg").write_text("0 0 0 1/100 45\n")
    (proc / "modules").write_text("nvidia 100 2 - Live 0x0 (OE)\next4 100 1 - Live 0x0\n")
    for name in ("nvidia", "ext4"):
        (sysmod / name).mkdir(parents=True)
        (sysmod / name / "initstate").write_text("live\n")
    (sysmod / "printk").mkdir()                    # built in: no initstate
    bpf.mkdir()
    (tmp_path / "mountinfo").write_text("20 1 0:5 / /proc rw - proc proc rw\n")
    told = []
    watch = kw.KernelWatch(tmp_path / "k.json", log_event=lambda **e: told.append((e["event_type"], e["actor"])),
                           proc=str(proc), sys_module=str(sysmod), bpf_fs=str(bpf), mountinfo=str(tmp_path / "mountinfo"))
    return tmp_path, watch, told


def _hide(monkeypatch, pid):
    real = kw.listed_pids
    monkeypatch.setattr(kw, "listed_pids", lambda proc="/proc": real(proc) - {pid})


def test_an_honest_kernel_gives_no_findings(host):
    _, watch, told = host
    state, detail = watch.run_once()
    assert state == "active" and "no hidden process" in detail and told == [] and watch.swept == 45


def test_a_process_that_answers_and_is_not_listed_is_hidden(host, monkeypatch):
    _, watch, told = host
    _hide(monkeypatch, 40)
    watch.run_once()
    watch.run_once()
    assert told == [("process_hidden", "x (PID 40)")]


def test_a_thread_is_not_a_hidden_process(host, monkeypatch):
    tmp, watch, told = host
    (tmp / "proc/40/status").write_text("Name:\tx\nTgid:\t1\n")
    _hide(monkeypatch, 40)
    watch.run_once()
    assert told == []


def test_between_sweeps_the_programs_that_just_started_are_checked(host, monkeypatch):
    _, watch, told = host
    watch.run_once()
    _hide(monkeypatch, 40)
    watch._recent_pids = lambda: [40, 40, 41]
    watch.run_once()
    assert told == [("process_hidden", "x (PID 40)")]


def test_a_mount_over_a_process_directory_hides_it(host):
    tmp, watch, told = host
    with (tmp / "mountinfo").open("a") as f:
        f.write("90 20 0:40 / /proc/40 rw - tmpfs t rw\n")
    watch.run_once()
    assert told == [("process_hidden", "PID 40")]


def test_a_module_missing_from_one_list_is_told_the_second_time(host):
    tmp, watch, told = host
    (tmp / "module/ghost").mkdir()
    (tmp / "module/ghost/initstate").write_text("live\n")
    watch.run_once()
    assert told == []                              # it may just be loading
    watch.run_once()
    assert told == [("kernel_module_hidden", "ghost")]


def test_a_taint_no_loaded_module_explains_is_told(host):
    tmp, watch, told = host
    (tmp / "proc/modules").write_text("ext4 100 1 - Live 0x0\n")
    (tmp / "module/nvidia/initstate").unlink()
    watch.run_once()
    assert told == [("kernel_taint_unexplained", "kernel")] * 2     # foreign, unsigned


def test_new_pins_are_told_and_the_known_rootkit_names_always(host):
    tmp, watch, told = host
    (tmp / "bpf/systemd").mkdir()
    (tmp / "bpf/systemd/own").write_text("")
    watch.run_once()
    assert told == []
    (tmp / "bpf/extra").write_text("")
    (tmp / "bpf/hidden_pids").write_text("")
    watch.run_once()
    assert sorted(told) == [("bpf_object_pinned", f"{tmp}/bpf/extra"), ("rootkit_trace", f"{tmp}/bpf/hidden_pids")]
    again = kw.KernelWatch(tmp / "k.json", bpf_fs=str(tmp / "bpf"))
    assert again._pins == {"systemd/own", "extra", "hidden_pids"}


def test_a_question_that_cannot_be_asked_is_said_in_health(host):
    tmp, watch, told = host
    (tmp / "proc/modules").unlink()
    state, detail = watch.run_once()
    assert state == "degraded" and "modules" in detail
