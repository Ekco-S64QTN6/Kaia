"""First-seen executables after a learning period, alert-only (Tier 5 behavioural baseline)."""

import json
import os

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import behaviour_baseline as bb
from security.alert_levels import level_of


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _baseline(tmp_path, events, clock):
    return bb.ExecBaseline(str(tmp_path / bb.FILE_NAME), log_event=lambda **kw: events.append(kw),
                           clock=clock, learning_seconds=100)


def test_learning_is_silent_then_new_paths_are_reported_once(tmp_path):
    events, clock = [], Clock()
    b = _baseline(tmp_path, events, clock)
    assert b.observe("/usr/bin/ls", "bash", 1) is None          # learning
    clock.t += 101
    assert b.observe("/usr/bin/ls", "bash", 2) is None          # known
    assert b.observe("/usr/bin/newtool", "bash", 3) == bb.EVENT_FIRST_SEEN
    assert b.observe("/usr/bin/newtool", "bash", 4) is None     # reported once
    assert [e["event_type"] for e in events] == [bb.EVENT_FIRST_SEEN]
    assert events[0]["payload_hash"] == "/usr/bin/newtool" and events[0]["disposition"] == "observed"


@pytest.mark.parametrize("path", ["/tmp/x", "/dev/shm/.k", "/home/u/.cache/a", "/root/a", "./a", "a",
                                  "/usr/bin/../../tmp/x", "/run/user/1000/x", "/var/tmp/y"])
def test_writable_or_relative_locations_are_high(path):
    assert bb.classify(path) == bb.EVENT_UNUSUAL
    assert level_of(bb.EVENT_UNUSUAL)[0] == "high" and level_of(bb.EVENT_FIRST_SEEN)[0] == "low"


def test_reports_are_rate_capped(tmp_path):
    events, clock = [], Clock()
    b = _baseline(tmp_path, events, clock)
    clock.t += 101
    for i in range(bb.MAX_REPORTS_PER_MINUTE + 20):
        b.observe(f"/usr/bin/t{i}")
    assert len(events) == bb.MAX_REPORTS_PER_MINUTE and b.suppressed == 20
    assert "suppressed" in b.health()[1]


def test_state_survives_a_restart_and_is_private(tmp_path):
    events, clock = [], Clock()
    b = _baseline(tmp_path, events, clock)
    b.observe("/usr/bin/a")
    b.persist(force=True)
    path = tmp_path / bb.FILE_NAME
    assert (path.stat().st_mode & 0o777) == 0o640 and "/usr/bin/a" in json.loads(path.read_text())["known"]
    clock.t += 101
    again = _baseline(tmp_path, events, clock)
    assert again.started_at == 1000.0 and not again.learning          # learning not restarted
    assert again.observe("/usr/bin/a") is None


def test_corrupt_or_symlinked_state_restarts_learning_safely(tmp_path):
    victim = tmp_path / "victim"
    victim.write_text('{"started_at": 0, "known": []}')
    (tmp_path / bb.FILE_NAME).symlink_to(victim)
    b = _baseline(tmp_path, [], Clock())
    assert b.learning and b.known == set()


def test_gate_wiring_is_alert_only():
    from pathlib import Path
    gate = Path("security/policy_gate.py").read_text()
    assert "ebpf.exec_baseline = ExecBaseline(" in gate and "persist(force=True)" in gate
    assert "trigger_lockdown" not in Path(bb.__file__).read_text()


def test_random_build_directories_collapse_so_builds_are_learned_once(tmp_path):
    assert bb.baseline_key("/tmp/pip-build-env-ab12cd34/overlay/bin/cmake") == "/tmp/*/overlay/bin/cmake"
    assert bb.baseline_key("/tmp/tmpk3j9x2q1/conftest") == "/tmp/*/conftest"
    assert bb.baseline_key("/home/u/.cache/yay/pkg/src/build-1a2b3c/cc1") == "/home/u/.cache/yay/pkg/src/*/cc1"
    assert bb.baseline_key("/usr/bin/ls") == "/usr/bin/ls"
    events, clock = [], Clock()
    b = _baseline(tmp_path, events, clock)
    clock.t += 101
    b.observe("/tmp/pip-build-env-aaaa1111/overlay/bin/cmake")
    b.observe("/tmp/pip-build-env-bbbb2222/overlay/bin/cmake")
    assert len(events) == 1 and events[0]["event_type"] == bb.EVENT_UNUSUAL


def test_a_rate_capped_first_seen_is_reported_later_not_learned_silently():
    """A burst of novel paths must not hide what runs after it: a suppressed
    path used to join the baseline unreported, for good."""
    from security import behaviour_baseline as bb
    now = [1_000_000.0]
    events = []
    b = bb.ExecBaseline(None, log_event=lambda **kw: events.append(kw["payload_hash"]),
                        clock=lambda: now[0], learning_seconds=0)
    for i in range(bb.MAX_REPORTS_PER_MINUTE):
        assert b.observe(f"/usr/bin/filler{i}", "sh", 1) is not None
    assert b.observe("/usr/bin/payload", "sh", 2) is None      # capped this minute
    assert b.suppressed == 1
    now[0] += 61
    assert b.observe("/usr/bin/payload", "sh", 2) == bb.EVENT_FIRST_SEEN
    assert "/usr/bin/payload" in events
    assert b.observe("/usr/bin/payload", "sh", 2) is None      # reported once


def test_a_full_baseline_is_degraded_not_active(monkeypatch):
    from security import behaviour_baseline as bb
    monkeypatch.setattr(bb, "MAX_KNOWN", 2)
    b = bb.ExecBaseline(None, log_event=lambda **kw: None, learning_seconds=0)
    for name in ("a", "b", "c"):
        b.observe(f"/usr/bin/{name}", "sh", 1)
    state, detail = b.health()
    assert state == "degraded" and "full" in detail


def _reporting(clock):
    events = []
    b = bb.ExecBaseline(None, log_event=lambda **kw: events.append((kw["event_type"], kw["payload_hash"])),
                        clock=clock, learning_seconds=0)
    return b, events


def test_a_temporary_folder_is_one_alarm_a_day_and_every_program_is_still_recorded():
    clock = Clock(1_000_000.0)
    b, events = _reporting(clock)
    assert b.observe("/tmp/build/bin/cc") == bb.EVENT_UNUSUAL
    assert b.observe("/tmp/build/bin/ld") == bb.EVENT_UNUSUAL_MORE
    assert b.observe("/tmp/build/deep/er/as") == bb.EVENT_UNUSUAL_MORE
    assert b.observe("/tmp/other/bin/cc") == bb.EVENT_UNUSUAL          # another folder is another alarm
    assert b.observe("/var/tmp/build/bin/cc") == bb.EVENT_UNUSUAL
    assert len(events) == 5 and level_of(bb.EVENT_UNUSUAL_MORE)[0] == "low"
    assert bb.FOLDER_QUIET_SECONDS == 86400
    clock.t += bb.FOLDER_QUIET_SECONDS
    assert b.observe("/tmp/build/bin/new") == bb.EVENT_UNUSUAL         # and loud again the next day


@pytest.mark.parametrize("path", ["/tmp/{}", "/dev/shm/work/{}", "/run/user/1000/work/{}", "/home/u/work/{}",
                                  "/root/work/{}", "/tmp/work/../{}", "/tmp//work/{}", "work/{}", "/tmp/wo\\x01rk/{}"])
def test_only_a_plain_folder_in_tmp_goes_quiet(path):
    b, _ = _reporting(Clock(1_000_000.0))
    assert [b.observe(path.format(name)) for name in ("a", "b")] == [bb.EVENT_UNUSUAL] * 2


def test_a_randomly_named_folder_is_not_covered_by_another_ones_alarm():
    b, _ = _reporting(Clock(1_000_000.0))
    assert b.observe("/tmp/tmpk3j9x2q1/cc") == bb.EVENT_UNUSUAL
    assert b.observe("/tmp/tmpz8y7w6v5/payload") == bb.EVENT_UNUSUAL


def test_a_busy_folder_cannot_use_up_the_room_for_a_real_alarm():
    b, events = _reporting(Clock(1_000_000.0))
    for i in range(3 * bb.MAX_REPORTS_PER_MINUTE):
        b.observe(f"/tmp/build/t{chr(97 + i % 26)}{'x' * (i // 26)}")
    assert b.observe("/tmp/dropper") == bb.EVENT_UNUSUAL and events[-1][1] == "/tmp/dropper"


def test_a_folder_whose_alarm_was_not_delivered_stays_loud():
    clock, told = Clock(1_000_000.0), []

    def log(**kw):
        told.append(kw["event_type"])
        if len(told) == 1:
            raise OSError("database is locked")

    b = bb.ExecBaseline(None, log_event=log, clock=clock, learning_seconds=0)
    b.observe("/tmp/build/cc")
    assert b.observe("/tmp/build/ld") == bb.EVENT_UNUSUAL
    # The rate cap is the other way not to be told.
    b, _ = _reporting(clock)
    for i in range(bb.MAX_REPORTS_PER_MINUTE):
        b.observe(f"/usr/bin/filler{i}")
    assert b.observe("/tmp/build/cc") is None
    clock.t += 61
    assert b.observe("/tmp/build/ld") == bb.EVENT_UNUSUAL
