"""The owner, without root, can read the events whether or not the gate runs."""

import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

import config
from security import db

ROOT = Path(__file__).resolve().parent.parent


def _read_as_a_stranger(path):
    """Count the events in a mount where nothing can be written, like the owner in /var/lib/kaia."""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
            "from security.readonly_db import read_only_db\n"
            "with read_only_db(sys.argv[1]) as c: print(c.execute('SELECT COUNT(*) FROM security_events').fetchone()[0])")
    command = ["unshare", "--user", "--map-root-user", "--mount", "sh", "-c",
               'mount --bind "$1" "$1" && mount -o remount,bind,ro "$1" && shift && exec "$@"', "sh",
               str(path.parent), sys.executable, "-B", "-c", code, str(path)]
    return subprocess.run(command, capture_output=True, text=True, timeout=30)


@pytest.fixture
def events(tmp_path, monkeypatch):
    if not shutil.which("unshare") or subprocess.run(
            ["unshare", "--user", "--map-root-user", "--mount", "true"], capture_output=True).returncode:
        pytest.skip("user namespaces unavailable")
    path = tmp_path / "state" / "events.db"
    path.parent.mkdir()
    monkeypatch.setattr(config, "SECURITY_DB_PATH", str(path))
    db.initialize_db()
    yield path
    db.release()


def _log():
    db.log_security_event("test", "t", "a", "", "observed", "s")


def test_events_are_readable_while_the_gate_runs_and_after_it_stopped(events):
    db.hold_open()
    out = _read_as_a_stranger(events)
    assert out.stdout == "0\n", out.stderr
    for n in (1, 2):                      # each event is written by a connection that closes again
        _log()
        out = _read_as_a_stranger(events)
        assert out.stdout == f"{n}\n", out.stderr
    db.release()
    assert not Path(f"{events}-wal").exists()
    out = _read_as_a_stranger(events)
    assert out.stdout == "2\n", out.stderr


def test_events_waiting_in_the_wal_are_never_silently_left_out(events):
    writer = sqlite3.connect(events)
    writer.execute("INSERT INTO security_events VALUES ('e', 't', 't', 's', 'a', '', 'observed', 's')")
    writer.commit()
    crashed = events.parent.parent / "crashed"
    crashed.mkdir()
    for suffix in ("", "-wal"):           # what a killed gate leaves behind
        shutil.copy(f"{events}{suffix}", crashed / f"events.db{suffix}")
    writer.close()
    out = _read_as_a_stranger(crashed / "events.db")
    assert out.stdout in ("", "1\n") and (out.stdout or "OperationalError" in out.stderr)
