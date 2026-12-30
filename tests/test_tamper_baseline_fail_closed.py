import os
import stat

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "test_signing_secret_key_2026")

"""Regression tests for integrity baseline trust boundaries."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import config
from security import tamper_detection as td


def test_existing_malformed_baseline_does_not_fall_back_to_disk_hashes(tmp_path, monkeypatch):
    path = tmp_path / "baseline.sha256"
    path.write_text("not-a-digest  /opt/kaia/security/policy_gate.py\n", encoding="utf-8")
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(path))

    with pytest.raises(RuntimeError, match="refusing to start"):
        td.TamperDetector()._load_trusted_baseline()


def test_trusted_baseline_loader_rejects_symlink_without_reading_target(tmp_path, monkeypatch):
    target = tmp_path / "approved-baseline"
    target.write_text(f"{'0' * 64}  /opt/kaia/core/config.py\n", encoding="utf-8")
    link = tmp_path / "baseline.sha256"
    link.symlink_to(target)
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(link))

    with pytest.raises(RuntimeError, match="Cannot trust integrity baseline"):
        td.TamperDetector()._load_trusted_baseline()


def test_trusted_baseline_loader_rejects_hardlinked_trust_record(tmp_path, monkeypatch):
    path = tmp_path / "baseline.sha256"
    path.write_text(f"{'0' * 64}  /opt/kaia/core/config.py\n", encoding="utf-8")
    os.link(path, tmp_path / "baseline-alias")
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(path))

    with pytest.raises(RuntimeError, match="single-link"):
        td.TamperDetector()._load_trusted_baseline()


def test_trusted_baseline_loader_rejects_nonregular_file(tmp_path, monkeypatch):
    path = tmp_path / "baseline-directory"
    path.mkdir()
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(path))

    with pytest.raises(RuntimeError, match="not a regular file"):
        td.TamperDetector()._load_trusted_baseline()


@pytest.mark.parametrize(
    ("uid", "mode", "reason"),
    [
        pytest.param(1001, 0o600, "root-owned", id="untrusted-owner"),
        pytest.param(0, 0o644, "private", id="group-world-readable"),
    ],
)
def test_system_mode_rejects_untrusted_baseline_metadata(
    tmp_path, monkeypatch, uid, mode, reason
):
    path = tmp_path / "baseline.sha256"
    path.write_text(f"{'0' * 64}  /opt/kaia/core/config.py\n", encoding="utf-8")
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(path))
    monkeypatch.setattr(config, "STATE_DIR_IS_SYSTEM", True)

    metadata = os.stat_result((
        stat.S_IFREG | mode, 1, 1, 1, uid, 0, 0, 0, 0, 0
    ))
    monkeypatch.setattr(td.os, "fstat", lambda _fd: metadata)

    with pytest.raises(RuntimeError, match=reason):
        td.TamperDetector()._load_trusted_baseline()


def test_trusted_baseline_loader_accepts_private_single_link_dev_file(tmp_path, monkeypatch):
    path = tmp_path / "baseline.sha256"
    expected_path = "/opt/kaia/core/config.py"
    expected_hash = "a" * 64
    path.write_text(f"{expected_hash}  {expected_path}\n", encoding="utf-8")
    os.chmod(path, 0o600)
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(path))
    monkeypatch.setattr(config, "STATE_DIR_IS_SYSTEM", False)

    assert td.TamperDetector()._load_trusted_baseline() == {expected_path: expected_hash}


def test_sqlite_prefix_hash_cannot_be_aliased_by_delimiter_text(tmp_path):
    path = tmp_path / "security_events.db"
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE security_events (
                event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, type TEXT NOT NULL,
                source TEXT NOT NULL, actor TEXT NOT NULL, payload_hash TEXT,
                disposition TEXT NOT NULL, session_id TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO security_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("evt1", "now", "event", "unit", "alice|bob", "xyz", "observed", "test"),
        )
        conn.commit()
    finally:
        conn.close()

    detector = td.TamperDetector()
    before = detector._sqlite_hashes(str(path), 1)[0]
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "UPDATE security_events SET actor = ?, payload_hash = ? WHERE event_id = ?",
            ("alice", "bob|xyz", "evt1"),
        )
        conn.commit()
    finally:
        conn.close()

    after = detector._sqlite_hashes(str(path), 1)[0]
    assert before and after
    assert before != after


def test_append_only_ledger_is_created_and_baselined_when_initially_absent(tmp_path, monkeypatch):
    audit_path = tmp_path / "state" / "audit_ledger.json"
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(tmp_path / "missing-baseline"))
    detector = td.TamperDetector()
    protected = tmp_path / "protected.py"
    protected.write_text("trusted code", encoding="utf-8")
    detector.immutable_files = [str(protected)]
    detector.append_only_files = [str(audit_path)]
    detector.sqlite_append_only_files = []
    monkeypatch.setattr(detector, "_run", lambda: None)

    detector.start()
    try:
        assert audit_path.exists()
        digest, size = detector._baselines[str(audit_path)]
        assert size == 0
        assert digest
    finally:
        detector.stop()


def test_installed_signing_secret_is_in_the_integrity_watchlist(monkeypatch):
    real_exists = td.os.path.exists
    monkeypatch.setattr(
        td.os.path, "exists",
        lambda path: True if path == "/etc/kaia/secret.env" else real_exists(path),
    )
    detector = td.TamperDetector()
    assert "/etc/kaia/secret.env" in detector.immutable_files


def test_missing_trusted_protected_file_alerts_before_startup_aborts(tmp_path, monkeypatch):
    target = tmp_path / "security" / "missing.py"
    target.parent.mkdir()
    baseline = tmp_path / "baseline.sha256"
    baseline.write_text(f"{'0' * 64}  {target}\n", encoding="utf-8")
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(baseline))
    monkeypatch.setattr(config, "WORKSPACE_DIR", str(tmp_path))

    detector = td.TamperDetector()
    detector.immutable_files = [str(target)]
    detector.append_only_files = []
    detector.sqlite_append_only_files = []
    events = []
    monkeypatch.setattr(td, "log_security_event", lambda **kwargs: events.append(kwargs))
    import security.policy_gate as policy_gate_module
    lockdowns = []
    monkeypatch.setattr(policy_gate_module, "trigger_lockdown", lambda reason: lockdowns.append(reason))

    with pytest.raises(RuntimeError, match="missing"):
        detector.start()

    assert events and events[0]["event_type"] == "tamper_detected"
    assert lockdowns


def test_system_mode_refuses_to_bootstrap_a_missing_trusted_baseline(tmp_path, monkeypatch):
    from security import tamper_detection as td

    baseline = tmp_path / "missing-baseline.sha256"
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(baseline))
    monkeypatch.setattr(config, "STATE_DIR_IS_SYSTEM", True)
    detector = td.TamperDetector()

    with pytest.raises(RuntimeError, match="Trusted integrity baseline is missing"):
        detector.start()


def test_detector_fails_closed_when_security_watchlist_cannot_be_enumerated(monkeypatch):
    real_listdir = td.os.listdir
    security_dir = os.path.abspath(os.path.join(config.WORKSPACE_DIR, "security"))

    def fail_security_listdir(path):
        if os.path.abspath(path) == security_dir:
            raise PermissionError("simulated directory enumeration failure")
        return real_listdir(path)

    monkeypatch.setattr(td.os, "listdir", fail_security_listdir)
    with pytest.raises(RuntimeError, match="Could not enumerate protected security modules"):
        td.TamperDetector()


def test_baseline_script_propagates_watchlist_enumeration_failure():
    script = open("scripts/kaia-baseline.sh", encoding="utf-8").read()

    # Process substitution masks the command's non-zero exit status in Bash.
    # Capture into a checked command group before reading any paths instead.
    assert 'files_tmp="$(mktemp)"' in script
    assert 'if ! (' in script
    assert ') > "$files_tmp"; then' in script
    assert 'mapfile -t FILES < "$files_tmp"' in script
    assert "mapfile -t FILES < <(" not in script
    assert 'if [ -n "$files_tmp" ] && [ -e "$files_tmp" ]; then rm -f -- "$files_tmp"; fi' in script



def test_baseline_script_refuses_missing_or_nonregular_watchlist_paths():
    script = open("scripts/kaia-baseline.sh", encoding="utf-8").read()

    assert "metadata = os.lstat(f)" in script
    assert 'if os.path.basename(f) == ".env":' in script
    assert "Missing protected file in integrity watchlist" in script
    assert "Protected watchlist path is not a regular file" in script
    assert "if os.path.exists(f):" not in script


def test_baseline_script_validates_trusted_state_config_and_path_ancestors():
    script = open("scripts/kaia-baseline.sh", encoding="utf-8").read()

    assert 'STATE_CONFIG="/etc/kaia/state.env"' in script
    assert '. /etc/kaia/state.env' not in script
    assert 'if [ -L "$STATE_CONFIG" ] || [ ! -f "$STATE_CONFIG" ]; then' in script
    assert "config_owner=" in script and "config_links=" in script
    assert "validate_state_path_components()" in script
    assert 'export KAIA_STATE_DIR="$STATE_DIR"' in script
    assert "state path component must be root-owned and not group/world-writable" in script
    validate = script.index("validate_state_path_components()")
    mkdir = script.index('mkdir -p "$STATE_DIR"')
    chown = script.index('chown root:kaiacord "$STATE_DIR"')
    assert validate < mkdir < chown


def test_baseline_writer_rejects_untrusted_existing_baseline_before_diff_or_replace():
    script = open("scripts/kaia-baseline.sh", encoding="utf-8").read()

    symlink_guard = script.index('if [ -L "$BASELINE" ]; then')
    existing_check = script.index('elif [ -e "$BASELINE" ]; then')
    previous_diff = script.index('if [ -f "$BASELINE" ]; then')
    atomic_replace = script.index('mv -f -- "$tmp" "$BASELINE"')

    assert symlink_guard < existing_check < previous_diff < atomic_replace
    assert "baseline_links=" in script
    assert "trusted baseline must be root-owned, private and single-link" in script


def test_deployment_and_timer_entry_points_are_protected():
    import re
    from pathlib import Path

    root = Path(config.WORKSPACE_DIR)
    watched = {Path(p) for p in td.TamperDetector().immutable_files}
    scripts = root / "scripts"
    required = {scripts / "kaia-deploy-verify.sh", root / "core/database_utils.py"}
    for source in [*scripts.glob("*.service"), scripts / "install_services.sh", scripts / "kaia-deploy-verify.sh"]:
        for line in source.read_text().splitlines():
            if not line.lstrip().startswith("#"):
                required.update(root / path for path in re.findall(r"(?:security|scripts)/[\w-]+\.(?:py|sh)\b", line))
    assert not required - watched


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    import security.db
    from security import policy_gate

    ledger = tmp_path / "ledger"
    db = tmp_path / "events.db"
    code = tmp_path / "security" / "control.py"
    code.parent.mkdir()
    code.write_text("original")
    monkeypatch.setattr(config, "SECURITY_DB_PATH", str(db))
    monkeypatch.setattr(config, "TRUSTED_BASELINE_PATH", str(tmp_path / "no-baseline"))
    monkeypatch.setattr(config, "WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "TAMPER_ENFORCE", True)
    monkeypatch.setenv("KAIA_PRIVILEGE_WATCH", "0")
    monkeypatch.setattr(td.control_health, "_registry", td.control_health.ControlHealth())
    security.db.initialize_db()
    detector = td.TamperDetector()
    detector.immutable_files = [str(code)]
    detector.append_only_files = [str(ledger)]
    detector.sqlite_append_only_files = [str(db)]
    detector.events, detector.lockdowns = [], []
    monkeypatch.setattr(policy_gate, "trigger_lockdown", detector.lockdowns.append)
    monkeypatch.setattr(td, "log_security_event", lambda **kw: detector.events.append(kw["event_type"]))
    monkeypatch.setattr(detector, "_run", lambda: None)
    detector.start()
    yield detector, ledger, db, code
    detector.stop()


@pytest.mark.parametrize("truncate", [True, False])
def test_append_only_history_grows_after_startup_and_never_learns_changes(runtime, truncate):
    from contextlib import closing

    detector, ledger, db, _ = runtime
    with closing(sqlite3.connect(db)) as conn:
        for i in range(2):
            with ledger.open("ab") as f:
                f.write(b'{"result":"approved"}\n')
            conn.execute("INSERT INTO security_events VALUES (?, 't','e','s','a','h','d','sid')", (str(i),))
            conn.commit()
            detector.check_integrity()
        assert detector.events == []
        trusted = detector._baselines.copy()
        original = ledger.read_bytes()
        ledger.write_bytes(original[:len(original)//2] if truncate else original.replace(b"approved", b"rejected"))
        conn.execute("DELETE FROM security_events WHERE rowid=2" if truncate
                     else "UPDATE security_events SET actor='other' WHERE rowid=2")
        conn.commit()
        detector.check_integrity()
        detector.check_integrity()
        assert detector.events == ["tamper_detected", "tamper_detected"]
        assert trusted == detector._baselines
        assert not detector.lockdowns


def test_transient_read_errors_do_not_lock_the_host(runtime, monkeypatch):
    import errno
    detector, _, _, code = runtime
    real = os.open
    failures = [1]

    def sometimes_unavailable(path, *args, **kwargs):
        if str(path) == str(code) and failures:
            failures.pop()
            raise OSError(errno.EMFILE, "temporary descriptor shortage")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", sometimes_unavailable)
    detector.check_integrity()
    assert detector.events == [] and not detector.lockdowns
    failures.extend([1, 1])
    detector.check_integrity()
    assert detector.events == ["tamper_unverifiable"] and not detector.lockdowns
    health = td.control_health.registry()
    status = health.snapshot()["controls"]["tamper_detection"]
    assert status["state"] == "degraded" and str(code) in status["detail"]
    detector.check_integrity()
    assert not detector.lockdowns
    assert health.snapshot()["controls"]["tamper_detection"]["detail"] == detector._normal_health[1]
    code.write_text("modified")
    detector.check_integrity()
    assert detector.events[-1] == "tamper_detected" and len(detector.lockdowns) == 1
    assert health.snapshot()["controls"]["tamper_detection"]["state"] == "failed"


def test_persistent_io_failure_escalates_once_and_recovers(runtime, monkeypatch):
    import errno
    detector, _, _, code = runtime
    real = os.open

    def unreadable(path, *args, **kwargs):
        if str(path) == str(code):
            raise OSError(errno.EIO, "read failure")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "open", unreadable)
        for _ in range(4):
            detector.check_integrity()
        assert detector.events == ["tamper_unverifiable", "tamper_detected"]
        assert len(detector.lockdowns) == 1
    detector.check_integrity()
    assert not detector._fired


@pytest.mark.parametrize("replacement", ["deleted", "symlink", "fifo"])
def test_protected_file_disappearance_still_acts_immediately(runtime, replacement):
    detector, _, _, code = runtime
    code.unlink()
    if replacement == "symlink":
        other = code.with_suffix(".other")
        other.write_text("original")
        code.symlink_to(other)
    elif replacement == "fifo":
        os.mkfifo(code)
    detector.check_integrity()
    assert detector.events == ["tamper_detected"] and len(detector.lockdowns) == 1


def test_every_module_the_gate_loads_is_protected(tmp_path):
    """The gate runs as root: a file it imports but does not watch is a way in."""
    root = Path(td.__file__).resolve().parent.parent
    code = (
        "import json, sys\n"
        f"sys.path[:0] = [{str(root)!r}, {str(root / 'core')!r}]\n"
        "import security.policy_gate, security.lan_sensors, security.ebpf_telemetry\n"
        "from security.tamper_detection import TamperDetector\n"
        "import os\n"
        f"loaded = {{os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)}}\n"
        f"ours = {{f for f in loaded if f.startswith({str(root) + os.sep!r}) and '/.venv/' not in f}}\n"
        "print(json.dumps(sorted(ours - {os.path.realpath(p) for p in TamperDetector().immutable_files})))\n"
    )
    env = dict(os.environ, KAIA_STATE_DIR=str(tmp_path), KAIA_CAPABILITY_TOKEN_SECRET="test", PYTHON_DOTENV_DISABLED="1")
    out = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.splitlines()[-1]) == []
