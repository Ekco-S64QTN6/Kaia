#!/usr/bin/env python3
"""Start Kaia's history fresh, archiving (never deleting) what came before.

For the move from testing to real use: the security event database and the
audit ledger hold test activity (decoy reads, deliberate privilege tests,
dashboard polls) that would otherwise sit in every count on the HUD. Both are
append-only and watched by tamper detection, so this is an operator action with
the Policy Gate stopped:

1. stop the gate;
2. refuse if Kaia has active IP blocks (boot replay rebuilds them from the
   ledger; unblock them first or keep the history);
3. stage a fresh event database with the used-token registry and an empty ledger;
4. archive the previous database, ledger and behaviour baselines under
   ``$STATE_DIR/archive/<UTC time>/`` (root only, 0700) and install the replacements;
5. start the gate (tamper detection baselines the new files at start).

Run as root:  sudo /usr/bin/python3 scripts/kaia_reset_history.py [--yes]
"""

import argparse
import importlib.util
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

STATE_DIR = "/var/lib/kaia"
HISTORY = ("security_events.db", "security_events.db-wal", "security_events.db-shm",
           "security_events.db-journal", "audit_ledger.json")
BASELINES = ("exec_baseline.json", "conn_baseline.json", "delete_rate_baseline.json", "kernel_baseline.json")
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS security_events (
        event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, type TEXT NOT NULL, source TEXT NOT NULL,
        actor TEXT NOT NULL, payload_hash TEXT, disposition TEXT NOT NULL, session_id TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS consumed_capability_tokens (
        token_fingerprint TEXT PRIMARY KEY, expires_at_epoch REAL NOT NULL, consumed_at_epoch REAL NOT NULL)""",
)


def active_blocks(ledger: str) -> list:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaia_restore_blocks.py")
    spec = importlib.util.spec_from_file_location("kaia_restore_blocks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.collect_blocks(ledger)


class RecoveryRequired(RuntimeError):
    """An interrupted file swap could not be undone. Keep the gate stopped."""


def _stage_history(state: Path, stage: Path, chown: bool) -> int:
    """Prepare both replacements before moving any originals."""
    db = state / "security_events.db"
    if db.exists():
        with closing(sqlite3.connect(db)) as old:
            if old.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("security events database is busy")

    kept = 0
    fresh = stage / db.name
    with closing(sqlite3.connect(fresh)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        for stmt in SCHEMA:
            conn.execute(stmt)
        if db.exists():
            conn.execute("ATTACH DATABASE ? AS old", (str(db),))
            # Legacy databases may predate the registry. If present, every
            # row must transfer successfully before the archive can proceed.
            registry = conn.execute(
                "SELECT 1 FROM old.sqlite_schema WHERE name='consumed_capability_tokens' COLLATE NOCASE"
            ).fetchone()
            if registry:
                kept = conn.execute("""
                    INSERT INTO consumed_capability_tokens
                    SELECT token_fingerprint, expires_at_epoch, consumed_at_epoch
                    FROM old.consumed_capability_tokens
                """).rowcount
        conn.commit()

    ledger = stage / "audit_ledger.json"
    ledger.touch(exist_ok=False)
    for path in (fresh, ledger):
        path.chmod(0o640)
        if chown:
            import grp
            os.chown(path, 0, grp.getgrnam("kaiacord").gr_gid)
    return kept


def reset(state_dir: str, now: float = None, chown=True) -> dict:
    """Archive history and create fresh files. The gate must be stopped."""
    state = Path(state_dir)
    for name in HISTORY + BASELINES:
        path = state / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            raise RuntimeError(f"refusing a symlink in the state directory: {path}")
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RuntimeError(f"expected a single-link regular file: {path}")

    # Another block may have been approved during the confirmation prompt.
    if active_blocks(str(state / "audit_ledger.json")):
        raise RuntimeError("refusing to reset history with active IP blocks")

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(time.time() if now is None else now))
    archive = state / "archive" / stamp
    archive.parent.mkdir(mode=0o700, exist_ok=True)
    parent = archive.parent.lstat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid() or parent.st_mode & 0o022:
        raise RuntimeError(f"unsafe archive directory: {archive.parent}")

    moved = []
    with tempfile.TemporaryDirectory(dir=state, prefix=".reset-") as tmp:
        stage = Path(tmp)
        kept = _stage_history(state, stage, chown)
        archive.mkdir(mode=0o700)
        try:
            for name in HISTORY + BASELINES:
                if (state / name).exists():
                    os.rename(state / name, archive / name)
                    moved.append(name)
            for name in ("security_events.db", "audit_ledger.json"):
                os.rename(stage / name, state / name)
        except BaseException:
            try:
                # Use the files on disk even if interrupted between a rename
                # and updating the in-memory list.
                for name in ("security_events.db", "audit_ledger.json"):
                    if not (stage / name).exists():
                        os.replace(state / name, stage / name)
                for original in archive.iterdir():
                    os.replace(original, state / original.name)
                archive.rmdir()
            except OSError as exc:
                raise RecoveryRequired(f"restore history from {archive} before starting the gate: {exc}") from exc
            raise
    return {"archive": str(archive), "moved": moved, "tokens_kept": kept}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args(argv)
    if os.geteuid() != 0:
        print("run as root: sudo /usr/bin/python3 scripts/kaia_reset_history.py", file=sys.stderr)
        return 1
    real = os.path.realpath(STATE_DIR)
    st = os.stat(real)
    if real != STATE_DIR or st.st_uid != 0 or st.st_mode & 0o022:
        print(f"refusing: {STATE_DIR} must be a canonical root-owned directory, not group/world-writable",
              file=sys.stderr)
        return 1
    blocks = active_blocks(os.path.join(STATE_DIR, "audit_ledger.json"))
    if blocks:
        print("Kaia has active IP blocks, which boot replay rebuilds from the ledger:")
        for b in blocks:
            print(f"  {b['target_ip']} {b['protocol']} {b['port'] or ''}")
        print("Keep the history or remove each exact rule with unblock <ip> [protocol/port].")
        return 1
    if not args.yes and input("Archive the event history and the ledger and start fresh? [y/N] ").strip().lower() != "y":
        print("nothing changed")
        return 1

    subprocess.run(["/usr/bin/systemctl", "stop", "kaia-policy-gate.service"], check=True)
    restart = True
    try:
        result = reset(STATE_DIR)
    except RecoveryRequired as exc:
        restart = False
        print(f"Gate left stopped. {exc}", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"History reset failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if restart:
            subprocess.run(["/usr/bin/systemctl", "start", "kaia-policy-gate.service"], check=True)
    print(f"archived {', '.join(result['moved'])}")
    print(f"  into {result['archive']} (root only)")
    print(f"kept {result['tokens_kept']} used-token records; the gate is running on fresh history")
    print("behaviour baselines restart their 7-day learning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
