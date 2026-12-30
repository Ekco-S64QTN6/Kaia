#!/usr/bin/env python3
"""Prove that blocking and noticing work, end to end, on the installed gate. Run as root:

    sudo /opt/kaia/scripts/kaia_drill.py

It asks the running Policy Gate to block 192.0.2.1 (an address reserved for
documentation, which nobody has), looks for the rules in the live firewall and
for the approval in the audit ledger, then has the block removed and looks
again. Both requests stay in the ledger and the event history, marked "drill".

Then it does two harmless things an intruder would also do, and waits for each
to appear in the event history: it runs a copy of /usr/bin/true from memory, and
it puts a comment-only file into /etc/profile.d (removed at once). The bait files
are never touched: only a person should ever set those off.

It also rehearses the lockdown (kaia-lockdown.sh --check), which changes nothing.

Exit: 0 everything held, 1 something did not (the line says what).
"""

import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security.readonly_db import read_only_db  # noqa: E402  (importable without core.config)

TARGET = "192.0.2.1"
SECRET_FILE = Path("/etc/kaia/secret.env")
STATE_FILE = Path("/etc/kaia/state.env")


def load_installed_settings() -> None:
    for path, name in ((SECRET_FILE, "KAIA_CAPABILITY_TOKEN_SECRET"), (STATE_FILE, "KAIA_STATE_DIR")):
        if os.environ.get(name) or not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                os.environ[name] = value.strip().strip("\"'")


def rules() -> set:
    """This drill's own rules in the live firewall."""
    out = subprocess.run(["/usr/bin/nft", "-n", "list", "table", "inet", "kaia_block"],
                         capture_output=True, text=True, timeout=10)
    if out.returncode and "No such file" not in out.stderr:
        raise RuntimeError(f"cannot read the firewall: {out.stderr.strip()}")
    return {line.strip() for line in out.stdout.splitlines() if TARGET in line.split()}


def approved_in_ledger(path, action: str, after: int) -> bool:
    with open(path, encoding="utf-8", errors="replace") as ledger:
        ledger.seek(after)
        for line in ledger:
            try:
                row = json.loads(line.strip().rstrip(","))
                request = row["request"]
                if row["result"] == "approved" and (request["action"], request["target_ip"]) == (action, TARGET):
                    return True
            except (ValueError, KeyError, TypeError):
                continue
    return False


def drill(ask, ledger) -> list:
    """(what, held?) for each step. The block is removed whatever happens."""
    results = []
    start = os.path.getsize(ledger)
    if rules():
        return [(f"no rule for {TARGET} to begin with", False)]
    try:
        reply = ask("block_ip")
        results.append((f"the gate blocks {TARGET}" + ("" if reply.get("status") == "success" else f": {reply}"),
                        reply.get("status") == "success"))
        results.append(("the firewall drops it both ways",
                        rules() == {f"ip saddr {TARGET} drop", f"ip daddr {TARGET} drop"}))
        results.append(("the ledger has the approval", approved_in_ledger(ledger, "block_ip", start)))
    finally:
        reply = ask("unblock_ip")
    results.append(("the gate removes it", reply.get("status") == "success"))
    results.append(("the firewall is as before", not rules()))
    results.append(("the ledger has the removal", approved_in_ledger(ledger, "unblock_ip", start)))
    return results


PROFILE_FILE = Path("/etc/profile.d/kaia-drill.sh")


def _newest_event(database) -> int:
    with read_only_db(database) as conn:
        return conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM security_events").fetchone()[0]


def _wait_for(database, after: int, kind: str, text: str, seconds: float) -> bool:
    """Whether an event of that type, naming ``text``, was recorded after row ``after``."""
    until = time.monotonic() + seconds
    while True:
        with read_only_db(database) as conn:
            rows = conn.execute("SELECT actor, payload_hash FROM security_events WHERE rowid > ? AND type = ?",
                                (after, kind)).fetchall()
        if any(text in f"{actor} {detail}" for actor, detail in rows):
            return True
        if time.monotonic() >= until:
            return False
        time.sleep(1)


def run_from_memory(name: str) -> None:
    """Start a program that has no file: a copy of /usr/bin/true in a memfd."""
    memory = os.memfd_create(name)
    with open("/usr/bin/true", "rb") as source, os.fdopen(memory, "wb", closefd=False) as copy:
        copy.write(source.read())
    try:
        subprocess.run([f"/proc/self/fd/{memory}"], pass_fds=[memory], timeout=10, check=True)
    finally:
        os.close(memory)


def detection(database, profile_file=PROFILE_FILE, wait=100.0) -> list:
    """(what, held?) for the two things the gate has to notice by itself."""
    after, name = _newest_event(database), f"kaia-drill-{secrets.token_hex(4)}"
    run_from_memory(name)
    results = [("a program run from memory is noticed", _wait_for(database, after, "exec_fileless", name, 15.0))]
    if profile_file.exists() or profile_file.is_symlink():
        return results + [(f"{profile_file} is not there to begin with", False)]
    try:
        profile_file.write_text("# Kaia's drill: this file does nothing and is removed again.\n", encoding="utf-8")
        results.append(("a new start-up file is noticed",
                        _wait_for(database, after, "persistence_changed", profile_file.name, wait)))
    finally:
        profile_file.unlink(missing_ok=True)
    return results


def rehearse_lockdown() -> list:
    out = subprocess.run([str(ROOT / "scripts" / "kaia-lockdown.sh"), "--check"], capture_output=True, text=True, timeout=30)
    problems = [line for line in out.stdout.splitlines() if line.startswith("FAILED")]
    return [("a lockdown would work" + (f": {'; '.join(problems) or out.stderr.strip()[:200]}" if out.returncode else ""),
             out.returncode == 0)]


def main() -> int:
    if os.geteuid() != 0:
        print("Run it as root: it reads the firewall and the signing secret.")
        return 1
    load_installed_settings()
    sys.path[:0] = [str(ROOT), str(ROOT / "core")]
    import config
    from core.gate_client import request_gate
    from security.policy_gate import generate_capability_token

    def ask(action):
        return request_gate(action, {"target_ip": TARGET, "protocol": "all", "port": None, "session_id": "drill",
                                     "justification": "drill: proving that blocks work"},
                            generate_capability_token(action, TARGET), timeout=10.0)
    results = drill(ask, config.AUDIT_LOG_PATH)
    results += rehearse_lockdown()
    print("  now two harmless things the gate has to notice (up to two minutes) ...", flush=True)
    results += detection(config.SECURITY_DB_PATH)
    for what, held in results:
        print(f"  {'ok    ' if held else 'FAILED'} {what}")
    return 0 if results and all(held for _, held in results) else 1


if __name__ == "__main__":
    sys.exit(main())
