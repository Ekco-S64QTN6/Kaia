#!/usr/bin/env python3
"""Desktop notifications for what Kaia finds.

Runs in the owner's session (kaia-notify.service, a systemd *user* unit), reads
the published control health and the event database, and shows:

* each critical event, at once;
* high events, gathered into one notification an hour at most;
* a security control that failed, went stale, or recovered, and a silent gate;
* once a day, a line saying what the last 24 hours held, so that silence
  means "nothing happened" and not "nothing works".

It has no privileges, opens no network connection and changes nothing: the
owner is in group kaiacord, which may read these files.

Settings (environment): KAIA_NOTIFY_HIGH=0 drops the hourly notification,
KAIA_NOTIFY_DAILY=0 the daily one.

    kaia_notify.py [--state-dir DIR] [--once] [--test]
"""

import argparse
import html
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

DEPLOY_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if DEPLOY_ROOT not in sys.path:
    sys.path.insert(0, DEPLOY_ROOT)

from security import alert_levels, control_health  # noqa: E402  (importable without core.config)
from security.readonly_db import read_only_db  # noqa: E402

POLL_SECONDS = 5.0
BATCH = 500
HIGH_INTERVAL = 3600.0
DAILY_HOUR = 12
MAX_PER_MINUTE = 6          # past this, one notification says how many more
GRACE_SECONDS = 120.0       # a gate being updated is silent for a while
BAD = ("failed", "stale")


def send(title: str, body: str, urgent: bool) -> bool:
    """Show one notification. Event text comes from intruders: no markup, no options."""
    command = ["/usr/bin/notify-send", "--app-name=Kaia", f"--urgency={'critical' if urgent else 'normal'}",
               f"--icon={'security-low' if urgent else 'security-high'}", "--", title, html.escape(body, quote=False)]
    try:
        return subprocess.run(command, timeout=10, capture_output=True).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Notifier:
    def __init__(self, state_dir, memory_path, send=send, clock=time.time, high=True, daily=True):
        self.db = Path(state_dir) / "security_events.db"
        self.health = Path(state_dir) / control_health.FILE_NAME
        self.memory_path = Path(memory_path)
        self._send, self._clock, self.high, self.daily = send, clock, high, daily
        self._sent = []
        self._held_back = 0
        self._bad_since = {}
        self._told = set()                 # controls the owner has been told are down
        self.memory = self._load()

    # --- memory: what has been shown, so a restart repeats and loses nothing ---
    def _load(self) -> dict:
        try:
            memory = json.loads(self.memory_path.read_text(encoding="utf-8"))
            if isinstance(memory, dict) and type(memory.get("row")) is int:
                self._told = {c for c in memory.get("told", []) if isinstance(c, str)}
                return memory
        except (OSError, ValueError):
            pass
        return {}

    def _save(self) -> None:
        self.memory["told"] = sorted(self._told)
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.memory_path.parent, prefix=".notify-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.memory, f)
        os.replace(tmp, self.memory_path)

    # --- sending, bounded ---
    def notify(self, title: str, body: str, urgent: bool = False) -> bool:
        now = self._clock()
        self._sent = [t for t in self._sent if now - t < 60]
        if len(self._sent) >= MAX_PER_MINUTE:
            self._held_back += 1
            return True
        if self._held_back:
            body += f"\n(and {self._held_back} more notifications were held back)"
        if not self._send(title, body, urgent):
            return False
        self._held_back = 0
        self._sent.append(now)
        return True

    # --- events ---
    def _query(self, sql, args=()):
        with read_only_db(self.db, timeout=2.0) as conn:
            return conn.execute(sql, args).fetchall()

    def check_events(self) -> None:
        newest = self._query("SELECT COALESCE(MAX(rowid), 0) FROM security_events")[0][0]
        if "row" not in self.memory or newest < self.memory["row"]:
            self.memory["row"] = newest       # first run, or the history was archived
            self._save()
            return
        while self.memory["row"] < newest:
            rows = self._query("SELECT rowid, type, actor, payload_hash FROM security_events "
                               "WHERE rowid > ? ORDER BY rowid LIMIT ?", (self.memory["row"], BATCH))
            if not rows:
                break
            critical = {}
            waiting = Counter(self.memory.get("high", {}))
            for _, kind, actor, detail in rows:
                level, reason = alert_levels.level_of(kind)
                if level == "critical":
                    critical.setdefault((kind, reason), []).append((str(actor), str(detail or "")))
                elif level == "high":
                    waiting[str(kind)] += 1
            for (kind, reason), hits in critical.items():
                actor, detail = hits[-1]
                more = f"\n({len(hits)} times)" if len(hits) > 1 else ""
                if not self.notify(f"Kaia: {reason}", f"{actor}\n{detail}"[:400] + more, urgent=True):
                    return                    # no desktop yet: the same rows come again
            self.memory["row"], self.memory["high"] = rows[-1][0], dict(waiting)
            self._save()

    def check_high(self) -> None:
        waiting, now = self.memory.get("high") or {}, self._clock()
        if not waiting or now - self.memory.get("high_at", 0) < HIGH_INTERVAL:
            return
        lines = [f"{n} × {alert_levels.level_of(kind)[1]}" for kind, n in Counter(waiting).most_common(4)]
        if not self.high or self.notify(f"Kaia: {sum(waiting.values())} things worth a look", "\n".join(lines)):
            self.memory.update(high={}, high_at=now)
            self._save()

    # --- controls ---
    def check_controls(self) -> None:
        now = self._clock()
        report = control_health.load_and_evaluate(str(self.health), now=now)
        states = {c["name"]: (c["state"], c.get("detail", "")) for c in report["controls"]}
        if report.get("problem"):
            # Nothing is known about the others while the gate itself is silent.
            states = {"the Policy Gate": ("failed", report["problem"])}
        elif "the Policy Gate" in self._told:
            states["the Policy Gate"] = ("active", "")
        for name, (state, detail) in states.items():
            if state not in BAD:
                self._bad_since.pop(name, None)
                if name in self._told and self.notify(f"Kaia: {name} works again", detail):
                    self._told.discard(name)
                    self._save()
                continue
            since = self._bad_since.setdefault(name, now)
            if name not in self._told and now - since >= GRACE_SECONDS:
                if self.notify(f"Kaia: {name} is not working", detail, urgent=True):
                    self._told.add(name)
                    self._save()

    # --- the daily line ---
    def check_daily(self) -> None:
        now = datetime.fromtimestamp(self._clock())
        if not self.daily or now.hour < DAILY_HOUR or self.memory.get("daily") == now.date().isoformat():
            return
        since = (datetime.fromtimestamp(self._clock(), UTC) - timedelta(hours=24)).isoformat().replace("+00:00", "Z")
        counts = alert_levels.count_by_level(dict(self._query(
            "SELECT type, COUNT(*) FROM security_events WHERE timestamp >= ? GROUP BY type", (since,))))
        report = control_health.load_and_evaluate(str(self.health), now=self._clock())
        running = sum(c["state"] == "active" for c in report["controls"])
        loud = [f"{counts[level]} {level}" for level in ("critical", "high") if counts[level]]
        body = f"{', '.join(loud) or 'Nothing critical, nothing high'} in 24 hours. {running} controls running."
        if self.notify("Kaia: all quiet" if not loud else "Kaia: the last 24 hours", body):
            self.memory["daily"] = now.date().isoformat()
            self._save()

    def step(self) -> None:
        for check in (self.check_events, self.check_high, self.check_controls, self.check_daily):
            try:
                check()
                self.memory.pop(f"error:{check.__name__}", None)
            except Exception as e:
                # Said once per kind: the journal is where a broken notifier shows.
                if self.memory.get(f"error:{check.__name__}") != str(e):
                    self.memory[f"error:{check.__name__}"] = str(e)
                    print(f"<4>{check.__name__}: {e}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-dir", default=os.environ.get("KAIA_STATE_DIR", "/var/lib/kaia"))
    parser.add_argument("--memory", default=os.path.join(
        os.environ.get("STATE_DIRECTORY") or os.path.expanduser("~/.local/state/kaia"), "notify.json"))
    parser.add_argument("--once", action="store_true", help="look once and exit")
    parser.add_argument("--test", action="store_true", help="show one notification and exit")
    options = parser.parse_args(argv)
    if options.test:
        return 0 if send("Kaia: this is a test", "Alerts will look like this.", False) else 1
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    notifier = Notifier(options.state_dir, options.memory,
                        high=os.environ.get("KAIA_NOTIFY_HIGH", "1") != "0",
                        daily=os.environ.get("KAIA_NOTIFY_DAILY", "1") != "0")
    while True:
        notifier.step()
        if options.once:
            return 0
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
