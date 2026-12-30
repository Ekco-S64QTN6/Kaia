"""Behavioural baseline for executables: what has this host run before?

An intruder's tooling is usually a binary this host has never executed, often
from a writable location. The baseline learns every path that really ran for
LEARNING_SECONDS (silently), then reports:

* ``exec_unusual_location`` (high): a first-seen executable under /tmp, /var/tmp,
  /dev/shm, /run/user, a home directory, or somewhere that cannot be placed;
* ``exec_unusual_more`` (low): the next ones from the same folder below /tmp or
  /var/tmp within a day. A build or a test run is one alarm, not one per program;
* ``exec_first_seen`` (low): any other first-seen executable (a new package
  binary, typically).

Each path is reported once and then joins the baseline. Reports are rate-capped
so a burst cannot flood the event database. State persists in
``$STATE_DIR/exec_baseline.json`` so a restart does not restart learning. A
change in what is observed raises ``STATE_VERSION``, and only that restarts it.
Alert-only (axiom 5). Importable without ``core.config``.
"""

from __future__ import annotations

import json
import logging
import re
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

FILE_NAME = "exec_baseline.json"
LEARNING_SECONDS = 7 * 86400
MAX_KNOWN = 50_000
MAX_REPORTS_PER_MINUTE = 30
PERSIST_INTERVAL = 60.0
UNUSUAL_PREFIXES = ("/tmp/", "/var/tmp/", "/dev/shm/", "/run/user/", "/home/", "/root/")
EVENT_FIRST_SEEN = "exec_first_seen"
EVENT_UNUSUAL = "exec_unusual_location"
EVENT_UNUSUAL_MORE = "exec_unusual_more"
# Folders below these count as one place of work. /dev/shm and /run/user do not:
# hardly anything has a reason to run from there, so each program there is loud.
WORK_FOLDER_ROOTS = ("/tmp/", "/var/tmp/")
FOLDER_QUIET_SECONDS = 86400


# Build tools (makepkg, pip, configure scripts) run executables from randomly
# named temporary directories. Collapse random-looking components so a build
# pattern is learned once instead of alerting on every build.
_RANDOM_COMPONENT = re.compile(r"(?=.*\d)[A-Za-z0-9_.+-]{6,}|tmp[A-Za-z0-9_]{4,}|[A-Za-z0-9]{8,}")
# Self-updating tools install each release as a file named after its version.
_VERSION_NAME = re.compile(r"\d+(\.\d+)+")


def baseline_key(path: str) -> str:
    """The path as the baseline remembers it."""
    if not path.startswith(UNUSUAL_PREFIXES):
        return path
    parts = path.split("/")
    # Keep the leading prefix (e.g. /home/<user>) and the final executable name.
    head = 3 if path.startswith(("/home/", "/run/user/")) else 2
    middle = ["*" if _RANDOM_COMPONENT.fullmatch(c) else c for c in parts[head:-1]]
    name = "<version>" if _VERSION_NAME.fullmatch(parts[-1]) else parts[-1]
    return "/".join(parts[:head] + middle + [name])


def classify(path: str) -> str:
    # The probe's path is absolute; one that is not could not be placed, and one
    # with an escaped byte in it is a name made to look like another.
    if not path.startswith("/") or "/../" in path or "\\x" in path or path.startswith(UNUSUAL_PREFIXES):
        return EVENT_UNUSUAL
    return EVENT_FIRST_SEEN


def work_folder(path: str) -> Optional[str]:
    """The folder directly below /tmp or /var/tmp a program ran from; None for a loose file.

    The exact name, not the collapsed one of ``baseline_key``: a randomly named
    folder must never be covered by the alarm of another one.
    """
    if "/../" in path or "/./" in path or "//" in path or "\\x" in path:
        return None                       # a path that is not what it looks like stays loud
    for root in WORK_FOLDER_ROOTS:
        if path.startswith(root):
            name, inside, _ = path[len(root):].partition("/")
            return root + name if inside and name else None
    return None


class ExecBaseline:
    """First-seen executables. Subclasses change what is remembered and how it is judged."""

    SOURCE = "exec_baseline"
    # 3: exact, absolute paths. Version 2 learned what was left of a path after the
    # characters the display does not allow, and "./run" as if it were one program.
    # Version 1 also learned every failed attempt.
    STATE_VERSION = 3

    def key(self, path: str) -> str:
        return baseline_key(path)

    def judge(self, path: str) -> str:
        return classify(path)

    def always_reported(self, path: str) -> bool:
        """Whether a first sighting is reported even while everything else is still being learned."""
        return False

    def __init__(self, state_path: Optional[str], log_event=None, clock=time.time,
                 learning_seconds: float = LEARNING_SECONDS):
        self.state_path = state_path
        self._log_event = log_event
        self._clock = clock
        self.learning_seconds = learning_seconds
        self._lock = threading.Lock()
        self.known = set()
        self.started_at = clock()
        self._dirty = False
        self._last_persist = 0.0
        self._window = (0.0, 0)
        self._quiet_window = (0.0, 0)
        self._folders = {}                # work folder -> when its alarm was given; a restart forgets it
        self.suppressed = 0
        self.reported_today = 0
        self.full = False
        self._load()

    # --- persistence ---
    def _load(self) -> None:
        if not self.state_path:
            return
        try:
            fd = os.open(self.state_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            with os.fdopen(fd, "r", encoding="utf-8") as f:
                doc = json.loads(f.read(16 * 1024 * 1024))
            if doc.get("version", 1) != self.STATE_VERSION:
                logger.warning("%s was learned by an older probe; learning starts again", self.state_path)
                return
            started = doc.get("started_at")
            known = doc.get("known")
            if isinstance(started, (int, float)) and not isinstance(started, bool) and isinstance(known, list):
                self.started_at = float(started)
                self.known = {p for p in known if isinstance(p, str)}
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning("Exec baseline %s unreadable (%s); learning starts again", self.state_path, e)

    def persist(self, force: bool = False) -> None:
        if not self.state_path:
            return
        now = self._clock()
        with self._lock:
            if not (self._dirty or force) or (not force and now - self._last_persist < PERSIST_INTERVAL):
                return
            doc = {"version": self.STATE_VERSION, "started_at": self.started_at, "known": sorted(self.known)}
            self._dirty, self._last_persist = False, now
        from security.control_health import write_snapshot  # atomic, no-follow, 0640
        try:
            write_snapshot(self.state_path, doc, max_bytes=16 * 1024 * 1024)
        except Exception as e:
            logger.error("Could not persist exec baseline: %s", e)

    # --- observation ---
    @property
    def learning(self) -> bool:
        return self._clock() - self.started_at < self.learning_seconds

    def observe(self, path: str, comm: str = "", pid: int = 0, parent: str = "") -> Optional[str]:
        """Record one exec; returns the event type reported, if any."""
        if not path:
            return None
        key = self.key(path)
        with self._lock:
            if key in self.known:
                return None
            if len(self.known) >= MAX_KNOWN:
                self.full = True
                return None
            if self._clock() - self.started_at < self.learning_seconds and not self.always_reported(path):
                self.known.add(key)
                self._dirty = True
                return None
            event_type = self.judge(path)
            now = self._clock()
            folder = work_folder(path) if event_type == EVENT_UNUSUAL else None
            if folder is not None and 0 <= now - self._folders.get(folder, float("-inf")) < FOLDER_QUIET_SECONDS:
                event_type = EVENT_UNUSUAL_MORE
            # Counted apart, so that a busy folder cannot use up the room for a real alarm.
            window = "_quiet_window" if event_type == EVENT_UNUSUAL_MORE else "_window"
            start, count = getattr(self, window)
            if now - start >= 60:
                start, count = now, 0
            if count >= MAX_REPORTS_PER_MINUTE:
                # Not learned: a suppressed first-seen must still be reported the
                # next time it appears. Learning it here let a burst of 30 novel
                # paths a minute hide whatever ran after them, for good.
                self.suppressed += 1
                setattr(self, window, (start, count))
                return None
            self.known.add(key)
            self._dirty = True
            setattr(self, window, (start, count + 1))
            self.reported_today += 1
            if folder is not None and event_type == EVENT_UNUSUAL:
                self._folders = {name: at for name, at in self._folders.items()
                                 if 0 <= now - at < FOLDER_QUIET_SECONDS}
                self._folders[folder] = now
        actor = f"{comm} (PID {pid}, started by {parent})" if parent else f"{comm} (PID {pid})"
        if event_type in WARN_EVENTS:
            logger.warning("First-seen %s: %s (%s)", event_type, path, actor)
        log = self._log_event
        if log is None:
            from security.db import log_security_event as log
        try:
            log(event_type=event_type, source=self.SOURCE, actor=actor[:200],
                payload_hash=path[:300], disposition="observed", session_id="system_protection")
        except Exception as e:
            logger.error("Could not record %s: %s", event_type, e)
            if folder is not None and event_type == EVENT_UNUSUAL:
                with self._lock:
                    self._folders.pop(folder, None)      # nobody was told, so the next one is loud
        return event_type

    NOUN = "executables"

    def health(self) -> tuple:
        if self.full or len(self.known) >= MAX_KNOWN:
            # Nothing new can be learned or reported: say so instead of "active".
            return "degraded", (f"baseline full ({MAX_KNOWN} {self.NOUN}): first-seen detection is off; "
                                "archive it with scripts/kaia_reset_history.py")
        if self.learning:
            left = self.learning_seconds - (self._clock() - self.started_at)
            return "active", f"learning: {len(self.known)} {self.NOUN}, {int(left // 3600)} h left"
        detail = f"{len(self.known)} known {self.NOUN}; {self.reported_today} first-seen reported"
        if self.suppressed:
            detail += f"; {self.suppressed} suppressed by the rate cap"
        return "active", detail


# --- outbound connections ---------------------------------------------------
CONN_FILE_NAME = "conn_baseline.json"
EVENT_NET_FIRST_SEEN = "net_first_seen"
EVENT_NET_SHELL = "net_shell_first_seen"
# A shell or general-purpose interpreter opening a never-seen outbound port is
# the shape of a reverse shell or of a dropped script phoning home.
SHELL_LIKE = re.compile(r"(ba|da|z|fi|k|c|tc)?sh|nc|ncat|netcat|socat|telnet|perl.*|python[0-9.]*|php[0-9.]*|ruby.*|node|lua.*|awk|gawk")


class ConnBaseline(ExecBaseline):
    """First-seen (program, destination port) pairs for outbound TCP.

    Observed as "program|port|address": the address is reported but not learned,
    so an API behind changing addresses does not alert on every rotation. The
    program is the name of the executed file, not the comm a thread gave itself.
    Digits are collapsed in what is remembered ("python3.14" -> "python#.#"), so
    an upgrade does not make every port of a program new again.
    """

    SOURCE = "conn_baseline"
    NOUN = "program/port pairs"
    # 3: exact program names (a name with an odd character used to be learned as the
    # name without it). 2: real ports and program names. Version 1 read the
    # destination before the kernel had filled it in.
    STATE_VERSION = 3

    @staticmethod
    def describe(program: str, address: str, port: int) -> str:
        return f"{program}|{int(port)}|{address}"

    def key(self, observed: str) -> str:
        program, port, _ = observed.split("|", 2)
        return f"{re.sub(r'[0-9]+', '#', program)}:{port}"

    def judge(self, observed: str) -> str:
        program = observed.split("|", 1)[0]
        return EVENT_NET_SHELL if SHELL_LIKE.fullmatch(program) else EVENT_NET_FIRST_SEEN


# --- kernel code, io_uring and listening ports --------------------------------
KERNEL_FILE_NAME = "kernel_baseline.json"
EVENT_MODULE_FOREIGN = "kernel_module_foreign"
EVENT_MODULE = "kernel_module_first_seen"
EVENT_BPF = "bpf_program_first_seen"
EVENT_IO_URING = "io_uring_first_seen"
EVENT_LISTEN_SHELL = "listen_shell_first_seen"
EVENT_LISTEN = "listen_first_seen"
# struct module.taints: loaded by force, built outside the kernel tree, unsigned.
MODULE_FOREIGN = (1 << 1) | (1 << 12) | (1 << 13)
FIRST_DYNAMIC_PORT = 32768
WARN_EVENTS = (EVENT_UNUSUAL, EVENT_NET_SHELL, EVENT_MODULE_FOREIGN, EVENT_BPF, EVENT_LISTEN_SHELL)


class KernelBaseline(ExecBaseline):
    """First-seen kernel modules, programs that load BPF or use io_uring, and listeners.

    Observed as "module|name|taints", "bpf|program|type", "io_uring|program|" and
    "listen|program|port|address". A rootkit has to do one of the first two; the
    third hides file work from syscall probes (this module's included); the last
    is a door. All of them are rare on a desktop and the same few programs do them
    every day. A module from outside the kernel package is reported even during
    learning, unless it was already loaded when the gate first ran.
    """

    SOURCE = "kernel_baseline"
    NOUN = "kernel and listener facts"
    STATE_VERSION = 1

    def key(self, observed: str) -> str:
        kind, name, rest = observed.split("|", 2)
        if kind == "module":
            return f"module|{name}"
        name = re.sub(r"[0-9]+", "#", name)
        if kind == "listen":
            port = int(rest.split("|", 1)[0])
            return f"listen|{name}|{port if port < FIRST_DYNAMIC_PORT else 'dynamic'}"
        return f"{kind}|{name}"

    def judge(self, observed: str) -> str:
        kind, name, rest = observed.split("|", 2)
        if kind == "module":
            return EVENT_MODULE_FOREIGN if int(rest, 0) & MODULE_FOREIGN else EVENT_MODULE
        if kind == "listen":
            return EVENT_LISTEN_SHELL if SHELL_LIKE.fullmatch(name) else EVENT_LISTEN
        return EVENT_BPF if kind == "bpf" else EVENT_IO_URING

    def always_reported(self, observed: str) -> bool:
        return self.judge(observed) == EVENT_MODULE_FOREIGN

    def know_modules(self, names) -> None:
        """What is loaded when the history begins is this host's normal state."""
        if self.known:
            return
        with self._lock:
            self.known.update(f"module|{name}" for name in names)
            self._dirty = True


class RareAlerts:
    """Things with no learning period: each is reported, once per ``repeat`` seconds per key."""

    MAX_KEYS = 2000

    def __init__(self, log_event=None, clock=time.time, repeat: float = 86400.0, source: str = "ebpf_telemetry"):
        self._log_event, self._clock, self.repeat, self.source = log_event, clock, repeat, source
        self._lock = threading.Lock()
        self._told = {}
        self._window = (0.0, 0)
        self.suppressed = 0

    def report(self, event_type: str, key: str, actor: str, detail: str) -> bool:
        now = self._clock()
        with self._lock:
            told = self._told.get((event_type, key))
            if told is not None and now - told < self.repeat:
                return False
            start, count = self._window
            if now - start >= 60:
                start, count = now, 0
            if count >= MAX_REPORTS_PER_MINUTE:
                self.suppressed += 1          # not marked as told: it is reported when it comes again
                self._window = (start, count)
                return False
            self._window = (start, count + 1)
            self._told.pop((event_type, key), None)
            self._told[(event_type, key)] = now
            while len(self._told) > self.MAX_KEYS:
                self._told.pop(next(iter(self._told)))
        logger.warning("%s: %s: %s", event_type, actor, detail)
        log = self._log_event
        if log is None:
            from security.db import log_security_event as log
        try:
            log(event_type=event_type, source=self.source, actor=actor[:200], payload_hash=detail[:300],
                disposition="observed", session_id="system_protection")
        except Exception as e:
            logger.error("Could not record %s: %s", event_type, e)
        return True


# --- file deletion rates -----------------------------------------------------
DELETE_FILE_NAME = "delete_rate_baseline.json"
EVENT_MASS_DELETION = "mass_deletion"
DELETE_WINDOW = 10.0          # seconds per counting window
DELETE_FLOOR = 1000           # never alert below this many deletions per window
DELETE_FACTOR = 10            # ... nor below this multiple of the learned peak
DELETE_REPORT_COOLDOWN = 600  # per program


class DeletionRateBaseline:
    """Per-program peak deletion rate; a burst far above it is a wiper's shape.

    Learns each program's highest deletions-per-window for LEARNING_SECONDS,
    then reports ``mass_deletion`` (high) once per program per cooldown when a
    window reaches max(DELETE_FLOOR, DELETE_FACTOR x learned peak). A reported
    burst then becomes the program's peak, as every other baseline learns what it
    has reported: a nightly rsync is news once, not every night. Counts come from
    unlink and unlinkat *attempts* (sys_enter), which is what a wiper issues.
    Alert-only.
    """

    # 2: counted by program, unlink() included. Version 1 kept the peaks of thread
    # names ("pool-12", "BunPool10"), which no program is called now, and never
    # saw a program that deletes with unlink().
    STATE_VERSION = 2

    def __init__(self, state_path: Optional[str], log_event=None, clock=time.time,
                 learning_seconds: float = LEARNING_SECONDS):
        self.state_path = state_path
        self._log_event = log_event
        self._clock = clock
        self.learning_seconds = learning_seconds
        self._lock = threading.Lock()
        self.peaks = {}             # comm -> highest count in one window
        self.started_at = clock()
        self._windows = {}          # comm -> (window start, count)
        self._last_report = {}
        self._reported_window = {}  # comm -> start of the window that was reported
        self._dirty = False
        self.reported = 0
        self._load()

    def _load(self) -> None:
        if not self.state_path:
            return
        try:
            fd = os.open(self.state_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            with os.fdopen(fd, "r", encoding="utf-8") as f:
                doc = json.loads(f.read(4 * 1024 * 1024))
            if doc.get("version", 1) != self.STATE_VERSION:
                logger.warning("%s was learned by an older probe; learning starts again", self.state_path)
                return
            if isinstance(doc.get("started_at"), (int, float)) and isinstance(doc.get("peaks"), dict):
                self.started_at = float(doc["started_at"])
                self.peaks = {k: int(v) for k, v in doc["peaks"].items()
                              if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)}
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning("Deletion-rate baseline %s unreadable (%s); learning starts again", self.state_path, e)

    def persist(self, force: bool = False) -> None:
        if not self.state_path or not (self._dirty or force):
            return
        from security.control_health import write_snapshot
        with self._lock:
            doc = {"version": self.STATE_VERSION, "started_at": self.started_at, "peaks": dict(self.peaks)}
            self._dirty = False
        try:
            write_snapshot(self.state_path, doc, max_bytes=4 * 1024 * 1024)
        except Exception as e:
            logger.error("Could not persist deletion-rate baseline: %s", e)

    @property
    def learning(self) -> bool:
        return self._clock() - self.started_at < self.learning_seconds

    def _learn_peak(self, comm: str, count: int) -> None:
        if count > self.peaks.get(comm, 0) and (comm in self.peaks or len(self.peaks) < MAX_KNOWN):
            self.peaks[comm] = count
            self._dirty = True

    def observe(self, comm: str, pid: int = 0, path: str = "") -> Optional[str]:
        now = self._clock()
        with self._lock:
            start, count = self._windows.get(comm, (now, 0))
            if now - start >= DELETE_WINDOW:
                start, count = now, 0
            count += 1
            self._windows[comm] = (start, count)
            if len(self._windows) > 4096:
                self._windows = {c: w for c, w in self._windows.items() if now - w[0] < DELETE_WINDOW}
            learning = now - self.started_at < self.learning_seconds
            peak = self.peaks.get(comm, 0)
            if learning:
                self._learn_peak(comm, count)
                return None
            if self._reported_window.get(comm) == start:
                # The rest of a burst already reported: only its size is news.
                self._learn_peak(comm, count)
                return None
            threshold = max(DELETE_FLOOR, DELETE_FACTOR * peak)
            if count != threshold:          # report on crossing, not on every later deletion
                return None
            if now - self._last_report.get(comm, -1e18) < DELETE_REPORT_COOLDOWN:
                return None
            self._last_report[comm] = now
            self._reported_window[comm] = start
            self._learn_peak(comm, count)
            self.reported += 1
        detail = (f"{count} deletions in {int(DELETE_WINDOW)} s (learned peak {peak}); "
                  f"latest: {path[:150]}")
        logger.warning("Mass deletion by %s (PID %d): %s", comm, pid, detail)
        log = self._log_event
        if log is None:
            from security.db import log_security_event as log
        try:
            log(event_type=EVENT_MASS_DELETION, source="delete_rate_baseline", actor=f"{comm} (PID {pid})"[:200],
                payload_hash=detail[:300], disposition="observed", session_id="system_protection")
        except Exception as e:
            logger.error("Could not record mass_deletion: %s", e)
        return EVENT_MASS_DELETION

    def health(self) -> tuple:
        if self.learning:
            left = self.learning_seconds - (self._clock() - self.started_at)
            return "active", f"learning: {len(self.peaks)} programs, {int(left // 3600)} h left"
        return "active", f"{len(self.peaks)} programs with learned deletion peaks; {self.reported} bursts reported"
