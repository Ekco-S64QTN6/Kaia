"""Traces a kernel rootkit leaves, looked for from the outside. Alert-only.

A rootkit hides by changing the answers the kernel gives: it filters its process
out of the listing of ``/proc``, its module out of ``/proc/modules``. It rarely
changes every answer. Asked in two ways that must agree, the kernel gives it away:

* ``process_hidden`` (critical): ``/proc/<pid>`` can be opened but is not in the
  listing, or something is mounted over it;
* ``kernel_module_hidden`` (critical): a module in ``/sys/module`` that
  ``/proc/modules`` does not name, or the other way round;
* ``kernel_taint_unexplained`` (medium): the kernel remembers a foreign or forced
  module, and none that is loaded now accounts for it;
* ``bpf_object_pinned`` (high), ``rootkit_trace`` (critical): something new
  pinned under ``/sys/fs/bpf``, where BPF code stays when its loader has gone;
  critical when it has the names the June 2026 AUR rootkit used.

A clean answer proves little: a rootkit that knows these questions can answer
them. It does make the known ones, and careless new ones, visible. The programs
that load kernel code are watched by the telemetry (behaviour_baseline.KernelBaseline).
Standard library only; importable without ``core.config``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
import time
from typing import Iterable, List, Set

logger = logging.getLogger(__name__)

STATE_FILENAME = "kernel_watch.json"
INTERVAL = 60.0
SWEEP_INTERVAL = 3600.0
SWEEP_CHUNK = 4000
SWEEP_PAUSE = 0.02
MAX_PINS = 5000
BPF_FS = "/sys/fs/bpf"
# Maps of the eBPF rootkit in the June 2026 AUR packages.
ROOTKIT_PINS = re.compile(r"hidden_(?:pids?|names?|inodes?|ports?|files?)|hide_(?:pid|file|port)s?", re.I)
# /proc/sys/kernel/tainted bits (Documentation/admin-guide/tainted-kernels.rst)
# and the letter /proc/modules shows for a module that sets each.
TAINTS = ((1, "F", "loaded by force"), (12, "O", "built outside the kernel"), (13, "E", "unsigned"))


def listed_pids(proc: str = "/proc") -> Set[int]:
    return {int(name) for name in os.listdir(proc) if name.isdigit()}


def _is_process(pid: int, proc: str) -> bool:
    """Whether /proc/<pid> answers, as a process and not as a thread of another."""
    try:
        with open(f"{proc}/{pid}/status", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Tgid:"):
                    return int(line.split()[1]) == pid
    except (OSError, ValueError, IndexError):
        pass
    return False


def hidden_processes(candidates: Iterable[int], proc: str = "/proc", pause=None) -> List[tuple]:
    """[(pid, name)] of processes that answer when asked and are missing from the listing.

    A process can start or end between the two questions, so whoever is missing
    is asked again after a second listing: only one that was there the whole time
    and in neither listing is hidden.
    """
    listed = listed_pids(proc)
    suspects = []
    for n, pid in enumerate(candidates, 1):
        if pid not in listed and os.path.exists(f"{proc}/{pid}") and _is_process(pid, proc):
            suspects.append(pid)
        if pause is not None and n % SWEEP_CHUNK == 0:
            pause()
    if not suspects:
        return []
    time.sleep(0.05)
    listed = listed_pids(proc)
    found = []
    for pid in suspects:
        if pid not in listed and _is_process(pid, proc):
            try:
                with open(f"{proc}/{pid}/comm", encoding="utf-8", errors="replace") as f:
                    name = f.read(64).strip()
            except OSError:
                name = "?"
            found.append((pid, name))
    return found


def covered_processes(mountinfo: str = "/proc/1/mountinfo") -> List[int]:
    """PIDs whose /proc directory has something mounted over it."""
    with open(mountinfo, encoding="utf-8", errors="replace") as f:
        return sorted({int(m.group(1)) for m in re.finditer(r"^\S+ \S+ \S+ \S+ /proc/(\d+)[ /]", f.read(), re.M)})


def modules(proc: str = "/proc", sys_module: str = "/sys/module") -> tuple:
    """(names in /proc/modules, names of loadable modules in /sys/module, taint letters of the loaded ones)."""
    listed, letters = set(), set()
    with open(f"{proc}/modules", encoding="ascii", errors="replace") as f:
        for line in f:
            fields = line.split()
            if fields:
                listed.add(fields[0])
                if fields[-1].startswith("("):
                    letters.update(fields[-1].strip("()+-"))
    # Built-in code has a directory too; only a loadable module has an initstate.
    present = {name for name in os.listdir(sys_module) if os.path.exists(f"{sys_module}/{name}/initstate")}
    return listed, present, letters


def pins(root: str = BPF_FS) -> Set[str]:
    """Names below the BPF file system, relative to it. Empty when it is not mounted."""
    found: Set[str] = set()
    stack = [""]
    while stack and len(found) < MAX_PINS:
        directory = stack.pop()
        try:
            it = os.scandir(f"{root}/{directory}")
        except FileNotFoundError:
            continue
        with it:
            for entry in it:
                name = f"{directory}/{entry.name}".lstrip("/")
                if stat.S_ISDIR(entry.stat(follow_symlinks=False).st_mode):
                    stack.append(name)
                else:
                    found.add(name)
    return found


class KernelWatch:
    NAME = "kernel_watch"

    def __init__(self, state_path, recent_pids=None, log_event=None, clock=time.time, interval: float = INTERVAL,
                 proc: str = "/proc", sys_module: str = "/sys/module", bpf_fs: str = BPF_FS,
                 mountinfo: str = "/proc/1/mountinfo"):
        self.state_path = str(state_path)
        self._recent_pids = recent_pids or (lambda: [])
        self._log_event, self._clock, self.interval = log_event, clock, interval
        self.proc, self.sys_module, self.bpf_fs, self.mountinfo = proc, sys_module, bpf_fs, mountinfo
        self._stop = threading.Event()
        self._told = set()
        self._module_doubts = set()
        self._last_sweep = None
        self.problems = {}
        self.swept = 0
        self._pins = self._load()

    def _load(self):
        try:
            fd = os.open(self.state_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            with os.fdopen(fd, encoding="utf-8") as f:
                return set(json.loads(f.read(4 * 1024 * 1024))["pins"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Kernel watch: %s is unreadable (%s); starting again", self.state_path, e)
            return None

    def _save(self) -> None:
        from security.control_health import write_snapshot
        write_snapshot(self.state_path, {"pins": sorted(self._pins)}, max_bytes=4 * 1024 * 1024)

    def _tell(self, event_type: str, key, actor: str, detail: str) -> None:
        """Once per finding for as long as the gate runs."""
        if (event_type, key) in self._told:
            return
        logger.critical("%s: %s: %s", event_type, actor, detail)
        log = self._log_event
        if log is None:
            from security.db import log_security_event as log
        log(event_type=event_type, source="kernel_watch", actor=actor[:200], payload_hash=detail[:300],
            disposition="observed", session_id="system_protection")
        self._told.add((event_type, key))

    # --- the questions ---
    def check_processes(self) -> None:
        now = self._clock()
        if self._last_sweep is None or now - self._last_sweep >= SWEEP_INTERVAL:
            with open(f"{self.proc}/loadavg", encoding="ascii") as f:
                newest = int(f.read().split()[-1])
            top = max(newest, max(listed_pids(self.proc), default=1))
            candidates, self._last_sweep = range(1, top + 1), now
            self.swept = top
        else:
            candidates = list(dict.fromkeys(self._recent_pids()))
        for pid, name in hidden_processes(candidates, self.proc, pause=lambda: self._stop.wait(SWEEP_PAUSE)):
            self._tell("process_hidden", pid, f"{name} (PID {pid})", "it answers, but the list of processes leaves it out")
        for pid in covered_processes(self.mountinfo):
            self._tell("process_hidden", ("mount", pid), f"PID {pid}", f"something is mounted over /proc/{pid}")

    def check_modules(self) -> None:
        listed, present, letters = modules(self.proc, self.sys_module)
        doubts = {("only /sys/module names it", m) for m in present - listed}
        doubts |= {("only /proc/modules names it", m) for m in listed - present}
        # Loading takes a moment, in which the two disagree: twice in a row counts.
        for how, name in doubts & self._module_doubts:
            self._tell("kernel_module_hidden", name, name, how)
        self._module_doubts = doubts
        with open(f"{self.proc}/sys/kernel/tainted", encoding="ascii") as f:
            tainted = int(f.read())
        for bit, letter, meaning in TAINTS:
            if tainted & (1 << bit) and letter not in letters:
                self._tell("kernel_taint_unexplained", bit, "kernel",
                           f"a module {meaning} was loaded since the start of the computer and is not there now")

    def check_pins(self) -> None:
        now = pins(self.bpf_fs)
        for name in sorted(now):
            if ROOTKIT_PINS.search(name):
                self._tell("rootkit_trace", name, f"{self.bpf_fs}/{name}",
                           "a BPF map with the name the June 2026 AUR rootkit used")
        if self._pins is not None:
            for name in sorted(now - self._pins):
                if not ROOTKIT_PINS.search(name):
                    self._tell("bpf_object_pinned", name, f"{self.bpf_fs}/{name}",
                               "BPF code or data that stays in the kernel without the program that put it there")
        if self._pins is None or now - self._pins:
            self._pins = (self._pins or set()) | now
            self._save()

    # --- running ---
    def run_once(self) -> tuple:
        self.problems = {}
        for name, check in (("processes", self.check_processes), ("modules", self.check_modules), ("bpf", self.check_pins)):
            try:
                check()
            except Exception as e:
                self.problems[name] = str(e)
                logger.error("Kernel watch: cannot check %s: %s", name, e)
        return self.health()

    def health(self) -> tuple:
        if len(self.problems) == 3:
            return "failed", "cannot check anything: " + "; ".join(self.problems.values())
        if self.problems:
            return "degraded", "cannot check " + "; ".join(f"{k}: {v}" for k, v in sorted(self.problems.items()))
        findings = len(self._told)
        return "active", (f"no hidden process or module; {len(self._pins or ())} pinned BPF objects"
                          if not findings else f"{findings} findings, see the event history")

    def _run(self) -> None:
        from security import control_health
        while True:
            state, detail = self.run_once()
            control_health.report(self.NAME, state, detail, heartbeat_interval=max(self.interval, 120.0))
            if self._stop.wait(self.interval):
                return

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="kernel-watch").start()

    def stop(self) -> None:
        self._stop.set()
