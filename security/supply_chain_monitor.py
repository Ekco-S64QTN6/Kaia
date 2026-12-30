"""Passive Arch Linux package-transaction monitoring.

This module observes pacman transactions from /var/log/pacman.log.
It never runs package-manager commands or automatically blocks upgrades. First
startup establishes a cursor at EOF so historical installs are not re-reported.

Each package that arrives is also looked at: whether it came from a signed
repository (``package_unsigned``), and whether its install script, or a pacman
hook, runs something no package has a reason to (``package_script_suspicious``,
the way the June 2026 AUR packages fetched their malware). By then the script
has run; scripts/kaia_aur_check.py asks the same questions before.
"""

import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import threading
from typing import Optional

import config
from security.db import log_security_event
from security import control_health, recipe_check

logger = logging.getLogger(__name__)

DEFAULT_LOG_PATH = "/var/log/pacman.log"
MAX_BYTES_PER_POLL = 1024 * 1024
MAX_LINE_BYTES = 16 * 1024
# Above any real transaction: a full system upgrade on the owner's host has
# reached 476 package actions, and 11 of 432 transactions exceeded the old cap
# of 256, each of which was dropped from the ledger whole (found 2026-11-14).
MAX_PENDING_PACKAGES = 4096

LOCAL_DB = "/var/lib/pacman/local"
HOOK_DIRS = ("/usr/share/libalpm/hooks", "/usr/share/libalpm/scripts", "/etc/pacman.d/hooks")
MAX_SCRIPT_BYTES = 1024 * 1024

_ALPM_PREFIX = re.compile(r"^\[([^\]]+)\]\s+\[ALPM\]\s+(.*)$")
_PACKAGE_ACTION = re.compile(
    r"^(installed|upgraded|downgraded|reinstalled|removed) "
    r"([A-Za-z0-9@._+-]{1,128}) \((.{1,256})\)$"
)
_SAFE_VERSION = re.compile(r"[^A-Za-z0-9._+~:@<>/-]")


class PacmanLogMonitor:
    """Follow pacman.log, distinguishing completed and interrupted transactions."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        cursor_path: Optional[str] = None,
        poll_interval: float = 5.0,
        max_bytes_per_poll: int = MAX_BYTES_PER_POLL,
        local_db: str = LOCAL_DB,
        hook_dirs=HOOK_DIRS,
    ):
        self.log_path = os.path.abspath(
            log_path or os.environ.get("KAIA_PACMAN_LOG_PATH", DEFAULT_LOG_PATH)
        )
        self.cursor_path = os.path.abspath(
            cursor_path or os.path.join(str(config.STATE_DIR), "pacman-log.cursor.json")
        )
        self.local_db, self.hook_dirs = local_db, tuple(hook_dirs)
        self._scripts_looked_at = False
        self.poll_interval = max(0.25, float(poll_interval))
        self.max_bytes_per_poll = max(4096, min(int(max_bytes_per_poll), 16 * MAX_BYTES_PER_POLL))
        self._stop = threading.Event()
        self._poll_lock = threading.Lock()
        self._thread = None
        self._cursor = None
        self._cursor_error = False
        self._missing_warned = False
        self.last_problem = None
        self._told_scripts = []
        self._load_cursor()

    def _load_cursor(self):
        try:
            with open(self.cursor_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            if not isinstance(state, dict):
                raise ValueError("cursor must be a JSON object")
            for field in ("device", "inode", "offset"):
                if isinstance(state.get(field), bool) or not isinstance(state.get(field), int):
                    raise ValueError(f"invalid cursor field: {field}")
            if min(state["device"], state["inode"], state["offset"]) < 0:
                raise ValueError("negative cursor field")
            pending = state.get("pending", [])
            if not isinstance(pending, list) or len(pending) > MAX_PENDING_PACKAGES:
                raise ValueError("invalid pending transaction")
            cleaned_pending = []
            for item in pending:
                if not isinstance(item, dict):
                    raise ValueError("invalid pending package record")
                operation = item.get("operation")
                package = item.get("package")
                version = item.get("version")
                payload_hash = item.get("payload_hash")
                if (
                    operation not in ("installed", "upgraded", "downgraded", "reinstalled", "removed")
                    or not isinstance(package, str)
                    or not re.fullmatch(r"[A-Za-z0-9@._+-]{1,128}", package)
                    or not isinstance(version, str)
                    or len(version) > 256
                    or not isinstance(payload_hash, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", payload_hash)
                ):
                    raise ValueError("invalid pending package fields")
                cleaned_pending.append({
                    "operation": operation,
                    "package": package,
                    "version": version,
                    "payload_hash": payload_hash,
                })
            transaction_start = state.get("transaction_start")
            if transaction_start is not None and not isinstance(transaction_start, str):
                raise ValueError("invalid transaction_start")
            skipping = state.get("skip_to_newline", False)
            if not isinstance(skipping, bool):
                raise ValueError("invalid line continuation flag")
            told = state.get("told_scripts", [])
            if not isinstance(told, list) or not all(isinstance(t, str) for t in told):
                raise ValueError("invalid list of reported scripts")
            self._told_scripts = told[-1000:]
            self._cursor = {
                "device": state["device"],
                "inode": state["inode"],
                "offset": state["offset"],
                "transaction_start": transaction_start,
                "pending": cleaned_pending,
                "skip_to_newline": skipping,
            }
        except FileNotFoundError:
            self._cursor = None
        except Exception as exc:
            logger.error("Pacman monitor cursor is invalid; establishing a fresh tail: %s", exc)
            self._cursor = None
            self._cursor_error = True

    def _save_cursor(self):
        parent = os.path.dirname(self.cursor_path)
        os.makedirs(parent, mode=0o700, exist_ok=True)
        fd = -1
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=".pacman-cursor-", dir=parent)
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                fd = -1
                json.dump(dict(self._cursor, told_scripts=self._told_scripts), f, separators=(",", ":"), sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.cursor_path)
            tmp_path = None
            dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if fd >= 0:
                os.close(fd)
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass

    def _emit(self, event_type: str, actor: str, payload_hash: str, session_id: str,
              disposition: str = "observed"):
        log_security_event(
            event_type=event_type,
            source="pacman_log",
            actor=actor[:256],
            payload_hash=payload_hash,
            disposition=disposition,
            session_id=session_id[:128] or "pacman_transaction",
        )

    def _finish_transaction(self, *, incomplete: bool) -> int:
        """Report the actions already logged, retaining the original session."""
        pending = self._cursor["pending"]
        session = self._cursor["transaction_start"]
        for item in pending:
            version = _SAFE_VERSION.sub("?", item["version"])[:128]
            self._emit(
                f'pacman_package_{item["operation"]}',
                f'{item["package"]} ({version})',
                item["payload_hash"],
                f"pacman:{session}",
                disposition="incomplete" if incomplete else "observed",
            )
        self._cursor["transaction_start"] = None
        self._cursor["pending"] = []
        try:
            self._look_at_packages(pending, f"pacman:{session}")
        except Exception as exc:
            # A bonus on top of the record above: it must not hold the log back.
            logger.error("Could not look at the packages of a transaction: %s", exc)
        return len(pending)

    # --- what arrived ---
    @staticmethod
    def _read(path: str) -> str:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8", errors="replace") as f:
            return f.read(MAX_SCRIPT_BYTES)

    def _look_at_packages(self, pending: list, session: str) -> None:
        """Signature and install script of each package that came with a transaction."""
        for item in pending:
            if item["operation"] == "removed":
                continue
            version = item["version"].rsplit(" -> ", 1)[-1]
            directory = os.path.join(self.local_db, f'{item["package"]}-{version}')
            try:
                record = self._read(os.path.join(directory, "desc"))
            except OSError:
                continue              # replaced or removed again since
            validation = re.search(r"^%VALIDATION%\n((?:\S+\n?)+)", record, re.M)
            if validation and "pgp" not in validation.group(1).split():
                self._emit("package_unsigned", f'{item["package"]} ({_SAFE_VERSION.sub("?", version)[:128]})',
                           "no repository signature: built here (AUR) or installed from a file", session)
            self._look_at_script(os.path.join(directory, "install"), item["package"], session)
        self._look_at_hooks(session)

    def _look_at_hooks(self, session: str) -> None:
        for directory in self.hook_dirs:
            try:
                names = sorted(os.listdir(directory))
            except OSError:
                continue
            for name in names:
                self._look_at_script(os.path.join(directory, name), f"pacman hook {name}", session)

    def _look_at_script(self, path: str, what: str, session: str) -> None:
        try:
            text = self._read(path)
        except OSError:
            return
        findings = [f for f in recipe_check.check_text(text, path, recipe_check.ROOT) if f.level == recipe_check.STOP]
        if not findings:
            return
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in self._told_scripts:
            return
        self._told_scripts = (self._told_scripts + [key])[-1000:]
        logger.critical("Install script of %s: %s (line %d)", what, findings[0].why, findings[0].line)
        self._emit("package_script_suspicious", what, f"{findings[0].why}: {findings[0].text}"[:300], session)

    def look_at_installed(self) -> None:
        """Every install script and hook that is already here, once per start."""
        told = len(self._told_scripts)
        for name in sorted(os.listdir(self.local_db)):
            self._look_at_script(os.path.join(self.local_db, name, "install"), name.rsplit("-", 2)[0], "pacman_monitor")
        self._look_at_hooks("pacman_monitor")
        if len(self._told_scripts) != told and self._cursor is not None:
            self._save_cursor()

    def _consume_line(self, raw_line: bytes) -> int:
        """Update transaction state and return the number of events emitted."""
        if len(raw_line) > MAX_LINE_BYTES:
            logger.warning("Skipping overlong pacman log line (%d bytes)", len(raw_line))
            return 0

        text = raw_line.decode("utf-8", "replace").rstrip("\r\n")
        match = _ALPM_PREFIX.match(text)
        if not match:
            return 0
        timestamp, message = match.groups()
        timestamp = timestamp[:64]

        if message == "transaction started":
            # EOF alone is not evidence of interruption. A new start without
            # a completion or explicit failure ends the previous transaction.
            emitted = self._finish_transaction(incomplete=True)
            self._cursor["transaction_start"] = timestamp
            return emitted

        if "transaction failed" in message.lower() or "failed to commit transaction" in message.lower():
            # Pacman does not undo what it did before the failure.
            return self._finish_transaction(incomplete=True)

        if message == "transaction completed":
            return self._finish_transaction(incomplete=False)

        if not self._cursor["transaction_start"]:
            return 0
        action = _PACKAGE_ACTION.match(message)
        if not action:
            return 0
        operation, package, version = action.groups()
        pending = self._cursor["pending"]
        if len(pending) >= MAX_PENDING_PACKAGES:
            # Do not silently commit a partial transaction as complete evidence.
            logger.error(
                "Pacman transaction exceeds %d package actions; discarding pending audit batch",
                MAX_PENDING_PACKAGES,
            )
            # The gap itself goes in the ledger: a dropped batch must not be silent.
            self._emit(
                "pacman_monitor_transaction_too_large",
                f"more than {MAX_PENDING_PACKAGES} package actions; none recorded",
                "",
                f'pacman:{self._cursor["transaction_start"]}',
            )
            self._cursor["transaction_start"] = None
            self._cursor["pending"] = []
            return 0
        pending.append({
            "operation": operation,
            "package": package,
            "version": version[:256],
            "payload_hash": hashlib.sha256(raw_line).hexdigest(),
        })
        return 0

    def poll_once(self) -> int:
        """Consume a bounded log slice and return the number of package events emitted."""
        with self._poll_lock:
            # Why the last poll could not read the log, for control health.
            self.last_problem = None
            try:
                st = os.stat(self.log_path, follow_symlinks=False)
            except FileNotFoundError:
                if not self._missing_warned:
                    logger.warning("Pacman log not found at %s; package monitoring is unavailable", self.log_path)
                    self._missing_warned = True
                self.last_problem = f"{self.log_path} not found"
                return 0
            except OSError as exc:
                logger.error("Could not stat pacman log %s: %s", self.log_path, exc)
                self.last_problem = f"cannot stat {self.log_path}: {exc}"
                return 0

            if not stat.S_ISREG(st.st_mode):
                logger.error("Pacman log path is not a regular file: %s", self.log_path)
                self.last_problem = f"{self.log_path} is not a regular file"
                return 0
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(self.log_path, flags)
            except OSError as exc:
                logger.error("Could not open pacman log %s: %s", self.log_path, exc)
                self.last_problem = f"cannot open {self.log_path}: {exc}"
                return 0

            try:
                current = os.fstat(fd)
                if not stat.S_ISREG(current.st_mode) or (current.st_dev, current.st_ino) != (st.st_dev, st.st_ino):
                    logger.warning("Pacman log changed during open; retrying on next poll")
                    return 0

                if self._cursor is None:
                    # First run never replays all historic package operations as new alerts.
                    self._cursor = {
                        "device": current.st_dev,
                        "inode": current.st_ino,
                        "offset": current.st_size,
                        "transaction_start": None,
                        "pending": [],
                    }
                    self._save_cursor()
                    if self._cursor_error:
                        self._emit(
                            "pacman_monitor_cursor_reset",
                            "pacman-log.cursor.json",
                            "",
                            "pacman_monitor",
                        )
                        self._cursor_error = False
                    self._emit(
                        "pacman_monitor_baseline_established",
                        os.path.basename(self.log_path),
                        "",
                        "pacman_monitor",
                    )
                    return 0

                reset = (
                    self._cursor["device"] != current.st_dev
                    or self._cursor["inode"] != current.st_ino
                    or current.st_size < self._cursor["offset"]
                )
                emitted = 0
                if reset:
                    logger.warning("Pacman log rotated or truncated; resetting read offset")
                    emitted = self._finish_transaction(incomplete=True)
                    self._cursor = {
                        "device": current.st_dev,
                        "inode": current.st_ino,
                        "offset": 0,
                        "transaction_start": None,
                        "pending": [],
                    }
                    # Persist the new inode even when the rotated file is empty.
                    # Otherwise every poll repeats this reset until a new line exists.
                    self._save_cursor()

                fd_offset = self._cursor["offset"]
                os.lseek(fd, fd_offset, os.SEEK_SET)
                data = os.read(fd, self.max_bytes_per_poll)
                if not data:
                    return emitted
                final_newline = data.rfind(b"\n")
                if final_newline < 0:
                    if len(data) >= self.max_bytes_per_poll:
                        # A "line" longer than a whole read can never complete;
                        # waiting for its newline would stop the monitor for good.
                        logger.warning("Skipping %d bytes of pacman log with no line end", len(data))
                        self._cursor["offset"] = fd_offset + len(data)
                        self._cursor["skip_to_newline"] = True
                        self._save_cursor()
                    # Otherwise keep the offset until a complete log record arrives.
                    return emitted
                complete = data[:final_newline + 1]
                records = complete
                if self._cursor.pop("skip_to_newline", False):
                    records = complete.partition(b"\n")[2]
                for raw_line in records.splitlines(keepends=True):
                    emitted += self._consume_line(raw_line)
                self._cursor["offset"] = fd_offset + len(complete)
                self._cursor["device"] = current.st_dev
                self._cursor["inode"] = current.st_ino
                self._save_cursor()
                return emitted
            except Exception as exc:
                logger.exception("Pacman log poll failed")
                self.last_problem = f"poll failed: {exc}"
                return 0
            finally:
                os.close(fd)

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="pacman-log-monitor")
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def _run(self):
        reported = "unset"
        while not self._stop.is_set():
            self.poll_once()
            if not self._scripts_looked_at:
                self._scripts_looked_at = True
                try:
                    self.look_at_installed()
                except Exception as exc:
                    logger.error("Could not look at the installed packages' scripts: %s", exc)
            problem = getattr(self, "last_problem", None)
            if problem != reported:
                # Report only on change: a poll that cannot read the log is not "active".
                if problem:
                    control_health.report("pacman_monitor", "degraded", problem)
                else:
                    control_health.report("pacman_monitor", "active", "following pacman.log transactions")
                reported = problem
            control_health.heartbeat("pacman_monitor")
            self._stop.wait(self.poll_interval)
