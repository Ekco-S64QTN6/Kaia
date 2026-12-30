import errno
import os
import sqlite3
from contextlib import closing
import json
import sys
import time
import hashlib
import logging
import threading
import re
import stat
from pathlib import Path
import config
from security.db import log_security_event, open_audit_ledger
from security import control_health

# Seconds between integrity checks; also the tamper_detection heartbeat interval.
TAMPER_CHECK_INTERVAL = 30.0
UNVERIFIABLE_PASSES = 3
TRANSIENT_ERRORS = {errno.EIO, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.ESTALE, errno.EAGAIN}

logger = logging.getLogger(__name__)


def _is_transient_read_error(exc: Exception) -> bool:
    if isinstance(exc, OSError):
        return exc.errno in TRANSIENT_ERRORS
    if isinstance(exc, sqlite3.OperationalError):
        # The low byte of an extended result code is the primary SQLite error.
        primary = getattr(exc, "sqlite_errorcode", 0) & 0xff
        return primary in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_IOERR)
    return False


class TamperDetector:
    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = None
        self._baselines = {}  # filepath -> (hash_val, size_or_type)
        
        # Files whose modification has already been alerted on, so one incident
        # produces one lockdown instead of one every check interval.
        # filepath -> the observed state that fired (hash, or "missing").
        self._fired = {}
        self._unreadable = {}
        self._shadows = set()
        self._normal_health = ("degraded", "baseline not established")
        # Timestamps of recent lockdown triggers, for the circuit breaker.
        self._lockdown_times = []
        # Alert-only watch on sudoers/passwd/group/ld.so.preload, created in
        # start(). Never part of the trusted baseline, never a lockdown trigger.
        self.privilege_watch = None

        # Protect code that can make, enforce, or reset a security decision.
        workspace = os.path.abspath(config.WORKSPACE_DIR)
        self.immutable_files = [
            os.path.join(workspace, ".env"),
            os.path.join(workspace, "core", "config.py"),
            os.path.join(workspace, "kaia_dashboard.py"),
            os.path.join(workspace, "main.py"),
            # Keep the command paths covered as they move out of the two
            # entry points. These use the same alert policy as the UIs.
            os.path.join(workspace, "core", "database_utils.py"),
            os.path.join(workspace, "core", "gate_client.py"),
            os.path.join(workspace, "core", "operator_commands.py"),
            os.path.join(workspace, "core", "kaia_cli.py"),
            os.path.join(workspace, "core", "utils.py"),
            os.path.join(workspace, "core", "web_bridge.py"),
            os.path.join(workspace, "scripts", "install_canaries.py"),
            os.path.join(workspace, "scripts", "install_decoys.py"),
            os.path.join(workspace, "scripts", "kaia-deploy-verify.sh"),
            os.path.join(workspace, "scripts", "kaia_drill.py"),
            os.path.join(workspace, "scripts", "kaia_health_check.py"),
            os.path.join(workspace, "scripts", "kaia_notify.py"),
            os.path.join(workspace, "scripts", "kaia_package_attest.py"),
            os.path.join(workspace, "scripts", "kaia_vuln_check.py"),
            os.path.join(workspace, "scripts", "kaia_aur_check.py"),
            os.path.join(workspace, "scripts", "kaia_restore_blocks.py"),
            os.path.join(workspace, "scripts", "kaia_reset_history.py"),
            os.path.join(workspace, "scripts", "kaia-lockdown.sh"),
            os.path.join(workspace, "scripts", "kaia-baseline.sh"),
            os.path.join(workspace, "scripts", "install_services.sh"),
            os.path.join(workspace, "scripts", "kaia-unlock.sh"),
            os.path.join(workspace, "scripts", "kaia-rotate-ledger.sh"),
            # The gate imports the sensor's protocol from here.
            os.path.join(workspace, "sensor", "kaia_sensor.py"),
        ]

        # Automatically cover new security modules instead of maintaining a
        # brittle hand-written list.
        security_pkg = os.path.join(workspace, "security")
        try:
            for name in sorted(os.listdir(security_pkg)):
                if name.endswith(".py"):
                    path = os.path.join(security_pkg, name)
                    if path not in self.immutable_files:
                        self.immutable_files.append(path)
        except OSError as e:
            raise RuntimeError(
                f"Could not enumerate protected security modules in {security_pkg}; "
                "refusing to continue integrity monitoring."
            ) from e

        # The installed service loads its signing key from /etc/kaia/secret.env;
        # /opt/kaia/.env is deliberately removed by the installer. Watch the
        # actual production secret and all installed Kaia unit files.
        for path in (
            "/etc/kaia/secret.env",
            "/etc/kaia/sensors.env",
            "/etc/systemd/user/kaia-notify.service",
            "/etc/systemd/system/kaia-policy-gate.service",
            "/etc/systemd/system/kaia-lockdown.service",
            "/etc/systemd/system/kaia-restore-blocks.service",
            "/etc/systemd/system/kaia-health-check.service",
            "/etc/systemd/system/kaia-health-check.timer",
            "/etc/systemd/system/kaia-package-verify.service",
            "/etc/systemd/system/kaia-package-verify.timer",
            "/etc/systemd/system/kaia-vuln-check.service",
            "/etc/systemd/system/kaia-vuln-check.timer",
        ):
            if os.path.exists(path) and path not in self.immutable_files:
                self.immutable_files.append(path)
        self.immutable_files = list(dict.fromkeys(self.immutable_files))

        # 2. Append-only security files
        self.append_only_files = [
            config.AUDIT_LOG_PATH,
        ]
        
        # 3. SQLite append-only files
        self.sqlite_append_only_files = [
            config.SECURITY_DB_PATH,
        ]

    def _load_trusted_baseline(self) -> dict:
        """Load the operator-approved file hashes, failing closed on corruption.

        A missing baseline is an explicit bootstrap condition handled by start().
        An existing but unreadable or malformed baseline must never be converted
        into that weaker state, or an attacker could bypass trusted verification
        by corrupting the trust record.
        """
        path = getattr(config, "TRUSTED_BASELINE_PATH", None)
        if not path or not os.path.lexists(path):
            return {}

        trusted = {}
        fd = None
        try:
            # The baseline is itself a trust anchor. Do not follow a replacement
            # symlink between the existence check and open, and do not accept a
            # directory, device, FIFO, or multiply-linked baseline file.
            flags = (
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
            )
            fd = os.open(path, flags)
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("trusted baseline is not a regular file")
            if metadata.st_nlink != 1:
                raise ValueError("trusted baseline must be a single-link file")

            if getattr(config, "STATE_DIR_IS_SYSTEM", False):
                if metadata.st_uid != 0 or metadata.st_mode & 0o077:
                    raise PermissionError(
                        "system-mode trusted baseline must be root-owned and private (no group/world permission bits)"
                    )

            with os.fdopen(fd, "r", encoding="utf-8") as baseline_file:
                fd = None  # ownership transferred to the file object
                for line_number, line in enumerate(baseline_file, start=1):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split(None, 1)
                    if len(parts) != 2:
                        raise ValueError(f"malformed entry at line {line_number}")
                    digest, filepath = parts
                    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                        raise ValueError(f"invalid SHA-256 digest at line {line_number}")
                    filepath = filepath.lstrip("*").strip()
                    if not filepath or not os.path.isabs(filepath):
                        raise ValueError(f"expected an absolute path at line {line_number}")
                    normalized = os.path.abspath(filepath)
                    if normalized in trusted:
                        raise ValueError(f"duplicate path at line {line_number}")
                    trusted[normalized] = digest.lower()
        except Exception as e:
            raise RuntimeError(
                f"Cannot trust integrity baseline {path}; refusing to start: {e}"
            ) from e
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

        if not trusted:
            raise RuntimeError(
                f"Integrity baseline {path} exists but contains no hashes; refusing to start."
            )
        logger.info(f"Loaded {len(trusted)} trusted hashes from {path}")
        return trusted

    @staticmethod
    def _file_hashes(filepath: str, prefix: int | None = None) -> tuple[str, str, int]:
        """Hash the old prefix and the whole file in one pass on one descriptor."""
        fd = os.open(filepath, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("protected path is not a regular file")
            if prefix is not None and info.st_nlink != 1:
                raise ValueError("audit ledger must be a single-link file")
            # Freeze the upper bound so concurrent appends wait for the next pass.
            size = info.st_size
            digest = hashlib.sha256()
            read = 0
            boundary = size if prefix is None else min(prefix, size)
            for end in (boundary, size):
                while read < end:
                    chunk = os.read(fd, min(1024 * 1024, end - read))
                    if not chunk:
                        raise ValueError("protected file truncated during read")
                    digest.update(chunk)
                    read += len(chunk)
                if end == boundary:
                    historical = digest.hexdigest()
            return historical, digest.hexdigest(), size
        finally:
            os.close(fd)

    @staticmethod
    def _sqlite_hashes(db_path: str, prefix: int = 0) -> tuple[str, str, int]:
        """One read-only SQLite snapshot for both the old prefix and new rows."""
        if not stat.S_ISREG(os.lstat(db_path).st_mode):
            raise ValueError("event database is not a regular file")
        uri = Path(db_path).absolute().as_uri() + "?mode=ro"
        digest = hashlib.sha256()
        historical = digest.hexdigest()
        count = 0
        with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
            rows = conn.execute("""
                SELECT event_id, timestamp, type, source, actor, payload_hash, disposition, session_id
                FROM security_events ORDER BY rowid ASC
            """)
            for count, row in enumerate(rows, start=1):
                encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
                if count == prefix:
                    historical = digest.hexdigest()
        full = digest.hexdigest()
        return (full if count < prefix else historical), full, count

    def start(self):
        """Establish trusted baselines; do not start monitoring after a mismatch."""
        logger.info("Initializing tamper detection baseline hashes...")

        # Read the trust record before checking file presence so deletion of a
        # previously baselined critical file is itself recorded as tampering,
        # rather than merely aborting startup without an alert.
        trusted = self._load_trusted_baseline()
        baseline_path = getattr(config, "TRUSTED_BASELINE_PATH", None)
        if not trusted and getattr(config, "STATE_DIR_IS_SYSTEM", False):
            raise RuntimeError(
                "Trusted integrity baseline is missing or unavailable in system mode "
                f"({baseline_path}); refusing to start. Review the deployed files, "
                "create the baseline with scripts/kaia-baseline.sh, then start the Policy Gate."
            )

        # Only the workspace .env is optional. The installer removes it and
        # provides /etc/kaia/secret.env instead. Freeze the set before hashing.
        optional_env = os.path.join(os.path.abspath(config.WORKSPACE_DIR), ".env")
        protected = [
            path for path in self.immutable_files
            if os.path.abspath(path) != optional_env or optional_env in trusted or os.path.lexists(path)
        ]

        if not getattr(config, "TAMPER_ENFORCE", True):
            logger.critical(
                "TAMPER ENFORCEMENT IS DISABLED (KAIA_TAMPER_ENFORCE=0). "
                "Modifications will be detected and logged but will NOT trigger "
                "emergency lockdown. This is monitor-only mode."
            )

        if not trusted:
            # Development-only bootstrap. System mode refuses startup above because
            # reconstructing trust from the current disk would erase evidence of
            # edits made while the privileged service was stopped.
            logger.warning(
                "No trusted integrity baseline at %s -- development bootstrap only: "
                "modifications made while stopped cannot be detected.",
                baseline_path,
            )
        else:
            current_paths = {os.path.abspath(path) for path in protected}
            missing_hashes = sorted(current_paths - set(trusted))
            stale_hashes = sorted(set(trusted) - current_paths)
            if missing_hashes or stale_hashes:
                details = []
                if missing_hashes:
                    details.append("unbaselined protected files: " + ", ".join(missing_hashes[:8]))
                if stale_hashes:
                    details.append("stale or missing protected paths: " + ", ".join(stale_hashes[:8]))
                message = "Trusted integrity baseline coverage mismatch; refusing to start: " + "; ".join(details)
                logger.critical(message)
                for stale in stale_hashes:
                    if not os.path.exists(stale):
                        self._trigger_tamper_alert(stale, "Trusted protected file missing", "missing")
                raise RuntimeError(message)

        mismatches = []
        for filepath in protected:
            try:
                _, current_hash, _ = self._file_hashes(filepath)
            except FileNotFoundError as exc:
                if os.path.abspath(filepath) in trusted:
                    self._trigger_tamper_alert(filepath, "Trusted protected file missing", "missing")
                raise RuntimeError(f"Critical system file missing: {filepath}") from exc
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot hash protected file; refusing to start: {filepath}") from exc
            expected = trusted.get(os.path.abspath(filepath))
            if expected and expected != current_hash:
                self._trigger_tamper_alert(
                    filepath,
                    "Startup hash does not match the trusted baseline "
                    "(file was modified while the daemon was stopped)",
                    current_hash,
                )
                mismatches.append(filepath)
            self._baselines[filepath] = (expected or current_hash, "immutable")

        if mismatches:
            raise RuntimeError(
                "Protected files do not match trusted baseline; startup aborted: "
                + ", ".join(mismatches[:8])
            )

        # Create the JSONL ledger before hashing it so its first record does not
        # evade integrity monitoring when the file was absent at daemon startup.
        for filepath in self.append_only_files:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
                with open_audit_ledger(filepath):
                    _, digest, size = self._file_hashes(filepath, 0)
                self._baselines[filepath] = (digest, size)
            except Exception as e:
                raise RuntimeError(f"Cannot baseline append-only ledger {filepath}: {e}") from e

        for filepath in self.sqlite_append_only_files:
            try:
                _, digest, row_count = self._sqlite_hashes(filepath)
            except Exception as exc:
                raise RuntimeError(f"Cannot baseline SQLite ledger {filepath}: {exc}") from exc
            self._baselines[filepath] = (digest, ("sqlite", row_count))

        self._start_privilege_watch()

        self._thread = threading.Thread(target=self._run, daemon=True, name="tamper-detector")
        self._thread.start()
        logger.info("Tamper detection thread started successfully.")

        watched = len(self._baselines)
        if not getattr(config, "TAMPER_ENFORCE", True):
            state, detail = "degraded", f"monitor-only (KAIA_TAMPER_ENFORCE=0): {watched} files, no lockdown"
        elif not trusted:
            state, detail = "degraded", f"no trusted baseline (development bootstrap): {watched} files"
        else:
            state, detail = "active", f"{watched} files against the trusted baseline"
        self._normal_health = state, detail
        control_health.report("tamper_detection", state, detail,
                              heartbeat_interval=TAMPER_CHECK_INTERVAL)
        self._look_for_shadows()
        if self.privilege_watch is not None:
            self._report_privilege_watch()
        elif os.environ.get("KAIA_PRIVILEGE_WATCH", "1").strip().lower() in ("0", "false", "no"):
            control_health.report("privilege_watch", "off", "disabled (KAIA_PRIVILEGE_WATCH=0)")
        else:
            control_health.report("privilege_watch", "failed", "did not start; see the journal")

    def _report_privilege_watch(self):
        blind = list(getattr(self.privilege_watch, "blind_paths", []) or [])
        if blind:
            state, detail = "degraded", "cannot read (changes go unseen): " + ", ".join(blind)
        else:
            state, detail = "active", "alert-only; checked with each integrity pass"
        control_health.report("privilege_watch", state, detail, heartbeat_interval=TAMPER_CHECK_INTERVAL)

    def _look_for_shadows(self):
        """Files that Python would load instead of a system module of the same name.

        Every protected file can be intact while ``core/json.py`` runs in the gate
        at its next start. Alert only: the running gate has its modules already.
        """
        workspace = os.path.abspath(config.WORKSPACE_DIR)
        system = set(sys.stdlib_module_names) | {"bcc", "pydantic", "pydantic_core", "yara", "requests", "watchdog"}
        for directory in ("", "core", "security", "scripts", "sensor"):
            place = os.path.join(workspace, directory) if directory else workspace
            try:
                names = os.listdir(place)
            except OSError:
                continue
            for name in names:
                path = os.path.join(place, name)
                stem = name.split(".", 1)[0]
                importable = name.endswith((".py", ".pyc", ".so")) or os.path.isdir(path)
                if stem not in system or not importable or path in self._shadows:
                    continue
                self._shadows.add(path)
                logger.critical("%s would be loaded instead of the system's %s", path, stem)
                log_security_event(event_type="import_shadowed", source="tamper_detector", actor=path,
                                   payload_hash=f"loaded instead of the system's {stem} at the next start",
                                   disposition="observed", session_id="system_protection")

    def _start_privilege_watch(self):
        """Start the alert-only privilege watch; failures are logged, never raised.

        It must not be able to stop the integrity monitor: these files change
        legitimately and the watch only ever records what it sees.
        """
        if os.environ.get("KAIA_PRIVILEGE_WATCH", "1").strip().lower() in ("0", "false", "no"):
            logger.warning("Privilege watch disabled (KAIA_PRIVILEGE_WATCH=0)")
            return
        try:
            from security.privilege_watch import PrivilegeConfigWatcher, STATE_FILENAME
            watcher = PrivilegeConfigWatcher(
                os.path.join(str(config.STATE_DIR), STATE_FILENAME),
                log_event=log_security_event,
            )
            watcher.start()
            self.privilege_watch = watcher
        except Exception as e:
            logger.error(f"Privilege watch failed to start (integrity monitoring continues): {e}")
            self.privilege_watch = None

    def stop(self):
        self._stop_event.set()

    def _run(self):
        while not self._stop_event.wait(TAMPER_CHECK_INTERVAL):
            try:
                self.check_integrity()
            except Exception as e:
                # An escaping exception used to end this thread silently, leaving
                # the gate serving with no integrity monitoring at all.
                logger.exception(f"Integrity check failed; retrying next interval: {e}")
                control_health.report("tamper_detection", "degraded",
                                      f"last integrity check raised: {e}")
                continue
            control_health.heartbeat("tamper_detection")

    def _measure(self, filepath, file_type):
        """Return the historical digest and a candidate baseline from the same read."""
        if file_type == "immutable":
            _, digest, _ = self._file_hashes(filepath)
            return digest, (digest, file_type)
        if isinstance(file_type, tuple):
            old, digest, count = self._sqlite_hashes(filepath, file_type[1])
            return old, (digest, ("sqlite", count))
        old, digest, size = self._file_hashes(filepath, file_type)
        return old, (digest, size)

    def _check_path(self, filepath, baseline_hash, file_type):
        for attempt in range(2):
            try:
                historical, candidate = self._measure(filepath, file_type)
                break
            except FileNotFoundError:
                self._unreadable.pop(filepath, None)
                self._trigger_tamper_alert(filepath, "File deleted / missing", "missing")
                return
            except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
                if not _is_transient_read_error(exc):
                    self._unreadable.pop(filepath, None)
                    self._trigger_tamper_alert(filepath, f"Integrity check failed: {exc}", "invalid")
                    return
                if attempt == 0:
                    continue
                failures = self._unreadable.get(filepath, 0) + 1
                self._unreadable[filepath] = failures
                logger.error("Cannot verify %s (pass %d): %s", filepath, failures, exc)
                if failures == 1:
                    log_security_event(event_type="tamper_unverifiable", source="tamper_detector",
                                       actor=filepath, payload_hash="", disposition="unknown",
                                       session_id="system_protection")
                if failures >= UNVERIFIABLE_PASSES:
                    self._trigger_tamper_alert(filepath, "Persistent read failure", "unverifiable")
                return

        self._unreadable.pop(filepath, None)
        if historical != baseline_hash:
            reason = "Baseline hash mismatch" if file_type == "immutable" else "Historical prefix altered or truncated"
            self._trigger_tamper_alert(filepath, reason, historical)
            return
        # Only a matching prefix may be extended. Keep the previous known-good
        # state throughout a mismatch, even if additional rows arrive.
        self._baselines[filepath] = candidate
        if self._fired.pop(filepath, None) is not None:
            logger.warning("Tamper state cleared, detector re-armed for %s", filepath)

    def check_integrity(self):
        for filepath, (baseline_hash, file_type) in list(self._baselines.items()):
            self._check_path(filepath, baseline_hash, file_type)

        if self._fired:
            state, detail = "failed", "integrity mismatch: " + ", ".join(self._fired)
        elif self._unreadable:
            state, detail = "degraded", "cannot verify: " + ", ".join(self._unreadable)
        else:
            state, detail = self._normal_health
        control_health.report("tamper_detection", state, detail)

        if self.privilege_watch is not None:
            try:
                self.privilege_watch.check()
                self._report_privilege_watch()
            except Exception as e:
                logger.error(f"Privilege watch check failed: {e}")
                control_health.report("privilege_watch", "failed", f"last check raised: {e}")
        try:
            self._look_for_shadows()
        except Exception as e:
            logger.error(f"Could not look for planted modules: {e}")

    def _trigger_tamper_alert(self, filepath: str, reason: str, observed_state: str = ""):
        # Latch. The detector re-checks every 30s and the hash does not return to
        # baseline on its own, so without this a single modification triggers a
        # fresh lockdown forever -- re-flushing nftables every interval while an
        # operator is trying to investigate. Alert loudly once per distinct file
        # state; keep observing quietly after that.
        if self._fired.get(filepath) == observed_state:
            logger.warning(
                f"Tamper still present (already alerted, lockdown not re-triggered): "
                f"{filepath} | Reason: {reason}"
            )
            return
        self._fired[filepath] = observed_state

        msg = f"CRITICAL TAMPER DETECTED: {filepath} | Reason: {reason}"
        print(msg, file=sys.stderr)
        logger.critical(msg)
        
        # Log critical event to security DB
        try:
            log_security_event(
                event_type="tamper_detected",
                source="tamper_detector",
                actor=filepath,
                payload_hash=observed_state[:32],
                disposition="observed",
                session_id="system_protection"
            )
        except Exception as e:
            logger.error(f"Failed to log tamper event: {e}")

        # Monitor-only mode: detect and record, but do not respond.
        if not getattr(config, "TAMPER_ENFORCE", True):
            logger.critical(
                f"Lockdown SUPPRESSED (monitor-only mode) for tamper on: {filepath}"
            )
            return

        # Trigger emergency lockdown for files that gate or grant authority.
        # Previously a substring test that missed .env entirely -- the file that
        # holds KAIA_CAPABILITY_TOKEN_SECRET, i.e. the ability to mint any
        # capability token. Tampering with it is the most severe case, not an
        # exempt one. Matched on resolved paths rather than substrings.
        lockdown_paths = {
            os.path.join(config.WORKSPACE_DIR, ".env"),
            os.path.join(config.WORKSPACE_DIR, "core", "config.py"),
            os.path.join(config.WORKSPACE_DIR, "scripts", "kaia-lockdown.sh"),
            os.path.join(config.WORKSPACE_DIR, "scripts", "kaia-baseline.sh"),
            os.path.join(config.WORKSPACE_DIR, "scripts", "install_services.sh"),
            os.path.join(config.WORKSPACE_DIR, "scripts", "kaia-unlock.sh"),
            os.path.join(config.WORKSPACE_DIR, "scripts", "kaia-rotate-ledger.sh"),
            "/etc/kaia/secret.env",
            "/etc/systemd/system/kaia-policy-gate.service",
            "/etc/systemd/system/kaia-lockdown.service",
            "/etc/systemd/system/kaia-restore-blocks.service",
        }
        in_security_pkg = os.path.dirname(os.path.abspath(filepath)) == os.path.join(
            os.path.abspath(config.WORKSPACE_DIR), "security"
        )
        if in_security_pkg or os.path.abspath(filepath) in {os.path.abspath(p) for p in lockdown_paths}:
            # Circuit breaker. Latching stops one unchanged file re-firing, but a
            # sequence of changed files could still produce a burst -- and every
            # lockdown flushes the ruleset, so a burst leaves an operator with no
            # network to investigate through. Cap the rate; keep alerting after.
            now = time.time()
            window = getattr(config, "LOCKDOWN_WINDOW_SECONDS", 3600)
            limit = getattr(config, "LOCKDOWN_MAX_PER_WINDOW", 3)
            self._lockdown_times = [t for t in self._lockdown_times if now - t < window]
            if len(self._lockdown_times) >= limit:
                logger.critical(
                    f"LOCKDOWN RATE LIMIT REACHED ({limit} in {window}s). Tamper on "
                    f"{filepath} recorded but lockdown SUPPRESSED so the host stays "
                    f"reachable for investigation. Review immediately."
                )
                return
            self._lockdown_times.append(now)

            try:
                from security.policy_gate import trigger_lockdown
                trigger_lockdown(f"Tamper detected on core file: {filepath}")
            except Exception as e:
                logger.error(f"Failed to trigger lockdown for tamper: {e}")
