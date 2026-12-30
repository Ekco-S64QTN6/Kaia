import socket
import os
import json
import logging
import hmac
import hashlib
import re
import threading
import subprocess
import time
import stat
from datetime import datetime, UTC, timedelta
from pydantic import ValidationError

import config
from security.schemas import DiagnosticsRequest, MitigationRequest, UnblockRequest, ServiceControlRequest, StateModificationRequest, ScriptExecutionRequest, AuditRecord
from security.host_executor import HostExecutor
from security.db import consume_capability_token, log_security_event, new_event_id, open_audit_ledger
from security.firewall_state import MAX_LEDGER_LINE_BYTES
from security.telemetry_daemon import start_script_sentinel, stop_script_sentinel
from security import control_health

logger = logging.getLogger(__name__)

# Capability tokens are intentionally short-lived. One hour preserves the
# generator's previous default while placing an enforceable ceiling on every issuer.
MAX_CAPABILITY_TOKEN_LIFETIME_SECONDS = 60 * 60


def sign_token(token_dict: dict, secret: str) -> str:
    """Computes HMAC-SHA256 signature for a token dictionary."""
    clean_dict = {k: v for k, v in token_dict.items() if k != "signature"}
    serialized = json.dumps(clean_dict, sort_keys=True)
    return hmac.new(secret.encode(), serialized.encode(), hashlib.sha256).hexdigest()


def _parse_token_timestamp(value: object, field_name: str) -> datetime:
    """Parse a timezone-aware ISO-8601 token timestamp and normalize it to UTC."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Token {field_name} must be a non-empty ISO-8601 timestamp.")

    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(normalized)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Token {field_name} is not a valid ISO-8601 timestamp."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Token {field_name} must include a timezone.")
    return parsed.astimezone(UTC)


def generate_capability_token(
    capability: str,
    target: str,
    duration_seconds: int = MAX_CAPABILITY_TOKEN_LIFETIME_SECONDS,
) -> str:
    """Generate a signed token whose lifetime cannot exceed the verifier's limit.

    A zero-second duration remains accepted for compatibility, but the verifier always
    rejects a token whose expiry is not later than its issue time.
    """
    if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, int):
        raise ValueError("Capability token duration must be an integer number of seconds.")
    if duration_seconds < 0:
        raise ValueError("Capability token duration must not be negative.")
    if duration_seconds > MAX_CAPABILITY_TOKEN_LIFETIME_SECONDS:
        raise ValueError(
            "Capability token duration exceeds the maximum "
            f"{MAX_CAPABILITY_TOKEN_LIFETIME_SECONDS}-second lifetime."
        )

    issued_at = datetime.now(UTC)
    expires = issued_at + timedelta(seconds=duration_seconds)
    token_data = {
        "capability": capability,
        "target": target,
        "issued_at": issued_at.isoformat().replace("+00:00", "Z"),
        "expires": expires.isoformat().replace("+00:00", "Z"),
        "issued_by": "operator"
    }
    token_data["signature"] = sign_token(token_data, config.CAPABILITY_TOKEN_SECRET)
    return json.dumps(token_data)


def verify_capability_token(
    token_str: str,
    required_capability: str,
    required_target: str,
    *,
    consume_token: bool = False,
) -> tuple:
    """Verify signature, scope and bounded UTC validity of a capability token."""
    try:
        token_data = json.loads(token_str)
    except (TypeError, ValueError, RecursionError) as exc:
        return False, f"Token JSON parsing failed: {exc}"

    if not isinstance(token_data, dict):
        return False, "Token must be a JSON object."

    signature = token_data.get("signature")
    if (
        not isinstance(signature, str)
        or re.fullmatch(r"[0-9a-f]{64}", signature) is None
    ):
        return False, "Token signature mismatch (untrusted token)."

    # Verify signature before trusting any token field.
    expected_sig = sign_token(token_data, config.CAPABILITY_TOKEN_SECRET)
    if not hmac.compare_digest(signature, expected_sig):
        return False, "Token signature mismatch (untrusted token)."

    capability = token_data.get("capability")
    target = token_data.get("target")
    if not isinstance(capability, str) or not isinstance(target, str):
        return False, "Token capability and target must be strings."

    if capability != required_capability:
        return False, (
            f"Token capability mismatch. Expected '{required_capability}', got '{capability}'"
        )

    # Target can be wildcard or exact match.
    if target != "*" and target != required_target:
        return False, (
            f"Token target mismatch. Expected '{required_target}', got '{target}'"
        )

    try:
        issued_at = _parse_token_timestamp(token_data.get("issued_at"), "issued_at")
        expires_at = _parse_token_timestamp(token_data.get("expires"), "expires")
    except (TypeError, ValueError, OverflowError) as exc:
        return False, f"Failed to parse token timestamps: {exc}"

    now = datetime.now(UTC)
    if issued_at > now:
        return False, "Token issue time is in the future."

    lifetime_seconds = (expires_at - issued_at).total_seconds()
    if lifetime_seconds <= 0:
        return False, "Token lifetime must be greater than zero."
    if lifetime_seconds > MAX_CAPABILITY_TOKEN_LIFETIME_SECONDS:
        return False, (
            "Token lifetime exceeds the maximum "
            f"{MAX_CAPABILITY_TOKEN_LIFETIME_SECONDS}-second limit."
        )
    if now >= expires_at:
        return False, "Token has expired."

    if consume_token:
        try:
            consumed, consume_error = consume_capability_token(signature, expires_at)
        except Exception:
            logger.exception("Capability-token replay protection raised unexpectedly")
            return False, "Unable to enforce capability-token replay protection; request denied."
        if not consumed:
            return False, consume_error or "Token has already been used."

    return True, None

# Static Regex Security Filters
UNSAFE_SHELL_CHARS = re.compile(r"[;|&\$`]")

def sanitize_args(args: list) -> tuple:
    """Enforces alphanumeric and safe characters, filters length."""
    sanitized = []
    for arg in args:
        if len(arg) > 100:
            return False, f"Argument too long (max 100 chars): {arg[:20]}..."
        if UNSAFE_SHELL_CHARS.search(arg):
            return False, f"Unsafe shell character detected in argument: {arg}"
        sanitized.append(arg)
    return True, sanitized


def trigger_lockdown(reason: str) -> bool:
    logger.critical("Emergency lockdown requested: %s", reason)
    try:
        _activate_lockdown()
    except RuntimeError:
        _log_lockdown(reason, "emergency_lockdown_failed", "failed")
        raise
    _log_lockdown(reason, "emergency_lockdown_triggered", "blocked")
    return True


def _log_lockdown(reason: str, event_type: str, disposition: str) -> None:
    try:
        log_security_event(
            event_type=event_type,
            source="policy_gate",
            actor=reason,
            payload_hash="",
            disposition=disposition,
            session_id="system_protection"
        )
    except Exception as e:
        logger.error("Failed to log %s: %s", event_type, e)


def _activate_lockdown() -> None:
    # Prefer the managed unit, but do not report success if both paths fail.
    try:
        res = subprocess.run(
            ["/usr/bin/systemctl", "start", "kaia-lockdown.service"],
            check=False,
            timeout=30,
        )
    except Exception as e:
        logger.warning("Could not start lockdown service: %s", e)
        res = None

    if res is not None and res.returncode == 0:
        return

    logger.warning(
        "Systemd lockdown service failed or is unavailable. "
        "Falling back to direct script execution."
    )
    script_path = os.path.join(config.WORKSPACE_DIR, "scripts", "kaia-lockdown.sh")
    try:
        fallback = subprocess.run(
            ["/bin/bash", script_path], check=False, timeout=30
        )
    except Exception as e:
        logger.critical("Direct lockdown fallback failed: %s", e)
        raise RuntimeError(f"Emergency lockdown failed: {e}") from e

    if fallback.returncode != 0:
        logger.critical(
            "Direct lockdown fallback exited with status %s", fallback.returncode
        )
        raise RuntimeError(
            f"Emergency lockdown failed: fallback exited with status {fallback.returncode}"
        )


class PolicyGate:
    def __init__(self):
        # Select socket path
        self.socket_path = config.POLICY_GATE_SOCKET
        self.server_socket = None
        self.is_running = False
        self._thread = None
        self._audit_lock = threading.Lock()
        self._firewall_lock = threading.Lock()
        # Per-request count of audit writes that failed (client threads run concurrently).
        self._audit_state = threading.local()
        self._audit_ok = None
        self._client_slots = threading.BoundedSemaphore(self.MAX_IPC_CLIENTS)

    def _reserve_service_restart(self, service_name: str, session_id: str, payload: dict) -> tuple:
        """Atomically enforce the restart rate limit and record the reservation.

        BEGIN IMMEDIATE serializes the count-and-insert across IPC worker threads
        and even across multiple processes sharing the SQLite ledger. Any storage
        or query failure denies the restart rather than silently resetting the count.
        Returns (reserved, limit_exceeded, message).
        """
        import sqlite3

        conn = None
        try:
            conn = sqlite3.connect(config.SECURITY_DB_PATH, timeout=2.0)
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            time_threshold = (
                datetime.now(UTC) - timedelta(
                    seconds=config.RESTART_MAX_FREQUENCY_WINDOW_SECONDS
                )
            ).isoformat().replace("+00:00", "Z")
            cursor.execute(
                """
                SELECT COUNT(*) FROM security_events
                WHERE type = 'service_restart_event' AND timestamp >= ?
                """,
                (time_threshold,),
            )
            row = cursor.fetchone()
            if (
                not row
                or isinstance(row[0], bool)
                or not isinstance(row[0], int)
                or row[0] < 0
            ):
                raise ValueError("restart event count query returned an invalid result")

            restart_count = row[0]
            if restart_count >= config.RESTART_MAX_FREQUENCY_COUNT:
                conn.rollback()
                return (
                    False,
                    True,
                    "Restart frequency threshold exceeded "
                    f"(max {config.RESTART_MAX_FREQUENCY_COUNT} per "
                    f"{config.RESTART_MAX_FREQUENCY_WINDOW_SECONDS}s).",
                )

            timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            event_id = new_event_id()
            payload_hash = hashlib.sha256(str(payload).encode()).hexdigest()
            cursor.execute(
                """
                INSERT INTO security_events
                    (event_id, timestamp, type, source, actor, payload_hash, disposition, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    timestamp,
                    "service_restart_event",
                    "policy_gate",
                    "kaiacord",
                    payload_hash,
                    "approved",
                    str(session_id)[:128],
                ),
            )
            conn.commit()
            return True, False, ""
        except Exception as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            logger.error(
                "Could not enforce/reserve service restart frequency for %s; denying restart: %s",
                service_name,
                exc,
            )
            return (
                False,
                False,
                "Unable to verify restart frequency; service restart denied.",
            )
        finally:
            if conn is not None:
                conn.close()

    def start(self):
        """Starts the Unix socket policy gate daemon."""
        self.is_running = True
        try:
            start_script_sentinel()
        except Exception as e:
            logger.error(f"Failed to start Script Sentinel watchdog: {e}")
        self._thread = threading.Thread(target=self._run_server, daemon=True)
        self._thread.start()
        logger.info("Policy Gate thread started.")

    def stop(self):
        """Stops the daemon."""
        self.is_running = False
        try:
            stop_script_sentinel()
        except Exception as e:
            logger.error(f"Failed to stop Script Sentinel watchdog: {e}")
        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("Policy Gate stopped.")

    def _run_server(self):
        """Binds and listens to the Unix Domain Socket."""
        # Handle run directory setup
        socket_dir = os.path.dirname(self.socket_path)
        try:
            os.makedirs(socket_dir, exist_ok=True)
        except PermissionError:
            # The production daemon is privileged. It must never move its IPC
            # endpoint into shared /tmp when the runtime directory is unhealthy.
            if os.geteuid() == 0:
                logger.critical(
                    "Permission denied for %s; refusing to expose the root Policy Gate "
                    "through a temporary fallback socket.",
                    socket_dir,
                )
                self.is_running = False
                return

            self.socket_path = config.POLICY_GATE_SOCKET_FALLBACK
            socket_dir = os.path.dirname(self.socket_path)
            try:
                os.makedirs(socket_dir, mode=0o700, exist_ok=True)
                directory_stat = os.lstat(socket_dir)
                directory_mode = stat.S_IMODE(directory_stat.st_mode)
                if (
                    not stat.S_ISDIR(directory_stat.st_mode)
                    or directory_stat.st_uid != os.geteuid()
                    or directory_mode & 0o077
                    or directory_mode & 0o300 != 0o300
                ):
                    raise PermissionError(
                        "fallback socket directory must be owned by the current user "
                        "and private (0700)"
                    )
            except OSError as e:
                logger.critical(
                    "Cannot safely prepare the per-user Policy Gate fallback directory %s: %s",
                    socket_dir,
                    e,
                )
                self.is_running = False
                return

        # Remove existing socket file if present
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError as e:
                logger.critical(f"Failed to remove existing socket file: {e}")
                control_health.report("policy_gate", "failed", f"cannot replace {self.socket_path}: {e}")
                self.is_running = False
                return

        self.server_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.server_socket.bind(self.socket_path)
            # Make readable and writable by other local processes in group
            os.chmod(self.socket_path, 0o660)
            try:
                import grp
                gid = grp.getgrnam("kaiacord").gr_gid
                os.chown(self.socket_path, -1, gid)
                logger.info(f"Socket group ownership set to 'kaiacord' (GID: {gid})")
            except Exception as e:
                logger.warning(f"Could not change socket group ownership to 'kaiacord': {e}")
            self.server_socket.listen(5)
            logger.info(f"Policy Gate listening on Unix socket: {self.socket_path}")
        except Exception as e:
            logger.critical(f"Failed to bind socket {self.socket_path}: {e}")
            control_health.report("policy_gate", "failed", f"cannot bind {self.socket_path}: {e}")
            self.is_running = False
            return

        control_health.report("policy_gate", "active", f"listening on {self.socket_path}",
                              heartbeat_interval=5.0)
        self.server_socket.settimeout(1.0)
        while self.is_running:
            control_health.heartbeat("policy_gate")
            try:
                conn, _ = self.server_socket.accept()
                if not self._client_slots.acquire(blocking=False):
                    logger.warning("Policy Gate IPC client limit reached; rejecting connection")
                    conn.close()
                    continue
                try:
                    threading.Thread(
                        target=self._handle_client_with_slot,
                        args=(conn,),
                        daemon=True,
                    ).start()
                except Exception:
                    self._client_slots.release()
                    conn.close()
                    raise
            except socket.timeout:
                continue
            except Exception as e:
                if not self.is_running or self.server_socket.fileno() < 0:
                    break
                # Out of descriptors, threads or memory for a moment: leaving the
                # loop here ended the whole gate, monitors and all.
                logger.error(f"Error accepting socket connection: {e}")
                time.sleep(0.2)

    MAX_IPC_FRAME_BYTES = 1024 * 1024
    MAX_IPC_RESPONSE_BYTES = 4 * 1024 * 1024
    MAX_IPC_FRAME_READ_SECONDS = 5.0
    MAX_IPC_CLIENTS = 16

    def _handle_client_with_slot(self, conn):
        try:
            self._handle_client(conn)
        finally:
            self._client_slots.release()

    def _read_frame(self, conn):
        # Enforce one deadline for the whole frame, not a fresh timeout for each
        # recv(). Otherwise a client can drip bytes just before every timeout and
        # occupy one of the small fixed worker slots indefinitely.
        deadline = time.monotonic() + self.MAX_IPC_FRAME_READ_SECONDS

        def read_exactly(size):
            data = bytearray()
            while len(data) < size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("IPC frame read deadline exceeded")
                conn.settimeout(remaining)
                packet = conn.recv(min(65536, size - len(data)))
                if not packet:
                    return None
                data.extend(packet)
            return data

        header = read_exactly(4)
        if header is None:
            return None
        length = int.from_bytes(header, byteorder="big")
        if length <= 0 or length > self.MAX_IPC_FRAME_BYTES:
            raise ValueError(
                f"Invalid IPC frame length {length}; maximum is "
                f"{self.MAX_IPC_FRAME_BYTES} bytes"
            )

        payload_data = read_exactly(length)
        if payload_data is None:
            return None

        payload = json.loads(payload_data.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("IPC request must be a JSON object")
        return payload

    def _write_frame(self, conn, response_dict):
        payload_bytes = json.dumps(response_dict).encode('utf-8')
        if len(payload_bytes) > self.MAX_IPC_RESPONSE_BYTES:
            logger.warning(
                "Policy Gate IPC response exceeded %d bytes; returning a bounded error frame.",
                self.MAX_IPC_RESPONSE_BYTES,
            )
            response_dict = {
                "request_id": response_dict.get("request_id", ""),
                "approved": False,
                "executor_response": {
                    "status": "error",
                    "message": (
                        "Policy Gate IPC response exceeded the "
                        f"{self.MAX_IPC_RESPONSE_BYTES}-byte safety limit."
                    ),
                },
                "audit_id": response_dict.get("audit_id", ""),
            }
            payload_bytes = json.dumps(response_dict).encode('utf-8')
        header = len(payload_bytes).to_bytes(4, byteorder='big')
        conn.sendall(header + payload_bytes)
    def _handle_client(self, conn):
        """Handles a single connection transaction."""
        conn.settimeout(5.0)
        try:
            request_payload = self._read_frame(conn)
            if not request_payload:
                return
            # Restore a fresh bounded write timeout after the absolute read deadline.
            conn.settimeout(5.0)

            # Validate the envelope before flattening untrusted local IPC data.
            action = request_payload.get("action")
            nested_payload = request_payload.get("payload", {})
            if not isinstance(action, str) or not action:
                raise ValueError("IPC action must be a non-empty string")
            if not isinstance(nested_payload, dict):
                raise ValueError("IPC payload must be a JSON object")
            reserved = {"action", "capability_token"}.intersection(nested_payload)
            if reserved:
                raise ValueError(
                    "IPC payload may not override envelope fields: "
                    + ", ".join(sorted(reserved))
                )

            flat_payload = {
                **nested_payload,
                "action": action,
                "capability_token": request_payload.get("capability_token"),
            }

            response = self.evaluate_and_execute(flat_payload)

            # The bridge consumes this boolean as operation success.
            import uuid
            approved = response.get("status") == "success"
            audit_id = "audit_" + str(uuid.uuid4())
            nested_response = {
                "request_id": request_payload.get("request_id", str(uuid.uuid4())),
                "approved": approved,
                "executor_response": response,
                "audit_id": audit_id
            }
            
            self._write_frame(conn, nested_response)

        except Exception as e:
            logger.error(f"Exception handling client connection: {e}")
            try:
                import uuid
                err_resp = {
                    "request_id": str(uuid.uuid4()),
                    "approved": False,
                    "executor_response": {"status": "error", "message": f"Internal policy gate error: {e}"},
                    "audit_id": "audit_" + str(uuid.uuid4())
                }
                self._write_frame(conn, err_resp)
            except Exception:
                pass
        finally:
            conn.close()

    # Actions that change the host. They are refused when the audit ledger cannot
    # be appended to: a block applied without its ledger record is live but gone
    # at the next reboot (the ledger is what kaia-restore-blocks replays), and an
    # unaudited change breaks INV-008. Emergency lockdown (containment) and
    # read-only diagnostics stay available.
    MUTATING_ACTIONS = frozenset({
        "add_rule", "block_ip", "unblock_ip", "restart_service", "write_file", "run_script",
    })

    @staticmethod
    def audit_ledger_available() -> tuple:
        """(True, None) if the ledger can be opened for append without following a symlink."""
        try:
            with open_audit_ledger(config.AUDIT_LOG_PATH):
                return True, None
        except OSError as e:
            return False, str(e)

    def evaluate_and_execute(self, payload: dict) -> dict:
        """Dispatch one request; an executed change that could not be audited is an error."""
        self._audit_state.failures = 0
        # Boot replay depends on ledger order matching the live changes. Take
        # the lock before checking token expiry, so queued requests cannot act
        # on a token that expired while another worker was changing the rules.
        if payload.get("action") in ("block_ip", "unblock_ip"):
            with self._firewall_lock:
                result = self._evaluate_and_execute(payload)
        else:
            result = self._evaluate_and_execute(payload)
        if (
            payload.get("action") in self.MUTATING_ACTIONS
            and self._audit_state.failures
            and isinstance(result, dict)
            and result.get("status") == "success"
        ):
            logger.critical(
                "Action %s executed but its audit record could not be written; "
                "it is not in the ledger (and a block would not survive a reboot).",
                payload.get("action"),
            )
            result = dict(result, status="error",
                          message="Executed, but the audit ledger could not record it; see the journal.")
        return result

    def _evaluate_and_execute(self, payload: dict) -> dict:
        """
        Enforces schemas, validates capability tokens, checks static limits,
        executes host actions, logs to audit ledger, and logs failures to security DB.
        """
        action = payload.get("action")
        session_id = payload.get("session_id", "default_session")
        cap_token = payload.get("capability_token")

        if action == "lockdown":
            # Lockdown is destructive and can disrupt all network traffic. The
            # web bridge issues a short-lived diagnostics token scoped to this
            # exact emergency action; do not let socket access alone trigger it.
            if not cap_token:
                self._log_audit(payload, "denied", reason="Missing capability token for lockdown.")
                return {"status": "denied", "message": "Missing capability token for lockdown."}
            ok_tok, err_tok = verify_capability_token(
                cap_token, "diagnostics", "lockdown_confirm", consume_token=True
            )
            if not ok_tok:
                self._log_audit(
                    payload, "denied",
                    reason=f"Invalid lockdown capability token: {err_tok}",
                )
                log_security_event(
                    "invalid_capability_token", "policy_gate", "kaiacord",
                    hashlib.sha256(str(payload).encode()).hexdigest(),
                    "blocked", session_id,
                )
                return {
                    "status": "denied",
                    "message": f"Invalid lockdown capability token: {err_tok}",
                }
            try:
                trigger_lockdown("operator_command")
            except RuntimeError as exc:
                self._log_audit(payload, "denied", reason=str(exc))
                return {"status": "error", "message": str(exc)}
            self._log_audit(payload, "approved", reason="Valid lockdown capability token.")
            return {"status": "success", "message": "Emergency lockdown activated."}

        # Restrictiveness Lattice and Capability Intersection Checks
        try:
            g_idx = config.LATTICE_LEVELS.index(config.GLOBAL_LATTICE_LEVEL)
            w_idx = config.LATTICE_LEVELS.index(config.WORKSPACE_LATTICE_LEVEL)
            effective_idx = max(g_idx, w_idx)
            effective_level = config.LATTICE_LEVELS[effective_idx]
            payload["effective_lattice_level"] = effective_level
        except Exception as e:
            logger.error(f"Failed to resolve lattice levels: {e}")
            payload["effective_lattice_level"] = "bwrap"

        if action in self.MUTATING_ACTIONS:
            available, why = self.audit_ledger_available()
            if not available:
                logger.critical("Refusing %s: the audit ledger cannot be written (%s)", action, why)
                self._report_audit_health(False, why)
                log_security_event("audit_ledger_unavailable", "policy_gate", "kaiacord",
                                   hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                return {"status": "denied",
                        "message": "The audit ledger cannot be written; refusing to act unaudited."}

        effective_permissions = config.GLOBAL_PERMISSIONS.intersection(config.WORKSPACE_PERMISSIONS)
        if action not in effective_permissions:
            self._log_audit(payload, "denied", reason=f"Lattice violation: action '{action}' is blocked by security policy.")
            log_security_event("lattice_permission_violation", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
            return {"status": "denied", "message": f"Lattice violation: action '{action}' is blocked by security policy."}

        try:
            # 1. Schema Validation (Pydantic models)
            if action == "diagnostics":
                req = DiagnosticsRequest(**payload)
                # Static regex filter for args
                ok, res = sanitize_args(req.args)
                if not ok:
                    self._log_audit(req, "denied", reason=res)
                    log_security_event("regex_filter_violation", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": res}
                
                # Exec diagnostics (Green Tier: token is optional)
                if req.capability_token:
                    ok_tok, err_tok = verify_capability_token(req.capability_token, "diagnostics", req.query_type, consume_token=True)
                    if not ok_tok:
                        self._log_audit(req, "denied", reason=f"Invalid capability token: {err_tok}")
                        log_security_event("invalid_capability_token", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                        return {"status": "denied", "message": f"Invalid capability token: {err_tok}"}

                success, stdout, stderr = HostExecutor.execute_diagnostics(req.query_type, req.args)
                self._log_audit(req, "approved" if success else "denied", executor="HostExecutor.execute_diagnostics")
                return {"status": "success" if success else "error", "stdout": stdout, "stderr": stderr}

            elif action == "add_rule":
                if not cap_token:
                    self._log_audit(payload, "denied", reason="Missing capability token.")
                    return {"status": "denied", "message": "Missing capability token."}
                try:
                    from security.rule_engine import RuleEngine
                    from security.schemas import IocRuleRequest
                    rule_fields = {k: v for k, v in payload.items() if k not in ("action", "capability_token", "session_id")}
                    rule_req = IocRuleRequest(**rule_fields)
                    
                    ok_tok, err_tok = verify_capability_token(cap_token, "write_file", f"rules/{rule_req.rule_name}.yar", consume_token=True)
                    if not ok_tok:
                        self._log_audit(payload, "denied", reason=f"Invalid capability token: {err_tok}")
                        log_security_event("invalid_capability_token", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                        return {"status": "denied", "message": f"Invalid capability token: {err_tok}"}
                    
                    engine = RuleEngine.get_instance()
                    ok, err = engine.add_rule(
                        rule_name=rule_req.rule_name,
                        author=rule_req.author,
                        threat_description=rule_req.threat_description,
                        target_ioc_indicator=rule_req.target_ioc_indicator,
                        mitre_framework_id=rule_req.mitre_framework_id
                    )
                    if ok:
                        self._log_audit(payload, "approved", reason="YARA rule compiled and stored successfully.")
                        return {"status": "success", "message": "YARA rule compiled, validated, and saved successfully."}
                    else:
                        self._log_audit(payload, "denied", reason=f"Validation failed: {err}")
                        return {"status": "error", "message": f"Validation failed: {err}"}
                except ValidationError:
                    raise
                except Exception as e:
                    self._log_audit(payload, "denied", reason=f"Rule parsing exception: {e}")
                    return {"status": "error", "message": f"Rule compilation failed: {e}"}

            elif action == "block_ip":
                req = MitigationRequest(**payload)
                # Verify required Capability Token
                ok_tok, err_tok = verify_capability_token(req.capability_token, "block_ip", req.target_ip, consume_token=True)
                if not ok_tok:
                    self._log_audit(req, "denied", reason=f"Token verification failed: {err_tok}")
                    log_security_event("unauthorized_mitigation_attempt", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Token verification failed: {err_tok}"}

                success, stdout, stderr = HostExecutor.execute_mitigation(req.target_ip, req.protocol, req.port)
                self._log_audit(req, "approved" if success else "denied", executor="HostExecutor.execute_mitigation")
                if success:
                    log_security_event("block_ip", "policy_gate", req.target_ip, hashlib.sha256(str(payload).encode()).hexdigest(), "approved", session_id)
                return {"status": "success" if success else "error", "stdout": stdout, "stderr": stderr}

            elif action == "unblock_ip":
                req = UnblockRequest(**payload)
                ok_tok, err_tok = verify_capability_token(
                    req.capability_token, "unblock_ip", req.target_ip, consume_token=True
                )
                if not ok_tok:
                    self._log_audit(
                        req, "denied", reason=f"Token verification failed: {err_tok}"
                    )
                    log_security_event(
                        "unauthorized_unmitigation_attempt", "policy_gate", req.target_ip,
                        hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id,
                    )
                    return {"status": "denied", "message": f"Token verification failed: {err_tok}"}

                success, stdout, stderr = HostExecutor.execute_unmitigation(
                    req.target_ip, req.protocol, req.port
                )
                self._log_audit(
                    req,
                    "approved" if success else "denied",
                    executor="HostExecutor.execute_unmitigation",
                    reason="Firewall rule removed or already absent." if success else stderr,
                )
                if success:
                    log_security_event(
                        "unblock_ip", "policy_gate", req.target_ip,
                        hashlib.sha256(str(payload).encode()).hexdigest(), "approved", session_id,
                    )
                else:
                    log_security_event(
                        "unblock_ip_failed", "policy_gate", req.target_ip,
                        hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id,
                    )
                return {
                    "status": "success" if success else "error",
                    "stdout": stdout,
                    "stderr": stderr,
                }

            elif action == "restart_service":
                req = ServiceControlRequest(**payload)
                # Verify required Capability Token
                ok_tok, err_tok = verify_capability_token(req.capability_token, "restart_service", req.service_name, consume_token=True)
                if not ok_tok:
                    self._log_audit(req, "denied", reason=f"Token verification failed: {err_tok}")
                    log_security_event("unauthorized_restart_attempt", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Token verification failed: {err_tok}"}

                # Deterministic Evaluator checks service allowlist before execution
                if req.service_name not in config.SERVICE_RESTART_ALLOWLIST:
                    self._log_audit(req, "denied", reason=f"Service '{req.service_name}' is not in the allowed services list.")
                    log_security_event("unauthorized_service_restart_attempt", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Service '{req.service_name}' is not in the allowed services list."}

                # Check service health status via D-Bus / telemetry
                from security.telemetry_daemon import get_systemd_unit_status
                status = get_systemd_unit_status(f"{req.service_name}.service")

                # A missing/malformed status is not evidence that the service is
                # degraded. Fail closed rather than turning a telemetry failure
                # into permission to restart a potentially healthy service.
                # The probe returns literal "unknown" strings when both
                # transports fail. Only a loaded, stopped or failed service
                # provides affirmative evidence that a restart is appropriate.
                if not isinstance(status, dict):
                    status = {}
                states = (status.get("active_state"), status.get("sub_state"))
                healthy = states == ("active", "running")
                if not healthy and (status.get("load_state") != "loaded" or
                                    states not in (("inactive", "dead"), ("failed", "failed"))):
                    message = (
                        f"Cannot determine health of {req.service_name}; "
                        "service restart denied."
                    )
                    self._log_audit(req, "denied", reason=message)
                    log_security_event(
                        "service_restart_health_unknown",
                        "policy_gate",
                        "kaiacord",
                        hashlib.sha256(str(payload).encode()).hexdigest(),
                        "blocked",
                        session_id,
                    )
                    return {"status": "denied", "message": message}

                # Session IDs are caller-controlled correlation metadata, not a
                # security boundary. A "test" label must never bypass this guard.
                if healthy:
                    self._log_audit(req, "denied", reason=f"Service '{req.service_name}' is healthy and running. Restart denied.")
                    log_security_event("restart_healthy_service_blocked", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Service '{req.service_name}' is healthy. Restart denied."}

                # Reserve the restart slot only after the service is confirmed degraded.
                # Reservation is atomic with the count query; if the audit DB is
                # unavailable, deny instead of bypassing the configured restart limit.
                reserved, limit_exceeded, reservation_error = self._reserve_service_restart(
                    req.service_name, session_id, payload
                )
                if not reserved:
                    self._log_audit(req, "denied", reason=reservation_error)
                    if limit_exceeded:
                        log_security_event(
                            "restart_frequency_exceeded",
                            "policy_gate",
                            "kaiacord",
                            hashlib.sha256(str(payload).encode()).hexdigest(),
                            "blocked",
                            session_id,
                        )
                        return {"status": "denied", "message": reservation_error}
                    return {"status": "error", "message": reservation_error}

                success, stdout, stderr = HostExecutor.execute_service_control(req.service_name)
                self._log_audit(req, "approved" if success else "denied", executor="HostExecutor.execute_service_control")
                return {"status": "success" if success else "error", "stdout": stdout, "stderr": stderr}

            elif action == "write_file":
                req = StateModificationRequest(**payload)
                # Verify required Capability Token
                ok_tok, err_tok = verify_capability_token(req.capability_token, "write_file", req.filepath, consume_token=True)
                if not ok_tok:
                    self._log_audit(req, "denied", reason=f"Token verification failed: {err_tok}")
                    log_security_event("unauthorized_file_write_attempt", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Token verification failed: {err_tok}"}

                success, stdout, stderr = HostExecutor.execute_state_modification(req.filepath, req.content)
                self._log_audit(req, "approved" if success else "denied", executor="HostExecutor.execute_state_modification")
                if not success:
                    log_security_event("file_write_violation", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": stderr}
                return {"status": "success", "stdout": stdout, "stderr": stderr}

            elif action == "run_script":
                req = ScriptExecutionRequest(**payload)
                # Verify required Capability Token
                ok_tok, err_tok = verify_capability_token(req.capability_token, "run_script", req.script_name, consume_token=True)
                if not ok_tok:
                    self._log_audit(req, "denied", reason=f"Token verification failed: {err_tok}")
                    log_security_event("unauthorized_script_run_attempt", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Token verification failed: {err_tok}"}

                # Deterministic check: script must be in config.SCRIPT_ALLOWLIST
                if req.script_name not in config.SCRIPT_ALLOWLIST:
                    self._log_audit(req, "denied", reason=f"Script '{req.script_name}' is not in the allowed scripts list.")
                    log_security_event("unallowed_script_run_attempt", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                    return {"status": "denied", "message": f"Script '{req.script_name}' is not in the allowed scripts list."}

                success, stdout, stderr = HostExecutor.execute_script(req.script_name, effective_level=payload.get("effective_lattice_level"))
                self._log_audit(req, "approved" if success else "denied", executor="HostExecutor.execute_script")
                return {"status": "success" if success else "error", "stdout": stdout, "stderr": stderr}

            else:
                self._log_audit(payload, "denied", reason="Unsupported action.")
                log_security_event("unknown_action_denied", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
                return {"status": "denied", "message": f"Action category '{action}' is blocked or unsupported."}

        except ValidationError as e:
            # Pydantic includes the original input (including credentials)
            # in its default errors, even for a missing unrelated field.
            errors = e.errors(include_input=False, include_url=False, include_context=False)
            reason = "Schema validation failure: " + "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'request'}: {error['msg']}"
                for error in errors[:8]
            )
            logger.error("%s", reason)
            self._log_audit({"action": action, "session_id": session_id if isinstance(session_id, str)
                             else "invalid_session"}, "denied", reason=reason)
            log_security_event("schema_validation_failure", "policy_gate", "kaiacord", hashlib.sha256(str(payload).encode()).hexdigest(), "blocked", session_id)
            return {"status": "denied", "message": reason}
        except Exception as e:
            logger.error(f"Unexpected error in policy evaluator: {e}", exc_info=True)
            return {"status": "error", "message": f"Policy evaluator error: {e}"}

    def _log_audit(self, request, result: str, reason: str = None, executor: str = None):
        """Appends to the audit ledger in a thread-safe manner."""
        with self._audit_lock:
            try:
                if hasattr(request, "model_dump"):
                    req_dict = request.model_dump()
                    cap_token = getattr(request, "capability_token", None)
                    sess_id = request.session_id
                else:
                    req_dict = dict(request)
                    cap_token = req_dict.get("capability_token")
                    sess_id = req_dict.get("session_id", "default_session")

                # Capability tokens are bearer credentials. Keep scope, expiry and
                # a one-way fingerprint for audit correlation, but never persist the
                # raw JSON token or its HMAC signature in either audit field.
                token_metadata = None
                if isinstance(cap_token, str) and cap_token:
                    try:
                        parsed_token = json.loads(cap_token)
                        if isinstance(parsed_token, dict):
                            token_metadata_dict = {
                                key: parsed_token[key]
                                for key in ("capability", "target", "issued_at", "expires", "issued_by")
                                if isinstance(parsed_token.get(key), str)
                            }
                            token_metadata_dict["fingerprint"] = hashlib.sha256(
                                cap_token.encode("utf-8")
                            ).hexdigest()
                            token_metadata = json.dumps(
                                token_metadata_dict, sort_keys=True, separators=(",", ":")
                            )
                    except (TypeError, ValueError, RecursionError):
                        logger.warning("Could not parse capability token metadata for audit record")

                # The structured request is logged too, so redact its token copy as well.
                if "capability_token" in req_dict:
                    req_dict["capability_token"] = "[REDACTED]" if cap_token else None

                record = AuditRecord(
                    request=req_dict,
                    capability_token=None,
                    capability_token_metadata=token_metadata,
                    result=result,
                    reason=reason,
                    executor=executor,
                    session_id=sess_id
                )
                
                # Append-only JSONL. No-follow: a symlink planted at the ledger
                # path must not redirect the gate's root-owned writes.
                line = (record.model_dump_json() + "\n").encode("utf-8")
                if (len(line) > MAX_LEDGER_LINE_BYTES and result == "approved"
                        and isinstance(request, (MitigationRequest, UnblockRequest))):
                    # Boot replay deliberately skips large lines. Keep the exact
                    # scope and a digest of the original redacted audit data.
                    record.request = request.model_dump(include={"action", "target_ip", "protocol", "port"})
                    record.request["redacted_record_sha256"] = hashlib.sha256(line).hexdigest()
                    record.session_id = "sha256:" + hashlib.sha256(sess_id.encode()).hexdigest()
                    if token_metadata and len(token_metadata) > 4096:
                        record.capability_token_metadata = json.dumps({
                            "fingerprint": hashlib.sha256(cap_token.encode()).hexdigest(),
                        })
                    line = (record.model_dump_json() + "\n").encode("utf-8")
                with open_audit_ledger(config.AUDIT_LOG_PATH) as (fd, size):
                    if size and os.pread(fd, 1, size - 1) != b"\n":
                        logger.warning("Preserving an unterminated audit row before appending a new record")
                        line = b"\n" + line
                    view = memoryview(line)
                    while view:
                        written = os.write(fd, view)
                        if written <= 0:
                            raise OSError("audit ledger write made no progress")
                        view = view[written:]
                self._report_audit_health(True, "")
                return True
            except Exception as e:
                self._audit_state.failures = getattr(self._audit_state, "failures", 0) + 1
                # Never log the request itself: it can carry a raw capability token.
                action = getattr(request, "action", None) or (
                    request.get("action") if isinstance(request, dict) else None)
                logger.critical(
                    "Failed to write audit ledger: action=%s result=%s reason=%s executor=%s: %s",
                    action, result, reason, executor, e,
                )
                self._report_audit_health(False, str(e))
                return False

    def _report_audit_health(self, ok: bool, detail: str) -> None:
        if self._audit_ok is ok:
            return
        self._audit_ok = ok
        control_health.report("audit_ledger", "active" if ok else "failed",
                              "appending" if ok else f"cannot append: {detail}")


if __name__ == "__main__":
    import sys
    # First, so that what the database and the monitors say while they start is
    # in the journal and the log file as well.
    from logging.handlers import RotatingFileHandler
    os.makedirs(os.path.dirname(config.LOG_FILE_PATH), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            RotatingFileHandler(config.LOG_FILE_PATH, maxBytes=5*1024*1024, backupCount=3),
            logging.StreamHandler(sys.stdout)
        ]
    )

    import security.db
    from security.tamper_detection import TamperDetector
    from security.rule_engine import RuleEngine
    from security.fim_daemon import FIMDaemon
    from security.ebpf_telemetry import EBPFTelemetryEngine
    from security.network_discovery import PassiveDiscoveryEngine
    from security.honeypot import HoneypotCoordinator
    from security.supply_chain_monitor import PacmanLogMonitor
    
    # Every control this daemon runs starts as "failed" until it reports for
    # itself, so one that never gets that far is published as failed rather
    # than silently missing from the file.
    for _name in control_health.GATE_CONTROLS:
        control_health.report(_name, "failed", "did not report its state at startup")

    # Initialize security DB
    security.db.initialize_db()
    security.db.hold_open()

    # Package monitoring is observational; an absent/unreadable pacman.log is
    # reported by the collector and must not prevent the Policy Gate starting.
    pacman_monitor = PacmanLogMonitor()
    pacman_monitor.start()
    control_health.report("pacman_monitor", "active", "following pacman.log transactions",
                          heartbeat_interval=pacman_monitor.poll_interval)

    # Installed-content attestation of setuid binaries, PAM, the loader and the
    # executor's binaries against pacman's records. Alert-only.
    from security.package_attestation import PackageAttestationMonitor
    package_attestation = PackageAttestationMonitor()
    package_attestation.start()

    # Credentials (the live signing secret above all) must never appear in
    # what Kaia writes or ships. Alert-only; values are never logged.
    from security.secret_exposure import SecretExposureMonitor
    secret_exposure = SecretExposureMonitor(
        scopes=[str(config.STATE_DIR), str(config.LOG_DIR), config.WORKSPACE_DIR],
        live_secret=config.CAPABILITY_TOKEN_SECRET,
    )
    secret_exposure.start()
    
    detector = TamperDetector()
    detector.start()
    
    # Initialize YARA Rule Engine
    rule_engine = RuleEngine.get_instance()
    
    # Initialize and start FIMDaemon
    fim = FIMDaemon(yara_scanner=rule_engine.scanner)
    fim_started = fim.start()
    if not fim_started:
        logger.warning("FIMDaemon could not start. Falling back to watchdog script sentinel.")
        start_script_sentinel()
        import errno as _errno
        if getattr(fim, "start_errno", None) == _errno.EPERM:
            # By design: CAP_SYS_ADMIN is not granted to the gate (it is close to
            # full root). fanotify FIM is therefore not provisioned here: "off",
            # not a fault. The watchdog script sentinel still covers the workspace.
            control_health.report(
                "fim", "off",
                "fanotify FIM not provisioned: the gate is deliberately not granted CAP_SYS_ADMIN; "
                "watchdog script sentinel covers the workspace (no YARA on file events)",
            )
        else:
            control_health.report(
                "fim", "degraded",
                "fanotify did not start (see the journal); "
                "watchdog script sentinel on the workspace only, no YARA on file events",
            )
    else:
        # Register reload callback to dynamically update FIM rules on rule addition
        rule_engine.register_reload_callback(fim.reload_rules)

    # Initialize and start eBPF telemetry engine
    ebpf = EBPFTelemetryEngine.get_instance()
    from security.behaviour_baseline import (ExecBaseline, ConnBaseline, FILE_NAME as EXEC_BASELINE_FILE,
                                             CONN_FILE_NAME)
    ebpf.exec_baseline = ExecBaseline(os.path.join(str(config.STATE_DIR), EXEC_BASELINE_FILE))
    ebpf.conn_baseline = ConnBaseline(os.path.join(str(config.STATE_DIR), CONN_FILE_NAME))
    from security.behaviour_baseline import DeletionRateBaseline, DELETE_FILE_NAME
    ebpf.delete_baseline = DeletionRateBaseline(os.path.join(str(config.STATE_DIR), DELETE_FILE_NAME))
    from security.behaviour_baseline import KernelBaseline, RareAlerts, KERNEL_FILE_NAME
    from security.ebpf_telemetry import loaded_modules
    ebpf.kernel_baseline = KernelBaseline(os.path.join(str(config.STATE_DIR), KERNEL_FILE_NAME))
    ebpf.kernel_baseline.know_modules(loaded_modules())
    ebpf.rare_alerts = RareAlerts()
    ebpf.start()

    # Hidden processes and modules, and what BPF code left behind. Alert-only.
    from security.kernel_watch import KernelWatch, STATE_FILENAME as KERNEL_WATCH_FILE
    kernel_watch = KernelWatch(os.path.join(str(config.STATE_DIR), KERNEL_WATCH_FILE), recent_pids=ebpf.get_recent_pids)
    kernel_watch.start()

    # The places that start programs by themselves. Alert-only.
    from security.persistence_watch import PersistenceMonitor, STATE_FILENAME as PERSISTENCE_FILE
    persistence = PersistenceMonitor(os.path.join(str(config.STATE_DIR), PERSISTENCE_FILE))
    persistence.start()

    # Initialize and start Passive Discovery
    discovery = PassiveDiscoveryEngine.get_instance()
    if not discovery.start():
        control_health.report("discovery", "failed", "did not start (asset database); see the journal")

    # Initialize and start Honeypot coordinator
    # Recent eBPF events for the HUD, which cannot load probes itself.
    from security.telemetry_publish import TelemetryPublisher, FILE_NAME as TELEMETRY_FILE
    telemetry_publisher = TelemetryPublisher(ebpf, os.path.join(str(config.STATE_DIR), TELEMETRY_FILE))
    telemetry_publisher.start()

    honeypots = HoneypotCoordinator.get_instance()
    honeypots.start(ebpf_engine=ebpf)
    
    # Tripwires on the local network (KAIA_LAN_SENSORS); the gate asks, they never call.
    from security import lan_sensors
    lan_sensor_monitor = lan_sensors.start_from_environment(config.CAPABILITY_TOKEN_SECRET, ebpf)

    # Publish every control's state for the HUD and kaia-health-check.timer.
    # The gate reads the firewall itself and publishes it, so the dashboards do
    # not send an audited request every few seconds to learn it (#105).
    from security.firewall_state import FirewallStateMonitor, FILE_NAME as FIREWALL_STATE_FILE
    firewall_state = FirewallStateMonitor(
        os.path.join(str(config.STATE_DIR), FIREWALL_STATE_FILE),
        read_ruleset=lambda: HostExecutor.execute_diagnostics("nft_list", []),
    )
    firewall_state.start()

    # Recent, restorable backup (checked against the live system, every 6 h).
    from security.backup_check import BackupMonitor
    backup_monitor = BackupMonitor()
    backup_monitor.start()

    # Persist the exec baseline and report it, alongside the health publisher.
    def _exec_baseline_loop(stop=threading.Event()):
        while not stop.wait(60.0):
            for name, baseline in (("exec_baseline", ebpf.exec_baseline), ("conn_baseline", ebpf.conn_baseline),
                                   ("delete_rate_baseline", ebpf.delete_baseline),
                                   ("kernel_baseline", ebpf.kernel_baseline)):
                if baseline is None:
                    continue
                baseline.persist()
                control_health.report(name, *baseline.health(), heartbeat_interval=60.0)
    control_health.report("exec_baseline", *ebpf.exec_baseline.health(), heartbeat_interval=60.0)
    control_health.report("conn_baseline", *ebpf.conn_baseline.health(), heartbeat_interval=60.0)
    control_health.report("delete_rate_baseline", *ebpf.delete_baseline.health(), heartbeat_interval=60.0)
    control_health.report("kernel_baseline", *ebpf.kernel_baseline.health(), heartbeat_interval=60.0)
    threading.Thread(target=_exec_baseline_loop, daemon=True, name="exec-baseline").start()

    # The first write waits one interval, so it follows the socket bind below.
    health_publisher = control_health.HealthPublisher(config.CONTROL_HEALTH_PATH)
    health_publisher.start(publish_now=False)

    gate = PolicyGate()
    ledger_ok, ledger_problem = PolicyGate.audit_ledger_available()
    control_health.report("audit_ledger", "active" if ledger_ok else "failed",
                          "appending" if ledger_ok else f"cannot append: {ledger_problem}")
    logger.info("Starting standalone Policy Gate Daemon...")
    gate.is_running = True
    try:
        gate._run_server()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received, stopping...")
    finally:
        gate.stop()
        detector.stop()
        if fim_started:
            fim.stop()
        else:
            stop_script_sentinel()
        ebpf.stop()
        kernel_watch.stop()
        persistence.stop()
        discovery.stop()
        honeypots.stop()
        lan_sensor_monitor.stop()
        pacman_monitor.stop()
        package_attestation.stop()
        secret_exposure.stop()
        firewall_state.stop()
        backup_monitor.stop()
        telemetry_publisher.stop()
        for _b in (ebpf.exec_baseline, ebpf.conn_baseline, ebpf.delete_baseline, ebpf.kernel_baseline):
            if _b is not None:
                _b.persist(force=True)
        health_publisher.stop()
        security.db.release()
