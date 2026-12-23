"""Length-framed Policy Gate client shared by the CLI and both dashboards."""

import json
import os
import socket
import stat
import time
import uuid
from contextlib import closing

import config

MAX_POLICY_GATE_RESPONSE_BYTES = 4 * 1024 * 1024


class GateOutcomeUnknown(RuntimeError):
    """A request may have reached the gate, but no valid reply arrived."""


def _is_trusted_policy_gate_fallback_socket(sock_path: str) -> bool:
    """Accept a fallback only inside a current-user-owned private directory."""
    try:
        parent = os.path.dirname(os.path.abspath(sock_path))
        directory_stat = os.lstat(parent)
        socket_stat = os.lstat(sock_path)
    except OSError:
        return False

    directory_mode = stat.S_IMODE(directory_stat.st_mode)
    return (
        stat.S_ISDIR(directory_stat.st_mode)
        and directory_stat.st_uid == os.geteuid()
        and not (directory_mode & 0o077)
        and (directory_mode & 0o300) == 0o300
        and stat.S_ISSOCK(socket_stat.st_mode)
        and socket_stat.st_uid == os.geteuid()
        and socket_stat.st_nlink == 1
    )


def _receive(sock, size: int, deadline: float, part: str) -> bytes:
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Policy Gate response timed out")
        sock.settimeout(remaining)
        packet = sock.recv(min(65536, size - len(data)))
        if not packet:
            raise RuntimeError(f"IPC connection closed before response {part}")
        data.extend(packet)
    return bytes(data)


def request_gate(action: str, payload: dict, cap_token: str | None, *, timeout: float = 2.5) -> dict:
    """Return the executor response. Only try another socket before sending."""
    body = json.dumps({
        "request_id": str(uuid.uuid4()),
        "action": action,
        "payload": payload,
        "capability_token": cap_token,
    }).encode("utf-8")
    frame = len(body).to_bytes(4, "big") + body
    last_error = "Policy Gate socket unavailable"
    for index, path in enumerate((config.POLICY_GATE_SOCKET, config.POLICY_GATE_SOCKET_FALLBACK)):
        if index and not _is_trusted_policy_gate_fallback_socket(path):
            continue
        if not os.path.exists(path):
            continue
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as sock:
            sock.settimeout(timeout)
            try:
                sock.connect(path)
            except OSError as exc:
                last_error = str(exc)
                continue

            # The gate may already have acted even if the reply is truncated.
            # Do not replay a request to the fallback after a write attempt.
            try:
                deadline = time.monotonic() + timeout
                sock.sendall(frame)
                length = int.from_bytes(_receive(sock, 4, deadline, "header"), "big")
                if not 0 < length <= MAX_POLICY_GATE_RESPONSE_BYTES:
                    raise ValueError(f"Invalid IPC response frame length {length}")
                response = json.loads(_receive(sock, length, deadline, "payload").decode("utf-8"))
                if not isinstance(response, dict):
                    raise ValueError("IPC response must be a JSON object")
                result = response.get("executor_response")
                if not isinstance(result, dict) or result.get("status") not in ("success", "denied", "error"):
                    raise ValueError("Missing or invalid executor response")
                if response.get("approved") is not (result["status"] == "success"):
                    raise ValueError("Inconsistent gate approval and executor status")
                return result
            except (OSError, ValueError, RuntimeError) as exc:
                raise GateOutcomeUnknown(f"Policy Gate outcome unknown: {exc}") from exc

    raise ConnectionError(f"Policy Gate offline or unreachable: {last_error}")


def send_policy_gate_ipc(action: str, payload: dict, cap_token: str | None = None) -> tuple[bool, dict]:
    """Dashboard API. Preserve the reason from a denial or an executor error."""
    try:
        result = request_gate(action, payload, cap_token)
    except (OSError, GateOutcomeUnknown) as exc:
        return False, {"status": "error", "message": str(exc)}
    return result["status"] == "success", result


def query_gate_diagnostics(query_type: str, args: list | None = None) -> tuple[bool, str]:
    ok, result = send_policy_gate_ipc("diagnostics", {
        "query_type": query_type,
        "args": args or [],
        "justification": "dashboard updates",
        "session_id": "dashboard",
    })
    if ok:
        return True, result.get("stdout", "")
    return False, result.get("message") or result.get("stderr") or "Diagnostics failed"
