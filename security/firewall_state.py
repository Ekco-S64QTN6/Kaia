"""The firewall as the gate sees it, published so the dashboards need not ask.

The dashboards read the ruleset (rule counts, lockdown state) every few seconds.
Each read was a Policy Gate request, and every request is audited, so an open
dashboard wrote thousands of ledger rows a day (#105). Summarising those rows
would make the audit trail incomplete; instead the gate reads the ruleset itself
every FIREWALL_STATE_INTERVAL seconds (an internal observation, like its other
telemetry, not a request) and writes it to ``$STATE_DIR/firewall_state.json``
(atomic, no-follow, 0640, group kaiacord). Every request that is made is still
audited.

Pure parsing helpers live here too. Importable without ``core.config``.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import threading
import time
from typing import Optional, Tuple

from security import control_health

logger = logging.getLogger(__name__)

FILE_NAME = "firewall_state.json"
FIREWALL_STATE_INTERVAL = 10.0
MAX_AGE = 3 * FIREWALL_STATE_INTERVAL
MAX_RULESET_BYTES = 2 * 1024 * 1024
MAX_FILE_BYTES = MAX_RULESET_BYTES + 64 * 1024
MAX_LEDGER_LINE_BYTES = 16 * 1024  # Shared by the gate writer and boot replay.

LOCKDOWN_TABLE_RE = re.compile(r"^\s*table\s+inet\s+kaia_lockdown\s*\{")
KAIA_BLOCK_TABLE_RE = re.compile(r"^\s*table\s+inet\s+kaia_block\s*\{")


def parse_rule_address(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Kaia rules match one host address. They have no interface/zone selector."""
    if not isinstance(value, str) or "%" in value:
        raise ValueError("Invalid IP address: expected an IPv4 or IPv6 literal without a zone")
    try:
        return ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError("Invalid IP address: expected an IPv4 or IPv6 literal") from exc


def validate_rule_scope(protocol: str, port: int | None) -> None:
    """Keep exact removal and creation in agreement, including direct executor calls."""
    if protocol not in ("all", "tcp", "udp"):
        raise ValueError("Invalid protocol")
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("Invalid port")
    if protocol == "all" and port is not None:
        raise ValueError("A port may only be specified with tcp or udp")
    if protocol != "all" and port is None:
        raise ValueError("A port is required when protocol is tcp or udp")


def lockdown_state_from_ruleset(success: bool, ruleset: str) -> str:
    """'active' / 'inactive' from `nft list ruleset` output, 'unknown' without it.

    The lockdown is the presence of `table inet kaia_lockdown` (kaia-lockdown.sh).
    `systemctl is-active kaia-lockdown.service` cannot show it: the unit is a
    oneshot without RemainAfterExit.
    """
    if not success:
        return "unknown"
    for line in (ruleset or "").splitlines():
        if LOCKDOWN_TABLE_RE.match(line):
            return "active"
    return "inactive"


def _kaia_block_rules(ruleset: str) -> list:
    """The drop/reject rules (not chain policies) of `table inet kaia_block`."""
    rules, depth, inside = [], 0, False
    for line in (ruleset or "").splitlines():
        if not inside and KAIA_BLOCK_TABLE_RE.match(line):
            inside, depth = True, 0
        if inside:
            depth += line.count("{") - line.count("}")
            if re.search(r"\b(drop|reject)\b", line) and "policy" not in line:
                rules.append(line)
            if depth <= 0 and "}" in line:
                inside = False
    return rules


def kaia_block_rule_count(ruleset: str) -> int:
    """Blocks in `table inet kaia_block`.

    An address blocked both ways has an inbound and an outbound rule; the
    outbound one (``daddr``) is the same block and is not counted again.
    """
    return sum(not re.search(r"\bdaddr\b", rule) for rule in _kaia_block_rules(ruleset))


def plain_address(text: str) -> str:
    """One spelling per address or network, so a request and a rule can be compared."""
    try:
        network = ipaddress.ip_network(str(text).strip(), strict=False)
    except ValueError:
        return str(text)
    return str(network.network_address if network.num_addresses == 1 else network)


def kaia_blocked_addresses(ruleset: str) -> set:
    """The addresses `table inet kaia_block` drops right now."""
    found = (re.search(r"\b[sd]addr\s+([0-9A-Fa-f:.]+(?:/\d+)?)", rule) for rule in _kaia_block_rules(ruleset))
    return {plain_address(match.group(1)) for match in found if match}


_HOOK = re.compile(r"\bhook\s+(input|forward|output)\b")


def drop_rule_counts(ruleset: str) -> dict:
    """Drop/reject *rules* per hook (input, forward, output), across all tables.

    A chain is classified by its ``type ... hook <name>`` line, not its name,
    and the ``policy drop;`` on that line is a chain default, not a rule: the
    old counter included it, so an empty forward chain read as one "block".
    """
    counts = {"input": 0, "forward": 0, "output": 0}
    hook = None
    for line in (ruleset or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("chain "):
            hook = None
            continue
        if stripped == "}":
            hook = None
            continue
        m = _HOOK.search(stripped)
        if m and stripped.startswith("type "):
            hook = m.group(1)
            continue
        if hook and not stripped.startswith("#") and re.search(r"\b(drop|reject)\b", stripped):
            counts[hook] += 1
    return counts


def input_default(ruleset: str) -> Optional[str]:
    """"drop" when a table of the host's own refuses what no rule allows, else "accept".

    Kaia's own tables do not count: they block single addresses, or everything.
    """
    ours = False
    default = "accept"
    for line in (ruleset or "").splitlines():
        if line.startswith("table "):
            ours = " kaia_" in line
        m = _HOOK.search(line)
        if m and m.group(1) == "input" and not ours and re.search(r"\bpolicy\s+drop\b", line):
            default = "drop"
    return default


def write_state(path: str, success: bool, ruleset: str, now: Optional[float] = None, guarded: bool = False) -> None:
    """Atomic same-directory replace; never follows a symlink at either path."""
    if len(ruleset.encode("utf-8")) > MAX_RULESET_BYTES:
        raise ValueError("ruleset exceeds snapshot limit")
    control_health.write_snapshot(path, {
        "written_at": time.time() if now is None else now,
        "success": bool(success), "ruleset": ruleset, "guarded": bool(guarded),
    }, max_bytes=MAX_FILE_BYTES)


def read_state(path: str, now: Optional[float] = None, max_age: float = MAX_AGE) -> Optional[Tuple[bool, str]]:
    """(success, ruleset) if the gate published it within ``max_age``, else None."""
    now = time.time() if now is None else now
    doc = control_health.read_live_document(path, now, max_age, MAX_FILE_BYTES)
    if doc is None:
        return None
    ruleset = doc.get("ruleset")
    if not isinstance(ruleset, str) or not isinstance(doc.get("success"), bool):
        return None
    return doc["success"], ruleset


class FirewallStateMonitor:
    """Inside the gate: read the ruleset every interval and publish it."""

    EVENT_DOWN = "host_firewall_down"

    def __init__(self, path: str, read_ruleset, interval: float = FIREWALL_STATE_INTERVAL, log_event=None):
        self.path = path
        self._log_event = log_event
        # Whether this host's firewall is known to refuse by default. Remembered
        # in the published file, so an outage across a restart is noticed too.
        previous = control_health.read_live_document(path, time.time(), float("inf"), MAX_FILE_BYTES)
        self.guarded = bool((previous or {}).get("guarded"))
        self._open_since = 0      # reads in a row without that default
        self._told_open = False
        self._read = read_ruleset   # () -> (success, stdout, stderr)
        self.interval = interval
        self._stop = threading.Event()
        self._failing = False

    def run_once(self) -> None:
        try:
            success, stdout, stderr = self._read()
        except Exception as e:
            success, stdout, stderr = False, "", str(e)
        try:
            try:
                self._check_guard(success, stdout)
                write_state(self.path, success, stdout if success else "", guarded=self.guarded)
            except ValueError as exc:
                # Publishing a prefix could hide a lockdown table at the end.
                success, stderr = False, str(exc)
                write_state(self.path, False, "", guarded=self.guarded)
        except Exception as e:
            if not self._failing:
                logger.error("Could not publish firewall state to %s: %s", self.path, e)
                self._failing = True
            control_health.report("firewall", "failed", f"cannot publish state: {e}", heartbeat_interval=self.interval)
            return
        self._failing = False
        if not success:
            control_health.report("firewall", "failed", f"nft list ruleset failed: {str(stderr)[:200]}",
                                  heartbeat_interval=self.interval)
            return
        lockdown = lockdown_state_from_ruleset(True, stdout)
        detail = (("LOCKDOWN ACTIVE (table inet kaia_lockdown)" if lockdown == "active" else "no lockdown")
                  + f"; {kaia_block_rule_count(stdout)} Kaia block rules")
        state = "active"
        if self._open_since > 1:
            state = "degraded"
            detail = "the host firewall no longer refuses connections by default (sudo systemctl restart nftables); " + detail
        elif input_default(stdout) == "drop":
            detail += "; connections are refused unless a rule allows them"
        control_health.report("firewall", state, detail, heartbeat_interval=self.interval)
        control_health.heartbeat("firewall")

    def _check_guard(self, success: bool, ruleset: str) -> None:
        """Say once when a default refusal that was there is gone."""
        if not success:
            return
        if input_default(ruleset) == "drop":
            self.guarded, self._open_since, self._told_open = True, 0, False
            return
        if not self.guarded or lockdown_state_from_ruleset(True, ruleset) == "active":
            self._open_since = 0
            return
        # Restarting the firewall empties it for a moment: two reads in a row count.
        self._open_since += 1
        if self._open_since < 2 or self._told_open:
            return
        self._told_open = True
        logger.critical("The host firewall no longer refuses connections by default")
        log = self._log_event
        if log is None:
            from security.db import log_security_event as log
        log(event_type=self.EVENT_DOWN, source="firewall_state", actor="nftables",
            payload_hash="the rule set had an input chain with the default 'drop', and has none now",
            disposition="observed", session_id="system_protection")

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.run_once()

    def start(self) -> None:
        self.run_once()
        threading.Thread(target=self._run, daemon=True, name="firewall-state").start()

    def stop(self) -> None:
        self._stop.set()
