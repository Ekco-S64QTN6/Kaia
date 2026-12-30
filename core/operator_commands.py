"""Operator commands shared by the terminal dashboard and the web HUD."""

import logging
import os
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List

import config
from core.utils import read_only_db
from security import alert_levels, firewall_state

logger = logging.getLogger(__name__)


def _control_state(name: str) -> str:
    """A control's state as the gate published it, or "unknown"."""
    from security import control_health
    report = control_health.load_and_evaluate(config.CONTROL_HEALTH_PATH)
    return next((c["state"] for c in report["controls"] if c["name"] == name), "unknown")


def _failure(action: str, response: dict) -> str:
    detail = response.get("message") or response.get("stderr") or "No reason supplied"
    label = "ERROR" if response.get("status") == "error" else "DENIED"
    return f"[{label}] {action}: {detail}"


def show_audit_lines(hours: int, limit: int = 20) -> List[str]:
    """Newest security events from the last ``hours``, with level and reason. Read-only."""
    db_path = config.SECURITY_DB_PATH
    since = (datetime.now(UTC) - timedelta(hours=hours)).isoformat().replace("+00:00", "Z")
    with read_only_db(db_path) as conn:
        rows = conn.execute(
            "SELECT timestamp, type, actor, disposition FROM security_events "
            "WHERE timestamp >= ? ORDER BY timestamp DESC LIMIT ?", (since, limit),
        ).fetchall()
    if not rows:
        return [f"No security events in the last {hours} h."]
    lines = [f"Security events, last {hours} h (newest {len(rows)}):"]
    for ts, event_type, actor, disposition in rows:
        level, reason = alert_levels.level_of(event_type)
        lines.append(f"  {str(ts)[:19]}  {level.upper():<8} {event_type}  {str(actor)[:60]}  [{disposition}]  {reason}")
    return lines


def active_block_lines(limit: int = 10) -> List[str]:
    """Kaia's active blocks, folded from the ledger exactly as boot replay does."""
    from scripts.kaia_restore_blocks import collect_blocks
    blocks = collect_blocks(config.AUDIT_LOG_PATH)
    if not blocks:
        return ["No active Kaia blocks recorded in the audit ledger."]
    lines = [f"Active Kaia blocks (newest {min(limit, len(blocks))} of {len(blocks)}):"]
    for b in list(reversed(blocks))[:limit]:
        scope = "all traffic" if b["protocol"] == "all" else f"{b['protocol']}/{b['port']}"
        lines.append(f"  {b['target_ip']:<40} {scope}")
    return lines


def dispatch(cmd_line: str, *, session_id: str, send, issue, diagnostics) -> Dict[str, Any]:
    """
    Executes an operator command via schema validation and Policy Gate dispatch.
    Returns structured results for UI terminal display.
    """
    raw_cmd = cmd_line.strip()
    if not raw_cmd:
        return {"success": False, "command": raw_cmd, "lines": ["Empty command."]}

    parts = raw_cmd.split()
    cmd = parts[0].lower()
    args = parts[1:]
    output_lines: List[str] = []

    try:
        if cmd == "help":
            output_lines = [
                "KAIA CYBER-SENTINEL COMMAND INTERFACE",
                "=====================================",
                "  block <ip> [protocol/port]    - Block all traffic or a scope like tcp/443",
                "  unblock <ip> [protocol/port]  - Remove the exact rule shown by list recent blocks",
                "  show rules                    - Inspect active nftables DROP rules",
                "  show audit [--since <Nh>]     - Query recent security audit records",
                "  show assets                   - List passive LAN discovered entities",
                "  show fim alerts               - View file integrity monitoring events",
                "  check threat <ip>             - Enrich IP via Shodan InternetDB & CVEs",
                "  restart <service>             - Issue signed restart for allowed service",
                "  add rule <name> <ioc> [mitre] - Compile and register YARA rule",
                "  list recent blocks            - View recent 10 firewall mitigations",
                "  lockdown                      - Initiate emergency network containment",
                "  status                        - Overview of security daemons and sockets",
                "  clear                         - Clear command console buffer",
            ]
            return {"success": True, "command": raw_cmd, "lines": output_lines}

        elif cmd == "status":
            success, stdout = diagnostics("nft_list")
            gate_status = "ONLINE / ACTIVE" if success else "OFFLINE"
            drop_count = sum(firewall_state.drop_rule_counts(stdout).values()) if success else None
            output_lines.append(f"Policy Gate Status: {gate_status}")
            output_lines.append(f"Firewall drop/reject rules: {drop_count if success else 'unknown'}")
            output_lines.append(f"Audit Ledger: {config.AUDIT_LOG_PATH}")
            return {"success": True, "command": raw_cmd, "lines": output_lines}

        elif cmd in ("block", "unblock"):
            protocol, port = "all", None
            try:
                if len(args) not in (1, 2):
                    raise ValueError
                ip = firewall_state.parse_rule_address(args[0]).compressed
                if len(args) == 2:
                    scope = re.fullmatch(r"(tcp|udp)/([0-9]{1,5})", args[1].lower())
                    if not scope:
                        raise ValueError
                    protocol, port = scope[1], int(scope[2])
                    firewall_state.validate_rule_scope(protocol, port)
            except ValueError:
                return {"success": False, "command": raw_cmd,
                        "lines": [f"Usage: {cmd} <ip> [tcp/<port> or udp/<port>] (port 1–65535)"]}
            target = f"{ip} {protocol}/{port}" if port else ip
            action = f"{cmd}_ip"
            token = issue(action, ip, duration_seconds=15)
            payload = {
                "target_ip": ip,
                "protocol": protocol,
                "port": port,
                "justification": f"operator requested firewall {cmd}",
                "session_id": session_id,
            }
            approved, resp = send(action, payload, token)
            if approved:
                if cmd == "block":
                    output_lines.append(f"[APPROVED] Firewall block applied for {target}.")
                else:
                    output_lines.append(f"[APPROVED] Firewall block for {target} removed or already absent.")
                if resp.get("stdout"):
                    output_lines.append(resp["stdout"])
            else:
                output_lines.append(_failure(action, resp))
            return {"success": approved, "command": raw_cmd, "lines": output_lines}

        elif cmd == "show" and len(args) >= 1 and args[0] == "rules":
            approved, resp = diagnostics("nft_list")
            if approved:
                lines = resp.splitlines()
                output_lines.extend(lines[:35])
                if len(lines) > 35:
                    output_lines.append(f"... ({len(lines) - 35} lines truncated)")
                return {"success": True, "command": raw_cmd, "lines": output_lines}
            else:
                output_lines.append(f"[ERROR] Failed to query rules: {resp}")
                return {"success": False, "command": raw_cmd, "lines": output_lines}

        elif cmd == "show" and len(args) >= 1 and args[0] == "audit":
            hours = 24
            if len(args) == 3 and args[1] == "--since" and re.fullmatch(r"[0-9]{1,3}h", args[2]):
                hours = int(args[2][:-1])
            elif len(args) != 1:
                return {"success": False, "command": raw_cmd, "lines": ["Usage: show audit [--since <N>h]  (N up to 168)"]}
            hours = max(1, min(hours, 168))
            return {"success": True, "command": raw_cmd, "lines": show_audit_lines(hours)}

        elif cmd == "list" and args == ["recent", "blocks"]:
            return {"success": True, "command": raw_cmd, "lines": active_block_lines()}

        elif cmd == "add" and len(args) >= 3 and args[0] == "rule":
            name, ioc = args[1], args[2]
            mitre = args[3].removeprefix("mitre:") if len(args) > 3 else None
            if len(args) > 4:
                return {"success": False, "command": raw_cmd, "lines": ["Usage: add rule <name> <ioc> [mitre]"]}
            # The gate verifies this exact scope (write_file on rules/<name>.yar)
            # and validates every field itself; the console only proposes.
            token = issue("write_file", f"rules/{name}.yar", duration_seconds=15)
            payload = {
                "rule_name": name,
                "target_ioc_indicator": ioc,
                "threat_description": f"Operator-added IOC rule {name}",
                "author": "operator (HUD console)" if session_id == "sentinel_ui" else "operator (terminal)",
                "justification": "operator requested YARA rule",
                "session_id": session_id,
            }
            if mitre:
                payload["mitre_framework_id"] = mitre
            approved, resp = send("add_rule", payload, token)
            if approved:
                msg = resp.get("message") or "Rule accepted"
                return {"success": True, "command": raw_cmd, "lines": [f"[APPROVED] {msg}"]}
            return {"success": False, "command": raw_cmd, "lines": [_failure("add rule", resp)]}

        elif cmd in ("add", "list"):
            return {"success": False, "command": raw_cmd,
                    "lines": ["Usage: add rule <name> <ioc> [mitre]  |  list recent blocks"]}

        elif cmd == "show" and len(args) >= 1 and args[0] == "assets":
            try:
                from security.network_discovery import PassiveDiscoveryEngine
                discovery = PassiveDiscoveryEngine.get_instance()
                assets = discovery.get_recent_assets(20)
                if assets:
                    output_lines.append(f"{'IP':<16} {'MAC':<18} {'VENDOR':<16} {'VECTOR':<12} {'LAST SEEN'}")
                    output_lines.append("-" * 75)
                    for a in assets:
                        output_lines.append(f"{a['ip']:<16} {a['mac']:<18} {a.get('vendor', 'Unknown')[:15]:<16} {a.get('detection_vector', 'arp'):<12} {a.get('last_seen', '')}")
                else:
                    output_lines.append("No LAN assets discovered yet.")
                return {"success": True, "command": raw_cmd, "lines": output_lines}
            except Exception as e:
                output_lines.append(f"[ERROR] Discovery query failed: {e}")
                return {"success": False, "command": raw_cmd, "lines": output_lines}

        elif cmd == "show" and len(args) >= 2 and args[0] == "fim" and args[1] == "alerts":
            fim_db_path = config.FIM_DB_PATH
            if os.path.exists(fim_db_path):
                with read_only_db(fim_db_path) as conn:
                    rows = conn.execute("""
                        SELECT timestamp, event_type, pid, comm, path, yara_matches
                        FROM fim_events ORDER BY rowid DESC LIMIT 15
                    """).fetchall()
                if rows:
                    for r in rows:
                        lbl = f"[{r[0][:19]}] {r[1].upper()} | {os.path.basename(r[4])} | {r[3]} (PID {r[2]})"
                        if r[5]:
                            lbl += f" [YARA: {r[5]}]"
                        output_lines.append(lbl)
                else:
                    output_lines.append("No FIM integrity alerts recorded.")
                state = _control_state("fim")
                if state != "active":
                    output_lines.append(f"The file watch is {state} at the moment: nothing new is recorded here.")
                return {"success": True, "command": raw_cmd, "lines": output_lines}
            else:
                output_lines.append(f"FIM audit database ({fim_db_path}) not found.")
                return {"success": False, "command": raw_cmd, "lines": output_lines}

        elif cmd == "check" and len(args) >= 2 and args[0] == "threat":
            import ipaddress
            try:
                ip = ipaddress.ip_address(args[1]).compressed
            except ValueError:
                return {"success": False, "command": raw_cmd, "lines": ["Usage: check threat <ip>  (not an IP address)"]}
            from security import threat_intel
            rep = threat_intel.get_ip_reputation(ip)
            shodan = threat_intel.lookup_internetdb(ip)
            output_lines.append(f"Threat Intelligence Report for {ip}:")
            # An address nobody has rated is not a clean one: the default record
            # (score 100, "unrated") used to print as "100/100".
            if rep.get("cached"):
                output_lines.append(f"  • IP Reputation Score: {rep.get('score', 0)}/100 "
                                    f"({', '.join(str(t) for t in rep.get('tags', [])) or 'no tags'})")
            else:
                output_lines.append("  • IP Reputation: not rated (no local reputation record)")
            if shodan.get("source") in ("non-global", "invalid"):
                output_lines.append("  • InternetDB: not queried (private or non-global address)")
            elif shodan.get("source") == "none":
                output_lines.append("  • InternetDB: unavailable, no cached result")
            elif shodan.get("source") == "stale_cache":
                output_lines.append("  • InternetDB: unavailable, showing stale cached data")
            elif not shodan.get("found"):
                output_lines.append("  • InternetDB: no record")
            if shodan.get("ports"):
                output_lines.append(f"  • Open Ports: {shodan.get('ports')}")
            if shodan.get("tags"):
                output_lines.append(f"  • Shodan Tags: {shodan.get('tags')}")
            if shodan.get("vulns"):
                output_lines.append(f"  • Vulnerabilities: {len(shodan['vulns'])} CVEs identified")
                for cve in shodan["vulns"][:3]:
                    details = threat_intel.lookup_cve_details(cve)
                    output_lines.append(f"    - {cve} (CVSS {details.get('cvss', 'N/A')}): {str(details.get('details', ''))[:60]}")
            return {"success": True, "command": raw_cmd, "lines": output_lines}

        elif cmd == "restart" and len(args) == 1:
            srv = args[0]
            token = issue("restart_service", srv, duration_seconds=15)
            payload = {"service_name": srv, "justification": "operator requested restart", "session_id": session_id}
            approved, resp = send("restart_service", payload, token)
            if approved:
                output_lines.append(f"[APPROVED] Service '{srv}' restart triggered.")
                return {"success": True, "command": raw_cmd, "lines": output_lines}
            else:
                output_lines.append(_failure("restart", resp))
                return {"success": False, "command": raw_cmd, "lines": output_lines}

        elif cmd == "lockdown" and not args:
            token = issue("diagnostics", "lockdown_confirm", duration_seconds=15)
            payload = {"query_type": "lockdown_trigger", "args": [], "justification": "operator emergency", "session_id": session_id}
            approved, resp = send("lockdown", payload, token)
            if approved:
                output_lines.append("[CRITICAL] Emergency Network Lockdown Triggered.")
                return {"success": True, "command": raw_cmd, "lines": output_lines}
            else:
                output_lines.append(_failure("lockdown", resp))
                return {"success": False, "command": raw_cmd, "lines": output_lines}

        else:
            output_lines.append(f"Unknown command: '{raw_cmd}'. Type 'help' for available commands.")
            return {"success": False, "command": raw_cmd, "lines": output_lines}

    except (OSError, sqlite3.Error, ValueError) as exc:
        return {"success": False, "command": raw_cmd, "lines": [f"[ERROR] {exc}"]}
    except Exception as exc:
        logger.exception("Error executing operator command")
        return {"success": False, "command": raw_cmd, "lines": [f"[ERROR] Execution failed: {exc}"]}
