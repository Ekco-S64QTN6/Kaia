"""How much attention each security event deserves, and why.

Events used to carry only a disposition: every ``observed`` event (a routine
sudo exec, a pacman upgrade, an unexpected root gain) looked the same in the
feed. Each event type now has an explicit level and a one-line reason, decided
here and nowhere else, so the HUD, the curses dashboard and any later consumer
agree.

Levels are derived when events are read, never stored: the security event
table is prefix-hashed by tamper detection, so its schema does not change.
An unknown type is ``medium``: a new event must be visible, never silent.
Levels only rank what operators see. Nothing uses them to act (axiom 5).
"""

from __future__ import annotations

from typing import Dict, Tuple

LEVELS = ("info", "low", "medium", "high", "critical")
RANK = {name: i for i, name in enumerate(LEVELS)}

EVENT_LEVELS: Dict[str, Tuple[str, str]] = {
    # Integrity and containment.
    "tamper_detected": ("critical", "a protected file differs from the trusted baseline or repeatedly failed verification"),
    "tamper_unverifiable": ("high", "a read error prevented an integrity check after a retry"),
    "emergency_lockdown_triggered": ("critical", "emergency network lockdown was triggered"),
    "emergency_lockdown_failed": ("critical", "emergency network lockdown could not be confirmed"),
    # Decoys: nothing legitimate touches them.
    "honeypot_canary_read": ("critical", "a canary flag file was read"),
    "honeypot_file_access": ("critical", "a decoy file was opened"),
    "honeypot_file_replaced": ("medium", "a bait file was replaced or removed, so nobody can be caught reading it"),
    "honeypot_port_trigger": ("critical", "a decoy port was contacted"),
    "lan_honeypot_contact": ("critical", "something contacted a tripwire on the local network"),
    "lan_device_first_seen": ("low", "a device this network had not shown before"),
    "gateway_address_changed": ("high", "another device answers for the router's address (or the router was replaced)"),
    "host_firewall_down": ("high", "the host firewall no longer refuses connections by default"),
    "honeypot_auto_block": ("high", "a decoy reader's peer was blocked"),
    "honeypot_auto_block_failed": ("critical", "a decoy reader's peer could NOT be blocked"),
    # Privilege.
    "privilege_escalation_unexpected": ("critical", "root gained outside execve with no prior root identity"),
    "privilege_setuid_exec_unusual": ("high", "set-user-ID root exec from outside the system directories"),
    "privilege_setuid_exec": ("info", "routine set-user-ID exec (sudo, su, pkexec)"),
    "privilege_escalation": ("info", "legacy record (before 2026-11-09): a setuid() attempt, not a gain"),
    "privilege_config_critical": ("critical", "NOPASSWD, a second uid 0, a privileged group member or a preload"),
    "privilege_config_changed": ("medium", "a privilege-granting file changed"),
    "secret_exposure": ("critical", "a credential appears in Kaia's logs, state or deployed tree"),
    "exec_unusual_location": ("high", "a never-seen executable ran from /tmp, /dev/shm, a home directory or a place that is not here"),
    "exec_unusual_more": ("low", "another new program from a temporary folder that was already reported today"),
    "exec_fileless": ("high", "a program ran from memory, with no file on any disk"),
    "exec_first_seen": ("low", "an executable this host had not run before"),
    "net_shell_first_seen": ("high", "a shell or interpreter connected out on a port it had never used"),
    "net_first_seen": ("low", "a process connected out on a port it had never used"),
    # The kernel, and doors into the computer.
    "kernel_module_foreign": ("high", "a kernel module from outside the kernel package was loaded"),
    "kernel_module_first_seen": ("low", "a kernel module this host had not loaded before"),
    "kernel_module_hidden": ("critical", "a kernel module is missing from one of the two lists it must be in"),
    "kernel_taint_unexplained": ("medium", "a foreign kernel module was loaded and is gone again"),
    "bpf_program_first_seen": ("high", "a program that never did so loaded code into the kernel (BPF)"),
    "bpf_object_pinned": ("high", "something was left in the BPF file system, where it outlives its program"),
    "rootkit_trace": ("critical", "a trace known from a rootkit"),
    "process_hidden": ("critical", "a running process is missing from the list of processes"),
    "io_uring_first_seen": ("low", "a program started using io_uring, which file and network probes do not see"),
    "listen_shell_first_seen": ("high", "a shell or interpreter opened a port it had never offered"),
    "listen_first_seen": ("medium", "a program opened a port it had never offered"),
    # Places that start programs by themselves.
    "persistence_suspicious": ("critical", "a start-up entry runs something no program has a reason to"),
    "program_shadowed": ("high", "a program in /usr/local now runs instead of the system's own"),
    "persistence_changed": ("medium", "something that starts by itself was added, changed or removed"),
    "persistence_packaged": ("info", "a package changed something that starts by itself"),
    "import_shadowed": ("critical", "a file in Kaia's folder would be loaded instead of a system module"),
    "mass_deletion": ("high", "a program deleted files far faster than it ever had (wiper or ransomware shape)"),
    # Installed content.
    "package_file_altered": ("critical", "a privileged packaged file differs from its package"),
    "privileged_file_unowned": ("critical", "a set-user/group-ID or capable file no package owns"),
    "startup_file_unowned": ("high", "a file no package owns sits where programs are started by themselves"),
    "package_script_suspicious": ("critical", "an install script or pacman hook does something no package has a reason to"),
    "package_unsigned": ("low", "a package without a repository signature was installed (AUR, or a file)"),
    "package_file_unverifiable": ("medium", "a privileged packaged file could not be checked"),
    "pacman_package_downgraded": ("medium", "a package was downgraded"),
    "pacman_package_installed": ("low", "a package was installed"),
    "pacman_package_removed": ("low", "a package was removed"),
    "pacman_package_reinstalled": ("low", "a package was reinstalled"),
    "pacman_package_upgraded": ("info", "a package was upgraded"),
    "pacman_monitor_baseline_established": ("info", "pacman.log monitoring started"),
    "pacman_monitor_cursor_reset": ("low", "pacman.log was rotated or truncated"),
    "pacman_monitor_transaction_too_large": ("medium", "a package transaction was too large to record"),
    # File integrity monitoring.
    "fim_yara_match": ("critical", "a file matched a YARA rule"),
    "fim_daemon_crash": ("high", "the FIM daemon stopped"),
    "fim_queue_overflow": ("high", "the kernel dropped file events before Kaia could inspect them"),
    "fim_event_processing_failure": ("medium", "a file event could not be processed"),
    "fim_audit_write_failure": ("medium", "a FIM audit record could not be written"),
    "fim_yara_scan_error": ("medium", "a YARA scan failed"),
    "fim_scan_skipped": ("low", "a file was too large or vanished before scanning"),
    "telemetry_script_sentinel_alert": ("high", "a script appeared or changed in the workspace"),
    # Policy Gate decisions: denials of what a model or caller asked for.
    "invalid_capability_token": ("high", "a request carried an invalid capability token"),
    "lattice_permission_violation": ("high", "a request exceeded the permission lattice"),
    "file_write_violation": ("high", "a write to a protected path was refused"),
    "unauthorized_file_write_attempt": ("high", "an unauthorised file write was refused"),
    "unauthorized_mitigation_attempt": ("high", "an unauthorised firewall change was refused"),
    "unauthorized_unmitigation_attempt": ("high", "an unauthorised request to lift a block was refused"),
    "unblock_ip_failed": ("medium", "an IP block could not be lifted"),
    "unauthorized_restart_attempt": ("high", "an unauthorised service restart was refused"),
    "unauthorized_service_restart_attempt": ("high", "an unauthorised service restart was refused"),
    "unauthorized_script_run_attempt": ("high", "an unauthorised script run was refused"),
    "unallowed_script_run_attempt": ("high", "a script outside the allowlist was refused"),
    "regex_filter_violation": ("high", "arguments with forbidden characters were refused"),
    "unknown_action_denied": ("high", "an unknown action was refused"),
    "restart_frequency_exceeded": ("high", "service restarts exceeded the rate limit"),
    "schema_validation_failure": ("medium", "a malformed request was refused"),
    "restart_healthy_service_blocked": ("medium", "a restart of a healthy service was refused"),
    "service_restart_health_unknown": ("medium", "a restart was refused because service health was unknown"),
    "policy_gate_unavailable": ("high", "the Policy Gate could not be reached"),
    "policy_gate_outcome_unknown": ("high", "the client lost the gate reply and cannot confirm the outcome"),
    "audit_ledger_unavailable": ("high", "a change was refused because the audit ledger cannot be written"),
    "service_restart_event": ("info", "an approved service restart"),
    "block_ip": ("info", "an IP block was applied"),
    "unblock_ip": ("info", "an IP block was lifted"),
}

UNKNOWN = ("medium", "unclassified event type")


def level_of(event_type: str) -> Tuple[str, str]:
    """(level, reason) for an event type; unknown types are never below medium."""
    return EVENT_LEVELS.get(str(event_type), UNKNOWN)


def at_least(event_type: str, level: str) -> bool:
    return RANK[level_of(event_type)[0]] >= RANK[level]


def count_by_level(type_counts: Dict[str, int]) -> Dict[str, int]:
    """{level: n} from {event_type: n}, every level present."""
    out = {name: 0 for name in LEVELS}
    for event_type, n in type_counts.items():
        out[level_of(event_type)[0]] += int(n)
    return out
