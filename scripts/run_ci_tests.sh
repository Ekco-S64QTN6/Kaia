#!/usr/bin/env bash
# Deterministic regression suite shared by CI and local development.
# tests/test_ci_covers_all_tests.py keeps the explicit list in sync with tests/.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=".:${PWD}/core${PYTHONPATH:+:${PYTHONPATH}}"

tests=(
  tests/test_ci_workflow.py
  tests/test_config_system_state_paths.py
  tests/test_database_utils.py
  tests/test_advanced_security.py
  tests/test_heuristics.py
  tests/test_diagnostics_read_only.py
  tests/test_host_executor_absolute_paths.py
  tests/test_host_executor_path_containment.py
  tests/test_install_services_security.py
  tests/test_dashboard_fim_state_path.py
  tests/test_dashboard_commands.py
  tests/test_kaia_cli.py
  tests/test_lockdown_failure_reporting.py
  tests/test_lockdown_script_guards.py
  tests/test_lockdown_snapshot_not_overwritten.py
  tests/test_mitigation_idempotent.py
  tests/test_network_discovery_resource_bounds.py
  tests/test_network_discovery_asset_db_bounds.py
  tests/test_network_discovery_netbios.py
  tests/test_network_discovery_reconnect.py
  tests/test_honeypot_auto_block.py
  tests/test_negative_security.py
  tests/test_policy_gate_ipc.py
  tests/test_policy_gate_lockdown.py
  tests/test_policy_gate_audit_redaction.py
  tests/test_restore_blocks_ledger.py
  tests/test_tamper_baseline_fail_closed.py
  tests/test_baseline_state_path_guard.py
  tests/test_canary_flags.py
  tests/test_baseline_diff_survives_pipefail.py
  tests/test_ui_visual_widgets.py
  tests/test_persistence_watch.py
  tests/test_kernel_watch.py
  tests/test_watch_repairs.py
  tests/test_recipe_check.py
  tests/test_unknown_is_not_zero.py
  tests/test_hud_canvases_draw.py
  tests/test_web_bridge.py
  tests/test_web_bridge_guards.py
  tests/test_tier5_security.py
  tests/test_rotate_ledger_security.py
  tests/test_ebpf_ringbuf_drops.py
  tests/test_privilege_watch.py
  tests/test_lockdown_visibility.py
  tests/test_privilege_gain_probe.py
  tests/test_ebpf_program_compiles.py
  tests/test_control_health.py
  tests/test_ledger_reading.py
  tests/test_ebpf_partial_attach.py
  tests/test_package_attestation.py
  tests/test_dashboard_ruleset_cache.py
  tests/test_alert_levels.py
  tests/test_secret_exposure.py
  tests/test_security_db_writes.py
  tests/test_audit_ledger_fail_closed.py
  tests/test_protected_block_targets.py
  tests/test_internetdb_sanitize.py
  tests/test_hud_console_commands.py
  tests/test_decoy_provisioning.py
  tests/test_deploy_verify_script.py
  tests/test_firewall_state.py
  tests/test_firewall_lifecycle.py
  tests/test_ebpf_kernel_upgrade.py
  tests/test_hud_feed_levels.py
  tests/test_signed_package_attestation.py
  tests/test_exec_baseline.py
  tests/test_conn_baseline.py
  tests/test_backup_check.py
  tests/test_vuln_advisories.py
  tests/test_deletion_rate_baseline.py
  tests/test_hud_startup_backlog.py
  tests/test_suite_isolation.py
  tests/test_hud_gate_telemetry.py
  tests/test_hud_audio_cues.py
  tests/test_hud_slow_client.py
  tests/test_dashboard_firewall_counts.py
  tests/test_hud_desktop_app.py
  tests/test_hud_network_radar.py
  tests/test_reset_history.py
  tests/test_probe_events.py
  tests/test_decoy_event_wording.py
  tests/test_dashboard_readings.py
  tests/test_document_index.py
  tests/test_lan_sensors.py
  tests/test_notify.py
  tests/test_readonly_db.py
  tests/test_ci_covers_all_tests.py
)

# Feature-specific tests are included as soon as their source files are present.
for optional_test in \
  tests/test_host_executor_output_limits.py \
  tests/test_host_executor_unmitigation.py \
  tests/test_fim_event_descriptor.py \
  tests/test_threat_intel_cache.py \
  tests/test_supply_chain_monitor.py \
  tests/test_script_sentinel_security.py \
  tests/test_ebpf_telemetry_resource_bounds.py \
  tests/test_dashboard_query_resource_bounds.py \
  tests/test_geoip_archive_limits.py \
  tests/test_capability_token_replay.py; do
  if [[ -f "$optional_test" ]]; then
    tests+=("$optional_test")
  fi
done

pytest -q "${tests[@]}"
