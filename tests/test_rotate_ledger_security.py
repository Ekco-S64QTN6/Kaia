"""Regression guards for the privileged audit-ledger rotation script."""

from pathlib import Path


def test_rotate_ledger_uses_trusted_state_config_not_environment_override():
    script = Path("scripts/kaia-rotate-ledger.sh").read_text(encoding="utf-8")

    assert 'STATE_CONFIG="/etc/kaia/state.env"' in script
    assert 'STATE_DIR="/var/lib/kaia"' in script
    assert 'STATE_DIR="${KAIA_STATE_DIR:-/var/lib/kaia}"' not in script
    assert 'state_config_real="$(realpath -e -- "$STATE_CONFIG")"' in script
    assert "state_config_owner=" in script
    assert "state_config_mode=" in script


def test_rotate_ledger_rejects_symlinks_and_hardlinks_before_mutating():
    script = Path("scripts/kaia-rotate-ledger.sh").read_text(encoding="utf-8")

    symlink_check = script.index('if [ -L "$LEDGER" ]; then')
    hardlink_check = script.index('ledger_links="$(stat -c \'%h\' -- "$LEDGER")"')
    archive_move = script.index('mv -- "$LEDGER" "$archive"')
    archive_chmod = script.index('chmod 600 -- "$archive"')

    assert "set -euo pipefail" in script
    assert symlink_check < hardlink_check < archive_move < archive_chmod
    assert "single-link regular file" in script
    assert "mapfile -t archives < <(" not in script
    assert "mapfile -t old < <(" not in script


def test_rotate_ledger_validates_retention_and_prunes_only_regular_archives():
    script = Path("scripts/kaia-rotate-ledger.sh").read_text(encoding="utf-8")

    assert "KEEP_COUNT < 1 || KEEP_COUNT > 100" in script
    assert "find \"$STATE_DIR\" -maxdepth 1 -type f -name 'audit_ledger.json.*'" in script
    assert 'if ! find "$STATE_DIR"' in script


def test_rotation_preserves_exact_active_rules_without_credentials(tmp_path):
    import json
    import subprocess
    import sys
    from scripts.kaia_restore_blocks import collect_blocks

    original = tmp_path / "original"
    replacement = tmp_path / "new"
    rows = [
        ("block_ip", "2001:0db8::1", "tcp", 22),
        ("block_ip", "192.0.2.1", "all", None),
        ("block_ip", "2001:db8::1", "udp", 22),
        ("unblock_ip", "2001:db8::1", "tcp", 22),
        ("block_ip", "192.0.2.1", "all", None),
    ]
    original.write_text("".join(json.dumps({
        "timestamp": f"2026-01-01T00:00:0{i}Z", "result": "approved",
        "request": {"action": action, "target_ip": ip, "protocol": protocol, "port": port,
                    "capability_token": "old-token"},
    }) + "\n" for i, (action, ip, protocol, port) in enumerate(rows)))
    script = Path("scripts/kaia-rotate-ledger.sh").read_text()
    assert script.index("--rotation-seed") < script.index('mv -- "$LEDGER" "$archive"')
    for source in (original, replacement):
        result = subprocess.run(
            [sys.executable, "-I", "-s", "scripts/kaia_restore_blocks.py", "--rotation-seed", str(source)],
            env={"KAIA_MAX_RESTORED_BLOCKS": "1"}, capture_output=True, check=True, timeout=10,
        )
        replacement.write_bytes(result.stdout)
        assert b"old-token" not in result.stdout
        assert [json.loads(line)["timestamp"] for line in result.stdout.splitlines()] == [
            "2026-01-01T00:00:02Z", "2026-01-01T00:00:04Z",
        ]
        assert collect_blocks(str(replacement)) == collect_blocks(str(original))
    with replacement.open("a") as file:
        file.write(json.dumps({"result": "approved", "request": {
            "action": "unblock_ip", "target_ip": "192.0.2.1"}}) + "\n")
    assert collect_blocks(str(replacement)) == [{"target_ip": "2001:db8::1", "protocol": "udp", "port": 22}]


def test_rotation_refuses_to_discard_any_active_rule(tmp_path, monkeypatch):
    import json
    import pytest
    from scripts import kaia_restore_blocks as restore

    ledger = tmp_path / "ledger"
    ledger.write_text("".join(json.dumps({"result": "approved", "request": {
        "action": "block_ip", "target_ip": f"192.0.2.{i}"}}) + "\n" for i in range(1, 4)))
    monkeypatch.setattr(restore, "HARD_MAX_BLOCKS", 2)
    with pytest.raises(ValueError, match="active rules"):
        restore.rotation_seed(str(ledger))
