from pathlib import Path


def test_installer_removes_excluded_secrets_before_chmod():
    script = Path("scripts/install_services.sh").read_text()
    remove_env = script.index('rm -f "$DEPLOY_DIR/.env"')
    remove_git = script.index('rm -rf "$DEPLOY_DIR/.git" "$DEPLOY_DIR/.venv"')
    normalize_permissions = script.index('-type f -exec chmod 644 {} +')

    assert remove_env < normalize_permissions
    assert remove_git < normalize_permissions


def test_installer_preflights_secret_and_stops_gate_before_sync():
    script = Path("scripts/install_services.sh").read_text()
    secret_check = script.index("secret_line=")
    stop_gate = script.index("systemctl stop kaia-policy-gate.service")
    sync = script.index("rsync -a --delete")

    assert secret_check < stop_gate < sync
    assert "systemctl enable --now kaia-policy-gate.service" not in script
    assert "systemctl enable kaia-policy-gate.service" in script
    assert 'sudo ${DEPLOY_DIR}/scripts/kaia-baseline.sh' in script
    assert "sudo systemctl start kaia-policy-gate.service" in script


def test_installer_normalizes_both_quote_styles_and_writes_real_newlines():
    script = Path("scripts/install_services.sh").read_text()

    assert 'case "$secret_val" in' in script
    assert 'secret_val="${secret_val:1:${#secret_val}-2}"' in script
    assert 'printf \'%s\\n\' "KAIA_CAPABILITY_TOKEN_SECRET=$secret_val"' in script
    assert 'printf \'%s\\n\' "KAIA_STATE_DIR=$STATE_DIR"' in script



def test_installer_restricts_privileged_destinations_and_checkout_overlap():
    script = Path("scripts/install_services.sh").read_text()

    assert "DEPLOY_DIR must be a dedicated directory below /opt." in script
    assert "STATE_DIR must be a dedicated directory below /var/lib, /srv, or /mnt." in script
    assert "DEPLOY_DIR must not be inside the source checkout." in script
    assert "DEPLOY_DIR must not contain the source checkout." in script
    assert "STATE_DIR must not be inside the source checkout." in script
    assert "STATE_DIR must not contain the source checkout." in script


def test_installer_rejects_symlinked_fim_history_migration():
    script = Path("scripts/install_services.sh").read_text()

    assert '[ -L "$fim_db_destination" ]' in script
    assert '[ -L "$legacy_fim_db" ]' in script
    assert '[ -L "$src" ]' in script
    assert '[ -L "$dst" ]' in script
    assert 'cp -- "$src" "$dst"' in script
    assert 'chown root:kaiacord "$dst"' in script
    assert 'chmod 640 "$dst"' in script
    assert 'cp -- "$legacy_fim_db" "$fim_db_destination"' in script
    assert 'chown root:kaiacord "$fim_db_destination"' in script



def test_installer_requires_32_byte_hex_capability_signing_key():
    script = Path("scripts/install_services.sh").read_text()

    format_check = script.index('[[ ! "$secret_val" =~ ^[A-Fa-f0-9]{64}$ ]]')
    stop_gate = script.index("systemctl stop kaia-policy-gate.service")
    sync = script.index("rsync -a --delete")

    assert format_check < stop_gate < sync
    assert "exactly 64 hexadecimal characters" in script
    assert "openssl rand -hex 32" in script



def test_installer_rejects_unexpected_symlinks_before_root_chown():
    script = Path("scripts/install_services.sh").read_text()

    source_check = script.index('validate_deployment_symlinks "$PROJECT_REAL" source')
    stop_gate = script.index("systemctl stop kaia-policy-gate.service")
    rsync = script.index("rsync -a --delete")
    deployed_check = script.index('validate_deployment_symlinks "$DEPLOY_DIR" deployed')
    chown = script.index('find "$DEPLOY_DIR" -path "$DEPLOY_DIR/storage" -prune -o -exec chown')

    assert source_check < stop_gate < rsync < deployed_check < chown
    assert '[[ "$relative" != "static/dashboard" || "$target" != "../core/web/static" ]]' in script
    assert 'realpath -e -- "$link"' in script
    assert "dashboard symlink escapes deployment tree" in script


def test_installer_allows_only_verified_in_tree_dashboard_link():
    script = Path("scripts/install_services.sh").read_text()

    assert '"$relative" != "static/dashboard"' in script
    assert '"$target" != "../core/web/static"' in script
    assert 'find "$tree_root" -path "$tree_root/storage" -prune -o -type l -print0' in script



def test_installer_does_not_precreate_or_chmod_real_world_honeypot_paths():
    script = Path("scripts/install_services.sh").read_text()

    assert 'touch /etc/api_keys.json /var/backups/credentials.txt /root/.ssh/authorized_keys.bak' not in script
    assert 'chmod 600 /etc/api_keys.json /var/backups/credentials.txt /root/.ssh/authorized_keys.bak' not in script
    assert "exclusive, no-follow" in script


def test_installer_rejects_untrusted_destination_path_ancestors_before_changes():
    script = Path("scripts/install_services.sh").read_text()

    validate_function = script.index("validate_root_controlled_path()")
    deploy_check = script.index('validate_root_controlled_path "$DEPLOY_DIR" DEPLOY_DIR')
    state_check = script.index('validate_root_controlled_path "$STATE_DIR" STATE_DIR')
    stop_gate = script.index("systemctl stop kaia-policy-gate.service")
    rsync = script.index("rsync -a --delete")

    assert validate_function < deploy_check < state_check < stop_gate < rsync
    assert "must be root-owned and not group/world-writable" in script
    assert "has a symlinked path component" in script
    assert "path component is not a directory" in script


def test_geoip_updater_uses_private_temporary_paths_and_cleanup():
    script = Path("scripts/update_geoip.sh").read_text()

    assert 'set -euo pipefail' in script
    assert 'umask 077' in script
    assert 'TEMP_ROOT="$(mktemp -d /tmp/kaia-geoip.XXXXXX)"' in script
    assert 'trap cleanup EXIT' in script
    assert 'TEMP_TAR="${TEMP_ROOT}/download.tar.gz"' in script
    assert 'python3 "$PROJECT_DIR/scripts/download_geoip_archive.py" "$TEMP_TAR"' in script
    assert 'python3 "$PROJECT_DIR/scripts/validate_geoip_archive.py" "$TEMP_TAR" "$MMDB_FILE"' in script
    assert 'CURL_CONFIG=' not in script
    assert 'curl --config' not in script
    assert '/tmp/GeoLite2-City.tar.gz' not in script
    assert '/tmp/GeoLite2-City-extracted' not in script


def test_geoip_updater_validates_archive_paths_and_only_copies_one_regular_database():
    script = Path("scripts/update_geoip.sh").read_text()
    downloader = Path("scripts/download_geoip_archive.py").read_text()
    validator = Path("scripts/validate_geoip_archive.py").read_text()

    assert 'python3 "$PROJECT_DIR/scripts/validate_geoip_archive.py" "$TEMP_TAR" "$MMDB_FILE"' in script
    assert 'requests.get(GEOIP_DOWNLOAD_URL' in downloader
    assert 'stream=True' in downloader
    assert 'if total + len(chunk) > MAX_ARCHIVE_BYTES:' in downloader
    assert 'tarfile.open(fileobj=archive_file, mode="r|gz")' in validator
    assert 'path.is_absolute() or ".." in path.parts' in validator
    assert 'if member.isdir():' in validator
    assert 'if not member.isfile():' in validator
    assert 'candidate_count != 1' in validator
    assert 'os.O_EXCL' in validator and 'getattr(os, "O_NOFOLLOW", 0)' in validator
    assert 'MAX_ARCHIVE_MEMBERS = 4096' in validator
    assert 'MAX_MMDB_BYTES = 512 * 1024 * 1024' in validator
    assert 'getmembers()' not in validator

def test_geoip_updater_uses_installed_state_path_without_sourcing_config():
    script = Path("scripts/update_geoip.sh").read_text()

    assert 'STATE_CONFIG="/etc/kaia/state.env"' in script
    assert 'state_line="$(grep -E \'^KAIA_STATE_DIR=\' "$STATE_CONFIG" || true)"' in script
    assert '. /etc/kaia/state.env' not in script
    assert 'GEOIP_DIR="${STATE_DIR}/threat_intel/geoip"' in script
    assert 'GEOIP_DIR="${PROJECT_DIR}/storage/threat_intel/geoip"' in script
    assert 'chown root:kaiacord -- "$MMDB_FILE"' in script
    assert 'chmod 640 -- "$MMDB_FILE"' in script


def test_decoy_network_setup_does_not_suppress_failures_or_enable_global_forwarding():
    script = Path("scripts/setup_decoys.sh").read_text()

    assert "set -euo pipefail" in script
    assert "|| true" not in script
    assert "echo 1 > /proc/sys/net/ipv4/ip_forward" not in script
    assert "ip netns add ns_decoy" in script
    assert "ip link add veth_host type veth peer name veth_decoy" in script
    assert "post-setup verification failed" in script
    assert "rolling back resources created by this invocation" in script
    assert "external exposure is not configured" in script


def test_decoy_network_setup_refuses_partial_state_and_verifies_existing_state():
    script = Path("scripts/setup_decoys.sh").read_text()

    assert "existing or partial decoy namespace/interface state detected" in script
    assert "expected_host_addr" in script
    assert "expected_namespace_addr" in script
    assert "verify_host_peer_binding" in script
    assert "verify_link_up veth_host" in script
    assert "verify_namespace_link_up" in script
    assert "verify_namespace_loopback_up" in script



def test_installer_leaves_personal_files_out_of_deployed_tree(tmp_path):
    """Run just the installer's copy step on two private temporary trees."""
    import shutil
    import subprocess
    import pytest
    if not shutil.which("rsync"):
        pytest.skip("rsync unavailable")
    source, dest = tmp_path / "source", tmp_path / "deployment"
    dest.mkdir()
    private = [
        "core/personal_context/notes.txt", "core/data/books/example.pdf",
        ".aws/private", ".codex/session", ".agents/local", ".env", ".env.local",
        "logs/kaia.log", "debug.log", ".venv/bin/python", "storage/security/test.db",
    ]
    public = ["security/policy_gate.py", "core/data/guide.md", "main.py", "scripts/install_services.sh"]
    for name in private + public:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    script = Path("scripts/install_services.sh").read_text()
    command = script[script.index("rsync -a --delete"):].split("\n\n", 1)[0]
    subprocess.run(["bash", "-eu", "-c", command], check=True, timeout=10, env={
        "PATH": "/usr/bin:/bin", "KAIA_PROJECT_DIR": str(source), "DEPLOY_DIR": str(dest),
    })
    assert all((dest / name).is_file() for name in public)
    assert not [name for name in private if (dest / name).exists()]


def test_upgrade_preserves_existing_private_data_without_publishing_it(tmp_path):
    import subprocess
    from stat import S_IMODE

    deploy = tmp_path / "deployment"
    deploy.mkdir()
    for name in ("logs", ".aws", ".codex", ".agents", "core/personal_context", "core/data/books", "storage"):
        folder = deploy / name
        folder.mkdir(parents=True)
        folder.chmod(0o750)
        (folder / "fixture").write_text("retained")
    for name in ("main.py", ".env.local", "trace.log.1"):
        (deploy / name).write_text("example")
    script = Path("scripts/install_services.sh").read_text()
    start = script.index('find "$DEPLOY_DIR"', script.index("# Older installers"))
    command = script[start:script.index('\nchmod 755 "$DEPLOY_DIR"/scripts', start)]
    subprocess.run(["bash", "-eu", "-c", command], check=True, timeout=5,
                   env={"DEPLOY_DIR": str(deploy), "PATH": "/usr/bin:/bin"})
    for sample in deploy.rglob("fixture"):
        assert sample.read_text() == "retained"
        expected = 0o750 if sample.parent.name == "storage" else 0o700
        assert S_IMODE(sample.parent.stat().st_mode) == expected
    assert S_IMODE((deploy / ".env.local").stat().st_mode) == 0o600
    assert S_IMODE((deploy / "trace.log.1").stat().st_mode) == 0o600
    assert S_IMODE((deploy / "main.py").stat().st_mode) == 0o644
