"""Run the real gate and nft in disposable Linux network namespaces, without sudo."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_firewall_lifecycle_in_private_namespaces(tmp_path):
    prefix = ["/usr/bin/unshare", "--user", "--map-root-user", "--net"]
    if not all(os.access(path, os.X_OK) for path in (prefix[0], "/usr/bin/nft")):
        pytest.skip("unshare and nft required")
    probe = subprocess.run([*prefix, "/usr/bin/nft", "list", "ruleset"], capture_output=True, timeout=5)
    if probe.returncode:
        pytest.skip("nft in an unprivileged network namespace unavailable")

    env = dict(os.environ, KAIA_STATE_DIR=str(tmp_path), PYTHON_DOTENV_DISABLED="1",
               KAIA_CAPABILITY_TOKEN_SECRET="isolated-firewall-test")
    with open("/proc/self/ns/net", "rb") as namespace:
        fd = namespace.fileno()
        for phase in ("block", "restore", "empty", "drill"):
            subprocess.run([*prefix, sys.executable, "-I", __file__, phase, str(fd)],
                           pass_fds=(fd,), env=env, check=True, timeout=30)


def _exercise(phase, parent_fd):
    # Explicit runtime guards, even if Python assertions are disabled.
    parent = os.fstat(int(parent_fd))
    current = os.stat("/proc/self/ns/net")
    if os.geteuid() != 0 or current.st_dev != parent.st_dev or current.st_ino == parent.st_ino:
        raise RuntimeError("A separate network namespace is required")

    def ruleset():
        return subprocess.check_output(["/usr/bin/nft", "-a", "list", "ruleset"], text=True, timeout=5)

    if ruleset().strip():
        raise RuntimeError("Expected an empty network namespace")

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "core")]
    import config
    from scripts import kaia_restore_blocks as replay
    from security import db, policy_gate
    from security.firewall_state import kaia_block_rule_count

    db.initialize_db()
    config.GLOBAL_PERMISSIONS = config.WORKSPACE_PERMISSIONS = {"block_ip", "unblock_ip"}
    gate = policy_gate.PolicyGate()

    def issue(action, ip, protocol="all", port=None):
        result = gate.evaluate_and_execute({
            "action": action, "target_ip": ip, "protocol": protocol, "port": port,
            "session_id": "isolated", "justification": "namespace test",
            "capability_token": policy_gate.generate_capability_token(action, ip),
        })
        assert result["status"] == "success", result

    ip4, ip6 = "192.0.2.42", "2001:db8::3"
    ledger = Path(config.AUDIT_LOG_PATH)
    if phase == "block":
        issue("block_ip", ip4)
        issue("block_ip", ip4, "tcp", 443)
        issue("block_ip", ip4, "udp", 53)
        for _ in range(2):
            issue("block_ip", ip6, "tcp", 443)
        # An address is cut off both ways, one port only inbound.
        assert f"ip saddr {ip4} drop" in ruleset() and f"ip daddr {ip4} drop" in ruleset()
        assert ruleset().count(" drop") == 5 and kaia_block_rule_count(ruleset()) == 4
        issue("block_ip", ip4)
        assert ruleset().count(" drop") == 5
        issue("unblock_ip", ip4, "tcp", 443)
        assert f"{ip4} tcp dport 443" not in ruleset()
        records = replay.rotation_seed(str(ledger))
        ledger.rename(ledger.with_suffix(".old"))
        ledger.write_text("".join(json.dumps(row) + "\n" for row in records))
    elif phase == "restore":
        assert replay.main() == 0
        restored = ruleset()
        assert restored.count(" drop") == 4 and f"ip daddr {ip4} drop" in restored
        assert f"{ip6} tcp dport 443 drop" in restored and f"{ip4} drop" in restored
        issue("unblock_ip", ip6, "tcp", 443)
        issue("unblock_ip", ip4)
        assert ruleset().count(" drop") == 1 and f"{ip4} udp dport 53 drop" in ruleset()
        issue("unblock_ip", ip4, "udp", 53)
        assert " drop" not in ruleset()
    elif phase == "drill":
        from scripts import kaia_drill

        def ask(action):
            return gate.evaluate_and_execute({
                "action": action, "target_ip": kaia_drill.TARGET, "protocol": "all", "port": None,
                "session_id": "drill", "justification": "drill",
                "capability_token": policy_gate.generate_capability_token(action, kaia_drill.TARGET)})
        results = kaia_drill.drill(ask, ledger)
        assert len(results) == 6 and all(held for _, held in results), results
        assert " drop" not in ruleset()
        # A gate that only says yes is found out.
        lying = kaia_drill.drill(lambda action: {"status": "success"}, ledger)
        assert [held for _, held in lying] == [True, False, False, True, True, False], lying
    else:
        assert replay.main() == 0
        assert not ruleset().strip() and not replay.collect_blocks(str(ledger))


if __name__ == "__main__":
    _exercise(*sys.argv[1:])
