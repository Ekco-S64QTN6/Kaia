"""The test suite never talks to the production Policy Gate (tests/conftest.py)."""

import os
from pathlib import Path

import config


def test_production_socket_is_redirected():
    assert config.POLICY_GATE_SOCKET != "/run/kaiacord/policy_gate.sock"
    assert not os.path.exists(config.POLICY_GATE_SOCKET)
    assert not os.path.exists(config.POLICY_GATE_SOCKET_FALLBACK)
    assert not config.POLICY_GATE_SOCKET_FALLBACK.startswith(f"/tmp/kaia-policy-gate-{os.getuid()}/")


def test_security_history_is_private_to_the_suite():
    state = Path(os.environ["KAIA_STATE_DIR"])
    assert state.name.startswith("kaia-tests-")
    for path in (config.SECURITY_DB_PATH, config.AUDIT_LOG_PATH, config.FIM_DB_PATH):
        assert Path(path).parent == state


def test_console_status_does_not_reach_a_real_gate():
    from core.web_bridge import dispatch_operator_command
    out = dispatch_operator_command("status")
    assert "OFFLINE" in " ".join(out["lines"])
