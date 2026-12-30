import os
import subprocess

import pytest

import config
from security.host_executor import HostExecutor, SYSTEM_BINARIES


@pytest.mark.parametrize(
    ("target_ip", "protocol", "port", "rules"),
    [
        ("192.0.2.10", "all", None, [
            ("input", "ip saddr 192.0.2.10 drop"), ("output", "ip daddr 192.0.2.10 drop")]),
        ("2001:db8::10", "tcp", 443, [("input", "ip6 saddr 2001:db8::10 tcp dport 443 drop")]),
    ],
)
def test_mitigation_reuses_existing_table_and_chain(
    target_ip, protocol, port, rules, monkeypatch
):
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        return True, "", ""

    monkeypatch.setattr(HostExecutor, "_run_cmd", fake_run)
    monkeypatch.setattr(config, "NFT_BLOCK_TABLE", "kaia_block")
    monkeypatch.setattr(config, "NFT_BLOCK_CHAIN", "input")
    monkeypatch.setattr(config, "NFT_BLOCK_PRIORITY", -10)
    monkeypatch.setattr("os.geteuid", lambda: 0)

    ok, _, err = HostExecutor.execute_mitigation(target_ip, protocol, port)

    assert ok is True, err
    assert len(calls) == 2 + 2 * len(rules)
    assert calls[0] == ["/usr/bin/nft", "add", "table", "inet", "kaia_block"]
    for (chain, _), ensure, listing in zip(rules, calls[1::2], calls[2::2]):
        assert ensure[:6] == ["/usr/bin/nft", "add", "chain", "inet", "kaia_block", chain]
        assert f"hook {chain} " in ensure[6]
        assert listing[1:5] == ["-a", "-n", "list", "chain"] and listing[-1] == chain
    # Every direction in one command, which nft applies as one transaction.
    assert calls[-1][0] == "/usr/bin/nft"
    assert " ".join(calls[-1][1:]).split(" ; ") == [
        f"add rule inet kaia_block {chain} {rule}" for chain, rule in rules]


def test_a_block_from_before_the_outbound_rule_is_completed_not_doubled(monkeypatch):
    calls = []

    def run(cmd):
        calls.append(cmd)
        return True, "ip saddr 192.0.2.10 drop # handle 5" if cmd[-1] == "input" else "", ""

    monkeypatch.setattr(HostExecutor, "_run_cmd", run)
    monkeypatch.setattr("security.host_executor.protected_block_reason", lambda address: "")
    monkeypatch.setattr("os.geteuid", lambda: 0)
    assert HostExecutor.execute_mitigation("192.0.2.10", "all")[0]
    assert " ".join(calls[-1][1:]) == "add rule inet kaia_block output ip daddr 192.0.2.10 drop"


@pytest.mark.skipif(not os.access(SYSTEM_BINARIES["nft"], os.X_OK), reason="nft not installed")
def test_installed_nft_accepts_executor_options(monkeypatch):
    """Exercise the real option parser, never passing a ruleset command."""
    monkeypatch.setattr("os.geteuid", lambda: 0)
    monkeypatch.setattr("security.host_executor.protected_block_reason", lambda address: "")
    calls = []
    monkeypatch.setattr(HostExecutor, "_run_cmd", lambda cmd: calls.append(cmd) or (True, "", ""))
    assert HostExecutor.execute_mitigation("192.0.2.1", "all")[0]
    assert HostExecutor.execute_unmitigation("192.0.2.1")[0]
    for command in calls:
        verb = next(i for i, word in enumerate(command) if word in ("add", "list"))
        version = subprocess.run([*command[:verb], "--version"], capture_output=True, timeout=5)
        assert version.returncode == 0, version.stderr


@pytest.mark.parametrize("target", ["2001:db8::1%eth0", 12345])
def test_rule_targets_are_plain_ip_literals(target, monkeypatch):
    from security.schemas import MitigationRequest, UnblockRequest

    monkeypatch.setattr(HostExecutor, "_run_cmd", lambda cmd: pytest.fail("unexpected nft call"))
    for model in (MitigationRequest, UnblockRequest):
        with pytest.raises(ValueError):
            model(target_ip=target, justification="test", capability_token="test", session_id="test")
    assert not HostExecutor.execute_mitigation(target, "all")[0]
    assert not HostExecutor.execute_unmitigation(target)[0]


def test_mitigation_rejects_ambiguous_protocol_port_shapes(monkeypatch):
    calls = []
    monkeypatch.setattr(HostExecutor, "_run_cmd", staticmethod(lambda cmd: calls.append(cmd) or (True, "", "")))

    invalid = [
        ("192.0.2.1", "icmp", None),
        ("192.0.2.1", "tcp", None),
        ("192.0.2.1", "udp", None),
        ("192.0.2.1", "all", 53),
        ("192.0.2.1", "tcp", True),
    ]
    for target, protocol, port in invalid:
        ok, _, error = HostExecutor.execute_mitigation(target, protocol, port)
        assert not ok and error
    assert calls == []


def test_mitigation_rejects_invalid_ip_before_nft(monkeypatch):
    calls = []
    monkeypatch.setattr(HostExecutor, "_run_cmd", staticmethod(lambda cmd: calls.append(cmd) or (True, "", "")))

    ok, _, error = HostExecutor.execute_mitigation("203.0.113.1/24", "all")
    assert not ok
    assert "invalid ip" in error.lower()
    assert calls == []


@pytest.mark.parametrize("success", [True, False])
def test_duplicate_block_or_unreadable_chain_never_appends(monkeypatch, success):
    calls = []

    def run(cmd):
        calls.append(cmd)
        if "list" in cmd:
            return (True, "ip saddr 192.0.2.10 tcp dport 443 drop # handle 5", "") if success else (
                False, "", "permission denied")
        return True, "", ""

    monkeypatch.setattr(HostExecutor, "_run_cmd", run)
    monkeypatch.setattr("security.host_executor.protected_block_reason", lambda address: "")
    ok, output, error = HostExecutor.execute_mitigation("192.0.2.10", "tcp", 443)
    assert ok is success
    assert ("already" in output) if success else ("permission denied" in error)
    assert all("rule" not in cmd for cmd in calls)


def test_ip_wide_rule_does_not_hide_a_missing_port_rule(monkeypatch):
    calls = []

    def run(cmd):
        calls.append(cmd)
        return True, "ip saddr 192.0.2.10 drop # handle 5", ""

    monkeypatch.setattr(HostExecutor, "_run_cmd", run)
    monkeypatch.setattr("security.host_executor.protected_block_reason", lambda address: "")
    assert HostExecutor.execute_mitigation("192.0.2.10", "tcp", 443)[0]
    assert calls[-1][-4:] == ["tcp", "dport", "443", "drop"]
