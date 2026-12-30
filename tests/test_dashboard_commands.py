"""Terminal input, rendering and command outcomes without a terminal or host actions."""

import curses
import json
from types import SimpleNamespace

import pytest

import config
import kaia_dashboard as dashboard
from core import web_bridge
from security import db, policy_gate
from security.host_executor import HostExecutor


@pytest.fixture
def ui(monkeypatch):
    # Drive the real queue synchronously, without launching a background worker.
    monkeypatch.setattr(dashboard.threading.Thread, "start", lambda self: None)
    instance = dashboard.KaiamonUI()
    instance._layout.calculate_layout(50, 150)
    return instance


def _type(ui, text):
    keys = iter(map(ord, text))
    ui._stdscr = SimpleNamespace(getch=lambda: next(keys))
    for _ in text:
        assert ui._handle_input()


@pytest.mark.parametrize("command", [
    "block 192.0.2.1", "restart sshd", "check threat 192.0.2.1",
    "show fim alerts", "add rule coffee query.example", "lockdown",
])
def test_shortcuts_do_not_consume_command_characters(ui, command):
    _type(ui, command + "\n")
    assert ui._cmd_queue.get_nowait() == command
    assert not ui._collector_mgr.log_collector.paused
    assert ui._collector_mgr.log_collector.filter_mode == "All"


def test_prompt_does_not_erase_the_most_recent_response(ui, monkeypatch):
    monkeypatch.setattr(curses, "color_pair", lambda n: n)
    ui._responses = ["first", "second", "operation failed"]
    rows = {}
    ui._safe_addstr = lambda y, x, text, color: rows.update({y: text})
    ui._draw_command_pane(dashboard.KaiamonSnapshot())
    assert "operation failed" in rows.values()


def test_terminal_commands_reach_the_gate_only_after_confirmation_for_lockdown(ui, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SECURITY_DB_PATH", str(tmp_path / "events.db"))
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", str(tmp_path / "ledger.json"))
    db.initialize_db()
    gate = policy_gate.PolicyGate()
    calls = []
    monkeypatch.setattr(HostExecutor, "execute_mitigation",
                        lambda ip, protocol, port: (calls.append(("block", ip)) or True, "", ""))
    monkeypatch.setattr(HostExecutor, "execute_unmitigation",
                        lambda ip, protocol, port: (calls.append(("unblock", ip)) or True, "", ""))
    monkeypatch.setattr(policy_gate, "trigger_lockdown", lambda reason: calls.append(("lockdown", reason)))

    def send(action, payload, token):
        assert payload["session_id"] == "dashboard"
        response = gate.evaluate_and_execute(dict(payload, action=action, capability_token=token))
        return response["status"] == "success", response

    monkeypatch.setattr(dashboard, "send_policy_gate_ipc", send)
    for command in ("block 192.0.2.1", "unblock 192.0.2.1", "lockdown", "n",
                    "lockdown", "", "yes", "lockdown", "yes"):
        _type(ui, command + "\n")
    ui._cmd_stop = SimpleNamespace(is_set=ui._cmd_queue.empty)
    ui._command_worker()
    assert calls == [("block", "192.0.2.1"), ("unblock", "192.0.2.1"), ("lockdown", "operator_command")]
    ledger = [json.loads(line) for line in (tmp_path / "ledger.json").read_text().splitlines()]
    assert [r["result"] for r in ledger] == ["approved"] * 3


def test_operator_sees_executor_error_detail(monkeypatch):
    monkeypatch.setattr(web_bridge, "send_policy_gate_ipc",
                        lambda *a: (False, {"status": "error", "stderr": "Cannot apply rule"}))
    result = web_bridge.dispatch_operator_command("block 192.0.2.1")
    assert not result["success"]
    assert "Cannot apply rule" in result["lines"][0]


def test_unreadable_history_does_not_report_success(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SECURITY_DB_PATH", str(tmp_path / "missing.db"))
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", str(tmp_path))
    for command in ("show audit", "list recent blocks"):
        result = web_bridge.dispatch_operator_command(command)
        assert not result["success"]
        assert "[ERROR]" in result["lines"][0]


def test_operator_can_remove_one_listed_port_scope(tmp_path, monkeypatch):
    from scripts.kaia_restore_blocks import collect_blocks
    monkeypatch.setattr(config, "SECURITY_DB_PATH", str(tmp_path / "events.db"))
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", str(tmp_path / "ledger.json"))
    db.initialize_db()
    gate = policy_gate.PolicyGate()
    applied = []
    monkeypatch.setattr(HostExecutor, "execute_mitigation", lambda *scope: (True, "", ""))
    monkeypatch.setattr(HostExecutor, "execute_unmitigation", lambda *scope: (applied.append(scope) or True, "", ""))

    def send(action, payload, token):
        response = gate.evaluate_and_execute(dict(payload, action=action, capability_token=token))
        return response["status"] == "success", response

    monkeypatch.setattr(web_bridge, "send_policy_gate_ipc", send)
    execute = web_bridge.dispatch_operator_command
    for suffix in ("", " tcp/443", " udp/443"):
        assert execute("block 2001:db8::3" + suffix)["success"]
    assert execute("unblock 2001:db8::3 tcp/443")["success"]
    assert applied == [("2001:db8::3", "tcp", 443)]
    assert [(b["protocol"], b["port"]) for b in collect_blocks(config.AUDIT_LOG_PATH)] == [
        ("all", None), ("udp", 443),
    ]


@pytest.mark.parametrize("cmd", [
    "block *", "unblock abc", "block 192.0.2.1 tcp/0", "block 192.0.2.1 udp/65536",
    "unblock 192.0.2.1 icmp/1", "unblock 192.0.2.1 all/53", "block 192.0.2.1 tcp",
])
def test_invalid_rule_does_not_mint_a_token(monkeypatch, cmd):
    monkeypatch.setattr(web_bridge, "generate_capability_token", lambda *a, **kw: pytest.fail("issued token"))
    assert not web_bridge.dispatch_operator_command(cmd)["success"]
