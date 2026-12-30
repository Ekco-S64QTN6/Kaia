"""The tripwire on a spare computer, and the gate that asks it for news."""

import asyncio
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

from security import control_health, lan_sensors
from security.alert_levels import level_of
from security.lan_sensors import LanSensorMonitor, SensorAddress, ask, parse_sensors, protocol, sensor_key

ROOT = Path(__file__).resolve().parent.parent
SECRET = "ab" * 32


def _free_ports(n):
    held = [socket.create_server(("127.0.0.1", 0)) for _ in range(n)]
    ports = [s.getsockname()[1] for s in held]
    for s in held:
        s.close()
    return ports


@pytest.fixture
def trap(monkeypatch):
    """A real sensor on loopback, in its own thread and event loop."""
    a, b, report = _free_ports(3)
    monkeypatch.setitem(protocol.SERVICES, a, ("telnet", b"login: "))
    monkeypatch.setattr(protocol, "LISTEN_SECONDS", 0.5)
    sensor = protocol.Sensor("spare", sensor_key(SECRET, "spare"), [a, b], report, address="127.0.0.1")
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    asyncio.run_coroutine_threadsafe(sensor.start(), loop).result(5)
    yield SimpleNamespace(sensor=sensor, a=a, b=b, address=SensorAddress("spare", "127.0.0.1", report))
    asyncio.run_coroutine_threadsafe(sensor.stop(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)


def _knock(port, say=b""):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.settimeout(5)
        greeting = s.recv(64) if port_greets(port) else b""
        if say:
            s.sendall(say)
        s.shutdown(socket.SHUT_WR)
        try:
            while s.recv(64):
                pass
        except OSError:
            pass
    return greeting


def port_greets(port):
    return bool(protocol.SERVICES.get(port, ("", b""))[1])


def _wait(condition):
    deadline = time.time() + 5
    while not condition() and time.time() < deadline:
        time.sleep(0.01)
    assert condition()


def _monitor(trap, **kw):
    events = []
    kw.setdefault("own_addresses", lambda: set())
    monitor = LanSensorMonitor([trap.address], SECRET, log_event=lambda **e: events.append(e), **kw)
    return monitor, events


# ── the trap ───────────────────────────────────────────────────────────────
def test_a_visitor_is_greeted_written_down_and_reported_once(trap):
    assert _knock(trap.a, b"root\r\nhunter2\r\n") == b"login: "
    _wait(lambda: trap.sensor.last == 1)
    monitor, events = _monitor(trap)
    monitor.poll_once()
    monitor.poll_once()
    (event,) = events
    assert event["event_type"] == "lan_honeypot_contact" and event["disposition"] == "observed"
    assert event["actor"] == "127.0.0.1"
    assert event["payload_hash"] == f'knocked on spare: port {trap.a} (telnet); said "root hunter2"'
    assert level_of("lan_honeypot_contact")[0] == "critical"


def test_a_scan_is_one_event_naming_every_port(trap):
    _knock(trap.a)
    _knock(trap.b)
    _wait(lambda: trap.sensor.last == 2)
    monitor, events = _monitor(trap)
    monitor.poll_once()
    assert len(events) == 1 and str(trap.a) in events[0]["payload_hash"] and str(trap.b) in events[0]["payload_hash"]


def test_a_persistent_visitor_cannot_flood_the_event_history(trap):
    now = [1000.0]
    trap.sensor.clock = lambda: now[0]
    monitor, events = _monitor(trap, clock=lambda: now[0])
    for _ in range(60):                       # an hour of knocking, once a minute
        trap.sensor.record("10.0.0.9", trap.a, b"x")
        monitor.poll_once()
        now[0] += 60
    assert len(events) == 6
    trap.sensor.record("10.0.0.9", trap.b)    # ... but a new port is news at once
    monitor.poll_once()
    assert len(events) == 7


def test_a_contact_from_this_computer_names_the_program(trap):
    trap.sensor.record("127.0.0.1", trap.a)
    seen = [{"pid": 77, "program": "agent", "daddr": "127.0.0.1", "dport": trap.a},
            {"pid": 78, "program": "innocent", "daddr": "127.0.0.1", "dport": 9}]
    monitor, events = _monitor(trap, own_addresses=lambda: {"127.0.0.1"}, connections=lambda: seen)
    monitor.poll_once()
    assert events[0]["actor"] == "127.0.0.1 (this computer)"
    assert "by agent (PID 77)" in events[0]["payload_hash"] and "innocent" not in events[0]["payload_hash"]


def test_the_report_port_answers_only_the_key_and_records_everyone_else(trap):
    stranger = SensorAddress("spare", "127.0.0.1", trap.address.port)
    with pytest.raises(ConnectionError):
        ask(stranger, sensor_key("cd" * 32, "spare"))
    with socket.create_connection(("127.0.0.1", trap.address.port), timeout=5) as s:
        s.sendall(b"GET / HTTP/1.0\r\n\r\n")
        assert s.recv(10) == b""
    trap_events = trap.sensor.events
    _wait(lambda: len(trap_events) == 1)      # the two were within the minute
    assert trap_events[0]["port"] == trap.address.port


def test_a_recorded_question_cannot_be_asked_again(trap):
    question = protocol.build_message(trap.sensor.key, b"kaia-sensor-request",
                                      {"v": 1, "nonce": "n" * 32, "run": "", "after": 0})
    assert trap.sensor.answer(question)
    with pytest.raises(ValueError):
        trap.sensor.answer(question)


def test_an_answer_to_another_question_is_refused(trap, monkeypatch):
    stale = trap.sensor.answer(protocol.build_message(
        trap.sensor.key, b"kaia-sensor-request", {"v": 1, "nonce": "o" * 32, "run": "", "after": 0}))
    monkeypatch.setattr(trap.sensor, "answer", lambda request: stale)
    with pytest.raises(ValueError, match="another question"):
        ask(trap.address, trap.sensor.key)


def test_a_restarted_sensor_is_read_from_the_beginning(trap):
    monitor, events = _monitor(trap)
    for i in range(3):
        trap.sensor.record(f"10.0.0.{i + 1}", trap.a)
    monitor.poll_once()
    assert len(events) == 3
    trap.sensor.run_id, trap.sensor.last = "after-reboot", 0
    trap.sensor.events.clear()
    trap.sensor.record("10.0.0.99", trap.a)
    monitor.poll_once()
    assert [e["actor"] for e in events[3:]] == ["10.0.0.99"]


def test_more_contacts_than_one_answer_holds_are_all_read(trap, monkeypatch):
    monkeypatch.setattr(protocol, "MAX_EVENTS_PER_ANSWER", 10)
    for i in range(35):
        trap.sensor.record(f"10.0.0.{i + 1}", trap.a)
    monitor, events = _monitor(trap)
    for _ in range(4):
        monitor.poll_once()
    assert len(events) == 35


def test_a_port_in_use_is_reported_not_fatal(monkeypatch):
    taken = socket.create_server(("127.0.0.1", 0))
    free, report = _free_ports(2)
    sensor = protocol.Sensor("s", b"k" * 32, [taken.getsockname()[1], free], report, address="127.0.0.1")

    async def go():
        await sensor.start()
        await sensor.stop()
    try:
        asyncio.run(go())
    finally:
        taken.close()
    assert sensor.listening == [free] and len(sensor.failed) == 1


# ── the gate's side ────────────────────────────────────────────────────────
def test_a_taken_over_sensor_cannot_write_what_it_likes():
    answer = {"events": [
        {"n": 1, "ip": "10.0.0.5", "port": 22, "said": "\x1b[2J<b>" + "x" * 500},
        {"n": 2, "ip": "10.0.0.5; rm -rf /", "port": 22}, {"n": 3, "ip": "10.0.0.6", "port": "22"},
        {"n": 4, "ip": "10.0.0.6", "port": True}, "nonsense", {"n": 5, "ip": "10.0.0.7", "port": 99999}]}
    (event,) = lan_sensors._clean_events(answer)
    assert event["ip"] == "10.0.0.5" and "\x1b" not in event["said"] and len(event["said"]) <= protocol.MAX_PREVIEW


def test_a_silent_sensor_degrades_health_and_is_logged_once(monkeypatch, caplog):
    states = []
    monkeypatch.setattr(control_health, "report",
                        lambda name, state, detail="", heartbeat_interval=None: states.append((name, state, detail)))
    (port,) = _free_ports(1)
    monitor = LanSensorMonitor([SensorAddress("spare", "127.0.0.1", port)], SECRET, log_event=lambda **e: None)
    monitor.poll_once()
    monitor.poll_once()
    assert states[-1][:2] == ("lan_sensors", "degraded") and "spare: no answer" in states[-1][2]
    assert len([r for r in caplog.records if "does not answer" in r.message]) == 1


@pytest.mark.parametrize("text", ["spare=8.8.8.8:7117", "spare=pi.local:7117", "Spare=10.0.0.1:1", "spare=10.0.0.1:0",
                                  "spare=10.0.0.1:x", "spare", "a=10.0.0.1:1,a=10.0.0.2:1", "../x=10.0.0.1:1"])
def test_only_literal_private_addresses_are_accepted(text):
    with pytest.raises(ValueError):
        parse_sensors(text)


def test_a_bad_setting_is_a_failed_control_not_a_dead_gate(monkeypatch):
    states = {}
    monkeypatch.setattr(control_health, "report",
                        lambda name, state, detail="", heartbeat_interval=None: states.__setitem__(name, state))
    monkeypatch.setenv("KAIA_LAN_SENSORS", "nonsense")
    assert lan_sensors.start_from_environment(SECRET).sensors == []
    assert states["lan_sensors"] == "failed"
    monkeypatch.delenv("KAIA_LAN_SENSORS")
    lan_sensors.start_from_environment(SECRET)
    assert states["lan_sensors"] == "off"


def test_each_sensor_has_its_own_key_and_never_the_secret():
    a, b = sensor_key(SECRET, "a"), sensor_key(SECRET, "b")
    assert a != b and SECRET.encode() not in (a, b) and a.hex() != SECRET


def test_the_gates_own_questions_are_not_a_contact_but_a_scan_from_here_is():
    from security import behaviour_baseline as bb
    from tests.test_probe_events import _connect
    from security.ebpf_telemetry import EBPFTelemetryEngine
    engine = EBPFTelemetryEngine()
    engine.conn_baseline = bb.ConnBaseline(None, log_event=lambda **k: None, learning_seconds=0)
    engine.watched_hosts = frozenset({"10.9.0.11"})
    _connect(engine, "10.9.0.11", 7117, pid=os.getpid())
    assert engine.get_watched_contacts() == [] and engine.get_recent_connections() == []
    _connect(engine, "10.9.0.11", 23, program=b"nmap", pid=5)
    assert engine.get_watched_contacts() == [{"pid": 5, "program": "nmap", "daddr": "10.9.0.11", "dport": 23}]


# ── installing it ──────────────────────────────────────────────────────────
def _script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("kaia_lan_sensor", ROOT / "scripts/kaia_lan_sensor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_install_sends_the_key_only_inside_the_connection(trap, monkeypatch, capsys):
    script, calls = _script(), []
    monkeypatch.setenv("KAIA_CAPABILITY_TOKEN_SECRET", SECRET)
    monkeypatch.setenv("KAIA_LAN_SENSORS", "other=10.9.0.12:7117")
    monkeypatch.setattr(script.subprocess, "run",
                        lambda cmd, input=b"": calls.append((cmd, input)) or SimpleNamespace(returncode=0))
    assert script.install("pi@127.0.0.1", "spare", trap.address.port, [trap.a]) == 0
    (cmd, sent), out = calls[0], capsys.readouterr().out
    key = sensor_key(SECRET, "spare").hex()
    assert key.encode() in sent and key not in " ".join(cmd) and key not in out and SECRET not in out
    assert SECRET.encode() not in sent
    assert f"KAIA_LAN_SENSORS=other=10.9.0.12:7117,spare=127.0.0.1:{trap.address.port}" in out


def test_install_waits_for_a_slow_board_and_says_when_it_never_comes(trap, monkeypatch):
    script, tries = _script(), []
    monkeypatch.setenv("KAIA_CAPABILITY_TOKEN_SECRET", SECRET)
    monkeypatch.setattr(script.subprocess, "run", lambda cmd, input=b"": SimpleNamespace(returncode=0))
    monkeypatch.setattr(script.time, "sleep", lambda s: None)

    def slow(sensor, key):
        tries.append(1)
        if len(tries) < 4:
            raise ConnectionRefusedError
        return ask(sensor, key)
    monkeypatch.setattr(script.lan_sensors, "ask", slow)
    assert script.install("pi@127.0.0.1", "spare", trap.address.port, [trap.a]) == 0 and len(tries) == 4
    monkeypatch.setattr(script, "START_SECONDS", -1)
    monkeypatch.setattr(script.lan_sensors, "ask", lambda *a: (_ for _ in ()).throw(ConnectionRefusedError()))
    with pytest.raises(SystemExit, match="does not listen"):
        script.install("pi@127.0.0.1", "spare", trap.address.port, [trap.a])


def test_a_host_that_looks_like_an_option_is_refused(monkeypatch):
    script = _script()
    monkeypatch.setattr(script.subprocess, "run", lambda *a, **k: pytest.fail("ran ssh"))
    with pytest.raises(SystemExit):
        script.ssh("-oProxyCommand=id", "true")


def test_the_unit_can_listen_and_nothing_else():
    unit = (ROOT / "sensor/kaia-sensor.service").read_text()
    for line in ("DynamicUser=yes", "CapabilityBoundingSet=CAP_NET_BIND_SERVICE", "NoNewPrivileges=yes",
                 "SystemCallFilter=~connect\n", "NoExecPaths=/", "ProtectSystem=strict"):
        assert line in unit
    source = (ROOT / "sensor/kaia_sensor.py").read_text()
    assert not re.search(r"\b(subprocess|os\.system|eval|exec|open_connection|create_connection)\b", source)


def test_the_installer_accepts_only_a_plain_sensor_list():
    script = (ROOT / "scripts/install_services.sh").read_text()
    pattern = re.search(r"sensors_val\" =~ (\S+) \]\]", script).group(1)
    assert re.match(pattern, "sparrow=10.9.0.11:7117,echo=10.9.0.13:7117")
    for bad in ("a=10.0.0.1:1;id", "a=$(id):1", "a=10.0.0.1:1\nPYTHONPATH=/tmp", "a=10.0.0.1:1 b"):
        assert not re.fullmatch(pattern.strip("^$"), bad)
    unit = (ROOT / "scripts/kaia-policy-gate.service").read_text()
    assert "EnvironmentFile=-/etc/kaia/sensors.env" in unit


def test_sensor_config_round_trip(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"name": "x", "report_port": 7117, "ports": [21]}))
    (tmp_path / "key").write_text("ab" * 32 + "\n")
    sensor = protocol.load(tmp_path / "config.json", tmp_path / "key")
    assert sensor.ports == [21] and sensor.key == bytes.fromhex("ab" * 32)
    (tmp_path / "key").write_text("ab" * 8)
    with pytest.raises(ValueError):
        protocol.load(tmp_path / "config.json", tmp_path / "key")


def test_a_sensor_that_is_half_blind_says_so(monkeypatch):
    reports = []
    monkeypatch.setattr(lan_sensors.control_health, "report", lambda *a, **kw: reports.append(a))
    monitor = lan_sensors.LanSensorMonitor([lan_sensors.SensorAddress("trap", "192.168.1.2", 7443)], "s" * 32)
    answer = {"run": "r1", "last": 5, "events": [], "listening": [22, 80], "failed": [], "lost": 0}
    monkeypatch.setattr(lan_sensors, "ask", lambda *a, **kw: dict(answer))
    monitor.poll_once()
    assert reports[-1][1] == "active"
    answer.update(failed=[445], lost=40)
    monitor.poll_once()
    assert reports[-1][1] == "degraded" and "could not open 445" in reports[-1][2] and "40 not read in time" in reports[-1][2]
    answer.update(failed="nonsense", lost="nonsense", listening=[])
    monitor.poll_once()
    assert reports[-1][1] == "degraded" and "watching 0 ports" in reports[-1][2]
