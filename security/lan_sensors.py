"""Tripwires on the local network, read by the gate.

A sensor (sensor/kaia_sensor.py) sits on a spare computer that nothing has a
reason to contact, and writes down who does. The gate asks it for news every
POLL_INTERVAL seconds. The sensor never calls the gate, so the sensor's network
needs no way in to this computer.

Configured by ``KAIA_LAN_SENSORS`` ("name=address:port, ..."). Each sensor holds
its own key, derived from the gate's signing secret and the sensor's name: a
stolen sensor can lie about its own visitors and nothing else.

Alert-only. An address seen by a sensor is never blocked automatically: it may
well be this computer's own, running somebody else's instructions. In that case
the event also names the program, from the gate's connection telemetry.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import ipaddress
import logging
import os
import re
import secrets
import socket
import threading
import time
from typing import Callable, Iterable, List, NamedTuple, Optional

from security import control_health

logger = logging.getLogger(__name__)

POLL_INTERVAL = 15.0
TIMEOUT = 5.0
REPEAT_SECONDS = 600.0       # one address keeps knocking: one event per this long
MAX_SENSORS = 16
EVENT_CONTACT = "lan_honeypot_contact"
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")


def _load_protocol():
    """The sensor's own file, so both ends share one definition of the format."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sensor", "kaia_sensor.py")
    spec = importlib.util.spec_from_file_location("kaia_sensor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protocol = _load_protocol()


class SensorAddress(NamedTuple):
    name: str
    host: str
    port: int


def parse_sensors(text: str) -> List[SensorAddress]:
    """"name=address:port, ..." -> sensors. Only literal private IPv4 addresses."""
    sensors = []
    for item in filter(None, (part.strip() for part in (text or "").split(","))):
        name, _, where = item.partition("=")
        host, _, port = where.rpartition(":")
        if not _NAME.fullmatch(name):
            raise ValueError(f"invalid sensor name {name[:40]!r}")
        address = ipaddress.IPv4Address(host)
        if not address.is_private or address.is_unspecified:
            raise ValueError(f"sensor {name}: {host} is not a private address")
        if not port.isdigit() or not 1 <= int(port) <= 65535:
            raise ValueError(f"sensor {name}: invalid port {port[:10]!r}")
        if name in {s.name for s in sensors}:
            raise ValueError(f"sensor {name} is listed twice")
        sensors.append(SensorAddress(name, str(address), int(port)))
    if len(sensors) > MAX_SENSORS:
        raise ValueError(f"more than {MAX_SENSORS} sensors")
    return sensors


def sensor_key(secret: str, name: str) -> bytes:
    return hmac.new(secret.encode(), b"kaia-lan-sensor:" + name.encode(), hashlib.sha256).digest()


def ask(sensor: SensorAddress, key: bytes, run: str = "", after: int = 0, timeout: float = TIMEOUT) -> dict:
    """One poll. The answer is bounded, and verified before it is parsed."""
    nonce = secrets.token_hex(16)
    deadline = time.monotonic() + timeout
    data = bytearray()
    with socket.create_connection((sensor.host, sensor.port), timeout=timeout) as conn:
        conn.sendall(protocol.build_message(key, b"kaia-sensor-request",
                                            {"v": protocol.PROTOCOL, "nonce": nonce, "run": run, "after": after}))
        while data.count(b"\n") < 2:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("no complete answer in time")
            conn.settimeout(left)
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
            if len(data) > protocol.MAX_RESPONSE_BYTES:
                raise ValueError("answer too long")
    if not data:
        raise ConnectionError("hung up without an answer (does it hold this gate's key?)")
    answer = protocol.open_message(key, b"kaia-sensor-answer", bytes(data))
    if answer.get("nonce") != nonce or answer.get("name") != sensor.name:
        raise ValueError("answer to another question")
    if not isinstance(answer.get("run"), str) or type(answer.get("last")) is not int \
            or not isinstance(answer.get("events"), list):
        raise ValueError("incomplete answer")
    return answer


def _clean_events(answer: dict) -> List[dict]:
    """Well-formed contacts only. A sensor that was taken over still has its key."""
    events = []
    for event in answer["events"][:protocol.MAX_EVENTS_PER_ANSWER]:
        if not isinstance(event, dict) or type(event.get("port")) is not int or not 0 < event["port"] < 65536:
            continue
        try:
            ip = str(ipaddress.ip_address(event.get("ip")))
        except ValueError:
            continue
        said = str(event.get("said") or "")[:protocol.MAX_PREVIEW]
        events.append({"ip": ip, "port": event["port"],
                       "said": protocol.printable(said.encode("ascii", "replace"))})
    return events


def _own_addresses() -> set:
    from security.host_executor import local_addresses
    try:
        return {str(a) for a in local_addresses()}
    except Exception as e:
        logger.warning("Cannot list this host's addresses: %s", e)
        return set()


class LanSensorMonitor:
    """In the gate: poll the sensors, record contacts, report whether they answer."""

    def __init__(self, sensors: Iterable[SensorAddress], secret: str, *, log_event=None,
                 connections: Optional[Callable[[], list]] = None, own_addresses: Callable[[], set] = _own_addresses,
                 clock=time.time, interval: float = POLL_INTERVAL):
        self.sensors = list(sensors)
        self._keys = {s.name: sensor_key(secret, s.name) for s in self.sensors}
        self._log_event = log_event
        self._connections = connections or (lambda: [])
        self._own_addresses = own_addresses
        self._clock = clock
        self.interval = interval
        self._position = {s.name: ("", 0) for s in self.sensors}   # sensor -> (run, last contact read)
        self._problems = {}
        self._watching = {}
        self._closed = {}         # sensor -> ports it could not open
        self.lost = 0
        self._reported = {}       # (sensor, ip) -> (time, ports already reported)
        self.contacts = 0
        self._stop = threading.Event()
        self._thread = None

    def _programs(self, sensor: SensorAddress, ports: set) -> List[str]:
        """Programs on this computer seen connecting to those ports of the sensor."""
        found = []
        for c in self._connections():
            if c.get("daddr") == sensor.host and c.get("dport") in ports:
                name = f"{c.get('program')} (PID {c.get('pid')})"
                if name not in found:
                    found.append(name)
        return found[:3]

    def _record(self, sensor: SensorAddress, ip: str, events: List[dict]) -> None:
        now = self._clock()
        ports = {e["port"] for e in events}
        at, known = self._reported.get((sensor.name, ip), (0.0, set()))
        if now - at < REPEAT_SECONDS and ports <= known:
            return
        if len(self._reported) > 4096:
            self._reported = {k: v for k, v in self._reported.items() if now - v[0] < REPEAT_SECONDS}
        fresh = now - at >= REPEAT_SECONDS
        self._reported[(sensor.name, ip)] = (now, ports if fresh else known | ports)

        def label(port):
            service = protocol.SERVICES.get(port, ("the report port" if port == sensor.port else "",))[0]
            return f"{port} ({service})" if service else str(port)

        listed = sorted(ports)
        detail = f"knocked on {sensor.name}: port {', '.join(label(p) for p in listed[:8])}"
        if len(listed) > 8:
            detail += f" and {len(listed) - 8} more"
        actor = ip
        if ip in self._own_addresses():
            actor = f"{ip} (this computer)"
            programs = self._programs(sensor, ports)
            detail += f"; by {', '.join(programs)}" if programs else "; by an unknown program"
        said = next((e["said"] for e in events if e["said"]), "")
        if said:
            detail += f'; said "{said}"'
        self.contacts += 1
        logger.critical("LAN TRIPWIRE: %s %s", actor, detail)
        log = self._log_event
        if log is None:
            from security.db import log_security_event as log
        log(event_type=EVENT_CONTACT, source="lan_sensors", actor=actor, payload_hash=detail[:300],
            disposition="observed", session_id="system_protection")

    def poll_once(self) -> None:
        for sensor in self.sensors:
            if self._stop.is_set():
                return
            run, after = self._position[sensor.name]
            try:
                answer = ask(sensor, self._keys[sensor.name], run, after)
            except Exception as e:
                if sensor.name not in self._problems:
                    logger.warning("LAN sensor %s does not answer: %s", sensor.name, e)
                self._problems[sensor.name] = str(e)[:120]
                continue
            if self._problems.pop(sensor.name, None):
                logger.info("LAN sensor %s answers again", sensor.name)
            events = _clean_events(answer)
            # More may be waiting than one answer holds: go on from what was read.
            numbers = [e.get("n") for e in answer["events"] if isinstance(e, dict) and type(e.get("n")) is int]
            self._position[sensor.name] = (answer["run"], max(numbers, default=answer["last"]))
            self._watching[sensor.name] = len(answer.get("listening") or [])
            closed = answer.get("failed")
            self._closed[sensor.name] = [p for p in closed if type(p) is int][:20] if isinstance(closed, list) else []
            lost = answer.get("lost")
            if type(lost) is int and lost > 0 and run == answer["run"]:
                # Its memory ran over before it was asked: somebody knocked very often.
                logger.warning("LAN sensor %s: %d contacts were overwritten before they were read", sensor.name, lost)
                self.lost += min(lost, 10**6)
            by_address = {}
            for event in events:
                by_address.setdefault(event["ip"], []).append(event)
            for ip, group in by_address.items():
                self._record(sensor, ip, group)
        self._report()

    def _report(self) -> None:
        beat = 2 * self.interval + TIMEOUT * len(self.sensors)
        parts = [f"{s.name}: " + (f"no answer ({self._problems[s.name]})" if s.name in self._problems
                                  else f"watching {self._watching.get(s.name, 0)} ports"
                                       + (f", could not open {', '.join(map(str, self._closed[s.name]))}"
                                          if self._closed.get(s.name) else "")) for s in self.sensors]
        blind = [s.name for s in self.sensors if s.name not in self._problems and s.name in self._watching
                 and (not self._watching[s.name] or self._closed.get(s.name))]
        control_health.report("lan_sensors", "degraded" if self._problems or blind else "active",
                              "; ".join(parts) + f"; {self.contacts} contacts"
                              + (f"; {self.lost} not read in time" if self.lost else ""), heartbeat_interval=beat)
        control_health.heartbeat("lan_sensors")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception as e:
                logger.error("LAN sensor poll failed: %s", e)
            self._stop.wait(self.interval)

    def start(self) -> None:
        if not self.sensors:
            control_health.report("lan_sensors", "off", "no sensor configured (KAIA_LAN_SENSORS)")
            return
        control_health.report("lan_sensors", "active", f"asking {len(self.sensors)} sensors",
                              heartbeat_interval=2 * self.interval + TIMEOUT * len(self.sensors))
        self._thread = threading.Thread(target=self._run, daemon=True, name="lan-sensors")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def start_from_environment(secret: str, ebpf=None) -> LanSensorMonitor:
    """The gate's entry point. A bad setting turns the sensors off, not the gate."""
    try:
        sensors = parse_sensors(os.environ.get("KAIA_LAN_SENSORS", ""))
    except ValueError as e:
        logger.error("KAIA_LAN_SENSORS is not usable: %s", e)
        control_health.report("lan_sensors", "failed", f"KAIA_LAN_SENSORS is not usable: {e}")
        return LanSensorMonitor([], secret)
    monitor = LanSensorMonitor(sensors, secret, connections=getattr(ebpf, "get_watched_contacts", None))
    if ebpf is not None:
        ebpf.watched_hosts = frozenset(s.host for s in sensors)
    monitor.start()
    return monitor
