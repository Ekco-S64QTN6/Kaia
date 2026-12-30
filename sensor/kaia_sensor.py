#!/usr/bin/env python3
"""A tripwire for the local network.

Runs on a spare computer (a Raspberry Pi will do) that has no reason to be
contacted on these ports. It listens where an intruder looks first, answers
with a bare greeting, writes down who came and what they said, and hangs up.
Nothing it receives is executed, stored on disk or passed on, and it never opens
a connection of its own: its unit forbids the connect() call.

Kaia's Policy Gate asks for new contacts on ``report_port``. Both directions are
signed with a key only the two of them hold (HMAC-SHA256), so nobody else can
read the list, and an answer cannot be forged or replayed. A visitor who tries
the report port without the key is a contact like any other.

Standard library only. The same file is installed on the sensor and imported by
the gate (security/lan_sensors.py), so the two cannot disagree about the format.

    kaia_sensor.py --config config.json --key key
"""

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from collections import OrderedDict, deque

PROTOCOL = 1
MAX_REQUEST_BYTES = 512
MAX_RESPONSE_BYTES = 128 * 1024
MAX_EVENTS_PER_ANSWER = 100
MAX_EVENTS_KEPT = 1000
MAX_CLIENTS = 64
MAX_PREVIEW = 120
LISTEN_SECONDS = 5.0       # how long a visitor may talk
MERGE_SECONDS = 60.0       # repeated contacts from one address to one port

# What answers on each port, and the name the report uses for it. No product or
# version is claimed; most services wait for the client to speak first.
SERVICES = {
    21: ("ftp", b"220 ready\r\n"),
    23: ("telnet", b"\r\nlogin: "),
    25: ("smtp", b"220 ready ESMTP\r\n"),
    445: ("file sharing", b""),
    1433: ("mssql", b""),
    2375: ("docker", b""),
    3306: ("mysql", b""),
    3389: ("remote desktop", b""),
    5432: ("postgres", b""),
    5900: ("vnc", b"RFB 003.008\n"),
    6379: ("redis", b""),
    8080: ("web", b""),
    9200: ("search", b""),
    27017: ("mongodb", b""),
}


def sign(key: bytes, purpose: bytes, body: bytes) -> str:
    return hmac.new(key, purpose + b"\n" + body, hashlib.sha256).hexdigest()


def build_message(key: bytes, purpose: bytes, content: dict) -> bytes:
    body = json.dumps(content, separators=(",", ":"), sort_keys=True).encode()
    return body + b"\n" + sign(key, purpose, body).encode() + b"\n"


def open_message(key: bytes, purpose: bytes, data: bytes) -> dict:
    """The content of a signed message. Nothing is parsed before the signature holds."""
    body, _, rest = data.partition(b"\n")
    if not hmac.compare_digest(sign(key, purpose, body).encode(), rest.strip()):
        raise ValueError("bad signature")
    content = json.loads(body)
    if not isinstance(content, dict) or content.get("v") != PROTOCOL:
        raise ValueError("unknown protocol version")
    return content


def printable(data: bytes, limit: int = MAX_PREVIEW) -> str:
    """What a visitor sent, safe to show anywhere: plain ASCII, bounded."""
    text = "".join(chr(b) if 32 <= b < 127 else " " if b in b"\r\n\t" else "." for b in data[:limit * 2])
    return " ".join(text.split())[:limit]


class Sensor:
    def __init__(self, name, key, ports, report_port, address="0.0.0.0", clock=time.time):
        if len(key) < 32:
            raise ValueError("the key must be at least 32 bytes")
        self.name, self.key, self.address, self.clock = name, key, address, clock
        self.ports, self.report_port = list(ports), report_port
        self.run_id = secrets.token_hex(8)     # tells the gate that numbering began again
        self.events = deque(maxlen=MAX_EVENTS_KEPT)
        self.last = 0
        self.listening, self.failed = [], []
        self._merging = OrderedDict()          # (ip, port) -> time of the last contact written down
        self._used_nonces = deque(maxlen=4096)
        self._clients = 0
        self._servers = []

    # --- record ---
    def record(self, ip: str, port: int, said: bytes = b"") -> None:
        now = self.clock()
        if now - self._merging.get((ip, port), -MERGE_SECONDS) < MERGE_SECONDS:
            return
        self._merging[(ip, port)] = now
        self._merging.move_to_end((ip, port))
        while len(self._merging) > 4096:
            self._merging.popitem(last=False)
        self.last += 1
        event = {"n": self.last, "t": round(now, 1), "ip": ip, "port": port, "said": printable(said)}
        self.events.append(event)
        print(f"contact from {ip} on port {port}" + (f": {event['said']}" if event["said"] else ""), flush=True)

    # --- the trap ---
    async def visitor(self, reader, writer, port):
        ip = (writer.get_extra_info("peername") or ("unknown",))[0]
        said = b""
        self._clients += 1
        try:
            if self._clients <= MAX_CLIENTS:
                writer.write(SERVICES.get(port, ("", b""))[1])
                said = await asyncio.wait_for(reader.read(MAX_REQUEST_BYTES), LISTEN_SECONDS)
        except (asyncio.TimeoutError, OSError):
            pass
        finally:
            self._clients -= 1
            self.record(ip, port, said)
            writer.close()

    # --- the report ---
    def answer(self, request: bytes) -> bytes:
        """The signed list of new contacts, or ValueError for anyone without the key."""
        asked = open_message(self.key, b"kaia-sensor-request", request)
        nonce = asked.get("nonce")
        if not isinstance(nonce, str) or not 16 <= len(nonce) <= 64 or nonce in self._used_nonces:
            raise ValueError("missing or repeated nonce")
        self._used_nonces.append(nonce)
        after = asked.get("after")
        if asked.get("run") != self.run_id or type(after) is not int:
            after = 0
        new = [e for e in self.events if e["n"] > after][:MAX_EVENTS_PER_ANSWER]
        oldest = self.events[0]["n"] if self.events else self.last + 1
        return build_message(self.key, b"kaia-sensor-answer", {
            "v": PROTOCOL, "nonce": nonce, "name": self.name, "run": self.run_id, "last": self.last,
            "lost": max(0, oldest - after - 1), "now": round(self.clock(), 1),
            "listening": self.listening, "failed": self.failed, "events": new,
        })

    async def reporter(self, reader, writer):
        ip = (writer.get_extra_info("peername") or ("unknown",))[0]
        request = b""
        try:
            async def two_lines():
                return await reader.readline() + await reader.readline()
            request = await asyncio.wait_for(two_lines(), LISTEN_SECONDS)
            writer.write(self.answer(request))
            await asyncio.wait_for(writer.drain(), LISTEN_SECONDS)
        except (ValueError, asyncio.TimeoutError, OSError):
            self.record(ip, self.report_port, request)
        finally:
            writer.close()

    async def start(self):
        for port in self.ports:
            try:
                self._servers.append(await asyncio.start_server(
                    lambda r, w, port=port: self.visitor(r, w, port), self.address, port, limit=MAX_REQUEST_BYTES))
                self.listening.append(port)
            except OSError as e:     # a real service has the port
                self.failed.append(port)
                print(f"port {port} not watched: {e}", file=sys.stderr, flush=True)
        self._servers.append(await asyncio.start_server(
            self.reporter, self.address, self.report_port, limit=MAX_REQUEST_BYTES))
        print(f"{self.name}: watching {len(self.listening)} ports, reporting on {self.report_port}", flush=True)

    async def stop(self):
        for server in self._servers:
            server.close()


def load(config_path, key_path):
    with open(config_path, encoding="utf-8") as f:
        settings = json.load(f)
    with open(key_path, encoding="ascii") as f:
        key = bytes.fromhex(f.read().strip())
    ports = [int(p) for p in settings.get("ports") or SERVICES]
    return Sensor(str(settings["name"]), key, ports, int(settings["report_port"]))


async def serve(sensor):
    await sensor.start()
    if not sensor.listening:
        sys.exit("no port could be watched")
    await asyncio.Event().wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--key", default=os.path.join(os.environ.get("CREDENTIALS_DIRECTORY", "."), "key"))
    options = parser.parse_args()
    try:
        asyncio.run(serve(load(options.config, options.key)))
    except KeyboardInterrupt:
        pass
