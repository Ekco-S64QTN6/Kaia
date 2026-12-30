#!/usr/bin/env python3
"""Set up and ask Kaia's network tripwires (docs/LAN_SENSOR.md).

    kaia_lan_sensor.py install pi@10.9.0.11 sparrow [--port 7117] [--watch 21,23,445]
    kaia_lan_sensor.py check
    kaia_lan_sensor.py remove pi@10.9.0.11

Run it on the desktop as yourself, from the checkout. ``install`` copies the
sensor over ssh and starts it there; the account needs sudo on the sensor.
``check`` asks every sensor in KAIA_LAN_SENSORS once and prints its contacts,
without changing what the gate will be told.

The sensor's key is derived from the signing secret in .env. It travels inside
the ssh connection and appears in no command line and no output.
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from security import lan_sensors  # noqa: E402

START_SECONDS = 30

# Runs on the sensor, from a private temporary directory holding the files.
REMOTE_INSTALL = r"""set -e
command -v python3 >/dev/null || { echo "python3 is missing here" >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || { echo "python3 is older than 3.9 here" >&2; exit 1; }
install -d -m 0755 /opt/kaia-sensor
install -d -m 0700 /etc/kaia-sensor
install -m 0644 kaia_sensor.py /opt/kaia-sensor/kaia_sensor.py
install -m 0644 config.json /etc/kaia-sensor/config.json
install -m 0600 key /etc/kaia-sensor/key
chmod 0755 /etc/kaia-sensor
install -m 0644 kaia-sensor.service /etc/systemd/system/kaia-sensor.service
systemctl daemon-reload
systemctl enable --quiet kaia-sensor.service
systemctl restart kaia-sensor.service || { journalctl -u kaia-sensor -n 15 --no-pager >&2; exit 1; }
"""
REMOTE_REMOVE = r"""set -e
systemctl disable --now --quiet kaia-sensor.service 2>/dev/null || true
rm -f /etc/systemd/system/kaia-sensor.service /etc/kaia-sensor/config.json /etc/kaia-sensor/key /opt/kaia-sensor/kaia_sensor.py
rmdir /etc/kaia-sensor /opt/kaia-sensor 2>/dev/null || true
systemctl daemon-reload
"""


def setting(name: str, env_file: Path = ROOT / ".env") -> str:
    """One value from the environment or .env, without evaluating the file."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ""
    for line in lines:
        key, _, value = line.strip().removeprefix("export ").partition("=")
        if key == name:
            return value.strip().strip("\"'")
    return ""


def secret() -> str:
    value = setting("KAIA_CAPABILITY_TOKEN_SECRET")
    if not value:
        sys.exit("KAIA_CAPABILITY_TOKEN_SECRET is not set in .env")
    return value


def bundle(name: str, key: bytes, port: int, watch) -> bytes:
    """The files for one sensor, as a tar stream; only its owner may read them."""
    files = {
        "kaia_sensor.py": (ROOT / "sensor/kaia_sensor.py").read_bytes(),
        "kaia-sensor.service": (ROOT / "sensor/kaia-sensor.service").read_bytes(),
        "config.json": json.dumps({"name": name, "report_port": port, "ports": watch}, indent=1).encode() + b"\n",
        "key": key.hex().encode() + b"\n",
        "install.sh": REMOTE_INSTALL.encode(),
    }
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(path)
            info.size, info.mode = len(data), 0o600
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def ssh(target: str, command: str, data: bytes = b"") -> int:
    if target.startswith("-"):
        sys.exit("that is not a host name")
    return subprocess.run(["ssh", "-o", "ConnectTimeout=10", target, command], input=data).returncode


def install(target, name, port, watch) -> int:
    host = target.rpartition("@")[2]
    try:
        (sensor,) = lan_sensors.parse_sensors(f"{name}={host}:{port}")
    except ValueError as e:
        sys.exit(f"{e} (give the sensor's address, not its name)")
    if port in watch:
        sys.exit("the report port cannot also be a watched port")
    key = lan_sensors.sensor_key(secret(), name)
    if ssh(target, 'd=$(mktemp -d) && trap \'rm -rf "$d"\' EXIT && tar -x -C "$d" && cd "$d" && sudo sh install.sh',
           bundle(name, key, port, watch)):
        return 1
    deadline = time.monotonic() + START_SECONDS
    while True:
        try:
            answer = lan_sensors.ask(sensor, key)
            break
        except ConnectionRefusedError:       # a small board takes a while to start Python
            if time.monotonic() > deadline:
                sys.exit(f"{name} is installed but does not listen on port {port}; "
                         f"see: ssh {target} journalctl -u kaia-sensor")
            time.sleep(0.5)
        except (OSError, ValueError) as e:
            sys.exit(f"{name} is installed but gives no valid answer: {e}")
    print(f"{name} is watching {len(answer['listening'])} ports.")
    if answer.get("failed"):
        print(f"  In use by something else there, not watched: {', '.join(map(str, answer['failed']))}")
    entry = f"{name}={host}:{port}"
    known = setting("KAIA_LAN_SENSORS")
    if entry not in known.replace(" ", "").split(","):
        others = [s for s in known.replace(" ", "").split(",") if s and not s.startswith(f"{name}=")]
        print("To have the gate listen to it, put this line in .env and deploy")
        print("with sudo scripts/kaia-deploy-verify.sh:")
        print(f"  KAIA_LAN_SENSORS={','.join(others + [entry])}")
    return 0


def check() -> int:
    sensors = lan_sensors.parse_sensors(setting("KAIA_LAN_SENSORS"))
    if not sensors:
        print("No sensor in KAIA_LAN_SENSORS.")
        return 1
    failed = 0
    for sensor in sensors:
        try:
            answer = lan_sensors.ask(sensor, lan_sensors.sensor_key(secret(), sensor.name))
        except Exception as e:
            print(f"{sensor.name}: no answer ({e})")
            failed = 1
            continue
        print(f"{sensor.name}: watching {len(answer['listening'])} ports, {answer['last']} contacts since it started")
        for event in lan_sensors._clean_events(answer)[-10:]:
            print(f"  {event['ip']} on port {event['port']}" + (f": {event['said']}" if event["said"] else ""))
        drift = abs(time.time() - float(answer.get("now") or 0))
        if drift > 120:
            print(f"  its clock is off by {int(drift)} s")
    return failed


def port_list(text: str) -> list:
    if not re.fullmatch(r"\d+(,\d+)*", text) or not all(0 < int(p) < 65536 for p in text.split(",")):
        raise argparse.ArgumentTypeError("expected port numbers separated by commas")
    return sorted({int(p) for p in text.split(",")})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("install", help="put a tripwire on a computer")
    add.add_argument("target", help="user@address")
    add.add_argument("name", help="a short name for it, like sparrow")
    add.add_argument("--port", type=int, default=7117, help="where the gate asks for news")
    add.add_argument("--watch", type=port_list, default=sorted(lan_sensors.protocol.SERVICES), help="ports to watch")
    commands.add_parser("check", help="ask every tripwire now")
    commands.add_parser("remove", help="take a tripwire off a computer").add_argument("target")
    options = parser.parse_args(argv)
    if options.command == "install":
        return install(options.target, options.name, options.port, options.watch)
    if options.command == "remove":
        return ssh(options.target, "sudo sh -s", REMOTE_REMOVE.encode())
    return check()


if __name__ == "__main__":
    sys.exit(main())
