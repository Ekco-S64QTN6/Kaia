import os
import psutil
import logging
import subprocess
import hashlib
import stat
from datetime import datetime, UTC
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

import config
from security.db import log_security_event

logger = logging.getLogger(__name__)

def get_network_connections() -> list:
    """Returns active network connections from eBPF, falling back to psutil if disabled."""
    try:
        from security.ebpf_telemetry import EBPFTelemetryEngine, HAS_BCC
        if HAS_BCC:
            engine = EBPFTelemetryEngine.get_instance()
            conns = engine.get_recent_connections()
            if conns:
                formatted = []
                for c in conns:
                    formatted.append({
                        "ip": c["daddr"],
                        "port": str(c["dport"]),
                        "pid": str(c["pid"]),
                        "comm": c["comm"],
                        "state": "ESTABLISHED",
                        "timestamp": datetime.fromtimestamp(c["timestamp"]).isoformat() + "Z"
                    })
                return formatted
    except Exception as e:
        logger.warning(f"Failed to fetch network connections via eBPF: {e}")

    # Fallback to psutil
    connections = []
    try:
        for conn in psutil.net_connections(kind='inet'):
            laddr = f"{conn.laddr.ip}:{conn.laddr.port}" if conn.laddr else ""
            raddr = f"{conn.raddr.ip}:{conn.raddr.port}" if conn.raddr else ""
            
            # Map pid to process name if possible
            comm = ""
            if conn.pid:
                try:
                    comm = psutil.Process(conn.pid).name()
                except Exception:
                    pass

            connections.append({
                "ip": conn.raddr.ip if conn.raddr else "",
                "port": str(conn.raddr.port) if conn.raddr else "",
                "pid": str(conn.pid) if conn.pid else "",
                "comm": comm,
                "state": conn.status,
                "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z")
            })
    except Exception as e:
        logger.error(f"Failed to fetch network connections telemetry: {e}")
    return connections

def get_process_lifecycle_events() -> list:
    """Returns process execution events from eBPF, falling back to psutil if disabled."""
    try:
        from security.ebpf_telemetry import EBPFTelemetryEngine, HAS_BCC
        if HAS_BCC:
            engine = EBPFTelemetryEngine.get_instance()
            execs = engine.get_recent_execs()
            if execs:
                formatted = []
                for e in execs:
                    formatted.append({
                        "pid": str(e["pid"]),
                        "comm": e["comm"],
                        "path": e["filename"],
                        "timestamp": datetime.fromtimestamp(e["timestamp"]).isoformat() + "Z"
                    })
                return formatted
    except Exception as e:
        logger.warning(f"Failed to fetch process telemetry via eBPF: {e}")

    # Fallback to psutil
    processes = []
    try:
        for p in psutil.process_iter(['pid', 'name', 'exe', 'username']):
            try:
                processes.append({
                    "pid": str(p.info['pid']),
                    "comm": p.info['name'],
                    "path": p.info['exe'] or "",
                    "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z")
                })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception as e:
        logger.error(f"Failed to fetch process telemetry: {e}")
    return processes

def get_systemd_unit_status(unit_name: str) -> dict:
    """Gets unit status. Uses D-Bus via gi.repository.Gio with fallback to systemctl show."""
    status = {"unit": unit_name, "state": "unknown", "load_state": "unknown", "active_state": "unknown", "sub_state": "unknown"}
    
    # 1. Try D-Bus via Gio
    try:
        from gi.repository import Gio, GLib
        bus = Gio.bus_get_sync(Gio.BusType.SYSTEM, None)
        proxy = Gio.DBusProxy.new_sync(
            bus, Gio.DBusProxyFlags.NONE, None,
            "org.freedesktop.systemd1",
            "/org/freedesktop/systemd1",
            "org.freedesktop.systemd1.Manager", None
        )
        res = proxy.call_sync(
            "GetUnit",
            GLib.Variant("(s)", (unit_name,)),
            Gio.DBusCallFlags.NONE,
            -1,
            None
        )
        unit_path = res.unpack()[0]
        
        unit_proxy = Gio.DBusProxy.new_sync(
            bus, Gio.DBusProxyFlags.NONE, None,
            "org.freedesktop.systemd1",
            unit_path,
            "org.freedesktop.DBus.Properties", None
        )
        
        def get_prop(interface, prop_name):
            val = unit_proxy.call_sync(
                "Get",
                GLib.Variant("(ss)", (interface, prop_name)),
                Gio.DBusCallFlags.NONE,
                -1,
                None
            )
            return val.unpack()[0]
            
        status["load_state"] = get_prop("org.freedesktop.systemd1.Unit", "LoadState")
        status["active_state"] = get_prop("org.freedesktop.systemd1.Unit", "ActiveState")
        status["sub_state"] = get_prop("org.freedesktop.systemd1.Unit", "SubState")
        status["state"] = status["active_state"]
        return status
    except Exception as e:
        logger.debug(f"D-Bus query failed for {unit_name}, falling back to systemctl: {e}")

    # 2. Fallback to systemctl subprocess
    try:
        result = subprocess.run(
            ["/usr/bin/systemctl", "show", unit_name, "--property=LoadState,ActiveState,SubState"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k == "LoadState":
                        status["load_state"] = v.strip()
                    elif k == "ActiveState":
                        status["active_state"] = v.strip()
                    elif k == "SubState":
                        status["sub_state"] = v.strip()
            status["state"] = status["active_state"]
    except Exception as e:
        logger.error(f"Failed to query systemd status for {unit_name}: {e}")
    return status

# --- Script Sentinel Implementation ---

SCRIPT_SENTINEL_MAX_BYTES = 32 * 1024 * 1024
SCRIPT_SENTINEL_CHUNK_BYTES = 1024 * 1024


class ScriptSentinelHandler(FileSystemEventHandler):
    @staticmethod
    def _hash_script_no_follow(filepath: str):
        """Return a streaming SHA-256 for a regular script, or None if not a script.

        A path event is untrusted input. Open the final component without following
        symlinks or blocking on FIFOs, require a regular file, and bound both memory
        and total bytes hashed so one event cannot exhaust the privileged daemon.
        """
        shell_script = filepath.endswith(".sh")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = None
        try:
            fd = os.open(filepath, flags)
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode):
                return "unknown" if shell_script else None

            is_script = shell_script
            if not is_script:
                head = os.read(fd, 128)
                is_script = head.startswith(b"#!")
            if not is_script:
                return None

            # Avoid large-file hashing loops on content that would be abnormal
            # for a script. The alert is still emitted with an unavailable hash.
            if metadata.st_size > SCRIPT_SENTINEL_MAX_BYTES:
                return "unknown"

            os.lseek(fd, 0, os.SEEK_SET)
            digest = hashlib.sha256()
            total = 0
            while True:
                chunk = os.read(fd, SCRIPT_SENTINEL_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > SCRIPT_SENTINEL_MAX_BYTES:
                    return "unknown"
                digest.update(chunk)
            return digest.hexdigest()
        except OSError:
            # Keep alerting on .sh path changes, but never follow a replacement
            # symlink or block on a special file just to obtain its hash.
            return "unknown" if shell_script else None
        finally:
            if fd is not None:
                os.close(fd)

    def on_created(self, event):
        self._check_file(event.src_path)

    def on_modified(self, event):
        self._check_file(event.src_path)

    def on_moved(self, event):
        # Editors commonly save by renaming a temporary file over the script.
        if event.dest_path and not event.is_directory:
            self._check_file(event.dest_path)

    def _check_file(self, filepath):
        if os.path.isdir(filepath):
            return

        filename = os.path.basename(filepath)
        if filename.startswith(".") or "__pycache__" in filepath:
            return

        file_hash = self._hash_script_no_follow(filepath)
        if file_hash is None:
            return

        logger.warning(f"Script Sentinel: script file change detected: {filepath}")
        log_security_event(
            event_type="telemetry_script_sentinel_alert",
            source="script_sentinel",
            actor=filepath,
            payload_hash=file_hash,
            disposition="observed",
            session_id="system_sentinel"
        )

_sentinel_observer = None

def start_script_sentinel():
    """Starts the Script Sentinel filesystem watchdog in a background observer thread."""
    global _sentinel_observer
    if _sentinel_observer is not None:
        return
    
    workspace_dir = os.path.abspath(config.WORKSPACE_DIR)
    os.makedirs(workspace_dir, exist_ok=True)
    
    handler = ScriptSentinelHandler()
    observer = Observer()
    observer.schedule(handler, path=workspace_dir, recursive=True)
    observer.daemon = True
    observer.start()
    _sentinel_observer = observer
    logger.info(f"Script Sentinel observer started on: {workspace_dir}")

def stop_script_sentinel():
    """Stops the Script Sentinel filesystem watchdog."""
    global _sentinel_observer
    if _sentinel_observer:
        _sentinel_observer.stop()
        _sentinel_observer.join(timeout=2.0)
        _sentinel_observer = None
        logger.info("Script Sentinel observer stopped.")
