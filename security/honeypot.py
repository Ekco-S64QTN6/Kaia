import os
import time
import stat
import socket
import ctypes
import hashlib
import logging
import threading
import config
from security.db import log_security_event
from security import control_health
from security.decoys import DECOYS


logger = logging.getLogger(__name__)

CLONE_NEWNET = 0x40000000

def _socket_inodes(pid: int, proc_root: str = "/proc") -> set:
    """Inodes of the sockets this process holds open (from /proc/<pid>/fd)."""
    inodes = set()
    fd_dir = os.path.join(proc_root, str(pid), "fd")
    try:
        for fd in os.listdir(fd_dir):
            try:
                target = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if target.startswith("socket:[") and target.endswith("]"):
                inodes.add(int(target[8:-1]))
    except OSError:
        pass  # no permission / process gone: attribute nothing
    return inodes


def _decode_proc_ip(hex_addr: str) -> str:
    """/proc/net/tcp{,6} address field (host-endian 32-bit words) -> IP string."""
    raw = bytes.fromhex(hex_addr)
    if len(raw) == 4:
        return socket.inet_ntop(socket.AF_INET, raw[::-1])
    words = b"".join(raw[i:i + 4][::-1] for i in range(0, 16, 4))
    ip = socket.inet_ntop(socket.AF_INET6, words)
    return ip[7:] if ip.startswith("::ffff:") and "." in ip else ip


def can_see_peers(proc_root: str = "/proc") -> bool:
    """May this process read another user's fd table (CAP_SYS_PTRACE)?

    Without it no decoy reader can be tied to an address, so nothing is blocked
    automatically. The installed unit does not hold the capability.
    """
    try:
        os.readlink(os.path.join(proc_root, "1", "fd", "0"))
        return True
    except PermissionError:
        return False
    except OSError:
        return True   # readable, there is just no such descriptor


def _user_name(uid) -> str:
    import pwd
    try:
        return pwd.getpwuid(int(uid)).pw_name
    except (KeyError, TypeError, ValueError):
        return f"uid {uid}"


def describe_hit(hit: dict) -> tuple:
    """(actor, detail) of a decoy hit: who read which file, started by what.

    The file comes first in the detail: the feed cuts long lines at the end.
    """
    who = f", user {_user_name(hit['uid'])}" if hit.get("uid") is not None else ""
    actor = f"{hit['comm']} (PID {hit['pid']}{who})"
    detail = str(hit["filename"])
    parents = [str(p) for p in hit.get("parents") or ()]
    if parents:
        detail += "; started by " + " < ".join(parents)
    if hit.get("peer"):
        detail += f"; last connected to {hit['peer']}"
    return actor[:200], detail[:300]


def _parent_pid(pid: int, proc_root: str = "/proc") -> int:
    try:
        with open(os.path.join(proc_root, str(pid), "stat")) as f:
            content = f.read()
        return int(content[content.rfind(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


def get_remote_ip_for_pid(pid: int, proc_root: str = "/proc") -> str:
    """Remote peer of a connection held by ``pid`` or one of its ancestors.

    /proc/<pid>/net/tcp lists *every* socket in the network namespace, not the
    process's own, so reading its first remote address blamed (and auto-blocked)
    an unrelated connection — an API, Discord, GitHub. Only rows whose socket
    inode the process actually holds are considered. When ownership cannot be
    established (no sockets, no permission to read the fd table) the answer is
    "127.0.0.1", which logs the event without blocking anyone.
    """
    try:
        curr_pid = pid
        # The process, its parent and grandparent: covers a reverse shell (socket
        # on the shell itself), ssh (cat -> bash -> sshd-session) and an AI agent
        # (cat -> tool shell -> agent holding its API connection), without
        # climbing into desktop processes (terminal, plasmashell) whose unrelated
        # connections would be blamed.
        for _ in range(3):
            if curr_pid <= 1:
                break
            owned = _socket_inodes(curr_pid, proc_root)
            if owned:
                for table in ("tcp", "tcp6"):
                    path = os.path.join(proc_root, str(curr_pid), "net", table)
                    try:
                        with open(path) as f:
                            rows = f.readlines()[1:]
                    except OSError:
                        continue
                    for row in rows:
                        parts = row.split()
                        if len(parts) < 10 or int(parts[9]) not in owned:
                            continue
                        hex_ip, _, hex_port = parts[2].partition(":")
                        if int(hex_port or "0", 16) == 0:
                            continue  # listening socket, no peer
                        ip = _decode_proc_ip(hex_ip)
                        if ip not in ("0.0.0.0", "::") and not ip.startswith("127.") and ip != "::1":
                            return ip
            curr_pid = _parent_pid(curr_pid, proc_root)
    except Exception as e:
        logger.error(f"Error resolving remote IP for PID {pid}: {e}")
    return "127.0.0.1"

class HoneypotCoordinator:
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        self.stop_event = threading.Event()
        self.yara_scanner = None
        
        # Filesystem decoys
        self.decoys = dict(DECOYS)
        self.decoy_hashes = {}
        self.active_decoy_paths = []
        # Canary "flag" files (e.g. ~/flag.txt, /root/root.txt) are installed by
        # scripts/install_canaries.py and only *watched* here: never created,
        # modified or removed by the daemon. The unit passes them in.
        self.canary_paths = [
            p for p in os.environ.get("KAIA_CANARY_PATHS", "").split(":") if p.strip()
        ]
        self.active_canary_paths = []
        self._watched = {}
        # Only files exclusively created by this coordinator may be cleaned up.
        self._managed_decoys = {}
        
        # Network namespace decoy setup
        self.ns_name = "ns_decoy"
        self.decoy_ports = [22, 443, 3306, 5432, 8080]
        self.status = {
            port: {
                "active": False,
                "last_trigger_ip": "None",
                "last_trigger_time": "None",
                "total_triggers": 0
            }
            for port in self.decoy_ports
        }
        
        self.threads = []
        self.libc = None
        try:
            self.libc = ctypes.CDLL("libc.so.6", use_errno=True)
        except Exception as e:
            logger.warning(f"Could not load libc for netns setns call: {e}")

    @staticmethod
    def _hash_bytes(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def _read_regular_file_no_follow(path: str, max_bytes: int) -> tuple:
        """Read a small regular file without following a final-component symlink."""
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(path, flags)
        try:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode):
                return None, metadata
            chunks = bytearray()
            while len(chunks) <= max_bytes:
                amount = min(4096, max_bytes + 1 - len(chunks))
                if amount <= 0:
                    return None, metadata
                chunk = os.read(fd, amount)
                if not chunk:
                    break
                chunks.extend(chunk)
            if len(chunks) > max_bytes:
                return None, metadata
            return bytes(chunks), metadata
        finally:
            os.close(fd)

    def _prepare_decoy(self, path: str, content: str) -> bool:
        """Create a decoy exclusively; never adopt a real file based on size alone."""
        expected = content.encode("utf-8")
        try:
            # Parent paths are fixed system directories. Creating a missing parent
            # does not alter permissions or ownership on any existing directory.
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            fd = os.open(path, flags, 0o600)
        except FileExistsError:
            # A previous run may have left a decoy behind. Reuse it only when its
            # contents exactly equal our known harmless payload; never own it for
            # cleanup because this coordinator did not create the file.
            try:
                existing, metadata = self._read_regular_file_no_follow(path, len(expected))
                if existing == expected and metadata is not None:
                    self.decoy_hashes[path] = self._hash_bytes(existing)
                    self.active_decoy_paths.append(path)
                    logger.info(
                        "Reusing verified existing decoy content at %s (not owned for cleanup).",
                        path,
                    )
                    return True
                logger.warning(
                    "Skipping existing non-decoy file at honeypot path %s; preserving it.",
                    path,
                )
            except (OSError, ValueError) as e:
                logger.warning("Skipping existing unsafe honeypot path %s: %s", path, e)
            return False
        except OSError as e:
            logger.warning("Could not create filesystem decoy %s: %s", path, e)
            return False

        created_metadata = None
        try:
            created_metadata = os.fstat(fd)
            if not stat.S_ISREG(created_metadata.st_mode):
                raise OSError("new decoy path is not a regular file")
            offset = 0
            while offset < len(expected):
                written = os.write(fd, expected[offset:])
                if written <= 0:
                    raise OSError("short write while creating decoy")
                offset += written
            os.fsync(fd)
            final_metadata = os.fstat(fd)
            if (
                not stat.S_ISREG(final_metadata.st_mode)
                or (final_metadata.st_dev, final_metadata.st_ino)
                != (created_metadata.st_dev, created_metadata.st_ino)
            ):
                raise OSError("decoy file identity changed during creation")
            digest = self._hash_bytes(expected)
            self._managed_decoys[path] = {
                "device": final_metadata.st_dev,
                "inode": final_metadata.st_ino,
                "sha256": digest,
            }
            self.decoy_hashes[path] = digest
            self.active_decoy_paths.append(path)
            logger.info("Created filesystem decoy: %s", path)
            return True
        except Exception:
            # This descriptor refers to a file we exclusively created. Remove it
            # only if the pathname still names the same regular-file inode.
            if created_metadata is not None:
                try:
                    current = os.lstat(path)
                    if (
                        stat.S_ISREG(current.st_mode)
                        and (current.st_dev, current.st_ino)
                        == (created_metadata.st_dev, created_metadata.st_ino)
                    ):
                        os.unlink(path)
                except OSError:
                    logger.exception("Could not remove partially-created decoy %s", path)
            raise
        finally:
            os.close(fd)

    def start(self, ebpf_engine=None):
        logger.info("Starting Honeypot Coordinator...")
        if any(thread.is_alive() for thread in self.threads):
            logger.error("Honeypot workers from an earlier lifecycle are still active; refusing to start again.")
            return False
        self.threads.clear()
        self.stop_event.clear()
        self.active_decoy_paths = []
        self.decoy_hashes = {}
        self._managed_decoys = {}

        # A real file may already occupy a proposed decoy path. Never truncate,
        # overwrite, or register it just because it is empty or non-empty.
        for path, content in self.decoys.items():
            try:
                self._prepare_decoy(path, content)
            except Exception as e:
                logger.error("Failed to create filesystem decoy %s: %s", path, e)

        self._register_canaries()

        # Register only exact verified decoys, never every proposed path.
        watched = list(self.active_decoy_paths) + list(self.active_canary_paths)
        inode_count = None
        if ebpf_engine:
            if watched:
                ebpf_engine.register_honeypot_paths(watched)
                # Inode matching catches relative paths, ./x, grep -r, etc.
                register_inodes = getattr(ebpf_engine, "register_honeypot_inodes", None)
                if register_inodes:
                    count = register_inodes(watched)
                    inode_count = count
                    logger.info("Honeypot inode watches active on %d of %d decoy/canary files.",
                                count, len(watched))
            t = threading.Thread(
                target=self._check_ebpf_honeypots,
                args=(ebpf_engine,),
                daemon=True,
                name="honeypot-file-check",
            )
            t.start()
            self.threads.append(t)

        # Network namespace listeners remain host-dependent. Defining port numbers
        # alone does not provision the namespace or activate network decoys.
        if self.libc and os.path.exists(f"/var/run/netns/{self.ns_name}"):
            for port in self.decoy_ports:
                t = threading.Thread(
                    target=self._run_port_listener,
                    args=(port,),
                    daemon=True,
                    name=f"decoy-listener-{port}",
                )
                t.start()
                self.threads.append(t)
        else:
            logger.warning(
                "Network namespace decoy listeners disabled (namespace '%s' not found or libc unavailable).",
                self.ns_name,
            )
            control_health.report(
                "decoy_listeners", "off",
                f"network namespace '{self.ns_name}' not provisioned (the installer does not create it)",
            )
        listeners = [t for t in self.threads if t.name.startswith("decoy-listener-")]
        if listeners:
            control_health.report("decoy_listeners", "active",
                                  f"{len(listeners)} listeners in namespace '{self.ns_name}'")

        self._watched = {path: self._identity(path) for path in watched}
        self._health_args = (ebpf_engine, watched, inode_count)
        self._report_health(ebpf_engine, watched, inode_count)

    RECHECK_SECONDS = 30

    @staticmethod
    def _identity(path: str):
        """What the kernel probe recognises a file by, or None when it is gone.

        The canaries are bound into the gate's own view of the file system. That
        keeps showing the old file after somebody replaced it outside; only its
        link count, now 0, tells.
        """
        try:
            st = os.lstat(path)
        except OSError:
            return None
        return (st.st_dev, st.st_ino) if stat.S_ISREG(st.st_mode) and st.st_nlink else None

    def _recheck_watched(self, ebpf_engine) -> None:
        """A bait file that was replaced has a new inode, and the watch is on the old one."""
        for path, before in list(self._watched.items()):
            now = self._identity(path)
            if now == before:
                continue
            self._watched[path] = now
            if now is None:
                detail = "gone or replaced; restart kaia-policy-gate to watch the new file"
            elif ebpf_engine.register_honeypot_inodes([path]):
                detail = "replaced; the new file is watched now"
            else:
                self._watched[path] = None
                detail = "replaced, and the new file cannot be watched"
            logger.warning("Bait file %s: %s", path, detail)
            log_security_event(event_type="honeypot_file_replaced", source="honeypot_coordinator", actor=path,
                               payload_hash=detail, disposition="observed", session_id="system_protection")
            self._report_health(*self._health_args)

    def _report_health(self, ebpf_engine, watched, inode_count) -> None:
        """File decoys and canaries are only watched through the eBPF probes."""
        proposed = len(self.decoys) + len(self.canary_paths)
        missing = proposed - len(watched)
        if not ebpf_engine or not getattr(ebpf_engine, "bpf", None):
            control_health.report("honeypot", "failed",
                                  f"eBPF not loaded: none of {len(watched)} decoy/canary files is watched")
            return
        if not watched:
            control_health.report("honeypot", "failed", "no decoy or canary file could be prepared")
            return
        parts = [f"{len(watched)} of {proposed} decoy/canary files watched"]
        degraded = missing > 0
        if "security_file_open" in (getattr(ebpf_engine, "missing_probes", None) or {}):
            # Only the exact absolute path passed to open() is matched now.
            parts.append("inode probe not attached: relative paths and grep -r go unseen")
            degraded = True
            inode_count = None
        if inode_count is not None:
            parts.append(f"{inode_count} by inode")
            degraded = degraded or inode_count < len(watched)
        if missing > 0:
            parts.append(f"{missing} could not be prepared (see the journal)")
        lost = [path for path in watched if self._watched.get(path) is None]
        if lost:
            parts.append(f"no longer watched: {', '.join(lost)}")
            degraded = True
        if not can_see_peers():
            parts.append("alert only: this unit cannot tie a reader to an address, so reads block nobody")
        control_health.report("honeypot", "degraded" if degraded else "active",
                              "; ".join(parts), heartbeat_interval=5.0)

    def _remove_managed_decoy_if_unchanged(self, path: str, expected: dict) -> bool:
        """Unlink only a file this process created whose identity and bytes are intact."""
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            return False
        except OSError as e:
            logger.warning("Preserving managed decoy %s; cannot safely open it: %s", path, e)
            return False
        try:
            metadata = os.fstat(fd)
            identity = (metadata.st_dev, metadata.st_ino)
            if not stat.S_ISREG(metadata.st_mode) or identity != (
                expected["device"], expected["inode"]
            ):
                logger.warning("Preserving replaced or non-regular decoy path %s.", path)
                return False
            chunks = bytearray()
            max_bytes = 4096
            while len(chunks) <= max_bytes:
                amount = min(1024, max_bytes + 1 - len(chunks))
                if amount <= 0:
                    return False
                chunk = os.read(fd, amount)
                if not chunk:
                    break
                chunks.extend(chunk)
            if len(chunks) > max_bytes or self._hash_bytes(bytes(chunks)) != expected["sha256"]:
                logger.warning("Preserving modified decoy path %s.", path)
                return False
        finally:
            os.close(fd)

        # Recheck pathname identity immediately before unlink; system parent
        # directories are root-controlled, and a replaced file is never removed.
        try:
            current = os.lstat(path)
            if not stat.S_ISREG(current.st_mode) or (
                current.st_dev, current.st_ino
            ) != (expected["device"], expected["inode"]):
                logger.warning("Preserving swapped decoy path %s.", path)
                return False
            os.unlink(path)
            logger.info("Removed coordinator-owned decoy: %s", path)
            return True
        except FileNotFoundError:
            return False
        except OSError as e:
            logger.warning("Could not clean up coordinator-owned decoy %s: %s", path, e)
            return False

    def stop(self):
        self.stop_event.set()
        # Stop consumers before cleanup to avoid racing a background reader.
        for thread in list(self.threads):
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)
        still_alive = [
            thread for thread in self.threads
            if thread is not threading.current_thread() and thread.is_alive()
        ]
        if still_alive:
            # A worker may still be reading/logging an event. Preserve all files
            # rather than unlinking under a live consumer; a later stop can retry.
            logger.error(
                "Preserving managed honeypots because %d worker thread(s) did not stop.",
                len(still_alive),
            )
            return
        self.threads.clear()

        for path, metadata in list(self._managed_decoys.items()):
            self._remove_managed_decoy_if_unchanged(path, metadata)
        self._managed_decoys.clear()
        self.active_decoy_paths = []

    def _register_canaries(self) -> None:
        """Verify installed canary files (regular, not symlinks) and hash them."""
        self.active_canary_paths = []
        for path in self.canary_paths:
            try:
                content, metadata = self._read_regular_file_no_follow(path, 64 * 1024)
            except (OSError, ValueError) as e:
                logger.warning("Canary %s not watched: %s", path, e)
                continue
            if content is None:
                logger.warning("Canary %s not watched: not a small regular file.", path)
                continue
            self.decoy_hashes[path] = self._hash_bytes(content)
            self.active_canary_paths.append(path)
            logger.info("Watching canary flag file: %s", path)

    def get_decoy_status(self) -> dict:
        return dict(self.status)

    def _check_ebpf_honeypots(self, ebpf_engine):
        checked = time.monotonic()
        while not self.stop_event.is_set():
            time.sleep(1.0)
            control_health.heartbeat("honeypot")
            if time.monotonic() - checked >= self.RECHECK_SECONDS:
                checked = time.monotonic()
                try:
                    self._recheck_watched(ebpf_engine)
                except Exception as e:
                    logger.error("Could not check the bait files: %s", e)
            try:
                hits = ebpf_engine.get_honeypot_hits()
            except Exception as e:
                logger.error(f"Could not read honeypot hits: {e}")
                continue
            for hit in hits:
                path = hit["filename"]
                pid = hit["pid"]
                actor, detail = describe_hit(hit)
                logger.critical("HONEYPOT FILE ACCESS DETECTED: %s read %s", actor, detail)
                
                # Derive source IP
                src_ip = get_remote_ip_for_pid(pid)
                
                # The read has happened: nothing here stops it. A block, if one
                # follows, is its own event with its own outcome.
                try:
                    log_security_event(
                        event_type=(
                            "honeypot_canary_read"
                            if path in self.active_canary_paths
                            else "honeypot_file_access"
                        ),
                        source="honeypot_coordinator",
                        actor=actor,
                        payload_hash=detail,
                        disposition="observed",
                        session_id="system_protection"
                    )
                except Exception as e:
                    logger.error(f"Failed to log honeypot_file_access: {e}")
                    
                # Mitigate source IP if remote. A blocking request to the gate must
                # not delay the next hit's record, nor end this thread if it fails.
                if src_ip != "127.0.0.1":
                    threading.Thread(target=self._dispatch_block_ip, args=(src_ip,),
                                     daemon=True, name="honeypot-auto-block").start()

    def _run_port_listener(self, port: int):
        # Enter network namespace inside this thread only
        try:
            ns_path = f"/var/run/netns/{self.ns_name}"
            fd = os.open(ns_path, os.O_RDONLY)
            res = self.libc.setns(fd, CLONE_NEWNET)
            os.close(fd)
            if res < 0:
                logger.error(f"setns failed for {self.ns_name} on port {port}: errno={ctypes.get_errno()}")
                return
        except Exception as e:
            logger.error(f"Failed to enter namespace {self.ns_name} for port {port}: {e}")
            return

        # Start listening on the port
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("0.0.0.0", port))
            s.listen(10)
            s.settimeout(1.0)
            
            self.status[port]["active"] = True
            logger.info(f"Decoy listener running inside {self.ns_name} on port {port}")
            
            while not self.stop_event.is_set():
                try:
                    conn, addr = s.accept()
                    src_ip = addr[0]
                    conn.close()
                    
                    self._handle_port_trigger(port, src_ip)
                except socket.timeout:
                    continue
                except Exception:
                    break
        except Exception as e:
            logger.error(f"Decoy listener on port {port} crashed: {e}")
        finally:
            self.status[port]["active"] = False

    def _handle_port_trigger(self, port: int, src_ip: str):
        now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        logger.critical(f"HONEYPOT DECOY PORT HIT: Port {port} accessed by {src_ip}!")
        
        # Update metrics
        self.status[port]["last_trigger_ip"] = src_ip
        self.status[port]["last_trigger_time"] = now_str
        self.status[port]["total_triggers"] += 1
        
        # Log to events DB
        try:
            log_security_event(
                event_type="honeypot_port_trigger",
                source="honeypot_coordinator",
                actor=src_ip,
                payload_hash=f"connected to decoy port {port}",
                disposition="observed",
                session_id="system_protection"
            )
        except Exception as e:
            logger.error(f"Failed to log honeypot_port_trigger: {e}")

        # Dispatch immediate block_ip payload Exception
        if src_ip != "127.0.0.1":
            self._dispatch_block_ip(src_ip)

    # Seconds to wait for the gate's verdict on an auto-block (nft takes milliseconds).
    AUTO_BLOCK_TIMEOUT = 10.0
    AUTO_BLOCK_MAX_RESPONSE_BYTES = 1024 * 1024

    @staticmethod
    def _auto_block_request(src_ip: str, token: str) -> dict:
        """The IPC envelope for an automatic block.

        The payload must satisfy MitigationRequest. It once had no
        ``justification``: the gate refused every auto-block as a schema
        failure, and since the reply was never read the journal said
        "dispatched successfully" while nothing was ever blocked.
        """
        import uuid
        return {
            "request_id": str(uuid.uuid4()),
            "action": "block_ip",
            "payload": {
                "target_ip": src_ip,
                "protocol": "all",
                "justification": "Automatic block: this address is the network peer of a process "
                                 "that touched a honeypot decoy.",
                "session_id": "honeypot_auto_block",
            },
            "capability_token": token,
        }

    def _dispatch_block_ip(self, src_ip: str) -> bool:
        """Ask the Policy Gate to block ``src_ip`` and record what it answered."""
        import json
        logger.info(f"Auto-mitigating honeypot offender IP: {src_ip}")
        outcome = "no response"
        ok = False
        s = None
        try:
            from security.policy_gate import generate_capability_token
            token = generate_capability_token("block_ip", src_ip, duration_seconds=30)
            payload_bytes = json.dumps(self._auto_block_request(src_ip, token)).encode("utf-8")
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(self.AUTO_BLOCK_TIMEOUT)
            s.connect(config.POLICY_GATE_SOCKET)
            s.sendall(len(payload_bytes).to_bytes(4, byteorder="big") + payload_bytes)

            def read_exactly(size):
                data = bytearray()
                while len(data) < size:
                    chunk = s.recv(min(65536, size - len(data)))
                    if not chunk:
                        raise ConnectionError("the Policy Gate closed the connection without answering")
                    data.extend(chunk)
                return bytes(data)

            length = int.from_bytes(read_exactly(4), byteorder="big")
            if not 0 < length <= self.AUTO_BLOCK_MAX_RESPONSE_BYTES:
                raise ValueError(f"invalid response length {length}")
            response = json.loads(read_exactly(length).decode("utf-8"))
            executor = response.get("executor_response") if isinstance(response, dict) else None
            if not isinstance(executor, dict):
                executor = {}
            ok = response.get("approved") is True if isinstance(response, dict) else False
            outcome = str(executor.get("message") or executor.get("stderr") or executor.get("status") or "refused")
        except Exception as e:
            outcome = f"{type(e).__name__}: {e}"
        finally:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

        if ok:
            logger.critical("Honeypot auto-block applied: %s is now dropped.", src_ip)
        else:
            # Includes the executor refusing a protected address (this host, its
            # gateway or resolver), which is the correct outcome for those.
            logger.error("Honeypot auto-block of %s was NOT applied: %s", src_ip, outcome[:300])
        try:
            log_security_event(
                event_type="honeypot_auto_block" if ok else "honeypot_auto_block_failed",
                source="honeypot_coordinator",
                actor=src_ip,
                payload_hash="" if ok else outcome[:300],
                disposition="blocked" if ok else "failed",
                session_id="system_protection",
            )
        except Exception as e:
            logger.error(f"Failed to log honeypot auto-block outcome: {e}")
        return ok
