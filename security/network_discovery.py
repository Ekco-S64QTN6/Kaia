import os
import time
import socket
import struct
import sqlite3
import logging
import threading
from collections import OrderedDict
from queue import Empty, Full, Queue
from security import control_health
from security.db import log_security_event
from security.readonly_db import read_only_db
import config

logger = logging.getLogger(__name__)

# Passive discovery must not let spoofed IP/MAC pairs grow persistent state forever.
ASSET_DB_MAX_ENTRIES = 10000
ASSET_DB_PRUNE_INTERVAL = 100

def get_default_interface() -> str:
    try:
        if os.path.exists("/proc/net/route"):
            with open("/proc/net/route", "r") as f:
                lines = f.readlines()
                for line in lines[1:]:
                    parts = line.split()
                    if len(parts) >= 3 and parts[1] == "00000000": # Destination 0.0.0.0
                        iface = parts[0]
                        if os.path.exists(f"/sys/class/net/{iface}"):
                            return iface
    except Exception:
        pass

    # Fallback to the first available non-loopback interface in /sys/class/net/
    try:
        if os.path.exists("/sys/class/net"):
            for iface in os.listdir("/sys/class/net"):
                if iface != "lo" and os.path.exists(f"/sys/class/net/{iface}"):
                    return iface
    except Exception:
        pass

    return "eth0"

def load_oui() -> dict:
    oui_dict = {}
    path = os.path.join(config.THREAT_INTEL_DIR, "oui.txt")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(None, 1)
                    if len(parts) == 2:
                        prefix = parts[0].replace(":", "").replace("-", "").upper()[:6]
                        oui_dict[prefix] = parts[1]
        except Exception as e:
            logger.error(f"Error loading OUI database: {e}")
    return oui_dict

class PassiveDiscoveryEngine:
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
        self.thread = None
        self.sock = None
        self.oui = {}
        self.seen_cache = OrderedDict()  # bounded LRU: (mac, ip) -> last_seen_timestamp
        self.cache_lock = threading.Lock()
        self.seen_cache_max_entries = 4096
        self.enrichment_queue = Queue(maxsize=256)
        self.enrichment_thread = None
        self.enrichment_dropped = 0
        self.asset_db_max_entries = ASSET_DB_MAX_ENTRIES
        self.asset_db_prune_interval = ASSET_DB_PRUNE_INTERVAL
        self._assets_since_prune = 0
        self._new_device_reports = []
        self._gateway = {"ip": None, "mac": None, "seen": 0.0, "read": 0.0, "told": {}}

    def start(self):
        if self.thread and self.thread.is_alive():
            return True

        self.stop_event.clear()
        # Initialize DB
        os.makedirs(os.path.dirname(config.ASSETS_DB_PATH), exist_ok=True)
        conn = None
        try:
            conn = sqlite3.connect(config.ASSETS_DB_PATH)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS assets (
                    ip TEXT,
                    mac TEXT,
                    hostname TEXT,
                    vendor TEXT,
                    detection_vector TEXT,
                    first_seen TEXT,
                    last_seen TEXT,
                    PRIMARY KEY (ip, mac)
                )
            """)
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_last_seen ON assets(last_seen)"
            )
            # Trim any oversized database from a previous version on startup.
            self._prune_asset_database(conn)
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize assets database: {e}")
            return False
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

        # Load OUI
        self.oui = load_oui()

        # Keep InternetDB enrichment off the packet-processing path and cap its
        # concurrency. A hostile LAN can spoof arbitrarily many MAC/IP pairs;
        # it must not be able to create one thread (or one pending task) per pair.
        if not self.enrichment_thread or not self.enrichment_thread.is_alive():
            self.enrichment_thread = threading.Thread(
                target=self._enrichment_worker, daemon=True, name="net-discovery-enrichment"
            )
            self.enrichment_thread.start()

        self.thread = threading.Thread(target=self._run, daemon=True, name="net-discovery")
        self.thread.start()
        logger.info("PassiveDiscoveryEngine started.")
        return True

    def stop(self):
        self.stop_event.set()
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

        # These threads are daemonized so shutdown cannot hang forever on a
        # broken raw socket or remote enrichment request.
        current = threading.current_thread()
        if self.thread and self.thread is not current:
            self.thread.join(timeout=2.0)
        if self.enrichment_thread and self.enrichment_thread is not current:
            self.enrichment_thread.join(timeout=2.0)

    def _is_recent_duplicate(self, key: tuple, now: float, window_seconds: float = 300.0) -> bool:
        """Update the deduplication LRU while enforcing a hard memory ceiling."""
        with self.cache_lock:
            last_seen = self.seen_cache.get(key)
            duplicate = last_seen is not None and now - last_seen < window_seconds
            self.seen_cache[key] = now
            self.seen_cache.move_to_end(key)
            while len(self.seen_cache) > self.seen_cache_max_entries:
                self.seen_cache.popitem(last=False)
            return duplicate

    def _queue_enrichment(self, ip: str, mac: str) -> bool:
        """Queue enrichment without blocking packet ingestion; reject on saturation."""
        try:
            self.enrichment_queue.put_nowait((ip, mac))
            return True
        except Full:
            self.enrichment_dropped += 1
            # Use debug to avoid allowing a packet flood to become a log flood.
            logger.debug("InternetDB enrichment queue full; dropping enrichment for %s", ip)
            return False

    def _enrichment_worker(self):
        """Run serialized enrichment with bounded queued work."""
        while not self.stop_event.is_set():
            try:
                ip, mac = self.enrichment_queue.get(timeout=0.5)
            except Empty:
                continue
            try:
                self._enrich_shodan(ip, mac)
            except Exception:
                logger.exception("Unexpected network-asset enrichment failure")
            finally:
                self.enrichment_queue.task_done()

    def get_recent_assets(self, n=20) -> list:
        """The devices seen last. Raises when the list cannot be read: that is not "none"."""
        if not os.path.exists(config.ASSETS_DB_PATH):
            return []
        with read_only_db(config.ASSETS_DB_PATH) as conn:
            rows = conn.execute("""
                SELECT ip, mac, hostname, vendor, detection_vector, first_seen, last_seen
                FROM assets
                ORDER BY last_seen DESC LIMIT ?
            """, (n,)).fetchall()
        return [dict(zip(("ip", "mac", "hostname", "vendor", "detection_vector", "first_seen", "last_seen"), row))
                for row in rows]

    # Seconds between attempts to (re)open the capture socket.
    CAPTURE_RETRY_SECONDS = 5.0

    def _open_capture_socket(self):
        """Open and bind the raw PACKET socket; returns (socket, interface name)."""
        # ETH_P_ALL is 3 (host byte order), socket requires network byte order (ntohs(3))
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
        try:
            sock.settimeout(1.0)
            ifname = config.DISCOVERY_INTERFACE
            if ifname == "auto":
                ifname = get_default_interface()
            sock.bind((ifname, 0))
        except Exception:
            sock.close()
            raise
        return sock, ifname

    def _close_capture_socket(self):
        sock, self.sock = self.sock, None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _run(self):
        # The capture is re-opened whenever it is lost. At boot the gate starts
        # before Wi-Fi is up: recvfrom() raised ENETDOWN once, the thread ended,
        # and discovery stayed dead until the next gate restart (four days on the
        # host, 2026-11-10 to 11-14). The interface is re-resolved on every
        # attempt, so a default route that moves to another interface is followed.
        problem = None  # last reported problem, so a long outage logs once
        # A socket opens on an interface that is down and fails at its first read,
        # so "opened" is not "recovered": only a read that did not fail is.
        interrupted = None
        while not self.stop_event.is_set():
            if self.sock is None:
                try:
                    self.sock, ifname = self._open_capture_socket()
                except PermissionError as e:
                    # Missing CAP_NET_RAW does not fix itself; do not retry.
                    logger.error(f"Failed to open raw socket for passive discovery: {e}. Requires CAP_NET_RAW.")
                    control_health.report("discovery", "failed", f"raw socket: {e}")
                    return
                except Exception as e:
                    if str(e) != problem:
                        problem = str(e)
                        logger.error("Passive discovery cannot open its capture socket: %s; retrying every %g s",
                                     e, self.CAPTURE_RETRY_SECONDS)
                        control_health.report("discovery", "degraded",
                                              f"no capture (retrying): {e}", heartbeat_interval=5.0)
                    control_health.heartbeat("discovery")
                    self.stop_event.wait(self.CAPTURE_RETRY_SECONDS)
                    continue
                if interrupted is None:
                    logger.info(f"Passive discovery capturing on interface: {ifname}")
                    control_health.report("discovery", "active", f"passive capture on {ifname}",
                                          heartbeat_interval=5.0)
                problem = None

            control_health.heartbeat("discovery")
            packet = None
            try:
                packet, addr = self.sock.recvfrom(65535)
            except socket.timeout:
                pass
            except Exception as e:
                if self.stop_event.is_set():
                    break
                if str(e) != interrupted:
                    interrupted = str(e)
                    logger.warning("Passive discovery capture interrupted: %s; reopening every %g s",
                                   e, self.CAPTURE_RETRY_SECONDS)
                    control_health.report("discovery", "degraded",
                                          f"capture interrupted (retrying): {e}", heartbeat_interval=5.0)
                self._close_capture_socket()
                self.stop_event.wait(self.CAPTURE_RETRY_SECONDS)
                continue

            if interrupted is not None:
                interrupted = None
                logger.info(f"Passive discovery capturing again on interface: {ifname}")
                control_health.report("discovery", "active", f"passive capture on {ifname}",
                                      heartbeat_interval=5.0)
            if packet is None:
                continue
            if len(packet) < 14:
                continue

            # Parse ethernet header
            dst_mac, src_mac, ethertype = struct.unpack("!6s6sH", packet[:14])
            src_mac_str = ":".join(f"{b:02x}" for b in src_mac)

            if ethertype == 0x0806:  # ARP
                self._parse_arp(packet[14:], src_mac_str)
            elif ethertype == 0x0800:  # IPv4
                self._parse_ipv4(packet[14:], src_mac_str)

    def _parse_arp(self, payload: bytes, src_mac_str: str):
        if len(payload) < 28:
            return
        htype, ptype, hlen, plen, oper, sha, spa, tha, tpa = struct.unpack("!HHBBH6s4s6s4s", payload[:28])
        if oper == 1 or oper == 2:  # Request or Reply
            ip = socket.inet_ntoa(spa)
            mac = ":".join(f"{b:02x}" for b in sha)
            self._check_gateway(ip, mac)
            self._log_asset(ip, mac, "Unknown", "ARP")

    GATEWAY_REFRESH_SECONDS = 60.0
    GATEWAY_FORGET_SECONDS = 600.0

    def _gateway_ip(self, now: float) -> str | None:
        """The default router's address, read again every minute."""
        if now - self._gateway["read"] >= self.GATEWAY_REFRESH_SECONDS:
            self._gateway["read"] = now
            try:
                with open("/proc/net/route", encoding="ascii") as f:
                    rows = [line.split() for line in f][1:]
                found = [r[2] for r in rows if len(r) > 3 and r[1] == "00000000" and int(r[3], 16) & 2]
                ip = socket.inet_ntoa(struct.pack("=L", int(found[0], 16))) if found else None
            except (OSError, ValueError, IndexError):
                ip = None
            if ip != self._gateway["ip"]:
                self._gateway.update(ip=ip, mac=self._last_mac_of(ip) if ip else None, seen=now)
        return self._gateway["ip"]

    @staticmethod
    def _last_mac_of(ip: str) -> str | None:
        try:
            conn = sqlite3.connect(config.ASSETS_DB_PATH, timeout=2.0)
            try:
                row = conn.execute("SELECT mac FROM assets WHERE ip = ? ORDER BY last_seen DESC LIMIT 1", (ip,)).fetchone()
            finally:
                conn.close()
            return row[0] if row else None
        except sqlite3.Error:
            return None

    def _check_gateway(self, ip: str, mac: str) -> None:
        """Another device answering for the router's address reads what this computer sends.

        A replaced router looks the same, so this only reports. The known address
        is kept while its owner still speaks, so a contest is not learned as normal.
        """
        now = time.time()
        if ip != self._gateway_ip(now):
            return
        known = self._gateway["mac"]
        if known is None or mac == known:
            self._gateway.update(mac=mac, seen=now)
            return
        told = self._gateway["told"]
        if (mac not in told or now - told[mac] >= 3600) and len(told) < 100:
            told[mac] = now
            logger.critical("The router %s was %s and now answers as %s", ip, known, mac)
            log_security_event(event_type="gateway_address_changed", source="network_discovery", actor=ip,
                               payload_hash=f"was {known}, now {mac}"
                                            + (f" ({self.oui[mac.replace(':', '').upper()[:6]]})"
                                               if mac.replace(":", "").upper()[:6] in self.oui else ""),
                               disposition="observed", session_id="system_protection")
        if now - self._gateway["seen"] >= self.GATEWAY_FORGET_SECONDS:
            self._gateway.update(mac=mac, seen=now)

    def _parse_ipv4(self, payload: bytes, src_mac_str: str):
        # Validate the IPv4 header and length before interpreting transport bytes.
        # Captured Ethernet frames can be truncated or contain non-initial fragments;
        # neither should be mistaken for a complete UDP datagram.
        if len(payload) < 20 or payload[0] >> 4 != 4:
            return
        version_ihl = payload[0]
        ihl = (version_ihl & 0x0F) * 4
        total_length = struct.unpack("!H", payload[2:4])[0]
        if ihl < 20 or total_length < ihl or total_length > len(payload):
            return
        if total_length < ihl + 8:
            return
        fragment_field = struct.unpack("!H", payload[6:8])[0]
        # This collector does not reassemble IP fragments. Reject the first
        # fragment (MF), later fragments (non-zero offset), and the reserved
        # flag rather than treating an incomplete datagram as complete UDP.
        # The DF flag (0x4000) is not a fragmentation indicator and is allowed.
        if fragment_field & 0xBFFF:
            return

        protocol = payload[9]
        if protocol != 17:  # UDP only
            return
        src_ip = socket.inet_ntoa(payload[12:16])
        udp_segment = payload[ihl:total_length]
        sport, dport, udp_length, _checksum = struct.unpack("!HHHH", udp_segment[:8])
        if udp_length < 8 or udp_length > len(udp_segment):
            return
        udp_payload = udp_segment[8:udp_length]

        if sport == 5353 or dport == 5353:
            self._log_asset(src_ip, src_mac_str, self._announced_name(udp_payload), "mDNS")
        elif sport == 5355 or dport == 5355:
            self._log_asset(src_ip, src_mac_str, self._announced_name(udp_payload), "LLMNR")
        elif dport == 1900:  # SSDP announcements / search requests
            self._parse_ssdp(udp_payload, src_ip, src_mac_str)

        # NBNS requests use destination port 137, while ordinary unicast responses
        # originate at source port 137 and target an ephemeral client port. Only
        # response names are associated with the source asset below: a query's
        # QNAME describes the name being requested, not the querier's hostname.
        if sport == 137 or dport == 137:
            self._parse_netbios(
                udp_payload,
                src_ip,
                src_mac_str,
                source_port=sport,
            )

    @classmethod
    def _announced_name(cls, payload: bytes) -> str:
        """The name a device gives for its own address, or "Unknown".

        Only an answer says anything about its sender. A question holds the name
        the sender is looking for, and that used to be stored as the sender's own:
        a phone looking for a printer became the printer.
        """
        if len(payload) < 12 or not payload[2] & 0x80:
            return "Unknown"
        questions, *records = struct.unpack("!4H", payload[4:12])
        offset = 12
        for _ in range(min(questions, 32)):
            _, offset = cls._read_dns_name(payload, offset)
            if offset is None:
                return "Unknown"
            offset += 4
        for _ in range(min(sum(records), 64)):
            labels, offset = cls._read_dns_name(payload, offset)
            if offset is None or offset + 10 > len(payload):
                break
            kind, _, _, length = struct.unpack("!HHIH", payload[offset:offset + 10])
            offset += 10 + length
            if kind in (1, 28) and labels and offset <= len(payload):      # A, AAAA
                return ".".join(label.decode("utf-8", "ignore") for label in labels) or "Unknown"
        return "Unknown"

    def _parse_ssdp(self, payload: bytes, ip: str, mac: str):
        try:
            text = payload.decode("utf-8", "ignore")
            st = ""
            for line in text.split("\r\n"):
                if line.upper().startswith("ST:"):
                    st = line.split(":", 1)[1].strip()
                    break
            name = f"SSDP ({st})" if st else "SSDP Device"
            self._log_asset(ip, mac, name, "SSDP")
        except Exception:
            pass

    def _parse_netbios(
        self,
        payload: bytes,
        ip: str,
        mac: str,
        *,
        source_port: int = 137,
    ):
        """Parse bounded NBNS answer records without trusting packet names blindly."""
        if source_port != 137 or len(payload) < 12:
            return

        try:
            _transaction_id, flags, question_count, answer_count, authority_count, additional_count = (
                struct.unpack_from("!HHHHHH", payload, 0)
            )
        except struct.error:
            return

        # Only successful query responses are useful for passive name discovery.
        if not (flags & 0x8000) or (flags & 0x7800) or (flags & 0x000F):
            return
        record_count = answer_count + authority_count + additional_count
        if question_count > 64 or record_count > 128:
            return

        offset = 12
        for _ in range(question_count):
            _labels, next_offset = self._read_dns_name(payload, offset)
            if next_offset is None or next_offset + 4 > len(payload):
                return
            offset = next_offset + 4  # QTYPE and QCLASS

        discovered_names = []
        for record_index in range(record_count):
            labels, record_offset = self._read_dns_name(payload, offset)
            if labels is None or record_offset is None or record_offset + 10 > len(payload):
                return

            try:
                record_type, record_class, _ttl, data_length = struct.unpack_from(
                    "!HHIH", payload, record_offset
                )
            except struct.error:
                return

            data_offset = record_offset + 10
            data_end = data_offset + data_length
            if data_end > len(payload):
                return

            # Only answer-section names describe the responder's answer to
            # this query. Authority/additional records are parsed for framing,
            # but are not used to create passive asset labels.
            if record_index < answer_count and record_class == 0x0001:  # IN answer
                if record_type == 0x0020 and labels:
                    # NB RDATA is NB_FLAGS (2 bytes) plus one or more IPv4 addresses.
                    if data_length < 6 or (data_length - 2) % 4:
                        return
                    # NB answer: RR_NAME is the first-level encoded owner name.
                    name = self._decode_netbios_name(labels[0])
                    if name:
                        discovered_names.append(name)
                elif record_type == 0x0021:  # NBSTAT node-status answer
                    name = self._decode_nbstat_hostname(payload[data_offset:data_end])
                    if name is None:
                        return
                    if name:
                        discovered_names.append(name)

            offset = data_end

        # Do not persist partial results from a truncated or malformed packet.
        for name in dict.fromkeys(discovered_names):
            self._log_asset(ip, mac, name, "NetBIOS")

    @staticmethod
    def _read_dns_name(payload: bytes, offset: int):
        """Read an NBNS compressed name, returning labels and the next wire offset."""
        if offset < 0 or offset >= len(payload):
            return None, None

        labels = []
        position = offset
        next_offset = None
        visited_pointers = set()
        expanded_length = 0

        # A valid expanded DNS name is at most 255 octets. The loop bound also
        # protects malformed pointer chains from consuming unbounded CPU.
        for _ in range(128):
            if position >= len(payload):
                return None, None

            length = payload[position]
            if length == 0:
                if next_offset is None:
                    next_offset = position + 1
                return labels, next_offset

            label_type = length & 0xC0
            if label_type == 0xC0:
                if position + 1 >= len(payload):
                    return None, None
                pointer = ((length & 0x3F) << 8) | payload[position + 1]
                # RFC 1035 compression pointers refer to an earlier name. This
                # also rules out header/forward-pointer tricks and self loops.
                if pointer >= position or pointer >= len(payload):
                    return None, None
                if pointer in visited_pointers:
                    return None, None
                visited_pointers.add(pointer)
                if next_offset is None:
                    next_offset = position + 2
                position = pointer
                continue

            if label_type != 0 or length > 63:
                return None, None
            label_end = position + 1 + length
            if label_end > len(payload):
                return None, None

            expanded_length += length + 1
            if expanded_length > 255:
                return None, None
            labels.append(payload[position + 1:label_end])
            position = label_end

        return None, None

    @staticmethod
    def _decode_nbstat_hostname(rdata: bytes) -> str | None:
        """Extract a hostname, empty for no eligible names, or None for malformed RDATA."""
        if not rdata:
            return None

        name_count = rdata[0]
        entries_end = 1 + name_count * 18
        required_length = entries_end + 46  # fixed NODE STATUS statistics structure
        if required_length > len(rdata):
            return None

        candidates = []
        for index in range(name_count):
            entry_offset = 1 + index * 18
            raw_name = rdata[entry_offset:entry_offset + 16]
            name_flags = struct.unpack_from("!H", rdata, entry_offset + 16)[0]

            # RFC 1002 4.2.18 NAME_FLAGS, numbered from the most significant bit:
            #   G 0x8000 | ONT 0x6000 | DRG 0x1000 | CNF 0x0800 | ACT 0x0400 |
            #   PRM 0x0200 | reserved 0x01FF
            # (Samba reads the high byte: GROUP 0x80, ACTIVE 0x04, PERM 0x02.)
            # A real Windows workstation answers 0x0400. These masks were once
            # bit-reversed (ACT 0x0020, reserved 0xFF80), which rejected every
            # real name -- keep the tests on wire values, not on these constants.
            # Reserved bits must be zero; only active, unique, non-conflicted,
            # non-deregistering names are eligible as host labels.
            if name_flags & 0x01FF or not (name_flags & 0x0400):
                continue
            if name_flags & 0x9800:  # group name, deregistration or conflict
                continue

            label = raw_name[:15]
            if any(byte < 0x20 or byte > 0x7E for byte in label):
                continue
            name = label.decode("ascii").rstrip(" ").strip()
            if not name:
                continue

            permanent = bool(name_flags & 0x0200)
            workstation_suffix = raw_name[15] == 0x00
            candidates.append((permanent, workstation_suffix, name))

        if not candidates:
            return ""
        candidates.sort(key=lambda item: item[:2], reverse=True)
        return candidates[0][2]

    @staticmethod
    def _decode_netbios_name(encoded: bytes) -> str:
        """Decode the 32 A-P nibble characters representing a 16-byte NBNS name.

        The sixteenth byte is the NetBIOS service suffix, not part of the host label.
        Reject malformed first-level encodings instead of returning partial names.
        """
        if len(encoded) != 32:
            return ""
        try:
            encoded = encoded.upper()
            if any(byte < 0x41 or byte > 0x50 for byte in encoded):
                return ""
            decoded = bytes(
                ((encoded[i] - 0x41) << 4) | (encoded[i + 1] - 0x41)
                for i in range(0, 32, 2)
            )
            raw_name = decoded[:15]
            if any(byte < 0x20 or byte > 0x7E for byte in raw_name):
                return ""
            return raw_name.decode("ascii").rstrip(" ").strip()
        except (ValueError, UnicodeDecodeError):
            return ""

    def _prune_asset_database(self, conn):
        """Keep persistent passive-discovery inventory within a hard row ceiling."""
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM assets")
        count_row = cursor.fetchone()
        asset_count = count_row[0] if count_row and isinstance(count_row[0], int) else 0
        excess = max(0, asset_count - self.asset_db_max_entries)
        if excess:
            cursor.execute(
                """
                DELETE FROM assets WHERE rowid IN (
                    SELECT rowid FROM assets
                    ORDER BY last_seen ASC, rowid ASC
                    LIMIT ?
                )
                """,
                (excess,),
            )
        self._assets_since_prune = 0

    def _log_asset(self, ip: str, mac: str, hostname: str, vector: str):
        now = time.time()

        # Sanitize all fields from untrusted network input (INV-004)
        from security.telemetry_sanitizer import sanitize_telemetry
        raw = {"ip": ip, "hostname": hostname}
        clean = sanitize_telemetry(raw)
        ip = clean.get("ip", "")
        hostname = clean.get("hostname", "")
        if not ip:
            return

        # A name is news even right after a packet that had none.
        key = (mac, ip, hostname not in ("Unknown", "") and not hostname.startswith("SSDP"))
        if self._is_recent_duplicate(key, now):
            return

        prefix = mac.replace(":", "").upper()[:6]
        vendor = self.oui.get(prefix, "unknown")
        ts_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # The packet parser must not spawn threads or queue work if persistence
        # failed. The asset record is durable before enrichment is requested.
        conn = None
        saved = False
        try:
            conn = sqlite3.connect(config.ASSETS_DB_PATH)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT hostname, first_seen FROM assets WHERE ip = ? AND mac = ?",
                (ip, mac),
            )
            row = cursor.fetchone()
            new_device = row is None and self._is_new_device(cursor, mac, now)
            if row:
                db_hostname, first_seen = row
                final_hostname = hostname if self._says_little(db_hostname) and hostname else db_hostname
                cursor.execute(
                    "UPDATE assets SET hostname = ?, last_seen = ? WHERE ip = ? AND mac = ?",
                    (final_hostname, ts_str, ip, mac),
                )
            else:
                cursor.execute(
                    """
                    INSERT INTO assets (ip, mac, hostname, vendor, detection_vector, first_seen, last_seen)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ip, mac, hostname, vendor, vector, ts_str, ts_str),
                )
                self._assets_since_prune += 1
                if self._assets_since_prune >= self.asset_db_prune_interval:
                    self._prune_asset_database(conn)
            conn.commit()
            saved = True
        except Exception as e:
            logger.error(f"Failed to log asset to database: {e}")
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

        if saved:
            if new_device:
                self._report_new_device(ip, mac, hostname, vendor, now)
            self._queue_enrichment(ip, mac)

    @staticmethod
    def _says_little(name: str) -> bool:
        """No name, or one an earlier version took from what the device was looking for."""
        return (not name or name == "Unknown" or name.startswith(("SSDP", "_")) or "._tcp" in name or "._udp" in name)

    # A network is learned for a day before a device on it can be news.
    NEW_DEVICE_LEARNING_SECONDS = 86400
    NEW_DEVICE_REPORTS_PER_HOUR = 20

    def _is_new_device(self, cursor, mac: str, now: float) -> bool:
        """A hardware address never seen before, on a network already learned."""
        if cursor.execute("SELECT 1 FROM assets WHERE mac = ? LIMIT 1", (mac,)).fetchone():
            return False        # a known device with a new IP address
        first = cursor.execute("SELECT MIN(first_seen) FROM assets").fetchone()[0]
        learned = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - self.NEW_DEVICE_LEARNING_SECONDS))
        return bool(first) and first <= learned

    def _report_new_device(self, ip: str, mac: str, hostname: str, vendor: str, now: float) -> None:
        # Anyone on the network can invent addresses: bound what that may write.
        self._new_device_reports = [t for t in self._new_device_reports if now - t < 3600]
        if len(self._new_device_reports) >= self.NEW_DEVICE_REPORTS_PER_HOUR:
            return
        self._new_device_reports.append(now)
        # Phones make up a new address per network (second-lowest bit of the first byte).
        private = int(mac[:2], 16) & 2
        about = [x for x in (hostname if hostname != "Unknown" else "", vendor if vendor != "unknown" else "",
                             "made-up address, as phones use" if private else "") if x]
        log_security_event(event_type="lan_device_first_seen", source="network_discovery", actor=ip,
                           payload_hash=" ".join([mac] + ([f"({', '.join(about)})"] if about else []))[:300],
                           disposition="observed", session_id="system_protection")

    def _enrich_shodan(self, ip: str, mac: str):
        from security import threat_intel

        conn = None
        try:
            shodan = threat_intel.lookup_internetdb(ip)
            tags = shodan.get("tags", [])
            if not tags:
                return
            tags_str = ",".join(str(tag) for tag in tags[:32])
            conn = sqlite3.connect(config.ASSETS_DB_PATH, timeout=2.0)
            cursor = conn.cursor()
            cursor.execute("SELECT hostname FROM assets WHERE ip = ? AND mac = ?", (ip, mac))
            row = cursor.fetchone()
            if row:
                current_name = row[0] or "Unknown"
                if "tags:" not in current_name:
                    new_name = f"{current_name} (tags:{tags_str})"
                    cursor.execute(
                        "UPDATE assets SET hostname = ? WHERE ip = ? AND mac = ?",
                        (new_name[:256], ip, mac),
                    )
            conn.commit()
        except Exception as e:
            logger.debug("InternetDB enrichment failed for %s: %s", ip, e)
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

