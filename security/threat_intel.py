import re
import sqlite3
import ipaddress
import json
import threading
import os
import logging
import time
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, UTC
from pathlib import Path

import requests

import config

logger = logging.getLogger(__name__)

# Bound untrusted third-party JSON before decoding it into Python objects.
INTERNETDB_MAX_RESPONSE_BYTES = 1024 * 1024
INTERNETDB_RESPONSE_CHUNK_BYTES = 64 * 1024

# Local threat intel directories
THREAT_INTEL_DIR = str(config.THREAT_INTEL_DIR)
REPUTATION_DB_PATH = os.path.join(THREAT_INTEL_DIR, "reputation.db")
INTERNETDB_PATH = os.path.join(THREAT_INTEL_DIR, "internetdb", "internetdb.db")
CVE_DB_PATH = os.path.join(THREAT_INTEL_DIR, "cvedb", "cve.db")

# InternetDB API configuration
INTERNETDB_API_URL = "https://internetdb.shodan.io"
INTERNETDB_CACHE_TTL_DAYS = 7
_last_api_call_time = 0.0  # Monotonic start time for the most recent request
_api_rate_limit_lock = threading.Lock()


# Historic demonstration rows must never appear as real findings, even when
# the dashboard has only read access to a cache from an older installation.
_LEGACY_DEMOS = {
    "CVE-2026-1234": "Critical remote code execution vulnerability in kernel process parser.",
    "CVE-2026-5555": "High severity denial of service via malformed packet stream.",
}


@contextmanager
def _writer(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=2.0)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn


def _lookup(path: str, sql: str, key: str):
    """One bounded read without migrations, file creation or write permissions."""
    if not os.path.isfile(path):
        return None
    try:
        uri = Path(path).absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, INTERNETDB_MAX_RESPONSE_BYTES)
            conn.row_factory = sqlite3.Row
            return conn.execute(sql, (key,)).fetchone()
    except sqlite3.Error as exc:
        logger.warning("Cannot read %s: %s", path, exc)
        return None


def _ensure_reputation(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reputation_cache (
            ip TEXT PRIMARY KEY, reputation_score INTEGER NOT NULL,
            tags TEXT, last_updated TEXT NOT NULL
        )
    """)


def _ensure_internetdb(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS data (
            ip TEXT PRIMARY KEY, ports TEXT, hostnames TEXT, tags TEXT, vulns TEXT, cpes TEXT,
            last_updated TEXT NOT NULL DEFAULT '', found INTEGER NOT NULL DEFAULT 1
        )
    """)
    # Serialize migrations with the insert so concurrent writers cannot both
    # conclude that a column is missing.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(data)")}
    if "last_updated" not in columns:
        conn.execute("ALTER TABLE data ADD COLUMN last_updated TEXT NOT NULL DEFAULT ''")
    if "found" not in columns:
        conn.execute("ALTER TABLE data ADD COLUMN found INTEGER NOT NULL DEFAULT 1")


def initialize_intel():
    """Explicitly provision or migrate all three stores."""
    with _writer(REPUTATION_DB_PATH) as conn:
        _ensure_reputation(conn)
    with _writer(INTERNETDB_PATH) as conn:
        _ensure_internetdb(conn)
    with _writer(CVE_DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vulns (
                cve_id TEXT PRIMARY KEY, cvss REAL, cvss_version TEXT, compressed_cve_data TEXT
            )
        """)
        conn.executemany("DELETE FROM vulns WHERE cve_id = ? AND compressed_cve_data = ?",
                         _LEGACY_DEMOS.items())


def get_ip_reputation(ip: str) -> dict:
    row = _lookup(REPUTATION_DB_PATH, "SELECT reputation_score, tags FROM reputation_cache WHERE ip = ?", ip)
    if row and type(row[0]) is int and 0 <= row[0] <= 100 and isinstance(row[1] or "", str):
        return {"ip": ip, "score": row[0], "tags": row[1].split(",") if row[1] else [], "cached": True}
    return {"ip": ip, "score": 100, "tags": ["unrated"], "cached": False}


def update_ip_reputation(ip: str, score: int, tags: list):
    """Updates only the local reputation database."""
    try:
        with _writer(REPUTATION_DB_PATH) as conn:
            _ensure_reputation(conn)
            conn.execute("""
                INSERT OR REPLACE INTO reputation_cache (ip, reputation_score, tags, last_updated)
                VALUES (?, ?, ?, ?)
            """, (ip, score, ",".join(tags), datetime.now(UTC).isoformat().replace("+00:00", "Z")))
    except (OSError, sqlite3.Error) as exc:
        logger.error("Failed to update reputation cache: %s", exc)


def lookup_geoip(ip: str) -> dict:
    """
    Attempts to read from MaxMind GeoLite2-City MMDB database.
    If database is missing, returns safe default fields.
    """
    try:
        import maxminddb
        geoip_db = config.GEOIP_DB_PATH
        if os.path.exists(geoip_db):
            with maxminddb.open_database(geoip_db) as reader:
                record = reader.get(ip)
                if record:
                    return {
                        "country": record.get("country", {}).get("names", {}).get("en", "Unknown"),
                        "city": record.get("city", {}).get("names", {}).get("en", "Unknown"),
                        "latitude": record.get("location", {}).get("latitude"),
                        "longitude": record.get("location", {}).get("longitude")
                    }
    except Exception as e:
        logger.debug(f"GeoIP MMDB lookup failed or not configured: {e}")

    # Fallback default
    return {
        "country": "Unknown",
        "city": "Unknown",
        "latitude": None,
        "longitude": None
    }

def lookup_cve_details(cve_id: str) -> dict:
    """Looks up details of a CVE in the local SQLite CVEDB database."""
    row = _lookup(CVE_DB_PATH, "SELECT cvss, compressed_cve_data FROM vulns WHERE cve_id = ?", cve_id)
    if row and (cve_id not in _LEGACY_DEMOS or row[1] != _LEGACY_DEMOS[cve_id]):
        return {"cve_id": cve_id, "cvss": row[0], "details": row[1]}

    return {
        "cve_id": cve_id,
        "cvss": "N/A",
        "details": "Details not available locally."
    }

def _is_cache_stale(last_updated_str: str) -> bool:
    """Returns True if the cached entry is older than INTERNETDB_CACHE_TTL_DAYS or has no timestamp."""
    if not isinstance(last_updated_str, str) or not last_updated_str:
        return True
    try:
        expires_str = last_updated_str
        if expires_str.endswith("Z"):
            expires_str = expires_str[:-1] + "+00:00"
        cached_at = datetime.fromisoformat(expires_str)
        if cached_at.tzinfo is None:
            cached_at = cached_at.replace(tzinfo=UTC)
        age = datetime.now(UTC) - cached_at
        return age < -timedelta(minutes=5) or age > timedelta(days=INTERNETDB_CACHE_TTL_DAYS)
    except (ValueError, TypeError, OverflowError):
        return True


def _internetdb_address(ip: str):
    if not isinstance(ip, str) or "%" in ip:
        raise ValueError("expected an unscoped address")
    address = ipaddress.ip_address(ip)
    return getattr(address, "ipv4_mapped", None) or address


def _fetch_internetdb_api(ip: str) -> dict | None:
    """
    Fetch InternetDB. Only HTTP 404 returns None. Other failures return {}.

    Requests are serialized through completion. This is deliberately conservative:
    a slow response reduces throughput, but two threads cannot reserve a slot and
    then be scheduled together into requests.get().
    """
    global _last_api_call_time
    try:
        address = _internetdb_address(ip)
        ip = address.compressed
    except (ValueError, TypeError):
        return {}

    # InternetDB is a public-host intelligence API, not an internal asset
    # resolver. Never disclose private, loopback, link-local, reserved or
    # otherwise non-global addresses to this third-party service.
    if not address.is_global or address.is_multicast or address.is_reserved:
        logger.debug("Skipping InternetDB request for non-global address %s", ip)
        return {}

    url = f"{INTERNETDB_API_URL}/{ip}"
    with _api_rate_limit_lock:
        elapsed = time.monotonic() - _last_api_call_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)
        _last_api_call_time = time.monotonic()

        try:
            # Stream instead of allowing requests.get()/resp.json() to buffer an
            # unbounded third-party response in memory. The decoded object stays
            # below a small fixed byte budget before JSON parsing begins.
            resp = requests.get(url, timeout=10, stream=True, allow_redirects=False)
            try:
                if resp.status_code == 404:
                    logger.debug("InternetDB: No data for %s (404)", ip)
                    return None  # only a real HTTP 404 may store a negative result
                if resp.status_code != 200:
                    return {}
                resp.raise_for_status()

                body = bytearray()
                for chunk in resp.iter_content(chunk_size=INTERNETDB_RESPONSE_CHUNK_BYTES):
                    if not chunk:
                        continue
                    if len(body) + len(chunk) > INTERNETDB_MAX_RESPONSE_BYTES:
                        raise ValueError(
                            "InternetDB response exceeds the "
                            f"{INTERNETDB_MAX_RESPONSE_BYTES}-byte safety limit"
                        )
                    body.extend(chunk)

                data = json.loads(body)
                if not isinstance(data, dict) or not data or data.get("ip", ip) != ip:
                    logger.warning("InternetDB returned an unexpected payload for %s", ip)
                    return {}
                return data
            finally:
                close_response = getattr(resp, "close", None)
                if callable(close_response):
                    close_response()
        except (requests.RequestException, ValueError, TypeError, RecursionError) as e:
            logger.warning("InternetDB API request failed for %s: %s", ip, e)
            return {}

# InternetDB is external network metadata (INV-004): every field is reduced to
# a strict character set and length before it is cached, shown or appended to
# an asset name. Values that do not fit are dropped, not repaired.
_INTERNETDB_FIELD_RULES = {
    "hostnames": re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?"),
    "tags": re.compile(r"[a-z0-9][a-z0-9_-]{0,31}"),
    "vulns": re.compile(r"CVE-[0-9]{4}-[0-9]{4,7}"),
    "cpes": re.compile(r"cpe:/[aho](?::[A-Za-z0-9._~%+-]{0,64}){1,10}|cpe:2\.3:[aho](?::[A-Za-z0-9._~%*+-]{0,64}){1,11}"),
}
INTERNETDB_MAX_ITEMS = 64


def sanitize_internetdb_fields(data: dict) -> dict:
    """Allowlisted, de-duplicated, bounded copies of the InternetDB list fields."""
    out = {}
    ports = []
    raw_ports = data.get("ports")
    for p in raw_ports[:256] if isinstance(raw_ports, list) else ():
        if isinstance(p, str) and re.fullmatch(r"[0-9]{1,5}", p):
            p = int(p)
        if type(p) is not int:
            continue
        if 0 < p < 65536 and p not in ports:
            ports.append(p)
            if len(ports) == INTERNETDB_MAX_ITEMS:
                break
    out["ports"] = ports
    for field, rule in _INTERNETDB_FIELD_RULES.items():
        kept = []
        values = data.get(field)
        for v in values[:256] if isinstance(values, list) else ():
            if isinstance(v, str) and rule.fullmatch(v) and v not in kept:
                kept.append(v)
            if len(kept) >= INTERNETDB_MAX_ITEMS:
                break
        out[field] = kept
    return out


def _cache_internetdb_result(ip: str, api_data: dict, found: bool = True):
    """Cache a validated InternetDB result, including authoritative 404/no-data results."""
    fields = sanitize_internetdb_fields(api_data) if found else {}
    values = [",".join(map(str, fields.get(name, []))) for name in _CACHE_FIELDS]
    try:
        with _writer(INTERNETDB_PATH) as conn:
            _ensure_internetdb(conn)
            conn.execute("""
                INSERT OR REPLACE INTO data (ip, ports, hostnames, tags, vulns, cpes, last_updated, found)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (ip, *values, datetime.now(UTC).isoformat().replace("+00:00", "Z"), int(found)))
    except (OSError, sqlite3.Error) as exc:
        logger.warning("Cannot cache InternetDB result for %s: %s", ip, exc)


_CACHE_FIELDS = ("ports", "hostnames", "tags", "vulns", "cpes")


def _parse_internetdb_row(ip: str, row: tuple, source: str = "cache", found: bool = True) -> dict:
    """Parse cached fields while preserving whether the API reported a match.

    Rows cached before sanitising existed are sanitised on the way out too.
    """
    raw = {field: value.split(",", 256) for field, value in zip(_CACHE_FIELDS, row)
           if found and isinstance(value, str)}
    return {"ip": ip, **sanitize_internetdb_fields(raw), "found": bool(found), "source": source}

def lookup_internetdb(ip: str) -> dict:
    """
    Cache-first InternetDB lookup with bounded input and negative caching.

    Authoritative 404 results are cached for the same TTL as positive results;
    transient request/parse failures are never cached as authoritative misses.
    """
    try:
        address = _internetdb_address(ip)
        ip = address.compressed
    except (ValueError, TypeError):
        logger.warning("Refusing invalid InternetDB IP address: %r", ip)
        return {
            "ip": str(ip)[:64], "ports": [], "hostnames": [], "tags": [],
            "vulns": [], "cpes": [], "found": False, "source": "invalid",
        }

    if not address.is_global or address.is_multicast or address.is_reserved:
        logger.debug("Skipping InternetDB lookup for non-global address %s", ip)
        return {
            "ip": ip, "ports": [], "hostnames": [], "tags": [],
            "vulns": [], "cpes": [], "found": False, "source": "non-global",
        }

    not_found = {
        "ip": ip, "ports": [], "hostnames": [], "tags": [],
        "vulns": [], "cpes": [], "found": False, "source": "none",
    }

    cached_row = None
    row = _lookup(INTERNETDB_PATH, "SELECT * FROM data WHERE ip = ?", ip)
    if row is not None and all(field in row.keys() for field in _CACHE_FIELDS):
        values = tuple(row[field] for field in _CACHE_FIELDS)
        found = row["found"] if "found" in row.keys() else 1
        if found in (0, 1) and all(v is None or isinstance(v, str) for v in values):
            cached_row = values
            cached_timestamp = row["last_updated"] if "last_updated" in row.keys() else ""
            cached_found = bool(found)

    if cached_row is not None and not _is_cache_stale(cached_timestamp):
        return _parse_internetdb_row(ip, cached_row, source="cache", found=cached_found)

    api_data = _fetch_internetdb_api(ip)

    # Only a real HTTP 404 is a negative cache entry. Network, TLS, status and
    # JSON parsing errors return {}, which must not erase or poison older data.
    if api_data is None:
        _cache_internetdb_result(ip, {}, found=False)
        return {**not_found, "source": "api-not-found"}

    present = set(_CACHE_FIELDS).intersection(api_data)
    if present and all(isinstance(api_data[field], list) for field in present):
        normalized = sanitize_internetdb_fields(api_data)
        _cache_internetdb_result(ip, normalized, found=True)
        return {
            "ip": ip,
            **normalized,
            "found": True,
            "source": "api",
        }

    if cached_row is not None:
        logger.info("InternetDB API unavailable for %s, returning stale cache", ip)
        return _parse_internetdb_row(
            ip, cached_row, source="stale_cache", found=cached_found
        )

    return not_found
