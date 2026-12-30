"""Recent eBPF telemetry, published by the gate for the HUD.

Only the root Policy Gate can load eBPF probes. The web HUD used to create its
own engine anyway: as an unprivileged user that meant a clang compile on every
start, logged errors, and a process sampler instead of real exec/open/unlinkat
events. The gate now writes its newest events (already sanitised by the engine)
to ``$STATE_DIR/telemetry_recent.json`` every PUBLISH_INTERVAL seconds (atomic,
no-follow, 0640, group kaiacord), and the HUD reads them through
``PublishedTelemetry``, which offers the engine's read API.

Importable without ``core.config``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from security.control_health import read_live_document, write_snapshot

logger = logging.getLogger(__name__)

FILE_NAME = "telemetry_recent.json"
PUBLISH_INTERVAL = 2.0
MAX_AGE = 10.0
PER_STREAM = 60
MAX_BYTES = 2 * 1024 * 1024
STREAMS = {
    "execs": "get_recent_execs",
    "opens": "get_recent_opens",
    "deletes": "get_recent_deletes",
    "connections": "get_recent_connections",
}


class TelemetryPublisher:
    """In the gate: copy the engine's recent events to the published file."""

    def __init__(self, engine, path: str, interval: float = PUBLISH_INTERVAL):
        self.engine, self.path, self.interval = engine, path, interval
        self._stop = threading.Event()
        self._failing = False

    def publish_once(self, now: Optional[float] = None) -> None:
        doc = {"written_at": time.time() if now is None else now,
               "live": bool(getattr(self.engine, "bpf", None))}
        for key, getter in STREAMS.items():
            try:
                doc[key] = list(getattr(self.engine, getter)(PER_STREAM))
            except Exception:
                doc[key] = []
        try:
            write_snapshot(self.path, doc, max_bytes=MAX_BYTES)
            self._failing = False
        except Exception as e:
            if not self._failing:
                logger.error("Could not publish telemetry to %s: %s", self.path, e)
                self._failing = True

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.publish_once()

    def start(self) -> None:
        self.publish_once()
        threading.Thread(target=self._run, daemon=True, name="telemetry-publish").start()

    def stop(self) -> None:
        self._stop.set()


class PublishedTelemetry:
    """In the HUD: the engine's read API, served from the gate's published file."""

    def __init__(self, path: str, max_age: float = MAX_AGE, clock=time.time):
        self.path, self.max_age, self._clock = path, max_age, clock
        self._cache, self._cache_at = None, -1.0

    def _doc(self) -> Optional[dict]:
        now = self._clock()
        if 0 <= now - self._cache_at < 1.0 and self._cache_at >= 0:
            if self._cache is None or now - self._cache["written_at"] <= self.max_age:
                return self._cache
        doc = read_live_document(self.path, now, self.max_age, MAX_BYTES)
        if doc is not None and not isinstance(doc.get("live"), bool):
            doc = None
        self._cache_at, self._cache = now, doc
        return doc

    @property
    def bpf(self):
        """Truthy when the gate's probes are live and it published recently."""
        doc = self._doc()
        return bool(doc and doc.get("live"))

    def _stream(self, key: str, n: int) -> list:
        doc = self._doc()
        items = doc.get(key) if doc else None
        if not isinstance(items, list) or type(n) is not int or n <= 0:
            return []
        return [e for e in items[-min(n, PER_STREAM):] if isinstance(e, dict)]

    def get_recent_execs(self, n=20):
        return self._stream("execs", n)

    def get_recent_opens(self, n=20):
        return self._stream("opens", n)

    def get_recent_deletes(self, n=20):
        return self._stream("deletes", n)

    def get_recent_connections(self, n=20):
        return self._stream("connections", n)

    def get_privilege_escalations(self, n=10):
        return []

    def start(self):
        return False

    def stop(self):
        pass
