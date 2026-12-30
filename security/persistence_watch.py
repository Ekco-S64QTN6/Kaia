"""Alert-only watch on the places that start programs by themselves.

An intruder who got in once wants to be there after the next reboot, and there
are few ways to arrange that: a systemd unit or a drop-in for an existing one, a
cron entry, a shell profile, a udev rule, a pacman hook, a PAM line, a program
in ``/usr/local/bin`` that runs instead of the system's own. The June 2026 AUR
malware used a systemd unit; others use udev rules and generators because fewer
people look there. Nothing here changes on an ordinary day.

What each place holds is remembered by hash under the state directory, so a
change made while Kaia was not running is reported at the next start. The first
run reads everything that is already there once, so an old intruder is not taken
for the normal state without a look.

Reported once per change:

* ``persistence_suspicious`` (critical): the new entry runs something with no
  ordinary reason to be there (security/recipe_check.py), or changes how Kaia
  itself is started;
* ``program_shadowed`` (high): a program in /usr/local now runs instead of the
  system's own;
* ``persistence_changed`` (medium): any other change;
* ``persistence_packaged`` (info): the same, by a file its package owns.

Nothing is blocked or removed: installing software legitimately does all of
this. ``HOME_PLACES`` are the same places in a home directory; the gate cannot
see homes (``ProtectHome=tmpfs``), so scripts/kaia_notify.py watches them in the
owner's session. Standard library only; importable without ``core.config``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import threading
from typing import Dict, List, Optional

from security import recipe_check

logger = logging.getLogger(__name__)

PLACES = (
    "/etc/systemd/system", "/etc/systemd/system.control", "/etc/systemd/user", "/etc/systemd/system-generators", "/etc/systemd/user-generators",
    "/etc/systemd/system-environment-generators", "/etc/systemd/user-environment-generators",
    "/etc/systemd/system-shutdown", "/etc/systemd/system-sleep",
    "/usr/local/lib/systemd",
    "/etc/crontab", "/etc/anacrontab", "/etc/cron.d", "/etc/cron.hourly", "/etc/cron.daily", "/etc/cron.weekly",
    "/etc/cron.monthly", "/var/spool/cron", "/etc/rc.local",
    "/etc/profile", "/etc/profile.d", "/etc/bash.bashrc", "/etc/bash.bash_logout", "/etc/environment",
    "/etc/environment.d", "/etc/zsh", "/etc/fish",
    "/etc/ld.so.conf", "/etc/ld.so.conf.d",
    "/etc/modules-load.d", "/etc/modprobe.d", "/etc/udev/rules.d", "/etc/tmpfiles.d", "/etc/binfmt.d", "/etc/sysctl.d",
    "/etc/pam.d", "/etc/security", "/etc/nsswitch.conf", "/etc/shadow", "/etc/doas.conf",
    "/etc/polkit-1/rules.d", "/etc/dbus-1/system.d", "/etc/ssh/sshd_config", "/etc/ssh/sshd_config.d",
    "/etc/NetworkManager/dispatcher.d", "/etc/xdg/autostart", "/etc/xdg/plasma-workspace", "/etc/X11/xinit",
    "/etc/sddm.conf", "/etc/sddm.conf.d",
    "/etc/pacman.conf", "/etc/pacman.d/hooks", "/etc/makepkg.conf", "/etc/makepkg.conf.d",
    "/etc/mkinitcpio.conf", "/etc/mkinitcpio.conf.d", "/etc/mkinitcpio.d", "/etc/initcpio",
    "/etc/kernel", "/etc/default/grub", "/etc/grub.d",
    "/usr/local/bin", "/usr/local/sbin",
)
HOME_PLACES = (
    ".config/autostart", ".config/systemd/user", ".config/environment.d", ".config/plasma-workspace/env",
    ".config/plasma-workspace/shutdown", ".config/fish/config.fish", ".config/fish/conf.d",
    ".bashrc", ".bash_profile", ".bash_login", ".bash_logout", ".profile", ".bash_aliases",
    ".zshrc", ".zshenv", ".zprofile", ".zlogin", ".xinitrc", ".xprofile", ".xsession", ".pam_environment",
    ".ssh/authorized_keys", ".ssh/rc", ".ssh/config", ".local/share/dbus-1/services", ".local/share/systemd/user",
    ".config/paru/paru.conf", ".makepkg.conf", ".config/pacman/makepkg.conf",
)
# A program in one of these runs instead of the one the system installed.
SHADOW_DIRS = ("/usr/local/bin/", "/usr/local/sbin/")
SYSTEM_BIN = "/usr/bin"
# Its content is never recorded or quoted, only what kind of password there is.
CONTENT_IS_SECRET = ("/etc/shadow",)
NO_PASSWORD = "has no password at all"

STATE_FILENAME = "persistence_watch.json"
STATE_VERSION = 1
MAX_ENTRIES = 5000
MAX_DEPTH = 4
MAX_TEXT = 256 * 1024
MAX_HASH_BYTES = 64 * 1024 * 1024
MAX_EVENTS_PER_CHECK = 40
INTERVAL = 60.0
PACMAN_LOCAL_DB = "/var/lib/pacman/local"

EVENT_SUSPICIOUS = "persistence_suspicious"
EVENT_SHADOWED = "program_shadowed"
EVENT_CHANGED = "persistence_changed"
EVENT_PACKAGED = "persistence_packaged"

# Kaia's own unit files are compared with the trusted baseline by tamper
# detection. A drop-in directory beside them is not, and is reported below.
_KAIA_UNIT = re.compile(r"/etc/systemd/(?:system|user)/(?:[\w-]+\.wants/)?kaia-[\w-]+\.(?:service|timer)")
_KAIA_DROPIN = re.compile(r"/etc/systemd/(?:system|user)/(?:kaia-(?:[\w-]+)?\.(?:service|timer)|service|timer)\.d/"
                          r"|^\.(?:config|local/share)/systemd/user/kaia-notify\.service")
_RUNS = re.compile(r"^\s*(?:Exec\w*|RUN\S*|Environment(?:File)?|OnCalendar|PreBuildCommand)\s*[+=]+\s*(\S.*)$", re.M)


def without_hashes(shadow: str) -> str:
    """/etc/shadow with each password replaced by what it means."""
    out = []
    for line in shadow.splitlines():
        name, _, rest = line.partition(":")
        password = rest.split(":", 1)[0]
        out.append(f"{name} " + (NO_PASSWORD if not password else
                                 "cannot log in by password" if password[0] in "!*" else "has a password"))
    return "\n".join(out)


def read_entry(path: str, name: str = "") -> tuple:
    """(fingerprint, text or None). The text is there only for small text files.

    ``name`` is the path on the watched system, when ``path`` is below another root.
    """
    name = name or path
    info = os.lstat(path)
    owner = f"{info.st_uid}:{stat.S_IMODE(info.st_mode):04o}"
    if stat.S_ISLNK(info.st_mode):
        return f"link:{os.readlink(path)}", None
    if not stat.S_ISREG(info.st_mode):
        return f"special:{stat.S_IFMT(info.st_mode):o}", None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    digest, start, total = hashlib.sha256(), b"", 0
    with os.fdopen(fd, "rb") as f:
        while total < MAX_HASH_BYTES and (chunk := f.read(1024 * 1024)):
            digest.update(chunk)
            total += len(chunk)
            if len(start) <= MAX_TEXT:
                start += chunk
    text = None
    if total <= MAX_TEXT and b"\0" not in start and name not in CONTENT_IS_SECRET:
        text = start.decode("utf-8", "replace")
    elif name in CONTENT_IS_SECRET and total <= MAX_TEXT:
        text = without_hashes(start.decode("utf-8", "replace"))
    return f"{digest.hexdigest()}:{owner}", text


def package_of(paths, local_db: str = PACMAN_LOCAL_DB) -> Dict[str, str]:
    """{path: package} for those of ``paths`` that an installed package owns."""
    wanted = {p.lstrip("/"): p for p in paths}
    owners: Dict[str, str] = {}
    try:
        names = os.listdir(local_db)
    except OSError:
        return owners
    for name in names:
        if len(owners) == len(wanted):
            break
        try:
            with open(os.path.join(local_db, name, "files"), encoding="utf-8", errors="replace") as f:
                text = f.read(64 * 1024 * 1024)
        except OSError:
            continue
        for relative, path in wanted.items():
            if relative in text and re.search(rf"^{re.escape(relative)}$", text, re.M):
                owners[path] = name.rsplit("-", 2)[0]
    return owners


class PersistenceWatch:
    """Remembers what the places hold and says what changed.

    ``sink(event_type, path, detail)`` receives each report. The default writes a
    security event; the notifier shows it on the desktop.
    """

    def __init__(self, state_path, places=PLACES, sink=None, root: str = "", local_db: str = PACMAN_LOCAL_DB,
                 owners=package_of):
        self.state_path, self.places, self.root = str(state_path), tuple(places), root
        self._sink = sink or self._record
        self._owners, self._local_db = owners, local_db
        self._seen: Dict[str, tuple] = {}          # path -> (stat key, fingerprint)
        self._state: Optional[Dict[str, str]] = None
        self.unreadable: List[str] = []
        self.truncated = False

    # --- looking ---
    def _entries(self):
        """Every file and link below the places, bounded, never following a link."""
        count = 0
        self.truncated = False
        for place in self.places:
            top = self.root + place
            try:
                info = os.lstat(top)
            except FileNotFoundError:
                continue
            except OSError:
                self.unreadable.append(place)
                continue
            if not stat.S_ISDIR(info.st_mode):
                yield place, info
                continue
            stack = [(place, 1)]
            while stack:
                directory, depth = stack.pop()
                try:
                    with os.scandir(self.root + directory) as it:
                        entries = sorted(it, key=lambda e: e.name)
                except FileNotFoundError:
                    continue
                except OSError:
                    self.unreadable.append(directory)
                    continue
                for entry in entries:
                    path = f"{directory}/{entry.name}"
                    count += 1
                    if count > MAX_ENTRIES:
                        self.truncated = True
                        return
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        if depth < MAX_DEPTH:
                            stack.append((path, depth + 1))
                    else:
                        yield path, info

    def look(self) -> tuple:
        """({path: fingerprint}, {path: text of what is new}, what to remember).

        The last goes to ``_seen`` once the reports are out: a report that has to
        be made again needs the text again.
        """
        found, texts = {}, {}
        self.unreadable = []
        seen = {}
        for path, info in self._entries():
            if _KAIA_UNIT.fullmatch(path):
                continue
            key = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_mode, info.st_uid)
            known = self._seen.get(path)
            if known is not None and known[0] == key:
                found[path], seen[path] = known[1], known
                continue
            try:
                fingerprint, text = read_entry(self.root + path, path)
            except FileNotFoundError:
                continue
            except OSError:
                self.unreadable.append(path)
                fingerprint, text = "unreadable", None
            found[path], seen[path] = fingerprint, (key, fingerprint)
            if text is not None:
                texts[path] = text
        return found, texts, seen

    # --- judging ---
    def judge(self, path: str, kind: str, text: Optional[str], package: str = "") -> tuple:
        """(event type, detail) for one change."""
        about = f"{kind}{f', part of the package {package}' if package else ''}"
        if kind != "deleted":
            if _KAIA_DROPIN.search(path):
                return EVENT_SUSPICIOUS, f"{about}: changes how Kaia itself is started"
            if path in CONTENT_IS_SECRET:
                lines = (text or "").splitlines()
                empty = [line for line in lines if line.endswith(NO_PASSWORD)]
                if empty:
                    return EVENT_SUSPICIOUS, f"{about}: {empty[0]}"
                able = [line.split(" ", 1)[0] for line in lines if line.endswith("has a password")]
                return EVENT_CHANGED, f"{about}: accounts with a password: {', '.join(able) or 'none'}"
            if text is not None:
                findings = [f for f in recipe_check.check_text(text, path, recipe_check.STARTUP)
                            if f.level == recipe_check.STOP]
                if findings:
                    return EVENT_SUSPICIOUS, f"{about}: {findings[0].why}: {findings[0].text}"
            if path.startswith(SHADOW_DIRS):
                name = os.path.basename(path)
                if os.path.lexists(f"{self.root}{SYSTEM_BIN}/{name}"):
                    return EVENT_SHADOWED, f"{about}: runs instead of {SYSTEM_BIN}/{name}"
        if package:
            return EVENT_PACKAGED, about
        runs = _RUNS.search(text or "")
        return EVENT_CHANGED, about + (f": {runs.group(1).strip()[:160]}" if runs else "")

    @staticmethod
    def _record(event_type: str, path: str, detail: str) -> None:
        from security.db import log_security_event
        log_security_event(event_type=event_type, source="persistence_watch", actor=path[:200],
                           payload_hash=detail[:300], disposition="observed", session_id="system_protection")

    def _tell(self, event_type: str, path: str, detail: str) -> None:
        level = {EVENT_SUSPICIOUS: logging.CRITICAL, EVENT_PACKAGED: logging.INFO}.get(event_type, logging.WARNING)
        logger.log(level, "Start-up entry %s: %s", path, detail)
        self._sink(event_type, path, detail)

    # --- memory ---
    def _load(self) -> Optional[Dict[str, str]]:
        try:
            fd = os.open(self.state_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            with os.fdopen(fd, encoding="utf-8") as f:
                doc = json.loads(f.read(16 * 1024 * 1024))
            if doc.get("version") != STATE_VERSION or not isinstance(doc.get("entries"), dict):
                raise ValueError("unexpected format")
            return doc["entries"]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, AttributeError) as e:
            logger.warning("Persistence watch: %s is unreadable (%s); starting again", self.state_path, e)
            return None

    def _save(self, state: Dict[str, str]) -> None:
        directory = os.path.dirname(os.path.abspath(self.state_path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".persistence-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": STATE_VERSION, "entries": state}, f)
            os.replace(tmp, self.state_path)
        except BaseException:
            os.unlink(tmp)
            raise

    # --- the two entry points ---
    def start(self) -> int:
        """Compare with the last run. Returns how many reports were made."""
        before = self._load()
        if before is not None:
            self._state = before
            return self.check(while_stopped=True)
        now, texts, seen = self.look()
        told = 0
        for path, text in sorted(texts.items()):
            event_type, detail = self.judge(path, "already there", text)
            if event_type == EVENT_SUSPICIOUS and told < MAX_EVENTS_PER_CHECK:
                self._tell(event_type, path, detail)
                told += 1
        self._save(now)
        self._state, self._seen = now, seen
        logger.info("Persistence watch: first run, %d entries remembered", len(now))
        return told

    def check(self, while_stopped: bool = False) -> int:
        now, texts, seen = self.look()
        before = self._state or {}
        changes = []
        for path in sorted(set(before) | set(now)):
            if before.get(path) == now.get(path):
                continue
            kind = "created" if path not in before else "deleted" if path not in now else "changed"
            changes.append((path, kind))
        if not changes:
            self._seen = seen
            return 0
        owners = self._owners([p for p, _ in changes], self.root + self._local_db)
        when = " while Kaia was not running" if while_stopped else ""
        reports = [(path, *self.judge(path, kind + when, texts.get(path), owners.get(path, "")))
                   for path, kind in changes]
        order = (EVENT_SUSPICIOUS, EVENT_SHADOWED, EVENT_CHANGED, EVENT_PACKAGED)
        reports.sort(key=lambda r: order.index(r[1]))
        for path, event_type, detail in reports[:MAX_EVENTS_PER_CHECK]:
            self._tell(event_type, path, detail)
        if len(reports) > MAX_EVENTS_PER_CHECK:
            self._tell(EVENT_CHANGED, reports[MAX_EVENTS_PER_CHECK][0],
                       f"and {len(reports) - MAX_EVENTS_PER_CHECK} more changes at the same time")
        # Only after they were told: a failure in between repeats them, and loses none.
        self._save(now)
        self._state, self._seen = now, seen
        return len(reports)

    def health(self) -> tuple:
        detail = f"{len(self._state or {})} start-up entries"
        if self.truncated:
            return "degraded", f"{detail}; more than {MAX_ENTRIES} entries, the rest is not watched"
        if self.unreadable:
            return "degraded", f"{detail}; cannot read {', '.join(self.unreadable[:4])}"
        return "active", detail


class PersistenceMonitor:
    """Runs a PersistenceWatch inside the gate."""

    NAME = "persistence_watch"

    def __init__(self, state_path, interval: float = INTERVAL, watch=None):
        self.interval = interval
        self.watch = watch or PersistenceWatch(state_path)
        self._stop = threading.Event()

    def _run(self) -> None:
        from security import control_health
        step = self.watch.start
        while True:
            try:
                step()
                step = self.watch.check
                control_health.report(self.NAME, *self.watch.health(), heartbeat_interval=self.interval)
            except Exception as e:
                logger.exception("Persistence watch failed")
                control_health.report(self.NAME, "failed", f"last look raised: {e}", heartbeat_interval=self.interval)
            if self._stop.wait(self.interval):
                return

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="persistence-watch").start()

    def stop(self) -> None:
        self._stop.set()
