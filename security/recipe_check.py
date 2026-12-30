"""Read what a package recipe, install scriptlet or start-up entry would run.

A package from the AUR is a shell script written by a stranger and run by the
owner; its ``.install`` scriptlet then runs as root. In June 2026 more than 400
AUR packages carried one added line (``npm install atomic-lockfile``) that
fetched a credential stealer and, given root, an eBPF rootkit. Nothing in a
compiled file gives that away beforehand, but the line itself does.

This module looks for such lines. It has two answers:

* ``stop``  there is no ordinary reason for this in a recipe: a download piped
  into a shell, an encoded command, a reverse shell, a scriptlet that installs
  from npm, a write to ``/etc/ld.so.preload``, a read of your SSH keys;
* ``look``  unusual but legitimate often enough that a person should read it:
  a download nothing verifies, a set-user-ID file, a unit enabled on install.

It is a reading aid, not a proof: a careful attacker can write a line these
rules miss, and a clean answer means only "none of the known shapes". It never
runs, sources or expands what it reads.

Used by ``scripts/kaia_aur_check.py`` before a build, by the gate for the
scriptlets and hooks of installed packages (``security/supply_chain_monitor.py``)
and for start-up entries (``security/persistence_watch.py``). Standard library
only; importable without ``core.config``.
"""

from __future__ import annotations

import ipaddress
import os
import re
from typing import Iterable, List, NamedTuple

STOP, LOOK = "stop", "look"
MAX_TEXT_BYTES = 1024 * 1024
MAX_FILES = 200

# Who runs the text. A scriptlet, a hook and a system unit run as root.
RECIPE, ROOT, STARTUP = "recipe", "root", "startup"
ALL = (RECIPE, ROOT, STARTUP)


class Finding(NamedTuple):
    level: str
    rule: str
    why: str
    file: str
    line: int
    text: str

    def __str__(self):
        return f"{self.file}:{self.line}: {self.why}\n      {self.text}"


_SHELL = r"(?:sudo\s+|env\s+(?:\S+=\S*\s+)*|exec\s+|command\s+)*(?:/(?:usr/)?bin/)?(?:ba|da|z|k|fi|a)?sh\b"
_INTERPRETER = rf"(?:{_SHELL}|(?:sudo\s+)?(?:/(?:usr/)?bin/)?(?:python[0-9.]*|perl|ruby|node|bun|php|lua)\b)"
_FETCH = r"\b(?:curl|wget|wget2|aria2c|fetch|lynx|axel)\b"
_DECODE = r"(?:\bbase(?:64|32)\s+(?:-\w*[dD]\w*|--decode)|\bxxd\s+-\w*r|\bopenssl\s+(?:enc|base64)\b[^|;]*\s-d\b|\buudecode\b|\brev\b|\btr\s+'?[A-Za-z]-)"
_PERSONAL = (r"(?:~|\$HOME|\$\{HOME[^}]*\}|/home/[^/\s\"']+|/root|\$\{?XDG_CONFIG_HOME\}?)/"
             r"(?:\.ssh\b|\.gnupg\b|\.aws\b|\.kube\b|\.docker/config|\.netrc\b|\.npmrc\b|\.pypirc\b|\.git-credentials\b|"
             r"\.bash_history\b|\.zsh_history\b|\.bashrc\b|\.bash_profile\b|\.profile\b|\.zshrc\b|\.zprofile\b|"
             r"\.mozilla\b|\.config/(?:autostart|systemd|fish|google-chrome|chromium|BraveSoftware|discord|gh|rclone)\b|"
             r"\.config/environment\.d|\.local/share/(?:keyrings|kwalletd)|\.password-store\b|\.claude\b|\.codex\b)")
_PACKAGE_TOOL = (r"\b(?:npm|pnpm|yarn|bun)\s+(?:--?\S+\s+)*(?:install|add|i|exec|x|dlx|create)\b|\b(?:npx|bunx|pnpx)\s+\S|"
                 r"\bpipx?3?\s+(?:--?\S+\s+)*(?:install|run)\b|\bpython[0-9.]*\s+-m\s+pip\s+install\b|\buvx?\s+(?:pip|tool|run|add)\b|"
                 r"\bcargo\s+(?:install|binstall)\b|\bgem\s+install\b|\bgo\s+(?:install|get|run)\s+\S+@")

# Names the 2026 campaign installed; anything that names them is compromised.
KNOWN_BAD = ("atomic-lockfile", "lockfile-js", "js-digest")
_DROP_HOSTS = (r"\bwebhook\.site\b|\bdiscord(?:app)?\.com/api/webhooks\b|\bapi\.telegram\.org/bot|\bpastebin\.com/raw\b|"
               r"\bpaste\.(?:rs|ee|c-net\.org)\b|\btransfer\.sh\b|\btemp\.sh\b|\b0x0\.st\b|\btermbin\.com\b|\bix\.io\b|"
               r"\bngrok(?:-free)?\.(?:io|app|dev)\b|\btrycloudflare\.com\b|\brequestbin\b|\bpipedream\.net\b|"
               r"\boast\.(?:pro|live|fun|site|online|me)\b|\binteract\.sh\b|\b[a-z2-7]{16,56}\.onion\b")


class Rule(NamedTuple):
    name: str
    level: str
    where: tuple
    pattern: "re.Pattern"
    why: str


def _rule(name, level, where, pattern, why, flags=0):
    return Rule(name, level, where, re.compile(pattern, flags), why)


RULES = (
    _rule("known_malware", STOP, ALL, r"\b(?:" + "|".join(map(re.escape, KNOWN_BAD)) + r")\b",
          "names a package of the June 2026 AUR attack"),
    _rule("download_to_shell", STOP, ALL,
          rf"{_FETCH}[^;&]*?\|\s*(?:tee\s+\S+\s*\|\s*)?{_INTERPRETER}"
          rf"|{_SHELL}\s+(?:-\w+\s+)*[\"']?(?:<\(|\$\(|`)\s*{_FETCH}"
          rf"|\beval\s+[\"']?(?:\$\(|`)\s*{_FETCH}|(?:\bsource|(?:^|[;&]\s*)\.)\s+<\(\s*{_FETCH}"
          rf"|{_INTERPRETER}\s+-c\s+[\"']?\s*\$\(\s*{_FETCH}",
          "runs a download without looking at it"),
    _rule("encoded_command", STOP, ALL,
          rf"{_DECODE}[^;&]*\|\s*{_INTERPRETER}|\beval\s+[^;]*{_DECODE}|{_SHELL}\s+-\w*c\s+[^;]*{_DECODE}"
          r"|(?:\\x[0-9a-fA-F]{2}){6,}|(?:\\[0-7]{3}){8,}",
          "runs or hides an encoded command"),
    _rule("reverse_shell", STOP, ALL,
          r"/dev/(?:tcp|udp)/|\b(?:nc|ncat|netcat)\b[^;|]*\s(?:-\w*[ec]\b|--(?:sh-)?exec)|\bsocat\b[^;]*\bEXEC:"
          r"|\bbash\s+-i\b[^;]*[<>]&|\bpty\.spawn\b|\bos\.dup2\b",
          "hands a shell to somebody else's computer", re.I),
    _rule("personal_files", STOP, (RECIPE, ROOT), _PERSONAL, "touches personal files (keys, logins, shell start-up)"),
    _rule("drop_host", STOP, ALL, _DROP_HOSTS, "talks to an anonymous drop or tunnel service", re.I),
    _rule("preload", STOP, ALL, r"/etc/ld\.so\.preload|\bLD_PRELOAD\s*=\s*[\"']?/(?!usr/lib)",
          "makes every program load a library"),
    _rule("package_tool_as_root", STOP, (ROOT,), _PACKAGE_TOOL, "installs from npm, pip or the like, as root"),
    _rule("network_as_root", STOP, (ROOT,),
          rf"{_FETCH}\s|\bgit\s+(?:clone|pull|fetch)\b|\b(?:ssh|scp|rsync)\s+\S*@|\burllib\.request\b|\brequests\.get\b",
          "downloads something while it runs as root"),
    _rule("login_files", STOP, (ROOT, STARTUP),
          r">\s*/etc/(?:passwd|shadow|group|sudoers|pam\.d|ssh/)|\btee\s+(?:-a\s+)?/etc/(?:passwd|shadow|sudoers|pam\.d)"
          r"|\bNOPASSWD\b|(?:>|\btee\b|\bcp\b|\bmv\b|\binstall\b|\bln\b)[^;|]*\bauthorized_keys\b|\busermod\s[^;]*-\w*G\s*\S*(?:wheel|sudo)|\buseradd\s[^;]*(?:-o\b|-u\s*0\b)",
          "changes who can log in or become root"),
    _rule("background_as_root", STOP, (ROOT,), r"\b(?:nohup|setsid|disown)\b|\bchattr\s+\+i\b",
          "leaves a process running, or a file nobody can delete"),
    _rule("runs_from_temp", STOP, (ROOT, STARTUP),
          r"(?:^|[;&|=]\s*|\s)(?:/tmp|/var/tmp|/dev/shm)/\S+|\bchmod\s+\S*x\S*\s+(?:/tmp|/var/tmp|/dev/shm)/",
          "uses a file in a directory anyone can write to"),
    _rule("kernel_access", STOP, (ROOT, STARTUP), r"/sys/fs/bpf\b|\bbpftool\s+prog\s+load|\binsmod\s+(?:-\w+\s+)*\S*(?:/|\.ko\b)",
          "loads code into the kernel"),
    _rule("named_package_tool", LOOK, (RECIPE,),
          r"\b(?:npm|pnpm|yarn|bun)\s+(?:--?\S+\s+)*(?:install|add|i)\s+(?:--?\S+\s+)*[@a-z][\w./@-]*",
          "installs a package by name while building"),
    _rule("setuid", LOOK, (RECIPE, ROOT), r"\bchmod\s+(?:-\w+\s+)*(?:u?\+s|[2467][0-7]{3})\b|\binstall\s[^;]*-\w*m\s*[2467][0-7]{3}\b",
          "makes a file run as its owner (set-user-ID)"),
    _rule("capability", LOOK, (RECIPE, ROOT), r"\bsetcap\b", "gives a program a root capability"),
    _rule("enables_unit", LOOK, (ROOT,), r"\bsystemctl\s+(?:--\S+\s+)*(?:enable|start)\b", "starts a service by itself"),
    _rule("schedules", LOOK, (RECIPE, ROOT), r"\bcrontab\s+(?!-l)|/etc/cron\.|/var/spool/cron", "schedules a command"),
    _rule("long_blob", LOOK, ALL, r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{240,}={0,2}(?![A-Za-z0-9+/=])",
          "holds a long encoded block"),
)
# Only shapes with no meaning outside a command, for text that is not a script.
STRONG = tuple(r for r in RULES if r.name in (
    "known_malware", "download_to_shell", "reverse_shell", "drop_host", "preload"))

_HIDDEN = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_TRANSLATED = re.compile(r"^\w[\w-]*\[[\w@.-]+\]\s*=")
_URL_ADDRESS = re.compile(r"\b(?:https?|ftp)://(?:[^/\s@]+@)?(\d{1,3}(?:\.\d{1,3}){3})\b")
_MESSAGE = re.compile(r"^\s*(?:echo|printf|msg2?|note|warning|error|post_msg|_?(?:msg|info|warn|print)\w*)\b")
_QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")


def _open_quote(line: str) -> str:
    """The quote still open at the end of a line, as the shell sees it, or ''."""
    quote, i = "", 0
    while i < len(line):
        c = line[i]
        if c == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == "#" and (i == 0 or line[i - 1].isspace()):
            return ""                                 # a comment: its apostrophes are not quotes
        i += 1
    return quote


def _substitutes(line: str) -> bool:
    """Whether the shell runs something inside this text."""
    return bool(re.search(r"\$\((?!tput\b|gettext\b)|`", re.sub(r"\\[`$]", "", line)))


def _commands(text: str) -> Iterable[tuple]:
    """(line number, command) with continuations joined and comments dropped.

    A message is reduced to what is outside its quotes: telling the user to run
    ``sudo usermod`` is not running it. A substitution inside the quotes does
    run, so such a message is kept whole.
    """
    pending, first = "", 0
    heredoc = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if heredoc is not None:                       # text for `cat`, not commands
            if line.strip() == heredoc:
                heredoc = None
            elif _substitutes(line):
                yield number, line
            continue
        if not pending:
            first = number
        if line.endswith("\\") and not line.endswith("\\\\"):
            pending += line[:-1] + " "
            continue
        line, pending = pending + line, ""
        if _MESSAGE.match(line) and _open_quote(line):
            pending = line + "\n"                     # a message of several lines
            continue
        if line.lstrip().startswith("#") or not line.strip():
            continue
        opened = re.match(r"^\s*(?:cat|echo)\b(?!.*[|>]\s*\S).*<<-?\s*[\"']?(\w+)[\"']?\s*$", line)
        if opened:
            heredoc = opened.group(1)
            continue
        if _MESSAGE.match(line) and not _substitutes(line):
            rest = _QUOTED.sub("''", line)
            if not re.search(r"\||>(?!&\d|\s*/dev/null)", rest):   # sent somewhere: not just a message
                line = rest
        yield first, line
    if pending:
        yield first, pending


def check_text(text: str, name: str, where: str = RECIPE, rules=RULES) -> List[Finding]:
    """Findings for one file, one per rule and line."""
    found = []

    def add(level, rule, why, number, line):
        found.append(Finding(level, rule, why, name, number, " ".join(line.split())[:200]))

    for number, raw in enumerate(text.splitlines(), 1):
        if _TRANSLATED.match(raw):                    # joiners are ordinary spelling in some languages
            continue
        if _HIDDEN.search(raw.lstrip("\ufeff") if number == 1 else raw):
            add(STOP, "hidden_characters", "holds invisible characters that disguise what it says", number,
                _HIDDEN.sub("?", raw))
    for number, line in _commands(text):
        for rule in rules:
            if where in rule.where and rule.pattern.search(line):
                add(rule.level, rule.name, rule.why, number, line)
        for address in _URL_ADDRESS.findall(line):
            try:
                if ipaddress.ip_address(address).is_global:
                    add(STOP, "bare_address", "downloads from a bare address, not a named site", number, line)
            except ValueError:
                continue
    return found


# --- PKGBUILD arrays ----------------------------------------------------------
_ARRAY = re.compile(r"^\s*((?:source|sha1sums|sha224sums|sha256sums|sha384sums|sha512sums|b2sums|md5sums)"
                    r"(?:_[a-z0-9_]+)?)\+?=\(", re.M)
_WORD = re.compile(r"\"((?:[^\"\\]|\\.)*)\"|'([^']*)'|([^\s\"'()#]+)|(#[^\n]*)")
_VERSION_CONTROL = re.compile(r"^(?:[^:]+::)?(?:git|svn|hg|bzr|fossil)(?:\+|:)")


def _array_at(text: str, start: int) -> list:
    """Words of a bash array starting after its '('; quotes respected, nothing expanded."""
    words, i = [], start
    while i < len(text) and len(words) < 2000:
        if text[i] == ")":
            break
        match = _WORD.match(text, i)
        if not match:
            i += 1
            continue
        word = next((g for g in match.groups()[:3] if g is not None), None)
        if word is not None:
            words.append(word)
        i = match.end()
    return words


def check_sources(text: str, name: str = "PKGBUILD") -> List[Finding]:
    """Downloads nothing verifies: checksum SKIP on something that is not a repository."""
    arrays, lines = {}, {}
    for match in _ARRAY.finditer(text):
        arrays.setdefault(match.group(1), []).extend(_array_at(text, match.end()))
        lines.setdefault(match.group(1), text.count("\n", 0, match.start()) + 1)
    found = []
    for key, sources in arrays.items():
        if not key.startswith("source"):
            continue
        suffix = key[len("source"):]
        sums = [arrays[k] for k in arrays if k.endswith("sums" + suffix) and k[:-len(suffix) or None].endswith("sums")]
        for index, source in enumerate(sources):
            address = source.split("::", 1)[-1]
            if "://" not in address or _VERSION_CONTROL.match(source):
                continue
            known = [s[index] for s in sums if index < len(s)]
            if known and any(k.upper() != "SKIP" for k in known):
                continue
            if any(other.startswith(source) and other.endswith((".sig", ".asc")) for other in sources) or \
                    address.endswith((".sig", ".asc", ".sign", "{,.sig}", "{,.asc}")):
                continue                              # PGP decides, not the checksum
            plain = address.startswith(("http://", "ftp://"))
            found.append(Finding(LOOK, "unverified_download",
                                 "nothing checks this download" + (" and anyone on the way can change it" if plain else ""),
                                 name, lines[key], source[:200]))
    return found


# --- whole recipes ------------------------------------------------------------
def _read(path: str) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        data = f.read(MAX_TEXT_BYTES + 1)
    if len(data) > MAX_TEXT_BYTES:
        raise ValueError("larger than a recipe file should be")
    return data.decode("utf-8", "replace")


def check_recipe(directory: str) -> List[Finding]:
    """Every file a recipe directory brings that is run, or patched into what is run.

    Raises when there is no PKGBUILD or it cannot be read: "could not look" is
    never "nothing found".
    """
    found = []
    text = _read(os.path.join(directory, "PKGBUILD"))
    found += check_text(text, "PKGBUILD", RECIPE) + check_sources(text)
    for number, entry in enumerate(sorted(os.listdir(directory))):
        path = os.path.join(directory, entry)
        if entry in ("PKGBUILD", ".SRCINFO", ".git", ".gitignore") or not os.path.isfile(path) or os.path.islink(path):
            continue
        if number > MAX_FILES:
            found.append(Finding(LOOK, "too_many_files", "more files than were read", entry, 0, ""))
            break
        if entry.endswith(".install"):
            kind, rules = ROOT, RULES
        elif entry.endswith((".hook", ".service", ".timer", ".desktop")):
            kind, rules = STARTUP, RULES
        elif entry.endswith((".sh", ".bash", ".py", ".pl", ".js")):
            kind, rules = RECIPE, STRONG
        elif entry.endswith((".patch", ".diff")):
            kind, rules = RECIPE, STRONG
        else:
            continue
        try:
            body = _read(path)
        except (OSError, ValueError) as e:
            found.append(Finding(LOOK, "unreadable", f"could not be read: {e}", entry, 0, ""))
            continue
        if entry.endswith((".patch", ".diff")):       # only what the patch adds
            body = "\n".join(l[1:] if l.startswith("+") and not l.startswith("+++") else "" for l in body.splitlines())
        found += check_text(body, entry, kind, rules)
    return found


def worst(findings: Iterable[Finding]) -> str:
    levels = {f.level for f in findings}
    return STOP if STOP in levels else LOOK if LOOK in levels else ""
