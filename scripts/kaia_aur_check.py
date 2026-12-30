#!/usr/bin/env python3
"""Read an AUR recipe before it runs on this computer.

    kaia_aur_check.py [DIRECTORY]      check one recipe (default: here)
    kaia_aur_check.py --installed      check what the installed packages run as root
    kaia_aur_check.py --accept [DIR]   you have read it: let exactly this recipe pass

Let paru ask it before every build, in ~/.config/paru/paru.conf:

    [bin]
    PreBuildCommand = /opt/kaia/scripts/kaia_aur_check.py

It looks for lines with no ordinary place in a recipe (security/recipe_check.py)
and notices when a package has changed hands since you last built it, which is
how the June 2026 attack got in: abandoned packages were taken over. For that it
asks aur.archlinux.org who maintains the package paru has just downloaded from
it; --offline leaves the question out. Nothing in the recipe is ever run here.

Exit: 0 build it; 1 do not build before reading what is printed; 2 it could not
look. paru builds only on 0.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.parse
import urllib.request

DEPLOY_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if DEPLOY_ROOT not in sys.path:
    sys.path.insert(0, DEPLOY_ROOT)

from security import recipe_check as rc  # noqa: E402

RPC = "https://aur.archlinux.org/rpc/v5/info?arg[]="
MAX_REPLY = 1024 * 1024
MEMORY = os.path.expanduser("~/.local/state/kaia/aur_check.json")
LOCAL_DB = "/var/lib/pacman/local"
HOOK_DIRS = ("/usr/share/libalpm/hooks", "/usr/share/libalpm/scripts", "/etc/pacman.d/hooks")


def digest(directory: str) -> str:
    """One hash over every file of the recipe, names included."""
    total = hashlib.sha256()
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if name == ".git" or os.path.islink(path) or not os.path.isfile(path) or name.endswith(ARTIFACTS):
            continue
        with open(path, "rb") as f:
            total.update(name.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
    return total.hexdigest()


# What a build leaves beside the recipe.
ARTIFACTS = (".pkg.tar.zst", ".pkg.tar.xz", ".tar.gz", ".tar.xz", ".tar.bz2", ".tar.zst", ".zip", ".deb", ".rpm",
             ".AppImage", ".sig", ".asc", ".log", ".tgz")


def load(path: str = None) -> dict:
    try:
        with open(path or MEMORY, encoding="utf-8") as f:
            memory = json.load(f)
        return memory if isinstance(memory, dict) else {}
    except (OSError, ValueError):
        return {}


def save(memory: dict, path: str = None) -> None:
    path = path or MEMORY
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".aur-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def package_name(directory: str) -> str:
    """The package base, as paru or the recipe gives it."""
    name = os.environ.get("PKGBASE", "")
    if not name:
        try:
            with open(os.path.join(directory, ".SRCINFO"), encoding="utf-8", errors="replace") as f:
                match = re.search(r"^pkgbase = (\S+)", f.read(rc.MAX_TEXT_BYTES), re.M)
            name = match.group(1) if match else ""
        except OSError:
            pass
    name = name or os.path.basename(os.path.realpath(directory))
    return name if re.fullmatch(r"[A-Za-z0-9@._+-]{1,128}", name) else ""


def a_package_of(directory: str, base: str) -> str:
    """AUR's question is asked by package name; a split package need not have one named like its base."""
    try:
        with open(os.path.join(directory, ".SRCINFO"), encoding="utf-8", errors="replace") as f:
            names = re.findall(r"^pkgname = ([A-Za-z0-9@._+-]{1,128})\s*$", f.read(rc.MAX_TEXT_BYTES), re.M)
    except OSError:
        names = []
    return base if base in names or not names else names[0]


def ask_maintainer(name: str, opener=urllib.request.urlopen) -> str:
    """Who maintains it now ('' for nobody). Raises when AUR gives no usable answer."""
    request = urllib.request.Request(RPC + urllib.parse.quote(name, safe=""), headers={"User-Agent": "kaia-aur-check"})
    with opener(request, timeout=6) as reply:
        answer = json.loads(reply.read(MAX_REPLY))
    results = answer.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("not in the AUR")
    who = results[0].get("Maintainer") or ""
    return re.sub(r"[^A-Za-z0-9._-]", "?", str(who))[:64]


def show(findings) -> None:
    for finding in sorted(findings, key=lambda f: (f.level != rc.STOP, f.file, f.line)):
        print(f"  {'STOP' if finding.level == rc.STOP else 'look'}  {finding}")


def check(directory: str, online: bool = True, ask=ask_maintainer) -> int:
    try:
        findings, now = rc.check_recipe(directory), digest(directory)
    except (OSError, ValueError) as e:
        print(f"Kaia could not read the recipe in {directory}: {e}")
        return 2
    base = package_name(directory)
    memory = load()
    known = memory.get(base) if isinstance(memory.get(base), dict) else {}
    accepted = now in known.get("accepted", [])
    handed_over = False
    if online and base:
        try:
            who = ask(a_package_of(directory, base))
        except Exception as e:
            print(f"Kaia could not ask the AUR who maintains {base}: {e}")
        else:
            before = known.get("maintainer")
            if before is not None and before != who and not accepted:
                handed_over = True
                print(f"  STOP  {base} has changed hands: it was {before or 'nobody'}'s, now it is {who or 'nobody'}'s.")
            elif not accepted and not who:
                print(f"  look  nobody maintains {base} at the moment.")
            if not handed_over:
                memory[base] = {**known, "maintainer": who}
                save(memory)
    show(findings)
    if accepted:
        print(f"Kaia: {base}: you accepted this exact recipe.")
        return 0
    if handed_over or rc.worst(findings) == rc.STOP:
        print(f"Kaia: do not build {base or directory} before you have read the lines above."
              f"\n  If they are fine:  {os.path.realpath(__file__)} --accept {os.path.realpath(directory)}")
        return 1
    print(f"Kaia: {base or directory}: " + ("worth a look, nothing that must stop it."
                                            if findings else "none of the known attack shapes."))
    return 0


def accept(directory: str, online: bool = True, ask=ask_maintainer) -> int:
    try:
        now = digest(directory)
        base = package_name(directory)
    except OSError as e:
        print(f"Kaia could not read {directory}: {e}")
        return 2
    memory = load()
    known = memory.get(base) if isinstance(memory.get(base), dict) else {}
    known["accepted"] = ([h for h in known.get("accepted", []) if h != now] + [now])[-10:]
    if online:
        try:
            known["maintainer"] = ask(a_package_of(directory, base))
        except Exception as e:
            print(f"Kaia could not ask the AUR who maintains {base}: {e}")
    memory[base] = known
    save(memory)
    print(f"{base}: this exact recipe may be built. Any change to it is checked again.")
    return 0


def installed(local_db: str = LOCAL_DB, hook_dirs=HOOK_DIRS) -> int:
    """Everything pacman runs as root for the installed packages."""
    findings, count, unread = [], 0, []
    paths = [(os.path.join(local_db, name, "install"), name) for name in sorted(os.listdir(local_db))]
    for directory in hook_dirs:
        if os.path.isdir(directory):
            paths += [(os.path.join(directory, name), name) for name in sorted(os.listdir(directory))]
    for path, name in paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                findings += rc.check_text(f.read(rc.MAX_TEXT_BYTES), name, rc.ROOT)
            count += 1
        except OSError as e:
            unread.append(f"{path}: {e}")
    show(findings)
    for problem in unread:
        print(f"  could not read {problem}")
    print(f"Kaia read {count} install scripts and hooks: "
          f"{sum(f.level == rc.STOP for f in findings)} that must not be there, "
          f"{sum(f.level == rc.LOOK for f in findings)} worth a look.")
    return 1 if rc.worst(findings) == rc.STOP else 2 if unread or not count else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default=".")
    parser.add_argument("--installed", action="store_true", help="check the scripts of the installed packages")
    parser.add_argument("--accept", action="store_true", help="let exactly this recipe pass from now on")
    parser.add_argument("--offline", action="store_true", help="do not ask the AUR who maintains it")
    options = parser.parse_args(argv)
    if options.installed:
        return installed()
    if options.accept:
        return accept(options.directory, online=not options.offline)
    return check(options.directory, online=not options.offline)


if __name__ == "__main__":
    sys.exit(main())
