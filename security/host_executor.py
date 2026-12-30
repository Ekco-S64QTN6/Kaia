import subprocess
import os
import pwd
import ipaddress
import re
import stat
import uuid
import errno
import selectors
import signal
import time

SYSTEM_BINARIES = {
    "ss": "/usr/bin/ss",
    "ip": "/usr/bin/ip",
    "nft": "/usr/bin/nft",
    "sudo": "/usr/bin/sudo",
    "systemctl": "/usr/bin/systemctl",
    "unshare": "/usr/bin/unshare",
    "bwrap": "/usr/bin/bwrap",
    "systemd-run": "/usr/bin/systemd-run",
    "systemd-nspawn": "/usr/bin/systemd-nspawn",
    "bash": "/usr/bin/bash",
}

# Only these exact registered executable paths may cross the subprocess boundary.
ALLOWED_EXECUTABLES = frozenset(SYSTEM_BINARIES.values())
import logging
import config
from security.firewall_state import parse_rule_address, validate_rule_scope


# --- addresses a block must never target ---------------------------------
# A block is `ip saddr X drop` on input. Blocking loopback kills every local
# service (Ollama, PostgreSQL, the HUD); blocking the host's own address, its
# gateway or its resolver takes the host off the network. Such a target can
# come from an injected LLM proposal or from honeypot attribution, and boot
# replay re-applies whatever the ledger says. The executor refuses them.

ROUTE_V4 = "/proc/net/route"
ROUTE_V6 = "/proc/net/ipv6_route"
RESOLV_CONFS = ("/etc/resolv.conf", "/run/systemd/resolve/resolv.conf")


def route_gateways(route_v4: str = ROUTE_V4, route_v6: str = ROUTE_V6) -> set:
    """Next-hop addresses from the kernel routing tables (/proc wire format)."""
    import socket
    import struct
    gateways = set()
    try:
        with open(route_v4) as f:
            next(f, None)  # header
            for line in f:
                fields = line.split()
                if len(fields) > 2 and fields[2] != "00000000":
                    gateways.add(socket.inet_ntoa(struct.pack("<L", int(fields[2], 16))))
    except FileNotFoundError:
        pass
    try:
        with open(route_v6) as f:
            for line in f:
                fields = line.split()
                if len(fields) > 4 and int(fields[4], 16):
                    gateways.add(ipaddress.IPv6Address(int(fields[4], 16)).compressed)
    except FileNotFoundError:
        pass
    return gateways


def resolver_addresses(paths=RESOLV_CONFS) -> set:
    servers = set()
    for path in paths:
        try:
            with open(path) as f:
                for line in f:
                    fields = line.split()
                    if len(fields) >= 2 and fields[0] == "nameserver":
                        servers.add(fields[1].split("%", 1)[0])
        except OSError:
            continue
    return servers


def local_addresses() -> set:
    import psutil
    out = set()
    for addrs in psutil.net_if_addrs().values():
        for a in addrs:
            if a.family.name in ("AF_INET", "AF_INET6"):
                out.add(a.address.split("%", 1)[0])
    return out


def protected_block_reason(address, discover=None) -> str:
    """Why ``address`` must not be blocked, or "" when it may be.

    ``discover`` returns (local addresses, gateways, resolvers); if discovery
    fails the block is refused: an unverifiable target is not a safe one.
    """
    addr = ipaddress.ip_address(address)
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    if addr.is_loopback:
        return "loopback address"
    if addr.is_unspecified:
        return "unspecified address"
    if addr.is_multicast:
        return "multicast address"
    if addr.is_link_local:
        return "link-local address (neighbours and the IPv6 router)"
    if addr.version == 4 and addr == ipaddress.IPv4Address("255.255.255.255"):
        return "broadcast address"
    try:
        local, gateways, resolvers = (discover or (lambda: (local_addresses(), route_gateways(), resolver_addresses())))()
    except Exception as e:
        return f"cannot determine this host's own addresses, gateways and resolvers ({e})"
    def has(group):
        return any(ipaddress.ip_address(x) == addr for x in group if _is_ip(x))
    if has(local):
        return "an address of this host"
    if has(gateways):
        return "a gateway of this host"
    if has(resolvers):
        return "a DNS resolver of this host"
    return ""


def _is_ip(value) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False

logger = logging.getLogger(__name__)

# Bound combined stdout/stderr retained from every privileged child process.
MAX_SUBPROCESS_OUTPUT_BYTES = 2 * 1024 * 1024
SUBPROCESS_READ_CHUNK_BYTES = 64 * 1024

class HostExecutor:
    @staticmethod
    def execute_diagnostics(query_type: str, args: list) -> tuple:
        """Runs strictly read-only diagnostics commands without a shell."""
        import re

        if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
            return False, "", "Diagnostics arguments must be a list of strings"

        if query_type == "ss":
            # ss has mutating modes (notably -K/--kill). Accept only compact
            # read-only display flags, with no operands or option-value flags.
            if any(not re.fullmatch(r"-[Hntulaprome46]+", arg) for arg in args):
                return False, "", "Unsupported ss diagnostics option; only read-only display flags are allowed"
            cmd = [SYSTEM_BINARIES["ss"]] + args
        elif query_type == "ip_route":
            # Passing arbitrary arguments here would expose route mutation
            # operations such as add, del, change, replace, and flush. Keep
            # this endpoint to default/show/list reads, optionally family-scoped.
            allowed_args = {
                (), ("show",), ("list",), ("-4",), ("-6",),
                ("-4", "show"), ("-6", "show"),
                ("-4", "list"), ("-6", "list"),
            }
            if tuple(args) not in allowed_args:
                return False, "", "Unsupported ip route diagnostics arguments; route mutations are forbidden"
            # Address family is a global ip option, before the route object.
            split = 1 if args and args[0] in ("-4", "-6") else 0
            cmd = [SYSTEM_BINARIES["ip"], *args[:split], "route", *args[split:]]
        elif query_type == "nft_list":
            if args:
                return False, "", "nft_list does not accept arguments"
            cmd = [SYSTEM_BINARIES["nft"], "list", "ruleset"]
        else:
            return False, "", "Invalid diagnostics query type"

        if query_type == "nft_list" and os.geteuid() != 0:
            cmd = [SYSTEM_BINARIES["sudo"]] + cmd

        return HostExecutor._run_cmd(cmd)

    @staticmethod
    def _block_rules(address, protocol: str, port: int | None) -> list[tuple[str, list[str]]]:
        """(chain, rule) pairs that make up one block.

        Blocking an address cuts it off both ways. With the inbound rule alone
        nothing it sent arrived, but a program here could go on sending to it,
        which is all that stealing data takes. A block for one port is about a
        service of this host, so it stays inbound.
        """
        family = "ip6" if address.version == 6 else "ip"
        if port is not None:
            return [(config.NFT_BLOCK_CHAIN,
                     [family, "saddr", address.compressed, protocol, "dport", str(port), "drop"])]
        return [(config.NFT_BLOCK_CHAIN, [family, "saddr", address.compressed, "drop"]),
                (config.NFT_BLOCK_OUTPUT_CHAIN, [family, "daddr", address.compressed, "drop"])]

    @staticmethod
    def _matching_rule_handle(sudo: list, chain: str, expected: list[str], *,
                              allow_missing: bool) -> tuple[str | None, str]:
        """Find an exact Kaia rule. Inspection failure is distinct from absence."""
        ok, stdout, stderr = HostExecutor._run_cmd(sudo + [
            SYSTEM_BINARIES["nft"], "-a", "-n", "list", "chain", "inet",
            config.NFT_BLOCK_TABLE, chain,
        ])
        if not ok:
            error = stderr or stdout
            if "command executable not found:" in error.lower():
                return None, f"Required nftables executable could not run: {error}"
            if allow_missing and any(marker in error.lower() for marker in (
                "no such file or directory", "does not exist", "no such table", "no such chain"
            )):
                return None, ""
            return None, f"Failed to inspect Kaia firewall rules: {error}"

        for line in stdout.splitlines():
            expression, _, comment = line.partition("#")
            terms = expression.split()
            if len(terms) != len(expected) or terms[:2] != expected[:2] or terms[3:] != expected[3:]:
                continue
            # nft and Python can format IPv4-mapped IPv6 addresses differently.
            try:
                if parse_rule_address(terms[2]).compressed != expected[2]:
                    continue
            except ValueError:
                continue
            match = re.fullmatch(r"handle\s+(\d+)", comment.strip())
            if not match:
                return None, "Cannot identify the handle of a matching Kaia firewall rule."
            return match.group(1), ""
        return None, ""

    @staticmethod
    def execute_mitigation(target_ip: str, protocol: str, port: int = None) -> tuple:
        """Drop traffic from the IP and, unless one port is named, to it."""
        try:
            address = parse_rule_address(target_ip)
            validate_rule_scope(protocol, port)
        except ValueError as exc:
            return False, "", str(exc)
        target_ip = address.compressed

        protected = protected_block_reason(address)
        if protected:
            logger.error("Refusing to block %s: %s", target_ip, protected)
            return False, "", f"Refusing to block {target_ip}: {protected}"

        table = config.NFT_BLOCK_TABLE
        prio = config.NFT_BLOCK_PRIORITY
        sudo = [] if os.geteuid() == 0 else [SYSTEM_BINARIES["sudo"]]

        # Write into Kaia's OWN table, not ufw's.
        #
        # The previous implementation did `nft add rule ip filter input ...`.
        # On this host "ip filter" is ufw's table (managed via iptables-nft), so
        # the block landed inside ufw's ruleset and the next `ufw reload` --
        # or the next lockdown/unlock cycle -- silently discarded it. A block
        # that can vanish with no signal is worse than no block, because the
        # audit ledger still says it was applied.
        #
        # An "inet" table covers v4 and v6, hook priority -10 puts it ahead of
        # ufw's filter hook (priority 0), and `policy accept` means it only ever
        # drops what we explicitly add. Flush/inspect with:
        #     nft list table inet kaia_block
        # Native nft "add" tolerates an existing table or chain. "create"
        # requires a new object, and nft has no "-exist" option.
        ensure_table = sudo + [SYSTEM_BINARIES["nft"], "add", "table", "inet", table]
        ok, _, err = HostExecutor._run_cmd(ensure_table)
        if not ok:
            return False, "", f"Failed to ensure nftables table '{table}': {err}"

        missing = []
        for chain, expression in HostExecutor._block_rules(address, protocol, port):
            hook = "output" if chain == config.NFT_BLOCK_OUTPUT_CHAIN else "input"
            ensure_chain = sudo + [
                SYSTEM_BINARIES["nft"], "add", "chain", "inet", table, chain,
                f"{{ type filter hook {hook} priority {prio}; policy accept; }}",
            ]
            ok, _, err = HostExecutor._run_cmd(ensure_chain)
            if not ok:
                return False, "", f"Failed to create nftables chain '{chain}': {err}"
            handle, error = HostExecutor._matching_rule_handle(sudo, chain, expression, allow_missing=False)
            if error:
                return False, "", error
            if handle is None:
                missing += [";"] if missing else []
                missing += ["add", "rule", "inet", table, chain, *expression]
        if not missing:
            return True, "Matching Kaia firewall rule already exists.", ""
        # One nft command is one transaction: both directions or neither.
        return HostExecutor._run_cmd(sudo + [SYSTEM_BINARIES["nft"], *missing])

    @staticmethod
    def execute_unmitigation(target_ip: str, protocol: str = "all", port: int = None) -> tuple:
        """Remove exact matching Kaia-managed nftables drop rule(s), idempotently.

        Rules are removed by their nftables handles, never by flushing a chain or
        deleting rules that merely share an IP. An absent rule is a successful
        desired state; command/permission failures are reported as errors.
        """
        try:
            address = parse_rule_address(target_ip)
            validate_rule_scope(protocol, port)
        except ValueError as exc:
            return False, "", str(exc)
        table = config.NFT_BLOCK_TABLE
        sudo = [] if os.geteuid() == 0 else [SYSTEM_BINARIES["sudo"]]
        nft = SYSTEM_BINARIES["nft"]
        removed = 0

        for chain, expected in HostExecutor._block_rules(address, protocol, port):
            # Re-read after each deletion so stale handles or concurrent changes do
            # not cause a different rule to be deleted accidentally.
            while True:
                match_handle, error = HostExecutor._matching_rule_handle(sudo, chain, expected, allow_missing=True)
                if error:
                    return False, "", error
                if match_handle is None:
                    break
                if removed >= 128:
                    return False, "", "Refusing to continue: more than 128 duplicate matching firewall rules found."
                ok, _, stderr = HostExecutor._run_cmd(
                    sudo + [nft, "delete", "rule", "inet", table, chain, "handle", match_handle]
                )
                if not ok:
                    return False, "", f"Failed to delete matching firewall handle {match_handle}: {stderr}"
                removed += 1

        return True, (f"Removed {removed} matching Kaia firewall rule(s)."
                      if removed else "No matching Kaia firewall rule existed."), ""

    @staticmethod
    def execute_service_control(service_name: str) -> tuple:
        """Restarts a systemd unit."""
        # Shared with the Policy Gate via config so the two cannot drift.
        if service_name not in config.SERVICE_RESTART_ALLOWLIST:
            return False, "", f"Service {service_name} is not in the allowlist for restarts."

        cmd = [SYSTEM_BINARIES["systemctl"], "restart", service_name]
        if os.geteuid() != 0:
            cmd = [SYSTEM_BINARIES["sudo"]] + cmd
        return HostExecutor._run_cmd(cmd)

    @staticmethod
    def execute_state_modification(filepath: str, content: str) -> tuple:
        """Atomically write an allowed workspace file without following symlink races."""
        if not isinstance(filepath, str) or not filepath:
            return False, "", "Path modification violation: filepath must be a non-empty string."
        if not isinstance(content, str):
            return False, "", "Path modification violation: file content must be a string."

        workspace_abs = os.path.realpath(os.path.abspath(config.WORKSPACE_DIR))
        requested_abs = os.path.abspath(os.path.expanduser(filepath))

        try:
            contained = os.path.commonpath((workspace_abs, requested_abs)) == workspace_abs
        except (ValueError, TypeError):
            contained = False
        if not contained or requested_abs == workspace_abs:
            return False, "", (
                f"Path modification violation: target path {requested_abs} is outside "
                f"workspace {workspace_abs} or is not a file path beneath it."
            )

        # Preserve the policy allowlist on the lexical path. The actual filesystem
        # walk below uses directory descriptors and O_NOFOLLOW instead of resolving
        # symlinks and reopening a mutable path string later.
        rel_path = os.path.relpath(requested_abs, workspace_abs)
        parts = rel_path.split(os.sep)
        if not parts or any(part in ("", ".", "..") for part in parts):
            return False, "", "Path modification violation: invalid relative target path."

        filename = parts[-1]
        if filename.endswith((".py", ".sh")):
            return False, "", "Path modification violation: writing to script or code files (.py, .sh) is blocked."

        if filename.startswith("."):
            if filename in {".env", ".git"}:
                return False, "", f"Path modification violation: writing to protected file '{filename}' is blocked."
            return False, "", f"Path modification violation: writing to hidden files ({filename}) is blocked."

        if ".git" in parts:
            return False, "", "Path modification violation: writing into .git directory tree is blocked."

        blocked_dirs = {"core", "security", "tests", "scripts", "toolbox", "storage"}
        if parts[0] in blocked_dirs or parts[0].startswith("."):
            return False, "", f"Path modification violation: writing to protected directory '{parts[0]}' is blocked."

        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        file_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        root_fd = None
        parent_fd = None
        temp_name = None
        try:
            # Open the workspace root and walk every parent relative to an already
            # opened directory. Symlinked parent components are rejected by
            # O_NOFOLLOW; renames cannot redirect the subsequent open into a
            # different path through string re-resolution.
            root_fd = os.open(workspace_abs, directory_flags)
            parent_fd = os.dup(root_fd)
            root_metadata = os.fstat(root_fd)
            enforce_root_tree = os.geteuid() == 0
            if enforce_root_tree and (
                root_metadata.st_uid != 0 or root_metadata.st_mode & 0o022
            ):
                raise PermissionError(
                    "root executor requires a root-owned workspace not writable by group/others"
                )

            for component in parts[:-1]:
                try:
                    child_fd = os.open(component, directory_flags, dir_fd=parent_fd)
                except FileNotFoundError:
                    # Preserve the prior behavior of creating parent directories,
                    # but create them relative to the pinned parent descriptor.
                    try:
                        os.mkdir(component, mode=0o755, dir_fd=parent_fd)
                    except FileExistsError:
                        pass
                    child_fd = os.open(component, directory_flags, dir_fd=parent_fd)
                child_stat = os.fstat(child_fd)
                if not stat.S_ISDIR(child_stat.st_mode):
                    os.close(child_fd)
                    raise OSError(f"target parent is not a directory: {component}")
                if enforce_root_tree and (
                    child_stat.st_uid != 0 or child_stat.st_mode & 0o022
                ):
                    os.close(child_fd)
                    raise PermissionError(
                        f"root executor refuses non-root-controlled parent directory: {component}"
                    )
                os.close(parent_fd)
                parent_fd = child_fd

            # Refuse a symlink, directory, device or FIFO as the final target.
            # A missing target is fine; replacement below is atomic and never
            # follows a final symlink even if the name changes after this check.
            try:
                old_stat = os.stat(filename, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                old_stat = None
            if old_stat is not None and not stat.S_ISREG(old_stat.st_mode):
                raise OSError("target exists but is not a regular file")

            # Write a private temporary file in the exact target directory, fsync
            # its contents, then rename by dirfd. This avoids truncating the target
            # before the new content is complete and never writes through hard links.
            temp_name = f".kaia-write-{uuid.uuid4().hex}.tmp"
            temp_fd = os.open(temp_name, file_flags, 0o600, dir_fd=parent_fd)
            try:
                payload = content.encode("utf-8")
                offset = 0
                while offset < len(payload):
                    written = os.write(temp_fd, payload[offset:])
                    if written <= 0:
                        raise OSError("short write while preparing replacement")
                    offset += written
                os.fsync(temp_fd)
            finally:
                os.close(temp_fd)

            # If the destination changed to a symlink or non-regular entry while
            # content was being written, abort rather than silently replacing it.
            try:
                latest_stat = os.stat(filename, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                latest_stat = None
            if latest_stat is not None and not stat.S_ISREG(latest_stat.st_mode):
                raise OSError("target changed to a non-regular file during write")

            os.replace(
                temp_name, filename,
                src_dir_fd=parent_fd, dst_dir_fd=parent_fd,
            )
            temp_name = None
            try:
                os.fsync(parent_fd)
            except OSError as e:
                # Rename already succeeded. Report the completed write accurately,
                # while making uncertain directory-entry durability visible.
                logger.warning("Workspace write committed but directory fsync failed for %s: %s", requested_abs, e)
            return True, f"File {requested_abs} written successfully.", ""
        except (OSError, ValueError, TypeError) as e:
            if isinstance(e, OSError) and e.errno in (errno.ELOOP, errno.ENOTDIR):
                return False, "", f"Path modification violation: symlinked or non-directory path component rejected: {e}"
            return False, "", f"Failed to write file safely: {e}"
        finally:
            if temp_name is not None and parent_fd is not None:
                try:
                    os.unlink(temp_name, dir_fd=parent_fd)
                except OSError:
                    pass
            if parent_fd is not None:
                os.close(parent_fd)
            if root_fd is not None:
                os.close(root_fd)

    @staticmethod
    def execute_script(script_name: str, effective_level: str = None) -> tuple:
        """Runs an allowlisted script inside an isolated sandbox matching the effective lattice level."""
        # Defence in depth. The Policy Gate already checks SCRIPT_ALLOWLIST, but
        # tests/test_negative_security.py::test_executor_allowlist_enforced_directly
        # establishes that the executor must also enforce its own allowlist when
        # called without the gate. execute_service_control did; this did not.
        if script_name not in config.SCRIPT_ALLOWLIST:
            return False, "", f"Script '{script_name}' is not in the allowlist for execution."

        # os.path.join("~", name) silently discards the "~" when name is absolute,
        # and "../" components escape the home directory, so a bare join is not a
        # containment boundary. Require a plain filename.
        if os.sep in script_name or (os.altsep and os.altsep in script_name) \
                or script_name in (".", "..") or script_name.startswith("~"):
            return False, "", f"Script name '{script_name}' must be a bare filename, not a path."

        home = os.path.realpath(os.path.expanduser("~"))
        script_path = os.path.realpath(os.path.join(home, script_name))
        if os.path.dirname(script_path) != home:
            return False, "", f"Script path escapes the home directory: {script_path}"
        if not os.path.exists(script_path):
            hidden = " (the installed gate sees no home directories, see docs/OPERATIONS.md)" if not os.listdir(home) else ""
            return False, "", f"Script not found at: {script_path}{hidden}"
        
        workspace_abs = os.path.abspath(config.WORKSPACE_DIR)

        # Resolve level if not explicitly provided
        if not effective_level:
            try:
                g_idx = config.LATTICE_LEVELS.index(config.GLOBAL_LATTICE_LEVEL)
                w_idx = config.LATTICE_LEVELS.index(config.WORKSPACE_LATTICE_LEVEL)
                effective_idx = max(g_idx, w_idx)
                effective_level = config.LATTICE_LEVELS[effective_idx]
            except Exception:
                effective_level = "bwrap"

        # Construct basic command according to the selected tier
        if effective_level == "none":
            cmd = [script_path]
            
        elif effective_level == "namespace":
            cmd = [SYSTEM_BINARIES["unshare"], "--user", "--map-root-user", "--fork", "--pid", "--mount-proc", "--uts", "--ipc", "--net", script_path]
            
        elif effective_level == "sandbox-exec":
            cmd = [
                SYSTEM_BINARIES["bwrap"],
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64",
                "--symlink", "usr/sbin", "/sbin",
                "--dir", "/tmp",
                "--proc", "/proc",
                "--dev", "/dev",
                "--unshare-all",
                "--bind", workspace_abs, workspace_abs,
                "--bind", "/dev/null", os.path.join(workspace_abs, ".env"),
                "--tmpfs", os.path.join(workspace_abs, "storage"),
                "--ro-bind", script_path, "/tmp/run_script.sh",
                "--",
                "/tmp/run_script.sh"
            ]
            
        elif effective_level in ["bwrap", "auto"]:
            cmd = [
                SYSTEM_BINARIES["bwrap"],
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64",
                "--symlink", "usr/sbin", "/sbin",
                "--dir", "/tmp",
                "--dir", "/run",
                "--proc", "/proc",
                "--dev", "/dev",
                "--unshare-all",
                "--new-session",
                "--die-with-parent",
                "--bind", workspace_abs, workspace_abs,
                "--bind", "/dev/null", os.path.join(workspace_abs, ".env"),
                "--bind", "/dev/null", os.path.join(workspace_abs, "logs", "kaia.log"),
                "--tmpfs", os.path.join(workspace_abs, "storage"),
                "--ro-bind", script_path, "/tmp/run_script.sh",
                "--",
                "/tmp/run_script.sh"
            ]
            
        elif effective_level == "systemd-nspawn":
            machine_dir = "/var/lib/machines/kaia"
            if os.path.exists(machine_dir):
                sudo_prefix = [] if os.geteuid() == 0 else [SYSTEM_BINARIES["sudo"]]
                cmd = sudo_prefix + [
                    SYSTEM_BINARIES["systemd-nspawn"], "-D", machine_dir,
                    "--private-users=pick", f"--bind-ro={script_path}:/tmp/run_script.sh",
                    SYSTEM_BINARIES["bash"], "/tmp/run_script.sh",
                ]
            else:
                logger.warning("systemd-nspawn machine directory not found at /var/lib/machines/kaia. Falling back to bwrap.")
                cmd = [
                    SYSTEM_BINARIES["bwrap"],
                    "--ro-bind", "/usr", "/usr",
                    "--symlink", "usr/bin", "/bin",
                    "--symlink", "usr/lib", "/lib",
                    "--symlink", "usr/lib64", "/lib64",
                    "--symlink", "usr/sbin", "/sbin",
                    "--dir", "/tmp",
                    "--dir", "/run",
                    "--proc", "/proc",
                    "--dev", "/dev",
                    "--unshare-all",
                    "--new-session",
                    "--die-with-parent",
                    "--bind", workspace_abs, workspace_abs,
                    "--bind", "/dev/null", os.path.join(workspace_abs, ".env"),
                    "--bind", "/dev/null", os.path.join(workspace_abs, "logs", "kaia.log"),
                    "--tmpfs", os.path.join(workspace_abs, "storage"),
                    "--ro-bind", script_path, "/tmp/run_script.sh",
                    "--",
                    "/tmp/run_script.sh"
                ]
                
        else: # gvisor, firecracker fallbacks
            logger.warning(f"Containment primitive '{effective_level}' not fully installed on host. Falling back to bwrap.")
            cmd = [
                SYSTEM_BINARIES["bwrap"],
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64",
                "--symlink", "usr/sbin", "/sbin",
                "--dir", "/tmp",
                "--dir", "/run",
                "--proc", "/proc",
                "--dev", "/dev",
                "--unshare-all",
                "--new-session",
                "--die-with-parent",
                "--bind", workspace_abs, workspace_abs,
                "--bind", "/dev/null", os.path.join(workspace_abs, ".env"),
                "--bind", "/dev/null", os.path.join(workspace_abs, "logs", "kaia.log"),
                "--tmpfs", os.path.join(workspace_abs, "storage"),
                "--ro-bind", script_path, "/tmp/run_script.sh",
                "--",
                "/tmp/run_script.sh"
            ]

        # Apply cgroup resource ceilings via systemd-run scope wrapper.
        # master_plan.md §6.3 makes these mandatory for all script executions,
        # so a wrapper we cannot build is a fail-closed condition (INV-001).
        ok, cgroup_wrapper, err = HostExecutor._build_cgroup_wrapper()
        if not ok:
            return False, "", err
        cmd = cgroup_wrapper + cmd

        return HostExecutor._run_cmd(cmd)

    @staticmethod
    def _build_cgroup_wrapper() -> tuple:
        """Build a systemd-run scope wrapper appropriate to the current context.

        Returns (ok, wrapper_argv, error).

        The Policy Gate runs as a root *system* service, which has no user
        session bus. `systemd-run --user` fails there with "Failed to connect to
        user scope bus: $DBUS_SESSION_BUS_ADDRESS and $XDG_RUNTIME_DIR not
        defined", which previously broke every sandboxed script execution before
        bwrap was ever reached. Root uses a system scope; an interactive user
        with a session bus uses a user scope.

        §6.3 requires these ceilings on every script execution, so if neither
        form is available we fail closed rather than running uncontained.
        """
        systemd_run = SYSTEM_BINARIES["systemd-run"]
        if not os.path.isfile(systemd_run) or not os.access(systemd_run, os.X_OK):
            return False, [], (
                "Containment failure: systemd-run not found, so the cgroup "
                "resource ceilings required by the security policy cannot be "
                "applied. Refusing to execute uncontained."
            )

        props = [
            "-p", f"CPUQuota={config.CGROUP_CPU_QUOTA}",
            "-p", f"MemoryMax={config.CGROUP_MEMORY_MAX}",
            "-p", f"TasksMax={config.CGROUP_TASKS_MAX}",
            "-p", f"IOWeight={config.CGROUP_IO_WEIGHT}",
        ]
        base = [systemd_run, "--scope", "--collect", "--quiet"]

        if os.geteuid() == 0:
            return True, base + props, ""

        if os.environ.get("XDG_RUNTIME_DIR") or os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
            return True, [systemd_run, "--user", "--scope", "--collect", "--quiet"] + props, ""

        return False, [], (
            "Containment failure: no user session bus available and not running "
            "as root, so cgroup resource ceilings cannot be applied. Refusing to "
            "execute uncontained."
        )



    @staticmethod
    def _build_child_environment() -> dict:
        """Pass only non-secret environment needed by host utilities and user scopes."""
        try:
            account = pwd.getpwuid(os.geteuid())
            home, username = account.pw_dir, account.pw_name
        except Exception:
            home, username = "/root", "root"

        child_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": home,
            "USER": username,
            "LOGNAME": username,
            "LANG": "C.UTF-8",
            "LC_ALL": "C",
        }
        # A non-root interactive invocation may need these to reach its own
        # systemd user manager. Never forward arbitrary variables (especially
        # KAIA_CAPABILITY_TOKEN_SECRET) from the Policy Gate's environment.
        if os.geteuid() != 0:
            for name in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
                value = os.environ.get(name)
                if value:
                    child_env[name] = value
        return child_env

    @staticmethod
    def _run_cmd(cmd: list) -> tuple:
        """Run an allowlisted argv command with bounded output and a hard deadline."""
        process = None
        selector = None
        pipes = []
        try:
            if not isinstance(cmd, list) or not cmd:
                return False, "", "HostExecutor requires a non-empty argv list."
            if any(not isinstance(arg, str) or chr(0) in arg for arg in cmd):
                return False, "", "HostExecutor requires argv entries to be NUL-free strings."
            if not os.path.isabs(cmd[0]):
                return False, "", (
                    f"HostExecutor requires an absolute executable path; rejected: {cmd[0]!r}"
                )
            if cmd[0] not in ALLOWED_EXECUTABLES:
                return False, "", (
                    f"HostExecutor executable is not in the registered allowlist; rejected: {cmd[0]!r}"
                )
            # The gate reads the ruleset itself every 10 s to publish it: 8,640
            # identical INFO lines a day in the journal and in kaia.log, which
            # rotated real events out. Requested reads are in the audit ledger.
            routine_read = cmd[-3:] == [SYSTEM_BINARIES["nft"], "list", "ruleset"]
            logger.log(logging.DEBUG if routine_read else logging.INFO,
                       "HostExecutor running: %s", " ".join(cmd))
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                shell=False,
                close_fds=True,
                start_new_session=True,
                env=HostExecutor._build_child_environment(),
            )
            captured = {"stdout": bytearray(), "stderr": bytearray()}
            total_captured = 0
            output_exceeded = False
            timed_out = False
            deadline = time.monotonic() + config.TIMEOUT_SECONDS
            selector = selectors.DefaultSelector()
            for stream_name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
                pipes.append(pipe)
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, stream_name)

            def terminate_process_group():
                # start_new_session gives the subprocess its own process group;
                # kill descendants too, so inherited stdout/stderr pipes cannot
                # remain open after the command exceeds its budget.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    try:
                        process.kill()
                    except OSError:
                        pass
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                    except OSError:
                        pass
                    try:
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        logger.error("HostExecutor child process did not exit after kill")

            # Read both streams concurrently with non-blocking descriptors. Once
            # the combined capture budget is reached, read at most one extra byte
            # to distinguish an exact-fit output from an overflow, then kill the
            # process group instead of buffering the remaining output.
            while selector.get_map() or process.poll() is None:
                remaining_time = deadline - time.monotonic()
                if remaining_time <= 0:
                    timed_out = True
                    break
                events = selector.select(min(remaining_time, 0.1))
                for key, _ in events:
                    stream_name = key.data
                    remaining_bytes = MAX_SUBPROCESS_OUTPUT_BYTES - total_captured
                    read_size = min(
                        SUBPROCESS_READ_CHUNK_BYTES,
                        max(1, remaining_bytes + 1),
                    )
                    try:
                        chunk = os.read(key.fileobj.fileno(), read_size)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    if len(chunk) > remaining_bytes:
                        if remaining_bytes > 0:
                            captured[stream_name].extend(chunk[:remaining_bytes])
                            total_captured += remaining_bytes
                        output_exceeded = True
                        break
                    captured[stream_name].extend(chunk)
                    total_captured += len(chunk)
                if output_exceeded:
                    break

            if timed_out or output_exceeded:
                terminate_process_group()
            else:
                process.wait()

            if timed_out:
                return False, "", f"Command timed out after {config.TIMEOUT_SECONDS}s."
            stdout_text = captured["stdout"].decode("utf-8", errors="replace").strip()
            stderr_text = captured["stderr"].decode("utf-8", errors="replace").strip()
            if output_exceeded:
                return (
                    False,
                    stdout_text,
                    f"Command output exceeded the {MAX_SUBPROCESS_OUTPUT_BYTES}-byte combined "
                    "capture limit; process group was terminated.",
                )
            return process.returncode == 0, stdout_text, stderr_text
        except FileNotFoundError as e:
            return False, "", f"Command executable not found: {e}"
        except subprocess.TimeoutExpired:
            return False, "", f"Command timed out after {config.TIMEOUT_SECONDS}s."
        except Exception as e:
            return False, "", str(e)
        finally:
            if selector is not None:
                try:
                    selector.close()
                except Exception:
                    pass
            for pipe in pipes:
                try:
                    pipe.close()
                except Exception:
                    pass
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    try:
                        process.kill()
                    except OSError:
                        pass
                try:
                    process.wait(timeout=1.0)
                except Exception:
                    pass
