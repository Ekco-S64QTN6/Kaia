# Operations

Running, deploying and recovering Kaia on a host. What remains to verify on the target host is in [ROADMAP.md](ROADMAP.md); the step-by-step acceptance tests are in [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md).

## Before editing Kaia's own source

**Stop the Policy Gate before editing the tree the service runs from.** A separate
source checkout can be edited and tested while the deployed copy runs.

`security/tamper_detection.py` hashes the protected files at startup and re-checks
them every 30 seconds. Changing a file marked **Lockdown** below can trigger
`kaia-lockdown.service`, which flushes nftables and drops **all** traffic on the host.

```bash
sudo systemctl stop kaia-policy-gate
sudo scripts/install_services.sh
# Review the deployed changes before trusting them.
sudo /opt/kaia/scripts/kaia-baseline.sh
sudo systemctl start kaia-policy-gate
```

The installer enables the service for boot. If the baseline step fails, keep the gate
stopped and disable it before rebooting. Restarting the gate does not update the trusted baseline.

## Tamper-protected files

Modifying any of these trips the detector:

| File | Consequence |
|---|---|
| Workspace `.env` when present, installed `/etc/kaia/secret.env` | **Lockdown** |
| `core/config.py` | **Lockdown** |
| **every** `security/*.py` | **Lockdown** — discovered by glob, so new modules are covered automatically |
| `scripts/kaia-{lockdown,unlock,baseline,rotate-ledger}.sh`, `scripts/install_services.sh` | **Lockdown** |
| Installed `kaia-{policy-gate,lockdown,restore-blocks}.service` | **Lockdown** |
| `kaia_dashboard.py`, `main.py`, `core/{kaia_cli,utils,web_bridge,gate_client,operator_commands,database_utils}.py` | Critical alert + audit event, no lockdown |
| `scripts/kaia_restore_blocks.py`, `scripts/kaia_reset_history.py` | Critical alert + audit event, no lockdown |
| `scripts/install_{canaries,decoys}.py`, `scripts/kaia-deploy-verify.sh` | Critical alert + audit event, no lockdown |
| Health, package verification, vulnerability and AUR check scripts, installed services and timers | Critical alert + audit event, no lockdown |
| A file that would be imported in place of one of the gate's own modules | `import_shadowed`: critical alert, no lockdown |

At runtime, a missing file, unexpected file type or hash mismatch triggers the listed
response immediately. For temporary resource, I/O or SQLite lock errors the detector
retries once, then reports `tamper_unverifiable` and degraded health. Three consecutive
failed passes for the same path trigger the listed response. A successful check resets
the counter. Monitor-only mode and the lockdown rate limit still apply.

## Privilege watch (alert only)

`security/privilege_watch.py` runs inside the same 30 s tamper loop and watches the
files that *grant* privilege on the host:

| Path | Logged as **critical** when |
|---|---|
| `/etc/sudoers`, every file in `/etc/sudoers.d/` | an added rule contains `NOPASSWD:` or `!authenticate`, or includes a file from elsewhere. `#1001 ALL=…` is a rule for a user number, not a comment |
| `/etc/passwd` | a non-root account with uid 0 (also written `00`) or without a password appears |
| `/etc/group` | `root`, `wheel`, `sudo`, `admin` or another group that amounts to root (`docker`, `disk`, …) gains members |
| `/etc/ld.so.preload` | it appears or gains a non-comment line |

Any other change to those files is logged as an ordinary change. **Nothing here ever
locks the host down or blocks startup**: pacman adds system users and you edit sudo
rules, so these files change legitimately. Each change is reported once: a journal line
listing the lines added and removed, plus a `privilege_config_changed` /
`privilege_config_critical` security event (disposition `observed`) that the HUD's
event feed shows with the file path.

The last-seen state lives in `$STATE_DIR/privilege_watch.json` (root, mode 0600), so an
edit made while the gate was stopped or the host was off is reported at the next start,
marked "while Kaia was not running". Files in `sudoers.d` whose names contain `.` or
end in `~` are skipped because sudo itself ignores them (that includes visudo's temporary
files). Turn the watch off with `KAIA_PRIVILEGE_WATCH=0`.

Read recent alerts: `journalctl -u kaia-policy-gate | grep -i "privilege config"`.

## Privilege gains (eBPF, alert only)

A kprobe on `commit_creds()` sees every credential change the kernel installs and
reports only gains of root (old euid non-zero, new uid or euid 0):

| Event | Meaning |
|---|---|
| `privilege_setuid_exec` | a set-user-ID root binary in `/usr/{bin,lib,sbin,libexec}` was executed: sudo, su, pkexec, fusermount3. Recorded, not alerted. |
| `privilege_setuid_exec_unusual` | a set-user-ID root exec from anywhere else, or by a relative or odd path. Warning. |
| `privilege_escalation_unexpected` | a gain **outside execve** by a task that held root in none of uid/euid/suid. Without `CAP_SETUID` that is impossible through setuid(); it is the shape of a kernel privilege escalation. Logged CRITICAL. |

None of them blocks or locks anything (axiom 5). The HUD's FIM / PRIV count and the
curses pane show only the last two kinds, from the last 24 hours. Rows of the old type
`privilege_escalation` (before 2026-11-09) were `setuid()` syscall attempts, privilege
drops included, and are ignored. Not seen: credentials overwritten in place without
`commit_creds()`, and capability-only gains.

## What starts by itself (alert only)

`security/persistence_watch.py` looks every minute at the places from which something is started
without anybody asking: systemd units, drop-ins, generators and timers, udev rules, shell profiles,
cron, PAM, polkit, D-Bus policy, autostart entries, module and library options, initramfs, kernel and
pacman hooks, and the programs in `/usr/local/bin` and `/usr/local/sbin`. It keeps a fingerprint of each and reports a change once:

| Event | Level | Meaning |
|---|---|---|
| `persistence_suspicious` | critical | what is new downloads and runs something, hides something, opens a shell to elsewhere, or changes how Kaia's own units run |
| `program_shadowed` | high | a program in `/usr/local` has the name of a system one and is found first |
| `persistence_changed` | medium | anything else new, changed or gone, with the new lines |
| `persistence_packaged` | info | the file belongs to a pacman package |

A change made while the gate was stopped is reported at the next start. The gate sees no home
directories, so `kaia-notify` watches the owner's: autostart, user units, shell start-up files, SSH
keys and configuration, and the configuration of paru and makepkg. It shows a change on the desktop and in
`journalctl --user -u kaia-notify`. `KAIA_NOTIFY_HOME=0` turns that off.

## What hides (alert only)

`security/kernel_watch.py` compares what the kernel says in one place with what it says in another:
programs that answer to their number and are missing from `/proc` (recent ones every minute, all
numbers once an hour), mounts over `/proc/<pid>`, modules in only one of the two module lists, a
kernel taint no loaded module explains, and objects pinned under `/sys/fs/bpf`. The names used by
the AUR rootkit of June 2026 are `rootkit_trace` (critical).

A kernel that is fully taken over can lie in both places. This finds the rootkits that hide from
one list, which is most of the published ones.

## Before building an AUR package

An AUR recipe is a program written by a stranger that runs as you, and its install script runs as
root. In June 2026 hundreds of abandoned packages were taken over and changed to fetch a rootkit.
`kaia_aur_check.py` reads the recipe, the install script and the helper files, asks the AUR who
maintains the package, and stops when it has changed hands since you last built it.

```bash
cd ~/.cache/paru/clone/some-package && /opt/kaia/scripts/kaia_aur_check.py   # one recipe
/opt/kaia/scripts/kaia_aur_check.py --installed                              # those already installed
```

Exit 0: build it. Exit 1: read what is printed first. Exit 2: it could not look. To have paru ask
before every build, put this in `~/.config/paru/paru.conf` (paru builds only on 0):

```ini
Include = /etc/paru.conf
[bin]
PreBuildCommand = /opt/kaia/scripts/kaia_aur_check.py
```

`--accept` lets exactly this recipe pass; any change to it is checked again. The question to the AUR
names the package; `--offline` leaves it out. This is a reader, not a guarantee: a recipe can fetch a
source that is bad in itself.

## Outbound TCP observations

The eBPF probes read the requested destination at entry to
[`tcp_v4_connect`](https://github.com/torvalds/linux/blob/v6.18/net/ipv4/tcp_ipv4.c#L209-L241)
and `tcp_v6_connect`. The event records an attempt. A successful handshake requires separate
evidence. The baseline learns pairs of program and port and skips loopback. The program is the
file that runs, not the name a thread gave itself. UDP is outside these probes' coverage.

## Program starts

`sched_process_exec` reports a program after the kernel has started it, with its parent. A name
that a shell tried and did not find is not reported. Executables outside the package directories
that were never seen before are `exec_first_seen` or `exec_unusual_location`. The second is high and
is given once a day for each folder directly below `/tmp` or `/var/tmp`; further new programs from
that folder are `exec_unusual_more`, low, and still in the event history. So a program dropped into a
folder that already raised an alarm today is recorded without a new one: when an alarm names a folder
you do not know, look at the whole folder. A program without a file (`memfd_create`, or deleted before it ran) is `exec_fileless`, high, at every new name.

The same probes report a kernel module being loaded, a BPF program being loaded, the first use of
io_uring by a program (it can read and connect without the system calls other probes watch) and a new
listening port. The first week is learning; after that only what is new is an event.

When the shape of what is learned changes, `exec_baseline.json`, `conn_baseline.json`,
`delete_rate_baseline.json` and `kernel_baseline.json` start again: seven days of learning, during which nothing is reported as first seen.

## Desktop notifications

`kaia-notify.service` is a systemd **user** unit. It starts with the desktop session of every member
of group `kaiacord` and shows critical events at once, high events gathered by the hour, a control
that failed or works again (after two minutes, so that a deployment is quiet), a daily check that
failed, a change to what starts by itself in the home directory, and one line a day
after noon. It reads the event database, control health and the state of Kaia's units, and opens no
network connection.

```bash
systemctl --user status kaia-notify.service
python3 -I /opt/kaia/scripts/kaia_notify.py --test      # what one looks like
systemctl --user edit kaia-notify.service               # Environment=KAIA_NOTIFY_DAILY=0 or KAIA_NOTIFY_HIGH=0
```

What has been shown is kept in `~/.local/state/kaia/notify.json`. Without a desktop the critical
events wait and are shown at the next login.

## Network tripwires

See [LAN_SENSOR.md](LAN_SENSOR.md).

## Installed-content attestation (alert only)

Every 6 hours the gate re-checks the files that grant or exercise privilege against what
pacman recorded when it installed them (`/var/lib/pacman/local/*/mtree`): every
set-user/group-ID file, PAM modules, the dynamic loader, libc, libpam, NSS, the executor's
binaries and the interpreter. It also lists set-user/group-ID files under `/usr` that no
package owns. Findings are recorded once each, as `package_file_altered` or
`privileged_file_unowned` (CRITICAL) or `package_file_unverifiable`, and never trigger a
response. Runs wait while pacman holds `db.lck`. A lock still there after 30 minutes (a killed pacman leaves it behind) turns the control `degraded`: remove the stale lock if no pacman is running. A mode or owner set by a package's own
`/usr/lib/tmpfiles.d` rule is accepted; one from `/etc/tmpfiles.d` is reported.

Also compared: symbolic links among those files, the units, udev rules and hooks that packages bring,
and files in those vendor folders that no package owns (`startup_file_unowned`). A file capability
that amounts to root is reported when it was set after the package was installed: pacman does not
record capabilities, but the file's change time tells.

On demand: `sudo /opt/kaia/scripts/kaia_package_attest.py` (exit 1 on any alteration). Daily, `kaia-package-verify.timer` runs the stronger check as an unprivileged dynamic user: each cached package archive's signature is verified with `gpgv` against pacman's keyring, and the critical files are compared with the signed archive's copies, so a file and its local record rewritten together are still caught (`differs_from_signed_package`, `record_differs_from_signed_package`). Packages whose archive is no longer cached are listed, not failed. A failure fails the unit, which the health check reports. The gate runs without `CAP_DAC_OVERRIDE`, so it cannot read execute-only files such as `/usr/lib/dbus-daemon-launch-helper` (mode 4110) and reports them `unverifiable`; the on-demand run as full root verifies them.
`pacman -Qkk <pkg>` is the independent cross-check. The local database is not signed, so
an attacker with root can rewrite a record together with the file; this catches everything
short of that.

## Secret-exposure check (alert only)

Every 6 hours the gate scans `$STATE_DIR`, its logs and its deployed tree for the live
capability-token signing secret and for common credential formats (private key blocks; AWS,
GitHub, Slack, Anthropic and OpenAI tokens; a 64-hex `KAIA_CAPABILITY_TOKEN_SECRET=` line).
A hit is recorded once as `secret_exposure` with the file, line and pattern; the value
itself is never written anywhere. If the live secret is found, treat it as compromised:
rotate it (below) and remove the copy.

## Backup check

Every 6 hours the gate checks the backup mirror at `/mnt/backup_linux` (set
`KAIA_BACKUP_PATH` in the unit to change it): mounted, last written within 14 days (30 is
a failure), and sample files that have not changed since the backup are byte-identical in
it. The last-run time comes from the ctime of the mirror's `etc`, `usr` and `var`, which
`rsync -a` cannot preserve. A missing or redirected marker directory or a future
timestamp fails the check. A missing, unreadable, oversized or mismatched sample
degrades it. A backup older than 30 days stays failed even if samples also differ.
Only unchanged files count toward the comparison. A report of zero eligible files
provides freshness information alone. Running the backup (`~/backup_home.sh`)
clears a stale warning at the next check.

## Security advisories

Daily, `kaia-vuln-check.timer` matches Arch's public advisory list against the installed
packages. `journalctl -u kaia-vuln-check` lists every affected package, most severe first.
The unit fails, and the health check shows it, only when a High or Critical advisory has a
fix this host has not installed: run `sudo pacman -Syu`. On demand:
`/opt/kaia/scripts/kaia_vuln_check.py`.

## Control health

Each control reports what it is actually doing, and the gate publishes that every
10 s to `$STATE_DIR/control_health.json` (mode 0640, group `kaiacord`):

| State | Meaning |
|---|---|
| `active` | working as designed |
| `degraded` | running with less coverage than designed; the detail says what |
| `off` | not provisioned on this host, deliberately (decoy listeners, YARA with no rules) |
| `failed` | meant to run and not running, or never reported its state |
| `stale` | stopped sending heartbeats: its thread died or hung |

The HUD shows one dot per control under the gate strip (hover for the detail), and the
curses pane one summary line. A `failed` or `stale` control, or a file that has stopped
being refreshed, moves the posture to `AnomalyDetected`; `degraded` and `off` do not,
because they are standing conditions of a host, not events.

`kaia-health-check.timer` runs `scripts/kaia_health_check.py` every 5 minutes as an
unprivileged dynamic user, outside the gate. It reads the file and the state of
Kaia's services and timers (`security/unit_health.py`), and logs a summary plus one line per
problem. Exit 1 (degraded) is a warning; exit 2 (failed, stale, the gate down or hung,
or `kaia-restore-blocks` failed) fails the unit, so it appears in `systemctl --failed`.
It never changes anything.

```bash
/opt/kaia/scripts/kaia_health_check.py            # now, by hand (any kaiacord member)
journalctl -u kaia-health-check -n 20             # recent runs
```

When fanotify is unavailable because the gate lacks `CAP_SYS_ADMIN`, the gate
reports `fim` as off and uses the workspace script sentinel. The sentinel also
checks the destination of a rename. With fanotify enabled, a queue overflow
records `fim_queue_overflow` and leaves health degraded for that gate session.
Review changes around the event. Restarting the monitor cannot recover lost
events. A failed reader reports failed health immediately. YARA health tracks
the loaded rule set independently of whether fanotify is provisioned.

## Deployment model

The installer leaves personal context, local books, environment overrides, logs
and local tool directories out of the source copy. It keeps the deployed
`logs/` directory and previously copied private directories accessible only
to root. Check older installations for copies that need to be archived or
removed. Tightening permissions cannot undo prior access. Use the journal
for service logs from an authorized operator account.

One command deploys this checkout and runs the host acceptance checks (install, trusted
baseline, gate start, privilege-gain probe both ways, control health, decoy coverage,
attestation): `sudo scripts/kaia-deploy-verify.sh`. If the baseline cannot be recorded it
disables the gate rather than leave it enabled against a stale baseline. The log goes to
`/var/log/kaia/deploy-<time>.log` (group `kaiacord`).

**Develop in a checkout; run from `/opt/kaia`.**

The daemon runs as root — it manipulates nftables, restarts units and binds raw
sockets. Running it directly out of a checkout under `$HOME` therefore means root
executing code any unprivileged process can rewrite, which is a privilege-escalation
path that tamper detection can *report* but not *prevent*.

```bash
sudo scripts/install_services.sh
```

That deploys a root-owned copy below `/opt` (default `/opt/kaia`; 0644 files, 0755
dirs, root:root), provisions the configured state directory (default `/var/lib/kaia`;
custom paths must be below `/var/lib`, `/srv`, or `/mnt`), migrates existing runtime
data, and installs the units. The installer rejects destinations that overlap the
source checkout or each other. It validates the signing secret before
changing files and stops an active Policy Gate before syncing monitored code. The
installer enables but does **not start** the gate automatically. It rejects
unexpected symlinks before root ownership normalization, allowing only the tracked
`static/dashboard -> ../core/web/static` link while it resolves within the tree.
Review the deployed
diff, write the trusted baseline, then start it:

    sudo /opt/kaia/scripts/kaia-baseline.sh
    sudo systemctl start kaia-policy-gate.service

The checkout is the source; `/opt/kaia` is what runs.

## Privileges

| Capability | Status | Why |
|---|---|---|
| `CAP_NET_ADMIN` | granted | nftables rules for IP blocking |
| `CAP_NET_RAW` | granted | `AF_PACKET` sockets for passive discovery |
| `CAP_DAC_OVERRIDE` | **dropped** | Bypasses *all* file permission checks. Only ever needed to read a `0600 .env` owned by an unprivileged user; the secret now comes from root-owned `/etc/kaia/secret.env`. |
| `CAP_SYS_ADMIN` | Dropped in the last recorded host configuration | The 2026-09-08 host review recorded fanotify `EINVAL` and absent BCC. This is a host-specific observation, not proof that the current source lacks those features; rerun the probe on the deployed kernel before changing service capabilities. |

To re-enable mount-wide FIM, check whether this kernel will accept a mount mark:

```bash
sudo python3 scripts/fanotify_probe.py /opt/kaia
```

If any mask tier reports `OK`, add `CAP_SYS_ADMIN` back to **both** the
`CapabilityBoundingSet` and `AmbientCapabilities` lines in
`scripts/kaia-policy-gate.service` and reinstall.


## Capability-token trust and rotation

Capability tokens are bearer credentials used by the Policy Gate to prove that a request
was signed by a process holding Kaia's shared signing secret. A token is not a substitute
for the Policy Gate's other checks: the request still has to pass the action's Pydantic
schema, the global/workspace permission intersection where applicable, and the executor's
own scope and allowlists.

### Who issues and verifies tokens

The terminal dashboard and Web Bridge share `core/operator_commands.py`. Both use
`generate_capability_token` from `security/policy_gate.py` to issue a 15-second token
for each firewall change, rule addition, service restart or emergency lockdown.
The terminal dashboard asks for confirmation before issuing a lockdown token.
The conversational CLI asks before signing an intent and uses the helper's default
3,600-second lifetime.

The gate only allows a restart when systemd reports a loaded unit that is
`inactive/dead` or `failed/failed`. A failed probe, a missing unit or a transition
in progress cannot authorize a restart.

All three clients use `core/gate_client.py`. They can try the private fallback socket
if the primary connection fails. Once transmission begins, a timeout or unreadable
reply leaves the outcome unknown. Check the ledger and the current host state before
retrying a change.

The token is a JSON string containing:

| Field | Meaning in the current implementation |
|:--|:--|
| `capability` | The capability being requested (for example, `block_ip`) |
| `target` | The exact target, or `*` where a wildcard scope is deliberately used |
| `issued_at` | UTC timestamp written by the generator |
| `expires` | UTC expiration timestamp |
| `issued_by` | The literal label `operator`; it is not independently authenticated |
| `signature` | Hex HMAC-SHA256 over the other token fields serialized as sorted-key JSON |

The Policy Gate recomputes the HMAC with the same secret and compares it in constant time.
It then checks the required capability, the exact target or wildcard target, and the
expiration. Successful token verification does not bypass the request schema, policy
lattice or executor validation.

### Trust boundary and known limitations

`KAIA_CAPABILITY_TOKEN_SECRET` is the authorization signing root. Any process or person
that can read it can create signatures for token-gated capabilities and targets; the
code does not provide a separate signing service or per-issuer key. The Gate's remaining
policy and executor checks still apply, but exposure of this key is an authorization
root compromise.

The Web Bridge binds to loopback and checks the Host authority and, when supplied, the
Origin. These are locality and browser-origin protections, not user authentication, and
Origin is optional. Since 2026-11-14 the command route (`/api/command`) also requires
the per-start session key in an `X-Kaia-Session` header: `./kaia-hud` generates it and
passes it to the bridge and to its window through the environment
(`KAIA_HUD_SESSION_KEY`), and the window gives it to the page in the URL fragment.
`kaia_dashboard.py --web` prints the URL including the key; open exactly that URL. A
process that cannot read the launcher's environment (another user, a sandboxed tool)
can no longer issue commands. A process running as the same user still can: it can read
the signing secret too. The read routes (snapshot, WebSocket telemetry) are not keyed.
Do not expose the HUD port through a LAN bind, reverse proxy or tunnel: the key is not a
substitute for transport security.

Tokens are bearer values. The verifier now requires both timestamps to be
timezone-aware ISO-8601 values, rejects an `issued_at` later than the verifier clock,
requires `expires` to be later than `issued_at`, rejects expired tokens, and enforces a
maximum signed lifetime of 3,600 seconds. The generator rejects negative, non-integer,
and over-one-hour durations; a zero-second token can still be generated for negative
tests, but verification rejects its non-positive lifetime. The `issued_by` field remains
an informational literal and is not authenticated.

The Policy Gate now consumes every token-bearing command exactly once. It records a
SHA-256 fingerprint of the verified HMAC signature, the signed expiry and the consumption
time in the `consumed_capability_tokens` table in the configured security SQLite database.
The raw token and raw signature are never stored in this registry. Because restoring an
older database backup can roll back the registry, rotate the capability-token signing key
before restarting token-authorized services after such a restore; otherwise credentials
consumed after the backup could become reusable. A SQLite
`BEGIN IMMEDIATE` transaction plus the fingerprint primary key serializes concurrent
consumers across worker threads and processes; the record survives Policy Gate restarts.
Database errors fail closed and deny the action.

Consumed fingerprints are intentionally retained even after token expiry. Removing them
based only on wall-clock time could make a used token usable again after a clock rollback.
The table grows with successful token-bearing commands and is not automatically
purged; operators should include it in the existing security-database backup and capacity
monitoring. After rotating the signing key and confirming that token issuers and the
Policy Gate both use the new key, an operator may archive or clear fingerprints created
under the old key as a separate maintenance action. This is one-time use of a signed bearer
credential, not user authentication: `issued_by` remains informational and an authorized
signer can still mint a new token.

### Secret custody

For a system install, the Policy Gate systemd unit reads
`EnvironmentFile=/etc/kaia/secret.env`. `scripts/install_services.sh` reads only the
`KAIA_CAPABILITY_TOKEN_SECRET` assignment from the private checkout `.env`, requires
exactly 64 hexadecimal characters (32 random bytes), rejects the historically leaked
value, then writes `/etc/kaia/secret.env` as a root-owned mode-`0600` file under the
mode-`0700` `/etc/kaia` directory. The deployed code tree does not contain the checkout
`.env`. In development, `core/config.py` loads the checkout `.env`; the launcher
`scripts/activate_kaia_env.sh` sources it before starting the dashboard.

Keep `.env` out of Git (it is ignored), restrict it to the operator account (for example,
`chmod 600 .env`), and never place the secret or complete token strings in prompts,
tickets, screenshots, logs or source control. Do not copy the signing secret into the LLM
planner: the planner proposes structured intents and is not an authorization issuer.

### Rotating the signing secret

There is no dedicated key-rotation command. For a system install, use the installer so
the Gate's EnvironmentFile and the checkout configuration are updated from the same key:

1. Stop the running dashboard/Web Bridge process and the Policy Gate:
   `sudo systemctl stop kaia-policy-gate.service`.
2. Generate a new key with `openssl rand -hex 32`. Replace the
   `KAIA_CAPABILITY_TOKEN_SECRET` assignment in the private checkout `.env` with that
   value, and set `.env` to mode `0600`.
3. From the checkout, run `sudo scripts/install_services.sh`. It validates the new key,
   redeploys the reviewed source and rewrites `/etc/kaia/secret.env`. The installer
   deliberately leaves the Policy Gate stopped.
4. Review the installed tree, then record the trusted baseline and start the Gate:
   `sudo /opt/kaia/scripts/kaia-baseline.sh`, followed by
   `sudo systemctl start kaia-policy-gate.service`.
5. Restart the Web Bridge/dashboard process so it reloads the same new secret. The
   checkout launcher sources `.env` at startup; an already-running Python process does
   not hot-reload its imported configuration.

A secret change makes tokens signed with the old key fail verification immediately;
in-flight requests using an old token may be denied. If compromise is suspected, stop
the Gate, preserve and review relevant audit/journal evidence, rotate the key, and
investigate the issuer and host before trusting the restarted deployment. Rotation alone
does not remove a persistent compromise from a process that can still read the key.

## State and the audit ledger

INV-008 requires the ledger to live outside the agent's working tree. It now sits in
`/var/lib/kaia/` (root:kaiacord, 0750), not `storage/security/` inside the repo where
anything running as the invoking user could rewrite the administration trail.

Running unprivileged — development, CI, the test suite — falls back to the in-repo
path automatically, so tests need no root.

Rotation is deliberately **operator-driven**, never automatic: INV-003 gives the agent
zero write/delete capability over the ledger, and tamper detection prefix-hashes it, so
a daemon rotating its own log would be indistinguishable from an intruder truncating it.

```bash
sudo systemctl stop kaia-policy-gate
sudo /opt/kaia/scripts/kaia-rotate-ledger.sh
sudo systemctl start kaia-policy-gate
```

Rotation archives the old ledger and keeps six archives by default. The replacement
starts with one compact approval per active rule, preserving the address, protocol,
port and original timestamp when available. The same parsing rules apply as at boot.
Review warnings about skipped records. More than 10,000 active rules abort rotation
before the original moves. The boot replay limit remains separate.

Rotation alone leaves the trusted code baseline unchanged. On startup the gate
records the current ledger bytes and SQLite event rows in memory. Each successful
integrity check verifies the previous prefix before extending protection to new data.
An edit or deletion of observed history raises a critical alert. This check cannot
detect changes made while the gate was stopped or before it first saw a record.

Before a host change the gate checks that it can open a single-link regular ledger.
Failure causes a denial and an `audit_ledger_unavailable` event. Emergency lockdown
and read-only diagnostics remain available. A later write can still fail, for example
when the disk fills. **The action may already have taken effect.** Check the host
state, journal and ledger before retrying. A successful append restores audit health.

The dashboards read `$STATE_DIR/firewall_state.json`, published every 10 seconds.
For an approved firewall request that exceeds the 16 KiB replay limit, the gate
records its exact rule and a digest of the redacted record in a compact entry.

## Starting history fresh

`sudo /usr/bin/python3 scripts/kaia_reset_history.py` targets the default state directory
`/var/lib/kaia` only. It archives the event database, the audit ledger and the behaviour
baselines into `/var/lib/kaia/archive/<UTC time>/` (root only) and starts
Kaia on fresh, empty history: for the move from testing to real use. Nothing is deleted, the
used-token registry is carried over, and it refuses while Kaia has active IP blocks (boot
replay rebuilds those from the ledger). The behaviour baselines restart their 7-day learning.
The script checks for blocks again after the gate stops and prepares the replacement
database and ledger before moving history. A registry copy error aborts the reset.
If a file move fails, the script tries to restore the originals. If that recovery fails,
it leaves the gate stopped and prints the archive location for manual recovery.

The records of what starts by itself (`persistence_watch.json`, `kernel_watch.json`) stay: they are
the comparison with the past, not a history.

## Block persistence

Blocks are refused for loopback, unspecified, multicast, broadcast and link-local
addresses, this host's own addresses, its gateways and its DNS resolvers: a `saddr` drop
of any of them cuts the host off. Unblocking is never restricted. If an old ledger record
blocks such an address, `kaia-restore-blocks` reports it as a failed restore at boot.

A block for an address drops what it sends and what is sent to it. A block for one port
covers that service of this host and is inbound only. The rule counts in the dashboards count
blocks, so an address is one.

To prove on the installed gate that blocking works, `sudo /opt/kaia/scripts/kaia_drill.py` has
192.0.2.1 blocked and unblocked again and checks the firewall and the ledger after each step.
That address is reserved for documentation. Both requests stay in the ledger, marked `drill`.

nftables rules are runtime-only. `kaia-restore-blocks.service` reconstructs the
currently active Kaia-managed blocks from the audit ledger before the Policy Gate
accepts new requests. Replay folds approved block_ip and unblock_ip events in
chronological order: a successful unblock is a tombstone for the earlier rule, while
a later approved re-block restores it. The newest active rules are selected after all
removals (default 500, maximum 10,000). If a replay exceeds this working set, a temporary
SQLite database tracks the remaining rules until the ledger ends. Reads are capped at 16 KiB per
record, and symlinked ledgers are rejected. Malformed or oversized records are skipped
and logged; the ledger remains append-only and its total growth needs separate monitoring.
This behavior is covered by ledger tests, but boot-time replay and the live nftables
path still need verification on the target host.

Use `unblock <ip>` for an IP-wide rule. To lift a scoped rule, match the exact
scope in `list recent blocks`, for example `unblock 203.0.113.42 udp/53`.
TCP, UDP and IP-wide rules for the same address are independent. Do not manually
delete the table during a replay test and then assume the ledger agrees: without an
approved unblock event, boot replay is expected to restore an active ledger block.

## If the network goes down unexpectedly

Run this. It is deliberately standalone — no Kaia imports, no repo dependency, no
network access — because if Kaia is what broke, nothing of Kaia's can be trusted to
fix it:

```bash
sudo ~/kaia-panic-unlock.sh
```

It stops the Policy Gate first (otherwise the 30s tamper loop just re-locks you out
on the next tick), and only if Kaia's lockdown ruleset is present (`inet kaia_lockdown`,
or a legacy `inet filter` with an output-drop policy) flushes it and restores
`nftables.service`, then ufw, then the pre-lockdown snapshot as a last resort, and
re-applies recorded blocks. It then restarts NetworkManager and verifies connectivity.
With no lockdown present it leaves the firewall alone.

A reboot also clears a lockdown — nftables rules are runtime-only and ufw re-applies
at boot — but that loses your session and tells you nothing about why it fired.

## Rehearsing a lockdown

`sudo /opt/kaia/scripts/kaia-lockdown.sh --check` asks the kernel whether it would accept the lockdown
rules, and checks that the present firewall could be saved first. It changes nothing. The drill
(`kaia_drill.py`) runs it too. With any other argument, or none, the script locks down.

## Recovering from a lockdown

`kaia-lockdown.sh` snapshots the live ruleset to `/var/lib/kaia/pre-lockdown.nft`
before flushing, plus a timestamped copy for forensics. The snapshot files are root-only; the state
directory remains `root:kaiacord` mode `0750` so lockdown does not break group-readable
operator ledgers and databases. To lift it:

```bash
sudo ./scripts/kaia-unlock.sh          # regenerates via `ufw reload` where ufw is active
sudo ./scripts/kaia-unlock.sh -s       # or replay the raw pre-lockdown snapshot
```

Release requires typing `RESTORE` at a prompt — it re-exposes a host that something
asserted was compromised, so it is never automatic. Afterwards, restart the Policy
Gate so the tamper baseline is re-established.

## Trusted integrity baseline

Tamper detection compares against an operator-recorded baseline, not against
whatever happens to be on disk when it starts. Without one, a file edited while the
daemon was stopped simply *becomes* the new baseline — and anyone who can write a
file can also restart a service, so that was a complete bypass.

```bash
sudo systemctl stop kaia-policy-gate
sudo /opt/kaia/scripts/kaia-baseline.sh  # record the reviewed deployment
sudo systemctl start kaia-policy-gate
```

Run it **only from a state you have reviewed.** Baselining a compromise makes the
compromise the reference. The script shows a diff against the previous baseline
before replacing it, and enumerates files via the detector itself so the two cannot
drift apart. It hashes into a temporary file and atomically replaces the trusted
baseline only after every protected file is successfully hashed; failure preserves
the previous baseline. The baseline is root-only, while the state directory remains
`root:kaiacord` mode `0750` for group-readable operator data.

The baseline writer fails closed when watchlist enumeration fails or a protected
path is missing, symlinked or non-regular (the intentionally absent deployed `.env`
is the only exception). The runtime loader independently opens the baseline with
`O_NOFOLLOW` and `O_CLOEXEC` through one descriptor, rejects non-regular or multiply-linked
files, and in system mode requires UID 0 with no group/world permission bits. This closes
the reader-side symlink and metadata gap even if the baseline path is replaced after it
was written. System mode refuses to start without a valid trusted baseline.
Only unprivileged development mode may bootstrap from the current disk state, where
changes made while the daemon was stopped cannot be detected. Record a baseline only after reviewing
the deployed source and deployment state; never treat bootstrap hashing as equivalent
to verification against a previously trusted baseline.

## Monitor-only mode

For tuning, or for working on the project without arming the tripwire:

```bash
KAIA_TAMPER_ENFORCE=0 python security/policy_gate.py
```

Detection and audit logging continue; lockdown is suppressed. This disables an active
security control, so it is opt-in and logged as CRITICAL at startup.

## Lockdown circuit breaker

At most **3 lockdowns per hour** (`LOCKDOWN_MAX_PER_WINDOW` / `LOCKDOWN_WINDOW_SECONDS`).
Beyond that, tampering is still detected and recorded but lockdown is suppressed, so
the host stays reachable to investigate through. Every lockdown flushes the ruleset;
an unbounded burst leaves you with no network and no firewall at the worst moment.

**Alert latching:** one modification produces one CRITICAL alert and one lockdown.
Subsequent checks log at WARNING without re-firing, and the detector re-arms when the
file returns to baseline. Without this a single event re-flushed the firewall every
30 seconds, which is precisely when an operator needs the network to investigate.
