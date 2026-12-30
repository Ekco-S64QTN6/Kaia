# Roadmap

What is still to build or verify. Updated 30 December 2026. What is implemented, and at what
evidence level, is in [master_plan.md](master_plan.md) §10.5; how to verify a deployed host is in
[DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md). Open work is tracked as GitHub issues; the
numbers below link the detail.

## First: verify the deployed host

Nothing below is worth more than this. The repository can prove what its code does; only the
installed host can prove what is running.

1. **Done 2026-11-09** ([#101](https://github.com/Ekco-S64QTN6/Kaia/issues/101)): `main` deployed, baseline
   recorded, privilege probe (both kinds), control health, timer and attestation verified on the host.
2. Verify the installed systemd unit, `ExecStart`, `WorkingDirectory`, state directory and the
   trusted integrity baseline (deployment below `/opt`, state below `/var/lib`, `/srv` or `/mnt`,
   neither overlapping the checkout).
3. Live-test **block → UFW reload → reboot restore → unblock → second reboot** (the rule must stay
   absent).
4. Confirm fanotify marks on the deployed kernel and the FIM database migration and permissions.
   eBPF loading was confirmed on 2026-11-03 (journal: probes loaded, honeypot inode watches 4 of 4).

5. Deploy the reviewed changes with a fresh trusted baseline. Run the installed
   `kaia-deploy-verify.sh`, check discovery and confirm the HUD requires its session key.
   Verify the pre-lockdown snapshot before relying on it. The November review found
   that a repeated lockdown had overwritten the old snapshot.
6. Check kernel and BCC compatibility after upgrades. Reboot into the installed kernel
   if the running kernel lacks matching headers, then verify eBPF probe coverage.
7. **Done 2026-12-29:** the December review deployed with a fresh baseline. The drill passed on the
   host (block and removal, firewall and ledger), 21 controls active and 3 off, 5 of 5 decoy files
   watched, notifications running, the network tripwire answering.
8. Deploy the 30 December changes (start-up watch, hidden things, new probes) and look at the first
   week of events: what the new watches say about a normal week decides whether a level is right.

## Remaining work from the November review

Ordered by how much each would have prevented or shortened a failure already seen on this host.

| Item | Why | What it takes |
|:--|:--|:--|
| **Alerts beyond the desktop** | Desktop notifications exist (2026-12-29). Nobody sees them while away from the machine | An optional operator-configured webhook or mail relay, sent from an unprivileged unit and never from the gate |
| **UDP in connection telemetry** | TCP is observed over IPv4 and IPv6. DNS and QUIC over UDP are invisible to the connection baseline | `udp_sendmsg` sampled per (program, port); extend the baseline key unchanged |
| **`run_script` on the deployed host** | Allowlisted scripts are looked up in the gate's home directory, which under `ProtectHome=tmpfs` is an empty tmpfs: the action cannot find any script once deployed. The Bubblewrap profile also binds the workspace (`/opt/kaia`) read-write | Decide: remove the action from the deployed lattice, or provision a root-owned `/etc/kaia/scripts/` bound read-only, with the workspace bound read-only too |
| **Daily digest** | A daily notification gives the counts (2026-12-29). There is no record a person reads of "what happened yesterday" | An unprivileged daily timer writing a short report (new first-seen executables and ports, control health changes, advisories, backup age) to the state directory and the HUD |
| **Type checking** | CI runs targeted Ruff checks for common runtime errors | Add type checking to security modules and scripts. Construct client requests through the gate schemas to catch missing fields before submission |

## Security

| Item | State | What is left |
|:--|:--|:--|
| **Control health** | Every control reports its state with heartbeats (including the event database and the audit ledger); an unprivileged timer outside the gate checks freshness and `kaia-restore-blocks` | Host verification (#101); database and threat-intel freshness |
| **Kernel telemetry** | program starts (`sched_process_exec`) and programs without a file, module and BPF loads, io_uring, listeners, TCP connect over IPv4 and IPv6, retransmit, `commit_creds` root gains, openat2, deletions, honeypot inodes; ring buffers with drop counters; kprobes attached individually (a partial load is `degraded`); a local compile check | After a kernel upgrade, control health says the probes need a reboot (#104; CO-RE not taken: decision in the changelog); not seen: in-place cred overwrites and capability-only gains; correlation of syscall attempts with outcomes |
| **Automatic blocking on a decoy read** | Decided 2026-12-29: stays off | The installed unit cannot see which address a reader is connected to, and events and control health say so. Making it work would also cut off the model API of an AI agent the owner runs. Decoy reads alert |
| **Execution-blocking FIM** | Decided 2026-11-09: not built on this host | Builds legitimately execute from /tmp and cache directories, so a blocking policy (BPF LSM `bprm_check_security`) risks making the machine unusable on any bug; `exec_unusual_location` alerts cover detection. Revisit for a server profile with a fixed workload |
| **End-to-end FIM / YARA response** | Rule generation, isolated validation and same-FD scanning exist; validation files moved out of the gate's private `/tmp` (2026-11-14) | `add rule` confirmed on the deployed host; the full event → verdict → response path, exercised on a controlled host |
| **Network discovery** | NB and NBSTAT answer records, first-level encoded names, scoped names, bounded DNS compression parsing, and rejection of fragmented/reserved-flag IPv4 frames before UDP parsing | Alternate NBNS name encodings and target-network validation |
| **Supply chain** | Completed pacman transactions are recorded; critical installed files (setuid/setgid, PAM, loader, libc, executor binaries) are attested against pacman's `mtree` every 6 h, and unowned setuid files under `/usr` are found | Attestation against signed packages in the cache (the local database is unsigned); wider scope on demand; repository and metadata changes, dependency-graph drift. AUR recipes are read before a build when the owner puts `kaia_aur_check.py` into paru's configuration |
| **Start-up watch** | Every place that starts something by itself, and `/usr/local`; homes from the notifier (2026-12-30) | `~/.config` of programs that run commands of their own (editors, terminals); browser extensions |
| **Hidden things** | Processes, modules, taint, mounts over `/proc`, pinned BPF (2026-12-30) | Programs attached without a pin need `CAP_SYS_ADMIN` to list. Comparison from outside the running kernel (a boot medium) for the case that it lies everywhere |
| **Network decoys** | Filesystem decoys are non-destructive and self-cleaning; the SSH decoy is at `/var/backups` (#124); the gate request and nftables executor each have regression coverage | Decoy listeners and their namespace (the installer does not provision them). A [tripwire on a spare computer](LAN_SENSOR.md) does the same job from outside |
| **Audit ledger growth** | Operator rotation carries active rules into the new ledger. Dashboards read the published ruleset | Monitor disk usage and the time required to verify growing event history |
| **Capability-token replay protection** | HMAC signature, scope, bounded UTC validity and durable single-use consumption; the database fails closed | Include the persistent registry in deployed-host backup, permissions and capacity verification |
| **Policy Gate IPC framing** | Length-prefixed JSON, size caps, a single read deadline and protocol-error closure, with synthetic regressions | Keep fragmented-read and truncated-frame regressions with protocol changes |
| **Host Executor executable boundary** | Only exact registered `SYSTEM_BINARIES` paths may launch; malformed argv is rejected before `Popen` | Add or change registered host executables only with security review and negative launch tests. Landlock (active on the host) could further confine sandboxed scripts underneath Bubblewrap |
| **Trusted integrity baseline** | The watchlist includes the installer helpers and timer scripts. Temporary read failures degrade health before escalation. The ledger and SQLite history checks extend their protected prefixes at runtime | Keep loader checks aligned with the baseline writer and deployed state-directory policy |

## Operator HUD

The loopback web HUD is built: telemetry waterfall and sparklines, passive-discovery radar,
capability-token widget, sentinel states, control-health strip, the Kaia codec avatar (WebGL2,
face rig) and the command console, behind a strict self-hosted CSP and loopback Host/Origin checks.

| Item | What is left |
|:--|:--|
| **Streaming command output** | Long-running diagnostics and sandboxed operations return one completed response. Needs a bounded, framed streaming protocol with cancellation, timeouts and UI back-pressure tests. |
| **Full-body avatar** | The avatar uses KaiaRX/KaiaBooth's portrait codec (six rotating portraits, head and shoulders). A full-body figure needs new art and a body rig; none exists yet. |
| **Bundled fonts** | The HUD uses system fonts; bundling the display and mono faces keeps the look identical across hosts without loosening the CSP. |
| **Browser checks** | Headless Chromium against the live state on 2026-11-09: control strip, level column, filters and the gate's eBPF waterfall render; the no-WebGL2 fallback shows the static portrait. Slow-client and 3-minute soak checks done (found and fixed head-of-line blocking; memory stable). |

## Next (Tier 5, ordered)

1. **Done 2026-11-09:** alert levels and reasons in the HUD feed, with a High+ filter.
2. **Done 2026-11-09:** daily verification against the signed package archives.
3. **Wider secrets scanning.** Kaia's own state, logs and tree are scanned (2026-11-09); extend to
   operator-configured scopes (home dotfiles, shell history) outside the gate's `ProtectHome` sandbox.
4. **Done 2026-11-09:** backup recency and sampled restorability (`backup` control).
5. **Behavioural baselines:** executables done (2026-11-09: 7-day learning, first-seen alerts).
   Outbound (process, port) pairs and per-program deletion rates done too.
6. **Threat-intel datasets:** installed-package advisories done (2026-11-09, daily). Remaining: local GeoLite2, CVE and passive-DNS stores, historical snapshots,
   optional DuckDB analysis.

## Housekeeping

- **Credential history.** The old `KAIA_CAPABILITY_TOKEN_SECRET` value remains in public Git
  history. It was rotated on 2026-09-08 and the installer rejects it; rotation is the mitigation.
- **Backup drive.** An old note mentioned pending sectors on `sdb`; re-check the device directly.
- **Unreviewed in depth on 2026-11-14:** `kaia_dashboard.py` (2,600 lines) was read for structure
  only. The monitors, the installer, `kaia_cli.py`, `database_utils.py` and the HUD JavaScript were
  read in a second pass the same day (HTML escaping in the HUD is consistent).
- **Backup age is inferred from directory ctime.** `backup_check.py` dates the last run from the
  ctime of the mirror's `etc`, `usr`, `var`; a run that changes nothing directly inside them can
  look older than it is. Have the backup script write a timestamp file and prefer it.
- **Root-owned `logs/kaia.log` in the checkout** makes an unprivileged development run of the gate
  fail at logging setup; `sudo chown` it back or delete it.
