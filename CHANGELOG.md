# Changelog

## Unreleased

### What starts by itself, and what hides, 2026-12-30

A review of every file for soft failures, next to a look at what comparable projects watch and at
the attacks of 2026: the poisoned AUR packages with their eBPF rootkit, VoidLink, Quasar Linux.

**What is new**

- **Start-up watch** (`persistence_watch`): systemd units and drop-ins, timers, udev rules, shell
  profiles, cron, PAM, polkit, D-Bus services, autostart, module options, kernel hooks, `/usr/local`.
  A change is reported once with what is new in it. Files that belong to a pacman package are only
  noted. A line that downloads and runs something, or a program in `/usr/local/bin` that stands in
  front of a system one, is a loud event. The desktop notifier watches the owner's home the same way,
  because the gate cannot see homes.
- **Hidden things** (`kernel_watch`): a process that answers but is missing from `/proc`, something
  mounted over a process, modules that one kernel list has and another does not, a kernel taint that
  no loaded module explains, and pinned BPF objects, with the names the AUR rootkit uses.
- **New kernel probes:** programs run from memory (no file at all), kernel modules being loaded, BPF
  programs being loaded by something new, first use of io_uring by a program, new listening ports, and
  `unlink` beside `unlinkat`.
- **`scripts/kaia_aur_check.py`** reads a PKGBUILD, its install script and helper files before they
  are built, and stops on the patterns of the 2026 attacks or when a package has changed hands.
  See [Operations](docs/OPERATIONS.md#before-building-an-aur-package).
- Packages: failed transactions, unsigned packages and suspicious install scripts are reported; the
  attestation also covers symbolic links, start-up files of packages, unowned files in vendor start-up
  folders, file capabilities and `/opt`.
- The host's own firewall: if its input chain stops dropping by default, that is an event.
- `gateway_address_changed`: the router's address suddenly answers from another network card.
- `kaia-lockdown.sh --check` rehearses a lockdown without changing anything, and the drill now also
  proves that a program run from memory and a new start-up file are noticed.

- **One alarm per temporary folder.** The first new program in a folder below `/tmp` or `/var/tmp` is a
  high event; the next ones from that folder within a day are `exec_unusual_more`, low. A build or a
  test run used to raise one alarm for each program in it. Loose files in `/tmp`, `/dev/shm`,
  `/run/user` and the home directories stay one alarm each.

**What was wrong**

- **An address that was blocked and released again stayed on the radar as BLOCKED for a day**, the deploy's
  own test address among them. The list now shows only what the live firewall drops.
- **A sudoers rule for a user number (`#1001 ALL=…`) was skipped as a comment.** It is a live rule.
  `!authenticate`, includes from elsewhere, a second uid 0 written `00`, empty passwords and more
  root-equivalent groups are recognised too.
- **A bait file that is replaced was watched no longer.** The kernel watch follows the file, not the
  name. The gate looks again every 30 seconds and says so.
- **The displays showed zero for what they could not read.** Blocks, devices, alerts, firewall
  counts and the file watch now say that they are unreadable, or off. A reader thread that failed
  once stopped for good; it now goes on, and a pane that is not updated says for how long.
  The web HUD stayed on ONLINE without receiving anything; it now measures its own silence.
- **A device could name itself after another one:** a question on the network was taken for the
  asker's own name. Only answers name a device.
- The health check did not look at Kaia's timers. A timer that does not run looks like a check that
  finds nothing. The desktop now also shows a failed daily check.
- A deletion by `unlink` was not counted, long paths were shown cut without saying so, and a file name
  with odd bytes could make its event disappear.
- Compiled Python files beside the source run in its place if they name its date and size. No hash
  of the source shows that. The gate now reads compiled code from its own folder under `/run` only.
- `lockdown` typed in the web console ran at once. It now asks, as the terminal dashboard does.
- A sensor that could not open a port, or lost contacts, still counted as fully working.
- **The HUD's process waterfall never drew an event.** It compared the time of day with the seconds since
  the page was opened. Its header went on counting. The radar put every blocked address at the 24-hour
  edge, because it read a field that does not exist. Both are now tested by running the scripts.

**After deploying:** the program, connection and deletion baselines learn again for seven days,
because they now learn full paths. The new kernel baseline learns in the same time.

### Second review, tripwires and notifications, 2026-12-29

A review of the whole program against copies of the live state, with the real gate running under
systemd on the host's kernel in a disposable virtual machine.

**What was wrong**

- **Most "unusual location" alerts were not programs at all.** The probe watched the *start* of
  `execve`, so a shell looking for `cc` in every `PATH` folder produced one alert per folder that
  does not hold it. Those paths were then learned as normal, and a program planted there would have
  passed unseen. The probe now uses `sched_process_exec`: programs that really started, with who
  started them.
- **The owner's dashboard could not read the event history.** The gate opened and closed the
  database for each event. SQLite then removes its helper files, and a reader without write access
  cannot open the database without them. The dashboard caught the error and showed zero. The gate now
  keeps one connection open, the readers have a safe way in when it is stopped, and what cannot be
  read is shown as unreadable.
- **The connection baseline did not know who was connecting.** It learned thread names, so every
  worker thread looked new. It now learns the program. IPv6 connections are observed too.
- **"Blocked" was written on decoy events that blocked nobody.** They are now `observed`, and name
  the user, the programs that led to the reader and the last address it talked to. The installed
  unit cannot look into other users' processes, so automatic blocking on a file read does not happen
  there; control health says so. Granting that is a separate decision.
- **A block only worked inwards.** A program here could keep sending to a blocked address. Blocking
  an address now drops both directions, in one nftables transaction. Blocks for one port stay
  inbound. Existing blocks gain the second rule at the next boot replay.
- **Reindexing documents added them again** instead of replacing them, and a failed rebuild could
  leave no index. New rows go in first, then the old ones go.
- The gate's accept loop ended at the first passing socket error. The dashboard guessed CPU power,
  always showed 0 % CPU for services, and took any command line containing a service's name for the
  service. A network outage was logged every few seconds. Old lockdown snapshots were never removed.

**What is new**

- **[Network tripwire](docs/LAN_SENSOR.md):** a decoy for a spare computer such as a Raspberry Pi.
  One contact is a critical event. If the visitor is this computer, the event names the program.
- **Desktop notifications** (`kaia-notify.service`, in the owner's session): critical events at once,
  high ones gathered by the hour, a control that failed or recovered, and one line a day so that
  silence means something. No network, no privileges.
- **`scripts/kaia_drill.py`** proves on the installed gate that a block works, rule and ledger, and
  that it can be removed. `kaia-deploy-verify.sh` runs it.
- `lan_device_first_seen`: a device this network has not seen before (level low).
- A test starts the gate's imports and fails if any of its modules is not tamper-protected.
- The canary texts are rewritten.

**After deploying:** the executable and connection baselines were learned from the old probes and
start again. They learn for seven days and report nothing first-seen in that time.

### Project review, 2026-12-29

- **Firewall blocks could fail before creating a rule.** Local nftables 1.1.7
  rejects `-exist`. The executor now uses native `nft add`, checks the exact rule
  before appending and shares the matching logic with removal. Both dashboards
  accept scopes such as `unblock 203.0.113.42 tcp/443`. IPv4 and IPv6 route
  diagnostics now pass the family flag before `route`.
- **Replay could disagree with the live firewall.** The gate serializes firewall
  changes through the audit write. It separates interrupted rows, compacts oversized
  approvals and rejects unsafe ledger paths. Rotation carries the active rules into
  the new ledger without tokens. A write failure after execution still requires
  checking the live state before retrying.
- **Integrity checks stopped at the original history length.** Each successful
  check now protects the new ledger bytes and SQLite events for the rest of the
  gate session. The watchlist adds installer helpers, timer scripts, deployment
  verification and the database module. Transient reads get one retry and an
  alert before escalation on the third consecutive failed pass. Deletion and
  mismatches still trigger the normal response immediately.
- **Failures could look like success.** Failed lockdowns now produce a distinct
  critical event. Inconclusive service probes and transitions cannot authorize a
  restart. Invalid control snapshots and missing heartbeats report failure.
  Dashboard telemetry distinguishes stale results and tracks departed processes.
- **The CLI passed a masked password to PostgreSQL and let model output supply SQL.**
  Kaia now passes the connection URL object and compiles bounded lists and counts
  locally for the invoking Linux user. Existing rows are unchanged. Sessions
  previously stored under an environment alias or `default_user` stay under that
  identifier. Database failure leaves local chat available. Creative requests,
  persona display, empty document folders, failed index rebuilds and Ollama
  recovery have regression coverage.

**Local verification** ran `bash scripts/run_ci_tests.sh` on Python 3.14 and 3.12.
All 847 passed on 3.14. On 3.12, 846 passed and the BCC compile test skipped.
Plain `pytest`, targeted Ruff checks, Python compilation, Bash syntax and ShellCheck
at warning level passed. The firewall lifecycle test used three empty network
namespaces with real nftables. A temporary PostgreSQL 18.7 instance verified
separate users' memory queries. In disposable filesystems, the rotation script
passed archive and retention checks with a simulated service state, and the
monitor verified 58 baselined files plus the ledger and event database with
enforcement disabled. No installed services or host firewall were changed.

**Before deployment**, obtain independent security review and follow
[Operations](docs/OPERATIONS.md#before-editing-kaias-own-source) to install with
the gate stopped and record a fresh trusted baseline. Automatic blocks that failed
on the old command may now take effect and persist. The installed systemd, UFW,
reboot and recovery paths still need [host verification](docs/DEPLOYMENT_CHECKLIST.md).

### Code review, 2026-12-23

- The terminal dashboard and HUD share command handling. The terminal accepts complete
  commands, keeps the latest reply visible and supports Page Up and Page Down. Log
  controls moved to F2–F5. Pausing keeps new events in the rolling buffer.
- The CLI checks proposed actions against the gate schemas before confirmation.
  Clients preserve executor errors and report a lost reply without repeating the request.
- The audit feed follows partial writes, rotation and replaced databases. The package
  monitor marks pending changes `incomplete` when a new transaction starts or the log
  rotates or shrinks. An explicit transaction failure still discards the pending batch.
- Block replay applies the retention limit after removals. History reset stages the
  used-token registry and checks for active blocks again after stopping the gate.
- Tests now use temporary history and private test sockets.
- **Deployment requires a fresh trusted baseline.** The watchlist includes the shared
  operator code and both history utilities. See [Operations](docs/OPERATIONS.md).

### Full review, 2026-11-14

Found by reading the code against the live host's journal and state directory. Each has a regression test; none is deployed yet.

- **Honeypot auto-block never worked.** The request the honeypot sent to the Policy Gate had no `justification`, which `MitigationRequest` requires, so the gate refused every one as a schema failure; the sender never read the reply and logged "dispatched successfully". No decoy or canary read has ever blocked anyone. The request is now valid, the reply is read, and the outcome is recorded as `honeypot_auto_block` (high) or `honeypot_auto_block_failed` (critical, with the gate's reason, which includes the executor refusing a protected address). The block is sent from its own thread, and an error reading hits no longer ends the watcher. **Deploying this turns automatic blocking on for the first time**: see the consequence for agent sessions in `CLAUDE.md`.
- **Passive discovery died at boot and stayed dead.** The gate starts before Wi-Fi is up; `recvfrom()` raised `ENETDOWN` once, the capture thread ended, and `discovery` was `failed` from 2026-11-10 16:13 until this review (the health-check unit failed every 5 minutes for four days). The capture socket is now reopened every 5 s, re-resolving the default interface each time; the control is `degraded` while it retries and one outage is logged once. A missing `CAP_NET_RAW` is still `failed` and not retried.
- **A repeat lockdown overwrote the restore point with the lockdown.** `kaia-lockdown.sh` snapshotted the ruleset on every run, so from the second lockdown in a row `pre-lockdown.nft` held only `table inet kaia_lockdown` (on the host: 256 bytes, against 1109 for the real firewall, after the nine lockdowns of 2026-10-30). It passes `nft -c`, and `kaia-unlock.sh --from-snapshot`, or its fallback, would have restored it and reported "Firewall restored". The lockdown script keeps the existing snapshot when a lockdown is already in force, and the unlock script ignores a snapshot that contains the lockdown table.
- **HUD console commands need a session key.** `/api/command` checked only Host and Origin, which stop a web page but not a local process: any program of any user could POST `lockdown`, `block` or `restart` to the loopback port and the bridge minted the token. `./kaia-hud` now generates a key per start, hands it to the bridge and the window through the environment (never argv, which every user can read), the window passes it to the page in the URL fragment, and the console sends it as `X-Kaia-Session`; a request without it gets 403 before its body is parsed. `kaia_dashboard.py --web` prints the URL with the key. Reads (snapshot, WebSocket) are unchanged, and WebSocket clients are capped at 16.
- **YARA rule validation could not work under the deployed unit.** The rule file and benign corpus were written to `/tmp`, which is private to the gate (`PrivateTmp=true`); the validation sandbox is a transient unit started by PID 1, where those paths do not exist, so every `add rule` failed closed. They now live in the gate's runtime directory (`/run/kaiacord`) when the gate runs as root. Not host-verified.
- **A burst of new executables could hide the one that mattered.** A first-seen path arriving after the 30-a-minute report cap was added to the baseline without being reported, permanently. Suppressed paths are no longer learned, so they are reported the next time they run. A baseline that reaches its 50,000-entry limit reports `degraded` instead of staying `active` while blind.
- `kaia_restore_blocks.py` exits 1, not 0, when it cannot import Kaia's modules: nothing was restored, and the unit said success.
- The CLI no longer prints "Action executed successfully" for an action the executor failed (any output at all counted as success, and the model was told so).
- The local CVE store is no longer seeded with two invented CVEs (`CVE-2026-1234`, `CVE-2026-5555`) that `check threat` could present as findings; rows left by older versions are removed. `check threat` validates its argument and says "not rated" instead of "100/100" for an address with no reputation record.
- The gate's own 10-second `nft list ruleset` read is logged at DEBUG. It wrote 8,640 identical INFO lines a day to the journal and to `kaia.log`, which rotated real events out.
- Tests no longer read the host's kernel build tree: four eBPF tests failed locally whenever a kernel upgrade was waiting for a reboot.
- pacman transactions with more than 256 package actions were dropped from the event ledger whole, with only a journal line. On the owner's host 11 of 432 transactions were that large (the largest 476): every full system upgrade. The cap is 4096, and a transaction over it now leaves a `pacman_monitor_transaction_too_large` event (medium).
- A pacman log "line" longer than one read (1 MiB without a newline) no longer stops the monitor for good; it is skipped with a warning.
- Package attestation waited on `/var/lib/pacman/db.lck` for ever when a killed pacman left it behind, while its heartbeat kept the control `active`. After 30 minutes of postponement the control is `degraded` and says why.
- `status` no longer fails on a host whose kernel exposes no CPU frequency (`psutil.cpu_freq()` is `None`).

### Operator HUD

- Kaia Sentinel's avatar is the t2 portrait (identical to KaiaBooth's `assets/kaia-avatar/portraits/t2`); `./kaia-hud --face <name>` or `--face random` shows others.
- `scripts/kaia_reset_history.py` (root): start history fresh for real use. It stops the gate, refuses while Kaia has active IP blocks, moves the event database, the audit ledger and the behaviour baselines into `$STATE_DIR/archive/<UTC time>/` (root only; nothing is deleted), creates a fresh event database that keeps the used-token registry plus an empty ledger, and starts the gate. Learning baselines restart.
- The network radar shows information instead of decoration: every device seen in the last 24 hours is plotted with distance from the centre = how long ago it was last seen (rings at 5 min, 1 h, 24 h, log scale) and sector = how it was discovered (ARP, mDNS, SSDP, LLMNR, NBNS); each is labelled with its last octet and short hostname, newest first, without overlapping labels. Positions had been random hashes, only 5 nodes were plotted and 2 labelled in 7 px text on an 81 px canvas. The canvas is twice as tall, the reputation column appears only when there are blocks, and an empty "Blocked" table no longer takes rows from the sockets and assets tables.
- The operator command console is taller: its row scales with the window (`clamp(200px, 22vh, 320px)`, about 10 lines of output at 1080 px) instead of a fixed 128 px that showed two.
- The HUD is a desktop application: `./kaia-hud` starts the loopback bridge on a free port and opens it in its own GTK + WebKitGTK window (the KaiaRX/KaiaBooth approach; `core/web/app_window.py`), with no browser, address bar, context menu or developer tools, and no navigation away from the HUD's origin. Closing the window stops the bridge. `./kaia-hud --install-desktop` adds "Kaia Sentinel" to the application menu. Without WebKitGTK it says what to install; it never falls back to a browser.
- `kaia_dashboard.py` is the strict terminal TUI again by default (it had defaulted to serving the web HUD; the TUI needed `--tui`). `--web` serves the bridge only.
- The avatar uses KaiaRX/KaiaBooth's codec: it rotates through all six portraits (k28, k59, k60, t1, t2, t3) without repeats; `./kaia-hud --face t1` pins one.
- Dashboard numbers checked against the live host: the firewall counter took chain policies (`policy drop;`) as rules and the host firewall's rules as Kaia's blocks (the HUD said "FIREWALL BLOCKS 5 · 1 fwd" with 0 Kaia blocks); it is now "KAIA BLOCKS" (Kaia's own rules) plus host drop rules per hook, from one shared parser. The network header counted the 5-item list ("5 LAN NODES"); it now shows distinct addresses seen in 24 hours (13 on the host).
- One HUD client that stops reading (a frozen tab, a stalled connection) no longer slows the stream for every other client. Sends were sequential and each waited for its socket to drain: measured live, a healthy client fell from ~4.3 to 0.47 updates/s with 3-second gaps. Sends are now concurrent; a client that cannot take a frame within 2 s is closed and dropped (the browser reconnects). After the fix, live: 4.2 updates/s, no gaps. A 3-minute soak showed stable memory (98 to 104 MiB plateau).
- Opt-in audio cues: an `AUDIO` toggle in the HUD header plays short synthesised tones (Web Audio, no files, within the CSP) for a new critical or high security event and a distinct alarm when a lockdown starts. Off by default, never for events already present when the HUD loads, at most one cue per 1.5 s; the choice is remembered in the browser.
- The audit feed shows local time, like the HUD clock and the process waterfall (it showed the stored UTC), and orders the history it loads at startup across both sources by timestamp.
- The HUD shows the gate's real eBPF events (exec, openat2, unlinkat, connect): the gate publishes its newest events to `$STATE_DIR/telemetry_recent.json` every 2 s (0640, group `kaiacord`), and the HUD reads them. It had created its own unprivileged eBPF engine, which compiled with clang on every start, failed, and left the waterfall on a process sampler ("eBPF unavailable"). The HUD no longer imports BCC at all.
- HUD start no longer reports a false `AuditSurge` / `ELEVATED`: history replayed at startup (the event database from row 0 and the whole ledger, 50 rows per 250 ms) was counted as live log rate for minutes. The collector now shows the newest 50 rows of each as history, not activity, and follows the ledger by byte offset (restarting on rotation) instead of re-reading all of it on every change. Found in a headless-browser check of the live HUD.
- The test suite no longer reaches the production Policy Gate. On the owner's machine (user in `kaiacord`), a test running the console's `status` command sent an audited request to the live gate on every run; `tests/conftest.py` now redirects the production socket path for every test.
- The HUD audit feed shows each security event's level in its own column, its reason on hover, and has a `High+` filter. Security events carry structured fields (event, status, level, reason, detail) from the collector to the browser; the feed had parsed them out of the message text, and the alert-level message format had shifted its columns. A test syntax-checks every HUD script with node.
- The gate reads the firewall ruleset itself every 10 s and publishes it to `$STATE_DIR/firewall_state.json` (atomic, no-follow, 0640, group `kaiacord`); the dashboards read that file and fall back to an audited gate query only when it is missing or stale. An open dashboard no longer adds ledger rows at all, and every request that is still made remains audited (#105). A new `firewall` control reports the lockdown state and the number of Kaia block rules.
- The HUD console's `show audit [--since <N>h]`, `add rule <name> <ioc> [mitre]` and `list recent blocks` work; `help` listed them, but they fell through to "Unknown command". `show audit` lists recent security events with their alert level and reason (read-only); `list recent blocks` shows the active Kaia blocks, folded from the ledger by the same code as boot replay; `add rule` proposes a YARA rule to the gate with a token scoped to `rules/<name>.yar`, and the gate validates it. A test keeps `help` and the dispatcher in agreement.
- Alert levels (`security/alert_levels.py`): every security event type has an explicit level (info, low, medium, high, critical) and a one-line reason; unknown types are medium, never silent. The event feed is coloured by level instead of disposition (a routine sudo exec was as yellow as an unexpected root gain) and shows readable details instead of an 8-character fragment. The HUD's former FIM / PRIV stat (a count of at most three rows) is now critical / high events in the last 24 hours; the curses pane shows the same. Levels are derived when read, so the tamper-hashed event table is unchanged, and they never drive a response. A test fails when code emits an unclassified event type.
- The dashboard's two ruleset readers (rule counts, lockdown state) share one gate query per 10 s instead of polling every 5 and 10 s. Each query is an audited request, so an open dashboard now writes about 8.6k ledger rows a day instead of ~26k (#105).
- The HUD's capability-token cards show tokens again. Since the audit ledger stopped storing raw tokens, rows carry only `capability_token_metadata` with a `fingerprint`; the cards looked for the raw token and its `signature`, so no token issued since then could appear. Cards now carry the SHA-256 fingerprint; no HMAC signature (even of old, expired tokens) is sent to the browser.
- The HUD and curses dashboard no longer re-read the whole audit ledger. The HUD parsed all of it (18 MB, 50k rows on the host) on every 5 Hz snapshot to show the newest 50; it now reads a bounded 1 MiB tail. The dashboard's lifetime token counts follow the file incrementally (restarting on rotation or truncation) instead of re-parsing it every 5 s; on the host ledger they match the old full parse exactly. Both refuse a symlinked ledger.
- The HUD and curses dashboard now show a lockdown while one is in force. They asked `systemctl is-active kaia-lockdown.service`, but that oneshot unit (no `RemainAfterExit`) is "inactive" as soon as the script has loaded the drop-all table, so the `LockdownMode`/`CRITICAL` posture could never appear; every lockdown on 2026-10-30 displayed as "off". The state is now read from the `table inet kaia_lockdown` line of the ruleset the dashboard already fetches through the gate, and shows "unknown" when the gate cannot be asked.

### Network discovery

- InternetDB results are allowlisted before they are cached, shown or appended to asset names (INV-004): hostnames, tags, CVE ids and CPEs must match strict patterns, ports must be 1–65535, and each list is de-duplicated and capped at 64; values that don't fit are dropped. Rows cached earlier are cleaned when read. The enrichment had appended raw tags to otherwise-sanitised asset hostnames.
- Parse NBNS NB and NBSTAT answer records, including scoped/compressed owner names and bounded active/unique node-name extraction; reject truncated or malformed records without partial persistence.
- Reject fragmented IPv4 datagrams and reserved-flag frames before passive UDP discovery parsing; retain support for valid DF-only packets and cover both paths with regressions.
- Fix NBSTAT `NAME_FLAGS` masks: they were bit-reversed (ACT `0x0020`, reserved `0xFF80`), so every real node-status name (Windows sends `0x0400`) was discarded. Now RFC 1002 order: G `0x8000`, DRG `0x1000`, CNF `0x0800`, ACT `0x0400`, PRM `0x0200`, reserved `0x01FF`. Tests use wire values.

### Security

- Deletion-rate baseline: the gate learns each program's peak unlinkat rate per 10 s for 7 days, then records `mass_deletion` (high) once per program per 10 minutes when a burst reaches 10 times its learned peak, and at least 1000 deletions; a program never seen deleting alerts at 1000. This is the wiper/ransomware shape, and routine `rm -rf` of build trees is learned. Alert-only; persisted; new `delete_rate_baseline` control.
- Security advisories: `kaia_vuln_check.py`, run daily by the new `kaia-vuln-check.timer` as an unprivileged dynamic user, fetches Arch's public advisory list (nothing about the host is sent) and matches it against installed versions with a Python port of pacman's `vercmp` (0 mismatches against `/usr/bin/vercmp` on 3,400 pairs). The unit fails only when a High or Critical advisory has a fixed version that is not installed (run `pacman -Syu`), and the health check reports it. On the host: 24 advisories affect installed packages (4 High: grub, libxml2, linux-lts, pam), none with a fix released yet.
- Backup check (`security/backup_check.py`, new `backup` control): every 6 hours the gate confirms the backup mirror (`/mnt/backup_linux`, or `KAIA_BACKUP_PATH`) is mounted, dates the last run from the ctime of its top directories (rsync preserves mtimes, not ctime), and checks restorability by comparing live files unchanged since that run with their copies byte for byte. Degraded after 14 days or on a mismatch (corrupt copy or failing disk), failed after 30 days or when the target is missing. On the host: last backup 2026-11-01, 5 of 5 samples match.
- Outbound-connection baseline: after the same 7-day learning period, a never-seen (process, destination port) pair for outbound TCP is recorded once as `net_first_seen` (low), or `net_shell_first_seen` (high) when the process is a shell or general-purpose interpreter (bash, sh, nc, socat, python, perl, node...), the reverse-shell shape. Destination addresses are reported but not learned, so rotating API addresses don't alert; loopback is ignored. Same rate cap and persistence as the executable baseline; new `conn_baseline` control.
- Executable baseline (`security/behaviour_baseline.py`): the gate learns every executed path for 7 days, then records a never-seen executable once as `exec_first_seen` (low) or, from `/tmp`, `/var/tmp`, `/dev/shm`, `/run/user`, a home directory or a relative path, `exec_unusual_location` (high). Random-looking temporary directory names are collapsed, so a recurring build is learned once; reports are capped at 30 a minute; the baseline persists in `$STATE_DIR/exec_baseline.json` (0640), so a restart does not restart learning. Alert-only; a new `exec_baseline` control shows learning progress.
- Signed-package verification: `kaia_package_attest.py --signed`, run daily by the new `kaia-package-verify.timer` as an unprivileged, offline dynamic user, verifies each cached archive's signature (`gpgv`, pacman's keyring) and compares the critical files on disk and in pacman's local record with the signed copies (`bsdtar`). It catches a file and its mtree rewritten together, which the local check cannot. On the host: 149 critical files from 43 packages in 5.6 s, clean; 5 packages without a cached archive. A failure fails the unit, and `kaia_health_check.py` reports it.
- Decision: the gate is not granted `CAP_SYS_ADMIN`, so fanotify FIM is off by design and control health reports `fim: off` (with the reason) instead of a permanent `degraded`. Other fanotify failures are still `degraded`. On the host the health check is therefore `ACTIVE` when everything that is provisioned runs.
- eBPF after a kernel upgrade (#104): when the running kernel's `/lib/modules/<release>/build` tree is gone (Arch removes it on upgrade), control health reports `ebpf: degraded` (probes still running, but a gate restart before a reboot loads none), and a failed load says `reboot to load the probes` and is logged CRITICAL. The 30 s health cycle re-checks this even without ring-buffer drops. A libbpf CO-RE rewrite was considered and not taken: it removes the header dependency but needs a separate build pipeline and loader for a failure that is now visible and fixed by the reboot the upgrade needs anyway.
- `scripts/kaia-deploy-verify.sh`: one root command deploys the checkout in the required order (install, baseline, start; the gate is disabled if the baseline fails) and runs the host acceptance checks, logging to `/var/log/kaia/`. Root writes only to root-owned paths, never into a user-writable directory.
- The SSH decoy moves from `~/.ssh/authorized_keys.bak` (impossible to create under `ProtectHome=tmpfs`, so the honeypot ran at 4 of 5) to `/var/backups/authorized_keys.bak`, and the gate unit no longer grants write access to `/root/.ssh`. Decoy contents live in `security/decoys.py`; `scripts/install_decoys.py`, run by the installer before the gate starts, creates missing decoys with exclusive no-follow creation at mode 0600 and never touches an existing file (#102).
- Health check, from the first host deployment: `kaia-restore-blocks` inactive with a successful result (the installer stops it; it runs again at boot) is no longer reported as degraded, but a disabled one is, since it would not run at boot. The timer uses `OnActiveSec=5min` instead of `OnBootSec`, which fired immediately when the installer enabled it long after boot, before the gate had been started.
- The executor refuses to block loopback, unspecified, multicast, broadcast and link-local addresses (including IPv4-mapped forms), the host's own addresses, its gateways (read from `/proc/net/route` and `ipv6_route`) and its DNS resolvers. A block is `saddr X drop` on input, so any of these, whether from an injected LLM proposal, honeypot attribution or a replayed ledger record, cut the host off; only address syntax was checked. If those addresses cannot be determined, the block is refused. Unblocking is never restricted. A replayed historical block of such a target now fails visibly in `kaia-restore-blocks`.
- The Policy Gate refuses host changes (`block_ip`, `unblock_ip`, `restart_service`, `write_file`, `run_script`, `add_rule`) when the audit ledger cannot be appended to, and records `audit_ledger_unavailable`. It executed first and audited after, and a failed write was only logged: a block applied then was live but absent from the ledger `kaia-restore-blocks` replays, so it vanished at the next reboot while the caller was told it succeeded. A change whose audit write fails after execution is now returned as an error. Emergency lockdown and read-only diagnostics stay available. The ledger write no longer follows a symlink at the ledger path, the failure log names the action but never the request (which can carry a token), and a new `audit_ledger` control reports the ledger's state.
- Security events can no longer be dropped silently. Event ids were 32 random bits under a PRIMARY KEY, so collisions (likely within tens of thousands of events) discarded detections; ids are now 128-bit, and a collision retries. The database connect had been outside the error handling, so an unopenable database raised into callers that swallow exceptions; `log_security_event` now never raises, logs the full event (type, source, actor, detail) to the journal when it cannot record it, and reports a new `security_db` control as failed until a write succeeds again. Historical rows and their ids are unchanged, so the tamper detector's prefix hash still holds.
- The pacman monitor reports `degraded` in control health, with the reason, when `pacman.log` is missing or unreadable, and `active` again when it can be read; it had stayed `active` while blind.
- Secret-exposure self-check (`security/secret_exposure.py`): every 6 hours (first after 15 minutes) the gate scans its state directory, logs and deployed tree for the live signing secret, byte for byte, and for private key blocks, AWS, GitHub, Slack, Anthropic and OpenAI tokens and a 64-hex `KAIA_CAPABILITY_TOKEN_SECRET=` assignment. Each exposure is recorded once as `secret_exposure` (critical) with file, line and pattern; the matched value is never logged or stored. Documentation example values (the honeypot's `…EXAMPLE` AWS key) are skipped. No symlinks, `.git` or files over 32 MiB. On the host: 332 files, 117 MB, 1.3 s, no exposures. A test keeps the shipped tree clean.
- Installed-content attestation (`security/package_attestation.py`): every 6 hours (first pass 10 minutes after start, postponed during a pacman transaction) the gate verifies every set-user/group-ID file a package installs, PAM modules, the loader, libc, libpam, NSS, the executor's binaries and the Python interpreter against pacman's `mtree` records (type, mode, owner, size, SHA-256), and scans `/usr` for set-user/group-ID files no package owns. Each distinct finding is recorded once as `package_file_altered`, `privileged_file_unowned` (CRITICAL) or `package_file_unverifiable`; alert-only. Mode/owner set by a package's own tmpfiles rule (libutempter) is honoured; `/etc/tmpfiles.d` is not. `scripts/kaia_package_attest.py` runs the same pass on demand. On the host (unprivileged) 155 files verified in 2 s, no alterations, no unowned privileged files. The local package database is unsigned: root can rewrite a record with the file.
- eBPF kprobes are attached one by one instead of by BCC's `kprobe__` auto-attach, so one symbol that is missing or inlined on a kernel no longer disables every probe (honeypots included). A partial load is reported as `ebpf: degraded` naming what is off; the honeypot reports `degraded` when the inode probe is missing; `commit_creds` is only attached together with its exec marker. The openat2 ring buffer grows to 1 MiB (256 KiB overflowed about ten times a day on the host).
- Control health: every control (gate IPC, tamper detection, privilege watch, FIM, YARA, eBPF, honeypots, decoy listeners, discovery, pacman monitor) reports `active`, `degraded`, `off` or `failed` with a detail, and long-running ones send heartbeats. The gate publishes this every 10 s to `$STATE_DIR/control_health.json`; a control that stops beating is `stale`, and one that never reports stays `failed`. The HUD shows a dot per control, the curses pane a summary line, and a failed or stale control moves the posture to `AnomalyDetected`. `kaia-health-check.timer` (new, enabled by the installer) runs `scripts/kaia_health_check.py` every 5 minutes as an unprivileged dynamic user outside the gate; it also flags a gate that stopped publishing and a failed `kaia-restore-blocks`, and fails its unit on anything failed. It never acts.
- The tamper loop survives an exception from an integrity pass. One escaping `check_integrity()` used to end the thread silently, leaving the gate serving with no integrity monitoring.
- Privilege telemetry reports gains of root from `commit_creds()` instead of `setuid()`/`setreuid()` syscall entry. The old probes recorded the requested uid, so the host logged 268 `privilege_escalation` events in 8 days, all sudo (already euid 0) and pacman dropping to the `alpm` user, while missing `setresuid()` and every in-kernel credential change. Now: `privilege_setuid_exec` for a set-user-ID exec (recognised by the exact cred `security_bprm_committing_creds` saw the exec prepare), `privilege_setuid_exec_unusual` when that binary is outside `/usr/{bin,lib,sbin,libexec}`, and `privilege_escalation_unexpected`, logged CRITICAL, for a gain outside execve by a task that held root in none of uid/euid/suid. All are alert-only. The dashboards' privilege alerts show only the last two kinds, from the last 24 hours. Routine `privilege_setuid_exec` records are capped at 60 a minute (a `sudo -n true` loop is one setuid exec and one database write per run, before sudo checks anything); suppressed counts are logged, and the two alert kinds are never capped.
- `tests/test_ebpf_program_compiles.py` compiles the real eBPF program against the local kernel headers (skipped without BCC, so not in CI); with the old missing `<net/sock.h>` it fails with the same error the host logged.
- Alert-only privilege watch (`security/privilege_watch.py`): changes to `/etc/sudoers`, `/etc/sudoers.d/*`, `/etc/passwd`, `/etc/group` and `/etc/ld.so.preload` are logged once with the added/removed lines and recorded as `privilege_config_changed`, or `privilege_config_critical` for a new NOPASSWD rule, a second uid-0 account, new members of a privileged group, or a preload library. It never locks down or blocks startup. State persists in `$STATE_DIR/privilege_watch.json`, so edits made while the gate was stopped are reported at the next start. The HUD feed shows the file path.
- eBPF events use ring buffers with per-stream kernel drop counters instead of per-CPU perf buffers, which dropped events in every exec/unlinkat burst; drops are logged by stream name, and as errors for `honeypot_events`.
- CI runs every `tests/test_*.py` except the documented legacy scripts; `tests/test_ci_covers_all_tests.py` fails when a new test file is not listed. `tests/test_ebpf_ringbuf_drops.py` had been missing from the list since it was added.
- eBPF telemetry compiles again: add `<net/sock.h>`; `struct sock` was incomplete on current kernels, so the whole program (honeypot file watching included) failed to load on every boot.
- Gate unit grants `CAP_BPF` + `CAP_PERFMON` so the probes can load; `CAP_SYS_ADMIN` remains a separate FIM decision.
- Honeypot decoys are also matched by inode at `security_file_open`, catching relative paths, `./file` and recursive greps that never equalled the absolute decoy path; duplicate hits from both probes are reported once.
- Canary flag files `~/flag.txt` and `/root/root.txt` with per-host `KAIA-CANARY-` IDs, installed safely by `scripts/install_canaries.py` and watched as `honeypot_canary_read`. The unit exposes only these two files from home directories (`ProtectHome=tmpfs` + read-only binds).

- `kaia-baseline.sh` aborted after printing its diff whenever any protected file had changed (`diff` exits 1 under `set -euo pipefail`, added in e790749), so a changed tree could never be re-baselined. After a redeploy the Policy Gate then failed its startup integrity check and locked the host down on every restart attempt. The display pipeline is guarded; a behavioural test runs the script's own block under its shell options.
- Enforce timezone-aware, signed capability-token issue and expiry timestamps; reject future-issued, expired, non-positive and over-one-hour tokens, reject malformed signatures, non-string scope/timestamp fields, and excessively nested JSON.
- Preserve the existing capability-token JSON fields and HMAC format. Enforce durable single-use token consumption with an atomic SQLite fingerprint registry; fail closed when the registry cannot be updated. Raw tokens and signatures are not persisted.
- Extend synthetic Policy Gate IPC coverage to fragmented headers/payloads and truncated-frame EOF, asserting incomplete requests close without reaching policy evaluation.
- Restrict HostExecutor subprocess launches to exact registered system-binary paths; reject malformed or NUL-containing argv before spawning a child.
- Load the trusted integrity baseline through a no-follow descriptor; reject symlinks, non-regular files, hardlinks and insecure system-mode ownership/permissions.
- `kaia-restore-blocks.service` loads `/etc/kaia/secret.env`. `core/config.py` exits at import without the signing secret, so the unit failed on every boot and recorded blocks were never re-applied.
- The lockdown table is `inet kaia_lockdown`, not `inet filter` — the stock `/etc/nftables.conf` table has that name, so recovery tooling could not tell the lockdown from the host firewall.
- `kaia-unlock.sh` restores `/etc/nftables.conf` (via `nftables.service`) before `ufw reload` when that service is enabled, and re-applies ledger blocks afterwards; previously a ufw-path unlock left the nftables.conf ruleset and every recorded block missing.
- The capability-token nesting test accepts either rejection path (Python 3.12 raises `RecursionError`; 3.14 parses the list and refuses it as a non-object).
