# CLAUDE.md — working notes for agents

`README.md` is the front page, `docs/OPERATIONS.md` is how it runs on a host,
`docs/DEPLOYMENT_CHECKLIST.md` is how it gets there, `CHANGELOG.md` is what
changed. This file records what an agent must know before touching the code:
decisions that look wrong and are not, and fixes that must not be undone.

## Running the tests

```bash
PATH="$PWD/.venv/bin:$PATH" bash scripts/run_ci_tests.sh
```

That is the suite CI runs (Python 3.12 in `.github/workflows/security-regressions.yml`).
`pytest.ini` supplies the import paths for `pytest` and `pytest tests/<file>.py`.

- The local `.venv` is Python 3.14. A test that passes in CI can still fail here
  if it relies on interpreter limits (see the nesting test below).
- The advanced security and CLI heuristic tests run in CI with private fixtures.
- `tests/test_firewall_lifecycle.py` runs real nft commands inside disposable
  network namespaces when available. Preserve its isolation checks. Native
  `nft add` handles existing tables and chains. The `-exist` flag prevents
  nft from parsing the command.
- **Stale bytecode can fake a result.** Swapping a source file for one of the
  same length within the same second leaves Python using the old `.pyc`. When a
  test result makes no sense after an edit, delete `__pycache__` first.

## Fixes that must not be reverted (2026-10-30)

Committed together, after reviewing ChatGPT's PRs #85–#89.

- **NBSTAT `NAME_FLAGS` masks** (`security/network_discovery.py:_decode_nbstat_hostname`).
  RFC 1002 numbers the bits from the most significant end: G `0x8000`,
  ONT `0x6000`, DRG `0x1000`, CNF `0x0800`, ACT `0x0400`, PRM `0x0200`,
  reserved `0x01FF`. PR #87 had them bit-reversed (ACT `0x0020`, reserved
  `0xFF80`) and built its tests from the same reversed constants, so the tests
  passed while every real node-status name was thrown away: Windows answers
  `0x0400`. Tests now use wire values, and
  `test_nbstat_response_accepts_windows_wire_flags` fails against the old masks.
  → **Build parser fixtures from the wire format, never from the parser's own constants.**
- **`kaia-restore-blocks.service` has `EnvironmentFile=/etc/kaia/secret.env`.**
  `core/config.py` exits at import without `KAIA_CAPABILITY_TOKEN_SECRET`; without
  the line the unit failed every boot and no recorded IP block was ever
  re-applied. `test_units_importing_config_load_the_signing_secret` guards it.
  Existing installs need `sudo scripts/install_services.sh` (or the same line
  added to `/etc/systemd/system/kaia-restore-blocks.service`).
- **The lockdown table is `inet kaia_lockdown`.** It was `inet filter`, which is
  also the name of the table in Arch's stock `/etc/nftables.conf`. The owner's
  `~/kaia-panic-unlock.sh` deleted `inet filter` to lift a lockdown, which on a
  healthy host deleted the real firewall. Do not rename it back to anything a
  distribution ruleset might use.
- **`kaia-unlock.sh` restores `nftables.service` before `ufw reload`**, then
  re-runs `kaia-restore-blocks`. The lockdown flushes the whole ruleset; `ufw
  reload` alone brought back ufw's tables but not `/etc/nftables.conf` or Kaia's
  own blocks. nftables first, because `/etc/nftables.conf` begins with
  `flush ruleset` and would wipe ufw's tables if loaded second.
- **The nesting test accepts either rejection path.** Python 3.12 raises
  `RecursionError` on 10,000 nested brackets ("JSON parsing failed"); 3.14
  parses them and the verifier refuses the list ("must be a JSON object").
  Both reject the token; the test checked only one message.

- **`kaia-baseline.sh` must survive a changed tree.** The "changed:" display
  pipeline ends in `|| true`. Without it, `diff`'s exit 1 killed the script
  under `pipefail` before the baseline was written — exactly when a baseline is
  needed. On 2026-10-30 that left a redeployed host with a stale baseline, and
  the enabled gate locked the network down at boot, nine times, until the
  owner deleted `inet kaia_lockdown` by hand.
  `tests/test_baseline_diff_survives_pipefail.py` guards it.
- **Deploy order is not optional.** `install_services.sh` *enables* the gate.
  If the baseline is not recorded before the next boot, the gate's startup
  integrity check fails and it locks the host down. Never leave a deploy with
  the gate enabled and the baseline stale; disable the gate instead.

## Fixes that must not be reverted (2026-11-01)

- **`#include <net/sock.h>` in the eBPF program.** Without it `struct sock` is
  incomplete on current kernels and the *whole* BPF program fails to compile;
  every probe was off, honeypot file watching included, from at least
  2026-10-25 until this fix. `test_bpf_program_includes_sock_header` guards it.
- **The gate unit carries `CAP_BPF CAP_PERFMON`.** BCC was not installed when the
  2026-09-08 checklist dropped capabilities; with only `CAP_NET_ADMIN CAP_NET_RAW`
  the probes cannot load even when they compile. `CAP_SYS_ADMIN` is still a
  separate decision (fanotify FIM, checklist step 1) — do not add it for eBPF.
- **Honeypots match by inode as well as by path string.** The openat probes only
  see the literal string passed to `open()`, so `cd ~; cat flag.txt`, `./flag.txt`
  and `grep -r` never matched an absolute decoy path. `kprobe__security_file_open`
  matches the opened file's `(s_dev, i_ino)`; an absolute open that hits both
  probes is reported once (2 s dedupe per pid+path).
- **Canary flag files** (`security/canaries/`, installed by
  `scripts/install_canaries.py` from `install_services.sh`): `~/flag.txt` for the
  sudo user and `/root/root.txt`, each with a unique `KAIA-CANARY-…` ID recorded in
  `/etc/kaia/canary_ids`. Reads log `honeypot_canary_read`. The unit uses
  `ProtectHome=tmpfs` plus `BindReadOnlyPaths=` of exactly those two files — do not
  widen it to `read-only`. The installer never overwrites a file it cannot prove is
  a canary. If the owner ever *authorizes* an AI agent or pentest on this host,
  remove the canaries first: their text states no such authorization exists.
- **Honeypot IP attribution uses only sockets the process owns.**
  `/proc/<pid>/net/tcp` lists every socket in the network namespace, so the old
  "first remote address" logic blamed — and persistently auto-blocked — whatever
  unrelated connection came first (an API, Discord, GitHub). Now: socket inodes
  from `/proc/<pid>/fd`, walking only to the grandparent (reverse shell, ssh,
  agent → its API). Unknown ownership means no block, which is
  always the case on the installed unit (see 2026-12-29). With the capability to look,
  an agent *you* run that reads a decoy would have its model API blocked; the HUD
  unblock lifts it. Never self-test a canary from an
  AI agent session.

- **The privilege watch is alert-only by design.** `security/privilege_watch.py`
  watches sudoers, `sudoers.d`, passwd, group and `ld.so.preload`. Those files change
  legitimately (pacman sysusers, the owner's own sudo edits), so the watch must never
  join the trusted baseline, block startup, or call `trigger_lockdown`: wiring it to the
  lockdown tier would lock the owner out on a routine package update. Every call from
  `TamperDetector` is wrapped so a watch failure cannot stop integrity monitoring.
  `tests/test_privilege_watch.py` guards both properties.
- **Every test file must be in `scripts/run_ci_tests.sh`.** CI ran green for a whole
  PR (#95) without ever running its new test file. `tests/test_ci_covers_all_tests.py`
  now fails on an unlisted file.

## Fixes that must not be reverted (2026-11-14)

From a full review against the live host. Tests named below guard each.

- **The honeypot's auto-block request carries `justification` and its reply is read**
  (`security/honeypot.py:_auto_block_request`, `_dispatch_block_ip`). Without the field
  the gate refused every auto-block as a schema failure while the journal said
  "dispatched successfully": the response path had never worked.
  `tests/test_honeypot_auto_block.py` sends the request through the real gate handler.
  → **A response path needs a test that reads the gate's answer, not one that checks a
  request was sent.** Never self-test a canary from an AI agent session, and never export
  `$HOME` or `/root` into a virtual machine or container: looking at the file there counts.
- **Discovery reopens its capture socket** (`network_discovery.py:_run`). The gate
  starts before Wi-Fi; one `ENETDOWN` ended the thread for four days. Do not turn the
  retry back into a `break`. `tests/test_network_discovery_reconnect.py`.
- **`kaia-lockdown.sh` does not snapshot while `inet kaia_lockdown` exists, and
  `kaia-unlock.sh` ignores a snapshot containing that table.** Otherwise a second
  lockdown replaces the restore point with the lockdown itself.
  `tests/test_lockdown_snapshot_not_overwritten.py` runs the script's own block.
- **`/api/command` requires `X-Kaia-Session`.** The key travels by environment and URL
  fragment only: never argv (`/proc/<pid>/cmdline` is world-readable), never a query
  string, never a file. Tests that post commands pass `bridge.session_key`.
- **YARA validation files live in `/run/kaiacord`, not `/tmp`, when the gate is root**
  (`rule_engine.validation_scratch_root`): the unit's `/tmp` is private and the
  transient validation unit cannot see it.
- **A rate-capped first-seen executable is not learned** (`behaviour_baseline.py`).
  Learning it silently let a burst hide what ran next.
- **`tests/conftest.py` pins `kernel_build_tree_present`.** Tests must not read
  `/lib/modules` of the machine they run on.

## Fixes that must not be reverted (2026-12-29)

- **Program starts come from `sched_process_exec`, not from `sys_enter_execve`.** Syscall entry
  also reports every `PATH` folder a shell tries in vain. At least 843 of 1,399 alerts were that, and
  each made a path "known" where nothing had ever run. `tests/test_probe_events.py`.
- **Baselines learn the program (`mm->exe_file`), not `comm`,** which any thread sets for itself.
  A change to what is learned raises `STATE_VERSION`, and learning starts again.
- **The gate holds the event database open** (`db.hold_open`), and readers go through
  `security/readonly_db.py`. SQLite removes `-wal` and `-shm` with the last connection, and a reader
  without write access then cannot open the file. The dashboards showed that as zero events.
  `tests/test_readonly_db.py`. → **A reading that failed is `None` and shown as unreadable, never 0.**
- **A decoy hit is `observed`.** The installed unit has no `CAP_SYS_PTRACE`, cannot read the reader's
  sockets, and so blocks nobody. Do not write "blocked" without the gate's answer, and do not add the
  capability: the owner decided on 2026-12-29 that automatic blocking stays off, because it would
  cut off the API of an agent they run themselves.
- **A block is two rules in one `nft` command,** and `kaia_block_rule_count` counts one of them.
- **The tripwire's unit cannot filter `execve`:** systemd needs it to start the program (203/EXEC).
  `NoExecPaths=` does that job. The gate asks and the sensor answers; keep `connect` filtered.
  Everything a sensor says is untrusted, signed or not.
- **A unit file is proven by starting it.** The two mistakes in this change that no test had caught
  were found by running the units on the host's kernel in a throwaway virtual machine.

## Fixes that must not be reverted (2026-12-30)

- **`#1001 ALL=(ALL) …` in sudoers is a rule for a user number, not a comment**
  (`privilege_watch.py`). `tests/test_watch_repairs.py`.
- **A bait file is watched by inode, so it is looked at again every 30 s** (`honeypot.py`). Through
  `BindReadOnlyPaths` a replaced canary still shows the old file: only `st_nlink == 0` tells.
- **The exec probe's directory parts are `u8`, not `char`** (`ebpf_telemetry.py`). Python cuts a
  `char` array at its first zero byte, which loses everything after the first part.
- **Watchers save what they have seen only after the report was delivered** (`persistence_watch.py`),
  and keep the old text until then. Otherwise a report that has to be repeated has forgotten why.
- **A capability on a packaged file is judged by change time against install date**
  (`package_attestation.py`). pacman does not record capabilities; do not add an exception list.
- **`security/persistence_watch.py` treats a drop-in for one of Kaia's units as suspicious, and in the
  home only for `kaia-notify`.** The owner has other units of their own whose names begin with `kaia-`.
- **`PYTHONPYCACHEPREFIX` in the gate's unit:** a planted `.pyc` with the source's date and size runs in
  its place, and the hash of the source stays right.
- **A display's collector survives a failed round** (`kaia_dashboard.Collector`), unknown is `None`, and
  the HUD measures the time since the last snapshot itself. `tests/test_unknown_is_not_zero.py`.
- **`kaia-lockdown.sh` locks down with every argument except exactly `--check`.**
- **One alarm per temporary folder and day** (`behaviour_baseline.work_folder`), decided by the owner. It
  covers only named folders below `/tmp` and `/var/tmp`, by their exact name, with a rate cap of its own;
  every program is still recorded. Do not widen it to `/dev/shm`, the home directory or loose files.
- The new watches only report. Like the privilege watch they never call `trigger_lockdown`.

## Reviewed and correct — do not "fix"

- **Single-use capability tokens** (#86). Every production caller
  (`core/web_bridge.py`, `kaia_dashboard.py`, `security/honeypot.py`, `main.py`)
  mints a fresh token per request, so durable consumption breaks nothing. The
  `consumed_capability_tokens` table is never pruned on purpose: pruning by
  wall-clock time lets a clock rollback revive a used token.
- **HostExecutor executable allowlist** (#89). `execute_script` at lattice level
  `none` builds `[script_path]`, which is not on the allowlist — but the
  mandatory `systemd-run` cgroup wrapper is always prepended (or the call fails
  closed), so `argv[0]` is always allowlisted. The PR's claim that every call
  site uses `SYSTEM_BINARIES` is true only because of that wrapper; keep it
  mandatory.

## Host context

The gate is deployed: `kaia-policy-gate.service` runs `/opt/kaia/security/policy_gate.py` from a
root-owned copy, with state in `/var/lib/kaia`. Its tamper detector hashes the tree it runs from
(`core.config.BASE_DIR`) every 30 s and a mismatch locks the network down, so never edit `/opt/kaia`
while it runs; this checkout is the source and is safe to edit. Deploy with the sequence in
`docs/OPERATIONS.md` (stop, `sudo scripts/install_services.sh`, start); the owner runs the sudo
steps. Check `systemctl cat kaia-policy-gate` before assuming which tree is live. Root's
`/usr/bin/python3` lacks packages the user's `~/.local` supplies: check imports as root with
`env -i /usr/bin/python3 -s -c "import X"`.

The owner's machine runs both `ufw` and `nftables.service`. `nftables.service`
starts about 2 s after ufw at boot and `/etc/nftables.conf` begins with
`flush ruleset`, so ufw's rules do not survive boot there; nftables.conf is the
effective firewall. Recovery code must not assume ufw is the firewall.
