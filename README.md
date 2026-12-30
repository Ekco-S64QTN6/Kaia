# Kaia — hardened AI security agent for Linux

[![Platform](https://img.shields.io/badge/platform-Arch%20Linux-informational)](#)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE.md)
[![Regressions](https://github.com/Ekco-S64QTN6/Kaia/actions/workflows/security-regressions.yml/badge.svg?branch=main)](https://github.com/Ekco-S64QTN6/Kaia/actions/workflows/security-regressions.yml?query=branch%3Amain)

Kaia is a local-first, zero-trust AI agent that monitors, analyses and defends a Linux host while
treating everything the language model says as untrusted input. The model proposes; a
deterministic, out-of-process Policy Gate decides; a hardened executor acts. The model never gets a
shell.

> *Can an AI help defend a Linux system without becoming a security risk itself?*

## The five axioms

1. **LLM output is untrusted.** Every proposed action, privilege and script is unverified data.
2. **Every action is schema-validated.** A deterministic host process validates structured intents (Pydantic) before evaluating them.
3. **The host decides, not the model.** No model is involved in authorising execution or matching paths.
4. **Policy and personality are decoupled.** Permissions never depend on rapport, affinity or the agent's mood.
5. **Every boundary fails closed**, with tests for its failure behaviour.

## How an action runs

```
   [ Operator ] ──► [ Intent classifier ] ──► [ LLM planner ]
                                                     │  structured intent (action, args, justification)
                                                     ▼
                    [ Capability tokens ] ──► [ Policy Gate ]   out of process, deterministic
                                                     │  approved schema only
                                                     ▼
                                           [ Host executor ]
                                     ┌───────────────┴───────────────┐
                                     ▼                               ▼
                          Bubblewrap sandbox              state change behind strict
                        (isolated filesystem)              path validation
```

## What is built

| Area | |
|:--|:--|
| **Policy Gate** | Typed schemas, short-lived HMAC-signed capability tokens scoped to a target, with timezone-aware issue/expiry timestamps, a 3,600-second maximum lifetime and durable single-use replay protection, a permission lattice, Unix-socket IPC, an append-only audit ledger, exact registered executable-path allowlisting for NUL-free argv execution and symlink-resistant atomic workspace writes |
| **Firewall** | Block and unblock through the gate, in both directions; a drill that proves it on the installed host and rehearses a lockdown; unblock removes only Kaia's exact nftables handles; boot replay folds the ledger so a removal stays removed |
| **Integrity** | A trusted, operator-recorded baseline loaded without following symlinks; regular single-link file checks and root-owned private permissions in system mode; tamper detection with alert latching and a lockdown circuit breaker |
| **Telemetry** | eBPF (program starts, programs run from memory, openat2, TCP connect/retransmit and new listeners over IPv4 and IPv6, gains of root at `commit_creds`, module and BPF loads, io_uring, deletions) and fanotify file monitoring with same-descriptor YARA scanning |
| **Start-up and hiding** | Everything that starts by itself is watched for changes: units, timers, udev, shell profiles, cron, PAM, polkit, `/usr/local`, and the owner's home from the desktop side. Hidden processes, hidden modules, unexplained kernel taint and pinned BPF objects are looked for |
| **Discovery and intel** | Passive ARP, mDNS, LLMNR, SSDP and NBNS/NBSTAT response records from the wire; InternetDB enrichment; pacman transaction monitoring |
| **Supply chain and secrets** | pacman transactions recorded; setuid binaries, PAM, the loader and the executor's binaries attested against pacman's records every 6 h; unowned setuid files found; AUR recipes [read before they are built](docs/OPERATIONS.md#before-building-an-aur-package); Kaia's own state, logs and tree scanned for the signing secret and common credentials |
| **Decoys** | Non-destructive filesystem honeypots that only ever remove what they created, canary files, and a [network tripwire](docs/LAN_SENSOR.md) for a spare computer such as a Raspberry Pi |
| **Notifications** | Critical events, failed controls and a daily all-quiet line on the owner's desktop, from an unprivileged program without network access |
| **Control health** | Every control reports active / degraded / off / failed with heartbeats; the gate publishes it, the HUD shows it, and an unprivileged timer outside the gate flags a hung gate, a dead control or a failed boot unit |
| **Operator HUD** | A loopback web HUD — telemetry waterfall, discovery radar, token widget, the Kaia codec avatar and a command console — behind a strict self-hosted CSP and Host/Origin checks; and a curses dashboard |

Each claim is at the level the code and its tests support. Kernel-dependent controls (eBPF,
fanotify, nftables, systemd) are only proven on the deployed host. What is left, starting with that
host verification: **[docs/ROADMAP.md](docs/ROADMAP.md)**.

## Quick start

Arch Linux, PostgreSQL, Bubblewrap, nftables and [Ollama](https://ollama.com).

```bash
sudo pacman -S python python-pip postgresql bubblewrap nftables
sudo systemctl enable --now postgresql
sudo -u postgres createuser --pwprompt kaiauser && sudo -u postgres createdb -O kaiauser kaiadb

python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Put the database credentials and a fresh signing secret in `.env`:

```bash
export KAIA_DB_USER="kaiauser" KAIA_DB_PASS="…" KAIA_DB_HOST="localhost" KAIA_DB_NAME="kaiadb"
export KAIA_CAPABILITY_TOKEN_SECRET="…"   # exactly 64 hex characters: openssl rand -hex 32
```

The installer rejects a missing key, a malformed one, and the historically leaked one. Then:

```bash
./scripts/activate_kaia_env.sh     # check services and open the terminal dashboard
.venv/bin/python main.py          # conversational CLI with Ollama running
```

The CLI uses `gemma3:12b` and `nomic-embed-text:latest` by default. If PostgreSQL
is unavailable, chat continues without saved history or memory. For a memory search,
the model can propose filters over the current Linux user's facts, preferences or
history. Kaia builds the read-only query locally. It supports counts and lists of
up to 50 rows with 500 characters per text field. Model-generated SQL is rejected.

Country annotations on blocked IPs need a free MaxMind key: `MAXMIND_LICENSE_KEY=… ./scripts/update_geoip.sh`.

Dashboards, two separate programs:

```bash
.venv/bin/python kaia_dashboard.py   # the terminal TUI (curses)
./kaia-hud                           # the HUD as a desktop app (GTK + WebKitGTK window, no browser)
./kaia-hud --install-desktop         # add "Kaia Sentinel" to the application menu
```

In the terminal dashboard, type `help` and press Enter. Use Page Up and Page Down to
review output. F2 clears the log view, F3 pauses or resumes it, F4 cycles filters and
F5 redraws the screen. Press Q at an empty prompt to quit.

Both dashboards accept `block <ip>` and `unblock <ip>`. Add the exact protocol and
port to manage a narrower rule, for example `unblock 203.0.113.42 tcp/443`.
Omitting the scope removes only the IP-wide rule. Use `list recent blocks` to check.

**Deploying for real** — a root-owned copy under `/opt/kaia`, state under `/var/lib/kaia`, a trusted
baseline, the systemd units — is in [Operations](docs/OPERATIONS.md), with the acceptance tests in
the [deployment checklist](docs/DEPLOYMENT_CHECKLIST.md).

The capability-token signing secret is an authorization root; [Operations](docs/OPERATIONS.md#capability-token-trust-and-rotation) documents its custody, limitations and rotation.

> **Stop the Policy Gate before editing the tree it runs from.** Tamper detection re-hashes its core
> files every 30 seconds in the directory the gate was started from (`/opt/kaia` once deployed; the
> checkout only when the gate runs from it); an edit there while it runs is indistinguishable from an
> intruder and triggers a lockdown that drops all traffic. Editing a checkout the gate does not run
> from is safe. For deployment, stop the gate, install, review the deployed changes and
> record the trusted baseline **before starting the gate**. Follow [Operations](docs/OPERATIONS.md).
> For emergency recovery use `sudo ~/kaia-panic-unlock.sh` (see
> [Operations](docs/OPERATIONS.md#if-the-network-goes-down-unexpectedly)).

## Tests

```bash
python -m pip install -r requirements-test.txt
bash scripts/run_ci_tests.sh
```

GitHub Actions uses the same test list. Where supported, the nftables lifecycle test
uses disposable network namespaces. BCC/eBPF, fanotify, the installed firewall manager,
systemd and privileged recovery still need target-host checks.

## Documentation

| | |
|:--|:--|
| [Architecture specification](docs/master_plan.md) | Invariants, component design, and the implementation status in §10.5 |
| [Roadmap](docs/ROADMAP.md) | What is left, host verification first |
| [Operations](docs/OPERATIONS.md) | Deployment, privileges, capability-token trust and rotation, the ledger, block persistence, lockdown recovery and the baseline |
| [Network tripwire](docs/LAN_SENSOR.md) | A decoy on a spare computer: setup, what it reports, and why it is safe to leave exposed |
| [Deployment checklist](docs/DEPLOYMENT_CHECKLIST.md) | Step-by-step acceptance tests for a deployed host |
| [Security review process](docs/security_review_process.md) | What a security change needs before it merges |
| [Documentation map](docs/README.md) | Which document is authoritative for what |

## Repository layout

```text
core/        configuration, CLI orchestration, the web bridge and HUD (core/web/static/)
security/    Policy Gate, host executor, tamper detection, eBPF, FIM, threat intel, supply chain
sensor/      the network tripwire that runs on a spare computer
scripts/     install, baseline, lockdown and recovery, maintenance
tests/       security, IPC, dashboard and regression tests
docs/        specification, roadmap, operations, checklists, design references
```

## License

[MIT](LICENSE.md). Third-party dependencies are listed in [NOTICE.md](NOTICE.md).
