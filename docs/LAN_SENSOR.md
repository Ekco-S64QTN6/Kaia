# Network tripwire

A small program for a spare computer on your network: a Raspberry Pi, an old laptop, anything that
runs Python 3.9 and systemd. It listens on ports that nobody has a reason to touch and offers
nothing real behind them. Whoever connects is looking around, so one contact is enough for an alert.

Kaia's other decoys sit on the computer she protects. This one catches what those cannot: something
that is already on your network and moves on to the next machine. That includes a program on **your
own computer**, such as an AI agent that was talked into scanning the network. For that case the
alert names the program:

```text
LAN TRIPWIRE: 192.168.7.2 (this computer) knocked on sparrow: port 23 (telnet); by nmap (PID 4711); said "root"
```

## Setting one up

As yourself, from the checkout. The account on the other computer needs `sudo` there.

```bash
scripts/kaia_lan_sensor.py install pi@192.168.7.21 sparrow
```

It copies the program over ssh, starts it, asks it for news once, and prints a line for `.env`:

```text
KAIA_LAN_SENSORS=sparrow=192.168.7.21:7117
```

Then deploy with `sudo scripts/kaia-deploy-verify.sh`. Several tripwires are separated by commas.
Give the address and not the name: the gate runs as root and does not depend on name lookups. Only
private addresses are accepted.

| | |
|:--|:--|
| `kaia_lan_sensor.py check` | Ask every tripwire now. The gate still hears everything afterwards |
| `kaia_lan_sensor.py remove pi@192.168.7.21` | Take it off again, nothing stays behind |
| `install … --watch 21,23,445` | Other ports than the usual fourteen. Ports in use there are skipped and named |

**Test it** with `nc 192.168.7.21 23` from another computer. The alert arrives within 15 seconds.

## What you will see

`lan_honeypot_contact`, level critical: who, which ports, and the first line of what they sent. A
scan of many ports is one event. A visitor who keeps knocking is reported again after ten minutes,
or at once for a port that is new. The `lan_sensors` control says `degraded` when a tripwire does
not answer, so a computer that is switched off is visible and is not an alarm.

It is **alert only**. The gate blocks nobody because of it: an address on a local network is easy to
fake, and the answer to a contact is to go and look at that machine.

A vulnerability scanner, a network inventory, or a router that probes its clients will trip it too.

## Why a stranger may talk to it

The program is made to be attacked, so it is built to be worth nothing:

- It runs as a throwaway user whose only privilege is to listen on low ports. The file system is
  read-only, home folders are hidden, and there is no shell or other program it could start.
- The kernel refuses it every outgoing connection (`connect` is filtered). Taken over, it cannot
  reach the next machine.
- What a visitor sends is cut to 120 characters, never run, never written to disk, and cleaned of
  control characters before anybody sees it. It talks to 64 visitors at a time, for five seconds
  each, and one address on one port is one entry a minute.
- **The gate asks and the tripwire answers**, never the other way round. The computer you protect
  needs no open port, and a tripwire cannot start a conversation with it.
- Questions and answers are signed with a key of the tripwire's own, derived from the gate's signing
  secret. The key cannot be turned back into the secret, and is no use for another tripwire or for a
  command to the gate. Every answer is tied to its question, so an old one cannot be played again.
- The gate treats the answer as untrusted even when it is signed. A tripwire that somebody took over
  can stay silent or invent visitors. It cannot do anything else.

Answers are signed and not encrypted: someone who can listen in on the network can read which
address knocked where. The last thousand contacts are kept in memory and are gone after a restart of
the tripwire; what the gate has collected by then is in its event history.
