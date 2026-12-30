"""Compile the real eBPF program with the local kernel headers.

From 2026-10-25 to 2026-11-01 one missing header (`<net/sock.h>`) made the whole
program fail to compile, and every probe, honeypot watching included, was off
without a test noticing: the other eBPF tests only read the C source as text.

This test runs BCC's clang front end over `bpf_text` and fails on any compiler
error. It skips where BCC or kernel headers are absent (GitHub's runners), so it
guards local development, not CI.

Unprivileged, BCC cannot read the tracepoint formats under tracefs, so
`TRACEPOINT_PROBE` argument types would stay incomplete. The test renames those
probes to plain functions over a stand-in argument struct with the fields the
program uses; every probe body is then type-checked against the real kernel
headers. BCC then stops at map creation (EPERM), before code generation: the
512-byte stack limit, the verifier and attachment are still proven only by
loading on the host (DEPLOYMENT_CHECKLIST step 3).
"""

import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

CHILD = r"""
import re, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/core"]
from bcc import BPF
from security.ebpf_telemetry import bpf_text

stub = '''
struct kaia_tp_args {
    u64 __pad; int __syscall_nr; int dfd;
    const char *filename; const char *pathname; int flags; int data_loc_filename;
    unsigned int taints; int data_loc_name; int cmd; void *uattr;
    int newstate; u16 sport; u16 family; u8 saddr[4]; u8 saddr_v6[16];
};
'''
src = re.sub(r"TRACEPOINT_PROBE\((\w+), (\w+)\)",
             r"int kaia_tp__\1__\2(struct kaia_tp_args *args)", bpf_text)
marker = "#include <linux/binfmts.h>\n"
assert marker in src
src = src.replace(marker, marker + stub, 1)
try:
    BPF(text=src)
    print("BCC-RESULT: loaded")
except Exception as e:
    print("BCC-RESULT:", e)
"""

STUB_FIELDS = {"filename", "pathname", "flags", "data_loc_filename", "taints", "data_loc_name", "cmd", "uattr",
               "newstate", "sport", "family", "saddr", "saddr_v6"}


def _bcc_available() -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", "import bcc"], capture_output=True, timeout=30)
    except Exception:
        return False
    return r.returncode == 0


def test_stub_covers_every_tracepoint_argument_the_program_reads():
    from security.ebpf_telemetry import bpf_text
    used = set(re.findall(r"args->(\w+)", bpf_text))
    assert used <= STUB_FIELDS, f"add {used - STUB_FIELDS} to the stand-in struct in CHILD"


@pytest.mark.skipif(not _bcc_available(), reason="BCC python bindings not installed")
@pytest.mark.skipif(
    not os.path.isdir(f"/lib/modules/{platform.release()}/build"),
    reason="kernel headers for the running kernel not installed",
)
@pytest.mark.skipif(os.geteuid() == 0, reason="as root this would load and attach the probes")
def test_bpf_program_compiles_against_local_kernel_headers():
    env = dict(os.environ, KAIA_CAPABILITY_TOKEN_SECRET="ci-test-secret")
    r = subprocess.run(
        [sys.executable, "-c", CHILD, str(REPO)],
        capture_output=True, text=True, timeout=300, env=env,
    )
    out = r.stdout + r.stderr
    errors = re.findall(r"^\S+:\d+:\d+: error: .*$", out, re.MULTILINE)
    assert not errors, "eBPF program does not compile:\n" + "\n".join(errors) + "\n\n" + out[-4000:]

    # Past the front end, an unprivileged BCC fails creating the first map.
    assert "BCC-RESULT:" in out, out[-4000:]
    assert re.search(r"could not open bpf map: \w+, error: Operation not permitted", out), out[-4000:]


def test_connect_entries_read_the_requested_endpoint(tmp_path):
    """Exercise the actual probe body before the socket has a destination."""
    import shutil
    from security.ebpf_telemetry import bpf_text

    if not shutil.which("cc"):
        pytest.skip("C compiler unavailable")
    structure = bpf_text.split("struct tcp_connect_event_t {", 1)[1].split("};", 1)[0]
    probe = bpf_text.split("int probe_tcp_v4_connect(", 1)[1].split("int probe_tcp_retransmit_skb(", 1)[0]
    assert "probe_tcp_v6_connect(" in probe     # both entry probes are exercised below
    harness = r"""
#include <arpa/inet.h>
#include <linux/in6.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>

#define PROGRAM_LEN 32
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
struct pt_regs;
struct sock { struct { u32 skc_daddr; u16 skc_dport; } __sk_common; };
#define bpf_probe_read_kernel(dst, n, src) (memcpy(dst, src, n), 0)
#define bpf_get_current_pid_tgid() (9ULL << 32)
#define bpf_get_current_comm(p, n) memset(p, 0, n)
#define bpf_ntohs ntohs
#define bpf_htonl htonl
#define bpf_get_current_task() 0
struct task_struct;
static void read_program(struct task_struct *task, char *dst) { strcpy(dst, "curl"); }
#define count_drop(i) assert(0)
struct tcp_connect_event_t {""" + structure + r"""};
static struct tcp_connect_event_t result;
static unsigned count;
static int emit(struct tcp_connect_event_t *event, size_t n, int flags) {
    result = *event;
    count++;
    return 0;
}
struct { int (*ringbuf_output)(struct tcp_connect_event_t *, size_t, int); }
    tcp_connect_events = { emit };
int probe_tcp_v4_connect(""" + probe + r"""
int main(void) {
    struct sock sk = {0};
    struct sockaddr_in requested = { .sin_family = AF_INET, .sin_port = htons(8443) };
    assert(inet_pton(AF_INET, "192.0.2.17", &requested.sin_addr) == 1);
    struct sockaddr *addr = (struct sockaddr *)&requested;
    probe_tcp_v4_connect(NULL, &sk, addr, sizeof requested);
    assert(count == 1 && result.daddr == requested.sin_addr.s_addr && result.dport == 8443);
    probe_tcp_v4_connect(NULL, &sk, addr, sizeof requested - 1);
    requested.sin_family = AF_INET6;
    probe_tcp_v4_connect(NULL, &sk, addr, sizeof requested);
    assert(count == 1);
    assert(!result.is_v6 && strcmp(result.program, "curl") == 0);

    struct sockaddr_in6 six = { .sin6_family = AF_INET6, .sin6_port = htons(443) };
    assert(inet_pton(AF_INET6, "2001:db8::17", &six.sin6_addr) == 1);
    addr = (struct sockaddr *)&six;
    probe_tcp_v6_connect(NULL, &sk, addr, sizeof six);
    assert(count == 2 && result.is_v6 && result.dport == 443);
    assert(memcmp(result.daddr6, &six.sin6_addr, 16) == 0);
    probe_tcp_v6_connect(NULL, &sk, addr, 23);      // shorter than the kernel accepts
    // A mapped address goes on to tcp_v4_connect: one connection, one event.
    assert(inet_pton(AF_INET6, "::ffff:192.0.2.17", &six.sin6_addr) == 1);
    probe_tcp_v6_connect(NULL, &sk, addr, sizeof six);
    assert(count == 2);
}
"""
    binary = tmp_path / "connect"
    subprocess.run(["cc", "-x", "c", "-", "-o", str(binary)], input=harness, text=True,
                   check=True, timeout=20)
    subprocess.run([str(binary)], cwd=tmp_path, check=True, timeout=5)
