import os
import re
import stat
import time
import socket
import struct
import ctypes
import logging
import threading
from collections import deque
from security import control_health

logger = logging.getLogger(__name__)

# Bound pending honeypot detections separately from the bounded dashboard histories.
HONEYPOT_HITS_MAX_ENTRIES = 1000
# Newest outbound destination per process, for describing who read a decoy.
LAST_PEER_MAX_ENTRIES = 2048

# Order matches the count_drop() indexes in bpf_text.
RINGBUF_STREAMS = (
    "exec_events", "tcp_connect_events", "tcp_retransmit_events", "privilege_events",
    "openat2_events", "honeypot_events", "delete_events", "kernel_events",
)
RINGBUF_DROP_REPORT_INTERVAL = 30.0


def _text(raw) -> str:
    """A fixed-size C string from a probe."""
    return bytes(raw).split(b"\0", 1)[0].decode("utf-8", "ignore")


def _is_loopback(address: str) -> bool:
    return address.startswith("127.") or address == "::1"


# What telemetry_sanitizer.py lets through in a path, plus what real names use.
_ODD_BYTE = re.compile(rb"[^A-Za-z0-9_./+:@,=~%#-]")


def exact_text(raw) -> str:
    """A name from the kernel, unmistakable: any other byte is shown as \\xNN.

    The sanitizer drops the characters it does not allow, which is right for
    display and wrong for judging: "/usr/bin/l\x01s" became the well-known
    "/usr/bin/ls", and g++ became g. What the baselines learn and compare must
    differ whenever the names differ.
    """
    data = bytes(raw).split(b"\0", 1)[0]
    return _ODD_BYTE.sub(lambda m: b"\\x%02x" % m.group()[0], data).decode("ascii")


# Layout of exec_event_t.dir in bpf_text.
DIR_PARTS, DIR_PART_LEN, DIR_CUT = 8, 40, 0x100
DIR_NONE, DIR_CWD, DIR_EXE = 0, 1, 2


class MountTable:
    """Where a (device, path inside that file system) sits in this computer's tree.

    The kernel probe can only walk up to the top of a file system. pid 1's mount
    table says where that top is mounted, and which part of it (btrfs
    subvolumes, bind mounts). The gate's own table would not do: its /home is empty.
    """

    REFRESH = 30.0

    def __init__(self, path: str = "/proc/1/mountinfo", clock=time.monotonic):
        self._path, self._clock = path, clock
        self._mounts, self._read_at = {}, -1e18

    def _load(self) -> None:
        self._read_at = self._clock()
        mounts = {}
        try:
            with open(self._path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    fields = line.split()
                    major, minor = fields[2].split(":")
                    root, point = (re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), x) for x in fields[3:5])
                    mounts.setdefault((int(major) << 20) | int(minor), []).append((root, point))
        except (OSError, ValueError, IndexError) as e:
            if self._mounts:
                logger.warning("Could not read the mount table again: %s", e)
            return
        self._mounts = mounts

    def locate(self, dev: int, inside: str):
        """The absolute path, or None when this device is mounted nowhere here (a container)."""
        if dev not in self._mounts or self._clock() - self._read_at > self.REFRESH:
            if self._clock() - self._read_at > 1.0:
                self._load()
        best = None
        for root, point in self._mounts.get(dev, ()):
            top = root.rstrip("/")
            if inside == top or inside.startswith(top + "/") or not top:
                if best is None or (len(top), -len(point)) > (len(best[0]), -len(best[1])):
                    best = (top, point)
        if best is None:
            return None
        return (best[1].rstrip("/") + inside[len(best[0]):]) or "/"


def program_path(filename: str, dir_kind: int, parts: list, cut: bool, dev: int, mounts) -> str:
    """The path of a started program that means the same thing everywhere.

    ``./run`` says nothing: once one had been seen, every other ``./run`` counted
    as known. The probe adds the working directory (or, for /proc/self/exe and
    /dev/fd/N, the file itself). What cannot be placed keeps its last directories
    after "..." and is never taken for a system path.
    """
    if dir_kind not in (DIR_CWD, DIR_EXE):
        return filename
    inside = "/" + "/".join(reversed(parts))
    place = None if cut else mounts.locate(dev, inside)
    if place is None:
        place = ".../" + "/".join(reversed(parts)) if parts else "..."
    if dir_kind == DIR_EXE:
        return place
    joined = os.path.normpath(place + "/" + filename)
    return joined if joined.startswith(("/", "...")) else ".../" + joined.lstrip("./")


def loaded_modules(path: str = "/proc/modules") -> list:
    """Names of the kernel modules loaded now."""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return [line.split(" ", 1)[0] for line in f if line.strip()]
    except OSError as e:
        logger.warning("Cannot list the loaded kernel modules: %s", e)
        return []


# kernel_event_t.kind in bpf_text.
KERNEL_MODULE, KERNEL_BPF, KERNEL_IO_URING, KERNEL_LISTEN = 1, 2, 3, 4


def ancestry(pid: int, proc_root: str = "/proc", depth: int = 5) -> list:
    """Names of ``pid`` and its ancestors, nearest first, stopping before init."""
    names = []
    while pid > 1 and len(names) < depth:
        try:
            with open(os.path.join(proc_root, str(pid), "stat"), encoding="utf-8", errors="replace") as f:
                stat_line = f.read(4096)
            names.append(stat_line[stat_line.index("(") + 1:stat_line.rindex(")")])
            pid = int(stat_line[stat_line.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return names


def kernel_build_tree_present(release: str = None, modules_root: str = "/lib/modules") -> bool:
    """BCC compiles against /lib/modules/<release>/build. On Arch, upgrading the
    kernel package deletes the running kernel's tree, so until a reboot the
    probes cannot be (re)compiled (#104). /sys/kernel/kheaders is the fallback."""
    release = release or os.uname().release
    return (os.path.isdir(os.path.join(modules_root, release, "build"))
            or os.path.exists("/sys/kernel/kheaders.tar.xz"))

# Kprobes are attached one by one, not by BCC's kprobe__ auto-attach: with
# auto-attach, one symbol missing or inlined on a kernel made BPF() raise and
# took down every probe, honeypot watching included. Tracepoints (stable
# syscall ABI) still auto-attach. (function in bpf_text, kernel symbol, what is lost)
KPROBES = (
    ("probe_security_file_open", "security_file_open",
     "honeypot inode matching (relative paths, ./x, grep -r)"),
    ("probe_tcp_v4_connect", "tcp_v4_connect", "outbound IPv4 connection telemetry"),
    ("probe_tcp_v6_connect", "tcp_v6_connect", "outbound IPv6 connection telemetry"),
    ("probe_tcp_retransmit_skb", "tcp_retransmit_skb", "retransmission telemetry"),
)
# Attached together or not at all: commit_creds without the exec marker would
# classify every sudo as an unexpected root gain.
PRIVILEGE_KPROBES = (
    ("probe_security_bprm_committing_creds", "security_bprm_committing_creds"),
    ("probe_commit_creds", "commit_creds"),
)

# privilege_event_t.kind values (PRIV_KIND_* in bpf_text).
PRIV_KIND_SETUID_EXEC = 1
PRIV_KIND_NO_PRIOR_ROOT = 2

# Security event types for a gain of root seen at commit_creds().
PRIV_EVENT_SETUID_EXEC = "privilege_setuid_exec"
PRIV_EVENT_SETUID_EXEC_UNUSUAL = "privilege_setuid_exec_unusual"
PRIV_EVENT_UNEXPECTED = "privilege_escalation_unexpected"
PRIV_ALERT_EVENTS = (PRIV_EVENT_UNEXPECTED, PRIV_EVENT_SETUID_EXEC_UNUSUAL)
# Database records of routine set-user-ID execs per minute (sudo, su, pkexec).
PRIV_ROUTINE_RECORDS_PER_MINUTE = 60

# Where Arch installs its set-user-ID programs (sudo, su, passwd, pkexec,
# fusermount3, the polkit and dbus helpers). bprm->filename is the path as
# passed to execve, so a relative path is never "usual".
SYSTEM_SETUID_PREFIXES = ("/usr/bin/", "/usr/lib/", "/usr/sbin/", "/usr/libexec/")
_CLEAN_EXEC_PATH = re.compile(r"[A-Za-z0-9_./+-]{1,200}")


def classify_privilege_gain(kind: int, exec_path: str) -> str:
    """Event type for a root gain reported by the commit_creds probe.

    A set-user-ID exec is how sudo, su and pkexec work; it is recorded, and only
    flagged when the binary is outside the system directories. A gain outside
    execve by a task that held root in none of uid/euid/suid cannot come from
    the setuid family without CAP_SETUID: it is the shape of a kernel privilege
    escalation (prepare_kernel_cred/commit_creds), and of nothing routine.
    Unknown kinds are treated as unexpected, never as routine.
    """
    if kind == PRIV_KIND_SETUID_EXEC:
        # Judge the raw path: sanitizing first could strip characters out of an
        # unusual path until it looked like a system one.
        if (
            _CLEAN_EXEC_PATH.fullmatch(exec_path or "")
            and exec_path.startswith(SYSTEM_SETUID_PREFIXES)
            and "/." not in exec_path
        ):
            return PRIV_EVENT_SETUID_EXEC
        return PRIV_EVENT_SETUID_EXEC_UNUSUAL
    return PRIV_EVENT_UNEXPECTED

HAS_BCC = False
try:
    from bcc import BPF
    HAS_BCC = True
except ImportError:
    logger.warning("BCC/BPF compiler collection python bindings not found. eBPF telemetry is disabled (falling back to psutil).")

# BPF C code
bpf_text = """
#include <uapi/linux/ptrace.h>
#include <linux/sched.h>
#include <linux/fs.h>
#include <linux/in.h>
#include <linux/in6.h>
// struct sock (tcp_v4_connect / tcp_retransmit_skb probes). Without it newer
// kernels leave the type incomplete and the WHOLE program fails to compile,
// which silently disabled every probe, honeypots included.
#include <net/sock.h>
// struct cred / kuid_t and struct linux_binprm, for the commit_creds probe.
#include <linux/cred.h>
#include <linux/binfmts.h>
// Where a program was started from, for the exec probe.
#include <linux/fs_struct.h>
#include <linux/dcache.h>

// Events travel through BPF ring buffers: one buffer per stream shared by all
// CPUs, charged to the memory cgroup rather than RLIMIT_MEMLOCK. The old
// per-CPU perf buffers (BCC default: 8 pages x 12 CPUs) overflowed in every
// exec/unlink burst (package builds, pip installs) and BCC only printed an
// anonymous "Possibly lost N samples". A full ring now increments a per-stream
// counter that Python reports by name. Index order = RINGBUF_STREAMS in Python.
BPF_PERCPU_ARRAY(ringbuf_drops, u64, 8);

static __always_inline void count_drop(u32 stream) {
    u64 *n = ringbuf_drops.lookup(&stream);
    if (n) {
        (*n)++;
    }
}

// Who a task really is. comm belongs to a *thread* and anything may set it:
// Python 3.14 calls its main thread "MainThread", GLib workers are "pool-17",
// and prctl(PR_SET_NAME) lets an intruder pick "firefox". The baselines need a
// stable identity, so they get the file name of the program being executed.
#define PROGRAM_LEN 32
static __always_inline void read_program(struct task_struct *task, char *dst) {
    struct mm_struct *mm = NULL;
    struct file *exe = NULL;
    struct dentry *entry = NULL;
    const unsigned char *name = NULL;
    bpf_probe_read_kernel(&mm, sizeof(mm), &task->mm);
    if (!mm) {
        return;  // kernel thread
    }
    bpf_probe_read_kernel(&exe, sizeof(exe), &mm->exe_file);
    if (!exe) {
        return;
    }
    bpf_probe_read_kernel(&entry, sizeof(entry), &exe->f_path.dentry);
    if (!entry) {
        return;
    }
    bpf_probe_read_kernel(&name, sizeof(name), &entry->d_name.name);
    if (name) {
        bpf_probe_read_kernel_str(dst, PROGRAM_LEN, name);
    }
}

static __always_inline void read_parent(struct task_struct *task, u32 *pid, char *comm) {
    struct task_struct *parent = NULL;
    bpf_probe_read_kernel(&parent, sizeof(parent), &task->real_parent);
    if (!parent) {
        return;
    }
    bpf_probe_read_kernel(pid, sizeof(*pid), &parent->tgid);
    bpf_probe_read_kernel_str(comm, 16, &parent->comm);
}

// A directory entry and the ones above it, innermost first, up to the top of its
// file system. Returns how many were read, plus DIR_CUT when there were more.
#define DIR_PARTS 8
#define DIR_PART_LEN 40
#define DIR_CUT 0x100
static __always_inline u32 read_dir(struct dentry *entry, char *parts, u32 *dev) {
    struct super_block *sb = NULL;
    bpf_probe_read_kernel(&sb, sizeof(sb), &entry->d_sb);
    if (sb) {
        bpf_probe_read_kernel(dev, sizeof(*dev), &sb->s_dev);
    }
    #pragma unroll
    for (int i = 0; i < DIR_PARTS; i++) {
        struct dentry *up = NULL;
        const unsigned char *name = NULL;
        bpf_probe_read_kernel(&up, sizeof(up), &entry->d_parent);
        if (!up || up == entry) {
            return i;
        }
        bpf_probe_read_kernel(&name, sizeof(name), &entry->d_name.name);
        bpf_probe_read_kernel_str(parts + i * DIR_PART_LEN, DIR_PART_LEN, name);
        entry = up;
    }
    return DIR_PARTS | DIR_CUT;
}

// What dir holds: nothing (the path given was absolute), the working directory
// (it was relative), or the running file itself (it was /proc/self/... or /dev/fd/N).
#define DIR_NONE 0
#define DIR_CWD 1
#define DIR_EXE 2
struct exec_event_t {
    u32 pid;
    u32 uid;
    u32 ppid;
    u32 exe_links;   // 0: the running file has no name on any disk (memfd, or deleted)
    u32 dir_kind;
    u32 dir_count;
    u32 dir_dev;
    char comm[16];
    char pcomm[16];
    char exe_name[64];
    char filename[256];
    u8 dir[DIR_PARTS * DIR_PART_LEN];  // not char: Python would stop at the first name
};
BPF_RINGBUF_OUTPUT(exec_events, 256);  // 1024 KiB, shared by all CPUs

struct tcp_connect_event_t {
    u32 pid;
    char comm[16];
    char program[PROGRAM_LEN];
    u32 daddr;       // IPv4 destination; unused when is_v6
    u8 daddr6[16];
    u16 dport;
    u16 is_v6;
};
BPF_RINGBUF_OUTPUT(tcp_connect_events, 64);  // 256 KiB, shared by all CPUs

struct tcp_retransmit_event_t {
    u32 saddr;
    u32 daddr;
    u8 saddr6[16];
    u8 daddr6[16];
    u16 sport;
    u16 dport;
    u16 is_v6;
    u8 state;
};
BPF_RINGBUF_OUTPUT(tcp_retransmit_events, 16);  // 64 KiB, shared by all CPUs

// Privilege transitions are taken from commit_creds(), where every credential
// change is installed, not from setuid()/setreuid() syscall entry. Syscall
// entry saw only the requested uid: privilege *drops* (pacman -> alpm), calls
// that fail with EPERM, and processes that already were root, while missing
// setresuid() and every in-kernel change. Only a gain of root is reported:
// the old credential had no effective root, the new one has root uid or euid.
#define PRIV_KIND_SETUID_EXEC 1  // installed by execve of a set-user-ID binary
#define PRIV_KIND_NO_PRIOR_ROOT 2  // outside execve, and no root uid/euid/suid before
struct privilege_event_t {
    u32 pid;
    u32 kind;
    u32 old_uid;
    u32 old_euid;
    u32 old_suid;
    u32 new_uid;
    u32 new_euid;
    char comm[16];
    char filename[256];  // the executed binary, for PRIV_KIND_SETUID_EXEC
};
BPF_RINGBUF_OUTPUT(privilege_events, 16);  // 64 KiB, shared by all CPUs

// begin_new_exec() calls security_bprm_committing_creds(bprm) and then
// commit_creds(bprm->cred). The hook records which cred the exec is about to
// install; commit_creds() treats the change as an exec only when it installs
// exactly that cred. A leftover entry can never mark a later change as exec.
struct exec_cred_t {
    u64 bprm;
    u64 cred;
};
BPF_HASH(exec_creds, u32, struct exec_cred_t, 4096);

struct open_event_t {
    u32 pid;
    char comm[16];
    char filename[256];
    u32 flags;
    u32 uid;
    u32 ppid;        // decoy and canary hits only
    char pcomm[16];
};
BPF_RINGBUF_OUTPUT(openat2_events, 256);  // 1024 KiB: 256 KiB overflowed ~10x a day on the host
BPF_RINGBUF_OUTPUT(honeypot_events, 64);  // 256 KiB, shared by all CPUs

struct delete_event_t {
    u32 pid;
    char comm[16];
    char program[PROGRAM_LEN];
    char filename[256];
};
BPF_RINGBUF_OUTPUT(delete_events, 256);  // 1024 KiB, shared by all CPUs

// Rare things that only the kernel sees done, whoever does them. Kernel code: a
// module, or a BPF program (which is what this telemetry is, and what a modern
// rootkit is). io_uring: file work that never passes the syscalls watched above.
// Listening: a door opened to the network.
#define KERNEL_MODULE 1
#define KERNEL_BPF 2
#define KERNEL_IO_URING 3
#define KERNEL_LISTEN 4
struct kernel_event_t {
    u32 pid;
    u32 uid;
    u32 kind;
    u32 value;       // module: taint flags; BPF: program type; listen: port
    u32 is_v6;
    char comm[16];
    char program[PROGRAM_LEN];
    char name[64];   // module only
    u8 addr[16];     // listen only
};
BPF_RINGBUF_OUTPUT(kernel_events, 16);  // 64 KiB, shared by all CPUs

struct honeypot_key_t {
    char path[256];
};
BPF_HASH(honeypot_paths, struct honeypot_key_t, u32);

// Path matching above sees only the exact string handed to open(): "cat flag.txt"
// after a cd, "./flag.txt" or "grep -r" never equal an absolute decoy path.
// Matching the opened file's (device, inode) at the LSM open hook catches every
// route to it. The map value is the decoy's index; Python maps it back to a path.
struct honeypot_inode_t {
    u64 dev;
    u64 ino;
};
BPF_HASH(honeypot_inodes, struct honeypot_inode_t, u32);

int probe_security_file_open(struct pt_regs *ctx, struct file *file) {
    struct honeypot_inode_t key = {};
    key.ino = file->f_inode->i_ino;
    key.dev = file->f_inode->i_sb->s_dev;
    u32 *idx = honeypot_inodes.lookup(&key);
    if (!idx) {
        return 0;
    }
    struct open_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    data.flags = *idx | 0x80000000;
    data.uid = bpf_get_current_uid_gid();
    read_parent((struct task_struct *)bpf_get_current_task(), &data.ppid, data.pcomm);
    if (honeypot_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(5);  // honeypot_events
    }
    return 0;
}

// Programs that really started. sys_enter_execve also fires for every attempt
// that fails, and a shell or libc tries a name in each PATH directory: one "cc"
// became six first-seen "executables", which then counted as known, so a real
// file planted at one of those paths later would have gone unreported.
// This tracepoint fires only once an exec has succeeded, and covers execveat.
TRACEPOINT_PROBE(sched, sched_process_exec) {
    // Reserved in the buffer: this event is larger than the 512-byte BPF stack.
    struct exec_event_t *data = exec_events.ringbuf_reserve(sizeof(struct exec_event_t));
    if (!data) {
        count_drop(0);  // exec_events
        return 0;
    }
    __builtin_memset(data, 0, sizeof(*data));
    struct task_struct *task = (struct task_struct *)bpf_get_current_task();
    data->pid = bpf_get_current_pid_tgid() >> 32;
    data->uid = bpf_get_current_uid_gid();
    bpf_get_current_comm(&data->comm, sizeof(data->comm));
    read_parent(task, &data->ppid, data->pcomm);
    u32 name_offset = args->data_loc_filename & 0xFFFF;
    bpf_probe_read_kernel_str(&data->filename, sizeof(data->filename), (char *)args + name_offset);

    data->exe_links = 1;
    struct mm_struct *mm = NULL;
    struct file *exe = NULL;
    struct dentry *entry = NULL;
    bpf_probe_read_kernel(&mm, sizeof(mm), &task->mm);
    if (mm) {
        bpf_probe_read_kernel(&exe, sizeof(exe), &mm->exe_file);
    }
    if (exe) {
        struct inode *inode = NULL;
        const unsigned char *name = NULL;
        bpf_probe_read_kernel(&inode, sizeof(inode), &exe->f_inode);
        if (inode) {
            bpf_probe_read_kernel(&data->exe_links, sizeof(data->exe_links), &inode->i_nlink);
        }
        bpf_probe_read_kernel(&entry, sizeof(entry), &exe->f_path.dentry);
        if (entry) {
            bpf_probe_read_kernel(&name, sizeof(name), &entry->d_name.name);
            bpf_probe_read_kernel_str(&data->exe_name, sizeof(data->exe_name), name);
        }
    }
    char *f = data->filename;
    if (f[0] != '/') {
        struct fs_struct *fs = NULL;
        entry = NULL;
        bpf_probe_read_kernel(&fs, sizeof(fs), &task->fs);
        if (fs) {
            bpf_probe_read_kernel(&entry, sizeof(entry), &fs->pwd.dentry);
        }
        data->dir_kind = DIR_CWD;
    } else if ((f[1] == 'p' && f[2] == 'r' && f[3] == 'o' && f[4] == 'c' && f[5] == '/') ||
               (f[1] == 'd' && f[2] == 'e' && f[3] == 'v' && f[4] == '/' && f[5] == 'f')) {
        data->dir_kind = DIR_EXE;
    }
    if (data->dir_kind != DIR_NONE && entry) {
        data->dir_count = read_dir(entry, (char *)data->dir, &data->dir_dev);
    }
    exec_events.ringbuf_submit(data, 0);
    return 0;
}

int probe_tcp_v4_connect(struct pt_regs *ctx, struct sock *sk,
                         struct sockaddr *uaddr, int addr_len) {
    // At function entry sk does not yet contain the requested destination.
    // The second argument is the kernel copy of the caller's sockaddr.
    struct sockaddr_in requested = {};
    if (addr_len < (int)sizeof(requested) ||
        bpf_probe_read_kernel(&requested, sizeof(requested), uaddr) != 0 ||
        requested.sin_family != AF_INET) {
        return 0;
    }
    struct tcp_connect_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    read_program((struct task_struct *)bpf_get_current_task(), data.program);
    data.daddr = requested.sin_addr.s_addr;
    data.dport = bpf_ntohs(requested.sin_port);
    
    if (tcp_connect_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(1);  // tcp_connect_events
    }
    return 0;
}

int probe_tcp_v6_connect(struct pt_regs *ctx, struct sock *sk,
                         struct sockaddr *uaddr, int addr_len) {
    // SIN6_LEN_RFC2133: the shortest length the kernel accepts, which ends
    // before sin6_scope_id.
    struct sockaddr_in6 requested = {};
    if (addr_len < 24 ||
        bpf_probe_read_kernel(&requested, 24, uaddr) != 0 ||
        requested.sin6_family != AF_INET6) {
        return 0;
    }
    // ::ffff:a.b.c.d is handed on to tcp_v4_connect, which reports it.
    if (requested.sin6_addr.s6_addr32[0] == 0 && requested.sin6_addr.s6_addr32[1] == 0 &&
        requested.sin6_addr.s6_addr32[2] == bpf_htonl(0xffff)) {
        return 0;
    }
    struct tcp_connect_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    read_program((struct task_struct *)bpf_get_current_task(), data.program);
    __builtin_memcpy(data.daddr6, &requested.sin6_addr, sizeof(data.daddr6));
    data.is_v6 = 1;
    data.dport = bpf_ntohs(requested.sin6_port);
    if (tcp_connect_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(1);  // tcp_connect_events
    }
    return 0;
}

int probe_tcp_retransmit_skb(struct pt_regs *ctx, struct sock *sk, struct sk_buff *skb) {
    struct tcp_retransmit_event_t data = {};
    u16 family = 0, dport = 0;
    bpf_probe_read_kernel(&family, sizeof(family), &sk->__sk_common.skc_family);
    if (family == AF_INET6) {
        // The IPv4 fields of an IPv6 socket hold a made-up 127.x address.
        data.is_v6 = 1;
        bpf_probe_read_kernel(&data.saddr6, sizeof(data.saddr6), &sk->__sk_common.skc_v6_rcv_saddr);
        bpf_probe_read_kernel(&data.daddr6, sizeof(data.daddr6), &sk->__sk_common.skc_v6_daddr);
    } else {
        bpf_probe_read_kernel(&data.saddr, sizeof(data.saddr), &sk->__sk_common.skc_rcv_saddr);
        bpf_probe_read_kernel(&data.daddr, sizeof(data.daddr), &sk->__sk_common.skc_daddr);
    }
    bpf_probe_read_kernel(&data.sport, sizeof(data.sport), &sk->__sk_common.skc_num);
    bpf_probe_read_kernel(&dport, sizeof(dport), &sk->__sk_common.skc_dport);
    bpf_probe_read_kernel(&data.state, sizeof(data.state), (void *)&sk->sk_state);
    data.dport = bpf_ntohs(dport);
    if (tcp_retransmit_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(2);  // tcp_retransmit_events
    }
    return 0;
}

int probe_security_bprm_committing_creds(struct pt_regs *ctx, struct linux_binprm *bprm) {
    u32 tid = (u32)bpf_get_current_pid_tgid();
    struct exec_cred_t ec = {};
    struct cred *cred = NULL;
    bpf_probe_read_kernel(&cred, sizeof(cred), &bprm->cred);
    ec.bprm = (u64)bprm;
    ec.cred = (u64)cred;
    exec_creds.update(&tid, &ec);
    return 0;
}

int probe_commit_creds(struct pt_regs *ctx, struct cred *new) {
    u32 tid = (u32)bpf_get_current_pid_tgid();
    struct exec_cred_t *ec = exec_creds.lookup(&tid);
    u64 exec_bprm = 0;
    if (ec) {
        if (ec->cred == (u64)new) {
            exec_bprm = ec->bprm;
        }
        exec_creds.delete(&tid);
    }

    struct task_struct *task = (struct task_struct *)bpf_get_current_task();
    const struct cred *old = NULL;
    bpf_probe_read_kernel(&old, sizeof(old), &task->real_cred);
    if (!old) {
        return 0;
    }
    kuid_t ou = {}, oe = {}, os = {}, nu = {}, ne = {};
    bpf_probe_read_kernel(&ou, sizeof(ou), &old->uid);
    bpf_probe_read_kernel(&oe, sizeof(oe), &old->euid);
    bpf_probe_read_kernel(&os, sizeof(os), &old->suid);
    bpf_probe_read_kernel(&nu, sizeof(nu), &new->uid);
    bpf_probe_read_kernel(&ne, sizeof(ne), &new->euid);

    // Not a gain: already effectively root, or the new cred has no root uid/euid.
    if (oe.val == 0 || (nu.val != 0 && ne.val != 0)) {
        return 0;
    }
    u32 kind = PRIV_KIND_SETUID_EXEC;
    if (!exec_bprm) {
        // A set-user-ID program switching back to the root it holds in its
        // real or saved uid (sudo does this repeatedly) is not a gain.
        if (ou.val == 0 || os.val == 0) {
            return 0;
        }
        kind = PRIV_KIND_NO_PRIOR_ROOT;
    }

    struct privilege_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    data.kind = kind;
    data.old_uid = ou.val;
    data.old_euid = oe.val;
    data.old_suid = os.val;
    data.new_uid = nu.val;
    data.new_euid = ne.val;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    if (exec_bprm) {
        const char *fn = NULL;
        bpf_probe_read_kernel(&fn, sizeof(fn), &((struct linux_binprm *)exec_bprm)->filename);
        if (fn) {
            bpf_probe_read_kernel_str(&data.filename, sizeof(data.filename), fn);
        }
    }
    if (privilege_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(3);  // privilege_events
    }
    return 0;
}

TRACEPOINT_PROBE(syscalls, sys_enter_openat) {
    struct open_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    bpf_probe_read_user_str(&data.filename, sizeof(data.filename), args->filename);
    data.flags = args->flags;

    // Look up with data.filename itself (same 256-byte layout as the key).
    // Copying it into a second 256-byte key put ~540 bytes on the 512-byte BPF
    // stack, and the verifier rejected the whole program.
    u32 *val = honeypot_paths.lookup((struct honeypot_key_t *)data.filename);
    if (val) {
        data.uid = bpf_get_current_uid_gid();
        read_parent((struct task_struct *)bpf_get_current_task(), &data.ppid, data.pcomm);
        if (honeypot_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
            count_drop(5);  // honeypot_events
        }
    }
    
    // Do not stream every openat call through Python: that event is very high
    // volume. The dashboard specifically needs openat2, while honeypot matches
    // from openat continue to use the dedicated honeypot_events buffer.
    return 0;
}

TRACEPOINT_PROBE(syscalls, sys_enter_openat2) {
    struct open_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    bpf_probe_read_user_str(&data.filename, sizeof(data.filename), args->filename);
    data.flags = 0;  // openat2 flags are in a struct, not a flat int — set 0 as safe default

    // Look up with data.filename itself (same 256-byte layout as the key).
    // Copying it into a second 256-byte key put ~540 bytes on the 512-byte BPF
    // stack, and the verifier rejected the whole program.
    u32 *val = honeypot_paths.lookup((struct honeypot_key_t *)data.filename);
    if (val) {
        data.uid = bpf_get_current_uid_gid();
        read_parent((struct task_struct *)bpf_get_current_task(), &data.ppid, data.pcomm);
        if (honeypot_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
            count_drop(5);  // honeypot_events
        }
    }

    if (openat2_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(4);  // openat2_events
    }
    return 0;
}

static __always_inline int note_delete(void *ctx, const char *pathname) {
    struct delete_event_t data = {};
    data.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&data.comm, sizeof(data.comm));
    read_program((struct task_struct *)bpf_get_current_task(), data.program);
    bpf_probe_read_user_str(&data.filename, sizeof(data.filename), pathname);
    if (delete_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(6);  // delete_events
    }
    return 0;
}

// rm and git use unlinkat; Python's os.unlink, Rust's fs::remove_file and most
// compiled C use unlink.
TRACEPOINT_PROBE(syscalls, sys_enter_unlinkat) {
    return note_delete(args, args->pathname);
}

TRACEPOINT_PROBE(syscalls, sys_enter_unlink) {
    return note_delete(args, args->pathname);
}

static __always_inline void who(struct kernel_event_t *data, u32 kind) {
    data->kind = kind;
    data->pid = bpf_get_current_pid_tgid() >> 32;
    data->uid = bpf_get_current_uid_gid();
    bpf_get_current_comm(&data->comm, sizeof(data->comm));
    read_program((struct task_struct *)bpf_get_current_task(), data->program);
}

TRACEPOINT_PROBE(module, module_load) {
    struct kernel_event_t data = {};
    who(&data, KERNEL_MODULE);
    data.value = args->taints;
    u32 name_offset = args->data_loc_name & 0xFFFF;
    bpf_probe_read_kernel_str(&data.name, sizeof(data.name), (char *)args + name_offset);
    if (kernel_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(7);  // kernel_events
    }
    return 0;
}

TRACEPOINT_PROBE(syscalls, sys_enter_bpf) {
    if (args->cmd != 5) {  // BPF_PROG_LOAD
        return 0;
    }
    struct kernel_event_t data = {};
    who(&data, KERNEL_BPF);
    bpf_probe_read_user(&data.value, sizeof(data.value), args->uattr);  // attr.prog_type
    if (kernel_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(7);  // kernel_events
    }
    return 0;
}

TRACEPOINT_PROBE(syscalls, sys_enter_io_uring_setup) {
    struct kernel_event_t data = {};
    who(&data, KERNEL_IO_URING);
    if (kernel_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(7);  // kernel_events
    }
    return 0;
}

TRACEPOINT_PROBE(sock, inet_sock_set_state) {
    if (args->newstate != TCP_LISTEN) {
        return 0;
    }
    struct kernel_event_t data = {};
    who(&data, KERNEL_LISTEN);
    data.value = args->sport;
    if (args->family == AF_INET6) {
        data.is_v6 = 1;
        bpf_probe_read_kernel(&data.addr, sizeof(data.addr), args->saddr_v6);
    } else {
        bpf_probe_read_kernel(&data.addr, 4, args->saddr);
    }
    if (kernel_events.ringbuf_output(&data, sizeof(data), 0) != 0) {
        count_drop(7);  // kernel_events
    }
    return 0;
}
"""

class EBPFTelemetryEngine:
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        self.bpf = None
        self.polling_thread = None
        self.stop_event = threading.Event()
        
        self.exec_deque = deque(maxlen=500)
        self.open_deque = deque(maxlen=500)
        self.delete_deque = deque(maxlen=500)
        self.conn_deque = deque(maxlen=500)
        self._last_peer = {}
        # Tripwire computers (security/lan_sensors.py) and who here connected to them.
        self.watched_hosts = frozenset()
        self._watched_contacts = {}
        self.retrans_deque = deque(maxlen=500)
        self.priv_deque = deque(maxlen=500)
        self._priv_window_start = 0.0
        self._priv_window_count = 0
        self._priv_suppressed = 0
        self.honeypot_hits = deque(maxlen=HONEYPOT_HITS_MAX_ENTRIES)
        # Index -> decoy path for inode-matched hits (map value in honeypot_inodes).
        self.honeypot_inode_paths = []
        # (pid, path) -> last hit time; one open can match both probes.
        self._recent_honeypot_hits = {}
        self.honeypot_dropped_events = 0
        self.honeypot_lock = threading.Lock()
        
        self.lock = threading.Lock()

        # Kernel symbols whose kprobe could not be attached -> what that loses.
        self.missing_probes = {}
        self._last_reported_state = None
        # security.behaviour_baseline.ExecBaseline, set by the gate.
        self.exec_baseline = None
        self.conn_baseline = None
        self.delete_baseline = None
        # security.behaviour_baseline.KernelBaseline and RareAlerts, set by the gate.
        self.kernel_baseline = None
        self.rare_alerts = None
        self.mounts = MountTable()
        # PIDs of programs that started, for the search for hidden processes.
        self.recent_pids = deque(maxlen=4096)

        # Events the kernel could not queue because a ring buffer was full.
        self.ringbuf_drops = {name: 0 for name in RINGBUF_STREAMS}
        self._last_drop_report = 0.0
        self._drop_read_failed = False

    def start(self):
        if not HAS_BCC:
            logger.warning("BCC not installed, cannot start eBPF engine.")
            control_health.report("ebpf", "failed", "BCC python bindings not installed")
            return False
            
        try:
            self.bpf = BPF(text=bpf_text)
            
            # Register ring buffer callbacks (one shared poller for all of them)
            self.bpf["exec_events"].open_ring_buffer(self._handle_exec_event)
            self.bpf["openat2_events"].open_ring_buffer(self._handle_openat2_event)
            self.bpf["delete_events"].open_ring_buffer(self._handle_delete_event)
            self.bpf["tcp_connect_events"].open_ring_buffer(self._handle_tcp_connect)
            self.bpf["tcp_retransmit_events"].open_ring_buffer(self._handle_tcp_retransmit)
            self.bpf["privilege_events"].open_ring_buffer(self._handle_privilege_event)
            self.bpf["honeypot_events"].open_ring_buffer(self._handle_honeypot_event)
            self.bpf["kernel_events"].open_ring_buffer(self._handle_kernel_event)
            
            self.missing_probes = self._attach_kprobes()

            self.polling_thread = threading.Thread(target=self._poll_ring_buffers, daemon=True, name="ebpf-ringbuf-poll")
            self.polling_thread.start()
            logger.info("eBPF Telemetry engine loaded and polling ring buffers.")
            control_health.report("ebpf", *self._load_state(), heartbeat_interval=5.0)
            return True
        except Exception as e:
            logger.error(f"Failed to load or compile eBPF probes: {e}")
            detail = f"probes did not load: {e}"
            if not kernel_build_tree_present():
                detail = (f"no build tree for the running kernel {os.uname().release} "
                          "(kernel upgraded since boot): reboot to load the probes; " + detail)
                logger.critical("eBPF probes cannot load until reboot: %s", detail)
            control_health.report("ebpf", "failed", detail)
            self.bpf = None
            return False

    def _attach_kprobes(self) -> dict:
        """Attach each kprobe separately. Returns {symbol: what is lost} for failures."""
        missing = {}
        for fn_name, symbol, loses in KPROBES:
            try:
                self.bpf.attach_kprobe(event=symbol, fn_name=fn_name)
            except Exception as e:
                logger.error("eBPF probe %s not attached (%s): %s is off", symbol, e, loses)
                missing[symbol] = loses
        attached = []
        for fn_name, symbol in PRIVILEGE_KPROBES:
            try:
                self.bpf.attach_kprobe(event=symbol, fn_name=fn_name)
                attached.append(symbol)
            except Exception as e:
                logger.error("eBPF probe %s not attached (%s): privilege-gain telemetry is off", symbol, e)
                for done in attached:
                    try:
                        self.bpf.detach_kprobe(event=done)
                    except Exception as detach_error:
                        logger.error("Could not detach %s: %s", done, detach_error)
                missing[symbol] = "privilege-gain telemetry (commit_creds)"
                break
        return missing

    def _load_state(self) -> tuple:
        if not kernel_build_tree_present():
            # Probes already loaded keep working; a restart cannot reload them.
            return "degraded", ("the running kernel's build tree is gone (kernel upgraded since boot): "
                                "probes run, but a gate restart before a reboot loads none; reboot")
        if not self.missing_probes:
            return "active", "all probes attached"
        return "degraded", "not attached: " + "; ".join(
            f"{sym} ({loses})" for sym, loses in sorted(self.missing_probes.items()))

    def stop(self):
        self.stop_event.set()
        
    def register_honeypot_paths(self, paths: list):
        if not self.bpf or not HAS_BCC:
            return
        tbl = self.bpf["honeypot_paths"]
        for p in paths:
            # BCC map keys must be the table's ctypes Key type, not raw bytes
            # (raw bytes raised "byref() argument 1 must be _ctypes._CData").
            try:
                key = tbl.Key()
                key.path = p.encode("utf-8")[:255]
                tbl[key] = ctypes.c_uint(1)
            except Exception as e:
                logger.error(f"Error registering honeypot path {p} in BPF map: {e}")

    @staticmethod
    def _kernel_dev(st_dev: int) -> int:
        """Userspace st_dev -> the kernel's internal dev_t (MKDEV: major<<20 | minor)."""
        return (os.major(st_dev) << 20) | os.minor(st_dev)

    def register_honeypot_inodes(self, paths: list) -> int:
        """Watch decoys by (device, inode) so any path form that opens them is caught.

        Uses lstat: a symlink planted at a decoy path is never followed or watched.
        Returns how many paths were registered.
        """
        if not self.bpf or not HAS_BCC:
            return 0
        tbl = self.bpf["honeypot_inodes"]
        registered = 0
        for p in paths:
            try:
                st = os.lstat(p)
            except OSError as e:
                logger.warning(f"Honeypot inode watch skipped for {p}: {e}")
                continue
            if not stat.S_ISREG(st.st_mode):
                logger.warning(f"Honeypot inode watch skipped for non-regular file {p}")
                continue
            idx = len(self.honeypot_inode_paths)
            self.honeypot_inode_paths.append(p)
            key = tbl.Key(self._kernel_dev(st.st_dev), st.st_ino)
            try:
                tbl[key] = ctypes.c_uint(idx)
                registered += 1
            except Exception as e:
                logger.error(f"Error registering honeypot inode for {p}: {e}")
        return registered

    def _poll_ring_buffers(self):
        while not self.stop_event.is_set():
            try:
                self.bpf.ring_buffer_poll(timeout=100)
                control_health.heartbeat("ebpf")
                self._report_ringbuf_drops()
            except Exception as e:
                logger.error(f"Error polling BPF ring buffers: {e}")
                time.sleep(0.5)

    def _read_ringbuf_drop_totals(self) -> dict:
        """Kernel-side drop counters, summed over CPUs: {stream: total since load}."""
        tbl = self.bpf["ringbuf_drops"]
        totals = {}
        for i, name in enumerate(RINGBUF_STREAMS):
            totals[name] = int(sum(tbl[tbl.Key(i)]))
        return totals

    def _report_ringbuf_drops(self, now=None):
        """Every RINGBUF_DROP_REPORT_INTERVAL s, log new drops once, by stream name."""
        now = time.time() if now is None else now
        if now - self._last_drop_report < RINGBUF_DROP_REPORT_INTERVAL:
            return
        self._last_drop_report = now
        try:
            totals = self._read_ringbuf_drop_totals()
        except Exception as e:
            if not self._drop_read_failed:
                logger.warning(f"Could not read ring buffer drop counters: {e}")
                self._drop_read_failed = True
            return
        new = {n: t - self.ringbuf_drops.get(n, 0) for n, t in totals.items() if t > self.ringbuf_drops.get(n, 0)}
        self.ringbuf_drops.update(totals)
        if not new:
            # Re-check the load state even without drops: a kernel upgrade
            # removes the build tree while the probes keep running (#104).
            state = self._load_state()
            if state != self._last_reported_state:
                self._last_reported_state = state
                control_health.report("ebpf", *state)
            return
        summary = ", ".join(f"{n}={c}" for n, c in sorted(new.items()))
        totals_text = ", ".join(f"{n}={c}" for n, c in sorted(totals.items()) if c)
        # A lost decoy read is a missed intrusion signal; other drops thin telemetry.
        state, detail = self._load_state()
        if totals.get("honeypot_events"):
            state, detail = "degraded", f"honeypot events dropped; {detail}"
        control_health.report("ebpf", state, f"{detail}; drops since load: {totals_text}")
        if "honeypot_events" in new:
            # A dropped decoy read is a missed intrusion signal, not just telemetry.
            logger.error(f"eBPF ring buffer full: dropped events: {summary}")
        else:
            logger.warning(f"eBPF ring buffer full: dropped events: {summary}")

    def get_ringbuf_drops(self) -> dict:
        """Cumulative dropped-event counts per stream, as of the last report."""
        return dict(self.ringbuf_drops)

    # --- Ring Buffer Event Callbacks ---

    def _handle_exec_event(self, cpu, data, size):
        event = self.bpf["exec_events"].event(data)
        count = event.dir_count & 0xFF
        raw = bytes(event.dir)
        parts = [exact_text(raw[i * DIR_PART_LEN:(i + 1) * DIR_PART_LEN]) for i in range(min(count, DIR_PARTS))]
        self._record_exec(
            pid=event.pid, uid=event.uid, comm=_text(event.comm), parent=_text(event.pcomm),
            filename=exact_text(event.filename), exe_name=exact_text(event.exe_name), exe_links=event.exe_links,
            dir_kind=event.dir_kind, parts=parts, cut=bool(event.dir_count & DIR_CUT), dev=event.dir_dev)

    def _record_exec(self, *, pid, uid, comm, parent, filename, exe_name, exe_links, dir_kind, parts, cut, dev):
        from security.telemetry_sanitizer import sanitize_telemetry
        path = program_path(filename, dir_kind, parts, cut, dev, self.mounts)
        clean = sanitize_telemetry({"comm": comm, "path": path})
        clean_comm = clean.get("comm", "")
        clean_parent = sanitize_telemetry({"comm": parent}).get("comm", "")
        with self.lock:
            self.recent_pids.append(pid)
            self.exec_deque.append({
                "pid": pid,
                "uid": uid,
                "comm": clean_comm,
                "parent": clean_parent,
                "filename": clean.get("path", ""),
                "timestamp": time.time()
            })
        from security.behaviour_baseline import SHELL_LIKE
        in_memory = exe_name.startswith("memfd:")
        # A script passed by descriptor runs in an interpreter that is an ordinary file.
        by_descriptor = filename.startswith(("/dev/fd/", "/proc/self/fd/")) and bool(SHELL_LIKE.fullmatch(exe_name))
        if in_memory or by_descriptor:
            if self.rare_alerts is not None:
                what = exe_name if in_memory else f"a script given to {exe_name}"
                self.rare_alerts.report("exec_fileless", f"{what}|{clean_parent}",
                                        f"{clean_comm} (PID {pid}, started by {clean_parent})",
                                        f"ran {what} from memory, as {filename} (uid {uid})")
            return
        if exe_links == 0:
            # Deleted while still running, then started again: an update of the
            # program (browsers restart their helpers from /proc/self/exe).
            path = path + " (deleted)" if path else exe_name + " (deleted)"
        baseline = self.exec_baseline
        if baseline is not None:
            try:
                baseline.observe(path, clean_comm, pid, clean_parent)
            except Exception as e:
                logger.error("Exec baseline failed: %s", e)

    def _handle_kernel_event(self, cpu, data, size):
        event = self.bpf["kernel_events"].event(data)
        address = ""
        if event.kind == KERNEL_LISTEN:
            packed = bytes(event.addr)
            address = (socket.inet_ntop(socket.AF_INET6, packed) if event.is_v6
                       else socket.inet_ntop(socket.AF_INET, packed[:4]))
        self._record_kernel_event(
            kind=event.kind, pid=event.pid, uid=event.uid, comm=_text(event.comm),
            program=exact_text(event.program) or exact_text(event.comm), value=event.value,
            name=exact_text(event.name), address=address)

    def _record_kernel_event(self, *, kind, pid, uid, comm, program, value, name, address):
        baseline = self.kernel_baseline
        if baseline is None or pid == os.getpid():
            return              # the gate's own probes are BPF programs too
        if kind == KERNEL_LISTEN and (_is_loopback(address) or address.startswith("::ffff:127.")):
            return              # not reachable from outside
        observed = {
            KERNEL_MODULE: f"module|{name}|{value:#x}",
            KERNEL_BPF: f"bpf|{program}|{value}",
            KERNEL_IO_URING: f"io_uring|{program}|",
            KERNEL_LISTEN: f"listen|{program}|{value}|{address}",
        }.get(kind)
        if observed is None:
            return
        from security.telemetry_sanitizer import sanitize_telemetry
        try:
            baseline.observe(observed, sanitize_telemetry({"comm": comm}).get("comm", ""), pid, "")
        except Exception as e:
            logger.error("Kernel baseline failed: %s", e)

    def _handle_openat2_event(self, cpu, data, size):
        event = self.bpf["openat2_events"].event(data)
        filename = event.filename.decode("utf-8", "ignore")
        comm = event.comm.decode("utf-8", "ignore")
        from security.telemetry_sanitizer import sanitize_telemetry
        clean = sanitize_telemetry({
            "pid": str(event.pid),
            "comm": comm,
            "path": filename,
        })
        with self.lock:
            self.open_deque.append({
                "syscall": "sys_enter_openat2",
                "pid": int(clean.get("pid") or event.pid),
                "comm": clean.get("comm", ""),
                "filename": clean.get("path", ""),
                "timestamp": time.time(),
            })

    def _handle_delete_event(self, cpu, data, size):
        """Record an unlink or unlinkat attempt; sys_enter does not prove deletion succeeded."""
        event = self.bpf["delete_events"].event(data)
        filename = event.filename.decode("utf-8", "ignore")
        comm = event.comm.decode("utf-8", "ignore")
        from security.telemetry_sanitizer import sanitize_telemetry
        clean = sanitize_telemetry({
            "pid": str(event.pid),
            "comm": comm,
            "path": filename,
        })
        program = exact_text(event.program)
        record = {
            "syscall": "sys_enter_unlinkat",
            "pid": int(clean.get("pid") or event.pid),
            "comm": clean.get("comm", ""),
            "filename": clean.get("path", ""),
            "disposition": "observed",
            "timestamp": time.time(),
        }
        with self.lock:
            self.delete_deque.append(record)
        rates = self.delete_baseline
        if rates is not None:
            try:
                rates.observe(program or record["comm"], record["pid"], record["filename"])
            except Exception as e:
                logger.error("Deletion-rate baseline failed: %s", e)

    def _handle_tcp_connect(self, cpu, data, size):
        event = self.bpf["tcp_connect_events"].event(data)
        if event.is_v6:
            daddr_str = socket.inet_ntop(socket.AF_INET6, bytes(event.daddr6))
        else:
            daddr_str = socket.inet_ntoa(struct.pack("=I", event.daddr))
        comm = event.comm.decode("utf-8", "ignore")
        from security.telemetry_sanitizer import sanitize_telemetry
        raw = {"pid": str(event.pid), "comm": comm, "ip": daddr_str, "port": str(event.dport)}
        clean = sanitize_telemetry(raw)
        clean_pid = int(clean.get("pid")) if clean.get("pid") else event.pid
        clean_comm = clean.get("comm", "")
        clean_daddr = clean.get("ip", "")
        clean_dport = int(clean.get("port")) if clean.get("port") else event.dport
        program = exact_text(event.program) or clean_comm
        if clean_daddr in self.watched_hosts:
            if clean_pid == os.getpid():
                return      # the gate asking its own tripwire for news
            with self.lock:
                # Kept apart: a port scan would push itself out of conn_deque.
                self._watched_contacts[(clean_daddr, clean_dport)] = {
                    "pid": clean_pid, "program": program, "daddr": clean_daddr, "dport": clean_dport}
                while len(self._watched_contacts) > LAST_PEER_MAX_ENTRIES:
                    self._watched_contacts.pop(next(iter(self._watched_contacts)))
        conn_baseline = self.conn_baseline
        # Loopback (local services, dev servers on random ports) is not outbound.
        outbound = bool(clean_daddr) and not _is_loopback(clean_daddr)
        if conn_baseline is not None and outbound:
            try:
                conn_baseline.observe(conn_baseline.describe(program, clean_daddr, clean_dport),
                                      program, clean_pid)
            except Exception as e:
                logger.error("Connection baseline failed: %s", e)
        with self.lock:
            if outbound:
                self._last_peer.pop(clean_pid, None)
                self._last_peer[clean_pid] = (clean_daddr, clean_dport)
                while len(self._last_peer) > LAST_PEER_MAX_ENTRIES:
                    self._last_peer.pop(next(iter(self._last_peer)))
            self.conn_deque.append({
                "pid": clean_pid,
                "comm": clean_comm,
                "daddr": clean_daddr,
                "dport": clean_dport,
                "timestamp": time.time()
            })

    def _handle_tcp_retransmit(self, cpu, data, size):
        event = self.bpf["tcp_retransmit_events"].event(data)
        if event.is_v6:
            saddr_str = socket.inet_ntop(socket.AF_INET6, bytes(event.saddr6))
            daddr_str = socket.inet_ntop(socket.AF_INET6, bytes(event.daddr6))
        else:
            saddr_str = socket.inet_ntoa(struct.pack("=I", event.saddr))
            daddr_str = socket.inet_ntoa(struct.pack("=I", event.daddr))
        from security.telemetry_sanitizer import sanitize_telemetry
        raw = {
            "ip": saddr_str, "port": str(event.sport),
        }
        clean_src = sanitize_telemetry(raw)
        raw2 = {"ip": daddr_str, "port": str(event.dport)}
        clean_dst = sanitize_telemetry(raw2)
        with self.lock:
            self.retrans_deque.append({
                "saddr": clean_src.get("ip", ""),
                "daddr": clean_dst.get("ip", ""),
                "sport": int(clean_src.get("port", 0) or 0),
                "dport": int(clean_dst.get("port", 0) or 0),
                "state": event.state,
                "timestamp": time.time()
            })

    def _handle_privilege_event(self, cpu, data, size):
        event = self.bpf["privilege_events"].event(data)
        self._record_privilege_event(
            pid=event.pid,
            comm=event.comm.decode("utf-8", "ignore"),
            kind=event.kind,
            old_ids=(event.old_uid, event.old_euid, event.old_suid),
            new_ids=(event.new_uid, event.new_euid),
            filename=event.filename.decode("utf-8", "ignore"),
        )

    def _allow_routine_privilege_record(self, now: float) -> bool:
        """At most PRIV_ROUTINE_RECORDS_PER_MINUTE routine records per minute.

        Suppressed ones are counted and reported once when the minute ends.
        """
        with self.lock:
            if now - self._priv_window_start >= 60.0:
                suppressed = self._priv_suppressed
                self._priv_window_start, self._priv_window_count, self._priv_suppressed = now, 0, 0
                if suppressed:
                    logger.warning(
                        "Privilege telemetry: %d routine set-user-ID exec records suppressed in the "
                        "last minute (rate cap %d/min); unusual and unexpected gains are never capped.",
                        suppressed, PRIV_ROUTINE_RECORDS_PER_MINUTE,
                    )
            if self._priv_window_count < PRIV_ROUTINE_RECORDS_PER_MINUTE:
                self._priv_window_count += 1
                return True
            self._priv_suppressed += 1
            return False

    def _record_privilege_event(self, *, pid, comm, kind, old_ids, new_ids, filename):
        """Classify and record one root gain reported by the commit_creds probe."""
        from security.telemetry_sanitizer import sanitize_telemetry
        clean = sanitize_telemetry({"pid": str(pid), "comm": comm, "path": filename})
        clean_pid = int(clean.get("pid") or 0) or int(pid)
        clean_comm = clean.get("comm", "")
        clean_path = clean.get("path", "")
        o_uid, o_euid, o_suid = (int(x) for x in old_ids)
        n_uid, n_euid = (int(x) for x in new_ids)
        event_type = classify_privilege_gain(kind, filename)
        details = f"uid {o_uid}->{n_uid} euid {o_euid}->{n_euid} suid {o_suid}"
        if clean_path:
            details += f" exec={clean_path}"

        with self.lock:
            self.priv_deque.append({
                "pid": clean_pid,
                "comm": clean_comm,
                "type": event_type,
                "uid": n_uid,
                "euid": n_euid,
                "old_uid": o_uid,
                "old_euid": o_euid,
                "filename": clean_path,
                "timestamp": time.time(),
            })

        if event_type == PRIV_EVENT_UNEXPECTED:
            # Alert only (axiom 5): a heuristic never triggers a response itself.
            logger.critical(
                "Unexpected root gain outside execve with no prior root identity: "
                "%s (PID %d) %s", clean_comm, clean_pid, details,
            )
        elif event_type == PRIV_EVENT_SETUID_EXEC_UNUSUAL:
            logger.warning(
                "Set-user-ID root exec from outside the system directories: "
                "%s (PID %d) %s", clean_comm, clean_pid, details,
            )
        elif not self._allow_routine_privilege_record(time.time()):
            # Any user can loop `sudo -n true`: one setuid exec, and one database
            # write, per run before sudo has checked anything. Cap routine records;
            # the unusual and unexpected kinds above are never capped.
            return
        try:
            from security.db import log_security_event
            log_security_event(
                event_type=event_type,
                source="ebpf_telemetry",
                actor=f"{clean_comm} (PID {clean_pid})",
                payload_hash=details,
                disposition="observed",
                session_id="system_protection"
            )
        except Exception as e:
            logger.error("Could not record %s: %s", event_type, e)

    def _handle_honeypot_event(self, cpu, data, size):
        event = self.bpf["honeypot_events"].event(data)
        filename = event.filename.decode("utf-8", "ignore")
        flags = getattr(event, "flags", 0) or 0
        if flags & 0x80000000:
            # Inode match from security_file_open: translate index -> decoy path.
            idx = flags & 0x7FFFFFFF
            if idx < len(self.honeypot_inode_paths):
                filename = self.honeypot_inode_paths[idx]
        comm = event.comm.decode("utf-8", "ignore")
        from security.telemetry_sanitizer import sanitize_telemetry
        raw = {"pid": str(event.pid), "comm": comm, "path": filename}
        clean = sanitize_telemetry(raw)
        clean_pid = int(clean.get("pid")) if clean.get("pid") else event.pid
        clean_comm = clean.get("comm", "")
        clean_filename = clean.get("path", "")
        # Read the ancestors now: the reader is usually gone within milliseconds,
        # but the shell, agent or service that started it is still there.
        ppid = int(event.ppid)
        parents = ancestry(ppid) or [_text(event.pcomm)]
        parents = [n for n in (sanitize_telemetry({"comm": p}).get("comm", "") for p in parents) if n]
        with self.lock:
            peer = self._last_peer.get(clean_pid) or self._last_peer.get(ppid)
        with self.honeypot_lock:
            # An absolute-path open matches both the path probe and the inode
            # probe; report it once.
            now = time.time()
            key = (clean_pid, clean_filename)
            last = self._recent_honeypot_hits.get(key)
            if last is not None and now - last < 2.0:
                return
            self._recent_honeypot_hits[key] = now
            if len(self._recent_honeypot_hits) > HONEYPOT_HITS_MAX_ENTRIES:
                cutoff = now - 2.0
                self._recent_honeypot_hits = {
                    k: t for k, t in self._recent_honeypot_hits.items() if t >= cutoff
                }
            # Keep the newest bounded window. Record overflow so an event burst
            # cannot silently convert into unbounded root-process memory use.
            if len(self.honeypot_hits) == HONEYPOT_HITS_MAX_ENTRIES:
                self.honeypot_dropped_events += 1
            self.honeypot_hits.append({
                "pid": clean_pid,
                "comm": clean_comm,
                "filename": clean_filename,
                "uid": int(event.uid),
                "parents": parents,
                "peer": f"{peer[0]} port {peer[1]}" if peer else "",
                "timestamp": time.time()
            })

    # --- Data Retrieval API ---

    def get_recent_connections(self, n=20) -> list:
        with self.lock:
            return list(self.conn_deque)[-n:]

    def get_watched_contacts(self) -> list:
        """The newest connection from this computer to each port of a tripwire."""
        with self.lock:
            return list(self._watched_contacts.values())

    def get_recent_execs(self, n=20) -> list:
        with self.lock:
            return list(self.exec_deque)[-n:]

    def get_recent_pids(self) -> list:
        """PIDs of the programs that started most recently."""
        with self.lock:
            return list(self.recent_pids)

    def get_recent_opens(self, n=20) -> list:
        with self.lock:
            return list(self.open_deque)[-n:]

    def get_recent_deletes(self, n=20) -> list:
        with self.lock:
            return list(self.delete_deque)[-n:]

    def get_privilege_escalations(self, n=10) -> list:
        with self.lock:
            return list(self.priv_deque)[-n:]

    def get_honeypot_hits(self) -> list:
        with self.honeypot_lock:
            hits = list(self.honeypot_hits)
            dropped = self.honeypot_dropped_events
            self.honeypot_hits.clear()
            self.honeypot_dropped_events = 0
        if dropped:
            logger.warning(
                "Honeypot telemetry queue overflowed; %d older hit(s) were dropped before consumption.",
                dropped,
            )
        return hits
