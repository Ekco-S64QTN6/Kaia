"""Test-wide guards.

The suite runs on the owner's machine, where the user is in group kaiacord and
the production Policy Gate listens on /run/kaiacord/policy_gate.sock. A test
that called the console's `status` command reached it, and every run wrote an
audited request into the live ledger (found 2026-11-09). No test may talk to the
production gate. Both socket paths are redirected to paths that do not exist.
Tests that need a gate start their own on a private socket.
"""

import os
import tempfile

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest


def pytest_configure(config):
    # Config resolves the event database, ledger and monitor state at import.
    # Isolate them before collection, including module-scoped gate fixtures.
    state = tempfile.TemporaryDirectory(prefix="kaia-tests-")
    config.add_cleanup(state.cleanup)
    env = pytest.MonkeyPatch()
    env.setenv("KAIA_STATE_DIR", state.name)
    config.add_cleanup(env.undo)


@pytest.fixture(autouse=True)
def _never_reach_the_production_gate(tmp_path_factory, monkeypatch):
    import config
    # An explicit state directory normally denotes a root-owned installation.
    # These are development fixtures. System-mode tests opt in themselves.
    monkeypatch.setattr(config, "STATE_DIR_IS_SYSTEM", False)
    unreachable = str(tmp_path_factory.getbasetemp() / "no-production-gate" / "policy_gate.sock")
    monkeypatch.setattr(config, "POLICY_GATE_SOCKET", unreachable)
    monkeypatch.setattr(config, "POLICY_GATE_SOCKET_FALLBACK", unreachable + ".fallback")
    yield


@pytest.fixture(autouse=True)
def _kernel_build_tree_is_not_read_from_the_host(monkeypatch):
    """The eBPF engine reports `degraded` when /lib/modules/<running kernel>/build
    is gone (a kernel upgrade without a reboot). Tests that load a fake BPF read
    that from the real host, so four of them failed on the owner's machine for
    as long as a reboot was pending (2026-11-14). Tests of that state set their
    own answer over this one."""
    from security import ebpf_telemetry
    monkeypatch.setattr(ebpf_telemetry, "kernel_build_tree_present", lambda *a, **k: True)
    yield
