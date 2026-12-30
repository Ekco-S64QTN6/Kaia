"""The state of Kaia's systemd units, as systemd tells it (no root needed).

Shared by scripts/kaia_health_check.py and the desktop notifier: a unit that
fails is outside what the gate can report about itself. Importable without
``core.config``.
"""

from __future__ import annotations

import subprocess

# unit -> what a healthy host shows. kaia-restore-blocks is a boot oneshot: the
# installer stops it, so between an install and the next boot it is inactive
# with a successful result, which is fine. What matters is that it is enabled
# (it will run at boot) and that its last run did not fail (blocks were lost).
UNITS = {
    "kaia-policy-gate.service": {"active_states": ("active",), "sub_state": "running", "must_exist": True},
    "kaia-restore-blocks.service": {"active_states": ("active", "inactive"), "must_exist": False,
                                    "must_be_enabled": True},
    # Daily oneshot: inactive between runs; a failed result means a privileged
    # file differs from its signed package (or the check could not run).
    "kaia-package-verify.service": {"active_states": ("active", "inactive", "activating"), "must_exist": False},
    # Daily: failed means a High/Critical advisory has a fix this host lacks.
    "kaia-vuln-check.service": {"active_states": ("active", "inactive", "activating"), "must_exist": False},
    # A timer that is not running looks like a check that finds nothing.
    "kaia-package-verify.timer": {"active_states": ("active",), "must_exist": False, "must_be_enabled": True},
    "kaia-vuln-check.timer": {"active_states": ("active",), "must_exist": False, "must_be_enabled": True},
    "kaia-health-check.timer": {"active_states": ("active",), "must_exist": False, "must_be_enabled": True},
}
SYSTEMCTL = "/usr/bin/systemctl"


def unit_states(units=UNITS, runner=subprocess.run) -> list:
    """[{name, state, detail}] for each unit, from `systemctl show` (no root needed)."""
    results = []
    for unit, expect in units.items():
        try:
            out = runner(
                [SYSTEMCTL, "show", unit, "--property=LoadState,ActiveState,SubState,Result,ExecMainStatus,UnitFileState"],
                capture_output=True, text=True, timeout=10,
            )
        except Exception as e:
            results.append({"name": unit, "state": "failed", "detail": f"cannot query systemd: {e}"})
            continue
        props = dict(
            line.split("=", 1) for line in (out.stdout or "").splitlines() if "=" in line
        )
        load, active = props.get("LoadState", ""), props.get("ActiveState", "")
        sub, result = props.get("SubState", ""), props.get("Result", "")
        detail = f"{active}/{sub}, result {result or 'unknown'}"
        if out.returncode != 0 or not props:
            state, detail = "failed", f"systemctl show failed: {(out.stderr or '').strip()[:200]}"
        elif load == "not-found":
            state = "failed" if expect["must_exist"] else "off"
            detail = "unit not installed"
        elif load != "loaded" or not active or not sub or not result:
            state, detail = "failed", f"incomplete or unusable systemd status (load {load or 'unknown'}): {detail}"
        elif active == "failed" or result != "success":
            state = "failed"
        elif expect.get("sub_state") and sub != expect["sub_state"]:
            state = "failed"
        elif expect.get("must_be_enabled") and props.get("UnitFileState") != "enabled":
            state = "degraded"
            if props.get("UnitFileState"):
                detail += f"; not enabled ({props['UnitFileState']}): it will not run at boot"
            else:
                detail += "; cannot confirm it is enabled at boot"
        elif active in expect["active_states"]:
            state = "active"
        else:
            state = "failed" if expect["must_exist"] else "degraded"
        status = props.get("ExecMainStatus", "")
        results.append({"name": unit, "state": state, "detail": detail,
                        "exit": int(status) if status.isdigit() else None})
    return results
