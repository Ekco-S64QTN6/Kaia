"""A display that could not read something says so. It never shows a calm zero."""

import os
import re
import threading
from pathlib import Path

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

import kaia_dashboard as kd
from security import unit_health

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def unreadable(tmp_path, monkeypatch):
    broken = tmp_path / "broken.db"
    broken.write_text("not a database, however often it is asked")
    for name in ("SECURITY_DB_PATH", "ASSETS_DB_PATH", "FIM_DB_PATH"):
        monkeypatch.setattr(kd.config, name, str(broken))
    monkeypatch.setattr(kd, "query_ruleset", lambda: (False, ""))
    return broken


def test_every_reading_that_failed_is_none(unreadable):
    stop = threading.Event()
    intel, containment = kd.ThreatIntelCollector(stop), kd.ContainmentCollector(stop)
    intel.collect()
    containment.collect()
    data = intel.get_data()
    assert data["active_blocks"] is None and data["rules_counts"] == {} and data["gate_offline"]
    assert data["recent_blocks"] is None and data["recent_assets"] is None
    data = containment.get_data()
    assert data["alert_counts_24h"] is None and data["privilege_alerts"] is None and data["fim_alerts"] is None
    assert kd.shown(None) == "unknown" and kd.shown(0) == "0"


def test_a_file_watch_that_is_off_is_not_called_quiet():
    def health(state):
        return {"controls": [{"name": "fim", "state": state}]}
    assert kd.fim_line([], health("active")) == ("No FIM alerts", 3)
    assert "off" in kd.fim_line([], health("off"))[0]
    assert "unknown" in kd.fim_line([], None)[0]
    assert "cannot read" in kd.fim_line(None, health("active"))[0]


def test_a_failed_round_does_not_end_a_collector_and_its_pane_says_how_old_it_is():
    class Flaky(kd.Collector):
        INTERVAL = 0.0
        rounds = 0

        def collect(self):
            self.rounds += 1
            if self.rounds >= 3:
                self._stop_event.set()
            raise RuntimeError("disk went away")
    collector = Flaky(threading.Event(), "flaky")
    collector.run()
    assert collector.rounds == 3 and collector._problem == "disk went away"
    collector._collected_at -= 200
    manager = kd.CollectorManager()
    manager._containment._collected_at -= 200
    assert set(manager.take_snapshot().stale) == {"containment"}


def test_a_crash_of_the_terminal_dashboard_is_said(monkeypatch, capsys):
    ui = kd.KaiamonUI.__new__(kd.KaiamonUI)
    ui._cmd_stop, ui._collector_mgr = threading.Event(), type("M", (), {"stop_all": lambda self: None})()
    monkeypatch.setattr(ui, "_restore_terminal", lambda: None)
    monkeypatch.setattr(kd.signal, "signal", lambda *a: None)

    def broken(loop):
        raise ValueError("no colours")
    monkeypatch.setattr(kd.curses, "wrapper", broken)
    with pytest.raises(SystemExit) as stopped:
        ui.run()
    assert stopped.value.code == 1 and "no colours" in capsys.readouterr().err


def test_the_page_measures_its_own_silence_and_asks_before_a_lockdown():
    app = (ROOT / "core/web/static/js/app.js").read_text()
    assert "NO DATA FOR" in app and "lastSnapshotAt = Date.now()" in app
    assert not re.search(r"ac\.critical \|\| 0", app)
    console = (ROOT / "core/web/static/js/terminal.js").read_text()
    assert "Continue? [y/N]" in console


def test_a_timer_that_does_not_run_is_noticed():
    class Out:
        returncode, stderr = 0, ""

        def __init__(self, text):
            self.stdout = text

    def systemctl(cmd, **kw):
        unit = cmd[2]
        if unit == "kaia-vuln-check.timer":
            return Out("LoadState=loaded\nActiveState=inactive\nSubState=dead\nResult=success\nUnitFileState=enabled\n")
        if unit == "kaia-package-verify.timer":
            return Out("LoadState=loaded\nActiveState=active\nSubState=waiting\nResult=success\nUnitFileState=disabled\n")
        return Out("LoadState=loaded\nActiveState=active\nSubState=running\nResult=success\nUnitFileState=enabled\n")
    states = {u["name"]: u["state"] for u in unit_health.unit_states(runner=systemctl)}
    assert states["kaia-vuln-check.timer"] == "degraded" and states["kaia-package-verify.timer"] == "degraded"
    assert states["kaia-health-check.timer"] == "active"
