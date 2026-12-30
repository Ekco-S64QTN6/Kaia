"""The HUD's canvases, run by node with a recording canvas: what arrives is drawn, and where."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parent.parent / "core/web/static/js"

STAGE = """
const drawn = [];
const ctx = new Proxy({ textAlign: 'left' }, {
  get: (o, k) => k === 'measureText' ? (t) => ({ width: String(t).length * 6 })
    : k in o ? o[k] : (...a) => { drawn.push([k, o.fillStyle, ...a]); },
  set: (o, k, v) => { o[k] = v; return true; } });
const canvas = { getContext: () => ctx, addEventListener() {}, getBoundingClientRect: () => ({ width: 600, height: 170 }) };
let frame = null;
global.window = { devicePixelRatio: 1, esc: String };
global.document = { hidden: false };
global.ResizeObserver = class { observe() {} };
global.requestAnimationFrame = (f) => { frame = f; };
"""


def run(script: str, use: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    out = subprocess.run([node, "-e", STAGE + (JS / script).read_text() + use + "\nconsole.log(JSON.stringify(result));"],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_the_waterfall_draws_the_events_it_counts():
    ticks = run("waterfall.js", """
const w = new SyscallWaterfallCanvas(canvas, null, null);
const at = Date.now() / 1000;
w.update([{ timestamp: at - 1, syscall: 'sys_enter_execve' }, { timestamp: at - 30, syscall: 'sys_enter_unlink' },
          { timestamp: at - 300, syscall: 'sys_enter_execve' }], 'test');
drawn.length = 0;
frame(5000);                                   // the page has been open for five seconds
const result = drawn.filter((d) => d[0] === 'fillRect' && d[4] === 2).map((d) => [d[2], d[3]]);
""")
    assert len(ticks) == 2
    (half_x, unlink_y), (now_x, exec_y) = sorted(ticks)
    assert now_x > 570 and 280 < half_x < 360 and exec_y < unlink_y


def test_the_radar_places_a_block_by_its_time_and_no_label_over_another():
    result = run("radar.js", """
const r = new window.NetworkRadarCanvas(canvas, null, null);
const iso = (s) => new Date(Date.now() - s * 1000).toISOString();
const dist = (seconds) => {
  r.update({ recent_blocks: [{ ip: '203.0.113.42', blocked_at: iso(seconds) }] });
  drawn.length = 0; frame(100);
  const dot = drawn.find((d) => d[0] === 'arc' && d[1] === '#ff3860' && d[4] === 4);
  return Math.hypot(dot[2] - 300, dot[3] - 89);
};
const near = dist(5), far = dist(80000);
r.update({ recent_blocks: [{ ip: '203.0.113.42', blocked_at: iso(5) }],
  recent_assets: Array.from({ length: 40 }, (_, i) => ({ ip: '10.0.0.' + i, hostname: 'device-' + i, detection_vector: 'ARP', last_seen: iso(i) })) });
drawn.length = 0; frame(200);
const labels = drawn.filter((d) => d[0] === 'fillText' && /device|BLOCKED/.test(d[2])).map((d) => [d[3], d[3] + d[2].length * 6, d[4]]);
const result = { near, far, labels };
""")
    assert result["near"] < result["far"] * 0.6
    labels = result["labels"]
    assert len(labels) > 3
    for i, (left, right, y) in enumerate(labels):
        assert left > 0 and right < 600
        assert not any(left < r and right > l and abs(y - v) < 11 for l, r, v in labels[i + 1:])
