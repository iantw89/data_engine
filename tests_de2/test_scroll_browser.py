"""Rule 6 of docs/REDESIGN.md 12.7 in a real browser, per container (on demand: needs Playwright and a running server on
a SCRATCH copy of a recording - it commits and undoes nothing, but a verdict key commits: never point it at real state):
DE2_BROWSER_URL=http://127.0.0.1:8632/r/<recording> (dev mode) pytest tests_de2/test_scroll_browser.py
The split session's strip, the viewer's "Over time" strip, the Work page's neighbour strip (work?det=) and the track
split's camera lanes (the moment moved) scrolled to the right, then each detection key and K C L over an image in view: the first image that was in view stays at the same pixel (or, the strip being shorter now, it is
at its end), the strip does not move on the page; a zoom in the split strip keeps the page; the Recent answers panel keeps
its scroll through a repaint; an Unassigned box stays in place when it expands and folds; no console error. Measured
2026-11-30 on golden @refix: before the mechanism a B in the "Over time" strip sent it back to the start."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

URL = os.environ.get("DE2_BROWSER_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DE2_BROWSER_URL (a dev server on a scratch copy) is not set")
SCRIPT = Path(__file__).with_name("browser_scroll_check.py")


def test_redraws_keep_what_is_looked_at(tmp_path):
    py = os.environ.get("DE2_PLAYWRIGHT_PYTHON", sys.executable)  # an interpreter that has Playwright
    r = subprocess.run([py, str(SCRIPT), URL, str(tmp_path)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((tmp_path / "scroll.json").read_text(encoding="utf-8"))
    assert not res.pop("console"), res
    bad = {k: v for k, v in res.items() if isinstance(v, dict) and not (v["ok"] or v.get("clamped_at_end"))}
    assert not bad, json.dumps(bad, indent=1)[:3000]
