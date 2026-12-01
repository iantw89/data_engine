"""The suggested groups of the Unassigned list in a real browser (docs/REDESIGN.md 12.11; on demand: needs Playwright
and a running dev server on a SCRATCH copy of a recording - it COMMITS one group answer and undoes it):
DE2_BROWSER_URL=http://127.0.0.1:8641/r/<recording> [DE2_PLAYWRIGHT_PYTHON=...] pytest tests_de2/test_groups_browser.py
Y on a group starts the bar's pending edit with the group's boxes chosen and its preview; Enter commits ONE answer; the
group is gone, the next entry takes its place on the screen and becomes the current one (12.7 rule 6); Z brings the
group back as it was; N moves the current entry; X starts "Not <person>"; at 700 px nothing scrolls sideways; no
console error."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

URL = os.environ.get("DE2_BROWSER_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DE2_BROWSER_URL (a dev server on a scratch copy) is not set")
SCRIPT = Path(__file__).with_name("browser_groups_check.py")


def test_group_flow_in_a_browser(tmp_path):
    py = os.environ.get("DE2_PLAYWRIGHT_PYTHON", sys.executable)
    r = subprocess.run([py, str(SCRIPT), URL, str(tmp_path)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((tmp_path / "groups.json").read_text(encoding="utf-8"))
    assert not res.pop("console"), res
    bad = {k: v for k, v in res.items() if not v["ok"]}
    assert not bad, json.dumps(bad, indent=1)[:3000]
