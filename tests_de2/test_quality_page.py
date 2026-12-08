"""The Person page's 3D row and time filter (docs/REDESIGN.md 12.5.3), checked without a browser: node runs the rule
modules (static/tools/qrow.js, gaps.js) and the page files are checked for what they promise.

Principles: a click opens exactly the stretch drawn under the pointer (never one of another kind, never on green); the
time filter is one explicit state that follows the design's table (the slider filters only while the filter is on; a
stretch is a span; "Show all" and a review of the suspects turn it off; a commit, an undo, a change elsewhere and the gap
panel leave it as it is); from a 3D-row stretch the gap panel reaches the gaps on both sides; every text the row, the
filter and the panel show exists in both languages."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from de2.web.app import STATIC

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

SCRIPT = r"""
import { KINDS, nextFilter, runAt, stretchAt } from %s;
import { around } from %s;
const c = JSON.parse(process.argv[1]);
const out = {
  kinds: KINDS,
  runs: c.instants.map((i) => runAt(c.q.kinds, i)),
  clicks: c.instants.map((i) => stretchAt(c.q, i)),
  none: stretchAt(null, 5),
  filter: c.events.map(([state, ev]) => nextFilter(state, ev)),
  around: c.around.map(([span, dir]) => around(c.gaps, span, dir)),
};
console.log(JSON.stringify(out));
"""


def run(case):
    a = json.dumps((STATIC / "tools" / "qrow.js").as_uri())
    b = json.dumps((STATIC / "tools" / "gaps.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT % (a, b), json.dumps(case)], capture_output=True,
                       text=True, timeout=60, check=True)
    return json.loads(r.stdout)


# a 3D row (GET edit/quality's shape): agree 0-9, mismatch 10-19 (listed, bridged to 25 over a brief agree 20-21 and
# mismatch 22-25), two 30-39 (listed), the cameras don't meet 40-44 (never listed), one camera 50-59 (listed)
Q = {"kinds": [[0, 9, 1], [10, 19, 3], [20, 21, 1], [22, 25, 3], [30, 39, 2], [40, 44, 4], [50, 59, 5]],
     "stretches": [{"kind": "mismatch", "camera": "cam3", "c": 3, "tracklet": 7, "t0": 10, "t1": 25},
                   {"kind": "two", "t0": 30, "t1": 39}, {"kind": "one", "t0": 50, "t1": 59}]}
OFF, AT, SPAN = None, {"mode": "instant", "t": 5}, {"mode": "span", "t0": 10, "t1": 25, "why": None, "action": None}


def test_a_click_opens_the_stretch_drawn_there_and_nothing_on_green():
    got = run({"q": Q, "instants": [5, 12, 21, 23, 35, 42, 55, 27, 70], "events": [], "around": [], "gaps": []})
    assert got["kinds"] == [None, "agree", "two", "mismatch", "nomeet", "one"]
    assert got["runs"][2] == [20, 21, 1] and got["runs"][7] is None and got["runs"][8] is None
    c = got["clicks"]
    assert c[0] is None and c[2] is None  # green (even inside a bridged stretch): only the slider moves
    assert c[1] == c[3] == Q["stretches"][0]  # the listed mismatch, with its camera and tracklet
    assert c[4] == Q["stretches"][1] and c[6] == Q["stretches"][2]
    assert c[5] == {"kind": "nomeet", "t0": 40, "t1": 44}  # never listed, still opens (the drawn run)
    assert c[7] is None and c[8] is None and got["none"] is None  # not seen / no row yet


def test_the_time_filter_follows_the_design_table():
    ev = lambda **k: k  # noqa: E731
    stretch = ev(type="stretch", t0=30, t1=39, why={"code": "filter.why.two"}, action=None)
    cases = [
        (OFF, ev(type="slider", t=7)), (AT, ev(type="slider", t=7)), (SPAN, ev(type="slider", t=7)),
        (OFF, ev(type="toggle", t=7)), (AT, ev(type="toggle", t=7)), (SPAN, ev(type="toggle", t=7)),
        (AT, ev(type="show_all")), (SPAN, ev(type="show_all")),
        (OFF, stretch), (AT, stretch), (SPAN, stretch),
        (AT, ev(type="review")), (SPAN, ev(type="review")),
        (AT, ev(type="changed")), (SPAN, ev(type="changed")), (SPAN, ev(type="gap_panel")), (OFF, ev(type="changed")),
    ]
    got = run({"q": Q, "instants": [], "events": cases, "around": [], "gaps": []})["filter"]
    inst = {"mode": "instant", "t": 7}
    span = {"mode": "span", "t0": 30, "t1": 39, "why": {"code": "filter.why.two"}, "action": None}
    assert got == [None, inst, inst,  # the slider filters only while the filter is on; a span becomes the instant
                   inst, None, None,
                   None, None,
                   span, span, span,
                   None, None,
                   AT, SPAN, SPAN, None]


def test_from_a_stretch_the_gap_panel_reaches_the_gaps_on_both_sides():
    gaps = [{"t0": 0, "t1": 20}, {"t0": 60, "t1": 80}, {"t0": 120, "t1": 130}]
    got = run({"q": Q, "instants": [], "events": [], "gaps": gaps,
               "around": [[{"t0": 30, "t1": 39}, 1], [{"t0": 30, "t1": 39}, -1], [{"t0": 85, "t1": 90}, 1],
                          [{"t0": 140, "t1": 150}, 1], [{"t0": 2, "t1": 5}, -1]]})["around"]
    assert got == [1, 0, 2, -1, -1]


def test_every_text_of_the_row_the_filter_and_the_panel_is_in_both_languages():
    i18n = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    used = set()
    for f in ("tools/sight.js", "tools/viewer.js", "tools/identity.js", "pages/person.js", "tools/qrow.js"):
        src = (STATIC / f).read_text(encoding="utf-8")
        used |= {k for k in re.findall(r"['`]((?:quality\.|filter\.|left\.mismatch|tools\.gap\.)[a-z0-9_.]*)['`$]", src)
                 if not k.endswith(".")}  # a key built from a value (`quality.kind.${k}`): listed below
    dynamic = {f"quality.kind.{k}" for k in range(1, 6)} | {"quality.cam.4", "quality.cam.5", "filter.review"} | \
        {f"filter.why.{k}" for k in ("mismatch", "two", "single", "nomeet")} | {"look.why.at_place"}
    assert len(used) > 30
    for k in used | dynamic:
        assert k in i18n, k
        assert i18n[k].get("en") and i18n[k].get("es"), k


def test_the_person_page_says_while_the_row_is_worked_out_and_lists_only_mismatches_without_totals():
    """'calculando', never an unexplained blank; "What is left" lists the stretches where a camera doesn't match with
    their times, and no share or total of anything (not a verdict)."""
    sight = (STATIC / "tools" / "sight.js").read_text(encoding="utf-8")
    person = (STATIC / "pages" / "person.js").read_text(encoding="utf-8")
    assert "quality.computing" in sight and "stale" in sight
    assert "left.mismatch_computing" in person and "kind === 'mismatch'" in person
    for k in ("left.mismatch", "left.mismatch_none", "left.mismatch_item"):
        assert "{count}" not in json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))[k]["en"]
    people = (STATIC / "pages" / "people.js").read_text(encoding="utf-8")
    assert "edit/quality" not in people and "quality." not in people  # nothing on the People page
