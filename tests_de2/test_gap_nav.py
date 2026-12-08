"""The Person page's gap panel ("What might be missing?"): its list of gaps, the gap it opens at, previous / next, and
where the selection goes when the gaps change (static/tools/gaps.js, checked without a browser: node runs the module).
Owner's request 2026-12-08: "there's no way to move between the gaps". Principles: every gap is reachable from where
the panel opens; the selection survives a redraw and follows its gap after a change; a late answer is dropped; the
panel's keys reach it on the Person page."""
from __future__ import annotations

import json
import random
import shutil
import subprocess

import pytest

from de2.web.app import STATIC
from test_keys_route import run as route_cases

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

SCRIPT = r"""
import { defaultGap, gapList, latest, reselect, step } from %s;
const cases = JSON.parse(process.argv[1]);
const out = cases.map((c) => {
  const list = gapList(c.tracks, c.total, c.hz);
  const start = defaultGap(list, c.total);
  const walk = (dir) => { const seen = []; let i = start; while (i >= 0) { seen.push(i); i = step(list, i, dir); } return seen; };
  const again = list.map((g) => reselect(list, g));
  const after = c.after ? gapList(c.after, c.total, c.hz) : null;
  const moved = after ? (start >= 0 ? reselect(after, list[start]) : -1) : null;
  const L = latest(); const a = L.take(); const b = L.take();
  return { list, start, forward: walk(1), back: walk(-1), again, after, moved, stale: [L.current(a), L.current(b)] };
});
console.log(JSON.stringify(out));
"""


def gaps(cases):
    url = json.dumps((STATIC / "tools" / "gaps.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT % url, json.dumps(cases)], capture_output=True,
                       text=True, timeout=60, check=True)
    return json.loads(r.stdout)


def tracks(spans):
    return [{"t0": a, "t1": b} for a, b in spans]


def test_every_gap_is_listed_in_time_order_and_reachable_from_where_the_panel_opens():
    rng = random.Random(7)
    cases = []
    for _ in range(200):
        total = rng.randint(50, 3000)
        spans = []
        for _ in range(rng.randint(0, 8)):
            a = rng.randint(0, total - 1)
            spans.append((a, min(total, a + rng.randint(0, 400))))
        cases.append({"tracks": tracks(spans), "total": total, "hz": 10})
    for c, got in zip(cases, gaps(cases)):
        L = got["list"]
        assert L == sorted(L, key=lambda g: g["t0"])
        # every instant without a track in a stretch longer than 1 s is in exactly one listed gap
        covered = [False] * (c["total"] + 1)
        for tr in c["tracks"]:
            for t in range(tr["t0"], tr["t1"]):
                covered[t] = True
        for g in L:
            assert g["t1"] - g["t0"] > 10 and not any(covered[g["t0"] + 1:g["t1"]])
        if not L:
            assert got["start"] == -1 and got["forward"] == [] and got["back"] == []
            continue
        reached = got["forward"] + got["back"][1:]
        assert sorted(reached) == list(range(len(L)))  # every gap, each once: no wrap, no skip
        assert got["forward"] == sorted(got["forward"]) and got["back"] == sorted(got["back"], reverse=True)
        assert got["again"] == list(range(len(L)))  # a redraw on the same gaps keeps the selection


def test_it_opens_at_the_longest_gap_inside_the_persons_time_else_the_longest():
    inner = {"tracks": tracks([(100, 200), (230, 300), (500, 600)]), "total": 1000, "hz": 10}
    edges = {"tracks": tracks([(300, 900)]), "total": 1000, "hz": 10}
    a, b = gaps([inner, edges])
    assert a["list"][a["start"]] == {"t0": 300, "t1": 500}  # not the longer leading (0-100) or trailing (600-1000) gap
    assert b["list"][b["start"]] == {"t0": 0, "t1": 300}


def test_the_selection_follows_its_gap_when_the_gaps_change():
    base = tracks([(0, 100), (300, 400), (600, 1000)])  # gaps 100-300 (opened: equal length, the first) and 400-600
    shrunk = {"tracks": base, "after": tracks([(0, 150), (300, 400), (600, 1000)]), "total": 1000, "hz": 10}
    filled = {"tracks": base, "after": tracks([(0, 400), (600, 1000)]), "total": 1000, "hz": 10}
    last = {"tracks": tracks([(0, 100), (300, 1000)]), "after": tracks([(0, 1000)]), "total": 1000, "hz": 10}
    tail = {"tracks": tracks([(0, 100), (300, 400), (500, 1000)]), "after": tracks([(0, 100), (300, 1000)]),
            "total": 1000, "hz": 10}
    s, f, n, t = gaps([shrunk, filled, last, tail])
    assert s["after"][s["moved"]] == {"t0": 150, "t1": 300}  # an answer filled part of it: the rest stays chosen
    assert f["after"][f["moved"]] == {"t0": 400, "t1": 600}  # it vanished: the next one after it
    assert n["moved"] == -1  # no gap left: the panel says so
    assert t["list"][t["start"]] == {"t0": 100, "t1": 300} and t["after"][t["moved"]] == {"t0": 100, "t1": 300}


def test_a_late_answer_is_dropped():
    got = gaps([{"tracks": [], "total": 100, "hz": 10}])[0]
    assert got["stale"] == [False, True]
    src = (STATIC / "tools" / "identity.js").read_text(encoding="utf-8")
    load = src[src.index("async function loadGap()"):src.index("function prepareNext()")]
    # the answer is used only when it is still the latest request (another gap chosen, the panel closed, a newer read)
    assert load.index("if (!loads.current(token)) return;") < load.index("G.data = data")
    assert "loads.take()" in src[src.index("function closeGap()"):src.index("async function loadGap()")]


def test_the_panels_keys_reach_it_on_the_person_page():
    """N / Shift+N with the gap panel open, whatever else of the Person page is open below the page scope; the rest of
    the page's keys keep reaching their own bindings."""
    page = [{"name": "id", "scope": "page", "el": "id", "keys": [{"keys": ["J"]}, {"keys": ["R"]}, {"keys": ["Escape"]},
                                                                  {"keys": ["Enter"]}]},
            {"name": "gap", "scope": "page", "el": "gap", "keys": [{"keys": ["N"]}, {"keys": ["Shift+N"]}]}]
    others = [{"name": "bar", "scope": "bar", "el": "bar", "keys": [{"keys": ["1"]}, {"keys": ["2"]}, {"keys": ["3"]},
                                                                      {"keys": ["4"]}, {"keys": ["Enter"]}, {"keys": ["Escape"]}]},
              {"name": "viewer", "scope": "viewer", "el": "viewer",
               "keys": [{"keys": [k]} for k in ("ArrowDown", "ArrowUp", " ", "A", "W", "E", "T", "I")]}]
    globals_ = [{"keys": ["Z"]}, {"keys": ["?"]}, {"keys": ["K"]}, {"keys": ["C"]}, {"keys": ["L"]}]
    image = [{"keys": [k]} for k in ("F", "P", "M", "B", "U", "O", "V", ",", ".", "<", ">")]
    cases = [{"layers": others + page, "globals": globals_, "image": image, "key": k, "shift": shift, "target": None}
             for k, shift in (("n", False), ("n", True), ("j", False))]
    assert [r["ran"] for r in route_cases(cases)] == [["gap:N"], ["gap:Shift+N"], ["id:J"]]
