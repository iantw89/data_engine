"""The chain panel's layout (static/tools/chainlayout.js), checked without a browser: node runs the module. A chain is a
cycle; every drawn link must stand between the two tracklets it joins - the closing link (the last one, back to the
first tracklet) used to be drawn at the right end of the row with nothing after it (owner's report 2026-11-30)."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from de2.web.app import STATIC

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

SCRIPT = r"""
import { chainLayout } from %s;
const cases = JSON.parse(process.argv[1]);
const out = cases.map(([n, keep]) => {
  const links = Array.from({ length: n }, (_, i) => ({ from: i, to: (i + 1) %% n }));
  return chainLayout(links, n, keep === null ? undefined : (i) => keep.includes(i));
});
console.log(JSON.stringify(out));
"""


def layouts(cases):
    url = json.dumps((STATIC / "tools" / "chainlayout.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT % url, json.dumps(cases)], capture_output=True,
                       text=True, timeout=60, check=True)
    return json.loads(r.stdout)


def collapsed(n):  # preview.js: first link, the last two (the closing one among them), when the chain has > 6 links
    return [i for i in range(n) if n <= 6 or i == 0 or i >= n - 2]


def test_every_drawn_link_stands_between_its_two_tracklets():
    cases = []
    for n in range(2, 13):
        cases += [[n, None], [n, collapsed(n)], [n, [n - 1]], [n, [0]], [n, list(range(0, n, 2))], [n, [n // 2]]]
    for (n, keep), out in zip(cases, layouts(cases)):
        drawn = list(range(n)) if keep is None else keep
        assert [x["link"] for x in out if "link" in x] == drawn, (n, keep, out)
        for k, x in enumerate(out):
            if "link" in x:
                i = x["link"]
                assert 0 < k < len(out) - 1, (n, keep, out)  # never at an end of the row
                assert out[k - 1].get("node") == i and out[k + 1].get("node") == (i + 1) % n, (n, keep, out)
            if "elided" in x:  # "N links in between" stands between two tracklets, never touches a link
                assert "node" in out[k - 1] and "node" in out[k + 1], (n, keep, out)
        assert "node" in out[0] and "node" in out[-1]
        # the chain closes where it began: the first tracklet is drawn again at the end, marked as such
        assert out[0]["node"] == 0 and out[-1] == {"node": 0, "again": True}, (n, keep, out)
        assert sum(1 for x in out if x.get("again")) == 1
        hidden = n - len(drawn)
        assert sum(x.get("elided", 0) for x in out) == hidden


CALLS = r"""
import * as L from %s;
const calls = JSON.parse(process.argv[1]);
const out = calls.map(([fn, args]) => {
  if (fn === 'chainKeep') { const [links, picks, expanded] = args; const keep = L.chainKeep(links, new Set(picks), expanded); return links.map((_, i) => keep(i)); }
  if (fn === 'escLevel') { const v = { ...args[0], open: new Set(args[0].open || []) }; return L.escLevel(v); }
  return L[fn](...args);
});
console.log(JSON.stringify(out));
"""


def run(calls):
    url = json.dumps((STATIC / "tools" / "chainlayout.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", CALLS % url, json.dumps(calls)], capture_output=True,
                       text=True, timeout=60, check=True)
    return json.loads(r.stdout)


def test_the_diagram_collapses_long_chains_but_keeps_picks_and_cuts():
    short = [{"evidence": i} for i in range(5)]
    long = [{"evidence": i, "cut": i == 4} for i in range(10)]
    a, b, c = run([["chainKeep", [short, [], False]], ["chainKeep", [long, [6], False]], ["chainKeep", [long, [], True]]])
    assert a == [True] * 5 and c == [True] * 10
    assert [i for i, k in enumerate(b) if k] == [0, 4, 6, 8, 9]  # first, the machine's cut, the pick, the last two


def test_stepping_through_links_stops_at_the_ends():
    out = run([["stepLink", [4, None, 1]], ["stepLink", [4, None, -1]], ["stepLink", [4, 0, -1]], ["stepLink", [4, 2, 1]],
               ["stepLink", [4, 3, 1]], ["stepLink", [0, None, 1]], ["stepLink", [4, 9, 1]]])
    assert out == [0, 3, 0, 3, 3, None, 0]


def test_a_blocking_chain_names_whose_answers_can_give_way():
    links = [{"may_give_way": True, "author": "ian"}, {"may_give_way": False, "author": "machine"},
             {"may_give_way": True, "author": "ana"}, {"may_give_way": True, "author": "ian"},
             {"may_give_way": False, "author": "boss", "new": True}]
    assert run([["whoGivesWay", [links]]]) == [["ian", "ana"]]


def test_esc_backs_out_one_level_at_a_time():
    out = run([["escLevel", [{"returning": True, "strips": [3], "open": [1], "focus": 1}]],
               ["escLevel", [{"returning": False, "strips": [3], "open": [1], "focus": 1}]],
               ["escLevel", [{"strips": [], "open": [1], "focus": 1}]],
               ["escLevel", [{"strips": [], "open": [2], "focus": 1}]],
               ["escLevel", [{"strips": [], "open": [], "focus": 1}]]])
    assert out == ["back", "strip", "link", "links", None]


def test_a_machine_links_pair_says_how_its_two_images_relate():
    pair = [{"det": 1}, {"det": 2}]
    out = run([["pairCaption", [{"pair": pair, "simultaneous": True, "gap_s": 0}]],
               ["pairCaption", [{"pair": pair, "simultaneous": True, "gap_s": -0.3}]],
               ["pairCaption", [{"pair": pair, "simultaneous": False, "gap_s": 1.2}]],
               ["pairCaption", [{"pair": pair, "simultaneous": None, "gap_s": 1.2}]],
               ["pairCaption", [{"pair": pair[:1], "simultaneous": True}]],
               ["pairCaption", [{"pair": [{"det": 1, "camera": "c5"}, {"det": 2, "camera": "c5"}], "simultaneous": True,
                                 "gap_s": 0.2}]]])
    assert [x and x["code"] for x in out] == ["tools.chain.pair_same", "tools.chain.pair_near", "tools.chain.pair_across",
                                              "tools.chain.pair_plain", None, "tools.chain.pair_one_cam"]
    assert out[1]["values"] == {"gap_s": 0.3} and out[2]["values"] == {"gap_s": 1.2}


def test_the_owners_three_tracklet_chain():
    """golden @refix, Person 3: 15 = 16 (ian), 16 = 12 (ian), now 12 is not 15 - the dashed 'your answer' link."""
    [out] = layouts([[3, None]])
    assert out == [{"node": 0, "again": False}, {"link": 0}, {"node": 1, "again": False}, {"link": 1},
                   {"node": 2, "again": False}, {"link": 2}, {"node": 0, "again": True}]


EQUIV = r"""
import { conflictDiff, isPicked, linkIds, whoGivesWay, chainKeep } from %s;
const [first, second] = JSON.parse(process.argv[1]);
const picks = new Set([342]);
console.log(JSON.stringify({
  ids: first.links.map(linkIds),
  picked: first.links.map((l) => isPicked(l, picks)),
  who: whoGivesWay(first.links),
  keep: first.links.map((_, i) => chainKeep(first.links, picks)(i)),
  diffFirst: conflictDiff(first, []),
  diffSecond: conflictDiff(second, [first]),
}));
"""


def test_equivalent_statements_are_one_link_and_a_second_chain_says_what_differs():
    """Equivalent statements (docs/REDESIGN.md 12.9) are one link: its ids are all of them, picking any marks it, every
    author is named; a second chain of the same preview names the tracklets and links that were not in the first."""
    eq = [{"evidence": 341, "author": "ian"}, {"evidence": 342, "author": "ana"}]
    first = {"tracklets": [{"tracklet": 10}, {"tracklet": 11}, {"tracklet": 12}], "links": [
        {"evidence": 101, "relation": "same", "may_give_way": True, "author": "ian", "equivalent": [{"evidence": 101, "author": "ian"}]},
        {"evidence": None, "relation": "same", "new": True},
        {"evidence": 341, "relation": "different", "may_give_way": True, "author": "ian", "equivalent": eq}]}
    second = {"tracklets": [{"tracklet": 10}, {"tracklet": 13}, {"tracklet": 12}], "links": [
        {"evidence": 101, "relation": "same", "may_give_way": True, "author": "ian", "equivalent": [{"evidence": 101, "author": "ian"}]},
        {"evidence": None, "relation": "same", "new": True},
        {"evidence": 500, "relation": "different", "may_give_way": True, "author": "ian"}]}
    url = json.dumps((STATIC / "tools" / "chainlayout.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", EQUIV % url, json.dumps([first, second])],
                       capture_output=True, text=True, timeout=60, check=True)
    out = json.loads(r.stdout)
    assert out["ids"] == [[101], [], [341, 342]]
    assert out["picked"] == [False, False, True]  # the page picked the second of the two: the link is marked
    assert out["who"] == ["ian", "ana"]
    assert out["diffFirst"] == {"nodes": [], "links": []}
    assert out["diffSecond"] == {"nodes": [1], "links": [2]}  # tracklet 13 and the answer 500 are new there
