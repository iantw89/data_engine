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


def test_the_owners_three_tracklet_chain():
    """golden @refix, Person 3: 15 = 16 (ian), 16 = 12 (ian), now 12 is not 15 - the dashed 'your answer' link."""
    [out] = layouts([[3, None]])
    assert out == [{"node": 0, "again": False}, {"link": 0}, {"node": 1, "again": False}, {"link": 1},
                   {"node": 2, "again": False}, {"link": 2}, {"node": 0, "again": True}]
