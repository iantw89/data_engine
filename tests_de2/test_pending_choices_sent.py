"""What the person chose in a preview reaches the server with the next preview and with the commit, from every way in
(docs/REDESIGN.md 12.2; owner's report 2026-12-12: in the split session a link of a chain marked wrong was drawn as
giving way, but the confirm button stayed off with "choose which link" - that page's preview never sent the pick, so
the server went on answering "blocked").

One entry point: preview.asked(body, memo) puts the pending edit's choices (the chain links marked wrong as give_way,
the take-out first) into the request. Every page that draws what stands against an edit (againstView with a memo it
keeps) sends its preview and its commit through it, and no page writes give_way itself.

asked itself is run in node (preview.js with its imports replaced by small stand-ins); the ways in are checked in the
page sources."""
from __future__ import annotations

import json
import re
import subprocess

import pytest

from test_enter_never_overrides import NODE, PAGES, STUBS, TOOLS

SCRIPT = r"""
const P = await import(process.argv[1]);
const req = { level: 'tracklet', action: 'split', targets: [7] };
const take = () => ({ requests: [{ level: 'tracklet', action: 'not_this', targets: [9] }], sentences: [] });
const out = {
  picked: P.asked({ ...req, accept: false }, { picks: new Set([12, 15]) }),
  none: P.asked({ ...req, accept: false }, { picks: new Set() }),
  fresh: P.asked({ ...req, accept: false }, {}),
  stale: P.asked({ ...req, accept: false, give_way: [99] }, { picks: new Set([12]) }),
  batch: P.asked({ requests: [req], accept: false }, { picks: new Set([12]) }),
  takeOut: P.asked({ ...req, accept: ['geometry'] }, { picks: new Set([12]), takeOut: take() }),
  noMemo: P.asked({ ...req, accept: false }, null),
  noBody: P.asked(null, { picks: new Set([12]) }),
};
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_asked_puts_the_picked_links_into_every_request(tmp_path):
    src = re.sub(r"(?m)^import .*?;\s*$", "", (TOOLS / "preview.js").read_text(encoding="utf-8"))
    mod = tmp_path / "preview_under_test.mjs"
    mod.write_text(STUBS + src, encoding="utf-8")
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT, mod.as_uri()], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["picked"]["give_way"] == [12, 15] and out["picked"]["action"] == "split"
    assert out["none"]["give_way"] == [] and out["fresh"]["give_way"] == []
    assert out["stale"]["give_way"] == [12]  # the memo is the one copy of the picks: nothing a page wrote survives
    assert out["batch"]["give_way"] == [12] and len(out["batch"]["requests"]) == 1
    # with a take-out: one batch, the take-out first, the picks and the accept at the top
    t = out["takeOut"]
    assert [x["action"] for x in t["requests"]] == ["not_this", "split"]
    assert t["give_way"] == [12] and t["accept"] == ["geometry"] and "give_way" not in t["requests"][1]
    assert "give_way" not in out["noMemo"] and out["noBody"] is None


def _code(path):
    return re.sub(r"(?m)^\s*//.*$", "", path.read_text(encoding="utf-8"))


def test_every_way_in_sends_its_preview_and_commit_through_asked():
    files = sorted(list(TOOLS.glob("*.js")) + list(PAGES.glob("*.js")))
    kept = 0
    for f in files:
        if f.name == "preview.js":
            continue
        src = _code(f)
        # no page keeps its own copy of the picks in a request (or reads one back from the view)
        assert not re.search(r"\bgive_way\s*:", src) and "giveWay" not in src, f.name
        # every memo a conflict view is drawn from goes into asked for the preview AND for the commit
        for memo in sorted(set(re.findall(r"againstView\([^,()]+(?:\([^()]*\))?[^,()]*,\s*([A-Za-z_.]+)\s*,", src))):
            sent = re.findall(r"asked\((?:[^;]|;(?!\n))*?,\s*%s\)" % re.escape(memo), src)
            assert len(sent) >= 2, (f.name, memo, len(sent))
            kept += 1
    assert kept >= 8  # the edit bar, the split session, the whole-track split, the Person page (2), People, Suggested (2)
    for f in ("session.js", "tracksplit.js", "editbar.js"):
        assert re.search(r"await preview\(asked\(", _code(TOOLS / f)), f
        assert not re.search(r"await preview\((?!asked\()", _code(TOOLS / f)), f
