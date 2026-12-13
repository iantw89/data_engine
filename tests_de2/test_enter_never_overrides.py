"""Enter never confirms over a warning (docs/REDESIGN.md 14.5; owner 2026-12-08, on the overseer's report that 1 then
Enter joined two different people one camera shows at once: "I accept removing the 'Enter' as default").

The override of a warning - "Same person anyway" over a same-time conflict, any other measured geometry, "they look
different" (all of them accepted by the one accept 'geometry') - is never bound to Enter, never the primary button and
never shows an Enter hint; it stays a button the person clicks. A clear take-out offer stays the main button on Enter.
With no clear take-out, Enter says which button to click instead of confirming. One rule (preview.enterOf,
preview.previewButtons, preview.enterBinding) and every way in goes through it: the People page's bar, the Person
page's "Same person as" / gap / fragment joins, the edit bar, the split session, the whole-track split, the Suggested
compare's Done, the Suggested same-time purity prompt's Y "Same", the review bar.

The behaviour is checked by running preview.js itself in node (its imports replaced by small stand-ins), on a preview
of every warning kind; the ways in are checked in the page sources."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from de2.web.app import STATIC

NODE = shutil.which("node")
TOOLS = STATIC / "tools"
PAGES = STATIC / "pages"
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))

STUBS = r"""
const kids = (c) => c.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false);
const h = (tag, attrs = {}, ...children) => {
  const el = { tag, attrs: attrs || {}, children: kids(children), dataset: {}, classList: { add() {} } };
  el.append = (...c) => { el.children.push(...kids(c)); };
  return el;
};
const kbd = (k) => ({ tag: 'kbd', key: k, children: [] });
const t = (key, v) => (v && v.button ? `${key}|${v.button}` : key);
const say = (x) => (x && x.code) || '';
const clock = () => '0:00';
const when = () => '';
const get = async () => ({});
const imageCell = () => h('div', { class: 'img-cell' });
const chainView = () => ({ el: h('div'), ready: true });
"""

SCRIPT = r"""
import { readFileSync } from 'node:fs';
const P = await import(process.argv[1]);
const cases = JSON.parse(readFileSync(0, 'utf8'));
const cls = (b) => (b.attrs.class || '').split(/\s+/);
const out = cases.map((pv) => {
  const commit = () => 'COMMITTED';
  const memo = {};
  const v = P.againstView(pv, memo, { takeOut: true, onChange: () => {} });
  const enter = P.enterOf(v, commit);
  const box = P.previewButtons({ view: v, onCommit: commit, onCancel: () => {} });
  const buttons = box.children;
  const commitBtn = buttons.find((b) => b.attrs.onclick === commit);
  const enterTarget = buttons.find((b) => cls(b).includes('pv-commit')) || null;
  let chose = null;
  if (enter.run && enter.run !== commit) { enter.run(); chose = Boolean(memo.takeOut); }
  return {
    warned: v.warned,
    enterCommits: enter.run === commit,
    enterChoosesTakeOut: chose,
    why: enter.why,
    commitClasses: cls(commitBtn),
    commitHint: commitBtn.children.some((c) => c.tag === 'kbd'),
    commitDisabled: Boolean(commitBtn.attrs.disabled),
    enterTargetIsCommit: enterTarget === commitBtn,
    enterTargetHint: enterTarget ? enterTarget.children.some((c) => c.tag === 'kbd') : null,
    primaries: buttons.filter((b) => cls(b).includes('primary')).map((b) => (b === commitBtn ? 'commit' : 'other')),
    hints: buttons.filter((b) => b.children.some((c) => c.tag === 'kbd' && c.key === 'Enter')).length,
    held: box.dataset.enterWhy || null,
  };
});
console.log(JSON.stringify(out));
"""


def _module(tmp_path):
    src = (TOOLS / "preview.js").read_text(encoding="utf-8")
    src = re.sub(r"(?m)^import .*?;\s*$", "", src)
    path = tmp_path / "preview_under_test.mjs"
    path.write_text(STUBS + src, encoding="utf-8")
    return path


def _run(tmp_path, cases):
    mod = _module(tmp_path)
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT, mod.as_uri()], input=json.dumps(cases),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _side(name):
    return {"name": name, "t0": 0, "t1": 1, "det": 1, "image": {"det": 1}}


def _pair():
    return {"camera": "cam1", "t": 5, "a": _side("Persona 3"), "b": _side("Persona 1")}


def _offer(name, tracklets=(7,)):
    return {"sentence": {"code": "edit.geometry.take_out_one", "values": {"identity_name": name}},
            "tracklets": list(tracklets), "requests": [{"level": "tracklet", "action": "not_this", "targets": list(tracklets)}],
            "card": []}


SENT = {"code": "edit.geometry.two_poses", "values": {}}
WARNINGS = {
    # what was seen on screen: two different people, no single tracklet to take out
    "same_time_no_offer": {"kind": "geometry", "check": "two_poses", "sentence": SENT, "pairs": [_pair()],
                           "take_out": {"offers": [], "clear": False}},
    "same_time_unclear": {"kind": "geometry", "check": "two_poses", "sentence": SENT, "pairs": [_pair()],
                          "take_out": {"offers": [_offer("Persona 3"), _offer("Persona 1", (8,))], "clear": False}},
    "geometry_plain": {"kind": "geometry", "check": "two_poses", "sentence": SENT, "t": 5, "camera": "cam1", "dets": []},
    "geometry_inconsistent": {"kind": "geometry", "check": "inconsistent", "sentence": SENT, "t": 5, "camera": None,
                              "dets": []},
    "looks_different": {"kind": "looks_different", "check": "looks_different", "similar": 0.4,
                        "sentence": {"code": "edit.geometry.looks_different", "values": {}}, "seen_a": [], "seen_b": []},
}
CLEAR = {"kind": "geometry", "check": "two_poses", "sentence": SENT, "pairs": [_pair()],
         "take_out": {"offers": [_offer("Persona 3")], "clear": True}}


def _pv(*items, blocked=False):
    return {"sentence": {"code": "edit.effect.join", "values": {}}, "against": list(items), "accept": ["geometry"],
            "blocked": blocked, "notes": []}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_no_override_of_a_warning_is_on_enter_or_primary(tmp_path):
    names = list(WARNINGS)
    got = dict(zip(names, _run(tmp_path, [_pv(WARNINGS[n]) for n in names])))
    for name, r in got.items():
        assert r["warned"], name
        assert not r["enterCommits"], name  # Enter never presses the override
        assert "pv-commit" not in r["commitClasses"] and "pv-anyway" in r["commitClasses"], name
        assert "primary" not in r["commitClasses"] and not r["commitHint"], name
        assert not r["commitDisabled"], name  # it stays a button the person clicks
        assert r["hints"] == 0 and r["primaries"] == [], name  # no button shows Enter; none is the main one
        # Enter says which button to click (the override's own label), never nothing
        assert r["why"] == "tools.pv.enter_warned|tools.pv.same_anyway" and r["held"] == r["why"], name


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_clear_take_out_stays_on_enter_and_no_warning_confirms_on_enter(tmp_path):
    clear, plain = _run(tmp_path, [_pv(CLEAR), _pv()])
    assert clear["warned"] and not clear["enterCommits"] and clear["enterChoosesTakeOut"]
    assert clear["enterTargetHint"] and not clear["enterTargetIsCommit"] and clear["primaries"] == ["other"]
    assert "primary" not in clear["commitClasses"] and not clear["commitHint"] and clear["hints"] == 1
    assert plain["enterCommits"] and not plain["warned"] and plain["enterTargetIsCommit"]
    assert plain["primaries"] == ["commit"] and plain["commitHint"] and plain["held"] is None


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_missing_pick_is_said_before_the_warning(tmp_path):
    (r,) = _run(tmp_path, [_pv(WARNINGS["same_time_no_offer"], blocked=True)])
    assert not r["enterCommits"] and r["why"] == "tools.pv.pick_first" and r["held"] == "tools.pv.pick_first"


def _code(path):
    return re.sub(r"(?m)^\s*//.*$", "", path.read_text(encoding="utf-8"))


def test_every_way_in_decides_enter_through_the_one_rule():
    """Every page that draws a preview's buttons takes them from againstView's result (view: v, so `warned` reaches
    them), and every Enter under a preview is decided by preview.enterOf / preview.enterBinding: no page keeps its own
    copy of "Enter commits" or of the take-out choice."""
    files = sorted(list(TOOLS.glob("*.js")) + list(PAGES.glob("*.js")))
    users = 0
    for f in files:
        if f.name == "preview.js":
            continue
        src = _code(f)
        assert "mainTakeOut" not in src, f.name  # the take-out on Enter is enterOf's
        for call in re.findall(r"previewButtons\(\{[^}]*", src):
            if "ready: false" in call:
                continue  # no preview yet (a choice first, a refusal): nothing to override
            assert call.removeprefix("previewButtons({").strip().startswith("view: v"), (f.name, call[:80])
            users += 1
        # an Enter that presses the preview's .pv-commit is the one binding
        assert not re.search(r"keys: \['Enter'\][^\n]*\.pv-commit", src), f.name
        for m in re.finditer(r"\b(?:p|S|root)\.commitNow = ([^;]+);", src):
            assert m.group(1).strip() in ("null", "enter.run"), (f.name, m.group(0))
    assert users >= 10
    for f, n in (("people.js", 1), ("work.js", 2)):  # work.js: the purity prompt and the looks question
        assert _code(PAGES / f).count("enterBinding(() =>") == n, f
    assert _code(TOOLS / "identity.js").count("enterBinding(() =>") == 1
    for f in ("editbar.js", "session.js", "tracksplit.js"):
        assert "enterOf(" in _code(TOOLS / f), f
    work = _code(PAGES / "work.js")
    assert "st.enter = enterOf(v, doCompare)" in work and "doneKbd.hidden = Boolean(v.warned)" in work
    assert "doneBtn.classList.toggle('primary', !v.warned)" in work
    for key in ("tools.pv.enter_warned", "tools.pv.same_anyway"):
        assert CATALOG[key]["en"] and CATALOG[key]["es"], key
    assert "{button}" in CATALOG["tools.pv.enter_warned"]["en"] and "{button}" in CATALOG["tools.pv.enter_warned"]["es"]
