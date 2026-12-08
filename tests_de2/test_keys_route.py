"""The key map's routing (static/tools/keyroute.js), checked without a browser: node runs the module with fake layers.
Owner's report (twice): "Pressing 'Enter' for done doesn't work on a work page." Causes: the Work page's prompt layer
never handed Enter to the open view, and every Enter binding gave up when a button had the focus - after a mouse click
the focus stays on the clicked button, so Enter pressed that button again (or nothing). The rules now
(docs/REDESIGN.md 12.7, rule 4): Enter / Space on a control reached by keyboard (Tab) is the browser's; on a control
that has the focus from a click it is the scope's, and the control is not pressed again; an unavailable action says
why; the "?" sheet lists only keys that work now."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from de2.web.app import STATIC

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

# A fake page: elements are names; `inside[a]` = the elements a contains. A case: {layers: [{name, scope, el,
# keys: [{keys, label, on?, why?, ret?}]}], key: {key, shiftKey}, target, keyboardFocus, pointer, inInput, image, globals}
SCRIPT = r"""
import { route, sheet } from %s;
import { readFileSync } from 'node:fs';
const cases = JSON.parse(readFileSync(0, 'utf8'));
const out = cases.map((c) => {
  const inside = c.inside || {};
  const el = (name) => (name ? { name, contains: (x) => Boolean(x) && (x.name === name || (inside[name] || []).includes(x.name)),
    closest: (sel) => (((sel.includes('range') ? c.sliders : c.controls) || []).includes(name) ? el(name) : null) } : null);
  const ran = [];
  const binding = (L) => (b) => ({ keys: b.keys, label: b.label || null, inInput: b.inInput,
    on: b.on === undefined ? undefined : () => b.on,
    why: b.why === undefined ? undefined : () => b.why,
    run: () => { ran.push(`${L}:${b.keys.join('')}`); return b.ret === undefined ? true : b.ret; } });
  const layers = (c.layers || []).map((L, i) => ({ scope: L.scope, el: el(L.el || L.name), used: i, keys: L.fn ? () => L.keys.map(binding(L.name)) : L.keys.map(binding(L.name)) }));
  const env = { layers, image: (c.image || []).map(binding('image')), globals: (c.globals || []).map(binding('global')), pointer: el(c.pointer),
    target: el(c.target), keyboardFocus: Boolean(c.keyboardFocus), inInput: Boolean(c.inInput), dialog: null };
  if (c.sheet) return sheet(env);
  const r = route({ key: c.key, shiftKey: Boolean(c.shift), ctrlKey: Boolean(c.ctrl), metaKey: Boolean(c.meta), altKey: Boolean(c.alt) }, env);
  return { kind: r.kind, scope: r.scope || null, why: r.why || null, ran };
});
console.log(JSON.stringify(out));
"""


def run(cases):
    url = json.dumps((STATIC / "tools" / "keyroute.js").as_uri())
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT % url], input=json.dumps(cases), capture_output=True,
                       text=True, timeout=60, check=True)
    return json.loads(r.stdout)


# the Work page with a compare prompt open: its prompt layer (the view's keys + Not sure + Skip), a viewer, the globals
COMPARE = {"inside": {"page": ["done", "card1", "viewer", "row"]}, "controls": ["done", "card1", "undo"],
           "layers": [{"name": "prompt", "scope": "prompt", "el": "page", "fn": True, "keys": [
               {"keys": ["1", "2", "3"], "label": "card"}, {"keys": ["Y", "X", "Q"], "label": "mark"},
               {"keys": ["Shift+X"], "label": "rest"}, {"keys": ["Enter"], "label": "done"},
               {"keys": ["4"], "label": "unsure"}, {"keys": ["N"], "label": "skip"}]},
               {"name": "viewer", "scope": "viewer", "el": "viewer", "keys": [{"keys": [" "], "label": "select"}]}],
           "globals": [{"keys": ["Z"], "label": "undo"}, {"keys": ["?"], "label": "help"}]}


def case(base, **kw):
    return {**base, **kw}


def test_enter_after_a_mouse_click_is_the_scopes_enter_and_presses_nothing_again():
    out = run([
        case(COMPARE, key="Enter"),                                   # nothing focused
        case(COMPARE, key="Enter", target="card1"),                   # the card button clicked last (pointer focus)
        case(COMPARE, key="Enter", target="undo"),                    # a button outside every layer (Recent answers)
        case(COMPARE, key=" ", target="card1", pointer="row"),        # Space too
    ])
    assert [x["kind"] for x in out] == ["ran", "ran", "ran", "ran"]
    assert [x["ran"] for x in out] == [["prompt:Enter"], ["prompt:Enter"], ["prompt:Enter"], ["viewer: "]]


def test_enter_on_a_control_reached_by_keyboard_is_the_browsers():
    [r] = run([case(COMPARE, key="Enter", target="card1", keyboardFocus=True)])
    assert r == {"kind": "native", "scope": None, "why": None, "ran": []}
    # keyboard focus on something that is not a control (a tracklet row): routed as usual
    [r] = run([case(COMPARE, key="Enter", target="row", keyboardFocus=True)])
    assert r["kind"] == "ran" and r["ran"] == ["prompt:Enter"]


def test_a_clicked_control_is_not_pressed_again_when_no_scope_takes_enter():
    page = {"controls": ["b"], "layers": [{"name": "v", "scope": "viewer", "el": "x", "keys": [{"keys": ["A"]}]}]}
    out = run([case(page, key="Enter", target="b"), case(page, key="Enter", target="b", keyboardFocus=True),
               case(page, key="Enter")])
    assert [x["kind"] for x in out] == ["swallow", "native", "none"]


def test_an_unavailable_action_says_why_instead_of_doing_nothing():
    page = case(COMPARE)
    page["layers"] = [{**page["layers"][0], "keys": [{"keys": ["Enter"], "label": "done", "why": "Mark a card first"},
                                                    {"keys": ["N"], "label": "skip"}]}]
    [r] = run([case(page, key="Enter", target="card1")])
    assert r == {"kind": "explain", "scope": "prompt", "why": "Mark a card first", "ran": []}


def test_scopes_nest_session_over_bar_over_prompt():
    page = {"inside": {"page": ["sess", "bar"]}, "layers": [
        {"name": "prompt", "scope": "prompt", "el": "page", "keys": [{"keys": ["Enter"]}, {"keys": ["4"]}]},
        {"name": "bar", "scope": "bar", "el": "bar", "keys": [{"keys": ["4"], "on": False}, {"keys": ["Enter"], "on": True, "why": "Choose where it goes first"}]},
        {"name": "sess", "scope": "session", "el": "sess", "keys": [{"keys": ["1", "2", "3", "4", "5"]}, {"keys": ["Enter"], "ret": False}]}]}
    out = run([case(page, key="4"), case(page, key="Enter")])
    assert out[0]["ran"] == ["sess:12345"]                     # the session's digits win: never "Not sure" by accident
    assert out[1]["kind"] == "explain" and out[1]["scope"] == "bar"   # session passes Enter, the bar explains
    page["layers"] = [L for L in page["layers"] if L["name"] != "sess"]
    page["layers"][1]["keys"][1]["on"] = False                 # no pending edit: the bar's Enter does not apply
    [r] = run([case(page, key="Enter")])
    assert r["ran"] == ["prompt:Enter"]


def test_every_declared_key_reaches_its_handler_in_its_scope():
    """The final table (12.7 rule 4), one layer per scope; each key, pressed with the tools above it closed, reaches
    the binding that declares it - none is swallowed by a guard or lost to another scope."""
    table = [("question", [["Enter", "Escape"], ["D"]]), ("chooser", [["1", "2"], ["9"], ["0"], ["+"], ["Escape"]]),
             ("chain", [["S"], ["Shift+S"], ["G"], ["Shift+G"], ["Escape"]]),
             ("session", [["1", "2", "3", "4", "5", "6", "7", "8", "9"], ["Shift+P"], ["Shift+M"], ["Shift+U"], ["P", "M", "U"], ["Enter"], ["Escape"]]),
             ("bar", [["1"], ["2"], ["3"], ["4"], ["Enter"], ["Escape"]]),
             ("prompt", [["1", "2", "3", "4", "5", "6", "7", "8"], ["Y", "X", "Q"], ["Shift+X"], ["Enter"], ["N"]]),
             ("viewer", [["ArrowDown"], ["ArrowUp"], ["ArrowRight"], ["ArrowLeft"], [" "], ["A"], ["W"], ["E"], ["T"], ["I"]]),
             ("page", [["J"], ["R"], ["Escape"], ["Enter"]])]
    globals_ = [{"keys": ["Z"]}, {"keys": ["?"]}, {"keys": ["K"]}, {"keys": ["C"]}, {"keys": ["L"]}]
    cases, want = [], []
    for i, (scope, bindings) in enumerate(table):
        layers = [{"name": s, "scope": s, "el": s, "keys": [{"keys": k} for k in bs]} for s, bs in table[i:]]
        for b in bindings:
            for k in b:
                shift = k.startswith("Shift+")
                key = k[6:].lower() if shift else (k.lower() if len(k) == 1 else k)
                for target, kb in ((None, False), ("btn", False)):  # nothing focused / a clicked button focused
                    cases.append({"layers": layers, "globals": globals_, "key": key, "shift": shift, "target": target,
                                  "keyboardFocus": kb, "controls": ["btn"]})
                    want.append(f"{scope}:{''.join(b)}")
    for g in globals_:
        cases.append({"layers": [], "globals": globals_, "key": g["keys"][0].lower(), "target": "btn", "controls": ["btn"]})
        want.append(f"global:{g['keys'][0]}")
    got = run(cases)
    assert [r["ran"][0] if r["ran"] else r["kind"] for r in got] == want


def test_a_focused_slider_steps_with_its_own_keys_however_it_got_the_focus():
    # the Person page: the viewer's arrows (rows, folds) and a time slider (tools/sight.js) in the identity tool
    page = {"inside": {"page": ["viewer", "slider", "button"]}, "controls": ["button"], "sliders": ["slider"],
            "layers": [{"name": "viewer", "scope": "viewer", "el": "page", "keys": [
                {"keys": ["ArrowRight"], "label": "fold"}, {"keys": ["ArrowDown"], "label": "move"},
                {"keys": ["Enter"], "label": "enter"}]}]}
    out = run([{**page, "key": "ArrowRight", "target": "slider", "keyboardFocus": False},
               {**page, "key": "ArrowDown", "target": "slider", "keyboardFocus": True, "shift": True},
               {**page, "key": "PageUp", "target": "slider"},
               {**page, "key": "ArrowRight", "target": "button"},
               {**page, "key": "Enter", "target": "slider"}])
    assert [o["kind"] for o in out[:3]] == ["native"] * 3 and not any(o["ran"] for o in out[:3])
    assert out[3]["ran"] == ["viewer:ArrowRight"]  # anywhere else the arrows are the scopes'
    assert out[4]["ran"] == ["viewer:Enter"]  # a slider takes its stepping keys only


def test_typing_in_a_field_keeps_the_letters_but_the_chooser_reads_its_digits():
    page = {"layers": [{"name": "ch", "scope": "chooser", "el": "ch", "keys": [{"keys": ["1"], "inInput": True}]},
                       {"name": "p", "scope": "prompt", "el": "p", "keys": [{"keys": ["N"]}]}]}
    out = run([case(page, key="1", inInput=True), case(page, key="n", inInput=True)])
    assert out[0]["ran"] == ["ch:1"] and out[1]["kind"] == "none"


def test_ctrl_z_is_z_routed_the_same_way_and_other_chords_are_the_browsers():
    """Undo has one entry point: Ctrl+Z (Cmd+Z) goes through the same scopes as Z, so where Z says why it is
    unavailable (no Recent answers on the page) Ctrl+Z says the same, a layer that takes Z takes Ctrl+Z, and in a text
    field or a dialog both are left alone. Before, keys.js ran the global Z binding directly for Ctrl+Z."""
    undo_here = {"globals": [{"keys": ["Z"], "label": "undo"}]}
    undo_not_here = {"globals": [{"keys": ["Z"], "why": "Nothing is undone here"}]}
    layer_z = {"layers": [{"name": "p", "scope": "page", "el": "p", "keys": [{"keys": ["Z"]}]}], **undo_here}
    out = run([case(undo_here, key="z", ctrl=True), case(undo_here, key="z", meta=True),
               case(undo_not_here, key="z", ctrl=True), case(undo_not_here, key="z"),
               case(layer_z, key="z", ctrl=True),
               case(undo_here, key="z", ctrl=True, inInput=True),
               case(undo_here, key="z", ctrl=True, shift=True), case(undo_here, key="z", ctrl=True, alt=True),
               case({"layers": [{"name": "p", "scope": "page", "el": "p", "keys": [{"keys": ["X"]}, {"keys": ["Enter"]}]}]}, key="x", ctrl=True),
               case({"layers": [{"name": "p", "scope": "page", "el": "p", "keys": [{"keys": ["Enter"]}]}]}, key="Enter", ctrl=True)])
    assert out[0]["ran"] == ["global:Z"] and out[1]["ran"] == ["global:Z"]
    assert out[2] == out[3] == {"kind": "explain", "scope": "global", "why": "Nothing is undone here", "ran": []}
    assert out[4]["ran"] == ["p:Z"]
    assert [o["kind"] for o in out[5:]] == ["none"] * 5 and not any(o["ran"] for o in out[5:])


def test_the_help_sheet_lists_only_keys_that_work_now():
    page = {"sheet": True, "layers": [
        {"name": "sess", "scope": "session", "el": "s", "keys": [{"keys": ["1", "2", "4"], "label": "paint"}, {"keys": ["Enter"], "label": "confirm"}]},
        {"name": "bar", "scope": "bar", "el": "b", "keys": [{"keys": ["4"], "label": "not sure", "on": False}]},
        {"name": "prompt", "scope": "prompt", "el": "p", "fn": True, "keys": [{"keys": ["4"], "label": "unsure"}, {"keys": ["Y"], "label": "same"},
                                                                          {"keys": ["Enter"], "label": "done"}, {"keys": ["N"], "label": "skip"}]}],
        "image": [{"keys": ["Y"], "label": "img"}], "globals": [{"keys": ["?"], "label": "help"}]}
    [groups] = run([page])
    flat = {(g["scope"], r["label"]): r["keys"] for g in groups for r in g["rows"]}
    assert flat == {("image", "img"): ["Y"], ("session", "paint"): ["1", "2", "4"], ("session", "confirm"): ["Enter"],
                    ("prompt", "same"): ["Y"], ("prompt", "skip"): ["N"], ("global", "help"): ["?"]}
