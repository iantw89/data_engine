"""de2.edits (docs/REDESIGN.md 12.3): the catalogue, one State path per action, preview changes nothing, multi-target
answers, the follow-up of detached groups, unusable detections, prompts (12.4) and their asked memory."""
import json
import re

import numpy as np
import pytest

from de2 import config, edits, propose, publish, questions, suspects
from de2.questions import Engine
from de2.state import EDIT_KINDS, OUT, UNUSABLE, VERDICTS, EditError, NeedsAccept, Stale, State
from de2.web.app import STATIC
from synthetic import fingerprint, make_scene, make_tiny, state_hash
from test_questions import fake_links
from de2.workspace import Workspace

CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
SPANS = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29), (1, 20, 29)]
EDGES = [(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9)]


def known(code):
    return code in CATALOG or f"{code}.other" in CATALOG


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    """The follow-up computed inline (the server computes it in a background thread; tested below)."""
    monkeypatch.setattr(edits.FollowUps, "background", False)


def scene(tmp_path, name="tiny", edges=EDGES):
    """Person X = tracklets 0..3 (machine links 0-1-2-3, four cameras at once); 4 and 5 alone, later."""
    return make_tiny(tmp_path, SPANS, edges=edges, name=name)


def requests(st, d) -> dict:
    """A valid request for every catalogue action on the scene above."""
    x, y, z = st.identity_of(0), st.identity_of(4), st.identity_of(5)
    tl = lambda ts, k=0: {"level": "tracklet", "targets": ts, "seen": {str(t): [d[t][k]] for t in ts}}  # noqa: E731
    out = {("detection", v): {"level": "detection", "action": v, "targets": [d[4][2], d[4][3]]}
           for v in edits.VERDICT_ACTIONS}
    out[("detection", "someone_else")] = {"level": "detection", "action": "someone_else", "targets": [d[0][2]]}
    out[("tracklet", "not_this")] = {**tl([0]), "action": "not_this", "identity": x, "rest": [d[1][0], d[2][0]]}
    out[("tracklet", "belongs")] = {**tl([0]), "action": "belongs", "identity": x, "rest": [d[1][0]],
                                    "other": {"identity": y, "seen": [d[4][0]]}}
    out[("tracklet", "not_person")] = {**tl([3]), "action": "not_person"}
    out[("tracklet", "split")] = {**tl([3]), "action": "split", "at": [d[3][5]], "seen": {"3": d[3]}}
    out[("tracklet", "split_track")] = {"level": "tracklet", "action": "split_track", "targets": [0, 1, 2, 3],
                                        "seen": {str(t): [d[t][0], d[t][9]] for t in (0, 1, 2, 3)}, "identity": x,
                                        "at_t": 5}
    out[("tracklet", "one_person")] = {**tl([1, 2]), "action": "one_person"}
    out[("tracklet", "not_sure")] = {**tl([1]), "action": "not_sure", "identity": x}
    out[("tracklet", "all_this")] = {**tl([0]), "action": "all_this", "identity": x, "rest": [d[1][0], d[2][0]]}
    out[("identity", "same_as")] = {"level": "identity", "action": "same_as", "targets": [y], "seen": [d[4][1]],
                                    "other": {"identity": z, "seen": [d[5][1]]}}
    out[("identity", "apart")] = {"level": "identity", "action": "apart", "targets": [x], "seen": [d[0][1]],
                                  "other": {"identity": y, "seen": [d[4][1]]}}
    out[("identity", "rename")] = {"level": "identity", "action": "rename", "targets": [x], "label": " Ana  B "}
    out[("identity", "not_sure")] = {"level": "identity", "action": "not_sure", "targets": [x], "seen": [d[0][1]],
                                     "other": {"identity": y, "seen": [d[4][1]]}}
    out[("identity", "lookalikes")] = {"level": "identity", "action": "lookalikes", "targets": [x], "fragments": [y]}
    out[("identity", "looks")] = {"level": "identity", "action": "looks", "targets": [x], "identity": x,
                                  "looks": {"said": "yes", "looks": [[d[0][1]], [d[2][1]]], "bounds": [5]}}
    return out


def alike(monkeypatch, st, d):
    """Appearance for the look-alike action on this scene (test_lookalikes.install): 4 looks like X, X confirmed."""
    from test_lookalikes import E1, E2, install
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1, 5: E2})


# --------------------------------------------------------------------------- the catalogue
def test_catalogue_is_complete_and_has_one_implementation_per_action():
    cat = edits.catalogue()
    assert cat["levels"] == ["detection", "tracklet", "identity"]
    keys = {(lv, a["id"]) for lv in cat["levels"] for a in cat["actions"][lv]}
    assert keys == set(edits.HANDLERS) == set(edits.STATE_ACTIONS)
    assert set(cat["verdicts"]) == set(VERDICTS)  # every detection verdict of 12.1
    assert {a["id"] for a in cat["actions"]["detection"]} == set(VERDICTS) | {"someone_else"}
    assert [a["id"] for a in cat["actions"]["tracklet"]] == ["not_this", "belongs", "not_person", "split",
                                                            "split_track", "one_person", "not_sure", "all_this"]
    assert [a["id"] for a in cat["actions"]["identity"]] == ["same_as", "apart", "rename", "not_sure", "lookalikes",
                                                             "looks"]
    for lv in cat["levels"]:
        hot = [a["key"] for a in cat["actions"][lv] if a["key"] is not None]  # a step reached via another: no key
        assert len(set(hot)) == len(hot)
        assert all(a.get("via") for a in cat["actions"][lv] if a["key"] is None)
        for a in cat["actions"][lv]:
            assert known(a["label"]) and (a["hint"] is None or known(a["hint"])), a
    se = next(a for a in cat["actions"]["detection"] if a["id"] == "someone_else")
    assert se["records"] == "route" and se["route"] == {"level": "tracklet", "action": "not_this",
                                                        "split_first_min_dets": config.EDIT_SPLIT_FIRST_DETS}
    assert edits.catalogue() == cat  # the same every time it is asked for


OLD_PATH = ("say_same", "say_different", "cut", "reject", "retract", "retry", "rename")


@pytest.mark.parametrize("key", sorted(edits.STATE_ACTIONS))
def test_each_action_reaches_exactly_one_state_path(tmp_path, monkeypatch, key):
    st, d = scene(tmp_path)
    alike(monkeypatch, st, d)
    req = requests(st, d)[key]
    for name in OLD_PATH:  # the old operations are never used by the edit path
        monkeypatch.setattr(State, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("old path")))
    if key == ("detection", "someone_else"):
        with pytest.raises(EditError) as e:
            edits.commit(st, req, "u")
        assert e.value.code == "edit.use_tracklet_tool"
        return
    reqs, _ = edits.parse(req)
    acts, unsure = edits.translate(st, reqs)
    assert {a["action"] for a in acts} <= set(edits.STATE_ACTIONS[key])
    assert bool(unsure) == (not edits.STATE_ACTIONS[key])
    h, before = state_hash(st), st.log(limit=1)[0]["id"]
    p = edits.preview(st, req, "u")
    assert state_hash(st) == h and known(p["sentence"]["code"]), p["sentence"]
    out = edits.commit(st, req, "u")
    assert known(out["result"]["code"]), out["result"]
    rows = [r for r in st.log(limit=50) if r["id"] > before]
    assert {r["kind"] for r in rows} <= set(EDIT_KINDS) | {"same"}  # 'same': only a machine attach of the follow-up
    assert all(r["source"] == "human" for r in rows if r["kind"] != "same")
    if acts:
        assert out["answer"] is not None and {r["answer"] for r in rows if r["kind"] != "same"} == {out["answer"]}
    else:
        assert out["answer"] is None and out["asked"] and not rows  # not sure: never evidence
    st.verify()


def test_preview_never_changes_anything(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    alike(monkeypatch, st, d)
    reqs = requests(st, d)
    f = fingerprint(st)
    for key, req in reqs.items():
        if key == ("detection", "someone_else"):
            continue
        edits.preview(st, req, "u")
        assert fingerprint(st) == f, key
    st.verify()


def test_seen_is_taken_as_sent_and_stale_pages_are_refused(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    with pytest.raises(EditError) as e:  # a target without a seen detection
        edits.preview(st, {"level": "tracklet", "action": "not_this", "targets": [0, 1], "seen": {"0": [d[0][0]]},
                           "identity": x, "rest": [d[2][0]]}, "u")
    assert e.value.code == "edit.unseen_tracklet"
    req = {"level": "tracklet", "action": "not_this", "targets": [3], "seen": {"3": [d[3][8]]}, "identity": x,
           "rest": [d[0][0]]}
    edits.commit(st, {"level": "tracklet", "action": "split", "targets": [3], "at": [d[3][5]]}, "u")
    with pytest.raises(Stale):  # detection 8 of tracklet 3 lies in the new part now
        edits.preview(st, req, "u")
    with pytest.raises(EditError) as e:
        edits.preview(st, {"level": "tracklet", "action": "not_this", "targets": [0], "seen": {"0": [d[0][0]]},
                           "identity": x}, "u")
    assert e.value.code == "edit.nothing_left"
    with pytest.raises(EditError) as e:
        edits.preview(st, {"level": "tracklet", "action": "split", "targets": [0, 1], "at": [d[0][3]]}, "u")
    assert e.value.code == "edit.one_target"


def test_multi_select_not_this_is_one_answer_with_one_undo(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    h = state_hash(st)
    req = {"level": "tracklet", "action": "not_this", "targets": [0, 3], "seen": {"0": [d[0][1]], "3": [d[3][1]]},
           "identity": x, "rest": [d[1][1], d[2][1]]}
    p = edits.preview(st, req, "u")
    assert p["sentence"] == {"code": "edit.effect.not_this", "values": {"count": 2, "dets": 20, "identity": x,
                                                                        "identity_name": f"Person {x}"}}
    out = edits.commit(st, req, "u")
    rows = [r for r in st.log(limit=10) if r["answer"] == out["answer"]]
    assert len(rows) == 1 and rows[0]["kind"] == "member" and rows[0]["payload"]["relation"] == "different"
    assert st.identity_of(1) == st.identity_of(2) and st.identity_of(0) not in (st.identity_of(1), None)
    assert len(out["follow_up"]) == 2  # 0 and 3 left as two groups (no link between them)
    u = edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h and u["undid"] == out["answer"]
    st.verify()


def test_belongs_leaves_and_joins_in_one_answer(tmp_path):
    st, d = scene(tmp_path)
    x, y = st.identity_of(0), st.identity_of(4)
    out = edits.commit(st, requests(st, d)[("tracklet", "belongs")], "u")
    assert st.identity_of(0) == st.identity_of(4) != x and st.identity_of(1) == x
    assert [r["kind"] for r in st.log(limit=5) if r["answer"] == out["answer"]] == ["member", "member"]
    new = edits.commit(st, {"level": "tracklet", "action": "belongs", "targets": [2, 3],
                            "seen": {"2": [d[2][0]], "3": [d[3][0]]}, "identity": x, "rest": [d[1][0]],
                            "other": {"new": True}}, "u")
    assert st.identity_of(2) == st.identity_of(3) != st.identity_of(1)
    assert new["follow_up"] == []  # the person placed that group themselves
    st.verify()


def test_split_reports_the_part_that_stays(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    # an earlier answer saw tracklet 3 late (detection 8): after a cut at 5 the late part keeps the person
    edits.commit(st, {"level": "identity", "action": "same_as", "targets": [x], "seen": [d[3][8]],
                      "other": {"identity": st.identity_of(4), "seen": [d[4][0]]}}, "u")
    p = edits.preview(st, {"level": "tracklet", "action": "split", "targets": [3], "at": [d[3][5]],
                           "seen": {"3": d[3]}}, "u")
    parts = p["split"]["parts"]
    assert [x["n"] for x in parts] == [5, 5] and p["split"]["why"]["code"] in ("edit.split.kept_seen",
                                                                             "edit.split.kept_larger")
    assert sum(x["stays"] for x in parts) == 1
    assert p["split"]["parts"][1]["seen_by"] and not p["split"]["parts"][0]["seen_by"]


# --------------------------------------------------------------------------- the follow-up
class _G:
    """A stand-in Geometry (edits._geometry only asks whether there is one)."""


def fake_attach(table):
    """tracklet -> [(identity, n_match, n_compared, anchor det there)]."""
    def attach(st, tl, exclude=()):
        out = []
        for ident, n_match, n_compared, other in table.get(int(tl), ()):
            out.append({"identity": ident, "score": round(n_match / n_compared, 4), "n_compared": n_compared,
                        "n_match": n_match, "n_overlap": 0, "anchor": [int(st.dets_of(tl)[0]), int(other)]})
        return out
    return attach


def test_detached_groups_get_per_group_suggestions_and_never_bridge(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    x, y, z = st.identity_of(0), st.identity_of(4), st.identity_of(5)
    monkeypatch.setattr(edits, "_geometry", lambda s: _G())
    monkeypatch.setattr(edits, "_links", lambda s, i: [])
    # tracklet 0: decisive for y; tracklet 3: z and y close (not decisive)
    monkeypatch.setattr(edits, "_attach", fake_attach({0: [(y, 9, 10, d[4][0])],
                                                       3: [(z, 6, 10, d[5][0]), (y, 6, 10, d[4][1])]}))
    out = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [0, 3],
                            "seen": {"0": [d[0][1]], "3": [d[3][1]]}, "identity": x,
                            "rest": [d[1][1], d[2][1]]}, "u")
    by = {g["tracklets"][0]["id"]: g for g in out["follow_up"]}
    assert set(by) == {0, 3}
    assert by[0]["auto"] and st.identity_of(0) == st.identity_of(4)
    assert by[0]["suggestion"]["identity"] == st.identity_of(4)
    assert by[0]["why"] == {"code": "edit.why.attach", "values": {"instants": 9, "of": 10}}
    assert not by[3]["auto"] and by[3]["suggestion"]["identity"] in (y, z) and st.identity_of(3) not in (y, z)
    assert by[3]["alternatives"] and all(known(a["why"]["code"]) for a in by[3]["alternatives"])
    assert st.identity_of(4) != st.identity_of(5)
    assert "details" not in by[0] and "score" not in json.dumps(out)
    # the page confirms the suggestion for 3 with an ordinary belongs (cause = that answer)
    g3 = st.identity_of(3)
    conf = edits.commit(st, {"level": "tracklet", "action": "belongs", "targets": [3], "seen": {"3": [d[3][2]]},
                             "identity": g3, "other": {"identity": z, "seen": [d[5][2]]}, "cause": out["answer"]}, "u")
    assert st.identity_of(3) == st.identity_of(5) != st.identity_of(4) and conf["answer"]
    # undo of the first answer: the machine attach of its follow-up goes first, so y and x do not merge
    edits.undo(st, conf["answer"], "u")
    u = edits.undo(st, out["answer"], "u")
    assert u["machine_undone"] == 1
    assert st.identity_of(0) == st.identity_of(1) == st.identity_of(3) != st.identity_of(4)
    assert st.identity_of(3) != st.identity_of(5)
    st.verify()


def test_a_group_is_never_attached_to_two_identities(tmp_path, monkeypatch):
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (4, 0, 9), (0, 20, 29), (1, 20, 29)],
                      edges=[(0, 1, 0.9), (1, 2, 0.1), (2, 3, 0.9), (3, 4, 0.9)])
    x, y, z = st.identity_of(0), st.identity_of(5), st.identity_of(6)
    monkeypatch.setattr(edits, "_geometry", lambda s: _G())
    monkeypatch.setattr(edits, "_links", lambda s, i: [])
    monkeypatch.setattr(edits, "_attach", fake_attach({0: [(y, 9, 10, d[5][0])], 1: [(z, 9, 10, d[6][0])]}))
    out = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [0, 1],
                            "seen": {"0": [d[0][1]], "1": [d[1][1]]}, "identity": x,
                            "rest": [d[2][1], d[3][1], d[4][1]]}, "u")
    [g] = out["follow_up"]  # 0 and 1 left together, with the link between them
    assert sorted(t["id"] for t in g["tracklets"]) == [0, 1] and not g["auto"]  # y and z tie: not decisive
    assert st.identity_of(5) != st.identity_of(6)
    assert sum(st.identity_of(0) == i for i in (y, z)) <= 1 and st.identity_of(0) == st.identity_of(1)
    st.verify()


def card_request(g, choice, answer):
    """What the result bar's "Where do these go?" card sends for "Do it" (static/tools/kit.js, results.groupRequest):
    the group's tracklets seen at the image the card shows of each, the chosen person at the two it shows."""
    other = {"identity": None, "tracklets": None, "seen": [], "new": True} if choice == "new" else \
        {"identity": choice["identity"], "tracklets": None, "seen": (choice["thumbs"] or [])[:2]}
    return {"level": "tracklet", "action": "belongs", "targets": [x["id"] for x in g["tracklets"]],
            "seen": {str(x["id"]): x["thumbs"][:1] for x in g["tracklets"]}, "identity": g["group"], "rest": [],
            "other": other, "cause": answer}


def test_the_cards_do_it_request_is_applied_on_every_page(tmp_path, monkeypatch):
    """The card's request (one implementation, kit.js, for every page: the Work page had none, so "Do it" sent
    nothing) is a valid answer for the suggestion, for another person and for "a new person", and undoes alone."""
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (4, 0, 9), (0, 20, 29), (1, 20, 29)],
                      edges=[(0, 1, 0.9), (1, 2, 0.1), (2, 3, 0.9), (3, 4, 0.9)])
    x, y = st.identity_of(0), st.identity_of(5)
    monkeypatch.setattr(edits, "_geometry", lambda s: _G())
    monkeypatch.setattr(edits, "_links", lambda s, i: [])
    monkeypatch.setattr(edits, "_attach", fake_attach({0: [(y, 6, 10, d[5][0])], 1: [(y, 5, 10, d[5][1])]}))
    out = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [0, 1],
                            "seen": {"0": [d[0][1]], "1": [d[1][1]]}, "identity": x,
                            "rest": [d[2][1], d[3][1], d[4][1]]}, "u")
    # the person left 0 and 1 without a destination: they are the card's one group
    [g] = out["follow_up"]
    a, b = sorted(t["id"] for t in g["tracklets"])
    rest = 3
    assert (a, b) == (0, 1) and all(t["thumbs"] for t in g["tracklets"]) and not g["auto"]
    h = state_hash(st)
    if g["suggestion"]:
        done = edits.commit(st, card_request(g, g["suggestion"], out["answer"]), "u")
        assert done["answer"] and st.identity_of(a) == st.identity_of(b) == st.identity_of(5)  # (the larger keeps its id)
        edits.undo(st, done["answer"], "u")
        assert state_hash(st) == h
    keep = st.identity_of(rest)
    done = edits.commit(st, card_request(g, {"identity": keep, "thumbs": [d[rest][0], d[rest + 1][0]]},
                                         out["answer"]), "u")
    assert st.identity_of(a) == st.identity_of(rest) and done["answer"]
    edits.undo(st, done["answer"], "u")
    assert state_hash(st) == h
    done = edits.commit(st, card_request(g, "new", out["answer"]), "u")
    assert done["answer"] and st.identity_of(a) == st.identity_of(b) not in (st.identity_of(rest), y)
    st.verify()


HUB_SPANS = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29), (1, 20, 29)]
HUB = [(0, 1, 0.9), (1, 2, 0.9), (1, 3, 0.9)]  # tracklet 1 holds 0, 2 and 3 together (a spanning tree)


def _move_out(st, d, t, rest, other=None):
    body = {"level": "tracklet", "action": "belongs" if other is not None else "not_this", "targets": [t],
            "seen": {str(t): [d[t][1]]}, "identity": st.identity_of(t), "rest": [d[r][1] for r in rest]}
    if other is not None:
        body["other"] = {"identity": st.identity_of(other), "seen": [d[other][1]]}
    return body


def test_a_hub_leaving_a_tree_says_what_fell_off_and_raises_prompts(tmp_path, monkeypatch):
    st, d = make_tiny(tmp_path, HUB_SPANS, edges=HUB)
    x, y = st.identity_of(0), st.identity_of(4)
    monkeypatch.setattr(edits, "_geometry", lambda s: _G())
    monkeypatch.setattr(edits, "_links", lambda s, i: [])
    # the machine would decisively attach 2 and 3 to Y: what the person did not touch is never attached anywhere
    monkeypatch.setattr(edits, "_attach", fake_attach({2: [(y, 9, 10, d[4][0])], 3: [(y, 9, 10, d[4][1])]}))
    h = state_hash(st)
    body = _move_out(st, d, 1, [0, 2, 3], other=5)
    p = edits.preview(st, body, "u")
    assert state_hash(st) == h
    assert p["sentence"]["values"]["dets"] == 10  # the moved tracklet's detections, not what fell off with it
    [note] = [n for n in p["notes"] if n["code"].startswith("edit.note.falloff")]
    assert note["code"] == "edit.note.falloff_would" and note["values"]["count"] == 2 and known(note["code"])
    assert note["values"]["identity_name"] == f"Person {x}"
    out = edits.commit(st, body, "u")
    assert out["result"]["values"]["dets"] == 10 and out["follow_up"] == []  # named a person: nothing to ask
    assert [n["code"] for n in out["notes"] if "falloff" in n["code"]] == ["edit.note.falloff"]
    assert st.identity_of(1) == st.identity_of(5)
    assert len({st.identity_of(t) for t in (0, 2, 3)}) == 3 and st.identity_of(4) not in {st.identity_of(t) for t in (0, 2, 3)}
    assert len(out["raised"]) == 2
    eng = Engine.of(st)
    prompts = questions._falloff_options(eng, set())
    assert {p["id"] for p in prompts} == set(out["raised"])
    assert all(p["cause"] == out["answer"] and p["sentence"]["code"] == "prompt.falloff" for p in prompts)
    refs = {p["targets"]["identity"] for p in prompts}
    cands = {c["identity"] for p in prompts for c in p["targets"]["candidates"]}
    assert len(refs) == 1 and refs <= {st.identity_of(t) for t in (0, 2, 3)} and len(cands) == 2 and not refs & cands
    assert questions.prompt_cause(st, out["raised"][0]) == out["answer"]
    shown = questions.resolve_prompt(st, out["raised"][0])
    assert shown["cause"] == out["answer"] and shown["sentence"]["code"] == "prompt.falloff" and known("prompt.falloff")
    # undo: everything back, the prompts withdrawn with the answer
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h and questions._falloff_options(eng, set()) == []
    st.verify()


def test_supporting_links_keep_the_rest_when_a_hub_leaves(tmp_path):
    st, d = make_tiny(tmp_path, HUB_SPANS, edges=HUB + [(0, 2, 0.8), (2, 3, 0.8)])
    x = st.identity_of(0)
    p = edits.preview(st, _move_out(st, d, 1, [0, 2, 3]), "u")
    assert p["falloff"] == [] and not [n for n in p["notes"] if "falloff" in n["code"]]
    out = edits.commit(st, _move_out(st, d, 1, [0, 2, 3]), "u")
    assert st.identity_of(0) == st.identity_of(2) == st.identity_of(3) == x and st.identity_of(1) != x
    assert out["raised"] == [] and [sorted(t["id"] for t in g["tracklets"]) for g in out["follow_up"]] == [[1]]
    st.verify()


def test_what_hangs_on_a_moved_tracklet_alone_never_goes_with_it(tmp_path):
    """0-1-2 chain plus 3 hanging on 1 alone: moving 1 to Y takes 1 only (a minimum cut would carry 3 along)."""
    st, d = make_tiny(tmp_path, HUB_SPANS, edges=[(0, 1, 0.9), (1, 2, 0.9), (0, 2, 0.9), (1, 3, 0.9)])
    y = st.identity_of(4)
    out = edits.commit(st, _move_out(st, d, 1, [0, 2], other=4), "u")
    assert st.identity_of(1) == y and st.identity_of(3) != y and st.identity_of(0) == st.identity_of(2)
    assert out["falloff"] == [{"from": st.identity_of(0), "tracklets": 1, "dets": 10, "large": False}]
    st.verify()


def test_the_card_has_one_implementation():
    """Every tool and page gets the "Where do these go?" card from followup.js (in the flow of the page, under the
    edit it belongs to); no floating result bar covers the work (docs/REDESIGN.md 12.7, rule 5)."""
    fu = (STATIC / "tools" / "followup.js").read_text(encoding="utf-8")
    assert "export function followUp(reply)" in fu and "cause: F.answer" in fu
    js = {p.name: p.read_text(encoding="utf-8") for p in list((STATIC / "pages").glob("*.js")) + list((STATIC / "tools").glob("*.js"))}
    assert not any("result-bar" in s or "results.show" in s for s in js.values())
    assert sum("action: 'belongs'" in s and "cause" in s for s in js.values()) >= 1
    assert "result-bar" not in (STATIC / "tools" / "tools.css").read_text(encoding="utf-8")


def test_the_readers_place_is_kept_by_one_mechanism():
    """After an edit or undo every re-read runs inside kit.keepPlace (the change bus, a viewer redrawing itself); a
    page does not blank and redraw what it shows, nor keep its own scroll position (the jump to the top on Work)."""
    kit = (STATIC / "tools" / "kit.js").read_text(encoding="utf-8")
    bus = kit[kit.index("export async function changed"):]
    assert "keepPlace(" in bus[:bus.index("\n}\n")]
    assert "restorePlace(place)" in (STATIC / "tools" / "viewer.js").read_text(encoding="utf-8")
    assert "keepPlace(" in (STATIC / "tools" / "someone.js").read_text(encoding="utf-8")
    for path in (STATIC / "pages").glob("*.js"):
        assert "window.scrollY" not in path.read_text(encoding="utf-8"), path.name


def test_no_geometry_means_no_suggestion_and_no_wait(tmp_path):
    st, d = scene(tmp_path)
    out = edits.commit(st, requests(st, d)[("tracklet", "not_this")], "u")
    [g] = out["follow_up"]
    assert g["suggestion"] is None and g["why"]["code"] == "edit.why.not_ready" and not g["auto"]


# --------------------------------------------------------------------------- unusable (12.1)
def test_unusable_leaves_identities_publication_appearance_and_pairs(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    edits.commit(st, {"level": "identity", "action": "apart", "targets": [x], "seen": [d[0][4]],
                      "other": {"identity": st.identity_of(4), "seen": [d[4][4]]}}, "u")
    edits.commit(st, {"level": "detection", "action": "unusable", "targets": d[0]}, "u")
    assert all(st.flags[k] == UNUSABLE for k in d[0]) and st.identity_of(0) is None
    lo = int(np.searchsorted(st.det["cam"], 0))
    kept, atom, ident = publish._row_tables(st, np.arange(lo, lo + int((st.det["cam"] == 0).sum())))
    assert not kept[np.asarray(d[0]) - lo].any()  # left out of publication altogether
    assert not len(suspects._usable(st, 0))  # never used as appearance
    groups = propose.base_groups(st)
    group_of = {t: k for k, ts in groups.items() for t in ts}
    group_of[0] = -7  # even where its tracklet had a group, an unusable detection makes no pair (no negative)
    assert propose.human_pairs(st, group_of) == []
    assert (st.flags[d[0]] & OUT).all()
    st.verify()


# --------------------------------------------------------------------------- reads
def test_reads_for_the_tools(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    a = edits.commit(st, {"level": "tracklet", "action": "one_person", "targets": [1], "seen": {"1": [d[1][3]]}}, "u")
    v = edits.person_tracks(st, x, per=4)
    assert v["person"]["id"] == x and v["person"]["tracklets"] == 4
    [tr] = v["tracks"]
    cams = {c["camera"]: c["tracklets"] for c in tr["cameras"]}
    assert set(cams) == {"cam0", "cam1", "cam2", "cam3"} and cams["cam1"][0]["one_person"]
    assert all(len(t["samples"]) == 4 for c in cams.values() for t in c)
    about = edits.statements_about(st, [1], user="u")
    assert [s["evidence"] for s in about] == [a["answer"]] and about[0]["mine"]
    assert about[0]["said"]["code"] == "edit.said.one_object" and about[0]["seen"][0]["det"] == d[1][3]
    r = edits.machine_reasons(st, 1)
    assert len(r["machine"]) == 2 and all(known(m["sentence"]["code"]) for m in r["machine"])
    assert "details" not in r["machine"][0] and "score" in edits.machine_reasons(st, 1, admin=True)["machine"][0][
        "details"]
    se = edits.someone_else(st, d[2][4])
    assert se["tracklet"] == 2 and se["identity"] == x and not se["split_first"]
    with pytest.raises(EditError):
        edits.someone_else(st, st.n_det - 1 if st.tracklet_of[st.n_det - 1] < 0 else -1)


# --------------------------------------------------------------------------- prompts (12.4)
@pytest.fixture()
def syn(tmp_path, monkeypatch):
    sc = make_scene(seed=3, n_people=5)
    st = State.create(Workspace("syn", tmp_path / "syn"), sc.det, sc.tracklet_of, sc.tracklets, (),
                      source={"synthetic": True})
    monkeypatch.setattr(questions, "_links", fake_links(sc.truth))
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    Engine.of(st).warm()
    return st, sc.truth


def test_prompts_have_the_shape_and_no_conflict_kind(syn):
    st, truth = syn
    p = questions.next_prompt(st, "ana")
    assert p["kind"] == "compare" and p["tool"] == "identity" and p["cause"] is None
    assert set(p) >= {"id", "sentence", "tool", "targets", "focus", "cause", "details"}
    assert known(p["sentence"]["code"]) and p["targets"]["candidates"]
    assert questions.resolve_prompt(st, p["id"])["id"] == p["id"]
    kinds = {q["kind"] for q in questions.prompt_options(st, "ana")}
    assert kinds <= set(questions.PROMPT_KINDS)


def test_prompt_answer_unsure_and_skip_write_new_rows_per_answer(syn):
    st, truth = syn
    p = questions.next_prompt(st, "ana")
    n0 = len(st.asked_get())
    a = questions.prompt_unsure(st, p["id"], "ana", candidates=[1])
    b = questions.prompt_unsure(st, p["id"], "ana", candidates=[1])
    assert len(a) == len(b) == 1 and a != b  # the same reply twice: two rows, nothing overwritten
    assert len(st.asked_get()) == n0 + 2
    ref = p["targets"]["seen"]
    c1 = p["targets"]["candidates"][0]
    other = [q for q in questions.prompt_options(st, "ana") if q["kind"] == "compare"
             and q["targets"]["identity"] == p["targets"]["identity"]]
    assert all(c["identity"] != c1["identity"] for q in other for c in q["targets"]["candidates"])
    # answering a candidate through the edit path: the prompt is the answer's CONTEXT only (no asked row; it ends
    # when its question is settled) and the reference stays sticky
    q = questions.next_prompt(st, "ana")
    c = q["targets"]["candidates"][0]
    same = truth.person_of_det[c["seen"][0]] == truth.person_of_det[q["targets"]["seen"][0]]
    n1 = len(st.asked_get())
    out = edits.commit(st, {"level": "identity", "action": "same_as" if same else "apart",
                            "targets": [q["targets"]["identity"]], "seen": q["targets"]["seen"],
                            "other": {"identity": c["identity"], "seen": c["seen"]}, "prompt": q["id"]}, "ana")
    anchors = {"key": "same:" + q["id"].partition(":")[2], "prompt": q["id"]}
    assert len(st.asked_get()) == n1 and not st.asked_said(anchors, by="ana")
    assert (st.evidence(out["answer"])["payload"]["context"] or {}).get("prompt") == q["id"]
    assert Engine.of(st)._sticky["ana"] == q["targets"]["seen"][0]
    edits.undo(st, out["answer"], "ana")
    assert len(st.asked_get()) == n1
    s1 = questions.prompt_skip(st, q["id"], "ana")
    assert questions.next_prompt(st, "ana") is None or questions.next_prompt(st, "ana")["id"] != q["id"]
    assert s1 and len(st.asked_get()) > n0 + 2
    with pytest.raises(questions.BadAnswer):
        questions.resolve_prompt(st, "conflict:12")


def test_change_prompts_follow_suspects(syn, monkeypatch):
    st, truth = syn
    tl = max(st._tracklets, key=lambda t: st.tracklet_summary(t)["n"])
    n = len(st.dets_of(tl))
    monkeypatch.setattr(suspects, "switch_rank", lambda s, ts, sides=(): [
        {"tracklet": int(t), "score": 0.9 if int(t) == tl else 0.0, "at": n // 2 if int(t) == tl else None,
         "reasons": [{"code": "suspect.jump", "values": {"t": 1}}] if int(t) == tl else []} for t in ts])
    monkeypatch.setattr(config, "PROMPT_CHANGE_SCAN", 10_000)
    monkeypatch.setattr(config, "PROMPT_CHANGE_IDENTITIES", 10_000)
    assert st.identity_of(tl) in {r["id"] for r in st.identities(config.QUESTION_MIN_CLEAR)}
    found = [p for p in questions.prompt_options(st, "ana") if p["kind"] == "change"]
    [p] = found
    assert p["tool"] == "tracklet" and p["focus"]["tracklet"] == tl and p["focus"]["at"] == int(st.dets_of(tl)[n // 2])
    assert questions.resolve_prompt(st, p["id"])["id"] == p["id"]
    out = edits.commit(st, {"level": "tracklet", "action": "split", "targets": [tl], "at": [p["focus"]["at"]],
                            "seen": {str(tl): p["targets"]["seen"]}, "prompt": p["id"]}, "ana")
    assert out["answer"] and not [q for q in questions.prompt_options(st, "ana") if q["id"] == p["id"]]


# --------------------------------------------------------------------------- the follow-up after the commit
def _decisive_scene(tmp_path, monkeypatch, attach):
    st, d = scene(tmp_path)
    monkeypatch.setattr(edits.FollowUps, "background", True)
    monkeypatch.setattr(edits, "_geometry", lambda s: _G())
    monkeypatch.setattr(edits, "_links", lambda s, i: [])
    monkeypatch.setattr(edits, "_attach", attach)
    return st, d


def test_commit_returns_at_once_and_the_follow_up_comes_after(tmp_path, monkeypatch):
    import time
    calls = []

    def slow(st, tl, exclude=()):
        calls.append(tl)
        time.sleep(0.4)
        return fake_attach({0: [(st.identity_of(4), 9, 10, d[4][0])]})(st, tl)

    st, d = _decisive_scene(tmp_path, monkeypatch, slow)
    x = st.identity_of(0)
    t = time.perf_counter()
    out = edits.commit(st, requests(st, d)[("tracklet", "not_this")], "u")
    assert time.perf_counter() - t < 0.3  # the State commit only
    assert out["follow_up_pending"] and out["follow_up"][0]["pending"]
    assert out["follow_up"][0]["why"]["code"] == "edit.why.pending" and out["follow_up"][0]["suggestion"] is None
    assert edits.FollowUps.of(st).wait(out["answer"], 10)
    got = edits.follow_up_of(st, out["answer"])
    [g] = got["groups"]
    assert not got["pending"] and g["auto"] and st.identity_of(0) == st.identity_of(4) != x
    assert "details" not in g and "details" in edits.follow_up_of(st, out["answer"], admin=True)["groups"][0]
    assert st.followups(out["answer"])  # committed as the answer's follow-up
    edits.undo(st, out["answer"], "u")  # the machine's attach goes with the answer
    assert st.identity_of(0) == x and st.identity_of(4) != x
    st.verify()


def test_follow_up_is_computed_again_when_the_suggested_person_changed(tmp_path, monkeypatch):
    seen = []

    def attach(st, tl, exclude=()):
        y = st.identity_of(4)
        seen.append(y)
        if len(seen) == 1:  # meanwhile someone renames the person it would go to: computed again
            edits.commit(st, {"level": "identity", "action": "rename", "targets": [y], "label": "Bo"}, "v")
        return fake_attach({0: [(y, 9, 10, d[4][0])]})(st, tl)

    st, d = _decisive_scene(tmp_path, monkeypatch, attach)
    out = edits.commit(st, requests(st, d)[("tracklet", "not_this")], "u")
    assert edits.FollowUps.of(st).wait(out["answer"], 10)
    [g] = edits.follow_up_of(st, out["answer"])["groups"]
    assert len(seen) == 2 and g["auto"] and g["suggestion"]["label"] == "Bo"
    assert st.identity_of(0) == st.identity_of(4)
    st.verify()


def test_follow_up_of_an_undone_answer_is_dropped(tmp_path, monkeypatch):
    import threading
    gate, started = threading.Event(), threading.Event()

    def attach(st, tl, exclude=()):
        started.set()
        gate.wait(10)
        return fake_attach({0: [(st.identity_of(4) or 0, 9, 10, d[4][0])]})(st, tl)

    st, d = _decisive_scene(tmp_path, monkeypatch, attach)
    h = state_hash(st)
    out = edits.commit(st, requests(st, d)[("tracklet", "not_this")], "u")
    assert started.wait(10)
    edits.undo(st, out["answer"], "u")
    gate.set()
    assert edits.FollowUps.of(st).wait(out["answer"], 10)
    [g] = edits.follow_up_of(st, out["answer"])["groups"]
    assert not g["auto"] and g["why"]["code"] == "edit.why.changed" and g["suggestion"] is None
    assert state_hash(st) == h  # no machine attach was made
    st.verify()


def test_ready_follow_ups_come_with_the_next_answer(tmp_path, monkeypatch):
    st, d = _decisive_scene(tmp_path, monkeypatch, fake_attach({}))
    first = edits.commit(st, requests(st, d)[("tracklet", "not_this")], "u")
    assert edits.FollowUps.of(st).wait(first["answer"], 10)
    nxt = edits.commit(st, {"level": "identity", "action": "rename", "targets": [st.identity_of(4)], "label": "Z"},
                       "u")
    assert [x["answer"] for x in nxt["follow_ups_ready"]] == [first["answer"]]
    assert edits.commit(st, {"level": "identity", "action": "rename", "targets": [st.identity_of(4)], "label": "Y"},
                        "u")["follow_ups_ready"] == []  # delivered once


def test_group_attach_measures_few_tracklets_and_never_the_own_or_said_apart(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    monkeypatch.setattr(config, "EDIT_GROUP_ATTACH_TRACKLETS", 1)
    asked = []
    monkeypatch.setattr(edits, "_attach", lambda s, tl, exclude=(): asked.append((tl, set(exclude))) or [])
    x = st.identity_of(1)
    edits.group_candidates(st, {"identity": x, "tracklets": [1, 2, 3], "from": []})
    assert len(asked) == 1 and asked[0][1] == {x}


# --------------------------------------------------------------------------- names, times, checks
def test_sentences_name_people_by_label_and_times(tmp_path):
    st, d = scene(tmp_path)
    x, y = st.identity_of(0), st.identity_of(4)
    edits.commit(st, {"level": "identity", "action": "rename", "targets": [x], "label": "Ana"}, "u")
    p = edits.preview(st, {"level": "identity", "action": "same_as", "targets": [x], "seen": [d[0][0]],
                           "other": {"identity": y, "seen": [d[4][0]]}}, "u", lang="es")
    v = p["sentence"]["values"]
    assert v["identity_name"] == f"Ana (Persona {x})" and v["target_name"] == f"Persona {y}"
    out = edits.commit(st, {"level": "identity", "action": "same_as", "targets": [x], "seen": [d[0][0]],
                            "other": {"identity": y, "seen": [d[4][0]]}}, "u")
    assert out["result"]["values"]["identity_name"] == f"Ana (Person {x})"  # named as when asked
    r = edits.machine_reasons(st, 1)
    assert all(m["sentence"]["values"]["time"].count(":") == 1 for m in r["machine"])
    assert edits.clock(12) == "0:01.2"


def test_a_preview_says_when_the_position_check_cannot_be_made(tmp_path):
    st, d = scene(tmp_path)
    p = edits.preview(st, requests(st, d)[("identity", "same_as")], "u")
    assert {"code": "edit.note.no_geometry", "values": {}} in p["notes"]
    assert known("edit.note.no_geometry")
    p = edits.preview(st, requests(st, d)[("identity", "apart")], "u")  # not a belong: no check needed
    assert all(n["code"] != "edit.note.no_geometry" for n in p["notes"])


def test_background_work_holding_the_state_lock_does_not_pause_for_an_answer():
    # an answer waiting for the lock cannot proceed while this thread holds it: pausing would stall both
    import threading
    import time

    class _St:
        lock = threading.RLock()

    st = _St()
    with edits._Answering():
        with st.lock:
            t0 = time.perf_counter()
            edits.pause_for_answers(st, limit=2.0)
            assert time.perf_counter() - t0 < 0.5
        t0 = time.perf_counter()
        edits.pause_for_answers(st, limit=0.3)
        assert time.perf_counter() - t0 >= 0.25
