"""An answer speaks for a tracklet through the images it saw there (docs/REDESIGN.md 12.12; owner 2026-12-12).

The report: splitting a tracklet, the owner joined its two good ends to Person 45 and flagged the stretch between them
("two people in one pose") and the last image ("unusable"). An earlier "not the same person" had been given looking at
exactly those flagged images, and the join was refused as contradicting it. It does not: what the person looked at then
is, by their own word now, not an image of one person, so that answer says nothing about who the rest of the tracklet
is.

THE RULE (State._voice): a membership statement in force has its links ON exactly between the tracklets it speaks
for, and it speaks for a tracklet through the images it saw there that no verdict flags out (not a person / two people
/ unusable). It is never changed or replaced by this: it speaks again the moment one of those images is unflagged (the
verdict undone, or said Fine) and then meets what was decided meanwhile like any other answer. These tests hold the
rule at every event that changes flags, tracklets or the statements in force - not the one example."""
import numpy as np
import pytest

from de2 import edits
from de2.state import SILENT, EditError, NeedsChoice, State
from synthetic import make_tiny, state_hash


def side(st, dets):
    return {"tracklets": sorted({st.tracklet_of_det(x) for x in dets}), "identity": None, "seen": list(dets)}


def said(st, action, a, b):
    return {"action": action, "a": side(st, a), "b": side(st, b)}


def scene(tmp_path, edges=()):
    """Four tracklets on four cameras at the same time, and one later (no geometry registered)."""
    return make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29)], edges=edges)


def links(st, s, active=True):
    """The (ta, tb) of statement s's human links that are on (or off)."""
    with st.lock:
        return sorted((min(e.ta, e.tb), max(e.ta, e.tb)) for e in st._edges.values()
                      if e.evidence == s and e.source == "human" and bool(e.active) == active)


def verdict(d, v):
    return {"action": "verdict", "dets": list(d), "verdict": v}


def test_the_report_flagged_images_do_not_stand_against_the_join(tmp_path):
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][3], d[0][6], d[0][9]], [d[1][0]])], "u").answer
    assert links(st, s) == [(0, 1)]
    # the join alone is contradicted by the earlier answer (a real conflict: it saw these images as usable)
    join = said(st, "belong", [d[0][0], d[0][8]], [d[1][0]])
    assert any(i["kind"] in ("statement", "chain") for i in st.preview([join], "u")["against"])
    # ONE answer: the stretch is two people, the last image unusable, the ends are that person
    edit = [verdict(d[0][3:8], "mixed"), verdict(d[0][9:], "unusable"), join]
    pv = st.preview(edit, "u")
    assert not pv["blocked"] and not pv["needs_choice"] and not pv["needs_accept"] and pv["against"] == []
    assert pv["silent"] == [{"evidence": s, "tracklets": [0]}]
    assert links(st, s) == [(0, 1)], "a preview changes nothing"
    a = st.commit(edit, "u")
    assert st.identity_of(0) == st.identity_of(1)
    assert st.evidence(s)["status"] in ("applied", "noop"), "the earlier answer is not replaced: it is silent here"
    assert links(st, s) == [] and links(st, s, active=False) == [(0, 1)]
    assert a.plan["superseded"] == []
    st.verify()
    st.undo(a.answer, "u")
    assert links(st, s) == [(0, 1)] and st.identity_of(0) != st.identity_of(1) and not st.flags[d[0]].any()
    st.verify()


def test_one_usable_image_seen_is_enough_to_speak(tmp_path):
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][3], d[0][6]], [d[1][0]])], "u").answer
    st.commit([verdict(d[0][3:5], "mixed")], "u")
    assert links(st, s) == [(0, 1)]
    pv = st.preview([said(st, "belong", [d[0][0]], [d[1][0]])], "u")
    assert any(i.get("evidence") == s or s in (i.get("_others") or [i.get("evidence")]) for i in pv["against"])
    st.verify()


def test_undo_of_the_verdict_and_fine_make_it_speak_again(tmp_path):
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][3]], [d[1][0]])], "u").answer
    h0 = state_hash(st)
    v = st.commit([verdict(d[0][2:5], "unusable")], "u")
    assert v.plan["silent"] == [{"evidence": s, "tracklets": [0]}] and links(st, s) == []
    st.undo(v.answer, "u")
    assert links(st, s) == [(0, 1)] and state_hash(st) == h0
    st.verify()
    v = st.commit([verdict(d[0][2:5], "unusable")], "u")
    f = st.commit([verdict([d[0][3]], "fine")], "u")
    assert links(st, s) == [(0, 1)], "Fine on the image it saw: it speaks again"
    st.verify()
    st.undo(f.answer, "u")
    assert links(st, s) == []
    st.verify()


def test_speaking_again_meets_what_was_decided_meanwhile(tmp_path):
    """Nothing is ever dropped silently: an answer that comes back against a later join is ASKED about."""
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][3]], [d[1][0]])], "u").answer
    v = st.commit([verdict([d[0][3]], "mixed")], "u")
    j = st.commit([said(st, "belong", [d[0][0]], [d[1][0]])], "u")
    assert st.identity_of(0) == st.identity_of(1)
    with pytest.raises(EditError) as x:  # undoing the verdict would bring the contradiction back: refused, told why
        st.undo(v.answer, "u")
    assert x.value.code == "edit.undo_blocked"
    fine = [verdict([d[0][3]], "fine")]
    pv = st.preview(fine, "u")
    assert pv["against"], "the two answers that cannot both be true are shown"
    with pytest.raises(NeedsChoice):
        st.commit(fine, "u")
    assert links(st, s) == [] and st.identity_of(0) == st.identity_of(1)
    st.verify()
    done = st.commit(fine, "u", accept=True, give_way=[j.answer])
    assert links(st, s) == [(0, 1)] and st.identity_of(0) != st.identity_of(1)
    assert st.evidence(j.answer)["status"] == "superseded"
    st.verify()
    st.undo(done.answer, "u")
    assert links(st, s) == [] and st.identity_of(0) == st.identity_of(1)
    st.verify()


def test_a_same_answer_keeps_joining_the_tracklets_it_still_speaks_for(tmp_path):
    """'These are one person' over three tracklets, linked as a star: when its centre falls silent the other two are
    still one person by that answer."""
    st, d = scene(tmp_path)
    s = st.commit([said(st, "belong", [d[0][4]], [d[1][0], d[2][0]])], "u").answer
    assert st.identity_of(0) == st.identity_of(1) == st.identity_of(2)
    h0 = state_hash(st)
    v = st.commit([verdict([d[0][4]], "mixed")], "u")
    assert st.identity_of(1) == st.identity_of(2) != st.identity_of(0)
    assert links(st, s) == [(1, 2)]
    st.verify()
    st.undo(v.answer, "u")
    assert st.identity_of(0) == st.identity_of(1) == st.identity_of(2) and state_hash(st) == h0
    assert links(st, s) == [(0, 1), (0, 2)]
    st.verify()


def test_a_cut_gives_each_part_the_voice_of_its_own_images(tmp_path):
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][2], d[0][7]], [d[1][0]])], "u").answer
    st.commit([verdict(d[0][7:], "unusable")], "u")
    assert links(st, s) == [(0, 1)]
    c = st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][5]], "seen": [d[0][4], d[0][5]]}], "u")
    part = st.tracklet_of_det(d[0][7])
    assert part != 0 and links(st, s) == [(0, 1)], "the part with only flagged images seen: no link"
    st.verify()
    f = st.commit([verdict([d[0][7]], "fine")], "u")
    assert links(st, s) == [(0, 1), (1, part)]
    st.verify()
    st.undo(f.answer, "u")
    assert links(st, s) == [(0, 1)]
    st.undo(c.answer, "u")
    assert links(st, s) == [(0, 1)] and st.tracklet_of_det(d[0][7]) == 0
    st.verify()


def test_a_redetection_never_silences_a_person(tmp_path):
    """Retired images are the machine's doing: the answer keeps speaking for the tracklet."""
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][3]], [d[1][0]])], "u").answer
    st.change_detections(retire=[d[0][3]])
    assert not (SILENT & 8) and links(st, s) == [(0, 1)]
    st.verify()


def test_answers_given_before_the_rule_are_brought_under_it_once(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    s = st.commit([said(st, "not_belong", [d[0][3]], [d[1][0]])], "u").answer
    with monkeypatch.context() as m:  # a verdict as it was applied before the rule existed
        m.setattr(State, "_voice", lambda self, stmts, by, ctx=None: (set(), []))
        st.commit([verdict(d[0][2:5], "mixed")], "u")
    assert links(st, s) == [(0, 1)]
    with pytest.raises(AssertionError, match="silent-answers"):
        st.verify()
    rep = st.silent_answers("cli", dry_run=True)
    assert [r["statement"] for r in rep["statements"]] == [s] and rep["contradictions"] == []
    assert links(st, s) == [(0, 1)], "a dry run writes nothing"
    out = st.silent_answers("cli")
    assert out.status == "applied" and links(st, s) == []
    st.verify()
    assert st.silent_answers("cli").status == "noop"
    with pytest.raises(ValueError, match="not_retractable"):
        st.retract(out.evidence_id, "cli", source="machine:silent_answers")


def test_what_an_answer_flags_is_out_before_its_joins_are_weighed(monkeypatch):
    """One answer is true all at once: the page's order of requests never decides whether it contradicts."""
    acts = {"split": [{"action": "cut"}, {"action": "belong"}], "flag": [{"action": "verdict_range"}],
            "gone": [{"action": "tracklet_not_object"}], "join": [{"action": "belong"}]}
    monkeypatch.setattr(edits, "HANDLERS", {("x", k): (lambda st, r, k=k: list(acts[k])) for k in acts})
    reqs = [{"level": "x", "action": k, "entry": {"records": "said"}} for k in ("split", "flag", "join", "gone")]
    out, unsure = edits.translate(None, reqs)
    assert [a["action"] for a in out] == ["verdict_range", "tracklet_not_object", "cut", "belong", "belong"]
    assert unsure == []
