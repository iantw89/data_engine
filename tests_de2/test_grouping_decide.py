"""de2.grouping.decide: the one join decision (table rows), the appearance part on a grouped synthetic scene (bridge
withdrawn, two_looks comparison raised with its reason, values and cause, idempotent, human statements winning both
ways, undo, nested splits raising exactly what stays open), the looks_different State warning (a person's join only,
never a machine merge), reconcile with unchanged evidence, the pages' read of open suspicions."""
from __future__ import annotations

import json

import numpy as np
import pytest

from de2 import config, grouping, questions, reconcile
from de2.geometry3d import Geometry
from de2.grouping import decide as D
from de2.state import State
from de2.workspace import Workspace
from synthetic import state_hash
from test_grouping import make_inputs

DIM = 32


def write_vectors(ws: Workspace, person: np.ndarray, looks: dict, seed: int = 0) -> None:
    """Sparse appearance cache (appearance.load's layout): one unit vector per detection per model, the person's look
    (``looks``: person -> look index; `person` may be any per-detection label) plus noise."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(10, DIM))
    d = ws.cache / "appearance"
    d.mkdir(parents=True, exist_ok=True)
    det = np.arange(len(person), dtype=np.int64)
    for m, noise in (("recording", 0.15), ("generic", 0.3)):
        v = np.stack([base[looks.get(int(p), 9)] for p in person]) + noise * rng.normal(size=(len(person), DIM))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        np.save(d / f"{m}.det.npy", det)
        np.save(d / f"{m}.vec.npy", v.astype(np.float16))
    (d / "sources.json").write_text(json.dumps({"counts": {}, "models": {}}), encoding="utf-8")


def grouped(tmp_path, name="d", looks=None):
    inp, person = make_inputs(autofit_p1=True)
    ws = Workspace(name, tmp_path / name)
    grouping.group(inp, ws, log=lambda *a: None)
    st = State.open(ws)
    if looks is not None:
        write_vectors(ws, person, looks)
        D.looks_of(st)  # pick the vectors up
    return st, person, inp


def ident_of_person(st, person, p):
    ids = {}
    for r in st.identities():
        d = np.concatenate([st.dets_of(t) for t in st.tracklets_of(r["id"])])
        if (person[d] == p).mean() > 0.9:
            ids[r["id"]] = len(d)
    return max(ids, key=ids.get) if ids else None


# --------------------------------------------------------------------------- the table
@pytest.mark.parametrize("kind,against,split,alike,outcome,reason", [
    ("geometry", None, False, None, D.JOIN, None),
    ("autofit", None, False, None, D.JOIN, None),
    ("handoff", None, False, None, D.JOIN, None),
    ("continuation", None, False, None, D.JOIN, None),
    ("attach", None, False, None, D.JOIN, None),
    ("geometry", None, True, None, D.SUSPECTED, D.TWO_LOOKS),
    ("across_ambiguous", None, False, True, D.SUSPECTED, D.MOVES_AND_LOOKS_ALIKE),
    ("across_ambiguous", None, False, False, D.NOTHING, None),
    ("across_ambiguous", None, False, None, D.NOTHING, None),
    ("geometry", "rival", False, None, D.SUSPECTED, D.RIVAL),
    ("geometry", "pooled_below", False, None, D.SUSPECTED, D.RIVAL),
    ("geometry", "state:seen_apart", False, None, D.NOTHING, "seen_apart"),
    ("autofit", "clash", False, None, D.NOTHING, "clash"),
    ("geometry", "state:two_poses", True, None, D.NOTHING, "two_poses"),
    ("geometry", "state:inconsistent", False, None, D.NOTHING, "inconsistent"),
    ("continuation", "state:said_different", False, True, D.NOTHING, "said_different"),
    ("across_ambiguous", "said_different", False, True, D.NOTHING, "said_different"),
])
def test_the_decision_table(kind, against, split, alike, outcome, reason):
    d = D.decide(kind, against=against, split=split, alike=alike)
    assert (d.outcome, d.reason) == (outcome, reason)


def test_continuation_reports_its_ambiguous_options():
    from de2.grouping import rules
    from test_grouping import _tracks
    rows = [(3, t, (3.0, 3.0, 0.9)) for t in range(0, 30)] + [(2, t, (3.1, 3.0, 0.9)) for t in range(32, 60)]
    rows += [(6, t, (3.3, 3.0, 0.9)) for t in range(33, 60)]
    amb: list = []
    assert len(rules.continuation(_tracks(rows), ambiguous=amb)) == 0
    assert len(amb) == 2  # the two tight successors of 3, neither the only one


# --------------------------------------------------------------------------- the appearance part
def test_no_vectors_means_geometry_alone(tmp_path):
    st, person, _ = grouped(tmp_path)
    r = D.appearance_pass(st)
    assert r["vectors"] is False and "geometry alone" in r["message"]


def test_weak_bridge_withdrawn_and_raised_as_a_comparison(tmp_path):
    # P2 continues P0 (one hand-off link) but looks like somebody else: the bridge is not kept, the two halves are put
    # to a person with the reason, the cause is the machine's un-link
    st, person, _ = grouped(tmp_path, looks={0: 0, 1: 1, 2: 2})
    p0, p1 = ident_of_person(st, person, 0), ident_of_person(st, person, 1)
    assert p0 == ident_of_person(st, person, 2)  # joined by the grouping (geometry / motion)
    r = D.appearance_pass(st)
    assert r["vectors"] and r["bridges_withdrawn"] == 1 and r["prompts"][D.TWO_LOOKS] == 1
    assert set(r["bridge_rules"]) <= {"machine:handoff", "machine:continuation"}
    a, b = ident_of_person(st, person, 0), ident_of_person(st, person, 2)
    assert a != b and ident_of_person(st, person, 1) == p1
    sus = questions.open_suspicions(st)
    assert len(sus) == 1 and set(sus[0]["identities"]) == {a, b} and sus[0]["reason"] == D.TWO_LOOKS
    assert st.evidence(sus[0]["cause"])["kind"] == "unlink"
    links = r["links_withdrawn"]
    split = r["splits"][0]
    assert sus[0]["values"]["links"] == links == sus[0]["values"]["count"] and sus[0]["values"]["score"] == split["score"]
    assert split["score"] >= config.DECIDE_SPLIT_SCORE and "similarity" not in sus[0]["values"]
    assert questions.open_suspicions(st, identity=b)[0]["other"] == a
    opts = questions.prompt_options(st, None)
    mine = [p for p in opts if p["id"] == sus[0]["prompt"]]
    assert mine and mine[0]["sentence"]["code"] == "prompt.suspect.two_looks"
    p = questions.resolve_prompt(st, sus[0]["prompt"])
    assert p["sentence"]["code"] == "prompt.suspect.two_looks" and p["reason"] == D.TWO_LOOKS
    assert p["sentence"]["values"]["links"] == links
    # idempotent: nothing more to withdraw or raise, the state means the same
    h = state_hash(st)
    r2 = D.appearance_pass(st)
    assert r2["bridges_withdrawn"] == 0 and sum(r2["prompts"].values()) == 0 and state_hash(st) == h
    assert len(questions.open_suspicions(st)) == 1
    st.verify()


def test_undo_of_the_unlink_rejoins_and_the_prompt_goes(tmp_path):
    st, person, _ = grouped(tmp_path, name="u", looks={0: 0, 1: 1, 2: 2})
    D.appearance_pass(st)
    sus = questions.open_suspicions(st)[0]
    st.retract(sus["cause"], author="admin")  # a person undoes the machine's withdrawal
    assert ident_of_person(st, person, 0) == ident_of_person(st, person, 2)
    assert questions.open_suspicions(st) == []  # the two are one person again: nothing to ask
    assert questions.withdraw_suspicions(st, sus["cause"]) == 1


def test_a_human_same_between_the_halves_is_never_withdrawn(tmp_path):
    st, person, _ = grouped(tmp_path, name="h", looks={0: 0, 1: 1, 2: 2})
    a = int(np.flatnonzero(person == 0)[0])
    b = int(np.flatnonzero(person == 2)[0])
    ia = st.identity_of(st.tracklet_of_det(a))
    side = lambda d: {"tracklets": [st.tracklet_of_det(d)], "identity": ia, "seen": [d]}
    st.commit({"action": "belong", "a": side(a), "b": side(b)}, "person", accept=True)
    r = D.appearance_pass(st)
    assert r["bridges_withdrawn"] == 0 and r["held_by_human"] == 1
    assert ident_of_person(st, person, 0) == ident_of_person(st, person, 2)


def test_a_human_not_the_same_is_never_overridden(tmp_path):
    st, person, _ = grouped(tmp_path, name="n", looks={0: 0, 1: 1, 2: 0})
    D.appearance_pass(st)
    p0, p1 = ident_of_person(st, person, 0), ident_of_person(st, person, 1)
    a, b = int(np.flatnonzero(person == 0)[0]), int(np.flatnonzero(person == 1)[0])
    out = st.add_machine_edges("geometry", [(a, b, 1.0)])
    assert st.identity_of(st.tracklet_of_det(a)) != st.identity_of(st.tracklet_of_det(b)) or out.changes["skipped"]


def test_looks_different_warns_a_human_join(tmp_path):
    # the halves the decision separated (P0 / P2, never at the same time: no geometric objection), joined by a person
    st, person, _ = grouped(tmp_path, name="w", looks={0: 0, 1: 1, 2: 2})
    D.appearance_pass(st)
    a, b = int(np.flatnonzero(person == 0)[3]), int(np.flatnonzero(person == 2)[3])
    sa = {"tracklets": [st.tracklet_of_det(a)], "identity": st.identity_of(st.tracklet_of_det(a)), "seen": [a]}
    sb = {"tracklets": [st.tracklet_of_det(b)], "identity": st.identity_of(st.tracklet_of_det(b)), "seen": [b]}
    plan = st.preview({"action": "belong", "a": sa, "b": sb}, "person")
    warn = [x for x in plan["against"] if x.get("check") == D.LOOKS_DIFFERENT]
    assert warn and warn[0]["kind"] == "geometry"
    det = warn[0]["detail"]
    assert det["similarity"] < config.DECIDE_LOOKS_DIFFERENT_COS and det["example"]["a"] and det["example"]["b"]


def test_looks_different_never_refuses_a_machine_merge(tmp_path):
    # owner's decision 2026-11-29 ("remove the refusal"): the warning is a person's only - the halves the decision
    # separated look different, yet a machine link between them joins them
    st, person, _ = grouped(tmp_path, name="m", looks={0: 0, 1: 1, 2: 2})
    D.appearance_pass(st)
    assert D.looks_different in State.warnings and D.looks_different not in State.checks
    a, b = int(np.flatnonzero(person == 0)[3]), int(np.flatnonzero(person == 2)[3])
    ia, ib = st.identity_of(st.tracklet_of_det(a)), st.identity_of(st.tracklet_of_det(b))
    assert ia != ib and D.looks_different(st, st.tracklets_of(ia), st.tracklets_of(ib)) is not None
    out = st.add_machine_edges("handoff", [(a, b, 1.0)])
    assert not out.changes["skipped"]
    assert st.identity_of(st.tracklet_of_det(a)) == st.identity_of(st.tracklet_of_det(b))
    st.verify()


def test_reconcile_with_unchanged_evidence_changes_no_identity(tmp_path, monkeypatch):
    st, person, inp = grouped(tmp_path, name="r", looks={0: 0, 1: 1, 2: 2})
    D.appearance_pass(st)
    fwd, bwd = tmp_path / "f.npz", tmp_path / "b.npz"
    off = np.r_[0, np.cumsum(np.bincount(inp.det["cam"], minlength=4))]
    np.savez(fwd, **{f"raw_cam{c}": inp.forward[off[c]:off[c + 1]] for c in range(4)})
    np.savez(bwd, **{f"raw_cam{c}": inp.backward[off[c]:off[c + 1]] for c in range(4)})
    src = st.ws.source()
    src["autofit"] = {"forward": {"path": str(fwd)}, "backward": {"path": str(bwd)}}
    st.ws.source_json.write_text(json.dumps(src))
    monkeypatch.setattr(reconcile, "_geometry_for_copy", lambda s, c: Geometry.install(
        c, Geometry(c, inp.cams, inp.boxes, inp.kp, cache_dir=c.ws.cache / "positions")))
    before = sorted(sorted(st.tracklets_of(r["id"])) for r in st.identities())
    plan = reconcile.plan(st, workdir=tmp_path)
    assert not plan.effect["splits"] and not plan.effect["merges"], plan.effect
    reconcile.apply(st, plan, "test")
    assert sorted(sorted(st.tracklets_of(r["id"])) for r in st.identities()) == before


def test_reconcile_applies_the_decision_last_and_its_undo_takes_it_back(tmp_path, monkeypatch):
    # vectors arrive after the grouping; a reconcile (the change path's, the admin's) reruns the rules under the same
    # decision: on the copy the rules join P0 / P2 again and the decision withdraws the weak bridge (two looks), so the
    # plan removes that link and apply raises the two_looks comparison; the decision's own pass then finds nothing left;
    # undo re-joins and the comparison is no longer offered
    st, person, inp = grouped(tmp_path, name="rc")
    assert ident_of_person(st, person, 0) == ident_of_person(st, person, 2)
    write_vectors(st.ws, person, {0: 0, 1: 1, 2: 2})
    D.looks_of(st)
    fwd, bwd = tmp_path / "f.npz", tmp_path / "b.npz"
    off = np.r_[0, np.cumsum(np.bincount(inp.det["cam"], minlength=4))]
    np.savez(fwd, **{f"raw_cam{c}": inp.forward[off[c]:off[c + 1]] for c in range(4)})
    np.savez(bwd, **{f"raw_cam{c}": inp.backward[off[c]:off[c + 1]] for c in range(4)})
    src = st.ws.source()
    src["autofit"] = {"forward": {"path": str(fwd)}, "backward": {"path": str(bwd)}}
    st.ws.source_json.write_text(json.dumps(src))
    monkeypatch.setattr(reconcile, "_geometry_for_copy", lambda s, c: Geometry.install(
        c, Geometry(c, inp.cams, inp.boxes, inp.kp, cache_dir=c.ws.cache / "positions")))
    record = reconcile.apply(st, reconcile.plan(st, workdir=tmp_path), "test")
    assert record["decide"]["vectors"] and record["decide"]["prompts"][D.TWO_LOOKS] == 1
    assert record["decide"]["bridges_withdrawn"] == 0  # nothing the machine suspects is left standing
    assert ident_of_person(st, person, 0) != ident_of_person(st, person, 2)
    sus = questions.open_suspicions(st)
    assert [s["reason"] for s in sus] == [D.TWO_LOOKS] and sus[0]["values"]["links"] >= 1
    reconcile.undo(st, record["id"], "admin")
    assert ident_of_person(st, person, 0) == ident_of_person(st, person, 2)
    assert questions.open_suspicions(st) == []


def test_grouping_with_vectors_is_deterministic(tmp_path):
    a, person, _ = grouped(tmp_path, name="x1", looks={0: 0, 1: 1, 2: 2})
    b, _, _ = grouped(tmp_path, name="x2", looks={0: 0, 1: 1, 2: 2})
    D.appearance_pass(a)
    D.appearance_pass(b)
    assert state_hash(a) == state_hash(b)


def test_grouping_with_vectors_already_there_joins_then_the_person_level_rule_splits(tmp_path):
    # a regroup keeps cache/appearance: the commits never meet appearance (no pairwise refusal) - P2 (moves on from P0
    # but looks like somebody else) is joined, then the decision's person-level rule withdraws that weak bridge and
    # raises the two_looks comparison
    inp, person = make_inputs(autofit_p1=True)
    ws = Workspace("v", tmp_path / "v")
    write_vectors(ws, person, {0: 0, 1: 1, 2: 2})
    report = grouping.group(inp, ws, log=lambda *a: None)
    st = State.open(ws)
    a, b = ident_of_person(st, person, 0), ident_of_person(st, person, 2)
    assert a != b
    assert not any("looks_different" in k for r in report["rules"].values() for k in r["refused"])
    assert report["decide"]["vectors"] and report["decide"]["bridges_withdrawn"] == 1
    assert report["decide"]["prompts"][D.TWO_LOOKS] == 1
    sus = questions.open_suspicions(st)
    assert [s["reason"] for s in sus] == [D.TWO_LOOKS] and set(sus[0]["identities"]) == {a, b}
    assert D.appearance_pass(st)["bridges_withdrawn"] == 0  # nothing left standing that the machine suspects
    st.verify()


def test_two_looks_is_raised_once_between_the_people_as_they_are(tmp_path):
    st, person, _ = grouped(tmp_path, name="rr", looks={0: 0, 1: 1, 2: 2})
    r = D.appearance_pass(st)
    rows = r["comparisons"]
    assert len(rows) == 1 and set(rows[0]) == {"dets", "score", "links", "cause"}
    from de2 import edits
    for s in questions.open_suspicions(st):  # a person answered the pass's own prompt ("not the same": settled)
        p = questions.resolve_prompt(st, s["prompt"])
        c = p["targets"]["candidates"][0]
        edits.commit(st, {"level": "identity", "action": "apart", "targets": [c["identity"]], "seen": c["seen"],
                          "other": {"identity": p["targets"]["identity"], "seen": p["targets"]["seen"]}}, "person")
    assert D.raise_two_looks(st, rows, "machine") == 0  # raised once: never raised again by the machine
    a, b = int(np.flatnonzero(person == 0)[0]), int(np.flatnonzero(person == 1)[0])
    same = int(np.flatnonzero(person == 0)[1])
    assert D.raise_two_looks(st, [{"dets": [a, same], "score": 0.5, "links": 1}], "machine") == 0  # one person
    row = {"dets": [a, b], "score": 0.5, "links": 2}
    assert D.raise_two_looks(st, [row, row], "machine") == 1
    assert D.raise_two_looks(st, [row], "machine") == 0  # already raised
    sus = questions.open_suspicions(st, identity=st.identity_of(st.tracklet_of_det(a)))
    assert len(sus) == 1 and sus[0]["reason"] == D.TWO_LOOKS
    assert sus[0]["values"] == {"identity": sus[0]["identities"][0], "score": 0.5, "links": 2, "count": 2}
    assert sus[0]["other"] == st.identity_of(st.tracklet_of_det(b))


def test_nested_splits_raise_exactly_the_prompts_that_stay_open(tmp_path, monkeypatch):
    # felix 12-22: a half that splits again in a later round made the earlier round's prompt stale (the person it was
    # raised against no longer one identity): 57 counted, 56 open. Here P0 + P2 is one identity; round 1 splits off
    # P2's camera-2 tracklet, round 2 splits the larger half again (P0 | P2's other two). Every comparison is raised at
    # the fixed point, between the people as they are then: what is counted is what is open
    st, person, inp = grouped(tmp_path, name="nest", looks={0: 0, 1: 1, 2: 2})
    cam = np.asarray(inp.det["cam"])
    tl = lambda p, c: int(st.tracklet_of_det(int(np.flatnonzero((person == p) & (cam == c))[0])))
    p0 = sorted({tl(0, c) for c in range(4)})
    p2a, p2b = [tl(2, 0), tl(2, 1)], [tl(2, 2)]
    assert len({st.identity_of(t) for t in p0 + p2a + p2b}) == 1
    parts = [(p0 + p2a, p2b), (p0, p2a)]  # the order the two-group test would find them in

    def scripted(state, lk):
        for major, minor in parts:
            i = state.identity_of(major[0])
            if all(state.identity_of(t) == i for t in major + minor):
                side, both = set(major), set(major + minor)
                with state.lock:
                    bridge = [e.id for e in state._edges.values() if e.active and e.kind == "same"
                              and (e.ta in side) != (e.tb in side) and {e.ta, e.tb} <= both]
                return [D.Split(i, 0.6, sorted(major), sorted(minor), bridge, 1.0, {})]
        return []

    monkeypatch.setattr(D, "splits", scripted)
    r = D.appearance_pass(st)
    assert r["bridges_withdrawn"] == 2 and r["rounds"] == 3, r
    sus = [s for s in questions.open_suspicions(st) if s["reason"] == D.TWO_LOOKS]
    assert r["prompts"][D.TWO_LOOKS] == len(sus) == len(r["comparisons"]) == 2
    big = st.identity_of(p0[0])
    assert {tuple(sorted(s["identities"])) for s in sus} == {tuple(sorted((big, st.identity_of(p2b[0])))),
                                                             tuple(sorted((big, st.identity_of(p2a[0]))))}
    assert sum(D.appearance_pass(st)["prompts"].values()) == 0  # a rerun raises nothing more
    st.verify()


def test_looks_different_warning_shape(tmp_path):
    st, person, _ = grouped(tmp_path, name="ws", looks={0: 0, 1: 1, 2: 0})
    ta = st.tracklet_of_det(int(np.flatnonzero(person == 0)[0]))
    tb = st.tracklet_of_det(int(np.flatnonzero(person == 1)[0]))
    c = D.looks_different(st, st.tracklets_of(st.identity_of(ta)), st.tracklets_of(st.identity_of(tb)))
    d = c["detail"]
    assert set(d) == {"similarity", "threshold", "vectors", "model", "example"}
    assert 1 <= len(d["example"]["a"]) <= 3 and 1 <= len(d["example"]["b"]) <= 3
    assert len({st.tracklet_of_det(x) for x in d["example"]["a"]}) == len(d["example"]["a"])  # different tracklets


def test_answering_the_suspicion_ends_it(tmp_path):
    st, person, _ = grouped(tmp_path, name="ans", looks={0: 0, 1: 1, 2: 2})
    D.appearance_pass(st)
    pid = questions.open_suspicions(st)[0]["prompt"]
    # a person's answer that settles its question ("not the same"): the prompt ends because the state says so
    from de2 import edits
    p = questions.resolve_prompt(st, pid)
    c = p["targets"]["candidates"][0]
    edits.commit(st, {"level": "identity", "action": "apart", "targets": [c["identity"]], "seen": c["seen"],
                      "other": {"identity": p["targets"]["identity"], "seen": p["targets"]["seen"]}, "prompt": pid}, "person")
    assert questions.open_suspicions(st) == []
    assert all(p["id"] != pid or p.get("reason") is None for p in questions.prompt_options(st, None))
