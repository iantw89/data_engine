"""Marking the detections outside the site's approved valid area (de2.valid_area; README "Valid area").

The principle the tests hold: a outside detection is ABSENT for every reader (the state and the pages of a recording
with it marked outside equal those of a recording made without it), nothing is marked outside without data_management's approved
area, the site setting and a plan, and undoing gives the state back (a person's verdicts included).
The rule (``decide``) is tested on hand-made evidence; data_management's geometry runs once, in its own interpreter,
on a temporary store (skipped when its interpreter is not here - a skip is not a pass). No model, no GPU."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from de2 import config, dm_adapter, valid_area
from de2.state import BAD_POSE, HIDDEN, NOT_OBJECT, OUT, OUTSIDE, REASONS, VERDICTS, State
from de2.workspace import Workspace
from synthetic import make_scene, make_tiny, make_workspace
from test_dm_valid_area import HALL, _build, _dm_python

SRC = "machine:valid_area"


def _mark_outside(st, dets):
    return st.reject(dets=np.asarray(dets, np.int64), reason="outside", author="test", source=SRC)


def partition(st):
    return {frozenset(st.tracklets_of(i["id"])) for i in st.identities()}


# --------------------------------------------------------------------------- the flag
def test_outside_is_a_machine_reason_no_person_can_give(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 9)])
    assert "outside" not in REASONS and "outside" not in VERDICTS
    assert OUTSIDE & OUT and HIDDEN == OUTSIDE
    with pytest.raises(ValueError):
        st.reject(dets=dets[0][:2], reason="outside", author="ana", source="human")
    with pytest.raises(Exception):
        st.commit([{"action": "verdict", "dets": dets[0][:2], "verdict": "outside"}], "ana")
    assert not len(st.hidden_dets())


def test_a_recording_without_the_statement_reads_as_before(scene):
    ws, st, truth = scene
    assert not (np.asarray(st.flags) & HIDDEN).any()
    for t in list(st._tracklets)[:20]:
        assert np.array_equal(st.dets_of(t), st.dets_of(t, hidden=True))
        assert st.tracklet_summary(t)["n"] == len(st.dets_of(t))


def test_outside_detections_are_absent_and_undo_gives_the_state_back(tmp_path):
    # tracklet 0 partly, tracklet 1 wholly, tracklet 2 untouched; 0-2 and 1-2 joined by the machine
    st, dets = make_tiny(tmp_path, [(0, 0, 19), (1, 0, 9), (0, 30, 39)], edges=[(0, 2, 1.0), (1, 2, 1.0)])
    before, before_meaning, before_partition = st.tracklet_summary(0), _meaning(st), partition(st)
    gone = dets[0][5:12] + dets[1]
    out = _mark_outside(st, gone)
    assert out.status == "applied"
    st.verify()
    assert st.dets_of(0).tolist() == dets[0][:5] + dets[0][12:]
    assert st.dets_of(0, hidden=True).tolist() == dets[0]
    s = st.tracklet_summary(0)
    assert (s["n"], s["n_ok"], s["n_clear"]) == (13, 13, 13) and (s["t0"], s["t1"]) == (before["t0"], before["t1"])
    assert len(st.dets_of(1)) == 0 and st.tracklet_summary(1)["n"] == 0 and st.tracklet_summary(1)["t0"] == -1
    assert st.identity_of(1) is None  # a tracklet with nothing shown is in no identity
    assert st.hidden_dets().tolist() == sorted(gone)
    assert sum(i["n"] for i in st.identities()) == 13 + 10
    # the state reads the same from its files
    st.close()
    st = State.open(Workspace("tiny", tmp_path / "tiny"))
    st.verify()
    assert st.hidden_dets().tolist() == sorted(gone) and st.tracklet_summary(0)["n"] == 13
    # undo: the statement retracted
    st.retract(out.evidence_id, "test", source=SRC)
    st.verify()
    assert not len(st.hidden_dets()) and st.tracklet_summary(0) == before and partition(st) == before_partition
    assert _meaning(st) == before_meaning and st.dets_of(1).tolist() == dets[1]
    flags = np.asarray(st.flags)
    assert not flags.any()
    # the meaning of the state is the one before, apart from the two added rows (the statement and its retraction)
    rows = st._conn.execute("SELECT kind, status, source FROM evidence ORDER BY id DESC LIMIT 2").fetchall()
    assert rows == [("retract", "applied", SRC), ("reject", "retracted", SRC)]


def _meaning(st):
    """What the state means: tracklets by content, their statistics, flags, the identity partition with labels and
    counts, and the active links (the evidence rows are left out: an application and its undo add two)."""
    with st.lock:
        tl = sorted(st.dets_of(t, hidden=True).tolist() for t in st._tracklets)
        idents = sorted((sorted(st._members[i]), st._identities[i].label, st._identities[i].n) for i in st._identities)
        edges = sorted((e.kind, e.a, e.b, e.source, e.score) for e in st._edges.values() if e.active)
        stats = sorted(r.row() + (r.n_ok, r.nc_ok, r.t0_ok, r.t1_ok) for r in st._tracklets.values())
    return json.dumps({"tl": tl, "id": idents, "e": edges, "f": np.asarray(st.flags).tolist(), "s": stats},
                      default=str)


def test_undo_restores_the_meaning_on_a_scene_with_machine_links(tmp_path):
    ws, st, truth = make_workspace(tmp_path, seed=3)
    before = _meaning(st)
    ids_before = {i["id"]: frozenset(st.tracklets_of(i["id"])) for i in st.identities()}
    rng = np.random.default_rng(1)
    tls = sorted(st._tracklets)
    gone = []
    for t in rng.choice(tls, size=8, replace=False).tolist():
        d = st.dets_of(int(t)).tolist()
        gone += d if t % 2 else d[len(d) // 3:]
    out = _mark_outside(st, gone)
    st.verify()
    assert _meaning(st) != before
    st.retract(out.evidence_id, "test", source=SRC)
    st.verify()
    assert _meaning(st) == before
    # identities keep their ids too, where their tracklets are the same (an identity that disappeared and came back
    # may carry a new id; none may be lost)
    after = {frozenset(st.tracklets_of(i["id"])) for i in st.identities()}
    assert after == set(ids_before.values())


# --------------------------------------------------------------------------- the oracle
def _without(scene, gone):
    """The same scene made WITHOUT the detections ``gone``: (det, tracklet_of, tracklets, machine edges, old -> new)."""
    n = len(scene.det["cam"])
    keep = np.ones(n, bool)
    keep[gone] = False
    new_of = np.full(n, -1, np.int64)
    new_of[keep] = np.arange(int(keep.sum()))
    det = {k: (v if k == "cameras" else np.asarray(v)[keep]) for k, v in scene.det.items()}
    tl = np.asarray(scene.tracklet_of)[keep]
    left = set(tl[tl >= 0].tolist())
    tracklets = None if scene.tracklets is None else {t: v for t, v in scene.tracklets.items() if t in left}
    edges = [(rule, int(new_of[a]), int(new_of[b]), s) for rule, a, b, s in scene.machine_edges
             if keep[a] and keep[b]]
    return det, tl, tracklets, edges, new_of


def test_oracle_a_recording_with_them_outside_equals_one_made_without_them(tmp_path):
    from fastapi.testclient import TestClient

    from accounts import accounts, login
    from de2.web.app import create_app
    data = tmp_path / "data"
    data.mkdir()
    scene = make_scene(seed=5)
    a = State.create(Workspace("with", data / "with"), scene.det, scene.tracklet_of, scene.tracklets,
                     scene.machine_edges, source={"synthetic": True})
    anchors = {int(x) for _rule, p, q, _s in scene.machine_edges for x in (p, q)}
    rng = np.random.default_rng(2)
    tls = sorted(a._tracklets)
    gone, wholly = [], []
    for t in rng.choice(tls, size=10, replace=False).tolist():
        d = a.dets_of(int(t)).tolist()
        if t % 3 == 0:
            gone += d  # the whole tracklet
            wholly.append(int(t))
        else:
            gone += [x for x in d[len(d) // 4: len(d) // 4 + max(2, len(d) // 3)] if x not in anchors]
    gone = sorted(set(gone))
    assert wholly and len(gone) > 20
    _mark_outside(a, gone)
    a.verify()
    det, tl, tracklets, edges, new_of = _without(scene, gone)
    b = State.create(Workspace("without", data / "without"), det, tl, tracklets, edges, source={"synthetic": True})
    # the state: every tracklet's detections and statistics, and the identities
    for t in b._tracklets:
        assert new_of[a.dets_of(t)].tolist() == b.dets_of(t).tolist()
        sa, sb = a.tracklet_summary(t), b.tracklet_summary(t)
        assert {k: v for k, v in sa.items() if k != "identity"} == {k: v for k, v in sb.items() if k != "identity"}
    for t in set(a._tracklets) - set(b._tracklets):
        assert t in wholly and not len(a.dets_of(t)) and a.identity_of(t) is None
    assert {frozenset(x) for x in partition(a)} == partition(b)

    def people(st):
        return sorted((i["n"], i["n_clear"], i["t0"], i["t1"], i["n_tracklets"]) for i in st.identities())
    assert people(a) == people(b)
    # the pages: what a labeler's requests answer, with detection ids mapped
    with accounts(data) as book:
        book.add_user("boss", "x", "admin")
        book.add_user("ana", "x", "labeler")
        book.assign("with", "ana")
    hidden = set(gone)

    def mapped(x):
        if isinstance(x, dict):
            return {k: (int(new_of[v]) if k in ("det", "first", "anchor") and isinstance(v, int) and v >= 0
                        else mapped(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [mapped(v) for v in x]
        return x

    def ids_in(x, found):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("det", "first", "anchor") and isinstance(v, int):
                    found.add(v)
                elif k in ("dets", "seen", "thumbs") and isinstance(v, list):
                    found.update(i for i in v if isinstance(i, int))
                ids_in(v, found)
        elif isinstance(x, list):
            for v in x:
                ids_in(v, found)
        return found

    c = TestClient(create_app(data), follow_redirects=False)
    assert login(c, "boss").status_code == 200
    shown = 0
    for t in sorted(b._tracklets)[:60]:
        ra = c.get(f"/api/r/with/edit/strip?tracklet={t}&n=60")
        rb = c.get(f"/api/r/without/edit/strip?tracklet={t}&n=60")
        assert ra.status_code == rb.status_code == 200
        ja, jb = ra.json(), rb.json()
        assert not (ids_in(ja, set()) & hidden)
        ja["tracklet"].pop("identity"), jb["tracklet"].pop("identity")
        assert mapped(ja) == jb
        shown += 1
    assert shown
    for t in wholly:  # a tracklet with nothing shown is unknown to the pages
        assert c.get(f"/api/r/with/edit/strip?tracklet={t}").status_code == 404
    for path in ("people", "edit/unassigned?singles=true&limit=200", "edit/people", "done"):
        ra, rb = c.get(f"/api/r/with/{path}"), c.get(f"/api/r/without/{path}")
        assert ra.status_code == rb.status_code, path
        if ra.status_code == 200:
            assert not (ids_in(ra.json(), set()) & hidden), path


def test_a_persons_range_never_covers_what_was_not_shown(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 19)])
    gone = dets[0][8:12]
    _mark_outside(st, gone)
    st.commit([{"action": "verdict_range", "tracklet": 0, "first": dets[0][5], "last": dets[0][15],
                "verdict": "bad_pose"}], "ana")
    st.verify()
    flags = np.asarray(st.flags)
    assert (flags[gone] == OUTSIDE).all()
    assert (flags[dets[0][5:8] + dets[0][12:16]] == BAD_POSE).all()
    assert not valid_area.named_by_people(st)[gone].any()
    assert valid_area.named_by_people(st)[[dets[0][5], dets[0][15]]].all()


def test_a_whole_tracklet_verdict_covers_what_was_shown_and_a_named_detection_comes_back(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 19), (1, 0, 19)])
    gone = dets[0][8:14]
    _mark_outside(st, gone + dets[1][:6])
    st.commit([{"action": "tracklet_not_object", "tracklets": [0], "seen": [dets[0][0]]}], "ana")
    st.verify()
    flags = np.asarray(st.flags)
    assert (flags[gone] == OUTSIDE).all() and (flags[dets[0][:8] + dets[0][14:]] == NOT_OBJECT).all()
    assert st.hidden_dets().tolist() == sorted(gone + dets[1][:6])
    # a person who names a marked detection outright (a page loaded before the application) has the last word: the
    # verdict replaces the mark and the detection is shown again
    st.commit([{"action": "verdict", "dets": [dets[1][2]], "verdict": "fine"}], "ana")
    st.verify()
    assert np.asarray(st.flags)[dets[1][2]] == 0 and dets[1][2] in st.dets_of(1).tolist()
    assert st.hidden_dets().tolist() == sorted(gone + dets[1][:2] + dets[1][3:6])


def test_the_room_views_other_boxes_leave_them_out(tmp_path):
    from de2 import detstore
    assert detstore.HIDDEN == HIDDEN
    src = Path(detstore.__file__).read_text(encoding="utf-8")
    assert "(RETIRED | HIDDEN)" in src  # frame_dets: the one reader of "every detection of a frame"


# --------------------------------------------------------------------------- the rule
CLASSES = {"inside": 1, "boundary": 0, "outside": -1, "depth_dependent": 2, "unknown": 3, "behind_wall": 4}
APERTURES = {"not_tested": -1, "does_not_fit": 0, "fits": 1, "unknown": 2}


def _ev(n, tl=None, **over):
    """Evidence of n live detections that nothing marks outside (inside rays, no positions, no ankles)."""
    ev = {"n": n, "live": np.ones(n, bool), "cam": np.zeros(n, np.int64), "t": np.arange(n, dtype=np.int64),
          "tl": np.zeros(n, np.int64) if tl is None else np.asarray(tl, np.int64), "flags": np.zeros(n, np.uint8),
          "ankle_ok": np.zeros(n, bool), "legs": np.zeros(n, bool), "code": np.full(n, 1, np.int8),
          "outside_possible": np.zeros(n, bool), "exit_edge": np.full(n, -1, np.int32),
          "exit_edge_kind": np.full(n, -1, np.int8), "aperture_fit": np.full(n, -1, np.int8),
          "aperture_fit_vertical": np.full(n, -1, np.int8), "aperture_fit_lateral": np.full(n, -1, np.int8),
          "ankle_sd": np.full(n, np.nan), "ankle_sd_near": np.full(n, np.nan), "ankle_code": np.full(n, 3, np.int8),
          "ankle_code_near": np.full(n, 3, np.int8), "ankle_resolved": np.full(n, 3, np.int8),
          "has_pos": np.zeros(n, bool), "pos_code": np.full(n, 3, np.int8), "pos_sd": np.full(n, np.nan),
          "pos_source": np.zeros(n, np.int8), "pos_views": np.zeros(n, np.int8), "visibility": "checked",
          "edge_kind": ["wall", "door", "window"], "edge_glazed": [-1, 0, 1], "classes": CLASSES,
          "apertures": APERTURES, "geometry_version": "1.2.0", "area_sha256": "x", "units": "inches",
          "boundary_tolerance_m": 0.3}
    for k, v in over.items():
        ev[k] = v
    return ev


def _through(ev, rows, edge=1, fit="fits"):
    ev["code"][rows] = CLASSES["depth_dependent"]
    ev["outside_possible"][rows] = True
    ev["exit_edge"][rows] = edge
    ev["aperture_fit_vertical"][rows] = APERTURES[fit]


def _rule_r(ev, rows, sd=-3.0):
    _through(ev, rows)
    ev["ankle_ok"][rows] = True
    ev["legs"][rows] = True
    ev["ankle_sd"][rows] = sd
    ev["ankle_sd_near"][rows] = sd + 0.5
    for k in ("ankle_code", "ankle_code_near", "ankle_resolved"):
        ev[k][rows] = CLASSES["outside"]


def _measured(ev, rows, code="outside", source=1):
    ev["has_pos"][rows] = True
    ev["pos_code"][rows] = CLASSES[code]
    ev["pos_source"][rows] = source
    ev["pos_sd"][rows] = -2.0 if code == "outside" else 2.0


def test_what_nothing_settles_is_an_ordinary_detection():
    ev = _ev(40)
    for i, name in enumerate(("inside", "boundary", "behind_wall", "depth_dependent", "unknown")):
        ev["code"][i * 5:(i + 1) * 5] = CLASSES[name]
    ev["outside_possible"][30:] = True  # the ray could be outside, and nothing else speaks
    ev["code"][30:] = CLASSES["depth_dependent"]
    d = valid_area.decide(ev)
    assert not d["aside"].any() and not d["evidence"].any()


def test_a_ray_outside_at_every_depth_is_mark_outside():
    ev = _ev(30)
    ev["code"][10:20] = CLASSES["outside"]
    d = valid_area.decide(ev)
    assert d["aside"].tolist() == [False] * 10 + [True] * 10 + [False] * 10
    assert set(d["evidence"][10:20].tolist()) == {valid_area.RAY_OUTSIDE}


def test_a_measured_position_never_marks_a_detection_outside():
    # the measured position is the 3D of the detection's IDENTITY, which a machine grouping made: a machine join is
    # never evidence, so a position outside (with every gate the geometry offers) marks nothing on its own
    for fit in ("fits", "unknown"):
        ev = _ev(20, tl=np.arange(20) // 10)
        rows = np.arange(10, 20)
        _through(ev, rows, fit=fit)
        _measured(ev, rows, code="outside", source=1)
        d = valid_area.decide(ev)
        assert not d["aside"].any() and not d["evidence"].any()


def test_rule_r_needs_every_gate():
    def aside(change=None, sd=-3.0):
        ev = _ev(30, tl=np.arange(30) // 15)
        rows = np.arange(15, 30)
        _rule_r(ev, rows, sd=sd)
        if change:
            change(ev, rows)
        d = valid_area.decide(ev)  # rule R's own count (the floor estimate may mark the same rows: tested below)
        return int((d["aside"] & (d["evidence"] == valid_area.RULE_R)).sum())
    assert aside() == 15
    assert aside(lambda ev, r: ev["aperture_fit_vertical"].__setitem__(r, APERTURES["unknown"])) == 0
    assert aside(lambda ev, r: ev["aperture_fit_vertical"].__setitem__(r, APERTURES["does_not_fit"])) == 0
    assert aside(lambda ev, r: ev["ankle_ok"].__setitem__(r, False)) == 0
    assert aside(lambda ev, r: ev["legs"].__setitem__(r, False)) == 0
    assert aside(sd=-(config.AREA_ANKLE_MARGIN_M - 0.1)) == 0
    assert aside(lambda ev, r: ev["ankle_sd_near"].__setitem__(r, -(config.AREA_ROBUST_MARGIN_M - 0.1))) == 0
    assert aside(lambda ev, r: ev["ankle_resolved"].__setitem__(r, CLASSES["boundary"])) == 0
    assert aside(lambda ev, r: ev["ankle_code_near"].__setitem__(r, CLASSES["boundary"])) == 0
    assert aside(lambda ev, r: ev["outside_possible"].__setitem__(r, False)) == 0
    # the vote: too few neighbours with ankles, or neighbours whose ankles say otherwise
    assert aside(lambda ev, r: ev["ankle_sd"].__setitem__(r[: len(r) - 3], np.nan)) == 0
    # (two in three inside: the median is inside; one in two would leave a vote outside at the run's ends, and far
    # outside no short-run guard keeps those rows any more)
    assert aside(lambda ev, r: ev["ankle_sd"].__setitem__(r[np.arange(len(r)) % 3 > 0], 0.5)) == 0
    # a measured position that is not inside changes nothing: rule R reads the detection and its tracklet only
    assert aside(lambda ev, r: _measured(ev, r, code="outside")) == 15
    assert aside(lambda ev, r: _measured(ev, r, code="boundary")) == 15
    # a measured INSIDE position keeps (the guard; its own position too), but not 3 m out: rule R's rows are always
    # more than AREA_FAR_M out, and a machine grouping's position does not overrule that (test_guards_keep_what_qualifies)
    assert config.AREA_ANKLE_MARGIN_M >= config.AREA_FAR_M
    assert aside(lambda ev, r: _measured(ev, r, code="inside")) == 15


def test_the_fit_unknown_cases_of_rule_r_are_not_rule_r_but_the_floor_estimate_marks_them():
    ev = _ev(15)
    _rule_r(ev, np.arange(15))
    ev["aperture_fit_vertical"][:] = APERTURES["unknown"]
    d = valid_area.decide(ev)
    assert (d["evidence"] == valid_area.FLOOR).all() and d["aside"].all()
    ev["aperture_fit_vertical"][:] = APERTURES["does_not_fit"]  # a box that cannot pass the opening: nothing marks
    d = valid_area.decide(ev)
    assert not d["aside"].any() and not d["evidence"].any()


def _hips(ev, rows, sd):
    ev["hip_code"] = ev.get("hip_code", np.full(ev["n"], 3, np.int8)).copy()
    ev["hip_sd"] = ev.get("hip_sd", np.full(ev["n"], np.nan)).copy()
    ev["hip_code"][rows] = CLASSES["outside"] if sd < 0 else CLASSES["inside"]
    ev["hip_sd"][rows] = sd


def test_the_floor_estimate_needs_both_cues_outside_or_the_one_cue_further_out():
    def ev_with(ankle=None, hip=None, fit="fits"):
        ev = _ev(10, tl=-np.ones(10))
        _through(ev, np.arange(10), fit=fit)
        if ankle is not None:
            ev["ankle_ok"][:] = True
            ev["ankle_sd"][:] = ankle
            ev["ankle_code"][:] = CLASSES["outside"] if ankle < 0 else CLASSES["inside"]
        if hip is not None:
            _hips(ev, np.arange(10), hip)
        return valid_area.decide(ev)
    m1, m2 = config.AREA_FLOOR_MARGIN_M, config.AREA_FLOOR_SINGLE_MARGIN_M
    assert ev_with(ankle=-(m1 + 0.1), hip=-(m1 + 0.1))["aside"].all()
    assert not ev_with(ankle=-(m1 + 0.1), hip=+0.5)["aside"].any()  # the hips say inside: the more inside cue wins
    assert not ev_with(ankle=+0.5, hip=-3.0)["aside"].any()
    assert not ev_with(hip=-(m2 - 0.1))["aside"].any() and ev_with(hip=-(m2 + 0.1))["aside"].all()
    assert not ev_with(ankle=-(m2 - 0.1))["aside"].any() and ev_with(ankle=-(m2 + 0.1))["aside"].all()
    assert not ev_with(ankle=-3.0, hip=-3.0, fit="does_not_fit")["aside"].any()
    d = _ev(10)  # a ray that can only end inside is never marked, whatever the cues say
    _hips(d, np.arange(10), -3.0)
    assert not valid_area.decide(d)["aside"].any()


def test_the_stretch_vote_carries_a_tracklet_beyond_an_opening_but_never_over_an_inside_estimate():
    ev = _ev(30, tl=np.zeros(30))
    _through(ev, np.arange(30))
    _hips(ev, np.arange(30), -2.0)  # the whole tracklet stands 2 m beyond the opening ...
    ev["hip_code"][10:20], ev["hip_sd"][10:20] = 3, np.nan  # ... and a stretch has no cue of its own
    d = valid_area.decide(ev)
    assert d["aside"].all() and set(d["evidence"][10:20].tolist()) == {valid_area.STRETCH}
    ev["hip_code"][15], ev["hip_sd"][15] = CLASSES["inside"], 0.5  # its own estimate inside: kept
    d = valid_area.decide(ev)
    assert not d["aside"][15] and d["aside"][10:15].all()
    ev2 = _ev(30, tl=np.zeros(30))  # a tracklet mostly on inside rays votes inside: its cue-less rows stay
    _through(ev2, np.arange(20, 30))
    _hips(ev2, np.arange(25, 30), -2.0)
    d = valid_area.decide(ev2)
    assert not d["aside"][20:25].any()


def test_guards_keep_what_qualifies():
    K = valid_area
    # a person's statement, and an admin's restore
    ev = _ev(20)
    _rule_r(ev, np.arange(20), sd=-0.8)  # the floor estimate, 0.8 m out: near enough for the guards
    named = np.zeros(20, bool)
    named[3] = True
    d = K.decide(ev, named, restored=[7])
    assert not d["aside"][3] and d["kept"][3] == K.K_HUMAN and not d["aside"][7] and d["kept"][7] == K.K_RESTORED
    # ... and what they leave of a run shorter than AREA_MIN_RUN is kept with them (0-2 here; 4-6 too)
    assert d["kept"][:3].tolist() == [K.K_SHORT_RUN] * 3 and d["kept"][4:7].tolist() == [K.K_SHORT_RUN] * 3
    assert d["aside"][8:].all()
    # a measured inside position of the tracklet within the guard
    ev = _ev(60)
    _rule_r(ev, np.arange(20, 60), sd=-0.8)
    _measured(ev, [18], code="inside")
    d = K.decide(ev)
    g = int(round(config.AREA_GUARD_S * config.SYNC_HZ))
    assert (d["kept"][20:18 + g + 1] == K.K_INSIDE_NEARBY).all() and d["aside"][18 + g + 1:].all()
    # ... but not when the detection's own estimate is far outside (that position is machine grouping's)
    _rule_r(ev, np.arange(20, 60), sd=-config.AREA_FAR_M - 0.5)
    assert K.decide(ev)["aside"][20:].all()
    # through a window, in a tracklet with inside evidence
    ev = _ev(60)
    _rule_r(ev, np.arange(30, 60))
    ev["exit_edge"][30:] = 2  # the window
    d = K.decide(ev)
    assert (d["kept"][30:] == K.K_WINDOW).all() and not d["aside"].any()
    ev["tl"][30:] = 1  # its own tracklet, nothing inside in it
    assert K.decide(ev)["aside"][30:].all()
    # a short run next to kept detections; a whole short tracklet goes
    ev = _ev(40, tl=[0] * 30 + [1] * 3 + [2] * 7)
    _rule_r(ev, np.r_[10:13, 30:33], sd=-0.8)
    d = K.decide(ev)
    assert (d["kept"][10:13] == K.K_SHORT_RUN).all() and d["aside"][30:33].all() and int(d["aside"].sum()) == 3
    # owner, 2026-12-14: "Why keep short runs?" Only against pose noise near the edge: far outside, a short run goes
    _rule_r(ev, np.r_[10:13], sd=-config.AREA_FAR_M - 0.5)
    assert K.decide(ev)["aside"][10:13].all()
    ev = _ev(40)
    ev["code"][10:13] = CLASSES["outside"]  # an outside ray is far outside wherever the person stands
    assert K.decide(ev)["aside"][10:13].all()
    # a detection in no tracklet has no run
    ev = _ev(5, tl=[-1] * 5)
    ev["code"][2] = CLASSES["outside"]
    assert K.decide(ev)["aside"].tolist() == [False, False, True, False, False]


def test_retired_detections_are_no_candidates():
    ev = _ev(10)
    ev["code"][:] = CLASSES["outside"]
    ev["live"][:5] = False
    assert valid_area.decide(ev)["aside"].tolist() == [False] * 5 + [True] * 5


# --------------------------------------------------------------------------- plan, apply, undo, restore
@pytest.fixture
def world(tmp_path, monkeypatch):
    """A recording of the site ``hall`` (approved area v1) whose calibration is in its world frame, in the fake
    store; data_management's classification is replaced by hand-made evidence."""
    store = _build("fake", tmp_path / "dm")
    data = tmp_path / "data"
    data.mkdir()
    scene = make_scene(seed=7)
    ws = Workspace(HALL, data / HALL)
    st = State.create(ws, scene.det, scene.tracklet_of, scene.tracklets, scene.machine_edges, source={
        "synthetic": True, "calibration": {"version": "cal_hall", "sha256": "0" * 64, "base_version": None}})
    n = st.n_det
    tl = np.asarray(st.tracklet_of)
    big = sorted(st._tracklets, key=lambda t: -len(st.dets_of(t)))
    outside = np.zeros(n, bool)
    outside[st.dets_of(big[0])[:12]] = True  # part of one tracklet
    outside[st.dets_of(big[1])] = True  # the whole of another

    def evidence(_st, _desc, _store, _progress):
        ev = _ev(n, tl=tl)
        ev["t"], ev["cam"] = np.asarray(st.det["t"]).astype(np.int64), np.asarray(st.det["cam"]).astype(np.int64)
        ev["code"][outside] = CLASSES["outside"]
        ev["boxes"] = np.zeros((n, 4), np.float32)
        return ev
    monkeypatch.setattr(valid_area, "_evidence_cache", evidence)
    return store, st, np.flatnonzero(outside), big


def test_nothing_is_enforced_without_the_approved_area_and_the_site_setting(world, tmp_path):
    store, st, gone, big = world
    plan = valid_area.plan(st, store=store)
    assert plan["summary"]["marked_outside"] == len(gone) and plan["area"]["version"] == "v1"
    assert plan["area"]["status"] == "approved" and plan["geometry_version"] == "1.2.0"
    assert not len(st.hidden_dets())  # a plan changes nothing
    with pytest.raises(valid_area.Refused) as e:
        valid_area.apply(st, plan["plan"], "boss", cleared=(), store=store)
    assert e.value.code == "not_cleared" and not len(st.hidden_dets())
    assert config.valid_area_enforcement() == ()  # the default: no recording
    with pytest.raises(valid_area.Refused) as e:
        valid_area.apply(st, "nope", "boss", cleared=(HALL,), store=store)
    assert e.value.code == "unknown_plan"
    # a calibration outside the area's world frame, and a site whose area is a draft: nothing may be enforced
    src = json.loads(st.ws.source_json.read_text(encoding="utf-8"))
    src["calibration"]["version"] = "cal_x"
    st.ws.source_json.write_text(json.dumps(src), encoding="utf-8")
    with pytest.raises(valid_area.Refused) as e:
        valid_area.plan(st, store=store)
    assert e.value.code == "not_enforced"


def test_apply_is_one_backed_up_machine_statement_and_undo_gives_the_state_back(world, tmp_path):
    store, st, gone, big = world
    before = _meaning(st)
    plan = valid_area.plan(st, store=store)
    s = plan["summary"]
    assert s["tracklets"]["wholly"] == 1 and s["tracklets"]["partly"] == 1
    assert s["by_evidence"] == {"ray_outside": len(gone), "rule_r": 0, "floor_estimate": 0, "stretch_vote": 0}
    assert sum(c["marked_outside"] for c in s["by_camera"].values()) == len(gone)
    rows_before = st._conn.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
    out = valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), store=store)
    st.verify()
    assert out["detections"] == len(gone) and st.hidden_dets().tolist() == gone.tolist()
    assert st._conn.execute("SELECT COUNT(*) FROM evidence").fetchone()[0] == rows_before + 1
    row = st.evidence(out["evidence"])
    assert row["source"] == SRC and row["kind"] == "reject" and row["payload"]["reason"] == "outside"
    pins = row["payload"]["context"]["valid_area"]
    assert pins["area"]["version"] == "v1" and pins["area"]["sha256"] == plan["area"]["sha256"]
    assert pins["calibration"]["version"] == "cal_hall" and pins["geometry_version"] == "1.2.0"
    backup = Path(out["backup"])
    assert backup.is_dir() and ".before_valid_area-" in backup.parent.name and (backup / "state.sqlite3").is_file()
    assert valid_area.meta(st)["applied"]["evidence"] == out["evidence"]
    for refused in (lambda: valid_area.plan(st, store=store),
                    lambda: valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), store=store)):
        with pytest.raises(valid_area.Refused) as e:
            refused()
        assert e.value.code == "applied"
    listing = valid_area.listing(st)
    assert listing["marked_outside"] == len(gone) and {r["tracklet"] for r in listing["tracklets"]} == set(big[:2])
    back = valid_area.undo(st, "boss")
    st.verify()
    assert back["still_outside"] == 0 and _meaning(st) == before and valid_area.meta(st)["applied"] is None
    with pytest.raises(valid_area.Refused) as e:
        valid_area.undo(st, "boss")
    assert e.value.code == "not_applied"


def test_apply_holds_the_recording_to_the_area_the_plan_was_made_with(world):
    store, st, gone, big = world
    plan = valid_area.plan(st, store=store)
    store.approve_valid_area("hall", "v2", "test person", "yes")  # a later version becomes the enforced one
    store.activate_valid_area("hall", "v2", "test", "the next outline")
    with pytest.raises(valid_area.Refused) as e:
        valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    assert e.value.code == "stale_plan" and not len(st.hidden_dets())
    store.activate_valid_area("hall", None, "test", "nothing shown")  # no area at all: nothing may be enforced
    with pytest.raises(valid_area.Refused) as e:
        valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    assert e.value.code == "not_enforced" and not len(st.hidden_dets())


def test_what_the_mark_was_decided_on_cannot_change_while_it_is_in_force(world):
    from de2 import reconcile
    store, st, gone, big = world
    plan = valid_area.plan(st, store=store)
    valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    assert valid_area.in_force(st)["plan"] == plan["plan"] == valid_area.in_force(st.ws)["plan"]
    for what in reconcile.REFUSED_WHILE_OUTSIDE_MARKED:  # re-detection, recalibration, a pipeline change
        assert what in ("replace", "recalibrate", "change")
        with pytest.raises(reconcile.Locked) as e:
            with reconcile.hold(st, "boss", what):
                pass
        assert e.value.marker["what"] == "valid-area" and e.value.marker["by"] == "boss"
        assert reconcile.is_locked(st) is None  # the refusal left no marker
    with reconcile.hold(st, "boss", "reconcile"):  # links only: allowed
        pass
    valid_area.undo(st, "boss")
    assert valid_area.in_force(st) is None and valid_area.in_force(st.ws) is None
    with reconcile.hold(st, "boss", "replace"):
        pass


def test_no_page_is_given_an_image_of_a_marked_detection(world):
    from de2 import edits
    store, st, gone, big = world
    plan = valid_area.plan(st, store=store)
    valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    hidden = set(st.hidden_dets().tolist())
    shown = [int(d) for d in st.dets_of(big[0])[:3]]
    assert [x["det"] for x in edits.dets_info(st, sorted(hidden)[:5] + shown)] == shown



def test_why_here_shows_no_image_of_a_marked_link_end(tmp_path):
    from de2 import edits
    st, dets = make_tiny(tmp_path, [(0, 0, 19), (1, 0, 19)], edges=[(0, 1, 1.0)])
    link = [e for e in st.edges_of_tracklet(0, active=True, kind="same")][0]
    ends = {int(link["a"]), int(link["b"])}
    assert {x["det"] for x in edits.machine_reasons(st, 0)["machine"][0]["dets"]} == ends  # the link's two images
    _mark_outside(st, sorted(ends))
    assert st.identity_of(0) == st.identity_of(1)  # the link still holds: both tracklets keep shown detections
    for item in edits.machine_reasons(st, 0)["machine"]:
        assert not {x["det"] for x in item["dets"]} & ends


def test_a_detection_a_person_named_is_marked_outside_like_any_other(world):
    # owner, 2026-12-14: "Let's try hiding the ones that are named by a person for now" (config.AREA_KEEP_NAMED off)
    store, st, gone, big = world
    assert config.AREA_KEEP_NAMED is False
    d = st.dets_of(big[1])
    st.commit([{"action": "verdict", "dets": [int(d[4])], "verdict": "bad_pose"}], "ana")
    plan = valid_area.plan(st, store=store)
    s = plan["summary"]
    assert plan["thresholds"]["AREA_KEEP_NAMED"] is False
    assert s["human_named"]["would_have_qualified"] == 1 and s["kept"]["human"]["detections"] == 0
    assert s["marked_outside"] == len(gone)
    late = int(st.dets_of(big[0])[11])  # one named between the plan and its application is marked too
    st.commit([{"action": "verdict", "dets": [late], "verdict": "bad_pose"}], "ana")
    out = valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    assert out["left_out_since_plan"] == 0
    hidden = set(st.hidden_dets().tolist())
    assert int(d[4]) in hidden and late in hidden
    assert (np.asarray(st.flags)[[int(d[4]), late]] == BAD_POSE | OUTSIDE).all()
    st.verify()
    valid_area.undo(st, "boss")  # the person's verdicts are as they were
    assert (np.asarray(st.flags)[[int(d[4]), late]] == BAD_POSE).all() and not len(st.hidden_dets())
    st.verify()


def test_with_keep_named_on_a_detection_a_person_named_is_never_marked_outside(world, monkeypatch):
    monkeypatch.setattr(config, "AREA_KEEP_NAMED", True)
    store, st, gone, big = world
    d = st.dets_of(big[1])
    st.commit([{"action": "verdict", "dets": [int(d[4])], "verdict": "bad_pose"}], "ana")
    plan = valid_area.plan(st, store=store)
    s = plan["summary"]
    assert s["human_named"]["would_have_qualified"] == 1 and s["kept"]["human"]["detections"] == 1
    assert s["marked_outside"] < len(gone)  # the named one, and the short run it leaves beside it
    # ... also one named between the plan and its application
    late = int(st.dets_of(big[0])[11])
    st.commit([{"action": "verdict", "dets": [late], "verdict": "bad_pose"}], "ana")
    out = valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    assert out["left_out_since_plan"] == 1
    hidden = set(st.hidden_dets().tolist())
    assert int(d[4]) not in hidden and late not in hidden
    assert (np.asarray(st.flags)[[int(d[4]), late]] == BAD_POSE).all()
    st.verify()


def test_restore_brings_back_and_never_sets_aside_again(world):
    store, st, gone, big = world
    plan = valid_area.plan(st, store=store)
    valid_area.apply(st, plan["plan"], "boss", cleared=(HALL,), backup=False, store=store)
    out = valid_area.restore(st, "boss", tracklets=[big[1]])
    st.verify()
    whole = st.dets_of(big[1], hidden=True)
    assert out["restored"] == len(whole) and len(st.dets_of(big[1])) == len(whole)
    assert st.hidden_dets().tolist() == st.dets_of(big[0], hidden=True)[:12].tolist()
    assert valid_area.meta(st)["applied"]["detections"] == 12
    valid_area.undo(st, "boss")
    again = valid_area.plan(st, store=store)
    assert again["summary"]["marked_outside"] == 12 and again["summary"]["kept"]["restored"]["detections"] == len(whole)


def test_a_serving_process_is_asked_to_let_go_while_the_state_is_written(tmp_path):
    from de2.pipeline import core
    st, dets = make_tiny(tmp_path, [(0, 0, 9)])
    root = Path(st.ws.root)
    with valid_area.released(st.ws, "boss", "valid-area") as answered:
        assert answered is None  # no server here
        assert core.rebuilding(root) and not core.is_ready(root)
    assert not core.rebuilding(root) and core.is_ready(root) and not (root / "pipeline").exists()
    (root / "pipeline").mkdir()
    (root / "pipeline" / "run.lock").write_text("{}")
    with pytest.raises(valid_area.Refused) as e:
        with valid_area.released(st.ws, "boss", "valid-area"):
            pass
    assert e.value.code == "busy" and not core.rebuilding(root)


# --------------------------------------------------------------------------- data_management's geometry
def test_real_data_management_classifies_through_the_adapter(tmp_path):
    try:
        python = _dm_python()
    except Exception:
        python = None
    if python is None or not Path(python).is_file():
        pytest.skip("data_management's interpreter is not here (a skip is not a pass)")
    store = _build("real", tmp_path / "dm")
    area = store.enforced_valid_area(HALL, "cal_hall")
    assert dm_adapter.enforces(area)
    desc = dm_adapter.materialize_valid_area(area, tmp_path / "data")
    cal = store.calibration_file(HALL, "cal_hall")
    n = 6
    kps = np.zeros((n, 17, 3), np.float32)
    kps[:, :, 0], kps[:, :, 1], kps[:, :, 2] = 640, 500, 0.9
    kps[:, 15:, 1] = 700
    inputs = {"camera_ids": np.array(["0", "1"]), "image_sizes": np.array([[1280, 960], [1280, 960]]),
              "cam": np.array([0, 0, 0, 1, 1, 1], np.int32),
              "boxes": np.tile(np.array([[600, 400, 680, 720]], np.float32), (n, 1)), "kps": kps,
              "ankle_ok": np.ones(n, bool), "ankle_shift": np.full(n, 6, np.float32),
              "ankle_height_m": np.float64(config.AREA_ANKLE_HEIGHT_M), "pos_index": np.array([0, 3], np.int64),
              "pos_joints": np.full((2, 17, 3), np.nan, np.float32),
              "pos_root": np.array([[1.0, 1.0, 1.0], [-50.0, -50.0, 1.0]], np.float32)}
    out = store.classify_detections(Path(desc["path"]), desc["sha256"], Path(cal["path"]), inputs, tmp_path / "work")
    assert tuple(int(x) for x in str(out["geometry_version"]).split(".")) >= dm_adapter.VALID_AREA_GEOMETRY_MIN
    assert str(out["area_sha256"]) == desc["sha256"] and str(out["units"]) == "inches"
    for k in ("code", "outside_possible", "exit_edge", "aperture_fit_vertical", "ankle_sd", "ankle_sd_near",
              "ankle_code", "ankle_resolved"):
        assert len(out[k]) == n, k
    assert len(out["pos_code"]) == 2 and out["pos_source"].tolist() == [2, 2]  # located by the root
    names = {int(c): str(k) for k, c in zip(out["class_names"], out["class_codes"])}
    assert names[int(out["pos_code"][0])] in ("inside", "boundary") and out["pos_sd"][0] > 0
    assert names[int(out["pos_code"][1])] in ("outside", "behind_wall") and out["pos_sd"][1] < 0
    assert [str(k) for k in out["edge_kind"]] == ["wall", "wall", "door", "wall"]
    assert not list((tmp_path / "work").iterdir())  # the exchange files are removed
    with pytest.raises(dm_adapter.StoreError):  # another document than the pinned one is refused
        store.classify_detections(Path(desc["path"]), "0" * 64, Path(cal["path"]), inputs, tmp_path / "work")


def test_the_fake_store_has_no_geometry_of_its_own(tmp_path):
    store = _build("fake", tmp_path / "dm")
    area = store.enforced_valid_area(HALL, "cal_hall")
    desc = dm_adapter.materialize_valid_area(area, tmp_path / "data")
    with pytest.raises(dm_adapter.StoreError) as e:
        store.classify_detections(Path(desc["path"]), desc["sha256"], Path("cal.json"), {}, tmp_path / "work")
    assert e.value.code == "dm.unreachable"
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter._check_geometry("1.1.0")
    assert e.value.code == "dm.unreachable"
