"""The export (docs/REDESIGN.md 17): of-interest statements and defaults, provenance and interpolation in the draft,
the identities set, the confirmation and publication against the local fake store, the real-store guard, the rollback,
and the cross-clock comparison with a reference set."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from de2 import compare_ref, config, dm_adapter, done, interest, publish
from synthetic import make_tiny
from test_geometry3d import build_scene, ident
from test_publish import fake_old_workspace


@pytest.fixture(autouse=True)
def everyone(monkeypatch):
    """Every identity exported (the scope "of interest only" is tested in test_export_scope.py)."""
    monkeypatch.setattr(config, "PUBLISH_ONLY_OF_INTEREST", False)


@pytest.fixture
def sc(tmp_path):
    s = build_scene(tmp_path)
    yield s
    s.geometry.close()


@pytest.fixture
def small_thresholds(monkeypatch):
    monkeypatch.setattr(config, "INTEREST_MIN_CLEAR", 10)
    monkeypatch.setattr(config, "INTEREST_MIN_SPAN_S", 1.0)


def _no_candidates(monkeypatch):
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    monkeypatch.setattr(done, "_known_candidates", lambda st, identity: ([], True))


# --------------------------------------------------------------------------- interpolation
def test_interpolation_fills_short_gaps_only_and_never_extrapolates():
    t = np.array([0, 1, 4, 5, 12, 13])  # gaps: 2 instants (2, 3), 6 instants (6..11)
    root = np.arange(6 * 3, dtype=float).reshape(6, 3)
    joints = np.repeat(root[:, None, :], 17, axis=1).copy()
    joints[2, 5] = np.nan  # joint 5 unmeasured at t=4: its neighbours for the gap are t=1 and t=5
    ft, fr, fj = publish.interpolate_gaps(t, root, joints, max_gap=5)
    assert ft.tolist() == [2, 3]  # the 6-instant gap stays absent; nothing before 0 or after 13
    w = np.array([1 / 3, 2 / 3])[:, None]
    assert np.allclose(fr, (1 - w) * root[1] + w * root[2])
    assert np.allclose(fj[:, 0], fr)
    w5 = np.array([1 / 4, 2 / 4])[:, None]  # joint 5 between its own measured neighbours t=1 and t=5
    assert np.allclose(fj[:, 5], (1 - w5) * joints[1, 5] + w5 * joints[3, 5])
    ft, _, _ = publish.interpolate_gaps(t, root, joints, max_gap=6)
    assert ft.tolist() == [2, 3, 6, 7, 8, 9, 10, 11]
    ft, _, _ = publish.interpolate_gaps(t, root, joints, max_gap=5, allowed=lambda x: x % 2 == 0)
    assert ft.tolist() == [2]  # only published instants
    assert len(publish.interpolate_gaps(np.array([3]), root[:1], joints[:1], 5)[0]) == 0


def test_a_root_less_position_is_measured_and_a_neighbour_for_its_joints_only():
    """t=2 is measured without its root (joints only); t=3, 4 have nothing. The root is interpolated only between
    measured roots (t=1 and t=5: 3 instants between); each joint between its own measured neighbours (t=2 and t=5);
    the measured root-less position itself is never filled."""
    t = np.array([0, 1, 2, 5, 6])
    root = np.array([[x, x, x] for x in t], float)
    root[2] = np.nan
    joints = np.repeat(root[:, None, :], 17, axis=1).copy()
    joints[2] = np.array([2.0, 2.0, 2.0]) + np.arange(17)[:, None]  # t=2: every joint measured, the root not
    ft, fr, fj = publish.interpolate_gaps(t, root, joints, max_gap=5)
    assert ft.tolist() == [3, 4]  # never t=2 (measured), never beyond 6
    assert np.allclose(fr[:, 0], [3, 4])  # between the measured roots at 1 and 5
    assert np.allclose(fj[:, 3, 0], [(2 / 3) * 5 + (1 / 3) * 5, (1 / 3) * 5 + (2 / 3) * 5])  # joint 3: 5 at t=2 and t=5
    ft, fr, fj = publish.interpolate_gaps(t, root, joints, max_gap=2)
    assert ft.tolist() == [3, 4] and np.isnan(fr).all()  # root gap 1..5 holds 3 instants > 2: no root
    assert np.isfinite(fj).all()  # the joints' gap 2..5 holds 2 instants: filled; the position has xyz null
    assert publish.observed(root, joints).tolist() == [True] * 5
    assert publish.observed(np.full((1, 3), np.nan), np.full((1, 17, 3), np.nan)).tolist() == [False]


def _root_less(sc, ts=(20, 21)):
    """p1's torso (shoulders, hips) unreadable in every camera at ts: its other joints are measured, its root not."""
    for t in ts:
        for n in ("p1c0", "p1c1", "p1c2"):
            sc.geometry.kp.arr[sc.dets[n][t], [5, 6, 11, 12], 2] = 0.05  # (the given keypoints, before any read)


def test_root_less_positions_are_exported_measured_with_xyz_null(sc, tmp_path, monkeypatch):
    _root_less(sc)
    i = ident(sc, "p1c0")
    p = sc.geometry.positions(i)
    k = {int(x): j for j, x in enumerate(p.t.tolist())}
    assert not p.measured[k[20]] and np.isfinite(p.joints[k[20], 0]).all()  # the premise: joints without a root
    tab = publish._positions(sc.state, sc.geometry)
    sel = (tab["identity"] == i) & np.isin(tab["t"], [20, 21])
    assert (tab["source"][sel] == publish.MEASURED).all() and np.isnan(tab["root"][sel]).all()
    assert (tab["n_views"][sel] == p.n_views[[k[20], k[21]]]).all() and (tab["n_views"][sel] == 3).all()
    fake_old_workspace(tmp_path, sc, monkeypatch)
    s = publish.build_draft(sc.state, out=tmp_path / "d", check=False, geometry=sc.geometry)
    tr = {t["track_id"]: t for t in json.loads((tmp_path / "d" / "three_d_tracks" / "tracks.json").read_text())["tracks"]}[i]
    by = {q["aligned_index"] - s["shift"]: q for q in tr["positions"]}
    for t in (20, 21):
        assert by[t]["xyz"] is None and by[t]["source"] == "measured" and by[t]["n_views"] == 3
        assert by[t]["keypoints"][0] is not None and by[t]["keypoints"][5] is None and by[t]["keypoints"][11] is None
    assert s["tracks"]["without_root"] == 2 and len(tr["positions"]) == 60
    # comparing drafts compares roots only: the root-less positions are left out, nothing fails
    cmp = publish.compare(tmp_path / "d", tmp_path / "d")
    assert cmp["positions"]["compared"] == cmp["positions"]["within_tolerance"] == s["tracks"]["positions"] - 2


def test_an_identity_with_only_root_less_3d_is_a_track_but_never_placed(sc, tmp_path, monkeypatch, small_thresholds):
    _root_less(sc, ts=range(60))  # p1 never has a root, always joints
    i = ident(sc, "p1c0")
    f = interest.facts(sc.state, i, sc.geometry)
    assert f["measured"] == 0 and f["joints_only"] == 60
    d = interest.default_of(f)
    assert d["of_interest"] is False and d["why"]["code"] == "interest.why.joints_only"
    fake_old_workspace(tmp_path, sc, monkeypatch)
    publish.build_draft(sc.state, out=tmp_path / "d", check=False, geometry=sc.geometry)
    tracks = {t["track_id"]: t for t in json.loads((tmp_path / "d" / "three_d_tracks" / "tracks.json").read_text())["tracks"]}
    assert i in tracks and all(q["xyz"] is None for q in tracks[i]["positions"])
    rows = {r["identity_id"]: r for r in json.loads((tmp_path / "d" / "identities" / "identities.json").read_text())["identities"]}
    assert rows[i]["track_id"] == i


def _gaps(sc):
    """p1 unmeasured at t 10..12 (3 instants) and 30..36 (7): every camera's detection there is a bad pose."""
    for t in list(range(10, 13)) + list(range(30, 37)):
        sc.state.reject(dets=[sc.dets[n][t] for n in ("p1c0", "p1c1", "p1c2")], reason="bad_pose", author="ana")


def test_positions_carry_source_and_n_views(sc):
    _gaps(sc)
    tab = publish._positions(sc.state, sc.geometry)
    i = ident(sc, "p1c0")
    sel = tab["identity"] == i
    t, src, nv = tab["t"][sel], tab["source"][sel], tab["n_views"][sel]
    interp = sorted(t[src == publish.INTERPOLATED].tolist())
    assert interp == [10, 11, 12]
    assert not set(range(30, 37)) & set(t.tolist())  # the long gap stays absent
    assert (nv[src == publish.INTERPOLATED] == 0).all()
    p = sc.geometry.positions(i)
    m = p.measured
    want = dict(zip(p.t[m].tolist(), p.n_views[m].tolist()))
    got = {int(a): int(b) for a, b, s in zip(t, nv, src) if s == publish.MEASURED}
    assert got == want and set(got.values()) == {3}


# --------------------------------------------------------------------------- of interest
def test_default_follows_the_rule_and_a_statement_overrides_it(sc, small_thresholds):
    st = sc.state
    eff = interest.effective(st, sc.geometry)
    p1, lone = ident(sc, "p1c0"), ident(sc, "p0c3")
    assert eff[p1]["of_interest"] and eff[p1]["source"] == "machine" and eff[p1]["why"]["code"] == "interest.why.long_3d"
    assert not eff[lone]["of_interest"] and eff[lone]["why"]["code"] == "interest.why.one_camera"
    # no statement was written for a default
    assert interest.statements(st) == []
    st.say_interest(sc.dets["p0c3"][:3], True, "boss", note="the coach")
    st.say_interest(sc.dets["p1c1"][5:7], False, "boss")
    eff = interest.effective(st, sc.geometry)
    assert eff[lone]["of_interest"] and eff[lone]["source"] == "human" and eff[lone]["statement"]["note"] == "the coach"
    assert not eff[p1]["of_interest"] and eff[p1]["default"] is True
    rows = st._conn.execute("SELECT source, kind, status FROM evidence WHERE kind='interest'").fetchall()
    assert rows == [("human", "interest", "applied")] * 2
    # the later statement wins; withdrawing it brings back the one before (else the default)
    later = st.say_interest([sc.dets["p1c2"][40]], True, "boss")
    assert interest.effective(st, sc.geometry)[p1]["of_interest"] is True
    st.retract(later.evidence_id, "boss")
    assert interest.effective(st, sc.geometry)[p1]["of_interest"] is False
    with pytest.raises(Exception):
        st.say_interest([sc.dets["p1c0"][0], sc.dets["p0c3"][0]], True, "boss")  # two people: refused (stale)


def test_a_statement_stays_with_the_detections_it_saw(sc, small_thresholds):
    st = sc.state
    p1 = ident(sc, "p1c0")
    st.say_interest([sc.dets["p1c0"][50]], False, "boss")  # seen on p1's camera-0 tracklet, late
    # a cut: p1c0's part from t 40 on becomes another tracklet; the machine links leave it with... whichever side
    st.cut(sc.dets["p1c0"][40], "boss")
    eff = interest.effective(st, sc.geometry)
    holder = st.identity_of(st.tracklet_of_det(sc.dets["p1c0"][50]))
    rest = st.identity_of(st.tracklet_of_det(sc.dets["p1c1"][0]))
    assert eff[holder]["source"] == "human" and eff[holder]["of_interest"] is False
    if rest != holder:  # the piece without a seen detection carries no statement: back to the default
        assert eff[rest]["source"] == "machine"
    assert p1 in (holder, rest)


def test_merging_people_marked_differently_says_they_disagree(sc, small_thresholds):
    st = sc.state
    a, b = ident(sc, "p0c0"), ident(sc, "p0c3")
    st.say_interest([sc.dets["p0c0"][3]], True, "boss")
    st.say_interest([sc.dets["p0c3"][3]], False, "ana")
    st.commit({"action": "belong", "a": {"tracklets": [sc.tracklets["p0c3"]], "identity": b, "seen": [sc.dets["p0c3"][3]]},
               "b": {"tracklets": [sc.tracklets["p0c0"]], "identity": a, "seen": [sc.dets["p0c0"][3]]}}, "boss",
              accept=True)
    now = st.identity_of(sc.tracklets["p0c0"])
    s = interest.resolve(st)[now]
    assert s["of_interest"] is False and s["author"] == "ana" and s["disagree"] is True


def test_identity_facts_are_kept_until_the_identity_changes(sc, small_thresholds):
    st = sc.state
    i = ident(sc, "p0c0")
    f1 = interest.facts(st, i)
    assert interest.facts(st, i) is f1  # kept
    st.reject(dets=sc.dets["p0c0"][:5], reason="bad_pose", author="ana")
    f2 = interest.facts(st, i)
    assert f2 is not f1 and f2["measured"] <= f1["measured"]
    st.derived.identity_cache("interest.facts", 10).clear()
    assert interest.facts(st, i) == f2  # equals a fresh computation


def test_every_row_shares_one_floor_cropped_to_the_people_of_interest(sc, small_thresholds):
    st = sc.state
    p1 = ident(sc, "p1c0")
    st.say_interest([sc.dets["p0c0"][0]], False, "boss")
    st.say_interest([sc.dets["p2c0"][0]], False, "boss")
    out = interest.listing(st)
    want = interest._floor_extent([interest.facts(st, p1)])
    assert out["floor"] == want
    rows = {r["identity"]: r for r in out["rows"]}
    ext = out["floor"]
    for r in rows.values():  # every row's cells are on the shared floor (cells outside it are not drawn)
        assert all(0 <= x < ext["nx"] and 0 <= y < ext["ny"] for x, y, _ in (r["floor"] or []))
    assert rows[p1]["floor"]


def test_the_listing_groups_the_long_tail(tmp_path, monkeypatch):
    st, _ = make_tiny(tmp_path, [(0, 0, 400)] + [(1, t, t + 2) for t in range(0, 300, 10)])
    out = interest.listing(st)
    assert out["tail"]["identities"] >= 20 and out["total"] + out["tail"]["identities"] == len(st.identities())
    tail = interest.tail(st, 0, 7)
    assert len(tail["rows"]) == 7 and tail["total"] == out["tail"]["identities"]
    assert all(not r["of_interest"] and r["why"]["code"] == "interest.why.one_camera" for r in tail["rows"])


# --------------------------------------------------------------------------- the draft
def _calibrated(sc, tmp_path, monkeypatch):
    """A calibration file named in source.json, which the scene's Geometry says it used."""
    from de2 import recalibrate
    old = tmp_path / "old"
    if not old.is_dir():
        fake_old_workspace(tmp_path, sc, monkeypatch)
    cal = tmp_path / "v12_static_S9all.json"
    cal.write_text(json.dumps({"cameras": {}, "convention": "test"}))
    src = sc.state.ws.source()
    # the recording names a data_management version (import / migration), its local copy verified by sha256
    src["calibration"] = {**recalibrate.describe(cal), "version": "v12_static_S9all", "dataset": "geo"}
    sc.state.ws.source_json.write_text(json.dumps(src))
    sc.geometry.calibration = dict(src["calibration"])
    return old, src["calibration"]["sha256"]


def test_the_draft_carries_provenance_identities_and_the_calibration(sc, tmp_path, monkeypatch, small_thresholds):
    st = sc.state
    _, sha = _calibrated(sc, tmp_path, monkeypatch)
    _gaps(sc)
    # a human statement joins p0c3 to p0: its detections and p0c0's become human-reviewed
    a, b = ident(sc, "p0c0"), ident(sc, "p0c3")
    st.commit({"action": "belong", "a": {"tracklets": [sc.tracklets["p0c3"]], "identity": b, "seen": [sc.dets["p0c3"][3]]},
               "b": {"tracklets": [sc.tracklets["p0c0"]], "identity": a, "seen": [sc.dets["p0c0"][3]]}}, "boss",
              accept=True)
    s = publish.build_draft(st, out=tmp_path / "d", check=False, geometry=sc.geometry)
    out = tmp_path / "d"
    assert s["tag"] == "de2_geo_v1" and s["order"] == list(publish.KINDS)
    tracks = json.loads((out / "three_d_tracks" / "tracks.json").read_text())
    assert tracks["calibration"]["sha256"] == sha == sc.geometry.calibration["sha256"]
    assert tracks["calibration"]["version"] == "v12_static_S9all"
    p1 = {t["track_id"]: t for t in tracks["tracks"]}[ident(sc, "p1c0")]
    by = {p["aligned_index"] - s["shift"]: p for p in p1["positions"]}
    assert [k for k, p in sorted(by.items()) if p["source"] == "interpolated"] == [10, 11, 12]
    assert all(by[k]["n_views"] == 0 for k in (10, 11, 12)) and by[0]["n_views"] == 3 and by[0]["source"] == "measured"
    assert not set(range(30, 37)) & set(by)
    assert s["tracks"]["interpolated"] == 3 and p1["of_interest"] is True and p1["interest_note"].startswith("machine")
    # 2D: the human-reviewed detections name the human provenance, the others take the file's machine default
    cam3 = json.loads((out / "two_d_tracklets" / "cameras" / "cam3.json").read_text())
    assert {d.get("tracklet_provenance") for f in cam3["frames"] for d in f["detections"]} == {publish.HUMAN_PROVENANCE}
    cam1 = json.loads((out / "two_d_tracklets" / "cameras" / "cam1.json").read_text())
    p1_rows = [d for f in cam1["frames"] for d in f["detections"] if f["frame"] // 3 >= 0]
    assert any("tracklet_provenance" not in d for d in p1_rows)
    spec = json.loads((out / "draft.json").read_text())
    assert spec["provenances"][publish.HUMAN_PROVENANCE]["kind"] == "human"
    assert publish.HUMAN_REVIEWED in spec["provenances"][publish.HUMAN_PROVENANCE]["description"]
    assert spec["dependencies"]["identities"][:2] == [spec["names"]["two_d_tracklets"], spec["names"]["three_d_tracks"]]
    assert spec["basis"] == publish.basis_now(st)
    assert s["digest"] == publish.draft_digest(out)


# --------------------------------------------------------------------------- confirmation and publication
def _draft_in_workspace(sc, tmp_path, monkeypatch, store=None):
    _calibrated(sc, tmp_path, monkeypatch)
    if store is not None:  # data_management holds the version the recording names (not active for the dataset yet)
        store.register_calibration("geo", tmp_path / "v12_static_S9all.json", "v12_static_S9all", {"by": "test"})
    s = publish.build_draft(sc.state, check=False, geometry=sc.geometry, store=store)
    summary = json.loads((sc.state.ws.root / "drafts" / s["tag"] / "summary.json").read_text())
    summary["check"] = {"ok": True, "error_count": 0}  # (the real check runs data_management: test_publish)
    (sc.state.ws.root / "drafts" / s["tag"] / "summary.json").write_text(json.dumps(summary))
    return s


OK_CHECK = lambda d: {"ok": True, "error_count": 0}  # noqa: E731


def test_publication_is_refused_while_blocked_stale_or_unconfirmed(sc, tmp_path, monkeypatch, small_thresholds):
    _no_candidates(monkeypatch)
    st = sc.state
    store = dm_adapter.FakeStore(tmp_path / "store")
    s = _draft_in_workspace(sc, tmp_path, monkeypatch, store)
    tag = s["tag"]

    def go(**kw):
        args = dict(typed=tag, acknowledged=kw.pop("acks", ()), calibration_choice=kw.pop("cal", "recording"),
                    store=store, check=OK_CHECK)
        args.update(kw)
        return publish.confirm_publish(st, tag, "boss", **args)

    with pytest.raises(publish.Refused) as e:
        go(typed="de2_geo_v2")
    assert e.value.code == "publish.confirm_mismatch"
    # the recording's calibration is not the dataset's active one: refused until the publisher chooses
    with pytest.raises(publish.Refused) as e:
        go(cal=None)
    assert e.value.code == "publish.blocked.calibration"
    # open people of interest need an acknowledgement each
    pre = publish.preconditions(st, tag, store, "recording")
    open_ids = [x["identity"] for x in pre["acknowledge"]]
    if open_ids:
        with pytest.raises(publish.Refused) as e:
            go()
        assert e.value.code == "publish.needs_acknowledgement"
    # a statement after the draft makes it stale
    st.say_interest([sc.dets["p0c3"][0]], True, "boss")
    with pytest.raises(publish.Refused) as e:
        go(acks=open_ids)
    assert e.value.code == "publish.stale_draft" and "interest" in e.value.values["what"]
    # an unsupported store format, the real store not cleared
    monkeypatch.setattr(store, "supported", False)
    s = _draft_in_workspace(sc, tmp_path, monkeypatch, store)
    with pytest.raises(publish.Refused) as e:
        publish.confirm_publish(st, s["tag"], "boss", s["tag"], open_ids + [ident(sc, "p0c3")], "recording", store,
                                OK_CHECK)
    assert e.value.code == "publish.blocked.format"
    assert store.sets(s["dataset"]) == []  # nothing was ever written


def test_the_real_store_is_never_opened_by_tests(tmp_path, monkeypatch):
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.open_store()  # the configured store is data_management's real one
    assert e.value.code == "publish.real_store"
    with pytest.raises(dm_adapter.StoreError):
        dm_adapter.open_store(real_ok=True)  # DE2_PUBLISH_FORBID_REAL (conftest)
    with pytest.raises(dm_adapter.StoreError):
        dm_adapter.open_store(read_only=True)
    monkeypatch.delenv("DE2_PUBLISH_FORBID_REAL")
    reader = dm_adapter.open_store(read_only=True)
    assert reader.real and not reader.writable
    with pytest.raises(dm_adapter.StoreError):
        reader.publish_set("x.frame_alignment.y", "frame_alignment", "x", "", "", [], tmp_path)
    with pytest.raises(dm_adapter.StoreError):
        dm_adapter.open_store(kind="fake", root=None)
    assert dm_adapter.dataset_id("golden_20250505071549_20250505080000@refix") == "golden_20250505071549_20250505080000"


def test_a_confirmed_publication_makes_the_four_sets_and_records_it(sc, tmp_path, monkeypatch, small_thresholds):
    _no_candidates(monkeypatch)
    st = sc.state
    store = dm_adapter.FakeStore(tmp_path / "store")
    s = _draft_in_workspace(sc, tmp_path, monkeypatch, store)
    pre = publish.preconditions(st, s["tag"], store, "recording")
    acks = [x["identity"] for x in pre["acknowledge"]]
    rec = publish.confirm_publish(st, s["tag"], "boss", s["tag"], acks, "recording", store, OK_CHECK)
    names = [s["sets"][k] for k in publish.KINDS]
    assert rec["status"] == "published" and [x["name"] for x in store.sets(s["dataset"])] == sorted(names)
    assert store.validate()["ok"]
    assert store.calibration(s["dataset"]) == {"version": "v12_static_S9all", "sha256": rec["calibration"]["recording"]["sha256"],
                                               "active": True}
    ev = st.evidence(rec["evidence"])
    assert ev["kind"] == "publish" and ev["source"] == "human" and ev["author"] == "boss"
    assert ev["payload"]["sets"] == s["sets"] and ev["payload"]["digest"] == s["digest"]
    assert json.loads((st.ws.root / "drafts" / s["tag"] / "publish.json").read_text())["status"] == "published"
    with pytest.raises(Exception):
        st.retract(rec["evidence"], "boss")  # no undo
    # the next draft is the next version and supersedes this one (never anything else)
    s2 = publish.build_draft(st, check=False, geometry=sc.geometry, store=store)
    assert s2["tag"] == "de2_geo_v2" and sorted(s2["supersedes"]) == sorted(names)
    # the published draft can never be published again
    with pytest.raises(publish.Refused) as e:
        publish.confirm_publish(st, s["tag"], "boss", s["tag"], acks, "recording", store, OK_CHECK)
    assert e.value.code == "publish.stale_draft"


def test_an_open_person_of_interest_needs_its_own_acknowledgement(sc, tmp_path, monkeypatch, small_thresholds):
    st = sc.state
    p1, lone = ident(sc, "p1c0"), ident(sc, "p0c3")
    undecided = [{"identity": lone, "p": 0.6, "n_clear": 30, "kind": "link"}]
    monkeypatch.setattr(done, "_candidates", lambda s, i: undecided if i == p1 else [])
    monkeypatch.setattr(done, "_known_candidates", lambda s, i: (undecided if i == p1 else [], True))
    store = dm_adapter.FakeStore(tmp_path / "store")
    s = _draft_in_workspace(sc, tmp_path, monkeypatch, store)
    pre = publish.preconditions(st, s["tag"], store, "recording")
    assert [x["identity"] for x in pre["acknowledge"]] == [p1] and pre["blocked"] == []
    with pytest.raises(publish.Refused) as e:
        publish.confirm_publish(st, s["tag"], "boss", s["tag"], [], "recording", store, OK_CHECK)
    assert e.value.code == "publish.needs_acknowledgement" and e.value.values["identities"] == [p1]
    # marked not of interest instead, it would not hold anything back (an open person not of interest is exported)
    assert publish.open_of_interest(st, {p1: {"of_interest": False}}) == []
    rec = publish.confirm_publish(st, s["tag"], "boss", s["tag"], [p1], "recording", store, OK_CHECK)
    assert rec["acknowledged"] == [p1] and st.evidence(rec["evidence"])["payload"]["acknowledged"] == [p1]


def test_a_failure_part_way_removes_only_the_sets_just_made(sc, tmp_path, monkeypatch, small_thresholds):
    _no_candidates(monkeypatch)
    st = sc.state
    store = dm_adapter.FakeStore(tmp_path / "store")
    # an earlier set of the dataset that must survive the rollback
    other = tmp_path / "other"
    (other).mkdir()
    (other / "alignment.json").write_text("{}")
    store.publish_set("geo.frame_alignment.cvat_identity", "frame_alignment", "geo", "", "x", [], other)
    s = _draft_in_workspace(sc, tmp_path, monkeypatch, store)
    store.fail_on = {s["sets"]["identities"]}
    pre = publish.preconditions(st, s["tag"], store, "recording")
    with pytest.raises(publish.Refused) as e:
        publish.confirm_publish(st, s["tag"], "boss", s["tag"], [x["identity"] for x in pre["acknowledge"]],
                                "recording", store, OK_CHECK)
    assert e.value.code == "publish.store_failed"
    assert [x["name"] for x in store.sets("geo")] == ["geo.frame_alignment.cvat_identity"]
    assert store.calibration("geo") is None  # nothing activated
    assert json.loads((st.ws.root / "drafts" / s["tag"] / "publish.json").read_text())["status"] == "failed"
    assert not st._conn.execute("SELECT 1 FROM evidence WHERE kind='publish'").fetchall()


# --------------------------------------------------------------------------- comparison across clocks
def test_cross_clock_comparison_matches_through_native_frames_and_boxes(sc, tmp_path, monkeypatch):
    fake_old_workspace(tmp_path, sc, monkeypatch)
    publish.build_draft(sc.state, out=tmp_path / "d", check=False, geometry=sc.geometry)
    d = tmp_path / "d"
    # a reference on ANOTHER clock: aligned = native - 100 (offset 100 per camera), tracklets renumbered (+1000),
    # boxes moved a little, one person's camera-1 tracklet given to another track
    ids = json.loads((d / "identities" / "identities.json").read_text())["identities"]
    tracks = json.loads((d / "three_d_tracks" / "tracks.json").read_text())
    two_d = {}
    for p in (d / "two_d_tracklets" / "cameras").glob("*.json"):
        data = json.loads(p.read_text())
        for f in data["frames"]:
            for det in f["detections"]:
                det["tracklet_id"] += 1000
                det["bbox"] = [v + 1.0 for v in det["bbox"]]
        two_d[data["camera"]] = data
    our_align = json.loads((d / "frame_alignment" / "alignment.json").read_text())
    ref_tracks = {"tracks": []}
    from data_engine.workers.publish_dm import AlignmentLookup
    look = AlignmentLookup(our_align, our_align["cameras"])
    for k, tr in enumerate(tracks["tracks"]):
        members = [dict(m, tracklet_id=m["tracklet_id"] + 1000) for m in tr["members"]]
        pos = []
        for p in tr.get("positions", []):
            native = int(look.frames(np.array([p["aligned_index"]]))[0, 0])
            pos.append({"aligned_index": native - 100, "xyz": p["xyz"]})
        ref_tracks["tracks"].append({"track_id": 500 + k, "members": members, "positions": pos})
    ref_align = {"cameras": our_align["cameras"], "offsets": {c: 100 for c in our_align["cameras"]}, "checkpoints": []}
    r = compare_ref.compare_sets(d, {"tracks": ref_tracks, "two_d": two_d, "alignment": ref_align})
    assert r["detections"]["matched"] == r["detections"]["draft"] == r["detections"]["reference"] > 0
    assert r["tracks"]["mapped"] == len(tracks["tracks"])
    assert all(x["share"] == 1.0 and x["in_other_identities"] == 0 for x in r["tracks"]["rows"])
    assert r["positions"]["compared"] > 0 and r["positions"]["median_in"] == 0.0
    # boxes that no longer overlap enough are not matched
    for data in two_d.values():
        for f in data["frames"]:
            for det in f["detections"]:
                det["bbox"] = [det["bbox"][0] + 5000, det["bbox"][1], det["bbox"][2] + 5000, det["bbox"][3]]
    r = compare_ref.compare_sets(d, {"tracks": ref_tracks, "two_d": two_d, "alignment": ref_align})
    assert r["detections"]["matched"] == 0 and r["tracks"]["mapped"] == 0
    assert len(ids) >= len(tracks["tracks"])


def test_match_frame_is_one_to_one_by_iou():
    a = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    b = np.array([[1, 0, 11, 10], [100, 0, 110, 10], [0, 0, 10, 10]], float)
    assert sorted(compare_ref.match_frame(a, b, 0.5)) == [(0, 2)]
