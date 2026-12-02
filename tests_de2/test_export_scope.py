"""The export's scope "of interest only" (config.PUBLISH_ONLY_OF_INTEREST, owner 2026-12-02 "for now"): only the
identities of interest at draft time are in the four sets; the sets say so; who is of interest is part of the draft's
basis; the comparison reports a reference person who is not exported as such; a later publication of another scope
is still a newer version and says the scope differs."""
from __future__ import annotations

import json

import numpy as np
import pytest

from de2 import compare_ref, config, dm_adapter, done, interest, publish
from test_export import OK_CHECK, _no_candidates
from test_geometry3d import build_scene, ident
from test_publish import _dm_python, fake_old_workspace


@pytest.fixture
def sc(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PUBLISH_ONLY_OF_INTEREST", True)
    monkeypatch.setattr(config, "INTEREST_MIN_CLEAR", 10)
    monkeypatch.setattr(config, "INTEREST_MIN_SPAN_S", 1.0)
    s = build_scene(tmp_path)
    yield s
    s.geometry.close()


def _only_p1(sc):
    """p1 of interest (by the default), p0 and p2 marked not of interest, p0c3 one camera (not of interest)."""
    sc.state.say_interest([sc.dets["p0c0"][0]], False, "boss")
    sc.state.say_interest([sc.dets["p2c0"][0]], False, "boss")
    eff = interest.effective(sc.state, sc.geometry)
    assert [i for i, e in eff.items() if e["of_interest"]] == [ident(sc, "p1c0")]


def _read(d, rel):
    return json.loads((d / rel).read_text())


def test_only_the_people_of_interest_are_in_the_four_sets(sc, tmp_path, monkeypatch):
    st = sc.state
    fake_old_workspace(tmp_path, sc, monkeypatch)
    _only_p1(sc)
    p1 = ident(sc, "p1c0")
    s = publish.build_draft(st, out=tmp_path / "d", check=False, geometry=sc.geometry)
    d = tmp_path / "d"
    ids = _read(d, "identities/identities.json")["identities"]
    assert [r["identity_id"] for r in ids] == [p1] and ids[0]["of_interest"] is True and ids[0]["interest_note"]
    tracks = _read(d, "three_d_tracks/tracks.json")["tracks"]
    assert [t["track_id"] for t in tracks] == [p1] and tracks[0]["of_interest"] is True
    # 2D: exactly p1's detections, tracklets numbered densely per camera, members = the 2D tracklets
    p1_keys = {st.key_of_det(x) for n in ("p1c0", "p1c1", "p1c2") for x in sc.dets[n]}
    seen, tl_of_cam = set(), {}
    for p in (d / "two_d_tracklets" / "cameras").glob("*.json"):
        data = json.loads(p.read_text())
        for f in data["frames"]:
            for det in f["detections"]:
                seen.add(det["source_id"])
                tl_of_cam.setdefault(data["camera"], set()).add(det["tracklet_id"])
    assert seen == p1_keys
    assert all(v == set(range(len(v))) for v in tl_of_cam.values())
    for m in ids[0]["members"] + tracks[0]["members"]:
        assert m["tracklet_id"] in tl_of_cam[m["camera"]]
    # the sets say what is left out
    others = int(st.det["kept"].sum()) - len(p1_keys)
    assert s["scope"]["kind"] == "of_interest_only"
    assert s["scope"]["left_out"] == {"identities": len(st.identities()) - 1, "detections": others}
    assert s["scope"]["exported"] == {"identities": 1, "detections": len(p1_keys)}
    assert s["detections"]["published"] == len(p1_keys)
    spec = _read(d, "draft.json")
    assert spec["scope"]["identities"] == [p1]
    for kind in publish.KINDS:
        assert "of_interest_only" in spec["notes"][kind] and "not evidence of absence" in spec["notes"][kind]
    solve = next(r for n, r in spec["provenances"].items() if n.startswith("de2.state"))
    assert solve["reproduction"]["config"]["scope"] == "of_interest_only"
    assert "an unlabeled person in a frame is not a negative" in solve["description"]


def test_nobody_of_interest_makes_no_draft(sc, tmp_path, monkeypatch):
    fake_old_workspace(tmp_path, sc, monkeypatch)
    monkeypatch.setattr(config, "INTEREST_MIN_CLEAR", 10 ** 6)
    with pytest.raises(publish.Refused) as e:
        publish.build_draft(sc.state, out=tmp_path / "d", check=False, geometry=sc.geometry)
    assert e.value.code == "publish.nobody_of_interest" and not (tmp_path / "d").exists()


def test_a_changed_default_makes_the_draft_stale(sc, tmp_path, monkeypatch):
    """Who is of interest decides who is exported: a default whose outcome moved (here its threshold; in use, new
    answers changing a person's span) makes the draft stale although no statement and no evidence changed."""
    _no_candidates(monkeypatch)
    st = sc.state
    fake_old_workspace(tmp_path, sc, monkeypatch)
    _only_p1(sc)
    s = publish.build_draft(st, check=False, geometry=sc.geometry)
    store = dm_adapter.FakeStore(tmp_path / "store")
    before = publish.preconditions(st, s["tag"], store, "recording")
    assert not [b for b in before["blocked"] if b["code"] == "publish.stale_draft"]
    assert before["scope"]["kind"] == "of_interest_only"
    monkeypatch.setattr(config, "INTEREST_MIN_SPAN_S", 10 ** 6)  # p1's default flips to "not of interest"
    after = publish.preconditions(st, s["tag"], store, "recording")
    stale = [b for b in after["blocked"] if b["code"] == "publish.stale_draft"]
    assert stale and stale[0]["values"]["what"] == ["of_interest_set"]


def test_the_comparison_says_not_exported_for_a_person_left_out(sc, tmp_path, monkeypatch):
    st = sc.state
    fake_old_workspace(tmp_path, sc, monkeypatch)
    # the reference: the everyone draft itself on another clock (as in test_export's cross-clock test)
    monkeypatch.setattr(config, "PUBLISH_ONLY_OF_INTEREST", False)
    publish.build_draft(st, out=tmp_path / "all", check=False, geometry=sc.geometry)
    monkeypatch.setattr(config, "PUBLISH_ONLY_OF_INTEREST", True)
    full = tmp_path / "all"
    two_d = {}
    for p in (full / "two_d_tracklets" / "cameras").glob("*.json"):
        data = json.loads(p.read_text())
        for f in data["frames"]:
            for det in f["detections"]:
                det["tracklet_id"] += 1000
        two_d[data["camera"]] = data
    align = _read(full, "frame_alignment/alignment.json")
    ref_tracks = {"tracks": [{"track_id": 500 + t["track_id"], "positions": [],
                              "members": [dict(m, tracklet_id=m["tracklet_id"] + 1000) for m in t["members"]]}
                             for t in _read(full, "three_d_tracks/tracks.json")["tracks"]]}
    ref = {"tracks": ref_tracks, "two_d": two_d, "alignment": align}
    _only_p1(sc)
    publish.build_draft(st, out=tmp_path / "d", check=False, geometry=sc.geometry)
    exported = _read(tmp_path / "d", "draft.json")["scope"]["identities"]
    r = compare_ref.compare_sets(tmp_path / "d", ref, left_out=compare_ref.left_out_boxes(st, exported))
    rows = {x["reference_track"] - 500: x for x in r["tracks"]["rows"]}
    p0, p1, p2 = ident(sc, "p0c0"), ident(sc, "p1c0"), ident(sc, "p2c0")
    assert rows[p1]["status"] == "mapped" and rows[p1]["identity"] == p1 and rows[p1]["share"] == 1.0
    for who in (p0, p2):
        assert rows[who]["status"] == "not_exported" and rows[who]["not_exported_identity"] == who
    assert r["tracks"]["not_exported"] == 2 and r["tracks"]["unmatched"] == 0
    # without the left-out detections the same tracks would only look unmatched
    r = compare_ref.compare_sets(tmp_path / "d", ref)
    assert {x["status"] for x in r["tracks"]["rows"] if x["reference_track"] - 500 != p1} == {"unmatched"}


def test_a_later_publication_of_another_scope_is_a_newer_version_and_says_so(sc, tmp_path, monkeypatch):
    _no_candidates(monkeypatch)
    st = sc.state
    from de2 import recalibrate
    fake_old_workspace(tmp_path, sc, monkeypatch)
    _only_p1(sc)
    store = dm_adapter.FakeStore(tmp_path / "store")
    s = publish.build_draft(st, check=False, geometry=sc.geometry, store=store)
    summary = json.loads((st.ws.root / "drafts" / s["tag"] / "summary.json").read_text())
    summary["check"] = {"ok": True, "error_count": 0}
    (st.ws.root / "drafts" / s["tag"] / "summary.json").write_text(json.dumps(summary))
    pre = publish.preconditions(st, s["tag"], store, "recording")
    rec = publish.confirm_publish(st, s["tag"], "boss", s["tag"], [x["identity"] for x in pre["acknowledge"]],
                                  "recording", store, OK_CHECK)
    assert rec["status"] == "published"
    monkeypatch.setattr(config, "PUBLISH_ONLY_OF_INTEREST", False)
    s2 = publish.build_draft(st, check=False, geometry=sc.geometry, store=store)
    assert s2["tag"] == "de2_geo_v2" and len(s2["supersedes"]) == 4
    assert s2["scope"]["kind"] == "all" and s2["scope"]["differs_from_previous"] is True
    assert s2["scope"]["previous"] == {"tag": s["tag"], "kind": "of_interest_only"}


def test_the_listing_says_the_scope(sc):
    assert interest.listing(sc.state)["scope"] == "of_interest_only"


@pytest.mark.skipif(_dm_python() is None, reason="data_management's interpreter is not on this machine")
def test_a_scoped_draft_passes_the_store_check(sc, tmp_path, monkeypatch):
    fake_old_workspace(tmp_path, sc, monkeypatch)
    _only_p1(sc)
    publish.build_draft(sc.state, out=tmp_path / "d", check=False, geometry=sc.geometry)
    r = publish.check_draft(tmp_path / "d")
    assert r["ok"], r["errors"]
