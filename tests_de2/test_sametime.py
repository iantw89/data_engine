"""de2.sametime: the same-time rule (docs/REDESIGN.md 14) on the synthetic 3D scene of test_geometry3d.

'dup' is person 1 seen again by camera 0 at the same instants 400 px away: camera 0 shows p1c0 and dup as two people
at once (a conflict pair). Everything here is the standing rule: one measurement, one cut per person, what a person's
answer holds is put to them (a purity prompt with reason same_time), accepts recorded, undo / retract, the check every
machine merge meets, rest images, the admin's plan / apply."""
from __future__ import annotations

import pytest

from de2 import config, done, edits, questions, sametime
from de2.state import EditError, NeedsAccept
from test_geometry3d import build_scene, ident

DUP = ("dup", 0, 1, 0, 59, 400.0)


@pytest.fixture
def sc(tmp_path, monkeypatch):
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    questions.Engine.background = False
    s = build_scene(tmp_path, extra=[DUP])
    yield s
    s.geometry.close()
    s.state.close()


def _join_dup(sc, checks=False):
    """A machine link that holds dup with person 1 (as an import commits them: without checks)."""
    st = sc.state
    o = st.add_machine_edges("import:assoc", [(sc.dets["dup"][0], sc.dets["p1c0"][0], 0.9)], checks=checks)
    return o


def _seen(sc, name, k=0):
    return [sc.dets[name][k]]


def test_the_measurement_is_one_pair_and_follows_flags(sc):
    st = sc.state
    _join_dup(sc)
    p1 = ident(sc, "p1c0")
    pairs = sametime.conflicts(st, p1)
    assert len(pairs) == 1 and set(pairs[0]["tracklets"]) == {sc.tracklets["p1c0"], sc.tracklets["dup"]}
    assert pairs[0]["camera"] == "cam0" and pairs[0]["instants"] >= config.APART_MIN_INSTANTS
    assert done.of_identity(st, p1)["checks"]["pure"]["suspicions"][0]["kind"] == "two_poses_inside"
    st.reject(tracklet=sc.tracklets["dup"], reason="not_object", author="ana")
    assert sametime.conflicts(st, p1) == []  # the identity cache followed the flags


def test_a_machine_link_across_a_conflict_is_withdrawn_once_with_its_measurement(sc):
    st = sc.state
    _join_dup(sc)
    p1 = ident(sc, "p1c0")
    s = sametime.status(st, p1)
    assert s["status"] == "cut" and len(s["cut"]["edges"]) == 1
    rep = sametime.enforce(st, None, author="t")
    assert len(rep["withdrawn"]) == 1
    w = rep["withdrawn"][0]
    row = st.evidence(w["evidence"])
    assert row["source"] == sametime.SOURCE and row["kind"] == "unlink"
    m = row["payload"]["context"]["same_time"]["measurement"]
    assert m["camera"] == "cam0" and len(m["example"]) == 2 and m["instants"] >= config.APART_MIN_INSTANTS
    assert ident(sc, "dup") != ident(sc, "p1c0")
    # both parts are people-sized: one comparison with its own reason
    assert w["raised"] and questions.open_suspicions(st)[0]["reason"] == "same_time"
    # idempotent: nothing more to do, nothing written
    v = st.version()
    assert sametime.enforce(st, None)["withdrawn"] == [] and st.version() == v
    st.verify()


def test_every_machine_merge_meets_the_check(sc):
    st = sc.state
    o = _join_dup(sc, checks=True)
    assert o.changes["skipped"] and o.changes["skipped"][0][3] == "two_poses"
    assert ident(sc, "dup") != ident(sc, "p1c0")


def test_retracting_the_withdrawal_rejoins_and_the_next_pass_withdraws_again(sc):
    st = sc.state
    _join_dup(sc)
    w = sametime.enforce(st, None)["withdrawn"][0]
    st.retract(w["evidence"], "admin", source="human")
    assert ident(sc, "dup") == ident(sc, "p1c0")  # re-activated: the retract does what it says
    again = sametime.enforce(st, None)["withdrawn"]  # one new row per pass while the measurement stands
    assert len(again) == 1 and again[0]["evidence"] != w["evidence"]
    assert ident(sc, "dup") != ident(sc, "p1c0")


def test_a_human_join_across_the_measurement_needs_the_accept_and_records_it(sc):
    st = sc.state
    p1, dup = ident(sc, "p1c0"), ident(sc, "dup")
    req = {"level": "identity", "action": "same_as", "targets": [dup], "seen": _seen(sc, "dup"),
           "other": {"identity": p1, "seen": _seen(sc, "p1c0")}}
    pv = edits.preview(st, req, "ana")
    geo = [x for x in pv["against"] if x["kind"] == "geometry"]
    assert len(geo) == 1 and pv["needs_accept"] and "geometry" in pv["accept"]  # ONE geometry item
    with pytest.raises(NeedsAccept):
        edits.commit(st, req, "ana")
    out = edits.commit(st, dict(req, accept=["geometry"]), "ana")
    row = st.evidence(out["answer"])
    assert row["result"]["answer"]["accepted_conflicts"]
    i = ident(sc, "dup")
    assert i == ident(sc, "p1c0")
    s = sametime.status(st, i)
    assert s["status"] == "held" and s["accepted"] == 1 and s["held"] == []  # never asked again
    assert done.of_identity(st, i)["checks"]["pure"]["suspicions"] == []
    assert not [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"]
    # undo: the join and its accept go; the machine links never held them, so nothing is left to cut
    edits.undo(st, out["answer"], "ana")
    assert ident(sc, "dup") != ident(sc, "p1c0")


def _held_by_an_old_answer(sc):
    """A person's earlier answer (the old path: as imported answers are replayed) joins dup and p1c0."""
    st = sc.state
    o = st.say_same(_seen(sc, "dup"), _seen(sc, "p1c0"), "old", source="import:human", force=True)
    assert o.status == "applied"
    return o.evidence_id


def test_an_answer_that_holds_a_conflict_is_put_to_the_person_as_a_purity_prompt(sc):
    st = sc.state
    sid = _held_by_an_old_answer(sc)
    i = ident(sc, "dup")
    s = sametime.status(st, i)
    assert s["status"] == "held" and s["held"][0]["statements"] == [sid]
    assert sametime.enforce(st, None)["withdrawn"] == []  # a human path joins the sides: the machine cuts nothing
    ps = [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"]
    assert len(ps) == 1
    p = ps[0]
    assert p["kind"] == "purity" and p["id"].startswith("purity:") and ";" in p["id"]
    assert p["targets"]["rest"]["tracklets"] and p["targets"]["measure"]["statements"] == [sid]
    assert p["sentence"]["code"] == "prompt.purity.same_time_held" and p["sentence"]["values"]["author"] == "old"
    st_ = questions.prompt_status(st, p["id"], "ana")
    assert not st_["settled"] and st_["prompt"]["subject"]["tracklets"] == p["targets"]["tracklets"]
    # "Not this person" against the other tracklet: the earlier answer stands against it (accept), then they part
    sus, other = p["targets"]["tracklets"][0], p["targets"]["rest"]["tracklets"][0]
    req = {"level": "tracklet", "action": "not_this", "targets": [sus], "seen": [p["targets"]["seen"][0]],
           "identity": i, "rest": p["targets"]["rest"]["seen"], "prompt": p["id"]}
    pv = edits.preview(st, req, "ana")
    assert [x["evidence"] for x in pv["against"] if x["kind"] == "statement"] == [sid]
    out = edits.commit(st, dict(req, accept=pv["accept"]), "ana")
    assert sid in [x["evidence"] for x in out["superseded"]]
    assert ident(sc, "dup") != ident(sc, "p1c0") and other != sus
    assert questions.prompt_status(st, p["id"], "ana")["settled"]
    # undo: the earlier answer is in force again and the prompt is open again (nothing was decided for the person)
    edits.undo(st, out["answer"], "ana")
    assert st.evidence(sid)["status"] == "applied" and not questions.prompt_status(st, p["id"], "ana")["settled"]


def test_they_are_all_on_the_prompt_is_the_join_against_geometry(sc):
    st = sc.state
    _held_by_an_old_answer(sc)
    i = ident(sc, "dup")
    p = [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"][0]
    sus = p["targets"]["tracklets"][0]
    req = {"level": "tracklet", "action": "all_this", "targets": [sus], "seen": [p["targets"]["seen"][0]],
           "identity": i, "rest": p["targets"]["rest"]["seen"], "prompt": p["id"]}
    with pytest.raises(NeedsAccept):  # the measured pair is not a sample of the rest: it meets the accept (R4)
        edits.commit(st, req, "ana")
    out = edits.commit(st, dict(req, accept=["geometry"]), "ana")
    assert st.evidence(out["answer"])["result"]["answer"]["accepted_conflicts"]
    assert questions.prompt_status(st, p["id"], "ana")["settled"]  # it stands: never asked again


def test_rest_images_measured_apart_are_left_out_and_said(sc):
    st = sc.state
    _held_by_an_old_answer(sc)
    i = ident(sc, "dup")
    # "they are all" on p1c1 with the rest = an image of dup (measured apart from p1c0, not from p1c1) and of p1c0
    req = {"level": "tracklet", "action": "all_this", "targets": [sc.tracklets["p1c0"]], "seen": _seen(sc, "p1c0"),
           "identity": i, "rest": _seen(sc, "dup") + _seen(sc, "p1c1")}
    pv = edits.preview(st, req, "ana")
    assert any(n["code"] == "edit.note.rest_apart" and n["values"]["count"] == 1 for n in pv["notes"])
    out = edits.commit(st, dict(req, accept=pv["accept"]), "ana")
    b = st.evidence(out["answer"])["payload"]["b"]["seen"]
    assert _seen(sc, "dup")[0] not in b  # no link was made to the rest image measured apart
    with pytest.raises(EditError) as e:  # every rest image apart: nothing linked, said
        edits.preview(st, dict(req, rest=_seen(sc, "dup")), "ana")
    assert e.value.code == "edit.rest_all_apart"


def test_an_undo_that_brings_a_machine_link_back_across_the_conflict_is_followed_by_the_rule(sc):
    st = sc.state
    _join_dup(sc)
    i = ident(sc, "p1c0")
    req = {"level": "tracklet", "action": "not_this", "targets": [sc.tracklets["dup"]], "seen": _seen(sc, "dup"),
           "identity": i, "rest": _seen(sc, "p1c0")}
    out = edits.commit(st, req, "ana")  # the person's not_belong cuts the machine link
    assert ident(sc, "dup") != ident(sc, "p1c0")
    back = edits.undo(st, out["answer"], "ana")  # it comes back... and the standing rule withdraws it again
    assert ident(sc, "dup") != ident(sc, "p1c0")
    assert any(n["code"] == "edit.note.same_time" for n in back["notes"])


def test_the_admin_plan_and_apply_are_the_same_pass_and_refuse_a_stale_plan(sc, tmp_path):
    st = sc.state
    _join_dup(sc)
    shown = sametime.admin_plan(st, "boss")
    assert shown["counts"] == {"cut": 1} and shown["items"][0]["comparison"] is True
    st.rename(ident(sc, "p0c0"), "x", "ana")  # something is stated after the plan was shown
    with pytest.raises(sametime.Stale):
        sametime.admin_apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "bk")
    shown = sametime.admin_plan(st, "boss")
    rep = sametime.admin_apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "bk")
    assert len(rep["withdrawn"]) == 1 and rep["comparisons"] == 1 and (tmp_path / "bk").is_dir()
    with pytest.raises(sametime.NoPlan):  # applied once: the plan is gone
        sametime.admin_apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "bk")
    assert sametime.admin_plan(st, "boss")["counts"] == {}  # idempotent
