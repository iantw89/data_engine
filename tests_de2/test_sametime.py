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
    monkeypatch.setattr(edits.FollowUps, "background", False)  # the pass after an answer runs inline here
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
    assert st.answer_accepts()
    i = ident(sc, "dup")
    assert i == ident(sc, "p1c0")
    s = sametime.status(st, i)
    assert s["status"] == "clear" and s["accepted"] == 1 and s["held"] == []  # never asked again: it holds nothing
    assert done.of_identity(st, i)["checks"]["pure"]["suspicions"] == []
    assert not [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"]
    # undo: the join and its accept go; the machine links never held them, so nothing is left to cut
    edits.undo(st, out["answer"], "ana")
    assert ident(sc, "dup") != ident(sc, "p1c0")


def _held_by_an_old_answer(sc):
    """A person's earlier answer (the old path: as imported answers are replayed) joins dup and p1c0."""
    st = sc.state
    o = st.say_same(_seen(sc, "dup"), _seen(sc, "p1c0"), "old", source="import:human", force=True)
    assert o.status in ("applied", "noop")  # noop: already one person through machine links (an import replay)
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
           "identity": i, "rest": p["targets"]["rest"]["seen"], "card": p["targets"]["rest"]["seen"], "prompt": p["id"]}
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
           "identity": i, "rest": p["targets"]["rest"]["seen"], "card": p["targets"]["rest"]["seen"], "prompt": p["id"]}
    with pytest.raises(NeedsAccept):  # the measured pair is not a sample of the rest: it meets the accept (R4)
        edits.commit(st, req, "ana")
    out = edits.commit(st, dict(req, accept=["geometry"]), "ana")
    assert st.answer_accepts()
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
           "identity": i, "rest": _seen(sc, "p1c0"), "card": _seen(sc, "p1c0")}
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


def test_not_the_same_on_a_held_person_is_the_rules_one_cut_and_one_undo(sc):
    """14.4: the holding answer gives way, and the separation is the standing rule's one cut (the machine link), in ONE
    answer - not a per-pair cut, nothing carried along; undo restores the answer and the link."""
    st = sc.state
    _join_dup(sc)
    sid = _held_by_an_old_answer(sc)
    i = ident(sc, "dup")
    p = [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"][0]
    sus, other = p["targets"]["tracklets"][0], p["targets"]["rest"]["tracklets"][0]
    da, db = p["targets"]["measure"]["dets"]
    req = {"level": "tracklet", "action": "not_this", "targets": [sus], "seen": [da], "identity": i, "rest": [db],
           "card": [db], "prompt": p["id"]}
    pv = edits.preview(st, req, "ana")
    assert [x["evidence"] for x in pv["against"] if x["kind"] == "statement"] == [sid]
    assert pv["sentence"]["code"].startswith("edit.effect.same_time_apart") and not pv["falloff"]
    out = edits.commit(st, dict(req, accept=pv["accept"]), "ana")
    assert ident(sc, "dup") != ident(sc, "p1c0") and out["follow_up"] == [] and not out["raised"]
    link = [e for e in st.edges_of_tracklet(sc.tracklets["dup"], active=False) if e["source"] == "machine:import:assoc"]
    assert link and link[0]["cut_by"] == out["answer"]  # the machine link went IN the answer
    assert sametime.status(st, ident(sc, "dup"))["status"] == "clear"
    st.verify()
    edits.undo(st, out["answer"], "ana")
    assert st.evidence(sid)["status"] in ("applied", "noop") and ident(sc, "dup") == ident(sc, "p1c0")
    st.verify()


def test_the_accept_covers_every_overlap_between_the_two_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    monkeypatch.setattr(edits.FollowUps, "background", False)
    questions.Engine.background = False
    s = build_scene(tmp_path, extra=[DUP, ("dupb", 1, 1, 0, 59, 400.0)])
    st = s.state
    try:
        st.add_machine_edges("x", [(s.dets["dup"][0], s.dets["dupb"][0], 0.9)], checks=False)
        st.say_same([s.dets["dup"][0]], [s.dets["p1c0"][0]], "old", source="import:human", force=True)
        i = ident(s, "dup")
        assert len(sametime.conflicts(st, i)) == 2  # cam0: p1c0 / dup, cam1: p1c1 / dupb
        p = [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"][0]
        req = {"level": "tracklet", "action": "all_this", "targets": p["targets"]["tracklets"],
               "seen": [p["targets"]["seen"][0]], "identity": i, "rest": p["targets"]["rest"]["seen"], "prompt": p["id"]}
        pv = edits.preview(st, req, "ana")
        geo = [x for x in pv["against"] if x["kind"] == "geometry"][0]
        assert geo["sentence"]["code"] == "edit.geometry.two_poses_sides" and geo["sentence"]["values"]["pairs"] == 2
        edits.commit(st, dict(req, accept=["geometry"]), "ana")
        assert len(st.answer_accepts()) == 2
        assert sametime.status(st, i)["accepted"] == 2 and done.of_identity(st, i)["checks"]["pure"]["ok"]
        assert not [q for q in questions.prompt_options(st, "ana") if q.get("reason") == "same_time"]
    finally:
        s.geometry.close()
        st.close()


def test_nothing_is_pure_or_settled_while_the_pass_is_due(sc):
    st = sc.state
    _join_dup(sc)  # machine links now hold a pair; the pass has not run
    e = done.of_identity(st, ident(sc, "p1c0"), wait=False)
    assert e["pending"] and e["checks"]["pure"].get("pending") and not e["checks"]["pure"]["ok"]
    sametime.enforce(st, None)
    assert not done.of_identity(st, ident(sc, "p1c0"), wait=False)["checks"]["pure"].get("pending")


def test_negative_answer_equals_undo_then_pass_then_different_on_held_mixtures():
    """The invariant of 14.4 on the pure functions, on random mixtures: the separation of a negative answer (after
    the holding answer gave way) is exactly the pass's cut of the identity without that answer."""
    import random
    rnd = random.Random(7)
    for trial in range(200):
        n = rnd.randint(6, 18)
        nodes = list(range(n))
        side = {t: (t % 2) for t in nodes}
        links = []
        eid = 0
        for t in nodes:  # machine links mostly within a side, a few across (the bridges)
            for u in nodes:
                if u <= t or rnd.random() > 0.35:
                    continue
                if side[t] != side[u] and rnd.random() > 0.15:
                    continue
                eid += 1
                links.append((t, u, eid, "machine:x", round(rnd.uniform(0.2, 1.0), 2), None))
        pairs = []
        for t in nodes:
            for u in nodes:
                if u > t and side[t] != side[u] and rnd.random() < 0.15:
                    pairs.append({"tracklets": [t, u], "instants": rnd.randint(5, 99), "camera": "c", "heights": 2.0,
                                  "t": 0, "example": [0, 0]})
        if not pairs:
            continue
        weight = {t: rnd.randint(1, 50) for t in nodes}
        a, b = pairs[0]["tracklets"]
        holding = (a, b, 10 ** 6, "human", None, 999)  # the answer that held them, given way: not in the links
        r2 = sametime._classify(1, sorted(pairs, key=lambda p: (-p["instants"], p["tracklets"])), nodes, links, weight,
                                set())
        sep = sametime._separate(1, sorted(pairs, key=lambda p: (-p["instants"], p["tracklets"])), nodes, links,
                                 weight, [a], [b])
        assert holding not in links
        if r2["status"] != "cut":
            assert sep is None or sep["kind"] != "cut"
            continue
        assert sep["kind"] == "cut" and sep["edges"] == r2["cut"]["edges"], trial


def _strip_accept(st, answer):
    """The answer as it was recorded before accepts were (felix 1670/1671): no accepted pairs in its result."""
    import json
    with st.lock:
        res = json.loads(st._conn.execute("SELECT result FROM evidence WHERE id=?", (answer,)).fetchone()[0])
        res["answer"].pop("accepted_conflicts_z", None)
        res["answer"].pop("accepted_conflicts_n", None)
        st._conn.execute("UPDATE evidence SET result=? WHERE id=?", (json.dumps(res), answer))


def test_redo_accepts_nothing_the_answer_did_not_accept(sc):
    """docs/REDESIGN.md 14.1 / 15.1: a redo is the state as it was before the undo. An answer that recorded no accept
    across the measured pair comes back holding it, unaccepted: the pair is held and asked about, as before."""
    st = sc.state
    p1, dup = ident(sc, "p1c0"), ident(sc, "dup")
    req = {"level": "identity", "action": "same_as", "targets": [dup], "seen": _seen(sc, "dup"),
           "other": {"identity": p1, "seen": _seen(sc, "p1c0")}, "accept": ["geometry"]}
    out = edits.commit(st, req, "ana")
    _strip_accept(st, out["answer"])
    st._load()  # memory as stored
    i = ident(sc, "dup")
    before = sametime.status(st, i, cut=False)
    assert before["status"] == "held" and before["accepted"] == 0 and not st.answer_accepts()
    u = edits.undo(st, out["answer"], "ana")
    st.undo(u["answer"], "ana")  # redo
    i = ident(sc, "dup")
    assert i == ident(sc, "p1c0") and not st.answer_accepts()
    after = sametime.status(st, i, cut=False)
    assert after["status"] == "held" and after["accepted"] == 0 and after["held"]  # asked about, as before
    assert [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"]
    st.verify()


def test_redo_keeps_exactly_the_accepted_pairs(sc):
    st = sc.state
    p1, dup = ident(sc, "p1c0"), ident(sc, "dup")
    req = {"level": "identity", "action": "same_as", "targets": [dup], "seen": _seen(sc, "dup"),
           "other": {"identity": p1, "seen": _seen(sc, "p1c0")}, "accept": ["geometry"]}
    out = edits.commit(st, req, "ana")
    accepted = sorted(map(tuple, st.answer_accepts()))
    assert accepted
    u = edits.undo(st, out["answer"], "ana")
    assert not st.answer_accepts()
    st.undo(u["answer"], "ana")
    assert sorted(map(tuple, st.answer_accepts())) == accepted
    s = sametime.status(st, ident(sc, "dup"), cut=False)
    assert s["accepted"] == 1 and s["held"] == []
    st.verify()


def test_an_imported_statement_never_records_an_accept(sc):
    st = sc.state
    p1, dup = ident(sc, "p1c0"), ident(sc, "dup")
    st.commit([{"action": "belong", "a": {"seen": _seen(sc, "dup"), "tracklets": None},
                "b": {"seen": _seen(sc, "p1c0"), "tracklets": None}}], "old", accept=True, source="import:human")
    assert ident(sc, "dup") == ident(sc, "p1c0") and not st.answer_accepts()


@pytest.mark.parametrize("compare", [True, False])
def test_who_keeps_the_number_a_comparison_versus_a_move(sc, compare):
    """Decision 4's scope (docs/REDESIGN.md 15.1): a MOVE (a rest shown as the person) leaves the number and name with
    the rest; a COMPARISON of two shown things (the same-time prompt's X: `compare`) leaves them with the larger part.
    Here the larger part is the side of the selected tracklet (person 1), the rest is the one tracklet `dup`."""
    st = sc.state
    _join_dup(sc)
    sid = _held_by_an_old_answer(sc)
    i = ident(sc, "dup")
    p = [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"][0]
    da, db = p["targets"]["measure"]["dets"]
    big, small = (da, db) if st.tracklet_of_det(db) == sc.tracklets["dup"] else (db, da)
    req = {"level": "tracklet", "action": "not_this", "targets": [st.tracklet_of_det(big)], "seen": [big],
           "identity": i, "rest": [small], "card": [small], "prompt": p["id"], "give_way": [sid], "others": {}}
    if compare:
        req["compare"] = True
    pv = edits.preview(st, req, "ana")
    codes = [n["code"] for n in pv["others"]["summary"]] if pv.get("others") else []
    edits.commit(st, dict(req, accept=pv["accept"]), "ana")
    if compare:
        assert ident(sc, "p1c0") == i and ident(sc, "dup") != i  # the larger part (person 1) keeps the number
        assert not codes or codes[0] == "edit.others.summary_compare"
    else:
        assert ident(sc, "dup") == i and ident(sc, "p1c0") != i  # the rest shown as the person keeps it
    st.verify()


# --------------------------------------------------------------------------- a join across a wrong tracklet (14.5)
# The traced case (golden practice, Persona 151 + Persona 13, 2026-12-08): person X = 'p1x' (person 1 seen by camera 3,
# its own person) plus 'dup', a wrong tracklet the machine linked to it, seen by camera 0 at the same instants as
# p1c0 400 px away. Joining X to person 1 meets the same-time warning about dup / p1c0.
@pytest.fixture
def wrong(tmp_path, monkeypatch):
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    monkeypatch.setattr(edits.FollowUps, "background", False)
    questions.Engine.background = False
    s = build_scene(tmp_path, extra=[DUP, ("p1x", 3, 1, 0, 59, 0)])
    s.state.add_machine_edges("import:assoc", [(s.dets["dup"][0], s.dets["p1x"][0], 0.9)], checks=False)
    assert ident(s, "dup") == ident(s, "p1x") != ident(s, "p1c0")
    yield s
    s.geometry.close()
    s.state.close()


def _join_x(sc):
    return {"level": "identity", "action": "same_as", "targets": [ident(sc, "p1x")], "seen": _seen(sc, "p1x"),
            "other": {"identity": ident(sc, "p1c0"), "seen": _seen(sc, "p1c0")}}


def test_the_join_warning_names_the_tracklet_and_offers_taking_it_out(wrong):
    st, sc = wrong.state, wrong
    pv = edits.preview(st, _join_x(sc), "ana")
    geo = [x for x in pv["against"] if x["kind"] == "geometry"]
    assert len(geo) == 1
    g = geo[0]
    assert len(g["pairs"]) == 1
    q = g["pairs"][0]
    assert {q["a"]["tracklet"], q["b"]["tracklet"]} == {sc.tracklets["dup"], sc.tracklets["p1c0"]}
    assert q["a"]["image"]["t"] == q["b"]["image"]["t"] and q["a"]["image"]["camera"] == q["b"]["image"]["camera"]
    # dup and p1c0 are the same size, but p1c0 holds the image the person joined with: only dup can go
    off = g["take_out"]
    assert off is not None and off["clear"] and len(off["offers"]) == 1
    o = off["offers"][0]
    assert [x["tracklet"] for x in o["tracklets"]] == [sc.tracklets["dup"]] and o["dets"] == len(sc.dets["dup"])
    r = o["requests"][0]
    assert r["action"] == "not_this" and r["identity"] == ident(sc, "dup") and r["targets"] == [sc.tracklets["dup"]]
    assert o["sentence"]["values"]["identity_name"] and o["card"]


def _take_out_dup(sc, pv):
    g = [x for x in pv["against"] if x["kind"] == "geometry"][0]
    o = next(o for o in g["take_out"]["offers"] if o["tracklets"][0]["tracklet"] == sc.tracklets["dup"])
    return {"requests": o["requests"] + [_join_x(sc)]}


def test_take_out_first_leaves_exactly_the_named_tracklet_unassigned_and_joins_the_rest(wrong):
    st, sc = wrong.state, wrong
    body = _take_out_dup(sc, edits.preview(st, _join_x(sc), "ana"))
    pv = edits.preview(st, body, "ana")
    assert not [x for x in pv["against"] if x["kind"] == "geometry"]  # nothing of the conflict is left
    assert len(pv["parts"]) == 2  # the preview says both things
    out = edits.commit(st, body, "ana")
    sametime.enforce(st, None)
    assert ident(sc, "p1x") == ident(sc, "p1c0") == ident(sc, "p1c1")
    alone = st.identity_of(sc.tracklets["dup"])  # left unassigned: on its own
    assert alone != ident(sc, "p1c0") and st.tracklets_of(alone) == [sc.tracklets["dup"]]
    assert not st.answer_accepts()  # nothing was accepted: there was nothing to accept
    # undo: both go, as one answer - dup is back with p1x, and they are apart from person 1 again
    edits.undo(st, out["answer"], "ana")
    assert ident(sc, "dup") == ident(sc, "p1x") != ident(sc, "p1c0")


def test_same_anyway_holds_every_pair_the_warning_showed_and_is_never_cut(wrong):
    st, sc = wrong.state, wrong
    req = _join_x(sc)
    with pytest.raises(NeedsAccept):
        edits.commit(st, req, "ana")
    out = edits.commit(st, dict(req, accept=["geometry"]), "ana")
    i = ident(sc, "p1c0")
    members = set(st.tracklets_of(i))
    assert {sc.tracklets[x] for x in ("dup", "p1x", "p1c0", "p1c1", "p1c2")} <= members
    assert len(st.answer_accepts()) == 1
    s = sametime.status(st, i)
    assert s["status"] == "clear" and s["accepted"] == 1
    # the rule after the answer (it ran inline) and any later pass cut nothing and ask nothing
    v = st.version()
    rep = sametime.enforce(st, None)
    assert rep["withdrawn"] == [] and st.version() == v and set(st.tracklets_of(i)) == members
    assert not [p for p in questions.prompt_options(st, "ana") if p.get("reason") == "same_time"]
    assert done.of_identity(st, i)["checks"]["pure"]["ok"]
    edits.undo(st, out["answer"], "ana")
    assert ident(sc, "dup") == ident(sc, "p1x") != ident(sc, "p1c0") and not st.answer_accepts()


def test_take_out_choice_is_the_fewest_detections_covering_every_pair():
    across = [{"tracklets": [1, 10]}, {"tracklets": [2, 10]}, {"tracklets": [3, 11]}]
    got = sametime.take_out_choice(across, {1: 50, 2: 50, 3: 5, 10: 40, 11: 400})
    assert got["tracklets"] == [3, 10] and got["dets"] == 45 and got["clear"]  # next: {1, 2, 3} = 105
    tie = sametime.take_out_choice([{"tracklets": [1, 2]}], {1: 30, 2: 40})
    assert tie["tracklets"] == [1] and not tie["clear"] and tie["other"]["tracklets"] == [2]
    assert sametime.take_out_choice([{"tracklets": [1, 2]}], {1: 30, 2: 40}, fixed=[1])["tracklets"] == [2]
    assert sametime.take_out_choice([{"tracklets": [1, 2]}], {1: 3, 2: 4}, fixed=[1, 2]) is None
    # a tracklet other cameras of its own person confirm is taken out last, whatever its size (the traced case: the
    # wrong box had 201 detections, the person's own tracklet 100)
    got = sametime.take_out_choice([{"tracklets": [347, 354]}], {347: 201, 354: 100}, confirmed=[354])
    assert got["tracklets"] == [347] and got["clear"]
    got = sametime.take_out_choice([{"tracklets": [1, 2]}], {1: 30, 2: 400}, confirmed=[1, 2])
    assert got["tracklets"] == [1] and got["clear"]  # both confirmed: size decides


def test_every_join_preview_that_offers_the_take_out_sends_it_with_its_preview_and_commit():
    """Every way in behaves the same (AGENTS.md): a page that lets againstView offer the take-out ({takeOut: true})
    sends its preview AND its commit through preview.asked, so the choice is in both, and shows the buttons."""
    import re
    from pathlib import Path
    static = Path(sametime.__file__).parent / "web" / "static"
    pages = 0
    for f in sorted(static.rglob("*.js")):
        src = f.read_text(encoding="utf-8")
        calls = len(re.findall(r"againstView\([^;]*takeOut: true", src))
        if not calls:
            continue
        pages += 1
        assert re.search(r"import \{[^}]*\basked\b", src), f.name
        assert len(re.findall(r"\b(?:preview|commit)\(asked\(", src)) + src.count("st.body = asked(") >= 2 * calls, f.name
        assert "view: v" in src or "takeOutButtons(v.takeOut)" in src, f.name  # (previewButtons takes takeOut from v)
    assert pages >= 6  # people, work, editbar, identity, session, tracksplit
