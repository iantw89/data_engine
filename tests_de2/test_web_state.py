"""People, Person and Log routes (de2/web/api_state.py) on the synthetic workspace: reads, every edit and its summary,
the conflict flow, undo, role scoping. Accounts are throwaway ones in a temporary data root."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from de2.state import State
from de2.web import api_state
from de2.web.app import STATIC, create_app
from de2.web.auth import Book
from synthetic import make_workspace

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))


def known(code: str) -> bool:
    return code in CATALOG or f"{code}.other" in CATALOG


@pytest.fixture()
def rec(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler", language="es")
        book.add_user("ben", PASSWORD, "labeler")
    ws, st, truth = make_workspace(data, name="syn", n_people=8)
    return data, st, truth


def client(data: Path, who: str = "boss") -> TestClient:
    c = TestClient(create_app(data), follow_redirects=False)
    r = c.post("/api/login", json={"name": who, "password": PASSWORD}, headers=POST)
    assert r.status_code == 200, r.text
    return c


def post(c, route, body, status=200):
    r = c.post(f"/api/r/syn/{route}", json=body, headers=POST)
    assert r.status_code == status, (route, r.status_code, r.text)
    data = r.json()
    if status == 200 and "summary" in data:
        assert known(data["summary"]["code"]), data["summary"]
        for item in data.get("conflict_with", []) + data.get("retried", []):
            assert known(item["summary"]["code"]), item["summary"]
    return data


def is_error(r, status, code):
    assert r.status_code == status, (r.status_code, r.text)
    assert r.json()["code"] == code and set(r.json()) == {"code", "values"}


def two_people(st):
    ids = [i["id"] for i in st.identities(1)]
    return ids[0], ids[1]


def rep(st, identity):
    return api_state.representatives(st, identity, 1)


# --------------------------------------------------------------------------- reads
def test_people_lanes_totals_and_hidden(rec):
    data, st, _ = rec
    c = client(data)
    every = st.identities(0)
    r = c.get("/api/r/syn/people?min_clear=0").json()
    assert r["total"] == len(every) and r["hidden"] == 0
    first = r["people"][0]
    assert first["id"] == every[0]["id"] and first["n"] == every[0]["n"]          # largest first
    assert first["tracks"] and set(first["tracks"][0]) == {"k", "t0", "t1", "n_tracklets"}
    assert first["cameras"] and all(c.startswith("cam") for c in first["cameras"])
    assert 1 <= len(first["reps"]) <= api_state.LANE_REPS
    assert all(st.tracklet_of[d] in st.tracklets_of(first["id"]) for d in first["reps"])
    assert r["timeline"]["instants"] == int(st.det["t"].max()) + 1 and r["detections"] == st.n_det
    big = max(i["n_clear"] for i in every)
    r2 = c.get(f"/api/r/syn/people?min_clear={big}").json()
    assert r2["total"] == sum(i["n_clear"] >= big for i in every) and r2["hidden"] == len(every) - r2["total"]
    paged = c.get("/api/r/syn/people?min_clear=0&limit=2&offset=1").json()
    assert [p["id"] for p in paged["people"]] == [p["id"] for p in r["people"][1:3]]
    by_time = c.get("/api/r/syn/people?min_clear=0&sort=time").json()["people"]
    assert [p["t0"] for p in by_time] == sorted(p["t0"] for p in by_time)
    found = c.get(f"/api/r/syn/people?min_clear=0&q={first['id']}").json()["people"]
    assert first["id"] in [p["id"] for p in found]
    is_error(c.get("/api/r/syn/people?sort=bogus"), 422, "error.invalid")


def test_person_tracks_tracklets_and_statements(rec):
    data, st, _ = rec
    c = client(data)
    i = st.identities(0)[0]["id"]
    r = c.get(f"/api/r/syn/person/{i}?limit=3&per=4").json()
    assert r["person"]["id"] == i and r["total_tracklets"] == len(st.tracklets_of(i))
    assert len(r["tracklets"]) == min(3, r["total_tracklets"])
    for tl in r["tracklets"]:
        dets = st.dets_of(tl["id"]).tolist()
        assert 1 <= len(tl["samples"]) <= 4 and all(s["det"] in dets for s in tl["samples"])
        times = [s["t"] for s in tl["samples"]]
        assert times == sorted(times)
    assert [tr["k"] for tr in r["tracks"]] == [tr["k"] for tr in st.tracks_of(i)]
    assert len(r["bars"]) == r["total_tracklets"]
    assert any(h["source"].startswith("machine:") for h in r["held"])
    rest = c.get(f"/api/r/syn/person/{i}?offset=3&limit=200").json()["tracklets"]
    assert len(rest) == r["total_tracklets"] - len(r["tracklets"])
    assert any(s["id"] == 1 for s in r["statements"])                             # the machine rule's bulk row
    is_error(c.get("/api/r/syn/person/99999"), 404, "error.not_found")


def test_strip_dense_and_sparse(rec):
    data, st, _ = rec
    c = client(data)
    t = max(st.tracklets_of(st.identities(0)[0]["id"]), key=lambda x: len(st.dets_of(x)))
    d = st.dets_of(t).tolist()
    around = d[len(d) // 2]
    r = c.get(f"/api/r/syn/tracklet/{t}/strip?around={around}&n=10").json()
    assert r["dense"] and [x["det"] for x in r["dets"]] == d[r["first"]:r["first"] + 10] and around in [x["det"] for x in r["dets"]]
    sparse = c.get(f"/api/r/syn/tracklet/{t}/strip?n=5").json()
    assert not sparse["dense"] and sparse["dets"][0]["det"] == d[0] and sparse["dets"][-1]["det"] == d[-1]
    is_error(c.get(f"/api/r/syn/tracklet/{t}/strip?around=0"), 422, "error.invalid")
    is_error(c.get("/api/r/syn/tracklet/999999/strip"), 404, "error.not_found")


def test_candidates_suggested_first(rec, monkeypatch):
    data, st, _ = rec
    c = client(data)
    a, b = two_people(st)
    small = st.identities(0)[-1]["id"]
    monkeypatch.setattr(api_state, "suggest_links", lambda state, identity: [{"id": small, "p": 0.9}])
    r = c.get(f"/api/r/syn/person/{a}/candidates").json()
    assert [s["id"] for s in r["suggested"]] == [small] and r["suggested"][0]["p"] == 0.9
    assert a not in [p["id"] for p in r["people"]] and small not in [p["id"] for p in r["people"]]
    assert all(p["thumbs"] for p in r["people"])


# --------------------------------------------------------------------------- edits
def test_say_same_then_undo(rec):
    data, st, _ = rec
    c = client(data)
    a, b = two_people(st)
    na, nb = st.identity_summary(a)["n"], st.identity_summary(b)["n"]
    inside_a = api_state.representatives(st, a, 3)          # taken before the join: all of them show a
    one_b = rep(st, b)[0]
    r = post(c, "say-same", {"a": rep(st, a), "b": rep(st, b)})
    assert r["outcome"]["status"] == "applied"
    assert r["summary"] == {"code": "summary.joined", "values": {"kept": a, "other": b, "count": nb}}
    assert st.identity_summary(a)["n"] == na + nb
    assert st.evidence(r["outcome"]["evidence_id"])["author"] == "boss"
    again = post(c, "say-same", {"a": inside_a[:1], "b": inside_a[1:]})
    assert again["summary"]["code"] == "summary.same_noop"
    post(c, "retract", {"evidence": again["outcome"]["evidence_id"]})
    undo = post(c, "retract", {"evidence": r["outcome"]["evidence_id"]})
    assert undo["summary"]["code"] == "summary.undone" and undo["summary"]["values"]["count"] == nb
    back_b = st.identity_of(st.tracklet_of[one_b])                # ids of a split-off part are new ones
    assert st.identity_summary(a)["n"] == na and back_b != a and st.identity_summary(back_b)["n"] == nb
    assert post(c, "retract", {"evidence": r["outcome"]["evidence_id"]})["summary"]["code"] == "summary.undo_noop"
    st.verify()


def test_conflict_flow_retract_then_the_new_answer_applies(rec):
    data, st, _ = rec
    c = client(data)
    a, b = two_people(st)
    diff = post(c, "say-different", {"a": rep(st, a), "b": rep(st, b)})
    assert diff["summary"]["code"] == "summary.different_noop"                        # already two people
    same = post(c, "say-same", {"a": rep(st, a), "b": rep(st, b)})
    assert same["outcome"]["status"] == "conflict"
    assert same["outcome"]["conflict"]["kind"] == "said_different"
    assert same["summary"]["code"] == "summary.conflict.said_different"
    assert [x["id"] for x in same["conflict_with"]] == [diff["outcome"]["evidence_id"]]
    earlier = same["conflict_with"][0]
    assert earlier["author"] == "boss" and earlier["dets"] and earlier["kind"] == "different"
    assert st.identity_of(st.tracklet_of[rep(st, b)[0]]) == b                           # nothing changed
    retry = post(c, "retry", {"evidence": same["outcome"]["evidence_id"]})
    assert retry["outcome"]["status"] == "conflict"                                     # still contradicted
    undo = post(c, "retract", {"evidence": diff["outcome"]["evidence_id"]})
    assert [x["id"] for x in undo["retried"]] == [same["outcome"]["evidence_id"]]
    assert undo["retried"][0]["status"] == "applied" and undo["retried"][0]["summary"]["code"] == "summary.joined"
    assert st.identity_of(st.tracklet_of[rep(st, a)[0]]) == st.identity_of(st.tracklet_of[undo["retried"][0]["dets"][-1]])
    st.verify()


def test_conflict_repeat_with_force_for_geometry(rec):
    data, st, _ = rec
    c = client(data)
    a, b = two_people(st)
    check = lambda state, ta, tb: {"kind": "seen_apart", "detail": {"instants": 9}}  # noqa: E731
    State.register_check(check)
    same = post(c, "say-same", {"a": rep(st, a), "b": rep(st, b)})
    assert same["outcome"]["conflict"]["kind"] == "seen_apart" and same["conflict_with"] == []
    assert same["outcome"]["conflict"]["detail"] == {}                                  # no internals to the page
    forced = post(c, "retry", {"evidence": same["outcome"]["evidence_id"], "force": True})
    assert forced["outcome"]["status"] == "applied" and forced["summary"]["code"] == "summary.joined"
    assert forced["outcome"]["evidence_id"] == same["outcome"]["evidence_id"]
    st.verify()


def test_not_this_person_cut_and_same_tracklet(rec):
    data, st, _ = rec
    c = client(data)
    i = next(x["id"] for x in st.identities(0) if x["n_tracklets"] >= 3)
    tls = sorted(st.tracklets_of(i), key=lambda t: len(st.dets_of(t)))
    odd = tls[0]
    rest = [st.dets_of(t)[0] for t in tls[1:]]
    r = post(c, "say-different", {"a": st.dets_of(odd)[:3].tolist(), "b": [int(x) for x in rest], "odd": "a"})
    assert r["outcome"]["status"] == "applied" and r["summary"]["values"]["kept"] == i
    if r["summary"]["code"] == "summary.separated":
        assert st.identity_of(odd) == r["summary"]["values"]["new"]
    else:
        assert r["summary"]["code"] == "summary.separated_many" and r["summary"]["values"]["people"] >= 2
    assert st.identity_of(odd) != i
    big = tls[-1]
    d = st.dets_of(big).tolist()
    cut = post(c, "cut", {"at": d[len(d) // 2]})
    assert cut["summary"]["code"] in ("summary.separated", "summary.separated_many", "summary.cut") and cut["outcome"]["changes"]["cut"]
    assert post(c, "cut", {"at": st.dets_of(big)[0].item()})["summary"]["code"] == "summary.cut_noop"
    t = max(st.tracklets_of(st.identities(0)[0]["id"]), key=lambda x: len(st.dets_of(x)))
    dd = st.dets_of(t).tolist()
    same_tl = post(c, "say-different", {"a": dd[:2], "b": dd[-2:]})
    assert same_tl["outcome"]["conflict"] == {"kind": "same_tracklet", "evidence": [], "detail": {"tracklet": t}}
    assert same_tl["summary"]["code"] == "summary.conflict.same_tracklet"
    post(c, "retract", {"evidence": cut["outcome"]["evidence_id"]})
    st.verify()


def test_reject_det_and_tracklet(rec):
    data, st, _ = rec
    c = client(data)
    i = st.identities(0)[0]["id"]
    t = st.tracklets_of(i)[0]
    d = int(st.dets_of(t)[0])
    r = post(c, "reject", {"dets": [d], "reason": "bad_pose"})
    assert r["summary"] == {"code": "summary.reject.bad_pose", "values": {"count": 1}}
    assert post(c, "reject", {"dets": [d], "reason": "bad_pose"})["summary"]["code"] == "summary.reject_noop"
    assert post(c, "reject", {"dets": [d], "reason": "mixed"})["summary"]["code"] == "summary.reject.mixed"
    whole = post(c, "reject", {"tracklet": t, "reason": "not_object"})
    assert whole["summary"]["code"] == "summary.reject.not_object"
    assert whole["summary"]["values"]["count"] == len(st.dets_of(t)) and st.identity_of(t) is None
    post(c, "retract", {"evidence": whole["outcome"]["evidence_id"]})
    assert st.identity_of(t) is not None
    st.verify()


def test_rename(rec):
    data, st, _ = rec
    c = client(data)
    i = st.identities(0)[0]["id"]
    r = post(c, "rename", {"identity": i, "label": "  Coach   Ana "})
    assert r["label"] == "Coach Ana" and r["previous"] is None and r["summary"]["code"] == "summary.renamed"
    assert st.identity_summary(i)["label"] == "Coach Ana"
    assert st._conn.execute("SELECT label FROM identities WHERE id=?", (i,)).fetchone()[0] == "Coach Ana"
    assert c.get("/api/r/syn/people?min_clear=0").json()["people"][0]["label"] == "Coach Ana"
    assert post(c, "rename", {"identity": i, "label": ""})["summary"]["code"] == "summary.unnamed"
    assert st.identity_summary(i)["label"] is None
    post(c, "rename", {"identity": 99999, "label": "x"}, status=404)
    st.verify()


def test_edit_validation(rec):
    data, st, _ = rec
    c = client(data)
    is_error(c.post("/api/r/syn/say-same", json={"a": [], "b": [1]}, headers=POST), 422, "error.invalid")
    is_error(c.post("/api/r/syn/say-same", json={"a": [10 ** 9], "b": [1]}, headers=POST), 422, "error.invalid")
    noise = int((st.tracklet_of < 0).nonzero()[0][0])
    r = c.post("/api/r/syn/say-same", json={"a": [noise], "b": [rep(st, two_people(st)[0])[0]]}, headers=POST)
    is_error(r, 422, "error.invalid")
    assert r.json()["values"]["field"] == "a"
    is_error(c.post("/api/r/syn/reject", json={"dets": [1], "tracklet": 0, "reason": "bad_pose"}, headers=POST), 422,
             "error.invalid")
    is_error(c.post("/api/r/syn/reject", json={"dets": [1], "reason": "ugly"}, headers=POST), 422, "error.invalid")
    is_error(c.post("/api/r/syn/retract", json={"evidence": 99999}, headers=POST), 404, "error.not_found")
    is_error(c.post("/api/r/syn/retry", json={"evidence": 1}, headers=POST), 422, "error.invalid")  # not a conflict
    is_error(c.post("/api/r/syn/cut", json={"at": 1}), 403, "error.forbidden_origin")


# --------------------------------------------------------------------------- log
def test_log_rows_filters_and_undo(rec):
    data, st, _ = rec
    c = client(data)
    a, b = two_people(st)
    st.say_different(rep(st, a), rep(st, b), "ian", source="import:human", ts="2026-01-01T00:00:00+00:00")
    joined = post(c, "say-same", {"a": rep(st, a), "b": rep(st, b)})
    log = c.get("/api/r/syn/log").json()
    rows = log["entries"]
    assert [r["id"] for r in rows] == sorted((r["id"] for r in rows), reverse=True)
    assert log["total"] == len(st.log(10 ** 6)) and set(log["authors"]) >= {"boss", "ian", "import"}
    newest = rows[0]
    assert newest["id"] == joined["outcome"]["evidence_id"] and newest["status"] == "conflict" and not newest["undo"]
    imported = next(r for r in rows if r["imported"])
    assert imported["author"] == "ian" and imported["human"] and imported["dets"]
    machine = next(r for r in rows if r["id"] == 1)
    assert not machine["human"] and machine["summary"]["code"] == "summary.machine_links" and not machine["undo"]
    assert all(known(r["summary"]["code"]) for r in rows)
    assert all("payload" not in r and "result" not in r for r in rows)
    only = c.get("/api/r/syn/log?author=ian").json()
    assert only["total"] == 1 and only["entries"][0]["imported"]
    assert c.get("/api/r/syn/log?kind=same").json()["total"] == 2
    st.verify()
    # an applied human answer can be undone from the log
    r = post(c, "reject", {"dets": rep(st, a), "reason": "bad_pose"})
    row = c.get("/api/r/syn/log?limit=1").json()["entries"][0]
    assert row["id"] == r["outcome"]["evidence_id"] and row["undo"]
    post(c, "retract", {"evidence": row["id"]})
    rows = c.get("/api/r/syn/log?limit=2").json()["entries"]
    assert rows[0]["kind"] == "retract" and rows[0]["target"] == row["id"] and rows[0]["dets"] == rep(st, a)
    assert rows[1]["status"] == "retracted" and not rows[1]["undo"]


def test_progress_in_the_summary(rec):
    data, st, _ = rec
    c = client(data)
    p = c.get("/api/r/syn/summary").json()["summary"]["progress"]
    n_min = p["min_clear"]
    big = [i for i in st.identities(0) if i["n_clear"] >= n_min]
    assert p["people"] == len(big) and p["clear_in_people"] == sum(i["n_clear"] for i in big)
    assert 0 <= p["share"] <= 1 and p["conflicts"] == 0
    a, b = two_people(st)
    post(c, "say-different", {"a": rep(st, a), "b": rep(st, b)})
    post(c, "say-same", {"a": rep(st, a), "b": rep(st, b)})
    assert c.get("/api/recordings").json()["recordings"][0]["summary"]["progress"]["conflicts"] == 1


# --------------------------------------------------------------------------- roles
def test_labeler_scoping_and_no_paths(rec, tmp_path):
    data, st, _ = rec
    ana, ben, boss = client(data, "ana"), client(data, "ben"), client(data, "boss")
    is_error(ana.get("/api/r/syn/people"), 404, "recording.unknown")
    is_error(ana.post("/api/r/syn/say-same", json={"a": [0], "b": [1]}, headers=POST), 404, "recording.unknown")
    boss.post("/api/r/syn/labeler", json={"name": "ana"}, headers=POST)
    a, b = two_people(st)
    texts = []
    for path in ("people", f"person/{a}", f"person/{a}/candidates", "log", "summary",
                 f"tracklet/{st.tracklets_of(a)[0]}/strip"):
        r = ana.get(f"/api/r/syn/{path}")
        assert r.status_code == 200, (path, r.text)
        texts.append(r.text)
    r = post(ana, "say-same", {"a": rep(st, a), "b": rep(st, b)})
    texts.append(json.dumps(r))
    assert st.evidence(r["outcome"]["evidence_id"])["author"] == "ana"
    undo = post(ana, "retract", {"evidence": r["outcome"]["evidence_id"]})
    assert undo["outcome"]["status"] == "applied"
    post(ana, "rename", {"identity": a, "label": "Ana's pick"})
    for text in texts:
        assert str(tmp_path) not in text and str(tmp_path).replace("\\", "\\\\") not in text
        assert ".npz" not in text and ".sqlite3" not in text
    is_error(ben.get("/api/r/syn/people"), 404, "recording.unknown")
    is_error(ben.post("/api/r/syn/retract", json={"evidence": 1}, headers=POST), 404, "recording.unknown")
    is_error(ana.get("/api/users"), 403, "auth.admin_only")


def test_every_summary_code_has_text():
    codes = {"summary.joined", "summary.joined_many", "summary.same_noop", "summary.separated",
             "summary.separated_many", "summary.different_noop", "summary.cut", "summary.cut_noop", "summary.changed",
             "summary.reject_noop", "summary.undone", "summary.undo_noop", "summary.machine_links", "summary.renamed",
             "summary.unnamed"}
    codes |= {f"summary.reject.{r}" for r in ("not_object", "mixed", "bad_pose")}
    codes |= {f"summary.conflict.{k}" for k in ("said_different", "said_same", "seen_apart", "two_poses",
                                                 "same_tracklet")}
    assert all(known(code) for code in codes), sorted(c for c in codes if not known(c))
    for kind in ("said_different", "said_same", "seen_apart", "two_poses", "same_tracklet"):
        assert f"conflict.explain.{kind}" in CATALOG
