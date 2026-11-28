"""People and Log routes (de2/web/api_state.py) on the synthetic workspace: reads, the Log's undo through edit/undo,
role scoping, and that the old direct-edit and old read routes are gone. Accounts are throwaway ones in a temporary
data root."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from de2 import edits
from de2.web import api_state
from de2.web.app import STATIC, create_app
from de2.web.auth import Book
from synthetic import make_workspace

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))


def known(code: str) -> bool:
    return code in CATALOG or f"{code}.other" in CATALOG


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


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


def is_error(r, status, code):
    assert r.status_code == status, (r.status_code, r.text)
    assert r.json()["code"] == code and set(r.json()) == {"code", "values"}


def two_people(st):
    ids = [i["id"] for i in st.identities(1)]
    return ids[0], ids[1]


def seen(st, identity):
    return [int(st.dets_of(st.tracklets_of(identity)[0])[0])]


def same_as(st, a, b):
    return {"level": "identity", "action": "same_as", "targets": [a], "seen": seen(st, a),
            "other": {"identity": b, "seen": seen(st, b)}}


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



# --------------------------------------------------------------------------- the old path is gone
OLD_ROUTES = [("POST", "say-same"), ("POST", "say-different"), ("POST", "cut"), ("POST", "reject"),
              ("POST", "retract"), ("POST", "retry"), ("POST", "rename"), ("GET", "person/1"),
              ("GET", "person/1/candidates"), ("GET", "tracklet/1/strip"), ("GET", "work/next"), ("POST", "work/answer"),
              ("POST", "work/skip"), ("POST", "work/undo"), ("POST", "work/split"), ("POST", "work/move-out"),
              ("GET", "work/progress"), ("GET", "work/step"), ("GET", "work/strip"), ("GET", "work/suspects"),
              ("GET", "work/set-aside"), ("POST", "work/set-aside/reopen")]


def test_no_route_of_the_old_path_remains(rec):
    data, st, _ = rec
    c = client(data)
    for method, route in OLD_ROUTES:
        r = c.request(method, f"/api/r/syn/{route}", json={}, headers=POST)
        assert r.status_code in (404, 405), (route, r.status_code)
        assert r.status_code == 405 or r.json()["code"] == "error.not_found"


# --------------------------------------------------------------------------- log
def test_log_rows_filters_and_undo_through_edit_undo(rec):
    data, st, _ = rec
    c = client(data)
    a, b = two_people(st)
    answer = c.post("/api/r/syn/edit/commit", json={**same_as(st, a, b), "accept": True}, headers=POST).json()
    log = c.get("/api/r/syn/log").json()
    rows = log["entries"]
    assert [r["id"] for r in rows] == sorted((r["id"] for r in rows), reverse=True)
    assert log["total"] == len(st.log(10 ** 6)) and set(log["authors"]) >= {"boss", "import"}
    newest = rows[0]
    assert newest["answer"] == answer["answer"] and newest["undo_answer"] == answer["answer"]
    machine = next(r for r in rows if r["id"] == 1)
    assert not machine["human"] and machine["summary"]["code"] == "summary.machine_links"
    assert machine["undo_answer"] is None and "undo" not in machine
    assert all(known(r["summary"]["code"]) for r in rows)
    assert all("payload" not in r and "result" not in r for r in rows)
    assert c.get("/api/r/syn/log?kind=member").json()["total"] >= 1
    r = c.post("/api/r/syn/edit/undo", json={"answer": newest["undo_answer"]}, headers=POST)
    assert r.status_code == 200 and known(r.json()["result"]["code"])
    rows = c.get("/api/r/syn/log?limit=2").json()["entries"]
    assert rows[0]["kind"] == "undo" and rows[1]["status"] == "retracted" and rows[1]["undo_answer"] is None
    st.verify()


def test_progress_in_the_summary(rec):
    data, st, _ = rec
    c = client(data)
    p = c.get("/api/r/syn/summary").json()["summary"]["progress"]
    n_min = p["min_clear"]
    big = [i for i in st.identities(0) if i["n_clear"] >= n_min]
    assert p["people"] == len(big) and p["clear_in_people"] == sum(i["n_clear"] for i in big)
    assert 0 <= p["share"] <= 1 and "conflicts" not in p


# --------------------------------------------------------------------------- roles
def test_labeler_scoping_and_no_paths(rec, tmp_path):
    data, st, _ = rec
    ana, ben, boss = client(data, "ana"), client(data, "ben"), client(data, "boss")
    is_error(ana.get("/api/r/syn/people"), 404, "recording.unknown")
    is_error(ana.post("/api/r/syn/edit/commit", json={}, headers=POST), 404, "recording.unknown")
    boss.post("/api/r/syn/labeler", json={"name": "ana"}, headers=POST)
    a, b = two_people(st)
    texts = []
    for path in ("people", "log", "summary", f"edit/person/{a}", "prompt/next"):
        r = ana.get(f"/api/r/syn/{path}")
        assert r.status_code == 200, (path, r.text)
        texts.append(r.text)
    r = ana.post("/api/r/syn/edit/commit", json={**same_as(st, a, b), "accept": True}, headers=POST)
    assert r.status_code == 200 and st.evidence(r.json()["answer"])["author"] == "ana"
    texts.append(r.text)
    assert ana.post("/api/r/syn/edit/undo", json={"answer": r.json()["answer"]}, headers=POST).status_code == 200
    for text in texts:
        assert str(tmp_path) not in text and str(tmp_path).replace("\\", "\\\\") not in text
        assert ".npz" not in text and ".sqlite3" not in text
    is_error(ben.get("/api/r/syn/people"), 404, "recording.unknown")
    is_error(ana.get("/api/users"), 403, "auth.admin_only")


def test_every_summary_code_has_text():
    codes = {"summary.joined", "summary.joined_many", "summary.same_noop", "summary.separated",
             "summary.separated_many", "summary.different_noop", "summary.cut", "summary.cut_noop", "summary.changed",
             "summary.reject_noop", "summary.undone", "summary.undo_noop", "summary.machine_links"}
    codes |= {f"summary.reject.{r}" for r in ("not_object", "mixed", "bad_pose")}
    assert all(known(code) for code in codes), sorted(c for c in codes if not known(c))
