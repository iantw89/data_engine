"""Work routes (de2/web/api_work.py) with TestClient on a synthetic workspace: getting ready, next / answer / skip /
undo / progress / step, stale and bad answers, what a labeler sees and may call, the admin's set-aside list.
Accounts are throwaway ones in a temporary data root; the proposers are the truth-based fakes of test_questions."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from de2 import questions
from de2.questions import Engine
from de2.state import State
from de2.web.app import STATIC, create_app
from de2.web.auth import Book
from de2.workspace import Workspace
from synthetic import make_scene
from test_questions import fake_links

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))


def known(code: str) -> bool:
    return code in CATALOG or f"{code}.other" in CATALOG


@pytest.fixture()
def rec(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler")
    scene = make_scene(seed=3, n_people=5)
    st = State.create(Workspace("syn", data / "syn"), scene.det, scene.tracklet_of, scene.tracklets, (),
                      source={"synthetic": True})
    monkeypatch.setattr(questions, "_links", fake_links(scene.truth))
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(questions, "_auto_attach", lambda st, tls, author: {"attached": [], "outcome": None})
    Engine.of(st).warm()
    return data, st, scene.truth


def client(data: Path, who: str = "boss") -> TestClient:
    c = TestClient(create_app(data), follow_redirects=False)
    r = c.post("/api/login", json={"name": who, "password": PASSWORD}, headers=POST)
    assert r.status_code == 200, r.text
    return c


def is_error(r, status, code):
    assert r.status_code == status, (r.status_code, r.text)
    assert r.json()["code"] == code and set(r.json()) == {"code", "values"}


def post(c, route, body, status=200):
    r = c.post(f"/api/r/syn/work/{route}", json=body, headers=POST)
    assert r.status_code == status, (route, r.status_code, r.text)
    return r.json()


def same_answer(truth, q):
    ref = truth.person_of_det[q["reference"]["crops"][0]["det"]]
    return {"choices": {str(c["n"]): ("in" if truth.person_of_det[c["crops"][0]["det"]] == ref else "out")
                        for c in q["candidates"]}}


def first_same(c):
    r = c.get("/api/r/syn/work/next").json()
    for _ in range(40):
        q = r["question"]
        if q["shape"] == "same":
            return q
        r = post(c, "skip", {"question": q["id"]})
    raise AssertionError("no same question")


def test_next_answer_undo_over_http(rec):
    data, st, truth = rec
    c = client(data)
    r = c.get("/api/r/syn/work/next").json()
    assert r["ready"] and r["question"] and r["progress"]["people"] >= 1
    assert r["upcoming"] is None or r["upcoming"]["id"] != r["question"]["id"]
    q = first_same(c)
    assert q["reference"]["crops"] and all(set(x) == {"det", "t", "camera"} for x in q["reference"]["crops"])
    assert q["details"]["leverage"] > 0                              # the admin sees why
    out = post(c, "answer", {"question": q["id"], "answer": same_answer(truth, q)})
    assert known(out["summary"]["code"]) and all(known(n["code"]) for n in out["notes"])
    assert out["answer"] and out["outcomes"] and "question" in out and "progress" in out
    undone = post(c, "undo", {"answer": out["answer"]})
    assert undone["summary"]["code"] == "work.summary.undone"
    is_error(c.post("/api/r/syn/work/undo", json={"answer": out["answer"]}, headers=POST), 404, "work.unknown_answer")
    st.verify()


def test_stale_and_bad_answers(rec):
    data, st, truth = rec
    c = client(data)
    q = first_same(c)
    a, b = q["candidates"][0], q["candidates"][1]
    st.say_same([x["det"] for x in a["crops"]], [x["det"] for x in b["crops"]], "boss")
    is_error(c.post("/api/r/syn/work/answer", json={"question": q["id"], "answer": {"choices": {"1": "in"}}},
                    headers=POST), 409, "work.stale")
    q = first_same(c)
    r = c.post("/api/r/syn/work/answer", json={"question": q["id"], "answer": {"choices": {"42": "in"}}}, headers=POST)
    is_error(r, 422, "work.bad_answer")
    assert r.json()["values"]["field"] == "choices"
    is_error(c.post("/api/r/syn/work/answer", json={"question": "same:x", "answer": {}}, headers=POST),
             422, "work.bad_answer")
    is_error(c.post("/api/r/syn/work/answer", json={"question": q["id"]}, headers=POST), 422, "error.invalid")


def test_skip_set_aside_and_reopen(rec):
    data, st, truth = rec
    c = client(data)
    q = c.get("/api/r/syn/work/next").json()["question"]
    nxt = post(c, "skip", {"question": q["id"]})
    assert nxt["question"] is None or nxt["question"]["id"] != q["id"]
    items = c.get("/api/r/syn/work/set-aside").json()["items"]
    assert [i["question"] for i in items] == [q["id"]] and items[0]["state"] == "skipped"
    assert post(c, "set-aside/reopen", {"id": items[0]["id"]})["reopened"] == items[0]["id"]
    assert c.get("/api/r/syn/work/set-aside").json()["items"] == []
    is_error(c.post("/api/r/syn/work/set-aside/reopen", json={"id": items[0]["id"]}, headers=POST),
             404, "work.unknown_answer")


def test_labeler_sees_no_scores_and_reaches_only_work(rec):
    data, st, truth = rec
    boss = client(data)
    assert boss.post("/api/r/syn/labeler", json={"name": "ana"}, headers=POST).status_code == 200
    ana = client(data, "ana")
    r = ana.get("/api/r/syn/work/next")
    assert r.status_code == 200
    q = r.json()["question"]
    assert "details" not in q and "leverage" not in json.dumps(q) and "why" not in json.dumps(q)
    for p in (r.json()["upcoming"],):
        assert p is None or "details" not in p
    q = first_same(ana)
    out = post(ana, "answer", {"question": q["id"], "answer": same_answer(truth, q)})
    assert "outcomes" not in out and out["statuses"]
    assert post(ana, "undo", {"answer": out["answer"]})["summary"]["code"].startswith("work.summary.undone")
    assert ana.get("/api/r/syn/work/progress").status_code == 200
    det = q["reference"]["crops"][0]["det"]
    step = ana.get(f"/api/r/syn/work/step?det={det}&by=3").json()
    tl = st.tracklet_of_det(det)
    d = list(st.dets_of(tl))
    assert step["det"] == d[min(len(d) - 1, d.index(det) + 3)]
    assert ana.get(f"/api/r/syn/work/step?det={d[0]}&by=-5").json()["first"] is True
    is_error(ana.get("/api/r/syn/work/set-aside"), 403, "auth.admin_only")
    is_error(ana.post("/api/r/syn/work/set-aside/reopen", json={"id": 1}, headers=POST), 403, "auth.admin_only")


def test_getting_ready_does_not_block(rec, monkeypatch):
    data, st, truth = rec
    Engine._by_state.pop(st, None)
    gate = threading.Event()
    monkeypatch.setattr(questions, "_warm_geometry", lambda s: gate.wait(10))
    c = client(data)
    r = c.get("/api/r/syn/work/next").json()
    assert r["ready"] is False and r["question"] is None and r["status"]["stage"] == "geometry"
    is_error(c.post("/api/r/syn/work/answer", json={"question": "object:1,2", "answer": {}}, headers=POST),
             503, "work.not_ready")
    gate.set()
    eng = Engine.of(st)
    eng._thread.join(10)
    assert eng.ready and c.get("/api/r/syn/work/next").json()["question"]


def test_work_page_and_shared_keys_exist():
    text = (STATIC / "pages" / "work.js").read_text(encoding="utf-8")
    for shape in ("same", "cut", "object", "conflict"):
        assert f"work.q.{shape}" in CATALOG and f"work.shape.{shape}" in CATALOG
    for step in ("question", "images", "answer", "undo"):
        assert f"work.coach.{step}.title" in CATALOG and f"work.coach.{step}.text" in CATALOG
    for code in ("work.summary.joined", "work.summary.out", "work.summary.cut", "work.summary.all_one",
                 "work.summary.not_person", "work.summary.person", "work.summary.person_one_camera",
                 "work.summary.kept_earlier", "work.summary.earlier_withdrawn", "work.summary.forced",
                 "work.summary.still_conflict", "work.summary.switch_resolved", "work.summary.switch_still",
                 "work.summary.split", "work.note.retried", "work.summary.unsure",
                 "work.summary.flagged", "work.summary.undone", "work.summary.undone_partly",
                 "work.note.auto", "work.note.conflict", "work.note.flags"):
        assert known(code), code
    for choice in questions.CONFLICT_CHOICES[:-1]:
        assert known(f"work.conflict.{choice}") and known(f"work.will.conflict.{choice}")
    for flag in questions.FLAGS:
        assert known(f"work.flag.{flag}")
    assert "/work/next" in text and "coach" in text and "/work/split" in text
    for key in ("crop.room", "crop.show_crop", "work.room_all", "work.lens", "person.held.assoc", "person.held.link",
                "person.held.attach", "summary.machine.assoc"):
        assert known(key), key
    for key, entry in CATALOG.items():                                # neutral Spanish: no "seguro/segura"
        assert "segur" not in entry["es"].lower(), key
        assert not key.startswith("work.") or "(s)" not in entry["en"], key   # plurals via .one / .other


def test_split_route_and_captions(rec):
    data, st, truth = rec
    c = client(data)
    tl, switch = next(iter(truth.switches.items()))
    out = post(c, "split", {"question": None, "starts": [switch]})
    assert out["summary"]["code"] == "work.summary.split" and out["answer"]
    is_error(c.post("/api/r/syn/work/split", json={"starts": [int(st.dets_of(st.tracklet_of_det(switch))[0])]},
                    headers=POST), 422, "work.bad_answer")
    r = c.get(f"/api/r/syn/dets?ids={switch},0").json()
    assert r["dets"][str(switch)]["t"] == int(st.det["t"][switch]) and r["dets"][str(switch)]["camera"].startswith("cam")
    step = c.get(f"/api/r/syn/work/step?det={switch}&by=0").json()
    assert step["tracklet"] == st.tracklet_of_det(switch)


def test_labeler_reaches_done_but_not_admin_or_publish(rec):
    data, st, truth = rec
    boss = client(data)
    assert boss.post("/api/r/syn/labeler", json={"name": "ana"}, headers=POST).status_code == 200
    ana = client(data, "ana")
    assert ana.get("/api/r/syn/done").status_code == 200
    for method, path in (("GET", "/api/r/syn/admin/reconcile"), ("POST", "/api/r/syn/admin/reconcile/plan"),
                         ("GET", "/api/r/syn/publish"), ("POST", "/api/r/syn/publish/draft")):
        r = ana.request(method, path, json={}, headers=POST)
        assert r.status_code in (403, 404) and r.json()["code"] in ("auth.admin_only", "error.not_found"), path
    det = int(st.dets_of(st.tracklets_of(st.identities(1)[0]["id"])[0])[0])
    r = ana.post("/api/r/syn/crops", json={"dets": [det], "w": 64}, headers=POST)
    assert r.status_code in (200, 404)                                 # allowed (no video in the synthetic scene)
    app_js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "user.role === 'admin' ? ['admin', 'publish']" in app_js     # the tabs are the admin's only


def test_handlers_with_an_optional_argument_are_wrapped():
    """Regression: action(..., ops.join) passed the click event as the search text ("[object PointerEvent]")."""
    import re
    for path in (STATIC / "pages").glob("*.js"):
        text = path.read_text(encoding="utf-8")
        optional = set(re.findall(r"^\s+(?:async )?(\w+)\([^)]*=[^)]*\)\s*\{", text, re.M))
        for name in optional:
            bare = re.findall(rf"(?:onclick:\s*|action\([^;]*,\s*)(?:ops\.)?{name}\s*[,)}}]", text)
            assert not bare, (path.name, name, bare)


def test_strip_and_suspects_routes(rec):
    data, st, truth = rec
    c = client(data)
    tl, switch = next(iter(truth.switches.items()))
    n = len(st.dets_of(tl))
    r = c.get(f"/api/r/syn/work/strip?tracklet={tl}&n=10").json()
    assert r["total"] == n and len(r["dets"]) == min(10, n) and r["dets"][0]["i"] == 0 and r["dets"][-1]["i"] == n - 1
    r2 = c.get(f"/api/r/syn/work/strip?tracklet={tl}&lo=3&hi=8&n=24").json()
    assert r2["consecutive"] and [d["i"] for d in r2["dets"]] == list(range(3, 9))
    s = c.get(f"/api/r/syn/work/suspects?tracklets={tl}&mode=switch").json()["items"]
    assert s[0]["tracklet"] == tl and len(s[0]["thumbs"]) >= 1
    w = c.get(f"/api/r/syn/work/suspects?tracklets={tl}&mode=wrong").json()["items"]
    assert w and w[0]["tracklet"] == tl
