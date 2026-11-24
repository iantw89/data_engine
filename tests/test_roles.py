"""Admin, validator, labeler in the web application (web/access.py, web/app.py): who reaches what, and how a
dataset moves from one person's hands to the next without anybody having to be asked."""
import pytest
from fastapi.testclient import TestClient

from webclient import PASSWORD, client_for
from data_engine.accounts import Accounts
from data_engine.config import Site
from data_engine.web import app as web_app
from data_engine.web.access import HEADER, HEADER_VALUE, NO_ACCOUNTS
from data_engine.workspace import Workspace

DATASET = "unit_20250101000000_20250101010000"
OTHER = "unit_20250202000000_20250202010000"
DECISION = {"ui": "decision", "title": "t", "question": "q?", "panels": [],
            "options": [{"value": "visible", "label": "Visible"}, {"value": "occluded", "label": "Occluded"}]}


def url(path, dataset=DATASET):
    return f"/api/datasets/{dataset}{path}"


@pytest.fixture()
def env(tmp_path):
    """Two datasets with a few questions each; an admin, a validator and two labelers; no round starts by itself."""
    site = Site({"data_root": str(tmp_path), "auto_rounds": False})
    ids = {}
    for dataset in (DATASET, OTHER):
        db = Workspace(dataset, site).db
        number = db.open_round("init")
        for name, task_type in (("question", "visibility_check"), ("second", "visibility_check"),
                                ("operator", "operator_decision"), ("conflict", "answer_conflict")):
            ids[(dataset, name)] = db.add_task(task_type, f"{name}-1", DECISION, priority=1, round_number=number)
        db.close_round(number, {})
        db.close()
    clients = {name: client_for(site, name, role) for name, role in
               (("root", "admin"), ("vera", "validator"), ("ana", "labeler"), ("luis", "labeler"))}
    yield site, clients, ids
    for client in clients.values():
        client.close()


def assign(site, dataset=DATASET, **changes):
    with Accounts(site.data_root) as book:
        return book.assign(dataset, by="root", **changes)


def stage(site, dataset=DATASET):
    with Accounts(site.data_root) as book:
        return book.assignment(dataset)["stage"]


def test_without_an_account_the_server_says_only_how_to_make_one(tmp_path):
    site = Site({"data_root": str(tmp_path)})
    client = TestClient(web_app.create_app(site), headers={HEADER: HEADER_VALUE})
    for path in ("/", "/login", "/api/datasets", "/api/me"):
        answer = client.get(path)
        assert answer.status_code == 503 and NO_ACCOUNTS in answer.text
    assert client.post("/api/login", json={"name": "a", "password": "b"}).status_code == 503
    assert client.get("/static/style.css").status_code == 200


def test_nothing_is_reached_without_signing_in(env):
    site, _clients, ids = env
    client = TestClient(web_app.create_app(site), headers={HEADER: HEADER_VALUE})
    for path in ("/api/datasets", url("/status"), url("/tasks/next"), url(f"/tasks/{ids[(DATASET, 'question')]}"),
                 url("/panel?spec=%7B%7D"), "/api/work", "/api/users", "/api/taxonomy"):
        assert client.get(path).status_code == 401, path
    assert client.post(url("/advance")).status_code == 401
    page = client.get("/d/x/tasks", follow_redirects=False)
    assert page.status_code == 303 and page.headers["location"] == "/login?next=/d/x/tasks"
    assert client.get("/login").status_code == 200 and client.get("/api/me").status_code == 401
    assert client.post("/api/login", json={"name": "ana", "password": "wrong password"}).status_code == 401
    answer = client.post("/api/login", json={"name": "ana", "password": PASSWORD})
    assert answer.status_code == 200 and "httponly" in answer.headers["set-cookie"].lower() and PASSWORD not in answer.text
    assert client.get("/api/me").json()["user"]["name"] == "ana"
    assert client.post("/api/logout").json() == {"signed_out": True} and client.get("/api/work").status_code == 401


def test_a_change_needs_the_applications_own_header(env):
    site, _clients, _ids = env
    bare = TestClient(web_app.create_app(site))
    assert bare.post("/api/login", json={"name": "root", "password": PASSWORD}).status_code == 403


def test_a_labeler_reaches_only_their_dataset_and_only_what_its_stage_offers(env):
    site, clients, ids = env
    ana, luis, root = clients["ana"], clients["luis"], clients["root"]
    question = ids[(DATASET, "question")]
    # nothing is theirs yet
    assert ana.get("/api/work").json()["datasets"] == [] and ana.get(url("/work")).status_code == 404
    assign(site, stage="people", labeler="ana", validator="vera")
    # the admin's routes stay closed: the engine, the status with its paths, the users, other datasets
    for path in ("/api/datasets", url("/status"), url("/run"), url("/unknowns"), url("/constraints"), url("/tasks"), "/api/users"):
        assert ana.get(path).status_code == 403, path
    assert ana.post(url("/advance")).status_code == 403 and ana.post("/api/users", json={}).status_code == 403
    assert ana.post(url("/assignment"), json={"stage": "check"}).status_code == 403
    assert ana.get("/d/" + DATASET, follow_redirects=False).status_code == 303, "the engine's page is the admin's"
    assert ana.get(f"/d/{DATASET}/tasks").status_code == 200 and ana.get("/").status_code == 200
    assert ana.get(url("/work", OTHER)).status_code == 404 and luis.get(url("/work")).status_code == 404
    assert luis.get(url(f"/tasks/{question}")).status_code == 404 and luis.get(url("/panel?spec=%7B%7D")).status_code == 404
    # people are built first: the questions are held (there is no index here, so nothing is offered at all)
    work = ana.get(url("/work")).json()
    assert work["stage"] == "people" and work["as"] == "labeler" and work["in_hand"] and work["types"] == []
    assert ana.get(url("/tasks/next")).json()["task"] is None
    assert ana.get(url(f"/tasks/{question}")).status_code == 404
    assert ana.post(url(f"/tasks/{question}/answer"), json={"answer": {"choice": "visible"}}).status_code == 404
    assert "phase" not in ana.get(url("/tasks/next")).json() and "phase" not in root.get(url("/tasks/next")).json()
    # then the questions the round raised - never the admin's or the validator's
    assign(site, stage="questions")
    work = ana.get(url("/work")).json()
    assert [(item["type"], item["open"]) for item in work["types"] if item["open"]] == [("visibility_check", 2)]
    offered = {item["type"] for item in work["types"]}
    assert not offered & {"operator_decision", "calibration_review", "alignment_review", "answer_conflict", "audit"}
    assert ana.get(url("/tasks/next")).json()["remaining_by_type"] == {"visibility_check": 2}
    for name in ("operator", "conflict"):
        assert ana.get(url(f"/tasks/{ids[(DATASET, name)]}")).status_code == 404
        assert ana.post(url(f"/tasks/{ids[(DATASET, name)]}/skip")).status_code == 404
    assert ana.get(url("/tasks/next?type=operator_decision")).status_code == 404
    answer = ana.post(url(f"/tasks/{question}/answer"), json={"answer": {"choice": "visible"}, "user": "somebody else"})
    assert answer.status_code == 200 and answer.json()["task"]["answered_by"] == "ana", "who is signed in, not who the page says"
    assert root.get(url(f"/tasks/{ids[(DATASET, 'operator')]}")).status_code == 200


def test_a_step_finished_moves_the_dataset_on_by_itself(env, monkeypatch):
    site, clients, ids = env
    ana, vera, root = clients["ana"], clients["vera"], clients["root"]
    assign(site, stage="questions", labeler="ana", validator="vera")
    assert ana.post(url("/done")).status_code == 409, "two questions are still open"
    assert vera.post(url("/done")).status_code == 404, "not the validator's yet"
    for name in ("question", "second"):
        assert ana.post(url(f"/tasks/{ids[(DATASET, name)]}/answer"), json={"answer": {"choice": "visible"}}).status_code == 200
    assert vera.post(url(f"/tasks/{ids[(DATASET, 'question')]}/reopen")).status_code == 404
    assert ana.post(url("/done")).json() == {"stage": "engine"}, "answers wait: the engine is next"
    assert ana.get(url("/work")).json()["types"] == [] and ana.post(url("/done")).status_code == 409
    # while it waits for the engine the labeler takes the next dataset
    assign(site, OTHER, stage="questions", labeler="ana")
    assert [item["dataset_id"] for item in ana.get("/api/work").json()["datasets"]] == [OTHER, DATASET], "the one in hand first"
    # no round starts by itself here (auto_rounds off): the dataset stays where it is
    conduct = ana.app.state.conduct
    assert conduct() == [] and stage(site) == "engine"
    # with auto_rounds the server starts the round - one at a time on the machine
    started = []
    monkeypatch.setitem(site.values, "auto_rounds", True)
    monkeypatch.setattr(web_app, "start_round", lambda workspace, dataset_id, by: started.append(dataset_id))
    assert conduct() == [f"{DATASET}: round started"] and started == [DATASET]
    # the round applied the answers and raised a new question: the dataset would go back to its labeler, but they
    # have another one in hand - it waits; once that is finished it comes back
    db = Workspace(DATASET, site).db
    db.execute("UPDATE tasks SET status = 'applied' WHERE status = 'answered'")
    new = db.add_task("visibility_check", "third-1", DECISION, priority=1, round_number=0)
    db.close()
    assert conduct() == [] and stage(site) == "engine"
    monkeypatch.setitem(site.values, "auto_rounds", False)
    for name in ("question", "second"):
        ana.post(url(f"/tasks/{ids[(OTHER, name)]}/answer", OTHER), json={"answer": {"choice": "occluded"}})
    assert ana.post(url("/done", OTHER)).json() == {"stage": "engine"}
    assert stage(site) == "questions", "finishing the other one let the server hand this one back"
    assert ana.post(url(f"/tasks/{new}/skip")).status_code == 200
    assert ana.post(url("/done")).json() == {"stage": "check"}, "nothing waits for the engine: the final check is next"
    # the validator's final check: everything a labeler does, and the adjudication questions; then back to the admin
    work = vera.get("/api/work").json()["datasets"]
    assert [item["dataset_id"] for item in work] == [DATASET] and work[0]["as"] == "validator"
    assert vera.get(url(f"/tasks/{ids[(DATASET, 'conflict')]}")).status_code == 200
    assert vera.get(url(f"/tasks/{ids[(DATASET, 'operator')]}")).status_code == 404
    assert ana.get(url(f"/tasks/{ids[(DATASET, 'question')]}")).status_code == 404, "the labeler looks, no longer works"
    assert ana.post(url("/done")).status_code == 409
    assert vera.post(url("/done")).json() == {"stage": "handover"} and stage(site) == "handover"
    assert root.get("/api/users").status_code == 200


def test_the_admin_makes_accounts_and_assignments(env):
    site, clients, _ids = env
    root = clients["root"]
    made = root.post("/api/users", json={"name": "Eva", "password": PASSWORD, "role": "labeler", "language": "es"})
    assert made.status_code == 200 and made.json()["user"]["name"] == "eva" and "password" not in made.json()["user"]
    assert root.post("/api/users", json={"name": "eva", "password": PASSWORD, "role": "labeler"}).status_code == 422
    assert root.post("/api/users/eva", json={"active": False}).json()["user"]["active"] == 0
    listed = root.get("/api/users").json()
    assert {user["name"] for user in listed["users"]} == {"root", "vera", "ana", "luis", "eva"}
    assert all("password" not in user for user in listed["users"])
    done = root.post(url("/assignment"), json={"stage": "people", "labeler": "ana", "validator": "vera"})
    assert done.status_code == 200 and done.json()["assignment"]["stage"] == "people"
    assert root.post(url("/assignment", OTHER), json={"stage": "people", "labeler": "ana"}).status_code == 422
    assert root.post(url("/assignment"), json={"labeler": None, "stage": "setup"}).json()["assignment"]["labeler"] is None
    # one's own language is one's own to change
    ana = clients["ana"]
    assert ana.post("/api/me", json={"language": "es"}).json()["user"]["language"] == "es"
    assert ana.post("/api/me", json={"language": "fr"}).status_code == 422
    assert ana.post("/api/me", json={"password": "another long password", "current": "wrong"}).status_code == 422


def test_the_people_pages_are_for_everybody_who_may_see_the_dataset_and_signals_for_the_admin(env):
    site, clients, ids = env
    ana, luis, vera, root = clients["ana"], clients["luis"], clients["vera"], clients["root"]
    assign(site, stage="questions", labeler="ana", validator="vera")
    question = ids[(DATASET, "question")]
    assert ana.post(url(f"/tasks/{question}/skip")).status_code == 200
    board = ana.get(url("/people"))
    assert board.status_code == 200 and board.json()["people"] == {"available": False} and board.json()["can_mark"]
    aside = board.json()["set_aside"]
    assert [(item["id"], item["by"]) for item in aside] == [(question, "ana")], "a skipped task is set aside, with who did it"
    assert board.json()["set_aside_mine"] == [question] and board.json()["open"] == {"visibility_check": 1}
    assert luis.get(url("/people")).status_code == 404 and vera.get(url("/people")).status_code == 404, "not theirs (yet)"
    assert ana.get(url("/people/10")).status_code == 404, "no people index in this test dataset"
    assert ana.post(url("/people/10/review"), json={"tracks": [11]}).status_code == 404
    for path in ("/help", f"/d/{DATASET}/people", f"/d/{DATASET}/people/10"):
        assert ana.get(path).status_code == 200, path
    # how each person has been answering: the admin's
    assert ana.get(url("/signals")).status_code == 403 and vera.get(url("/signals")).status_code == 403
    people = root.get(url("/signals")).json()["people"]
    assert [(who["name"], who["set_aside"], who["answered"]) for who in people] == [("ana", 1, 0)]
    # at the final check the validator sees the board, what was set aside, and may answer it
    assign(site, stage="check")
    board = vera.get(url("/people")).json()
    assert board["set_aside_mine"] == [question] and board["can_mark"]
    assert vera.post(url(f"/tasks/{question}/reopen")).status_code == 200
    assert vera.post(url(f"/tasks/{question}/answer"), json={"answer": {"choice": "visible"}}).json()["task"]["answered_by"] == "vera"
    assert not ana.get(url("/people")).json()["can_mark"], "the labeler looks, no longer marks"


def test_answers_that_wait_start_no_round_while_solving_again_would_not_pay_off(env, monkeypatch):
    """tasks/live.py: answers count at once; a round runs on the signal, or when nothing is left to ask without one."""
    site, clients, ids = env
    ana = clients["ana"]
    assign(site, stage="questions", labeler="ana", validator="vera")
    for name in ("question", "second"):
        assert ana.post(url(f"/tasks/{ids[(DATASET, name)]}/answer"), json={"answer": {"choice": "visible"}}).status_code == 200
    assert ana.post(url("/done")).json() == {"stage": "engine"}
    started = []
    monkeypatch.setitem(site.values, "auto_rounds", True)
    monkeypatch.setattr(web_app, "start_round", lambda workspace, dataset_id, by: started.append(by))
    db = Workspace(DATASET, site).db
    db.add_task("visibility_check", "fourth-1", DECISION, priority=1, round_number=0)  # something left to ask
    db.close()
    conduct = ana.app.state.conduct
    assert conduct() == [f"{DATASET}: questions"] and started == [], "nothing a solve would change: back to the labeler"
    signal = clients["root"].get(url("/live")).json()["signal"]
    assert signal["pending_answers"] == 2 and not signal["suggest"]
    db = Workspace(DATASET, site).db
    db.execute("UPDATE tasks SET status = 'answered', answer = '{\"choice\": \"visible\"}' WHERE subject = 'fourth-1'")
    db.close()
    assign(site, stage="engine")
    assert conduct() == [f"{DATASET}: round started"] and len(started) == 1, "nothing is left for the labeler without a solve"
