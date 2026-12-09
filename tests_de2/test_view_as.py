"""Viewing as someone (de2/web/auth.py, web/README.md "Viewing as someone"): an admin's session carries "viewing as
<account>"; every request then behaves for that account (one resolution, auth.Auth.resolve), nothing is saved, and the
mode is the real admin's only. Throwaway accounts in a temporary data root, on the synthetic workspace."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from de2 import edits
from de2.web.app import STATIC, create_app
from de2.web.auth import COOKIE, PUBLIC, VIEW_AS_API, VIEW_ONLY_CALLS, Book, view_allows
from accounts import accounts, admins, email, login
from synthetic import make_workspace

POST = {"X-Requested-With": "de2"}


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


@pytest.fixture()
def rec(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", role="admin")
        book.add_user("chief", role="admin")
        book.add_user("ana", role="labeler", language="es")
        book.add_user("ben", role="labeler")
        book.add_user("mia", role="manager")
        book.assign("syn", "ana")
    ws, st, _ = make_workspace(data, name="syn", n_people=8)
    other = data / "other"  # another recording, ben's
    (other / "arrays").mkdir(parents=True)
    sqlite3.connect(other / "state.sqlite3").close()
    with accounts(data) as book:
        book.assign("other", "ben")
    return data, st


def client(data: Path, who: str | None = None) -> TestClient:
    c = TestClient(create_app(data, warm=False), follow_redirects=False)
    if who:
        login(c, who)
    return c


def account_id(data: Path, who: str) -> int:
    with Book(data, admins(data)) as book:
        return book.account(email(who))["id"]


def sessions_of(data: Path, who: str) -> int:
    with Book(data, admins(data)) as book:
        return book.connection.execute("SELECT COUNT(*) FROM account_sessions WHERE account_id = ?",
                                       (account_id(data, who),)).fetchone()[0]


def view_as(c: TestClient, data: Path, who: str, back: str = "/r/syn/admin"):
    r = c.post("/api/view-as", json={"id": account_id(data, who), "back": back}, headers=POST)
    assert r.status_code == 200, r.text
    assert r.json() == {"to": "/"}  # the account's landing: the Recordings page
    return r


def is_error(r, status, code):
    assert r.status_code == status, (r.status_code, r.text)
    assert r.json()["code"] == code and set(r.json()) == {"code", "values"}, r.json()


def concrete(path: str) -> str:
    return re.sub(r"\{(\w+)(:path)?\}", lambda m: {"dataset": "syn", "identity": "1", "account_id": "1"}.get(m.group(1), "x"),
                  path)


def every_route(routes, prefix=""):
    """Every APIRoute, also those of included routers (FastAPI keeps those behind an ``_IncludedRouter``)."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield prefix + route.path, route.methods
        elif hasattr(route, "original_router"):
            yield from every_route(route.original_router.routes, prefix + route.include_context.prefix)


def api_routes(app):
    for path, methods in every_route(app.routes):
        if path.startswith("/api/"):
            for method in sorted(methods - {"HEAD"}):
                yield method, concrete(path)


def same_as(st):
    a, b = [i["id"] for i in st.identities(1)][:2]
    seen = lambda i: [int(st.dets_of(st.tracklets_of(i)[0])[0])]  # noqa: E731
    return {"level": "identity", "action": "same_as", "targets": [a], "seen": seen(a),
            "other": {"identity": b, "seen": seen(b)}}


# --------------------------------------------------------------------------- only admins, judged on the real user
def test_a_non_admin_can_neither_start_nor_be_granted_anything(rec):
    data, _ = rec
    for who in ("mia", "ana"):
        c = client(data, who)
        is_error(c.post("/api/view-as", json={"id": account_id(data, "ben")}, headers=POST), 403, "auth.admin_only")
        is_error(c.get("/api/view-as/users"), 403, "auth.admin_only")
        is_error(c.post("/api/view-as/exit", headers=POST), 403, "auth.admin_only")
    # a viewing mark on a non-admin's session (however it got there) grants nothing: it ends at the next request
    mia = client(data, "mia")
    with Book(data, admins(data)) as book:
        book.set_view(mia.cookies.get(COOKIE), account_id(data, "boss"), "/")
    r = mia.get("/api/me")
    assert r.json()["user"]["role"] == "manager" and r.json()["view"] is None
    assert r.json()["view_ended"] == {"code": "view_as.ended.not_admin"} and r.headers["X-De2-Viewing"] == "-"
    is_error(mia.post("/api/accounts", json={"email": "z@example.com", "role": "labeler"}, headers=POST), 403,
             "auth.admin_only")


def test_the_viewed_role_never_reaches_the_admin_and_the_admins_never_leaks(rec):
    data, _ = rec
    boss = client(data, "boss")
    view_as(boss, data, "ana")
    me = boss.get("/api/me").json()
    assert me["user"]["name"] == "ana@example.com" and me["user"]["role"] == "labeler" and me["user"]["language"] == "es"
    assert me["view"]["name"] == "ana@example.com" and me["view"]["role"] == "labeler"
    assert me["view"]["real"] == {"name": "boss@example.com", "language": None}  # the banner's only
    is_error(boss.get("/api/accounts"), 403, "auth.admin_only")             # the admin's pages, refused as for her
    is_error(boss.get("/api/r/syn/admin/reconcile"), 403, "auth.admin_only")
    is_error(boss.get("/api/r/syn/edit/overrides"), 403, "auth.admin_only")
    assert [r["dataset"] for r in boss.get("/api/recordings").json()["recordings"]] == ["syn"]
    assert boss.get("/api/view-as/users").status_code == 200                # the banner's list: always there


# --------------------------------------------------------------------------- nothing is saved
def test_every_call_that_is_not_a_read_is_refused_while_viewing(rec):
    """Scans the app's routes: anything but a read and the few calls that store nothing (VIEW_ONLY_CALLS) is refused
    with view_as.read_only, whatever route is added later; nothing reaches the State."""
    data, st = rec
    boss = client(data, "boss")
    view_as(boss, data, "ana")
    before = len(st.log(10 ** 6))
    refused = allowed = 0
    for method, path in api_routes(boss.app):
        if PUBLIC.match(path) or VIEW_AS_API.match(path) or view_allows(method, path):
            continue
        r = boss.request(method, path, headers=POST, json={})
        is_error(r, 403, "view_as.read_only")
        assert r.json()["values"] == {"name": "ana@example.com"}
        refused += 1
    assert refused >= 30
    # what stays allowed is what stores nothing; each entry still names a route of the app
    paths = list(api_routes(boss.app))
    for methods, pattern in VIEW_ONLY_CALLS:
        assert any(m in methods and pattern.match(p) for m, p in paths), pattern.pattern
        allowed += 1
    r = boss.post("/api/r/syn/edit/preview", json=same_as(st), headers=POST)
    assert r.status_code == 200, r.text                                       # a preview works: it saves nothing
    is_error(boss.post("/api/r/syn/edit/commit", json={**same_as(st), "accept": True}, headers=POST), 403,
             "view_as.read_only")
    is_error(boss.post("/api/me", json={"language": "en"}, headers=POST), 403, "view_as.read_only")
    assert len(st.log(10 ** 6)) == before                                     # nothing recorded, under anyone
    with Book(data, admins(data)) as book:
        assert book.account(email("ana"))["language"] == "es"
    assert allowed == len(VIEW_ONLY_CALLS)


# --------------------------------------------------------------------------- what the admin sees is what she sees
READS = ["/api/me", "/api/recordings", "/api/r/syn/summary", "/api/r/syn/people?min_clear=0", "/api/r/syn/log",
         "/api/r/syn/edit/recent", "/api/r/syn/prompt/aside", "/api/r/syn/epoch", "/api/r/syn/edit/catalogue",
         "/api/r/other/summary", "/api/r/syn/admin/reconcile", "/api/accounts", "/api/r/syn/prefetch",
         "/api/r/syn/edit/overrides", "/api/guide"]


def _comparable(path: str, r) -> tuple:
    body = r.json()
    if path == "/api/me":
        body = body["user"]
    if isinstance(body, dict):
        body.pop("now", None)  # a clock
    return r.status_code, json.dumps(body, sort_keys=True)


def test_reads_are_exactly_the_viewed_persons_own(rec):
    data, st = rec
    ana = client(data, "ana")
    assert ana.post("/api/r/syn/edit/commit", json={**same_as(st), "accept": True}, headers=POST).status_code == 200
    boss = client(data, "boss")
    view_as(boss, data, "ana")
    for path in READS:
        mine, seen = ana.get(path), boss.get(path)
        assert _comparable(path, seen) == _comparable(path, mine), path
    assert boss.get("/api/r/syn/edit/recent").json()["answers"]               # her answers, listed for the admin
    is_error(boss.get("/api/r/other/summary"), 404, "recording.unknown")      # ben's recording: refused as for her
    is_error(boss.get("/api/r/other/crop?det=0"), 404, "recording.unknown")


# --------------------------------------------------------------------------- how the mode starts and ends
def test_exit_restores_the_admin_and_no_session_of_the_user_is_created(rec):
    data, _ = rec
    ana_sessions = sessions_of(data, "ana")
    boss = client(data, "boss")
    view_as(boss, data, "ana", back="/r/syn/admin")
    view_as(boss, data, "ben", back="/elsewhere")  # replaces the account viewed; no nesting; Exit keeps the first page
    assert boss.get("/api/me").json()["view"]["name"] == "ben@example.com"
    assert sessions_of(data, "ana") == ana_sessions and sessions_of(data, "ben") == 0
    assert boss.post("/api/view-as/exit", headers=POST).json() == {"to": "/r/syn/admin"}
    me = boss.get("/api/me")
    assert me.json()["user"]["role"] == "admin" and me.json()["view"] is None and me.headers["X-De2-Viewing"] == "-"
    is_error(boss.post("/api/view-as", json={"id": account_id(data, "boss")}, headers=POST), 409, "view_as.self")
    is_error(boss.post("/api/view-as", json={"id": 99999}, headers=POST), 404, "view_as.unknown")
    is_error(boss.post("/api/view-as", json={"id": "x"}, headers=POST), 422, "error.invalid")


def test_an_admin_may_view_as_another_admin_still_read_only(rec):
    data, _ = rec
    boss = client(data, "boss")
    view_as(boss, data, "chief")
    assert boss.get("/api/accounts").status_code == 200                       # the other admin's view
    is_error(boss.post("/api/accounts", json={"email": "z@example.com", "role": "labeler"}, headers=POST), 403,
             "view_as.read_only")


def test_a_removed_user_ends_the_mode_at_the_next_request(rec):
    data, _ = rec
    boss = client(data, "boss")
    view_as(boss, data, "ana")
    with Book(data, admins(data)) as book:
        book.remove(account_id(data, "ana"))
    r = boss.get("/api/recordings")
    assert r.headers["X-De2-Viewing"] == "-"                                   # the admin again, at once
    me = boss.get("/api/me").json()
    assert me["user"]["role"] == "admin" and me["view"] is None
    assert me["view_ended"] == {"code": "view_as.ended.gone"}
    assert boss.get("/api/me").json()["view_ended"] is None                    # said once


def test_the_mode_survives_a_restart_and_reaches_every_tab_and_ends_with_sign_out(rec):
    data, _ = rec
    boss = client(data, "boss")
    view_as(boss, data, "ana")
    token = boss.cookies.get(COOKIE)
    other_tab = client(data)
    other_tab.cookies.set(COOKIE, token)                                       # the same session: another tab, a restart
    r = other_tab.get("/api/r/syn/epoch")
    assert r.headers["X-De2-Viewing"] == str(account_id(data, "ana"))
    assert other_tab.get("/api/me").json()["user"]["name"] == "ana@example.com"
    assert boss.post("/api/logout", headers=POST).status_code == 200           # sign-out: allowed, ends it all
    is_error(other_tab.get("/api/me"), 401, "auth.required")


def test_the_users_list_is_for_admins_and_names_no_one_in_a_query():
    script = (STATIC / "viewas.js").read_text(encoding="utf-8")
    assert "/api/view-as/users'" in script and "?email" not in script and "?name" not in script
    assert "body: { id," in script                                             # the account by id, in the body


def test_every_string_of_the_mode_exists_in_english_and_spanish():
    catalog = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    used = set()
    for name in ("viewas.js", "app.js", "api.js"):
        used |= set(re.findall(r"""\btOwn\(\s*['"]([\w.]+)['"]""", (STATIC / name).read_text(encoding="utf-8")))
    used |= {"view_as.read_only", "view_as.ended.gone", "view_as.ended.not_admin", "view_as.self", "view_as.unknown"}
    assert len(used) >= 12
    for key in used:
        assert key in catalog and catalog[key]["en"].strip() and catalog[key]["es"].strip(), key
