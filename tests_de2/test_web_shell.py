"""The de2 web shell: sign-in, roles, error format, i18n catalog, image endpoints (docs/REDESIGN.md section 9).

Accounts are throwaway ones in a temporary data root. The real-image test runs only where the golden @refix
workspace exists; it reads that workspace and its videos and writes only under the temporary directory."""
from __future__ import annotations

import asyncio
import base64
import json
import re
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Mount

from de2 import cli
from de2.web import auth as auth_module
from de2.web.app import STATIC, create_app
from de2.web.auth import COOKIE, LABELER_API, MANAGER_API, PUBLIC
from accounts import accounts, email, login, write_settings
from de2.web.errors import CODES

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
GOLDEN = Path(r"C:\data_engine_data\golden_20250505071549_20250505080000@refix")


# --------------------------------------------------------------------------- fixtures
def make_recording(root: Path, name: str, old: Path | None = None, det: dict | None = None) -> Path:
    """A minimal de2 workspace: state.sqlite3 (empty, so it is listed), optionally source.json and det.npz."""
    ws = root / name
    (ws / "arrays").mkdir(parents=True, exist_ok=True)
    sqlite3.connect(ws / "state.sqlite3").close()
    if old is not None:
        (ws / "source.json").write_text(json.dumps({"old_workspace": str(old)}), encoding="utf-8")
    if det is not None:
        n = len(det["cam"])
        np.savez(ws / "arrays" / "det.npz", cam=np.asarray(det["cam"], np.int16), frame=np.asarray(det["frame"], np.int32),
                 idx=np.asarray(det["idx"], np.int32), t=np.full(n, -1, np.int32), gen=np.zeros(n, np.int16),
                 clear=np.ones(n, bool), kept=np.ones(n, bool), cameras=np.asarray(det["cameras"]))
    return ws


def fake_old_workspace(root: Path, frames: int = 10) -> Path:
    """An old workspace whose one camera has a detection per frame and a video that does not exist."""
    old = root / "old"
    shard = old / "detections" / "raw" / "cam0"
    shard.mkdir(parents=True)
    boxes = np.tile(np.array([[100, 100, 200, 300, 0.9]], np.float32), (frames, 1))
    keypoints = np.zeros((frames, 17, 3), np.float32)
    np.savez(shard / "000000.npz", frames=np.arange(frames), counts=np.ones(frames, np.int64), boxes=boxes, keypoints=keypoints)
    dataset = {"dataset_id": "fake_1_2", "scene": "fake", "start": "1", "end": "2", "cameras": {"cam0": {
        "camera_id": "cam0", "calibration_id": None, "width": 640, "height": 480, "fps": 10.0,
        "parts": [{"path": str(root / "missing.mp4"), "trim": 0, "count": frames}]}}}
    (old / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    return old


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", role="admin")
        book.add_user("ana", role="labeler", language="es")
        book.add_user("ben", role="labeler")
        book.add_user("mia", role="manager")
    old = fake_old_workspace(tmp_path)
    make_recording(data, "rec_a", old, {"cam": [0, 0, 0], "frame": [0, 1, 2], "idx": [0, 0, 0], "cameras": ["cam0"]})
    make_recording(data, "rec_b")
    return data


def client(root: Path, who: str | None = None, dev: bool = False, **seams) -> TestClient:
    c = TestClient(create_app(root, dev=dev, **seams), follow_redirects=False)
    if who:
        login(c, who)
    return c


def concrete(path: str) -> str:
    return (path.replace("{dataset}", "rec_a").replace("{rest:path}", "work")
            .replace("{rest}", "work").replace("{name}", "x"))


def every_route(routes, prefix=""):
    """Every APIRoute, also those of included routers (FastAPI keeps those behind an ``_IncludedRouter``)."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield prefix + route.path, route.methods
        elif hasattr(route, "original_router"):
            yield from every_route(route.original_router.routes, prefix + route.include_context.prefix)


def routes(app):
    for path, methods in every_route(app.routes):
        for method in sorted(methods - {"HEAD"}):
            yield method, concrete(path)


def is_error(r, status: int, code: str) -> None:
    assert r.status_code == status, (r.status_code, r.text)
    body = r.json()
    assert body["code"] == code and isinstance(body["values"], dict), body
    assert set(body) == {"code", "values"}


# --------------------------------------------------------------------------- sign-in
def test_every_route_requires_sign_in(root):
    c = client(root)
    checked = 0
    for method, path in routes(c.app):
        if PUBLIC.match(path):
            continue
        r = c.request(method, path, headers=POST, json={} if method == "POST" else None)
        if path.startswith("/api/"):
            is_error(r, 401, "auth.required")
        else:
            assert r.status_code == 303 and r.headers["location"].startswith("/login"), (method, path, r.status_code)
        checked += 1
    assert checked >= 10
    assert any(isinstance(route, Mount) and route.path == "/static" for route in c.app.routes)
    assert c.get("/static/app.js").status_code == 303            # the application's code: signed in only
    assert c.get("/static/pages/work.js").status_code == 303
    for public in ("/login", "/static/login.js", "/static/i18n.json", "/static/i18n.js", "/static/style.css"):
        assert c.get(public).status_code == 200, public


def test_static_files_are_revalidated(root, tmp_path, monkeypatch):
    """Every static file (ES-module imports included) is served no-cache with an ETag: after a change - and a server
    restart - the browser's next load gets the new file, never a heuristically cached old one."""
    from de2.web import app as app_module
    static = tmp_path / "static"
    static.mkdir()
    for name in ("index.html", "login.html", "style.css"):
        (static / name).write_text((app_module.STATIC / name).read_text(encoding="utf-8"), encoding="utf-8")
    (static / "i18n.json").write_text((app_module.STATIC / "i18n.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC", static)
    c = client(root)
    first = c.get("/static/style.css")
    assert first.status_code == 200 and first.headers["cache-control"] == "no-cache" and first.headers["etag"]
    assert c.get("/static/style.css", headers={"If-None-Match": first.headers["etag"]}).status_code == 304
    time.sleep(0.05)
    (static / "style.css").write_text("/* changed */ body { color: red; }", encoding="utf-8")
    again = c.get("/static/style.css", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 200 and "changed" in again.text and again.headers["etag"] != first.headers["etag"]


def test_changing_calls_need_the_header(root):
    c = client(root, "boss")
    is_error(c.post("/api/logout"), 403, "error.forbidden_origin")
    assert c.get("/api/me").status_code == 200


def test_nobody_gets_in_without_a_session(tmp_path):
    c = client(tmp_path)
    is_error(c.get("/api/recordings"), 401, "auth.required")
    r = c.get("/r/x/work")
    assert r.status_code == 303 and r.headers["location"] == "/login?next=/r/x/work"
    assert c.get("/api/login/options").json() == {"google": False, "email": False, "dev": False, "code_minutes": 10}


class Mail:
    """Captures the e-mailed codes instead of sending them."""

    def __init__(self, fail: bool = False):
        self.sent, self.fail = [], fail

    async def __call__(self, to, code, settings):
        if self.fail:
            raise RuntimeError("Resend is down")
        self.sent.append((to, code))


def code_client(root: Path, mail: Mail | None = None) -> tuple[TestClient, Mail]:
    write_settings(root, [email("boss")], resend_api_key="test-key")
    mail = mail or Mail()
    return client(root, send_code=mail), mail


def test_a_code_signs_in_and_logout_ends_the_session(root):
    c, mail = code_client(root)
    r = c.post("/api/login/code", json={"email": " ANA@example.com "}, headers=POST)
    assert r.status_code == 200 and r.json() == {"sent": True, "minutes": 10}
    assert [to for to, _ in mail.sent] == ["ana@example.com"]
    code = mail.sent[0][1]
    assert len(code) == 6 and code.isdigit() and code not in r.text
    is_error(c.post("/api/login/verify", json={"email": "ana@example.com", "code": "000000" if code != "000000" else "111111"},
                    headers=POST), 401, "login.bad_code")
    r = c.post("/api/login/verify", json={"email": "ana@example.com", "code": code, "next": "//evil.example/x"}, headers=POST)
    assert r.status_code == 200 and r.json()["next"] == "/" and r.json()["user"]["name"] == "ana@example.com"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "max-age=86400" in cookie
    assert c.cookies.get(COOKIE) not in r.text
    assert c.get("/api/me").json()["user"]["role"] == "labeler"
    is_error(c.post("/api/login/verify", json={"email": "ana@example.com", "code": code}, headers=POST), 401,
             "login.bad_code")  # a code is used once
    token = c.cookies.get(COOKIE)
    assert c.post("/api/logout", headers=POST).status_code == 200
    other = client(root)
    other.cookies.set(COOKIE, token)
    is_error(other.get("/api/me"), 401, "auth.required")


def test_a_code_request_says_the_same_for_every_address(root):
    c, mail = code_client(root)
    answers = [c.post("/api/login/code", json={"email": who}, headers=POST) for who in
               ("ana@example.com", "stranger@example.com", "boss@example.com")]
    assert {(r.status_code, r.text) for r in answers} == {(200, answers[0].text)}
    assert [to for to, _ in mail.sent] == ["ana@example.com", "boss@example.com"]  # never the stranger
    is_error(c.post("/api/login/verify", json={"email": "stranger@example.com", "code": "123456"}, headers=POST), 401,
             "login.bad_code")
    is_error(c.post("/api/login/code", json={"email": "not an address"}, headers=POST), 422, "login.bad_email")


def test_codes_are_throttled_expire_and_allow_few_attempts(root, monkeypatch):
    c, mail = code_client(root)
    assert c.post("/api/login/code", json={"email": "ben@example.com"}, headers=POST).status_code == 200
    r = c.post("/api/login/code", json={"email": "ben@example.com"}, headers=POST)
    is_error(r, 429, "login.wait")
    assert 1 <= r.json()["values"]["count"] <= 60
    code = mail.sent[0][1]
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(5):
        is_error(c.post("/api/login/verify", json={"email": "ben@example.com", "code": wrong}, headers=POST), 401,
                 "login.bad_code")
    is_error(c.post("/api/login/verify", json={"email": "ben@example.com", "code": code}, headers=POST), 401,
             "login.bad_code")  # five wrong tries spend the code
    store = c.app.state.auth.codes
    now = [1000.0]
    monkeypatch.setattr(store, "clock", lambda: now[0])
    late = store.issue("ben@example.com")
    now[0] += 10 * 60 + 1
    assert not store.verify("ben@example.com", late)


def test_a_failed_delivery_is_not_told_and_frees_the_address(root):
    c, mail = code_client(root, Mail(fail=True))
    r = c.post("/api/login/code", json={"email": "ana@example.com"}, headers=POST)
    assert r.status_code == 200 and r.json()["sent"] is True
    assert c.post("/api/login/code", json={"email": "ana@example.com"}, headers=POST).status_code == 200  # not throttled


def test_no_resend_key_sends_nothing(root):
    mail = Mail()
    c = client(root, send_code=mail)  # signin.toml without resend_api_key
    assert c.post("/api/login/code", json={"email": "ana@example.com"}, headers=POST).status_code == 200
    assert mail.sent == [] and c.get("/api/login/options").json()["email"] is False


def id_token(claims: dict) -> str:
    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")  # noqa: E731
    return f"{part({'alg': 'RS256'})}.{part(claims)}.signature"


def google_client(root: Path, claims: dict | None, seen: list):
    write_settings(root, [email("boss")], google={"client_id": "cid", "client_secret": "secret"},
                   public_url="https://de.example.test")

    async def exchange(code, redirect_uri, settings):
        seen.append((code, redirect_uri))
        return id_token(claims) if claims is not None else None

    return client(root, exchange=exchange)


def google_round(c, claims_for_nonce) -> "httpx.Response":
    from urllib.parse import parse_qs, urlparse
    r = c.get("/auth/google?next=/r/rec_a/people")
    assert r.status_code == 303
    query = parse_qs(urlparse(r.headers["location"]).query)
    assert r.headers["location"].startswith("https://accounts.google.com/")
    assert query["redirect_uri"] == ["https://de.example.test/oauth2callback"] and query["client_id"] == ["cid"]
    claims_for_nonce(query["nonce"][0])
    return c.get(f"/oauth2callback?state={query['state'][0]}&code=abc")


def test_google_signs_in_a_known_verified_address(root):
    claims, seen = {}, []
    c = google_client(root, claims, seen)
    assert c.get("/api/login/options").json()["google"] is True
    r = google_round(c, lambda nonce: claims.update(iss="https://accounts.google.com", aud="cid", sub="1",
                                                    exp=time.time() + 300, nonce=nonce, email="Mia@Example.com",
                                                    email_verified=True))
    assert r.status_code == 303 and r.headers["location"] == "/r/rec_a/people"
    assert seen == [("abc", "https://de.example.test/oauth2callback")]
    assert "max-age=2592000" in r.headers["set-cookie"].lower()
    assert c.get("/api/me").json()["user"] == {**c.get("/api/me").json()["user"], "name": "mia@example.com",
                                               "role": "manager"}


@pytest.mark.parametrize("change, error", [
    ({"email": "stranger@example.com"}, "login.unknown_account"),
    ({"email_verified": False}, "login.google_failed"),
    ({"aud": "someone-else"}, "login.google_failed"),
    ({"exp": 1}, "login.google_failed"),
    ({"nonce": "replayed"}, "login.google_failed"),
    ({"iss": "https://evil.example"}, "login.google_failed"),
])
def test_google_refuses_what_is_not_a_known_verified_address(root, change, error):
    claims, seen = {}, []
    c = google_client(root, claims, seen)

    def fill(nonce):
        claims.update(iss="https://accounts.google.com", aud="cid", sub="1", exp=time.time() + 300, nonce=nonce,
                      email="ana@example.com", email_verified=True)
        claims.update(change)
    r = google_round(c, fill)
    assert r.status_code == 303 and r.headers["location"] == f"/login?error={error}"
    is_error(c.get("/api/me"), 401, "auth.required")


def test_google_needs_the_state_it_was_sent_with(root):
    c = google_client(root, {"email": "ana@example.com"}, [])
    c.get("/auth/google")
    r = c.get("/oauth2callback?state=forged&code=abc")
    assert r.headers["location"] == "/login?error=login.google_failed"
    fresh = google_client(root, {"email": "ana@example.com"}, [])
    assert fresh.get("/oauth2callback?state=x&code=abc").headers["location"] == "/login?error=login.google_failed"


def test_every_page_of_the_shell_loads_by_its_address(root):
    """A page the client routes to must also load when its address is typed or reloaded (the server serves the
    shell for it), and the shell must route it: every client route literal in app.js has a server route."""
    boss = client(root, "boss")
    for path in ("/", "/help", "/users", "/r/rec_a", "/r/rec_a/people", "/r/rec_a/suggested", "/r/rec_a/work",
                 "/r/rec_a/admin"):
        r = boss.get(path)
        assert r.status_code == 200 and "app.js" in r.text, path
    assert client(root).get("/users").headers["location"] == "/login?next=/users"
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    top = set(re.findall(r"pattern: /\^\\/(\w*)\$/", script))
    assert top >= {"", "help", "users"}, top
    for name in top:
        assert boss.get(f"/{name}").status_code == 200, name


def test_admins_come_only_from_signin_toml(root):
    boss = client(root, "boss")
    assert boss.get("/api/me").json()["user"]["role"] == "admin"
    is_error(boss.post("/api/accounts", json={"email": "boss@example.com", "role": "manager"}, headers=POST), 409,
             "account.is_admin")
    is_error(boss.post("/api/accounts", json={"email": "x@example.com", "role": "admin"}, headers=POST), 422,
             "account.bad_role")
    admin_id = next(a["id"] for a in boss.get("/api/accounts").json()["accounts"] if a["role"] == "admin")
    is_error(boss.delete(f"/api/accounts/{admin_id}", headers=POST), 409, "account.is_admin")
    write_settings(root, [])  # off the list: no access at once, with the same cookie
    is_error(boss.get("/api/me"), 401, "auth.required")


def test_the_admin_adds_changes_and_removes_accounts(root):
    boss, ana = client(root, "boss"), client(root, "ana")
    r = boss.post("/api/accounts", json={"email": " Cara@Example.com", "role": "labeler"}, headers=POST)
    assert r.status_code == 200 and r.json()["account"]["email"] == "cara@example.com"
    is_error(boss.post("/api/accounts", json={"email": "cara@example.com", "role": "manager"}, headers=POST), 409,
             "account.exists")
    is_error(boss.post("/api/accounts", json={"email": "nope", "role": "labeler"}, headers=POST), 422, "account.bad_email")
    listed = {a["email"]: a for a in boss.get("/api/accounts").json()["accounts"]}
    assert [a["role"] for a in boss.get("/api/accounts").json()["accounts"]][0] == "admin"
    assert listed["cara@example.com"]["role"] == "labeler" and listed["mia@example.com"]["role"] == "manager"
    ana_id = listed["ana@example.com"]["id"]
    boss.post("/api/r/rec_a/labeler", json={"name": "ana@example.com"}, headers=POST)
    assert boss.post(f"/api/accounts/{ana_id}/role", json={"role": "manager"}, headers=POST).json()["account"]["role"] == "manager"
    assert ana.get("/api/me").json()["user"]["role"] == "manager"  # applies to the open session at once
    assert [r["labeler"] for r in boss.get("/api/recordings").json()["recordings"]] == [None, None]  # off the recording
    boss.post(f"/api/accounts/{ana_id}/role", json={"role": "labeler"}, headers=POST)
    assert boss.delete(f"/api/accounts/{ana_id}", headers=POST).json()["removed"]["email"] == "ana@example.com"
    is_error(ana.get("/api/me"), 401, "auth.required")
    is_error(boss.delete(f"/api/accounts/{ana_id}", headers=POST), 404, "account.unknown")


def test_only_the_admin_manages_accounts(root):
    for who in ("mia", "ana"):
        c = client(root, who)
        is_error(c.post("/api/accounts", json={"email": "z@example.com", "role": "labeler"}, headers=POST), 403,
                 "auth.admin_only")
        is_error(c.delete("/api/accounts/1", headers=POST), 403, "auth.admin_only")
        is_error(c.post("/api/accounts/1/role", json={"role": "manager"}, headers=POST), 403, "auth.admin_only")
    is_error(client(root, "ana").get("/api/accounts"), 403, "auth.admin_only")
    seen = client(root, "mia").get("/api/accounts").json()["accounts"]
    assert {a["email"] for a in seen} == {"ana@example.com", "ben@example.com"}  # the labelers only


def test_language_is_per_account(root):
    c = client(root, "ana")
    assert c.get("/api/me").json()["user"]["language"] == "es"
    assert c.post("/api/me", json={"language": "en"}, headers=POST).json()["user"]["language"] == "en"
    is_error(c.post("/api/me", json={"language": "fr"}, headers=POST), 422, "account.bad_language")


# --------------------------------------------------------------------------- roles
def test_labeler_sees_only_the_recording_assigned(root):
    admin, ana = client(root, "boss"), client(root, "ana")
    assert [r["dataset"] for r in admin.get("/api/recordings").json()["recordings"]] == ["rec_a", "rec_b"]
    assert ana.get("/api/recordings").json()["recordings"] == []
    r = admin.post("/api/r/rec_a/labeler", json={"name": "ana@example.com"}, headers=POST)
    assert r.status_code == 200 and r.json()["labeler"] == "ana@example.com"
    seen = ana.get("/api/recordings").json()["recordings"]
    assert [r["dataset"] for r in seen] == ["rec_a"] and "labeler" not in seen[0]
    assert ana.get("/api/r/rec_a/summary").status_code == 200
    is_error(ana.get("/api/r/rec_b/summary"), 404, "recording.unknown")
    is_error(ana.get("/api/r/rec_b/crop?det=0"), 404, "recording.unknown")
    is_error(ana.get("/api/r/nothing/summary"), 404, "recording.unknown")
    # one labeler per recording, one recording per labeler
    is_error(admin.post("/api/r/rec_b/labeler", json={"name": "ana@example.com"}, headers=POST), 409, "assign.labeler_busy")
    is_error(admin.post("/api/r/rec_b/labeler", json={"name": "boss@example.com"}, headers=POST), 422, "assign.not_labeler")
    is_error(admin.post("/api/r/rec_b/labeler", json={"name": "zed@example.com"}, headers=POST), 404, "assign.unknown_user")
    assert admin.post("/api/r/rec_a/labeler", json={"name": "ben@example.com"}, headers=POST).json()["labeler"] == "ben@example.com"
    is_error(ana.get("/api/r/rec_a/summary"), 404, "recording.unknown")
    assert admin.post("/api/r/rec_a/labeler", json={"name": None}, headers=POST).json()["labeler"] is None
    assert [r["labeler"] for r in admin.get("/api/recordings").json()["recordings"]] == [None, None]


def test_a_manager_sees_every_recording_and_gives_them_to_labelers(root):
    mia, ana = client(root, "mia"), client(root, "ana")
    assert [r["dataset"] for r in mia.get("/api/recordings").json()["recordings"]] == ["rec_a", "rec_b"]
    assert mia.get("/api/r/rec_b/summary").status_code == 200
    r = mia.post("/api/r/rec_b/labeler", json={"name": "ana@example.com"}, headers=POST)
    assert r.status_code == 200 and r.json()["labeler"] == "ana@example.com"
    assert [r["dataset"] for r in ana.get("/api/recordings").json()["recordings"]] == ["rec_b"]
    is_error(mia.post("/api/r/rec_a/labeler", json={"name": "mia@example.com"}, headers=POST), 422, "assign.not_labeler")
    for method, path in routes(mia.app):  # nothing of the admin's
        if path.startswith("/api/r/rec_a/admin/"):
            is_error(mia.request(method, path, headers=POST, json={}), 403, "auth.admin_only")


def test_labeler_cannot_reach_admin_routes(root):
    ana = client(root, "ana")
    admin_only = 0
    for method, path in routes(ana.app):
        if PUBLIC.match(path) or not path.startswith("/api/"):
            continue
        if any(method in methods and pattern.match(path) for methods, pattern in LABELER_API):
            continue
        is_error(ana.request(method, path, headers=POST, json={}), 403, "auth.admin_only")
        admin_only += 1
    assert admin_only >= 4  # /api/accounts (4 routes), /api/r/{dataset}/labeler


def test_dev_mode_is_admin_local_without_sign_in(root):
    c = client(root, dev=True)
    me = c.get("/api/me").json()
    assert me["dev"] and me["user"]["name"] == "local" and me["user"]["role"] == "admin"
    assert len(c.get("/api/recordings").json()["recordings"]) == 2
    assert c.get("/login").status_code == 303


def test_dev_mode_works_on_an_empty_data_root(tmp_path):
    c = client(tmp_path / "empty", dev=True)
    assert c.get("/api/recordings").json() == {"recordings": []}
    assert c.get("/").status_code == 200


def test_dev_server_refuses_other_hosts(capsys):
    assert cli.main(["serve", "--dev", "--host", "0.0.0.0", "--port", "8611"]) == 2
    assert "127.0.0.1" in capsys.readouterr().err


def test_cli_user_add_list_remove(tmp_path, capsys):
    write_settings(tmp_path, ["boss@example.com"])
    root = ["--data-root", str(tmp_path)]
    assert cli.main(["user", "add", "Carla@example.com", "--role", "labeler", *root]) == 0
    assert cli.main(["user", "add", "boss@example.com", "--role", "manager", *root]) == 1
    assert cli.main(["user", "list", *root]) == 0
    out = capsys.readouterr().out
    assert "admin    boss@example.com" in out and "labeler  carla@example.com" in out
    assert cli.main(["user", "remove", "carla@example.com", *root]) == 0
    assert cli.main(["user", "remove", "carla@example.com", *root]) == 1


# --------------------------------------------------------------------------- errors
def test_errors_are_codes_never_prose(root):
    c = client(root, "boss")
    is_error(c.get("/api/does-not-exist"), 404, "error.not_found")
    is_error(c.put("/api/recordings", headers=POST), 405, "error.method")
    r = c.post("/api/login/code", content=b"not json", headers={**POST, "Content-Type": "application/json"})
    is_error(r, 422, "error.invalid")


# --------------------------------------------------------------------------- i18n
def catalog() -> dict:
    return json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))


def test_every_key_has_both_languages_and_the_same_placeholders():
    for key, entry in catalog().items():
        assert set(entry) == {"en", "es"}, key
        assert entry["en"].strip() and entry["es"].strip(), key
        holes = [set(re.findall(r"\{(\w+)\}", entry[lang])) for lang in ("en", "es")]
        assert holes[0] == holes[1], key
    keys = catalog()
    for key in keys:
        if key.endswith(".one"):
            assert key[:-4] + ".other" in keys, key


def known(key: str, keys: dict) -> bool:
    return key in keys or f"{key}.other" in keys


def test_every_code_and_every_key_used_by_the_pages_exists():
    keys = catalog()
    for code in CODES:
        assert known(code, keys), code
    used = set()
    for path in STATIC.rglob("*"):
        if "mock" in path.relative_to(STATIC).parts:
            continue  # the temporary mock-up brings its own words (mock/text.js, merged into the catalogue at load)
        if path.suffix in (".js", ".html"):
            text = re.sub(r"(?m)^\s*//.*$", "", path.read_text(encoding="utf-8"))  # not the comments
            used |= set(re.findall(r"""\bt\(\s*['"]([\w.]+)['"]""", text))
            used |= set(re.findall(r'data-i18n="([\w.]+)"', text))
    assert len(used) > 30
    missing = sorted(key for key in used if not known(key, keys))
    assert not missing, missing
    for term in ("detection", "tracklet", "track", "identity"):
        assert f"help.term.{term}" in keys and f"help.def.{term}" in keys
    for code in ("en", "es"):
        assert f"lang.{code}" in keys
    for tab in ("suggested", "people", "log", "help", "recordings"):
        assert f"nav.{tab}" in keys
    assert keys["identity.person"] == {"en": "Person {n}", "es": "Persona {n}"}


def _app_script() -> str:
    return re.sub(r"(?m)^\s*//.*$", "", (STATIC / "app.js").read_text(encoding="utf-8"))


def test_people_is_the_first_tab_and_the_landing_of_a_recording():
    """The owner (2026-12-08): "Let's make the main workflow be on the 'People' tab ... put 'People' leftmost on the
    nav bar, and rename 'Work' as 'Suggested' and put it to the right of 'People'." So: the tabs start People,
    Suggested; a recording's own address (/r/<recording>) lands on People, and every way into a recording that targets
    nothing in it links to that address, so the landing is decided in one place. The earlier /work address still works
    (old bookmarks, the guide), keeping its query."""
    script = _app_script()
    tabs = re.search(r"const TABS = \[([^\]]*)\]", script).group(1)
    assert re.findall(r"'(\w+)'", tabs)[:2] == ["people", "suggested"]
    redirects = {line.split("redirect: (recording) => `")[1].split("`")[0] for line in script.splitlines()
                 if "redirect: (recording) =>" in line}
    assert redirects == {"/r/${recording}/people", "/r/${recording}/suggested${location.search}"}, redirects
    assert "/?$/, redirect: (recording) => `/r/${recording}/people`" in script
    assert "/work$/, redirect: (recording) => `/r/${recording}/suggested${location.search}`" in script
    assert "tab: 'suggested'" in script and "tab: 'work'" not in script
    # the recordings list and the Users page enter a recording by its own address, never a page of it
    for name in ("recordings", "users"):
        text = (STATIC / "pages" / f"{name}.js").read_text(encoding="utf-8")
        entries = re.findall(r"href: `/r/\$\{encodeURIComponent\([\w.]+\)\}([^`]*)`", text)
        assert entries and all(rest == "" or rest.startswith("/admin") for rest in entries), (name, entries)
    # no link of the pages or tools goes to the earlier address
    for path in STATIC.rglob("*.js"):
        text = re.sub(r"(?m)^\s*//.*$", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"/work[?`'\"]", text), path


def test_no_visible_text_names_the_suggested_page_work():
    """The page of the machine's questions is "Suggested" / "Sugerencias" wherever a person reads it: no catalogue
    string calls a page "Work" / "Trabajo" (work in general is lower case: "trabajar", "how does this work?")."""
    catalog = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    assert "nav.work" not in catalog
    assert catalog["nav.suggested"] == {"en": "Suggested", "es": "Sugerencias"}
    named = [key for key, value in catalog.items()
             if re.search(r"\bWork\b", value.get("en", "")) or re.search(r"\bTrabajo\b", value.get("es", ""))]
    assert not named, named
    for path in list(STATIC.rglob("*.js")) + list(STATIC.rglob("*.html")):
        text = re.sub(r"(?m)^\s*//.*$", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"['\">]\s*(Work|Trabajo)\b", text), path


def test_page_modules_exist():
    for name in ("recordings", "help", "work", "people", "person", "log"):
        assert (STATIC / "pages" / f"{name}.js").is_file(), name


# --------------------------------------------------------------------------- images
def test_crop_parameters_are_checked(root):
    c = client(root, "boss")
    for query, field in (("h=10", "h"), ("h=5000", "h"), ("pad=1.5", "pad"), ("det=-1", "det")):
        r = c.get(f"/api/r/rec_a/crop?det=0&{query}" if not query.startswith("det") else f"/api/r/rec_a/crop?{query}")
        is_error(r, 422, "error.invalid")
        assert r.json()["values"]["field"] == field
    is_error(c.get("/api/r/rec_a/crop"), 422, "error.invalid")
    is_error(c.get("/api/r/rec_a/frame?cam=cam0&frame=0&w=63"), 422, "error.invalid")


def test_crop_and_frame_404s(root):
    c = client(root, "boss")
    is_error(c.get("/api/r/rec_a/crop?det=3"), 404, "image.det_unknown")        # past the end of det.npz
    is_error(c.get("/api/r/rec_b/crop?det=0"), 404, "image.unavailable")        # not imported: no det.npz
    r = c.get("/api/r/rec_a/crop?det=1")                                         # the video file does not exist
    is_error(r, 404, "image.frame_missing")
    assert r.headers["content-type"].startswith("application/json")
    assert r.headers["cache-control"] == "no-store"                               # asked again next time, never kept
    is_error(c.get("/api/r/rec_a/frame?cam=cam0&frame=99"), 404, "image.frame_missing")
    is_error(c.get("/api/r/rec_a/frame?cam=nope&frame=0"), 404, "image.camera_unknown")
    is_error(c.get("/api/r/rec_b/frame?cam=cam0&frame=0"), 404, "image.unavailable")


class _Capture:
    """A stand-in for cv2.VideoCapture over frames at 10 Hz; ``broken`` makes every read fail, as a capture does
    after some decode errors."""

    def __init__(self, n, broken):
        self.n, self.broken, self.at, self.released = n, broken, 0, False

    def set(self, prop, value):
        self.at = int(value)

    def read(self):
        if self.broken or self.at >= self.n:
            return False, None
        self.at += 1
        return True, np.full((2, 2, 3), self.at - 1, np.uint8)

    def get(self, prop):
        return (self.at - 1) * 100.0

    def release(self):
        self.released = True


def test_a_failed_decode_never_leaves_a_reader_broken():
    """A failure drops the capture: the read is tried once more on a freshly opened file, and when that fails too,
    the next read still starts afresh - one bad moment never makes a frame unreadable for good."""
    from data_engine.video import ExactReader

    class Reader(ExactReader):
        def __init__(self, broken):
            super().__init__("x.mp4", np.arange(300) / 10)
            self.broken, self.opened = list(broken), []

        def _open(self):
            if self._capture is None:
                self._capture, self._position = _Capture(300, self.broken.pop(0) if self.broken else False), -1
                self.opened.append(self._capture)
            return self._capture

    r = Reader([False, False])
    assert r.read(250)[0, 0, 0] == 250
    r._capture.broken = True                      # the capture goes bad after a good read
    assert r.read(100)[0, 0, 0] == 100            # a seek back on it fails: dropped, reopened, read
    assert len(r.opened) == 2 and r.opened[0].released

    r = Reader([True, True, False])
    with pytest.raises(OSError):
        r.read(10)                                # both tries fail: the error is raised ...
    assert r._capture is None                     # ... with nothing broken kept
    assert r.read(10)[0, 0, 0] == 10              # and the next request reads it


def test_crop_without_source_json(tmp_path, root):
    make_recording(root, "rec_c", None, {"cam": [0], "frame": [0], "idx": [0], "cameras": ["cam0"]})
    is_error(client(root, "boss").get("/api/r/rec_c/crop?det=0"), 404, "image.unavailable")


@pytest.mark.skipif(not (GOLDEN / "dataset.json").is_file(), reason="golden @refix workspace not on this machine")
def test_real_crops_from_golden(tmp_path):
    from data_engine.dataset import Dataset
    from data_engine.store import DetectionStore

    dataset = Dataset.load(GOLDEN / "dataset.json")
    if not Path(dataset.cameras["golden-0"].parts[0].path).is_file():
        pytest.skip("golden videos not reachable")
    detections = DetectionStore(GOLDEN / "detections" / "raw", dataset).camera("golden-0")
    counts = np.diff(detections.start)
    frames = [int(f) for f in np.flatnonzero(counts)[[0, 50, 51, 400]]]
    cameras = list(dataset.cameras)
    data = tmp_path / "data"
    with accounts(data) as book:
        book.add_user("boss", role="admin")
    ws = make_recording(data, "golden", GOLDEN, {"cam": [0] * 4, "frame": frames, "idx": [0] * 4, "cameras": cameras})
    c = client(data, "boss")
    index_before = sorted(p.name for p in (GOLDEN / "frame_index").iterdir())

    started = time.perf_counter()
    r = c.get("/api/r/golden/crop?det=1&h=250")
    cold = time.perf_counter() - started
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg", r.text[:200]
    image = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape[0] == 256  # h rounded up to images.SIZES
    assert "private" in r.headers["cache-control"] and r.headers["etag"]
    started = time.perf_counter()
    again = c.get("/api/r/golden/crop?det=1&h=250")
    warm = time.perf_counter() - started
    assert again.content == r.content
    assert c.get("/api/r/golden/crop?det=1&h=250", headers={"If-None-Match": r.headers["etag"]}).status_code == 304
    started = time.perf_counter()
    near = c.get("/api/r/golden/crop?det=2&h=256")  # the next frame with a detection: same reader, short walk
    nearby = time.perf_counter() - started
    assert near.status_code == 200
    assert list((ws / "cache" / "crops").rglob("*.jpg"))
    whole = c.get("/api/r/golden/frame?cam=golden-0&frame=%d&w=640" % frames[0])
    assert whole.status_code == 200
    assert cv2.imdecode(np.frombuffer(whole.content, np.uint8), cv2.IMREAD_COLOR).shape[1] == 640
    pose = c.get("/api/r/golden/dets?ids=1,2").json()["dets"]["1"]["pose"]
    x0, y0, x1, y1 = pose["win"]
    assert pose["size"] == [dataset.cameras["golden-0"].width, dataset.cameras["golden-0"].height]
    assert abs((x1 - x0) / (y1 - y0) - image.shape[1] / image.shape[0]) < 0.02  # the window the crop was cut from
    assert len(pose["kp"]) == 17 and any(pose["kp"])
    print(f"\ngolden crop: cold {cold * 1000:.0f} ms, warm {warm * 1000:.1f} ms, nearby frame {nearby * 1000:.0f} ms")
    assert sorted(p.name for p in (GOLDEN / "frame_index").iterdir()) == index_before  # the old workspace is only read
