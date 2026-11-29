"""The de2 web shell: sign-in, roles, error format, i18n catalog, image endpoints (docs/REDESIGN.md section 9).

Accounts are throwaway ones in a temporary data root. The real-image test runs only where the golden @refix
workspace exists; it reads that workspace and its videos and writes only under the temporary directory."""
from __future__ import annotations

import hashlib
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
from de2.web.auth import COOKIE, LABELER_API, PUBLIC, Book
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
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler", language="es")
        book.add_user("ben", PASSWORD, "labeler")
    old = fake_old_workspace(tmp_path)
    make_recording(data, "rec_a", old, {"cam": [0, 0, 0], "frame": [0, 1, 2], "idx": [0, 0, 0], "cameras": ["cam0"]})
    make_recording(data, "rec_b")
    return data


def client(root: Path, who: str | None = None, dev: bool = False) -> TestClient:
    c = TestClient(create_app(root, dev=dev), follow_redirects=False)
    if who:
        r = c.post("/api/login", json={"name": who, "password": PASSWORD}, headers=POST)
        assert r.status_code == 200, r.text
    return c


def concrete(path: str) -> str:
    return (path.replace("{dataset}", "rec_a").replace("{rest:path}", "work")
            .replace("{rest}", "work").replace("{name}", "x"))


def routes(app):
    for route in app.routes:
        if isinstance(route, APIRoute):
            for method in sorted(route.methods - {"HEAD"}):
                yield method, concrete(route.path)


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


def test_no_accounts_means_no_service(tmp_path):
    c = client(tmp_path)
    is_error(c.get("/api/recordings"), 503, "auth.no_accounts")
    is_error(c.post("/api/login", json={"name": "x", "password": "y"}, headers=POST), 503, "auth.no_accounts")


def test_login_and_logout(root):
    c = client(root)
    is_error(c.post("/api/login", json={"name": "boss", "password": "wrong password"}, headers=POST), 401, "auth.wrong")
    is_error(c.post("/api/login", json={"name": "nobody", "password": PASSWORD}, headers=POST), 401, "auth.wrong")
    r = c.post("/api/login", json={"name": "BOSS ", "password": PASSWORD}, headers=POST)
    assert r.status_code == 200 and r.json()["user"]["name"] == "boss" and "password" not in r.json()["user"]
    assert "httponly" in r.headers["set-cookie"].lower() and "samesite=lax" in r.headers["set-cookie"].lower()
    assert PASSWORD not in r.text and c.cookies.get(COOKIE) not in r.text
    assert c.get("/api/me").json()["user"]["role"] == "admin"
    assert c.get("/").status_code == 200
    assert c.post("/api/logout", headers=POST).status_code == 200
    c.cookies.clear()
    is_error(c.get("/api/me"), 401, "auth.required")


def test_logout_ends_the_session_on_the_server(root):
    c = client(root, "boss")
    token = c.cookies.get(COOKIE)
    c.post("/api/logout", headers=POST)
    other = client(root)
    other.cookies.set(COOKIE, token)
    is_error(other.get("/api/me"), 401, "auth.required")


def test_sign_in_does_the_same_work_for_unknown_names(root, monkeypatch):
    auth_module.dummy_hash()  # computed once per process, before any sign-in is timed
    calls = []
    real = hashlib.scrypt
    monkeypatch.setattr(hashlib, "scrypt", lambda *a, **k: calls.append(1) or real(*a, **k))
    counts = {}
    with Book(root) as book:
        for name, password in (("nobody", PASSWORD), ("boss", "wrong password"), ("", "")):
            calls.clear()
            with pytest.raises(auth_module.AppError):
                book.sign_in(name, password)
            counts[name] = len(calls)
        calls.clear()
        book.sign_in("boss", PASSWORD)
        counts["right"] = len(calls)
    assert set(counts.values()) == {1}, counts


def test_too_many_attempts_lock_the_name(root):
    c = client(root)
    for _ in range(5):
        c.post("/api/login", json={"name": "ben", "password": "wrong password"}, headers=POST)
    r = c.post("/api/login", json={"name": "ben", "password": PASSWORD}, headers=POST)
    is_error(r, 429, "auth.locked")
    assert r.json()["values"]["count"] >= 1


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
    r = admin.post("/api/r/rec_a/labeler", json={"name": "ana"}, headers=POST)
    assert r.status_code == 200 and r.json()["labeler"] == "ana"
    seen = ana.get("/api/recordings").json()["recordings"]
    assert [r["dataset"] for r in seen] == ["rec_a"] and "labeler" not in seen[0]
    assert ana.get("/api/r/rec_a/summary").status_code == 200
    is_error(ana.get("/api/r/rec_b/summary"), 404, "recording.unknown")
    is_error(ana.get("/api/r/rec_b/crop?det=0"), 404, "recording.unknown")
    is_error(ana.get("/api/r/nothing/summary"), 404, "recording.unknown")
    # one labeler per recording, one recording per labeler
    is_error(admin.post("/api/r/rec_b/labeler", json={"name": "ana"}, headers=POST), 409, "assign.labeler_busy")
    is_error(admin.post("/api/r/rec_b/labeler", json={"name": "boss"}, headers=POST), 422, "assign.not_labeler")
    is_error(admin.post("/api/r/rec_b/labeler", json={"name": "zed"}, headers=POST), 404, "assign.unknown_user")
    assert admin.post("/api/r/rec_a/labeler", json={"name": "ben"}, headers=POST).json()["labeler"] == "ben"
    is_error(ana.get("/api/r/rec_a/summary"), 404, "recording.unknown")
    assert admin.post("/api/r/rec_a/labeler", json={"name": None}, headers=POST).json()["labeler"] is None
    assert [r["labeler"] for r in admin.get("/api/recordings").json()["recordings"]] == [None, None]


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
    assert admin_only >= 2  # /api/users, /api/r/{dataset}/labeler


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


def test_cli_user_add_asks_for_the_password_twice(tmp_path, monkeypatch, capsys):
    answers = iter([PASSWORD, PASSWORD])
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": next(answers))
    assert cli.main(["user", "add", "carla", "--role", "labeler", "--language", "es", "--data-root", str(tmp_path)]) == 0
    answers = iter([PASSWORD, PASSWORD + "x"])
    assert cli.main(["user", "add", "dora", "--role", "admin", "--data-root", str(tmp_path)]) == 1
    out = capsys.readouterr()
    assert PASSWORD not in out.out + out.err
    with Book(tmp_path) as book:
        assert book.user("carla")["language"] == "es" and book.user("dora") is None


# --------------------------------------------------------------------------- errors
def test_errors_are_codes_never_prose(root):
    c = client(root, "boss")
    is_error(c.get("/api/does-not-exist"), 404, "error.not_found")
    is_error(c.put("/api/recordings", headers=POST), 405, "error.method")
    r = c.post("/api/login", content=b"not json", headers={**POST, "Content-Type": "application/json"})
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
    for tab in ("work", "people", "log", "help", "recordings"):
        assert f"nav.{tab}" in keys
    assert keys["identity.person"] == {"en": "Person {n}", "es": "Persona {n}"}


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
    is_error(c.get("/api/r/rec_a/frame?cam=cam0&frame=99"), 404, "image.frame_missing")
    is_error(c.get("/api/r/rec_a/frame?cam=nope&frame=0"), 404, "image.camera_unknown")
    is_error(c.get("/api/r/rec_b/frame?cam=cam0&frame=0"), 404, "image.unavailable")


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
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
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
