"""Signing in, and who may reach what (docs/REDESIGN.md section 9).

Accounts and sessions are the old package's (``data_engine.accounts``) with their own database at
``<data_root>/app.sqlite3``. Two roles are used here: ``admin`` reaches everything; ``labeler`` reaches only the
routes listed in ``LABELER_API`` and, on recording routes, only the one recording assigned to them (table
``recording_labeler``: one labeler per recording, one recording per labeler).

Every page and API route needs a signed-in user except the sign-in page and the files it loads (``PUBLIC``). Calls
that change something must carry ``X-Requested-With: de2`` (the pages' ``api()`` sends it): with the cookie's
SameSite=Lax this keeps another site's page from acting as the signed-in user.

``dev`` mode (``python -m de2 serve --dev``, 127.0.0.1 only): no sign-in; everybody is the admin ``local``.

Signing in does the same work whether or not the account exists (one scrypt check against the account's hash or
against a fixed dummy hash), unlike the old ``Accounts.sign_in``, which hashed twice for an unknown name.
"""
from __future__ import annotations

import re
import secrets
import threading
import time
from pathlib import Path

from fastapi import Body, FastAPI, Request, Response
from fastapi.responses import FileResponse, RedirectResponse

from data_engine.accounts import (LANGUAGES, LOCK_SECONDS, SESSION_DAYS, Accounts, _digest, check_password,
                                  hash_password)

from .errors import AppError, response

COOKIE = "de2_session"
HEADER, HEADER_VALUE = "x-requested-with", "de2"
PUBLIC = re.compile(r"^/(login|api/login|static/(style\.css|i18n\.js|i18n\.json|login\.js))$")
LOCAL = {"id": 0, "name": "local", "display": "local", "role": "admin", "language": None, "active": 1}
_R = r"/api/r/[^/]+"
# What a labeler may call: (methods, path). A route not listed here is the admin's. The work routes are api_work.py's
# (work/set-aside is the admin's); people / person / log and the direct edits are api_state.py's.
LABELER_API = [(methods.split(), re.compile(f"^{path}$")) for methods, path in (
    ("GET POST", r"/api/me"), ("POST", r"/api/logout"), ("GET", r"/api/recordings"),
    ("GET", _R + r"/(summary|crop|room|dets|frame)"),
    ("GET", _R + r"/work/(next|progress|step|suspects|strip)"),
    ("POST", _R + r"/work/(answer|skip|undo|split|move-out)"),
    ("POST", _R + r"/crops"),
    ("GET", _R + r"/(people|person/\d+|person/\d+/candidates|tracklet/\d+/strip|log)"),
    ("GET", _R + r"/done"),
    ("POST", _R + r"/(say-same|say-different|cut|reject|retract|retry|rename)"),
    # the edit tools (api_edit.py): edit/overrides is the admin's
    ("GET", _R + r"/edit/(catalogue|person/\d+|about|reasons|someone-else|split-suggest)"),
    # the tools' pages (api_edit.py, de2.looks): no score or path for a labeler
    ("GET", _R + r"/edit/(verdicts|step|strip|thumbs|agreement|suggest|people|gap|unassigned|split-parts|"
                 r"track-instant)"),
    ("GET", _R + r"/edit/follow-up"),
    ("POST", _R + r"/edit/(preview|commit|undo)"),
    ("GET", _R + r"/prompt/next"),
    ("POST", _R + r"/prompt/(skip|unsure)"),
)]
SCHEMA = """
CREATE TABLE IF NOT EXISTS recording_labeler (
    dataset TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL UNIQUE,     -- users.id; a labeler works on one recording at a time
    by TEXT NOT NULL,
    updated REAL NOT NULL
);
"""

_dummy: list[str] = []
_dummy_lock = threading.Lock()


def dummy_hash() -> str:
    """A fixed hash to check a password against when the account does not exist (computed once per process)."""
    with _dummy_lock:
        if not _dummy:
            _dummy.append(hash_password(secrets.token_urlsafe(24)))
        return _dummy[0]


class Book(Accounts):
    """The old accounts database plus this package's recording assignments."""

    def __init__(self, data_root: Path):
        super().__init__(data_root)
        self.connection.executescript(SCHEMA)

    def sign_in(self, name: str, password: str, now: float | None = None) -> tuple[str, dict]:
        now = time.time() if now is None else now
        name = (name or "").strip().lower()[:80]
        wait = self.locked(name, now)
        if wait:
            raise AppError(429, "auth.locked", count=int(wait // 60) + 1)
        user = self.user(name) if name else None
        usable = user is not None and bool(user["active"])
        good = check_password(str(password or ""), user["password"] if usable else dummy_hash())
        if not (usable and good):
            self.connection.execute("INSERT INTO failures(name, time) VALUES (?, ?)", (name, now))
            self.connection.execute("DELETE FROM failures WHERE time < ?", (now - 10 * LOCK_SECONDS,))
            self.connection.commit()
            raise AppError(401, "auth.wrong")
        token = secrets.token_urlsafe(32)
        self.connection.execute("DELETE FROM failures WHERE name = ?", (name,))
        self.connection.execute("DELETE FROM sessions WHERE expires < ?", (now,))
        self.connection.execute("INSERT INTO sessions(token, user_id, created, expires) VALUES (?, ?, ?, ?)",
                                (_digest(token), user["id"], now, now + SESSION_DAYS * 86400))
        self.connection.commit()
        return token, self.public(user)

    # ------------------------------------------------------------------ one labeler per recording
    def labeler_of(self, dataset: str) -> dict | None:
        rows = self._rows("SELECT user_id FROM recording_labeler WHERE dataset = ?", (dataset,))
        return self.public(self.user(user_id=rows[0]["user_id"]) or {}) if rows else None

    def recording_of(self, user_id: int) -> str | None:
        rows = self._rows("SELECT dataset FROM recording_labeler WHERE user_id = ?", (user_id,))
        return rows[0]["dataset"] if rows else None

    def assign(self, dataset: str, name: str | None, by: str) -> dict | None:
        """Give ``dataset`` to labeler ``name`` (None: to nobody). Refused when they already have another one."""
        if name is None:
            self.connection.execute("DELETE FROM recording_labeler WHERE dataset = ?", (dataset,))
            self.connection.commit()
            return None
        user = self.user(name)
        if user is None or not user["active"]:
            raise AppError(404, "assign.unknown_user", name=str(name)[:40])
        if user["role"] != "labeler":
            raise AppError(422, "assign.not_labeler", name=user["name"])
        other = self.recording_of(user["id"])
        if other is not None and other != dataset:
            raise AppError(409, "assign.labeler_busy", name=user["name"], recording=other)
        self.connection.execute(
            "INSERT INTO recording_labeler(dataset, user_id, by, updated) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(dataset) DO UPDATE SET user_id = excluded.user_id, by = excluded.by, updated = excluded.updated",
            (dataset, user["id"], by, time.time()))
        self.connection.commit()
        return self.public(user)


def may_see(book: Book, user: dict, dataset: str) -> bool:
    if user["role"] == "admin":
        return True
    return book.recording_of(user["id"]) == dataset


class Auth:
    """The gate and the account routes of one app."""

    def __init__(self, data_root: Path, dev: bool, static: Path):
        self.data_root, self.dev, self.static = Path(data_root), dev, static

    def book(self) -> Book:
        return Book(self.data_root)

    def install(self, app: FastAPI) -> None:
        @app.middleware("http")
        async def gate(request: Request, call_next):
            path, method = request.url.path, request.method.upper()
            request.state.user = None
            api = path.startswith("/api/")
            if api and method not in ("GET", "HEAD", "OPTIONS") and request.headers.get(HEADER, "") != HEADER_VALUE:
                return response(403, "error.forbidden_origin")
            if self.dev:
                request.state.user = dict(LOCAL)
                return headers(await call_next(request), path)
            if PUBLIC.match(path):
                return headers(await call_next(request), path)
            with self.book() as book:
                if not book.any_users():
                    return refuse(api, path, 503, "auth.no_accounts")
                user = book.session_user(request.cookies.get(COOKIE))
            if user is None:
                return refuse(api, path, 401, "auth.required")
            request.state.user = user
            if api and user["role"] != "admin" and not any(
                    method in methods and pattern.match(path) for methods, pattern in LABELER_API):
                return response(403, "auth.admin_only")
            return headers(await call_next(request), path)

        def refuse(api: bool, path: str, status: int, code: str):
            if api:
                return headers(response(status, code), path)
            return RedirectResponse(f"/login?next={path}", status_code=303)

        def headers(result, path: str):
            if path.startswith("/static/"):
                result.headers.setdefault("Cache-Control", "no-cache")  # revalidated (ETag): a new version shows at once
            result.headers.setdefault("X-Content-Type-Options", "nosniff")
            result.headers.setdefault("Referrer-Policy", "same-origin")
            result.headers.setdefault("X-Frame-Options", "DENY")
            result.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            return result

        def secure(request: Request) -> bool:
            forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
            return request.url.scheme == "https" or forwarded == "https"

        @app.get("/login", include_in_schema=False)
        def login_page():
            if self.dev:
                return RedirectResponse("/", status_code=303)
            return FileResponse(self.static / "login.html", headers={"Cache-Control": "no-cache"})

        @app.post("/api/login")
        def login(request: Request, reply: Response, body: dict = Body(...)) -> dict:
            if self.dev:
                return {"user": dict(LOCAL)}
            with self.book() as book:
                if not book.any_users():
                    raise AppError(503, "auth.no_accounts")
                token, user = book.sign_in(str(body.get("name") or ""), str(body.get("password") or ""))
            reply.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax",
                             secure=secure(request), path="/")
            return {"user": user}

        @app.post("/api/logout")
        def logout(request: Request, reply: Response) -> dict:
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            with self.book() as book:
                book.sign_out(request.cookies.get(COOKIE))
            reply.delete_cookie(COOKIE, path="/")
            return {"signed_out": True}

        @app.get("/api/me")
        def me(request: Request) -> dict:
            return {"user": request.state.user, "dev": self.dev}

        @app.post("/api/me")
        def update_me(request: Request, body: dict = Body(...)) -> dict:
            """One's own language; nothing else."""
            language = body.get("language")
            if language not in LANGUAGES:
                raise AppError(422, "account.bad_language")
            user = request.state.user
            if self.dev:
                return {"user": {**user, "language": language}}
            with self.book() as book:
                return {"user": book.update_user(user["name"], language=language)}

        @app.get("/api/users")
        def users() -> dict:
            """Admin: the accounts (without password hashes)."""
            with self.book() as book:
                return {"users": book.users()}

    # ------------------------------------------------------------------ used by recording routes
    def check(self, request: Request, dataset: str, known: list[str]) -> None:
        """404 ``recording.unknown`` unless ``dataset`` exists and the signed-in user may see it."""
        user = request.state.user
        if dataset not in known or user is None:
            raise AppError(404, "recording.unknown", recording=dataset[:120])
        if self.dev or user["role"] == "admin":
            return
        with self.book() as book:
            if not may_see(book, user, dataset):
                raise AppError(404, "recording.unknown", recording=dataset[:120])  # as for one that does not exist
