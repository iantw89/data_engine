"""Signing in, accounts, and who may reach what (docs/REDESIGN.md section 9).

**Signing in** is GymView's (data_management ``src/gymview/auth.py``): Google (OpenID Connect, the same OAuth client
as GymView and the dataset site) or a one-time code e-mailed through Resend from getautofit.com. Both admit only an
address that has an account. Every code request gets the same answer, status and timing whether or not the address
has one (the code is generated and sent in the background), so the form cannot tell anyone which addresses exist.
Codes live only in this process's memory, as salted hashes; they expire, allow a few attempts, and are throttled per
address and per hour (``config.SIGNIN_*``).

**Settings** come from the private file ``<data_root>/signin.toml`` (never in the repository), re-read when it
changes: ``admin_emails``, ``email_from``, ``public_url`` (optional; else the address the browser used),
``resend_api_key`` and a ``[google]`` table (``client_id``, ``client_secret``). Without the Resend key no code is sent;
without ``[google]`` the Google button is not offered.

**Accounts** (table ``accounts`` of ``<data_root>/app.sqlite3``), one per e-mail address, and three roles:

``admin``    only an address listed in ``admin_emails``; reaches everything. No page or command can make an admin,
             and taking an address off the list takes the role away at once.
``manager``  sees every recording, works on any of them like a labeler, and gives recordings to labelers.
``labeler``  sees only the one recording given to them (table ``recording_labeler``: one labeler per recording, one
             recording per labeler), or none.

The admin adds and removes manager and labeler accounts (Users page, ``/api/accounts``; or ``python -m de2 user``).
Removing an account ends its sessions and its assignment at once. Sessions are random tokens held only by the
browser's cookie; the database keeps their SHA-256. A session lasts ``SIGNIN_EMAIL_SESSION_H`` after a code and
``SIGNIN_GOOGLE_SESSION_H`` after Google; every request re-reads the account, so a change of role applies at once.

Every page and API route needs a signed-in user except the sign-in page, its files and the sign-in routes
(``PUBLIC``). Calls that change something must carry ``X-Requested-With: de2`` (the pages' ``api()`` sends it): with
the cookie's SameSite=Lax this keeps another site's page from acting as the signed-in user.

**Viewing as someone** (admins only; docs/REDESIGN.md section 9): the admin's own session carries "viewing as <account>"
(``account_sessions.viewing_as``). ``Auth.resolve`` is THE place that says who a request is: it returns the real user
(the session's) and the effective user (the viewed account while viewing, else the real user). The gate puts the
effective one in ``request.state.user``, which every page and route reads, so they behave for the viewed account
without knowing about the mode; ``request.state.real_user`` is the session's. While viewing, the gate refuses every
call that is not a read (``view_allows``: HTTP method, plus the few POSTs that compute and store nothing) with
``view_as.read_only``; the view-as routes themselves (``VIEW_AS_API``: the list, start, exit) are judged on the real
user. The mode ends with the session, at Exit, and at the next request when the viewed account is gone or the real
user is no longer an admin (said once by ``/api/me``). No session of the viewed account is created.

``dev`` mode (``python -m de2 serve --dev``, 127.0.0.1 only): no sign-in; everybody is the admin ``local``; no viewing
as someone (there are no sessions).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import math
import re
import secrets
import sqlite3
import threading
import time
import tomllib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import quote, unquote, urlencode

from fastapi import Body, FastAPI, Request, Response
from fastapi.responses import FileResponse, RedirectResponse

from .. import config
from .errors import AppError, response

LOGGER = logging.getLogger("de2.web.auth")
COOKIE = "de2_session"
OAUTH_COOKIE = "de2_oauth"
HEADER, HEADER_VALUE = "x-requested-with", "de2"
LANGUAGES = ("en", "es")
ROLES = ("admin", "manager", "labeler")
GIVEN_ROLES = ("manager", "labeler")  # the roles an account can be given; admin comes only from signin.toml
SETTINGS_FILE = "signin.toml"
RESEND_URL = "https://api.resend.com/emails"
GOOGLE_AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
PUBLIC = re.compile(r"^/(login|oauth2callback|auth/google|api/login/(options|code|verify)|"
                    r"static/(style\.css|i18n\.js|i18n\.json|login\.js))$")
LOCAL = {"id": 0, "name": "local", "display": "local", "email": None, "role": "admin", "language": None, "active": 1}
_R = r"/api/r/[^/]+"
# What a labeler may call: (methods, path); a manager may call these on every recording, plus MANAGER_API. A route not
# listed in either is the admin's. people / log are api_state.py's; every edit goes through api_edit.py (edit/*,
# prompt/*).
LABELER_API = [(methods.split(), re.compile(f"^{path}$")) for methods, path in (
    ("GET POST", r"/api/me"), ("POST", r"/api/logout"), ("GET", r"/api/recordings"),
    ("POST", r"/api/client-error"),  # a browser-side error report (errors.py)
    ("POST", r"/api/presence"),  # the page's activity signal (timespent.py); GET /api/time-spent is the admin's
    ("GET", r"/api/guide"), ("GET", r"/api/guide/images/[^/]+"),  # the labelers' guide (guide.py)
    ("GET", _R + r"/(summary|crop|room|dets|frame|activity)"),
    ("POST", _R + r"/(crops|prefetch)"),  # prefetch: a hint of images to make ahead of time (GET: the admin's)
    ("GET", _R + r"/(people|log|epoch)"),
    ("GET", _R + r"/done"),
    # the edit tools (api_edit.py): edit/overrides is the admin's
    ("GET", _R + r"/edit/(catalogue|person/\d+|sight|quality|about|reasons|someone-else|split-suggest)"),
    # the tools' pages (api_edit.py, de2.looks): no score or path for a labeler
    ("GET", _R + r"/edit/(verdicts|step|strip|thumbs|agreement|suggest|people|gap|unassigned|unassigned-refresh|"
                 r"more-images|split-parts|lookalikes|"
                 r"neighbours|purity|track-instant)"),
    ("GET", _R + r"/edit/(follow-up|recent|undo-preview)"),
    ("POST", _R + r"/edit/(preview|commit|undo)"),
    ("GET", _R + r"/prompt/(next|show|open|status|aside)"),
    ("POST", _R + r"/prompt/(skip|unsure|dismiss)"),
)]
# Viewing as someone: the list of accounts, start (or replace the account viewed) and exit. Always reachable while
# viewing, and judged on the REAL user (an admin), never on the account viewed.
VIEW_AS_API = re.compile(r"^/api/view-as(/users|/exit)?$")
READS = ("GET", "HEAD", "OPTIONS")
# What is not a read but stores nothing, so it works while viewing as someone: a preview of an edit (de2.edits.preview
# changes nothing), images made into the cache, a prefetch hint (memory, per browser), a browser-side error report
# (the error log, under the real user), signing out (ends the admin's own session, and the mode with it). Every other
# call that is not a read is refused while viewing, whatever route adds it later. No GET route stores anything
# (checked 2026-12-08: the prompt, edit and publish reads only compute; the questions engine's per-user sticky
# reference changes only on an answer or a skip, both POST).
VIEW_ONLY_CALLS = [(methods.split(), re.compile(f"^{path}$")) for methods, path in (
    ("POST", r"/api/logout"), ("POST", r"/api/client-error"),
    ("POST", _R + r"/(edit/preview|crops|prefetch)"),
)]
MANAGER_API = [(methods.split(), re.compile(f"^{path}$")) for methods, path in (
    ("GET", r"/api/accounts"),  # the labelers, to give recordings to
    ("POST", _R + r"/labeler"),
    ("POST", _R + r"/prompt/(cant-tell|reopen)"),  # set-aside questions: a pair nobody can tell (de2.aside)
)]
SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,         -- lower case; what the pages and the statement log call the person
    role TEXT NOT NULL,                 -- manager | labeler; admin only for an address in signin.toml admin_emails
    language TEXT,
    created REAL NOT NULL,
    by TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS account_sessions (
    token TEXT PRIMARY KEY,             -- SHA-256 of the cookie's token
    account_id INTEGER NOT NULL,
    method TEXT NOT NULL,               -- google | email
    created REAL NOT NULL,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS recording_labeler (
    dataset TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL UNIQUE,     -- accounts.id; a labeler works on one recording at a time
    by TEXT NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS user_activity (  -- the page's activity signal, append-only (timespent.py)
    id INTEGER PRIMARY KEY,
    user TEXT NOT NULL,                 -- the signed-in person's e-mail, the name the statement log records (kept
                                        -- when the account is removed; never a viewed-as user)
    dataset TEXT NOT NULL,              -- the recording in the page's address; '' outside a recording
    page TEXT NOT NULL,                 -- config.ACTIVITY_PAGES; nothing else about the page
    ts REAL NOT NULL                    -- the server's clock (epoch s)
);
CREATE INDEX IF NOT EXISTS user_activity_key ON user_activity(user, dataset, ts);
"""

# Viewing as someone, on the admin's own session row: the account viewed (accounts.id; NULL: not viewing), the page
# the admin was on when it started (where Exit returns), and why it ended by itself (said once by /api/me; JSON
# {code}).
SESSION_VIEW_COLUMNS = (("viewing_as", "INTEGER"), ("viewing_back", "TEXT"), ("view_ended", "TEXT"))

Sender = Callable[[str, str, "Settings"], Awaitable[None]]


def normalize_email(email: str) -> str:
    """GymView's rule: trimmed, case-folded, one @, a dot in the domain, no spaces, at most 254 characters."""
    email = str(email or "").strip().casefold()
    local, _, domain = email.partition("@")
    if (not local or not domain or "@" in domain or "." not in domain or len(email) > 254
            or any(ch.isspace() for ch in email)):
        raise ValueError("not an e-mail address")
    return email


def safe_next(target: str | None) -> str:
    """Only a path of this site; never a scheme, a host or a protocol-relative URL."""
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return "/"
    return target


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Settings:
    admin_emails: frozenset = frozenset()
    email_from: str = "Autofit Data Engine <login@getautofit.com>"
    public_url: str | None = None
    resend_api_key: str | None = None
    google_client_id: str | None = None
    google_client_secret: str | None = None

    @property
    def google(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    @property
    def email(self) -> bool:
        return bool(self.resend_api_key)

    @classmethod
    def parse(cls, text: str) -> "Settings":
        raw = tomllib.loads(text)
        admins = set()
        for item in raw.get("admin_emails") or []:
            try:
                admins.add(normalize_email(item))
            except ValueError:
                LOGGER.warning("%s: admin_emails holds something that is not an e-mail address", SETTINGS_FILE)
        google = raw.get("google") if isinstance(raw.get("google"), dict) else {}
        text_or_none = lambda v: str(v) if v else None  # noqa: E731
        return cls(admin_emails=frozenset(admins),
                   email_from=str(raw.get("email_from") or cls.email_from),
                   public_url=text_or_none(raw.get("public_url")),
                   resend_api_key=text_or_none(raw.get("resend_api_key")),
                   google_client_id=text_or_none(google.get("client_id")),
                   google_client_secret=text_or_none(google.get("client_secret")))


class SettingsFile:
    """``<data_root>/signin.toml``, re-read whenever it changes. Missing or unreadable: no admin, no sign-in method
    (fails closed)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stamp: tuple | None = None
        self._settings = Settings()

    def get(self) -> Settings:
        with self._lock:
            try:
                stat = self.path.stat()
            except OSError:
                self._stamp, self._settings = None, Settings()
                return self._settings
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp != self._stamp:
                try:
                    self._settings = Settings.parse(self.path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    LOGGER.exception("%s cannot be read: nobody can sign in", self.path)
                    self._settings = Settings()
                self._stamp = stamp
            return self._settings


# --------------------------------------------------------------------------- accounts
class Book:
    """The accounts database (``<data_root>/app.sqlite3``). One connection per use: ``with Book(root, admins) as b``.
    ``admins``: the addresses of ``admin_emails``."""

    def __init__(self, data_root: Path, admins=frozenset()):
        self.admins = frozenset(admins)
        self.path = Path(data_root) / "app.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        have = {r["name"] for r in self.connection.execute("PRAGMA table_info(account_sessions)")}
        for column, kind in SESSION_VIEW_COLUMNS:
            if column not in have:  # an older database: the columns of viewing as someone are added once
                try:
                    self.connection.execute(f"ALTER TABLE account_sessions ADD COLUMN {column} {kind}")
                except sqlite3.OperationalError:  # another connection added it meanwhile
                    pass
        self.connection.commit()

    def __enter__(self) -> "Book":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _rows(self, sql: str, parameters=()) -> list[dict]:
        return [dict(row) for row in self.connection.execute(sql, parameters)]

    # ------------------------------------------------------------------ who someone is
    def role_of(self, row: dict) -> str | None:
        """The role in force: admin for a listed address, else the stored manager / labeler; None for no access (an
        admin row whose address left the list)."""
        if row["email"] in self.admins:
            return "admin"
        return row["role"] if row["role"] in GIVEN_ROLES else None

    def public(self, row: dict) -> dict:
        return {"id": row["id"], "name": row["email"], "display": row["email"], "email": row["email"],
                "role": self.role_of(row), "language": row.get("language"), "active": 1}

    def account(self, email: str | None = None, account_id: int | None = None) -> dict | None:
        if account_id is not None:
            rows = self._rows("SELECT * FROM accounts WHERE id = ?", (account_id,))
        else:
            rows = self._rows("SELECT * FROM accounts WHERE email = ?", (str(email or "").strip().casefold(),))
        return rows[0] if rows else None

    # what the gate uses: a user dict of the existing shape (id, name, display, role, language, active)
    def user(self, name: str | None = None, user_id: int | None = None) -> dict | None:
        row = self.account(name, user_id)
        return self.public(row) if row is not None and self.role_of(row) else None

    def may_sign_in(self, email: str) -> bool:
        if email in self.admins:
            return True
        row = self.account(email)
        return row is not None and self.role_of(row) is not None

    def accounts(self) -> list[dict]:
        """Every account that may sign in, admins first; a listed admin who never signed in is shown too (id None)."""
        rows = [self.public(r) for r in self._rows("SELECT * FROM accounts ORDER BY email")]
        rows = [r for r in rows if r["role"]]
        seen = {r["email"] for r in rows}
        rows += [{"id": None, "name": e, "display": e, "email": e, "role": "admin", "language": None, "active": 1}
                 for e in sorted(self.admins - seen)]
        for r in rows:
            r["recording"] = self.recording_of(r["id"]) if r["role"] == "labeler" else None
        order = {role: i for i, role in enumerate(ROLES)}
        return sorted(rows, key=lambda r: (order[r["role"]], r["email"]))

    # ------------------------------------------------------------------ the admin's changes
    def add(self, email: str, role: str, by: str) -> dict:
        try:
            email = normalize_email(email)
        except ValueError:
            raise AppError(422, "account.bad_email") from None
        if role not in GIVEN_ROLES:
            raise AppError(422, "account.bad_role")
        if email in self.admins:
            raise AppError(409, "account.is_admin", email=email)
        old = self.account(email)
        if old is not None:
            if self.role_of(old) is not None:
                raise AppError(409, "account.exists", email=email)
            self.connection.execute("DELETE FROM accounts WHERE id = ?", (old["id"],))  # a former admin's row
        self.connection.execute("INSERT INTO accounts(email, role, created, by) VALUES (?, ?, ?, ?)",
                                (email, role, time.time(), by))
        self.connection.commit()
        return self.public(self.account(email))

    def _changeable(self, account_id: int) -> dict:
        row = self.account(account_id=account_id)
        if row is None or self.role_of(row) is None:
            raise AppError(404, "account.unknown")
        if self.role_of(row) == "admin":
            raise AppError(409, "account.is_admin", email=row["email"])
        return row

    def set_role(self, account_id: int, role: str) -> dict:
        row = self._changeable(account_id)
        if role not in GIVEN_ROLES:
            raise AppError(422, "account.bad_role")
        self.connection.execute("UPDATE accounts SET role = ? WHERE id = ?", (role, account_id))
        if role != "labeler":  # only a labeler is given a recording
            self.connection.execute("DELETE FROM recording_labeler WHERE user_id = ?", (account_id,))
        self.connection.commit()
        return self.public(self.account(account_id=account_id))

    def remove(self, account_id: int) -> dict:
        """The account, its sessions and its recording go at once; its answers stay in the recordings' logs."""
        row = self._changeable(account_id)
        for sql in ("DELETE FROM account_sessions WHERE account_id = ?", "DELETE FROM recording_labeler WHERE user_id = ?",
                    "DELETE FROM accounts WHERE id = ?"):
            self.connection.execute(sql, (account_id,))
        self.connection.commit()
        return {"id": account_id, "email": row["email"]}

    def set_language(self, account_id: int, language: str) -> dict:
        self.connection.execute("UPDATE accounts SET language = ? WHERE id = ?", (language, account_id))
        self.connection.commit()
        return self.public(self.account(account_id=account_id))

    # ------------------------------------------------------------------ sessions
    def start_session(self, email: str, method: str, hours: float, now: float | None = None) -> tuple[str, dict]:
        """A new session for an address that may sign in (a listed admin gets their row on first sign-in)."""
        now = time.time() if now is None else now
        email = normalize_email(email)
        if email in self.admins:
            self.connection.execute("INSERT INTO accounts(email, role, created, by) VALUES (?, 'admin', ?, 'signin.toml') "
                                    "ON CONFLICT(email) DO NOTHING", (email, now))
        row = self.account(email)
        if row is None or self.role_of(row) is None:
            raise AppError(401, "auth.required")
        token = secrets.token_urlsafe(32)
        self.connection.execute("DELETE FROM account_sessions WHERE expires < ?", (now,))
        self.connection.execute("INSERT INTO account_sessions(token, account_id, method, created, expires) "
                                "VALUES (?, ?, ?, ?, ?)", (_digest(token), row["id"], method, now, now + hours * 3600))
        self.connection.commit()
        return token, self.public(row)

    def session(self, token: str | None, now: float | None = None) -> tuple[dict, dict] | None:
        """(the session's user, its viewing columns {viewing_as, viewing_back}) or None for no valid session."""
        if not token:
            return None
        now = time.time() if now is None else now
        rows = self._rows("SELECT a.*, s.viewing_as AS s_viewing_as, s.viewing_back AS s_viewing_back "
                          "FROM account_sessions s JOIN accounts a ON a.id = s.account_id "
                          "WHERE s.token = ? AND s.expires > ?", (_digest(token), now))
        if not rows or self.role_of(rows[0]) is None:
            return None
        row = rows[0]
        return self.public(row), {"viewing_as": row["s_viewing_as"], "viewing_back": row["s_viewing_back"]}

    def set_view(self, token: str, account_id: int | None, back: str | None = None, ended: dict | None = None) -> None:
        """Start (``account_id``), replace or end (None) viewing as someone on this session; ``ended``: why it ended
        by itself, for ``/api/me`` to say once."""
        self.connection.execute("UPDATE account_sessions SET viewing_as = ?, viewing_back = ?, view_ended = ? "
                                "WHERE token = ?", (account_id, back if account_id is not None else None,
                                                    json.dumps(ended) if ended else None, _digest(token)))
        self.connection.commit()

    def take_view_ended(self, token: str | None) -> dict | None:
        """Why viewing as someone ended by itself on this session, once (then forgotten)."""
        if not token:
            return None
        rows = self._rows("SELECT view_ended FROM account_sessions WHERE token = ?", (_digest(token),))
        if not rows or not rows[0]["view_ended"]:
            return None
        self.connection.execute("UPDATE account_sessions SET view_ended = NULL WHERE token = ?", (_digest(token),))
        self.connection.commit()
        try:
            return json.loads(rows[0]["view_ended"])
        except ValueError:
            return None

    def end_session(self, token: str | None) -> None:
        if token:
            self.connection.execute("DELETE FROM account_sessions WHERE token = ?", (_digest(token),))
            self.connection.commit()

    # ------------------------------------------------------------------ the page's activity signal (timespent.py)
    def activity_add(self, user: str, dataset: str, page: str, ts: float, coalesce_s: float) -> bool:
        """Append one signal unless this person already has one for this recording less than ``coalesce_s`` before
        (two tabs, a page that misbehaves). Returns whether a row was written."""
        last = self.connection.execute("SELECT MAX(ts) FROM user_activity WHERE user = ? AND dataset = ?",
                                       (user, dataset)).fetchone()[0]
        if last is not None and abs(ts - last) < coalesce_s:
            return False
        self.connection.execute("INSERT INTO user_activity(user, dataset, page, ts) VALUES (?, ?, ?, ?)",
                                (user, dataset, page, ts))
        self.connection.commit()
        return True

    def activity_rows(self) -> list[tuple]:
        """Every signal as (user, dataset, page, ts)."""
        return [tuple(r) for r in self.connection.execute("SELECT user, dataset, page, ts FROM user_activity")]

    # ------------------------------------------------------------------ one labeler per recording
    def labeler_of(self, dataset: str) -> dict | None:
        rows = self._rows("SELECT user_id FROM recording_labeler WHERE dataset = ?", (dataset,))
        return self.user(user_id=rows[0]["user_id"]) if rows else None

    def recording_of(self, user_id: int | None) -> str | None:
        if user_id is None:
            return None
        rows = self._rows("SELECT dataset FROM recording_labeler WHERE user_id = ?", (user_id,))
        return rows[0]["dataset"] if rows else None

    def assign(self, dataset: str, name: str | None, by: str) -> dict | None:
        """Give ``dataset`` to labeler ``name`` (their e-mail; None: to nobody). Refused when they already have
        another one: they are taken off it first."""
        if name is None:
            self.connection.execute("DELETE FROM recording_labeler WHERE dataset = ?", (dataset,))
            self.connection.commit()
            return None
        user = self.user(name)
        if user is None:
            raise AppError(404, "assign.unknown_user", name=str(name)[:80])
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
        return user


def sees_all(user: dict) -> bool:
    """Admins and managers see every recording; a labeler only their own."""
    return user["role"] in ("admin", "manager")


def may_see(book: Book, user: dict, dataset: str) -> bool:
    return sees_all(user) or book.recording_of(user["id"]) == dataset


def view_allows(method: str, path: str) -> bool:
    """While viewing as someone: reads, and the calls that store nothing (``VIEW_ONLY_CALLS``)."""
    if method in READS:
        return True
    return any(method in methods and pattern.match(path) for methods, pattern in VIEW_ONLY_CALLS)


def may_call(user: dict, method: str, path: str) -> bool:
    if user["role"] == "admin":
        return True
    allowed = LABELER_API + (MANAGER_API if user["role"] == "manager" else [])
    return any(method in methods and pattern.match(path) for methods, pattern in allowed)


# --------------------------------------------------------------------------- e-mailed codes
@dataclass
class _Code:
    digest: bytes
    expires: float
    attempts: int = 0


@dataclass
class CodeStore:
    """One-time sign-in codes, only in this process's memory, stored as salted hashes (GymView's ``CodeStore``)."""
    clock: Callable[[], float] = time.monotonic
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _codes: dict = field(default_factory=dict)
    _requested: dict = field(default_factory=dict)  # every address asked for, with or without an account
    _sent: deque = field(default_factory=deque)
    _salt: bytes = field(default_factory=lambda: secrets.token_bytes(16))

    def _digest(self, email: str, code: str) -> bytes:
        return hashlib.sha256(self._salt + email.encode() + b"\0" + code.encode()).digest()

    def throttle(self, email: str) -> None:
        """At most one request per address per ``SIGNIN_CODE_RESEND_S``, the same for every address."""
        now = self.clock()
        window = config.SIGNIN_CODE_RESEND_S
        with self._lock:
            last = self._requested.get(email)
            if last is not None and now - last < window:
                raise AppError(429, "login.wait", count=max(1, math.ceil(window - (now - last))))
            if len(self._requested) > 10_000:
                self._requested = {k: v for k, v in self._requested.items() if now - v < window}
            self._requested[email] = now

    def issue(self, email: str) -> str | None:
        """A new code, or None once ``SIGNIN_MAX_CODES_PER_HOUR`` have been sent in the last hour."""
        now = self.clock()
        with self._lock:
            while self._sent and now - self._sent[0] > 3600:
                self._sent.popleft()
            if len(self._sent) >= config.SIGNIN_MAX_CODES_PER_HOUR:
                return None
            code = "".join(secrets.choice("0123456789") for _ in range(config.SIGNIN_CODE_LENGTH))
            self._codes[email] = _Code(self._digest(email, code), now + config.SIGNIN_CODE_TTL_MIN * 60)
            self._sent.append(now)
            return code

    def forget(self, email: str) -> None:
        """After a failed delivery: drop the code and let the address ask again at once."""
        with self._lock:
            self._codes.pop(email, None)
            self._requested.pop(email, None)

    def verify(self, email: str, code: str) -> bool:
        now = self.clock()
        with self._lock:
            entry = self._codes.get(email)
            if entry is None or entry.expires < now:
                self._codes.pop(email, None)
                return False
            entry.attempts += 1
            if hmac.compare_digest(entry.digest, self._digest(email, str(code).strip())):
                del self._codes[email]
                return True
            if entry.attempts >= config.SIGNIN_MAX_CODE_ATTEMPTS:
                del self._codes[email]
            return False


async def resend_send(email: str, code: str, settings: Settings) -> None:
    """The code by e-mail through Resend (the sending domain GymView uses)."""
    import httpx
    if not settings.resend_api_key:
        raise RuntimeError("no Resend API key in signin.toml")
    minutes = round(config.SIGNIN_CODE_TTL_MIN)
    text = (f"Your Data Engine sign-in code is {code}\n\n"
            f"It expires in {minutes} minutes. If you did not request it, you can ignore this email.")
    html = (f"<p>Your Data Engine sign-in code is</p><p style=\"font-size:28px;font-weight:600;letter-spacing:4px\">"
            f"{code}</p><p>It expires in {minutes} minutes. If you did not request it, you can ignore this email.</p>")
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0), trust_env=False) as client:
        reply = await client.post(RESEND_URL, headers={"Authorization": f"Bearer {settings.resend_api_key}"},
                                  json={"from": settings.email_from, "to": [email],
                                        "subject": f"Data Engine sign-in code: {code}", "text": text, "html": html})
    if reply.status_code >= 300:
        LOGGER.error("Resend refused a sign-in e-mail (HTTP %s): %s", reply.status_code, reply.text[:300])
        raise RuntimeError("the sign-in e-mail could not be sent")


# --------------------------------------------------------------------------- Google
def google_claims(id_token: str, settings: Settings, nonce: str) -> dict | None:
    """The claims of an ID token received straight from Google's token endpoint over TLS (OpenID Connect Core 3.1.3.7:
    TLS validation may stand in for the signature), checked for issuer, audience, expiry, nonce and a verified
    address. None when anything is off."""
    try:
        payload = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        return None
    audience = claims.get("aud")
    audiences = audience if isinstance(audience, list) else [audience]
    ok = (isinstance(claims, dict) and claims.get("iss") in GOOGLE_ISSUERS and settings.google_client_id in audiences
          and isinstance(claims.get("exp"), (int, float)) and claims["exp"] > time.time()
          and isinstance(claims.get("sub"), str) and bool(claims["sub"])
          and hmac.compare_digest(str(claims.get("nonce") or ""), nonce)
          and claims.get("email_verified") is True and isinstance(claims.get("email"), str))
    return claims if ok else None


async def google_exchange(code: str, redirect_uri: str, settings: Settings) -> str | None:
    """The authorization code for an ID token (None when Google refuses)."""
    import httpx
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0), trust_env=False) as client:
        reply = await client.post(GOOGLE_TOKEN, data={
            "code": code, "client_id": settings.google_client_id, "client_secret": settings.google_client_secret,
            "redirect_uri": redirect_uri, "grant_type": "authorization_code"})
    if reply.status_code != 200:
        LOGGER.warning("Google refused the sign-in code (HTTP %s)", reply.status_code)
        return None
    return reply.json().get("id_token")


# --------------------------------------------------------------------------- the gate and the routes
class Auth:
    """The gate and the account routes of one app. ``send_code`` and ``exchange`` are Resend and Google; tests
    replace them."""

    def __init__(self, data_root: Path, dev: bool, static: Path, send_code: Sender | None = None,
                 exchange: Callable[[str, str, Settings], Awaitable[str | None]] | None = None):
        self.data_root, self.dev, self.static = Path(data_root), dev, static
        self.settings_file = SettingsFile(self.data_root / SETTINGS_FILE)
        self.codes = CodeStore()
        self.send_code = send_code or resend_send
        self.exchange = exchange or google_exchange
        self._deliveries: set = set()

    def settings(self) -> Settings:
        return self.settings_file.get()

    def book(self) -> Book:
        return Book(self.data_root, self.settings().admin_emails)

    def install(self, app: FastAPI) -> None:
        @app.middleware("http")
        async def gate(request: Request, call_next):
            path, method = request.url.path, request.method.upper()
            request.state.user = request.state.real_user = request.state.view = None
            api = path.startswith("/api/")
            if api and method not in ("GET", "HEAD", "OPTIONS") and request.headers.get(HEADER, "") != HEADER_VALUE:
                return response(403, "error.forbidden_origin")
            if self.dev:
                request.state.user = request.state.real_user = dict(LOCAL)
                request.state.view = None
                return headers(await call_next(request), path)
            if PUBLIC.match(path):
                return headers(await call_next(request), path)
            with self.book() as book:
                who = self.resolve(book, request.cookies.get(COOKIE))
            if who is None:
                return refuse(api, path, 401, "auth.required")
            real, user, view = who
            request.state.user, request.state.real_user, request.state.view = user, real, view
            if api and VIEW_AS_API.match(path):  # the banner's list, start and Exit: the REAL user's, an admin's
                if real["role"] != "admin":
                    return viewing(headers(response(403, "auth.admin_only"), path), view)
            elif view is not None and api and not view_allows(method, path):  # nothing is saved while viewing
                return viewing(headers(response(403, "view_as.read_only", name=view["name"]), path), view)
            elif api and not may_call(user, method, path):
                return viewing(headers(response(403, "auth.admin_only"), path), view)
            return viewing(headers(await call_next(request), path), view)

        def viewing(result, view):
            """Every signed-in API answer says whom this session views (a page compares it with what it drew: another
            tab may have started or ended the mode)."""
            result.headers["X-De2-Viewing"] = str(view["id"]) if view else "-"
            return result

        def refuse(api: bool, path: str, status: int, code: str):
            if api:
                return headers(response(status, code), path)
            return RedirectResponse(f"/login?next={quote(path)}", status_code=303)

        def headers(result, path: str):
            if path.startswith("/static/"):
                result.headers.setdefault("Cache-Control", "no-cache")  # revalidated (ETag): a new version shows at once
            if path.startswith("/api/") or path in ("/login", "/oauth2callback", "/auth/google"):
                result.headers.setdefault("Cache-Control", "no-store")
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

        def set_session(reply: Response, request: Request, token: str, hours: float) -> None:
            reply.set_cookie(COOKIE, token, max_age=int(hours * 3600), httponly=True, samesite="lax",
                             secure=secure(request), path="/")

        def redirect_uri(request: Request) -> str:
            """``public_url`` + /oauth2callback, else the address the browser used (cloudflared passes the public host
            and ``X-Forwarded-Proto``). Google accepts only the redirect URIs registered for the client."""
            base = self.settings().public_url
            if not base:
                scheme = "https" if secure(request) else request.url.scheme
                base = f"{scheme}://{request.headers.get('host') or request.url.netloc}"
            return base.rstrip("/") + "/oauth2callback"

        @app.get("/login", include_in_schema=False)
        def login_page():
            if self.dev:
                return RedirectResponse("/", status_code=303)
            return FileResponse(self.static / "login.html", headers={"Cache-Control": "no-cache"})

        @app.get("/api/login/options")
        def login_options() -> dict:
            settings = self.settings()
            return {"google": settings.google, "email": settings.email, "dev": self.dev,
                    "code_minutes": config.SIGNIN_CODE_TTL_MIN}

        # ------------------------------------------------------------------ a code by e-mail
        def body_email(body: dict) -> str:
            try:
                return normalize_email(str(body.get("email") or ""))
            except ValueError:
                raise AppError(422, "login.bad_email") from None

        @app.post("/api/login/code")
        async def code_request(body: dict = Body(...)) -> dict:
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            email = body_email(body)
            self.codes.throttle(email)
            settings = self.settings()
            with self.book() as book:
                known = book.may_sign_in(email)
            # the same answer, status and timing for every address: only one with an account gets a code, generated
            # and sent in the background, so the delivery time does not tell either
            if known and settings.email:
                code = self.codes.issue(email)
                if code is None:
                    LOGGER.warning("hourly limit of sign-in codes reached; no code sent")
                else:
                    task = asyncio.create_task(deliver(email, code, settings))
                    self._deliveries.add(task)
                    task.add_done_callback(self._deliveries.discard)
            return {"sent": True, "minutes": config.SIGNIN_CODE_TTL_MIN}

        async def deliver(email: str, code: str, settings: Settings) -> None:
            try:
                await self.send_code(email, code, settings)
            except Exception:  # noqa: BLE001 - logged only: the requester must not learn the outcome
                LOGGER.exception("a sign-in code could not be sent")
                self.codes.forget(email)

        @app.post("/api/login/verify")
        def code_verify(request: Request, reply: Response, body: dict = Body(...)) -> dict:
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            email = body_email(body)
            # an address without an account never has a code: the same answer as a wrong code
            if not self.codes.verify(email, str(body.get("code") or "")):
                raise AppError(401, "login.bad_code")
            with self.book() as book:
                if not book.may_sign_in(email):
                    raise AppError(401, "login.bad_code")
                token, user = book.start_session(email, "email", config.SIGNIN_EMAIL_SESSION_H)
            set_session(reply, request, token, config.SIGNIN_EMAIL_SESSION_H)
            return {"user": user, "next": safe_next(body.get("next"))}

        # ------------------------------------------------------------------ Google
        @app.get("/auth/google", include_in_schema=False)
        def google_start(request: Request):
            settings = self.settings()
            if self.dev or not settings.google:
                return RedirectResponse("/login?error=login.google_unavailable", status_code=303)
            state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
            target = safe_next(request.query_params.get("next"))
            query = urlencode({"client_id": settings.google_client_id, "redirect_uri": redirect_uri(request),
                               "response_type": "code", "scope": "openid email profile", "state": state,
                               "nonce": nonce, "prompt": "select_account"})
            reply = RedirectResponse(f"{GOOGLE_AUTHORIZE}?{query}", status_code=303)
            reply.set_cookie(OAUTH_COOKIE, f"{state}.{nonce}.{quote(target, safe='')}", max_age=600, httponly=True,
                             samesite="lax", secure=secure(request), path="/oauth2callback")
            return reply

        @app.get("/oauth2callback", include_in_schema=False)
        async def google_callback(request: Request):
            def back(code: str) -> RedirectResponse:
                out = RedirectResponse(f"/login?error={code}", status_code=303)
                out.delete_cookie(OAUTH_COOKIE, path="/oauth2callback")
                return out

            settings = self.settings()
            if self.dev or not settings.google:
                return back("login.google_unavailable")
            held = (request.cookies.get(OAUTH_COOKIE) or "").split(".", 2)
            state, code = request.query_params.get("state", ""), request.query_params.get("code", "")
            if len(held) != 3 or not state or not code or not hmac.compare_digest(held[0], state):
                return back("login.google_failed")
            target = safe_next(unquote(held[2]))
            try:
                id_token = await self.exchange(code, redirect_uri(request), settings)
            except Exception:  # noqa: BLE001 - the network or Google
                LOGGER.warning("Google sign-in failed", exc_info=True)
                id_token = None
            claims = google_claims(id_token, settings, held[1]) if id_token else None
            if claims is None:
                return back("login.google_failed")
            email = normalize_email(claims["email"])
            with self.book() as book:
                if not book.may_sign_in(email):
                    return back("login.unknown_account")
                token, _user = book.start_session(email, "google", config.SIGNIN_GOOGLE_SESSION_H)
            out = RedirectResponse(target, status_code=303)
            out.delete_cookie(OAUTH_COOKIE, path="/oauth2callback")
            set_session(out, request, token, config.SIGNIN_GOOGLE_SESSION_H)
            return out

        # ------------------------------------------------------------------ the signed-in user
        @app.post("/api/logout")
        def logout(request: Request, reply: Response) -> dict:
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            with self.book() as book:
                book.end_session(request.cookies.get(COOKIE))
            reply.delete_cookie(COOKIE, path="/")
            return {"signed_out": True}

        @app.get("/api/me")
        def me(request: Request) -> dict:
            """The effective user (the account viewed, while viewing as someone); ``view``: whom the admin views and
            the admin's own name and language (the banner's, nothing else of the admin); ``view_ended``: once, why the
            mode ended by itself."""
            out = {"user": request.state.user, "dev": self.dev, "view": None, "view_ended": None}
            if self.dev:
                return out
            view, real = request.state.view, request.state.real_user
            if view is not None:
                out["view"] = {**view, "real": {"name": real["display"], "language": real.get("language")}}
            else:
                with self.book() as book:
                    out["view_ended"] = book.take_view_ended(request.cookies.get(COOKIE))
            return out

        # ------------------------------------------------------------------ viewing as someone (admins only)
        @app.get("/api/view-as/users")
        def view_as_users(request: Request) -> dict:
            """The accounts an admin may view as (the header's search box): every account that has signed in or been
            added, except the admin's own. E-mail addresses reach admins only (the gate)."""
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            real = request.state.real_user
            with self.book() as book:
                found = book.accounts()
            return {"users": [{"id": a["id"], "email": a["email"], "role": a["role"]} for a in found
                              if a["id"] is not None and a["id"] != real["id"]]}

        @app.post("/api/view-as")
        def view_as_start(request: Request, body: dict = Body(...)) -> dict:
            """Start viewing as account ``{"id": n}`` (or replace the one viewed; no nesting). ``back``: the admin's
            page, where Exit returns (kept from the first start while one view replaces another). Answers where to
            go: the account's landing, the Recordings page."""
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            real, token = request.state.real_user, request.cookies.get(COOKIE)
            try:
                target_id = int(body.get("id"))
            except (TypeError, ValueError):
                raise AppError(422, "error.invalid", field="id") from None
            if target_id == real["id"]:
                raise AppError(409, "view_as.self")
            with self.book() as book:
                target = book.user(user_id=target_id)
                if target is None:
                    raise AppError(404, "view_as.unknown")
                old = request.state.view
                back = old["back"] if old else safe_next(body.get("back"))
                book.set_view(token, target_id, back)
            LOGGER.info("view as: %s started viewing as %s", real["name"], target["name"])
            return {"to": "/"}

        @app.post("/api/view-as/exit")
        def view_as_exit(request: Request) -> dict:
            """Stop viewing as someone; answers the admin's page from before it started."""
            if self.dev:
                raise AppError(409, "auth.dev_mode")
            view = request.state.view
            with self.book() as book:
                book.set_view(request.cookies.get(COOKIE), None)
            if view is not None:
                LOGGER.info("view as: %s stopped viewing as %s", request.state.real_user["name"], view["name"])
            return {"to": view["back"] if view else "/"}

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
                return {"user": book.set_language(user["id"], language)}

        # ------------------------------------------------------------------ accounts (the Users page)
        def admin(request: Request) -> dict:
            user = request.state.user
            if user is None or user["role"] != "admin":
                raise AppError(403, "auth.admin_only")
            return user

        @app.get("/api/accounts")
        def accounts(request: Request) -> dict:
            """Admin: every account with its role and recording. Manager: the labelers (to give recordings to)."""
            user = request.state.user
            with self.book() as book:
                found = book.accounts()
            if user["role"] != "admin":
                found = [a for a in found if a["role"] == "labeler"]
            return {"accounts": found}

        @app.post("/api/accounts")
        def add_account(request: Request, body: dict = Body(...)) -> dict:
            """Admin: a new manager or labeler account, ``{"email": ..., "role": "manager" | "labeler"}``."""
            who = admin(request)
            with self.book() as book:
                return {"account": book.add(str(body.get("email") or ""), str(body.get("role") or ""), by=who["name"])}

        @app.post("/api/accounts/{account_id}/role")
        def account_role(request: Request, account_id: int, body: dict = Body(...)) -> dict:
            admin(request)
            with self.book() as book:
                return {"account": book.set_role(account_id, str(body.get("role") or ""))}

        @app.delete("/api/accounts/{account_id}")
        def remove_account(request: Request, account_id: int) -> dict:
            admin(request)
            with self.book() as book:
                return {"removed": book.remove(account_id)}

    # ------------------------------------------------------------------ who a request is
    def resolve(self, book: Book, token: str | None) -> tuple[dict, dict, dict | None] | None:
        """THE answer to "who is this request's user": (real, effective, view) or None for no valid session. ``real``
        is the session's account; ``effective`` the account viewed while the admin views as someone (its identity,
        role, language: everything a page or route reads), else ``real``; ``view`` {id, name, role, back} or None.
        Checked here at every request: the real user must still be an admin and the account viewed must still exist,
        else the mode ends now (said once by /api/me)."""
        found = book.session(token)
        if found is None:
            return None
        real, held = found
        if held["viewing_as"] is None:
            return real, real, None
        target = book.user(user_id=held["viewing_as"])
        if real["role"] != "admin" or target is None:
            book.set_view(token, None, ended={"code": "view_as.ended.not_admin" if real["role"] != "admin"
                                              else "view_as.ended.gone"})
            LOGGER.info("view as: %s no longer views as account %s", real["name"], held["viewing_as"])
            return real, real, None
        return real, target, {"id": target["id"], "name": target["display"], "role": target["role"],
                              "back": held["viewing_back"] or "/users"}

    # ------------------------------------------------------------------ used by recording routes
    def check(self, request: Request, dataset: str, known: list[str]) -> None:
        """404 ``recording.unknown`` unless ``dataset`` exists and the signed-in user may see it."""
        user = request.state.user
        if dataset not in known or user is None:
            raise AppError(404, "recording.unknown", recording=dataset[:120])
        if self.dev or sees_all(user):
            return
        with self.book() as book:
            if not may_see(book, user, dataset):
                raise AppError(404, "recording.unknown", recording=dataset[:120])  # as for one that does not exist
