"""Accounts, sessions and who works on which dataset.

Three roles (owner's design, 2026-11-23):

``admin``      sets a dataset up (calibration, stream layout, time alignment, operator decisions), runs the engine,
               publishes; sees and may do everything.
``validator``  external; the final check once a labeler is done. May do label work on the datasets given to them.
``labeler``    external; one dataset at a time. Sees only their work: what to do now, the task screens, the people
               as built so far.

Accounts are created by an admin (``data-engine user add``, or the Users page); there is no sign-up. Passwords are
stored as scrypt hashes, sessions as the SHA-256 of a random token that only the browser's cookie holds. All of it
lives in ``<data_root>/app.sqlite3``, next to the dataset workspaces and outside every one of them: a dataset's own
database knows a user only as the name recorded with an answer.

One dataset per person (owner, 2026-11-23): a dataset has at most one labeler, and a labeler has at most one dataset
*in hand* - a dataset in a stage that waits for the labeler. While that dataset waits for the engine or the
validator, the labeler may be given the next one; it comes back to them afterwards.

Stages of a dataset, in the order of the work:

``setup``      the admin prepares it; nobody else sees it
``people``     the labeler builds people (only those screens are offered)
``engine``     waits for an engine round that applies the answers
``questions``  the labeler answers the questions the round raised
``check``      the validator's final check
``handover``   checked; back with the admin
``published``  done
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

ROLES = ("admin", "validator", "labeler")
LANGUAGES = ("en", "es")
STAGES = ("setup", "people", "engine", "questions", "check", "handover", "published")
LABELER_STAGES = ("people", "questions")  # the dataset is in the labeler's hands
NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,39}$")
MIN_PASSWORD = 10
SESSION_DAYS = 14
MAX_FAILURES, LOCK_SECONDS = 5, 300
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,          -- what they sign in with, lower case
    display TEXT NOT NULL,              -- what the pages call them
    role TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'en',
    password TEXT NOT NULL,             -- scrypt$n$r$p$salt$hash
    active INTEGER NOT NULL DEFAULT 1,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,             -- SHA-256 of the cookie's token
    user_id INTEGER NOT NULL,
    created REAL NOT NULL,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS failures (name TEXT NOT NULL, time REAL NOT NULL);
CREATE TABLE IF NOT EXISTS assignments (
    dataset_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL DEFAULT 'setup',
    labeler INTEGER,                    -- users.id
    validator INTEGER,
    updated REAL NOT NULL,
    history TEXT NOT NULL DEFAULT '[]'  -- JSON: [{time, by, what}]
);
"""


class AccountError(ValueError):
    """A request that cannot be carried out; the message is fit to show."""


def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"a password needs {MIN_PASSWORD} characters or more")
    salt = os.urandom(16)
    key = hashlib.scrypt(password.encode("utf-8"), salt=salt, dklen=32, **_SCRYPT)
    return "$".join(["scrypt", str(_SCRYPT["n"]), str(_SCRYPT["r"]), str(_SCRYPT["p"]),
                     base64.b64encode(salt).decode(), base64.b64encode(key).decode()])


def check_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, key = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(key)
        found = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt), dklen=len(expected),
                               n=int(n), r=int(r), p=int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(found, expected)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Accounts:
    """The application database. One connection per use (``with Accounts(site) as accounts``)."""

    def __init__(self, data_root: Path):
        self.path = Path(data_root) / "app.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)

    def __enter__(self) -> "Accounts":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _rows(self, sql: str, parameters=()) -> list[dict]:
        return [dict(row) for row in self.connection.execute(sql, parameters)]

    # ------------------------------------------------------------------ users
    @staticmethod
    def public(user: dict) -> dict:
        """A user without the password hash."""
        return {key: user[key] for key in ("id", "name", "display", "role", "language", "active", "created") if key in user}

    def any_users(self) -> bool:
        return bool(self._rows("SELECT 1 FROM users LIMIT 1"))

    def user(self, name: str | None = None, user_id: int | None = None) -> dict | None:
        rows = (self._rows("SELECT * FROM users WHERE id = ?", (user_id,)) if user_id is not None
                else self._rows("SELECT * FROM users WHERE name = ?", ((name or "").strip().lower(),)))
        return rows[0] if rows else None

    def users(self) -> list[dict]:
        return [self.public(row) for row in self._rows("SELECT * FROM users ORDER BY role, name")]

    def add_user(self, name: str, password: str, role: str, *, display: str = "", language: str = "en") -> dict:
        name = (name or "").strip().lower()
        if not NAME.match(name):
            raise AccountError("a name is 2 to 40 characters: lower-case letters, digits, dot, dash or underscore")
        if role not in ROLES:
            raise AccountError(f"role must be one of {', '.join(ROLES)}")
        if language not in LANGUAGES:
            raise AccountError(f"language must be one of {', '.join(LANGUAGES)}")
        if self.user(name) is not None:
            raise AccountError(f"there already is a user '{name}'")
        self.connection.execute("INSERT INTO users(name, display, role, language, password, created) VALUES (?, ?, ?, ?, ?, ?)",
                                (name, (display or name).strip()[:60], role, language, hash_password(password), time.time()))
        self.connection.commit()
        return self.public(self.user(name))

    def update_user(self, name: str, *, password: str | None = None, role: str | None = None, language: str | None = None,
                    display: str | None = None, active: bool | None = None) -> dict:
        user = self.user(name)
        if user is None:
            raise AccountError(f"no user '{name}'")
        if role is not None and role not in ROLES:
            raise AccountError(f"role must be one of {', '.join(ROLES)}")
        if language is not None and language not in LANGUAGES:
            raise AccountError(f"language must be one of {', '.join(LANGUAGES)}")
        last_admin = user["role"] == "admin" and user["active"] and not self._rows(
            "SELECT 1 FROM users WHERE role = 'admin' AND active = 1 AND id != ?", (user["id"],))
        if last_admin and ((role is not None and role != "admin") or active is False):
            raise AccountError("this is the only active admin")
        changes: dict[str, Any] = {}
        if password is not None:
            changes["password"] = hash_password(password)
        if role is not None:
            changes["role"] = role
        if language is not None:
            changes["language"] = language
        if display is not None:
            changes["display"] = display.strip()[:60] or user["name"]
        if active is not None:
            changes["active"] = int(bool(active))
        if changes:
            self.connection.execute(f"UPDATE users SET {', '.join(f'{key} = ?' for key in changes)} WHERE id = ?",
                                    (*changes.values(), user["id"]))
        if password is not None or active is False or (role is not None and role != user["role"]):
            self.connection.execute("DELETE FROM sessions WHERE user_id = ?", (user["id"],))  # sign in again
        self.connection.commit()
        return self.public(self.user(user_id=user["id"]))

    # ------------------------------------------------------------------ signing in
    def locked(self, name: str, now: float | None = None) -> float:
        """Seconds until ``name`` may try again (0: now)."""
        now = time.time() if now is None else now
        rows = self._rows("SELECT time FROM failures WHERE name = ? AND time > ? ORDER BY time DESC LIMIT ?",
                          (name, now - LOCK_SECONDS, MAX_FAILURES))
        return max(0.0, rows[-1]["time"] + LOCK_SECONDS - now) if len(rows) >= MAX_FAILURES else 0.0

    def sign_in(self, name: str, password: str, now: float | None = None) -> tuple[str, dict]:
        """(token for the cookie, user). The same answer for a wrong name and a wrong password."""
        now = time.time() if now is None else now
        name = (name or "").strip().lower()[:80]
        wait = self.locked(name, now)
        if wait:
            raise AccountError(f"too many attempts; try again in {int(wait // 60) + 1} minutes")
        user = self.user(name)
        # a hash is checked also for a name nobody has, so that the answer takes as long either way
        good = check_password(password, user["password"] if user else hash_password("no such user" + "x" * MIN_PASSWORD))
        if user is None or not user["active"] or not good:
            self.connection.execute("INSERT INTO failures(name, time) VALUES (?, ?)", (name, now))
            self.connection.execute("DELETE FROM failures WHERE time < ?", (now - 10 * LOCK_SECONDS,))
            self.connection.commit()
            raise AccountError("the name or the password is not right")
        token = secrets.token_urlsafe(32)
        self.connection.execute("DELETE FROM failures WHERE name = ?", (name,))
        self.connection.execute("DELETE FROM sessions WHERE expires < ?", (now,))
        self.connection.execute("INSERT INTO sessions(token, user_id, created, expires) VALUES (?, ?, ?, ?)",
                                (_digest(token), user["id"], now, now + SESSION_DAYS * 86400))
        self.connection.commit()
        return token, self.public(user)

    def session_user(self, token: str | None, now: float | None = None) -> dict | None:
        if not token:
            return None
        now = time.time() if now is None else now
        rows = self._rows("SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id "
                          "WHERE sessions.token = ? AND sessions.expires > ? AND users.active = 1", (_digest(token), now))
        return self.public(rows[0]) if rows else None

    def sign_out(self, token: str | None) -> None:
        if token:
            self.connection.execute("DELETE FROM sessions WHERE token = ?", (_digest(token),))
            self.connection.commit()

    # ------------------------------------------------------------------ who works on what
    def assignment(self, dataset_id: str) -> dict:
        rows = self._rows("SELECT * FROM assignments WHERE dataset_id = ?", (dataset_id,))
        row = rows[0] if rows else {"dataset_id": dataset_id, "stage": "setup", "labeler": None, "validator": None,
                                    "updated": None, "history": "[]"}
        return {**row, "history": json.loads(row["history"] or "[]")}

    def assignments(self) -> list[dict]:
        return [{**row, "history": json.loads(row["history"] or "[]")} for row in self._rows("SELECT * FROM assignments")]

    def in_hand(self, user_id: int) -> list[str]:
        """Datasets that wait for this labeler now."""
        marks = ", ".join("?" for _ in LABELER_STAGES)
        return [row["dataset_id"] for row in self._rows(
            f"SELECT dataset_id FROM assignments WHERE labeler = ? AND stage IN ({marks}) ORDER BY updated", (user_id, *LABELER_STAGES))]

    def assign(self, dataset_id: str, *, by: str, stage: str | None = None, labeler: str | None | bool = False,
               validator: str | None | bool = False, note: str = "") -> dict:
        """Change a dataset's stage and people. ``labeler`` / ``validator``: a user name, None to clear, False to keep.
        Refused when it would put two datasets into one labeler's hands."""
        current = self.assignment(dataset_id)
        new = {"stage": current["stage"], "labeler": current["labeler"], "validator": current["validator"]}
        if stage is not None:
            if stage not in STAGES:
                raise AccountError(f"stage must be one of {', '.join(STAGES)}")
            new["stage"] = stage
        for field, name, role in (("labeler", labeler, ("labeler", "validator", "admin")), ("validator", validator, ("validator", "admin"))):
            if name is False:
                continue
            if name is None:
                new[field] = None
                continue
            user = self.user(name)
            if user is None or not user["active"]:
                raise AccountError(f"no active user '{name}'")
            if user["role"] not in role:
                raise AccountError(f"'{name}' is a {user['role']}: not a {field}")
            new[field] = user["id"]
        if new["stage"] in LABELER_STAGES:
            if new["labeler"] is None:
                raise AccountError(f"stage '{new['stage']}' needs a labeler")
            others = [other for other in self.in_hand(new["labeler"]) if other != dataset_id]
            if others:
                who = self.user(user_id=new["labeler"])["name"]
                raise AccountError(f"'{who}' already has a dataset in hand ({others[0]}): one dataset per person")
        def shown(key: str, value) -> str:  # people by name: the history is read by a person
            if key == "stage" or value is None:
                return str(value if value is not None else "-")
            return (self.user(user_id=value) or {}).get("name", str(value))

        what = "; ".join(f"{key}: {shown(key, current[key])} -> {shown(key, value)}" for key, value in new.items() if current[key] != value)
        history = current["history"] + ([{"time": time.time(), "by": by, "what": what + (f" ({note})" if note else "")}] if what or note else [])
        self.connection.execute(
            "INSERT INTO assignments(dataset_id, stage, labeler, validator, updated, history) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(dataset_id) DO UPDATE SET stage = excluded.stage, labeler = excluded.labeler, "
            "validator = excluded.validator, updated = excluded.updated, history = excluded.history",
            (dataset_id, new["stage"], new["labeler"], new["validator"], time.time(), json.dumps(history[-200:])))
        self.connection.commit()
        return self.assignment(dataset_id)

    def datasets_of(self, user: dict) -> list[dict]:
        """The datasets a user who is not an admin may see, with what they are to them."""
        found = []
        for row in self.assignments():
            if row["labeler"] == user["id"] and row["stage"] != "setup":
                found.append({**row, "as": "labeler"})
            elif row["validator"] == user["id"] and row["stage"] in ("check", "handover", "published"):
                found.append({**row, "as": "validator"})
        return found


# What a user may do on a dataset. ``tasks``: the task types offered to them there now.
ADMIN_TYPES = ("operator_decision", "calibration_review", "alignment_review")
CHECK_TYPES = ("answer_conflict", "audit")  # adjudication: the validator's (and the admin's)
# building people, taking a track out of one again, and a verdict on a suspected inconsistency
PEOPLE_TYPES = ("cluster", "person_review", "inconsistency")


def task_types(user: dict, assignment: dict, all_types) -> list[str]:
    """Task types ``user`` is offered on a dataset in its stage. An admin: all of them, always.

    A labeler builds people first and nothing else (owner, 2026-11-23: the other questions are held until the people
    are built - most of them are withdrawn by the round that applies the people); then the questions the round
    raised, with Build people for the tracklets it left. A validator works at the final check and may do everything a
    labeler does, and the adjudication types."""
    every = list(all_types)
    if user["role"] == "admin":
        return every
    work = [name for name in every if name not in ADMIN_TYPES and name not in CHECK_TYPES]
    stage = assignment["stage"]
    if assignment["labeler"] == user["id"]:
        if stage == "people":
            return [name for name in work if name in PEOPLE_TYPES]
        if stage == "questions":
            return work
    if assignment["validator"] == user["id"] and user["role"] == "validator" and stage == "check":
        return [name for name in every if name not in ADMIN_TYPES]
    return []


def may_see(user: dict, assignment: dict) -> bool:
    if user["role"] == "admin":
        return True
    if assignment["labeler"] == user["id"]:
        return assignment["stage"] != "setup"
    return assignment["validator"] == user["id"] and assignment["stage"] in ("check", "handover", "published")
