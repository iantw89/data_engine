"""Throwaway accounts for web tests: ``accounts(data)`` makes them, ``login(client, who)`` signs a test client in.

A short name stands for ``<name>@example.com``. An admin is an address in the data root's ``signin.toml``
(``admin_emails``), as on the real server; managers and labelers are rows of the accounts database. ``login`` starts a
session directly in the database and sets the cookie, as a completed e-mailed code would; the sign-in flows themselves
are tested in ``test_web_shell.py``."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from de2 import config
from de2.web.auth import COOKIE, SETTINGS_FILE, Book, Settings

DOMAIN = "example.com"


def email(who: str) -> str:
    return who if "@" in who else f"{who}@{DOMAIN}"


def admins(data: Path) -> set[str]:
    path = Path(data) / SETTINGS_FILE
    return set(Settings.parse(path.read_text(encoding="utf-8")).admin_emails) if path.is_file() else set()


def write_settings(data: Path, admin_emails, **extra) -> None:
    lines = [f"admin_emails = {json.dumps(sorted(admin_emails))}"]
    google = extra.pop("google", None)
    lines += [f"{k} = {json.dumps(v)}" for k, v in extra.items()]
    if google:
        lines += ["[google]"] + [f"{k} = {json.dumps(v)}" for k, v in google.items()]
    Path(data).mkdir(parents=True, exist_ok=True)
    (Path(data) / SETTINGS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


class accounts:
    """``with accounts(data) as book: book.add_user("boss", role="admin"); book.add_user("ana", role="labeler")``."""

    def __init__(self, data: Path):
        self.data = Path(data)

    def __enter__(self) -> "accounts":
        return self

    def __exit__(self, *_exc) -> None:
        pass

    def book(self) -> Book:
        return Book(self.data, admins(self.data))

    def add_user(self, name: str, _password: str | None = None, role: str = "labeler", language: str | None = None):
        if role == "admin":
            write_settings(self.data, admins(self.data) | {email(name)})
            with self.book() as book:
                book.start_session(email(name), "email", 1)  # creates the admin's row, as a first sign-in does
                row = book.account(email(name))
        else:
            with self.book() as book:
                row = book.account(account_id=book.add(email(name), role, by="test")["id"])
        if language:
            with self.book() as book:
                book.set_language(row["id"], language)

    def assign(self, dataset: str, name: str | None, by: str = "boss"):
        with self.book() as book:
            return book.assign(dataset, email(name) if name else None, by=email(by))


def login(client, who: str):
    """Sign ``client`` in as ``who``; returns a response-like object (status_code 200, json() -> {"user": ...})."""
    data = client.app.state.data_root
    with Book(data, admins(data)) as book:
        token, user = book.start_session(email(who), "email", config.SIGNIN_EMAIL_SESSION_H)
    client.cookies.set(COOKIE, token)
    return SimpleNamespace(status_code=200, text=json.dumps({"user": user}), json=lambda: {"user": user})
