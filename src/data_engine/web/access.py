"""Who is asking, and what they may reach (``accounts.py``: admin, validator, labeler).

Every page and every API call needs a signed-in user, except the sign-in page itself and the static files it loads.
An admin reaches everything. Anybody else reaches only what is listed in ``WORKER_API`` - the task screens of a
dataset that is theirs, their home page's data, their own settings - so a route added later is closed to them until
somebody opens it here. With no account at all the server answers nothing but how to create the first admin: it may
be reachable from outside (a tunnel), and a tunnel's requests arrive from this computer like the owner's own.

Calls that change something must carry the header ``X-Requested-With: data-engine`` (the pages' ``api()`` sends it):
with the cookie's SameSite it keeps another site's page from acting as the signed-in user.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from ..accounts import LABELER_STAGES, AccountError, Accounts, check_password, may_see, task_types
from ..taxonomy import TASK_TYPES

COOKIE = "de_session"
HEADER, HEADER_VALUE = "x-requested-with", "data-engine"
PUBLIC = re.compile(r"^/(login|api/login|static/.*|favicon\.ico)$")
DATASET = r"/api/datasets/[^/]+"
# What a signed-in user who is not an admin may call: (methods, path).
WORKER_API = [(methods, re.compile(f"^{path}$")) for methods, path in (
    ("GET POST", r"/api/me"), ("POST", r"/api/logout"), ("GET", r"/api/work"), ("GET", r"/api/taxonomy"),
    ("GET", DATASET + r"/work"), ("POST", DATASET + r"/done"),
    ("GET", DATASET + r"/cluster/next"), ("POST", DATASET + r"/cluster/again"),
    ("GET", DATASET + r"/tasks/next"), ("GET", DATASET + r"/tasks/\d+"),
    ("POST", DATASET + r"/tasks/\d+/(answer|skip|reopen)"),
    ("GET", DATASET + r"/(panel|panel_overlay|panel_timeline)"),
    ("GET", DATASET + r"/people"), ("GET", DATASET + r"/people/\d+"), ("POST", DATASET + r"/people/\d+/review"),
    ("POST", DATASET + r"/people/review/\d+/undo"),
    ("GET", DATASET + r"/inconsistencies"), ("GET", DATASET + r"/inconsistencies/item"),
    ("POST", DATASET + r"/inconsistencies/resolve"), ("POST", DATASET + r"/inconsistencies/\d+/undo"),
)]
WORKER_PAGES = re.compile(r"^/(|help|d/[^/]+/tasks|d/[^/]+/inconsistencies|d/[^/]+/people(/\d+)?)$")
NO_ACCOUNTS = ("No accounts exist yet. On the computer that runs the server, create the first admin with: "
               "data-engine user add NAME --role admin")


@dataclass
class Scope:
    """The signed-in user on one dataset: what it is to them and which task types they are offered there."""
    user: dict
    assignment: dict
    types: list[str] = field(default_factory=list)

    @property
    def admin(self) -> bool:
        return self.user["role"] == "admin"

    def offered(self, task_type: str) -> bool:
        return task_type in self.types

    def need(self, task_type: str) -> None:
        if not self.offered(task_type):
            raise HTTPException(404, "this task is not among yours")


def install(app: FastAPI, site, static) -> Depends:
    """Add the gate (middleware), the account routes, and return the dependency that gives a route its ``Scope``."""

    def accounts() -> Accounts:
        return Accounts(site.data_root)

    def refuse(request: Request, status: int, message: str) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": message}, status_code=status)
        if status == 401:
            return RedirectResponse(f"/login?next={request.url.path}", status_code=303)
        return RedirectResponse("/", status_code=303) if status == 403 else Response(message, status_code=status, media_type="text/plain")

    @app.middleware("http")
    async def gate(request: Request, call_next):
        path, method = request.url.path, request.method.upper()
        request.state.user = None
        if path.startswith("/static/"):
            return await call_next(request)  # style and scripts: nothing in them is private
        if method not in ("GET", "HEAD", "OPTIONS") and path.startswith("/api/") \
                and request.headers.get(HEADER, "") != HEADER_VALUE:
            return JSONResponse({"detail": "this request did not come from the application's own pages"}, status_code=403)
        with accounts() as book:
            if not book.any_users():
                return refuse(request, 503, NO_ACCOUNTS)
            user = book.session_user(request.cookies.get(COOKIE))
        request.state.user = user
        if PUBLIC.match(path):
            return await call_next(request)
        if user is None:
            return refuse(request, 401, "sign in first")
        if user["role"] != "admin":
            if path.startswith("/api/"):
                if not any(method in methods.split() and pattern.match(path) for methods, pattern in WORKER_API):
                    return refuse(request, 403, "this is for the admin")
            elif not WORKER_PAGES.match(path):
                return refuse(request, 403, "this page is for the admin")
        return await call_next(request)

    def scope_dep(request: Request, dataset_id: str) -> Scope:
        user = request.state.user
        with accounts() as book:
            assignment = book.assignment(dataset_id)
        if user is None or not may_see(user, assignment):
            raise HTTPException(404, f"unknown dataset '{dataset_id}'")  # as for a dataset that does not exist
        return Scope(user, assignment, task_types(user, assignment, TASK_TYPES))

    def secure(request: Request) -> bool:
        return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").split(",")[0].strip() == "https"

    # ------------------------------------------------------------------ signing in and out
    @app.get("/login", include_in_schema=False)
    def login_page() -> FileResponse:
        return FileResponse(static / "login.html", headers={"Cache-Control": "no-cache"})

    @app.post("/api/login")
    def login(request: Request, response: Response, body: dict = Body(...)) -> dict:
        with accounts() as book:
            try:
                token, user = book.sign_in(str(body.get("name") or ""), str(body.get("password") or ""))
            except AccountError as exc:
                raise HTTPException(401, str(exc)) from exc
        response.set_cookie(COOKIE, token, max_age=14 * 86400, httponly=True, samesite="lax", secure=secure(request), path="/")
        return {"user": user}

    @app.post("/api/logout")
    def logout(request: Request, response: Response) -> dict:
        with accounts() as book:
            book.sign_out(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE, path="/")
        return {"signed_out": True}

    @app.get("/api/me")
    def me(request: Request) -> dict:
        return {"user": request.state.user}

    @app.post("/api/me")
    def update_me(request: Request, body: dict = Body(...)) -> dict:
        """One's own language and password; nothing else."""
        user = request.state.user
        with accounts() as book:
            try:
                if body.get("password") is not None:
                    stored = book.user(user["name"])
                    if stored is None or not check_password(str(body.get("current") or ""), stored["password"]):
                        raise AccountError("the current password is not right")
                changed = book.update_user(user["name"], language=body.get("language"),
                                           password=str(body["password"]) if body.get("password") is not None else None)
            except AccountError as exc:
                raise HTTPException(422, str(exc)) from exc
        return {"user": changed, "signed_out": body.get("password") is not None}

    # ------------------------------------------------------------------ admin: users and who works on what
    @app.get("/api/users")
    def users() -> dict:
        with accounts() as book:
            return {"users": book.users(), "assignments": book.assignments()}

    @app.post("/api/users")
    def add_user(body: dict = Body(...)) -> dict:
        with accounts() as book:
            try:
                return {"user": book.add_user(str(body.get("name") or ""), str(body.get("password") or ""), str(body.get("role") or ""),
                                              display=str(body.get("display") or ""), language=str(body.get("language") or "en"))}
            except AccountError as exc:
                raise HTTPException(422, str(exc)) from exc

    @app.post("/api/users/{name}")
    def update_user(name: str, request: Request, body: dict = Body(...)) -> dict:
        with accounts() as book:
            try:
                return {"user": book.update_user(name, password=body.get("password"), role=body.get("role"),
                                                 language=body.get("language"), display=body.get("display"),
                                                 active=body.get("active"))}
            except AccountError as exc:
                raise HTTPException(422, str(exc)) from exc

    @app.post("/api/datasets/{dataset_id}/assignment")
    def assign(dataset_id: str, request: Request, body: dict = Body(...)) -> dict:
        """Admin: a dataset's stage, labeler and validator. A key left out stays as it is; null clears a person."""
        with accounts() as book:
            try:
                return {"assignment": book.assign(
                    dataset_id, by=request.state.user["name"], stage=body.get("stage"),
                    labeler=body["labeler"] if "labeler" in body else False,
                    validator=body["validator"] if "validator" in body else False, note=str(body.get("note") or "")[:200])}
            except AccountError as exc:
                raise HTTPException(422, str(exc)) from exc

    return Depends(scope_dep)


def in_hand(assignment: dict, user: dict) -> bool:
    return assignment["labeler"] == user["id"] and assignment["stage"] in LABELER_STAGES


def stamp() -> float:
    return time.time()
