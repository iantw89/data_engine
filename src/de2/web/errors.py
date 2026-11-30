"""Every error the web layer returns is JSON ``{"code": "<i18n key>", "values": {...}}`` with a proper HTTP status.

The code is a key of ``static/i18n.json``; the pages translate it. Never English prose in a response: the person who
reads it may not read English, and prose leaks internals. ``CODES`` lists every code the server can send (a test checks
each one has both languages); raising an unknown code is a programming error.
"""
from __future__ import annotations

import logging
import traceback
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("de2.web")

CODES = (
    # generic
    "error.not_found", "error.method", "error.invalid", "error.internal", "error.forbidden_origin",
    # signing in, who may do what
    "auth.required", "auth.wrong", "auth.locked", "auth.no_accounts", "auth.admin_only",
    "auth.dev_mode",
    # recordings and who works on them
    "recording.unknown", "assign.unknown_user", "assign.not_labeler", "assign.labeler_busy",
    "account.bad_language",
    # the state: specific codes the state routes may use instead of error.not_found
    "person.unknown", "tracklet.unknown", "evidence.unknown",
    # images
    "image.unavailable", "image.det_unknown", "image.camera_unknown", "image.frame_missing",
    # reconcile (api_admin.py)
    "recording.locked", "reconcile.stale", "reconcile.no_plan",
    # publish (api_publish.py)
    "publish.drafts_only", "publish.busy",
    # the edit tools (api_edit.py; de2.edits and the State's EditError codes)
    "edit.stale", "edit.needs_accept", "edit.needs_choice", "edit.invalid", "edit.bad_request", "edit.unknown_level",
    "edit.unknown_action", "edit.no_targets", "edit.one_target", "edit.needs_other", "edit.needs_identity",
    "edit.nothing_left", "edit.nothing_to_do", "edit.same_person", "edit.needs_at", "edit.use_tracklet_tool",
    "edit.not_yours", "edit.unknown_answer", "edit.bad_detections", "edit.nothing_seen", "edit.unknown_detection",
    "edit.bad_tracklet", "edit.unseen_tracklet", "edit.bad_side", "edit.same_tracklet", "edit.bad_label",
    "edit.no_tracklet", "edit.cut_at_start", "edit.bad_verdict", "edit.empty", "edit.self_contradictory",
    "edit.use_undo", "edit.undo_blocked", "edit.already_undone", "edit.already_redone", "edit.split_track_sides",
    # the pipeline of a new recording (api_admin.py; de2.pipeline)
    "pipeline.unknown", "recording.preparing", "pipeline.busy", "pipeline.job_running", "pipeline.job_failed",
    "alignment.unknown_generation", "alignment.unknown_stretch", "alignment.superseded", "alignment.stale_generation",
    "alignment.rejected_stretch", "alignment.not_confirmed",
    "calibration.bad_choice", "calibration.unknown_camera", "calibration.no_correction", "calibration.not_confirmed",
)

_BY_STATUS = {404: "error.not_found", 405: "error.method", 401: "auth.required", 403: "auth.admin_only"}


class AppError(Exception):
    """Raise anywhere in a request: becomes ``{code, values}`` with ``status``."""

    def __init__(self, status: int, code: str, **values):
        if code not in CODES:
            raise ValueError(f"unknown error code {code!r}: add it to errors.CODES and static/i18n.json")
        super().__init__(code)
        self.status, self.code, self.values = int(status), code, values


def response(status: int, code: str, headers: dict | None = None, **values) -> JSONResponse:
    return JSONResponse({"code": code, "values": values}, status_code=status, headers=headers)


def install(app: FastAPI, log_dir=None) -> None:
    """``log_dir``: where an unhandled error is also written (``errors.log``: time, request, body, traceback), so a
    crash a person reports can be read afterwards; the console alone is lost when nobody is looking at it."""
    @app.exception_handler(AppError)
    async def _app_error(_request: Request, exc: AppError) -> JSONResponse:
        return response(exc.status, exc.code, **exc.values)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _BY_STATUS.get(exc.status_code, "error.invalid" if 400 <= exc.status_code < 500 else "error.internal")
        return response(exc.status_code, code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        where = errors[0].get("loc", ()) if errors else ()
        field = str(where[-1]) if where else ""
        return response(422, "error.invalid", field=field)

    @app.exception_handler(Exception)
    async def _crash(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        if log_dir is not None:
            try:
                try:
                    body = (await request.body())[:20000].decode("utf-8", "replace")
                except Exception:  # the stream was already consumed
                    body = "(not available)"
                from pathlib import Path
                Path(log_dir).mkdir(parents=True, exist_ok=True)
                with open(Path(log_dir) / "errors.log", "a", encoding="utf-8") as f:
                    f.write(f"\n=== {datetime.now(timezone.utc).isoformat(timespec='seconds')} {request.method} "
                            f"{request.url.path}?{request.url.query}\nbody: {body}\n"
                            +"".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
            except Exception:
                log.exception("could not write errors.log")
        return response(500, "error.internal")
