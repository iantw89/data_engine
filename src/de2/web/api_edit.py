"""The edit tools' API (docs/REDESIGN.md section 12): one edit path (``de2.edits``) and prompts (``de2.questions``).

Everything under ``/api/r/{dataset}/``; request and response shapes are documented in ``de2/edits.py`` (edits) and
below (prompts). Errors are ``{code, values}``: 409 ``edit.stale`` (the page is stale: reload), 409
``edit.needs_accept`` / ``edit.needs_choice`` (``values.preview``: the fresh preview, rendered), 409
``edit.undo_blocked``, 403 ``edit.not_yours``, 422 for every other ``edit.*`` code.

Edits
* ``GET edit/catalogue`` -> ``edits.catalogue()``: the action set of every level (every page renders this one).
* ``POST edit/preview`` request -> preview (nothing changes).
* ``POST edit/commit`` request -> result (one answer) at once; the follow-up of detached groups comes after
  (``follow_up_pending``): ``GET edit/follow-up?answer=`` -> ``{answer, pending, groups, seconds}``, or in a later
  commit's ``follow_ups_ready``.
* ``POST edit/undo {answer}`` -> ``{answer (the undo's id), undid, result, restored, rejoined, machine_undone,
  version}``.
* ``GET edit/overrides?author=&other_only=`` (admin) -> the supersessions, newest first (``State.overrides``).

Reads the tools fold away or open on demand
* ``GET edit/person/{identity}?per=`` -> ``edits.person_tracks``: tracks -> cameras -> tracklets, each with ``per``
  evenly spread usable detections ({det, camera, t}).
* ``GET edit/quality?identity=&have=`` -> ``quality.person``: the Person page's 3D row (``kinds`` per instant, the
  camera states "doesn't match" / "not used here" with their tracklet, the ``stretches``; ``state: computing`` with
  ``done``/``total`` while it is computed in the background, ``unavailable`` without geometry).
* ``GET edit/sight?identity=&have=`` -> ``sight.person``: the Person page's camera rows (per camera, runs ``[t0, t1,
  code]``: 1 seen, 2 outside its view, 3 in view and not seen, 0 no 3D position) and its floor view (``floor``: the
  map; ``cameras``: position, axis, view polygon; ``instants``: spans of instants, base64 camera masks and int16
  centimetres). ``key`` names what it was computed from; ``have=<key>`` -> ``{same: true}`` when nothing changed.
  ``available: false`` with ``reason`` when the recording has no geometry.
* ``GET edit/about?tracklets=1,2|identity=|det=`` -> ``{statements: [{evidence, answer, kind, author, ts, status,
  imported, mine, said, seen}]}``: earlier statements by people about this object.
* ``GET edit/reasons?tracklet=`` -> ``edits.machine_reasons``: why the machine put it there, in words.
* ``GET prompt/show?id=&again=``: a prompt by id; ``again`` forms the same prompt anew after an edit inside it.
* ``GET edit/someone-else?det=`` -> ``{det, tracklet, identity, camera, t0, t1, n, split_first, at, reasons}``.
* ``GET edit/split-suggest?tracklets=`` -> ``{items: [{tracklet, camera, t0, t1, n, identity, thumbs, at, at_t,
  reasons, suggested}]}`` (the likeliest to change person first).

Reads of the tools' pages (``de2.looks``; no score for a labeler, ``details`` for an admin)
* ``GET edit/verdicts?dets=`` -> ``{verdicts: {det: verdict | null}, tracklet: {det: id | null}}``: the verdict in force
  on each detection. A page draws every badge from this (after a commit or an undo it asks again), never from a toggle.
* ``GET edit/step?det=&by=`` (earlier / later along the tracklet), ``GET edit/strip?tracklet=&lo=&hi=&n=&keep=&folds=`` (a
  stretch of a tracklet sampled evenly, the indices in ``keep`` always among them; with ``folds`` - a strip that
  folds what lies between two images - a gap of fewer than ``config.STRIP_FOLD_MIN`` images comes whole).
* ``GET edit/thumbs?identities=&k=`` -> ``{people: {id: brief}}``; brief = ``{identity, label, n, n_clear, t0, t1,
  cameras, tracklets, thumbs}`` (``looks.thumbs``: nearest the person's mean appearance, per camera, over time).
* ``GET edit/agreement?identity=`` -> ``{identity, scored, look_first: [{tracklet, reasons}]}``.
* ``GET edit/suggest?tracklets=&exclude=`` -> ``{suggested: [brief + why]}``: where these tracklets may go.
* ``GET edit/people?q=&t0=&t1=&camera=&exclude=&offset=&limit=`` -> ``{total, people: [brief]}``: the chooser's pool.
* ``GET edit/gap?identity=&t0=&t1=[&held=1]`` -> ``{candidates: [fragment + reasons], total[, held: [tracklet card]]}``:
  fragments that may fill a gap; ``held``: other people's tracklets measured at the person's place (a stretch the 3D
  row shows with too few cameras; looks.held_candidates).
* ``GET edit/unassigned?t0=&t1=&camera=&singles=&sort=suggested|size|time|camera&offset=&limit=`` -> ``{total,
  singles_hidden, cameras, people: [fragment], entries: [{key, kind: group | single, members, n, n_tracklets, t0, t1,
  cameras, header, strip, suggestion, rank}], n_entries, groups, tracked, epoch, order_key, settled}`` (de2.groups,
  docs/REDESIGN.md 12.11; ``settled``: every suggestion read inside one epoch and none pending);
  fragment = ``{identity, label, n, n_clear, t0, t1, cameras, n_tracklets, tracklets: [{id, camera, t0, t1, n, det}],
  all_shown, entry}``; suggestion = ``{person: {identity, label, thumbs, compare: [{det, camera, t, why}]} | null, band:
  strong | medium | weak | null, reasons: [{code, values}], disagree, pending, said_not}``.
* ``GET edit/unassigned-refresh?keys=`` -> ``{entries: {key: {members, suggestion} | {gone: true}}, epoch}``.
* ``GET edit/more-images?identity=`` -> ``{identity, n, n_tracklets, tracklets_shown, images: [{det, camera, t,
  tracklet}], more}`` (looks.more_images): a card's "More images", for looking.
* ``GET edit/split-parts?tracklet=&at=&identity=`` -> ``{parts: [{k, first, t0, t1, n, label, thumbs}], labels: [{label,
  parts, suggestion: {kind: stays | person | unknown, identity?, brief?}, why}]}``.
* ``GET edit/track-instant?tracklets=&t=`` -> ``{lanes: [{camera, det, t, tracklet, starts}], cuts: [det]}``.

Suggested selections (docs/REDESIGN.md 13: one human flag, generalised as a pre-selection the person confirms)
* ``GET edit/lookalikes?tracklet=`` -> ``{tracklet, identity, pre, more, listed, strict_total, strict_dets, caps, half,
  no_vectors, pending}`` (looks.lookalikes; rows ``{tracklet, n, camera, t0, t1}``): pre-ticked rows after "Not this
  person" on a tracklet.
* ``GET edit/neighbours?det=&verdict=mixed|not_object|unusable`` -> ``{tracklet, i, lo, hi, n, length, first, last,
  preselect, whole, marks, reason}`` (looks.neighbours): the stretch the split view opens marked and painted.
* ``GET edit/purity?identity=`` -> ``{identity, suspects, similar, share}`` (looks.purity): the tracklets a purity hint
  pre-selects.
* ``GET prompt/open?identity=`` -> ``{prompts: [{id, kind, sentence, identities, reason?, at_stake?}]}``; without
  ``identity``, ``{by_identity: {id: count}, suspicions: {id: count}}`` - the open prompts of a person / of the
  recording, from the one source Work serves; the machine's suspicions among them (questions.open_suspicions, the
  same rows) carry their ``reason`` (two_looks | moves_and_looks_alike) and ``at_stake`` (clear
  detections of the smaller side).

Prompts (12.4)
* ``GET prompt/next`` -> ``{ready, status, prompt, upcoming, progress}``; ``prompt`` = ``{id, kind (compare | change |
  person), tool (identity | tracklet), sentence {code, values}, targets, focus, cause}`` with every detection id as
  ``{det, camera, t}``: compare: ``targets = {identity, seen: [det], candidates: [{n, kind (identity | tracklet),
  identity, tracklet, seen: [det]}]}``, focus null; change: ``targets = {tracklets: [id], identity, seen: [det] (the
  strip)}``, ``focus = {tracklet, at: det, index, reasons}``; person: ``targets = {tracklets: [id], identity, seen}``.
  An admin also gets ``details`` (leverage, scores). While the recording warms up ``ready`` is false.
* ``POST prompt/skip {prompt}`` and ``POST prompt/unsure {prompt, candidates?: [n]}`` -> ``{asked: [ids], next...}``
  (the same as ``GET prompt/next``). Answering a prompt is an ordinary ``edit/commit``; ``prompt`` = its id is only
  the answer's context. ``GET prompt/status?id=&people=`` -> ``{settled, why, prompt}``: a prompt ends when its
  question is settled in the state (questions.prompt_status), never because an answer was committed; a page asks this
  after every commit and undo made while the prompt is open. A prompt that came back (de2.aside: a skip when nothing
  else is left, a "not sure" whose subject a person's answer changed) carries ``returned {code, values}``.
* Set-aside questions (de2.aside): ``GET prompt/aside?identity=`` -> ``{items, cant_tell, mine, now}`` (what is still
  open, the user's own and others'; ``now``: the server's time, which a review run sends back as ``since``);
  ``GET prompt/show?id=&review=1`` adds ``now``, and ``GET prompt/status?...&since=`` settles a prompt opened from the
  list only by what was set aside since. ``POST prompt/dismiss {key}`` removes one of the user's notes; a manager's
  ``POST prompt/cant-tell {a, b}`` and ``POST prompt/reopen {a, b}`` (detections of the two people) mark a pair two or
  more people were not sure about as "can't tell", and take it back.
* ``GET edit/recent?limit=`` -> ``{answers: [{answer, ts, in_force, said, prompt}]}`` (the Recent answers panel);
  ``GET edit/undo-preview?answers=1,2`` -> ``{previews: [{answer, possible, sentence, why, ...}]}`` (State.undo_preview).

Every handler is a plain ``def`` (FastAPI's thread pool) and never waits for the warm-up.
"""
from __future__ import annotations

import json
import logging

import numpy as np
from fastapi import APIRouter, Body, Query, Request

from .. import aside, config, edits, groups, looks, quality, questions, sight
from ..questions import BadAnswer, Engine
from ..questions import Stale as QuestionStale
from ..state import BAD_POSE, MIXED, NOT_OBJECT, UNUSABLE, EditError, NeedsAccept, NeedsChoice, Stale
from . import api_state
from .errors import CODES, AppError

log = logging.getLogger("de2.web.edit")

router = APIRouter(prefix="/api/r/{dataset}")


def _admin(request: Request) -> bool:
    user = request.state.user
    return bool(user) and user["role"] == "admin"


def _user(request: Request) -> str:
    return request.state.user["name"]


def _lang(request: Request) -> str:
    """The reader's language (names in sentences: "Person 12" / "Persona 12")."""
    return (request.state.user or {}).get("language") or "en"


def _clean(values: dict) -> dict:
    return json.loads(json.dumps(values, default=lambda x: x.item() if hasattr(x, "item") else
                                 (sorted(x) if isinstance(x, (set, frozenset)) else str(x))))


def _guard(st, fn, reqs_for_plan=None, user=None, admin=False):
    try:
        return fn()
    except Stale as e:
        raise AppError(409, "edit.stale", **_clean(e.values)) from None
    except NeedsChoice as e:  # NeedsAccept too
        code = "edit.needs_accept" if isinstance(e, NeedsAccept) else "edit.needs_choice"
        rendered = None
        if reqs_for_plan is not None:
            try:
                rendered = edits.present(st, e.plan, reqs_for_plan, user, admin)
            except Exception:
                log.exception("presenting a refused plan failed")
        raise AppError(409, code, preview=_clean(rendered) if rendered else None) from None
    except EditError as e:
        code = e.code if e.code in CODES else "edit.invalid"
        status = {"edit.undo_blocked": 409, "edit.already_undone": 409, "edit.already_redone": 409,
                  "edit.not_yours": 403, "edit.unknown_answer": 404}.get(code, 422)
        raise AppError(status, code, **_clean(e.values)) from None
    except (QuestionStale,):
        raise AppError(409, "edit.stale") from None
    except BadAnswer as e:
        raise AppError(422, "edit.bad_request", field=e.field) from None
    except KeyError:
        raise AppError(404, "error.not_found") from None


def _reqs(body):
    try:
        return edits.parse(body)[0]
    except EditError:
        return None


# --------------------------------------------------------------------------- edits
@router.get("/edit/catalogue")
def edit_catalogue(request: Request, dataset: str) -> dict:
    api_state._state(request, dataset)
    return edits.catalogue()


@router.post("/edit/preview")
def edit_preview(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.preview(st, body, _user(request), _admin(request), _lang(request)))


@router.post("/edit/commit")
def edit_commit(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.commit(st, body, _user(request), _admin(request), _lang(request)), _reqs(body),
                  _user(request), _admin(request))


@router.post("/edit/undo")
def edit_undo(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.undo(st, body.get("answer"), _user(request), _admin(request), _lang(request)))


@router.get("/edit/undo-preview")
def edit_undo_preview(request: Request, dataset: str, answers: str = Query(..., min_length=1, max_length=400)) -> dict:
    """Whether Undo of each answer is possible and what it would change (State.undo_preview; nothing changes):
    {previews: [{answer, possible, sentence, why, restored, machine_undone}]}."""
    st = api_state._state(request, dataset)
    out = []
    for a in _id_list(answers, "answers", 30):
        try:
            out.append(edits.undo_preview(st, a, _user(request), _admin(request)))
        except EditError:
            out.append({"answer": a, "possible": False, "sentence": None, "why": {"code": "edit.unknown_answer",
                                                                                   "values": {}}})
    return {"previews": out}


@router.get("/edit/recent")
def edit_recent(request: Request, dataset: str, limit: int = Query(8, ge=1, le=30)) -> dict:
    """This person's latest answers on this recording, newest first (the Recent answers panel)."""
    st = api_state._state(request, dataset)
    return edits.recent(st, _user(request), limit)


@router.get("/edit/follow-up")
def edit_follow_up(request: Request, dataset: str, answer: int = Query(..., ge=1)) -> dict:
    """The follow-up of an answer (computed after its commit): {answer, pending, groups, seconds}."""
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.follow_up_of(st, answer, _admin(request)))


@router.get("/edit/overrides")
def edit_overrides(request: Request, dataset: str, author: str | None = Query(None, max_length=80),
                   other_only: bool = Query(False), limit: int = Query(200, ge=1, le=500)) -> dict:
    if not _admin(request):
        raise AppError(403, "auth.admin_only")
    st = api_state._state(request, dataset)
    return {"overrides": st.overrides(author=author, other_only=other_only, limit=limit)}


def _id_list(text: str, field: str, cap: int = 200) -> list[int]:
    try:
        out = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise AppError(422, "error.invalid", field=field) from None
    if not out:
        raise AppError(422, "error.invalid", field=field)
    return out[:cap]


@router.get("/edit/person/{identity}")
def edit_person(request: Request, dataset: str, identity: int, per: int = Query(8, ge=1, le=24)) -> dict:
    st = api_state._state(request, dataset)
    try:
        out = edits.person_tracks(st, identity, per)
    except KeyError:
        raise AppError(404, "person.unknown") from None
    looks.warm_person(st, identity)  # the look-alikes of a "Not this person" are then ready (docs/REDESIGN.md 13)
    quality.prepare(st, identity)  # and its 3D row, asked for next (docs/REDESIGN.md 12.5.3)
    return out


@router.get("/edit/sight")
def edit_sight(request: Request, dataset: str, identity: int = Query(..., ge=0),
               have: str | None = Query(None, max_length=64)) -> dict:
    st = api_state._state(request, dataset)
    try:
        return sight.person(st, identity, have=have)
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/quality")
def edit_quality(request: Request, dataset: str, identity: int = Query(..., ge=0),
                 have: str | None = Query(None, max_length=64)) -> dict:
    st = api_state._state(request, dataset)
    try:
        return quality.person(st, identity, have=have)
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/about")
def edit_about(request: Request, dataset: str, tracklets: str | None = Query(None, max_length=2000),
               identity: int | None = Query(None, ge=0), det: int | None = Query(None, ge=0),
               limit: int = Query(30, ge=1, le=200)) -> dict:
    st = api_state._state(request, dataset)
    if tracklets:
        tls = _id_list(tracklets, "tracklets")
    elif identity is not None:
        try:
            tls = st.tracklets_of(identity)
            st.identity_summary(identity)
        except KeyError:
            raise AppError(404, "person.unknown") from None
    elif det is not None:
        if det >= st.n_det or int(st.tracklet_of[det]) < 0:
            raise AppError(404, "error.not_found")
        tls = [int(st.tracklet_of[det])]
    else:
        raise AppError(422, "error.invalid", field="tracklets")
    return {"statements": edits.statements_about(st, tls, user=_user(request), limit=limit)}


@router.get("/edit/reasons")
def edit_reasons(request: Request, dataset: str, tracklet: int = Query(..., ge=0)) -> dict:
    st = api_state._state(request, dataset)
    try:
        return edits.machine_reasons(st, tracklet, _admin(request))
    except KeyError:
        raise AppError(404, "tracklet.unknown") from None


@router.get("/edit/someone-else")
def edit_someone_else(request: Request, dataset: str, det: int = Query(..., ge=0)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.someone_else(st, det))


@router.get("/edit/split-suggest")
def edit_split_suggest(request: Request, dataset: str, tracklets: str = Query(..., min_length=1,
                                                                              max_length=2000)) -> dict:
    st = api_state._state(request, dataset)
    return {"items": edits.split_suggest(st, _id_list(tracklets, "tracklets"), _admin(request))}


# --------------------------------------------------------------------------- reads of the tools' pages (de2.looks)
VERDICT_BITS = (("not_object", NOT_OBJECT), ("mixed", MIXED), ("unusable", UNUSABLE), ("bad_pose", BAD_POSE))


@router.get("/edit/verdicts")
def edit_verdicts(request: Request, dataset: str, dets: str = Query(..., min_length=1, max_length=8000)) -> dict:
    """The verdict in force on each detection (the badge a page draws, always from here): {verdicts: {det: verdict |
    null}, tracklet: {det: tracklet | null}}."""
    st = api_state._state(request, dataset)
    ids = [d for d in _id_list(dets, "dets", 1000) if 0 <= d < st.n_det]
    with st.lock:
        flags = st.flags
        out, tl = {}, {}
        for d in ids:
            f = int(flags[d])
            out[str(d)] = next((name for name, bit in VERDICT_BITS if f & bit), None)
            t = int(st.tracklet_of[d])
            tl[str(d)] = t if t >= 0 else None
    return {"verdicts": out, "tracklet": tl}


@router.get("/edit/step")
def edit_step(request: Request, dataset: str, det: int = Query(..., ge=0), by: int = Query(..., ge=-200, le=200)) -> dict:
    """Earlier / later along a detection's tracklet: {det, t, i, n, first, last, tracklet}."""
    st = api_state._state(request, dataset)
    with st.lock:
        if det >= st.n_det or int(st.tracklet_of[det]) < 0:
            raise AppError(404, "error.not_found")
        t = int(st.tracklet_of[det])
        d = np.asarray(st.dets_of(t))
        i = int(np.flatnonzero(d == det)[0])
        j = min(len(d) - 1, max(0, i + by))
        return {"det": int(d[j]), "t": int(st.det["t"][d[j]]), "i": j, "n": int(len(d)), "first": j == 0,
                "last": j == len(d) - 1, "tracklet": t}


@router.get("/edit/strip")
def edit_strip(request: Request, dataset: str, tracklet: int = Query(..., ge=0), lo: int = Query(0, ge=0),
               hi: int | None = Query(None, ge=0), n: int = Query(24, ge=1, le=60),
               keep: str = Query("", max_length=4000), folds: bool = False) -> dict:
    """A stretch [lo, hi] (indices along the tracklet) sampled evenly with n images, plus the indices in ``keep`` that
    lie in it (a session's marks, the place a prompt points at): {tracklet, lo, hi, total, consecutive, dets: [{det,
    i, t}]}. ``folds``: the caller folds what lies between two neighbours of that list ("N between"), and a fold
    never hides fewer than ``config.STRIP_FOLD_MIN`` images: where fewer lie between two neighbours they are returned
    too (so a short stretch comes whole). Without it the list is the sample (a row's fixed slots)."""
    st = api_state._state(request, dataset)
    with st.lock:
        try:
            d = np.asarray(st.dets_of(tracklet), np.int64)
            s = st.tracklet_summary(tracklet)
        except KeyError:
            raise AppError(404, "tracklet.unknown") from None
        if not len(d):
            raise AppError(404, "tracklet.unknown")
        hi = len(d) - 1 if hi is None else min(hi, len(d) - 1)
        lo = min(lo, hi)
        idx = np.linspace(lo, hi, min(n, hi - lo + 1)).round().astype(int)
        kept = [k for k in (_id_list(keep, "keep") if keep.strip() else []) if lo <= k <= hi]
        idx = np.unique(np.concatenate([idx, np.asarray(kept, int)]))
        if folds:
            idx = np.unique(np.concatenate([idx] + [np.arange(a + 1, b) for a, b in zip(idx[:-1], idx[1:])
                                                     if b - a - 1 < config.STRIP_FOLD_MIN]))
        return {"tracklet": {"id": s["id"], "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": int(len(d)),
                             "identity": s["identity"]},
                "lo": int(lo), "hi": int(hi), "total": int(len(d)), "consecutive": len(idx) == hi - lo + 1,
                "dets": [{"det": int(d[i]), "i": int(i), "t": int(st.det["t"][d[i]])} for i in idx]}


@router.get("/edit/thumbs")
def edit_thumbs(request: Request, dataset: str, identities: str = Query(..., min_length=1, max_length=2000),
                k: int = Query(3, ge=1, le=6)) -> dict:
    """Cards of people: {people: {id: brief}} (thumbnails nearest each person's mean appearance, looks.thumbs)."""
    st = api_state._state(request, dataset)
    out = {}
    for i in _id_list(identities, "identities", 60):
        try:
            out[str(i)] = looks.brief(st, i, k)
        except KeyError:
            out[str(i)] = None
    return {"people": out}


@router.get("/edit/agreement")
def edit_agreement(request: Request, dataset: str, identity: int = Query(..., ge=0)) -> dict:
    """"Look at these first": the tracklets that agree least with the rest of the person (looks.agreement)."""
    st = api_state._state(request, dataset)
    try:
        return looks.agreement(st, identity, _admin(request))
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/lookalikes")
def edit_lookalikes(request: Request, dataset: str, tracklet: int = Query(..., ge=0)) -> dict:
    """B: the person's other tracklets that look like this one (pre-ticked / listed rows), looks.lookalikes."""
    st = api_state._state(request, dataset)
    try:
        return _clean(looks.lookalikes(st, tracklet, _admin(request)))
    except KeyError:
        raise AppError(404, "tracklet.unknown") from None


@router.get("/edit/neighbours")
def edit_neighbours(request: Request, dataset: str, det: int = Query(..., ge=0),
                    verdict: str = Query(..., pattern="^(mixed|not_object|unusable)$")) -> dict:
    """C: the stretch of the image's tracklet that looks like it (looks.neighbours)."""
    st = api_state._state(request, dataset)
    try:
        return _clean(looks.neighbours(st, det, verdict))
    except KeyError:
        raise AppError(404, "tracklet.unknown") from None


@router.get("/edit/purity")
def edit_purity(request: Request, dataset: str, identity: int = Query(..., ge=0)) -> dict:
    """A: the tracklets of a person that look like someone else (looks.purity)."""
    st = api_state._state(request, dataset)
    try:
        return _clean(looks.purity(st, identity, _admin(request)))
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/suggest")
def edit_suggest(request: Request, dataset: str, tracklets: str = Query(..., min_length=1, max_length=4000),
                 exclude: str | None = Query(None, max_length=2000),
                 limit: int = Query(config.LOOK_SUGGEST_LIMIT, ge=1, le=40)) -> dict:
    """Where these tracklets may go: {suggested: [brief + why]} (looks.suggest)."""
    st = api_state._state(request, dataset)
    ex = _id_list(exclude, "exclude", 100) if exclude else []
    return {"suggested": looks.suggest(st, _id_list(tracklets, "tracklets", 500), ex, limit, _admin(request))}


@router.get("/edit/people")
def edit_people(request: Request, dataset: str, q: str | None = Query(None, max_length=60),
                t0: int | None = Query(None), t1: int | None = Query(None), camera: str | None = Query(None, max_length=80),
                exclude: str | None = Query(None, max_length=2000), offset: int = Query(0, ge=0),
                limit: int = Query(20, ge=1, le=60), min_clear: int | None = Query(None, ge=0)) -> dict:
    """The person chooser's pool (looks.people)."""
    st = api_state._state(request, dataset)
    ex = _id_list(exclude, "exclude", 100) if exclude else []
    return looks.people(st, q, t0, t1, camera, ex, offset, limit, min_clear)


@router.get("/edit/gap")
def edit_gap(request: Request, dataset: str, identity: int = Query(..., ge=0), t0: int = Query(...),
             t1: int = Query(...), limit: int = Query(config.LOOK_GAP_LIMIT, ge=1, le=40),
             held: bool = Query(False)) -> dict:
    """What might be missing in a gap of a person: fragments seen then, best fit first; with held=1 (a stretch the
    3D row shows with too few cameras) also other people's tracklets measured at the person's place
    (looks.gap_candidates)."""
    st = api_state._state(request, dataset)
    if t1 < t0:
        raise AppError(422, "error.invalid", field="t1")
    try:
        return looks.gap_candidates(st, identity, t0, t1, limit, _admin(request), held)
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/person/{identity}/lookalikes")
def edit_lookalikes(request: Request, dataset: str, identity: int) -> dict:
    """The Person page's "Add look-alike pieces": the fragments that look like this person on full, unoccluded views
    (de2.lookalikes.find); the button commits them as the edit action ``identity.lookalikes``."""
    from .. import lookalikes
    st = api_state._state(request, dataset)
    try:
        return lookalikes.find(st, identity, _admin(request))
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/unassigned")
def edit_unassigned(request: Request, dataset: str, t0: int | None = Query(None), t1: int | None = Query(None),
                    camera: str | None = Query(None, max_length=80), singles: bool = Query(False),
                    sort: str = Query("size", pattern="^(suggested|size|time|camera)$"), offset: int = Query(0, ge=0),
                    limit: int = Query(60, ge=1, le=200), min_clear: int | None = Query(None, ge=0)) -> dict:
    """Everything below the size threshold, as entries (suggested groups and lone boxes, each with its suggested
    person), filtered and paged (groups.unassigned)."""
    st = api_state._state(request, dataset)
    return _clean(groups.unassigned(st, t0, t1, camera, singles, sort, offset, limit, min_clear, _admin(request),
                                    _user(request)))


@router.get("/edit/unassigned-refresh")
def edit_unassigned_refresh(request: Request, dataset: str, keys: str = Query(..., max_length=4000)) -> dict:
    """The named Unassigned entries as they are now (a page refreshing suggestions that were pending)."""
    st = api_state._state(request, dataset)
    wanted = [k for k in keys.split(",") if k and len(k) <= 24][:200]
    return _clean(groups.refresh(st, wanted, _admin(request)))


@router.get("/edit/more-images")
def edit_more_images(request: Request, dataset: str, identity: int = Query(..., ge=0)) -> dict:
    """More images of one person, for looking: a card's "More images" (looks.more_images)."""
    st = api_state._state(request, dataset)
    try:
        return looks.more_images(st, identity)
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/split-parts")
def edit_split_parts(request: Request, dataset: str, tracklet: int = Query(..., ge=0),
                     at: str = Query(..., min_length=1, max_length=2000), identity: int | None = Query(None, ge=0)) -> dict:
    """The parts the marks make, which look alike and who each likely is (looks.part_suggestions)."""
    st = api_state._state(request, dataset)
    try:
        return looks.part_suggestions(st, tracklet, _id_list(at, "at", 100), identity, _admin(request))
    except KeyError:
        raise AppError(404, "tracklet.unknown") from None


@router.get("/edit/track-instant")
def edit_track_instant(request: Request, dataset: str, tracklets: str = Query(..., min_length=1, max_length=8000),
                       t: int = Query(..., ge=0)) -> dict:
    """A track at one instant: per camera the first detection at or after it, and where a track split cuts."""
    st = api_state._state(request, dataset)
    tls = _id_list(tracklets, "tracklets", 1000)
    return {"t": t, "lanes": looks.track_instant(st, tls, t), "cuts": sorted(looks.track_cuts(st, tls, t).values())}


# --------------------------------------------------------------------------- prompts
def _dets(st, dets) -> list[dict]:
    return edits.dets_info(st, dets)


def present_prompt(st, p: dict | None, admin: bool, lang: str = "en", user: str | None = None) -> dict | None:
    """A prompt as a page shows it: every detection id with its camera and instant; ``details`` for an admin."""
    if p is None:
        return None
    t = dict(p["targets"])
    t["seen"] = _dets(st, t.get("seen") or [])
    if "candidates" in t:
        t["candidates"] = [dict(c, seen=_dets(st, c["seen"])) for c in t["candidates"]]
    focus = p.get("focus")
    if focus and focus.get("at") is not None:
        focus = dict(focus, at=_dets(st, [focus["at"]])[0] if _dets(st, [focus["at"]]) else None)
    sentence = dict(p["sentence"], values=dict(p["sentence"]["values"]))
    if sentence["values"].get("identity") is not None:
        sentence["values"]["identity_name"] = edits.person_name(st, sentence["values"]["identity"], lang)
    # what the page highlights and the question still open (questions: every open prompt has both)
    remains = dict(p["remains"], values=dict(p["remains"]["values"]))
    if remains["values"].get("identity") is not None:
        remains["values"]["identity_name"] = edits.person_name(st, remains["values"]["identity"], lang)
    out = {"id": p["id"], "kind": p["kind"], "tool": p["tool"], "sentence": sentence, "targets": t,
           "subject": dict(p["subject"]), "remains": remains,
           "focus": focus, "cause": p.get("cause"), "said": questions.prompt_said(st, p["id"], user)}
    mine = aside.set_aside_by(Engine.of(st), user, p)  # set aside by this user before (de2.aside): said with when
    if mine:
        out["set_aside"] = {"state": mine["state"], "ts": mine["ts"]}
    back = p.get("returned") or (mine or {}).get("returned")
    if back:  # it came back (de2.aside): the page says why it is asked again
        out["returned"] = _returned(st, back, lang)
    if p.get("reason"):  # the machine's suspicion: why it asks (the page says it beside the comparison)
        out["reason"] = p["reason"]
    if admin:
        out["details"] = p.get("details")
    return out


def _returned(st, info: dict, lang: str) -> dict:
    v = dict(info.get("values") or {})
    if v.get("identity") is not None:
        v["identity_name"] = edits.person_name(st, v["identity"], lang)
    return {"code": info["code"], "values": v}


def _next(request: Request, st) -> dict:
    eng = Engine.of(st).start()
    if not eng.ready:
        return {"ready": False, "status": dict(eng.status), "prompt": None, "upcoming": None, "progress": None}
    admin = _admin(request)
    opts = questions.prompt_options(st, _user(request))
    lang = _lang(request)
    return {"ready": True, "status": dict(eng.status),
            "prompt": present_prompt(st, opts[0] if opts else None, admin, lang, _user(request)),
            "upcoming": present_prompt(st, opts[1] if len(opts) > 1 else None, admin, lang, _user(request)),
            "progress": {**eng.progress(), "aside_mine": aside.items(st, _user(request))["mine"]}}


@router.get("/prompt/next")
def prompt_next(request: Request, dataset: str) -> dict:
    st = api_state._state(request, dataset)
    return _next(request, st)


def _count_by(suspicions) -> dict:
    counts: dict = {}
    for s in suspicions:
        for i in s["identities"]:
            counts[int(i)] = counts.get(int(i), 0) + 1
    return counts


@router.get("/prompt/open")
def prompt_open(request: Request, dataset: str, identity: int | None = Query(None, ge=0)) -> dict:
    """The open prompts of a person, or the count per person of the recording (People markers, Person done box)."""
    st = api_state._state(request, dataset)
    if not questions.Engine.of(st).start().ready:  # started like prompt/next: People / Person ask again later
        return {"prompts": [], "by_identity": {}, "suspicions": {}, "ready": False}
    out = questions.open_prompts(st, _user(request), identity)
    lang = _lang(request)
    # the machine's suspicions among them (questions.open_suspicions: the same prompt rows): with their reason and
    # what is at stake, so that People / Person say WHY they ask
    sus = {s["prompt"]: s for s in questions.open_suspicions(st, identity)}
    if identity is None:
        out["suspicions"] = {str(k): v for k, v in _count_by(sus.values()).items()}
    for p in out.get("prompts", []):
        s = sus.get(p["id"])
        if s is not None:
            p["reason"], p["at_stake"] = s["reason"], s["at_stake"]
        v = p["sentence"] = dict(p["sentence"], values=dict(p["sentence"]["values"]))
        if v["values"].get("identity") is not None:
            v["values"]["identity_name"] = edits.person_name(st, v["values"]["identity"], lang)
    return {**out, "ready": True}


@router.get("/prompt/show")
def prompt_show(request: Request, dataset: str, id: str = Query(..., min_length=3, max_length=4000),  # noqa: A002
                again: bool = Query(False), people: str | None = Query(None, max_length=400),
                review: bool = Query(False)) -> dict:
    """One prompt by its id, as the state describes it now (a link, a test): {prompt}; 409 edit.stale when it no
    longer fits. ``again``: the same prompt formed again after an edit made inside it (questions.refresh_prompt: the
    same people, their thumbnails picked again; ``people``: the identities the page showed, reference first)."""
    st = api_state._state(request, dataset)
    shown = _id_list(people, "people") if again and people else None
    now = questions._now()  # before the prompt is read: a review run's `since` (set-aside questions, de2.aside)
    p = _guard(st, lambda: questions.refresh_prompt(st, id, shown) if again else questions.resolve_prompt(st, id))
    out = {"prompt": present_prompt(st, p, _admin(request), _lang(request), _user(request))}
    if review:
        out["now"] = now
    return out


@router.get("/prompt/status")
def prompt_status(request: Request, dataset: str, id: str = Query(..., min_length=3, max_length=4000),  # noqa: A002
                  people: str | None = Query(None, max_length=400),
                  since: str | None = Query(None, min_length=10, max_length=40)) -> dict:
    """Is this prompt settled (questions.prompt_status)? Asked by a page after every commit and undo made while the
    prompt is open: {settled, why, prompt: the same prompt as the state describes it now (its open part) | null}."""
    st = api_state._state(request, dataset)
    shown = _id_list(people, "people") if people else None
    got = _guard(st, lambda: questions.prompt_status(st, id, _user(request), shown, since))
    return {"settled": got["settled"], "why": got["why"],
            "prompt": present_prompt(st, got["prompt"], _admin(request), _lang(request), _user(request))}


def _prompt_id(body: dict) -> str:
    pid = body.get("prompt") if isinstance(body, dict) else None
    if not isinstance(pid, str) or not 3 <= len(pid) <= 4000:
        raise AppError(422, "error.invalid", field="prompt")
    return pid


@router.post("/prompt/skip")
def prompt_skip(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    pid = _prompt_id(body)
    ids = _guard(st, lambda: questions.prompt_skip(st, pid, _user(request)))
    return {"asked": ids, **_next(request, st)}


@router.post("/prompt/unsure")
def prompt_unsure(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    pid = _prompt_id(body)
    cands = body.get("candidates")
    if cands is not None and (not isinstance(cands, list) or not all(isinstance(x, int) and not isinstance(x, bool)
                                                                     for x in cands)):
        raise AppError(422, "error.invalid", field="candidates")
    ids = _guard(st, lambda: questions.prompt_unsure(st, pid, _user(request), cands))
    return {"asked": ids, **_next(request, st)}


# --------------------------------------------------------------------------- set-aside questions (de2.aside)
def _aside_view(request: Request, st, identity: int | None) -> dict:
    got = _guard(st, lambda: aside.items(st, _user(request), identity))
    lang = _lang(request)
    for x in got["items"]:
        if x.get("returned"):
            x["returned"] = _returned(st, x["returned"], lang)
        if x.get("sentence"):
            v = x["sentence"] = dict(x["sentence"], values=dict(x["sentence"]["values"]))
            if v["values"].get("identity") is not None:
                v["values"]["identity_name"] = edits.person_name(st, v["values"]["identity"], lang)
        x["names"] = [edits.person_name(st, i, lang) for i in x["identities"]]
    for x in got["cant_tell"]:
        x["names"] = [edits.person_name(st, i, lang) for i in x["identities"]]
    return _clean({**got, "now": questions._now()})


@router.get("/prompt/aside")
def prompt_aside(request: Request, dataset: str, identity: int | None = Query(None, ge=0)) -> dict:
    """The set-aside questions still open (de2.aside.items): the user's own and others', back first."""
    st = api_state._state(request, dataset)
    return _aside_view(request, st, identity)


def _dets_field(body: dict, name: str) -> list[int]:
    v = body.get(name) if isinstance(body, dict) else None
    if not isinstance(v, list) or not 1 <= len(v) <= 64 or not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        raise AppError(422, "error.invalid", field=name)
    return v


def _manager(request: Request) -> None:
    user = request.state.user
    if not user or user["role"] not in ("admin", "manager"):
        raise AppError(403, "auth.manager_only")


@router.post("/prompt/cant-tell")
def prompt_cant_tell(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    """A manager: nobody can tell whether these two are one person (only on a pair two or more people were not sure
    about). Not evidence; the two stay apart and the Person page's Complete passes with a note."""
    _manager(request)
    st = api_state._state(request, dataset)
    a, b = _dets_field(body, "a"), _dets_field(body, "b")
    ids = _guard(st, lambda: aside.cant_tell(st, _user(request), a, b))
    return {"asked": ids}


@router.post("/prompt/reopen")
def prompt_reopen(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    """A manager takes a "can't tell" back: the pair is a question again."""
    _manager(request)
    st = api_state._state(request, dataset)
    a, b = _dets_field(body, "a"), _dets_field(body, "b")
    ids = _guard(st, lambda: aside.reopen(st, _user(request), a, b))
    return {"asked": ids}


@router.post("/prompt/dismiss")
def prompt_dismiss(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    """The user removes one of their own notes (a "not sure" in the edit bar outside a prompt)."""
    st = api_state._state(request, dataset)
    key = body.get("key") if isinstance(body, dict) else None
    if not isinstance(key, str) or not key.startswith("note:") or len(key) > 4000:
        raise AppError(422, "error.invalid", field="key")
    ids = _guard(st, lambda: aside.dismiss(st, _user(request), key))
    return {"asked": ids}
