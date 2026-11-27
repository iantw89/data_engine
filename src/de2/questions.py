"""Questions to a person, generated on demand from the state (docs/REDESIGN.md section 8).

Nothing is rebuilt in bulk. A question is identified by its shape plus anchor detections (its ``id`` string spells
them), so it survives state changes: an answer is checked against the question as the state describes it NOW and
refused (``Stale``) when its anchors no longer describe one; candidate numbers never move to other candidates.

Shapes and ids
* ``conflict:<evidence>`` - a statement in status ``conflict`` (``State.conflicts()``), always asked first.
  Choices: ``earlier_wrong`` (retract the statements it contradicts; ``State.retract`` then retries it),
  ``mine_wrong`` (retract the statement itself: ``State.retract`` accepts a row in ``conflict`` and marks it
  ``retracted``), ``same_anyway`` (``State.retry(force=True)``; only a ``same`` held by ``seen_apart``/``two_poses``),
  ``switch`` (every conflict: "both are right, a tracklet switches person": ``{choice: 'switch', starts: [det]}``
  cuts there at once and retries the held statement), ``unsure``. ``tracklets`` lists every tracklet the statements
  name, to look at over time.
* ``split(question, starts, user)``: a crop flagged "someone else" in any question cuts its tracklet at once
  (``POST work/split``); one undoable answer.
* ``same:<reference dets>;<candidate 1 dets>;...`` - a reference identity (the largest one with undecided
  candidates) and up to ``config.QUESTION_MAX_CANDIDATES`` candidates: unattached tracklets whose best
  ``propose.attach`` candidate is the reference, then ``propose.links(reference)``. Answer
  ``{choices: {"1": "in"|"out"|"unsure", ...}, flags: {det: "someone_else"|"not_object"|"mixed"|"bad_pose"}}``:
  in -> ``say_same(reference dets, candidate dets)``, out -> ``say_different``, unsure -> remembered in ``asked``,
  flags -> ``reject`` / ``say_different(odd='a')`` / a ``cut`` question. The next question keeps the reference while
  it has candidates (``config.QUESTION_STICKY_SHARE``).
* ``cut:<first>,<last>,<hint>`` - a strip of one tracklet (first and last detection = the tracklet as it is now;
  hint = where to look; -1 none). Source: crops flagged ``someone_else`` inside a sent answer (API use;
  the page splits at once instead) whose tracklet also holds unflagged crops of that side (rows ``cut.request``).
  Answer ``{starts: [det, ...]}`` -> ``cut(at=det)`` each, or ``{all_one: true}`` -> ``say_same`` over the crops shown.
* ``object:<first>,<last>`` - an unattached tracklet with >= ``config.UNATTACHED_MIN_CLEAR`` clear detections and no
  attach candidate, and not the reference or a candidate of a same question offered now. Answer ``{person: "yes"|"no"|"unsure", one_camera: bool}``: yes is recorded in ``asked``,
  no -> ``reject(tracklet, not_object)``.

Every shape also accepts ``{unsure: true}``; ``skip`` sets a question aside for that user. Crop flags are accepted on
every shape that shows crops (``FLAGS``).

API (``Engine.of(state)``, one per State; module functions use it)
* ``next_question(state, user)`` -> question dict or None: ``{id, shape, leverage, settles, seconds, ...shape
  fields}``; ``upcoming(state, user, after)`` the question that would come after ``after`` (for preloading).
* ``answer(state, question, answer, user)`` -> ``{answer, outcomes, summary: {code, values}, notes: [{code, values}],
  auto: [{tracklet, identity, score}], next}``. All operations run under the state's lock as one logical step; each
  is its own evidence row with ``context = {via: 'work', answer: <answer id>, question: <id>}``; then
  ``propose.auto_attach`` runs on every tracklet the outcomes list as ``detached``.
* ``undo(state, answer_id, user)`` retracts every statement of that answer (and what the machine attached after it),
  newest first. A retraction made by an answer is not undone (a retract cannot be retracted): ``kept`` says how many.
* ``skip(state, question, user)``, ``set_aside(state)``, ``reopen(state, asked_id)``, ``progress(state)``.
* ``Engine.start()`` warms the geometry and the proposers' summaries in a background thread; ``Engine.status``
  says how far it got and ``ready`` whether questions can be generated without waiting.

``asked`` rows (``state.sqlite3``, through ``State.asked_set / asked_update / asked_get``; one row per shape, anchors
and user). ``shape``: a question shape, ``same.pair`` (one candidate of a same question set
aside: anchors ``{a: reference dets, b: candidate dets}``) or ``cut.request`` (anchors ``{dets: [hint]}``, optional
``then`` = the conflict to retry after the cut). ``state``: answered | unsure | skipped | open | done | undone |
reopened. ``evidence``: JSON ``{answer, ids, auto}``. Unsure and skipped are per user; answered ``object`` questions
and open cut requests are for everybody.

Order: conflicts (newest first); then the cut questions a person asked for (a "two people" answer or a crop flagged
"someone else": they hold a statement back or are a known mix); then same and object questions by leverage =
(clear detections expected to be settled) / (expected seconds) (``config.QUESTION_*``), the reference a user is
building kept first while its leverage is at least ``QUESTION_STICKY_SHARE`` of the best.

Prompts (docs/REDESIGN.md 12.4; the new path, beside the shapes above until the pages are ported; see the section
"prompts" at the end): ``next_prompt(state, user)``, ``prompt_options``, ``resolve_prompt``, ``prompt_skip``,
``prompt_unsure``, ``prompt_answered``, ``record_unsure``, ``answer_undone``. Kinds ``compare`` / ``change`` /
``person``; no conflict prompt.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
import weakref
from datetime import datetime, timezone

import numpy as np

from . import config
from .state import OUT, State

log = logging.getLogger(__name__)

SHAPES = ("conflict", "same", "cut", "object")
FLAGS = ("someone_else", "not_object", "mixed", "bad_pose")
CHOICES = ("in", "out", "unsure")
CONFLICT_CHOICES = ("switch", "wrong_person", "earlier_wrong", "mine_wrong", "same_anyway", "unsure")
GEOMETRIC = ("seen_apart", "two_poses")


class Stale(Exception):
    """The question's anchors no longer describe the state (answer refused; ask for the next question)."""


class BadAnswer(ValueError):
    """The answer does not fit the question (``field`` names what)."""

    def __init__(self, field: str):
        super().__init__(field)
        self.field = field


class UnknownAnswer(KeyError):
    """No answer with that id (undo)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- proposer seams (tests replace these)
# Lock order: every call into the geometry or the proposers is made holding the state's lock first. State operations
# take the state's lock and then the geometry's (its checks); the geometry and the proposers' index take their own
# lock and then read the state. Two threads entering from opposite ends deadlock, so this module never enters the
# geometry without the state's lock.
def _geometry(st: State):
    from .geometry3d import Geometry
    with st.lock:
        return Geometry.maybe(st)


def _links(st: State, identity: int) -> list[dict]:
    # The proposers are called WITHOUT the state's lock: they take it themselves for their short consistent reads
    # (propose._Index.refresh, propose.links' ranking) and triangulate outside it (the Geometry never holds its own
    # lock while calling into the State), so a background refill never holds up an answer for seconds.
    if _geometry(st) is None:
        return []
    from . import propose
    return propose.links(st, identity, limit=2 * config.QUESTION_MAX_CANDIDATES)


def _attach(st: State, tracklet: int) -> list[dict]:
    if _geometry(st) is None:
        return []
    from . import propose
    return propose.attach(st, tracklet)


def _auto_attach(st: State, tracklets, author: str) -> dict:
    tracklets = sorted(set(int(t) for t in tracklets))
    with st.lock:
        if not tracklets or _geometry(st) is None:
            return {"attached": [], "outcome": None}
        from . import propose
        return propose.auto_attach(st, tracklets, author=author)


def _warm_geometry(st: State) -> None:
    """Every identity's 3D positions (one identity at a time under the state's lock, so that statements are not held
    up for long), then the proposers' index (propose.warm, quick once the positions are cached)."""
    g = _geometry(st)
    if g is None:
        return
    for r in st.identities():
        with st.lock:
            try:
                g.positions(r["id"])
            except KeyError:  # merged away meanwhile
                pass
    g.flush()
    from . import propose
    with st.lock:
        propose.warm(st)


# --------------------------------------------------------------------------- small helpers
def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip() != ""]


def parse(question_id: str) -> tuple[str, list]:
    """(shape, parts) of a question id; ValueError when it is not one."""
    shape, _, rest = str(question_id).partition(":")
    if shape not in SHAPES or not rest:
        raise ValueError(question_id)
    if shape == "conflict":
        return shape, [int(rest)]
    if shape == "same":
        groups = [_ints(g) for g in rest.split(";")]
        if len(groups) < 2 or any(not g for g in groups):
            raise ValueError(question_id)
        return shape, groups
    nums = _ints(rest)
    if (shape == "cut" and len(nums) != 3) or (shape == "object" and len(nums) != 2):
        raise ValueError(question_id)
    return shape, nums


def _spread(st: State, dets: np.ndarray, k: int) -> list[int]:
    """Up to k detections spread over time and over cameras: clear views (det['clear']: whole body, not cut by the
    border, not overlapped, tall enough) without flags whenever there are any. The time is split into k stretches;
    in each, the camera shown least so far, its detection nearest the stretch's middle."""
    d = np.asarray(dets, np.int64)
    if not len(d) or k <= 0:
        return []
    ok = (st.flags[d] & OUT) == 0
    good = ok & st.det["clear"][d]
    pool = d[good] if good.any() else d[ok] if ok.any() else d
    pool = pool[np.argsort(st.det["t"][pool], kind="stable")]
    if len(pool) <= k:
        return [int(x) for x in pool]
    cams = st.det["cam"][pool]
    used: dict = {}
    out = []
    edges = np.linspace(0, len(pool), k + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        seg = np.arange(lo, hi)
        counts = np.array([used.get(int(c), 0) for c in cams[seg]])
        cand = seg[counts == counts.min()]
        i = int(cand[np.argmin(np.abs(cand - (lo + hi - 1) / 2))])
        used[int(cams[i])] = used.get(int(cams[i]), 0) + 1
        out.append(int(pool[i]))
    return out


_STALE = threading.local()  # .ok: this thread takes the cached rankings as they are (prompt/next)


class Engine:
    """Caches and warm-up of one State's questions. ``Engine.of(state)``."""

    _by_state: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
    _lock_of = threading.Lock()
    background = True  # refill after an answer in a background thread (tests: inline)

    def __init__(self, st: State):
        self.st = st
        self._lock = threading.RLock()
        self._attach: dict[int, list] = {}   # lone tracklet -> attach candidates (computed for it while lone)
        self._links: dict[int, list] = {}    # identity -> links()
        self._sticky: dict[str, int] = {}    # user -> a detection of the reference they are building
        self._asked: list[dict] = []
        self._thread: threading.Thread | None = None
        self._refill_thread: threading.Thread | None = None
        self.status = {"stage": "waiting", "ready": False, "done": 0, "total": 0, "seconds": None}
        self.timings: dict = {}
        self._version = 0                    # bumped on every operation (memos below)
        self._memo: dict = {}
        self._dirty_links: set = set()
        self._dirty_attach: set = set()
        self._same_memo: dict = {}           # (reference, candidates) -> same question: kept until one is touched
        self._load_asked()
        self._unsubscribe = st.subscribe(self._on_outcome)

    @classmethod
    def of(cls, st: State) -> "Engine":
        with cls._lock_of:
            e = cls._by_state.get(st)
            if e is None:
                e = cls._by_state[st] = cls(st)
            return e

    # ------------------------------------------------------------------ warm-up
    @property
    def ready(self) -> bool:
        return bool(self.status["ready"])

    def start(self) -> "Engine":
        """Warm up in a background thread (idempotent)."""
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._warm, name=f"de2-warm-{self.st.ws.dataset}", daemon=True)
                self._thread.start()
        return self

    def warm(self) -> None:
        """Warm up in this thread (tests, CLI)."""
        self._warm()

    def _warm(self) -> None:
        t0 = time.perf_counter()
        try:
            self.status.update(stage="geometry")
            _warm_geometry(self.st)
            self.timings["geometry_s"] = round(time.perf_counter() - t0, 2)
            lone = self._lone()
            self.status.update(stage="attach", done=0, total=len(lone))
            for k, (tl, _i, _n) in enumerate(lone):
                self._attach_of(tl)
                self.status["done"] = k + 1
            self.timings["attach_s"] = round(time.perf_counter() - t0 - self.timings["geometry_s"], 2)
            self.status.update(ready=True, stage="links", seconds=round(time.perf_counter() - t0, 2))
            refs = self.st.identities(config.QUESTION_MIN_CLEAR)
            self.status.update(done=0, total=len(refs))
            for k, r in enumerate(refs):
                self._links_of(r["id"])
                self.status["done"] = k + 1
            self.status.update(stage="done", seconds=round(time.perf_counter() - t0, 2))
        except Exception:  # never leave the page waiting forever: questions are generated without the caches
            log.exception("warm-up of %s failed", self.st.ws.dataset)
            self.status.update(ready=True, stage="failed")

    def _refilling(self) -> bool:
        t = self._refill_thread
        return t is not None and t.is_alive()

    def _refill(self) -> None:
        """After an answer: recompute, in the background, what the operations made stale. Until it is done the
        questions use the stale entries (checked against the state when used) and skip what is not known yet, so the
        reply to an answer never waits for the proposers' indexes."""
        def run():
            try:
                while True:
                    with self._lock:
                        links = sorted(self._dirty_links)
                        attach = sorted(self._dirty_attach)
                    known = {r["id"] for r in self.st.identities(config.QUESTION_MIN_CLEAR)}
                    todo = [i for i in links if i in known]
                    lone = [tl for tl, _i, _n in self._lone()]
                    todo_attach = [tl for tl in lone if tl in attach or tl not in self._attach]
                    if not todo and not todo_attach and not [i for i in known if i not in self._links]:
                        with self._lock:
                            self._dirty_links -= set(links)
                            self._dirty_attach -= set(attach)
                        return
                    from .edits import pause_for_answers  # an answer being applied goes first
                    for i in todo:
                        pause_for_answers()
                        self._links_of(i, stale_ok=False)
                    for tl in todo_attach:
                        pause_for_answers()
                        self._attach_of(tl, stale_ok=False)
                    with self._lock:
                        self._dirty_links -= set(links) - set(todo)
                        self._dirty_attach -= set(attach) - set(todo_attach)
                    for r in self.st.identities(config.QUESTION_MIN_CLEAR):
                        if r["id"] not in self._links:
                            self._links_of(r["id"], stale_ok=False)
            except Exception:
                log.exception("refill failed")
        if not self.background:
            run()
            return
        with self._lock:
            if self._refilling():
                return
            self._refill_thread = threading.Thread(target=run, name="de2-refill", daemon=True)
            self._refill_thread.start()

    def _on_outcome(self, outcome) -> None:
        """Mark what an operation made stale (entries are kept until recomputed)."""
        ch = outcome.changes or {}
        touched = set(ch.get("identities", ())) | {int(i) for i, _, _ in ch.get("ranges", ())}
        spans = [(int(a), int(b)) for _, a, b in ch.get("ranges", ())]
        cut = {int(x) for pair in ch.get("cut", ()) for x in pair}
        with self.st.lock, self._lock:  # the state's lock first (see the lock order above)
            self._version += 1
            self._memo = {}
            if ch.get("reset") or ch.get("detections"):
                self._same_memo.clear()
            gone = touched | {int(x) for pair in ch.get("merged", ()) + ch.get("split", ()) for x in pair}
            for key in [k for k, held in self._same_memo.items() if held[0] & gone]:
                del self._same_memo[key]
            pools = self.__dict__.get("_change_pool")
            if pools is not None:
                if ch.get("reset") or ch.get("detections"):
                    pools.clear()
                for i in gone:
                    pools.pop(int(i), None)
            if not touched and not cut:
                return
            for i in list(self._links):
                if i in touched or any(c["identity"] in touched for c in self._links[i]):
                    self._dirty_links.add(i)
            for tl in list(self._attach):
                if tl in cut:
                    self._dirty_attach.add(tl)
                    continue
                try:
                    s = self.st.tracklet_summary(tl)
                except KeyError:
                    del self._attach[tl]
                    continue
                if any(s["t0"] <= b and s["t1"] >= a for a, b in spans) or                         any(c["identity"] in touched for c in self._attach[tl]):
                    self._dirty_attach.add(tl)

    # ------------------------------------------------------------------ proposer caches
    def _memoised(self, name, fn):
        with self._lock:
            version = self._version
            if name in self._memo:
                return self._memo[name]
        value = fn()
        with self._lock:
            if self._version == version:
                self._memo[name] = value
        return value

    def _lone(self) -> list[tuple]:
        """(tracklet, identity, n_clear) of tracklets alone in their identity, sizeable, largest first."""
        return self._memoised("lone", self._lone_now)

    def _lone_now(self) -> list[tuple]:
        out = []
        for r in self.st.identities(config.UNATTACHED_MIN_CLEAR):
            if r["n_tracklets"] == 1:
                out.append((self.st.tracklets_of(r["id"])[0], r["id"], r["n_clear"]))
        out.sort(key=lambda x: (-x[2], x[0]))
        return out

    def _attach_of(self, tl: int, stale_ok: bool | None = None) -> list | None:
        """Attach candidates of a lone tracklet; None when not known yet (only while a refill runs, or for a
        prompt: it never waits for one)."""
        stale_ok = (self._refilling() or getattr(_STALE, "ok", False)) if stale_ok is None else stale_ok
        with self._lock:
            v = self._attach.get(tl)
            dirty = tl in self._dirty_attach
        if v is not None and (stale_ok or not dirty):
            return v
        if stale_ok:
            return None
        try:
            own = self.st.identity_of(tl)
            v = [c for c in _attach(self.st, tl) if c["identity"] != own and c.get("n_match", 0) > 0
                 and c["score"] >= config.QUESTION_MIN_P]
        except Exception:
            log.exception("attach failed for tracklet %s", tl)
            v = []
        with self._lock:
            self._attach[tl] = v
            self._dirty_attach.discard(tl)
        return v

    def _links_of(self, identity: int, stale_ok: bool | None = None) -> list:
        """propose.links of an identity ([] when not known yet, only while a refill runs, or for a prompt)."""
        stale_ok = (self._refilling() or getattr(_STALE, "ok", False)) if stale_ok is None else stale_ok
        with self._lock:
            v = self._links.get(identity)
            dirty = identity in self._dirty_links
        if v is not None and (stale_ok or not dirty):
            return v
        if stale_ok:
            return []
        try:
            v = _links(self.st, identity)
        except Exception:
            log.exception("links failed for identity %s", identity)
            v = []
        with self._lock:
            self._links[identity] = v
            self._dirty_links.discard(identity)
        return v

    # ------------------------------------------------------------------ asked
    def _load_asked(self) -> None:
        self._asked = [self._row(r) for r in self.st.asked_get()]

    @staticmethod
    def _row(r: dict) -> dict:
        return dict(r, anchors=r["anchors"] or {}, evidence=r["evidence"] or {})

    def _record(self, shape: str, anchors: dict, state: str, by: str, evidence: dict | None = None) -> dict:
        st = self.st
        ts = _now()
        with st.lock:
            rid = st.asked_set(shape, anchors, state, by, evidence or {}, ts=ts)
            with self._lock:
                old = [r for r in self._asked if r["id"] == rid]
                if old:  # one row per (shape, anchors, user): updated in place
                    row = old[0]
                    row.update(state=state, ts=ts, evidence=evidence or {})
                else:
                    row = {"id": rid, "shape": shape, "anchors": anchors, "state": state, "by": by, "ts": ts,
                           "evidence": evidence or {}}
                    self._asked.append(row)
        return row

    def _set_state(self, row: dict, state: str) -> None:
        with self.st.lock:
            self.st.asked_update(row["id"], state=state)
            row["state"] = state

    def _set_evidence(self, row: dict, evidence: dict) -> None:
        with self.st.lock:
            self.st.asked_update(row["id"], evidence=evidence)
            row["evidence"] = evidence

    def _rows(self, shape=None, states=None, by=None) -> list[dict]:
        with self._lock:
            return [r for r in self._asked if (shape is None or r["shape"] == shape)
                    and (states is None or r["state"] in states) and (by is None or r["by"] == by)]

    def _set_aside_keys(self, user: str | None) -> set:
        """Question ids this user answered unsure or skipped (plus every answered object question)."""
        latest: dict = {}  # (key, by) -> the latest row (old rows are updated in place, new ones appended)
        for r in self._rows():
            key = r["anchors"].get("key")
            if not key:
                continue
            k = (key, r["by"])
            if k not in latest or (r["ts"] or "", r["id"]) >= (latest[k]["ts"] or "", latest[k]["id"]):
                latest[k] = r
        keys = set()
        for (key, by), r in latest.items():
            if r["state"] in ("unsure", "skipped") and (user is None or by == user):
                keys.add(key)
            elif r["state"] == "answered" and r["shape"] == "object":
                keys.add(key)
        return keys

    def _ident(self, det: int) -> int | None:
        st = self.st
        tl = int(st.tracklet_of[det])
        if tl < 0 or st.flags[det] & OUT:
            return None
        return st.identity_of(tl)

    def _excluded_pairs(self, user: str | None) -> set:
        """{(identity a, identity b)} this user set aside in a same question (unsure or skipped), mapped through the
        anchors to the identities they are in now."""
        out = set()
        if user is None:
            return out
        for r in self._rows("same.pair", ("unsure", "skipped"), user):
            ia = {self._ident(d) for d in r["anchors"]["a"]} - {None}
            ib = {self._ident(d) for d in r["anchors"]["b"]} - {None}
            for x in ia:
                for y in ib:
                    out.add((x, y))
                    out.add((y, x))
        return out

    # ------------------------------------------------------------------ candidates
    def candidates(self, ref: int, user: str | None, excluded: set | None = None) -> list[dict]:
        """Undecided candidates of reference identity `ref`, best first (at most QUESTION_MAX_CANDIDATES)."""
        st = self.st
        excluded = self._excluded_pairs(user) if excluded is None else excluded
        try:
            st.identity_summary(ref)
        except KeyError:
            return []
        out, seen = [], {ref}
        for tl, i, n, c in self._attach_best().get(ref, ()):
            if i in seen or (ref, i) in excluded or n < config.QUESTION_MIN_CLEAR:
                continue
            seen.add(i)
            out.append({"kind": "tracklet", "identity": i, "tracklet": tl, "p": float(c["score"]), "n_clear": n,
                        "why": {"attach": {k: c.get(k) for k in ("score", "n_compared", "n_match", "n_overlap")}}})
        out.sort(key=lambda c: -c["n_clear"] * c["p"])
        for x in self._links_of(ref):
            i = int(x["identity"])
            if i in seen or (ref, i) in excluded or x["p"] < config.QUESTION_MIN_P \
                    or x["n_clear"] < config.QUESTION_MIN_CLEAR:
                continue
            try:
                n = st.identity_summary(i)["n_clear"]
            except KeyError:
                continue
            if any(e["source"] == "human" for e in st.edges_between(ref, i, "different")):
                continue  # said apart since the links were computed
            seen.add(i)
            out.append({"kind": "identity", "identity": i, "p": float(x["p"]), "n_clear": n, "why": x.get("why")})
        return out[:config.QUESTION_MAX_CANDIDATES]

    def _attach_best(self) -> dict:
        """identity -> [(tracklet, its identity, n_clear, best attach candidate)] of lone tracklets whose best attach
        candidate it is."""
        def build():
            out: dict = {}
            for tl, i, n in self._lone():
                cands = self._attach_of(tl)
                if cands and _exists(self.st, cands[0]["identity"]):
                    out.setdefault(cands[0]["identity"], []).append((tl, i, n, cands[0]))
            return out
        return self._memoised("attach_best", build)

    # ------------------------------------------------------------------ question builders
    def _identity_dets(self, identity: int) -> np.ndarray:
        parts = [np.asarray(self.st.dets_of(t), np.int64) for t in self.st.tracklets_of(identity)]
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)

    def _same(self, ref: int, cands: list[dict]) -> dict:
        st = self.st
        ref_crops = _spread(st, self._identity_dets(ref), config.QUESTION_REF_CROPS)
        items = []
        for k, c in enumerate(cands, start=1):
            dets = st.dets_of(c["tracklet"]) if c["kind"] == "tracklet" else self._identity_dets(c["identity"])
            crops = _spread(st, dets, config.QUESTION_CANDIDATE_CROPS)
            if crops:
                items.append({**c, "n": k, "crops": crops, "summary": st.identity_summary(c["identity"])})
        for k, c in enumerate(items, start=1):
            c["n"] = k
        qid = "same:" + ";".join(",".join(str(d) for d in g) for g in [ref_crops] + [c["crops"] for c in items])
        n_ref = st.identity_summary(ref)["n_clear"]
        settles = sum(min(c["n_clear"], n_ref) * (c["p"] + config.QUESTION_OUT_SETTLES * (1 - c["p"]))
                      for c in items)
        seconds = config.QUESTION_SECONDS["same"] + config.QUESTION_SECONDS["same_per_candidate"] * len(items)
        weight = n_ref / (n_ref + config.QUESTION_REF_HALF_CLEAR)   # large references first (config)
        return {"id": qid, "shape": "same", "reference": {"identity": ref, "crops": ref_crops,
                                                          "summary": st.identity_summary(ref)},
                "candidates": items, "settles": round(settles, 1), "seconds": seconds, "weight": round(weight, 3),
                "leverage": round(weight * settles / seconds, 3)}

    def _strip(self, tl: int, hint: int | None) -> list[int]:
        d = np.asarray(self.st.dets_of(tl), np.int64)
        n, L = config.QUESTION_STRIP_CROPS, len(d)
        if L <= n:
            return [int(x) for x in d]
        where = np.flatnonzero(d == hint) if hint is not None and hint >= 0 else np.zeros(0, np.int64)
        if not len(where):
            idx = np.linspace(0, L - 1, n).round().astype(int)
        else:
            h = int(where[0])
            w = max(n // 4, L // 16)
            dense = np.linspace(max(0, h - w), min(L - 1, h + w), n // 2).round().astype(int)
            sparse = np.linspace(0, L - 1, n - n // 2).round().astype(int)
            idx = np.r_[dense, sparse, h]
        return [int(d[i]) for i in np.unique(idx)]

    def _cut(self, tl: int, hint: int | None, source: dict | None = None) -> dict | None:
        st = self.st
        d = st.dets_of(tl)
        if len(d) < 2:
            return None
        s = st.tracklet_summary(tl)
        first, last = int(d[0]), int(d[-1])
        hint = -1 if hint is None or hint not in set(d.tolist()) else int(hint)
        settles = float(s["n_clear"])
        seconds = config.QUESTION_SECONDS["cut"]
        return {"id": f"cut:{first},{last},{hint}", "shape": "cut", "tracklet": tl, "hint": None if hint < 0 else hint,
                "camera": s["camera"], "identity": s["identity"], "strip": self._strip(tl, hint), "n": s["n"],
                "source": source or {}, "settles": settles, "seconds": seconds,
                "leverage": round(settles / seconds, 3)}

    def _object(self, tl: int) -> dict:
        st = self.st
        d = st.dets_of(tl)
        s = st.tracklet_summary(tl)
        settles = s["n_clear"] * config.QUESTION_OBJECT_SETTLES
        seconds = config.QUESTION_SECONDS["object"]
        return {"id": f"object:{int(d[0])},{int(d[-1])}", "shape": "object", "tracklet": tl, "camera": s["camera"],
                "identity": s["identity"], "crops": _spread(st, d, config.QUESTION_OBJECT_CROPS), "n": s["n"],
                "n_clear": s["n_clear"], "settles": float(settles), "seconds": seconds,
                "leverage": round(settles / seconds, 3)}

    def _conflict(self, row: dict) -> dict:
        st = self.st
        c = (row["result"] or {}).get("conflict") or {}
        p = row["payload"] or {}
        a = [int(x) for x in p.get("a") or ([p["at"]] if "at" in p else [])]
        b = [int(x) for x in p.get("b") or []]
        idents = {self._ident(x) for x in a + b} - {None}
        settles = float(sum(st.identity_summary(i)["n_clear"] for i in idents))
        earlier = [int(e) for e in c.get("evidence") or []]
        choices = ["switch", "wrong_person"] + (["earlier_wrong"] if earlier else []) + ["mine_wrong"]
        if row["kind"] == "same" and c.get("kind") in GEOMETRIC:
            choices.append("same_anyway")
        choices.append("unsure")
        # every tracklet the statements name, with the detection shown for it (to look at it over time)
        named = list(a) + list(b)
        for e in earlier:
            er = st.evidence(e)
            ep = (er or {}).get("payload") or {}
            named += [int(x) for x in (ep.get("a") or []) + (ep.get("b") or []) + ([ep["at"]] if "at" in ep else [])]
        tracklets = {}
        for d in named:
            tl = int(st.tracklet_of[d])
            if tl >= 0 and tl not in tracklets:
                tracklets[tl] = d
        # then the other tracklets of the people involved (one of them may be the one in the wrong person), largest first
        for i in sorted(idents):
            for tl in sorted(st.tracklets_of(i), key=lambda x: -st.tracklet_summary(x)["n_clear"]):
                if tl not in tracklets and len(tracklets) < 20:
                    d = _spread(st, st.dets_of(tl), 1)
                    if d:
                        tracklets[tl] = d[0]
        return {"id": f"conflict:{row['id']}", "shape": "conflict", "evidence": row["id"], "kind": row["kind"],
                "conflict": {"kind": c.get("kind"), "evidence": earlier,
                             "tracklet": (c.get("detail") or {}).get("tracklet")},
                "a": a[:16], "b": b[:16], "reason": p.get("reason"),
                "author": row["author"], "ts": row["ts"], "source": row["source"], "choices": choices,
                "tracklets": [{"tracklet": tl, "det": d} for tl, d in tracklets.items()],
                "settles": settles, "seconds": config.QUESTION_SECONDS["conflict"], "leverage": None}

    # ------------------------------------------------------------------ choosing
    def _deferred_conflicts(self) -> set:
        return {r["anchors"].get("then") for r in self._rows("cut.request", ("open",))} - {None}

    def _conflict_options(self, user, aside) -> list[dict]:
        deferred = self._deferred_conflicts()
        out = []
        for row in self.st.conflicts():
            key = f"conflict:{row['id']}"
            if key in aside or row["id"] in deferred:
                continue
            out.append(self._conflict(row))
        return out

    def _cut_options(self, user, aside) -> list[dict]:
        out, seen = [], set()
        for r in self._rows("cut.request", ("open",)):
            hint = int(r["anchors"]["dets"][0])
            tl = int(self.st.tracklet_of[hint])
            q = self._cut(tl, hint, {"request": r["id"], "then": r["anchors"].get("then")}) if tl >= 0 else None
            if q is None:
                self._set_state(r, "done")
                continue
            if q["id"] in aside or tl in seen:
                continue
            seen.add(tl)
            out.append(q)
        return out

    def _object_options(self, user, aside, limit=3) -> list[dict]:
        out = []
        for tl, _i, _n in self._lone():
            if self._attach_of(tl) is None or self._attach_of(tl):
                continue  # not known yet, or it has a candidate
            q = self._object(tl)
            if q["id"] in aside:
                continue
            out.append(q)
            if len(out) >= limit:
                break
        return out

    def _same_options(self, user, sticky_ref=None) -> tuple[list[dict], dict | None]:
        excluded = self._excluded_pairs(user)
        found, sticky = [], None
        if sticky_ref is not None:
            cands = self.candidates(sticky_ref, user, excluded)
            if cands:
                sticky = self._same_cached(sticky_ref, cands)
        for r in self.st.identities(config.QUESTION_MIN_CLEAR):
            if len(found) >= config.QUESTION_REFERENCES:
                break
            if r["id"] == sticky_ref:
                if sticky:
                    found.append(sticky)
                continue
            cands = self.candidates(r["id"], user, excluded)
            if cands:
                found.append(self._same_cached(r["id"], cands))
        return found, sticky

    def _same_cached(self, ref: int, cands: list[dict]) -> dict:
        """_same, kept while neither the reference nor a candidate is touched by an operation (prompt/next does not
        pick the crops of people untouched since the last call again: the slow part of a call)."""
        key = (ref, tuple((c["kind"], c["identity"], c.get("tracklet"), round(float(c["p"]), 4)) for c in cands))
        with self._lock:
            held = self._same_memo.get(key)
            version = self._version
        if held is not None:
            return held[1]
        q = self._same(ref, cands)
        with self._lock:
            if self._version == version:
                if len(self._same_memo) > 4096:
                    self._same_memo.clear()
                self._same_memo[key] = ({ref} | {c["identity"] for c in cands}, q)
        return q

    def options(self, user: str | None) -> list[dict]:
        """Every open question considered now, the one to ask first first."""
        t0 = time.perf_counter()
        out = self._options(user)
        self.timings["next_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        return out

    def _options(self, user: str | None) -> list[dict]:
        aside = self._set_aside_keys(user)
        conflicts = self._conflict_options(user, aside)
        sticky_det = self._sticky.get(user) if user is not None else None
        sticky_ref = self._ident(sticky_det) if sticky_det is not None else None
        same, sticky = self._same_options(user, sticky_ref)
        same = [q for q in same if q["id"] not in aside]
        cuts = sorted(self._cut_options(user, aside), key=lambda q: -q["leverage"])
        busy = {i for q in same for i in [q["reference"]["identity"]] + [c["identity"] for c in q["candidates"]]}
        objects = [q for q in self._object_options(user, aside) if q["identity"] not in busy]
        rest = sorted(same + objects, key=lambda q: -q["leverage"])
        if sticky is not None and sticky["id"] not in aside and rest and \
                sticky["leverage"] >= config.QUESTION_STICKY_SHARE * rest[0]["leverage"]:
            rest = [sticky] + [q for q in rest if q["id"] != sticky["id"]]
        return conflicts + cuts + rest

    def next_question(self, user: str | None, exclude=()) -> dict | None:
        opts = [q for q in self.options(user) if q["id"] not in set(exclude)]
        return opts[0] if opts else None

    # ------------------------------------------------------------------ validation
    def resolve(self, question_id: str) -> dict:
        """The question with this id as the state describes it now; Stale when its anchors no longer fit."""
        st = self.st
        try:
            shape, parts = parse(question_id)
        except ValueError:
            raise BadAnswer("question") from None
        n = st.n_det
        flat = [x for g in parts for x in (g if isinstance(g, list) else [g])]
        if shape != "conflict" and any(x < -1 or x >= n for x in flat):
            raise BadAnswer("question")
        if shape == "conflict":
            row = st.evidence(parts[0])
            if row is None or row["status"] != "conflict":
                raise Stale(question_id)
            return self._conflict(row)
        if shape == "same":
            ref_set = {self._ident(d) for d in parts[0]}
            if len(ref_set) != 1 or None in ref_set:
                raise Stale(question_id)
            ref = ref_set.pop()
            items, seen = [], {ref}
            for k, g in enumerate(parts[1:], start=1):
                s = {self._ident(d) for d in g}
                if len(s) != 1 or None in s:
                    raise Stale(question_id)
                i = s.pop()
                if i in seen:
                    raise Stale(question_id)
                seen.add(i)
                items.append({"n": k, "identity": i, "crops": g})
            return {"id": question_id, "shape": "same", "reference": {"identity": ref, "crops": parts[0]},
                    "candidates": items}
        if shape == "cut":
            first, last, hint = parts
            tl = int(st.tracklet_of[first])
            d = st.dets_of(tl) if tl >= 0 else []
            if tl < 0 or int(st.tracklet_of[last]) != tl or int(d[0]) != first or int(d[-1]) != last:
                raise Stale(question_id)
            q = self._cut(tl, hint)
            if q is None:
                raise Stale(question_id)
            for r in self._rows("cut.request", ("open",)):
                if int(st.tracklet_of[int(r["anchors"]["dets"][0])]) == tl:
                    q["source"] = {"request": r["id"], "then": r["anchors"].get("then")}
            return q
        first, last = parts
        tl = int(st.tracklet_of[first])
        if tl < 0 or int(st.tracklet_of[last]) != tl:
            raise Stale(question_id)
        d = st.dets_of(tl)
        if int(d[0]) != first or int(d[-1]) != last or st.identity_of(tl) is None:
            raise Stale(question_id)
        return self._object(tl)

    # ------------------------------------------------------------------ answering
    def answer(self, question_id: str, answer: dict, user: str) -> dict:
        st = self.st
        if not isinstance(answer, dict):
            raise BadAnswer("answer")
        aid = uuid.uuid4().hex[:12]
        context = {"via": "work", "answer": aid, "question": question_id}
        with st.lock:
            q = self.resolve(question_id)
            flags = self._flags(q, answer.get("flags") or {})
            ops = _Ops(st, user, context)
            notes: list[dict] = []
            if answer.get("unsure") is True and not flags:
                state = "unsure"
                summary = {"code": "work.summary.unsure", "values": {}}
                if q["shape"] == "same":
                    for c in q["candidates"]:
                        self._record("same.pair", {"a": q["reference"]["crops"], "b": c["crops"]}, "unsure", user)
            else:
                state = "answered"
                summary = getattr(self, f"_answer_{q['shape']}")(q, answer, flags, ops, user, notes)
                if summary.get("unsure_only"):
                    state = "unsure"
                    summary = {"code": "work.summary.unsure", "values": {}}
            if ops.moved:
                auto = {"attached": self._after_move(ops, notes)}
            else:
                auto = _auto_attach(st, ops.detached(), author="machine")
                if auto.get("outcome") is not None and auto["outcome"].status == "applied":
                    ops.auto.append(auto["outcome"].evidence_id)
            if auto.get("attached"):
                notes.append({"code": "work.note.auto", "values": {"count": len(auto["attached"])}})
            for o in ops.outcomes:
                if o.status == "conflict" and (st.evidence(o.evidence_id) or {}).get("status") == "conflict":
                    notes.append({"code": "work.note.conflict", "values": {}})
                    break
            evidence = {"answer": aid, "ids": [o.evidence_id for o in ops.outcomes], "auto": ops.auto,
                        "summary": summary, "notes": notes}
            row = self._record(q["shape"], {"key": question_id, "dets": _anchors(q)}, state, user, evidence)
            for r in ops.requests:
                r["evidence"] = {"answer": aid}
                self._set_evidence(r, {"answer": aid})
            for r in ops.pairs:
                self._set_evidence(r, {"answer": aid})
            if q["shape"] == "same" and q["reference"]["crops"]:
                self._sticky[user] = int(q["reference"]["crops"][0])
        if ops.outcomes or ops.auto:
            self._refill()
        held = summary.pop("held", []) if isinstance(summary, dict) else []
        return {"answer": aid, "asked": row["id"], "question": q, "held": held,
                "outcomes": [_outcome(o) for o in ops.outcomes], "summary": summary, "notes": notes,
                "auto": auto.get("attached") or []}

    def _flags(self, q: dict, flags: dict) -> dict:
        out = {}
        if not isinstance(flags, dict):
            raise BadAnswer("flags")
        for k, v in flags.items():
            try:
                d = int(k)
            except (TypeError, ValueError):
                raise BadAnswer("flags") from None
            if v not in FLAGS or d < 0 or d >= self.st.n_det or int(self.st.tracklet_of[d]) < 0:
                raise BadAnswer("flags")
            out[d] = v
        if out and q["shape"] == "conflict":
            raise BadAnswer("flags")
        return out

    def _reject_flags(self, flags: dict, ops: "_Ops") -> int:
        n = 0
        for reason in ("not_object", "mixed", "bad_pose"):
            dets = sorted(d for d, v in flags.items() if v == reason)
            if dets:
                ops.run("reject", dets=dets, reason=reason)
                n += len(dets)
        return n

    def _answer_same(self, q, answer, flags, ops, user, notes) -> dict:
        st = self.st
        choices = answer.get("choices") or {}
        if not isinstance(choices, dict):
            raise BadAnswer("choices")
        by_n = {str(c["n"]): c for c in q["candidates"]}
        for k, v in choices.items():
            if str(k) not in by_n or v not in CHOICES:
                raise BadAnswer("choices")
        sides = {"ref": [int(d) for d in q["reference"]["crops"]]}
        for c in q["candidates"]:
            sides[str(c["n"])] = [int(d) for d in c["crops"]]
        side_of = {}
        for d in flags:
            i = self._ident(d)
            if i == q["reference"]["identity"]:
                side_of[d] = "ref"
            else:
                match = [c for c in q["candidates"] if c["identity"] == i]
                if not match:
                    raise BadAnswer("flags")
                side_of[d] = str(match[0]["n"])
        flagged = self._reject_flags(flags, ops)
        # "someone else": the crop's tracklet is not this side's object
        for d, v in sorted(flags.items()):
            if v != "someone_else":
                continue
            flagged += 1
            side = sides[side_of[d]]
            tl = int(st.tracklet_of[d])
            mates = [x for x in side if x != d and x not in flags and int(st.tracklet_of[x]) == tl]
            others = [x for x in side if x not in flags and int(st.tracklet_of[x]) != tl]
            if mates or not others:
                ops.request_cut(d, user)
            else:
                ops.run("say_different", a=[d], b=others, odd="a")
        ref = [d for d in sides["ref"] if d not in flags]
        joined, outs, unsure, count = 0, 0, 0, 0
        for c in q["candidates"]:
            v = choices.get(str(c["n"]), "unsure")
            mine = [d for d in sides[str(c["n"])] if d not in flags]
            if v == "unsure" or not mine or not ref:
                unsure += 1
                ops.pairs.append(self._record("same.pair", {"a": sides["ref"], "b": sides[str(c["n"])]},
                                              "unsure", user))
                continue
            if v == "in":
                o = ops.run("say_same", a=ref, b=mine)
                if o.status == "applied":
                    joined += 1
                    count += o.changes.get("dets", 0)
            else:
                o = ops.run("say_different", a=ref, b=mine)
                outs += 1
                count += o.changes.get("dets", 0)
        if flagged:
            notes.append({"code": "work.note.flags", "values": {"count": flagged}})
        if unsure == len(q["candidates"]) and not flagged:
            return {"unsure_only": True}
        kept = self._ident(ref[0]) if ref else q["reference"]["identity"]
        if joined:
            return {"code": "work.summary.joined", "values": {"joined": joined, "kept": kept, "count": count,
                                                               "out": outs}}
        if outs:
            return {"code": "work.summary.out", "values": {"out": outs, "count": outs, "kept": kept}}
        return {"code": "work.summary.flagged", "values": {"count": flagged}}

    def _answer_cut(self, q, answer, flags, ops, user, notes) -> dict:
        st = self.st
        tl = q["tracklet"]
        d = st.dets_of(tl)
        members = set(d.tolist())
        starts = answer.get("starts") or []
        if not isinstance(starts, list) or any(not isinstance(x, int) or x not in members for x in starts) \
                or int(d[0]) in starts:
            raise BadAnswer("starts")
        for x in flags:
            if x not in members:
                raise BadAnswer("flags")
        flagged = self._reject_flags({k: v for k, v in flags.items() if v != "someone_else"}, ops)
        for x, v in flags.items():
            if v == "someone_else" and x not in starts:
                starts.append(x)   # a crop of someone else in the strip: a change starts there
        frame = st.det["frame"]
        starts = sorted(set(starts), key=lambda x: int(frame[x]))
        count = 0
        if starts:
            for at in starts:
                o = ops.run("cut", at=at)
                count += o.changes.get("dets", 0)
            summary = {"code": "work.summary.cut", "values": {"parts": len(starts) + 1, "count": count}}
        elif answer.get("all_one") is True:
            shown = [x for x in q["strip"] if x not in flags]
            if len(shown) >= 2:
                h = len(shown) // 2
                ops.run("say_same", a=shown[:h], b=shown[h:])
            summary = {"code": "work.summary.all_one", "values": {"count": len(q["strip"])}}
        elif flagged:
            summary = {"code": "work.summary.flagged", "values": {"count": flagged}}
        else:
            raise BadAnswer("starts")
        if flagged:
            notes.append({"code": "work.note.flags", "values": {"count": flagged}})
        for r in self._rows("cut.request", ("open",)):
            hint = int(r["anchors"]["dets"][0])
            if hint in members:
                self._set_state(r, "done")
                ops.closed.append(r)
                then = r["anchors"].get("then")
                if then is not None:
                    row = st.evidence(int(then))
                    if row and row["status"] == "conflict":
                        o = st.retry(int(then), user)
                        ops.outcomes.append(o)
        return summary

    def _answer_object(self, q, answer, flags, ops, user, notes) -> dict:
        v = answer.get("person")
        if v not in ("yes", "no", "unsure"):
            raise BadAnswer("person")
        members = set(self.st.dets_of(q["tracklet"]).tolist())
        if any(x not in members for x in flags):
            raise BadAnswer("flags")
        flagged = self._reject_flags({k: f for k, f in flags.items() if f != "someone_else"}, ops)
        for x, f in flags.items():
            if f == "someone_else":
                ops.request_cut(x, user)
                flagged += 1
        if flagged:
            notes.append({"code": "work.note.flags", "values": {"count": flagged}})
        if v == "unsure":
            return {"unsure_only": True} if not flagged else {"code": "work.summary.flagged",
                                                               "values": {"count": flagged}}
        if v == "no":
            o = ops.run("reject", tracklet=q["tracklet"], reason="not_object")
            return {"code": "work.summary.not_person", "values": {"count": int(o.changes.get("dets", 0))}}
        return {"code": "work.summary.person_one_camera" if answer.get("one_camera") else "work.summary.person",
                "values": {"count": q["n"]}}

    def _answer_conflict(self, q, answer, flags, ops, user, notes) -> dict:
        st = self.st
        v = answer.get("choice")
        if v not in q["choices"]:
            raise BadAnswer("choice")
        eid = q["evidence"]
        if v == "unsure":
            return {"unsure_only": True}
        if v == "mine_wrong":
            ops.run("retract", evidence_id=eid)
            return {"code": "work.summary.kept_earlier", "values": {}}
        if v == "same_anyway":
            o = st.retry(eid, user, force=True)
            ops.outcomes.append(o)
            return {"code": "work.summary.forced" if o.status != "conflict" else "work.summary.still_conflict",
                    "values": {"count": int(o.changes.get("dets", 0))}}
        if v == "wrong_person":
            tl = answer.get("tracklet")
            if not isinstance(tl, int) or tl not in {x["tracklet"] for x in q.get("tracklets", [])}:
                raise BadAnswer("tracklet")
            summary = self._move_out(tl, ops, user, notes)
            row = st.evidence(eid)
            if row and row["status"] == "conflict" and summary.get("code") != "work.summary.held_by_people":
                o = st.retry(eid, user)
                ops.outcomes.append(o)
                row = st.evidence(eid)
            if summary.get("code") != "work.summary.held_by_people":
                notes.insert(0, {"code": "work.note.both_hold" if row and row["status"] != "conflict"
                                 else "work.note.still_conflict", "values": {}})
            return summary
        if v == "switch":
            at = self._cuts(answer.get("starts"), ops)
            row = st.evidence(eid)
            if row and row["status"] == "conflict":
                o = st.retry(eid, user)
                ops.outcomes.append(o)
                row = st.evidence(eid)
            if row and row["status"] == "conflict":
                kind = ((row["result"] or {}).get("conflict") or {}).get("kind")
                notes.append({"code": f"conflict.explain.{kind}", "values": {}})
                return {"code": "work.summary.switch_still", "values": {"time": at}}
            return {"code": "work.summary.switch_resolved", "values": {"time": at}}
        # earlier_wrong
        held = None
        for e in q["conflict"]["evidence"]:
            row = st.evidence(e)
            if row is None or row["status"] not in ("applied", "noop"):
                continue
            o = ops.run("retract", evidence_id=e)
            for rid, status in o.changes.get("retried") or ():
                if rid == eid:
                    held = status
        row = st.evidence(eid)
        if row and row["status"] == "conflict":
            o = st.retry(eid, user)
            ops.outcomes.append(o)
            held = o.status
        if held == "conflict":
            return {"code": "work.summary.still_conflict", "values": {"count": 0}}
        return {"code": "work.summary.earlier_withdrawn", "values": {"count": len(q["conflict"]["evidence"])}}

    def _move_out(self, tracklet: int, ops: "_Ops", user: str, notes: list) -> dict:
        """"This tracklet is not this person": say_different(its crops, the rest of its person's representative crops,
        odd='a'), which cuts the machine links that hold it; the auto-attach after the answer may place it elsewhere.
        Held by people's answers only: nothing changes and the summary names the answers (``held``)."""
        st = self.st
        try:
            own = st.identity_of(int(tracklet))
        except KeyError:
            raise BadAnswer("tracklet") from None
        if own is None:
            raise BadAnswer("tracklet")
        mine = _spread(st, st.dets_of(int(tracklet)), config.QUESTION_CANDIDATE_CROPS)
        rest_dets = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in st.tracklets_of(own) if t != tracklet]
                                   or [np.zeros(0, np.int64)])
        rest = _spread(st, rest_dets, config.QUESTION_REF_CROPS)
        if not mine or not rest:
            raise BadAnswer("tracklet")  # alone in its person already
        o = ops.run("say_different", a=mine, b=rest, odd="a")
        ops.moved.append(int(tracklet))
        if o.status == "conflict":
            held = [int(e) for e in (o.conflict or {}).get("evidence", [])]
            ops.run("retract", evidence_id=o.evidence_id)  # an attempt only: it leaves no statement in conflict
            return {"code": "work.summary.held_by_people", "values": {"person": own, "count": len(held)},
                    "held": held}
        ops.moved_from = own
        return {"code": "work.summary.moved", "values": {"person": own, "count": int(o.changes.get("dets", 0))}}

    def move_out(self, question_id, tracklet: int, user: str) -> dict:
        """The same action outside a conflict (a same question's tile, the Person page's "Not this person")."""
        st = self.st
        aid = uuid.uuid4().hex[:12]
        context = {"via": "work", "answer": aid, "question": question_id, "move_out": int(tracklet)}
        notes: list = []
        with st._lock:
            ops = _Ops(st, user, context)
            summary = self._move_out(int(tracklet), ops, user, notes)
            held = summary.pop("held", [])
            auto = self._after_move(ops, notes)
            evidence = {"answer": aid, "ids": [o.evidence_id for o in ops.outcomes], "auto": ops.auto,
                        "summary": summary, "notes": notes}
            self._record("move", {"key": f"move:{int(tracklet)}", "dets": [], "question": question_id}, "answered",
                         user, evidence)
        self._refill()
        return {"answer": aid, "outcomes": [_outcome(o) for o in ops.outcomes], "summary": summary, "notes": notes,
                "auto": auto, "held": held}

    def _after_move(self, ops: "_Ops", notes: list) -> list:
        """Auto-attach what the operations detached and say where a moved tracklet went."""
        st = self.st
        auto = _auto_attach(st, ops.detached() | set(ops.moved), author="machine")
        if auto.get("outcome") is not None and auto["outcome"].status == "applied":
            ops.auto.append(auto["outcome"].evidence_id)
        for t in ops.moved:
            if ops.moved_from is None:
                continue
            now = st.identity_of(t)
            if now is not None and len(st.tracklets_of(now)) > 1:
                notes.append({"code": "work.note.attached_to", "values": {"person": now}})
            else:
                notes.append({"code": "work.note.alone", "values": {}})
        ops.moved.clear()
        return auto.get("attached") or []

    def _cuts(self, starts, ops: "_Ops") -> str:
        """Cut at each detection of `starts` (where a different person starts; several switches allowed). Returns
        the time of the first cut as m:ss.s."""
        st = self.st
        if not isinstance(starts, list) or not starts or len(starts) > 50:
            raise BadAnswer("starts")
        for x in starts:
            if not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < st.n_det:
                raise BadAnswer("starts")
            tl = int(st.tracklet_of[x])
            if tl < 0 or int(st.dets_of(tl)[0]) == x:
                raise BadAnswer("starts")
        frame = st.det["frame"]
        starts = sorted(set(starts), key=lambda x: (int(st.tracklet_of[x]), int(frame[x])))
        for at in starts:
            ops.run("cut", at=at)
        return _clock(int(st.det["t"][starts[0]]))

    def split(self, question_id, starts, user: str) -> dict:
        """A crop flagged "someone else" (any question): cut its tracklet where a different person starts, at once.
        One undoable answer; held statements the cut frees are retried (State does it after any operation; this
        also retries the conflicts that name a detection of a tracklet just cut)."""
        st = self.st
        aid = uuid.uuid4().hex[:12]
        context = {"via": "work", "answer": aid, "question": question_id, "split": True}
        with st._lock:
            ops = _Ops(st, user, context)
            at = self._cuts(starts, ops)
            retried = [r for o in ops.outcomes for r in (o.changes.get("retried") or ()) if r[1] != "conflict"]
            cut = {c for o in ops.outcomes for pair in o.changes.get("cut", ()) for c in pair}
            for row in st.conflicts():
                pl = row["payload"] or {}
                if any(int(st.tracklet_of[d]) in cut for d in list(pl.get("a") or []) + list(pl.get("b") or [])):
                    o = st.retry(row["id"], user)
                    ops.outcomes.append(o)
                    if o.status != "conflict":
                        retried.append([row["id"], o.status])
            count = sum(int(o.changes.get("dets", 0)) for o in ops.outcomes if o.status == "applied")
            auto = _auto_attach(st, ops.detached(), author="machine")
            if auto.get("outcome") is not None and auto["outcome"].status == "applied":
                ops.auto.append(auto["outcome"].evidence_id)
            notes = []
            if retried:
                notes.append({"code": "work.note.retried", "values": {"count": len(retried)}})
            if auto.get("attached"):
                notes.append({"code": "work.note.auto", "values": {"count": len(auto["attached"])}})
            parts = len(set(starts)) + 1
            summary = {"code": "work.summary.split", "values": {"time": at, "parts": parts, "count": count}}
            evidence = {"answer": aid, "ids": [o.evidence_id for o in ops.outcomes], "auto": ops.auto,
                        "summary": summary, "notes": notes}
            key = "split:" + ",".join(str(x) for x in sorted(set(starts)))
            self._record("split", {"key": key, "dets": sorted(set(starts)), "question": question_id}, "answered",
                         user, evidence)
        self._refill()
        return {"answer": aid, "outcomes": [_outcome(o) for o in ops.outcomes], "summary": summary, "notes": notes,
                "auto": auto.get("attached") or []}

    # ------------------------------------------------------------------ skip, undo, set aside
    def skip(self, question_id: str, user: str) -> dict:
        q = self.resolve(question_id)
        with self.st.lock:
            if q["shape"] == "same":
                for c in q["candidates"]:
                    self._record("same.pair", {"a": q["reference"]["crops"], "b": c["crops"]}, "skipped", user)
            row = self._record(q["shape"], {"key": question_id, "dets": _anchors(q)}, "skipped", user)
            if q["shape"] == "same":
                self._sticky.pop(user, None)
        return row

    def undo(self, answer_id: str, user: str) -> dict:
        st = self.st
        with st.lock:
            rows = [r for r in self._rows() if r["evidence"].get("answer") == answer_id]
            main = [r for r in rows if r["shape"] in SHAPES + ("split", "move") and r["state"] in ("answered", "unsure")]
            if not main:
                raise UnknownAnswer(answer_id)
            ev = main[0]["evidence"]
            ids = list(ev.get("auto") or []) + list(reversed(ev.get("ids") or []))
            auto_ids = set(ev.get("auto") or [])
            outcomes, kept = [], 0
            for e in ids:
                row = st.evidence(e)
                if row is None or row["status"] == "retracted":
                    continue
                if e not in auto_ids and ((row["payload"] or {}).get("context") or {}).get("answer") != answer_id:
                    continue  # a statement this answer only re-tried (given earlier, by whoever) stays
                if row["kind"] == "retract":
                    kept += 1
                    continue
                outcomes.append(st.retract(e, user, context={"via": "work", "undo": answer_id}))
            for r in rows:
                if r["state"] in ("answered", "unsure", "open", "skipped"):
                    self._set_state(r, "undone")
            count = sum(int(o.changes.get("dets", 0)) for o in outcomes)
        if outcomes:
            self._refill()
        code = "work.summary.undone_partly" if kept else "work.summary.undone"
        return {"outcomes": [_outcome(o) for o in outcomes], "summary": {"code": code, "values": {"count": count,
                                                                                                   "kept": kept}}}

    def set_aside(self) -> list[dict]:
        out = []
        for r in self._rows(states=("unsure", "skipped")):
            if r["shape"] in SHAPES:
                out.append({"id": r["id"], "shape": r["shape"], "state": r["state"], "by": r["by"], "ts": r["ts"],
                            "question": r["anchors"].get("key"), "dets": r["anchors"].get("dets", [])[:8]})
        return sorted(out, key=lambda x: -x["id"])

    def reopen(self, asked_id: int) -> dict:
        with self.st.lock:
            found = [r for r in self._rows() if r["id"] == asked_id and r["state"] in ("unsure", "skipped")]
            if not found:
                raise UnknownAnswer(asked_id)
            r = found[0]
            self._set_state(r, "reopened")
            key = r["anchors"].get("key", "")
            if r["shape"] == "same":
                try:
                    _, groups = parse(key)
                except ValueError:
                    groups = []
                for p in self._rows("same.pair", ("unsure", "skipped"), r["by"]):
                    if groups and p["anchors"]["a"] == groups[0] and p["anchors"]["b"] in groups[1:]:
                        self._set_state(p, "reopened")
        return r

    # ------------------------------------------------------------------ progress
    def progress(self) -> dict:
        st = self.st
        ids = st.identities(0)
        big = [r for r in ids if r["n_clear"] >= config.PEOPLE_MIN_CLEAR]
        det = st.det
        clear_total = int((det["clear"] & (st.tracklet_of >= 0) & ((st.flags & OUT) == 0)).sum())
        conflicts = st.conflicts()
        in_conflict = set()
        for row in conflicts:
            p = row["payload"] or {}
            for d in list(p.get("a") or []) + list(p.get("b") or []) + ([p["at"]] if "at" in p else []):
                i = self._ident(int(d))
                if i is not None:
                    in_conflict.add(i)
        with self._lock:
            cached = dict(self._links)
        excluded = set()
        open_refs, checked, settled = 0, 0, 0
        for r in big:
            if r["id"] in in_conflict:
                continue
            if r["id"] not in cached:
                continue
            checked += 1
            if self.candidates(r["id"], None, excluded):
                open_refs += 1
            else:
                settled += r["n_clear"]
        lone = self._lone()
        with self._lock:
            known = [tl for tl, _, _ in lone if tl in self._attach]
            objects = sum(1 for tl in known if not self._attach[tl])
        aside = self._set_aside_keys(None)
        objects -= sum(1 for k in aside if k.startswith("object:"))
        return {"people": len(big), "min_clear": config.PEOPLE_MIN_CLEAR, "clear_total": clear_total,
                "clear_settled": settled, "settled_share": round(settled / clear_total, 4) if clear_total else 0.0,
                "clear_in_people": int(sum(r["n_clear"] for r in big)), "conflicts": len(conflicts),
                "left": {"conflict": len(self._conflict_options(None, set())),
                         "same": open_refs, "cut": len(self._rows("cut.request", ("open",))),
                         "object": max(0, objects)},
                "estimates": ["settled_share", "same"] + (["object"] if len(known) < len(lone) else []),
                "checked_people": checked, "ready": self.ready}


class _Ops:
    """The statements of one answer: each its own evidence row, tied by context.answer."""

    def __init__(self, st: State, user: str, context: dict):
        self.st, self.user, self.context = st, user, context
        self.outcomes: list = []
        self.auto: list[int] = []
        self.requests: list[dict] = []
        self.pairs: list[dict] = []
        self.closed: list[dict] = []
        self.moved: list[int] = []  # tracklets said not to be their person ("in the wrong person")
        self.moved_from = None

    def run(self, op: str, **kw):
        st = self.st
        if op == "say_same":
            o = st.say_same(kw["a"], kw["b"], self.user, context=self.context)
        elif op == "say_different":
            o = st.say_different(kw["a"], kw["b"], self.user, odd=kw.get("odd"), context=self.context)
        elif op == "cut":
            o = st.cut(kw["at"], self.user, context=self.context)
        elif op == "reject":
            o = st.reject(dets=kw.get("dets"), tracklet=kw.get("tracklet"), reason=kw["reason"], author=self.user,
                          context=self.context)
        elif op == "retract":
            o = st.retract(kw["evidence_id"], self.user, context=self.context)
        else:
            raise ValueError(op)
        self.outcomes.append(o)
        return o

    def request_cut(self, hint: int, user: str, then: int | None = None) -> None:
        eng = Engine.of(self.st)
        for r in eng._rows("cut.request", ("open",)):
            if int(self.st.tracklet_of[int(r["anchors"]["dets"][0])]) == int(self.st.tracklet_of[hint]):
                return
        anchors = {"dets": [int(hint)]}
        if then is not None:
            anchors["then"] = int(then)
        self.requests.append(eng._record("cut.request", anchors, "open", user))

    def detached(self) -> set:
        out = set()
        for o in self.outcomes:
            if o.status == "applied":
                out |= set(o.changes.get("detached") or ())
        return out


def _clock(t: int) -> str:
    """m:ss.s within the recording of a sync instant."""
    if t < 0:
        return "-"
    seconds = t / config.SYNC_HZ
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _exists(st: State, identity: int) -> bool:
    try:
        st.identity_summary(identity)
        return True
    except KeyError:
        return False


def _anchors(q: dict) -> list[int]:
    if q["shape"] == "same":
        return [d for g in [q["reference"]["crops"]] + [c["crops"] for c in q["candidates"]] for d in g]
    if q["shape"] == "conflict":
        return q["a"] + q["b"]
    if q["shape"] == "cut":
        return [int(x) for x in q["id"].split(":")[1].split(",") if int(x) >= 0]
    return [int(x) for x in q["id"].split(":")[1].split(",")]


def _outcome(o) -> dict:
    return {"evidence_id": o.evidence_id, "status": o.status, "changes": o.changes, "conflict": o.conflict}


# --------------------------------------------------------------------------- module API
def next_question(state: State, user: str | None) -> dict | None:
    return Engine.of(state).next_question(user)


def upcoming(state: State, user: str | None, after: str) -> dict | None:
    return Engine.of(state).next_question(user, exclude=(after,))


def answer(state: State, question, answer_: dict, user: str) -> dict:
    """Validate against the question as generated now, apply, auto-attach, and say what comes next."""
    qid = question["id"] if isinstance(question, dict) else question
    eng = Engine.of(state)
    out = eng.answer(qid, answer_, user)
    out["next"] = eng.next_question(user)
    return out


def skip(state: State, question, user: str) -> dict:
    qid = question["id"] if isinstance(question, dict) else question
    return Engine.of(state).skip(qid, user)


def undo(state: State, answer_id: str, user: str) -> dict:
    return Engine.of(state).undo(answer_id, user)


def set_aside(state: State) -> list[dict]:
    return Engine.of(state).set_aside()


def reopen(state: State, asked_id: int) -> dict:
    return Engine.of(state).reopen(asked_id)


def progress(state: State) -> dict:
    return Engine.of(state).progress()


# --------------------------------------------------------------------------- prompts (docs/REDESIGN.md 12.4)
# A prompt is the machine opening the right tool on the right objects; the person answers it with ordinary edits
# (de2.edits, ``prompt`` = its id) or says not sure / skips it. There is no conflict prompt: nothing made through
# State.commit is ever held. Kinds and ids:
# * ``compare:<ref dets>;<cand 1 dets>;...`` - the identity tool's "same person as..." with a reference and up to
#   QUESTION_MAX_CANDIDATES candidates (the same question's candidates: unattached tracklets whose best attach is the
#   reference, then propose.links); each candidate in (same_as) / out (apart) / not sure.
# * ``change:<first>,<last>,<at>`` - the tracklet tool focused on Split, zoomed at ``at``: a tracklet that may change
#   person (de2.suspects.switch_rank names a reason; config.PROMPT_CHANGE_*), or one a "someone else" flag of the old
#   Work page asked about (an open ``cut.request``).
# * ``person:<first>,<last>`` - the tracklet tool: is this a person (an unattached tracklet with no attach candidate)?
# Leverage ordering, the sticky reference and the ``asked`` memory are the questions' (Engine). ``asked`` rows are
# per ANSWER (State.asked_add, append only; State.asked_said reads them back): every answer, not sure, skip or undo
# writes NEW rows and never updates an earlier one - the latest row per (key, user) says what holds; an undo appends
# ``undone``. Prompt rows have anchors ``{key, prompt}``; ``anchors.key`` is the question id the Engine sets aside by
# (``same:...`` for compare, ``object:...`` for person, the prompt id for change), so that the old Work page and the
# prompts set aside the same things while both exist.
PROMPT_KINDS = ("compare", "change", "person")
_PROMPT_SHAPE = {"compare": "same", "person": "object", "change": "change"}


def _prompt_kind(prompt_id: str) -> tuple[str, str]:
    kind, _, rest = str(prompt_id).partition(":")
    if kind not in PROMPT_KINDS or not rest:
        raise BadAnswer("prompt")
    return kind, rest


def _prompt_key(prompt_id: str) -> str:
    kind, rest = _prompt_kind(prompt_id)
    return {"compare": "same:", "person": "object:", "change": "change:"}[kind] + rest


def _compare_prompt(q: dict) -> dict:
    ref = q["reference"]
    cands = [{"n": c["n"], "kind": c.get("kind", "identity"), "identity": c["identity"],
              "tracklet": c.get("tracklet"), "seen": list(c["crops"])} for c in q["candidates"]]
    return {"id": "compare:" + q["id"].partition(":")[2], "kind": "compare", "tool": "identity",
            "sentence": {"code": "prompt.compare", "values": {"identity": ref["identity"], "count": len(cands)}},
            "targets": {"identity": ref["identity"], "seen": list(ref["crops"]), "candidates": cands},
            "focus": None, "cause": None, "leverage": q.get("leverage"),
            "details": {"leverage": q.get("leverage"), "settles": q.get("settles"), "seconds": q.get("seconds"),
                        "candidates": [{"n": c["n"], "identity": c["identity"], "tracklet": c.get("tracklet"),
                                        "p": round(float(c["p"]), 3) if c.get("p") is not None else None,
                                        "n_clear": c.get("n_clear"), "why": c.get("why")} for c in q["candidates"]]}}


def _person_prompt(q: dict) -> dict:
    return {"id": "person:" + q["id"].partition(":")[2], "kind": "person", "tool": "tracklet",
            "sentence": {"code": "prompt.person", "values": {"camera": q["camera"], "count": q["n"]}},
            "targets": {"tracklets": [q["tracklet"]], "identity": q["identity"], "seen": list(q["crops"])},
            "focus": None, "cause": None, "leverage": q.get("leverage"),
            "details": {"leverage": q.get("leverage"), "settles": q.get("settles"), "seconds": q.get("seconds"),
                        "tracklet": q["tracklet"], "identity": q["identity"]}}


def _change_prompt(eng: Engine, tl: int, at: int, rank: dict, source: dict | None = None) -> dict:
    from . import edits
    st = eng.st
    d = st.dets_of(tl)
    s = st.tracklet_summary(tl)
    index = int(np.flatnonzero(d == at)[0])
    score = float(rank.get("score") or 0.0)
    clear = st.det["clear"][d] & ((st.flags[d] & OUT) == 0)
    smaller = int(min(clear[:index].sum(), clear[index:].sum()))  # what a switch there would settle
    settles = float(smaller) * (1.0 if source else min(1.0, score))
    seconds = config.QUESTION_SECONDS["cut"]
    return {"id": f"change:{int(d[0])},{int(d[-1])},{int(at)}", "kind": "change", "tool": "tracklet",
            "sentence": {"code": "prompt.change", "values": {"camera": s["camera"], "t": int(st.det["t"][at]),
                                                             "time": _clock(int(st.det["t"][at]))}},
            "targets": {"tracklets": [tl], "identity": s["identity"], "seen": eng._strip(tl, at)},
            "focus": {"tracklet": tl, "at": int(at), "index": index,
                      "reasons": edits.timed_reasons(rank.get("reasons") or [])},
            "cause": None, "leverage": round(settles / seconds, 3),
            "details": {"leverage": round(settles / seconds, 3), "settles": settles, "seconds": seconds,
                        "score": score, "tracklet": tl, "source": source or {}}}


def _change_options(eng: Engine, user, aside: set) -> list[dict]:
    """Tracklets that may change person (see above), best first by leverage."""
    from . import edits, suspects
    st = eng.st
    cache = eng.__dict__.setdefault("_change_rank", {})
    latest: dict = {}
    for r in eng._rows("change"):
        k = r["anchors"].get("key")
        if k not in latest or (r["ts"] or "", r["id"]) >= (latest[k]["ts"] or "", latest[k]["id"]):
            latest[k] = r
    answered = {k for k, r in latest.items() if r["state"] == "answered"}
    out, seen = [], set()
    with st.lock:
        for r in eng._rows("cut.request", ("open",)):  # asked for by a "someone else" flag of the old Work page
            hint = int(r["anchors"]["dets"][0])
            tl = int(st.tracklet_of[hint])
            if tl < 0 or len(st.dets_of(tl)) < 2 or int(st.dets_of(tl)[0]) == hint:
                continue
            q = _change_prompt(eng, tl, hint, {"reasons": [], "score": 1.0}, {"request": r["id"]})
            if q["id"] not in aside and q["id"] not in answered and tl not in seen:
                seen.add(tl)
                out.append(q)
        one = edits._one_object_tracklets(st)
        pools = eng.__dict__.setdefault("_change_pool", {})  # identity -> its long tracklets (dropped when touched)
        pool = []
        for r in st.identities(config.QUESTION_MIN_CLEAR)[:config.PROMPT_CHANGE_IDENTITIES]:
            mine = pools.get(r["id"])
            if mine is None:
                mine = []
                for tl in st.tracklets_of(r["id"]):
                    s = st.tracklet_summary(tl)
                    if s["n"] >= config.PROMPT_CHANGE_MIN_DETS:
                        d = st.dets_of(tl)
                        mine.append((s["n_clear"], tl, (tl, int(d[0]), int(d[-1]), len(d))))
                pools[r["id"]] = mine
            pool += [x for x in mine if x[1] not in one and x[1] not in seen]
        pool.sort(key=lambda x: (-x[0], x[1]))
        budget = config.PROMPT_CHANGE_SCAN
        made = eng.__dict__.setdefault("_change_made", {})  # (tracklet key, at) -> the prompt
        for _n, tl, key in pool:
            rank = cache.get(key)
            if rank is None:
                if budget <= 0:
                    continue
                budget -= 1
                try:
                    rank = suspects.switch_rank(st, [tl])[0]
                except Exception:  # a ranking failing never blocks the prompts
                    log.exception("switch_rank failed for tracklet %s", tl)
                    rank = {"reasons": [], "at": None, "score": 0.0}
                cache[key] = rank
            if not rank["reasons"] or rank["at"] is None or rank["at"] <= 0 or rank["at"] >= key[3] \
                    or float(rank.get("score") or 0.0) < config.PROMPT_CHANGE_MIN_SCORE:
                continue
            q = made.get((key, rank["at"]))
            if q is None:
                q = made[(key, rank["at"])] = _change_prompt(eng, tl, int(st.dets_of(tl)[rank["at"]]), rank)
            if q["id"] not in aside and q["id"] not in answered:
                out.append(q)
    return out


def prompt_options(state: State, user: str | None) -> list[dict]:
    """Every prompt considered now, the one to put first first (leverage; the sticky reference kept first)."""
    eng = Engine.of(state)
    t0 = time.perf_counter()
    with eng._lock:
        dirty = bool(eng._dirty_links or eng._dirty_attach)
    if dirty:  # what an answer made stale is ranked again in the background; this call uses what is known
        eng._refill()
    _STALE.ok = True
    try:
        return _prompt_options(eng, user, t0)
    finally:
        _STALE.ok = False


def _prompt_options(eng: Engine, user, t0) -> list[dict]:
    aside = eng._set_aside_keys(user)
    sticky_det = eng._sticky.get(user) if user is not None else None
    sticky_ref = eng._ident(sticky_det) if sticky_det is not None else None
    same, sticky = eng._same_options(user, sticky_ref)
    compares = [_compare_prompt(q) for q in same if q["id"] not in aside]
    busy = {i for q in same for i in [q["reference"]["identity"]] + [c["identity"] for c in q["candidates"]]}
    persons = [_person_prompt(q) for q in eng._object_options(user, aside) if q["identity"] not in busy]
    changes = _change_options(eng, user, aside)
    rest = sorted(compares + persons + changes, key=lambda p: -(p["leverage"] or 0.0))
    if sticky is not None and sticky["id"] not in aside and rest:
        sp = _compare_prompt(sticky)
        if sp["leverage"] >= config.QUESTION_STICKY_SHARE * (rest[0]["leverage"] or 0.0):
            rest = [sp] + [p for p in rest if p["id"] != sp["id"]]
    eng.timings["prompt_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    return rest


def next_prompt(state: State, user: str | None) -> dict | None:
    """The prompt to put to `user` now: {id, kind, sentence, tool, targets, focus, cause, leverage, details}."""
    opts = prompt_options(state, user)
    return opts[0] if opts else None


def resolve_prompt(state: State, prompt_id: str) -> dict:
    """The prompt with this id as the state describes it now; Stale when it no longer fits; BadAnswer when it is
    not a prompt id."""
    eng = Engine.of(state)
    kind, rest = _prompt_kind(prompt_id)
    if kind == "compare":
        q = eng.resolve("same:" + rest)
        return _compare_prompt(q)
    if kind == "person":
        return _person_prompt(eng.resolve("object:" + rest))
    try:
        first, last, at = _ints(rest)
    except ValueError:
        raise BadAnswer("prompt") from None
    st = state
    if not (0 <= min(first, last, at) and max(first, last, at) < st.n_det):
        raise BadAnswer("prompt")
    tl = int(st.tracklet_of[first])
    d = st.dets_of(tl) if tl >= 0 else []
    if tl < 0 or int(d[0]) != first or int(d[-1]) != last or int(st.tracklet_of[at]) != tl or at == first:
        raise Stale(prompt_id)
    return _change_prompt(eng, tl, at, {"reasons": [], "score": 0.0})


def prompt_cause(state: State, prompt_id: str) -> int | None:
    """The statement a prompt was raised because of (12.4 ``cause``); None for every kind so far."""
    return None


def _new_rows(eng: Engine, shape: str, anchors: dict, state_: str, user, answer=None, evidence=None) -> list[int]:
    """One NEW asked row (State.asked_add: append only, per answer; never an update of an earlier one), also added
    to the Engine's memory so that the questions and prompts see it at once."""
    st = eng.st
    ts = _now()
    rid = st.asked_add(shape, anchors, state_, user, answer=answer, evidence=evidence, ts=ts)
    with eng._lock:
        eng._asked.append({"id": rid, "shape": shape, "anchors": anchors, "state": state_, "by": user, "ts": ts,
                           "evidence": evidence or {}, "answer": answer})
    return [rid]


def _prompt_anchors(prompt_id: str) -> dict:
    return {"key": _prompt_key(prompt_id), "prompt": prompt_id}


def prompt_said(state: State, prompt_id: str, user: str | None, limit: int = 3) -> list[dict]:
    """What this user said about this prompt before, newest first: [{state, ts, answer}] (State.asked_said)."""
    try:
        anchors = _prompt_anchors(prompt_id)
    except BadAnswer:
        return []
    return [{"state": r["state"], "ts": r["ts"], "answer": r.get("answer")}
            for r in state.asked_said(anchors, by=user, limit=limit)]


def prompt_answered(state: State, prompt_id: str, user: str, answer_id: int) -> list[int]:
    """Remember that `answer_id` answered this prompt (a NEW asked row); a compare keeps its reference sticky."""
    eng = Engine.of(state)
    try:
        kind, rest = _prompt_kind(prompt_id)
    except BadAnswer:
        return []
    with state.lock:
        ids = _new_rows(eng, _PROMPT_SHAPE[kind], _prompt_anchors(prompt_id), "answered", user,
                        answer=int(answer_id), evidence={"answer": int(answer_id)})
        if kind == "compare":
            try:
                first = _ints(rest.split(";")[0])[0]
                eng._sticky[user] = int(first)
            except (ValueError, IndexError):
                pass
        if kind == "change":
            try:
                first = _ints(rest)[0]
                tl = int(state.tracklet_of[first])
            except (ValueError, IndexError):
                tl = -1
            for r in eng._rows("cut.request", ("open",)):  # the old Work page's request is answered too
                if tl >= 0 and int(state.tracklet_of[int(r["anchors"]["dets"][0])]) == tl:
                    eng._set_state(r, "done")
    return ids


def prompt_unsure(state: State, prompt_id: str, user: str, candidates=None) -> list[int]:
    """"Not sure" about a prompt (all of it, or the compare candidates numbered in `candidates`): new asked rows,
    never evidence. Stale / BadAnswer as resolve_prompt."""
    eng = Engine.of(state)
    p = resolve_prompt(state, prompt_id)
    ids = []
    with state.lock:
        if p["kind"] == "compare":
            ref = p["targets"]["seen"]
            wanted = None if candidates is None else {int(n) for n in candidates}
            for c in p["targets"]["candidates"]:
                if wanted is None or c["n"] in wanted:
                    ids += _new_rows(eng, "same.pair", {"a": ref, "b": c["seen"]}, "unsure", user)
            if wanted is not None and not ids:
                raise BadAnswer("candidates")
        if candidates is None:
            ids += _new_rows(eng, _PROMPT_SHAPE[p["kind"]], _prompt_anchors(prompt_id), "unsure", user)
    return ids


def prompt_skip(state: State, prompt_id: str, user: str) -> list[int]:
    """Set a prompt aside for this user (new asked rows; a compare's reference stops being sticky)."""
    eng = Engine.of(state)
    p = resolve_prompt(state, prompt_id)
    ids = []
    with state.lock:
        if p["kind"] == "compare":
            for c in p["targets"]["candidates"]:
                ids += _new_rows(eng, "same.pair", {"a": p["targets"]["seen"], "b": c["seen"]}, "skipped", user)
            eng._sticky.pop(user, None)
        ids += _new_rows(eng, _PROMPT_SHAPE[p["kind"]], _prompt_anchors(prompt_id), "skipped", user)
    return ids


def record_unsure(state: State, user: str, prompt_id: str | None, request: dict) -> list[int]:
    """A not-sure request of the edit tools (de2.edits): with another identity a ``same.pair`` row (the pair is not
    offered to this user again), else the whole prompt (when one is named) or an ``edit.unsure`` row."""
    eng = Engine.of(state)
    other = request.get("other") or {}
    with state.lock:
        if other.get("seen") and request.get("seen"):
            return _new_rows(eng, "same.pair", {"a": list(request["seen"]), "b": list(other["seen"])}, "unsure",
                             user)
    if prompt_id:
        try:
            return prompt_unsure(state, prompt_id, user)
        except (Stale, BadAnswer, KeyError):
            pass
    with state.lock:
        return _new_rows(eng, "edit.unsure", {"level": request["level"], "targets": list(request["targets"]),
                                              "seen": list(request.get("seen") or [])}, "unsure", user)


def answer_undone(state: State, answer_id: int) -> None:
    """The answer was undone: a NEW row ``undone`` follows each row it wrote (the latest row of a prompt says what
    holds for it: its prompt can come again)."""
    eng = Engine.of(state)
    with state.lock:
        for r in eng._rows(states=("answered",)):
            if (r.get("answer") or (r.get("evidence") or {}).get("answer")) == int(answer_id):
                _new_rows(eng, r["shape"], r["anchors"], "undone", r["by"], answer=int(answer_id),
                          evidence={"answer": int(answer_id), "undone": True})
