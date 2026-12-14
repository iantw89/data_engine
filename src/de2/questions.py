"""Prompts to a person (docs/REDESIGN.md 12.4), generated on demand from the state; every answer is an ordinary edit
(``de2.edits``, ``POST edit/commit`` with ``prompt`` = the prompt's id). Nothing is rebuilt in bulk.

``Engine.of(state)`` keeps, in the State's registry (docs/REDESIGN.md 5a), what the proposers gave (attach candidates of lone tracklets, ``propose.links`` of
the people), the ``asked`` memory and the sticky reference of each user; ``Engine.start()`` warms them in a background
thread (``status``: stage, done / total; ``ready`` once prompts can be made without waiting). The warm-up never holds
the State's lock for long: page reads never wait for it.

Kinds (the prompt id spells its anchor detections, so it survives state changes):
* ``compare:<reference dets>;<candidate 1 dets>;...`` - a reference identity (the largest with undecided candidates)
  and up to ``config.QUESTION_MAX_CANDIDATES`` candidates: lone tracklets whose best ``propose.attach`` candidate is
  the reference, then ``propose.links(reference)``; each candidate same / not the same / not sure. The reference stays
  first while it has candidates (``config.QUESTION_STICKY_SHARE``).
* ``change:<first>,<last>,<at>`` - a tracklet that may change person (``de2.suspects.switch_rank``;
  ``config.PROMPT_CHANGE_*``), shown in the split view at ``at``; after a cut that did not answer it, re-formed on the
  part that still holds ``at`` (a new id).
* ``person:<first>,<last>`` - is this a person? A lone tracklet with no attach candidate.
* ``looks:<det>,...`` - did this person change clothes? (``looks.ask``: looks the machine does not make on its own;
  one detection per look). Yes / No for all the looks shown; a look that is someone else opens "Not this person".

Order: leverage = (clear detections expected to be settled) / (expected seconds) (``config.QUESTION_*``). ``asked``
rows are per answer (append only); not sure and skip are per user. A prompt ends when its question is SETTLED in the
state (``prompt_status``; the condition per kind is written above ``_fine_dets``), never because an answer carried its
id (the answer's context only; ``prompt_touched`` keeps a compare's reference sticky). API: ``next_prompt``,
``prompt_options``, ``resolve_prompt``, ``prompt_status``, ``prompt_skip``, ``prompt_unsure``, ``prompt_touched``,
``record_unsure``, ``answer_undone``, ``Engine.progress()``.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

import numpy as np

from . import config
from .derived import NOTHING_CHANGED
from .state import OUT, State

log = logging.getLogger(__name__)

SHAPES = ("same", "object")  # the question ids a compare / person prompt is made from
_MISSING = object()


class Stale(Exception):
    """The question's anchors no longer describe the state (answer refused; ask for the next question)."""


class BadAnswer(ValueError):
    """The answer does not fit the question (``field`` names what)."""

    def __init__(self, field: str):
        super().__init__(field)
        self.field = field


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
    # (propose._Index.refresh, the ranking) and triangulate outside it (the Geometry never holds its own lock while
    # calling into the State), so a background refill never holds up an answer for seconds. propose.links_cached keeps
    # each list while it is exactly what a ranking now would give.
    if _geometry(st) is None:
        return []
    from . import propose
    return propose.links_cached(st, identity, limit=LINKS_LIMIT)


def _attach(st: State, tracklet: int) -> list[dict]:
    if _geometry(st) is None:
        return []
    from . import propose
    return propose.attach_cached(st, tracklet)


LINKS_LIMIT = 2 * config.QUESTION_MAX_CANDIDATES
_LINKS_SEAM, _ATTACH_SEAM = _links, _attach


def _links_known(st: State, identity: int):
    """(links as kept, still exact now?) without ranking anything (the seam replaced by a test: (None, False))."""
    if _links is not _LINKS_SEAM or st.derived.peek("geometry") is None:
        return None, False
    from . import propose
    return propose.links_cached(st, identity, limit=LINKS_LIMIT, stale_ok=True)


def _attach_known(st: State, tracklet: int):
    """(attach candidates as kept, still exact now?) without measuring anything."""
    if _attach is not _ATTACH_SEAM or st.derived.peek("geometry") is None:
        return None, False
    from . import propose
    return propose.attach_cached(st, tracklet, stale_ok=True)


def _warm_geometry(st: State) -> None:
    """Every identity's 3D positions, then the proposers' index (propose.warm, quick once the positions are cached).
    Neither holds the State's lock for long: Geometry.positions reads a group in one short locked read and keeps the
    result by its content, and the proposers' index warms without locks and applies its update under the lock
    briefly. (Holding the State's lock here kept every page read waiting for minutes on felix: the whole index build,
    2.1 M appearance vectors read from disk, ran under it.)"""
    g = _geometry(st)
    if g is None:
        return
    rc = getattr(g, "ray_cache", None)
    if rc is not None and rc.persistent:  # the stored rays, read here without the State's lock (else the first check
        rc.load()  # that needs a ray reads them, holding it)
    for r in st.identities():
        try:
            g.positions(r["id"])
        except KeyError:  # merged away meanwhile
            pass
    g.flush()
    from . import propose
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
    if shape == "object" and len(nums) != 2:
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
# .back: skipped questions come back (the queue had nothing else); .since: a review run of set-aside questions
# started then (only what was set aside during it keeps a question out) - de2.aside
_VIEW = threading.local()


class Engine:
    """Warm-up and refill of one State's questions, its ``asked`` memory and sticky references. ``Engine.of(state)``.

    The proposers' results are kept in the State's registry (de2.derived, docs/REDESIGN.md 5a): what the seams gave,
    stamped with the epoch it was asked at (``questions.links`` per identity, ``questions.attach`` per lone tracklet).
    An entry of an earlier epoch is used again only when the proposers' own exact caches say it is still what they would
    give now (``_links_known`` / ``_attach_known``); otherwise it is stale: a page that must answer at once uses it and
    says ``pending`` while the refill asks again."""

    background = True  # refill after an answer in a background thread (tests: inline)

    def __init__(self, st: State):
        self.st = st
        self._lock = threading.RLock()
        self._sticky: dict[str, int] = {}    # user -> a detection of the reference they are building (user state)
        self._asked: list[dict] = []         # the asked table as this process wrote and read it (rows are appended)
        self._thread: threading.Thread | None = None
        self._refill_thread: threading.Thread | None = None
        self.status = {"stage": "waiting", "ready": False, "done": 0, "total": 0, "seconds": None}
        self.timings: dict = {}
        self._settled = -1                   # the epoch at which every lone tracklet's attach was known and exact
        self._links_c = st.derived.identity_cache("questions.links", config.LINKS_CACHE_KEPT)
        self._attach_c = st.derived.identity_cache("questions.attach", config.ATTACH_CACHE_KEPT)
        self._memo = st.derived.epoch_cache("questions.memo", 64)
        self._load_asked()

    @classmethod
    def of(cls, st: State) -> "Engine":
        return st.derived.object("questions.engine", lambda: cls(st))

    def close(self) -> None:
        pass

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
        """Warm up in this thread (tests, CLI). A later ``start`` does not warm up again."""
        with self._lock:
            if self._thread is None:
                self._thread = threading.current_thread()
        self._warm()

    def _warm(self) -> None:
        from . import activity
        t0 = time.perf_counter()
        try:
            with activity.task(self.st, "activity.warm.geometry") as tk:
                self.status.update(stage="geometry")
                _warm_geometry(self.st)
                self.timings["geometry_s"] = round(time.perf_counter() - t0, 2)
                lone = self._lone()
                self.status.update(stage="attach", done=0, total=len(lone))
                tk.step(0, len(lone), code="activity.warm.attach")
                e0 = self.st.epoch()
                for k, (tl, _i, _n) in enumerate(lone):
                    self._attach_of(tl, stale_ok=False)
                    self.status["done"] = k + 1
                    tk.step(k + 1)
                with self._lock:
                    if self.st.epoch() == e0:
                        self._settled = e0
                self.timings["attach_s"] = round(time.perf_counter() - t0 - self.timings["geometry_s"], 2)
                self.status.update(ready=True, stage="links", seconds=round(time.perf_counter() - t0, 2))
                refs = self.st.identities(config.QUESTION_MIN_CLEAR)
                self.status.update(done=0, total=len(refs))
                tk.step(0, len(refs), code="activity.warm.links")
                for k, r in enumerate(refs):
                    self._links_of(r["id"], stale_ok=False)
                    self.status["done"] = k + 1
                    tk.step(k + 1)
                self.status.update(stage="done", seconds=round(time.perf_counter() - t0, 2))
        except Exception:  # never leave the page waiting forever: questions are generated without the caches
            log.exception("warm-up of %s failed", self.st.ws.dataset)
            self.status.update(ready=True, stage="failed")
        if not self._fresh():
            self._refill()

    def _refilling(self) -> bool:
        t = self._refill_thread
        return t is not None and t.is_alive()

    def _fresh(self) -> bool:
        """Is everything the questions use known at the State's epoch (no refill needed)?"""
        return self._settled == self.st.epoch()

    def _refill(self) -> None:
        """After an answer: ask the proposers again, in the background, for whatever is not exact any more (each
        entry is checked by the proposers' own rules: most come back unchanged at once). Until it is done the
        questions use the stale entries and say so, so the reply to an answer never waits for the proposers."""
        def run():
            try:
                for _ in range(100):
                    e0 = self.st.epoch()
                    from .edits import pause_for_answers  # an answer being applied goes first
                    # first the links of the people the changes since the last settled state touched (a person page
                    # asks for its person's at once, and computes them itself when they are not known yet)
                    touched = self.st.changed_since(self._settled) if self._settled >= 0 else None
                    for r in self.st.identities(config.QUESTION_MIN_CLEAR) if touched else ():
                        if r["id"] in touched:
                            pause_for_answers(self.st)
                            self._links_of(r["id"], stale_ok=False)
                    for tl, _i, _n in self._lone():
                        pause_for_answers(self.st)
                        self._attach_of(tl, stale_ok=False)
                    with self._lock:
                        if self.st.epoch() == e0:
                            self._settled = e0
                    for r in self.st.identities(config.QUESTION_MIN_CLEAR):
                        pause_for_answers(self.st)
                        self._links_of(r["id"], stale_ok=False)
                    if self.st.epoch() == e0:
                        return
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

    # ------------------------------------------------------------------ proposer results
    def _memoised(self, name, fn):
        """fn() kept for the epoch it was computed at."""
        e = self.st.epoch()
        held = self._memo.get(name, _MISSING)
        if held is not _MISSING:
            return held
        value = fn()
        self._memo.put(name, value, e)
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

    def _kept(self, cache, key, known, confirm: bool = True):
        """(value, exact now?) of a kept proposer result: exact at the epoch it was asked at (or nothing changed since),
        or confirmed by the proposers' own rules (known(key) -> (value, exact)). ``confirm=False`` (a caller that takes
        the kept value whether it is exact or not: a page answering at once, which says ``pending`` while the refill
        runs): the proposers' rules are not asked - the value is the same either way, only ``exact`` is not known
        (False); confirming is the refill's work, once per entry and epoch."""
        now = self.st.epoch()
        e = cache.entry(key, NOTHING_CHANGED)
        if e is not None:
            return e.value, True
        old = cache.stale_value(key, _MISSING)
        if old is _MISSING:
            return None, False
        if not confirm:
            return old, False
        v, exact = known(key)
        if exact and v == old:
            cache.put(key, old, now)
            return old, True
        return old, False

    def _attach_of(self, tl: int, stale_ok: bool | None = None) -> list | None:
        """Attach candidates of a lone tracklet; None when not known yet (only while a refill runs, or for a
        prompt: it never waits for one)."""
        stale_ok = (self._refilling() or getattr(_STALE, "ok", False)) if stale_ok is None else stale_ok
        v, exact = self._kept(self._attach_c, tl, lambda t: self._attach_filtered(t, known=True), confirm=not stale_ok)
        if exact or (stale_ok and v is not None):
            return v
        if stale_ok:
            return None
        e = self.st.epoch()
        v = self._attach_filtered(tl)
        self._attach_c.put(tl, v, e)
        return v

    def _attach_filtered(self, tl: int, known: bool = False):
        """The attach candidates a question uses (not its own identity, matching at some instant, score >=
        QUESTION_MIN_P); known: (value, exact) as the proposers keep them, without measuring."""
        try:
            own = self.st.identity_of(tl)
        except KeyError:
            return (None, False) if known else []
        if known:
            got, exact = _attach_known(self.st, tl)
            if got is None:
                return None, False
        else:
            try:
                got = _attach(self.st, tl)
            except Exception:
                log.exception("attach failed for tracklet %s", tl)
                got = []
        v = [c for c in got if c["identity"] != own and c.get("n_match", 0) > 0 and c["score"] >= config.QUESTION_MIN_P]
        return (v, exact) if known else v

    def _links_of(self, identity: int, stale_ok: bool | None = None) -> list:
        """The links of an identity ([] when not known yet, only while a refill runs, or for a prompt)."""
        stale_ok = (self._refilling() or getattr(_STALE, "ok", False)) if stale_ok is None else stale_ok
        v, exact = self._kept(self._links_c, identity, lambda i: _links_known(self.st, i), confirm=not stale_ok)
        if exact or (stale_ok and v is not None):
            return v
        if stale_ok:
            return []
        e = self.st.epoch()
        try:
            v = _links(self.st, identity)
        except Exception:
            log.exception("links failed for identity %s", identity)
            v = []
        self._links_c.put(identity, v, e)
        return v

    def _links_exact(self, identity: int) -> bool:
        return self._kept(self._links_c, identity, lambda i: _links_known(self.st, i))[1]

    # ------------------------------------------------------------------ asked
    def _load_asked(self) -> None:
        self._asked = [self._row(r) for r in self.st.asked_get()]

    @staticmethod
    def _row(r: dict) -> dict:
        return dict(r, anchors=r["anchors"] or {}, evidence=r["evidence"] or {})


    def _rows(self, shape=None, states=None, by=None) -> list[dict]:
        with self._lock:
            return [r for r in self._asked if (shape is None or r["shape"] == shape)
                    and (states is None or r["state"] in states) and (by is None or r["by"] == by)]

    def _set_aside_keys(self, user: str | None) -> set:
        """Prompt keys this user set aside and that are not back (user None: anybody's) - de2.aside."""
        from . import aside
        return aside.aside_keys(self, user, getattr(_VIEW, "back", False), getattr(_VIEW, "since", None))

    def _ident(self, det: int) -> int | None:
        st = self.st
        tl = int(st.tracklet_of[det])
        if tl < 0 or st.flags[det] & OUT:
            return None
        return st.identity_of(tl)

    def _excluded_pairs(self, user: str | None) -> set:
        """{(identity a, identity b)} kept out of this user's same questions: what they set aside and is not back,
        and for everybody the pairs a manager marked "can't tell" (de2.aside)."""
        from . import aside
        return aside.excluded_pairs(self, user, getattr(_VIEW, "back", False), getattr(_VIEW, "since", None))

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
            if not _exists(st, i) or any(e["source"] == "human" for e in st.edges_between(ref, i, "different")):
                continue  # a person said "not the same" (the prompt's settled rule, _undecided, says so too)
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

    def candidates_known(self, ref: int, user: str | None = None) -> tuple[list[dict], bool]:
        """``candidates`` as far as the caches know them now, for a page that must answer at once: ``(candidates,
        settled)``. Nothing recording-wide is computed here: the warm-up (the attach of every lone tracklet and the
        proposers' index, minutes on a large recording) is started in the background, and what an edit made stale is
        asked again by the refill. Only the reference's own links are computed when missing or stale once the warm-up
        is over (one identity, outside the State's lock). ``settled``: the list is exactly what ``candidates`` returns
        (the warm-up is over, every entry it depends on is exact at the State's epoch); otherwise the stale entries were
        used and a later call will know more."""
        self.start()
        with self._lock:
            warm = self.status["stage"] in ("done", "failed")
        if warm and not self._fresh():  # after an answer: asked again in the background (never during the warm-up)
            self._refill()
        if warm:
            self._links_of(ref, stale_ok=False)  # kept unless missing or stale: the reference's own, at once
        # settled only for a list computed entirely inside one settled epoch: what it depends on is read as exact
        # BEFORE it is computed, and the epoch is the same after (a refill that finishes during the computation, or a
        # commit, leaves it pending - the list was built from what was known before)
        e0 = self.st.epoch()
        exact_before = warm and self._settled == e0 and self._links_exact(ref)
        prior = getattr(_STALE, "ok", False)
        _STALE.ok = True
        try:
            out = self.candidates(ref, user)
        finally:
            _STALE.ok = prior
        return out, exact_before and self.st.epoch() == e0

    def _attach_best(self) -> dict:
        """identity -> [(tracklet, its identity, n_clear, best attach candidate)] of lone tracklets whose best attach
        candidate it is (kept for the epoch; while entries are stale, kept for the epoch and the attach entries as they
        are: built from the same values a build now would read - the State at this epoch and the entries stored so far,
        taken as they are or measured, as ``_attach_of`` decides - so it is built again only when an entry is stored).
        """
        stale_ok = self._refilling() or getattr(_STALE, "ok", False)

        def build():
            out: dict = {}
            for tl, i, n in self._lone():
                cands = self._attach_of(tl, stale_ok)
                if cands and _exists(self.st, cands[0]["identity"]):
                    out.setdefault(cands[0]["identity"], []).append((tl, i, n, cands[0]))
            return out
        # the epoch and whether it is settled are read BEFORE the build: a build made while entries were stale is never
        # filed as the settled one (the refill may settle the epoch during it)
        e = self.st.epoch()
        if self._settled == e:
            key = ("attach_best",)
        elif stale_ok:  # entries taken as they are: kept while no entry is stored (gen read before and after)
            key = ("attach_best", self._attach_c.gen)
        else:
            return build()  # this build measures and stores what is stale: nothing to keep it under
        held = self._memo.get(key, _MISSING)
        if held is not _MISSING:
            return held
        value = build()
        if len(key) == 1 or self._attach_c.gen == key[1]:
            self._memo.put(key, value, e)
        return value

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


    # ------------------------------------------------------------------ choosing


    def _object_options(self, user, aside, limit=3) -> list[dict]:
        from .edits import _one_object_tracklets
        out = []
        fine = _fine_dets(self.st)
        one = _one_object_tracklets(self.st)
        for tl, _i, _n in self._lone():
            if self._attach_of(tl) is None or self._attach_of(tl):
                continue  # not known yet, or it has a candidate
            q = self._object(tl)
            if q["id"] in aside or _person_said(q["crops"], fine) or tl in one:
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
        """_same, kept while neither the reference nor a candidate changed (prompt/next does not pick the crops of
        people unchanged since the last call again: the slow part of a call). The registry's ``questions.same``: valid
        while none of them is in State.changed_since."""
        key = (ref, tuple((c["kind"], c["identity"], c.get("tracklet"), round(float(c["p"]), 4)) for c in cands))
        cache = self.st.derived.identity_cache("questions.same", 4096)
        held = cache.get(key)
        if held is not None:
            return held
        e = self.st.epoch()
        q = self._same(ref, cands)
        cache.put(key, q, e, deps={ref} | {c["identity"] for c in cands})
        return q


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
        if any(x < -1 or x >= n for x in flat):
            raise BadAnswer("question")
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
        first, last = parts
        tl = int(st.tracklet_of[first])
        if tl < 0 or int(st.tracklet_of[last]) != tl:
            raise Stale(question_id)
        d = st.dets_of(tl)
        if int(d[0]) != first or int(d[-1]) != last or st.identity_of(tl) is None:
            raise Stale(question_id)
        return self._object(tl)

    # ------------------------------------------------------------------ progress
    def progress(self) -> dict:
        """What the Work page shows: people so far and the estimated share of clear detections settled."""
        st = self.st
        ids = st.identities(0)
        big = [r for r in ids if r["n_clear"] >= config.PEOPLE_MIN_CLEAR]
        det = st.det
        clear_total = int((det["clear"] & (st.tracklet_of >= 0) & ((st.flags & OUT) == 0)).sum())
        excluded = self._excluded_pairs(None)  # "can't tell" pairs are decided (de2.aside)
        open_refs, checked, settled = 0, 0, 0
        for r in big:
            if self._links_c.stale_value(r["id"]) is None:
                continue
            checked += 1
            if self.candidates(r["id"], None, excluded):
                open_refs += 1
            else:
                settled += r["n_clear"]
        lone = self._lone()
        held = {tl: self._attach_c.stale_value(tl) for tl, _, _ in lone}
        known = [tl for tl, v in held.items() if v is not None]
        objects = sum(1 for tl in known if not held[tl])
        aside = self._set_aside_keys(None)
        objects -= sum(1 for k in aside if k.startswith("object:"))
        return {"people": len(big), "min_clear": config.PEOPLE_MIN_CLEAR, "clear_total": clear_total,
                "clear_settled": settled, "settled_share": round(settled / clear_total, 4) if clear_total else 0.0,
                "clear_in_people": int(sum(r["n_clear"] for r in big)),
                "left": {"same": open_refs, "object": max(0, objects)},
                "estimates": ["settled_share", "same"] + (["object"] if len(known) < len(lone) else []),
                "checked_people": checked, "ready": self.ready}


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


# --------------------------------------------------------------------------- module API


# --------------------------------------------------------------------------- prompts (docs/REDESIGN.md 12.4)
# A prompt is the machine opening the right tool on the right objects; the person answers it with ordinary edits
# (de2.edits, ``prompt`` = its id) or says not sure / skips it. There is no conflict prompt: nothing made through
# State.commit is ever held. Kinds and ids:
# * ``compare:<ref dets>;<cand 1 dets>;...`` - the identity tool's "same person as..." with a reference and up to
#   QUESTION_MAX_CANDIDATES candidates (the same question's candidates: unattached tracklets whose best attach is the
#   reference, then propose.links); each candidate in (same_as) / out (apart) / not sure.
# * ``change:<first>,<last>,<at>`` - the tracklet tool focused on Split, zoomed at ``at``: a tracklet that may change
#   person (de2.suspects.switch_rank names a reason; config.PROMPT_CHANGE_*).
# * ``person:<first>,<last>`` - the tracklet tool: is this a person (an unattached tracklet with no attach candidate)?
# Leverage ordering, the sticky reference and the ``asked`` memory are the questions' (Engine). ``asked`` rows are
# per ANSWER (State.asked_add, append only; State.asked_said reads them back): every not sure or skip writes NEW rows
# and never updates an earlier one - the latest row per (key, user) says what holds (rows 'answered' / 'undone' of the
# old rule are ignored; nothing writes them now). Prompt rows have anchors ``{key, prompt}``; ``anchors.key`` is the question id the Engine sets aside by
# (``same:...`` for compare, ``object:...`` for person, the prompt id for change), so that the old Work page and the
# prompts set aside the same things while both exist.
PROMPT_KINDS = ("compare", "change", "person", "purity", "looks")
_PROMPT_SHAPE = {"compare": "same", "person": "object", "change": "change", "purity": "purity", "looks": "looks"}


def _prompt_kind(prompt_id: str) -> tuple[str, str]:
    kind, _, rest = str(prompt_id).partition(":")
    if kind not in PROMPT_KINDS or not rest:
        raise BadAnswer("prompt")
    return kind, rest


def _prompt_key(prompt_id: str) -> str:
    kind, rest = _prompt_kind(prompt_id)
    return {"compare": "same:", "person": "object:", "change": "change:", "purity": "purity:", "looks": "looks:"}[kind] + rest


def _compare_prompt(q: dict) -> dict:
    ref = q["reference"]
    cands = [{"n": c["n"], "kind": c.get("kind", "identity"), "identity": c["identity"],
              "tracklet": c.get("tracklet"), "seen": list(c["crops"]),
              **({"was": c["was"]} if "was" in c else {})} for c in q["candidates"]]
    return {"id": "compare:" + q["id"].partition(":")[2], "kind": "compare", "tool": "identity",
            "sentence": {"code": "prompt.compare", "values": {"identity": ref["identity"], "count": len(cands)}},
            "targets": {"identity": ref["identity"], "seen": list(ref["crops"]), "candidates": cands},
            "subject": {"identity": ref["identity"], "tracklets": [], "candidates": [c["identity"] for c in cands],
                        "at": None},
            "remains": {"code": "prompt.remains.compare", "values": {"identity": ref["identity"], "count": len(cands)}},
            "focus": None, "cause": None, "leverage": q.get("leverage"),
            "details": {"leverage": q.get("leverage"), "settles": q.get("settles"), "seconds": q.get("seconds"),
                        "candidates": [{"n": c["n"], "identity": c["identity"], "tracklet": c.get("tracklet"),
                                        "p": round(float(c["p"]), 3) if c.get("p") is not None else None,
                                        "n_clear": c.get("n_clear"), "why": c.get("why")} for c in q["candidates"]]}}


def _person_prompt(q: dict) -> dict:
    return {"id": "person:" + q["id"].partition(":")[2], "kind": "person", "tool": "tracklet",
            "sentence": {"code": "prompt.person", "values": {"camera": q["camera"], "count": q["n"]}},
            "targets": {"tracklets": [q["tracklet"]], "identity": q["identity"], "seen": list(q["crops"])},
            "subject": {"identity": q["identity"], "tracklets": [q["tracklet"]], "candidates": [], "at": None},
            "remains": {"code": "prompt.remains.person", "values": {"camera": q["camera"], "count": len(q["crops"])}},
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
            "subject": {"identity": s["identity"], "tracklets": [tl], "candidates": [], "at": int(at)},
            "remains": {"code": "prompt.remains.change", "values": {"camera": s["camera"], "t": int(st.det["t"][at]),
                                                                    "time": _clock(int(st.det["t"][at]))}},
            "focus": {"tracklet": tl, "at": int(at), "index": index,
                      "reasons": edits.timed_reasons(rank.get("reasons") or [])},
            "cause": None, "leverage": round(settles / seconds, 3),
            "details": {"leverage": round(settles / seconds, 3), "settles": settles, "seconds": seconds,
                        "score": score, "tracklet": tl, "source": source or {}}}


# --------------------------------------------------------------------------- purity hints (docs/REDESIGN.md 13, A)
# A person whose tracklets fall into two groups that look different (looks.purity: the two-group test, score >= 0.40)
# is pointed at: the prompt opens the Person view with the suspect tracklets unfolded and pre-selected ("Some of these
# tracklets may be someone else"); the answers are the tracklet tool's ("Not this person") or "They are all <name>"
# (tracklet ``all_this``: a statement). Only on IMPORTED recordings (the old links); on natively grouped recordings the
# grouping's join decision raises its own "same person?" suspicions. The scores are computed in a background thread
# (looks keeps them by the person's content); prompt/next uses what is ready and never waits. A compare prompt
# that would use a person with an open purity hint is held until the hint is answered, said not sure or skipped.
# id ``purity:<det>,...``: the first detection of each suspect tracklet (the person is the one they are in now).
def _imported(st: State) -> bool:
    try:
        return bool(st.ws.source().get("imported_at"))
    except Exception:
        return False


def _purity_prompt(eng: Engine, identity: int, suspects: list, similar) -> dict:
    st = eng.st
    dets = [int(st.dets_of(t)[0]) for t in suspects]
    sus_d = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in suspects])
    clear = int((st.det["clear"][sus_d] & ((st.flags[sus_d] & OUT) == 0)).sum())
    lev = round(clear / config.PURITY_SECONDS, 3)
    return {"id": "purity:" + ",".join(str(d) for d in sorted(dets)), "kind": "purity", "tool": "person",
            "sentence": {"code": "prompt.purity", "values": {"identity": int(identity), "count": len(suspects)}},
            "targets": {"identity": int(identity), "tracklets": [int(t) for t in suspects],
                        "seen": [int(x) for x in _spread(st, sus_d, 6)], "similar": similar},
            "subject": {"identity": int(identity), "tracklets": [int(t) for t in suspects], "candidates": [], "at": None},
            "remains": {"code": "prompt.remains.purity", "values": {"identity": int(identity), "count": len(suspects)}},
            "focus": None, "cause": None, "leverage": lev,
            "details": {"leverage": lev, "settles": clear, "seconds": config.PURITY_SECONDS}}


def _purity_scan(eng: Engine) -> None:
    """Background: the purity score of every sizeable person not known at the State's epoch (looks.purity keeps each by
    the person's content; the registry's ``questions.purity`` by identity, valid while it is not in changed_since)."""
    from . import looks
    st = eng.st
    cache = st.derived.identity_cache("questions.purity", config.IDENTITY_CACHE_KEPT)
    try:
        with st.lock:
            ids = [r["id"] for r in st.identities(config.PURITY_MIN_CLEAR)]
        for i in ids:
            if cache.entry(i) is not None:
                continue
            e = st.epoch()
            try:
                got = looks.purity(st, i, admin=True)
            except KeyError:
                continue
            cache.put(i, got, e)
    finally:
        with eng._lock:
            eng._purity_running = False


def _purity_options(eng: Engine, user, aside: set) -> list[dict]:
    from . import looks
    st = eng.st
    if not _imported(st) or not looks.vectors_ready(st):
        return []
    cache = st.derived.identity_cache("questions.purity", config.IDENTITY_CACHE_KEPT)
    with st.lock:
        ids = [r["id"] for r in st.identities(config.PURITY_MIN_CLEAR)]
    known = {i: cache.stale_value(i) for i in ids}
    stale = any(cache.entry(i) is None for i in ids)
    with eng._lock:
        start = stale and not getattr(eng, "_purity_running", False)
        if start:
            eng._purity_running = True
    if start:
        if Engine.background:
            threading.Thread(target=_purity_scan, args=(eng,), name="de2-purity", daemon=True).start()
        else:
            _purity_scan(eng)
            known = {i: cache.stale_value(i) for i in ids}
    out = []
    with st.lock:
        for i, got in known.items():
            if got is None:
                continue
            sus = _unvouched(st, i, [t for t in got.get("suspects") or [] if st.has_tracklet(t)])
            if not sus or not _exists(st, i):
                continue  # settled: every suspect left the person or a person said it is this person
            p = _purity_prompt(eng, i, sus, got.get("similar"))
            if _prompt_key(p["id"]) in aside:
                continue
            out.append(p)
    return out


# --------------------------------------------------------------------------- looks (did this person change clothes?)
# A person whose tracklets split into looks apart in time that the machine does not use on its own (looks.ask: the
# smaller look below LOOKS_MIN_SHARE, or up to LOOKS_ASK_MAX_MISPLACED tracklets on the wrong side, up to
# LOOKS_MAX_SAID looks) is asked: the Person view with each look's images and when it was worn. "Yes" (these are their
# changes of clothes: edit action ``looks`` said yes - the looks are used from then on, and one membership statement
# holds them together) / "No" (said no: the machine makes no change there) / per look "Someone else" (the look's core
# tracklets selected, "Not this person" opened) / Not sure / Skip. Settled when every change it showed is answered, or
# the person no longer splits there. Every sizeable person is scanned in a background thread (looks.ask keeps each by
# the person's content, answers included; the registry's ``questions.looks`` by identity, valid while it is not in
# changed_since); prompt/next uses what is ready. id ``looks:<det>,...``: the first detection of the first core
# tracklet of each look, in time order (the person is the one holding most of them now).
def _looks_prompt(eng: Engine, identity: int, got: dict) -> dict:
    st = eng.st
    big = max(range(len(got["looks"])), key=lambda j: got["looks"][j]["share"])
    out, anchors, about, clear = [], [], [], 0
    for j, g in enumerate(got["looks"]):
        core = [t for t in g["core"] if st.has_tracklet(t)]
        anchors.append(int(st.dets_of(core[0])[0]) if core else -1)
        if j != big:
            about += core
            clear += int(g["n_clear"])
        out.append({"t0": int(g["t0"]), "t1": int(g["t1"]), "time": f"{_clock(int(g['t0']))}–{_clock(int(g['t1']))}",
                    "share": g["share"], "bound": g["bound"], "said": g["said"], "main": j == big,
                    "tracklets": core, "seen": list(g["seen"])})
    lev = round(clear / config.PURITY_SECONDS, 3)
    n = len(out)
    return {"id": "looks:" + ",".join(str(a) for a in anchors), "kind": "looks", "tool": "person",
            "sentence": {"code": "prompt.looks", "values": {"identity": int(identity), "count": n}},
            "targets": {"identity": int(identity), "looks": out, "bounds": list(got["bounds"]),
                        "open": list(got["open"]), "seen": [x for lk in out for x in lk["seen"][:2]]},
            "subject": {"identity": int(identity), "tracklets": sorted(about), "candidates": [], "at": None},
            "remains": {"code": "prompt.remains.looks", "values": {"identity": int(identity), "count": n}},
            "focus": None, "cause": None, "leverage": lev,
            "details": {"leverage": lev, "settles": clear, "seconds": config.PURITY_SECONDS,
                        "bounds": list(got["bounds"]), "open": list(got["open"]),
                        "shares": [lk["share"] for lk in out]}}


def _looks_scan(eng: Engine) -> None:
    """Background: looks.ask for every sizeable person not known at the State's epoch."""
    from . import looks
    st = eng.st
    cache = st.derived.identity_cache("questions.looks", config.IDENTITY_CACHE_KEPT)
    try:
        with st.lock:
            ids = [r["id"] for r in st.identities(config.PEOPLE_MIN_CLEAR)]
        for i in ids:
            if getattr(st, "closed", False):  # the recording was closed meanwhile
                return
            if cache.entry(i) is not None:
                continue
            e = st.epoch()
            try:
                got = looks.ask(st, i)
            except KeyError:
                continue
            cache.put(i, got, e)
    finally:
        with eng._lock:
            eng._looks_running = False


def _looks_options(eng: Engine, user, aside: set) -> list[dict]:
    from . import looks
    st = eng.st
    if not looks.vectors_ready(st):
        return []
    cache = st.derived.identity_cache("questions.looks", config.IDENTITY_CACHE_KEPT)
    with st.lock:
        ids = [r["id"] for r in st.identities(config.PEOPLE_MIN_CLEAR)]
    known, stale = {}, False
    for i in ids:
        if cache.entry(i) is not None:
            known[i] = cache.stale_value(i)
            continue
        stale = True
        if not cache.stale_value(i):
            known[i] = None  # never asked, or nothing to ask before the change: the background scan reads it
            continue
        # a person who was asked and changed since (above all: an answer to this very question) is read again now,
        # never shown from the value before the change: the answered question would come straight back. Only the
        # identities a change touched are stale (the cache's deps) and looks.ask is kept by content: a few at most.
        e = st.epoch()
        try:
            known[i] = looks.ask(st, i)
        except KeyError:
            known[i] = None
            continue
        cache.put(i, known[i], e)
    with eng._lock:
        start = stale and not getattr(eng, "_looks_running", False)
        if start:
            eng._looks_running = True
    if start:
        if Engine.background:
            threading.Thread(target=_looks_scan, args=(eng,), name="de2-looks-ask", daemon=True).start()
        else:
            _looks_scan(eng)
            known = {i: cache.stale_value(i) for i in ids}
    out = []
    with st.lock:
        for i, got in known.items():
            if not got or not _exists(st, i) or any(not st.has_tracklet(t) or st.identity_of(t) != i
                                                    for g in got["looks"] for t in g["core"]):
                continue  # (a stale value whose tracklets moved meanwhile: the scan reads it again)
            p = _looks_prompt(eng, i, got)
            if _prompt_key(p["id"]) in aside:
                continue
            out.append(p)
    return out


def _resolve_looks(eng: Engine, prompt_id: str, rest: str, shown: int | None = None) -> dict:
    """The looks prompt about the person holding most of its anchors now (``shown``: the person the page asked about,
    while it holds one of them); Stale when that person is no longer asked about its looks."""
    from . import looks
    st = eng.st
    try:
        dets = [d for d in _ints(rest) if d >= 0]
    except ValueError:
        raise BadAnswer("prompt") from None
    with st.lock:
        if not dets or any(d >= st.n_det for d in dets):
            raise BadAnswer("prompt")
        ids = [st.identity_of(int(st.tracklet_of[d])) for d in dets if int(st.tracklet_of[d]) >= 0]
        ids = [i for i in ids if i is not None]
        if not ids or (shown is not None and shown not in ids):
            raise Stale(prompt_id)
        identity = shown if shown is not None else max(sorted(set(ids)), key=ids.count)
    got = looks.ask(st, identity)
    if not got:
        raise Stale(prompt_id)
    with st.lock:
        p = _looks_prompt(eng, identity, got)
    p["id"] = prompt_id
    return p


# --------------------------------------------------------------------------- same-time purity (docs/REDESIGN.md 14)
# The same-time rule (de2.sametime) cuts machine links that hold two people one camera shows at once. What it cannot
# cut - a person's answer joins the two (``held``, R5), or three or more people at once (``odd``) - is put to the person
# as a PURITY prompt with reason ``same_time``, about ONE pair: id ``purity:<da>;<db>`` (da: a detection of the suspect
# tracklet, db: one of the other tracklet, at the measured instant). The suspect is the pair's tracklet with fewer clear
# detections, pre-selected; the other is the prompt's "rest" (``targets.rest``: the one image the purity view shows as
# the rest of the person, so "Not this person" is a not_belong against exactly it, and its preview shows the answer(s)
# that hold them together - one statement, or the chain view). "They are all <name>" is a belong across the
# measurement: the geometry item, accepted as for any join (R4), recorded as the answer's accepted conflict. Settled when
# the two are no longer in one person, the measurement no longer holds, or an answer in force accepted it (pair_of).
def _same_time_scan(eng: Engine, ids: list) -> None:
    from . import sametime
    st = eng.st
    try:
        for i in ids:
            try:
                sametime.status(st, i, cut=False)
            except KeyError:
                continue
    finally:
        with eng._lock:
            eng._same_time_running = False


def _same_time_prompt(eng: Engine, identity: int, item: dict, keep_order: bool = False) -> dict:
    st = eng.st
    p = item["pair"]
    a, b = p["tracklets"]
    xa, xb = p["example"]
    sa, sb = st.tracklet_summary(a), st.tracklet_summary(b)
    if not keep_order and (sb["n_clear"], -b) < (sa["n_clear"], -a):  # the suspect: the tracklet with fewer clear detections
        a, b, xa, xb, sa = b, a, xb, xa, sb
    d = np.asarray(st.dets_of(a), np.int64)
    ok = d[(st.flags[d] & OUT) == 0]
    seen = [int(xa)] + [int(x) for x in _spread(st, ok if len(ok) else d, 5) if int(x) != int(xa)]
    values = {"identity": int(identity), "camera": p["camera"], "t": int(p["t"]), "time": _clock(int(p["t"])),
              "instants": int(p["instants"])}
    held = item["kind"] == "held" and item["statements"]
    if held:
        first = st.evidence(int(item["statements"][0])) or {}
        values.update(author=first.get("author") or "?", when=str(first.get("ts") or "")[:10],
                      count=len(item["statements"]))
    lev = round(float(sa["n_clear"]) / config.PURITY_SECONDS, 3)
    code = "prompt.purity.same_time_held" if held else "prompt.purity.same_time"
    return {"id": f"purity:{int(xa)};{int(xb)}", "kind": "purity", "tool": "person", "reason": "same_time",
            "sentence": {"code": code, "values": values},
            "targets": {"identity": int(identity), "tracklets": [int(a)], "seen": seen, "similar": None,
                        "rest": {"tracklets": [int(b)], "seen": [int(xb)]},
                        "measure": {"camera": p["camera"], "t": int(p["t"]), "time": _clock(int(p["t"])),
                                    "instants": int(p["instants"]), "heights": p["heights"], "dets": [int(xa), int(xb)],
                                    "statements": [int(s) for s in item["statements"]], "open": int(item["open"])}},
            "subject": {"identity": int(identity), "tracklets": [int(a)], "candidates": [], "at": None},
            "remains": {"code": "prompt.remains.same_time", "values": values},
            "focus": None, "cause": None, "leverage": lev,
            "details": {"leverage": lev, "settles": int(sa["n_clear"]), "seconds": config.PURITY_SECONDS,
                        "pair": [int(a), int(b)], "statements": [int(s) for s in item["statements"]]}}


def _same_time_options(eng: Engine, user, aside: set) -> list[dict]:
    """The same-time purity prompts of the people the rule could not settle (one per person; see above). The status
    of each person is kept by the rule (registry ``sametime.status``); what is not known yet is computed in a
    background thread (inline when Engine.background is off) and the prompts use what is known."""
    from . import sametime
    st = eng.st
    if sametime._geometry(st) is None:
        return []
    cache = st.derived.identity_cache("sametime.status", config.IDENTITY_CACHE_KEPT)
    ids = sametime.multi(st)
    missing = [i for i in ids if cache.entry(i) is None]
    with eng._lock:
        start = bool(missing) and not getattr(eng, "_same_time_running", False)
        if start:
            eng._same_time_running = True
    if start:
        if Engine.background:
            threading.Thread(target=_same_time_scan, args=(eng, missing), name="de2-same-time", daemon=True).start()
        else:
            _same_time_scan(eng, missing)
    made = st.derived.identity_cache("questions.same_time_prompt", config.IDENTITY_CACHE_KEPT)
    out = []
    for i in ids:
        s = cache.get(i)
        if s is None or s["status"] not in ("held", "odd"):
            continue
        q = made.get(i)  # the prompt formed from this status, kept while the person is unchanged
        if q is None:
            item = sametime.prompt_pair(s)
            if item is None:
                continue
            with st.lock:
                if not _exists(st, i):
                    continue
                e = st.epoch()
                try:
                    q = _same_time_prompt(eng, i, item)
                except KeyError:
                    continue
            made.put(i, q, e)
        if _prompt_key(q["id"]) in aside:
            continue
        out.append(q)
    return out


def _resolve_same_time(eng: Engine, prompt_id: str, rest: str, shown: int | None = None) -> dict:
    """A same-time purity prompt as the state describes it now (Stale when settled: see above)."""
    from . import sametime
    st = eng.st
    try:
        da, db = (int(x) for x in rest.split(";"))
    except ValueError:
        raise BadAnswer("prompt") from None
    p = sametime.pair_of(st, da, db)
    if p is None:
        raise Stale(prompt_id)
    with st.lock:
        i = st.identity_of(p["tracklets"][0])
        if shown is not None and i != shown:
            raise Stale(prompt_id)
        try:
            s = sametime.status(st, i, cut=False)
        except KeyError:
            raise Stale(prompt_id) from None
        statements = []
        for h in s.get("held") or []:
            if set(h["strongest"]["tracklets"]) == set(p["tracklets"]):
                statements = h["statements"]
        if s["status"] == "held" and not statements:
            from .sametime import _statement_path
            _, links, _w = st.identity_links(i)
            statements = _statement_path(links, *p["tracklets"])
        item = {"pair": dict(p, example=[da, db]), "statements": statements,
                "kind": "held" if statements else "odd", "open": s["pairs"] - s["accepted"]}
        q = _same_time_prompt(eng, i, item, keep_order=True)  # the id names the suspect first
    q["id"] = prompt_id
    return q


def _change_options(eng: Engine, user, aside: set, scan: bool = True) -> list[dict]:
    """Tracklets that may change person (see above), best first by leverage. ``scan``: rank up to
    PROMPT_CHANGE_SCAN tracklets not ranked yet (Work); False: only those ranked already (the pages that list the open
    prompts: the change prompts found so far, without the ranking work of a Work call)."""
    from . import edits, suspects
    st = eng.st
    ranks = st.derived.content_cache("questions.change_rank", config.TRACKLET_CACHE_KEPT)
    made = st.derived.content_cache("questions.change_prompt", config.TRACKLET_CACHE_KEPT)
    raised = st.derived.content_cache("questions.change_raised", config.TRACKLET_CACHE_KEPT)
    pools = st.derived.identity_cache("questions.change_pool", config.IDENTITY_CACHE_KEPT)
    out, seen = [], set()
    with st.lock:
        one = edits._one_object_tracklets(st)
        e = st.epoch()
        pool = []
        for r in st.identities(config.QUESTION_MIN_CLEAR)[:config.PROMPT_CHANGE_IDENTITIES]:
            mine = pools.get(r["id"])  # the identity's long tracklets, kept while it is unchanged
            if mine is None:
                mine = []
                for tl in st.tracklets_of(r["id"]):
                    s = st.tracklet_summary(tl)
                    if s["n"] >= config.PROMPT_CHANGE_MIN_DETS:
                        mine.append((s["n_clear"], tl))
                pools.put(r["id"], mine, e)
            pool += [x for x in mine if x[1] not in one and x[1] not in seen]
        pool.sort(key=lambda x: (-x[0], x[1]))
        budget = config.PROMPT_CHANGE_SCAN if scan else 0
        token = suspects.token(st)  # the vector set (read once: it stats files)
        ckeys = st.derived.identity_cache("questions.change_key", config.TRACKLET_CACHE_KEPT)
        for _n, tl in pool:
            # by content: its detections, their flags, the vectors (switch_rank's inputs); the key itself kept per
            # tracklet while its identity is not in changed_since (the journal names a tracklet's flag changes)
            held = ckeys.get(tl)
            if held is not None and held[0] == token:
                ck = held[1]
            else:
                ck = change_key(st, tl, token)
                ckeys.put(tl, (token, ck), e, deps={st.identity_of(tl)})
            rank = ranks.get(ck)
            if rank is None:
                if budget <= 0:
                    continue
                budget -= 1
                try:
                    rank = suspects.switch_rank(st, [tl])[0]
                except Exception:  # a ranking failing never blocks the prompts
                    log.exception("switch_rank failed for tracklet %s", tl)
                    rank = {"reasons": [], "at": None, "score": 0.0}
                ranks.put(ck, rank)
                token = suspects.token(st) if token is None else token  # loaded by the ranking
            if not rank["reasons"] or rank["at"] is None or rank["at"] <= 0 \
                    or float(rank.get("score") or 0.0) < config.PROMPT_CHANGE_MIN_SCORE \
                    or rank["at"] >= len(st.dets_of(tl)):
                continue
            mk = (ck, st.identity_of(tl), rank["at"])
            q = made.get(mk)
            if q is None:
                q = _change_prompt(eng, tl, int(st.dets_of(tl)[rank["at"]]), rank)
                made.put(mk, q)
            raised.put(q["id"], rank)  # what it is raised with (keyed by the prompt's own id: its detections)
            # one person all the way (one_object) is left out of the pool above; a question a person answered on the
            # tracklet, or one with nothing left on a side of its point, is settled (_change_settled)
            if q["id"] not in aside and not _change_settled(eng, tl, int(q["subject"]["at"])):
                out.append(q)
    return out


def change_key(st: State, tl: int, vectors=None) -> tuple:
    """The content key of a tracklet for its change ranking and prompt: its detections, their flags, the detection
    table's epoch and the vector set loaded (what switch_rank reads)."""
    import hashlib
    from . import suspects
    d = np.asarray(st.dets_of(tl), np.int64)
    h = hashlib.blake2b(d.tobytes(), digest_size=16)
    h.update(np.asarray(st.flags[d], np.uint8).tobytes())
    return (st.det_epoch(), suspects.token(st) if vectors is None else vectors, h.digest())


def prompt_options(state: State, user: str | None, scan: bool = True) -> list[dict]:
    """Every prompt considered now, the one to put first first (leverage; the sticky reference kept first). ``scan``:
    see _change_options."""
    eng = Engine.of(state)
    t0 = time.perf_counter()
    if eng.status["stage"] in ("done", "failed") and not eng._fresh():  # what an answer made stale is ranked
        # again in the background; this call uses what is known
        eng._refill()
    _STALE.ok = True
    try:
        return _prompt_options(eng, user, t0, scan)
    finally:
        _STALE.ok = False


def _prompt_options(eng: Engine, user, t0, scan: bool = True) -> list[dict]:
    """The queue: what is not set aside; when nothing is left, the questions this user skipped come back (de2.aside).
    A question that came back carries ``returned`` {code, values} (the page says why it is asked again)."""
    from . import aside
    out = _options(eng, user, t0, scan)
    back = False
    if not out and aside.has_skipped(eng, user):
        _VIEW.back = True
        try:
            out = _options(eng, user, t0, scan)
        finally:
            _VIEW.back = False
        back = True
    rt = aside.returned(eng, user)
    for p in out:
        if back:
            p["returned"] = {"code": "aside.back_skipped", "values": {}}
            continue
        if p["kind"] == "compare":
            ref = p["targets"]["identity"]
            hit = [rt["pairs"][(ref, c["identity"])] for c in p["targets"]["candidates"] if (ref, c["identity"]) in rt["pairs"]]
            if hit:
                p["returned"] = hit[0]
        elif _prompt_key(p["id"]) in rt["keys"]:
            p["returned"] = rt["keys"][_prompt_key(p["id"])]
    return out


def _options(eng: Engine, user, t0, scan: bool = True) -> list[dict]:
    aside = eng._set_aside_keys(user)
    sticky_det = eng._sticky.get(user) if user is not None else None
    sticky_ref = eng._ident(sticky_det) if sticky_det is not None else None
    same, sticky = eng._same_options(user, sticky_ref)
    compares = [_compare_prompt(q) for q in same if q["id"] not in aside]
    busy = {i for q in same for i in [q["reference"]["identity"]] + [c["identity"] for c in q["candidates"]]}
    persons = [_person_prompt(q) for q in eng._object_options(user, aside) if q["identity"] not in busy]
    changes = _change_options(eng, user, aside, scan)
    falloffs = _falloff_options(eng, aside, user)
    purities = _purity_options(eng, user, aside)
    lookqs = _looks_options(eng, user, aside)
    measured = _same_time_options(eng, user, aside)
    same_time = {p["targets"]["identity"] for p in measured}
    # one purity prompt per person: the measured one (a camera shows two people at once) before the appearance one
    purities = [p for p in purities if p["targets"]["identity"] not in same_time] + measured
    held = {p["targets"]["identity"] for p in purities}  # a compare waits for the person's purity hint
    compares = [p for p in compares if not held & ({p["targets"]["identity"]} | {c["identity"] for c in p["targets"]["candidates"]})]
    ids = {p["id"] for p in falloffs}
    suspects = [p for p in _suspect_options(eng, aside, user) if p["id"] not in ids]  # the join decision's suspicions
    ids |= {p["id"] for p in suspects}
    rest = sorted(falloffs + suspects + [p for p in compares if p["id"] not in ids] + persons + changes + purities
                  + lookqs, key=lambda p: -(p["leverage"] or 0.0))
    if sticky is not None and sticky["id"] not in aside and rest and sticky["reference"]["identity"] not in held:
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
        p = _compare_prompt(q)
        cause = prompt_cause(state, prompt_id)
        if cause is not None:  # a fall-off prompt: said as one, answered against the answer that raised it
            p["cause"] = cause
            p["sentence"] = {"code": "prompt.falloff", "values": {"identity": q["reference"]["identity"]}}
        else:
            s = _suspicion_of(eng, prompt_id)
            if s is not None:  # the machine's suspicion (de2.grouping.decide): said with its reason
                ev = s.get("evidence") or {}
                p["reason"] = ev.get("reason")
                p["sentence"] = {"code": f"prompt.suspect.{ev.get('reason')}",
                                 "values": {"identity": q["reference"]["identity"], **(ev.get("values") or {})}}
        return p
    if kind == "person":
        return _person_prompt(eng.resolve("object:" + rest))
    if kind == "purity":
        return _resolve_purity(eng, prompt_id, rest)
    if kind == "looks":
        return _resolve_looks(eng, prompt_id, rest)
    tl, at = _change_subject(state, prompt_id, rest)
    if tl is None:
        raise Stale(prompt_id)
    return _change_prompt(eng, tl, at, {"reasons": [], "score": 0.0})


def _resolve_purity(eng: Engine, prompt_id: str, rest: str, shown: int | None = None) -> dict:
    """``shown``: the person the page asked about. The prompt stays about that person while it still holds a suspect:
    suspects that went elsewhere meanwhile never turn it into a question about another person (without it, the person
    holding most of them)."""
    from . import looks
    st = eng.st
    if ";" in rest:  # the same-time purity prompt (one measured pair)
        return _resolve_same_time(eng, prompt_id, rest, shown)
    try:
        dets = _ints(rest)
    except ValueError:
        raise BadAnswer("prompt") from None
    with st.lock:
        if not dets or any(d < 0 or d >= st.n_det for d in dets):
            raise BadAnswer("prompt")
        tls = [int(st.tracklet_of[d]) for d in dets]
        ids = [st.identity_of(t) for t in tls if t >= 0]
        ids = [i for i in ids if i is not None]
        if not ids:
            raise Stale(prompt_id)
        if shown is not None and shown not in ids:
            raise Stale(prompt_id)  # every suspect left the person asked about
        # (no page context: the person holding most suspects, then most of their detections)
        size = {i: sum(len(st.dets_of(t)) for t in tls if t >= 0 and st.identity_of(t) == i) for i in set(ids)}
        identity = shown if shown is not None else max(sorted(set(ids)), key=lambda i: (ids.count(i), size[i]))
        sus = [t for t in tls if t >= 0 and st.identity_of(t) == identity]
    similar = looks.purity(st, identity).get("similar")
    with st.lock:
        p = _purity_prompt(eng, identity, sus, similar)
    p["id"] = prompt_id
    return p


def open_prompts(state: State, user: str | None, identity: int | None = None) -> dict:
    """The open prompts (the one source Work serves by leverage): of one person ``{prompts: [...]}``, else
    ``{by_identity: {identity: count}}`` for the People page's markers. Work's prompts as known now, without Work's
    own ranking of not yet ranked change candidates (``scan=False``: that budget is a Work call's, and paid on every
    Person page it made the block wait for eight appearance rankings each time)."""
    def people(p):
        tg = p["targets"]
        out = {tg.get("identity")}
        for c in tg.get("candidates") or []:
            out.add(c["identity"])
        return {i for i in out if i is not None}
    opts = prompt_options(state, user, scan=False)
    if identity is not None:
        return {"prompts": [{"id": p["id"], "kind": p["kind"], "sentence": p["sentence"], "identities": sorted(people(p)),
                             "reason": p.get("reason"), "measure": (p.get("targets") or {}).get("measure")}
                            for p in opts if int(identity) in people(p)]}
    counts: dict = {}
    for p in opts:
        for i in people(p):
            counts[int(i)] = counts.get(int(i), 0) + 1
    return {"by_identity": {str(k): v for k, v in counts.items()}}


def refresh_prompt(state: State, prompt_id: str, people: list | None = None, raw: bool = False) -> dict:
    """The SAME prompt formed again from the state now, after an edit made inside it (a thumbnail flagged as someone
    else and moved away): for a compare, the reference and the candidates are found again as the person most of each
    card's images are in now (images in no person, or taken out by a verdict, do not count) and their thumbnails are
    picked again from what they contain now; a candidate that became the reference is dropped. A person may come back
    under another number (an edit gives the larger side the old one): each candidate's ``was`` is its card's place in
    the old prompt (1 = first), so that a page keeps its marks. ``people``: the identities the page showed (reference
    first): a card stays the person it showed while that identity exists - the side of a cut that kept its number -
    even when the images it was formed from left with the moved part (a machine chain can carry them along). Other
    kinds: as
    resolve_prompt. Stale when the reference or every candidate is gone."""
    kind, rest = _prompt_kind(prompt_id)
    if kind != "compare":
        return resolve_prompt(state, prompt_id)
    eng = Engine.of(state)
    try:
        shape, parts = parse("same:" + rest)
    except ValueError:
        raise BadAnswer("prompt") from None
    st = state
    with st.lock:
        if any(d < 0 or d >= st.n_det for g in parts for d in g):
            raise BadAnswer("prompt")

        def who(group):
            counts: dict = {}
            for d in group:
                i = eng._ident(int(d))
                if i is not None:
                    counts[i] = counts.get(i, 0) + 1
            return max(counts, key=lambda i: (counts[i], -i)) if counts else None

        shown = [int(x) for x in (people or [])]

        def keeps(k, group):
            i = shown[k] if k < len(shown) else None
            return i if i is not None and _exists(st, i) else who(group)

        ref = keeps(0, parts[0])
        if ref is None:
            raise Stale(prompt_id)
        cands, seen = [], {ref}
        for k, g in enumerate(parts[1:], start=1):
            i = keeps(k, g)
            if i is None or i in seen:
                continue
            seen.add(i)
            tls = st.tracklets_of(i)
            one = len(tls) == 1
            cands.append({"kind": "tracklet" if one else "identity", "identity": i, "tracklet": tls[0] if one else None,
                          "p": 0.5, "n_clear": st.identity_summary(i)["n_clear"], "was": k})
        if not cands:
            raise Stale(prompt_id)
        q = eng._same(ref, cands)
        return q if raw else _compare_prompt(q)


def prompt_cause(state: State, prompt_id: str) -> int | None:
    """The answer a prompt was raised because of (12.4 ``cause``): a fall-off compare (``raise_falloff``) names the
    answer that took out the tracklet the part hung on; every other prompt has none."""
    eng = Engine.of(state)
    for r in reversed(eng._rows("falloff")):
        if r["anchors"].get("prompt") == prompt_id:
            return r.get("answer")
    return None


# --------------------------------------------------------------------------- fall-off prompts
# When an answer takes a tracklet out of a person and other tracklets of that person hung on it alone (no other link
# joins them to the rest), those parts become their own identities (the State does that) and each is put to people as
# a "same person?" compare with the person it came from, carrying the answer as its ``cause`` (a reply that
# contradicts the answer supersedes it; undoing the answer is refused while such a reply is in force). The prompt is
# remembered as an ``asked`` row (shape ``falloff``, state ``raised``, ``answer`` = the answer, anchors {key, prompt,
# from, part}); it is offered while that row is the latest of its key and the prompt still fits the state; undoing
# the answer appends ``withdrawn`` (answer_undone). Ordered with the other prompts by leverage.
def raise_falloff(state: State, answer_id: int, user: str, parts: list[dict]) -> list[str]:
    """Raise a fall-off prompt per part ({identity, from}: the part's identity and the person it came from, both as
    they are after the answer). Returns the prompt ids."""
    eng = Engine.of(state)
    out = []
    with state.lock:
        for p in parts:
            ref, part = p.get("from"), p.get("identity")
            if ref is None or part is None or ref == part or not _exists(state, ref) or not _exists(state, part):
                continue
            tls = state.tracklets_of(part)
            cand = {"kind": "tracklet" if len(tls) == 1 else "identity", "identity": int(part),
                    "tracklet": tls[0] if len(tls) == 1 else None, "p": 0.5,
                    "n_clear": state.identity_summary(part)["n_clear"]}
            q = eng._same(int(ref), [cand])
            if not q["candidates"]:
                continue
            pid = "compare:" + q["id"].partition(":")[2]
            _new_rows(eng, "falloff", {"key": _prompt_key(pid), "prompt": pid, "from": int(ref), "part": int(part)},
                      "raised", user, answer=int(answer_id),
                      evidence={"answer": int(answer_id), "leverage": q["leverage"]})
            out.append(pid)
    return out


def _raised(eng: Engine, shape: str) -> dict:
    """{key: row} of the machine-raised prompts of one shape (``falloff`` / ``suspect``) whose latest row of that
    shape is ``raised`` (not ``withdrawn``). Rows of other shapes (a person's not sure / skip) never end them for
    everybody: they set them aside for that person only (``_set_aside_keys``)."""
    latest: dict = {}
    for r in eng._rows(shape):
        k = r["anchors"].get("key")
        if k not in latest or (r["ts"] or "", r["id"]) >= (latest[k]["ts"] or "", latest[k]["id"]):
            latest[k] = r
    return {k: r for k, r in latest.items() if r["state"] == "raised"}


def _undecided(eng: Engine, q: dict, user) -> dict:
    """A compare question (resolved or formed again) keeping only the candidates the state leaves undecided: not in the
    reference now, no human 'not the same' in force between them, not set aside by this user (not sure / skip of the
    pair). A compare is SETTLED when none is left."""
    st = eng.st
    ref = q["reference"]["identity"]
    excluded = eng._excluded_pairs(user)
    keep = []
    for c in q["candidates"]:
        i = c["identity"]
        if i == ref or not _exists(st, i) or (ref, i) in excluded:
            continue
        try:
            if any(e["source"] == "human" for e in st.edges_between(ref, i, "different")):
                continue
        except KeyError:
            continue
        keep.append(c)
    return dict(q, candidates=keep)


def _falloff_options(eng: Engine, aside: set, user=None) -> list[dict]:
    out = []
    for k, r in _raised(eng, "falloff").items():
        if k in aside:
            continue
        pid = r["anchors"]["prompt"]
        try:
            q = _undecided(eng, eng.resolve("same:" + pid.partition(":")[2]), user)
        except (Stale, BadAnswer):
            continue
        if not q["candidates"]:
            continue  # settled
        q["leverage"] = (r.get("evidence") or {}).get("leverage")
        p = _compare_prompt(q)
        p["id"] = pid
        p["cause"] = r.get("answer")
        p["sentence"] = {"code": "prompt.falloff", "values": {"identity": q["reference"]["identity"]}}
        out.append(p)
    return out


# --------------------------------------------------------------------------- the machine's suspicions
# The join decision (de2.grouping.decide) raises a "same person?" compare between exactly two people when it did not
# join them or separated them although some evidence says they are one: ``two_looks`` (a person the machine had joined
# whose appearance splits into two looks held together by at most DECIDE_BRIDGE_MAX machine links: that bridge was not
# kept; values ``score`` - the split score - ``links`` - the links that held the halves - and ``count`` = links, the
# sentence's plural) or ``moves_and_looks_alike`` (one of several continuations across a gap, and both appearance models
# agree strongly; values ``similarity``, ``gap_s``, ``distance_m``). One mechanism with the fall-off
# prompts: an ``asked`` row (shape ``suspect``, state ``raised``, anchors {key, prompt, from, part, reason}, evidence
# {reason, values, leverage, cause}: ``cause`` = the machine statement that separated them, e.g. the un-link) offered
# while it is the latest row of its key, the prompt still fits and the two are still apart; answering, skipping or
# "not sure" ends it like any prompt. The People / Person pages read the same rows (``open_suspicions``).
# ``same_time`` (de2.sametime, docs/REDESIGN.md 14 R3): the same-time rule withdrew machine links that held together two
# groups one camera shows as two people at the same instants; values ``camera``, ``time`` / ``t`` (the strongest
# instant), ``instants``, ``links`` and ``count`` (= links)
SUSPECT_REASONS = ("two_looks", "moves_and_looks_alike", "same_time")


def raise_suspicion(state: State, user: str, parts: list[dict], reason: str, cause: int | None = None,
                    values: dict | None = None) -> list[str]:
    """Raise one compare prompt per part ({from, identity}: the two people as they are now) with this reason. A pair
    already raised (its key's latest row is a raised suspicion) is not raised again. Returns the prompt ids."""
    if reason not in SUSPECT_REASONS:
        raise ValueError(reason)
    eng = Engine.of(state)
    out = []
    with state.lock:
        latest = _latest_rows(eng)
        for p in parts:
            ref, part = p.get("from"), p.get("identity")
            if ref is None or part is None or ref == part or not _exists(state, ref) or not _exists(state, part):
                continue
            tls = state.tracklets_of(part)
            cand = {"kind": "tracklet" if len(tls) == 1 else "identity", "identity": int(part),
                    "tracklet": tls[0] if len(tls) == 1 else None, "p": 0.5,
                    "n_clear": state.identity_summary(part)["n_clear"]}
            q = eng._same(int(ref), [cand])
            if not q["candidates"]:
                continue
            pid = "compare:" + q["id"].partition(":")[2]
            key = _prompt_key(pid)
            held = latest.get(key)
            if held is not None and not (held["shape"] == "suspect" and held["state"] == "withdrawn"):
                continue  # raised already, or a person answered / skipped / set this pair aside: never asked again
            # by the machine (the decision reruns on the same evidence)
            lev = float(q["leverage"] or 0.0)
            if reason == "moves_and_looks_alike":
                lev *= config.DECIDE_ALIKE_LEVERAGE  # put ahead of ordinary compares of the same size
            _new_rows(eng, "suspect", {"key": key, "prompt": pid, "from": int(ref), "part": int(part),
                                       "reason": reason}, "raised", user,
                      evidence={"reason": reason, "values": values or {}, "leverage": lev, "cause": cause})
            out.append(pid)
    return out


def _latest_rows(eng: Engine) -> dict:
    latest: dict = {}
    for r in eng._rows():
        k = (r.get("anchors") or {}).get("key") if isinstance(r.get("anchors"), dict) else None
        if k is not None and (k not in latest or (r["ts"] or "", r["id"]) >= (latest[k]["ts"] or "", latest[k]["id"])):
            latest[k] = r
    return latest


def _suspect_options(eng: Engine, aside: set, user=None) -> list[dict]:
    out = []
    for k, r in _raised(eng, "suspect").items():
        if k in aside:
            continue
        a = r["anchors"]
        try:
            q = _undecided(eng, eng.resolve("same:" + a["prompt"].partition(":")[2]), user)
        except (Stale, BadAnswer):
            continue
        if not q["candidates"]:  # settled: the two are one person again, or a person said they are not
            continue
        ev = r.get("evidence") or {}
        q["leverage"] = ev.get("leverage")
        p = _compare_prompt(q)
        p["id"] = a["prompt"]
        p["cause"] = ev.get("cause")
        p["reason"] = ev.get("reason")
        p["sentence"] = {"code": f"prompt.suspect.{ev.get('reason')}",
                         "values": {"identity": q["reference"]["identity"], **(ev.get("values") or {})}}
        out.append(p)
    return out


def _suspicion_of(eng: Engine, prompt_id: str) -> dict | None:
    """The latest suspect row of this prompt when it is raised, else None."""
    try:
        key = _prompt_key(prompt_id)
    except BadAnswer:
        return None
    return _raised(eng, "suspect").get(key)


def open_suspicions(state: State, identity: int | None = None) -> list[dict]:
    """The machine's open suspicions, most leverage first - the same rows Work serves (one store): [{prompt, reason,
    identities: [reference, other], other (the identity that is not `identity`, when given), at_stake (clear
    detections of the smaller one), leverage, values, cause}]. ``identity``: only those that involve it."""
    eng = Engine.of(state)
    out = []
    with state.lock:
        for p in _suspect_options(eng, set()):
            ref = p["targets"]["identity"]
            others = [c.get("identity") for c in p["targets"]["candidates"]]
            pair = [ref] + [o for o in others if o is not None and o != ref][:1]
            if len(pair) < 2 or (identity is not None and int(identity) not in pair):
                continue
            at_stake = min(state.identity_summary(i)["n_clear"] for i in pair)
            out.append({"prompt": p["id"], "reason": p["reason"], "identities": pair,
                        "other": (pair[1] if pair[0] == identity else pair[0]) if identity is not None else None,
                        "at_stake": int(at_stake), "leverage": p.get("leverage"),
                        "values": p["sentence"]["values"], "cause": p.get("cause")})
    out.sort(key=lambda x: -(x["leverage"] or 0.0))
    return out


def withdraw_suspicions(state: State, cause: int, user: str = "machine") -> int:
    """The machine statement that raised suspicions was withdrawn (e.g. its un-link undone): their prompts go."""
    eng = Engine.of(state)
    n = 0
    with state.lock:
        for k, r in _latest_rows(eng).items():
            if r["shape"] == "suspect" and r["state"] == "raised" and (r.get("evidence") or {}).get("cause") == cause:
                _new_rows(eng, "suspect", r["anchors"], "withdrawn", user, evidence={**(r.get("evidence") or {}),
                                                                                    "withdrawn": True})
                n += 1
    return n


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


def prompt_touched(state: State, prompt_id: str | None, user: str) -> None:
    """An answer was given inside this prompt: nothing is recorded for the prompt (it ends when its question is
    settled, ``prompt_status``); a compare keeps its reference sticky for this user."""
    try:
        kind, rest = _prompt_kind(prompt_id)
    except BadAnswer:
        return
    if kind == "compare":
        try:
            Engine.of(state)._sticky[user] = int(_ints(rest.split(";")[0])[0])
        except (ValueError, IndexError):
            pass


# --------------------------------------------------------------------------- when a prompt is settled
# RULE (docs/REDESIGN.md 12.4): a prompt ends when the question it asks is settled in the stored state, never because
# an answer was committed while it was open. Each kind's condition is what raised it, no longer holding:
#   compare / falloff / suspicion - no candidate left undecided (_undecided): each is in the reference, or a person
#     said "not the same", or this user set the pair aside (not sure); a falloff / suspicion also ends when the
#     machine withdrew it (its cause undone).
#   change - a person answered it ON THE TRACKLET with the suspected point in view (a cut, one person all the way, a
#     membership statement, a painted stretch or "not a person" whose detections lie on both sides of the point), or
#     nothing is left on one side of the point (flagged out), or the point is gone / cut exactly there / in no person;
#     after a cut that did not answer it, it is asked again about the part that still holds the point (see
#     _change_subject / _change_settled below).
#   person - the tracklet is no longer a lone sizeable one (joined, cut, not a person), or a person said "yes, a
#     person": a fine verdict in force on at least half of the images the prompt shows, or "one person all the way".
# EVERY open prompt carries ``subject`` ({identity, tracklets, candidates, at}: what the page highlights - the
# tracklet holding the point, the person and the suspects still open, the candidates still undecided) and ``remains``
# (i18n {code, values}: the question still open, said after a partial answer); both are formed from the state now, so
# a page re-derives its highlight from them after every commit, never from a selection.
#   purity - no suspect left that is still in the person and not vouched for by a person (an active human `same`
#     link from it to another tracklet of the person: "They are all <name>" stores one).
# The 'answered' asked rows written before this rule are ignored: such a prompt comes back while its question is
# still open in the state (e.g. a purity prompt "answered" by an edit of another tracklet).
def _fine_dets(st: State) -> np.ndarray:
    """Detections a person said are fine (a human `fine` verdict in force on them), sorted."""
    parts = []
    with st.lock:
        for eid, v in st.verdicts_in_force().items():
            if v["bit"] == 0 and len(v["dets"]):
                row = st.evidence(eid) or {}
                if row.get("source") in ("human", "import:human"):
                    parts.append(np.asarray(v["dets"], np.int64))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)


def _person_said(shown, fine: np.ndarray) -> bool:
    shown = np.asarray(list(shown), np.int64)
    return bool(len(shown) and len(fine) and 2 * int(np.isin(shown, fine).sum()) >= len(shown))


def _unvouched(st: State, identity: int, tracklets) -> list[int]:
    """The suspect tracklets still in the person that no person vouched for (purity's open part). Where a measured
    same-time conflict of the person still stands on a suspect (de2.sametime: no answer accepted it), nothing vouches
    for it (docs/REDESIGN.md 14, R7)."""
    from . import sametime
    sus = {int(t) for t in tracklets}
    apart = {t for p in sametime.open_pairs(st, identity) for t in p["tracklets"]} \
        if sametime._geometry(st) is not None else set()
    # vouched = people's `same` links join it to a tracklet of the person that is NOT a suspect (a path: "they are
    # all" is a star over the suspects and the rest); links among the suspects alone vouch for none of them
    comp = sametime.human_components(st, identity) if st.has_identity(identity) else {}
    anchored = {c for t, c in comp.items() if t not in sus}
    return [int(t) for t in tracklets if st.has_tracklet(t) and st.identity_of(t) == identity
            and (int(t) in apart or comp.get(int(t)) not in anchored)]


# --------------------------------------------------------------------------- the change prompt's subject and answer
# A change prompt asks about ONE suspected change point `at` in one tracklet. Its subject is the tracklet that holds
# `at` NOW: the tracklet the id names (first .. last), or, after a cut that did not answer the question, the part of it
# that still contains `at` (a descendant through tracklets' ``cut:<parent>`` origins); the prompt is then re-formed on
# that part (its id spells the part's first and last detection). It is SETTLED when (in this order):
#   * nothing holds `at` any more as part of that tracklet (gone), or the part holding it starts AT `at` (a cut there:
#     the tracklet changes person at that point, said), or the part is in no person;
#   * "one person all the way" is in force on the part (one_object);
#   * a person's statement ON THE TRACKLET saw it on both sides of `at` (with the point in view): a cut, "one person all
#     the way", a membership statement (each side of one is ONE object), a range verdict (a painted stretch: its
#     covered detections) or "not a person" on the tracklet (its seen) - whichever was chosen, the person looked at the
#     point and said what is there. Plain verdicts on single images never count (they are about images, not the
#     tracklet); a statement whose warrant lies on one side of `at` only does not count;
#   * the question lost its substance: every detection on one side of `at` in the part is out of every identity
#     (flagged not a person / two people / unusable), so there is no "before" and "after" left to differ.
# Undo restores the state, so the same rule re-opens the prompt.
_SAID_KINDS = ("tracklet_cut", "one_object", "member", "verdict", "same", "different")


def _warrant(row: dict) -> np.ndarray:
    """The detections a tracklet-level human statement was made with (see above); empty for the others."""
    from .state import statement_dets
    p = row.get("payload") or {}
    k = row["kind"]
    if k == "tracklet_cut":
        d = list(p.get("seen") or []) + list(p.get("at") or [])
    elif k == "one_object":
        d = list(p.get("seen") or [])
    elif k == "member":
        d = list((p.get("a") or {}).get("seen") or []) + list((p.get("b") or {}).get("seen") or [])
    elif k in ("same", "different"):  # statements of the old path (imported): their two sides
        d = [x for side in ("a", "b") for x in (p.get(side) or []) if isinstance(x, int)]
    elif k == "verdict" and p.get("range"):
        return statement_dets(p)
    elif k == "verdict" and p.get("tracklets"):
        d = list(p.get("seen") or [])
    else:
        d = []
    return np.asarray(d, np.int64)


def _said_index(eng: Engine) -> dict:
    """{evidence id: warrant detections} of the tracklet-level human statements in force, and {tracklet now: [ids]}
    (memoised until the next operation)."""
    def build():
        st = eng.st
        by_eid, by_tl = {}, {}
        rows = [r for r in st.statements() if r["kind"] in _SAID_KINDS]
        with st.lock:
            n = st.n_det
            for r in rows:
                w = _warrant(r)
                w = w[(w >= 0) & (w < n)]
                if not len(w):
                    continue
                by_eid[int(r["id"])] = w
                for t in np.unique(st.tracklet_of[w]).tolist():
                    if t >= 0:
                        by_tl.setdefault(int(t), []).append(int(r["id"]))
        return {"eid": by_eid, "tl": by_tl}
    return eng._memoised("said", build)


def _descends(st: State, t: int, root: int) -> bool:
    """Is tracklet t the tracklet `root` or a part a cut made of it (``cut:<parent>`` origins)?"""
    for _ in range(64):
        if t == root:
            return True
        if not st.has_tracklet(t):
            return False
        origin = st.tracklet_summary(t).get("origin") or ""
        if not origin.startswith("cut:"):
            return False
        t = int(origin[4:])
    return False


def _change_subject(state: State, prompt_id: str, rest: str) -> tuple:
    """(tracklet holding `at` now, at) of a change prompt id, or (None, why) when nothing does (see above)."""
    try:
        first, last, at = _ints(rest)
    except ValueError:
        raise BadAnswer("prompt") from None
    st = state
    if not (0 <= min(first, last, at) and max(first, last, at) < st.n_det) or at == first:
        raise BadAnswer("prompt")
    with st.lock:
        root, tl = int(st.tracklet_of[first]), int(st.tracklet_of[at])
        if root < 0 or tl < 0 or not _descends(st, tl, root):
            return None, "prompt.settled.gone"
        d = st.dets_of(tl)
        if int(d[0]) == at:
            return None, "prompt.settled.cut_here"
        return tl, at


def _change_lineage(st: State, root: int, last: int) -> set:
    """The tracklets the asked tracklet (`root`, which ran to detection `last`) is made of now: `root` and every part
    a cut made of it."""
    d = st.dets_of(root)
    if int(d[-1]) == last:
        return {root}  # not cut since (a cut leaves the earlier part with the id)
    f = st.det["frame"]
    near = (st.det["cam"] == st.det["cam"][d[0]]) & (f >= f[d[0]]) & (f <= f[last])
    cand = np.unique(st.tracklet_of[near])
    return {int(t) for t in cand.tolist() if t >= 0 and _descends(st, int(t), root)}


def _change_settled(eng: Engine, tl: int, at: int, root: int | None = None, last: int | None = None) -> str:
    """Why the change prompt on tracklet tl (holding `at`; `root` and `last`: the tracklet the id names and its last
    detection) is settled, or ''."""
    st = eng.st
    said = _said_index(eng)
    with st.lock:
        if st.identity_of(tl) is None:
            return "prompt.settled.no_person"
        f = st.det["frame"]
        f_at = int(f[at])
        root = tl if root is None else root
        lineage = _change_lineage(st, root, int(st.dets_of(root)[-1]) if last is None else last)
        eids = sorted({e for t in lineage for e in said["tl"].get(t, ())})
        lin = np.asarray(sorted(lineage), np.int64)
        for e in eids:
            w = said["eid"][e]
            w = w[np.isin(st.tracklet_of[w], lin)]
            if len(w) and (f[w] < f_at).any() and (f[w] >= f_at).any():
                return "prompt.settled.answered"
        d = np.asarray(st.dets_of(tl), np.int64)
        later = f[d] >= f_at
        out = (st.flags[d] & OUT) != 0
        if out[~later].all() or out[later].all():
            return "prompt.settled.one_side_out"
    return ""


def _current(state: State, prompt_id: str, user, people=None) -> tuple[dict | None, str]:
    """(the prompt as the state describes it now, with only its open part, or None; why) - see the rule above.
    ``people``: for a compare, the identities the page showed (reference first)."""
    eng = Engine.of(state)
    kind, rest = _prompt_kind(prompt_id)
    key = _prompt_key(prompt_id)
    if kind == "compare":
        fall = _raised(eng, "falloff").get(key)
        sus = _raised(eng, "suspect").get(key)
        machine = any(r["anchors"].get("key") == key for r in eng._rows("falloff") + eng._rows("suspect"))
        if machine and fall is None and sus is None:
            return None, "prompt.settled.withdrawn"
        try:
            q = refresh_prompt(state, prompt_id, people, raw=True)
        except Stale:
            return None, "prompt.settled.gone"
        with state.lock:
            q = _undecided(eng, q, user)
        if not q["candidates"]:
            return None, "prompt.settled.decided"
        p = _compare_prompt(q)
        p["id"] = prompt_id
        if fall is not None:
            p["cause"] = fall.get("answer")
            p["sentence"] = {"code": "prompt.falloff", "values": {"identity": q["reference"]["identity"]}}
        elif sus is not None:
            ev = sus.get("evidence") or {}
            p["cause"], p["reason"] = ev.get("cause"), ev.get("reason")
            p["sentence"] = {"code": f"prompt.suspect.{ev.get('reason')}",
                             "values": {"identity": q["reference"]["identity"], **(ev.get("values") or {})}}
        return p, ""
    if kind == "person":
        try:
            q = eng.resolve("object:" + rest)
        except Stale:
            return None, "prompt.settled.gone"
        with state.lock:
            if state.identity_summary(q["identity"])["n_tracklets"] > 1:
                return None, "prompt.settled.joined"
        if _person_said(q["crops"], _fine_dets(state)):
            return None, "prompt.settled.person"
        from .edits import _one_object_tracklets
        if q["tracklet"] in _one_object_tracklets(state):  # "one person all the way" said of it: it is a person
            return None, "prompt.settled.one_person"
        return _person_prompt(q), ""
    if kind == "looks":  # open while the person still splits into looks a person has not answered
        try:
            return _resolve_looks(eng, prompt_id, rest, int(people[0]) if people else None), ""
        except Stale:
            return None, "prompt.settled.looks"
    if kind == "purity" and ";" in rest:  # same-time: open while the pair is in one person, measured, not accepted
        try:
            return _resolve_same_time(eng, prompt_id, rest, int(people[0]) if people else None), ""
        except Stale:
            return None, "prompt.settled.same_time"
    if kind == "purity":
        try:
            p = _resolve_purity(eng, prompt_id, rest, int(people[0]) if people else None)
        except Stale:
            return None, "prompt.settled.all_this" if people else "prompt.settled.gone"
        with state.lock:
            i = p["targets"]["identity"]
            open_ = _unvouched(state, i, p["targets"]["tracklets"])
            if not open_ or not set(state.tracklets_of(i)) - set(p["targets"]["tracklets"]):
                return None, "prompt.settled.all_this"  # said to be the person, or moved out (together: a person alone)
            if open_ != p["targets"]["tracklets"]:
                q = _purity_prompt(eng, p["targets"]["identity"], open_, p["targets"].get("similar"))
                q["id"] = prompt_id
                p = q
        return p, ""
    tl, at = _change_subject(state, prompt_id, rest)
    if tl is None:
        return None, at
    from .edits import _one_object_tracklets
    with state.lock:
        if state.identity_of(tl) is None:
            return None, "prompt.settled.no_person"
        if tl in _one_object_tracklets(state):
            return None, "prompt.settled.one_person"
        first, last, _ = _ints(rest)
        why = _change_settled(eng, tl, at, int(state.tracklet_of[first]), last)
        if why:
            return None, why
        p = _change_prompt(eng, tl, at, {"reasons": [], "score": 0.0})
    raised = state.derived.content_cache("questions.change_raised", config.TRACKLET_CACHE_KEPT)
    rank = raised.get(prompt_id) or raised.get(p["id"])
    if rank and rank.get("reasons"):  # the reasons it was raised with (resolve alone does not rank)
        from . import edits
        p["focus"]["reasons"] = edits.timed_reasons(rank["reasons"])
    return p, ""


def prompt_status(state: State, prompt_id: str, user, people=None, since: str | None = None) -> dict:
    """Is this prompt settled? ``{settled, why: i18n code | '', prompt: the prompt as the state describes it now (its
    open part only; the same id) | None}``. BadAnswer for something that is not a prompt id. ``since``: the prompt was
    opened from the set-aside list then (Work's review run): what this user had set aside before does not settle it,
    only what they set aside since (de2.aside)."""
    _VIEW.since = since
    try:
        p, why = _current(state, prompt_id, user, people)
    finally:
        _VIEW.since = None
    if p is not None and not (p["subject"]["tracklets"] or p["subject"]["candidates"]):
        p, why = None, "prompt.settled.gone"  # the invariant: an open prompt always names what it asks about
    return {"settled": p is None, "why": why, "prompt": p}


def prompt_unsure(state: State, prompt_id: str, user: str, candidates=None) -> list[int]:
    """"Not sure" about a prompt (all of it, or the compare candidates numbered in `candidates`): new asked rows,
    never evidence. Stale when the prompt is settled meanwhile; BadAnswer as resolve_prompt."""
    eng = Engine.of(state)
    try:
        p = resolve_prompt(state, prompt_id)  # the cards as the prompt named them (a reply may repeat one)
    except Stale:
        p, _ = _current(state, prompt_id, user)  # formed again after an edit inside it
        if p is None:
            raise
    ids = []
    with state.lock:
        if p["kind"] == "compare":
            ref = p["targets"]["seen"]
            wanted = None if candidates is None else {int(n) for n in candidates}
            for c in p["targets"]["candidates"]:
                if wanted is None or c["n"] in wanted:
                    ids += _new_rows(eng, "same.pair", {"a": ref, "b": c["seen"]}, "unsure", user,
                                     evidence={"judged": "b"})  # the candidate (de2.aside: what a return watches)
            if wanted is not None and not ids:
                raise BadAnswer("candidates")
        if candidates is None:
            for pid in dict.fromkeys([prompt_id, p["id"]]):  # a change prompt re-formed on a part: both ids
                ids += _new_rows(eng, _PROMPT_SHAPE[p["kind"]], _prompt_anchors(pid), "unsure", user)
    return ids


def prompt_skip(state: State, prompt_id: str, user: str) -> list[int]:
    """Set a prompt aside for this user (new asked rows; a compare's reference stops being sticky). A prompt settled
    meanwhile is set aside all the same (nothing to undo: skipping states nothing)."""
    eng = Engine.of(state)
    _prompt_kind(prompt_id)
    try:  # the cards as the prompt named them, as prompt_unsure (a prompt opened again from the set-aside list is
        p = resolve_prompt(state, prompt_id)  # already set aside for this user: _current alone would find it settled)
    except Stale:
        p, _ = _current(state, prompt_id, user)
    ids = []
    with state.lock:
        if p is None:
            return _new_rows(eng, _PROMPT_SHAPE[_prompt_kind(prompt_id)[0]], _prompt_anchors(prompt_id), "skipped", user)
        if p["kind"] == "compare":
            for c in p["targets"]["candidates"]:
                ids += _new_rows(eng, "same.pair", {"a": p["targets"]["seen"], "b": c["seen"]}, "skipped", user,
                                 evidence={"judged": "b"})
            eng._sticky.pop(user, None)
        for pid in dict.fromkeys([prompt_id, p["id"]]):  # a change prompt re-formed on a part: both ids
            ids += _new_rows(eng, _PROMPT_SHAPE[p["kind"]], _prompt_anchors(pid), "skipped", user)
    return ids


def record_unsure(state: State, user: str, prompt_id: str | None, request: dict) -> list[int]:
    """A not-sure request of the edit tools (de2.edits): with another identity a ``same.pair`` row (the pair is not
    offered to this user again), else the whole prompt (when one is named) or an ``edit.unsure`` row."""
    eng = Engine.of(state)
    other = request.get("other") or {}
    with state.lock:
        if other.get("seen") and request.get("seen"):
            return _new_rows(eng, "same.pair", {"a": list(request["seen"]), "b": list(other["seen"])}, "unsure",
                             user, evidence={"judged": "a"})  # the card judged; `other` is the reference
    if prompt_id:
        try:
            return prompt_unsure(state, prompt_id, user)
        except (Stale, BadAnswer, KeyError):
            pass
    with state.lock:
        return _new_rows(eng, "edit.unsure", {"level": request["level"], "targets": list(request["targets"]),
                                              "seen": list(request.get("seen") or [])}, "unsure", user)


def answer_undone(state: State, answer_id: int) -> None:
    """The answer was undone: the fall-off prompts it raised are withdrawn (a NEW row ``withdrawn``). Nothing else:
    a prompt the answer had settled is open again because its question is open again in the state."""
    eng = Engine.of(state)
    with state.lock:
        for r in eng._rows("falloff", ("raised",)):  # the prompts it raised go with it
            if r.get("answer") == int(answer_id):
                _new_rows(eng, "falloff", r["anchors"], "withdrawn", r["by"], answer=int(answer_id),
                          evidence={"answer": int(answer_id), "withdrawn": True})
