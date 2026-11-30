"""When is an identity, and a recording, finished? (owner, 2026-11-24; ported from the old ``tasks/done.py``.)

An identity is **done** when it is

``complete``  nothing is missing: no undecided candidate that could be the same object (the candidates the questions
              would offer, ``questions.Engine.candidates``: unattached tracklets whose best attach is this identity and
              ``propose.links`` with ``p >= config.DONE_MIN_P``; a candidate answered "not sure" stays undecided).
              (Edits never leave a statement in conflict: a contradiction is settled in the preview, 12.2.)
              *Estimate*: n_clear / (n_clear + sum over undecided candidates of p x their clear detections).
``pure``      nothing in it is something else: no open question about the inside of its tracklets (a cut asked for)
              and no suspicion (two of its tracklets in one camera at the same
              instants that are not double detections and stand apart: the ``seen_apart`` view test inside it).
              *Estimate*: the share of its clear detections that no such question or suspicion is about.
``covered``   its timeline (its tracks, ``State.tracks_of``) has no gap longer than ``config.DONE_GAP_S``: no gap has a
              known reason yet, so every long gap is open. *Estimate*: the share of its span outside open gaps.
``whole``     it is seen from the recording's first instant to its last (within ``DONE_GAP_S``). Someone who leaves and
              comes back looking different is two identities to every check above, and nothing tells automatically:
              an identity seen only part of the recording is at most **settled within its time** (all but ``whole``),
              never done for its whole range. *Estimate*: its span over the recording's.

``status``: ``done`` | ``settled_in_span`` | ``open``; ``estimate`` = complete x pure x covered. ``ranges`` tells along
its timeline which stretches are settled, open (with the reasons) or a gap. Over a recording: how many identities
(with >= ``config.DONE_MIN_CLEAR`` clear detections) are done / settled within their time, the share of clear
detections in them and the clear-weighted mean estimate. Nothing here decides a label, asks anything or writes.

API: ``of_identity(state, identity, wait=True) -> dict`` (any identity), ``assess(state, min_clear=DONE_MIN_CLEAR) ->
{summary, identities: {id: dict}}``, ``lanes(state)`` (compact per identity, for the People page). The per-identity geometry
(the suspicion test) is cached and invalidated through ``State.subscribe``; candidates come from the questions'
engine, whose own caches follow the state; the ``asked`` memory is read fresh on every call.

Candidates are the one recording-wide input: ranking them from nothing is the questions' warm-up (the attach of every
lone tracklet, the proposers' index: minutes on a natively grouped recording of 25,000 tracklets). The blocking calls
(the CLI, publish) rank whatever is missing; a page calls ``of_identity(wait=False)``, which never does: it takes the
engine's candidates as known and says ``pending`` until they are settled (see ``questions.Engine.candidates_known``).
Invalidation: every per-identity entry here is dropped for each identity an operation names (its changes, and the
identities its statements' detections are in now), everything on a reset; a page's candidates are not cached here at
all - the engine marks what an edit made stale and its refill ranks it again, and ``pending`` says so meanwhile.
"""
from __future__ import annotations

import threading
import weakref

import numpy as np

from . import config
from .state import OUT, State

CHECKS = ("complete", "pure", "covered", "whole")


# --------------------------------------------------------------------------- seams (tests replace these)
def _candidates(st: State, identity: int) -> list[dict]:
    """Undecided candidates of `identity` as the questions would offer them (best first), computed now: whatever the
    questions' engine has not ranked yet is ranked here (on a fresh process: the attach of every lone tracklet and the
    proposers' index - minutes on a large recording)."""
    from .questions import Engine
    with st.lock:
        return Engine.of(st).candidates(identity, None)


def _known_candidates(st: State, identity: int) -> tuple[list[dict], bool]:
    """The same candidates as far as the questions' engine knows them now, never waiting for its warm-up or refill:
    (candidates, settled) - see ``questions.Engine.candidates_known``. Called without the State's lock."""
    from .questions import Engine
    return Engine.of(st).candidates_known(identity, None)


def _geometry(st: State):
    from .geometry3d import Geometry
    with st.lock:
        return Geometry.maybe(st)


def _reasons_unsure(st: State) -> set:
    """{(identity a, identity b)} a person set aside as "not sure" in a same question (any user)."""
    out = set()
    for r in st.asked_get(shape="same.pair"):
        if r["state"] not in ("unsure", "skipped") or not isinstance(r["anchors"], dict):
            continue
        ia = {_ident(st, d) for d in r["anchors"].get("a", [])} - {None}
        ib = {_ident(st, d) for d in r["anchors"].get("b", [])} - {None}
        out |= {(x, y) for x in ia for y in ib} | {(y, x) for x in ia for y in ib}
    return out


def _ident(st: State, det: int) -> int | None:
    det = int(det)
    if not 0 <= det < st.n_det:
        return None
    tl = int(st.tracklet_of[det])
    if tl < 0 or st.flags[det] & OUT:
        return None
    return st.identity_of(tl)


def _outcome_dets(st: State, evidence_id: int) -> list[int]:
    """The detections an operation's statements name: every row of an answer (State.commit: the seen detections of
    its membership statements, verdicts, cuts) or the one row of an old operation (its sides, at, machine edges)."""
    from .edits import seen_of
    rows = [st._row_to_evidence(r) for r in st._conn.execute(
        "SELECT * FROM evidence WHERE id=? OR answer=? ORDER BY id", (int(evidence_id), int(evidence_id)))]
    dets: list = []
    for row in rows:
        p = row.get("payload") or {}
        dets += seen_of(row)
        if row["kind"] == "verdict":
            dets += list(p.get("dets") or [])[:10000]
        dets += [x for e in (p.get("edges") or [])[:10000] if isinstance(e, (list, tuple)) for x in e[:2]]
    return [int(d) for d in dict.fromkeys(dets)]


# --------------------------------------------------------------------------- per-state cache
class _Cache:
    """Per identity: the suspicions inside it (geometry); dropped for the identities each operation touches."""

    _by_state: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
    _lock_of = threading.Lock()

    def __init__(self, st: State):
        self.st = st
        self._lock = threading.Lock()
        self.suspicions: dict[int, list] = {}
        self.static: dict[int, dict] = {}       # identity -> its own timeline (tracks, tracklet pieces, n_clear)
        self.candidates: dict[int, list] = {}   # identity -> undecided candidates (questions' engine)
        self.span: tuple | None = None
        self._unsubscribe = st.subscribe(self._on_outcome)

    @classmethod
    def of(cls, st: State) -> "_Cache":
        with cls._lock_of:
            c = cls._by_state.get(st)
            if c is None:
                c = cls._by_state[st] = cls(st)
            return c

    def _on_outcome(self, outcome) -> None:
        ch = outcome.changes or {}
        touched = set(ch.get("identities", ())) | {int(i) for i, _, _ in ch.get("ranges", ())}
        touched |= {int(x) for pair in ch.get("merged", ()) + ch.get("split", ()) for x in pair}
        if outcome.evidence_id and outcome.status != "reset":
            # statements that change no identity (a "different" between two people, a noop) still decide candidates:
            # the identities their detections are in now
            st = self.st
            with st.lock:
                touched |= {i for i in (_ident(st, d) for d in _outcome_dets(st, outcome.evidence_id))
                            if i is not None}
        with self._lock:
            if outcome.status == "reset" or ch.get("detections") or ch.get("reset"):
                self.suspicions.clear(), self.static.clear(), self.candidates.clear()
                self.span = None
                return
            for i in touched:
                self.suspicions.pop(int(i), None)
                self.static.pop(int(i), None)
                self.candidates.pop(int(i), None)
            # an identity whose candidates changed (the questions' engine marks its links the same way)
            for i in [i for i, cs in self.candidates.items() if any(int(c["identity"]) in touched for c in cs)]:
                self.candidates.pop(i, None)

    def recording_span(self) -> tuple[int, int]:
        """(first, last) sync instant of the recording's detections (fixed for a workspace)."""
        if self.span is None:
            t = self.st.det["t"]
            ok = t[t >= 0]
            self.span = (int(ok.min()), int(ok.max())) if len(ok) else (0, 0)
        return self.span


# --------------------------------------------------------------------------- open questions, read fresh
def _open_questions(st: State) -> tuple[dict, dict, dict]:
    """identity -> questions about who it is; identity -> questions about its inside; tracklet -> issue kinds."""
    who: dict[int, list] = {}
    inside: dict[int, list] = {}
    issues: dict[int, set] = {}
    for r in st.asked_get(shape="cut.request", state="open"):
        hint = ((r["anchors"] or {}).get("dets") or [None])[0] if isinstance(r["anchors"], dict) else None
        if hint is None:
            continue
        i = _ident(st, hint)
        tl = int(st.tracklet_of[int(hint)]) if 0 <= int(hint) < st.n_det else -1
        if i is not None:
            inside.setdefault(i, []).append({"shape": "cut", "asked": int(r["id"]), "tracklet": tl})
        if tl >= 0:
            issues.setdefault(tl, set()).add("cut_asked")
    return who, inside, issues


# --------------------------------------------------------------------------- suspicions (geometry, cached)
def _suspicions(st: State, identity: int) -> list[dict]:
    """Pairs of the identity's tracklets in one camera that show two objects at the same instants (the view test of
    ``Geometry.seen_apart``, inside one identity)."""
    cache = _Cache.of(st)
    with cache._lock:
        held = cache.suspicions.get(identity)
    if held is not None:
        return held
    out: list[dict] = []
    g = _geometry(st)
    if g is not None:
        with st.lock:
            members = st.tracklets_of(identity)
            by_cam: dict[str, list] = {}
            for tl in members:
                s = st.tracklet_summary(tl)
                if s["t0"] >= 0:
                    by_cam.setdefault(s["camera"], []).append(s)
            t_all, flags = st.det["t"], st.flags
            for camera, rows in by_cam.items():
                rows.sort(key=lambda s: s["t0"])
                for i, a in enumerate(rows):
                    for b in rows[i + 1:]:
                        if b["t0"] > a["t1"]:
                            break
                        if min(a["t1"], b["t1"]) - b["t0"] + 1 < config.APART_MIN_INSTANTS:
                            continue
                        da, db = (np.asarray(st.dets_of(x["id"]), np.int64) for x in (a, b))
                        da = da[(flags[da] & OUT) == 0]
                        db = db[(flags[db] & OUT) == 0]
                        _, ia, ib = np.intersect1d(t_all[da], t_all[db], return_indices=True)
                        keep = t_all[da][ia] >= 0
                        x, y = da[ia][keep], db[ib][keep]
                        if len(x) < config.APART_MIN_INSTANTS:
                            continue
                        double, gap = g.view_gap(x, y)
                        n = int((~double).sum())
                        if n >= config.APART_MIN_INSTANTS and float(np.median(gap[~double])) > config.VIEW_APART_HEIGHTS:
                            out.append({"kind": "two_poses_inside", "camera": camera, "tracklets": [a["id"], b["id"]],
                                        "instants": n, "example": [int(x[~double][0]), int(y[~double][0])]})
    with cache._lock:
        cache.suspicions[identity] = out
    return out


# --------------------------------------------------------------------------- the checks
def _seconds(t: float) -> float:
    return round(float(t) / config.SYNC_HZ, 1)


def _ranges(pieces: list[tuple], gap: float) -> tuple[list[dict], list[dict]]:
    """Along a timeline of pieces (first, last, reasons open): stretches ``settled`` (no reason), ``open`` (with its
    reasons) or ``gap`` (untracked, longer than `gap` instants; a shorter one is a brief miss and joins its
    neighbours). Overlapping pieces: the instant takes every reason. Returns the stretches and the settled ones, in
    seconds (old tasks/done._ranges, as one sorted sweep over the pieces' ends)."""
    if not pieces:
        return [], []
    events: dict[int, list] = {}
    for first, last, why in pieces:
        events.setdefault(first, []).append((1, why))
        events.setdefault(last + 1, []).append((-1, why))
    active, reasons = 0, {}
    runs: list[list] = []
    cuts = sorted(events)
    for a, b in zip(cuts, cuts[1:]):
        for sign, why in events[a]:
            active += sign
            for w in why:
                reasons[w] = reasons.get(w, 0) + sign
        key = tuple(sorted(w for w, n in reasons.items() if n > 0)) if active > 0 else None
        if runs and runs[-1][2] == key:
            runs[-1][1] = b - 1
        else:
            runs.append([a, b - 1, key])
    out: list[dict] = []
    for first, last, key in runs:
        if key is None:
            if last - first + 1 > gap:
                out.append({"from": first, "to": last, "state": "gap", "why": []})
            continue
        state = "open" if key else "settled"
        if out and out[-1]["state"] == state and tuple(out[-1]["why"]) == key:
            out[-1]["to"] = last
        else:
            out.append({"from": first, "to": last, "state": state, "why": list(key)})

    def seconds(item):
        return {"from_s": _seconds(item["from"]), "to_s": _seconds(item["to"] + 1),
                "seconds": _seconds(item["to"] - item["from"] + 1)}
    return ([{**seconds(x), "state": x["state"], "why": x["why"]} for x in out],
            [seconds(x) for x in out if x["state"] == "settled"])


def _static(st: State, identity: int) -> dict:
    """What depends on the identity's own members only (cached; dropped when an operation touches it)."""
    cache = _Cache.of(st)
    with cache._lock:
        held = cache.static.get(identity)
    if held is not None:
        return held
    members = st.tracklets_of(identity)
    summaries = {t: st.tracklet_summary(t) for t in members}
    out = {"members": members, "clear_of": {t: s["n_clear"] for t, s in summaries.items()},
           "pieces": [(t, int(s["t0"]), int(s["t1"])) for t, s in summaries.items() if s["t0"] >= 0],
           "spans": [(tr["t0"], tr["t1"]) for tr in st.tracks_of(identity)]}
    with cache._lock:
        cache.static[identity] = out
    return out


def _cached_candidates(st: State, identity: int) -> list[dict]:
    cache = _Cache.of(st)
    with cache._lock:
        held = cache.candidates.get(identity)
    if held is not None:
        return held
    out = [dict(c) for c in _candidates(st, identity)]
    with cache._lock:
        cache.candidates[identity] = out
    return out


def _entry(st: State, identity: int, who: dict, inside: dict, issues: dict, unsure: set, ranges: bool = True,
           candidates: list | None = None) -> dict:
    """``candidates``: the identity's undecided candidates when the caller has them (of_identity without waiting);
    None = computed now (cached per identity)."""
    summary = st.identity_summary(identity)
    head = int(summary["n_clear"])
    gap = config.DONE_GAP_S * config.SYNC_HZ
    rec_first, rec_last = _Cache.of(st).recording_span()
    static = _static(st, identity)
    checks: dict[str, dict] = {}

    # complete
    undecided, missing = [], 0.0
    for c in (_cached_candidates(st, identity) if candidates is None else candidates):
        p = float(c.get("p") or 0.0)
        if p < config.DONE_MIN_P or int(c["identity"]) == identity:
            continue
        n = int(c.get("n_clear") or 0)
        missing += p * n
        undecided.append({"identity": int(c["identity"]), "kind": c.get("kind"), "tracklet": c.get("tracklet"),
                          "p": round(p, 3), "n_clear": n, "left_unsure": (identity, int(c["identity"])) in unsure})
    undecided.sort(key=lambda x: -x["p"])
    questions = who.get(identity, [])
    checks["complete"] = {"ok": not undecided and not questions,
                          "estimate": round(head / (head + missing), 4) if head + missing > 0 else 1.0,
                          "undecided": len(undecided), "likeliest": undecided[:config.DONE_SHOWN],
                          "expected_missing_clear": int(round(missing)), "questions": questions}

    # pure
    members, clear_of = static["members"], static["clear_of"]
    suspected = _suspicions(st, identity)
    inner = inside.get(identity, [])
    named = {q["tracklet"] for q in inner if q.get("tracklet") is not None and q.get("tracklet", -1) >= 0}
    named |= {x for s in suspected for x in s["tracklets"]}
    stake = sum(clear_of[t] for t in named if t in clear_of)
    if inner and not named:  # a question whose tracklet is not known any more: the whole identity is in doubt
        stake = head
    stake = min(stake, head)
    checks["pure"] = {"ok": not inner and not suspected, "estimate": round(1.0 - stake / head, 4) if head else 1.0,
                      "questions": inner, "suspicions": suspected}

    # covered
    spans = static["spans"]
    if spans:
        first, last = spans[0][0], max(b for _, b in spans)
        span = last - first + 1
        tracked = sum(b - a + 1 for a, b in spans)
        gaps = [{"from_s": _seconds(a_end + 1), "to_s": _seconds(b_start), "seconds": _seconds(b_start - a_end - 1),
                 "reason": None}
                for (_, a_end), (b_start, _) in zip(spans, spans[1:]) if b_start - a_end - 1 > gap]
        open_instants = sum(round(x["seconds"] * config.SYNC_HZ) for x in gaps)
        checks["covered"] = {"ok": not gaps, "estimate": round(1.0 - open_instants / span, 4),
                             "tracked_share": round(tracked / span, 4), "gaps": gaps,
                             "first_s": _seconds(first), "last_s": _seconds(last + 1)}
        rec_span = rec_last - rec_first + 1
        checks["whole"] = {"ok": first - rec_first <= gap and rec_last - last <= gap,
                           "estimate": round(span / rec_span, 4) if rec_span > 0 else 0.0,
                           "first_s": _seconds(first), "last_s": _seconds(last + 1),
                           "recording_s": _seconds(rec_last + 1)}
    else:  # no detection on the timeline: nothing measured to be covered
        checks["covered"] = {"ok": False, "estimate": 0.0, "tracked_share": 0.0, "gaps": [], "first_s": None,
                             "last_s": None}
        checks["whole"] = {"ok": False, "estimate": 0.0, "first_s": None, "last_s": None,
                           "recording_s": _seconds(rec_last + 1)}

    done = all(checks[k]["ok"] for k in CHECKS)
    in_span = all(checks[k]["ok"] for k in CHECKS if k != "whole")
    estimate = float(np.prod([checks[k]["estimate"] for k in ("complete", "pure", "covered")]))
    entry = {"identity": int(identity), "cls": summary["cls"], "label": summary["label"], "n_clear": head,
             "status": "done" if done else "settled_in_span" if in_span else "open", "done": done,
             "settled_in_span": in_span and not done, "estimate": round(estimate, 4), "checks": checks}
    if ranges:  # along its timeline
        suspect = {x for s in suspected for x in s["tracklets"]}
        pieces = [(t0, t1, sorted(set(issues.get(t, ())) | ({"two_poses_inside"} if t in suspect else set())))
                  for t, t0, t1 in static["pieces"]]
        entry["ranges"], entry["settled"] = _ranges(pieces, gap)
    return entry


def _context(st: State) -> tuple:
    who, inside, issues = _open_questions(st)
    return who, inside, issues, _reasons_unsure(st)


def of_identity(state: State, identity: int, wait: bool = True) -> dict:
    """The checks of one identity (KeyError when it does not exist).

    ``wait=False`` (a page: it must answer at once): the candidates are taken as the questions' engine knows them now
    (``_known_candidates``), never ranked here - before this, a Person page on a large recording ran the engine's
    whole warm-up inside the request, under the State's lock. The entry then carries ``pending: True`` while the
    engine still has something to rank that the candidates depend on (its warm-up, or the refill after an edit); ask
    again. Every other check is computed from the state as it is now. A settled entry is exactly the ``wait=True``
    one."""
    identity = int(identity)
    if wait:
        with state.lock:
            state.identity_summary(identity)
            return _entry(state, identity, *_context(state))
    with state.lock:
        state.identity_summary(identity)
    cands, settled = _known_candidates(state, identity)  # without the State's lock (it ranks one identity at most)
    with state.lock:
        state.identity_summary(identity)
        entry = _entry(state, identity, *_context(state), candidates=[dict(c) for c in cands])
    entry["pending"] = not settled
    return entry


def assess(state: State, min_clear: int | None = None, ranges: bool = True) -> dict:
    """Every identity with >= min_clear clear detections, checked, and the recording's numbers (ranges: also each
    identity's stretches along its timeline)."""
    min_clear = config.DONE_MIN_CLEAR if min_clear is None else int(min_clear)
    with state.lock:
        ctx = _context(state)
        rows = state.identities()
    entries: dict[int, dict] = {}
    small_n = small_clear = 0
    for r in rows:
        if r["n_clear"] < min_clear:
            small_n += 1
            small_clear += int(r["n_clear"])
            continue
        with state.lock:  # one identity at a time: statements are not held up for long
            try:
                entries[int(r["id"])] = _entry(state, int(r["id"]), *ctx, ranges=ranges)
            except KeyError:  # merged away meanwhile
                continue
    total = sum(e["n_clear"] for e in entries.values())

    def share(pred) -> float:
        return round(sum(e["n_clear"] for e in entries.values() if pred(e)) / total, 4) if total else 0.0

    det = state.det
    clear_all = int((det["clear"] & (state.tracklet_of >= 0) & ((state.flags & OUT) == 0)).sum())
    first, last = _Cache.of(state).recording_span()
    summary = {"min_clear": min_clear, "assessed": len(entries),
               "done": sum(1 for e in entries.values() if e["status"] == "done"),
               "settled_in_span": sum(1 for e in entries.values() if e["status"] == "settled_in_span"),
               "open": sum(1 for e in entries.values() if e["status"] == "open"),
               "clear_assessed": total, "clear_total": clear_all,
               "done_share": share(lambda e: e["status"] == "done"),
               "settled_in_span_share": share(lambda e: e["status"] == "settled_in_span"),
               "estimated_share": round(sum(e["n_clear"] * e["estimate"] for e in entries.values()) / total, 4)
               if total else 0.0,
               "by_check": {k: share(lambda e, k=k: e["checks"][k]["ok"]) for k in CHECKS},
               "small": {"identities": small_n, "clear": small_clear},
               "recording_s": _seconds(last + 1),
               "gap_s": config.DONE_GAP_S, "min_p": config.DONE_MIN_P}
    return {"summary": summary, "identities": entries}


def lane(entry: dict) -> dict:
    """What the People page shows per lane."""
    c = entry["checks"]
    return {"status": entry["status"], "estimate": entry["estimate"],
            "open": {"undecided": c["complete"]["undecided"], "who": len(c["complete"]["questions"]),
                     "inside": len(c["pure"]["questions"]) + len(c["pure"]["suspicions"]),
                     "gaps": len(c["covered"]["gaps"])},
            "whole": c["whole"]["ok"]}


def lanes(state: State, min_clear: int | None = None) -> dict:
    """{summary, lanes: {identity: lane}}."""
    a = assess(state, min_clear, ranges=False)
    return {"summary": a["summary"], "lanes": {i: lane(e) for i, e in a["identities"].items()}}
