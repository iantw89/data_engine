"""What is left for an identity: the open items the machine can list about it (owner, 2026-12-08: "Remove the done
badge, we don't really know when something is done. That's for a human to decide").

Nothing here says that a person, or a recording, is done, finished or complete: the machine reads only some kinds of
evidence (the candidates the questions would offer, open cut requests, same-time pairs, the timeline's gaps), so an
empty list is not a verdict. Each check is named after the property it looks for evidence against; ``ok`` means only
that nothing of that kind is listed.

``complete``  undecided candidates that could be the same object (the candidates the questions would offer,
              ``questions.Engine.candidates``: unattached tracklets whose best attach is this identity and
              ``propose.links`` with ``p >= config.DONE_MIN_P``; a candidate answered "not sure" stays undecided), and
              the pairs a manager marked "can't tell" (listed, not undecided).
``pure``      open questions about the inside of its tracklets (a cut asked for) and suspicions (two of its tracklets
              in one camera at the same instants that stand apart: the same-time rule's measurement).
``covered``   gaps in its timeline (its tracks, ``State.tracks_of``) longer than ``config.DONE_GAP_S``.

``seen``: the identity's first and last instant against the recording's (a measurement). ``open``: something is listed
under one of the checks - what the publish gate asks a publisher to acknowledge for a person of interest. Over a recording: how many identities (with >= ``config.DONE_MIN_CLEAR`` clear detections) have something listed. Nothing here decides a
label, asks anything or writes.

API: ``of_identity(state, identity, wait=True) -> dict`` (any identity), ``assess(state, min_clear=DONE_MIN_CLEAR) ->
{summary, identities: {id: dict}}``, ``lanes(state)`` (compact per identity, for the People page). The per-identity geometry
(the suspicion test) is cached and invalidated through ``State.subscribe``; candidates come from the questions'
engine, whose own caches follow the state; the ``asked`` memory is read fresh on every call.

Candidates are the one recording-wide input: ranking them from nothing is the questions' warm-up (the attach of every
lone tracklet, the proposers' index: minutes on a natively grouped recording of 25,000 tracklets). The blocking calls
(the CLI, publish) rank whatever is missing; a page calls ``of_identity(wait=False)``, which never does: it takes the
engine's candidates as known and says ``pending`` until they are settled (see ``questions.Engine.candidates_known``).
Kept: the per-identity suspicions and timeline in the State's registry (de2.derived), valid while the identity is not in
``State.changed_since`` (what the State recorded as changed in memory); candidates are not kept here at all - the
engine's entries are exact or stale, its refill asks again, and ``pending`` says so meanwhile.
"""
from __future__ import annotations

from . import config
from .state import OUT, State

CHECKS = ("complete", "pure", "covered")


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
    """{(identity a, identity b)} somebody set aside ("not sure" or skipped) in a same question and that is not back
    for them (de2.aside: the one reading of those rows)."""
    from . import aside
    from .questions import Engine
    return aside.set_aside_pairs(Engine.of(st))


def _cant_tell(st: State) -> dict:
    """{(a, b): {by, ts}} the pairs a manager marked "can't tell" (de2.aside): not undecided, listed under Complete."""
    from . import aside
    from .questions import Engine
    return aside.cant_tell_pairs(Engine.of(st))


def _ident(st: State, det: int) -> int | None:
    det = int(det)
    if not 0 <= det < st.n_det:
        return None
    tl = int(st.tracklet_of[det])
    if tl < 0 or st.flags[det] & OUT:
        return None
    return st.identity_of(tl)


# --------------------------------------------------------------------------- kept per identity (de2.derived)
def _kept(st: State, name: str):
    """The registry's per-identity cache `name`: a value is kept while its identity is not in State.changed_since."""
    return st.derived.identity_cache(name, config.IDENTITY_CACHE_KEPT)


def recording_span(st: State) -> tuple[int, int]:
    """(first, last) sync instant of the recording's detections (kept per detection table)."""
    cache = st.derived.content_cache("done.span", 4)
    key = st.det_epoch()
    span = cache.get(key)
    if span is None:
        t = st.det["t"]
        ok = t[t >= 0]
        span = (int(ok.min()), int(ok.max())) if len(ok) else (0, 0)
        cache.put(key, span)
    return span


# --------------------------------------------------------------------------- open questions, read fresh
def _open_questions(st: State) -> tuple[dict, dict, dict]:
    """identity -> questions about who it is; identity -> questions about its inside."""
    who: dict[int, list] = {}
    inside: dict[int, list] = {}
    for r in st.asked_get(shape="cut.request", state="open"):
        hint = ((r["anchors"] or {}).get("dets") or [None])[0] if isinstance(r["anchors"], dict) else None
        if hint is None:
            continue
        i = _ident(st, hint)
        tl = int(st.tracklet_of[int(hint)]) if 0 <= int(hint) < st.n_det else -1
        if i is not None:
            inside.setdefault(i, []).append({"shape": "cut", "asked": int(r["id"]), "tracklet": tl})
    return who, inside


# --------------------------------------------------------------------------- suspicions (geometry, cached)
def _suspicions(st: State, identity: int) -> list[dict]:
    """Pairs of the identity's tracklets in one camera that show two objects at the same instants (the same-time rule's
    measurement, ``sametime.conflicts``: ONE source with the rule, the prompts and the checks), less those an answer in
    force accepted crossing (docs/REDESIGN.md 14: "it stands" settles pure for that conflict). Strongest first."""
    from . import sametime
    if _geometry(st) is None:
        return []
    return [{"kind": "two_poses_inside", "camera": p["camera"], "tracklets": list(p["tracklets"]),
             "instants": p["instants"], "example": list(p["example"]), "t": p["t"]}
            for p in sametime.open_pairs(st, identity)]


# --------------------------------------------------------------------------- the checks
def _seconds(t: float) -> float:
    return round(float(t) / config.SYNC_HZ, 1)


def _static(st: State, identity: int) -> dict:
    """What depends on the identity's own members only (cached; dropped when an operation touches it)."""
    cache = _kept(st, "done.static")
    held = cache.get(identity)
    if held is not None:
        return held
    epoch = st.epoch()
    out = {"spans": [(tr["t0"], tr["t1"]) for tr in st.tracks_of(identity)]}
    cache.put(identity, out, epoch)
    return out


def _entry(st: State, identity: int, who: dict, inside: dict, unsure: set, candidates: list | None = None) -> dict:
    """``candidates``: the identity's undecided candidates when the caller has them (of_identity without waiting);
    None = computed now (cached per identity)."""
    summary = st.identity_summary(identity)
    head = int(summary["n_clear"])
    gap = config.DONE_GAP_S * config.SYNC_HZ
    _rec_first, rec_last = recording_span(st)
    static = _static(st, identity)
    checks: dict[str, dict] = {}

    # complete
    undecided = []
    for c in ([dict(c) for c in _candidates(st, identity)] if candidates is None else candidates):
        p = float(c.get("p") or 0.0)
        if p < config.DONE_MIN_P or int(c["identity"]) == identity:
            continue
        n = int(c.get("n_clear") or 0)
        undecided.append({"identity": int(c["identity"]), "kind": c.get("kind"), "tracklet": c.get("tracklet"),
                          "p": round(p, 3), "n_clear": n, "left_unsure": (identity, int(c["identity"])) in unsure})
    undecided.sort(key=lambda x: -x["p"])
    cant = sorted(({"identity": int(b), **v} for (a, b), v in _cant_tell(st).items() if a == identity),
                  key=lambda x: x["identity"])
    questions = who.get(identity, [])
    checks["complete"] = {"ok": not undecided and not questions,
                          "undecided": len(undecided), "likeliest": undecided[:config.DONE_SHOWN],
                          "questions": questions,
                          "cant_tell": cant}

    # pure
    suspected = _suspicions(st, identity)
    inner = inside.get(identity, [])
    checks["pure"] = {"ok": not inner and not suspected, "questions": inner, "suspicions": suspected}

    # covered; seen (a measurement: first and last instant against the recording's)
    spans = static["spans"]
    if spans:
        first, last = spans[0][0], max(b for _, b in spans)
        span = last - first + 1
        tracked = sum(b - a + 1 for a, b in spans)
        gaps = [{"from_s": _seconds(a_end + 1), "to_s": _seconds(b_start), "seconds": _seconds(b_start - a_end - 1)}
                for (_, a_end), (b_start, _) in zip(spans, spans[1:]) if b_start - a_end - 1 > gap]
        checks["covered"] = {"ok": not gaps, "tracked_share": round(tracked / span, 4), "gaps": gaps,
                             "gap_s": config.DONE_GAP_S}
        seen = {"first_s": _seconds(first), "last_s": _seconds(last + 1), "recording_s": _seconds(rec_last + 1)}
    else:  # no detection on the timeline: nothing measured
        checks["covered"] = {"ok": False, "tracked_share": 0.0, "gaps": [], "gap_s": config.DONE_GAP_S}
        seen = {"first_s": None, "last_s": None, "recording_s": _seconds(rec_last + 1)}

    entry = {"identity": int(identity), "cls": summary["cls"], "label": summary["label"], "n_clear": head,
             "open": not all(checks[k]["ok"] for k in CHECKS), "checks": checks, "seen": seen}
    return entry


def _context(st: State) -> tuple:
    who, inside = _open_questions(st)
    return who, inside, _reasons_unsure(st)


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
        e0 = state.epoch()
    cands, settled = _known_candidates(state, identity)  # without the State's lock (it ranks one identity at most)
    with state.lock:
        state.identity_summary(identity)
        entry = _entry(state, identity, *_context(state), candidates=[dict(c) for c in cands])
        # settled only when the candidates and every other check describe one state: nothing committed since before
        # the candidates were asked for
        settled = settled and state.epoch() == e0
    # between an answer and the same-time pass that follows it (docs/REDESIGN.md 14): machine links still hold a pair
    # the pass is about to cut - never "pure" nor settled meanwhile
    if entry["checks"]["pure"]["suspicions"]:
        from . import sametime
        try:
            cutting = sametime.status(state, identity, cut=False)["status"] == "cut"
        except KeyError:
            cutting = False
        if cutting:
            entry["checks"]["pure"]["pending"] = True
            settled = False
    entry["pending"] = not settled
    return entry


def assess(state: State, min_clear: int | None = None) -> dict:
    """Every identity with >= min_clear clear detections, checked, and the recording's counts: how many were checked
    and how many have something listed (``open``)."""
    min_clear = config.DONE_MIN_CLEAR if min_clear is None else int(min_clear)
    with state.lock:
        ctx = _context(state)
        rows = state.identities()
    entries: dict[int, dict] = {}
    small_n = small_clear = 0
    from . import activity
    big = [r for r in rows if r["n_clear"] >= min_clear]
    with activity.task(state, "activity.assess", total=len(big)) as tk:
        for r in rows:
            if r["n_clear"] < min_clear:
                small_n += 1
                small_clear += int(r["n_clear"])
                continue
            tk.step(len(entries), identity=int(r["id"]))
            with state.lock:  # one identity at a time: statements are not held up for long
                try:
                    entries[int(r["id"])] = _entry(state, int(r["id"]), *ctx)
                except KeyError:  # merged away meanwhile
                    continue
    det = state.det
    clear_all = int((det["clear"] & (state.tracklet_of >= 0) & ((state.flags & OUT) == 0)).sum())
    _first, last = recording_span(state)
    summary = {"min_clear": min_clear, "assessed": len(entries),
               "open": sum(1 for e in entries.values() if e["open"]),
               "clear_assessed": sum(e["n_clear"] for e in entries.values()), "clear_total": clear_all,
               "small": {"identities": small_n, "clear": small_clear},
               "recording_s": _seconds(last + 1),
               "gap_s": config.DONE_GAP_S, "min_p": config.DONE_MIN_P}
    return {"summary": summary, "identities": entries}


def lane(entry: dict) -> dict:
    """What the People page shows per lane: the counts of what is listed, nothing else."""
    c = entry["checks"]
    return {"open": {"undecided": c["complete"]["undecided"], "who": len(c["complete"]["questions"]),
                     "inside": len(c["pure"]["questions"]) + len(c["pure"]["suspicions"]),
                     "gaps": len(c["covered"]["gaps"])}}


def lanes(state: State, min_clear: int | None = None) -> dict:
    """{summary, lanes: {identity: lane}}."""
    a = assess(state, min_clear)
    return {"summary": a["summary"], "lanes": {i: lane(e) for i, e in a["identities"].items()}}
