"""Set-aside questions (docs/REDESIGN.md 12.4.1): what a person answered "not sure" or skipped, and the way back to it.

Nothing new is stored as evidence. Everything here is read from the questions' ``asked`` rows (State.asked_add: append
only, one row per answer, per user) and from the state, and is derived again whenever either changes (one snapshot per
State epoch and number of rows, ``snapshot``):

* an ITEM is the latest row of one user for one question: a pair of people (a Compare card, shape ``same.pair``,
  mapped through its detections to the people they are in now), a prompt (``object`` / ``change`` / ``purity`` / ``looks``, keyed by
  the prompt's id), or a note to oneself (``edit.unsure``: "not sure" in the edit bar with no prompt open, keyed by the
  detections that were selected). A compare prompt's own key row (shape ``same``) sets nothing aside: its pairs do;
* SETTLED items are not items: a pair whose people are one now, or that a person said are not the same, or one of them
  gone; a prompt the state settles (questions._current); a note a later statement of a person touched, or dismissed;
* a skip RETURNS by itself when the user's queue has nothing else (questions._prompt_options asks a second time);
* a "not sure" RETURNS when a person's answer after it changed what was judged: the CANDIDATE of the pair (the side
  the row's ``evidence.judged`` names; rows from before it was recorded: the smaller of the two now - the reference
  of a Compare is usually large and changes with almost every answer), or the prompt's tracklets.
  "Changed" = State.people_changes: a join made, or links withdrawn, by a statement of a person still in force; a
  plain "not the same as someone else" changes nothing. Measured on felix 12-23 (2026-12-03): 6 of its 32 still-open
  pairs would have come back, each once, after their candidate was changed; the wider rule "any statement touching the
  candidate" brought 25 of 43 back, half within 9 minutes;
* "can't tell" (``cant_tell``, a manager's, on a pair two or more people were not sure about): the pair is set aside
  for everybody and the Person page's "Complete" passes with a note; ``reopened`` (a manager's) takes it back. It is not
  evidence and joins nothing: the two stay apart.

Writers: questions.prompt_unsure / prompt_skip / record_unsure (the rows), ``cant_tell``, ``reopen``, ``dismiss``.
Readers: the queue (questions: ``aside_keys``, ``excluded_pairs``, ``returned``), the Person page and Work's review run
(``items``), de2.done (``cant_tell_pairs``, ``set_aside_pairs``).
"""
from __future__ import annotations

from collections import Counter

from . import config

ASIDE = ("unsure", "skipped")
PAIR = "same.pair"
PROMPT_SHAPES = ("object", "change", "purity", "looks")
NOTE = "edit.unsure"
STAKE_SEEN = 4  # images of each side an item carries for the page


def _canon(dets) -> str:
    return ",".join(str(d) for d in sorted({int(x) for x in dets}))


def note_key(seen) -> str:
    return "note:" + _canon(seen)


def _later(r: dict, held: dict | None) -> bool:
    return held is None or (r["ts"] or "", r["id"]) >= (held["ts"] or "", held["id"])


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.replace(";", ",").split(",") if x.strip().lstrip("-").isdigit()]


class Snapshot:
    """Every user's set-aside items as the rows and the state say now (see the module docstring)."""

    def __init__(self, eng):
        st = eng.st
        self.st = st
        self.pairs: dict = {}    # frozenset({x, y}) -> {x, y, by: {user: {row, returned, cand}}, cant: row | None, cand, ref}
        self.prompts: dict = {}  # key -> {pid, shape, by: {user: {row, returned}}}
        self.notes: dict = {}    # key -> {by: {user: {row, settled}}}
        changed: dict = {}

        def changes(tls, ts):
            k = (tuple(sorted(tls)), ts)
            if k not in changed:
                changed[k] = st.people_changes(tls, ts)
            return changed[k]

        with st.lock:
            ident = eng._ident
            for r in eng._rows():
                a = r["anchors"] if isinstance(r["anchors"], dict) else {}
                if r["shape"] == PAIR:
                    if r["state"] not in ASIDE + ("cant_tell", "reopened"):
                        continue
                    xs = {ident(int(d)) for d in a.get("a") or []} - {None}
                    ys = {ident(int(d)) for d in a.get("b") or []} - {None}
                    for x in xs:
                        for y in ys:
                            if x == y:
                                continue
                            s = self.pairs.setdefault(frozenset((x, y)), {"x": min(x, y), "y": max(x, y), "by": {},
                                                                           "cant": None})
                            if r["state"] in ASIDE:
                                if _later(r, (s["by"].get(r["by"]) or {}).get("row")):
                                    s["by"][r["by"]] = {"row": r, "returned": None}
                            elif _later(r, s["cant"]):
                                s["cant"] = r
                elif r["shape"] in PROMPT_SHAPES and r["state"] in ASIDE and a.get("key"):
                    s = self.prompts.setdefault(a["key"], {"pid": a.get("prompt"), "shape": r["shape"], "by": {}})
                    if _later(r, (s["by"].get(r["by"]) or {}).get("row")):
                        s["by"][r["by"]] = {"row": r, "returned": None}
                elif r["shape"] == NOTE and r["state"] in ("unsure", "dismissed") and a.get("seen"):
                    s = self.notes.setdefault(note_key(a["seen"]), {"by": {}})
                    if _later(r, (s["by"].get(r["by"]) or {}).get("row")):
                        s["by"][r["by"]] = {"row": r, "settled": False}
            # what came back: a "not sure" whose subject a person's answer changed since
            for s in self.pairs.values():
                size = {i: len(st.tracklets_of(i)) for i in (s["x"], s["y"]) if _exists(st, i)}
                if len(size) < 2:
                    continue
                for m in s["by"].values():
                    m["cand"] = _judged(eng, m["row"], s, size)
                latest = max(s["by"].values(), key=lambda m: (m["row"]["ts"] or "", m["row"]["id"]), default=None)
                cand = latest["cand"] if latest else _judged(eng, s["cant"], s, size)
                s["cand"], s["ref"] = cand, (s["y"] if cand == s["x"] else s["x"])
                for m in s["by"].values():
                    if m["row"]["state"] == "unsure":
                        got = changes(st.tracklets_of(m["cand"]), m["row"]["ts"])
                        if got:
                            m["returned"] = {"code": "aside.changed", "values": {"identity": m["cand"], "count": len(got)},
                                             "statements": got}
            for s in self.prompts.values():
                tls = _prompt_tracklets(st, s["pid"])
                for m in s["by"].values():
                    if m["row"]["state"] == "unsure" and tls:
                        got = changes(tls, m["row"]["ts"])
                        if got:
                            m["returned"] = {"code": "aside.changed_tracklet", "values": {"count": len(got)},
                                             "statements": got}
            for key, s in self.notes.items():
                tls = _det_tracklets(st, _ints(key.partition(":")[2]))
                for m in s["by"].values():
                    m["settled"] = m["row"]["state"] == "dismissed" or not tls or bool(changes(tls, m["row"]["ts"]))


def _judged(eng, row, s, size) -> int:
    """The candidate of a pair row as it is now: the people holding the detections of the side the row names as
    judged (``evidence.judged``: 'a' | 'b'), the one of this pair among them; else the smaller of the two now."""
    side = ((row or {}).get("evidence") or {}).get("judged")
    if side in ("a", "b"):
        hold = Counter(eng._ident(int(d)) for d in (row["anchors"].get(side) or []))
        for i, _n in hold.most_common():
            if i in (s["x"], s["y"]):
                return i
    return min(size, key=lambda i: (size[i], -i))


def _exists(st, identity) -> bool:
    try:
        st.identity_summary(identity)
        return True
    except KeyError:
        return False


def _clear_of(st, t) -> int:
    try:
        return int(st.tracklet_summary(int(t))["n_clear"])
    except KeyError:
        return 0


def _det_tracklets(st, dets) -> list[int]:
    out = set()
    for d in dets:
        if 0 <= d < st.n_det:
            t = int(st.tracklet_of[d])
            if t >= 0:
                out.add(t)
    return sorted(out)


def _prompt_tracklets(st, pid) -> list[int]:
    if not pid or ":" not in pid:
        return []
    return _det_tracklets(st, _ints(pid.partition(":")[2]))


def snapshot(eng) -> Snapshot:
    """The snapshot for the state and rows as they are now (kept until either changes)."""
    key = (eng.st.epoch(), len(eng._asked))
    held = getattr(eng, "_aside_held", None)
    if held is not None and held[0] == key:
        return held[1]
    snap = Snapshot(eng)
    eng._aside_held = (key, snap)
    return snap


# --------------------------------------------------------------------------- the queue (questions)
def _holds(m: dict, back: bool, since: str | None) -> bool:
    """Does this user's latest row keep the question out of their queue? ``back``: skips come back (the queue had
    nothing else); ``since``: a review run started then - only what was set aside during it holds."""
    r = m["row"]
    if since is not None:  # (strictly after: the review's start is read before the prompt is shown)
        return (r["ts"] or "") > since
    if r["state"] == "skipped":
        return not back
    return m["returned"] is None


def excluded_pairs(eng, user, back: bool = False, since: str | None = None) -> set:
    """{(identity a, identity b)} kept out of this user's queue: what they set aside and is not back, and for
    everybody (user None too) the pairs a manager marked "can't tell"."""
    out = set()
    for s in snapshot(eng).pairs.values():
        hit = s["cant"] is not None and s["cant"]["state"] == "cant_tell"
        if not hit and user is not None and user in s["by"]:
            hit = _holds(s["by"][user], back, since)
        if hit:
            out |= {(s["x"], s["y"]), (s["y"], s["x"])}
    return out


def aside_keys(eng, user, back: bool = False, since: str | None = None) -> set:
    """Prompt keys (object / change / purity) kept out of this user's queue (user None: out of anybody's, for the
    progress count)."""
    out = set()
    for key, s in snapshot(eng).prompts.items():
        for u, m in s["by"].items():
            if (user is None or u == user) and _holds(m, back, since):
                out.add(key)
    return out


def returned(eng, user) -> dict:
    """What came back into this user's queue: {pairs: {(a, b): info}, keys: {key: info}}; info {code, values}."""
    out = {"pairs": {}, "keys": {}}
    if user is None:
        return out
    snap = snapshot(eng)
    for s in snap.pairs.values():
        m = s["by"].get(user)
        if m and m["returned"]:
            info = _info(m)
            out["pairs"][(s["x"], s["y"])] = out["pairs"][(s["y"], s["x"])] = info
    for key, s in snap.prompts.items():
        m = s["by"].get(user)
        if m and m["returned"]:
            out["keys"][key] = _info(m)
    return out


def _info(m: dict) -> dict:
    r = m["row"]
    ret = m["returned"]
    return {"code": ret["code"], "values": dict(ret["values"], when=r["ts"]), "state": r["state"], "ts": r["ts"]}


def has_skipped(eng, user) -> bool:
    if user is None:
        return False
    snap = snapshot(eng)
    return any(user in s["by"] and s["by"][user]["row"]["state"] == "skipped"
               for group in (snap.pairs, snap.prompts) for s in group.values())


def set_aside_by(eng, user, prompt: dict) -> dict | None:
    """This user's latest set-aside row about this prompt ({state, ts, returned: {code, values} | None}), whatever it
    was stored under: a compare's pairs (reference and each candidate) or the prompt's key. None when they set nothing
    of it aside."""
    if user is None or not prompt:
        return None
    snap = snapshot(eng)
    rows = []
    if prompt.get("kind") == "compare":
        ref = prompt["targets"]["identity"]
        for c in prompt["targets"].get("candidates") or []:
            s = snap.pairs.get(frozenset((ref, c["identity"])))
            if s and user in s["by"]:
                rows.append(s["by"][user])
    else:
        from .questions import _prompt_key
        try:
            s = snap.prompts.get(_prompt_key(prompt["id"]))
        except Exception:
            s = None
        if s and user in s["by"]:
            rows.append(s["by"][user])
    if not rows:
        return None
    m = max(rows, key=lambda m: (m["row"]["ts"] or "", m["row"]["id"]))
    back = next((x for x in rows if x["returned"]), None)
    return {"state": m["row"]["state"], "ts": m["row"]["ts"], "returned": _info(back) if back else None}


# --------------------------------------------------------------------------- de2.done
def cant_tell_pairs(eng) -> dict:
    """{(a, b): {by, ts}} the pairs a manager marked "can't tell" (both orders)."""
    out = {}
    for s in snapshot(eng).pairs.values():
        c = s["cant"]
        if c is not None and c["state"] == "cant_tell":
            out[(s["x"], s["y"])] = out[(s["y"], s["x"])] = {"by": c["by"], "ts": c["ts"]}
    return out


def set_aside_pairs(eng) -> set:
    """{(a, b)} somebody set aside (not sure or skipped) and that is not back for them (both orders)."""
    out = set()
    for s in snapshot(eng).pairs.values():
        if any(_holds(m, False, None) for m in s["by"].values()):
            out |= {(s["x"], s["y"]), (s["y"], s["x"])}
    return out


# --------------------------------------------------------------------------- the pages
def _pair_settled(st, s) -> bool:
    if "cand" not in s:  # one of them is gone
        return True
    return any(e["source"] in ("human", "import:human") for e in st.edges_between(s["x"], s["y"], "different"))


def _pair_prompt(eng, s, row) -> tuple[str | None, list, list]:
    """A compare prompt id for the pair as it is now (reference = the larger person), and each side's images: the
    row's detections still in each person (QUESTION_*_CROPS of them)."""
    a = row["anchors"]
    dets = [int(d) for d in list(a.get("a") or []) + list(a.get("b") or [])]
    ref = [d for d in dets if eng._ident(d) == s["ref"]][:config.QUESTION_REF_CROPS]
    cand = [d for d in dets if eng._ident(d) == s["cand"]][:config.QUESTION_CANDIDATE_CROPS]
    if not ref or not cand:
        return None, ref, cand
    return "compare:" + ",".join(map(str, ref)) + ";" + ",".join(map(str, cand)), ref, cand


def _row_view(m: dict) -> dict:
    r = m["row"]
    return {"by": r["by"], "state": r["state"], "ts": r["ts"]}


def _shown(eng, identity, ref, cand) -> tuple[list, list]:
    """(seen, other_seen) of a pair: seen is the OTHER person's images (on a person's page, the one that is not that
    person: the pair's candidate may be the page's own person - owner, 2026-12-03, every item showed the same images)."""
    mine = lambda dets: any(eng._ident(int(d)) == identity for d in dets)  # noqa: E731
    if identity is not None and mine(cand) and not mine(ref):
        ref, cand = cand, ref
    return cand[:STAKE_SEEN], ref[:STAKE_SEEN]


def items(state, user, identity: int | None = None) -> dict:
    """The set-aside items still open, for the Person page and Work's review run: {items: [...], cant_tell: [...],
    mine: n}. An item: {key (a pair: ``people:<a>,<b>``, the two people as they are now - the same whatever images a
    later row stored; a prompt: its key; a note: ``note:<detections>``), kind (same | change | purity | person | note), identities, mine: {state, ts} | None,
    others: [{by, state, ts}], returned: {code, values} | None, hard (two or more people not sure), open (a prompt id
    to show it, None for a note), seen (images of what was judged), other_seen (the reference's, for a pair), stake
    (clear images at stake), ts}. Ordered: back first, then hard, then the most at stake. ``identity``: only items
    about that person. Other users' items are included (the page folds them); notes only the user's own."""
    from . import questions
    eng = questions.Engine.of(state)
    snap = snapshot(eng)
    st = state
    out, cant = [], []
    with st.lock:
        for k, s in snap.pairs.items():
            c = s["cant"]
            if c is not None and c["state"] == "cant_tell":
                if "cand" in s and not _pair_settled(st, s) and (identity is None or identity in (s["x"], s["y"])):
                    pid, ref, cand = _pair_prompt(eng, s, c)
                    seen, other_seen = _shown(eng, identity, ref, cand)
                    cant.append({"key": f"people:{s['x']},{s['y']}", "identities": [s["ref"], s["cand"]],
                                 "by": c["by"], "ts": c["ts"], "a": ref, "b": cand,
                                 "seen": seen, "other_seen": other_seen})
                continue
            if not s["by"] or _pair_settled(st, s):
                continue
            if identity is not None and identity not in (s["x"], s["y"]):
                continue
            mine = s["by"].get(user)
            latest = mine or max(s["by"].values(), key=lambda m: (m["row"]["ts"] or "", m["row"]["id"]))
            pid, ref, cand = _pair_prompt(eng, s, latest["row"])
            unsure = {u for u, m in s["by"].items() if m["row"]["state"] == "unsure"}
            n = [st.identity_summary(i)["n_clear"] for i in (s["x"], s["y"])]
            seen, other_seen = _shown(eng, identity, ref, cand)
            out.append({"key": f"people:{s['x']},{s['y']}", "kind": "same",
                        "identities": [s["ref"], s["cand"]], "mine": _row_view(mine) if mine else None,
                        "others": [_row_view(m) for u, m in sorted(s["by"].items(), key=lambda x: str(x[0])) if u != user],
                        "returned": _info(mine) if mine and mine["returned"] else None, "hard": len(unsure) >= 2,
                        "open": pid, "a": ref, "b": cand, "seen": seen, "other_seen": other_seen,
                        "stake": int(min(n)), "ts": latest["row"]["ts"]})
    for key, s in snap.prompts.items():
        if not s["by"] or not s["pid"]:
            continue
        try:
            p, _why = questions._current(state, s["pid"], None)
        except Exception:  # an id from an older form of the prompt: nothing to show
            continue
        if p is None:
            continue
        sub = p.get("subject") or {}
        ids = [i for i in [sub.get("identity")] + list(sub.get("candidates") or []) if i is not None]
        if identity is not None and identity not in ids:
            continue
        mine = s["by"].get(user)
        latest = mine or max(s["by"].values(), key=lambda m: (m["row"]["ts"] or "", m["row"]["id"]))
        with st.lock:
            sums = [_clear_of(st, t) for t in sub.get("tracklets") or []]
            stake = sum(sums) if sums else (st.identity_summary(ids[0])["n_clear"] if ids and _exists(st, ids[0]) else 0)
        out.append({"key": key, "kind": p["kind"], "identities": ids, "mine": _row_view(mine) if mine else None,
                    "others": [_row_view(m) for u, m in sorted(s["by"].items(), key=lambda x: str(x[0])) if u != user],
                    "returned": _info(mine) if mine and mine["returned"] else None, "hard": False,
                    "open": p["id"], "sentence": p["sentence"], "seen": list((p.get("targets") or {}).get("seen") or [])[:STAKE_SEEN],
                    "other_seen": [], "stake": int(stake), "ts": latest["row"]["ts"]})
    with st.lock:
        for key, s in snap.notes.items():
            m = s["by"].get(user)
            if not m or m["settled"]:
                continue
            seen = [int(d) for d in m["row"]["anchors"]["seen"]]
            ids = sorted({eng._ident(d) for d in seen} - {None})
            if identity is not None and identity not in ids:
                continue
            tls = _det_tracklets(st, seen)
            out.append({"key": key, "kind": "note", "identities": ids, "mine": _row_view(m), "others": [],
                        "returned": None, "hard": False, "open": None, "seen": seen[:STAKE_SEEN], "other_seen": [],
                        "tracklets": tls, "stake": int(sum(_clear_of(st, t) for t in tls)),
                        "ts": m["row"]["ts"]})
    out.sort(key=lambda x: (x["returned"] is None, not x["hard"], -x["stake"], x["ts"] or ""))
    mine_n = sum(1 for x in out if x["mine"] is not None)
    return {"items": out, "cant_tell": cant, "mine": mine_n}


# --------------------------------------------------------------------------- a manager's "can't tell", a note dismissed
def _hard_pair(eng, a, b) -> dict | None:
    snap = snapshot(eng)
    xs = {eng._ident(int(d)) for d in a} - {None}
    ys = {eng._ident(int(d)) for d in b} - {None}
    for x in xs:
        for y in ys:
            s = snap.pairs.get(frozenset((x, y)))
            if s is not None and x != y:
                return s
    return None


def cant_tell(state, user, a, b) -> list[int]:
    """A manager: nobody can tell whether these two are one person. Allowed only on a pair two or more people were not
    sure about (BadAnswer 'pair' otherwise). One row ``cant_tell``; not evidence."""
    from . import questions
    eng = questions.Engine.of(state)
    with state.lock:
        s = _hard_pair(eng, a, b)
        if s is None or _pair_settled(state, s) or \
                len({u for u, m in s["by"].items() if m["row"]["state"] == "unsure"}) < 2:
            raise questions.BadAnswer("pair")
        return questions._new_rows(eng, PAIR, {"a": [int(d) for d in a], "b": [int(d) for d in b]}, "cant_tell", user,
                                   evidence={"judged": "b"})  # (items: `a` the reference's images, `b` the candidate's)


def reopen(state, user, a, b) -> list[int]:
    """A manager takes a "can't tell" back: the pair is a question again (one row ``reopened``)."""
    from . import questions
    eng = questions.Engine.of(state)
    with state.lock:
        s = _hard_pair(eng, a, b)
        if s is None or s["cant"] is None or s["cant"]["state"] != "cant_tell":
            raise questions.BadAnswer("pair")
        return questions._new_rows(eng, PAIR, {"a": [int(d) for d in a], "b": [int(d) for d in b]}, "reopened", user,
                                   evidence={"judged": "b"})


def dismiss(state, user, key: str) -> list[int]:
    """The user removes one of their notes (one row ``dismissed`` with the note's anchors)."""
    from . import questions
    eng = questions.Engine.of(state)
    with state.lock:
        s = snapshot(eng).notes.get(key)
        m = s and s["by"].get(user)
        if not m or m["row"]["state"] == "dismissed":
            raise questions.BadAnswer("key")
        return questions._new_rows(eng, NOTE, m["row"]["anchors"], "dismissed", user)
