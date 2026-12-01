"""Suggested groups of unassigned people, and a suggested person for each group or lone box (docs/REDESIGN.md 12.11).

Nothing here writes. Everything is a SUGGESTION: a person confirms it through the existing edit path ("These belong
to..." -> preview -> commit, one answer, one undo), rejects it ("Not <person>": identity ``apart`` = ``not_belong``,
which also stops the same suggestion from coming back), or leaves it. A machine join never comes from here.

* **The single-camera tracker's ids** (``tracker_keys``): the old tracklets stage's BoT-SORT id per raw store row
  (``tracklets/<camera>.npz`` column ``tracker``: the old workspace's for an imported recording, ``inputs/tracklets`` for
  a pipeline one), read once per detection table (content cache ``groups.tracker``, keyed by ``State.det_epoch()``).
  A detection of a later generation or another store has none. A recording without the files: no groups, said so.
* **Chains** (``chains``, epoch cache ``groups.chains``): the detections of one tracker id in time order, split into
  runs of one identity (flagged detections and detections in no tracklet left out). Two runs of two DIFFERENT
  unassigned people that follow each other on one tracker id, with nothing else of that id between them, at most
  ``GROUPS_CHAIN_GAP_S`` apart, are linked; the connected sets of two or more are the groups (a group in which a person
  said two members are not the same is not formed). A run of a PERSON (``PEOPLE_MIN_CLEAR``) right before or after a
  run of an unassigned person on the same id (``GROUPS_NEIGHBOUR_GAP_S``, box jump <= ``GROUPS_NEIGHBOUR_JUMP``) is
  its tracker neighbour. Computed from one snapshot of the committed State taken under its lock (copies of the arrays,
  the identities, the human ``different`` links), the rest outside the lock; valid at that epoch only, so it is exact
  after any edit; never computed inside an edit attempt.
* **The suggestion** of a group or lone box (``suggest``): three signals, each naming at most one person -
  the tracker neighbours (the same person just before and just after: ``both``; on one side: ``before`` / ``after``),
  3D (``propose.attach_cached`` of the members' largest tracklets, summed per person: matching moments), appearance
  (the members' mean vector against people seen around then who are not in the same camera at the same time). People
  a person said a member is not are never suggested. When the signals name different people there is no suggestion
  (both are said). The strength band comes from which signals agree (``GROUPS_BANDS``, measured). 3D results that are
  not known exactly yet are computed in the background (``Worker``, registry ``groups.worker``) and the suggestion says
  ``pending``; nothing waits for them.
* **The listing** (``unassigned``): the Unassigned page's entries - groups and lone boxes - filtered, sorted and
  paged. The order "suggested first" uses only what is exact at the epoch without waiting (the chains and the tracker
  neighbours), so pages fetched at one epoch never overlap or skip.
"""
from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .state import OUT, State

log = logging.getLogger(__name__)

NONE = -1


# --------------------------------------------------------------------------- the tracker's ids
def _tracklets_dir(st: State) -> Path | None:
    src = st.ws.source()
    t = src.get("tracklets")
    if isinstance(t, dict) and t.get("path"):
        return Path(t["path"])
    if src.get("old_workspace"):
        return Path(src["old_workspace"]) / "tracklets"
    return None


def _load_tracker(st: State) -> np.ndarray | None:
    """int64 per detection: camera << 32 | the tracker's id, -1 where none; None when the recording has no tracker
    files that map onto its detections. Detection ids of generation 0 and store 0 are the store's rows camera by
    camera (de2.importer, de2.grouping.inputs): checked per camera (one contiguous range as long as the file)."""
    d = _tracklets_dir(st)
    if d is None or not d.is_dir():
        return None
    det = st.det
    n = len(det["cam"])
    out = np.full(n, NONE, np.int64)
    base = (det["gen"] == 0) & (det["store"] == 0)
    found = False
    for c, cam in enumerate(st.cameras):
        f = d / f"{cam}.npz"
        if not f.is_file():
            continue
        with np.load(f) as z:
            if "tracker" not in z.files:
                continue
            trk = z["tracker"].astype(np.int64)
        m = np.flatnonzero(base & (det["cam"] == c))
        if not len(m) or m[-1] - m[0] + 1 != len(m) or len(m) != len(trk):
            log.warning("groups: %s tracker ids do not map onto the detections (%d rows, %d detections)", cam,
                        len(trk), len(m))
            continue
        ok = trk >= 0
        out[m[ok]] = (np.int64(c) << 32) | trk[ok]
        found = True
    return out if found else None


def tracker_keys(st: State):
    """(keys, order) - keys: int64 per detection (camera << 32 | tracker id, -1 none), order: the detections that have
    one, sorted by (key, frame, idx); None when the recording has no tracker ids. Kept per detection table (content
    cache ``groups.tracker``: the files are immutable inputs, the detection table is named by det_epoch)."""
    c = st.derived.content_cache("groups.tracker", 2)
    key = (st.det_epoch(), st.n_det)
    held = c.get(key)
    if held is not None:
        return held[0]
    keys = _load_tracker(st)
    value = None
    if keys is not None:
        det = st.det
        has = np.flatnonzero(keys >= 0)
        order = has[np.lexsort((det["idx"][has], det["frame"][has], keys[has]))]
        value = (keys, order)
    if (st.det_epoch(), st.n_det) == key:
        c.put(key, (value,))
    return value


# --------------------------------------------------------------------------- chains (one epoch)
@dataclass
class Chains:
    epoch: int
    tracked: bool                       # the recording has tracker ids
    groups: list = field(default_factory=list)       # [[identity, ...] in time order]
    group_of: dict = field(default_factory=dict)     # identity -> index into groups
    neigh: dict = field(default_factory=dict)        # identity -> [(side, person, person det, own det, gap)]
    dissolved: int = 0                  # groups not formed because a person said two members are not the same
    small: dict = field(default_factory=dict)        # identity -> summary row of every unassigned person
    persons: set = field(default_factory=set)        # identities at or above PEOPLE_MIN_CLEAR
    forbid: set = field(default_factory=set)         # frozenset({identity, identity}) of active human "different"
    tracklets: dict = field(default_factory=dict)    # identity -> [tracklet] (unassigned people only)
    said: dict = field(default_factory=dict)         # identity -> {identities a person said it is not}
    # person -> {camera: [(t0, t1)]} of its tracklets, filled on first use (the same epoch: one function of it)
    intervals: dict = field(default_factory=dict)


def _boxes(st: State, dets: np.ndarray) -> np.ndarray | None:
    """Boxes (n, >=4) of detections, from the geometry's columns when built, else the detection store."""
    if not len(dets):
        return np.zeros((0, 5), np.float32)
    g = st.derived.peek("geometry")
    try:
        if g is not None and getattr(g, "boxes", None) is not None:
            return np.asarray(g.boxes[dets], np.float64)
        from .detstore import DetStore
        return np.asarray(DetStore.of(st.ws, st).boxes(dets), np.float64)
    except Exception:  # noqa: BLE001 - no store (a synthetic recording): the jump is not checked
        return None


def core(keys, order, label, small_ids, person_ids, t, forbid=frozenset(), boxes=None, chain_gap=None,
         neigh_gap=None, jump_max=None):
    """The chains over tracker ids, as a pure function (also used by the measurements, with other labels).

    keys: int64 per det (-1 none); order: dets with a key sorted by (key, frame, idx); label: int64 per det (-1: left
    out); small_ids / person_ids: arrays of labels; t: sync instant per det; forbid: frozensets of label pairs never
    linked; boxes(dets) -> (n, 4+) or None. Returns (groups: [[label...]], neigh: {label: [(side, person, person det,
    own det, gap)]}, dissolved, first_t: {label: first instant on a tracker id})."""
    from .grouping.partition import jump
    chain_gap = int(round((config.GROUPS_CHAIN_GAP_S if chain_gap is None else chain_gap) * config.SYNC_HZ))
    neigh_gap = int(round((config.GROUPS_NEIGHBOUR_GAP_S if neigh_gap is None else neigh_gap) * config.SYNC_HZ))
    jump_max = config.GROUPS_NEIGHBOUR_JUMP if jump_max is None else jump_max
    lab = label[order]
    o = order[lab >= 0]
    if not len(o):
        return [], {}, 0, {}
    k, lb = keys[o], label[o]
    brk = np.r_[True, (k[1:] != k[:-1]) | (lb[1:] != lb[:-1])]
    s = np.flatnonzero(brk)
    e = np.r_[s[1:] - 1, len(o) - 1]
    rk, rl, rf, rz = k[s], lb[s], o[s], o[e]
    sm = np.isin(rl, np.asarray(list(small_ids), np.int64))
    pe = np.isin(rl, np.asarray(list(person_ids), np.int64))
    same = rk[1:] == rk[:-1]
    ta, tb = t[rz[:-1]], t[rf[1:]]
    gap = np.where((ta >= 0) & (tb >= 0), tb - ta, 1 << 30)
    i = np.flatnonzero(same & sm[:-1] & sm[1:] & (rl[:-1] != rl[1:]) & (gap <= chain_gap))
    # tracker neighbours: a person's run right before (side 'before') / after ('after') an unassigned person's run
    nb = np.flatnonzero(same & (gap <= neigh_gap) & ((pe[:-1] & sm[1:]) | (sm[:-1] & pe[1:])))
    if len(nb) and boxes is not None:
        bx_a = boxes(rz[nb])
        bx_b = boxes(rf[nb + 1])
        if bx_a is not None and bx_b is not None and len(bx_a):
            nb = nb[jump(bx_a[:, :4], bx_b[:, :4]) <= jump_max]
    neigh: dict = defaultdict(list)
    for j in nb.tolist():
        if pe[j]:  # person, then the unassigned person
            neigh[int(rl[j + 1])].append(("before", int(rl[j]), int(rz[j]), int(rf[j + 1]), int(gap[j])))
        else:
            neigh[int(rl[j])].append(("after", int(rl[j + 1]), int(rf[j + 1]), int(rz[j]), int(gap[j])))
    first_t: dict = {}
    for lab_, tt in zip(rl[sm].tolist(), t[rf[sm]].tolist()):
        if tt >= 0 and (lab_ not in first_t or tt < first_t[lab_]):
            first_t[lab_] = tt
    # groups: connected sets over the links (never across a pair a person told apart)
    parent: dict = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for a, b in zip(rl[i].tolist(), rl[i + 1].tolist()):
        if frozenset((a, b)) in forbid:
            continue
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict = defaultdict(set)
    for x in list(parent):
        members[find(x)].add(x)
    groups, dissolved = [], 0
    for mem in members.values():
        if len(mem) < 2:
            continue
        ml = sorted(mem)
        if forbid and any(frozenset((a, b)) in forbid for ai, a in enumerate(ml) for b in ml[ai + 1:]):
            dissolved += 1
            continue
        groups.append(sorted(mem, key=lambda x: (first_t.get(x, 1 << 40), x)))
    groups.sort(key=lambda g: (first_t.get(g[0], 1 << 40), g[0]))
    return groups, dict(neigh), dissolved, first_t


def _snapshot(st: State) -> dict:
    """The committed State's parts the chains read, copied under its lock (never inside an edit attempt)."""
    with st.lock:
        if st.in_attempt():
            raise RuntimeError("groups: not computed inside an edit attempt")
        epoch = st.epoch()
        tl = np.array(st.tracklet_of, np.int64)
        fl = np.array(st.flags)
        tcol = np.array(st.det["t"], np.int64)
        rows = st.identities(0)
        ntl = max(st.next_tracklet_id(), 1)
        ident = np.full(ntl, NONE, np.int64)
        tls = {}
        floor = config.PEOPLE_MIN_CLEAR
        for r in rows:
            m = st.tracklets_of(r["id"])
            ident[m] = r["id"]
            if r["n_clear"] < floor:
                tls[r["id"]] = m
        forbid = set()
        for e in st._edges.values():  # the active human "different" links, as identity pairs (read under the lock)
            if e.active and e.kind == "different" and e.source == "human":
                a, b = ident[e.ta] if 0 <= e.ta < ntl else NONE, ident[e.tb] if 0 <= e.tb < ntl else NONE
                if a >= 0 and b >= 0 and a != b:
                    forbid.add(frozenset((int(a), int(b))))
    return {"epoch": epoch, "tl": tl, "flags": fl, "t": tcol, "rows": rows, "ident": ident, "tracklets": tls,
            "forbid": forbid}


def _compute(st: State) -> Chains:
    tk = tracker_keys(st)
    s = _snapshot(st)
    floor = config.PEOPLE_MIN_CLEAR
    small = {r["id"]: r for r in s["rows"] if r["n_clear"] < floor}
    persons = {r["id"] for r in s["rows"] if r["n_clear"] >= floor}
    ch = Chains(epoch=s["epoch"], tracked=tk is not None, small=small, persons=persons, forbid=s["forbid"],
                tracklets=s["tracklets"])
    for pair in s["forbid"]:
        a, b = tuple(pair)
        ch.said.setdefault(a, set()).add(b)
        ch.said.setdefault(b, set()).add(a)
    if tk is None:
        return ch
    keys, order = tk
    tl, fl = s["tl"], s["flags"]
    n = min(len(tl), len(keys))
    label = np.full(len(keys), NONE, np.int64)
    ok = (tl[:n] >= 0) & ((fl[:n] & OUT) == 0)
    label[:n][ok] = s["ident"][tl[:n][ok]]
    groups, neigh, dissolved, _first = core(keys, order[order < n], label, list(small), list(persons), s["t"],
                                            forbid=s["forbid"], boxes=lambda d: _boxes(st, d))
    ch.groups, ch.neigh, ch.dissolved = groups, neigh, dissolved
    ch.group_of = {m: gi for gi, g in enumerate(groups) for m in g}
    return ch


def chains(st: State) -> Chains:
    """The chains at the State's epoch (epoch cache ``groups.chains``; computed again after any commit)."""
    c = st.derived.epoch_cache("groups.chains", 2)
    held = c.get("chains")
    if held is not None:
        return held
    ch = _compute(st)
    c.put("chains", ch, ch.epoch)
    return ch


# --------------------------------------------------------------------------- per-epoch person means (appearance)
def _person_means(st: State, ch: Chains) -> dict:
    """{person: unit mean vector} at the epoch (epoch cache ``groups.means``; looks.mean_vector is content-keyed)."""
    from . import looks
    c = st.derived.epoch_cache("groups.means", 2)
    held = c.get("means")
    if held is not None:
        return held
    if not looks.vectors_ready(st):
        return {}
    out = {}
    for p in sorted(ch.persons):
        try:
            m = looks.mean_vector(st, p)
        except KeyError:
            continue
        if m is not None:
            out[p] = m
    c.put("means", out, ch.epoch)
    return out


# --------------------------------------------------------------------------- the suggestion of one entry
def _member_tracklets(st: State, ch: Chains, members) -> list[int]:
    """The members' tracklets that the 3D check measures: the largest GROUPS_ATTACH_TRACKLETS by detections."""
    rows = []
    for m in members:
        for t in ch.tracklets.get(m, ()):
            try:
                s = st.tracklet_summary(t)
            except KeyError:
                continue
            rows.append((-int(s["n_ok"]), t, m))
    rows.sort()
    return [(t, m) for _n, t, m in rows[:config.GROUPS_ATTACH_TRACKLETS]]


def _said_not(ch: Chains, members) -> set:
    """The identities a person said one of the members is not (an active human "different")."""
    out = set()
    for m in members:
        out |= ch.said.get(m, set())
    return out


def _span(ch: Chains, members) -> tuple[int, int]:
    rows = [ch.small[m] for m in members if m in ch.small]
    t0 = min((r["t0"] for r in rows if r["t0"] >= 0), default=-1)
    t1 = max((r["t1"] for r in rows), default=-1)
    return t0, t1


def signals(st: State, ch: Chains, members, wait: bool = False) -> dict:
    """The three signals of a set of unassigned people (a group, or one alone): {neighbour, attach, looks, said_not,
    pending, per_member}. wait=False: 3D results not known exactly now are asked of the background worker."""
    from . import looks, propose
    members = [int(m) for m in members]
    mset = set(members)
    said_not = _said_not(ch, mset)
    persons = ch.persons - said_not
    out = {"said_not": sorted(said_not), "pending": False}
    # tracker neighbours
    before, after, nbdet = set(), set(), {}
    for m in members:
        for side, p, pdet, odet, gap in ch.neigh.get(m, ()):
            if p not in persons:
                continue
            (before if side == "before" else after).add(p)
            nbdet.setdefault((side, p), (pdet, odet, gap))
    union = before | after
    nb = None
    if len(union) == 1:
        p = next(iter(union))
        kind = "both" if (p in before and p in after) else ("before" if p in before else "after")
        nb = {"person": p, "kind": kind, "dets": {sd: list(nbdet[(sd, p)][:2]) for sd in ("before", "after")
                                                    if (sd, p) in nbdet}}
    elif len(union) > 1:
        nb = {"person": None, "kind": "two", "people": sorted(union)}
    out["neighbour"] = nb
    # 3D
    g = st.derived.peek("geometry")
    agg: dict = {}
    per_member: dict = defaultdict(dict)
    missing = []
    if g is None and Worker.of(st).no_geometry:
        out["attach_state"] = "none"
    elif g is None:
        out["attach_state"] = "not_ready"
        missing = [t for t, _m in _member_tracklets(st, ch, members)]
    else:
        out["attach_state"] = "ok"
        for t, m in _member_tracklets(st, ch, members):
            if wait:
                cands, exact = propose.attach_cached(st, t), True
            else:
                cands, exact = propose.attach_cached(st, t, stale_ok=True)
            if not exact:
                missing.append(t)
                if cands is None:
                    continue
            for c in cands or []:
                z = int(c["identity"])
                if z not in persons or not c["n_match"]:
                    continue
                a = agg.setdefault(z, {"identity": z, "n_match": 0, "n_compared": 0, "anchor": None, "_best": 0})
                a["n_match"] += int(c["n_match"])
                a["n_compared"] += int(c["n_compared"])
                pm = per_member[m].setdefault(z, {"identity": z, "n_match": 0, "n_compared": 0})
                pm["n_match"] += int(c["n_match"])
                pm["n_compared"] += int(c["n_compared"])
                if c.get("anchor") and int(c["n_match"]) > a["_best"]:
                    a["anchor"], a["_best"] = list(c["anchor"]), int(c["n_match"])
    if missing:
        out["pending"] = True
        Worker.of(st).want(missing)
    ranked, top3 = _decisive(agg.values())
    out["attach"] = {k: v for k, v in top3.items() if k != "_best"} if top3 else None
    out["attach_all"] = [{"identity": a["identity"], "n_match": a["n_match"], "n_compared": a["n_compared"]}
                         for a in ranked[:3]]
    # 3D fits two or more people alike (people in a line along a camera's viewing axis): said, names nobody
    out["attach_alike"] = [a["identity"] for a in ranked[:2]] if ranked and top3 is None and len(ranked) > 1 else []
    # what each member's own 3D says (admin details only: a member's own 3D over 1-3 moments is right ~70 % of the
    # time in golden's bicycle row, so the group is judged as one object - spec 12.11)
    out["per_member"] = {m: b["identity"] for m, d in per_member.items() for _r, b in [_decisive(d.values())] if b}
    # appearance
    lk = None
    if looks.vectors_ready(st):
        with st.lock:
            dets = np.concatenate([np.asarray(st.dets_of(t), np.int64) for m in members
                                   for t in ch.tracklets.get(m, ()) if st.has_tracklet(t)] or [np.zeros(0, np.int64)])
            dets = looks._usable(st, dets)
        have, x = looks.vectors(st, dets)
        if len(x) >= config.LOOK_MIN_VECTORS:
            mine = looks._unit(x.sum(axis=0))
            means = _person_means(st, ch)
            t0, t1 = _span(ch, members)
            near = config.LOOK_GAP_NEAR_S * config.SYNC_HZ
            sims = []
            for p, mv in means.items():
                if p not in persons:
                    continue
                r = st.identity_summary(p) if st.has_identity(p) else None
                if r is None or not (r["t0"] <= t1 + near and t0 - near <= r["t1"]):
                    continue
                if _clash(st, ch, members, p):
                    continue
                sims.append((float(mine @ mv), p))
            sims.sort(reverse=True)
            if sims and sims[0][0] >= config.LOOK_SUGGEST_MIN_SIM and \
                    (len(sims) == 1 or sims[0][0] - sims[1][0] >= config.GROUPS_LOOKS_MARGIN):
                lk = {"person": sims[0][1], "sim": round(sims[0][0], 4), "vectors": int(len(x))}
    else:
        out["pending"] = True
    out["looks"] = lk
    return out


def _decisive(cands):
    """(ranked, the decisive best or None): best first by matching moments; the best names a person only when its
    share of matching moments is ahead of the runner-up's matches over the best's comparisons by GROUPS_3D_MARGIN
    (propose.decisive's rival rule, without its size floor)."""
    ranked = sorted(cands, key=lambda a: (-a["n_match"], -a["n_compared"], a["identity"]))
    if not ranked or not ranked[0]["n_match"]:
        return ranked, None
    best = ranked[0]
    if len(ranked) > 1:
        rival = ranked[1]["n_match"] / max(best["n_compared"], 1)
        if best["n_match"] / max(best["n_compared"], 1) - rival < config.GROUPS_3D_MARGIN:
            return ranked, None
    return ranked, best


def _clash(st: State, ch: Chains, members, p: int) -> bool:
    """Is person p seen in a member's camera at the same time as that member (two objects)?"""
    mine = defaultdict(list)
    for m in members:
        for t in ch.tracklets.get(m, ()):
            try:
                s = st.tracklet_summary(t)
            except KeyError:
                continue
            if s["t0"] >= 0:
                mine[s["camera"]].append((s["t0"], s["t1"]))
    own = {t for m in members for t in ch.tracklets.get(m, ())}
    ivs = ch.intervals.get(p)
    if ivs is None:
        ivs = defaultdict(list)
        with st.lock:
            for t in st.tracklets_of(p):
                s = st.tracklet_summary(t)
                if s["t0"] >= 0:
                    ivs[s["camera"]].append((s["t0"], s["t1"], t))
        ch.intervals[p] = ivs = dict(ivs)
    for cam, lst in mine.items():
        for b0, b1, t in ivs.get(cam, ()):
            if t in own:
                continue
            for a0, a1 in lst:
                if min(a1, b1) - max(a0, b0) >= config.LOOK_GAP_CLASH:
                    return True
    return False


def decide(sig: dict) -> dict:
    """The suggestion from the signals: {person | None, band, signature, reasons: [{code, values}], disagree}.
    signature: the agreeing signals in a fixed order (both / before / after, 3d, looks); band from GROUPS_BANDS."""
    nb, a3, lk = sig.get("neighbour"), sig.get("attach"), sig.get("looks")
    named = {}
    if nb and nb.get("person") is not None:
        named["neighbour"] = nb["person"]
    if a3:
        named["3d"] = a3["identity"]
    if lk:
        named["looks"] = lk["person"]
    people = set(named.values())
    out = {"person": None, "band": None, "signature": "", "disagree": False, "reasons": []}
    if nb and nb.get("kind") == "two":
        out["reasons"].append({"code": "groups.why.between_two",
                               "values": {"a": nb["people"][0], "b": nb["people"][1]}})
    if len(people) > 1:
        out["disagree"] = True
        for what, p in named.items():
            out["reasons"].append({"code": f"groups.says.{what}", "values": {"identity": p}})
        return out
    if not people:
        _alike(sig, out)
        return out
    p = people.pop()
    parts = []
    if "neighbour" in named:
        parts.append(nb["kind"])
        code = {"both": "groups.why.both", "before": "groups.why.before", "after": "groups.why.after"}[nb["kind"]]
        out["reasons"].append({"code": code, "values": {"identity": p}})
    if "3d" in named:
        parts.append("3d")
        out["reasons"].append({"code": "groups.why.3d", "values": {"identity": p, "instants": a3["n_match"],
                                                                  "of": a3["n_compared"]}})
    if "looks" in named:
        parts.append("looks")
        out["reasons"].append({"code": "groups.why.looks", "values": {"identity": p}})
    out["person"] = p
    out["signature"] = "+".join(parts)
    out["band"] = config.GROUPS_BANDS.get(out["signature"], "weak")
    _alike(sig, out)
    return out


def _alike(sig: dict, out: dict) -> None:
    al = sig.get("attach_alike") or []
    if len(al) == 2:
        out["reasons"].append({"code": "groups.why.3d_alike", "values": {"a": al[0], "b": al[1]}})


# --------------------------------------------------------------------------- the background 3D work
class Worker:
    """Computes ``propose.attach_cached`` for tracklets the pages asked about (the result lands in the registry's
    ``propose.attach`` cache, exact by its own rule); one thread per recording, newest requests first, pausing while
    an answer is applied (propose.PAUSE)."""

    background = True  # tests: inline

    def __init__(self, st: State):
        self.st = st
        self._lock = threading.Lock()
        self._todo: deque = deque()
        self._queued: set = set()
        self._thread = None
        self._closed = False
        self.done_count = 0
        self.no_geometry = False  # the recording's geometry cannot be built: no 3D (said, never pending)

    @classmethod
    def of(cls, st: State) -> "Worker":
        return st.derived.object("groups.worker", lambda: cls(st))

    def close(self) -> None:
        self._closed = True

    def want(self, tracklets) -> None:
        if self._closed:
            return
        new = []
        with self._lock:
            for t in tracklets:
                t = int(t)
                if t not in self._queued:
                    self._queued.add(t)
                    new.append(t)
            self._todo.extendleft(reversed(new))
            start = bool(new) and self.background and (self._thread is None or not self._thread.is_alive())
            if start:
                self._thread = threading.Thread(target=self._loop, name=f"de2-groups-{self.st.ws.dataset}",
                                                daemon=True)
                self._thread.start()
        if new and not self.background:
            self._loop()

    def busy(self) -> bool:
        with self._lock:
            return bool(self._todo) or (self._thread is not None and self._thread.is_alive())

    def _loop(self) -> None:
        from . import propose
        from .geometry3d import Geometry
        while not self._closed:
            with self._lock:
                if not self._todo:
                    self._thread = None if self.background else self._thread
                    return
                t = self._todo.popleft()
                self._queued.discard(t)
            try:
                if not self.st.has_tracklet(t):
                    continue
                try:
                    Geometry.of(self.st)
                except Exception:  # noqa: BLE001 - no calibration / sync table: this recording has no 3D
                    log.exception("groups: no geometry for %s", self.st.ws.dataset)
                    self.no_geometry = True
                    with self._lock:
                        self._todo.clear()
                        self._queued.clear()
                    return
                propose.attach_cached(self.st, t)
                self.done_count += 1
            except Exception:  # noqa: BLE001 - a suggestion failing never fails a page
                log.exception("groups: 3D check of tracklet %s failed", t)


# --------------------------------------------------------------------------- entries of the Unassigned page
def entry_key(ch: Chains, members) -> str:
    """The page's handle of an entry while the page is open: the smallest tracklet id of its members, prefixed g (group)
    / s (alone). Not durable (a cut makes new tracklets); a refresh compares the members it returns."""
    first = [int(t) for m in members for t in ch.tracklets.get(m, ())]
    return ("g" if len(members) > 1 else "s") + str(min(first) if first else members[0])


def _entries(ch: Chains, table: dict) -> list[dict]:
    """Every entry (group, or an unassigned person alone) with what sorting and filtering need."""
    out = []
    grouped = set(ch.group_of)
    for gi, g in enumerate(ch.groups):
        rows = [ch.small[m] for m in g if m in ch.small]
        out.append({"kind": "group", "members": list(g), "n": sum(r["n"] for r in rows),
                    "n_tracklets": sum(r["n_tracklets"] for r in rows), "t0": _span(ch, g)[0],
                    "t1": _span(ch, g)[1], "cameras": sorted({c for m in g for c in table.get(m, ((), ()))[0]})})
    for m, r in ch.small.items():
        if m in grouped:
            continue
        out.append({"kind": "single", "members": [m], "n": r["n"], "n_tracklets": r["n_tracklets"], "t0": r["t0"],
                    "t1": r["t1"], "cameras": list(table.get(m, ((), ()))[0])})
    return out


def _cheap_rank(ch: Chains, e: dict) -> int:
    """The order "suggested first" from what is exact at the epoch without waiting: the same person on both sides of
    the same single-camera track (0), on one side (1), a group (2), alone (3)."""
    persons = ch.persons - _said_not(ch, set(e["members"]))
    before, after = set(), set()
    for m in e["members"]:
        for side, p, *_r in ch.neigh.get(m, ()):
            if p in persons:
                (before if side == "before" else after).add(p)
    u = before | after
    if len(u) == 1:
        return 0 if before == after else 1
    return 2 if e["kind"] == "group" else 3


def _strip(st: State, ch: Chains, members) -> list[dict]:
    """One image per member in time order (the collapsed group): the middle clear view of its largest tracklet."""
    from .looks import _det_middle
    out = []
    with st.lock:
        for m in members:
            tls = [t for t in ch.tracklets.get(m, ()) if st.has_tracklet(t)]
            if not tls:
                continue
            best = max(tls, key=lambda t: (st.tracklet_summary(t)["n_ok"], -t))
            d = _det_middle(st, best)
            if d is None:
                continue
            out.append({"identity": int(m), "det": int(d), "tracklet": int(best),
                        "camera": st.cameras[int(st.det["cam"][d])], "t": int(st.det["t"][d])})
    out.sort(key=lambda x: (x["t"], x["identity"]))
    return out


def _brief(st: State, p: int) -> dict:
    """looks.brief of a person, kept per person (identity cache ``groups.brief``: valid while the person is unchanged;
    keyed with the vector set loaded, which the thumbnails depend on)."""
    from . import looks, suspects
    c = st.derived.identity_cache("groups.brief", config.IDENTITY_CACHE_KEPT)
    key = (int(p), suspects.token(st))
    with st.lock:
        e = c.entry(key)
        epoch = st.epoch()
    if e is not None:
        return e.value
    b = looks.brief(st, p)
    c.put(key, b, epoch, deps={int(p)})
    return b


def _person_view(st: State, p: int, sig: dict) -> dict | None:
    """The suggested person for the page: name, thumbnails, and the images to compare with (the tracker neighbour's
    image right before / after, the 3D anchor's), each with why it is shown."""
    if p is None or not st.has_identity(p):
        return None
    b = _brief(st, p)
    compare = []
    nb = sig.get("neighbour") or {}
    if nb.get("person") == p:
        for side in ("before", "after"):
            got = (nb.get("dets") or {}).get(side)
            if got:
                compare.append({"det": int(got[0]), "why": side})
    a3 = sig.get("attach") or {}
    if a3.get("identity") == p and a3.get("anchor"):
        compare.append({"det": int(a3["anchor"][1]), "why": "3d"})
    if not compare:
        compare = [{"det": int(d), "why": "looks"} for d in (b.get("thumbs") or [])[:1]]
    cam, tcol = st.det["cam"], st.det["t"]
    for c in compare:
        c["camera"], c["t"] = st.cameras[int(cam[c["det"]])], int(tcol[c["det"]])
    return {"identity": int(p), "label": b.get("label"), "thumbs": b.get("thumbs") or [], "t0": b.get("t0"),
            "t1": b.get("t1"), "cameras": b.get("cameras") or [], "compare": compare}


def suggest(st: State, ch: Chains, members, wait: bool = False, admin: bool = False) -> dict:
    """The page's suggestion of an entry: {person: view | None, band, reasons, disagree, pending, member_tags}."""
    sig = signals(st, ch, members, wait=wait)
    d = decide(sig)
    out = {"person": _person_view(st, d["person"], sig) if d["person"] is not None else None, "band": d["band"],
           "reasons": d["reasons"], "disagree": d["disagree"], "pending": bool(sig["pending"]),
           "said_not": sig["said_not"], "attach_state": sig.get("attach_state")}
    if not d["reasons"] and not out["pending"]:
        out["reasons"] = [{"code": "groups.why.nothing", "values": {}}]
    named = {int(v) for r in out["reasons"] for k, v in (r.get("values") or {}).items() if k in ("identity", "a", "b")}
    out["names"] = {}
    with st.lock:
        for i in sorted(named):
            if st.has_identity(i):
                out["names"][str(i)] = st.identity_summary(i)["label"]
    if admin:
        out["details"] = {"signature": d["signature"], "attach": sig.get("attach_all"), "looks": sig.get("looks"),
                          "neighbour": sig.get("neighbour"), "per_member": sig.get("per_member")}
    return out


def _header(ch: Chains, e: dict, table: dict) -> dict:
    """Why these are grouped, in plain words, and the facts of the group."""
    cams = e["cameras"]
    return {"code": "groups.head.track" if len(cams) == 1 else "groups.head.track_cams",
            "values": {"camera": cams[0] if len(cams) == 1 else ", ".join(cams), "count": len(e["members"]),
                       "tracklets": e["n_tracklets"], "dets": e["n"], "t0": e["t0"], "t1": e["t1"],
                       "gap": config.GROUPS_CHAIN_GAP_S}}


def unassigned(st: State, t0: int | None = None, t1: int | None = None, camera: str | None = None,
               singles: bool = False, sort: str = "size", offset: int = 0, limit: int = 60,
               min_clear: int | None = None, admin: bool = False) -> dict:
    """The Unassigned page: ``looks.unassigned``'s fields (``people``: the fragments of the page's members) plus
    ``entries``: [{key, kind, members, n, n_tracklets, t0, t1, cameras, header, strip, suggestion}] in the page's
    order, ``n_entries``, ``groups`` (how many groups in total), ``tracked`` (tracker ids known), ``epoch``. Sorts:
    ``suggested`` (the tracker neighbours' agreement first, see _cheap_rank, then detections), ``size``, ``time``,
    ``camera`` - groups are framed in every order. Single-detection people alone are hidden unless ``singles``;
    a group shows all its members."""
    from . import looks
    if min_clear is not None and min_clear != config.PEOPLE_MIN_CLEAR:
        return looks.unassigned(st, t0, t1, camera, singles, sort, offset, limit, min_clear)
    ch = chains(st)
    table = looks._identity_table(st)
    allents = _entries(ch, table)
    cams_all = sorted({c for e in allents for c in e["cameras"]})
    keep, hidden = [], 0
    for e in allents:
        if t0 is not None and t1 is not None and not (e["t0"] >= 0 and e["t0"] <= t1 and t0 <= e["t1"]):
            continue
        if camera and camera not in e["cameras"]:
            continue
        if e["kind"] == "single" and e["n"] <= 1 and not singles:
            hidden += 1
            continue
        keep.append(e)
    big = 1 << 40
    if sort == "suggested":
        for e in keep:
            e["rank"] = _cheap_rank(ch, e)
        keep.sort(key=lambda e: (e["rank"], -e["n"], e["t0"] if e["t0"] >= 0 else big, e["members"][0]))
    elif sort == "time":
        keep.sort(key=lambda e: (e["t0"] if e["t0"] >= 0 else big, -e["n"], e["members"][0]))
    elif sort == "camera":
        keep.sort(key=lambda e: (e["cameras"][0] if e["cameras"] else "~", e["t0"] if e["t0"] >= 0 else big,
                                 e["members"][0]))
    else:
        keep.sort(key=lambda e: (-e["n"], e["members"][0]))
    page = keep[offset:offset + limit]
    people, out = [], []
    for e in page:
        key = entry_key(ch, e["members"])
        frags = []
        for m in e["members"]:
            try:
                f = looks.fragment(st, m, table.get(m, ((), ()))[0], table.get(m, ((), ()))[1])
            except KeyError:
                continue
            f["entry"] = key
            frags.append(f)
        people += frags
        item = {"key": key, "kind": e["kind"], "members": [f["identity"] for f in frags], "n": e["n"],
                "n_tracklets": e["n_tracklets"], "t0": e["t0"], "t1": e["t1"], "cameras": e["cameras"],
                "header": _header(ch, e, table) if e["kind"] == "group" else None,
                "strip": _strip(st, ch, e["members"]) if e["kind"] == "group" else None,
                "suggestion": suggest(st, ch, e["members"], admin=admin)}
        out.append(item)
    total_people = sum(len(e["members"]) for e in keep)
    return {"total": total_people, "singles_hidden": hidden, "cameras": cams_all,
            "min_clear": config.PEOPLE_MIN_CLEAR, "offset": offset, "limit": limit, "sort": sort, "people": people,
            "entries": out, "n_entries": len(keep), "groups": sum(e["kind"] == "group" for e in keep),
            "tracked": ch.tracked, "dissolved": ch.dissolved, "epoch": ch.epoch}


def refresh(st: State, keys, admin: bool = False) -> dict:
    """The entries named by key as they are now (a page refreshing suggestions that were pending): {key: {members,
    suggestion} | {gone: true}}."""
    ch = chains(st)
    wanted = set(keys)
    out = {}
    for g in ch.groups:
        k = entry_key(ch, g)
        if k in wanted:
            out[k] = {"members": list(g), "suggestion": suggest(st, ch, g, admin=admin)}
    for m in ch.small:
        if m in ch.group_of:
            continue
        k = entry_key(ch, [m])
        if k in wanted:
            out[k] = {"members": [m], "suggestion": suggest(st, ch, [m], admin=admin)}
    for k in wanted - set(out):
        out[k] = {"gone": True}
    return {"entries": out, "epoch": ch.epoch}
