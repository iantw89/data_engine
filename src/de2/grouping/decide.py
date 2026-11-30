"""The join decision: ONE function from the evidence about a candidate join to JOIN, SUSPECTED or NOTHING (owner's
decision 2026-11-29: appearance is not a special case but part of one picture of what the machine joins, what it only
suspects - shown to a person as a "same person?" comparison - and what it leaves alone).

The rules (``rules.py``) produce EVIDENCE; ``commit.Committer`` measures what stands against a candidate on the groups
as they stand; ``decide`` turns both into the outcome:

| evidence | against | outcome (reason) |
|---|---|---|
| any | a human "not the same" (``said_different``) | NOTHING: a person's statement is never overridden |
| any | measured apart: ``seen_apart`` / ``two_poses`` / ``inconsistent`` / ``clash`` / ``contradicted`` | NOTHING |
| simultaneous (autofit, geometry, colocated), across time unique (handoff, continuation), attach decisive | ``rival`` / ``pooled_below`` (a comparably good alternative) | SUSPECTED (``rival``): left open, as the ambiguity margin always did |
| the same | ``looks_different`` (the two groups' mean appearance, recording model, below DECIDE_LOOKS_DIFFERENT_COS) | SUSPECTED (``looks_different``) |
| the same | nothing | JOIN |
| a person's joined identity whose appearance splits in two groups (``split``) held by at most DECIDE_BRIDGE_MAX machine links | - | SUSPECTED (``looks_different``): the bridge is not kept (withdrawn as a machine un-link) and the two halves are raised as one comparison |
| across time, ambiguous (not the only continuation) | both models agree strongly (DECIDE_ALIKE_RECORDING / _GENERIC) | SUSPECTED (``moves_and_looks_alike``): raised as a comparison ahead of the rest; never an automatic join (about 96 % precision measured on human answers) |
| across time, ambiguous | otherwise | NOTHING |

Without the recording's appearance vectors (no re-id yet, or ``--no-reid``) the appearance rows do not apply: the
decision runs on geometry and the trackers alone (``appearance_pass`` says so in its report).

``appearance_pass(state, author)`` is the decision's appearance part on a state as it is: withdraw the bridges, raise
the comparisons (``questions.raise_suspicion``), each with its reason. It runs after the re-id stage (the pipeline's
``decide`` stage) and again whenever the vectors change, and last in every ``reconcile.apply`` (the change path's, the
admin's). The split rows are applied to a fixed point (at most DECIDE_MAX_ROUNDS rounds: a half that splits again is
cut in the next round), so a second run on the same evidence changes no identity; a prompt is never raised twice for a
pair, and never again once a person answered, skipped or set it aside. A link a human statement supports is never
withdrawn: human links are infinite in the minimum cut, so a person's "same" between the halves keeps them together.

Every machine join path meets the same table: the grouping's commits and reconcile's rerun (``commit.Committer``: a
join a State check refuses as ``looks_different`` is left open and listed), the decisive attach after a person's edit
(``edits.FollowUps``) and ``propose.auto_attach``; ``raise_refused`` turns each such refusal into a "same person?"
comparison of the two groups with the reason (in the grouping, in ``reconcile.apply`` from ``Plan.suspected``, in the
attach paths at once).

``looks_different`` is also a registered State check (geometry3d.register): every merge - the machine's follow-up attach
after an edit, reconcile's re-added links, a human join (where it is a non-blocking warning that ``accept`` passes,
like the geometry warnings) - meets it.
"""
from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass, field

import numpy as np

from .. import config

JOIN, SUSPECTED, NOTHING = "join", "suspected", "nothing"
SIMULTANEOUS = ("autofit", "geometry", "colocated")
ACROSS = ("handoff", "continuation")
MEASURED_APART = ("seen_apart", "two_poses", "inconsistent", "clash", "contradicted")
OPEN = ("rival", "pooled_below", "ambiguous")
# reasons a suspicion is raised with (i18n: prompt.suspect.<reason>)
LOOKS_DIFFERENT, MOVES_AND_LOOKS_ALIKE, RIVAL = "looks_different", "moves_and_looks_alike", "rival"


@dataclass(frozen=True)
class Decision:
    outcome: str
    reason: str | None = None


def decide(kind: str, against: str | None = None, split: bool = False, alike: bool | None = None) -> Decision:
    """The table of the module docstring. ``kind``: the rule that produced the evidence, or ``across_ambiguous``;
    ``against``: what the planner / the State's checks found (None: nothing); ``split``: the joined identity's
    appearance splits in two groups held by a weak bridge; ``alike``: both appearance models agree strongly (None:
    no vectors)."""
    if against is not None:
        against = against.split(":")[-1]  # "state:<kind>": what the State's checks refused
    if against in ("said_different", "different"):
        return Decision(NOTHING, "said_different")
    if against in MEASURED_APART:
        return Decision(NOTHING, against)
    if kind == "across_ambiguous":
        return Decision(SUSPECTED, MOVES_AND_LOOKS_ALIKE) if alike else Decision(NOTHING, None)
    if against in OPEN:
        return Decision(SUSPECTED, RIVAL)
    if against == LOOKS_DIFFERENT:
        return Decision(SUSPECTED, LOOKS_DIFFERENT)
    if against is not None:
        return Decision(NOTHING, against)
    if split:
        return Decision(SUSPECTED, LOOKS_DIFFERENT)
    return Decision(JOIN, None)


# --------------------------------------------------------------------------- appearance per tracklet / group
class Looks:
    """Mean appearance vectors of tracklets (both models; dets in no identity's flags OUT left out), computed per
    tracklet on demand and cached by the tracklet's content (its detections), so a cut or a verdict recomputes only
    what changed. One per State and vector set."""

    def __init__(self, state, vectors: dict):
        self.st = state
        self.models = {}
        for m, (det, vec) in vectors.items():
            det = np.asarray(det, np.int64)
            pos = np.full(state.n_det, -1, np.int64)
            ok = det < state.n_det
            pos[det[ok]] = np.flatnonzero(ok)
            self.models[m] = (pos, vec)
        self._cache: dict = {}
        self._lock = threading.Lock()

    def tracklet(self, model: str, t: int):
        """(sum (D,) float64, count) of the tracklet's vectors; (None, 0) without any."""
        from ..state import OUT
        if model not in self.models:
            return None, 0
        d = np.asarray(self.st.dets_of(int(t)), np.int64)
        key = (model, int(t), len(d), int(d[0]) if len(d) else -1, int(d[-1]) if len(d) else -1,
               int(self.st.flags[d].sum()) if len(d) else 0)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        pos, vec = self.models[model]
        d = d[(self.st.flags[d] & OUT) == 0] if len(d) else d
        p = pos[d] if len(d) else d
        p = np.sort(p[p >= 0])
        if not len(p):
            out = (None, 0)
        else:
            x = np.asarray(vec[p], np.float32)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
            out = (x.sum(axis=0).astype(np.float64), int(len(p)))
        with self._lock:
            self._cache[key] = out
        return out

    def group(self, model: str, tracklets):
        """(unit mean (D,), count) of a group of tracklets; (None, 0) without vectors."""
        s, n = None, 0
        for t in tracklets:
            v, k = self.tracklet(model, t)
            if k:
                s = v.copy() if s is None else s + v
                n += k
        if not n:
            return None, 0
        norm = float(np.linalg.norm(s))
        return (s / norm if norm > 1e-9 else None), n

    def examples(self, model: str, tracklets, mean, k: int = 3) -> list[int]:
        """Up to `k` detections of the group, each the one nearest the group's mean in its tracklet, from the `k`
        tracklets whose best is nearest (what a warning shows: typical views, from different tracklets)."""
        from ..state import OUT
        pos, vec = self.models[model]
        best = []
        for t in tracklets:
            d = np.asarray(self.st.dets_of(int(t)), np.int64)
            d = d[(self.st.flags[d] & OUT) == 0]
            p = pos[d]
            keep = p >= 0
            if not keep.any():
                continue
            x = np.asarray(vec[p[keep]], np.float32)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
            s = x @ mean
            j = int(np.argmax(s))
            best.append((-float(s[j]), int(d[keep][j])))
        return [d for _s, d in sorted(best)[:k]]

    def example(self, model: str, tracklets, mean) -> int | None:
        """The detection of the group whose vector is nearest its mean."""
        got = self.examples(model, tracklets, mean, 1)
        return got[0] if got else None


_looks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_looks_lock = threading.Lock()


def _vectors_key(state):
    """What identifies the vector set on disk (the dense manifest's and the sparse cache's modification times)."""
    from pathlib import Path
    root = Path(state.ws.cache) / "appearance"
    out = []
    for p in (root / "dense" / "manifest.json", root / "sources.json"):
        try:
            out.append(p.stat().st_mtime_ns)
        except OSError:
            out.append(None)
    return tuple(out)


def looks_of(state, vectors: dict | None = None) -> Looks | None:
    """The Looks of a State (vectors from ``appearance.load`` unless given), None when the recording's model has no
    vectors. Rebuilt when the vector files change."""
    with _looks_lock:
        held = _looks.get(state)
    key = _vectors_key(state)
    if vectors is None and held is not None and held[0] == key:
        return held[1]
    if vectors is None:
        from .. import appearance
        try:
            vectors = appearance.load(state)
        except Exception:  # vectors are optional evidence; without them the decision runs on geometry alone
            vectors = {}
    lk = Looks(state, vectors) if "recording" in vectors else None
    with _looks_lock:
        _looks[state] = (key, lk)
    return lk


def install(state, vectors: dict | None) -> Looks | None:
    """Use these vectors for `state` (tests, measurements on copies); None removes them."""
    lk = Looks(state, vectors) if vectors and "recording" in vectors else None
    with _looks_lock:
        _looks[state] = (_vectors_key(state), lk)
    return lk


# --------------------------------------------------------------------------- the State check
def looks_different(state, tracklets_a, tracklets_b) -> dict | None:
    """State check (registered by geometry3d.register): the two groups' mean appearance by the recording's model,
    each with >= DECIDE_CHECK_MIN_VECTORS vectors, has cosine below DECIDE_LOOKS_DIFFERENT_COS -> {kind:
    'looks_different', detail: {similarity, threshold, vectors: [a, b], example: {a: [det], b: [det]}}}. A machine merge
    it meets is refused (a suspicion, not a join); a human join gets it as a warning that accept passes."""
    lk = looks_of(state)
    if lk is None:
        return None
    ma, na = lk.group("recording", tracklets_a)
    mb, nb = lk.group("recording", tracklets_b)
    if ma is None or mb is None or min(na, nb) < config.DECIDE_CHECK_MIN_VECTORS:
        return None
    sim = float(ma @ mb)
    if sim >= config.DECIDE_LOOKS_DIFFERENT_COS:
        return None
    ea, eb = lk.examples("recording", tracklets_a, ma), lk.examples("recording", tracklets_b, mb)
    return {"kind": LOOKS_DIFFERENT,
            "detail": {"similarity": round(sim, 3), "threshold": config.DECIDE_LOOKS_DIFFERENT_COS,
                       "vectors": [int(na), int(nb)], "model": "recording", "example": {"a": ea, "b": eb}}}


def raise_refused(state, pairs, author: str, cause: int | None = None) -> int:
    """Machine merges the decision called SUSPECTED because a State check refused them (``looks_different``: the
    grouping's commits, the decisive attach after a person's edit): raise the two groups as a "same person?" comparison
    with the reason. `pairs`: [(det a, det b, reason)]. Returns the number of prompts raised."""
    from .. import questions
    n, seen = 0, set()
    for a, b, why in pairs:
        if why != LOOKS_DIFFERENT:
            continue
        ta, tb = int(state.tracklet_of[int(a)]), int(state.tracklet_of[int(b)])
        ia = state.identity_of(ta) if ta >= 0 else None
        ib = state.identity_of(tb) if tb >= 0 else None
        if ia is None or ib is None or ia == ib or (min(ia, ib), max(ia, ib)) in seen:
            continue
        seen.add((min(ia, ib), max(ia, ib)))
        sim = None
        lk = looks_of(state)
        if lk is not None:
            ma, _ = lk.group("recording", state.tracklets_of(ia))
            mb, _ = lk.group("recording", state.tracklets_of(ib))
            sim = round(float(ma @ mb), 3) if ma is not None and mb is not None else None
        n += len(questions.raise_suspicion(state, author, [{"from": ib, "identity": ia}], LOOKS_DIFFERENT,
                                           cause=cause, values={"similarity": sim}))
    return n


# --------------------------------------------------------------------------- the two-group test of one identity
def two_groups(X: np.ndarray, w: np.ndarray, iters: int = 25):
    """Weighted spherical 2-means on unit rows (the purity study's test, docs/REDESIGN.md section 13):
    (labels, separation 1 - cos(centres), minority weight share). Deterministic starts."""
    k = len(X)
    if k < 2:
        return np.zeros(k, int), 0.0, 0.0
    S = X @ X.T
    i0 = int(np.argmax(w))
    seeds = [(i0, int(np.argmin(S[i0])))]
    rng = np.random.default_rng(0)
    for _ in range(4):
        a, b = rng.choice(k, 2, replace=False)
        seeds.append((int(a), int(b)))
    best = None
    for a, b in seeds:
        c = np.stack([X[a], X[b]])
        for _ in range(iters):
            lab = np.argmax(X @ c.T, axis=1)
            new = []
            for j in (0, 1):
                s = (X[lab == j] * w[lab == j, None]).sum(0)
                n = np.linalg.norm(s)
                new.append(s / n if n > 1e-9 else c[j])
            new = np.stack(new)
            if np.allclose(new, c):
                break
            c = new
        lab = np.argmax(X @ c.T, axis=1)
        if lab.min() == lab.max():
            continue
        inertia = float((w * (1 - np.max(X @ c.T, axis=1))).sum())
        if best is None or inertia < best[0]:
            best = (inertia, c, lab)
    if best is None:
        return np.zeros(k, int), 0.0, 0.0
    _, c, lab = best
    W = w.sum()
    return lab, float(1 - c[0] @ c[1]), float(min(w[lab == 0].sum(), w[lab == 1].sum()) / W)


@dataclass
class Split:
    identity: int
    score: float  # separation x min(1, minority share / DECIDE_SPLIT_MIN_SHARE)
    major: list
    minor: list
    bridge: list = field(default_factory=list)  # machine edge ids
    cut: float = 0.0  # links to cut (inf: a human link or many links hold the halves)
    bridge_rules: dict = field(default_factory=dict)


def splits(state, lk: Looks) -> list[Split]:
    """Every identity whose appearance splits in two groups (score >= DECIDE_SPLIT_SCORE, >= DECIDE_SPLIT_MIN_CLEAR clear
    detections, >= 2 tracklets with >= DECIDE_SPLIT_MIN_VECTORS vectors), with the minimum cut of its links between the
    two groups (human links infinite; a machine link counts 1)."""
    from ..graph import INF, min_cut
    out = []
    with state.lock:
        members = {i: sorted(m) for i, m in state._members.items() if len(m) >= 2}
        edges = [(e.id, e.ta, e.tb, e.source, e.score) for e in state._edges.values()
                 if e.active and e.kind == "same" and e.ta != e.tb]
    owner = {t: i for i, m in members.items() for t in m}
    by_ident: dict = {}
    for eid, ta, tb, src, sc in edges:
        i = owner.get(ta)
        if i is not None and owner.get(tb) == i:
            by_ident.setdefault(i, []).append((eid, ta, tb, src, sc))
    for i in sorted(members):
        mem = members[i]
        if state.identity_summary(i)["n_clear"] < config.DECIDE_SPLIT_MIN_CLEAR:
            continue
        rows, keep = [], []
        for t in mem:
            v, n = lk.tracklet("recording", t)
            if n >= config.DECIDE_SPLIT_MIN_VECTORS:
                rows.append((v / max(np.linalg.norm(v), 1e-9), n))
                keep.append(t)
        if len(rows) < 2:
            continue
        X = np.stack([r[0] for r in rows])
        w = np.array([r[1] for r in rows], float)
        lab, sep, share = two_groups(X, w)
        score = sep * min(1.0, share / config.DECIDE_SPLIT_MIN_SHARE)
        if score < config.DECIDE_SPLIT_SCORE:
            continue
        A = [t for t, l in zip(keep, lab) if l == 0]
        B = [t for t, l in zip(keep, lab) if l == 1]
        if w[lab == 0].sum() < w[lab == 1].sum():
            A, B = B, A
        es = by_ident.get(i, [])
        caps = [(ta, tb, INF if src == "human" else 1.0) for _e, ta, tb, src, _s in es]
        val, small, _large = min_cut(mem, caps, A, B)
        side = set(small)
        bridge = [e for e in es if (e[1] in side) != (e[2] in side)]
        rules: dict = {}
        for e in bridge:
            rules[e[3]] = rules.get(e[3], 0) + 1
        out.append(Split(i, round(score, 4), sorted(side), sorted(set(mem) - side), [e[0] for e in bridge],
                         float(val), rules))
    return out


# --------------------------------------------------------------------------- the decision's appearance part
def appearance_pass(state, author: str = "decide", vectors: dict | None = None, raise_prompts: bool = True) -> dict:
    """Withdraw the weak bridges of identities whose appearance splits (SUSPECTED looks_different) and raise the
    comparisons; raise the across-time suspicions (moves_and_looks_alike). Returns the report."""
    from .. import questions

    lk = install(state, vectors) if vectors is not None else looks_of(state)
    if lk is None:
        return {"vectors": False, "message": "no appearance vectors of the recording's model: geometry alone decided"}
    report = {"vectors": True, "flagged": 0, "bridges_withdrawn": 0, "links_withdrawn": 0, "held_by_many": 0,
              "held_by_human": 0, "prompts": {LOOKS_DIFFERENT: 0, MOVES_AND_LOOKS_ALIKE: 0}, "bridge_rules": {},
              "splits": []}
    # to a fixed point: a half that itself splits is cut in the next round, so that running the pass again on the same
    # evidence changes nothing (a rerun changes no identity)
    report["rounds"] = 0
    seen_held: set = set()
    for _round in range(config.DECIDE_MAX_ROUNDS):
        report["rounds"] += 1
        if not _split_round(state, lk, author, report, seen_held, raise_prompts, questions):
            break
    _across_time(state, lk, author, report, raise_prompts, questions)
    return report


def _split_round(state, lk, author, report, seen_held, raise_prompts, questions) -> int:
    """One round of the split rows of the table; returns the number of bridges withdrawn."""
    found = splits(state, lk)
    cut = 0
    for sp in found:
        key = (sp.identity, tuple(sp.major), tuple(sp.minor))
        if key in seen_held:
            continue
        report["flagged"] += 1
        d = decide("geometry", split=sp.cut <= config.DECIDE_BRIDGE_MAX)
        row = {"identity": sp.identity, "score": sp.score, "cut": sp.cut, "rules": sp.bridge_rules,
               "outcome": d.outcome}
        report["splits"].append(row)
        if sp.cut == float("inf"):
            report["held_by_human"] += 1
            seen_held.add(key)
            continue
        if d.outcome != SUSPECTED:
            report["held_by_many"] += 1
            seen_held.add(key)
            continue
        out = state.retract_edges(sp.bridge, author, source="machine:decide",
                                  context={"decide": LOOKS_DIFFERENT, "identity": sp.identity, "score": sp.score})
        if out.status != "applied":
            seen_held.add(key)
            continue
        cut += 1
        row["evidence"], row["edges"] = out.evidence_id, list(sp.bridge)
        row["dets"] = [int(state.dets_of(sp.major[0])[0]), int(state.dets_of(sp.minor[0])[0])]  # one of each half
        report["bridges_withdrawn"] += 1
        report["links_withdrawn"] += len(sp.bridge)
        for k, v in sp.bridge_rules.items():
            report["bridge_rules"][k] = report["bridge_rules"].get(k, 0) + v
        ia, ib = state.identity_of(sp.major[0]), state.identity_of(sp.minor[0])
        row["halves"] = [ia, ib]
        if raise_prompts and ia is not None and ib is not None and ia != ib:
            ma, _ = lk.group("recording", state.tracklets_of(ia))
            mb, _ = lk.group("recording", state.tracklets_of(ib))
            sim = round(float(ma @ mb), 3) if ma is not None and mb is not None else None
            got = questions.raise_suspicion(state, author, [{"from": ia, "identity": ib}], LOOKS_DIFFERENT,
                                            cause=out.evidence_id, values={"similarity": sim})
            report["prompts"][LOOKS_DIFFERENT] += len(got)
    return cut


def _across_time(state, lk, author, report, raise_prompts, questions) -> None:
    """Across time: the continuations that are not the only one; both models agree strongly -> a suspicion."""
    from ..geometry3d import Geometry
    from . import rules as R
    from . import tracks3d
    if "generic" in lk.models:
        g = Geometry.of(state)
        amb: list = []
        R.continuation(tracks3d(state, g, want_joints=False), ambiguous=amb)
        seen = set()
        for a, b, gap, dist in amb:
            ia = state.identity_of(int(state.tracklet_of[a]))
            ib = state.identity_of(int(state.tracklet_of[b]))
            if ia is None or ib is None or ia == ib or (ia, ib) in seen:
                continue
            seen.add((ia, ib))
            sims = {}
            for m in ("recording", "generic"):
                ma, na = lk.group(m, state.tracklets_of(ia))
                mb, nb = lk.group(m, state.tracklets_of(ib))
                sims[m] = float(ma @ mb) if ma is not None and mb is not None and min(na, nb) >= \
                    config.DECIDE_CHECK_MIN_VECTORS else None
            alike = sims["recording"] is not None and sims["generic"] is not None and \
                sims["recording"] >= config.DECIDE_ALIKE_RECORDING and sims["generic"] >= config.DECIDE_ALIKE_GENERIC
            if decide("across_ambiguous", alike=alike).outcome == SUSPECTED and raise_prompts:
                got = questions.raise_suspicion(state, author, [{"from": ia, "identity": ib}], MOVES_AND_LOOKS_ALIKE,
                                                values={"similarity": round(sims["recording"], 3),
                                                        "gap_s": round(float(gap), 1),
                                                        "distance_m": round(float(dist), 2)})
                report["prompts"][MOVES_AND_LOOKS_ALIKE] += len(got)
