"""Deciding and committing the proposers' candidates through ``State.add_machine_edges`` (the State's checks apply at
every merge: an active ``different``, seen apart, two poses, inconsistent).

The planner keeps, for the groups as they stand (the State's identities, then its own merges of the pass), the pooled
two-view evidence between every two groups and which groups clash. A candidate is judged when its turn comes:

* conflict (refused for good - groups only grow): the two groups hold tracklets of one camera at the same instants
  that are not a double detection, at >= APART_MIN_INSTANTS of them (``clash``: the State's own two-poses test and the
  same-time rule count the same way; fewer is a tracker's overlap at a handoff, not two people), or their pooled two-view evidence contradicts (``contradicted``: >=
  GROUP_MIN_SAMPLES samples, at most CONSISTENT_CONTRADICT within 4 accept units);
* geometry only - pooled support: every cross-camera pair of the two groups, pooled, must still have >= GROUP_SUPPORT
  within 2 units (N-view consistency: three agreeing views must not hide a fourth that is someone else); else
  ``pooled_below``, judged again in the next pass;
* geometry only - a comparably good rival: another candidate of either tracklet whose group could still hold that
  tracklet but not this candidate's other group, and whose pooled share is not GROUP_MARGIN lower (and not clearly
  worse by mean residual when this one is strong): left AMBIGUOUS - a proposal for a person - unless a later merge
  eliminates the rival (its group comes to conflict with the tracklet's), which the next pass sees.

A pass takes the candidates best score first (ties by tracklet ids), merges the accepted ones in its tables at once
(so later candidates are judged on the grown groups) and commits them as ONE ``add_machine_edges`` call; the tables
are then read again from the State (its refusals are final for that candidate). Passes repeat while one commits (at
most GROUP_MAX_ROUNDS). Same inputs, same order, same result.

Every link a rule supports is kept, not only the ones that merge (owner's decision 2026-11-29): a candidate whose two
tracklets are already in one identity of the State is a SUPPORTING link, stored with its own score in the same
``add_machine_edges`` call (one edge per tracklet pair per rule; a pair that already has an active edge of the rule is
not stored twice). The State checks only merges, so a supporting link costs no check and cannot violate one. The
identities are the same as with merging links only; what changes is the redundancy of the evidence: a later
"this tracklet is not this person" takes out that tracklet and its links, and the rest of the person stays together
wherever direct links join its members. A candidate whose groups were merged by an earlier candidate of the SAME
pass waits for the next pass (that merge may still be refused by the State). Counts: ``committed`` (merging) and
``supporting``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .. import config
from .decide import decide
from .rules import Candidates

SHIFT = 1 << 31
F_N, F_1, F_2, F_4, F_U = range(5)


def group_ids(state, n_tracklets: int) -> np.ndarray:
    """Identity id of every tracklet (-1: in no identity), from the State."""
    gid = np.full(n_tracklets, -1, np.int64)
    with state.lock:
        for i, members in state._members.items():
            if members:
                gid[list(members)] = i
    return gid


class Tables:
    """Pooled evidence and clashes between groups, merged incrementally (the old association's neighbour tables)."""

    def __init__(self, gid: np.ndarray, cells, clash_a: np.ndarray, clash_b: np.ndarray):
        self.gid = gid
        self.parent: dict = {}
        self.nb: dict = {}
        self.cl: dict = {}
        ga, gb = gid[cells.a], gid[cells.b]
        ok = (ga >= 0) & (gb >= 0) & (ga != gb)
        lo, hi = np.minimum(ga[ok], gb[ok]), np.maximum(ga[ok], gb[ok])
        key = lo * SHIFT + hi
        u, inv = np.unique(key, return_inverse=True)
        cols = [np.bincount(inv, weights=np.asarray(x)[ok].astype(np.float64), minlength=len(u))
                for x in (cells.n, cells.n1, cells.n2, cells.n4, cells.sum_u)]
        mat = np.stack(cols, axis=1) if len(u) else np.zeros((0, 5))
        for k, row in zip((u).tolist(), mat):
            x, y = k >> 31, k & (SHIFT - 1)
            self.nb.setdefault(x, {})[y] = row
            self.nb.setdefault(y, {})[x] = row
        ca, cb = gid[clash_a], gid[clash_b]
        okc = (ca >= 0) & (cb >= 0) & (ca != cb)
        for x, y in zip(ca[okc].tolist(), cb[okc].tolist()):
            self.cl.setdefault(x, set()).add(y)
            self.cl.setdefault(y, set()).add(x)

    def find(self, x: int) -> int:
        p = self.parent
        while p.get(x, x) != x:
            p[x] = p.get(p[x], p[x])
            x = p[x]
        return x

    def group(self, tracklet: int) -> int:
        g = int(self.gid[tracklet])
        return -1 if g < 0 else self.find(g)

    def pooled(self, x: int, y: int):
        return self.nb.get(x, {}).get(y)

    def conflict(self, x: int, y: int) -> str | None:
        if y in self.cl.get(x, ()):
            return "clash"
        row = self.pooled(x, y)
        if row is not None and row[F_N] >= config.GROUP_MIN_SAMPLES and \
                row[F_4] / row[F_N] <= config.CONSISTENT_CONTRADICT:
            return "contradicted"
        return None

    def merge(self, x: int, y: int) -> int:
        """Union of two roots; the one with more neighbours keeps its tables."""
        if len(self.nb.get(x, ())) + len(self.cl.get(x, ())) < len(self.nb.get(y, ())) + len(self.cl.get(y, ())):
            x, y = y, x
        self.parent[y] = x
        nx, ny = self.nb.setdefault(x, {}), self.nb.pop(y, {})
        nx.pop(y, None)
        ny.pop(x, None)
        for o, row in ny.items():
            new = nx[o] + row if o in nx else row
            nx[o] = new
            no = self.nb[o]
            no.pop(y, None)
            no[x] = new
        cx, cy = self.cl.setdefault(x, set()), self.cl.pop(y, set())
        cx.discard(y)
        cy.discard(x)
        for o in cy:
            cx.add(o)
            s = self.cl[o]
            s.discard(y)
            s.add(x)
        return x


@dataclass
class RuleReport:
    rule: str
    proposed: int = 0
    committed: int = 0
    supporting: int = 0
    redundant: int = 0  # supporting candidates not stored again: the pair already has an active link of this rule
    refused: dict = field(default_factory=dict)
    ambiguous: int = 0
    pooled_below: int = 0
    rounds: int = 0
    seconds: float = 0.0
    state_s: float = 0.0
    examples: list = field(default_factory=list)
    decisions: dict = field(default_factory=dict)  # 'outcome:reason' -> count (grouping.decide)

    def note(self, d) -> None:
        k = f"{d.outcome}:{d.reason}" if d.reason else d.outcome
        self.decisions[k] = self.decisions.get(k, 0) + 1

    def as_dict(self) -> dict:
        return {"decisions": dict(sorted(self.decisions.items())), "proposed": self.proposed, "committed": self.committed, "supporting": self.supporting,
                "redundant": self.redundant,
                "refused": dict(sorted(self.refused.items())), "ambiguous": self.ambiguous,
                "pooled_below": self.pooled_below, "rounds": self.rounds, "seconds": round(self.seconds, 2),
                "state_s": round(self.state_s, 2), "examples": self.examples[:5]}


class Committer:
    """Decides and commits candidates of one grouping (holds the measured tables)."""

    def __init__(self, state, cells, clash: dict, n_tracklets: int, author: str = "grouping", context=None,
                 follows=None):
        self.st = state
        self.follows = follows  # the answer these commits follow up (undoing it withdraws them); None: none
        self.cells = cells
        ck = sorted(k for k, v in clash.items() if v[1] >= config.APART_MIN_INSTANTS)
        self.clash_a = np.array([k[0] for k in ck], np.int64)
        self.clash_b = np.array([k[1] for k in ck], np.int64)
        self.n_tl = n_tracklets
        self.author = author
        self.context = context
        self.log: list = []  # committed links: (rule, a, b, score, pass, measures)
        self.reports: dict = {}
        self.left: dict = {}  # rule -> [(a, b, score, why)] candidates left open (ambiguous / pooled below)
        self.touched: set = set()  # identities changed by the commits (cleared by the caller)
        self.clash_refused: list = []  # (tracklet a, tracklet b) of candidates refused for a clash (cut on demand)

    def tables(self) -> Tables:
        return Tables(group_ids(self.st, self.n_tl), self.cells, self.clash_a, self.clash_b)

    def run(self, cand: Candidates, rivals: bool = False, pooled_support: bool = False, rounds: int | None = None,
            report: RuleReport | None = None) -> RuleReport:
        started = time.perf_counter()
        st = self.st
        rep = report or RuleReport(cand.rule)
        tl_of = st.tracklet_of
        ta = tl_of[cand.a].astype(np.int64)
        tb = tl_of[cand.b].astype(np.int64)
        # one candidate per tracklet pair (the best scored; ties: smallest anchors)
        lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
        pk = lo * SHIFT + hi
        order = np.lexsort((cand.b, cand.a, -cand.score, pk))
        first = order[np.r_[True, pk[order][1:] != pk[order][:-1]]] if len(order) else order
        valid = first[(ta[first] >= 0) & (tb[first] >= 0) & (ta[first] != tb[first])]
        valid = valid[np.lexsort((tb[valid], ta[valid], -cand.score[valid]))]  # the order of every pass
        cand = cand.take(valid)
        ta, tb = ta[valid], tb[valid]
        rep.proposed += len(cand)
        done = np.zeros(len(cand), bool)
        adj: dict = {}
        if rivals:
            for i, (x, y) in enumerate(zip(ta.tolist(), tb.tolist())):
                adj.setdefault(x, []).append(i)
                adj.setdefault(y, []).append(i)
        state_open = {}
        linked = self._linked(cand.rule)
        for r in range(rounds or config.GROUP_MAX_ROUNDS):
            T = self.tables()
            edges, chosen, support, held = [], [], [], []
            state_open = {}
            for i in np.flatnonzero(~done).tolist():
                x, y = T.group(int(ta[i])), T.group(int(tb[i]))
                if x < 0 or y < 0:
                    done[i] = True
                    rep.refused["flagged"] = rep.refused.get("flagged", 0) + 1
                    continue
                if x == y:
                    if T.gid[int(ta[i])] != T.gid[int(tb[i])]:
                        held.append(i)  # joined by a merge of this pass: judged again in the next one
                        continue
                    done[i] = True
                    pair = (min(int(ta[i]), int(tb[i])), max(int(ta[i]), int(tb[i])))
                    if pair in linked:
                        rep.redundant += 1
                        continue
                    linked.add(pair)
                    support.append((int(cand.a[i]), int(cand.b[i]), round(max(float(cand.score[i]), 1e-6), 6)))
                    continue
                c = T.conflict(x, y)
                if c:
                    done[i] = True
                    if c == "clash":
                        self.clash_refused.append((int(ta[i]), int(tb[i])))
                    rep.note(decide(cand.rule, against=c))
                    rep.refused[c] = rep.refused.get(c, 0) + 1
                    continue
                score = float(cand.score[i])
                if pooled_support:
                    row = T.pooled(x, y)
                    if row is None or row[F_N] < config.GROUP_MIN_SAMPLES or row[F_2] / row[F_N] < config.GROUP_SUPPORT:
                        state_open[i] = "pooled_below"
                        rep.note(decide(cand.rule, against="pooled_below"))
                        continue
                    score = float(row[F_2] / row[F_N])
                    if rivals and self._rival(T, i, x, y, row, ta, tb, adj, done):
                        state_open[i] = "ambiguous"
                        rep.note(decide(cand.rule, against="rival"))
                        continue
                T.merge(x, y)
                edges.append((int(cand.a[i]), int(cand.b[i]), round(max(score, 1e-6), 6)))
                chosen.append(i)
            if not edges and not support:
                break
            t = time.perf_counter()
            out = st.add_machine_edges(cand.rule, edges + support, author=self.author, checks=True,
                                       context=self.context, follows=self.follows)
            rep.state_s += time.perf_counter() - t
            rep.rounds += 1
            self.touched |= {int(x) for x in out.changes.get("identities", ())}
            skipped = {(int(a), int(b)): kind for a, b, _, kind in out.changes.get("skipped", [])}
            for i, (a, b, s) in zip(chosen, edges):
                done[i] = True
                kind = skipped.get((a, b))
                if kind is not None:
                    rep.note(decide(cand.rule, against=f"state:{kind}"))
                    rep.refused[f"state:{kind}"] = rep.refused.get(f"state:{kind}", 0) + 1
                    continue
                rep.note(decide(cand.rule))
                rep.committed += 1
                linked.add((min(int(ta[i]), int(tb[i])), max(int(ta[i]), int(tb[i]))))
                self.log.append((cand.rule, a, b, s, r, {n: v[i] for n, v in cand.measures.items()}))
                if len(rep.examples) < 5:
                    rep.examples.append({"a": a, "b": b, "score": s, "why": cand.explain(i)})
            rep.supporting += sum(1 for a, b, _s in support if (a, b) not in skipped)
            if not edges and not held:
                break
        # what is left open whose two tracklets the passes put in one identity anyway: a supporting link
        gid = group_ids(st, self.n_tl)
        support = []
        for i in np.flatnonzero(~done).tolist():
            x, y = int(gid[int(ta[i])]), int(gid[int(tb[i])])
            pair = (min(int(ta[i]), int(tb[i])), max(int(ta[i]), int(tb[i])))
            if x < 0 or x != y:
                continue
            done[i] = True
            state_open.pop(i, None)
            if pair in linked:
                rep.redundant += 1
                continue
            linked.add(pair)
            support.append((int(cand.a[i]), int(cand.b[i]), round(max(float(cand.score[i]), 1e-6), 6)))
        if support:
            t = time.perf_counter()
            out = st.add_machine_edges(cand.rule, support, author=self.author, checks=True, context=self.context,
                                       follows=self.follows)
            rep.state_s += time.perf_counter() - t
            skipped = {(int(a), int(b)) for a, b, _, _k in out.changes.get("skipped", [])}
            rep.supporting += sum(1 for a, b, _s in support if (a, b) not in skipped)
        rep.ambiguous += sum(1 for v in state_open.values() if v == "ambiguous")
        rep.pooled_below += sum(1 for v in state_open.values() if v == "pooled_below")
        self.left.setdefault(cand.rule, []).extend(
            (int(cand.a[i]), int(cand.b[i]), float(cand.score[i]), why) for i, why in sorted(state_open.items()))
        rep.seconds += time.perf_counter() - started
        self.reports[cand.rule] = rep
        return rep

    def _linked(self, rule: str) -> set:
        """Tracklet pairs that already hold an active edge of this rule (one link per pair per rule)."""
        source = f"machine:{rule}"
        with self.st.lock:
            return {(min(e.ta, e.tb), max(e.ta, e.tb)) for e in self.st._edges.values()
                    if e.active and e.kind == "same" and e.source == source and e.ta != e.tb}

    def _rival(self, T: Tables, i: int, x: int, y: int, mine, ta, tb, adj, done) -> bool:
        """Has candidate i (groups x, y; pooled row `mine`) a comparably good rival (module docstring)?"""
        mine_f1, mine_f2 = mine[F_1] / mine[F_N], mine[F_2] / mine[F_N]
        mine_mu = mine[F_U] / mine[F_N]
        for atom, g_atom, g_partner in ((int(ta[i]), x, y), (int(tb[i]), y, x)):
            for j in adj.get(atom, ()):
                if j == i or done[j]:
                    continue
                other = int(tb[j]) if int(ta[j]) == atom else int(ta[j])
                go = T.group(other)
                if go < 0 or go in (g_atom, g_partner):
                    continue
                if T.conflict(g_atom, go):
                    continue  # eliminated: the rival's group can no longer hold this tracklet
                if not T.conflict(go, g_partner):
                    continue  # compatible with the partner: all three may be one object
                theirs = T.pooled(g_atom, go)
                if theirs is None or theirs[F_N] <= 0:
                    continue
                f2 = theirs[F_2] / theirs[F_N]
                mu = theirs[F_U] / theirs[F_N]
                if f2 <= mine_f2 - config.GROUP_MARGIN or (mine_f1 >= config.GROUP_STRONG and mu >= 2.0 * mine_mu + 0.25):
                    continue
                return True
        return False
