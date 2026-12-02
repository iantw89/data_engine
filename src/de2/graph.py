"""Small graph helpers for de2.state: union-find and an s-t minimum cut (Dinic). Standard library only."""
from __future__ import annotations

from collections import deque

INF = float("inf")
EPS = 1e-9


class UnionFind:
    """Union-find over hashable keys. `union` attaches the second root under the first."""

    def __init__(self):
        self.parent: dict = {}

    def add(self, k) -> None:
        self.parent.setdefault(k, k)

    def find(self, k):
        p = self.parent
        if k not in p:
            p[k] = k
            return k
        root = k
        while p[root] != root:
            root = p[root]
        while p[k] != root:
            p[k], k = root, p[k]
        return root

    def union(self, keep, other):
        """Merge the sets of two roots (or members); the root of `keep` stays the root."""
        a, b = self.find(keep), self.find(other)
        if a != b:
            self.parent[b] = a
        return a


class _Dinic:
    def __init__(self, n: int):
        self.n = n
        self.g: list[list[int]] = [[] for _ in range(n)]
        self.to: list[int] = []
        self.cap: list[float] = []

    def add(self, u: int, v: int, c_uv: float, c_vu: float = 0.0) -> None:
        self.g[u].append(len(self.to))
        self.to.append(v)
        self.cap.append(c_uv)
        self.g[v].append(len(self.to))
        self.to.append(u)
        self.cap.append(c_vu)

    def _levels(self, s: int) -> list[int]:
        level = [-1] * self.n
        level[s] = 0
        q = deque([s])
        g, to, cap = self.g, self.to, self.cap
        while q:
            u = q.popleft()
            for e in g[u]:
                v = to[e]
                if level[v] < 0 and cap[e] > EPS:
                    level[v] = level[u] + 1
                    q.append(v)
        return level

    def _augment(self, s: int, t: int, level: list[int], it: list[int]) -> float:
        g, to, cap = self.g, self.to, self.cap
        path: list[int] = []
        u = s
        while True:
            if u == t:
                f = min(cap[e] for e in path)
                if f == INF:
                    return INF
                for e in path:
                    cap[e] -= f
                    cap[e ^ 1] += f
                return f
            advanced = False
            gu = g[u]
            while it[u] < len(gu):
                e = gu[it[u]]
                v = to[e]
                if cap[e] > EPS and level[v] == level[u] + 1:
                    path.append(e)
                    u = v
                    advanced = True
                    break
                it[u] += 1
            if not advanced:
                if not path:
                    return 0.0
                level[u] = -1  # dead end for this phase
                e = path.pop()
                u = to[e ^ 1]
                it[u] += 1

    def maxflow(self, s: int, t: int) -> float:
        flow = 0.0
        while True:
            level = self._levels(s)
            if level[t] < 0:
                return flow
            it = [0] * self.n
            while True:
                f = self._augment(s, t, level, it)
                if f == INF:
                    return INF
                if f <= EPS:
                    break
                flow += f

    def reach_from(self, s: int) -> set[int]:
        seen = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for e in self.g[u]:
                v = self.to[e]
                if v not in seen and self.cap[e] > EPS:
                    seen.add(v)
                    q.append(v)
        return seen

    def reach_to(self, t: int) -> set[int]:
        """Nodes that can still reach t in the residual graph."""
        seen = {t}
        q = deque([t])
        while q:
            v = q.popleft()
            for e in self.g[v]:
                u = self.to[e]  # arc e: v -> u; its reverse e^1 is u -> v
                if u not in seen and self.cap[e ^ 1] > EPS:
                    seen.add(u)
                    q.append(u)
        return seen


class CutNetwork:
    """The network of `min_cut` built ONCE for many cut values over the same graph with different sources and sinks
    (the same-time rule's orientation compares two cut values per colour component: felix's Person 5 asked ~200 on
    one 3,300-tracklet graph). `value(sources, sinks)` builds exactly the network `min_cut` would - the same arcs in the
    same order - from a copy of the shared part, so it returns the same float as `min_cut(...)[0]`, bit for bit."""

    def __init__(self, nodes, edges):
        self.nodes = list(nodes)
        self.index = {x: i for i, x in enumerate(self.nodes)}
        caps: dict[tuple[int, int], float] = {}
        for u, v, c in edges:
            iu, iv = self.index[u], self.index[v]
            if iu == iv:
                continue
            key = (iu, iv) if iu < iv else (iv, iu)
            caps[key] = caps.get(key, 0.0) + c
        self.base = _Dinic(len(self.nodes) + 2)
        for (iu, iv), c in sorted(caps.items()):
            self.base.add(iu, iv, c, c)

    def value(self, sources, sinks) -> float:
        b, n = self.base, len(self.nodes)
        d = _Dinic.__new__(_Dinic)
        d.n, d.g, d.to, d.cap = b.n, [list(x) for x in b.g], list(b.to), list(b.cap)
        s, t = n, n + 1
        for x in sources:
            d.add(s, self.index[x], INF)
        for x in sinks:
            d.add(self.index[x], t, INF)
        return d.maxflow(s, t)


def min_cut(nodes, edges, sources, sinks):
    """Minimum cut separating `sources` from `sinks` in an undirected graph.

    nodes: iterable of hashable nodes; edges: iterable of (u, v, capacity) (parallel edges add up; capacity may be
    INF); sources, sinks: disjoint non-empty node collections. Returns (value, small, large): the source-side node sets
    of the two extreme minimum cuts - `small` the smallest source side, `large` the largest (smallest sink side).
    The value is INF when the sides cannot be separated by finite edges.
    """
    nodes = list(nodes)
    index = {x: i for i, x in enumerate(nodes)}
    s, t = len(nodes), len(nodes) + 1
    caps: dict[tuple[int, int], float] = {}
    for u, v, c in edges:
        iu, iv = index[u], index[v]
        if iu == iv:
            continue
        key = (iu, iv) if iu < iv else (iv, iu)
        caps[key] = caps.get(key, 0.0) + c
    d = _Dinic(len(nodes) + 2)
    for (iu, iv), c in sorted(caps.items()):
        d.add(iu, iv, c, c)
    for x in sources:
        d.add(s, index[x], INF)
    for x in sinks:
        d.add(index[x], t, INF)
    value = d.maxflow(s, t)
    if value == INF:
        return INF, set(sources), set(nodes) - set(sinks)
    small = {nodes[i] for i in d.reach_from(s) if i < len(nodes)}
    to_t = d.reach_to(t)
    large = {nodes[i] for i in range(len(nodes)) if i not in to_t}
    return value, small, large
