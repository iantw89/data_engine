"""Reconcile: the deliberate, locked recomputation (docs/REDESIGN.md sections 1 and 11).

The stored state is the authority. A reconcile reruns the machine rules from scratch with every human statement fixed
and returns a DIFFERENCE to accept; it never replaces the state on its own.

``plan(state, scope=None, progress=None) -> Plan`` works on a snapshot (a copy of the workspace in a temporary
directory, opened as a second State); the state itself is not changed and stays usable meanwhile. On the copy:

1. every machine statement (``machine:<rule>`` ``same`` rows) is withdrawn: what remains is the human statements,
   cuts and flags;
2. the edges of the rules that are KEPT (every rule but ``config.RECONCILE_RECOMPUTED_RULES``: the imported grouping
   ``import:assoc`` / ``import:link``) are committed again with ``add_machine_edges(checks=True)``, rule by rule in
   their original order, the edges that were active first: an edge is dropped when the State refuses it now (an
   active ``different`` between the two groups, ``seen_apart`` or ``two_poses`` of ``geometry3d``). Edges outside
   the scope go back unchecked;
3. the proposers run again: ``propose.attach`` / ``decisive`` for every tracklet in scope that is alone in its
   identity (alone from the start, or held only by machine edges that were dropped or recomputed), committed as one
   ``add_machine_edges('attach')``.

A NATIVELY GROUPED workspace (``de2.grouping``, meta key ``grouping``) keeps no machine rule in step 2: its machine
rules are exactly the grouping's proposers (``grouping.RULES``: autofit, geometry, colocated, handoff, attach,
continuation), and step 3 is ``grouping.rerun`` on the copy - the same proposers, the same commit order and checks, with
every human statement, cut and flag fixed. It recomputes the whole recording; ``scope`` then only selects which
differences are listed. The ``import:*`` rules stay as above for imported workspaces.

The difference is between the active machine edges of the state and of the copy, keyed by (rule, the two tracklets):
``Plan.items`` = links to remove (with the reason: the refusing check and its detail, or "not proposed again") and
links to add, each with the detections and identities it touches; ``Plan.effect`` = identities that would split or
merge, detections changing identity, tracklets that would become alone (open as questions) or stop being alone.

Links that change NO identity (both ends in one identity in the state and on the copy) are not items: the supported
links missing from the state and the stored links no longer supported go to ``Plan.supporting`` ({add, remove,
status}; ``counts['supporting_add' / 'supporting_remove']``), reviewed as one line and applied with the items
(``accept`` None, or containing ``"supporting"``): the adds FIRST - the rerun holds identities together through them
while the plan's removals take old links away - and the removes last, only where the two ends stay joined. A
workspace grouped before every supported link was kept (a tree) is brought up to the full set this way.

Items are ordered by ``affected`` (the detections that would change person: the smaller part an identity splits
into, or the smaller identity a link would join) and carry ``status`` (open | applied | kept | gone |
needs_recompute) with ``why``; a seen-apart / two-poses removal carries ``view`` (one camera's frame showing both
sides at one instant, with both boxes).

The plan stays until it is discarded. ``revalidate(state, plan)`` checks the open items against the state as it is
now: an item whose identities did not change (membership signature ``sig``) stays open at no cost; one whose
identities changed is checked again (a removal: the State's checks on the two sides it would separate; an attach:
``propose.attach``) and stays open, becomes ``gone`` (with why: link gone, already apart / together, no longer apart,
no longer proposed, tracklet cut) or ``needs_recompute`` (it cannot be checked here). ``Job.view`` revalidates when the
state changed since.

``keep(state, plan, item, author)`` - "not a problem, keep as is", remembered: on a removal it is a human
``say_same(a, b, force=True)`` (the admin says both sides are one object; logged and undoable from the Log); on an
attach it is an ``asked`` row (shape ``reconcile.keep``: "leave it", which says nothing about the object), and later
plans do not propose it.

``apply(state, plan, author, accept=None) -> report`` (all open items, or the ids in ``accept``) revalidates first and
applies only items still open (the others are listed in ``refused``); applied items are marked and the rest
revalidated against the new state. Holds ``State.lock`` throughout and marks the recording
locked (``is_locked``). The links to remove go in one ``State.retract_edges`` statement (kind ``unlink``); links are
added with ``add_machine_edges(rule, ..., checks=True)``. Every row it writes carries ``author = 'reconcile:<id>'``
and ``context = {reconcile: <id>, by}``; the list is kept in ``<workspace>/reconcile/<id>.json``. ``undo(state, id,
author)`` withdraws them again, newest first (a retract of a retract re-applies the withdrawn statement). Then
``verify()``.

Locking. ``is_locked(state_or_workspace)`` -> the marker ``{id, by, since, pid, what}`` or None. The marker is kept in
this process (``_active``) and in the state's ``meta`` table (key ``locked``; a marker of a process that is gone is
ignored). While it is set: this process's other threads wait for ``State.lock`` (apply holds it), and the web layer
refuses every changing request on the recording with 409 ``recording.locked`` (``web/api_admin.install``: a
middleware that asks ``is_locked`` before the route runs).

``Job`` runs ``plan`` in a background thread with progress (the admin page polls it).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .graph import UnionFind
from .state import OUT, BAD_POSE, State
from .workspace import Workspace

log = logging.getLogger(__name__)

LOCK_KEY = "locked"
AUTHOR_PREFIX = "reconcile:"
PLAN_AUTHOR = "reconcile-plan"
SOURCE = "machine:reconcile"


class Stale(Exception):
    """The state changed after the plan was computed."""


class Locked(Exception):
    """The recording is being reconciled (or its detections replaced)."""

    def __init__(self, marker: dict):
        super().__init__(marker.get("what", "reconcile"))
        self.marker = marker


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- the lock marker
_active: dict[str, dict] = {}
_active_guard = threading.Lock()


def _root_key(ws) -> str:
    return str(Path(ws.root).resolve())


def _alive(pid: int) -> bool:
    """Is a process with this id running? (Windows: never os.kill, which would terminate it.)"""
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _meta(ws_or_state, value=...):
    """Read or write the ``locked`` row of the state's ``meta`` table. Writing: ``State.meta_set``; reading opens a
    read-only connection to the file (no State lock: the web middleware must not wait for a running apply)."""
    if value is ...:
        ws = ws_or_state.ws if isinstance(ws_or_state, State) else ws_or_state
        if not Path(ws.db).is_file():
            return None
        try:
            conn = sqlite3.connect(f"file:{Path(ws.db).as_posix()}?mode=ro", uri=True, timeout=0.2)
            try:
                row = conn.execute("SELECT value FROM meta WHERE key=?", (LOCK_KEY,)).fetchone()
            finally:
                conn.close()
        except sqlite3.Error:
            return None
        return json.loads(row[0]) if row and row[0] else None
    ws_or_state.meta_set(LOCK_KEY, None if value is None else json.dumps(value))
    return value


def is_locked(state_or_workspace) -> dict | None:
    """The lock marker ``{id, by, since, pid, what}`` while the recording is being reconciled, else None."""
    ws = state_or_workspace.ws if isinstance(state_or_workspace, State) else state_or_workspace
    with _active_guard:
        marker = _active.get(_root_key(ws))
    if marker is not None:
        return dict(marker)
    marker = _meta(ws)
    if marker and marker.get("pid") != os.getpid() and _alive(int(marker.get("pid", -1))):
        return marker
    return None  # none, ours from an earlier run of this process that ended, or a process that is gone


# Operations that change what the valid area's mark was decided on (the detections, their instants, the cameras):
# refused with Locked(what='valid-area') while an application is in force (de2.valid_area; undo it, then plan again).
# A reconcile, the same-time rule and the rollbacks change links only: the marked detections are in no identity.
REFUSED_WHILE_OUTSIDE_MARKED = ("replace", "recalibrate", "change")


class hold:
    """``with hold(state, by, what):`` - take State.lock and mark the recording locked for the duration.

    ``lock=False``: the marker only (changing requests are refused) without holding State.lock - for an operation whose
    steps need other threads to take the lock meanwhile (de2.recalibrate: the join decision triangulates in worker
    threads). Nested: a hold whose ``ident`` is the marker already set by this process joins it (it neither sets nor
    clears the marker; with ``lock`` it still takes State.lock). Lock order: the marker first, then State.lock, then the
    Geometry's and the registry's own locks; nobody waits for another thread while holding State.lock."""

    def __init__(self, state: State, by: str, what: str, ident: str | None = None, lock: bool = True):
        self.st, self.by, self.what = state, by, what
        self.id = ident or uuid.uuid4().hex[:12]
        self.lock, self.nested = lock, False

    def __enter__(self):
        if self.lock:
            self.st.lock.acquire()
        try:
            other = is_locked(self.st)
            if other is not None:
                if other.get("id") == self.id and other.get("pid") == os.getpid():
                    self.nested = True
                    return self
                raise Locked(other)
            if self.what in REFUSED_WHILE_OUTSIDE_MARKED:
                from . import valid_area
                applied = valid_area.in_force(self.st)
                if applied:  # the mark was decided on these detections, instants and cameras: undo it first
                    raise Locked({"id": None, "by": applied.get("by"), "since": applied.get("at"), "pid": None,
                                  "what": "valid-area"})
            marker = {"id": self.id, "by": self.by, "since": _now(), "pid": os.getpid(), "what": self.what}
            with _active_guard:
                _active[_root_key(self.st.ws)] = marker
            _meta(self.st, marker)
        except BaseException:
            if self.lock:
                self.st.lock.release()
            raise
        return self

    def __exit__(self, *exc):
        try:
            if not self.nested:
                with _active_guard:
                    _active.pop(_root_key(self.st.ws), None)
                _meta(self.st, None)
        finally:
            if self.lock:
                self.st.lock.release()
        return False


# --------------------------------------------------------------------------- reading the state (public API only)
def _evidence_rows(state: State) -> list[dict]:
    with state.lock:
        return state.log(limit=1 << 40, offset=0)[::-1]


def fingerprint(state: State, rows: list[dict] | None = None) -> str:
    """Changes with every statement (new rows, and status changes of retried / retracted rows) and with the version
    of the geometric measurement (``geometry3d.MEASURE_VERSION``): a plan whose refusals were measured by another
    version of the check is stale by construction (reconcile, recalibration and the same-time admin plans use it)."""
    from .geometry3d import MEASURE_VERSION
    rows = _evidence_rows(state) if rows is None else rows
    h = hashlib.sha1()
    h.update(f"measure:{MEASURE_VERSION};".encode())
    for r in rows:
        h.update(f"{r['id']}:{r['status']};".encode())
    return h.hexdigest()


def _machine_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["kind"] == "same" and str(r["source"]).startswith("machine:")
            and r["status"] in ("applied", "noop")]


def _rule(row: dict) -> str:
    return str(row["source"])[len("machine:"):]


def _key(rule: str, ta: int, tb: int) -> tuple:
    return (rule, min(int(ta), int(tb)), max(int(ta), int(tb)))


def active_machine_edges(state: State, rows: list[dict] | None = None) -> dict:
    """{(rule, tracklet, tracklet): [edge dicts]} of the active machine `same` edges, in edge id order."""
    rows = _evidence_rows(state) if rows is None else rows
    out: dict = defaultdict(list)
    with state.lock:
        for r in _machine_rows(rows):
            for e in state.edges_of_evidence(r["id"]):
                if e["active"] and e["kind"] == "same":
                    out[_key(_rule(r), e["ta"], e["tb"])].append(e)
    for v in out.values():
        v.sort(key=lambda e: e["id"])
    return dict(out)


def _partition(state: State) -> tuple[dict, dict]:
    """(tracklet -> identity, tracklet -> usable detections) for every tracklet in an identity."""
    ident, weight = {}, {}
    with state.lock:
        for r in state.identities():
            for t in state.tracklets_of(r["id"]):
                ident[t] = r["id"]
                weight[t] = state.tracklet_summary(t)["n_ok"]
    return ident, weight


# --------------------------------------------------------------------------- the plan
@dataclass
class Plan:
    dataset: str
    scope: dict | None
    fingerprint: str
    created: str
    items: list = field(default_factory=list)
    effect: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    id: str = ""
    # links that change no identity (both ends in one identity before and after): supported links missing from the
    # state ("add") and stored links no longer supported ("remove"), each {rule, a, b, ta, tb, score}; reviewed as ONE
    # line ("N supporting links added, M removed"), applied with the items (status open | applied)
    supporting: dict = field(default_factory=lambda: {"add": [], "remove": [], "status": "open"})
    # the people the rerun's decision separated (a person's two looks held by a weak bridge, not kept):
    # [{dets: [det a, det b], score, links}]; apply raises them as "same person?" comparisons
    # (de2.grouping.decide.raise_two_looks)
    suspected: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        return cls(**d)


def _in_scope_fn(state: State, scope: dict | None):
    if not scope:
        return lambda t: True
    idents = scope.get("identities")
    t0, t1 = scope.get("t0"), scope.get("t1")
    members = set()
    if idents:
        for i in idents:
            try:
                members |= set(state.tracklets_of(int(i)))
            except KeyError:
                pass

    def inside(t):
        if idents and t not in members:
            return False
        if t0 is not None or t1 is not None:
            s = state.tracklet_summary(int(t))
            if s["t0"] < 0:
                return False
            if t0 is not None and s["t1"] < t0:
                return False
            if t1 is not None and s["t0"] > t1:
                return False
        return True
    return inside


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)  # files are only ever replaced (os.replace), never written in place: a link is safe
    except OSError:
        shutil.copyfile(src, dst)


def snapshot(state: State, directory: Path) -> tuple[Workspace, str, list]:
    """Copy the workspace into `directory` (arrays and import files linked, the database by SQLite backup) under
    State.lock; returns (copy workspace, fingerprint, evidence rows)."""
    ws = state.ws
    copy = Workspace(ws.dataset, Path(directory) / "ws")
    copy.make()
    with state.lock:
        rows = _evidence_rows(state)
        fp = fingerprint(state, rows)
        for name in ("det.npz", "tracklet_of.npy", "flags.npy", "arrays.gen"):
            _link_or_copy(ws.arrays / name, copy.arrays / name)
        _link_or_copy(ws.source_json, copy.source_json)
        src = sqlite3.connect(str(ws.db))
        dst = sqlite3.connect(str(copy.db))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
    for p in Path(ws.imported).glob("*"):
        if p.is_file():
            _link_or_copy(p, copy.imported / p.name)
    app = Path(ws.cache) / "appearance"
    if app.is_dir():
        for p in app.glob("*"):
            if p.is_file():
                _link_or_copy(p, copy.cache / "appearance" / p.name)
        # the dense vectors (the join decision's appearance evidence on the copy): linked only - gigabytes are never
        # copied; without a link the copy decides on geometry and the state's own decide stage adds the rest
        dense = app / "dense"
        if dense.is_dir():
            for p in dense.rglob("*"):
                if p.is_file():
                    dst = copy.cache / "appearance" / "dense" / p.relative_to(dense)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(p, dst)
                    except OSError:
                        shutil.rmtree(copy.cache / "appearance" / "dense", ignore_errors=True)
                        break
    memo = Path(ws.cache) / "positions"
    if memo.is_dir():
        for p in memo.glob("memo_*.npz"):
            if ".tmp" not in p.name:
                _link_or_copy(p, copy.cache / "positions" / p.name)
    return copy, fp, rows


def backup(state: State, root: Path | None = None) -> dict:
    """``python -m de2 backup DATASET``: the state now, as the automatic backups take it (``snapshot``), into
    ``<root>/<recording>.backup-<time>/ws`` (root default ``<data root>/_backups``), without the regenerable caches.
    Refused (``Locked``) while a locked operation runs. Returns {path, fingerprint, evidence, identities, bytes}."""
    marker = is_locked(state)
    if marker is not None:
        raise Locked(marker)
    root = Path(root) if root else Path(state.ws.root).parent / "_backups"
    target = root / f"{Path(state.ws.root).name}.backup-{time.strftime('%Y%m%d-%H%M%S')}"
    if target.exists():
        raise FileExistsError(target)
    copy, fp, rows = snapshot(state, target)
    shutil.rmtree(copy.cache, ignore_errors=True)  # links to recomputable files only (warm rebuilds them)
    size = sum(p.stat().st_size for p in Path(copy.root).rglob("*") if p.is_file())
    return {"path": str(copy.root), "fingerprint": fp, "evidence": len(rows), "identities": len(state.identities()),
            "bytes": size}


def _geometry_for_copy(state: State, copy_state: State):
    """The copy shares the original's calibration and detection arrays (no rebuild of the keypoint cache)."""
    from .geometry3d import Geometry, seed_path
    g = Geometry.maybe(state)
    if g is None:
        return None
    # the old round's rows seed the memo only while the calibration is the one they were computed with (seed_path)
    seed = seed_path(state.ws, state.ws.source())
    g2 = Geometry(copy_state, g.cams, g.boxes, g.kp, cache_dir=copy_state.ws.cache / "positions", seed=seed,
                  calibration=g.calibration)
    return Geometry.install(copy_state, g2)


def _usable_instants(state: State, tracklet: int) -> int:
    d = np.asarray(state.dets_of(int(tracklet)), np.int64)
    t = state.det["t"][d]
    ok = (t >= 0) & ((state.flags[d] & (OUT | BAD_POSE)) == 0)
    return int(len(np.unique(t[ok])))


def _alone(state: State, in_scope) -> list[int]:
    out = []
    with state.lock:
        for r in state.identities():
            if r["n_tracklets"] == 1:
                t = state.tracklets_of(r["id"])[0]
                if in_scope(t):
                    out.append(t)
    return sorted(out)


def plan(state: State, scope: dict | None = None, progress=None, workdir: Path | None = None,
         cancel: threading.Event | None = None) -> Plan:
    """The difference a reconcile would make (see the module docstring). progress(stage, done, total)."""
    from . import grouping, propose

    started = time.perf_counter()
    report = progress or (lambda *a: None)
    timings, notes, suspected = {}, [], []
    base = Path(workdir) if workdir else None
    tmp = Path(tempfile.mkdtemp(prefix="de2-reconcile-", dir=str(base) if base else None))
    cs = g2 = None
    try:
        report("snapshot", 0, 1)
        copy_ws, fp, rows = snapshot(state, tmp)
        timings["snapshot_s"] = _s(started)
        mark = time.perf_counter()
        before_edges = active_machine_edges(state, rows)
        before_ident, weight = _partition(state)
        in_scope = _in_scope_fn(state, scope)
        cs = State.open(copy_ws)
        g2 = _geometry_for_copy(state, cs)
        if g2 is None:
            notes.append("no_geometry")
        timings["open_copy_s"] = _s(mark)

        # 1. withdraw every machine statement on the copy
        mark = time.perf_counter()
        mrows = _machine_rows(rows)
        for k, r in enumerate(mrows):
            report("withdraw", k, len(mrows))
            cs.retract(r["id"], PLAN_AUTHOR, source=SOURCE)
        timings["withdraw_s"] = _s(mark)

        # 2. the kept rules again: out of scope unchecked, in scope checked (active edges first). A natively grouped
        # workspace (de2.grouping) keeps no rule: every grouping rule is proposed again in step 3
        mark = time.perf_counter()
        native = grouping.is_grouped(state)
        recomputed = set(config.RECONCILE_RECOMPUTED_RULES) | (set(grouping.RULES) if native else set())
        skipped_why: dict = {}
        per_rule: dict = defaultdict(lambda: {"outside": [], "active": [], "inactive": []})
        with state.lock:
            for r in mrows:
                rule = _rule(r)
                if rule in recomputed:
                    continue
                for e in sorted(state.edges_of_evidence(r["id"]), key=lambda e: e["id"]):
                    if e["kind"] != "same" or e["ta"] == e["tb"]:
                        continue
                    inside = in_scope(e["ta"]) or in_scope(e["tb"])
                    group = ("active" if e["active"] else "inactive") if inside else "outside"
                    if group == "outside" and not e["active"]:
                        continue
                    per_rule[rule][group].append((e["a"], e["b"], e["score"]))
        for rule in per_rule:  # one edge per detection pair (a re-applied statement holds its old edges too)
            seen = set()
            for group in ("outside", "active", "inactive"):
                kept = []
                for a, b, s in per_rule[rule][group]:
                    if (a, b) not in seen:
                        seen.add((a, b))
                        kept.append((a, b, s))
                per_rule[rule][group] = kept
        rules = list(per_rule)
        for rule in rules:
            if per_rule[rule]["outside"]:
                cs.add_machine_edges(rule, per_rule[rule]["outside"], author=PLAN_AUTHOR, checks=False)
        n_total = sum(len(per_rule[r]["active"]) + len(per_rule[r]["inactive"]) for r in rules)
        done = 0
        for group in ("active", "inactive"):
            for rule in rules:
                edges = per_rule[rule][group]
                for start in range(0, len(edges), 500):  # chunks: progress, and cancel between them
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("cancelled")
                    report("kept_rules", done, n_total)
                    chunk = edges[start:start + 500]
                    out = cs.add_machine_edges(rule, chunk, author=PLAN_AUTHOR, checks=True)
                    for a, b, s, kind in out.changes.get("skipped", []):
                        skipped_why[(rule, int(a), int(b))] = kind
                    done += len(chunk)
        timings["kept_rules_s"] = _s(mark)

        # 3. the proposers again, for every tracklet in scope that is alone
        mark = time.perf_counter()
        attached = {}
        declined = _declined(state)
        if g2 is not None and native:
            # the grouping's proposers (autofit, geometry, colocated, handoff, attach, continuation) on the copy, whose
            # human statements, cuts and flags stay fixed; edges outside the scope are already back (step 2)
            report("grouping", 0, 1)
            rerun = grouping.rerun(cs, PLAN_AUTHOR)
            for rule, items in rerun["ambiguous"].items():
                notes.append(f"grouping:{rule}:left_open:{len(items)}")
            suspected += rerun.get("decide_pairs") or []  # bridges the copy's decision did not keep
            timings["grouping_s"] = _s(mark)
        elif g2 is not None:
            alone = [t for t in _alone(cs, in_scope) if _usable_instants(cs, t) >= config.ATTACH_MIN_INSTANTS]
            edges, info = [], {}
            for k, tl in enumerate(alone):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("cancelled")
                if k % 25 == 0:
                    report("attach", k, len(alone))
                own = cs.identity_of(tl)
                cands = [x for x in propose.attach(cs, tl) if x["identity"] != own]
                if propose.decisive(cands) and not _is_declined(cs, declined, tl, cands[0]["identity"]):
                    best = cands[0]
                    edges.append((best["anchor"][0], best["anchor"][1], best["score"]))
                    info[(best["anchor"][0], best["anchor"][1])] = {"tracklet": tl, "score": best["score"],
                                                                     "n_match": best["n_match"],
                                                                     "n_compared": best["n_compared"]}
            if edges:
                out = cs.add_machine_edges("attach", edges, author=PLAN_AUTHOR, checks=True)
                for a, b, s, kind in out.changes.get("skipped", []):
                    skipped_why[("attach", int(a), int(b))] = kind
            attached = info
            timings["attach_s"] = _s(mark)
            timings["attach_tracklets"] = len(alone)
        report("difference", 0, 1)

        # 4. the difference
        mark = time.perf_counter()
        after_rows = _evidence_rows(cs)
        after_edges = active_machine_edges(cs, after_rows)
        after_ident, _ = _partition(cs)
        supporting = {"add": [], "remove": [], "status": "open"}
        items = _items(state, cs, g2, before_edges, after_edges, before_ident, skipped_why, attached, in_scope,
                       recomputed, after_ident, weight, supporting)
        effect = _effect(state, before_ident, after_ident, weight, in_scope)
        timings["difference_s"] = _s(mark)
        timings["total_s"] = _s(started)
        counts = {"remove": sum(1 for i in items if i["op"] == "remove"),
                  "add": sum(1 for i in items if i["op"] == "add"),
                  "supporting_add": len(supporting["add"]), "supporting_remove": len(supporting["remove"]),
                  "remove_by_reason": dict(Counter(i["reason"]["kind"] for i in items if i["op"] == "remove")),
                  "add_by_rule": dict(Counter(i["rule"] for i in items if i["op"] == "add")),
                  "machine_edges_before": sum(len(v) for v in before_edges.values()),
                  "machine_edges_after": sum(len(v) for v in after_edges.values())}
        return Plan(state.ws.dataset, scope, fp, _now(), items, effect, counts, timings, notes, uuid.uuid4().hex[:12],
                    supporting, suspected)
    finally:
        if g2 is not None:
            g2.close()
        if cs is not None:
            cs.close()  # its 'closed' outcome drops the copy's geometry and proposers' index
        cs = g2 = None
        import gc
        gc.collect()  # the proposers' index memory-maps the copy's appearance vectors until it is collected
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.exists():
            log.warning("reconcile snapshot %s could not be removed completely", tmp)


def _s(t0: float) -> float:
    return round(time.perf_counter() - t0, 3)


def _link(rule, e) -> dict:
    return {"rule": rule, "a": int(e["a"]), "b": int(e["b"]), "ta": int(e["ta"]), "tb": int(e["tb"]),
            "score": e.get("score")}


def _items(state, cs, g2, before, after, before_ident, skipped_why, attached, in_scope, recomputed,
           after_ident=None, weight=None, supporting=None) -> list[dict]:
    """The items to review (links that change identities); links that change none go to `supporting` (one line)."""
    items = []
    after_ident, weight = after_ident or {}, weight or {}
    supporting = supporting if supporting is not None else {"add": [], "remove": []}

    def unchanged(ta, tb):  # both ends in one identity before and after: the link adds or takes away evidence only
        return before_ident.get(ta) is not None and before_ident.get(ta) == before_ident.get(tb) \
            and after_ident.get(ta) is not None and after_ident.get(ta) == after_ident.get(tb)
    groups_after: dict = defaultdict(set)
    for t, g in after_ident.items():
        groups_after[g].add(t)
    keys = sorted(set(before) | set(after), key=lambda k: (k[0], k[1], k[2]))
    for k in keys:
        rule, ta, tb = k
        if not (in_scope(ta) or in_scope(tb)):
            continue
        if k in before and k not in after and unchanged(ta, tb) \
                and not any(skipped_why.get((rule, int(x["a"]), int(x["b"]))) for x in before[k]):
            supporting["remove"].append(_link(rule, before[k][0]))
        elif k in after and k not in before and unchanged(ta, tb):
            supporting["add"].append(_link(rule, after[k][0]))
        elif k in before and k not in after:
            e = before[k][0]
            why = None
            for x in before[k]:
                why = why or skipped_why.get((rule, int(x["a"]), int(x["b"])))
            reason = {"kind": why or ("not_proposed" if rule in recomputed else "redundant"), "detail": {}}
            if why in ("seen_apart", "two_poses") and g2 is not None:
                reason["detail"] = _detail(cs, g2, ta, tb)
            it = _item("remove", rule, e, before_ident, state, reason)
            # detections that change person: the smaller part of the identity the removal splits off
            o = before_ident.get(ta)
            sides = [sum(weight.get(x, 0) for x in groups_after.get(after_ident.get(t), ()) if before_ident.get(x) == o)
                     for t in (ta, tb)]
            it["affected"] = int(min(sides)) if after_ident.get(ta) != after_ident.get(tb) else 0
            if g2 is not None:
                it["view"] = _view(state, g2, reason["detail"].get("example"))
            items.append(it)
        elif k in after and k not in before:
            e = after[k][0]
            reason = {"kind": rule if rule in recomputed else "kept_rule", "detail": {}}
            if rule == "attach":
                reason["detail"] = attached.get((int(e["a"]), int(e["b"])), {})
            it = _item("add", rule, e, before_ident, state, reason)
            # detections that change person: of the group the link ends in, the smaller of the two parts it joins
            ia, ib = before_ident.get(ta), before_ident.get(tb)
            group = groups_after.get(after_ident.get(ta), set())
            parts = [sum(weight.get(x, 0) for x in group if before_ident.get(x) == i) for i in (ia, ib)]
            it["affected"] = 0 if ia == ib else int(min(parts))
            items.append(it)
    items.sort(key=lambda i: (-i.get("affected", 0), i["op"], i["rule"], i["ta"], i["tb"]))
    for n, it in enumerate(items, start=1):
        it["id"] = n
        it["status"], it["why"] = "open", None
        it["sig"] = _signature(state, it)
    return items


def _signature(state: State, item: dict) -> str:
    """The membership of the identities an item touches (it changes when anything in them changes)."""
    h = hashlib.sha1()
    for t in (item["ta"], item["tb"]):
        try:
            i = state.identity_of(int(t))
        except KeyError:
            h.update(b"gone;")
            continue
        h.update(f"{i}:{state.tracklets_of(i) if i is not None else [t]};".encode())
    return h.hexdigest()


def _view(state: State, g, example: dict | None) -> dict | None:
    """One camera's frame showing both sides at one instant: {camera, frame, size, a: box, b: box, det_a, det_b}."""
    if not example:
        return None
    cam = state.det["cam"]
    by_cam_b = {int(cam[d]): int(d) for d in example.get("b", [])}
    for d in example.get("a", []):
        c = int(cam[d])
        if c in by_cam_b:
            db = by_cam_b[c]
            name = state.cameras[c]
            try:
                from data_engine.dataset import Dataset
                info = Dataset.load(Path(state.ws.source()["dataset_json"]["path"])).cameras[name]
                size = [int(info.width), int(info.height)]
            except (OSError, KeyError, ValueError, TypeError):
                size = None
            return {"camera": name, "frame": int(state.det["frame"][d]), "size": size, "det_a": int(d), "det_b": db,
                    "a": [round(float(x), 1) for x in np.asarray(g.boxes[d])[:4]],
                    "b": [round(float(x), 1) for x in np.asarray(g.boxes[db])[:4]]}
    return None


def _detail(cs: State, g2, ta: int, tb: int) -> dict:
    """Why two tracklets cannot be one object now: the check's detail for their groups in the copy."""
    ia, ib = cs.identity_of(ta), cs.identity_of(tb)
    if ia is None or ib is None or ia == ib:
        return {}
    try:
        c = g2.seen_apart(cs.tracklets_of(ia), cs.tracklets_of(ib))
    except Exception:  # an explanation that cannot be computed leaves the item without detail
        log.exception("seen_apart detail failed")
        return {}
    if not c:
        return {}
    d = dict(c.get("detail") or {})
    d["kind"] = c.get("kind")
    return d


def _item(op, rule, e, before_ident, state, reason) -> dict:
    ta, tb = int(e["ta"]), int(e["tb"])
    sa, sb = state.tracklet_summary(ta), state.tracklet_summary(tb)
    return {"op": op, "rule": rule, "a": int(e["a"]), "b": int(e["b"]), "ta": ta, "tb": tb, "score": e["score"],
            "reason": reason, "identities": sorted({x for x in (before_ident.get(ta), before_ident.get(tb))
                                                    if x is not None}),
            "cameras": [sa["camera"], sb["camera"]], "t": [[sa["t0"], sa["t1"]], [sb["t0"], sb["t1"]]],
            "dets": [int(sa["n_ok"]), int(sb["n_ok"])]}


def _effect(state, before, after, weight, in_scope) -> dict:
    """Identities that split or merge, detections changing identity, tracklets becoming / stopping being alone."""
    tls = sorted(set(before) | set(after))
    groups_after: dict = defaultdict(list)
    for t in tls:
        if t in after:
            groups_after[after[t]].append(t)
    # each group after takes the identity before with the largest overlap (greedy, as State assigns ids)
    cand = []
    for g, members in groups_after.items():
        ov = Counter()
        for t in members:
            if before.get(t) is not None:
                ov[before[t]] += weight.get(t, 0)
        cand += [(-w, o, g) for o, w in ov.items()]
    cand.sort()
    mapped, used = {}, set()
    for _, o, g in cand:
        if g not in mapped and o not in used:
            mapped[g] = o
            used.add(o)
    changed = defaultdict(int)
    moved = 0
    for t in tls:
        b, a = before.get(t), after.get(t)
        now = mapped.get(a) if a is not None else None
        if b != now or (a is not None and now is None):
            changed[b] += weight.get(t, 0)
            moved += weight.get(t, 0)
    splits, merges = [], []
    by_before: dict = defaultdict(set)
    for t in tls:
        if before.get(t) is not None and after.get(t) is not None:
            by_before[before[t]].add(after[t])
    for o, gs in sorted(by_before.items()):
        if len(gs) > 1:
            parts = sorted((sum(weight.get(t, 0) for t in groups_after[g] if before.get(t) == o) for g in gs),
                           reverse=True)
            splits.append({"identity": o, "parts": parts})
    for g, members in sorted(groups_after.items(), key=lambda kv: kv[0]):
        olds = sorted({before[t] for t in members if before.get(t) is not None})
        if len(olds) > 1:
            merges.append({"identities": olds, "dets": sum(weight.get(t, 0) for t in members)})
    size_b, size_a = Counter(before.values()), Counter(after.values())
    alone_before = {t for t in before if size_b[before[t]] == 1}
    alone_after = {t for t in after if size_a[after[t]] == 1}
    minimum = config.QUESTION_MIN_CLEAR

    def big(t):
        return state.tracklet_summary(t)["n_clear"] >= minimum

    newly = sorted(t for t in alone_after - alone_before if in_scope(t) and big(t))
    closed = sorted(t for t in alone_before - alone_after if in_scope(t) and big(t))
    return {"splits": splits, "merges": merges, "dets_changing": int(moved),
            "identities_changing": len([o for o in changed if o is not None]),
            "newly_alone": newly, "no_longer_alone": closed, "min_clear": minimum}


# --------------------------------------------------------------------------- apply / undo
def _record_path(ws, ident: str) -> Path:
    return Path(ws.root) / "reconcile" / f"{ident}.json"


KEEP_SHAPE = "reconcile.keep"
STATUSES = ("open", "applied", "kept", "gone", "needs_recompute")


def _declined(state: State) -> list[dict]:
    """Attach proposals an admin declined ("not a problem - keep as is"), from ``asked``."""
    return [r["anchors"] for r in state.asked_get(shape=KEEP_SHAPE, state="answered") if isinstance(r["anchors"], dict)]


def _is_declined(st: State, declined: list, tracklet: int, identity: int) -> bool:
    if not declined:
        return False
    first = int(st.dets_of(int(tracklet))[0])
    for a in declined:
        if a.get("tracklet") == first:
            t = int(st.tracklet_of[int(a["to"])])
            if t >= 0 and st.identity_of(t) == identity:
                return True
    return False


def _component(edges, start, members) -> set:
    adj = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    seen, q = {start}, [start]
    while q:
        u = q.pop()
        for v in adj[u]:
            if v not in seen and v in members:
                seen.add(v)
                q.append(v)
    return seen


def _check_item(state: State, it: dict, current: dict) -> tuple:
    """The item against the state as it is now: (status, why). Cheap unless the identities it touches changed;
    then a remove is checked again with the State's checks on the two sides, an attach with propose.attach."""
    ta, tb = int(it["ta"]), int(it["tb"])
    try:
        ia, ib = state.identity_of(ta), state.identity_of(tb)
    except KeyError:
        return "gone", "tracklet_changed"
    key = _key(it["rule"], ta, tb)
    if it["op"] == "remove":
        if key not in current:
            return "gone", "link_gone"
        if ia is None or ib is None or ia != ib:
            return "gone", "already_apart"
        sig = _signature(state, it)
        if sig == it["sig"]:
            return "open", it.get("why")
        members = set(state.tracklets_of(ia))
        other = [(e["ta"], e["tb"]) for e in state.edges_between(ia, ia, "same")
                 if _key(str(e["source"])[len("machine:"):], e["ta"], e["tb"]) != key]
        side_a = _component(other, ta, members)
        if tb in side_a:
            it["sig"] = sig
            return "open", "other_links"  # removing it alone would not separate them
        side_b = _component(other, tb, members)
        if not State.checks:
            return "needs_recompute", "no_check"
        for fn in list(State.checks):
            c = fn(state, sorted(side_a), sorted(side_b))
            if c:
                it["reason"] = {"kind": c.get("kind", "seen_apart"), "detail": dict(c.get("detail") or {})}
                it["sig"] = sig
                return "open", None
        return "gone", "no_longer_apart"
    if key in current:
        return "gone", "already_linked"
    if ia is not None and ia == ib:
        return "open", "supporting"  # together already: the supported link is still kept (it adds evidence)
    if ia is None or ib is None:
        return "gone", "tracklet_changed"
    sig = _signature(state, it)
    if sig == it["sig"]:
        return "open", it.get("why")
    if it["rule"] != "attach":
        return "needs_recompute", "changed"
    try:
        from . import propose
        cands = [x for x in propose.attach(state, ta) if x["identity"] != ia]
    except Exception:  # no geometry: the admin computes the plan again
        return "needs_recompute", "changed"
    if propose.decisive(cands) and cands[0]["identity"] == ib:
        it["sig"] = sig
        return "open", None
    return "gone", "no_longer_proposed"


def revalidate(state: State, plan_: Plan) -> list:
    """Check every open item against the state now; returns [{id, status, why, was}] of the items that changed."""
    with state.lock:
        current = active_machine_edges(state)
        changed = []
        for it in plan_.items:
            if it.get("status", "open") not in ("open", "needs_recompute"):
                continue
            status, why = _check_item(state, it, current)
            if (status, why) != (it.get("status"), it.get("why")):
                changed.append({"id": it["id"], "status": status, "why": why, "was": it.get("status")})
            it["status"], it["why"] = status, why
        plan_.fingerprint = fingerprint(state)
    return changed


def apply(state: State, plan_: Plan, author: str, accept=None, ident: str | None = None) -> dict:
    """Apply the plan's open items (all, or the ids in `accept`) as machine statements. The items are checked against
    the state first (``revalidate``): one that no longer holds is not applied and is reported in ``refused``. The plan
    stays: applied items are marked, the others re-checked. Raises Locked when another locked operation runs."""
    plan_ = plan_ if isinstance(plan_, Plan) else Plan.from_dict(plan_)
    with_supporting = accept is None or "supporting" in accept  # the one line of links that change no identity
    wanted = None if accept is None else {int(x) for x in accept if x != "supporting"}
    started = time.perf_counter()
    epoch0 = state.epoch()
    with hold(state, author, "reconcile", ident) as h:
        tag = AUTHOR_PREFIX + h.id
        changed = revalidate(state, plan_)
        chosen = [i for i in plan_.items if i["status"] == "open" and (wanted is None or i["id"] in wanted)]
        refused = [{"id": i["id"], "status": i["status"], "why": i.get("why")} for i in plan_.items
                   if wanted is not None and i["id"] in wanted and i["status"] != "open"]
        rows = _evidence_rows(state)
        before_ident, weight = _partition(state)
        current = active_machine_edges(state, rows)
        ctx = {"reconcile": h.id, "plan": plan_.id, "by": author}
        written: list = []
        sup = plan_.supporting or {}
        sup_open = with_supporting and sup.get("status", "open") == "open"
        if sup_open:  # FIRST: the links that keep identities together while the removals below take old links away
            written += _supporting_adds(state, sup, tag, ctx)
        removed = {_key(i["rule"], i["ta"], i["tb"]) for i in chosen if i["op"] == "remove"}
        edge_ids = sorted({e["id"] for k in removed for e in current.get(k, ()) if e["active"]})
        if edge_ids:
            o = state.retract_edges(edge_ids, tag, source=SOURCE, context=ctx)
            written.append({"evidence": o.evidence_id, "op": "unlink", "edges": len(edge_ids), "status": o.status})
        adds: dict = defaultdict(list)
        for i in chosen:
            if i["op"] == "add":
                adds[i["rule"]].append((i["a"], i["b"], i["score"]))
        skipped = []
        for rule, edges in adds.items():
            o = state.add_machine_edges(rule, edges, author=tag, checks=True, context=ctx)
            skipped += [[rule] + list(x) for x in o.changes.get("skipped", [])]
            written.append({"evidence": o.evidence_id, "op": "add", "rule": rule, "edges": len(edges),
                            "status": o.status, "skipped": len(o.changes.get("skipped", []))})
        bad = {(int(x[1]), int(x[2])) for x in skipped}
        for i in chosen:
            if i["op"] == "add" and (int(i["a"]), int(i["b"])) in bad:
                i["status"], i["why"] = "gone", "refused_by_checks"
            else:
                i["status"], i["why"], i["applied"] = "applied", None, h.id
        if sup_open:
            written += _supporting_removes(state, sup, tag, ctx)
            sup["status"] = "applied"
        mark = time.perf_counter()
        state.verify()
        after_ident, _ = _partition(state)
        effect = _effect(state, before_ident, after_ident, weight, lambda t: True)
        rechecked = revalidate(state, plan_)
        record = {"id": h.id, "plan": plan_.id, "author": author, "ts": _now(), "dataset": state.ws.dataset,
                  "scope": plan_.scope, "accepted": [i["id"] for i in chosen], "of": len(plan_.items),
                  "refused": refused, "changed_before": changed, "changed_after": rechecked,
                  "written": written, "skipped": skipped, "effect": effect, "verify": "ok", "verify_s": _s(mark),
                  "apply_s": _s(started), "undone": None}
        path = _record_path(state.ws, h.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_record(path, record)
    # LAST, once the hold is released (the decision triangulates in worker threads that need the State's lock): the
    # join decision's appearance part on the state itself (de2.grouping.decide). The removals above never split an
    # identity, so a bridge the decision does not keep is withdrawn here and its comparison raised; its un-links are
    # listed in this reconcile's record (its undo takes them back). A no-op when nothing changed.
    from . import grouping
    from .grouping.decide import TWO_LOOKS, raise_two_looks
    decided = grouping.decide_again(state, author=tag)
    # the people the rerun's decision separated (the plan's removals took their bridge away, so the pass above no
    # longer sees them as one): a two_looks comparison each
    decided["prompts"] = dict(decided.get("prompts") or {})
    raised = raise_two_looks(state, plan_.suspected or [], tag)
    decided["prompts"][TWO_LOOKS] = decided["prompts"].get(TWO_LOOKS, 0) + raised
    for row in decided.get("splits") or []:
        if row.get("evidence") is not None:
            record["written"].append({"evidence": row["evidence"], "op": "decide_unlink",
                                      "edges": len(row.get("edges", [])), "status": "applied"})
    record["decide"] = {k: v for k, v in decided.items() if k not in ("splits", "comparisons")}
    # the standing same-time rule (de2.sametime, docs/REDESIGN.md 14) on the people this reconcile changed: the adds
    # meet its check already; a removal or re-activation can still leave machine links holding two people at once.
    # Its un-links are its own (machine:same_time), not this reconcile's: undoing the reconcile does not re-join them.
    from . import sametime
    changed = state.changed_since(epoch0)
    st_rep = sametime.enforce(state, changed, author=sametime.AUTHOR) if changed is None or changed else None
    record["same_time"] = None if st_rep is None else {
        "withdrawn": [{"identity": w["identity"], "evidence": w["evidence"], "links": len(w["links"])}
                      for w in st_rep["withdrawn"]], "held": len(st_rep["held"]), "odd": len(st_rep["odd"])}
    if decided.get("bridges_withdrawn") or (st_rep and st_rep["withdrawn"]):
        after_ident, _ = _partition(state)
        record["effect"] = _effect(state, before_ident, after_ident, weight, lambda t: True)
    _write_record(path, record)
    return record


def _write_record(path: Path, record: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _supporting_adds(state: State, sup: dict, tag: str, ctx: dict) -> list:
    """The supported links missing from the state, checked against it now: added only where both ends are still in
    one identity and the pair has no link of the rule (applied BEFORE the plan's removals: the rerun holds those
    identities together through them). Machine statements, like every item."""
    written = []
    current = active_machine_edges(state)
    adds: dict = defaultdict(list)
    for x in sup.get("add") or []:
        ta, tb = state.tracklet_of_det(int(x["a"])), state.tracklet_of_det(int(x["b"]))
        if ta < 0 or tb < 0 or ta == tb or _key(x["rule"], ta, tb) in current:
            continue
        ia = state.identity_of(ta)
        if ia is None or ia != state.identity_of(tb):
            continue
        adds[x["rule"]].append((int(x["a"]), int(x["b"]), x.get("score")))
    for rule, edges in sorted(adds.items()):
        o = state.add_machine_edges(rule, edges, author=tag, checks=True, context={**ctx, "supporting": True})
        written.append({"evidence": o.evidence_id, "op": "add_supporting", "rule": rule, "edges": len(edges),
                        "status": o.status, "skipped": len(o.changes.get("skipped", []))})
    return written


def _supporting_removes(state: State, sup: dict, tag: str, ctx: dict) -> list:
    """Stored links no longer supported, removed only where their two ends stay joined without them."""
    written = []
    current = active_machine_edges(state)
    gone, gone_set = [], set()
    for x in sup.get("remove") or []:
        key = _key(x["rule"], x["ta"], x["tb"])
        es = [e for e in current.get(key, ()) if e["active"]]
        try:
            ia = state.identity_of(int(x["ta"]))
        except KeyError:
            continue
        if not es or ia is None or ia != state.identity_of(int(x["tb"])):
            continue
        ids = {e["id"] for e in es}
        members = set(state.tracklets_of(ia))
        other = [(e["ta"], e["tb"]) for e in state.edges_between(ia, ia, "same") if e["id"] not in ids
                 and e["id"] not in gone_set]
        if int(x["tb"]) in _component(other, int(x["ta"]), members):
            gone += sorted(ids)
            gone_set |= ids
    if gone:
        o = state.retract_edges(gone, tag, source=SOURCE, context={**ctx, "supporting": True})
        written.append({"evidence": o.evidence_id, "op": "unlink_supporting", "edges": len(gone), "status": o.status})
    return written


def keep(state: State, plan_: Plan, item_id: int, author: str) -> dict:
    """The admin's verdict "not a problem - keep as is" on one open item, remembered for the next plans.

    * a link the plan would REMOVE (two sides it finds apart): keeping it means "these are one object", so it is a
      human statement ``say_same(a, b, force=True)`` (logged, undoable from the Log; force overrides the geometric
      check, never a human ``different``: that comes back as a conflict and the item stays open);
    * a link the plan would ADD (an attach proposal): declining it says nothing about the object (they may still be
      the same), so it is only remembered in ``asked`` (shape ``reconcile.keep``) and later plans do not propose it.
    """
    it = next((i for i in plan_.items if i["id"] == int(item_id)), None)
    if it is None:
        raise KeyError(item_id)
    revalidate(state, plan_)
    if it["status"] != "open":
        return {"id": it["id"], "status": it["status"], "why": it.get("why")}
    ctx = {"via": "reconcile", "plan": plan_.id, "item": it["id"], "verdict": "keep"}
    if it["op"] == "remove":
        o = state.say_same([int(it["a"])], [int(it["b"])], author, force=True, context=ctx)
        if o.status == "conflict":
            return {"id": it["id"], "status": "open", "why": "conflict", "conflict": o.conflict,
                    "evidence": o.evidence_id}
        it["status"], it["why"], it["evidence"] = "kept", "said_same", o.evidence_id
    else:
        first = int(state.dets_of(int(it["ta"]))[0])
        aid = state.asked_set(KEEP_SHAPE, {"tracklet": first, "to": int(it["b"])}, "answered", None,
                              evidence={"plan": plan_.id, "item": it["id"], "by": author, "rule": it["rule"]})
        it["status"], it["why"], it["asked"] = "kept", "declined", aid
    revalidate(state, plan_)
    return {"id": it["id"], "status": it["status"], "why": it["why"], "evidence": it.get("evidence"),
            "asked": it.get("asked")}


def records(state: State) -> list[dict]:
    d = Path(state.ws.root) / "reconcile"
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else ():
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r["ts"])


def undo(state: State, ident: str, author: str) -> dict:
    """Withdraw everything reconcile `ident` wrote, newest first (its retracts are withdrawn too, which re-applies
    the machine statements they had withdrawn)."""
    path = _record_path(state.ws, ident)
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("undone"):
        return record
    with hold(state, author, "reconcile-undo"):
        tag = AUTHOR_PREFIX + ident
        out = []
        for w in sorted(record["written"], key=lambda w: -w["evidence"]):
            row = state.evidence(w["evidence"])
            if row is None or row["status"] == "retracted":
                continue
            o = state.retract(w["evidence"], tag, source=SOURCE, context={"reconcile": ident, "undo": True})
            out.append({"evidence": o.evidence_id, "target": w["evidence"], "status": o.status})
        state.verify()
        record["undone"] = {"by": author, "ts": _now(), "written": out}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        return record


# --------------------------------------------------------------------------- background planning
class Job:
    """One plan computation per recording, in a background thread: ``Job.start(state, scope)``, ``Job.of(state)``."""

    _jobs: dict = {}
    _guard = threading.Lock()

    def __init__(self, state: State, scope: dict | None, by: str):
        self.st, self.scope, self.by = state, scope, by
        self.status = "running"  # running | done | failed | cancelled | applied | discarded
        self.progress = {"stage": "queued", "done": 0, "total": 0}
        self.plan: Plan | None = None
        self.error: str | None = None
        self.result: dict | None = None
        self.started, self.finished = _now(), None
        self.cancel = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"de2-reconcile-{state.ws.dataset}", daemon=True)

    @classmethod
    def of(cls, state: State) -> "Job | None":
        with cls._guard:
            return cls._jobs.get(_root_key(state.ws))

    @classmethod
    def start(cls, state: State, scope: dict | None, by: str) -> "Job":
        with cls._guard:
            job = cls._jobs.get(_root_key(state.ws))
            if job is not None and job.status == "running":
                return job
            job = cls._jobs[_root_key(state.ws)] = Job(state, scope, by)
        job.thread.start()
        return job

    def _progress(self, stage, done, total) -> None:
        self.progress = {"stage": stage, "done": int(done), "total": int(total)}

    def _run(self) -> None:
        try:
            self.plan = plan(self.st, self.scope, self._progress, cancel=self.cancel)
            self.status = "done"
        except InterruptedError:
            self.status = "cancelled"
        except Exception as exc:  # reported on the page; the state is untouched
            log.exception("reconcile plan failed")
            self.error, self.status = type(exc).__name__, "failed"
        finally:
            self.finished = _now()

    def stale(self) -> bool | None:
        """Did the state change since the plan? None while a locked operation holds the state (never waits)."""
        if self.plan is None:
            return False
        if not self.st.lock.acquire(timeout=0.2):
            return None
        try:
            return fingerprint(self.st) != self.plan.fingerprint
        finally:
            self.st.lock.release()

    def refresh(self) -> bool:
        """Re-check the plan's items when the state changed since (never waits for a locked operation)."""
        if self.plan is None or self.status != "done":
            return False
        changed = self.stale()
        if changed:
            if not self.st.lock.acquire(timeout=0.2):
                return False
            try:
                revalidate(self.st, self.plan)
            finally:
                self.st.lock.release()
        return bool(changed)

    def view(self) -> dict:
        self.refresh()
        plan_ = None
        if self.plan is not None:
            plan_ = {k: v for k, v in self.plan.to_dict().items() if k != "items"}
            plan_["status"] = dict(Counter(i.get("status", "open") for i in self.plan.items))
            plan_["changed"] = [{"id": i["id"], "status": i["status"], "why": i.get("why")} for i in self.plan.items
                                if i.get("status") in ("gone", "needs_recompute")]
        return {"status": self.status, "progress": dict(self.progress), "by": self.by, "scope": self.scope,
                "started": self.started, "finished": self.finished, "error": self.error,
                "stale": False if self.status != "done" else self.stale(),
                "plan": plan_, "result": self.result}
