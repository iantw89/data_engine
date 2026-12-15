"""A new calibration for an IMPORTED recording: plan, then apply exactly as shown (docs/REDESIGN.md section 16).

An imported recording (no pipeline) reads its calibration from ``source.json["calibration"]``: a data_management
calibration VERSION ({version, sha256, dataset, path: the verified local copy}; de2.dm_adapter), fixed at import or by
the migration. The admin switches it to another version of the dataset (``plan_version``: the version is resolved
through data_management and copied locally, verified by sha256; there is no file path to type). A change of the
dataset's active version in data_management never changes the recording by itself: the panel shows that it differs. Changing it changes every 3D position and every machine conclusion measured with them; the human
statements anchor on detections and are kept exactly.

The operation is ONE recorded machine change followed by the machine rules that depend on geometry, the body of
``pipeline/change.rebase`` with the calibration as the only input that moves:

1. ``switch``: one ``State.change_detections`` statement (kind ``detections``, source ``machine:calibration``, nothing
   in the table changes) names the new calibration in source.json (with ``calibration_imported``: the import's, kept
   once) and records the old and new descriptor (path, sha256, size, mtime) in its context. It moves the detection
   epoch, so every content cache keyed by it and every identity / epoch cache is invalid at once; then the registry is
   emptied except the caches and objects listed in KEEP_CACHES / KEEP_OBJECTS (each with why it does not depend on the
   cameras; deny by default), the Geometry is built again from source.json (its memo folder's fingerprint names the
   calibration: the old rows are deleted; the old round's tracks3d no longer seeds it: ``geometry3d.seed_path``).
2. ``reconcile.plan`` / ``apply``: every machine link re-checked with the new geometry (seen apart, two poses,
   inconsistent; human links are never touched), lone tracklets attached again, the join decision, its comparisons.
3. ``sametime.enforce`` over every person (the view test does not depend on the calibration; run for the people step 2
   changed and, as in change.rebase, for all).
4. ``State.verify``.

``plan(state, path)`` runs 1-4 on a COPY (``reconcile.snapshot``: the recording stays usable) and returns what would
change (links withdrawn / added by reason, people split / merged and why, comparisons raised, the share of instants with
3D per person, reprojection error per camera, 3D jumps, human answers the new geometry measures apart, old / new file
and hash) - in two parts (``cause``: what a re-run of the same rules with the calibration in use, computed on a second
copy in the same job, also does; what the new file causes: new / avoided items; docs 16.8) - with a fingerprint: the recording's statements (``reconcile.fingerprint``), the calibration in use and the
new file's sha256. ``apply(state, fingerprint, by)`` refuses unless that fingerprint is still the recording's and the
file is unchanged; takes a backup (``reconcile.snapshot`` into ``<data root>/_backups/<recording>.before_recalibration-
<YYYYmmdd-HHMMSS>/``); replays 1-4 with the plan's reconcile difference (the same items, revalidated); compares the
result with the plan's (``digest``: every identity's tracklets and the active edges) and says whether it is exact.
While it runs the recording is locked (``reconcile.hold``: changing requests get ``recording.locked``); the State's lock
is held only for the switch and the reconcile's own locked part - never while waiting for another thread (lock order:
the marker, then State.lock, then the Geometry's / registry's own locks).
The valid area's mark (de2.valid_area) does not lock the recording: inside the hold it is lifted (an automatic
undo) before the first change and stated again by ``valid_area.settle`` (a refresh) at the end; the plan lifts it on
its copy too, so the apply stays exact. A failure midway leaves the recording unmarked (the error says so).

Undo is a recalibration back to the previous file (the record names it); the backup is the safety net. A bare retract
of the switch is refused (``recalibration.use_panel``): it would restore source.json without the rules.

Human evidence: append-only and never altered here; a held conclusion that now contradicts a human answer leaves the
answer standing (machine links only are withdrawn; machine merges meet human ``different``s as always). Human ``same``
answers the new geometry measures apart are LISTED in the plan (``human_apart``); they are not re-asked by this
operation (docs 16: open question for the owner).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import config
from .state import BAD_POSE, OUT, State

log = logging.getLogger(__name__)

SOURCE = "machine:calibration"
AUTHOR_PREFIX = "recalibrate:"
PLAN_AUTHOR = "recalibrate-plan"
CONVENTIONS = ("canvas", "convention", "output_resolution", "padding", "scale", "world_units")
LENS_TERMS = (4, 5, 8, 12, 14)  # the distortion vector lengths OpenCV's model takes

# What a calibration change leaves in the registry (de2.derived): everything else is emptied / dropped. Each entry: why
# its values do not depend on the cameras (a value keyed by the detection epoch would be unreachable anyway; these are
# kept only to spare their recomputation).
KEEP_CACHES = {
    "looks.*": "appearance per identity content (vectors, flags, detection epoch): no geometry",
    "decide.looks": "appearance tables of the join decision (detection epoch, vector files): no geometry",
    "groups.tracker": "tracker ids per detection (immutable files, detection epoch)",
    "groups.frames": "who else is in a frame (detection table)",
    "groups.crowd": "crowding in a frame (boxes in the image)",
    "done.span": "the recording's first and last instant (detection table)",
    "state.replaced": "detections a detection change replaced (its history file)",
    "sametime.pair": "the same-time measurement is a view test in image pixels (hip-centre gap, one pose): no cameras",
}
KEEP_OBJECTS = {
    "edits.followups": "the answers' follow-ups (results delivered to pages; bookkeeping)",
    "groups.worker": "the suggested groups' worker thread (its values live in registry caches, emptied here)",
    "questions.engine": "users' sticky references and the asked rows (user state); its values live in registry caches",
    "looks.loading": "thread bookkeeping",
    "looks.warming": "thread bookkeeping",
    "suspects.loads": "a counter",
    "suspects.vectors": "the appearance vector set (files, detection epoch): no geometry",
    "decide.looks": "the join decision's appearance tables (detection epoch, vector files): no geometry",
    "recalibrate.job": "this operation's own job",
    "recalibrate.plan": "this operation's own plan (fingerprinted)",
}


class RecalError(ValueError):
    """Refused: ``code`` (an i18n key) and ``values``."""

    def __init__(self, code: str, **values):
        super().__init__(f"{code}: {values}")
        self.code, self.values = code, values


class Stale(RecalError):
    def __init__(self):
        super().__init__("recalibration.stale")


class NoPlan(RecalError):
    def __init__(self):
        super().__init__("recalibration.no_plan")


# --------------------------------------------------------------------------- the file
def describe(path) -> dict:
    """The descriptor source.json keeps (path, sha256, size, mtime_ns), as the import wrote it."""
    p = Path(path).resolve()
    data = p.read_bytes()
    st = p.stat()
    return {"path": str(p), "sha256": hashlib.sha256(data).hexdigest(), "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns)}


def validate(state: State, path, extra: dict | None = None) -> dict:
    """The new file's descriptor when the recording can take it, else RecalError: an imported recording (a pipeline
    workspace decides its calibration through its own stage, docs 2.1 / 16), nothing pending, a readable calibration in
    the same frame conventions as the one in use (canvas, convention, resolution, padding, scale, units), every camera
    of the recording present with K 3x3, a lens vector OpenCV takes, rvec / tvec of 3, all finite; not the file in use."""
    from data_engine.dataset import Dataset
    from data_engine.geometry import load_calibration
    src = state.ws.source()
    if src.get("origin") == "pipeline" or src.get("pipeline"):
        raise RecalError("recalibration.pipeline")
    if src.get("pending"):
        raise RecalError("recalibration.pending")
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise RecalError("recalibration.no_file", path=str(path)[:300])
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        cams = data["cameras"]
        assert isinstance(cams, dict) and cams
    except (OSError, ValueError, KeyError, AssertionError, TypeError):
        raise RecalError("recalibration.unreadable", path=str(p)[:300]) from None
    current = src.get("calibration") or {}
    if current.get("path") and Path(current["path"]).is_file():
        old = json.loads(Path(current["path"]).read_text(encoding="utf-8"))
        differ = [k for k in CONVENTIONS if k in old and old.get(k) != data.get(k)]
        if differ:
            raise RecalError("recalibration.other_frame", fields=", ".join(differ))
    ds = Dataset.load(Path(src["dataset_json"]["path"]))
    missing, bad = [], []
    for name in state.cameras:
        cid = ds.cameras[name].calibration_id
        if cid is None:
            continue
        v = cams.get(str(cid))
        if v is None:
            missing.append(name)
            continue
        try:
            K, D = np.asarray(v["K"], float), np.asarray(v["D"], float).ravel()
            rv, tv = np.asarray(v["rvec"], float).ravel(), np.asarray(v["tvec"], float).ravel()
            ok = K.shape == (3, 3) and len(D) in LENS_TERMS and rv.shape == (3,) and tv.shape == (3,) and \
                all(np.isfinite(a).all() for a in (K, D, rv, tv))
        except (KeyError, ValueError, TypeError):
            ok = False
        if not ok:
            bad.append(name)
    if missing:
        raise RecalError("recalibration.missing_cameras", cameras=", ".join(missing))
    if bad:
        raise RecalError("recalibration.bad_cameras", cameras=", ".join(bad))
    try:
        load_calibration(p, None)
    except Exception:
        raise RecalError("recalibration.unreadable", path=str(p)[:300]) from None
    desc = describe(p)
    if extra:  # the data_management version this file is (plan_version): named in source.json with it
        if extra.get("sha256") and extra["sha256"] != desc["sha256"]:
            raise RecalError("dm.hash_mismatch")
        desc.update({k: extra[k] for k in VERSION_KEYS if extra.get(k) is not None})
    if desc["sha256"] == current.get("sha256"):
        raise RecalError("recalibration.same_file")
    return desc


VERSION_KEYS = ("version", "dataset", "base_version", "cameras_overridden")


def plan_version(state: State, version: str, by: str = "admin", store=None, progress=None, workdir=None) -> dict:
    """``plan`` for a data_management calibration version of the recording's dataset: resolved and copied locally
    through de2.dm_adapter (``materialize``: verified by sha256), then planned exactly as a file would be."""
    from . import dm_adapter
    store = store if store is not None else dm_adapter.reader()
    try:
        desc = dm_adapter.materialize(store, dm_adapter.dataset_id(state.ws.dataset), str(version),
                                      Path(state.ws.root).parent)
    except dm_adapter.StoreError as exc:
        raise RecalError(exc.code, version=str(version)[:120], detail=exc.detail[:300]) from None
    return plan(state, desc["path"], by, progress=progress, workdir=workdir, extra=desc)


def check_version(state: State, version: str, store=None) -> dict:
    """The refusals that need no work (the recording, the version exists, not the version in use) before a job."""
    from . import dm_adapter
    src = state.ws.source()
    if src.get("origin") == "pipeline" or src.get("pipeline"):
        raise RecalError("recalibration.pipeline")
    if src.get("pending"):
        raise RecalError("recalibration.pending")
    store = store if store is not None else dm_adapter.reader()
    try:
        c = store.calibration_file(dm_adapter.dataset_id(state.ws.dataset), str(version))
    except dm_adapter.StoreError as exc:
        raise RecalError(exc.code, version=str(version)[:120]) from None
    if c["sha256"] == (src.get("calibration") or {}).get("sha256"):
        raise RecalError("recalibration.same_file")
    return c


def data_management_view(state: State, store=None) -> dict:
    """What the panel shows from data_management: the dataset's active version, whether it differs from the
    recording's, the dataset's versions (newest first; those fitted for other datasets left out). Errors are shown, not
    raised (data_management unreachable: the recording keeps working with its verified local copy)."""
    from . import dm_adapter
    mine = state.ws.source().get("calibration") or {}
    try:
        store = store if store is not None else dm_adapter.reader()
        ds = dm_adapter.dataset_id(state.ws.dataset)
        versions = [v for v in store.calibration_versions(ds) if v.get("for_dataset", True)]
        active = next((v for v in versions if v.get("active")), None)
    except dm_adapter.StoreError as exc:
        return {"error": exc.code, "detail": exc.detail[:300], "recording": {k: mine.get(k) for k in (
            "version", "sha256", "match", "file_sha256")}}
    versions.sort(key=lambda v: (v.get("registered_at") or "", v["version"]), reverse=True)
    return {"dataset": ds, "active": active and {k: active[k] for k in ("version", "sha256")},
            "active_differs": bool(active) and active["sha256"] != mine.get("sha256"),
            "recording": {k: mine.get(k) for k in ("version", "sha256", "match", "file_sha256")},
            "versions": [{k: v.get(k) for k in ("version", "sha256", "base_version", "datasets", "active",
                                                "registered_at")} | {"in_use": v["sha256"] == mine.get("sha256")}
                         for v in versions]}


# --------------------------------------------------------------------------- step 1: the switch
def reset_derived(st: State) -> dict:
    """Everything derived from the cameras goes: the registry emptied except KEEP_CACHES / KEEP_OBJECTS."""
    return st.derived.reset(KEEP_CACHES, KEEP_OBJECTS)


def switch(st: State, desc: dict, author: str, context: dict | None = None):
    """One machine statement names `desc` as the calibration (the import's kept once as ``calibration_imported``);
    the derived state is reset and the Geometry built again from source.json. Returns (outcome, reset report)."""
    from .geometry3d import Geometry
    with st.lock:
        src = st.ws.source()
        old = src.get("calibration")
        update = {"calibration": dict(desc)}
        if not src.get("calibration_imported") and old:
            update["calibration_imported"] = dict(old)
        ctx = {"recalibration": {"old": old, "new": dict(desc), **(context or {})}}
        outcome = st.change_detections(update=None, source_update=update, author=author, source=SOURCE, context=ctx)
        reset = reset_derived(st)
        Geometry.of(st)
    return outcome, reset


# --------------------------------------------------------------------------- measures
def measure(st: State, g, listed: dict | None = None) -> dict:
    """The 3D the state has with geometry `g`: measured instants (all identities), per person (>= PEOPLE_MIN_CLEAR
    clear detections) the share of their instants with a 3D position, 3D jumps (root speed > RECAL_JUMP_MPS between
    measured instants at most RECAL_JUMP_MAX_GAP_S apart), and per camera the reprojection error of the triangulated
    joints into the member detections (1280-scale px; the median over a detection's confident joints; every
    RECAL_REPROJ_STRIDE-th instant; bad_pose detections left out). `listed`: {identity: n_clear} to report shares of."""
    from .geometry3d import INCH
    started = time.perf_counter()
    ids = st.identities()
    flags = st.flags
    per_cam: dict = defaultdict(list)
    total = jumps = 0
    shares, people = {}, []
    for r in ids:
        try:
            p = g.positions(int(r["id"]))
        except KeyError:
            continue
        if not len(p):
            continue
        m = p.measured
        n_m = int(m.sum())
        total += n_m
        if r["n_clear"] >= config.PEOPLE_MIN_CLEAR:
            people.append(n_m / len(p))
        if listed is not None and int(r["id"]) in listed:
            shares[int(r["id"])] = round(n_m / len(p), 4)
        k = np.flatnonzero(m)
        if len(k) > 1:
            dt = np.diff(p.t[k]).astype(np.float64) / config.SYNC_HZ
            d = np.linalg.norm(np.diff(p.root[k].astype(np.float64), axis=0), axis=1)
            close = dt <= config.RECAL_JUMP_MAX_GAP_S
            jumps += int(((d / np.maximum(dt, 1e-9)) > config.RECAL_JUMP_MPS)[close].sum())
        rows = k[(p.t[k] % config.RECAL_REPROJ_STRIDE) == 0]
        if not len(rows):
            continue
        for c in range(p.dets.shape[1]):
            cam = g.cams[c]
            if cam is None:
                continue
            dd = p.dets[rows, c]
            use = dd >= 0
            if not use.any():
                continue
            dd = dd[use]
            ok = (flags[dd] & (OUT | BAD_POSE)) == 0
            if not ok.any():
                continue
            dd, jr = dd[ok], p.joints[rows[use][ok]].astype(np.float64)
            kp = np.asarray(g.kp[dd], np.float64)
            proj = cam.project(jr.reshape(-1, 3) / INCH, verify=False).reshape(len(dd), 17, 2)
            err = np.linalg.norm(proj - kp[:, :, :2], axis=-1) * cam.to_cvat
            good = np.isfinite(err) & (kp[:, :, 2] >= config.JOINT_PEAK)
            err = np.where(good, err, np.nan)
            enough = good.sum(axis=1) >= 1
            if enough.any():
                per_cam[st.cameras[c]].append(np.nanmedian(err[enough], axis=1))
    cams = {}
    for name in st.cameras:
        v = np.concatenate(per_cam[name]) if per_cam.get(name) else np.zeros(0)
        cams[name] = {"n": int(len(v)), "median_px": round(float(np.median(v)), 2) if len(v) else None,
                      "p90_px": round(float(np.percentile(v, 90)), 2) if len(v) else None}
    return {"positions": int(total), "jumps": int(jumps), "people": len(people),
            "people_share_median": round(float(np.median(people)), 4) if people else None,
            "shares": shares, "reprojection": cams, "seconds": round(time.perf_counter() - started, 1)}


def human_apart(st: State) -> dict:
    """Human ``same`` statements in force whose two sides the geometric State check (seen apart / two poses /
    inconsistent; geometry3d.check) measures as two objects now: {evidence id: {kind, instants, t}}."""
    from . import geometry3d
    out = {}
    with st.lock:
        stmts = [(int(e), np.asarray(sa, np.int64), np.asarray(sb, np.int64))
                 for e, (rel, sa, sb) in sorted(st._member_st.items()) if rel == "same"]
        tl, fl = st.tracklet_of, st.flags
    for eid, sa, sb in stmts:
        def side(x):
            x = x[(x >= 0) & (x < len(tl))]
            x = x[(fl[x] & OUT) == 0]
            return {int(t) for t in tl[x].tolist() if t >= 0}
        a, b = side(sa), side(sb)
        b -= a
        if not a or not b:
            continue
        try:
            c = geometry3d.check(st, sorted(a), sorted(b))
        except KeyError:
            continue
        if c:
            d = c.get("detail") or {}
            out[eid] = {"kind": c.get("kind"), "instants": d.get("instants") or d.get("samples"), "t": d.get("t")}
    return out


def digest(st: State) -> str:
    """Every identity's tracklets and the active edges: what 'the same result' means for apply."""
    h = hashlib.sha1()
    with st.lock:
        for r in sorted(st.identities(), key=lambda r: r["id"]):
            h.update(f"{r['id']}:{sorted(st.tracklets_of(r['id']))};".encode())
        h.update(b"|")
        for i in sorted(e.id for e in st._edges.values() if e.active):
            h.update(f"{i},".encode())
    return h.hexdigest()


def _asked(st: State) -> dict:
    return {int(r["id"]): r for r in st.asked_get()}


def _fingerprint(state: State, desc: dict) -> str:
    from . import reconcile
    cur = (state.ws.source().get("calibration") or {}).get("sha256")
    return hashlib.sha1(f"{reconcile.fingerprint(state)}|{cur}|{desc['sha256']}".encode()).hexdigest()


# --------------------------------------------------------------------------- plan
def _rules(st: State, desc: dict, author: str, ident: str | None, rplan=None, progress=None, switched=None) -> dict:
    """Steps 1-4 on `st` (a copy in plan, the recording in apply). With `rplan` (apply) the plan's reconcile
    difference is applied (revalidated) instead of computed; `switched`: step 1 done already (outcome, reset).
    Returns what each step did."""
    from . import reconcile, sametime
    report = progress or (lambda *a: None)
    out = {}
    if desc is None:  # the baseline: the same rules on the state as it is, with the calibration in use
        out["switch"] = None
    else:
        report("switch", 0, 1)
        outcome, reset = switched or switch(st, desc, author, {"id": ident})
        out["switch"] = {"evidence": outcome.evidence_id, "status": outcome.status, "reset": reset}
    if rplan is None:
        report("reconcile_plan", 0, 1)
        rplan = reconcile.plan(st, None, progress=lambda stage, d, t: report(f"reconcile:{stage}", d, t))
        out["reconcile_plan"] = copy.deepcopy(rplan.to_dict())
    report("reconcile_apply", 0, 1)
    rec = reconcile.apply(st, rplan, author, ident=ident)
    out["reconcile"] = {k: rec.get(k) for k in ("id", "accepted", "refused", "written", "skipped", "effect", "decide",
                                                "same_time")}
    # the people the join decision (appearance, inside reconcile.apply) separated: per split identity, how many times
    split = Counter()
    for w in rec.get("written") or []:
        if w.get("op") == "decide_unlink":
            row = st.evidence(int(w["evidence"])) or {}
            for kept, _new in (row.get("result") or {}).get("split") or []:
                split[int(kept)] += 1
    out["decide_splits"] = dict(split)
    report("same_time", 0, 1)
    rep = sametime.enforce(st, None, author=sametime.AUTHOR)
    out["same_time"] = {"withdrawn": [{"identity": w["identity"], "evidence": w["evidence"], "links": len(w["links"]),
                                       "raised": list(w["raised"]), "dets_changed": w["dets_changed"]}
                                      for w in rep["withdrawn"]],
                        "held": len(rep["held"]), "odd": len(rep["odd"])}
    report("verify", 0, 1)
    st.verify()
    return out


def _baseline(cs: State, directory: Path, progress=None) -> dict:
    """The rules (reconcile, the join decision, the same-time rule) re-run on a snapshot of `cs` WITHOUT a calibration
    change: what they would do on today's state anyway. Returns _rules' report."""
    from . import reconcile
    from .geometry3d import Geometry
    directory.mkdir(parents=True, exist_ok=True)
    copy_ws, _, _ = reconcile.snapshot(cs, directory)
    meta = Path(cs.ws.cache) / "positions" / "memo.json"
    if meta.is_file():
        (copy_ws.cache / "positions").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(meta, copy_ws.cache / "positions" / "memo.json")
    cb = State.open(copy_ws)
    try:
        Geometry.of(cb)
        return _rules(cb, None, PLAN_AUTHOR, None, progress=progress)
    finally:
        g = cb.derived.peek("geometry")
        if g is not None:
            g.close()
        cb.close()


def _changes(done: dict) -> dict:
    """What a run of the rules changed, as comparable items: {key: {kind, identities, n}} - a reconcile link item
    (op, rule, the two tracklets), a person the join decision split, a person the same-time rule separated."""
    out = {}
    for it in (done.get("reconcile_plan") or {}).get("items") or []:
        key = (it["op"], it["rule"], min(int(it["ta"]), int(it["tb"])), max(int(it["ta"]), int(it["tb"])))
        out[key] = {"kind": f"{it['op']}:{it['reason']['kind']}", "identities": list(it.get("identities") or []), "n": 1}
    for i, n in (done.get("decide_splits") or {}).items():
        out[("decide", "two_looks", int(i))] = {"kind": "decide:two_looks", "identities": [int(i)], "n": int(n)}
    withdrawn = list(done["same_time"]["withdrawn"]) + list(
        ((done.get("reconcile") or {}).get("same_time") or {}).get("withdrawn") or [])
    for w in withdrawn:
        k = ("same_time", "unlink", int(w["identity"]))
        prev = out.get(k, {"n": 0})
        out[k] = {"kind": "same_time", "identities": [int(w["identity"])], "n": prev["n"] + int(w["links"])}
    return out


def _part(items: dict, keys) -> dict:
    """Counts by kind and the per-person list of a set of change items."""
    kinds, people = Counter(), defaultdict(Counter)
    for k in keys:
        it = items[k]
        kinds[it["kind"]] += it["n"]
        for i in it["identities"]:
            people[int(i)][it["kind"]] += it["n"]
    return {"count": int(sum(kinds.values())), "items": len(list(keys)), "by_kind": dict(kinds),
            "people": {str(i): dict(c) for i, c in sorted(people.items())}}


def cause(base_done: dict, done: dict) -> dict:
    """The plan in two parts: what any re-run of the machine rules on today's state does (in the baseline AND in the
    plan: independent of the calibration), and what the new calibration causes (in the plan only: new; in the
    baseline only: avoided)."""
    b, p = _changes(base_done), _changes(done)
    both = sorted(set(b) & set(p))
    return {"independent": _part(p, both), "calibration": {"new": _part(p, sorted(set(p) - set(b))),
                                                           "avoided": _part(b, sorted(set(b) - set(p)))}}


def plan(state: State, path, by: str = "admin", progress=None, workdir=None, extra: dict | None = None) -> dict:
    """What a recalibration to `path` would do, computed on a copy (nothing of the recording changes). Kept with the
    State (registry object ``recalibrate.plan``) for ``apply``. Returns the summary shown to the admin."""
    from . import reconcile
    from .geometry3d import Geometry
    report = progress or (lambda *a: None)
    desc = validate(state, path, extra)
    started = time.perf_counter()
    timings = {}
    tmp = Path(tempfile.mkdtemp(prefix="de2-recal-", dir=str(workdir) if workdir else None))
    cs = base_done = None
    try:
        report("snapshot", 0, 1)
        old_desc = state.ws.source().get("calibration")
        fp_state = _fingerprint(state, desc)
        copy_ws, _, _ = reconcile.snapshot(state, tmp)
        if _fingerprint(state, desc) != fp_state:  # something was stated while the copy was taken: once more
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            fp_state = _fingerprint(state, desc)
            copy_ws, _, _ = reconcile.snapshot(state, tmp)
        meta = Path(state.ws.cache) / "positions" / "memo.json"
        if meta.is_file():  # copied, never linked (the copy's geometry rewrites it)
            (copy_ws.cache / "positions").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(meta, copy_ws.cache / "positions" / "memo.json")
        timings["snapshot_s"] = round(time.perf_counter() - started, 1)
        cs = State.open(copy_ws)
        # the apply lifts the valid area's mark first (valid_area.lifting): so does the plan, on its copy
        from . import valid_area
        lifted = valid_area.lift(cs, by, "recalibrate")
        report("before", 0, 1)
        mark = time.perf_counter()
        before_ident, weight = reconcile._partition(cs)
        names = {r["id"]: r for r in cs.identities(config.PEOPLE_MIN_CLEAR)}
        listed = {i: names[i]["n_clear"] for i in list(names)[:config.RECAL_SHARE_LISTED]}
        g0 = Geometry.of(cs)
        m_before = measure(cs, g0, listed)
        apart_before = human_apart(cs)
        asked_before = _asked(cs)
        timings["before_s"] = round(time.perf_counter() - mark, 1)
        # the baseline: the same rules re-run on a copy of the copy with the calibration in use (what any re-run of
        # the machine rules would do today, independent of the camera file)
        mark = time.perf_counter()
        report("baseline", 0, 1)
        base_done = _baseline(cs, tmp / "baseline", lambda stage, d, t: report(f"baseline:{stage}", d, t))
        timings["baseline_s"] = round(time.perf_counter() - mark, 1)
        mark = time.perf_counter()
        done = _rules(cs, desc, PLAN_AUTHOR, None, progress=report)
        timings["rules_s"] = round(time.perf_counter() - mark, 1)
        report("after", 0, 1)
        mark = time.perf_counter()
        after_ident, _ = reconcile._partition(cs)
        g1 = Geometry.of(cs)
        m_after = measure(cs, g1, listed)
        apart_after = human_apart(cs)
        asked_after = _asked(cs)
        result = digest(cs)
        effect = reconcile._effect(cs, before_ident, after_ident, weight, lambda t: True)
        timings["after_s"] = round(time.perf_counter() - mark, 1)
    finally:
        if cs is not None:
            g = cs.derived.peek("geometry")
            if g is not None:
                g.close()
            cs.close()
        import gc
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
    rp = done["reconcile_plan"]
    why: dict = defaultdict(Counter)  # per identity before: what took links away or added them
    for it in rp["items"]:
        for i in it.get("identities") or []:
            why[int(i)][f"{it['op']}:{it['reason']['kind']}"] += 1
    for w in done["same_time"]["withdrawn"]:
        why[int(w["identity"])]["same_time"] += w["links"]
    for w in (done["reconcile"].get("same_time") or {}).get("withdrawn") or []:
        why[int(w["identity"])]["same_time"] += w["links"]
    for i, n in (done.get("decide_splits") or {}).items():
        why[int(i)]["decide:two_looks"] += n
    new_asked = [r for i, r in asked_after.items() if i not in asked_before]
    changed_asked = [r for i, r in asked_after.items() if i in asked_before and asked_before[i]["state"] != r["state"]]
    rows = []
    for i, n in listed.items():
        rows.append({"identity": i, "label": names[i].get("label"), "n_clear": n,
                     "before": m_before["shares"].get(i), "after": m_after["shares"].get(i)})
    summary = {
        "old": old_desc, "new": desc, "imported": state.ws.source().get("calibration_imported") or old_desc,
        # the plan in two parts (the whole plan is what apply does): "independent" = what any re-run of the machine
        # rules on today's state does (an imported recording never had one), "calibration" = new / avoided items
        # relative to that baseline
        "cause": cause(base_done, done),
        "links": {"remove_by_reason": rp["counts"].get("remove_by_reason"), "add_by_rule": rp["counts"].get("add_by_rule"),
                  "removed": rp["counts"].get("remove"), "added": rp["counts"].get("add"),
                  "supporting_add": rp["counts"].get("supporting_add"),
                  "supporting_remove": rp["counts"].get("supporting_remove"),
                  "decide": done["reconcile"].get("decide"),
                  "items": [{"op": it["op"], "rule": it["rule"], "reason": it["reason"]["kind"], "ta": it["ta"],
                             "tb": it["tb"], "identities": it.get("identities"), "affected": it.get("affected")}
                            for it in rp["items"][:2000]],
                  "same_time_withdrawn": sum(w["links"] for w in done["same_time"]["withdrawn"]) +
                  sum(w["links"] for w in ((done["reconcile"].get("same_time") or {}).get("withdrawn") or []))},
        "identities": {"splits": effect["splits"], "merges": effect["merges"], "dets_changing": effect["dets_changing"],
                       "identities_changing": effect["identities_changing"],
                       "newly_alone": len(effect["newly_alone"]), "no_longer_alone": len(effect["no_longer_alone"]),
                       "why": {str(i): dict(c) for i, c in why.items() if any(
                           s["identity"] == i for s in effect["splits"]) or any(
                           i in m["identities"] for m in effect["merges"])}},
        "prompts": {"opened": dict(Counter(f"{r['shape']}:{(r.get('evidence') or {}).get('reason', '') if isinstance(r.get('evidence'), dict) else ''}"
                                           for r in new_asked)),
                    "changed": len(changed_asked)},
        "measures": {"before": {k: v for k, v in m_before.items() if k != "shares"},
                     "after": {k: v for k, v in m_after.items() if k != "shares"}, "people": rows},
        "human_apart": {"before": len(apart_before), "after": len(apart_after),
                        "new": sorted(set(apart_after) - set(apart_before)),
                        "gone": sorted(set(apart_before) - set(apart_after)),
                        "detail": {str(k): v for k, v in apart_after.items() if k not in apart_before}},
        "notes": rp.get("notes") or [],
        # the detections marked outside the valid area are back while the rules run (counted in the changes above)
        # and the mark is made again for the new calibration at the end of the apply
        "valid_area": {"lifted": (lifted or {}).get("retracted")},
        "timings": {**timings, "plan_s": round(time.perf_counter() - started, 1)},
    }
    fingerprint = fp_state
    state.derived.put("recalibrate.plan", {"fingerprint": fingerprint, "desc": desc, "by": by,
                                           "reconcile": rp, "digest": result, "summary": summary})
    return {"fingerprint": fingerprint, **summary}


# --------------------------------------------------------------------------- apply
def _quiet(state: State) -> None:
    """Wait for the answers' follow-ups still running (they commit machine attaches); refused if they do not end."""
    from .edits import FollowUps
    f = state.derived.peek("edits.followups")
    if f is None:
        return
    end = time.perf_counter() + config.RECAL_FOLLOWUP_WAIT_S
    while time.perf_counter() < end:
        with f._lock:
            busy = any(r["pending"] for r in f._results.values())
        if not busy:
            return
        time.sleep(0.1)
    raise RecalError("recalibration.busy")


def apply(state: State, fingerprint: str, by: str, backup_root=None, progress=None) -> dict:
    """Apply the plan shown with `fingerprint` (see the module docstring). Raises NoPlan, Stale, RecalError
    (file_changed, busy), reconcile.Locked."""
    from . import reconcile
    kept = state.derived.peek("recalibrate.plan")
    if not kept or kept["fingerprint"] != fingerprint:
        raise NoPlan()
    desc = kept["desc"]
    ident = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    _quiet(state)
    from . import valid_area
    with valid_area.lifting(state, by, "recalibrate") as va, \
            reconcile.hold(state, by, "recalibrate", ident, lock=False):
        with state.lock:
            if _fingerprint(state, desc) != fingerprint:
                raise Stale()
            if not Path(desc["path"]).is_file() or describe(desc["path"])["sha256"] != desc["sha256"]:
                raise RecalError("recalibration.file_changed", path=desc["path"][:300])
            old = state.ws.source().get("calibration")
            root = Path(backup_root) if backup_root else Path(state.ws.root).parent / "_backups"
            backup = root / f"{state.ws.root.name}.before_recalibration-{time.strftime('%Y%m%d-%H%M%S')}"
            reconcile.snapshot(state, backup)
            rplan = reconcile.Plan.from_dict(copy.deepcopy(kept["reconcile"]))
            # the valid area's mark was decided with the old cameras: it goes first (as on the plan's copy) and is
            # made again with the new calibration at the end
            va.lift()
            # step 1 in the same hold of State.lock as the checks above (nothing can come between)
            switched = switch(state, desc, AUTHOR_PREFIX + ident, {"id": ident})
        # steps 2-4: the reconcile takes State.lock for its locked part and releases it before its join decision
        # (worker threads need it); the marker stays until the end
        done = _rules(state, desc, AUTHOR_PREFIX + ident, ident, rplan=rplan, progress=progress, switched=switched)
        result = digest(state)
        # still inside the recording lock: the mark for the new calibration (never raises; a failure leaves the
        # recording unmarked and is in the record)
        marked = va.settle(ident)
    state.derived.drop("recalibrate.plan")
    record = {"id": ident, "by": by, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset": state.ws.dataset,
              "old": old, "new": desc, "backup": str(backup), "fingerprint": fingerprint,
              "exact": result == kept["digest"], "digest": result, "planned_digest": kept["digest"],
              "switch": {k: v for k, v in done["switch"].items() if k != "reset"}, "reset": done["switch"]["reset"],
              "reconcile": done["reconcile"], "same_time": done["same_time"], "valid_area": marked,
              "apply_s": round(time.perf_counter() - started, 1)}
    path = Path(state.ws.root) / "recalibrate" / f"{ident}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)
    if not record["exact"]:
        log.warning("recalibration %s of %s differs from its plan (backup %s)", ident, state.ws.dataset, backup)
    return record


def records(state: State) -> list[dict]:
    d = Path(state.ws.root) / "recalibrate"
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else ():
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r["ts"])


def current(state: State) -> dict:
    """What the Admin panel shows: the calibration in use, the import's, the last recalibration."""
    src = state.ws.source()
    done = records(state)
    last = done[-1] if done else None
    return {"calibration": src.get("calibration"), "imported": src.get("calibration_imported") or src.get("calibration"),
            "pipeline": bool(src.get("origin") == "pipeline" or src.get("pipeline")),
            "last": None if last is None else {k: last.get(k) for k in ("id", "by", "ts", "old", "new", "backup",
                                                                        "exact", "apply_s")}}


# --------------------------------------------------------------------------- background jobs (the Admin page)
class Job:
    """One plan or apply per recording in a background thread (``Job.of(state)``); the page polls ``view``."""

    def __init__(self, state: State, kind: str, by: str):
        self.st, self.kind, self.by = state, kind, by
        self.status = "running"  # running | done | failed
        self.progress = {"stage": "queued", "done": 0, "total": 0}
        self.result = None
        self.error = None
        self.started = time.time()
        self.finished = None

    @classmethod
    def of(cls, state: State) -> "Job | None":
        return state.derived.peek("recalibrate.job")

    @classmethod
    def start(cls, state: State, kind: str, by: str, fn) -> "Job":
        held = cls.of(state)
        if held is not None and held.status == "running":
            raise RecalError("recalibration.running")
        job = cls(state, kind, by)
        state.derived.put("recalibrate.job", job)

        def run():
            from .reconcile import Locked
            try:
                job.result = fn(job._progress)
                job.status = "done"
            except RecalError as exc:
                job.status, job.error = "failed", {"code": exc.code, "values": exc.values}
            except Locked as exc:
                job.status, job.error = "failed", {"code": "recording.locked", "values": {
                    "by": str(exc.marker.get("by", ""))[:80], "what": str(exc.marker.get("what", ""))}}
            except Exception as exc:  # the page says it failed; the log has the details
                log.exception("recalibration %s failed", kind)
                job.status, job.error = "failed", {"code": "recalibration.failed", "values": {"what": type(exc).__name__}}
            job.finished = time.time()

        threading.Thread(target=run, name=f"de2-recal-{kind}-{state.ws.dataset}", daemon=True).start()
        return job

    def _progress(self, stage, done, total) -> None:
        self.progress = {"stage": str(stage), "done": int(done or 0), "total": int(total or 0)}

    def close(self) -> None:
        pass

    def view(self) -> dict:
        return {"kind": self.kind, "status": self.status, "progress": dict(self.progress), "by": self.by,
                "seconds": round((self.finished or time.time()) - self.started, 1), "result": self.result,
                "error": self.error}
