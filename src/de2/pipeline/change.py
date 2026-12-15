"""A new alignment or calibration generation, or new Autofit passes, on a workspace that already has a State
(docs/REDESIGN.md section 2).

While a workspace has human statements, the align, calibration and autofit stages do not touch what the State uses: a
newly confirmed generation / decision / pair of passes is kept in ``source.json["pending"]`` and the group stage
refuses to regroup. Then:

* NO human statements: a regroup from scratch is simpler and exact - the group stage reruns (its cost: the grouping,
  about 6-12 min an hour) and warm after it.
* human statements: ``apply`` keeps them (they anchor on detections) and recomputes what depends on time and
  geometry, under the recording lock: one ``State.change_detections`` statement (source ``machine:generation``) sets
  every detection's sync instant from the new sync table and names the new sync table / calibration in source.json;
  the geometry is rebuilt (positions from the new instants / cameras); then ``de2.reconcile``'s plan / apply on the
  natively grouped workspace (``grouping.rerun`` on a copy: every machine link recomputed with the statements, cuts and
  flags fixed; the difference applied). Its cost: one reconcile plan (about the grouping's) plus the apply.

``plan(p)`` says which applies, what each costs, and lists the human statements made on detections whose sync
instant moves (``moved_statements``: the person saw them at another instant than the new alignment puts them).

``preview(p)`` computes what the rebase would do, on a copy (``reconcile.snapshot``; the recording stays usable): the
switch, the reconcile and the same-time rule exactly as ``rebase`` runs them, and - first, on a copy of the copy - the
same rules WITHOUT the pending inputs (``recalibrate._baseline``), so the difference splits into what any re-run of the
rules does today and what the pending inputs cause. It is kept in ``pipeline/changes/preview.json`` with a fingerprint
(the State's statements and the pending inputs). ``run(p, apply=True, plan=FINGERPRINT)`` applies exactly that plan's
reconcile difference (revalidated) after a backup (``<data root>/_backups/<recording>.before_change-<time>``), refuses
when the fingerprint is no longer the recording's, and says whether the result is the planned one (``exact``). Pending
Autofit passes alone do not move instants or cameras: the geometry is not rebuilt for them.
The valid area's mark (de2.valid_area) does not lock the recording: inside the hold it is lifted (an automatic
undo) before the first change and stated again by ``valid_area.settle`` (a refresh) at the end; the plan lifts it on
its copy too, so the apply stays exact. A failure midway leaves the recording unmarked (the error says so).
"""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from .core import Pipeline, digest, now, read_json, write_json

PREVIEW = "preview.json"


def pending(p: Pipeline) -> dict:
    return p.source().get("pending") or {}


def sync_instants(sync_table: Path, cameras: list, frame_counts: dict) -> dict:
    """Per camera the first sync instant that shows each native frame (-1: none), as the grouping reads it."""
    with np.load(sync_table) as z:
        names = [str(c) for c in z["cameras"]]
        native = z["native"].astype(np.int64)
    out = {}
    for name in cameras:
        n = int(frame_counts[name])
        sync = np.full(n, -1, np.int32)
        if name in names:
            col = native[:, names.index(name)]
            shown = np.flatnonzero(col >= 0)
            frames = col[shown]
            ok = frames < n
            sync[frames[ok][::-1]] = shown[ok][::-1].astype(np.int32)
        out[name] = sync
    return out


def new_instants(p: Pipeline, st, sync_table: Path) -> np.ndarray:
    from data_engine.dataset import Dataset
    ds = Dataset.load(p.dataset_json)
    sync = sync_instants(sync_table, st.cameras, {c: ds.cameras[c].frame_count for c in st.cameras})
    cam, frame = np.asarray(st.det["cam"]), np.asarray(st.det["frame"])
    t = np.full(st.n_det, -1, np.int32)
    for c, name in enumerate(st.cameras):
        m = np.flatnonzero(cam == c)
        f = frame[m]
        ok = f < len(sync[name])
        t[m[ok]] = sync[name][f[ok]]
    return t


def plan(p: Pipeline) -> dict:
    from ..state import State
    if not p.ws.db.is_file():
        return {"needed": False, "why": "no state yet: the pipeline's group stage uses the confirmed generation"}
    st = State.open(p.ws)
    pend = pending(p)
    statements = st.statements()
    out = {"needed": bool(pend), "pending": {k: (v or {}).get("generation", (v or {}).get("sha256"))
                                             for k, v in pend.items() if k != "autofit"},
           "human_statements": len(statements)}
    if pend.get("autofit"):
        a = pend["autofit"]
        out["pending"]["autofit"] = {"generation": a.get("generation"),
                                     "forward": (a.get("forward") or {}).get("sha256"),
                                     "identities": (a.get("hints") or {}).get("identities")}
    if not pend:
        out["why"] = "nothing pending: the state uses the confirmed generation and calibration"
        return out
    moved = np.zeros(st.n_det, bool)
    if pend.get("sync_table"):
        t_new = new_instants(p, st, Path(pend["sync_table"]["path"]))
        moved = t_new != np.asarray(st.det["t"])
        out["detections_moving"] = int(moved.sum())
    listed = []
    for row in statements:
        try:
            dets = np.asarray(st._payload_dets(row), np.int64)
        except Exception:  # a statement whose payload names no detections
            dets = np.zeros(0, np.int64)
        dets = dets[(dets >= 0) & (dets < st.n_det)]
        if len(dets) and moved[dets].any():
            listed.append({"id": row["id"], "kind": row["kind"], "author": row["author"], "ts": row["ts"],
                           "moved": int(moved[dets].sum()), "of": int(len(dets)),
                           "cameras": sorted({st.cameras[int(c)] for c in np.asarray(st.det["cam"])[dets[moved[dets]]]})})
    out["moved_statements"] = listed
    if statements:
        out["choice"] = "rebase"
        out["cost"] = ("keep the human statements: the sync instants and positions are recomputed (when the alignment "
                       "or calibration moved) and the grouping rules rerun with every statement fixed (de2.reconcile "
                       "plan + apply, under the recording lock; about one grouping's time); `--preview` shows the plan "
                       "first, `--apply --plan FINGERPRINT` applies exactly it")
    else:
        out["choice"] = "regroup"
        out["cost"] = ("no human statements: regroup from scratch (the pipeline's group and warm stages, about 6-12 "
                       "min an hour; exact)")
    return out


def run(p: Pipeline, apply: bool = False, author: str = "cli", log=print,
        plan_fingerprint: str | None = None) -> dict:
    out = plan(p)
    if not apply or not out.get("needed"):
        return out
    if out["choice"] == "regroup":
        from . import core
        from .stages import remove_state
        src = p.source()
        pend = src.get("pending") or {}
        p.update_source(**{k: v for k, v in pend.items()}, pending=None)
        remove_state(p)
        out["result"] = core.run(p.dataset, p.data_root, from_="group", log=log)["stopped"]
        return out
    out["result"] = rebase(p, author, log=log, plan_fingerprint=plan_fingerprint)
    return out


class Stale(Exception):
    """The plan shown is not the recording's any more (a statement since, other pending inputs, no plan)."""


def geometric(pend: dict) -> bool:
    """Do the pending inputs move instants or cameras (everything but Autofit's passes does)?"""
    return any(k != "autofit" for k in pend)


def fingerprint(st, pend: dict) -> str:
    from .. import reconcile
    return hashlib.sha1(f"{reconcile.fingerprint(st)}|{digest(pend)}".encode()).hexdigest()


def switch(p: Pipeline, st, pend: dict, author: str):
    """One machine statement: the pending inputs become the source (detections retimed to a pending sync table);
    the geometry is built again when they move instants or cameras. Returns (outcome, retimed)."""
    from ..geometry3d import Geometry
    update = {}
    if pend.get("sync_table"):
        t_new = new_instants(p, st, Path(pend["sync_table"]["path"]))
        ids = np.flatnonzero(t_new != np.asarray(st.det["t"]))
        update = {"ids": ids, "t": t_new[ids]}
    source_update = {k: v for k, v in pend.items()}
    source_update["pending"] = None
    changed = {k: (v or {}).get("generation", (v or {}).get("sha256")) for k, v in pend.items()}
    outcome = st.change_detections(update=update or None, source_update=source_update, author=author,
                                   source="machine:generation", context={"generation_change": changed})
    if geometric(pend):
        st.derived.drop("geometry")  # cameras or instants changed: the geometry is built again from source.json
    Geometry.of(st)
    return outcome, len(update.get("ids", []))


def preview(p: Pipeline, baseline: bool = True, log=print) -> dict:
    """What ``rebase`` would do, computed on a copy (see the module docstring); kept in ``pipeline/changes``."""
    import gc

    from .. import reconcile, recalibrate
    from ..state import State
    info = plan(p)
    if info.get("choice") != "rebase":
        return info
    st = State.open(p.ws)
    pend = pending(p)
    started = time.perf_counter()
    timings = {}
    work = p.dir / "changes" / "work"
    work.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="de2-change-", dir=str(work)))
    cs = None
    report = lambda stage, done, total: log(f"  {stage} {done}/{total}") if done == 0 else None  # noqa: E731
    try:
        fp = fingerprint(st, pend)
        copy_ws, _, _ = reconcile.snapshot(st, tmp)
        if fingerprint(st, pend) != fp:  # something was stated while the copy was taken: once more
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            fp = fingerprint(st, pend)
            copy_ws, _, _ = reconcile.snapshot(st, tmp)
        meta = Path(st.ws.cache) / "positions" / "memo.json"
        if meta.is_file():  # copied, never linked (the copy's geometry rewrites it)
            (copy_ws.cache / "positions").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(meta, copy_ws.cache / "positions" / "memo.json")
        timings["snapshot_s"] = round(time.perf_counter() - started, 1)
        cs = State.open(copy_ws)
        # the rebase lifts the valid area's mark first (valid_area.lifting): so does the preview, on its copy
        from .. import valid_area
        valid_area.lift(cs, recalibrate.PLAN_AUTHOR, "change")
        before_ident, weight = reconcile._partition(cs)
        base_done = None
        if baseline:
            mark = time.perf_counter()
            log("baseline: the same rules without the pending inputs")
            base_done = recalibrate._baseline(cs, tmp / "baseline", report)
            timings["baseline_s"] = round(time.perf_counter() - mark, 1)
        mark = time.perf_counter()
        log("the rules with the pending inputs")
        switched = switch(p, cs, pend, recalibrate.PLAN_AUTHOR)
        done = recalibrate._rules(cs, {"pending": sorted(pend)}, recalibrate.PLAN_AUTHOR, None, progress=report,
                                  switched=(switched[0], {}))
        timings["rules_s"] = round(time.perf_counter() - mark, 1)
        after_ident, _ = reconcile._partition(cs)
        effect = reconcile._effect(cs, before_ident, after_ident, weight, lambda t: True)
        result = recalibrate.digest(cs)
    finally:
        if cs is not None:
            g = cs.derived.peek("geometry")
            if g is not None:
                g.close()
            cs.close()
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
    rp = done["reconcile_plan"]
    summary = {
        "pending": info["pending"], "retimed": switched[1],
        "cause": recalibrate.cause(base_done, done) if base_done is not None else None,
        "links": {"removed": rp["counts"].get("remove"), "added": rp["counts"].get("add"),
                  "remove_by_reason": rp["counts"].get("remove_by_reason"),
                  "add_by_rule": rp["counts"].get("add_by_rule"),
                  "supporting_add": rp["counts"].get("supporting_add"),
                  "supporting_remove": rp["counts"].get("supporting_remove"),
                  "decide": done["reconcile"].get("decide"),
                  "same_time_withdrawn": sum(w["links"] for w in done["same_time"]["withdrawn"]) +
                  sum(w["links"] for w in ((done["reconcile"].get("same_time") or {}).get("withdrawn") or []))},
        "identities": {"splits": len(effect["splits"]), "merges": len(effect["merges"]),
                       "dets_changing": effect["dets_changing"],
                       "identities_changing": effect["identities_changing"],
                       "newly_alone": len(effect["newly_alone"]), "no_longer_alone": len(effect["no_longer_alone"]),
                       # the detections that change person: all but the largest part of a split, the smaller
                       # identities of a merge
                       "largest_splits": sorted(effect["splits"], key=lambda x: -sum(x["parts"][1:]))[:20],
                       "largest_merges": sorted(effect["merges"], key=lambda x: -int(x["dets"]))[:20]},
        "notes": rp.get("notes") or [],
        "timings": {**timings, "preview_s": round(time.perf_counter() - started, 1)},
    }
    kept = {"fingerprint": fp, "made": now(), "pending": pend, "reconcile": rp, "digest": result, "summary": summary,
            "baseline_reconcile": (base_done or {}).get("reconcile_plan", {}).get("counts")}
    write_json(p.dir / "changes" / PREVIEW, kept)
    return {"fingerprint": fp, **summary}


def rebase(p: Pipeline, author: str, log=print, plan_fingerprint: str | None = None) -> dict:
    """Switch to the pending inputs and reconcile with the statements fixed. With ``plan_fingerprint``: exactly the
    plan ``preview`` kept (refused when it is not the recording's any more), after a backup."""
    from .. import reconcile, sametime
    from ..state import State
    from . import core
    st = State.open(p.ws)
    pend = pending(p)
    started = time.time()
    kept = backup = None
    ident = uuid.uuid4().hex[:12]
    if plan_fingerprint is not None:
        kept = read_json(p.dir / "changes" / PREVIEW)
        if not kept or kept.get("fingerprint") != plan_fingerprint or fingerprint(st, pend) != plan_fingerprint:
            raise Stale("change.stale: the plan shown is not the recording's any more; preview again")
        root = Path(st.ws.root).parent / "_backups"
        backup = root / f"{Path(st.ws.root).name}.before_change-{time.strftime('%Y%m%d-%H%M%S')}"
        snap, _, _ = reconcile.snapshot(st, backup)
        shutil.rmtree(snap.cache, ignore_errors=True)  # links to recomputable files only
        log(f"backup: {backup}")
    from .. import valid_area
    with valid_area.lifting(st, author, "change") as va, reconcile.hold(st, author, "change", ident, lock=False):
        # instants or cameras move: the valid area's mark goes first (as on the preview's copy) and is made again at
        # the end, still inside the lock
        va.lift()
        outcome, retimed = switch(p, st, pend, f"generation:{author}")
        log(f"switched to {sorted(pend)}: retimed {retimed} detections ({outcome.status}) in "
            f"{time.time() - started:.1f} s")
        rplan = reconcile.Plan.from_dict(kept["reconcile"]) if kept else reconcile.plan(st, None, progress=None)
        record = reconcile.apply(st, rplan, f"generation:{author}", ident=ident)
        decided = record.get("decide") or {}  # the same join decision ran last inside reconcile.apply
        # instants may have moved: the same-time rule over every person (docs/REDESIGN.md 14), not only the people
        # the reconcile touched
        same_time = sametime.enforce(st, None, author=sametime.AUTHOR)
        log(f"same-time rule: {len(same_time['withdrawn'])} people separated, "
            f"{len(same_time['held'])} held by answers")
        st.verify()
        marked = va.settle(ident)
        log(f"valid area: {marked['action']}" + (f" ({marked['error']})" if marked.get("error") else ""))
    exact = None
    if kept:
        from .. import recalibrate
        exact = recalibrate.digest(st) == kept["digest"]
        (p.dir / "changes" / PREVIEW).unlink(missing_ok=True)
    # the group stage is now up to date with its inputs (rebased, not regrouped)
    fp = core.fingerprint(p, "group", upstream_as_is=True)  # earlier stages as they are (stale by form only)
    if fp is not None:
        p.write_manifest("group", fp, core.Result(outputs={"rebased": now(), "evidence": outcome.evidence_id},
                                                  message="rebased on new inputs with the statements kept"),
                         started, core.code_identity())
    write_json(p.dir / "changes" / f"{time.strftime('%Y%m%d_%H%M%S')}.json",
               {"author": author, "pending": pend, "retimed": retimed, "plan": plan_fingerprint, "exact": exact,
                "backup": str(backup) if backup else None,
                "reconcile": {"id": record["id"], "accepted": len(record["accepted"]),
                              "effect": {k: (len(v) if isinstance(v, list) else v) for k, v in record["effect"].items()}},
                "decide": decided, "valid_area": marked,
                "seconds": round(time.time() - started, 1)})
    return {"retimed": retimed, "reconcile": record["id"], "accepted": len(record["accepted"]), "exact": exact,
            "backup": str(backup) if backup else None, "valid_area": marked, "seconds": round(time.time() - started, 1)}
