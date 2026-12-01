"""A new alignment or calibration generation on a workspace that already has a State (docs/REDESIGN.md section 2).

While a workspace has human statements, the align and calibration stages do not touch what the State uses: a newly
confirmed generation / decision is kept in ``source.json["pending"]`` and the group stage refuses to regroup. Then:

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
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .core import Pipeline, now, read_json, write_json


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
                                             for k, v in pend.items()},
           "human_statements": len(statements)}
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
        out["cost"] = ("keep the human statements: the sync instants and positions are recomputed and the grouping "
                       "rules rerun with every statement fixed (de2.reconcile plan + apply, under the recording lock; "
                       "about one grouping's time)")
    else:
        out["choice"] = "regroup"
        out["cost"] = ("no human statements: regroup from scratch (the pipeline's group and warm stages, about 6-12 "
                       "min an hour; exact)")
    return out


def run(p: Pipeline, apply: bool = False, author: str = "cli", log=print) -> dict:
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
    out["result"] = rebase(p, author, log=log)
    return out


def rebase(p: Pipeline, author: str, log=print) -> dict:
    """Retime the detections to the pending generation, rebuild the geometry, reconcile with statements fixed."""
    from .. import reconcile
    from ..geometry3d import Geometry
    from ..state import State
    from . import core
    st = State.open(p.ws)
    pend = pending(p)
    started = time.time()
    update = {}
    if pend.get("sync_table"):
        t_new = new_instants(p, st, Path(pend["sync_table"]["path"]))
        ids = np.flatnonzero(t_new != np.asarray(st.det["t"]))
        update = {"ids": ids, "t": t_new[ids]}
    source_update = {k: v for k, v in pend.items()}
    source_update["pending"] = None
    outcome = st.change_detections(update=update or None, source_update=source_update, author=f"generation:{author}",
                                   source="machine:generation",
                                   context={"generation_change": {k: (v or {}).get("generation") for k, v in pend.items()}})
    st.derived.drop("geometry")  # cameras or instants changed: the geometry is built again from source.json
    Geometry.of(st)
    log(f"retimed {len(update.get('ids', []))} detections ({outcome.status}) in {time.time() - started:.1f} s")
    rplan = reconcile.plan(st, None, progress=None)
    record = reconcile.apply(st, rplan, f"generation:{author}")
    decided = record.get("decide") or {}  # the same join decision ran last inside reconcile.apply
    # every instant may have moved: the same-time rule over every person (docs/REDESIGN.md 14), not only the people
    # the reconcile touched
    from .. import sametime
    same_time = sametime.enforce(st, None, author=sametime.AUTHOR)
    log(f"same-time rule: {len(same_time['withdrawn'])} people separated, {len(same_time['held'])} held by answers")
    st.verify()
    # the group stage is now up to date with its inputs (rebased, not regrouped)
    fp = core.fingerprint(p, "group")
    if fp is not None:
        p.write_manifest("group", fp, core.Result(outputs={"rebased": now(), "evidence": outcome.evidence_id},
                                                  message="rebased on a new generation with the statements kept"),
                         started, core.code_identity())
    write_json(p.dir / "changes" / f"{time.strftime('%Y%m%d_%H%M%S')}.json",
               {"author": author, "pending": pend, "retimed": len(update.get("ids", [])),
                "reconcile": {"id": record["id"], "accepted": len(record["accepted"]),
                              "effect": {k: (len(v) if isinstance(v, list) else v) for k, v in record["effect"].items()}},
                "decide": decided,
                "seconds": round(time.time() - started, 1)})
    return {"retimed": len(update.get("ids", [])), "reconcile": record["id"], "accepted": len(record["accepted"]),
            "seconds": round(time.time() - started, 1)}
