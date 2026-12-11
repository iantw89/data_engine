"""The first grouping of a recording, natively: detections -> tracklets -> machine links -> identities, with no human
input and nothing of the old engine's solve (docs/REDESIGN.md sections 1, 5-7; owner's decision 2026-11-28).

``group(inputs, workspace) -> report`` (``inputs``: ``grouping.inputs.Inputs``, read from the pipeline's ``inputs/`` by
``inputs.from_pipeline`` - the pipeline's group stage):

1. the partition (``partition.py``): raw tracklets cut where Autofit says the person changed; the other gaps and
   jumps are remembered (``grouping/cut_points.npy``) for trims (``trim.py``);
2. ``State.create`` from it (no links), the workspace's Geometry from the same arrays;
3. the measured tables (``evidence.py``): two-view evidence per tracklet pair, same-camera clashes;
4. the proposers (``rules.py``), committed by ``commit.Committer`` through ``State.add_machine_edges`` (the State's
   checks at every merge) in this order: ``autofit``, ``geometry`` (with rivals and elimination), then the 3D rules
   repeated while they join (at most GROUP_REFINE_ROUNDS): ``colocated``, ``handoff``, ``attach``; then
   ``continuation`` round by round (each link changes where an identity begins and ends); then trims (``trim.py``):
   where a candidate was refused because its groups conflict and a few short pieces cause it, those pieces are cut
   out (machine cuts) and steps 3-4 run again (at most GROUP_TRIM_ROUNDS times);
5. ``grouping/grouping.json`` (counts per rule: proposed / committed / refused by which check / left ambiguous; timings;
   settings; input fingerprints), ``grouping/links.json`` (every committed link with the sentence that explains it)
   and ``grouping/ambiguous.json`` (candidates with a comparably good rival: proposals for a person).

``rerun(state, author, context)``: the same proposers (step 3 on) on an existing state, whose human statements stay
fixed - what ``de2.reconcile`` runs on its copy of a natively grouped workspace.

Every outcome goes through ONE decision (``decide.py``: JOIN / SUSPECTED with a reason / NOTHING). Its appearance part
(``decide.appearance_pass``) needs the recording's re-id vectors, which exist only after the pipeline's re-id stage: the
pipeline order is group (simultaneous and geometric evidence) -> reid -> ``decide_again`` (the appearance part on the
state as it is; cheap; also whenever the vectors change) -> warm. Without vectors the decision is geometry alone.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from .. import config
from . import decide
from .commit import Committer, RuleReport
from .evidence import alignment_check, clashes, pair_cells, prepare
from .inputs import Inputs, from_pipeline
from .partition import partition
from . import rules

log = logging.getLogger(__name__)

RULES = ("autofit", "geometry", "colocated", "handoff", "attach", "continuation")
META_KEY = "grouping"


def settings() -> dict:
    names = [k for k in dir(config) if k.startswith(("GROUP_", "TWO_VIEW_", "CONSISTENT_", "ATTACH_"))]
    names += ["APART_M", "APART_MIN_INSTANTS", "VIEW_APART_HEIGHTS", "POSE_TOLERANCE", "POSE_MIN_JOINTS", "JOINT_PEAK",
              "MIN_RAY_ANGLE_DEG", "MAX_REPROJECTION_PX", "LINK_MAX_SPEED_MPS", "LINK_SLACK_M"]
    return {k: getattr(config, k) for k in sorted(set(names))}


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=_plain), encoding="utf-8")
    os.replace(tmp, path)


def _plain(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def tracks3d(state, g, want_joints: bool = True, only=None) -> rules.Tracks3D:
    """The measured 3D rows of every identity with >= 2 tracklets (Geometry.positions); ``only``: of these
    identities only (the re-check after an answer)."""
    from concurrent.futures import ThreadPoolExecutor

    ids, t0, t1 = [], [], []
    rid, rt, rroot, rdet, rj, rdets = [], [], [], [], [], []
    rows = [r for r in state.identities() if r["n_tracklets"] >= 2 and (only is None or r["id"] in only)]

    def torso(i):
        # the root is made of the torso joints, each triangulated on its own: torso-only rows are exactly the full
        # ones' roots (Geometry.group_positions(torso=True), kept by content)
        return g.group_positions(state.tracklets_of(i), torso=True)

    fn = (lambda r: g.positions(r["id"])) if want_joints else (lambda r: torso(r["id"]))
    with ThreadPoolExecutor(max_workers=config.GROUP_THREADS) as pool:  # triangulation releases the GIL in parts
        positions = list(pool.map(fn, rows))
    for r, p in zip(rows, positions):
        m = np.flatnonzero(p.measured)
        k = len(ids)
        ids.append(r["id"])
        t0.append(r["t0"])
        t1.append(r["t1"])
        if not len(m):
            continue
        dets = p.dets[m]
        first = np.argmax(dets >= 0, axis=1)
        rid.append(np.full(len(m), k, np.int64))
        rt.append(p.t[m].astype(np.int64))
        rroot.append(p.root[m].astype(np.float64))
        rdet.append(dets[np.arange(len(m)), first])
        rdets.append(dets)
        if want_joints:
            rj.append(p.joints[m])
    C = len(state.cameras)
    cat = (lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt))
    return rules.Tracks3D(np.array(ids, np.int64), np.array(t0, np.int64), np.array(t1, np.int64),
                          cat(rid, (0,), np.int64), cat(rt, (0,), np.int64), cat(rroot, (0, 3), np.float64),
                          cat(rdet, (0,), np.int64), cat(rj, (0, 17, 3), np.float32) if want_joints else None,
                          cat(rdets, (0, C), np.int64))


def _attach_candidates(state, inputs_kp, inputs_boxes, cams, tr: rules.Tracks3D, near=None) -> rules.Candidates:
    """Decisive attach candidates of the tracklets alone in their identity; ``near``: only those within
    GROUP_ATTACH_REACH of these spans [(t0, t1)] (the identities a commit changed: nothing else can have changed)."""
    from ..propose import decisive

    alone = []
    for r in state.identities():
        if r["n_tracklets"] == 1 and r["n"] >= config.ATTACH_MIN_INSTANTS:  # fewer can never be decisive
            if near is not None:
                reach = config.GROUP_ATTACH_REACH
                if not any(r["t0"] <= t1 + reach and r["t1"] >= t0 - reach for t0, t1 in near):
                    continue
            alone.append(state.tracklets_of(r["id"])[0])
    found = rules.attach(state.det, inputs_kp, inputs_boxes, cams, state.tracklet_of, np.array(alone, np.int64), tr,
                         state.flags)
    a, b, s, nm, nc = [], [], [], [], []
    for item in found:
        cands = item["candidates"]
        if decisive(cands):
            best = cands[0]
            a.append(best["anchor"][0])
            b.append(best["anchor"][1])
            s.append(best["score"])
            nm.append(best["n_match"])
            nc.append(best["n_compared"])
    n = len(a)
    return rules.Candidates("attach", np.array(a, np.int64), np.array(b, np.int64), np.full(n, -1), np.full(n, -1),
                            np.array(s, np.float64), {"n_match": np.array(nm, np.int64),
                                                      "n_compared": np.array(nc, np.int64)}), len(found)


def propose_and_commit(state, g, forward: np.ndarray, backward: np.ndarray, kp, boxes, cams, author="grouping",
                       context=None, log=print, refused_out: list | None = None) -> dict:
    """Steps 3-4 of the module docstring on `state` (its partition and human statements as they are)."""
    timings = {}
    mark = time.perf_counter()
    tl_of = np.asarray(state.tracklet_of)
    n_tl = int(tl_of.max(initial=-1)) + 1
    n_tl = max(n_tl, state.next_tracklet_id())
    det = state.det
    clash = clashes(det, tl_of, kp, boxes)
    timings["clashes_s"] = round(time.perf_counter() - mark, 2)
    mark = time.perf_counter()
    prep = prepare(det, tl_of, kp, boxes, cams, ray_cache=getattr(g, "ray_cache", None))
    timings["rays_s"] = round(time.perf_counter() - mark, 2)
    mark = time.perf_counter()
    n_instants = int(np.asarray(det["t"]).max(initial=-1)) + 1
    cells, cell_stats = pair_cells(prep, cams, n_instants)
    mark2 = time.perf_counter()
    alignment = {state.cameras[int(c)]: v for c, v in alignment_check(prep, cells, cams, n_instants).items()}
    timings["alignment_check_s"] = round(time.perf_counter() - mark2, 2)
    del prep
    timings["pair_evidence_s"] = round(time.perf_counter() - mark, 2)
    log(f"grouping: evidence {cell_stats} ({timings['pair_evidence_s']} s), {len(clash)} same-camera pairs")
    cm = Committer(state, cells, clash, n_tl, author=author, context=context)
    mark = time.perf_counter()
    cand = rules.autofit(det, tl_of, forward, backward)
    timings["autofit_propose_s"] = round(time.perf_counter() - mark, 2)
    cm.run(cand)
    log(f"grouping: autofit {cm.reports['autofit'].as_dict()}")
    mark = time.perf_counter()
    cand = rules.geometry(cells)
    timings["geometry_propose_s"] = round(time.perf_counter() - mark, 2)
    cm.run(cand, rivals=True, pooled_support=True)
    log(f"grouping: geometry {cm.reports['geometry'].as_dict()}")
    reports3d = {name: RuleReport(name) for name in ("colocated", "handoff", "attach", "continuation")}
    t3d = {"positions_s": 0.0, "propose_s": 0.0}
    refine_rounds = 0
    cm.touched = set()
    near = None  # first round: every alone tracklet; later: those near the identities changed since
    for r in range(config.GROUP_REFINE_ROUNDS):
        before = sum(x.committed for x in reports3d.values())
        refine_rounds += 1
        for name in ("colocated", "handoff", "attach"):
            mark = time.perf_counter()
            tr = tracks3d(state, g, want_joints=(name == "attach"))
            t3d["positions_s"] += time.perf_counter() - mark
            mark = time.perf_counter()
            if name == "attach":
                cand, n_alone = _attach_candidates(state, kp, boxes, cams, tr, near)
            else:
                cand = getattr(rules, name)(tr)
            t3d["propose_s"] += time.perf_counter() - mark
            cm.run(cand, rounds=1 if name != "colocated" else None, report=reports3d[name])
        if sum(x.committed for x in reports3d.values()) == before:
            break
        near = []
        for i in sorted(cm.touched):
            if state.has_identity(i):
                s = state.identity_summary(i)
                near.append((s["t0"], s["t1"]))
        cm.touched = set()
    for r in range(config.GROUP_MAX_ROUNDS):
        mark = time.perf_counter()
        tr = tracks3d(state, g, want_joints=False)
        t3d["positions_s"] += time.perf_counter() - mark
        mark = time.perf_counter()
        cand = rules.continuation(tr)
        t3d["propose_s"] += time.perf_counter() - mark
        before = reports3d["continuation"].committed
        cm.run(cand, rounds=1, report=reports3d["continuation"])
        if reports3d["continuation"].committed == before:
            break
    if refused_out is not None:
        refused_out.extend(cm.clash_refused)
    timings["refine_rounds"] = refine_rounds
    timings.update({k: round(v, 2) for k, v in t3d.items()})
    for name in ("colocated", "handoff", "attach", "continuation"):
        log(f"grouping: {name} {reports3d[name].as_dict()}")
    return {"rules": {k: cm.reports[k].as_dict() for k in RULES if k in cm.reports}, "timings": timings,
            "evidence": cell_stats, "links": cm.log, "ambiguous": cm.left,
            "clash_pairs": int(sum(1 for v in clash.values() if v[1] >= config.APART_MIN_INSTANTS)), "alignment": alignment}


def _summary(state) -> dict:
    rows = state.identities()
    multi = [r for r in rows if r["n_tracklets"] >= 2]
    return {"identities": len(rows), "identities_2plus_tracklets": len(multi),
            "identities_50plus_clear": sum(1 for r in rows if r["n_clear"] >= config.PEOPLE_MIN_CLEAR),
            "tracklets": len(state._tracklets), "alone_tracklets": len(rows) - len(multi)}


def _links_json(links) -> list:
    out = []
    for rule, a, b, s, rnd, measures in links:
        m = {k: _plain(v) for k, v in measures.items()}
        try:
            why = rules.SENTENCES[rule].format(**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()})
        except (KeyError, IndexError, ValueError):
            why = None
        out.append({"rule": rule, "a": a, "b": b, "score": s, "round": rnd, "measures": m, "why": why})
    return out


def group(inputs: Inputs, workspace, log=print) -> dict:
    """Create the de2 workspace `workspace` from `inputs` (see the module docstring); returns the report."""
    from ..geometry3d import Geometry
    from ..state import State

    started = time.perf_counter()
    timings = {"inputs": inputs.timings}
    mark = time.perf_counter()
    part = partition(inputs.det, inputs.raw, inputs.forward, inputs.backward, inputs.boxes)
    timings["partition_s"] = round(time.perf_counter() - mark, 2)
    log(f"grouping: partition {part['stats']} ({timings['partition_s']} s)")
    mark = time.perf_counter()
    det = {k: inputs.det[k] for k in ("cam", "frame", "idx", "t", "gen", "clear", "kept", "cameras")}
    state = State.create(workspace, det, part["tracklet_of"], {k: {"origin": v} for k, v in part["origins"].items()},
                         source=inputs.source)
    state.meta_set(META_KEY, json.dumps({"version": 1, "rules": list(RULES)}))
    from ..geometry3d import RayCache
    # the triangulation memo is written to disk once at the end (persist_memo), not in thousands of small shards
    g = Geometry.install(state, Geometry(state, inputs.cams, inputs.boxes, inputs.kp, cache_dir=None,
                                         ray_cache=RayCache(inputs.cams, inputs.kp, inputs.det["cam"])))
    timings["create_s"] = round(time.perf_counter() - mark, 2)
    from . import trim
    out_dir = Path(workspace.root) / "grouping"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(trim.cut_points_path(workspace), part["cut_points"])
    trims, links, rounds_rules = [], [], []
    for r in range(config.GROUP_TRIM_ROUNDS + 1):
        refused: list = []
        result = propose_and_commit(state, g, inputs.forward, inputs.backward, inputs.kp, inputs.boxes, inputs.cams,
                                    log=log, refused_out=refused)
        links += result["links"]
        rounds_rules.append(result["rules"])
        if r == config.GROUP_TRIM_ROUNDS:
            break
        mark = time.perf_counter()
        # between groups a candidate refused for a clash (>= APART_MIN_INSTANTS instants); inside an identity every
        # conflict, also the shorter ones the commit step joined across (a moment the tracker took the neighbour)
        cut_at, st_ = trim.for_refused(state, refused, part["cut_points"], inputs.kp, inputs.boxes)
        cut_in, st_in = trim.for_identities(state, None, part["cut_points"], inputs.kp, inputs.boxes)
        cut_at = set(cut_at) | set(cut_in)
        st_ = {k: st_.get(k, 0) + st_in.get(k, 0) for k in set(st_) | set(st_in)}
        made = trim.apply(state, cut_at, author="grouping") if cut_at else {"cuts": 0}
        trims.append({**st_, **made, "seconds": round(time.perf_counter() - mark, 2)})
        log(f"grouping: trims, round {r + 1}: {trims[-1]}")
        if not made["cuts"]:
            break
    timings.update(result["timings"])
    decision = None
    if decide.looks_of(state) is not None:  # vectors already there (a regroup keeps cache/appearance)
        mark = time.perf_counter()
        decision = decide.appearance_pass(state, author="grouping")
        timings["decide_s"] = round(time.perf_counter() - mark, 2)
    mark = time.perf_counter()
    state.verify()
    timings["verify_s"] = round(time.perf_counter() - mark, 2)
    timings["total_s"] = round(time.perf_counter() - started, 2)
    report = {"dataset": workspace.dataset, "partition": part["stats"], "trims": trims, "rules_by_round": rounds_rules,
              "rules": result["rules"],
              "evidence": result["evidence"], "clash_pairs": result["clash_pairs"], "alignment": result["alignment"], "result": _summary(state),
              "left_open": {k: len(v) for k, v in result["ambiguous"].items()}, "decide": _brief(decision),
              "timings": timings,
              "settings": settings(), "inputs": inputs.fingerprints}
    out = Path(workspace.root) / "grouping"
    _write_json(out / "grouping.json", report)
    _write_json(out / "links.json", _links_json(links))
    _write_json(out / "ambiguous.json", {rule: [{"a": a, "b": b, "score": s, "left": why} for a, b, s, why in v]
                                         for rule, v in result["ambiguous"].items()})
    persist_memo(g, workspace.cache / "positions")
    return report


def persist_memo(g, directory: Path) -> int:
    """Write every triangulated instant of the Geometry's memo as one shard (geometry3d's memo layout and fingerprint),
    so that the workspace's own Geometry starts warm."""
    import json as _json

    from ..geometry3d import MEMO_KEY_FORMAT

    memo = g.memo
    if not memo.n:
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    keys = sorted(memo.index.items(), key=lambda kv: kv[1])
    rows = np.frombuffer(b"".join(k for k, _ in keys), np.int64).reshape(-1, memo.C)
    src = g.st.ws.source()
    from ..geometry3d import memo_identity
    fingerprint = {"calibration": memo_identity(src), "key": MEMO_KEY_FORMAT,
                   "gates": [config.JOINT_PEAK, config.MIN_RAY_ANGLE_DEG, config.MAX_REPROJECTION_PX]}
    (directory / "memo.json").write_text(_json.dumps(fingerprint), encoding="utf-8")
    tmp = directory / "memo_grouping.tmp.npz"
    np.savez(tmp, rows=rows, xyz=memo.xyz[:memo.n], views=memo.views[:memo.n])
    os.replace(tmp, directory / "memo_grouping.npz")
    return int(memo.n)


def _autofit_by_det(state) -> tuple[np.ndarray, np.ndarray]:
    """The Autofit passes named in source.json, per detection id (detections no pass row names: -1).

    A pass holds one id per row of the store it tracked (``raw_<camera>``). Passes the pipeline made with a State name
    the detection of every row (``autofit.rows``: ``det_<camera>``, -1 none; ``pipeline.stages.autofit_state_inputs``).
    Older passes are per row of the store the recording was imported from, where the import made one detection per
    row, camera after camera: detection ids ``0 .. sum of the rows - 1``; detections appended later (a replace, a
    recovery) have no Autofit id. That block is checked against the table (camera-ordered, the same count per camera).
    A pass that does not fit is read as no pass at all."""
    src = state.ws.source()
    n = state.n_det
    cam = np.asarray(state.det["cam"])
    entry = src.get("autofit") or {}
    rows = None
    if (entry.get("rows") or {}).get("path") and Path(entry["rows"]["path"]).is_file():
        with np.load(entry["rows"]["path"]) as z:
            rows = [z[f"det_{c}"].astype(np.int64) if f"det_{c}" in z.files else None for c in state.cameras]
    out = []
    for key in ("forward", "backward"):
        info = entry.get(key)
        arr = np.full(n, -1, np.int64)
        if info and Path(info["path"]).is_file():
            with np.load(info["path"]) as z:
                given = [z[f"raw_{c}"].astype(np.int64) if f"raw_{c}" in z.files else None for c in state.cameras]
            lengths = [0 if g is None else len(g) for g in given]
            if rows is not None:
                fits = all((g is None) or (r is not None and len(r) == len(g) and int(r.max(initial=-1)) < n)
                           for g, r in zip(given, rows))
                if fits:
                    for g, r in zip(given, rows):
                        if g is not None:
                            named = r >= 0
                            arr[r[named]] = g[named]
                else:
                    log.warning("autofit %s pass does not fit its rows file on %s: read as none", key,
                                state.ws.dataset)
            else:
                m = sum(lengths)
                block = cam[:m]
                fits = m <= n and (np.diff(block) >= 0).all() and \
                    np.bincount(block, minlength=len(state.cameras)).tolist() == lengths
                if fits:
                    arr[:m] = np.concatenate([g for g in given if g is not None]) if m else arr[:0]
                else:
                    log.warning("autofit %s pass does not fit the detection table of %s: read as none", key,
                                state.ws.dataset)
        out.append(arr)
    return out[0], out[1]


def _brief(decision: dict | None) -> dict | None:
    if decision is None:
        return {"vectors": False}
    return {k: v for k, v in decision.items() if k not in ("splits", "comparisons")}


def decide_again(state, author: str = "decide", log=lambda *a: None) -> dict:
    """The decision's appearance part on the state as it is (the pipeline's ``decide`` stage; after a model is
    retrained): weak bridges of people whose appearance splits are withdrawn and raised as comparisons, ambiguous
    continuations that look alike are raised; idempotent. Written to ``grouping/decide.json``."""
    started = time.perf_counter()
    report = decide.appearance_pass(state, author=author)
    report["seconds"] = round(time.perf_counter() - started, 2)
    log(f"decide: {_brief(report)}")
    _write_json(Path(state.ws.root) / "grouping" / "decide.json", report)
    return report


def is_grouped(state) -> bool:
    return state.meta_get(META_KEY) is not None


def rerun(state, author: str, context=None, log=lambda *a: None) -> dict:
    """The grouping's proposers on `state` as it is (human statements, cuts and flags fixed)."""
    from ..geometry3d import Geometry

    g = Geometry.of(state)
    forward, backward = _autofit_by_det(state)
    out = propose_and_commit(state, g, forward, backward, g.kp, g.boxes, g.cams, author=author, context=context,
                             log=log)
    # the same decision's appearance part (no prompts: on reconcile's copy they would be lost; the real state raises
    # them in decide_again)
    passed = decide.appearance_pass(state, author=author, raise_prompts=False)
    out["decide"] = _brief(passed)
    # the people the pass separated, one detection of each with the split's score and links (reconcile raises their
    # two_looks comparison on the real state)
    out["decide_pairs"] = [{k: c[k] for k in ("dets", "score", "links")} for c in passed.get("comparisons") or []]
    return out


def run(dataset: str, data_root=None, log=print) -> dict:
    """``python -m de2 group DATASET [--data-root DIR]``: from the pipeline's ``inputs/`` (``de2.pipeline``; normally
    its group stage does this)."""
    from ..pipeline.core import Pipeline
    from ..workspace import Workspace

    workspace = Workspace.of(dataset, data_root)
    if workspace.db.exists():
        raise FileExistsError(f"{workspace.root} already holds a state; remove it to group again")
    p = Pipeline(dataset, data_root)
    if not p.exists():
        raise FileNotFoundError(f"{dataset}: no pipeline workspace (python -m de2 new {dataset})")
    inputs = from_pipeline(p)
    log(f"grouping: read {inputs.n} detections from the pipeline's inputs ({inputs.timings})")
    return group(inputs, workspace, log=log)
