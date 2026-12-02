"""A draft against a REFERENCE label set made on another clock (docs/REDESIGN.md 17.5; golden: cvat_identity).

``publish.compare`` pairs two de2 drafts by their members, which only works when both have the same tracklets and the
same aligned indices. A reference set from another tool has neither, so the two are joined through what they share:
the cameras' NATIVE frames and the boxes.

* Detections: per camera and native frame, the draft's and the reference's boxes are matched one to one, greedily by
  box IoU (largest first), a pair only at IoU >= ``config.PUBLISH_MATCH_IOU``. ``detections.matched`` / share of each
  side.
* Tracks: every matched pair votes (draft identity, reference track) through each side's membership (the draft's
  ``identities.json``, the reference's ``three_d_tracks`` members). Identities and tracks are mapped one to one,
  largest vote first; per reference track: the identity it maps to, the share of its matched detections in that
  identity, how many are in other identities or in none (membership differences).
* Positions: for each mapped pair, the 3D positions at the same NATIVE frame of one camera both alignments cover
  (each side's own frame_alignment turns its aligned indices into native frames), compared in the sets' unit (inches):
  count, median, p90, and how many are within ``config.PUBLISH_COMPARE_TOLERANCE_IN``.

API: ``compare_sets(draft_dir, ref)`` with ``ref`` = {tracks: tracks.json, two_d: {camera: file json}, alignment:
alignment.json}; ``reference_of(store, dataset)``; ``cached_report(state, draft_dir)`` (also against the previous de2
publication through ``publish.compare``), kept as ``compare.json`` next to the draft, keyed by the draft's digest and
the reference set's identity.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config


def _read(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _boxes_by_frame(two_d: dict) -> dict:
    """frame -> (boxes (n, 4) x1 y1 x2 y2, tracklet ids (n,))."""
    out = {}
    for f in two_d.get("frames", []):
        dets = [d for d in f["detections"] if d.get("bbox")]
        if dets:
            out[int(f["frame"])] = (np.array([d["bbox"][:4] for d in dets], np.float64),
                                    np.array([int(d["tracklet_id"]) for d in dets], np.int64))
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match_frame(a: np.ndarray, b: np.ndarray, min_iou: float) -> list[tuple[int, int]]:
    """One-to-one pairs (i of a, j of b), greedy by IoU, each >= min_iou."""
    if not len(a) or not len(b):
        return []
    m = _iou(a, b)
    pairs, used_a, used_b = [], set(), set()
    for k in np.argsort(-m, axis=None).tolist():
        i, j = divmod(k, m.shape[1])
        if m[i, j] < min_iou:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i), used_b.add(j)
        pairs.append((i, j))
    return pairs


def _owner(items: list, id_key: str) -> dict:
    out = {}
    for it in items:
        for m in it.get("members", []):
            out[(m["camera"], int(m["tracklet_id"]))] = int(it[id_key])
    return out


def _native_positions(tracks: dict, alignment: dict, camera: str) -> dict:
    """track id -> {native frame of `camera`: xyz} (positions with a root only)."""
    from data_engine.workers.publish_dm import AlignmentLookup
    cams = list(alignment.get("cameras") or (alignment.get("offsets") or {}).keys())
    if camera not in cams:
        return {}
    look = AlignmentLookup(alignment, cams)
    col = cams.index(camera)
    out = {}
    for tr in tracks.get("tracks", []):
        ps = [p for p in tr.get("positions", []) if p.get("xyz") is not None]
        if not ps:
            continue
        frames = look.frames(np.array([p["aligned_index"] for p in ps], np.int64))[:, col]
        out[int(tr["track_id"])] = {int(f): p["xyz"] for f, p in zip(frames.tolist(), ps) if f >= 0}
    return out


def compare_sets(draft: Path, ref: dict, min_iou: float | None = None) -> dict:
    min_iou = config.PUBLISH_MATCH_IOU if min_iou is None else float(min_iou)
    draft = Path(draft)
    ours_ids = _read(draft / "identities" / "identities.json")["identities"]
    ours_tracks = _read(draft / "three_d_tracks" / "tracks.json")
    our_owner = _owner(ours_ids, "identity_id")
    ref_owner = _owner(ref["tracks"].get("tracks", []), "track_id")
    votes: dict = {}
    n_ours = n_ref = matched = 0
    ref_dets_per_track: dict = {}
    per_camera = {}
    for p in sorted((draft / "two_d_tracklets" / "cameras").glob("*.json")):
        camera = p.stem
        a = _boxes_by_frame(_read(p))
        b = _boxes_by_frame(ref["two_d"].get(camera, {})) if camera in ref["two_d"] else {}
        ca = sum(len(v[1]) for v in a.values())
        cb = sum(len(v[1]) for v in b.values())
        cm = 0
        for f, (bb, tb) in b.items():
            for t in tb.tolist():
                rt = ref_owner.get((camera, t))
                if rt is not None:
                    ref_dets_per_track[rt] = ref_dets_per_track.get(rt, 0) + 1
            if f not in a:
                continue
            ba, ta = a[f]
            for i, j in match_frame(ba, bb, min_iou):
                cm += 1
                key = (our_owner.get((camera, int(ta[i]))), ref_owner.get((camera, int(tb[j]))))
                votes[key] = votes.get(key, 0) + 1
        per_camera[camera] = {"draft": ca, "reference": cb, "matched": cm}
        n_ours, n_ref, matched = n_ours + ca, n_ref + cb, matched + cm
    # one-to-one mapping, largest vote first
    pairs, used_o, used_r = {}, set(), set()
    for (o, r), n in sorted(votes.items(), key=lambda kv: -kv[1]):
        if o is None or r is None or o in used_o or r in used_r:
            continue
        used_o.add(o), used_r.add(r)
        pairs[r] = (o, n)
    ref_ids = sorted({r for _, r in votes if r is not None} | set(ref_dets_per_track))
    rows = []
    for r in ref_ids:
        mine = {o: n for (o, rr), n in votes.items() if rr == r}
        total = sum(mine.values())
        o, n = pairs.get(r, (None, 0))
        rows.append({"reference_track": r, "identity": o, "matched": total, "in_identity": n,
                     "share": round(n / total, 4) if total else 0.0,
                     "in_other_identities": sum(v for k, v in mine.items() if k is not None and k != o),
                     "in_no_identity": mine.get(None, 0), "reference_detections": ref_dets_per_track.get(r, 0)})
    # positions at common native frames of one camera both alignments cover
    our_align = _read(draft / "frame_alignment" / "alignment.json")
    cams = [c for c in (our_align.get("cameras") or []) if c in (ref["alignment"].get("cameras") or [])]
    pos = {"camera": cams[0] if cams else None, "compared": 0, "within_tolerance": 0,
           "tolerance_in": config.PUBLISH_COMPARE_TOLERANCE_IN, "median_in": None, "p90_in": None, "per_pair": []}
    if cams:
        po = _native_positions(ours_tracks, our_align, cams[0])
        pr = _native_positions(ref["tracks"], ref["alignment"], cams[0])
        alld = []
        for r, (o, _) in sorted(pairs.items()):
            a, b = po.get(o, {}), pr.get(r, {})
            common = sorted(set(a) & set(b))
            if not common:
                continue
            d = np.linalg.norm(np.array([a[k] for k in common]) - np.array([b[k] for k in common]), axis=1)
            alld.append(d)
            pos["per_pair"].append({"reference_track": r, "identity": o, "compared": len(common),
                                    "median_in": round(float(np.median(d)), 2)})
        if alld:
            d = np.concatenate(alld)
            pos.update(compared=int(len(d)), within_tolerance=int((d <= pos["tolerance_in"]).sum()),
                       median_in=round(float(np.median(d)), 2), p90_in=round(float(np.percentile(d, 90)), 2))
    return {"min_iou": min_iou,
            "detections": {"draft": n_ours, "reference": n_ref, "matched": matched,
                           "share_of_reference": round(matched / n_ref, 4) if n_ref else 0.0,
                           "share_of_draft": round(matched / n_ours, 4) if n_ours else 0.0, "per_camera": per_camera},
            "tracks": {"reference": len(ref_ids), "mapped": len(pairs),
                       "identities_in_draft": len(ours_ids), "rows": rows},
            "positions": pos}


def reference_of(store, dataset: str) -> dict | None:
    """The reference set of the dataset in the store (``<dataset>.three_d_tracks.<PUBLISH_REFERENCE_KIND>``, its
    two_d_tracklets dependency and frame_alignment): {name, tracks, two_d, alignment} or None."""
    name = f"{dataset}.three_d_tracks.{config.PUBLISH_REFERENCE_KIND}"
    if name not in {s["name"] for s in store.sets(dataset)}:
        return None
    info = store.set_info(name)
    tracks = _read(info["files"]["tracks.json"])
    two_d, alignment = {}, None
    for dep in info["dependencies"]:
        di = store.set_info(dep)
        if di["label_type"] == "two_d_tracklets":
            for rel, path in di["files"].items():
                data = _read(path)
                two_d[data["camera"]] = data
        elif di["label_type"] == "frame_alignment" and "alignment.json" in di["files"]:
            alignment = _read(di["files"]["alignment.json"])
    if alignment is None:  # the reference two_d set may carry the clock as its own dependency
        for dep in info["dependencies"]:
            for dd in store.set_info(dep)["dependencies"]:
                di = store.set_info(dd)
                if di["label_type"] == "frame_alignment":
                    alignment = _read(di["files"]["alignment.json"])
    return {"name": name, "produced_at": info.get("produced_at"), "tracks": tracks, "two_d": two_d,
            "alignment": alignment or {}}


def cached_report(state, draft_dir: Path, store=None) -> dict:
    """{reference: compare_sets | None, previous: publish.compare against the newest earlier PUBLISHED de2 draft of
    this workspace | None}, kept in ``compare.json`` (key: the draft's digest, the reference's name and time)."""
    from . import dm_adapter, publish
    d = Path(draft_dir)
    summary = _read(d / "summary.json")
    out = {"reference": None, "previous": None, "reference_error": None}
    try:
        store = store if store is not None else dm_adapter.open_store(read_only=True)
        sets = store.sets(summary["dataset"])
        refname = f"{summary['dataset']}.three_d_tracks.{config.PUBLISH_REFERENCE_KIND}"
        ref_meta = next((s for s in sets if s["name"] == refname), None)
    except dm_adapter.StoreError as exc:
        store, ref_meta = None, None
        out["reference_error"] = exc.code
    key = {"digest": summary.get("digest"), "reference": ref_meta and [ref_meta["name"], ref_meta.get("produced_at")]}
    held = publish._read_json(d / "compare.json")
    if held and held.get("key") == key:
        return held["report"]
    if store is not None and ref_meta is not None:
        ref = reference_of(store, summary["dataset"])
        out["reference"] = {"name": ref["name"], **compare_sets(d, ref)}
    prev = None
    for p in sorted((d.parent).glob("de2_*_v*"), key=lambda x: x.stat().st_mtime, reverse=True):
        rec = publish._read_json(p / publish.PUBLISH_RECORD)
        if p != d and rec and rec.get("status") == "published":
            prev = p
            break
    if prev is not None:
        out["previous"] = {"tag": prev.name, **publish.compare(d, prev)}
    tmp = d / "compare.json.tmp"
    tmp.write_text(json.dumps({"key": key, "report": out}, default=str), encoding="utf-8")
    __import__("os").replace(tmp, d / "compare.json")
    return out
