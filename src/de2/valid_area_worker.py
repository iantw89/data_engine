"""The geometry of de2's valid-area evidence, computed by data_management (``data_management.valid_area``, its
docs/valid_area.md, geometry 1.2.0 or later). Runs in data_management's interpreter; started only by
``de2.dm_adapter.classify_detections``. de2 holds no geometry of its own: everything here is a call of
data_management's library (the area, the cameras of its calibration model, their rays, the point classes).

    valid_area_worker.py --area-file F --sha256 H --calibration CAL.json --input in.npz --output out.npz

``in.npz``: ``camera_ids`` (C,) the calibration id of each camera index; ``image_sizes`` (C, 2) width, height of the
detections' pixels; ``cam`` (N,) camera index; ``boxes`` (N, 4) x1 y1 x2 y2; ``kps`` (N, 17, 3) COCO-17 x y confidence;
``ankle_ok`` (N,) bool (both ankles usable: de2's gate); ``ankle_shift`` (N,) pixels the ankles are moved down for the
robust variant; ``ankle_height_m`` the ankles' height above the floor; ``pos_index`` (M,) rows that have a measured 3D
position, ``pos_joints`` (M, 17, 3) and ``pos_root`` (M, 3) in metres (NaN where unmeasured).

``out.npz`` (lengths in metres; N rows unless said): the monocular result of ``classify_person_boxes`` (``code``,
``outside_possible``, ``exit_edge``, ``exit_edge_kind``, ``aperture_fit``, ``aperture_fit_vertical``,
``aperture_fit_lateral``); the ankles' floor point on the plane at their height, as is and with the ankles moved
(``ankle_sd``, ``ankle_sd_near`` signed distance to the area's edge, > 0 inside, NaN without a point; ``ankle_code``,
``ankle_code_near`` its point class; ``ankle_resolved`` the monocular result resolved at that range); the measured
positions as points with the cameras' visibility (``pos_code``, ``pos_sd``, ``pos_source`` (M,)); and the stamp:
``geometry_version``, ``area_site``, ``area_version``, ``area_sha256``, ``units``, ``boundary_tolerance_m``,
``visibility`` (``checked`` | ``walls_only`` | ``not_checked``), ``edge_kind`` (E,) names, ``edge_glazed`` (E,),
``class_names`` / ``class_codes``, ``aperture_names`` / ``aperture_codes``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CHUNK = 100_000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area-file", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    from data_management import valid_area as va
    from data_management.valid_area import batch, geometry as g

    area, stamp = batch.load_area(area_file=a.area_file, sha256=a.sha256)
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    z = np.load(a.input, allow_pickle=False)
    cam, boxes, kps = z["cam"], z["boxes"].astype(np.float64), z["kps"].astype(np.float64)
    n = len(cam)
    to_m = g.unit_scale(area.units, "m")
    cams = []
    for cid, (w, h) in zip(z["camera_ids"].tolist(), z["image_sizes"].tolist()):
        cams.append(va.cameras_from_calibration(cal, image_size=(int(w), int(h)))[str(cid)])
    out = {"code": np.full(n, va.UNKNOWN, np.int8), "outside_possible": np.zeros(n, bool),
           "exit_edge": np.full(n, -1, np.int32), "exit_edge_kind": np.full(n, -1, np.int8),
           "aperture_fit": np.full(n, -1, np.int8), "aperture_fit_vertical": np.full(n, -1, np.int8),
           "aperture_fit_lateral": np.full(n, -1, np.int8),
           "ankle_sd": np.full(n, np.nan), "ankle_sd_near": np.full(n, np.nan),
           "ankle_code": np.full(n, va.UNKNOWN, np.int8), "ankle_code_near": np.full(n, va.UNKNOWN, np.int8),
           "ankle_resolved": np.full(n, va.UNKNOWN, np.int8)}
    plane = float(getattr(area, "floor_z", 0.0) or 0.0) + float(z["ankle_height_m"]) / to_m
    visibility = "not_checked"

    def floor_point(camera, uv):
        d, ok = camera.rays(uv)
        down = ok & (d[:, 2] < -1e-3)
        lam = (plane - camera.center[2]) / np.where(down, d[:, 2], -1.0)
        return np.where(down[:, None], camera.center[:2] + lam[:, None] * d[:, :2], np.nan)

    for c, camera in enumerate(cams):
        rows = np.flatnonzero(cam == c)
        for lo in range(0, len(rows), CHUNK):
            m = rows[lo:lo + CHUNK]
            r = va.classify_person_boxes(area, camera, boxes[m], kps[m])
            out["code"][m] = r.code
            for k in ("outside_possible", "exit_edge", "exit_edge_kind", "aperture_fit", "aperture_fit_vertical",
                      "aperture_fit_lateral"):
                out[k][m] = getattr(r, k)
            ok = z["ankle_ok"][m]
            if not ok.any():
                continue
            mm, kk = m[ok], kps[m][ok]
            sub = None
            for name, shift in (("", np.zeros(len(mm))), ("_near", z["ankle_shift"][mm].astype(np.float64))):
                pts = []
                for j in (15, 16):
                    uv = kk[:, j, :2].copy()
                    uv[:, 1] += shift
                    pts.append(floor_point(camera, uv))
                xy = (pts[0] + pts[1]) / 2  # both ankles, or no point
                have = np.isfinite(xy).all(axis=1)
                pc = area.classify_points(np.where(have[:, None], xy, 0.0), cameras=cams)
                visibility = str(pc.visibility)
                out["ankle_sd" + name][mm] = np.where(have, pc.signed_distance * to_m, np.nan)
                out["ankle_code" + name][mm] = np.where(have, pc.code, va.UNKNOWN)
                if not name:
                    if sub is None:
                        sub = va.classify_person_boxes(area, camera, boxes[mm], kps[mm])
                    dxy = sub.directions[:, :2]
                    rng = np.einsum("ij,ij->i", np.where(have[:, None], xy, 0.0) - sub.origin[:2], dxy) \
                        / np.maximum(np.einsum("ij,ij->i", dxy, dxy), 1e-12)
                    out["ankle_resolved"][mm] = np.where(have, sub.resolve(np.where(have, rng, np.nan)), va.UNKNOWN)
    pos_index = z["pos_index"]
    out["pos_code"] = np.full(len(pos_index), va.UNKNOWN, np.int8)
    out["pos_sd"] = np.full(len(pos_index), np.nan)
    out["pos_source"] = np.zeros(len(pos_index), np.int8)
    for lo in range(0, len(pos_index), CHUNK):
        s = slice(lo, lo + CHUNK)
        gp = va.ground_point(z["pos_joints"][s].astype(np.float64) / to_m, "coco17",
                             root=z["pos_root"][s].astype(np.float64) / to_m)
        have = np.isfinite(gp.xy).all(axis=1)
        pc = area.classify_points(np.where(have[:, None], gp.xy, 0.0), cameras=cams)
        visibility = str(pc.visibility)
        out["pos_code"][s] = np.where(have, pc.code, va.UNKNOWN)
        out["pos_sd"][s] = np.where(have, pc.signed_distance * to_m, np.nan)
        out["pos_source"][s] = gp.source
    edges = area.edges
    np.savez(a.output, **out, geometry_version=va.GEOMETRY_VERSION, area_site=stamp.get("area_site", ""),
             area_version=stamp.get("area_version", ""), area_sha256=stamp.get("area_sha256", ""), units=area.units,
             boundary_tolerance_m=float(area.boundary_tolerance) * to_m, visibility=visibility,
             edge_kind=np.array([va.EDGE_KINDS[int(k)] for k in np.asarray(edges.kind)]),
             edge_glazed=(np.asarray(edges.glazed, np.int8) if edges.glazed is not None
                          else np.full(len(edges), -1, np.int8)),
             class_names=np.array(["inside", "boundary", "outside", "depth_dependent", "unknown", "behind_wall"]),
             class_codes=np.array([va.INSIDE, va.BOUNDARY, va.OUTSIDE, va.DEPTH_DEPENDENT, va.UNKNOWN,
                                   va.BEHIND_WALL], np.int8),
             aperture_names=np.array(["not_tested", "does_not_fit", "fits", "unknown"]),
             aperture_codes=np.array([va.APERTURE_NOT_TESTED, va.APERTURE_DOES_NOT_FIT, va.APERTURE_FITS,
                                      va.APERTURE_UNKNOWN], np.int8))
    print(json.dumps({"ok": True, "n": int(n), "positions": int(len(pos_index)), "visibility": visibility}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
