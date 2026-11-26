"""Solve stage: association, 3D tracks and linked track, with the unknowns that remain.

Inputs: raw tracklets, alignment sync table, calibration, and every active human constraint.
Outputs (``rounds/rNNN/``):
    solution.npz   per camera: ``identity_<cam>``, ``component_<cam>``, ``source_<cam>`` per raw row
    tracks3d.npz   one row per (linked track component, sync index): xyz (17x3), root, views, residual
    solve.json     log of what was merged/attached/linked and why

Unknown subjects are built from detection keys, so they stay stable when raw tracklets,
components or linked tracks are renumbered by a later round.

The stage has an expensive part (association and 3D positions) and a cheap one (linking across gaps, the
swap check, the unknowns). The expensive part is kept in ``solve_state/`` with the hash of everything it
depends on; when the stage runs again with those inputs unchanged - the lap the recover stage asks for
after it measured positions beyond track ends - only the cheap part runs, now with the recovered positions.
"""

from __future__ import annotations

import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np

from ..config import RECIPE
from ..engine import Context, StageResult
from ..solve import coverage as coverage_module
from ..solve import link_ranking, recover, view_choice
from ..solve.pipeline import Associated, Constraints, Solved, associate_and_refine, coverage_metrics, identify, unit_scene
from ..solve.scene import Scene, load_scene
from ..store import parse_det_key
from ..workspace import stable_hash

# Layout of the kept association AND the code that builds it: a change makes every kept state unusable. Raise
# it whenever associate_and_refine would group differently on the same inputs (the key hashes inputs, not code).
# 2: re-identification answers no longer join detections (commit 351e98c); states kept before that still had them.
# 3: a person's "same" joins across a double detection, a "duplicate" / "different" about a detection without a
#    raw tracklet takes effect, and held answers carry the tracklets that clash (2026-11-22).
STATE_VERSION = 3
ASSOCIATION_RECIPE = ("geometry", "association", "refine")  # what associate_and_refine and the alignment check read


def association_key(context: Context, step: int) -> str:
    """Hash of everything the association depends on: the stage's inputs as the engine sees them."""
    from ..engine import STAGE, Engine

    # Only the recipe sections the association reads: a change to the linked track or swap-check rules leaves it valid.
    return stable_hash({"inputs": Engine(context.workspace).input_hash(STAGE["solve"], ASSOCIATION_RECIPE),
                        "step": step, "version": STATE_VERSION})


def load_state(context: Context, key: str):
    directory = context.workspace.path("solve_state")
    try:
        if json.loads((directory / "key.json").read_text(encoding="utf-8")).get("key") != key:
            return None
        with open(directory / "associated.pkl", "rb") as handle:
            state = pickle.load(handle)
        return state["associated"], state["alignment_check"]
    except (OSError, ValueError, KeyError, pickle.UnpicklingError, AttributeError, EOFError) as exc:
        if (directory / "key.json").is_file():
            context.log(f"kept association unusable ({type(exc).__name__}: {exc}); solving again", level="warning")
        return None


def save_state(context: Context, key: str, associated: Associated, alignment: dict) -> None:
    directory = context.workspace.path("solve_state")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "key.json").unlink(missing_ok=True)  # never a key next to another state
    temporary = directory / "associated.pkl.tmp"
    with open(temporary, "wb") as handle:
        pickle.dump({"associated": associated, "alignment_check": alignment}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(directory / "associated.pkl")
    (directory / "key.json").write_text(json.dumps({"key": key, "saved": time.time()}), encoding="utf-8")


def multi_camera(scene: Scene, labels: recover.Labels) -> np.ndarray:
    """Per component: is it seen by at least two cameras (only those are 3D tracks)."""
    multi = np.zeros(labels.next_label() + 1, dtype=bool)
    for label, cameras in recover.camera_counts(scene, labels).items():
        multi[label] = len(cameras) >= 2
    return multi


def identified(scene: Scene, solved: Solved) -> np.ndarray:
    """Per component: does it carry its linked track in the solution?

    A component seen by two cameras does (a 3D track). So does a component a person's answer joined to such
    a track's linked track (``Links.accepted``, source "human"): a single-camera tracklet a reviewer assigned. The
    association may have been unable to take the tracklet into the track itself - the track already has a
    detection of that camera at some of its instants - but who it shows was said by a person, and the
    identity step joined it. Without this the tracklet stayed without linked track, counted as free, and was asked
    about again in every round. It has no 3D positions of its own (one view cannot measure them)."""
    multi = multi_camera(scene, solved.labels)
    linked_track = solved.linked_track_of_label
    known = min(len(multi), len(linked_track))
    tracked = {int(linked_track[label]) for label in np.flatnonzero(multi[:known]) if linked_track[label] >= 0}
    result = multi.copy()
    for link in solved.links.accepted:
        if link.get("source") != "human":
            continue
        for label in (int(link["from"]), int(link["to"])):
            if 0 <= label < known and int(linked_track[label]) in tracked:
                result[label] = True
    return result


def recovered_positions(context: Context, scene: Scene, associated: Associated) -> dict | None:
    """The positions the recover stage measured for exactly these person-frames, if any."""
    frames = associated.frames
    keep = multi_camera(scene, associated.labels)[frames.label]
    signature = coverage_module.measured_signature(frames.label[keep], frames.t[keep], frames.root[keep])
    found = sorted(glob.glob(str(context.workspace.root / "rounds" / "*" / "tracks3d_recovered.npz")))
    if not found:
        return None
    with np.load(found[-1]) as data:
        if "source_measured_sha256" not in data.files or str(data["source_measured_sha256"]) != signature \
                or not len(data["t"]):
            return None
        return {"component": data["component"].astype(np.int64), "t": data["t"].astype(np.int64),
                "root": data["root"].astype(np.float64), "xyz": data["xyz"].astype(np.float32),
                "positions_sha256": str(data["positions_sha256"]),
                "count": int(len(data["t"]))}

WINDOW = 20  # sync frames per evidence window (2 s)
def swap_unknowns(context: Context, scene: Scene, solved: Solved, constraints: Constraints,
                  resolved_keys: set[str], recovered: dict | None = None) -> dict:
    """Run ``solve/swap_check`` on the solution; flagged and unverified moments become unknowns.

    ``recovered`` (positions of the coverage recovery for these components) are added to the measured
    positions when ``RECIPE["swap_check"]["use_recovered"]`` is set: two people measured through a
    crossing leave less room for an exchange than two people lost in it.
    """
    from ..solve import swap_check

    cams = recover.camera_counts(solved.scene, solved.labels)
    multi = np.zeros(solved.labels.next_label() + 1, dtype=bool)
    for label, cameras in cams.items():
        multi[label] = len(cameras) >= 2
    row_linked_track = []
    for camera in scene.cameras:
        label = solved.labels.label[camera.index]
        row_linked_track.append(np.where((label >= 0) & multi[np.clip(label, 0, None)],
                                     solved.linked_track_of_label[np.clip(label, 0, None)], -1).astype(np.int64))
    frames = solved.frames
    keep = multi[frames.label]
    from .. import appearance

    try:
        embed = appearance.embedder(context.workspace, [camera.camera for camera in scene.cameras], context.log)
    except Exception as exc:  # the cue is optional: never fail the solve over it
        context.log(f"appearance cue unavailable ({exc})", level="warning")
        embed = None
    tr_linked_track = solved.linked_track_of_label[frames.label[keep]].astype(np.int64)
    tr_t, tr_root, tr_xyz = frames.t[keep], frames.root[keep], frames.xyz[keep]
    added = 0
    if recovered is not None and RECIPE["swap_check"].get("use_recovered"):
        component = recovered["component"]
        use = (component >= 0) & (component < len(multi)) & multi[np.clip(component, 0, len(multi) - 1)]
        added = int(use.sum())
        tr_linked_track = np.concatenate([tr_linked_track, solved.linked_track_of_label[component[use]].astype(np.int64)])
        tr_t = np.concatenate([tr_t, recovered["t"][use].astype(tr_t.dtype)])
        tr_root = np.concatenate([tr_root, recovered["root"][use].astype(tr_root.dtype)])
        tr_xyz = np.concatenate([tr_xyz, recovered["xyz"][use].astype(tr_xyz.dtype)])
    result = swap_check.check(scene, row_linked_track, tr_linked_track, tr_t, tr_root, tr_xyz, RECIPE["swap_check"],
                              same_rows=constraints.same, embed=embed,
                              images=(RECIPE["task_images"], RECIPE["link_ranking"]))
    result["summary"]["recovered_positions_used"] = added
    (context.workspace.round_dir(context.round) / "swap_check.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    unknowns, subjects = [], set()
    for entry in result["entries"]:
        if entry["status"] == "verified" or not entry.get("reference_keys") or not entry.get("after_a_keys"):
            continue
        anchor = entry.get("anchor_keys") or entry["reference_keys"]
        if resolved_keys & (set(entry["reference_keys"]) | set(anchor)):
            continue  # a person already said this moment cannot be judged
        start, end = entry["t"]
        cues = entry["cues"]
        if entry["kind"] == "exchange":
            why = (f"people {entry['a']} and {entry['b']} exchanged places between two frames "
                   f"({-entry['continuity_margin_m']:.2f} m cheaper exchanged than kept)")
        elif entry["kind"] == "ending":
            why = (f"the track of person {entry['b']} ends {entry['min_distance_m']:.2f} m from person {entry['a']}, "
                   "who continues: the surviving track may now be following the other person")
        else:
            why = (f"people {entry['a']} and {entry['b']} came within {entry['min_distance_m']:.2f} m; position "
                   "continuity cannot tell who is who afterwards")
        said = "; ".join(filter(None, [
            "cues for a swap: " + ", ".join(entry["swap_cues"]) if entry["swap_cues"] else "",
            "cues against: " + ", ".join(entry["stay_cues"]) if entry["stay_cues"] else "",
            "" if entry["swap_cues"] or entry["stay_cues"] else "no independent cue could decide"]))
        # The subject is the linked track's reference detection before the moment. One linked track can meet two
        # others within the same seconds: those are separate questions, told apart by the other party.
        subject = f"identity_swap:{anchor[0]}"
        if subject in subjects:
            other = (entry.get("before_b_keys") or entry.get("after_b_keys") or [f"identity {entry['b']}"])[0]
            subject = f"{subject}|{other}"
        if subject in subjects:
            continue  # the same pair at the same reference twice: one question
        subjects.add(subject)
        unknowns.append({
            "subject": subject,
            # exchanges and flagged crossings first, then the closest unverified ones
            "severity": float({"flagged": 2000, "unverified": 1000}[entry["status"]]
                              + 500 * max(0.0, 1.0 - (entry["min_distance_m"] or 0.0))),
            "detail": {"moment": entry["kind"], "status": entry["status"], "identity": entry["a"], "other": entry["b"],
                       "t": int(start), "span_t": [int(start), int(end)], "min_distance_m": entry["min_distance_m"],
                       "cues": {k: v for k, v in cues.items() if k != "contradicting_tracklets"},
                       "swap_cues": entry["swap_cues"], "stay_cues": entry["stay_cues"],
                       "reference_keys": entry["reference_keys"], "after_a_keys": entry["after_a_keys"],
                       "after_b_keys": entry["after_b_keys"], "before_b_keys": entry["before_b_keys"],
                       "image_choice": entry.get("image_choice", "nearest"),
                       "why": f"{why} ({said})",
                       "resolve_by": "a person compares each one before and after the moment"}})
    return {"unknowns": unknowns, "summary": result["summary"]}


def _file_boundaries(scene, camera) -> list[tuple[int, str]]:
    """(first sync index showing a later file of this camera, file name) for every file after the first."""
    import os

    out, cumulative = [], 0
    shown = scene.native[:, camera.index]
    for part in scene.workspace.dataset.cameras[camera.camera].parts[:-1]:
        cumulative += part.count
        at = np.flatnonzero(shown >= cumulative)
        if len(at):
            following = scene.workspace.dataset.cameras[camera.camera].parts[len(out) + 1]
            out.append((int(at[0]), os.path.basename(following.path)))
    return out


MIN_TASK_DETECTIONS = 30  # a free tracklet shorter than 3 s is not worth an individual question
MIN_LINKED_TRACK_DETECTIONS = 150  # a 3D track this small (a few seconds) is asked about as a group


def _iou(a, b) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    return float(intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection))


def autofit_evidence(scene: Scene, forward: Path, backward: Path | None = None) -> list[np.ndarray]:
    """Autofit's track id per raw detection row, per camera. With a backward pass, an id is shared only by
    detections that BOTH passes have in one track (``autofit_hints.combine``): a raw tracklet is cut where either
    pass changes person."""
    from ..autofit_hints import combine

    def ids(path: Path) -> list[np.ndarray]:
        with np.load(path) as data:
            out = []
            for camera in scene.cameras:
                full = np.full(len(camera.kept), -1, dtype=np.int64)
                if f"raw_{camera.camera}" in data.files:
                    given = data[f"raw_{camera.camera}"].astype(np.int64)
                    full[:min(len(given), len(full))] = given[:len(full)]
                out.append(full)
            return out

    external = ids(forward)
    if backward is not None and Path(backward).is_file():
        external = combine(external, ids(backward))
    return external


def load_constraints(context: Context, scene: Scene) -> tuple[Constraints, dict]:
    """Translate active constraints (detection keys) into rows of this scene."""
    index = {camera.camera: camera for camera in scene.cameras}

    def rows(keys: list[str]) -> list[tuple[int, int]]:
        result = []
        for key in keys:
            try:
                camera, frame, det = parse_det_key(key)
                result.append((index[camera].index, index[camera].detections.row(frame, det)))
            except (KeyError, ValueError):
                pass  # not a detection of this scene (e.g. a policy key or an excluded camera)
        return result

    constraints = Constraints()
    used = {"same": 0, "different": 0, "duplicate": 0, "not_person": 0, "split": 0, "undeterminable": 0, "bad_pose": 0}
    resolved_keys: set[str] = set()
    # The same keys by what the answer closed: a single-camera tracklet ("a real person seen by this camera only",
    # "none of the tracked people") or the start of a track ("nobody tracked before"). ``extract_unknowns`` closes
    # those questions also when the tracklets were cut differently since (it looks for the judged detection).
    closed: dict[str, set[str]] = {"piece": set(), "start": set()}
    for row in context.db.constraints():
        kind = row["kind"]
        a, b = rows(row["a"]) if kind in used else [], rows(row["b"]) if kind in used else []
        if kind == "same" and a and b and str(row.get("source", "")).startswith("machine:reid_join"):
            # an audited machine rule's join of two tracks across a gap (tasks/reid_join.py): an identity link
            # made after every human answer, and only where nothing stands against it
            constraints.machine_across.append((a, b))
            constraints.machine_ids.append(int(row["id"]))
        elif kind == "same" and a and b:
            constraints.same.append((a, b))
            if row["detail"].get("task_type") in ("reidentify", "cluster", "person_review", "inconsistency"):
                # joins linked tracks, not detections (a cluster answer rules whole tracks in: tasks/cluster.py; a
                # verdict on an inconsistency is about two tracks, whose crops are not of one moment). Also where
                # the two tracks are tracked at the same time: "one person tracked twice" is an identity link
                # that the identity step makes unless they are measured apart - the detections named are not
                # simultaneous views, so they are no must-link for the association (2026-11-23)
                constraints.across_time.append(constraints.same[-1])
            if row["detail"].get("despite_apart"):
                constraints.together.append(constraints.same[-1])
        elif kind == "different" and a and b:
            constraints.different.append((a, b))
            if row["detail"].get("image_flag") == "other_person":
                constraints.flagged.append((a, b))
                if row["detail"].get("task_type") == "detection_triage":
                    # "Someone else" is a clean detection of another person. Said in a triage ("is this a real
                    # person, seen by this camera only?") it answers the same question for that image's tracklet:
                    # it is not asked again as a triage of its own.
                    resolved_keys.update(row["a"])
                    closed["piece"].update(row["a"])
        elif kind == "duplicate" and a and b:
            constraints.duplicate.append((a, b))
            constraints.same.append((a, b))
            # One person, two poses: the person may have said which pose is the better one.
            better = row["detail"].get("better")
            if better in ("a", "b"):
                constraints.demoted.extend(b if better == "a" else a)
        elif kind == "not_person" and a and row["detail"].get("scope") == "detection":
            # One image was flagged (mixed pose, or not a person next to good crops of the same track).
            constraints.not_person.extend(a)
        elif kind == "not_person" and a:
            # The human judged the tracklet from sample crops: reject the whole raw tracklet of each sample.
            for camera_index, sample in a:
                camera = scene.cameras[camera_index]
                raw_tracklet = int(camera.raw_tracklet[sample])
                members = np.flatnonzero(camera.raw_tracklet == raw_tracklet) if raw_tracklet >= 0 else [sample]
                constraints.not_person.extend((camera_index, int(member)) for member in members)
        elif kind == "bad_pose" and a:
            constraints.bad_pose.extend(a)
        elif kind == "split" and b:
            # Cut the raw tracklet of the first "after" detection at that detection's window.
            camera_index, first = b[0]
            camera = scene.cameras[camera_index]
            raw_tracklet, t = int(camera.raw_tracklet[first]), int(camera.t[first])
            if raw_tracklet >= 0 and t >= 0:
                constraints.cuts.setdefault(raw_tracklet, []).append(t // WINDOW)
            if a:
                constraints.different.append((a, b))
        elif kind == "undeterminable":
            resolved_keys.update(row["a"])
            reason, task_type = row["detail"].get("reason"), row["detail"].get("task_type")
            if task_type in ("detection_triage", "cross_view_match") or reason in ("single_view_person", "none_of_candidates"):
                closed["piece"].update(row["a"])
            elif task_type == "reidentify" or reason == "no_predecessor":
                closed["start"].update(row["a"])
        else:
            continue
        used[kind] += 1
    return constraints, {"used": used, "resolved_keys": resolved_keys, "closed": closed}


def representative_keys(scene: Scene, camera_index: int, rows: np.ndarray, count: int = 3, *,
                        clear: dict | None = None, reach: int = 15) -> list[str]:
    """Evenly spaced detections of a tracklet, as detection keys. With ``clear`` (the clear-view rule), each is
    exchanged for the nearest clear view of the tracklet within ``reach`` frames, where there is one."""
    camera = scene.cameras[camera_index]
    rows = rows[camera.t[rows] >= 0]
    if not len(rows):
        return []
    picks = rows[np.unique(np.linspace(0, len(rows) - 1, min(count, len(rows))).round().astype(int))]
    if clear is not None:
        size = image_sizes(scene)[camera_index]
        shown = []
        for pick in picks:
            pool = rows[np.abs(camera.t[rows] - camera.t[pick]) <= reach]
            best = view_choice.clearer(camera, int(pick), pool, size, scene.joint_peak, clear)
            shown.append(best if best not in shown else int(pick))
        picks = shown
    return [camera.detections.key(int(r)) for r in picks]


def image_sizes(scene: Scene) -> list[tuple[int, int]]:
    cameras = scene.workspace.dataset.cameras
    return [(int(cameras[camera.camera].width), int(cameras[camera.camera].height)) for camera in scene.cameras]


def component_keys_at(scene: Scene, labels: recover.Labels, label: int, t: int, *, exclude_camera: int | None = None,
                      count: int = 2, tolerance: int = 15, avoid: frozenset[str] | set[str] = frozenset(),
                      clear: dict | None = None) -> list[str]:
    """Up to ``count`` detections of a component near sync index ``t`` (largest boxes, distinct cameras).

    ``avoid``: detections a person could not judge ("unsure": too little visible); another detection of the
    camera within the tolerance is taken instead where there is one. ``clear`` (the clear-view rule of
    ``RECIPE["link_ranking"]``): the detection of each camera is exchanged for the nearest clear view of the
    same tracklet of that camera's raw tracklet within the tolerance (``solve/view_choice.py``). Which cameras are
    shown, and which tracklet of each, does not depend on it."""
    options = []
    sizes = image_sizes(scene) if clear is not None else None
    atoms = getattr(labels, "atom", None)
    for camera in scene.cameras:
        if camera.index == exclude_camera:
            continue
        rows = np.flatnonzero(labels.label[camera.index] == label)
        rows = rows[(camera.t[rows] >= 0) & (np.abs(camera.t[rows] - t) <= tolerance)]
        if not len(rows):
            continue
        if avoid:
            judged = np.array([camera.detections.key(int(row)) not in avoid for row in rows])
            rows = rows[judged] if judged.any() else rows
        nearest = rows[np.argmin(np.abs(camera.t[rows] - t))]
        box = camera.detections.boxes[nearest]
        shown = int(nearest)
        if clear is not None:
            tracklet = rows if atoms is None else rows[atoms[camera.index][rows] == atoms[camera.index][nearest]]
            shown = view_choice.clearer(camera, shown, tracklet, sizes[camera.index], scene.joint_peak, clear, t=t)
        options.append((float((box[2] - box[0]) * (box[3] - box[1])), camera.detections.key(shown)))
    return [key for _, key in sorted(options, reverse=True)[:count]]


def link_appearance(context: Context, scene: Scene, bad_pose=()) -> tuple[object, dict]:
    """(embedder or None, ranking recipe): the appearance that orders the candidates of re-identification questions.

    The recording's own model (``reid_finetune``, trained with ``data-engine reid-finetune``) where the workspace has
    one and ``RECIPE["link_ranking"]["recording_model"]["use"]`` is on: it sees each person with the other people
    blanked and has its own similarity curve. Otherwise fast-reid. Either way only clear views are compared, the
    result only orders candidates, and a failure here never fails the solve."""
    from .. import appearance

    workspace, recipe = context.workspace, RECIPE["link_ranking"]
    own = recipe.get("recording_model") or {}
    if own.get("use"):
        try:
            from ..reid_finetune import model as recording

            trained = recording.manifest(workspace)
            embed = recording.embedder(workspace, scene, context.log, directory="appearance_links_recording",
                                       bad_pose=bad_pose) if trained is not None else None
            if embed is not None:
                context.log(f"link candidates: ordered with the recording's own model (trained on {trained.get('labels_from')}, "
                            f"{trained.get('crops_used')} crops of {trained.get('identities')} identities)")
                return embed, {**recipe, **own["views"], "appearance": own["appearance"]}
        except Exception as exc:
            context.log(f"the recording's own model is unavailable ({type(exc).__name__}: {exc}); fast-reid orders the "
                        "link candidates", level="warning")
    try:
        return appearance.embedder(workspace, [camera.camera for camera in scene.cameras], context.log,
                                   directory="appearance_links", incremental=True), recipe
    except Exception as exc:  # optional evidence: never fail the solve over it
        context.log(f"appearance for ranking link candidates unavailable ({exc})", level="warning")
        return None, recipe


def note_both_orders(context: Context, scene: Scene, solved: Solved, ranked: dict[int, list[dict]], recipe: dict) -> None:
    """Every candidate gets its ``place`` in the order used; where the recording's own model ordered them, also
    the place fast-reid would have given it (``place_general``, ``similarity_general``).

    Each answered re-identification question then measures both orders on a question neither model has seen
    (``experiments/reid_finetune/REPORT.md``, section 7). Only what is recorded changes; never fails the solve."""
    for options in ranked.values():
        for place, option in enumerate(options, start=1):
            option["place"] = place
            option["ordered_by"] = "fast_reid" if recipe is RECIPE["link_ranking"] else "recording_model"
    if recipe is RECIPE["link_ranking"] or not ranked:
        return
    try:
        from .. import appearance

        general = appearance.embedder(context.workspace, [camera.camera for camera in scene.cameras], context.log,
                                      directory="appearance_links", incremental=True)
        other = rank_link_candidates(solved, general, lambda *_, **__: None, RECIPE["link_ranking"])
    except Exception as exc:
        context.log(f"fast-reid's order of the link candidates was not recorded ({type(exc).__name__}: {exc})", level="warning")
        return
    for later, options in ranked.items():
        placed = {option["component"]: (place, option.get("similarity"))
                  for place, option in enumerate(other.get(later, []), start=1)}
        for option in options:
            if option["component"] in placed:
                option["place_general"], option["similarity_general"] = placed[option["component"]]


def rank_link_candidates(solved: Solved, embed=None, log=print, recipe: dict | None = None) -> dict[int, list[dict]]:
    """For every track that starts inside the recording: its feasible earlier tracks, likeliest first.

    ``{later component: [{"component", "gap_s", "distance_m", "score", "motion", "appearance", "similarity",
    "compared", "speed_mps", "clear_views"}, ...]}``. The order is by ``solve/link_ranking.py``: motion, plus
    appearance where both tracks have clear views next to the gap (``embed``: ``appearance.embedder``; without
    it, or without clear views, appearance is unknown and motion alone orders). Nothing is decided here.
    ``recipe``: ``RECIPE["link_ranking"]`` unless given."""
    recipe = recipe or RECIPE["link_ranking"]
    scene, labels = solved.scene, solved.labels
    summaries = {s.label: s for s in solved.summaries if s is not None}
    starts = [end for end in solved.links.open_ends if end["end"] == "start" and end["candidates"]]
    window = int(round(recipe["window_s"] * 10))
    views: dict[tuple[int, str], tuple[dict, dict]] = {}
    if embed is not None and starts:
        index, sizes = link_ranking.ComponentRows(scene, labels.label), image_sizes(scene)
        for end in starts:
            wanted = [(end["component"], "start")] + [(option["component"], "end") for option in end["candidates"]]
            for label, side in wanted:
                if (label, side) in views or label not in summaries:
                    continue
                summary = summaries[label]
                lo, hi = (summary.t_first, summary.t_first + window) if side == "start" \
                    else (summary.t_last - window, summary.t_last)
                views[(label, side)] = link_ranking.window_views(index, label, lo, hi, recipe, sizes)
    embeddings = None
    if views:
        rows: dict[int, list] = {}
        for chosen, _ in views.values():
            for camera_index, mine in chosen.items():
                rows.setdefault(camera_index, []).append(mine)
        try:
            embeddings = embed({camera: np.unique(np.concatenate(parts)) for camera, parts in rows.items()})
        except Exception as exc:  # appearance is optional: never fail the solve over it
            log(f"appearance for ranking link candidates unavailable ({type(exc).__name__}: {exc})")
    described = {}
    if embeddings is not None:
        described = {which: link_ranking.descriptors(chosen, embeddings) for which, (chosen, _) in views.items()}
    ranked, compared = {}, 0
    for end in starts:
        later = end["component"]
        options = []
        for option in end["candidates"]:
            earlier = (option["component"], "end")
            found = link_ranking.similarity(described.get((later, "start")) or {}, described.get(earlier) or {})
            compared += found is not None
            clear = [views[which][1]["clear"] if which in views else 0 for which in ((later, "start"), earlier)]
            options.append({**option, **link_ranking.score(option["gap_s"], option["distance_m"], found, recipe),
                            "clear_views": clear})
        ranked[later] = sorted(options, key=lambda option: -option["score"])
    pairs = sum(len(options) for options in ranked.values())
    log(f"link candidates ranked: {len(ranked)} track starts, {pairs} candidates, appearance compared for {compared} "
        f"(both tracks have clear views)")
    return ranked


def measured_apart(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> dict | None:
    """Two tracks, each (sync indices, roots in inches), measured at the same instants in different places
    (``solve/identity.py: measured_apart`` with the recipe's thresholds), or None."""
    from ..solve.identity import measured_apart as apart

    return apart(first, second, min_common=int(RECIPE["temporal"].get("apart_min_common", 5)),
                 apart_m=float(RECIPE["temporal"].get("apart_m", 0.5)))


def apply_image_answers(scene: Scene, constraints: Constraints) -> None:
    """What reviewers said about single detections, applied to the scene the solver works on.

    * bad pose: the keypoints are wrong, so they give no rays - the detection keeps its place in its
      raw tracklet and its linked track, but takes no part in triangulation or in cross-camera geometry;
    * the worse pose of a duplicate never wins the camera's slot of that person and instant.
    """
    for camera_index, row in constraints.bad_pose:
        camera = scene.cameras[camera_index]
        if camera.joint_ok is not None:
            camera.joint_ok[row] = False
            camera.rays[row] = np.nan
    for camera in scene.cameras:
        camera.demoted = None
    for camera_index, row in constraints.demoted:
        camera = scene.cameras[camera_index]
        if camera.demoted is None:
            camera.demoted = np.zeros(len(camera.kept), dtype=bool)
        camera.demoted[row] = True


LEFT_BEHIND = {"reach_frames": 150, "min_detections": 5}  # which questions are asked, not what a label is


def left_behind(solved: Solved, constraints: Constraints, seen: set | None = None) -> list[dict]:
    """A person said a detection is not the person of a track ("someone else"), and its tracklet left that track -
    but other detections of the same single-camera raw tracklet, right next to it, are still in the track.

    The single-camera tracker followed one box through all of them. Either it changed person on the way
    (where is a continuity question; its answer cuts the raw tracklet), or all of them show the flagged
    detection's person and belong out of the track with it. Looked at: the tracker's own raw tracklet (not the
    solver's tracklets of it), ``reach_frames`` around the detection, and never across a cut a person already
    confirmed - beyond it the raw tracklet is known to show somebody else."""
    scene, labels, linked_track = solved.scene, solved.labels, solved.linked_track_of_label
    seen = set() if seen is None else seen
    reach, minimum = LEFT_BEHIND["reach_frames"], LEFT_BEHIND["min_detections"]
    found = []

    def linked_tracks(rows) -> set[int]:
        result = set()
        for camera_index, row in rows:
            label = int(labels.label[camera_index][row])
            if label >= 0:
                result.add(int(linked_track[label]))
        return result

    # Only flags on single images. A verdict "group A is not group B" whose images share a raw tracklet with the
    # other track is a contradiction too, but a different question (which of the two statements gives way).
    for said, track_rows in constraints.flagged:
        track = linked_tracks(track_rows)
        if not track:
            continue
        for camera_index, row in said:
            camera = scene.cameras[camera_index]
            source = getattr(camera, "source_raw_tracklet", camera.raw_tracklet)
            raw_tracklet, t = int(source[row]), int(camera.t[row])
            if raw_tracklet < 0 or t < 0 or (camera_index, raw_tracklet) in seen or linked_tracks([(camera_index, row)]) & track:
                continue  # (still in the track: its tracklet could not be separated; the rule above asks)
            rows = np.flatnonzero((source == raw_tracklet) & (camera.t >= 0))
            lo, hi = t - reach, t + reach
            for cut in constraints.cuts.get(raw_tracklet, []):  # a confirmed change of person bounds the search
                if cut * WINDOW > t:
                    hi = min(hi, cut * WINDOW - 1)
                else:
                    lo = max(lo, cut * WINDOW)
            rows = rows[(camera.t[rows] >= lo) & (camera.t[rows] <= hi)]
            label = labels.label[camera_index][rows]
            still = rows[(label >= 0) & np.isin(linked_track[np.clip(label, 0, None)], sorted(track))]
            if len(still) < minimum:
                continue
            seen.add((camera_index, raw_tracklet))
            first_t, last_t = min(t, int(camera.t[still].min())), max(t, int(camera.t[still].max()))
            span = rows[(camera.t[rows] >= first_t) & (camera.t[rows] <= last_t)]
            span = span[np.argsort(camera.t[span], kind="stable")]
            picks = span[np.unique(np.linspace(0, len(span) - 1, min(10, len(span))).round().astype(int))]
            if row not in picks:  # the flagged detection is always one of the crops
                picks[np.argmin(np.abs(camera.t[picks] - t))] = row
                picks = picks[np.argsort(camera.t[picks], kind="stable")]
            keys = [camera.detections.key(int(pick)) for pick in picks]
            flagged = camera.detections.key(int(row))
            found.append({
                "subject": f"tracklet_purity:{keys[0]}|{keys[-1]}", "severity": float(len(still)),
                "detail": {"camera": camera.camera, "t": int((first_t + last_t) // 2), "span_t": [first_t, last_t],
                           "detections": int(len(span)), "left_in_track": int(len(still)), "keys": keys,
                           "flagged_key": flagged, "flagged_crop": keys.index(flagged) + 1,
                           "why": f"a reviewer said crop {keys.index(flagged) + 1} is not the person of the track it "
                                  f"was shown in, and its piece left that track - but {len(still)} detections of the "
                                  "same single-camera track next to it are still in it. Either the single-camera "
                                  "track changes person here, or all of these crops show the flagged crop's "
                                  "person and they all leave the track",
                           "resolve_by": "a human marks every crop at which a different person starts, or says "
                                         "they all show one person"}})
    return found


def ownership_order(keys: list[str], components: list) -> tuple[list[str], list]:
    """The two poses of a "one person or two?" question in one order, whichever way the pair was reached: the
    subject is the same question both ways (it was asked twice, A and B flipped; owner, 2026-11-25)."""
    if keys[1] < keys[0]:
        return [keys[1], keys[0]], [components[1], components[0]]
    return list(keys), list(components)


def human_unknowns(solved: Solved, constraints: Constraints) -> dict[str, list[dict]]:
    """Questions that follow from what reviewers flagged on single images.

    tracklet_purity   a person said two detections are different people, and both lie in one tracklet of a
                      single-camera raw tracklet: the raw tracklet changes person somewhere between them. Where is a
                      continuity question; its answer cuts the raw tracklet. Also (``left_behind``): the flagged
                      detection's tracklet left the track, but its neighbours in the same raw tracklet did not.
    pose_quality      a person reported a pose as wrong: open until it is corrected.
    """
    scene, labels = solved.scene, solved.labels
    purity, seen = [], set()
    for first, second in constraints.different:
        for camera_a, row_a in first:
            for camera_b, row_b in second:
                if camera_a != camera_b or row_a == row_b:
                    continue
                camera = scene.cameras[camera_a]
                atom = int(labels.atom[camera_a][row_a])
                if atom < 0 or atom != int(labels.atom[camera_b][row_b]) or (camera_a, atom) in seen:
                    continue
                t_a, t_b = int(camera.t[row_a]), int(camera.t[row_b])
                if t_a < 0 or t_b < 0 or abs(t_a - t_b) < WINDOW:
                    continue  # a cut works on 2 s windows: these two cannot be separated by one
                seen.add((camera_a, atom))
                rows = np.flatnonzero(labels.atom[camera_a] == atom)
                rows = rows[(camera.t[rows] >= min(t_a, t_b)) & (camera.t[rows] <= max(t_a, t_b))]
                rows = rows[np.argsort(camera.t[rows], kind="stable")]
                picks = rows[np.unique(np.linspace(0, len(rows) - 1, min(10, len(rows))).round().astype(int))]
                keys = [camera.detections.key(int(row)) for row in picks]
                purity.append({
                    "subject": f"tracklet_purity:{keys[0]}|{keys[-1]}", "severity": float(len(rows)),
                    "detail": {"camera": camera.camera, "t": int((t_a + t_b) // 2), "span_t": [min(t_a, t_b), max(t_a, t_b)],
                               "detections": int(len(rows)), "keys": keys,
                               "why": "a reviewer marked the first and the last of these crops as different people, "
                                      "and both belong to one single-camera track: the track changes person "
                                      "somewhere in between",
                               "resolve_by": "a human marks every crop at which a different person starts"}})
    purity.extend(left_behind(solved, constraints))
    quality = []
    for camera_index, row in sorted(set(constraints.bad_pose)):
        camera = scene.cameras[camera_index]
        key = camera.detections.key(int(row))
        quality.append({
            "subject": f"pose_quality:{key}", "severity": 1.0,
            "detail": {"camera": camera.camera, "key": key, "t": int(camera.t[row]),
                       "why": "a reviewer reported this pose as wrong; its keypoints are left out of 3D",
                       "resolve_by": "pose correction (the CVAT hand-off is not built yet: the pose stays reported)"}})
    return {"tracklet_purity": purity, "pose_quality": quality}


def held_answers(solved: Solved, resolved_keys: set[str] = frozenset()) -> dict:
    """A person's "same" that neither the association (``Solution.blocked``, source "human") nor the identity
    step could apply, as the unknowns that say what stands in its way - instead of the question the person
    already answered. (Most answers the association holds are applied by the identity step: the two tracks
    become one linked track, ``identified``.)

    * The two groups of tracklets show one camera at the same instants with poses that differ: one person
      detected twice, or two people? A ``pose_ownership`` unknown about that pair of detections. "One person"
      lets the join through (a confirmed duplicate may share instants); "two people" keeps the two apart.
    * A person's "different" stands between the two groups: two answers contradict each other as the
      engine has the tracklets. The "different" stands, the "same" is held: an ``answer_conflict`` unknown.

    Returns {"pose_ownership": [...], "answer_conflict": [...], "atoms": tracklets whose answer is held}."""
    scene, labels, association = solved.scene, solved.labels, solved.association
    found = {"pose_ownership": [], "answer_conflict": [], "atoms": set()}
    subjects = set()
    carries, linked_track = identified(scene, solved), solved.linked_track_of_label

    def tracklet(atom: int) -> tuple[int, np.ndarray]:
        camera_index = int(association.atom_camera[atom])
        rows = association.atom_rows[atom]
        return camera_index, rows[scene.cameras[camera_index].t[rows] >= 0]

    def label_of(atom: int) -> int:
        camera_index, rows = tracklet(atom)
        return int(labels.label[camera_index][rows[0]]) if len(rows) else -1

    def shared(pair) -> np.ndarray:
        (camera_index, rows_a), (_, rows_b) = tracklet(int(pair[0])), tracklet(int(pair[1]))
        t = scene.cameras[camera_index].t
        return np.intersect1d(t[rows_a], t[rows_b])

    for entry in association.solution.blocked:
        if entry.get("source") != "human":
            continue
        a, b = int(entry["a"]), int(entry["b"])
        if label_of(a) >= 0 and label_of(a) == label_of(b):
            continue  # joined after all by a later step
        if min(label_of(a), label_of(b)) >= 0 and carries[label_of(a)] and carries[label_of(b)] \
                and linked_track[label_of(a)] == linked_track[label_of(b)] >= 0:
            continue  # the identity step joined the two tracks: the answer took effect, nothing is in its way
        (camera_a, rows_a), (camera_b, rows_b) = tracklet(a), tracklet(b)
        if not len(rows_a) or not len(rows_b):
            continue
        found["atoms"].update((a, b))
        if entry["reason"].endswith("same_camera_overlap") and entry.get("clash"):
            # The pair of tracklets that shares the most instants stands for the clash; one question per pair.
            first, second = max(entry["clash"], key=lambda pair: len(shared(pair)))
            instants = shared((first, second))
            if not len(instants):
                continue
            found["atoms"].update((int(first), int(second)))
            (camera_index, rows_first), (_, rows_second) = tracklet(int(first)), tracklet(int(second))
            camera = scene.cameras[camera_index]
            t = int(instants[len(instants) // 2])
            keys = [camera.detections.key(int(rows[camera.t[rows] == t][0])) for rows in (rows_first, rows_second)]
            keys, components = ownership_order(keys, [label_of(int(first)), label_of(int(second))])
            subject = f"pose_ownership:{keys[0]}|{keys[1]}"
            if subject in subjects or resolved_keys & set(keys):
                continue
            subjects.add(subject)
            found["pose_ownership"].append({
                "subject": subject, "severity": float(len(instants)),
                "detail": {"camera": camera.camera, "t": t, "keys": keys, "frames_shared": int(len(instants)),
                           "components": components, "median_distance_in": None,
                           "held_answer": True,
                           "why": "a reviewer said two pieces of track are one person, but this camera shows both "
                                  f"at the same time ({len(instants)} frame{'s' if len(instants) != 1 else ''}) with "
                                  "poses that differ: either the person is detected twice here, or one of the "
                                  "two is somebody else. The join is held until this is answered",
                           "resolve_by": "a human says whether the two poses are one person (duplicate) or two"}})
        elif entry["reason"].endswith("contradicted"):
            keys = [scene.cameras[c].detections.key(int(rows[len(rows) // 2]))
                    for c, rows in ((camera_a, rows_a), (camera_b, rows_b))]
            subject = f"answer_conflict:{keys[0]}|{keys[1]}"
            groups = ("groups", *sorted((label_of(a), label_of(b))))  # one conflict per pair of tracks
            if subject in subjects or groups in subjects or resolved_keys & set(keys):
                continue
            subjects.update((subject, groups))
            found["answer_conflict"].append({
                "subject": subject, "severity": float(min(len(rows_a), len(rows_b))),
                "detail": {"conflict": "same_vs_different", "keys": keys,
                           "cameras": [scene.cameras[camera_a].camera, scene.cameras[camera_b].camera],
                           "t": int(scene.cameras[camera_a].t[rows_a[len(rows_a) // 2]]),
                           "components": [label_of(a), label_of(b)],
                           "why": "a reviewer said these two pieces of track are one person, and a reviewer said "
                                  "detections of the same two groups of pieces are different people. Both cannot "
                                  "hold for the pieces as the engine has them: the 'different' stands and the "
                                  "'same' is held. One of the pieces holds two people, or one answer is wrong",
                           "resolve_by": "no question is built for this yet: look at the two pieces (a continuity "
                                         "check of each), or correct one of the answers"}})
    return found


# --------------------------------------------------------------------------- did the answers take effect

# The unknown kinds a task type answers. An answered question "is still open" when an open unknown of such a
# kind has the task's subject, or is anchored on one of the detections the task's reference showed.
ANSWERS = {"cross_view_match": ("association",), "reidentify": ("identity_link", "identity_conflict"),
           "swap_check": ("identity_swap",), "detection_triage": ("unassigned",), "pose_ownership": ("pose_ownership",),
           "continuity": ("tracklet_purity",)}


def track_lookup(scene: Scene, solved: Solved):
    """(of_key, of_label): the track a detection key / a component lies in, as the solution has it - ("identity",
    n) where the component carries a linked track, ("component", n) for a single-camera tracklet without one, None for
    a detection in no component (or not of this scene)."""
    labels, linked_track = solved.labels, solved.linked_track_of_label
    carries = identified(scene, solved)
    index = {camera.camera: camera for camera in scene.cameras}

    def of_label(label: int):
        if label < 0:
            return None
        return ("identity", int(linked_track[label])) if carries[label] and linked_track[label] >= 0 else ("component", int(label))

    def of_key(key: str):
        try:
            camera, frame, det = parse_det_key(key)
            row = index[camera].detections.row(frame, det)
        except (KeyError, ValueError, IndexError):
            return None
        return of_label(int(labels.label[index[camera].index][row]))

    return of_key, of_label


def answer_conflicts(rows: list[dict], scene: Scene, solved: Solved, reported: list[dict]) -> list[dict]:
    """The ``answer_conflict`` unknowns as they are asked: one per pair of tracks, naming the two answers.

    ``reported``: what ``extract_unknowns`` reports where the solver held a human "same" because of a human
    "different" (the association and the identity step each report it, in both directions: 26 entries for 16
    pairs of tracks on the first recording). ``rows``: the active constraints. ``solve/contradiction.py`` finds
    the two answers of each pair; the unknown's detail holds the detections a question shows (A, B: said to be
    one person; C, D: said to be different people; A and C lie in one track, B and D in the other).

    A pair a person has explained ("that track holds two people") or whose answers cannot be named stays in
    the ledger - the join is still held - but is not asked (``detail["not_askable"]``)."""
    from ..solve import contradiction

    of_key, of_label = track_lookup(scene, solved)
    index = {camera.camera: camera for camera in scene.cameras}
    size: dict = {}
    for camera in scene.cameras:
        component = solved.labels.label[camera.index]
        counts = np.bincount(component[component >= 0])
        for label in np.flatnonzero(counts):
            who = of_label(int(label))
            size[who] = size.get(who, 0) + int(counts[label])
    first_of: dict = {}
    for item in reported:
        pair = tuple(of_label(int(label)) for label in item["detail"]["components"])
        if None not in pair and pair[0] != pair[1]:
            first_of.setdefault(frozenset(pair), (pair, item))
    found = {frozenset(entry["tracks"]): entry for entry in contradiction.find(rows, of_key, [pair for pair, _ in first_of.values()])}

    def instant(key: str) -> int | None:
        try:
            camera, frame, det = parse_det_key(key)
            t = int(index[camera].t[index[camera].detections.row(frame, det)])
        except (KeyError, ValueError, IndexError):
            return None
        return t if t >= 0 else None

    def number(who) -> int | None:
        return int(who[1]) if who[0] == "identity" else None

    unknowns = []
    for pair, (tracks, item) in first_of.items():
        entry = found.get(pair)
        stake = float(min(size.get(tracks[0], 1), size.get(tracks[1], 1)))  # the smaller track is what the join adds
        if entry is None or entry.get("explained"):
            waits = entry is not None
            keys = [entry["same"]["a"][0], entry["same"]["b"][0]] if waits else list(item["detail"]["keys"])
            unknowns.append({
                "subject": f"answer_conflict:{'held' if waits else 'unnamed'}:{keys[0]}|{keys[1]}", "severity": stake,
                "detail": {**item["detail"], "keys": keys,
                           "not_askable": ("a reviewer said one of the two tracks holds two people: the 'same' is held "
                                           "until that track is separated" if waits else
                                           "the two answers that contradict each other could not be named from the "
                                           "stored answers"),
                           "resolve_by": ("the track that holds two people is separated (a continuity question, or "
                                          "the next association)" if waits else "correct one of the answers")}})
            continue
        tracks = entry["tracks"]
        same, different, shared = entry["same"], entry["different"], entry["shared"]
        groups = {"A": same["a"], "B": same["b"], "C": different["a"], "D": different["b"]}
        keys = list(dict.fromkeys(key for group in groups.values() for key in group))
        unknowns.append({
            "subject": "answer_conflict:" + "|".join(group[0] for group in groups.values()), "severity": stake,
            "detail": {"conflict": "same_vs_different", "keys": keys, "groups": groups, "shared": shared,
                       "same": same, "different": different, "t": instant(same["a"][0]),
                       "tracks": [number(tracks[0]), number(tracks[1])],
                       "detections": [size.get(tracks[0], 0), size.get(tracks[1], 0)],
                       "components": item["detail"]["components"],
                       "why": "two answers contradict each other as the engine has the tracks: A and B were said to be "
                              "one person, C and D were said to be different people, and the engine has A and C in "
                              "one track and B and D in another. The 'different' stands and the 'same' is held until "
                              "a reviewer says which of the four is wrong",
                       "resolve_by": "a human says which is wrong: the 'same', the 'different', or one of the two "
                                     "tracks (it holds two people)"}})
    unknowns.sort(key=lambda unknown: -unknown["severity"])
    return unknowns


def violated_constraints(rows: list[dict], scene: Scene, solved: Solved) -> dict:
    """Human constraints (database rows: id, kind, a, b, detail, task_id) that the solution does not honour.

    A detection's person is its linked track, or its component while that has no linked track (a single-camera tracklet);
    a detection in no component is not judged. ``same`` / ``duplicate``: the detections named are in more than
    one person. ``different`` / ``split``: a detection of one side shares a person with one of the other.
    ``not_person``: the detection is still in a track. Other kinds say nothing a solution could violate.
    {"checked", "violated", "by_kind", "items": [{"id", "kind", "task", "why"}]}"""
    labels, linked_track = solved.labels, solved.linked_track_of_label
    multi = identified(scene, solved)
    index = {camera.camera: camera for camera in scene.cameras}

    def people(keys) -> set:
        found = set()
        for key in keys:
            try:
                camera, frame, det = parse_det_key(key)
                row = index[camera].detections.row(frame, det)
            except (KeyError, ValueError, IndexError):
                continue
            label = int(labels.label[index[camera].index][row])
            if label >= 0:
                found.add(("identity", int(linked_track[label])) if multi[label] and linked_track[label] >= 0 else ("component", label))
        return found

    checked, items, by_kind = 0, [], {}
    for row in rows:
        kind, why = row["kind"], None
        if kind not in ("same", "duplicate", "different", "split", "not_person"):
            continue
        a, b = people(row["a"]), people(row["b"])
        if kind in ("same", "duplicate"):
            if not a or not b:
                continue
            checked += 1
            if len(a | b) > 1:
                loose = sum(1 for what, _ in a | b if what == "component")
                why = f"the detections are in {len(a | b)} tracks" + (f" ({loose} of them a single-camera piece without identity)" if loose else "")
        elif kind in ("different", "split"):
            if not a or not b:
                continue
            checked += 1
            if a & b:
                why = "detections of both sides are in one track"
        else:
            checked += 1
            if a:
                why = "the detection is still in a track"
        if why:
            name = "different (someone else flag)" if row["detail"].get("image_flag") == "other_person" else kind
            by_kind[name] = by_kind.get(name, 0) + 1
            items.append({"id": int(row["id"]), "kind": name, "task": row.get("task_id"), "why": why})
    return {"checked": checked, "violated": len(items), "by_kind": by_kind, "items": items}


def answer_check(db, scene: Scene, solved: Solved, unknowns: dict[str, list[dict]]) -> dict:
    """The discrepancy measures of a solve: did what people answered take effect?

    ``still_open``   questions whose answer was applied and decided something, and whose unknown is open
                     all the same (same subject, or anchored on a detection the question's reference showed):
                     the engine would ask again what it was told. Counted by kind and listed with the task and,
                     where known, the reason. Should be zero.
    ``left_open``    the same for answers that decided nothing on purpose ("unsure", "keep open", "none of
                     these" while further candidates are held back): open is what the answer said.
    ``constraints``  ``violated_constraints``: human constraints the solution does not honour, by kind."""
    from ..tasks.apply import outcome

    constraints = violated_constraints(db.constraints(), scene, solved)
    broken: dict[int, list[dict]] = {}
    for item in constraints["items"]:
        if item["task"] is not None:
            broken.setdefault(int(item["task"]), []).append(item)
    by_subject: dict[str, tuple[str, dict]] = {}
    by_key: dict[tuple[str, str], list[dict]] = {}
    for kind, items in unknowns.items():
        for item in items:
            by_subject[item["subject"]] = (kind, item)
            detail = item.get("detail") or {}
            if kind in ("pose_ownership", "tracklet_purity") or detail.get("policy") or detail.get("policy_question"):
                continue  # a pair or a strip of detections, or a policy: the subject is the question
            anchors = set(detail.get("reference_keys") or []) | {item["subject"].split(":", 1)[-1].split("|")[0]}
            for key in anchors:
                by_key.setdefault((kind, key), []).append(item)
    still, left = [], []
    for task in sorted(db.tasks(status="applied"), key=lambda task: task["id"]):
        kinds = ANSWERS.get(task["type"], ())
        if task["type"] == "reidentify":  # the question about a held join is a question of its own
            kinds = ("identity_conflict",) if task["payload"].get("conflict") else ("identity_link",)
        found = {}
        if task["subject"] in by_subject:
            found[task["subject"]] = by_subject[task["subject"]]
        for kind in kinds:
            for key in task["payload"].get("reference_keys") or []:
                for item in by_key.get((kind, key), []):
                    found.setdefault(item["subject"], (kind, item))
        if not found:
            continue
        try:
            said = outcome(task)
        except Exception as exc:  # an answer this code cannot read is reported, never fatal to a solve
            said = {"decided": True, "constraints": [], "error": f"{type(exc).__name__}: {exc}"}
        answer = task.get("answer") or {}
        verdicts = list((answer.get("candidates") or {}).values()) + [answer.get("choice"), answer.get("verdict")]
        verdicts += [flags.get("exclude") for flags in (answer.get("images") or {}).values() if isinstance(flags, dict)]
        for subject, (kind, item) in found.items():
            entry = {"task": int(task["id"]), "type": task["type"], "kind": kind, "subject": subject,
                     "applied_round": task.get("applied_round")}
            if not said["decided"]:
                entry["why"] = ("the answer was 'unsure' about an image or a candidate" if "unsure" in verdicts
                                else "kept open by the operator" if "keep_open" in verdicts
                                else "none of the candidates shown; further candidates are held back"
                                if task["payload"].get("more_candidates") else "the answer decided nothing")
                left.append(entry)
                continue
            reasons = [f"constraint {c['id']} ({c['kind']}): {c['why']}" for c in broken.get(int(task["id"]), [])]
            detail = item.get("detail") or {}
            if kind == "identity_swap":
                reasons.append(f"the moment is {detail.get('status')} again (sync {detail.get('span_t')}): no person "
                               "compared either identity before it with the same identity after it - the tracks or "
                               "the extent of the moment changed since the answer")
            if kind == "association" and detail.get("candidates"):
                reasons.append("the piece is free again; candidates open because: " + ", ".join(sorted(
                    {str(candidate.get("why_open")) for candidate in detail["candidates"]})))
            entry["why"] = "; ".join(reasons) or "not known: the unknown is reported again although the answer was applied"
            still.append(entry)

    def summary(entries: list[dict]) -> dict:
        """Counted in open unknowns (one question can have been answered in several rounds: ``answers``)."""
        kinds = {entry["subject"]: entry["kind"] for entry in entries}
        by_kind: dict[str, int] = {}
        for kind in kinds.values():
            by_kind[kind] = by_kind.get(kind, 0) + 1
        return {"count": len(kinds), "answers": len(entries), "by_kind": by_kind, "items": entries}

    return {"still_open": summary(still), "left_open": summary(left), "constraints": constraints}


def merge_same_person(candidates: list[dict]) -> list[dict]:
    """One candidate per track: components the solver joined into one linked track are one person to a human.

    Hypotheses are made per component, and a person whose track broke has several components under one
    linked track: offered separately they would show the same track twice, and a person could not say "same" to both
    of a single-choice question. The first (best supported) entry stands for the linked track; the images of the
    others are added to it (an answer binds to every image shown) and their evidence is kept under ``merged``.
    Order and everything else is unchanged; nothing is dropped and no number is combined."""
    merged: dict[object, dict] = {}
    for position, candidate in enumerate(candidates):
        who = candidate["identity"] if candidate["identity"] >= 0 else ("no identity", position)  # never merged
        first = merged.get(who)
        if first is None:
            merged[who] = {**candidate}
            continue
        first["keys"] = first["keys"] + [key for key in candidate["keys"] if key not in first["keys"]]
        first.setdefault("components", [first["component"]]).append(candidate["component"])
        first.setdefault("merged", []).append(
            {name: value for name, value in candidate.items() if name not in ("keys", "identity")})
    return list(merged.values())


def extract_unknowns(solved: Solved, resolved_keys: set[str], *, ranked: dict[int, list[dict]] | None = None,
                     avoid: frozenset[str] | set[str] = frozenset(), same: list = (),
                     closed: dict[str, set[str]] | None = None) -> dict[str, list[dict]]:
    """``ranked``: ``rank_link_candidates`` (without it, candidates are ordered by distance). ``avoid``:
    detections a person left out as "unsure"; other images are shown where there are any. ``same``: the human
    "same" answers (``Constraints.same``), to show the images that were judged when one of them is held.
    ``closed``: ``load_constraints``' keys by what the answer closed ({"piece", "start"}; without it every
    resolved key counts for both)."""
    scene, labels, association = solved.scene, solved.labels, solved.association
    ranked = ranked or {}

    def clear_for(anchor: str) -> dict | None:
        """The clear-view rule for the images of the question anchored on this detection (None: a control)."""
        return view_choice.rule(RECIPE["task_images"], RECIPE["link_ranking"], anchor)
    cams = recover.camera_counts(scene, labels)
    multi = {label for label, cameras in cams.items() if len(cameras) >= 2}
    linked_track = solved.linked_track_of_label
    assigned = multi | {int(label) for label in np.flatnonzero(identified(scene, solved))}  # incl. tracklets a person assigned
    unknowns: dict[str, list[dict]] = {"association": [], "unassigned": [], "identity_link": [], "pose_ownership": [],
                                       "tracklet_purity": [], "coverage": []}
    # Answers the association could not apply (``held_answers``): each is its own unknown - about what stands
    # in its way - and the tracklet it was given for is not asked about again.
    held = held_answers(solved, resolved_keys)
    unknowns["pose_ownership"].extend(held["pose_ownership"])
    unknowns["answer_conflict"] = held["answer_conflict"]
    members = labels.members()
    # The detections a person's closing answer named ("a real person seen by this camera only", "none of the
    # candidates", "nobody tracked before"), as rows. A question is recognised by a few representative
    # detections of its tracklet or track; when the tracklets are cut differently in a later solve (other Autofit
    # tracks, a new cut) those change, although the judged detection still lies in the tracklet. So a question is
    # also closed when its tracklet - or, for a track's start, the track near its start - HOLDS a judged detection.
    cameras = {camera.camera: camera for camera in scene.cameras}

    def rows_of(keys) -> dict[int, np.ndarray]:
        found: dict[int, list[int]] = {}
        for key in keys:
            try:
                name, frame, det = parse_det_key(key)
                found.setdefault(cameras[name].index, []).append(cameras[name].detections.row(frame, det))
            except (KeyError, ValueError, IndexError):
                pass  # a policy key, or not a detection of this scene
        return {index: np.unique(np.asarray(rows, dtype=np.int64)) for index, rows in found.items()}

    judged = rows_of(resolved_keys if closed is None else closed["piece"])
    judged_starts = rows_of(resolved_keys if closed is None else closed["start"])

    def judged_in(camera_index: int, rows: np.ndarray) -> bool:
        return camera_index in judged and bool(np.isin(judged[camera_index], rows).any())

    def judged_at_start(label: int, t: int, reach: int = 80) -> bool:
        """A judged detection of this track within ``reach`` frames of its start (the images of the question are
        taken within 40 frames of it, and exchanged for a clearer view within another 40)."""
        for camera_index, rows in judged_starts.items():
            camera = scene.cameras[camera_index]
            if ((labels.label[camera_index][rows] == label) & (np.abs(camera.t[rows] - t) <= reach)).any():
                return True
        return False

    # Hypotheses per free atom: partners from ambiguous pairwise edges and from projection voting.
    atom_label = {}
    for atom, rows in enumerate(association.atom_rows):
        if len(rows):
            atom_label[atom] = int(labels.label[association.atom_camera[atom]][rows[0]])
    hypotheses: dict[int, dict[int, dict]] = {}
    for edge in association.solution.ambiguous:
        for atom, partner in ((edge["a"], edge["b"]), (edge["b"], edge["a"])):
            partner_label = atom_label.get(partner, -1)
            if partner_label in multi and atom_label.get(atom, -1) not in multi:
                hypotheses.setdefault(atom, {})[partner_label] = {
                    "evidence": "two-view geometry", "share_within_gate": round(edge["f2"], 2), "samples": edge["n"],
                    "why_open": edge["reason"]}
    for event in solved.log:
        for entry in event.get("atoms_ambiguous", []):
            for option in entry["options"]:
                if option["label"] in multi:
                    hypotheses.setdefault(entry["atom"], {})[option["label"]] = {
                        "evidence": "projected 3D pose", "frames_matching": option["matches"],
                        "frames_compared": option["comparable"], "why_open": entry.get("reason", "competing matches")}

    short = {camera.camera: 0 for camera in scene.cameras}
    # Where in each image do 3D-tracked people appear? A single-camera tracklet that stays in image
    # cells no 3D-tracked person ever enters (a doorway into another room, a mirror, a desk
    # behind glass) cannot be measured in 3D at all: these are grouped into one scope decision
    # per camera instead of one question per tracklet.
    grid_w, grid_h = 40, 30
    visited = []
    for camera in scene.cameras:
        mask = np.zeros((grid_h, grid_w), dtype=bool)
        lab = labels.label[camera.index]
        in_track = np.flatnonzero((lab >= 0) & np.isin(lab, list(multi)))
        if len(in_track):
            boxes = camera.detections.boxes[in_track]
            width = float(scene.workspace.dataset.cameras[camera.camera].width)
            height = float(scene.workspace.dataset.cameras[camera.camera].height)
            gx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2 / width * grid_w).astype(int), 0, grid_w - 1)
            gy = np.clip(((boxes[:, 1] + boxes[:, 3]) / 2 / height * grid_h).astype(int), 0, grid_h - 1)
            mask[gy, gx] = True
            grown = mask.copy()  # one cell of tolerance around visited cells
            grown[1:, :] |= mask[:-1, :]
            grown[:-1, :] |= mask[1:, :]
            grown[:, 1:] |= mask[:, :-1]
            grown[:, :-1] |= mask[:, 1:]
            mask = grown
        visited.append(mask)
    outside: dict[str, dict] = {}
    loose: dict[int, list[dict]] = {}
    for atom, rows in enumerate(association.atom_rows):
        camera_index = int(association.atom_camera[atom])
        camera = scene.cameras[camera_index]
        rows = rows[(labels.atom[camera_index][rows] == atom) & (camera.t[rows] >= 0)]
        if not len(rows) or atom_label.get(atom, -1) in assigned:
            continue
        if atom in held["atoms"]:
            continue  # a person already said who this is; what keeps the answer from being applied is asked instead
        if (labels.duplicate_of[camera_index][rows] >= 0).mean() > 0.5:
            continue  # a second detection of an already tracked person: nothing to ask
        # ``keys``: the detections the question is anchored on (its closure is recognised by them);
        # ``shown``: the clearer frames of the same tracklet a person is shown and answers about.
        keys = representative_keys(scene, camera_index, rows)
        subject_key = camera.detections.key(int(rows[0]))
        clear = clear_for(subject_key)
        shown = representative_keys(scene, camera_index, rows, clear=clear) if clear else keys
        if not keys:
            continue
        closed = bool(resolved_keys & (set(keys) | set(shown))) or judged_in(camera_index, rows)
        if closed:
            # Not asked about. It stays in the chain of tracklets below: an answer covers the whole chain.
            loose.setdefault(camera_index, []).append({
                "rows": rows, "keys": keys, "shown": shown, "t0": int(camera.t[rows[0]]), "t1": int(camera.t[rows[-1]]),
                "first_box": camera.detections.boxes[rows[0], :4], "last_box": camera.detections.boxes[rows[-1], :4],
                "closed": True})
            continue
        middle = int(camera.t[rows[len(rows) // 2]])
        # A person who a reviewer said this tracklet is NOT is no candidate any more.
        options = {label: info for label, info in hypotheses.get(atom, {}).items()
                   if not any((min(atom, other), max(atom, other)) in labels.forbidden for other in members.get(label, ()))}
        if options:
            candidates = [{"component": int(label), "identity": int(linked_track[label]), **info,
                           "keys": component_keys_at(scene, labels, label, middle, clear=clear)}
                          for label, info in sorted(options.items(), key=lambda kv: -kv[1].get("samples", kv[1].get("frames_matching", 0)))]
            candidates = merge_same_person([c for c in candidates if c["keys"]])
            held_back, candidates = max(0, len(candidates) - 4), candidates[:4]
            if candidates:
                unknowns["association"].append({
                    "subject": f"association:{subject_key}", "severity": float(len(rows)),
                    "detail": {"camera": camera.camera, "detections": int(len(rows)), "t": middle,
                               "span_t": [int(camera.t[rows[0]]), int(camera.t[rows[-1]])],
                               "reference_keys": shown, "candidates": candidates, "more_candidates": held_back,
                               "image_choice": "clear" if clear else "nearest",
                               "resolve_by": "a human picks which candidate is the same person, or none"}})
                continue
        if len(rows) >= MIN_TASK_DETECTIONS and f"policy:review_individually:{camera.camera}" not in resolved_keys:
            boxes = camera.detections.boxes[rows]
            size = scene.workspace.dataset.cameras[camera.camera]
            gx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2 / size.width * grid_w).astype(int), 0, grid_w - 1)
            gy = np.clip(((boxes[:, 1] + boxes[:, 3]) / 2 / size.height * grid_h).astype(int), 0, grid_h - 1)
            if visited[camera_index][gy, gx].mean() <= 0.1:
                group = outside.setdefault(camera.camera, {"pieces": 0, "detections": 0, "examples": []})
                group["pieces"] += 1
                group["detections"] += int(len(rows))
                group["examples"].append((int(len(rows)), keys[len(keys) // 2]))
                continue
        loose.setdefault(camera_index, []).append({
            "rows": rows, "keys": keys, "shown": shown, "t0": int(camera.t[rows[0]]), "t1": int(camera.t[rows[-1]]),
            "first_box": camera.detections.boxes[rows[0], :4], "last_box": camera.detections.boxes[rows[-1], :4]})
    # Consecutive single-camera tracklets of someone who stays in place (a tracker id change or a
    # cut, the box reappearing where it was within 5 s) are one question, not one per tracklet.
    for camera_index, tracklets in loose.items():
        camera = scene.cameras[camera_index]
        tracklets.sort(key=lambda tracklet: tracklet["t0"])
        chains: list[list[dict]] = []
        for tracklet in tracklets:
            for chain in chains:
                tail = chain[-1]
                if 0 <= tracklet["t0"] - tail["t1"] <= 50 and _iou(tail["last_box"], tracklet["first_box"]) >= 0.5:
                    chain.append(tracklet)
                    break
            else:
                chains.append([tracklet])
        for chain in chains:
            if any(tracklet.get("closed") for tracklet in chain):
                continue  # a person answered for one tracklet of the chain: the same person staying in place
            total = int(sum(len(tracklet["rows"]) for tracklet in chain))
            if total < MIN_TASK_DETECTIONS:
                short[camera.camera] += total
                continue
            largest = sorted(chain, key=lambda tracklet: -len(tracklet["rows"]))[:4]
            unknowns["unassigned"].append({
                "subject": f"unassigned:{camera.detections.key(int(chain[0]['rows'][0]))}", "severity": float(total),
                "detail": {"camera": camera.camera, "detections": total, "pieces": len(chain),
                           "t": int((chain[0]["t0"] + chain[-1]["t1"]) // 2), "span_t": [chain[0]["t0"], chain[-1]["t1"]],
                           "reference_keys": [tracklet["shown"][len(tracklet["shown"]) // 2] for tracklet in
                                              sorted(largest, key=lambda tracklet: tracklet["t0"])],
                           # one key per tracklet: an answer covers the whole chain
                           "member_keys": [tracklet["keys"][len(tracklet["keys"]) // 2] for tracklet in chain],
                           "why": "seen by one camera only, with no geometric hypothesis linking it to a tracked person",
                           "resolve_by": "a human says whether it is a person (single-view track) or a false detection"}})
    for camera_name, group in outside.items():
        if f"policy:outside_coverage:{camera_name}" in resolved_keys:
            continue
        examples = [key for _, key in sorted(group["examples"], reverse=True)[:4]]
        unknowns["unassigned"].append({
            "subject": f"unassigned:outside_coverage:{camera_name}", "severity": float(group["detections"]),
            "detail": {"camera": camera_name, "detections": group["detections"], "pieces": group["pieces"],
                       "policy_question": True, "policy": "outside_coverage", "reference_keys": examples,
                       "why": "people seen only by this camera, in a part of its image where nobody tracked in 3D "
                              "ever appears (for example through a doorway into another room): no second view "
                              "exists, so they cannot be measured in 3D",
                       "resolve_by": "one operator decision for the whole group: out of scope, keep as "
                                     "single-camera 2D tracks, or review piece by piece"}})
    for camera_name, count in short.items():
        if count and f"policy:short:{camera_name}" not in resolved_keys:
            unknowns["unassigned"].append({
                "subject": f"unassigned:short:{camera_name}", "severity": float(count),
                "detail": {"camera": camera_name, "detections": count, "policy_question": True,
                           "why": f"pieces shorter than {MIN_TASK_DETECTIONS / 10:.0f} s seen only by this camera; "
                                  "too short to ask about one by one",
                           "resolve_by": "an operator decision: leave them out of the tracks (undeterminable) or review a sample"}})

    # Identity links: components that start inside the recording without a predecessor.
    summaries = {s.label: s for s in solved.summaries if s is not None}
    linked_track_size: dict[int, int] = {}
    linked_track_span: dict[int, list[int]] = {}  # first and last sync index at which the linked track has a detection
    for summary in summaries.values():
        who = int(linked_track[summary.label])
        linked_track_size[who] = linked_track_size.get(who, 0) + summary.detections
        span = linked_track_span.setdefault(who, [summary.t_first, summary.t_last])
        span[0], span[1] = min(span[0], summary.t_first), max(span[1], summary.t_last)
    frame_linked_track = linked_track[solved.frames.label]
    frame_measured = np.isfinite(solved.frames.root[:, 0])
    tracks: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def track_of(who: int) -> tuple[np.ndarray, np.ndarray]:
        """Measured positions of a linked track: (sync indices, roots), one per instant."""
        if who not in tracks:
            rows = np.flatnonzero(frame_measured & (frame_linked_track == who))
            times, first = np.unique(solved.frames.t[rows], return_index=True)
            tracks[who] = (times, solved.frames.root[rows][first].astype(np.float64))
        return tracks[who]
    brief = {"count": 0, "detections": 0, "examples": []}
    # Links only the recovered positions make decidable, not applied (RECIPE["relink"]["apply"]): later component -> link
    proposed = {link["to"]: link for event in solved.log for link in event.get("links_proposed_after_recovery", [])}
    # A track a person already identified, whose join is held (it contradicts another answer or the measured
    # positions): the held join is the open matter (identity_conflict / answer_conflict), not "who is this?".
    answered_starts = set()
    for conflict in getattr(solved.links, "conflicts", []):
        pair = [x for x in (conflict["from"], conflict["to"]) if x in summaries]
        if len(pair) == 2:
            answered_starts.add(max(pair, key=lambda x: summaries[x].t_first))  # the later track was the one asked about
    for end in solved.links.open_ends:
        if end["end"] != "start":
            continue
        label = end["component"]
        if label in answered_starts:
            continue
        # ``anchor``: what the question is recognised by; ``keys``: what is shown and answered about.
        anchor = component_keys_at(scene, labels, label, end["t"] + 5, count=3, tolerance=40)
        if not anchor:
            continue
        clear = clear_for(anchor[0])
        keys = anchor
        if clear or avoid & set(anchor):
            keys = component_keys_at(scene, labels, label, end["t"] + 5, count=3, tolerance=40, avoid=avoid, clear=clear)
        if resolved_keys & (set(anchor) | set(keys)) or judged_at_start(label, int(end["t"])):
            continue
        size = linked_track_size.get(int(linked_track[label]), 0)
        if size < MIN_LINKED_TRACK_DETECTIONS and "policy:review_short_identities" not in resolved_keys:
            brief["count"] += 1
            brief["detections"] += size
            brief["examples"].append((size, anchor[0]))
            continue
        candidates = []
        # Likeliest first (motion, and appearance where both tracks have clear views); the four best are shown.
        for option in ranked.get(label) or end["candidates"]:
            if len(candidates) >= 4:
                break
            other = summaries.get(option["component"])
            if other is None:
                continue
            other_keys = component_keys_at(scene, labels, other.label, other.t_last - 5, count=3, tolerance=40,
                                           avoid=avoid, clear=clear)
            if other_keys:
                candidates.append({"component": int(other.label), "identity": int(linked_track[other.label]),
                                   "gap_s": option["gap_s"], "distance_m": option["distance_m"], "keys": other_keys,
                                   "tracked_t": linked_track_span.get(int(linked_track[other.label])),
                                   **{name: option[name] for name in ("score", "motion", "appearance", "similarity",
                                                                      "compared", "speed_mps", "clear_views", "place",
                                                                      "ordered_by", "place_general", "similarity_general")
                                      if name in option}})
        proposal = proposed.get(label)
        if proposal is not None and proposal["from"] in summaries:
            other = summaries[proposal["from"]]
            other_keys = component_keys_at(scene, labels, other.label, other.t_last - 5, count=3, tolerance=40,
                                           avoid=avoid, clear=clear)
            if other_keys:
                scored = next((option for option in ranked.get(label) or [] if option["component"] == other.label), {})
                candidates = [c for c in candidates if c["component"] != other.label]
                candidates.insert(0, {**{name: scored[name] for name in ("appearance", "similarity", "compared", "clear_views")
                                         if name in scored},
                                      "component": int(other.label), "identity": int(linked_track[other.label]),
                                      "gap_s": proposal["gap_s"], "distance_m": proposal["distance_m"],
                                      "keys": other_keys, "proposed_after_recovery": True,
                                      "rule": proposal["source"].split(":")[-1],
                                      "tracked_t": linked_track_span.get(int(linked_track[other.label]))})
            else:
                proposal = None
        candidates = candidates[:4]
        # A person whose track broke several times has several earlier tracks: more than one candidate can be
        # the same person. Two candidates measured at the same instants in different places cannot.
        cannot_both = []
        for i, first in enumerate(candidates):
            for second in candidates[i + 1:]:
                apart = measured_apart(track_of(first["identity"]), track_of(second["identity"]))
                if apart is not None:
                    cannot_both.append({"components": [first["component"], second["component"]], **apart})
        unknowns["identity_link"].append({
            "subject": f"identity_link:{anchor[0]}", "severity": float(summaries[label].detections),
            "detail": {"component": int(label), "identity": int(linked_track[label]), "t": int(end["t"]),
                       "image_choice": "clear" if clear else "nearest",
                       "reference_keys": keys, "candidates": candidates, "cannot_both": cannot_both,
                       "feasible_candidates": len(end["candidates"]),
                       "why": "this person appears inside the recording; "
                              + ("several earlier people could have reached this spot" if len(end["candidates"]) > 1
                                 else "one earlier person could have reached this spot but not within the automatic gate"
                                 if end["candidates"] else "nobody tracked earlier could have reached this spot")
                              + ("; with the positions recovered around both tracks, the first candidate is the only "
                                 "one that fits (gap and distance are measured from those positions) - proposed, not "
                                 "applied: such links have joined two people when the earlier person was still "
                                 "there, untracked" if proposal is not None else ""),
                       "proposed_after_recovery": proposal is not None,
                       "resolve_by": "a human picks the earlier person, or says it is someone not tracked before"}})

    # Human "same" answers the solver held: applied together they make one person of two tracks that are
    # measured apart at the same time. The question shows that moment, and the images that were judged.
    apart_humanly = set()
    for first, second in labels.forbidden:  # atoms a person said are different people
        if first in atom_label and second in atom_label:
            apart_humanly.add((min(atom_label[first], atom_label[second]), max(atom_label[first], atom_label[second])))

    def on_label(rows, label: int) -> list[str]:
        """Detection keys of the rows of a human answer that lie in one component."""
        return [scene.cameras[c].detections.key(int(r)) for c, r in rows if int(labels.label[c][r]) == label]

    unknowns["identity_conflict"] = []
    asked = set()
    for conflict in getattr(solved.links, "conflicts", []):
        if conflict.get("kind") == "different":
            # Held by a person's own "different" between the same two tracks: the two answers contradict each
            # other. Not asked as the original question again; listed as what it is.
            said = next(((on_label(a, conflict["from"]), on_label(b, conflict["to"])) for a, b in same
                         if on_label(a, conflict["from"]) and on_label(b, conflict["to"])), None) or \
                next(((on_label(b, conflict["from"]), on_label(a, conflict["to"])) for a, b in same
                      if on_label(b, conflict["from"]) and on_label(a, conflict["to"])), None)
            if said is not None and not resolved_keys & {said[0][0], said[1][0]}:
                subject = f"answer_conflict:{said[0][0]}|{said[1][0]}"
                if subject not in {item["subject"] for item in unknowns["answer_conflict"]}:
                    unknowns["answer_conflict"].append({
                        "subject": subject, "severity": 1.0,
                        "detail": {"conflict": "same_vs_different", "keys": [said[0][0], said[1][0]],
                                   "said_same_keys": [said[0], said[1]],
                                   "components": [int(conflict["from"]), int(conflict["to"])],
                                   "why": "a reviewer said these two tracks are one person, and a reviewer said "
                                          "detections of the same two tracks are different people. The "
                                          "'different' stands and the join is held: one of the tracks holds two "
                                          "people, or one answer is wrong",
                                   "resolve_by": "no question is built for this yet: look at the two tracks, or "
                                                 "correct one of the answers"}})
            continue
        x, y = conflict["x"], conflict["y"]
        if (min(x, y), max(x, y)) in asked:
            continue  # several held answers about the same two tracks: one question
        # The held answer: "these images (now on the side of track x) and those (track y's side) are one person".
        # After a solve the reference and the first candidate are usually ONE component, so the question is
        # built from the images that were judged, not from components.
        held = next(((on_label(a, conflict["from"]), on_label(b, conflict["to"])) for a, b in same
                     if on_label(a, conflict["from"]) and on_label(b, conflict["to"])), None)
        if held is None:
            continue
        reference_keys, judged_y = held
        involved = {conflict["from"], conflict["to"], x, y}
        if any((min(a, b), max(a, b)) in apart_humanly for a in involved for b in involved if a != b):
            continue  # already answered: a person said which of them it is not; the tracks have yet to be separated
        # Where the reviewer judged track x: the reference itself when it is part of x, else the images an
        # applied answer joined the reference to.
        judged_x = reference_keys if x == conflict["from"] else next(
            (side for a, b in same for side in (on_label(a, x), on_label(b, x)) if side), [])
        clear = clear_for(f"conflict:{reference_keys[0]}")
        at = {label: component_keys_at(scene, labels, label, conflict["t"], count=3, tolerance=40, clear=clear) for label in (x, y)}
        if not at[x] or not at[y] or resolved_keys & set(reference_keys):
            continue
        asked.add((min(x, y), max(x, y)))
        unknowns["identity_conflict"].append({
            "subject": f"identity_conflict:{reference_keys[0]}|{judged_y[0]}",
            "severity": float(summaries[x].detections + summaries[y].detections) if x in summaries and y in summaries else 1.0,
            "detail": {"t": int(conflict["t"]), "span_t": conflict["span_t"], "seconds": conflict["seconds"],
                       "distance_m": conflict["distance_m"], "reference_keys": reference_keys,
                       "said_same_keys": judged_y,
                       "candidates": [
                           {"component": int(x), "identity": int(linked_track[x]), "keys": at[x], "state": "joined",
                            "judged_keys": judged_x},
                           {"component": int(y), "identity": int(linked_track[y]), "keys": at[y], "state": "held",
                            "judged_keys": judged_y}],
                       "image_choice": "clear" if clear else "nearest",
                       "why": f"answers say people {int(linked_track[x])} and {int(linked_track[y])} are one person, but they are "
                              f"tracked at the same time for {conflict['seconds']} s, {conflict['distance_m']} m apart. "
                              "One person cannot be in two places: one of the two tracks shows somebody else at that "
                              "time, or both show this person and one of the positions is wrong. The join is held "
                              "until this is answered",
                       "resolve_by": "a human says which of the two shows the person at the moment they are apart"}})

    if brief["count"] and "policy:short_identities" not in resolved_keys:
        unknowns["identity_link"].append({
            "subject": "identity_link:short", "severity": float(brief["detections"]),
            "detail": {"policy": "short_identities", "tracks": brief["count"], "detections": brief["detections"],
                       "reference_keys": [key for _, key in sorted(brief["examples"], reverse=True)[:4]],
                       # one detection of every short track: which linked tracks this group question is about
                       "member_keys": [key for _, key in brief["examples"]],
                       "why": f"{brief['count']} short 3D tracks (under {MIN_LINKED_TRACK_DETECTIONS} detections each) start "
                              "inside the recording without a unique continuation; each is a correct but brief track "
                              "whose person is not established",
                       "resolve_by": "one operator decision: leave them as separate short tracks, or review each"}})

    # Two components measured at the same place that share a camera at the same time: duplicate poses.
    seen = set()
    for event in solved.log:
        for refused in event.get("merge_refused", []):
            if refused.get("reason") != "same_camera_overlap":
                continue
            a, b = sorted((refused["a"], refused["b"]))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            t = summaries[a].t_first if a in summaries else 0
            for camera in scene.cameras:
                rows_a = np.flatnonzero(labels.label[camera.index] == a)
                rows_b = np.flatnonzero(labels.label[camera.index] == b)
                shared = np.intersect1d(camera.t[rows_a], camera.t[rows_b])
                shared = shared[shared >= 0]
                if not len(shared):
                    continue
                t = int(shared[len(shared) // 2])
                key_a = camera.detections.key(int(rows_a[camera.t[rows_a] == t][0]))
                key_b = camera.detections.key(int(rows_b[camera.t[rows_b] == t][0]))
                if resolved_keys & {key_a, key_b}:
                    break
                keys, components = ownership_order([key_a, key_b], [int(a), int(b)])
                subject = f"pose_ownership:{keys[0]}|{keys[1]}"
                if any(held["subject"] == subject for held in unknowns["pose_ownership"]):
                    break  # the same two poses, already asked (from a held answer)
                unknowns["pose_ownership"].append({
                    "subject": subject, "severity": float(len(shared)),
                    "detail": {"camera": camera.camera, "t": t, "keys": keys,
                               "components": components, "frames_shared": int(len(shared)),
                               "median_distance_in": refused["median_in"],
                               "why": "two tracked people are measured at the same place while one camera shows two poses",
                               "resolve_by": "a human says whether the two poses are one person (duplicate) or two"}})
                break
    return unknowns


def save_solution(context: Context, solved: Solved, notes: dict | None = None) -> dict[str, str]:
    scene = solved.scene
    directory = context.workspace.round_dir(context.round)
    arrays = {"cameras": np.array([c.camera for c in scene.cameras]), "component_identity": solved.linked_track_of_label}
    multi = multi_camera(scene, solved.labels)
    carries = identified(scene, solved)  # 3D tracks, and single-camera tracklets a person assigned to one
    for camera in scene.cameras:
        component = solved.labels.label[camera.index]
        linked_track = np.where((component >= 0) & carries[np.clip(component, 0, None)],
                            solved.linked_track_of_label[np.clip(component, 0, None)], -1).astype(np.int32)
        arrays[f"component_{camera.camera}"] = component
        arrays[f"identity_{camera.camera}"] = linked_track
        arrays[f"source_{camera.camera}"] = solved.labels.source[camera.index]
        arrays[f"atom_{camera.camera}"] = solved.labels.atom[camera.index]  # tracklet per row, -1 if none
        duplicate = solved.labels.duplicate_of[camera.index]
        arrays[f"duplicate_of_{camera.camera}"] = np.where(  # linked track this row is a second detection of
            duplicate >= 0, solved.linked_track_of_label[np.clip(duplicate, 0, None)], -1).astype(np.int32)
    np.savez_compressed(directory / "solution.npz", **arrays)
    frames = solved.frames
    keep = multi[frames.label]
    np.savez_compressed(
        directory / "tracks3d.npz", component=frames.label[keep], identity=solved.linked_track_of_label[frames.label[keep]],
        t=frames.t[keep], rows=frames.rows[keep], xyz=frames.xyz[keep], used=frames.used[keep],
        residual=frames.residual[keep], root=frames.root[keep], aligned_time=scene.aligned_time,
        native=scene.native, cameras=np.array([c.camera for c in scene.cameras]))
    log = {"events": solved.log, "links": solved.links.accepted, "timings": solved.timings,
           "switch_events": solved.association.switch_events,
           "accepted_edges": len(solved.association.solution.accepted), **(notes or {})}
    (directory / "solve.json").write_text(json.dumps(log, indent=1, default=int), encoding="utf-8")
    root = context.workspace.root
    return {name: str((directory / name).relative_to(root)) for name in ("solution.npz", "tracks3d.npz", "solve.json")}


def head_measure(context: Context, solved: Solved, unknowns: dict[str, list[dict]], constraints: Constraints) -> dict | None:
    """The head of this solution (``solve/head.py``): every unknown gets its head detections at stake and its
    class, and the round's ``solve.json`` gets how far the head is settled and how many people the linked tracks
    could be. It selects and orders questions and changes no label, so a failure here never fails the solve:
    the tasks stage then asks as it did before the measure existed."""
    from ..solve import head as head_module

    try:
        frames = solved.frames
        keep = multi_camera(solved.scene, solved.labels)[frames.label]
        tracks = (solved.linked_track_of_label[frames.label[keep]], frames.t[keep], frames.root[keep])
        result = head_module.measure(head_module.View.from_solved(solved), unknowns, tracks, constraints.different, RECIPE)
    except Exception as exc:
        context.log(f"head measure unavailable ({type(exc).__name__}: {exc}); questions are asked without it", level="warning")
        return None
    path = context.workspace.round_dir(context.round) / "solve.json"
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
        log["head"] = result
        path.write_text(json.dumps(log, indent=1, default=int), encoding="utf-8")
    except (OSError, ValueError) as exc:
        context.log(f"could not add the head measure to solve.json ({exc})", level="warning")
    people = result["people"]
    context.log(f"head: {result['head']} of {result['detections']} detections are clear views seen by 2+ cameras; "
                f"{result['settled_share']:.1%} of them in settled identities, {result['open_head_share']:.1%} in identities "
                f"with an open head question ({result['open_head_unknowns']} head questions open); "
                f"people: {people['lower']} to {people['upper']}")
    return result


def build_cluster_index(context: Context, scene: Scene, constraints: Constraints) -> dict | None:
    """The tracks of this solution for the "build a person" screens (``solve/cluster_index.py``): which have clear
    crops, their embeddings by the recording's own model, who coexists. It selects what a reviewer is shown and
    changes no label, so a failure here never fails the solve: the screens are then not offered this round."""
    if not RECIPE["cluster"].get("enabled"):
        return None
    try:
        from ..reid_finetune import sample
        from ..solve import cluster_index

        index = cluster_index.build(context.workspace, scene, context.workspace.round_dir(context.round),
                                    exclude=sample.untrusted_rows(constraints), bad_pose=constraints.bad_pose,
                                    log=context.log)
    except Exception as exc:
        context.log(f"cluster index not built ({type(exc).__name__}: {exc}); no 'build a person' screens this round",
                    level="warning")
        return None
    if index is None:
        return None
    return {"tracks": int(len(index)), "crops": int(len(index.crop_row)), "head_detections": int(index.head.sum())}


def run(context: Context) -> StageResult:
    workspace = context.workspace
    scene = load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"])
    constraints, info = load_constraints(context, scene)
    evidence = workspace.path("evidence", "autofit", "labels.npz")
    if evidence.is_file():
        constraints.external = autofit_evidence(scene, evidence, workspace.path("evidence", "autofit", "reverse", "labels.npz")
                                                if RECIPE["autofit_replay"].get("backward") else None)
        info["used"]["autofit_tracks"] = int(sum(len(np.unique(e[e >= 0])) for e in constraints.external))
        info["used"]["autofit_passes"] = 2 if RECIPE["autofit_replay"].get("backward") and workspace.path(
            "evidence", "autofit", "reverse", "labels.npz").is_file() else 1
        context.log(f"using Autofit raw tracks as independent evidence ({info['used']['autofit_tracks']} track ids "
                    f"from {info['used']['autofit_passes']} pass(es))")
    else:
        context.log("no Autofit evidence: geometry-only solve (expect many more questions)", level="warning")
    # Evidence at every sync frame up to about an hour (the golden bench was scored that way);
    # only longer recordings subsample to 5 Hz to bound memory.
    long_recording = scene.T > 40000
    step = 2 if long_recording else 1
    from ..solve import alignment_check

    apply_image_answers(scene, constraints)
    units, unit_stats = unit_scene(scene, RECIPE, constraints)
    key = association_key(context, step)
    state = load_state(context, key)
    if state is None:
        associated = associate_and_refine(units, RECIPE, constraints, step=step, log=context.log, unit_stats=unit_stats)
        # Alignment: the generator's "stale" spans are replaced by a direct geometric check.
        checked = alignment_check.verify(scene, RECIPE)
        save_state(context, key, associated, checked)
    else:
        associated, checked = state
        context.log("detections, calibration, alignment and constraints are unchanged since the last solve: "
                    "its association is reused; identity, the swap check and the open questions are decided again")
    recovered = recovered_positions(context, units, associated)
    solved = identify(units, associated, RECIPE, constraints, recovered=recovered, log=context.log)
    identity_event = next(event for event in reversed(solved.log) if event.get("step") == "identity")
    after_recovery = identity_event.get("links_after_recovery", [])
    proposed_links = identity_event.get("links_proposed_after_recovery", [])
    outputs = save_solution(context, solved, {
        "association_reused": state is not None,
        "recovered": {"positions_sha256": recovered["positions_sha256"], "count": recovered["count"]} if recovered else None})
    from ..tasks.carry import flagged_unsure

    embed_links, link_recipe = link_appearance(context, scene, constraints.bad_pose)
    ranked = rank_link_candidates(solved, embed_links, context.log, link_recipe)
    note_both_orders(context, scene, solved, ranked, link_recipe)
    answered = context.db.tasks(status="answered") + context.db.tasks(status="applied")
    unknowns = extract_unknowns(solved, info["resolved_keys"], ranked=ranked, avoid=flagged_unsure(answered),
                                same=constraints.same, closed=info["closed"])
    unknowns.update(human_unknowns(solved, constraints))
    unknowns["answer_conflict"] = answer_conflicts(context.db.constraints(), scene, solved, unknowns.get("answer_conflict", []))
    (workspace.round_dir(context.round) / "alignment_check.json").write_text(json.dumps(checked, indent=1), encoding="utf-8")
    unknowns["alignment"] = []
    decided = {c["a"][0] for c in context.db.constraints("alignment") if c["a"]}
    for camera in scene.cameras:
        entries = checked.get(camera.camera)
        if entries is None:
            if camera.camera not in decided:
                unknowns["alignment"].append({
                    "subject": f"alignment:{camera.camera}", "severity": float(camera.detections.frame_count),
                    "detail": {"camera": camera.camera, "reasons": ["no resolved time offset: the camera has no "
                                                                     "frames on the common timeline"],
                               "explanation": f"{camera.camera} could not be tied to the other cameras in time, so "
                                              "none of its detections take part in 3D."}})
            continue
        for entry in entries:
            if entry["verdict"] == "disagrees" and camera.camera not in decided:
                start, end = entry["t"]
                shift = f"{entry['best_lag']} frame(s)" if entry.get("peak_inside_scan", True) else \
                    f"{entry['best_lag']} frame(s) or more (the edge of the scan)"
                boundaries = _file_boundaries(scene, camera)
                near = [name for sync, name in boundaries if sync <= end]
                hint = (f" The camera's file {near[-1]} starts at or before this block; a shift that begins at a file "
                        "boundary is a gap or overlap between the two files.") if near else ""
                unknowns["alignment"].append({
                    "subject": f"alignment:{camera.camera}:{start}-{end}", "severity": float(end - start),
                    "detail": {"camera": camera.camera, "block_sync_frames": entry["t"], "best_lag_frames": entry["best_lag"],
                               "agreeing_pairs_by_lag": entry["counts"], "lags": entry.get("lags"),
                               "shift_measured": bool(entry.get("peak_inside_scan", True)),
                               "file_boundaries_sync": [[sync, name] for sync, name in boundaries],
                               "reasons": [f"cross-camera geometry agrees best when this camera is shifted by {shift}"],
                               "explanation": f"Between {start / 10:.0f} s and {end / 10:.0f} s, {camera.camera}'s "
                                              f"detections line up with the other cameras better at a shift of "
                                              f"{shift} than at the estimated offset.{hint}"}})
    verdicts = [e["verdict"] for entries in checked.values() for e in entries]
    alignment_summary = {v: verdicts.count(v) for v in set(verdicts)}
    context.log(f"alignment check by geometry: {alignment_summary}")
    # Identity swaps: every moment two tracks could have exchanged people, tested with cues that do
    # not come from the 3D tracker. ``scene`` still has the 2D tracker's own raw tracklets (the solver
    # works on a copy cut at Autofit id changes).
    swaps = swap_unknowns(context, scene, solved, constraints, info["resolved_keys"], recovered)
    unknowns["identity_swap"] = swaps["unknowns"]
    context.log(f"swap check: {swaps['summary']}")
    # Did the answers take effect? (The discrepancy measures of the round; listed in solve.json.)
    try:
        check = answer_check(context.db, scene, solved, unknowns)
    except Exception as exc:  # a measure of the round: reported, never a reason to lose the solve
        context.log(f"the check of the answers failed ({type(exc).__name__}: {exc})", level="error")
        empty = {"count": 0, "answers": 0, "by_kind": {}, "items": []}
        check = {"still_open": dict(empty), "left_open": dict(empty), "error": f"{type(exc).__name__}: {exc}",
                 "constraints": {"checked": 0, "violated": 0, "by_kind": {}, "items": []}}
    log_path = workspace.round_dir(context.round) / "solve.json"
    log = json.loads(log_path.read_text(encoding="utf-8"))
    log["answer_check"] = check
    log_path.write_text(json.dumps(log, indent=1, default=int), encoding="utf-8")
    still, left, broken = check["still_open"], check["left_open"], check["constraints"]
    context.log(f"answers: {still['count']} applied answers did not close their question {still['by_kind'] or ''}; "
                f"{left['count']} questions are open because the answer left them open {left['by_kind'] or ''}; "
                f"{broken['violated']} of {broken['checked']} human constraints are not honoured by the solution "
                f"{broken['by_kind'] or ''}", level="warning" if still["count"] or broken["violated"] else "info")
    for entry in still["items"][:40]:
        context.log(f"still open after its answer: task {entry['task']} ({entry['type']}), {entry['subject']}: {entry['why']}",
                    level="warning")
    head = head_measure(context, solved, unknowns, constraints)
    coverage = coverage_metrics(solved)
    metrics = {"coverage": coverage, "head": head, "cluster_index": build_cluster_index(context, scene, constraints),
               "constraints_used": info["used"], "alignment_check": alignment_summary,
               "answer_check": {"answers_still_open": still["count"], "still_open_by_kind": still["by_kind"],
                                "left_open_by_the_answer": left["count"], "constraints_checked": broken["checked"],
                                "constraints_violated": broken["violated"], "violated_by_kind": broken["by_kind"]},
               "swap_check": swaps["summary"], "association_reused": state is not None,
               "identity_after_recovery": {
                   "recovered_positions_used": identity_event.get("recovered_positions_used", 0),
                   "links": len(after_recovery), "links_proposed": len(proposed_links),
                   "open_ends": [identity_event.get("open_ends_on_measured_positions", identity_event["open_ends"]),
                                 identity_event["open_ends"]]},
               "refinement": [{k: v for k, v in e.items() if not isinstance(v, list)} for e in solved.log],
               "timings_s": {k: round(v, 1) for k, v in solved.timings.items()},
               "open_unknowns": {kind: len(items) for kind, items in unknowns.items()}}
    message = (f"{coverage['identities']} identities, {coverage['share_detections_in_3d_tracks']:.0%} of detections "
               f"in 3D tracks, {coverage['person_frames_with_3d_root']} person-frames with 3D")
    if state is not None:
        message += "; association reused, identity decided again"
    if recovered and RECIPE["relink"].get("apply"):
        message += f"; {len(after_recovery)} tracks linked through recovered positions"
    elif recovered:
        message += f"; {len(proposed_links)} links proposed for review through recovered positions"
    if still["count"] or broken["violated"]:
        message += (f"; {still['count']} answered questions still open, {broken['violated']} human constraints not "
                    "honoured (solve.json: answer_check)")
    return StageResult(metrics=metrics, message=message, outputs=outputs,
                       inputs={"constraints": info["used"], "evidence_step": 2 if long_recording else 1},
                       unknowns=unknowns)
