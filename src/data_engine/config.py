"""Engine configuration: sibling repositories, interpreters, models and the frozen recipe.

Everything that can change a label lives in ``RECIPE`` and is hashed into each stage's
run manifest; changing a value therefore invalidates the stages that consumed it instead
of silently altering already-produced labels.

Site paths (repositories, interpreters, weights, data root) come from defaults that can be
overridden with ``engine.local.json`` next to the repository root or ``$DATA_ENGINE_CONFIG``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_ROOT = REPO_ROOT.parent


def _venv_python(repo: Path) -> Path:
    windows = repo / ".venv" / "Scripts" / "python.exe"
    return windows if windows.exists() else repo / ".venv" / "bin" / "python"


SITE_DEFAULTS: dict[str, Any] = {
    # How much of the machine the engine's heavy passes take. None of these changes a result - only how soon it
    # is there and how much memory is held meanwhile (measured in the retired engine, 2026-11-23).
    #   decoders          threads that decode video side by side (recovery, re-id crops); each holds one 9.4 MB
    #                     frame of a 2048x1536 recording, plus 16 to 64 queued items
    #   accept_processes  processes that judge the recovery's cases side by side (about 0.2 GB each); 1 = none
    #   recover_frames    frames the recovery's worker gathers on the GPU before the pose model runs (9.4 MB each)
    #   cut_processes     processes that decode and cut crops for the pass that embeds every detection
    #                     (reid_finetune/dense.py; about 0.2 GB each)
    #   decode            "cpu" or "gpu": where the detect and recover workers decode video. "gpu" is NVDEC into GPU
    #                     memory (video_gpu.py) - the same frames, value for value; a recording with a damaged
    #                     picture is read on the CPU from there on, and an interpreter without PyNvVideoCodec
    #                     decodes on the CPU. gpu_decoders: decoder sessions of the recovery (about 0.2 GB of GPU each)
    "throughput": {"decoders": 12, "accept_processes": 6, "recover_frames": 32, "cut_processes": 8,
                   "decode": "cpu", "gpu_decoders": 4},
    # Where per-dataset workspaces live (state database, detections, manifests, task media).
    "data_root": r"C:\data_engine_data",
    "repos": {
        "data_management": str(GIT_ROOT / "data_management"),
        # the adopted policy and post-filter, in this repository (adopted_cvat/README.md), not a checkout
        "cvat_labeling": str(REPO_ROOT / "src" / "data_engine" / "adopted_cvat"),
        "autofit": str(GIT_ROOT / "Autofit"),
        "fast_reid": str(GIT_ROOT / "fast-reid"),  # optional: appearance cue of the swap check
    },
    # Stage workers may need another repository's environment (TensorRT engines, Autofit).
    "interpreters": {
        "engine": str(_venv_python(REPO_ROOT)),
        "data_management": str(_venv_python(GIT_ROOT / "data_management")),
        "autofit": str(_venv_python(GIT_ROOT / "Autofit")),
    },
    # No data path of data_management here (2026-12-02, owner: "getting our paths via the data_management APIs"):
    # recordings, calibrations, alignments and labels are reached through data_management's interpreter
    # (interpreters.data_management above; de2.dm_adapter): its dataset_api finds the videos, its calibration_store
    # resolves a dataset's calibration version. The old recordings-root and calibration-file entries are gone.
    # Publishing into data_management's real store (de2.publish): true only once the data_management containers run
    # code that reads the export's format (three_d_tracks v3, identities); set in engine.local.json.
    "publish_real_store_cleared": False,
    "models": {
        # The pose refiner of datasets that have no detections yet. A workspace keeps the model its detections were
        # made with (pose_model.py); one from before that record reads with vitpose_onnx_legacy.
        # ViTPose+-H fine-tuned on curated v8 since 2026-11-23 (owner: "Let's use the larger model (huge). Machine
        # time is much less expensive than people time."; REDESIGN 19.2).
        # Since 2026-11-25 the face-fixed release (owner approved): the first release left the five head joints
        # unsupervised (73-80% of them outside the box); this one keeps body PCK level and puts the face back
        # (0.3-1.4% outside the box), trained with face targets from the pretrained ViTPose+-H.
        # Since 2026-11-26 its v2 (owner approved): v1 left faces the teacher could not see unsupervised, so on small
        # boxes it put a confident face at the crop edge (often another person's head); v2 supervises every face
        # channel at the teacher's confidence (empty outside the crop) and does not distill teacher faces far from the
        # labelled head (the release's manifest, face_metrics_note).
        # Since 2026-12-06 the curated v10 + COCO release (owner: "If it's better, we'll promote it"; "Yes, release."):
        # the same recipe and face2 adaptation (CVAT people only) on curated_v10_al, with COCO train2017 as 60% of
        # each epoch's people. Ties v8-face2 on our splits (PCK@.10 within 0.1 point, 0.06 px better on test) and
        # keeps COCO val2017 OKS accuracy at 0.831 where v8-face2 had fallen to 0.803 (pretrained 0.840).
        "vitpose_onnx": r"C:\data_engine_data\_models\vitpose\vitpose-plus-huge-curated-v10-coco40-5bc6a74f6739\model.onnx",
        "vitpose_onnx_legacy": str(GIT_ROOT / "data_management" / "models" / "vitpose-curated-v6.onnx"),
        # The person detector (detector.py, stages/detect.py) of every workspace since 2026-11-24 (owner: "Let's
        # officially switch detections over to rf-detr 2xl w/ native resolution and vitpose-h"; "everything is
        # rf-detr"; REDESIGN 19.2): person boxes by the fine-tuned 2xlarge checkpoint on
        # the frame's centred 2040x1520 crop (interpreter with ``rfdetr``), then ViTPose inside them. ``floor``:
        # candidates kept in the raw store (below every score threshold of RECIPE["detector_scores"]). ``onnx``: the
        # same weights exported at batch 8 for the crop; when the file exists the stage runs both models in one pass
        # through TensorRT (workers/detect_rfdetr_trt.py, data_management's interpreter), otherwise the two PyTorch /
        # TensorRT phases. Either path resumes the other's shards.
        "rfdetr": {"checkpoint": r"C:\data_engine_data\_models\rfdetr\rfdetr-2xl-native-curated-v8-3492fe6f75d9\checkpoint.pth",
                   "onnx": r"C:\data_engine_data\_models\rfdetr\rfdetr-2xl-native-curated-v8-3492fe6f75d9\model_b8_1520x2040.onnx",
                   "size": "2xlarge", "resolution": 1520, "floor": 0.15,
                   "interpreter": r"C:\data_engine_data\_envs\rfdetr\Scripts\python.exe"},
        "yolo_pt": str(GIT_ROOT / "cvat_labeling" / "finetuning" / "runs" / "curated_v7_al" / "weights" / "best.pt"),
        "reid_fastreid": str(GIT_ROOT / "fast-reid" / "pretrained_download" / "msmt_sbs_R50.pth"),
        # Ray-net weights for Autofit's native (C++) tracker: `native/tools/export_raynet_weights.py --output ...`
        # run from the Autofit repository. Missing or stale weights make the stage use the Python tracker.
        "autofit_raynet_native": r"C:\data_engine_data\_models\autofit\camera_ray_net.afw",
        "vitpose_hf": r"C:\cvat_labeling_data\20250505071549\pilot\vitpose_curated_v6_20261101\training\best",
    },
    "cvat": {
        "url": "http://localhost:8080",
        "account_file": r"C:\cvat_labeling_data\20250505071549\cvat_admin_credentials.json",
    },
}

# The frozen machine recipe. Values adopted on the golden recording are cited; values that
# are new in the engine are marked NEW and are provisional until validated.
RECIPE: dict[str, Any] = {
    "detect": {
        # cvat_labeling prelabel_policy single-view-v6: YOLO conf .1 / NMS .7, ViTPose per box.
        # The TensorRT path keeps candidates >= .15; the post-filter floor (.2) is above both.
        "imgsz": 1280, "candidate_floor": 0.15, "nms_iou": 0.7,
    },
    # RF-DETR's own score thresholds, replacing the YOLO-scale values of these sections (which stay equal to
    # cvat_labeling/prelabel_policy.json) wherever the engine uses them (detector.py). EMPTY since 2026-11-24 (owner,
    # on the golden comparison): RF-DETR runs with the YOLO-scale values. The values matched by false positives per
    # validation image (post-filter 0.392; BoT-SORT .428/.318/.703; Autofit .595/.318/.788) gave fewer fragments and
    # questions without human answers, but with the reference's linked tracks as answers they mixed people (golden
    # @refix: purity 99.90% -> 97.96%, wrong cross-camera pairs 201 -> 1,426); REDESIGN 19.2.
    # An empty section is not an input of any stage (engine.EMPTY_MEANS_ABSENT).
    "detector_scores": {},
    "postfilter": {
        # Adopted 2026-11-09 (detection_postprocess.keep_indices).
        "score_floor": 0.2, "pair_iou": 0.3, "pair_containment": 0.6,
        "min_common_joints": 6, "joint_peak": 0.3, "pose_tau": 0.06,
    },
    "tracklets": {
        # Adopted 2026-11-10 association runtime (10 fps BoT-SORT).
        "track_high_thresh": 0.25, "track_low_thresh": 0.1, "new_track_thresh": 0.6,
        "match_thresh": 0.95, "track_buffer": 1800, "fuse_score": True,
        "gmc_method": "none", "proximity_thresh": 0.5, "appearance_thresh": 0.8,
        "with_reid": False, "frame_rate": 10,
        # NEW: raw tracklets are deliberately over-split at risk events; links re-join them.
        "split_gap_frames": 10, "split_jump_heights": 0.75,
        # NEW: a dropout of up to 5 s is bridged when the box reappears in place (IoU >= .5)
        # and no other detection overlaps the old box (competitor clearance).
        "bridge_gap_frames": 50, "bridge_iou": 0.5, "bridge_competitor_iou": 0.3,
        # NEW 2026-11-25 (owner: boxes with no pose in the review crops were false positives): a detection is tracked
        # only with at least min_pose_joints joints at ViTPose peak >= postfilter.joint_peak. On felix, of 1.81 M
        # tracked detections 798 had at most one such joint - in a sample of 24, 18 were equipment (the orange ring
        # and plate stack, the gymnastics rings) and the rest a hand or a foot, which 3D cannot use. The 2-3 joint
        # band (1,491) is about half people mostly hidden and is kept. Below the gate a detection stays in the raw
        # store (tracklet -1), as filtered ones do. 0: no gate.
        "min_pose_joints": 2,
    },
    "geometry": {
        # identity_triangulation contract (06): peak >= .3, >=2 views, ray angle >= 8 deg,
        # reprojection <= 12 px at 1280x960; physical veto floor -30 in.
        "joint_peak": 0.3, "min_views": 2, "min_ray_angle_deg": 8.0,
        "max_reprojection_px": 12.0, "floor_veto_in": -30.0,
        "root_z_range_in": [15.0, 55.0],
        # NEW: bodies triangulated above the cameras or far outside their footprint are implausible.
        "room_margin_in": 150.0,
    },
    "association": {
        # Golden gates (03): geometry-only link >=10 shared observations, p80 <= 5 px /
        # .025 box height, runner-up margin >= .05. NEW: evidence is accumulated per pair.
        "min_shared_frames": 10, "accept_p80_px": 5.0, "accept_p80_rel": 0.025,
        "review_p80_px": 10.0, "review_p80_rel": 0.05, "margin": 0.05, "margin_f2": 0.25,
        # NEW 2026-11-22 (solve/pipeline.one_pose_test, measured in the retired engine's experiments, git history before the prune): a person's "same" joins two groups
        # of tracklets although one camera shows both at some instants, when at every such instant the two
        # detections show one pose - the detector reported the person twice while the single-camera tracker
        # handed over from one box to the other. The measure and both numbers are those publication uses for
        # two readings of one pose (workers/publish_dm.same_pose): median distance of the body joints both
        # detections found, as a share of the (smaller) box height. Golden: of 15,326 pairs of two different
        # people with overlapping boxes in one frame none is within 10% (closest 11%; measured in the retired engine's experiments,
        # git history before the prune). Felix, round 19: of the 33 overlaps behind held answers, 1 to 8 frames long, 5 are
        # within 5% at every frame, 15 within 10%, 26 within 20% - the others are joined by the identity
        # step only (the tracklet carries the linked track, stages/solve.identified). Machine links are not
        # affected: for them one camera at one instant is still one person.
        "double_detection": {"pose_tolerance": 0.05, "min_joints": 4},
    },
    "refine": {
        # NEW, adopted 2026-11-18 on the golden bench (the retired engine's decision log, git history before the prune).
        # A tracked person's measured pose is compared with single-camera tracklets up to 1 s away
        # (a stationary person who drops to one view); tracker hand-offs at one spot are merged.
        "temporal_reach_frames": 10, "merge_handoffs": True,
        # NEW 2026-11-19: a hand-off that position alone does not single out (a crowd, or someone
        # walking) is merged when single-camera raw tracklets in at least this many cameras continue
        # from the ending track into the starting one and into no other candidate.
        "handoff_tracklets": 2,
    },
    "temporal": {
        # Golden review filter: endpoint distance <= 12 m/s * elapsed + 0.5 m.
        "max_speed_mps": 12.0, "slack_m": 0.5,
        # NEW: automatic links need a unique continuation within a short gap and tight radius;
        # candidates offered for human review are searched up to candidate_gap_s.
        "auto_gap_s": 5.0, "auto_speed_mps": 2.0, "auto_radius_m": 0.75, "candidate_gap_s": 120.0,
        # NEW 2026-11-19: an automatic link never spans more than this, however long the gap. The radius
        # above grows to 10 m over 5 s; golden only exercised it up to 1.39 m (10 links, all right). On
        # the felix hour 18 of 115 links spanned more than 2 m, and of the 7 viewed beyond 3.5 m six join
        # two different people: the earlier person was still there, no longer tracked, and the only track
        # born within the radius was somebody else's (measured in the retired engine's experiments, git history before the prune).
        # Farther candidates still count as competitors; they are just never accepted automatically.
        "auto_max_distance_m": 1.5,
        # NEW, adopted 2026-11-18 on the golden bench: someone measured again at the same spot
        # (within 0.4 m) up to 60 s later is the same person if nobody else was measured within
        # 1 m of the spot in between and no other track starts or ends there.
        "same_spot_gap_s": 60.0, "same_spot_radius_m": 0.4, "same_spot_clear_m": 1.0,
        # Two tracks are "measured apart" - two people - when they have positions at apart_min_common common
        # instants or more and the median distance between them exceeds apart_m. NEW 2026-11-21: a human
        # "same" that would put two such tracks into one linked track is held, not applied, and asked about
        # (identity_conflict). Before, the task screen refused the answer and the solver had no check.
        "apart_min_common": 5, "apart_m": 0.5,
    },
    "swap_check": {
        # NEW 2026-11-18 (solve/swap_check.py, measured in the retired engine's experiments, git history before the prune): did two tracks exchange people?
        # Pairs ever within radius_m are examined step by step. A step is unambiguous when
        # exchanging the labels would cost margin_m more movement than keeping them (more per
        # second without a common measurement); it is an "exchange" when keeping them costs
        # exchange_m more. Steps in between are crossings, merged over merge_frames.
        "radius_m": 1.0, "median_frames": 5, "margin_m": 0.3, "margin_per_second_m": 0.5, "exchange_m": 0.3,
        "step_gap_frames": 10, "max_gap_frames": 100, "merge_frames": 20, "window_frames": 100,
        # Two linked tracks whose common median distance is below duplicate_m are one person tracked
        # twice; a track ending within ending_radius_m of a continuing one is checked one-sided.
        # The survivor must have been measured established_frames in the window before the ending.
        "duplicate_m": 0.3, "ending_radius_m": 0.5, "established_frames": 30,
        # "use_recovered": True would add the coverage recovery's positions to the measured ones. Evaluated
        # 2026-11-19 on the felix hour and left off (key absent = off): 19 crossings stop being ambiguous by
        # continuity, but they were already verified by the cues, and the open questions go 38 -> 42
        # (measured in the retired engine's experiments, git history before the prune).
        # A cue says "swap" above flag, "stay" below stay. Units: heading m/s, body within-person
        # sigma, appearance cosine. Body and appearance were fitted on the golden recording
        # (flag = 98th percentile of untouched encounters, stay = 2nd percentile of injected
        # swaps); heading is a round number. All provisional.
        "flag": {"heading": 0.6, "body": 0.038, "appearance": -0.089},
        "stay": {"heading": -0.6, "body": -0.505, "appearance": 0.043},
        "tracklet_contradictions": 1, "tracklet_agreements": 2,
    },
    "autofit_refresh": {
        # NEW 2026-11-19 (autofit_refresh.py, measured in the retired engine's experiments, git history before the prune): recovered poses that are
        # not a detection of the raw store are given to Autofit as detections (no linked tracks), then the
        # round takes a lap: Autofit -> solve -> recover. Golden: 2,240 such poses (0.7% of Autofit's
        # input) took its track ids per labelled person from 45 to 39 and the solve from 31 to 27
        # linked tracks with fewer impure observations (84 -> 50). A lap costs about a round, so it runs
        # only with enough new detections, and again only while laps keep removing linked tracks.
        # min_new_share 0.001 -> 0.005 (2026-11-19, felix): laps with 0.7% (golden) and 5.9% (felix) of
        # Autofit's input removed 12% and 15% of the linked tracks; a second felix lap with 0.28% (4,172
        # detections) cost 66 min and changed nothing in its favour (270 -> 279 linked tracks, positions
        # +0.1%). Three laps are all the evidence for this threshold.
        "enabled": True, "min_new_detections": 500, "min_new_share": 0.005, "max_laps_per_round": 2,
        "min_gain": 0.02,
    },
    "relink": {
        # NEW 2026-11-19 (stages/recover.py, measured in the retired engine's experiments, git history before the prune): the recovery moves
        # where and when a track is first and last known. When that makes the linking rule above accept
        # links it could not accept on the measured positions (felix hour: 8), the round takes an identity
        # lap: the solve decides the linked tracks again on its kept association (seconds, not minutes), and the
        # recovery looks again only around the tracks that were joined. Laps repeat while they join tracks.
        #
        # "apply": False (2026-11-19): the eight links this added on the felix hour were viewed
        # (measured in the retired engine's experiments, git history before the prune): two join two different people. In both the earlier person
        # is still there, no longer tracked, and somebody else's track begins nearby - the rule takes a
        # unique feasible continuation for the same person. So these links are PROPOSED: the candidate is
        # shown first in the re-identification question and nothing is joined. With "apply": True they are
        # joined (the machinery is tested); that needs an independent check of each link first.
        "enabled": True, "apply": False, "max_laps_per_round": 6,
    },
    # Settings of Autofit's tracker that replace the values of its configs/trackers/botsort_3d.yaml (stages/
    # autofit.py: TRACKER_SETTINGS; both the native and the Python tracker get them). EMPTY = Autofit's own
    # configuration, which is what is adopted. Searched on golden 2026-11-23 (measured in the retired engine's experiments,
    # git history before the prune): Autofit's values sit on a flat optimum; the one candidate is {"match_thresh": 30} (25 in
    # Autofit) - proposed there, not adopted.
    "autofit_tracker": {},
    "autofit_replay": {
        # NEW 2026-11-21 (autofit_hints.py, stages/autofit.py, measured in the retired engine's experiments, git history before the prune): Autofit is
        # replayed whenever reviewer answers change instead of being run once.
        # hints: rejected detections are left out, and detections reviewers called different people are kept
        # out of one track - the judged detection and its "safe range" along its single-camera raw tracklet
        # (while the box overlaps no other box by more than safe_overlap of its area and no gap exceeds
        # max_gap_frames). Held-out "different" answers Autofit keeps apart: 57% -> 63% forward, 71% -> 78%
        # backward; in the solve, which applies the answers itself, no effect beyond run-to-run spread.
        # backward: a second pass from the last frame to the first; the solver then cuts a 2D raw tracklet where
        # EITHER pass changes person. This is what moves the solve: golden 63 -> 44 wrongly grouped
        # observations; felix held-out "different" pairs in separate linked tracks 69% -> 94%, for about 50%
        # more open questions (fragments around the places where the passes disagree).
        "hints": True, "backward": True, "safe_overlap": 0.2, "max_gap_frames": 5,
    },
    "task_images": {
        # NEW 2026-11-20 (solve/view_choice.py, measured in the retired engine's experiments, git history before the prune): which frame of a tracklet
        # a question shows. With prefer_clear, the detection the question's own rule picks (nearest to a
        # track's end, a crossing, ...) is exchanged for the nearest clear view (link_ranking's rule) of the
        # SAME tracklet of the SAME camera's raw tracklet, within the time the rule may choose in. Cameras and
        # tracklets are unchanged. control_share of the questions keep the nearest frames, so that answers keep
        # measuring what the clearer frames hide. No label depends on it.
        "prefer_clear": True, "control_share": 0.2,
    },
    "link_ranking": {
        # NEW 2026-11-19 (solve/link_ranking.py, measured in the retired engine's experiments, git history before the prune): the order in which the earlier
        # tracks that could be a newly appearing person are shown in a re-identification question. Nothing
        # here joins, excludes or closes anything: it is the order of the candidates, four at a time.
        # Appearance is compared on crops from the 10 s of each track next to the gap, and only on CLEAR
        # VIEWS: most of the skeleton found, the box not cut by the image border and not overlapped by
        # another person's box, tall enough. Without a clear view of both tracks appearance is unknown.
        "window_s": 10.0, "crops_per_camera": 6,
        "min_joints": 13, "max_overlap": 0.2, "min_height_px": 96, "border_px": 4.0,
        # Log-likelihood ratio same : different person of a cosine similarity, slope * (similarity - midpoint),
        # per kind of comparison, limited to +-limit (golden reference, 350,000 pairs of 10 s windows).
        "appearance": {"same_camera": [16.6, 0.46], "cross_camera": [4.4, 0.34], "limit": 6.0},
        # Motion: the same person stayed (displacement about stay_m) or walked (walk_m + walk_mps x gap); a
        # different person's track ended anywhere within room_m. Round numbers, checked not fitted.
        "motion": {"stay": 0.5, "stay_m": 0.3, "walk_m": 0.5, "walk_mps": 0.5, "room_m": 8.0},
        # NEW 2026-11-22 (reid_finetune/, REDESIGN 19.2): where the workspace has its own
        # fine-tuned model (the operator ran `data-engine reid-finetune`), that model orders the candidates instead
        # of fast-reid: same clear views ("views" may override the gate; an "any view" gate was measured and was not
        # better), each person shown with the others blanked, on the similarity curve fitted for such a model on
        # golden. Felix, 34 questions whose right track is known: right track among the four shown 33 (fast-reid 29),
        # a right track above a wrong one 97.5% of 481 pairs (94.8%). It still only orders.
        "recording_model": {"use": True, "views": {},
                            "appearance": {"same_camera": [24.0, 0.40], "cross_camera": [12.0, 0.39], "limit": 6.0}},
    },
    "reid_finetune": {
        # NEW 2026-11-22 (reid_finetune/, REDESIGN 19.2): a copy of the
        # fast-reid model fine-tuned on one recording, from what the engine knows about it. Nothing here decides
        # a label: the model only orders candidates and offers guesses.
        # Training detections: tracked linked tracks on every step_frames-th sync frame, clear enough to trust the
        # label (gate), at most max_crops. Two linked tracks are TRACKED AT THE SAME TIME when they share
        # coexist_frames instants; they are known to differ only when they are also SEEN APART then
        # (temporal: apart_min_common, apart_m - the solve's test) or a reviewer said so. 2026-11-23 (owner:
        # "overlapping tracks can be legitimate if the cameras that saw the tracks aren't the same"): before,
        # tracked at the same time was taken for "two people" - on felix that made training negatives of pairs
        # that are one person tracked twice (REDESIGN 19.2).
        # A track that a machine join (reid_join) holds together is never training data as one person: it is cut
        # back into the parts that people and geometry vouch for (reid_finetune/sample.py; owner, 2026-11-23).
        # apart_heights (solve/same_time.py): where only one of two such tracks has a 3D position, or one camera
        # holds a detection of each, they are also seen apart when the gap between them in the image exceeds
        # this many body heights (box heights; median over the views, at apart_min_common instants or more).
        # Above 1.0: golden 11 pairs of two people and 2 of one person (one the end of a broken track, one two
        # boxes of one person for 12 s), felix 74 pairs the owner calls two people and none he joined; between
        # 0.3 and 1.0 it is mixed (felix: 18 two people, 2 one person) and stays unknown.
        "step_frames": 30, "max_crops": 14000, "coexist_frames": 5, "apart_heights": 1.0,
        "gate": {"min_joints": 9, "max_overlap": 0.2, "min_height_px": 64},
        # Fine-tuning: steps of batch crops (crops_per_identity of each linked track, linked tracks alive within
        # near_frames of each other); blank_share of the crops are shown with the other people blanked.
        "steps": 1500, "batch": 64, "crops_per_identity": 4, "lr": 1e-4, "temperature": 0.1, "near_frames": 600,
        "blank_share": 0.5,
    },
    "head": {
        # NEW 2026-11-22 (solve/head.py, measured in the retired engine's experiments, git history before the prune): what the solve stage measures about the
        # "head" - clear views (link_ranking's rule above) of people seen by 2+ cameras - and which open questions
        # count as head questions. No label depends on it: it is a measure of how far people are settled.
        # A head question puts at least min_detections head detections at stake (10 s of clear multi-view footage
        # at 10 Hz) and they are at least min_share of its stake (the study's cut-off; 30 to 1,000 detections give
        # nearly the same split). A swap check is a head question only between linked tracks of long_identity_s or
        # more, counted over swap_window_s after the moment. long_s: durations the measure is also reported for.
        "min_detections": 100, "min_share": 0.5, "long_identity_s": 60.0, "swap_window_s": 300.0,
        "long_s": [60.0, 300.0, 1200.0],
    },
    "live": {
        # NEW 2026-11-24 (the retired tasks/live.py, git history before the prune): answers count the moment they are given; questions the
        # live state answers are closed and held-back ones opened between rounds; a round is suggested when
        # solving again would pay off (any of the min_* below). background: the refresh after an answer runs in
        # a thread of the server (False: in the request). track_slack: sync instants within which a track
        # "ends before" the moment a re-identification asks about. No label depends on these.
        "enabled": True, "close": True, "top_up": True, "background": True,
        "min_head_share": 0.02, "min_merges": 3, "min_withdrawn": 1, "min_starved": 5, "min_touched_share": 0.25,
        "track_slack": 10,
        # the ledger and the settled share (2026-11-24, same day): unknowns the state answers are resolved
        # "machine:live" (a solve re-opens one it still finds undecided); the settled share is worked out between
        # rounds on the people index.
    },
    "done": {
        # NEW 2026-11-24 (tasks/done.py): when a person is done - complete, pure, covered, solved. min_chance: an
        # undecided track with at least this chance of being the person (appearance, calibrated on the recording's
        # decided pairs) keeps it from complete; gap_s: a gap in its timeline longer than this needs a reason;
        # shown: undecided tracks listed on the person page. No label depends on these.
        "min_chance": 0.05, "gap_s": 30.0, "shown": 5,
    },
    "triage_rule": {
        # NEW 2026-11-22 (tasks/triage_rule.py, measured in the retired engine's experiments, git history before the prune): single-camera
        # tracklets ("is this a real person?") are closed by rule as what a reviewer's "a person" means - a person
        # seen by one camera, identity unknown - once the recording itself has shown that this is the answer.
        # warmup: agreeing reviewer answers in a row, without an exception, before the rule starts. With 0
        # exceptions in n answers the error rate is below about 3/n at 95%: 60 answers bound it at 5%, the bound
        # the study reported for felix (74 of 74, 4.9%) when the owner accepted the rule.
        # audit_share: this share of the class is still asked (chosen by a hash of dataset and question, so it is
        # reproducible). An audit answered anything but "a person" suspends the rule and re-opens what it closed
        # since the last passed audit.
        # max_border_cut_share: a tracklet with more of its detections cut by the image border is never closed by
        # the rule (a cut box holds a skeleton fitted into a limb; those stay questions for a person).
        "enabled": True, "version": 1, "warmup": 60, "audit_share": 0.1, "max_border_cut_share": 0.2,
    },
    "cluster": {
        # NEW 2026-11-22 (solve/cluster_index.py, tasks/cluster.py, measured in the retired engine's experiments, git history before the prune): "build a
        # person" screens. An anchor - the largest group of tracks not finished - and the `candidates` tracks most
        # similar to it by the recording's own model (`score`: how the crops of two groups are compared) among those
        # never seen apart from it at the same time (2026-11-23; before: never tracked at the same time - a
        # track tracked together with the person but not seen apart may be the person tracked twice, and is
        # offered with a note). A track takes part with min_crops or more crops that pass the
        # fine-tune's gate; max_crops of them are embedded. decoys: tracks per screen that ARE seen apart from
        # the anchor at the same time, shown like a candidate (0: none). anchor_crops / tile_crops / more_crops: images of
        # the anchor, of a candidate, and in a candidate's popup.
        # All of this chooses and orders what a reviewer is shown. No label depends on any of it: a join and a
        # "different" are only ever what the reviewer says about the crops shown.
        "enabled": True, "min_crops": 4, "max_crops": 24, "score": "mean", "candidates": 8, "decoys": 1,
        "anchor_crops": 6, "tile_crops": 2, "more_crops": 12,
        # NEW 2026-11-25 (owner: "isn't tracklet continuity redundant now that we have the people builder?"): where
        # a Build-people index exists, a track start inside the room (identity_link) is not asked as "Who came
        # back?" - Build people gathers the person, and its own check of the undecided tracks says when one is
        # complete (tasks/done.py). Its candidates were chosen without what Build people knows (ruled out, left,
        # seen apart from another track of the person), and a start nobody could have reached had none at all.
        # The operator decision about short tracks is still asked. False: asked as before.
        "replaces_reidentify": True,
    },
    "inconsistency": {
        # NEW 2026-11-23 (tasks/inconsistency.py, measured in the retired engine's experiments, git history before the prune): "Suspected
        # inconsistencies" on the task page. All of this chooses what a person is shown; no label depends on any
        # of it - a resolution is a new explicit human answer on the crops shown.
        # kinds: which suspicions are listed (measured hit rates in RESULTS.md).
        # An answer "looks like the same person" at the join rule's thresholds (reid_join.recording_min /
        # generic_min); it "looks like different people" with BOTH models at or below same_own_max /
        # same_generic_max; either way only with min_crops or more clear crops on each side.
        # split_max: a track may hold two people when the lowest cosine between the mean of its earlier and of its
        # later crops (the recording's model) is at or below it, with split_min_crops or more crops.
        # crop_max: a crop is unlike its track when its cosine to the mean of the track's other crops is at or
        # below it (tracks of crop_min_crops or more). shown: crops per side on the screen (an answer binds them).
        "enabled": True, "kinds": ["clash", "appearance", "same_time", "two_people", "odd_crop"],
        "same_own_max": 0.3, "same_generic_max": 0.6, "min_crops": 6,
        "split_max": 0.45, "split_min_crops": 8, "crop_max": 0.25, "crop_min_crops": 6, "shown": 6,
    },
    "reid_join": {
        # NEW 2026-11-23, ON for recordings created from new_recordings_from (owner, 2026-11-23: "Yes let's
        # switch it on for the next recording"; tasks/reid_join.enabled - workspaces made before that date, felix
        # and golden, stay off unless an operator runs `data-engine reid-join DATASET --enable`; no stage reads
        # this section, so nothing goes stale). tasks/reid_join.py; measured in the retired engine's
        # experiments (git history before the prune).
        # The owner lifted the rule that appearance never joins ("If we can safely use re-id
        # to join or cut, then we should do it"). An audited machine rule that joins two groups of tracks of the
        # Build-people index across a gap when BOTH models call every pair of their tracks alike: the recording's
        # own model at recording_min or more and the generic model at generic_min or more (cosine of the tracks'
        # mean vectors over their clear crops; a track takes part with min_crops or more of them). Never two groups
        # tracked at the same time (seen apart or not: one person tracked twice is left to people), never
        # across a reviewer's "different" or a pair a reviewer left undecided.
        # Measured before any switch-on (RESULTS.md): no wrong join on golden nor on felix at 0.95 / 0.7; the
        # recording's model alone is NOT safe: on golden it rates reference persons 14 and 16 alike at 0.95 or
        # more, and they ARE two different people (owner, 2026-11-23: "both wearing black and in a similar area,
        # but not the same") - the generic model puts them at up to 0.68. So the second model is necessary, not a
        # precaution. generic_min 0.75 and min_crops 6 are the measured rule moved away from that
        # edge: on felix they cost no join, on golden's finer units 7% of them.
        # Its joins are never feedback: not training data of the recording's model, not evidence for its own
        # warm-up or audit (those count reviewers' answers only).
        # warmup: reviewers' own joins of pairs the rule would have made, in a row and without one ruled out, on
        # THIS recording before it joins anything. audit_share of its joins - audit_share_near of those within
        # near_recording / near_generic of a threshold - are not made but stay ordinary Build-people questions,
        # asked first; the reviewer is not told. Any pair it would join (or has joined) that a reviewer rules out
        # counts as rejected; more than max_rejected SUSPENDS the rule on the recording and withdraws its joins
        # since the last passed audit. evidence_crops: detection keys per track a recorded join names.
        "enabled": True, "new_recordings_from": "2026-11-23",
        "version": 1, "recording_min": 0.95, "generic_min": 0.75, "min_crops": 6,
        "warmup": 20, "audit_share": 0.1, "audit_share_near": 0.5, "near_recording": 0.01, "near_generic": 0.05,
        "max_rejected": 0, "evidence_crops": 6,
    },
    "preselect": {
        # NEW 2026-11-22 (stages/tasks.py: preselected, measured in the retired engine's experiments, git history before the prune): a
        # cross-camera match whose only candidate was found by projecting a tracked person's 3D pose, compared on
        # at least min_frames frames with at least min_share of them matching, was confirmed 92 of 92 times on
        # felix and 11 of 11 on golden. Such a question shows its candidate pre-selected as "same"; the reviewer
        # confirms with Enter or changes it. Nothing is answered without the reviewer.
        "cross_view": {"enabled": True, "version": 1, "min_frames": 10, "min_share": 0.5},
    },
    "coverage": {
        # NEW 2026-11-18 (solve/coverage.py, measured in the retired engine's experiments, git history before the prune): recover positions inside and next
        # to tracks by reading poses where the person must be. A neighbouring measured pose within
        # reach_frames says where to look (never what the position is); end_frames beyond each end of
        # a track are tried too. A camera is asked when at least min_body_in_view body joints and
        # min_box_in_view of the box are inside its image.
        "reach_frames": 30, "end_frames": 10, "min_body_in_view": 6, "min_box_in_view": 0.6,
        # Passes: each accepted recovery is the hint for its neighbours in the next pass (recursion
        # from the edges of what is known); stops when a pass finds nothing. max_passes is only a
        # safety bound (a track followed 10 frames per pass for 40 s needs 40 passes; felix was still
        # finding positions at pass 40); when it is reached the summary says so.
        "max_passes": 400,
        # Skeleton -> detector-style box, fractions of the keypoint-box height (measured on 297k detections).
        "box_margin": {"left": 0.10, "right": 0.10, "top": 0.13, "bottom": 0.14},
        # A crop is dropped when another measured person's box overlaps the hint box this much and
        # the pose read follows that person at least as well (removed 22 of 23 false accepts).
        "competitor_iou": 0.4,
        "min_pair_joints": 6, "search_radius_in": 100.0, "other_identity_clear_in": 24.0,
        # Acceptance on top of the triangulation gates. A: three or more cameras (0 false accepts in
        # 6,500 negative controls). B: two cameras, much stricter on image evidence, and only inside
        # a gap bracketed by measured poses at most max_hint_frames away.
        "tiers": {
            "A": {"min_cameras": 3, "min_body_joints": 9, "max_median_residual_px": 12.0, "max_bad_bones": 1,
                  "max_hint_distance_in": 15.0, "min_view_peak": 0.0, "max_hint_frames": 30},
            "B": {"min_cameras": 2, "min_body_joints": 8, "max_median_residual_px": 3.0, "max_bad_bones": 2,
                  "max_hint_distance_in": 12.0, "min_view_peak": 0.6, "max_hint_frames": 5},
        },
    },
}


def recipe_hash(section: str | None = None) -> str:
    payload = RECIPE if section is None else RECIPE[section]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        result[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return result


@dataclass(frozen=True)
class Site:
    values: dict = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    @property
    def data_root(self) -> Path:
        return Path(self.values["data_root"])

    def repo(self, name: str) -> Path:
        return Path(self.values["repos"][name])

    def interpreter(self, name: str) -> Path:
        return Path(self.values["interpreters"][name])

    def model(self, name: str) -> Path:
        # as this machine opens it: the configured paths are the workstation's (site_paths, DE2_PATH_MAP)
        from .site_paths import local
        return Path(local(self.values["models"][name]))


def load_site() -> Site:
    values = SITE_DEFAULTS
    candidates = [os.environ.get("DATA_ENGINE_CONFIG"), REPO_ROOT / "engine.local.json"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            values = _merge(values, json.loads(Path(candidate).read_text(encoding="utf-8")))
            break
    return Site(values)
