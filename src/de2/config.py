"""Every de2 threshold (docs/REDESIGN.md, section 0: "Every threshold in de2/config.py")."""

# Sync instants per second (the old engine solves and publishes at 10 Hz).
SYNC_HZ = 10

# Tracks (section 1): an identity's tracklet time intervals, united, with gaps of at most this long.
TRACK_GAP_S = 1.0

# Class given to an identity that has no other class yet (stored per identity, never assumed in logic).
DEFAULT_CLS = "person"

# say_different (section 5): at most this many pairwise `different` edges per statement.
DIFFERENT_MAX_PAIRS = 64

# Minimum cut weights of machine `same` edges: score when the rule gave none, and the floor for scores <= 0.
MACHINE_SCORE_DEFAULT = 1.0
CUT_MIN_WEIGHT = 1e-6

# The clear-view height of the old engine's rule (section 3; de2.clear_view), the height a re-id crop needs.
CLEAR_MIN_HEIGHT_PX = 96

# Geometry (section 6.1, ``Geometry.measure``: are two groups measurably two people?). Names start with APART_ (not
# TWO_VIEW_ / CONSISTENT_) so that the group stage's recorded settings are not those of the check.
# APART_M: the least distance between the torso centres of two different people (two bodies do not overlap; a torso
# is about 0.3 m deep and 0.4 m wide). Measured 2026-12-02: like for like, every different-identity pair of golden
# (50) and felix 12-23 (281) is over it, nearly all over 1.0 m; no golden same-person group pair is.
APART_M = 0.5
# APART_MIN_INSTANTS: common instants a part needs (half a second at SYNC_HZ).
APART_MIN_INSTANTS = 5
# APART_MIN_JOINTS: torso joints (of shoulders and hips) measured on both sides for an instant to compare them like
# for like (two: a centre, its height comparable).
APART_MIN_JOINTS = 2
# APART_SIGMAS: the 3D part decides when the median instant's (distance - APART_M) is beyond this many of its own
# standard deviations (two: a one-sided 2.3% error rate per decision if the noise model held).
APART_SIGMAS = 2.0
# Two-view part, per camera pair (``two_view`` units: the residual over the keypoint noise max(5 px, 0.025 x height)):
# median <= APART_TOGETHER_U is one body (the old association's review gate: 2 units), > APART_TWO_VIEW_U is two (the
# old association's "contradicted": most samples beyond 4 units).
APART_TOGETHER_U = 2.0
APART_TWO_VIEW_U = 4.0
# Effective sample size of a camera pair: distinct APART_BUCKET_S windows with a sample (a pose or occlusion error
# persists for about a second, so samples within one are not independent); a pair decides with >= APART_MIN_SECONDS.
# A triangulated joint more than POSITION_MAX_OUTSIDE_M outside the room (the cameras' footprint, floor to the highest
# camera) is not a body in this room: not measured (geometry3d.Geometry._sane). Far beyond any person (a room is ~10 m);
# it only stops absurd coordinates (none measured on golden or felix 12-23) from reaching arithmetic or an export.
POSITION_MAX_OUTSIDE_M = 100.0
APART_BUCKET_S = 1.0
APART_MIN_SECONDS = 5

# Proposers (section 7): auto_attach commits only a unique best candidate with at least this score, this
# margin over the second, compared at this many instants or more.  Provisional values, to be measured.
ATTACH_MIN_SCORE = 0.8
ATTACH_MIN_MARGIN = 0.2
ATTACH_MIN_INSTANTS = 5

# ---------------------------------------------------------------------------------------------------------------
# geometry3d.py / propose.py (appended by the geometry builder, 2026-11-26)
# ---------------------------------------------------------------------------------------------------------------
# Triangulation gates: the old engine's RECIPE["geometry"] (golden identity_triangulation contract): joint heatmap
# peak, ray angle, reprojection residual in 1280x960-scale pixels.
JOINT_PEAK = 0.3
MIN_RAY_ANGLE_DEG = 8.0
MAX_REPROJECTION_PX = 12.0
# seen_apart, view test ('two_poses'): one camera shows a detection of each group at >= APART_MIN_INSTANTS common
# instants that are not a double detection (the old engine's test, RECIPE["association"]["double_detection"]:
# median distance of the body joints both detections are confident about, as a share of the smaller box height,
# <= POSE_TOLERANCE on >= POSE_MIN_JOINTS joints), and the median gap between their hip centres over those
# instants exceeds VIEW_APART_HEIGHTS body heights (the old solve/same_time "apart in a view", RECIPE
# ["reid_finetune"]["apart_heights"]). Golden @refix: inside the old identities, same-camera pairs at one instant
# have joint-distance shares of 0.01-0.25 (double detections the 0.05 test misses), so "not one pose" alone is not
# "two objects".
POSE_TOLERANCE = 0.05
POSE_MIN_JOINTS = 4
VIEW_APART_HEIGHTS = 1.0
# The join preview's "take that tracklet out first" (sametime.take_out_choice): among the choices of tracklets that
# remove every same-time overlap with the fewest tracklets other cameras of their own person confirm, the one with the
# fewest detections is the main action only when every other such choice moves at least this many times as many
# detections; otherwise both choices are offered side by side and neither is recommended. Owner's design 2026-12-08
# (proposal A); not measured: a choice of what "clearly smaller" means (the traced case, golden practice 151 + 13, is
# decided by the confirmation, not by size: the wrong tracklet has 201 detections, the right one 100).
SAME_TIME_TAKE_OUT_CLEAR = 2.0
# attach (the old projection_attach vote, solve/recover.py): an instant is comparable with >= ATTACH_MIN_JOINTS
# body joints both measured in 3D and found in the detection, and matches when >= ATTACH_AGREE_SHARE of them
# project within max(ATTACH_PIXEL_FLOOR, ATTACH_DIAGONAL_SHARE x box diagonal) (1280-scale px). An identity's
# 3D pose is usable at an instant with >= ATTACH_MIN_BODY_JOINTS measured body joints.
ATTACH_MIN_JOINTS = 5
ATTACH_AGREE_SHARE = 0.7
ATTACH_PIXEL_FLOOR = 20.0
ATTACH_DIAGONAL_SHARE = 0.06
ATTACH_MIN_BODY_JOINTS = 6
# small fragments (grouping/fragments.py): a lone tracklet of at most FRAGMENT_MAX_DETS detections joins the person
# its 3D fits at every instant, with no rival, when P's projected body overlaps nobody else's in that camera
# (FRAGMENT_STACK_IOU: owner's choice 2026-12-06, "only allow cases with 0 IoU overlap"). Measured on golden @refix
# and felix 12-23 (scratch smallfrag): golden 672 right / 0 wrong; the owner's two felix review sets 29 yes / 0 no /
# 1 unsure at IoU 0 (at IoU < 0.2: golden 857 / 0 but 2 no of 41 on felix-5). A single detection is also refused when
# crowded or when the tracker hands it to another person within FRAGMENT_TRACKER_GAP_S and FRAGMENT_TRACKER_JUMP box
# heights (the experiment's gate).
FRAGMENT_MAX_DETS = 4
FRAGMENT_STACK_IOU = 0.0
FRAGMENT_TRACKER_GAP_S = 0.3
FRAGMENT_TRACKER_JUMP = 0.5
# the re-check after an answer (grouping/recheck.py; owner, 2026-12-06): the grouping's rules on the people an answer
# changed and those alive within RECHECK_REACH_S of them, up to RECHECK_ROUNDS rounds (switched on in edits.py).
RECHECK_REACH_S = 10.0
RECHECK_ROUNDS = 4
# unattached(): tracklets alone in their identity with at least this many clear detections (2 s at 10 Hz).
UNATTACHED_MIN_CLEAR = 20
# links: reachable when the distance between where one ends and the other begins is at most
# LINK_MAX_SPEED_MPS x gap + LINK_SLACK_M (the old RECIPE["temporal"] review filter).
LINK_MAX_SPEED_MPS = 12.0
LINK_SLACK_M = 0.5
# links: motion log-likelihood ratio of the old link_ranking (RECIPE["link_ranking"]["motion"]; round numbers,
# checked not fitted), one feature of LINK_MODEL below.
LINK_MOTION = {"stay": 0.5, "stay_m": 0.3, "walk_m": 0.5, "walk_mps": 0.5, "room_m": 8.0}
# ... motion counts only up to this gap (the old RECIPE["temporal"]["candidate_gap_s"], the range the model was
# checked on): its "stay" term does not decay, and in a gym somebody else uses the same spot minutes later
# (felix, links sanity: with no limit the true continuation was in the top 3 for 17% of 210 queries).
LINK_MOTION_MAX_GAP_S = 120.0
# links: two identities whose time spans overlap by at most this long are one after the other (a hand-off), not
# tracked at the same time.
LINK_OVERLAP_S = 1.0
# links, appearance: vectors within this long next to the gap (the old window_s) for candidates within
# LINK_MOTION_MAX_GAP_S, else (and at the same time) the identities' pooled means (a whole-identity camera-by-camera
# comparison of the 300 best was tried and did not help: felix human sames top 3 0.27 -> 0.21).
LINK_WINDOW_S = 10.0
# links: logistic model of p(same object) over propose.FEATURES, fitted 2026-11-26 on HUMAN answers only (imported
# human `same` vs `different` between identities that are separate once the human sames and old links are taken
# back; golden @refix + felix r027, half of the pairs: 1549 pairs, 271 same). Held-out AUC golden 0.967, felix 0.925
# (the old saturated sum: 0.941, 0.903). p is the share of SAME among pairs like those people were asked about.
LINK_MODEL = {"intercept": -0.4195,
              "coef": {"motion": 0.1706, "motion_known": -0.007, "same_time": -1.1799, "log_gap": -0.1285,
                       "sim_recording": 8.2198, "known_recording": -5.0237, "samecam_recording": -0.4818,
                       "sim_generic": 3.4573, "known_generic": -1.7426, "samecam_generic": 3.0048}}
# links, same time: two identities tracked at the same time are offered as "tracked twice" only when their common
# measured instants are this close (median) - else they are two objects even below APART_M.
LINK_TWICE_M = 0.3

# Web (section 9): an identity with at least this many clear detections counts in the progress figure and is
# shown on the People page by default (smaller ones are hidden and counted).
PEOPLE_MIN_CLEAR = 50

# ---------------------------------------------------------------------------------------------------------------
# questions.py (section 8; appended by the questions builder, 2026-11-26). Leverage of a question =
#   (clear detections the answer is expected to settle) / (expected seconds to answer it); conflicts always first.
# Expected clear detections settled:
#   same:   sum over candidates of n_clear(c) x (p + QUESTION_OUT_SETTLES x (1 - p)): with probability p the answer is
#           "in" and joins the candidate's clear detections to the reference; with 1 - p it is "out", which settles
#           only that share of them (they leave this person's list but still need a home). p = propose.links' p, or
#           the attach score for an unattached tracklet whose best attach candidate is the reference.
#   cut:    the tracklet's clear detections (an impure tracklet makes every identity it is in doubtful).
#   object: the tracklet's clear detections x QUESTION_OBJECT_SETTLES (a "yes" leaves it open to joining later).
# Expected seconds: constants per shape (to be measured on real sessions), same per shown candidate.
# ---------------------------------------------------------------------------------------------------------------
QUESTION_OUT_SETTLES = 0.25
# same: a join settles at most what the smaller side holds (min(n_clear(candidate), n_clear(reference)) replaces
# n_clear(c) above: a large candidate is asked as a reference itself), and the leverage is weighted by
# n_ref / (n_ref + QUESTION_REF_HALF_CLEAR) so that people are built from the large references first (owner,
# 2026-11-26: a 49-second person was asked before the big ones); 500 clear detections is about 50 s in view.
QUESTION_REF_HALF_CLEAR = 500
QUESTION_OBJECT_SETTLES = 0.5
QUESTION_SECONDS = {"conflict": 20.0, "same": 4.0, "same_per_candidate": 2.5, "cut": 15.0, "object": 5.0}
# same: at most this many candidates per question; a link candidate needs p >= QUESTION_MIN_P (the prior odds of
# links give about 0.048 to a candidate with no measured evidence: those are still offered, after better ones) and
# both sides need >= QUESTION_MIN_CLEAR clear detections. References are looked for among the QUESTION_REFERENCES
# largest identities that have undecided candidates.
QUESTION_MAX_CANDIDATES = 8
QUESTION_MIN_P = 0.04
QUESTION_MIN_CLEAR = UNATTACHED_MIN_CLEAR
QUESTION_REFERENCES = 8
# After an answer the next question keeps the same reference while its leverage is at least this share of the best
# other question's (so a person is built in one go).
QUESTION_STICKY_SHARE = 0.2
# Crops shown: reference, each candidate, an object question; a cut strip (half of them consecutive around the
# hinted place, the rest spread over the tracklet).
QUESTION_REF_CROPS = 4
QUESTION_CANDIDATE_CROPS = 3
QUESTION_OBJECT_CROPS = 6
QUESTION_STRIP_CROPS = 24
# A crop flagged "someone else" asks where the tracklet changes when the tracklet has at least this many detections.
QUESTION_CUT_MIN_DETS = 10

# ---------------------------------------------------------------------------------------------------------------
# done.py / publish.py / recover.py (appended by the done-publish-recover builder, 2026-11-26)
# ---------------------------------------------------------------------------------------------------------------
# done.py, what is left for a person (never a verdict that it is done: owner, 2026-12-08): identities with at least
# DONE_MIN_CLEAR clear detections are assessed (smaller ones are counted, not assessed); an undecided candidate with
# p >= DONE_MIN_P is listed as a possible match (only candidates a question can ask about: >= QUESTION_MIN_CLEAR clear
# detections); a gap in its timeline longer than DONE_GAP_S is listed; DONE_SHOWN undecided candidates are listed per
# identity, likeliest first.
DONE_MIN_CLEAR = PEOPLE_MIN_CLEAR
DONE_MIN_P = 0.05
DONE_GAP_S = 30.0
DONE_SHOWN = 5
# publish: every DRAFT is built at this stride (1 = every sync instant, 10 Hz) with the old worker's frame_alignment
# rule ("auto": the engine's checkpoints when they reproduce the sync table exactly, else re-derived). The gate asks the
# publisher to acknowledge each identity of interest with >= PUBLISH_MIN_CLEAR clear detections that has something
# listed as left (done.py). The store check
# (data_management's validator in a throw-away scratch store) may take this long. Comparison with an old draft:
# positions closer than PUBLISH_COMPARE_TOLERANCE_IN (inches, the label store's unit) count as equal.
PUBLISH_STRIDE = 1
PUBLISH_ALIGNMENT = "auto"
PUBLISH_MIN_CLEAR = PEOPLE_MIN_CLEAR
PUBLISH_CHECK_TIMEOUT_S = 3600
# The check validates the per-camera two_d files side by side, this many processes at a time (each ~0.5 GB on felix).
PUBLISH_CHECK_PROCESSES = 8
PUBLISH_COMPARE_TOLERANCE_IN = 1.0
# Which identities become 3D tracks. True: only those with 3D positions (seen by 2+ cameras at once). Every identity,
# with or without 3D, keeps its identity in 2D and is a row of the `identities` set (owner, 2026-12-02: single-camera
# identities are no longer published without identity). False: one 3D track per identity.
PUBLISH_REQUIRE_3D = True
# Scope of a publication. True: only the identities of interest at draft time are exported (their 2D detections, their
# identities rows, their 3D tracks); every other identity's detections are left out of all four sets, and the sets say
# so (scope "of_interest_only"). Owner's decision of 2026-12-02, "for now": "The vast majority of the people are just
# short 2d fragments that we didn't associate ... That noise will corrupt the model." False: everyone, with the mark.
PUBLISH_ONLY_OF_INTEREST = True
# Export (docs/REDESIGN.md 17, owner's decisions of 2026-12-02).
# "Of interest" machine default: an identity with >= INTEREST_MIN_3D_INSTANTS measured 3D instants, living >=
# INTEREST_MIN_SPAN_S seconds (first to last instant) with >= INTEREST_MIN_CLEAR clear detections. Measured on golden /
# felix 12-23 (2026-12-02): 17 / 42 identities.
INTEREST_MIN_3D_INSTANTS = 10
INTEREST_MIN_SPAN_S = 30.0
INTEREST_MIN_CLEAR = 300
# "Placed in the scene" (owner, 2026-12-02: short 3D is tolerated when the long-lived 2D part is consistent with the 3D
# placement): a detection at an instant without a measured position, within PLACE_WINDOW_S of a measured one, is
# consistent when its body rays pass within PLACE_RAY_M + PLACE_SPEED_MPS x dt of the measured root (interpolated
# between the measured neighbours) and its apparent torso at that distance is PLACE_TORSO_M (min, max) long. Placed =
# >= PLACE_MIN_3D measured instants and >= PLACE_MIN_SHARE of >= PLACE_MIN_CHECKED checked detections consistent (an
# identity with fewer checked detections is placed by its 3D alone when it has >= INTEREST_MIN_3D_INSTANTS).
PLACE_WINDOW_S = 5.0
PLACE_RAY_M = 0.5
PLACE_SPEED_MPS = 1.5
PLACE_TORSO_M = (0.25, 0.9)
PLACE_MIN_3D = 2
PLACE_MIN_CHECKED = 20
PLACE_MIN_SHARE = 0.8
# The export page: the long tail (no 3D, one camera, not of interest by default, no statement) is grouped; rows per
# page; images per row; floor heatmap cells (metres); image-plane heatmap bins (x, y) over the main camera; at most
# this many detections read for an image heatmap; identity facts kept per identity (registry `interest.facts`).
INTEREST_PAGE_ROWS = 50
INTEREST_THUMBS = 4
INTEREST_FLOOR_CELL_M = 0.25
INTEREST_IMAGE_BINS = (32, 18)
INTEREST_IMAGE_MAX_DETS = 2000
INTEREST_FACTS_KEPT = 20000
# Provenance per 3D position: gaps of at most PUBLISH_INTERPOLATE_MAX instants (0.5 s at 10 Hz) inside a track are
# filled by linear interpolation per joint between the measured neighbours and marked "interpolated"; longer gaps stay
# absent. Nothing is extrapolated.
PUBLISH_INTERPOLATE_MAX = 5
# Publishing for real: the label store (None = data_management's default store, the REAL one; tests and trials give a
# temporary directory) and the kind of adapter ("dm": data_management in its own interpreter; "fake": the local fake of
# the interface, de2.dm_adapter.FakeStore). Cross-clock comparison with a reference set: box IoU >= this matches.
PUBLISH_STORE_ROOT = None
PUBLISH_STORE_KIND = "dm"
# The calibration store that goes with PUBLISH_STORE_ROOT (None = data_management's own default; tests and trials give a
# temporary directory together with a temporary PUBLISH_STORE_ROOT).
PUBLISH_CALIBRATION_ROOT = None


def publish_real_store_cleared() -> bool:
    """Publishing into data_management's REAL store upgrades its types.json (three_d_tracks v3, identities). Allowed
    only when the site setting ``publish_real_store_cleared`` (engine.local.json; default false) says the readers of
    that store - the data_management containers - run code that reads the format. The store's own ``format()`` answer
    (de2.dm_adapter, checked at every confirmation) must say so too."""
    from data_engine.config import load_site
    try:
        return bool(load_site()["publish_real_store_cleared"])
    except KeyError:
        return False
PUBLISH_REFERENCE_KIND = "cvat_identity"
PUBLISH_MATCH_IOU = 0.5
# recover (the old RECIPE["coverage"] and RECIPE["geometry"], inches like the old code): a camera should see an
# identity at an instant when >= RECOVER_MIN_BODY_IN_VIEW of the 12 body joints of its projected pose fall in the image
# and >= RECOVER_MIN_BOX_IN_VIEW of the box around them (RECOVER_BOX_MARGIN x keypoint-box height) is inside. An
# unmeasured instant inside a track is looked at with the nearest measured poses within RECOVER_REACH_FRAMES sync
# instants as a hint (where to look only), and only when >= 2 cameras with rays RECOVER_MIN_ANGLE_DEG apart should
# see it. A kept detection of no identity whose box overlaps the hint box by >= RECOVER_ALREADY_IOU is an attach
# question, not a crop to read. Acceptance (solve/coverage.accept_case): tier A = 3+ cameras, tier B = 2 cameras
# with strong image evidence.
RECOVER_REACH_FRAMES = 30
RECOVER_MIN_BODY_IN_VIEW = 6
RECOVER_MIN_BOX_IN_VIEW = 0.6
RECOVER_BOX_MARGIN = {"left": 0.1, "right": 0.1, "top": 0.13, "bottom": 0.14}
RECOVER_MIN_ANGLE_DEG = MIN_RAY_ANGLE_DEG
RECOVER_ALREADY_IOU = 0.5
RECOVER_COMPETITOR_IOU = 0.4
RECOVER_MIN_PAIR_JOINTS = 6
RECOVER_SEARCH_RADIUS_IN = 100.0
RECOVER_OTHER_IDENTITY_CLEAR_IN = 24.0
RECOVER_ROOT_Z_RANGE_IN = (15.0, 55.0)
# ... and every new view itself: >= RECOVER_MIN_VIEW_JOINTS of its joints used by the triangulation and >=
# RECOVER_VIEW_AGREE_SHARE of its confident body joints within the attach gate of the accepted pose's projection.
RECOVER_MIN_VIEW_JOINTS = ATTACH_MIN_JOINTS
RECOVER_VIEW_AGREE_SHARE = ATTACH_AGREE_SHARE
RECOVER_TIERS = {"A": {"min_cameras": 3, "min_body_joints": 9, "max_median_residual_px": 12.0, "max_bad_bones": 1,
                       "max_hint_distance_in": 15.0, "min_view_peak": 0.0, "max_hint_frames": 30},
                 "B": {"min_cameras": 2, "min_body_joints": 8, "max_median_residual_px": 3.0, "max_bad_bones": 2,
                       "max_hint_distance_in": 12.0, "min_view_peak": 0.6, "max_hint_frames": 5}}
# Recovered detections live in a de2-owned store; their det table row has idx >= RECOVER_IDX_BASE (row in that store's
# (camera, frame) + this base), which keeps keys "<camera>/<frame>/<idx>" unique and tells readers which store to use.
RECOVER_IDX_BASE = 1 << 15
# The worker (GPU, run only through the owner's queue): crops per chunk (one atomic done-marker each), the pose
# worker's knobs (old site throughput defaults), and the queue estimates: peak GPU memory (GB, over-estimated: ViTPose-H
# TensorRT plus 32 gathered 2048x1536 frames) and crops read per minute (a guess until a first run measures it).
RECOVER_CHUNK = 4000
RECOVER_WORKER_FRAMES = 32
RECOVER_WORKER_DECODERS = 12
RECOVER_GPU_MEM_GB = 10
RECOVER_CROPS_PER_MINUTE = 6000

# ---------------------------------------------------------------------------------------------------------------
# reconcile.py / redetect.py (later milestones; appended by the reconcile builder, 2026-11-26)
# ---------------------------------------------------------------------------------------------------------------
# Reconcile: the machine rules whose edges a reconcile drops and proposes again from scratch (propose.auto_attach).
# Every other machine rule's edges (the imported grouping, import:assoc / import:link) are kept unless the State's
# checks refuse them now (an active `different`, seen apart, two poses).
RECONCILE_RECOMPUTED_RULES = ("attach",)
# Replacing detections: a new detection matches a current one of the same camera and frame when their boxes overlap
# by IoU >= REDETECT_MIN_IOU and, where both have >= REDETECT_KP_MIN_JOINTS joints at JOINT_PEAK, at least
# REDETECT_MIN_KP_AGREE of those joints lie within REDETECT_KP_TOLERANCE x the smaller box height. Score = IoU +
# agreement (0.5 when not comparable); one-to-one by the Hungarian method per frame. A match whose runner-up (for
# either side) scores within REDETECT_MARGIN is reported as ambiguous (still matched).
REDETECT_MIN_IOU = 0.5
REDETECT_KP_MIN_JOINTS = 4
REDETECT_KP_TOLERANCE = 0.1
REDETECT_MIN_KP_AGREE = 0.5
REDETECT_MARGIN = 0.1
# A new detection (kept by the post-filter) joins the tracklet of its camera whose detection at the previous covered
# frame (and, if the tracklet goes on, at the next one) it overlaps by IoU >= REDETECT_LINK_IOU, the best such
# tracklet when unique; else it is a tracklet of its own.
REDETECT_LINK_IOU = 0.5
# Appearance vectors of a matched detection are kept when its new box overlaps the old by IoU >= this.
REDETECT_KEEP_VECTOR_IOU = 0.8

# ---------------------------------------------------------------------------------------------------------------
# embed.py (dense appearance vectors; appended by the embed builder, 2026-11-26). GPU, run only through the owner's
# queue. Chunks of about EMBED_CHUNK_CROPS crops (consecutive frames of one camera; one done-marker each: 10-40 s of
# work at the measured 200-870 crops/s for both models), at most EMBED_INFLIGHT_CHUNKS open at a time (their vectors
# wait in memory: 2 x 34 MB each). EMBED_BATCH crops per model call (the old dense pass: 256), EMBED_PROCESSES
# decode-and-cut processes (the old site throughput.cut_processes). EMBED_CROPS_PER_S_ESTIMATE: what --dry-run plans
# with until a --limit trial measures the rate (old measurements: the model alone 1,700-1,800 crops/s at full
# precision on a free GPU, 390-790 on a shared one; two models per crop; the old dense pass 868 crops/s with one).
# EMBED_GPU_MEM_GB: the queue estimate. Live activations of one fast-reid R50-NL forward, measured on the CPU: 10.8 MB per
# crop (2.8 GB at batch 256); the models run one after the other; + inputs (~0.4 GB) and weights (0.2 GB) = about
# 3.5 GB. EMBED_MAX_GPU_GB: the hard cap (torch.cuda.set_per_process_memory_fraction): beyond it the job fails
# loudly. (A first trial with cudnn.benchmark on peaked at 23 GB allocated: its algorithm search; now off by default.)
# Ranking copy (de2.appearance / propose.links): EMBED_RANK_DIM dimensions of an uncentred truncated SVD fitted on
# EMBED_PCA_SAMPLE vectors.
# ---------------------------------------------------------------------------------------------------------------
EMBED_CHUNK_CROPS = 8192
EMBED_INFLIGHT_CHUNKS = 4
EMBED_BATCH = 256
EMBED_PROCESSES = 8
EMBED_CROPS_PER_S_ESTIMATE = 400
EMBED_GPU_MEM_GB = 6
# EMBED_MINUTES: the queue estimate of one recording's pass: felix 12-22 (one hour, 1.16 M clear views, both models)
# took 31.6 min on the 4090 on 2026-12-12, beside another job.
EMBED_MINUTES = 60
# A finished pass whose vectors cover less than this share of the views it would embed now is void (the detections
# changed under it: de2.redetect gives every matched detection a new observation, which voids its vector): embed.run
# sets it aside and plans afresh, embed.status calls it stale, the reid stage queues a fresh pass (found 2026-12-12: felix 12-22 and 12-23 17:30 at 0.1% after their
# re-detection, unnoticed: the pass's marker stayed).
EMBED_MIN_CURRENT_SHARE = 0.9
EMBED_MAX_GPU_GB = 8
# The pass stops (non-zero exit) when no crop has arrived for this long (a stuck decoder must not hold the queue's slot).
EMBED_STALL_MINUTES = 10.0
EMBED_RANK_DIM = 256
EMBED_PCA_SAMPLE = 200_000

# suspects.py (Work page, "both are right": which tracklet to look at first). A switch inside a tracklet: the best
# split of its appearance vectors, each side >= SUSPECT_MIN_SIDE vectors, is named when 1 - cosine >= _APPEARANCE_SHOWN;
# a box jump between consecutive detections (centre shift in box heights + |log height ratio|) when >= _JUMP_SHOWN.
# A tracklet in the wrong person: named when its identity's pose (measured without it) agrees at < _ATTACH_SHOWN of
# the compared instants. Named by both statements' sides adds SUSPECT_BOTH_SIDES to the score.
SUSPECT_MIN_SIDE = 3
SUSPECT_APPEARANCE_SHOWN = 0.15
SUSPECT_JUMP_SHOWN = 0.8
SUSPECT_JUMP_WEIGHT = 0.5
SUSPECT_ATTACH_SHOWN = 0.5
SUSPECT_BOTH_SIDES = 0.5
# Work page splitter: crops per strip (coarse over the whole tracklet, then each zoom step).
SPLIT_STRIP_CROPS = 24
# A tracklet's image strip (GET edit/strip): a fold ("N between") never hides fewer than this many images; a smaller
# gap between two shown images is shown whole. The owner's value (2026-12-10, after a labeler found folds of 3-4
# images around the place a change prompt points at only added steps): "never fewer than 10 photos between the
# magnifiers, so that there are no small folded parts".
STRIP_FOLD_MIN = 10

# ---------------------------------------------------------------------------------------------------------------
# edits.py / prompts (docs/REDESIGN.md section 12; appended by the edit-tools server builder, 2026-11-27)
# ---------------------------------------------------------------------------------------------------------------
# "Someone else" on one image routes to the tracklet tool ("not this person" on its tracklet); a tracklet with at least
# EDIT_SPLIT_FIRST_DETS detections opens Split first (a long tracklet more likely changes person than is all wrong).
EDIT_SPLIT_FIRST_DETS = 60
# What a page is shown: detections per earlier statement, per tracklet of a chain, per tracklet of a person's tracks
# view (evenly spread usable ones), per tracklet of a detached group; alternatives besides the suggestion per group.
EDIT_SEEN_SHOWN = 6
EDIT_CHAIN_DETS = 2
# The chain's evidence per link (docs/REDESIGN.md 12.2, the chain view): at most EDIT_CHAIN_SEEN seen detections per
# side of a person's statement (those inside the two tracklets the link joins first). A machine link's score is said as
# a strength (labelers never see the number): strong from EDIT_CHAIN_STRONG, fair from EDIT_CHAIN_FAIR, else weak.
EDIT_CHAIN_SEEN = 4
EDIT_CHAIN_STRONG = 0.8
EDIT_CHAIN_FAIR = 0.5
EDIT_PERSON_SAMPLES = 8
EDIT_GROUP_THUMBS = 2
EDIT_ALTERNATIVES = 3
# A group with no 3D overlap is suggested its best propose.links candidate when p >= EDIT_LINK_MIN_P (never committed
# by the machine: a link is a guess, an attach that propose.decisive holds is a measurement).
EDIT_LINK_MIN_P = QUESTION_MIN_P
# The follow-up is computed after the commit (a background thread per recording): an attach measures the group's
# EDIT_GROUP_ATTACH_TRACKLETS largest tracklets (by clear detections; felix 2026-11-27: one detach left a group of 498
# tracklets, 19 s to measure them all), never the group's own identity nor one a person said it is not. When the
# objects involved changed while it was computed it is computed again, at most EDIT_FOLLOWUP_RETRIES times; results of
# the last EDIT_FOLLOWUP_KEPT answers are kept for GET edit/follow-up.
EDIT_GROUP_ATTACH_TRACKLETS = 6
EDIT_FOLLOWUP_RETRIES = 2
EDIT_FOLLOWUP_KEPT = 500
# What fell off with an answer (tracklets of the person that hung on the moved ones alone) is said in the result line:
# a part of at least EDIT_FALLOFF_LARGE_DETS detections as "the person is now two people", smaller ones together
# (felix natively regrouped 2026-11-29: large fall-off parts have a median of 75 tracklets on 6 cameras).
EDIT_FALLOFF_LARGE_DETS = 1000
# What happens to the others (docs/REDESIGN.md 15): per group a few images (the largest tracklets' middle views) and at
# most OTHERS_ROWS rows to look inside (each with its image; ticking one makes it the person's own statement, capped
# like the look-alike pre-ticks); a group whose default moves more detections than what the person selected, or at
# least EDIT_FALLOFF_LARGE_DETS, is LARGE: drawn first and said in the summary and on the "Do it" button.
OTHERS_SAMPLES = 4
OTHERS_ROWS = 30
# The most groups a request may carry choices for. Only a bound on the request's size: the partition makes one group
# per piece with no cap of its own (at most one per tracklet of the person), and a commit names every group the page
# showed. (The earlier bound of 64 refused every commit on a person with more pieces: felix 12-23 Person 8 showed 425
# on 2026-12-08.)
OTHERS_MAX_GROUPS = 10000
# The most targets / detections one request may name.
EDIT_MAX_TARGETS = 500
EDIT_MAX_DETS = 5000
# A move's statement side (edits._person_side): the person's card images the edit bar shows with "Not this person" /
# "Belongs to" - the same few summary images the split session shows with "stays" (k=4 there, minus the target's).
EDIT_CARD_MAX = 6
# Prompts (12.4) "a tracklet that may change person": tracklets with >= PROMPT_CHANGE_MIN_DETS detections of the
# PROMPT_CHANGE_IDENTITIES largest identities are ranked by de2.suspects.switch_rank, at most PROMPT_CHANGE_SCAN new
# tracklets per prompt/next call (the ranks are cached per tracklet, so the list fills over a few calls and a call
# stays fast). One is asked only when suspects names a reason and its score (appearance change 1 - cos +
# SUSPECT_JUMP_WEIGHT x min(1, jump / 2)) is at least PROMPT_CHANGE_MIN_SCORE: a box jump alone scores at most 0.5 and
# is not enough (scratch golden @refix, 2026-11-27: 231 long tracklets of the 8 largest identities have a box jump
# above SUSPECT_JUMP_SHOWN - occlusions - against 8 compare prompts). Leverage = the clear detections of the smaller
# side of the suggested place x min(1, score) / QUESTION_SECONDS["cut"] (a switch settles the part that leaves).
PROMPT_CHANGE_MIN_DETS = QUESTION_CUT_MIN_DETS
PROMPT_CHANGE_IDENTITIES = QUESTION_REFERENCES
PROMPT_CHANGE_SCAN = 8  # about 3 ms each on felix (2026-11-27): a prompt/next call stays well under 300 ms
PROMPT_CHANGE_MIN_SCORE = 0.6

# ---------------------------------------------------------------------------------------------------------------
# looks.py: what the edit tools' pages show to decide with (docs/REDESIGN.md 12.5; the pages builder, 2026-11-28)
# ---------------------------------------------------------------------------------------------------------------
# A person's thumbnails: LOOK_THUMBS_KEPT detections nearest the person's mean appearance vector, per camera, spread
# over time, chosen among the LOOK_THUMB_KEEP share of each camera's detections nearest that mean (never an outlier);
# with fewer than LOOK_THUMB_MIN_VECTORS vectors, clear views spread over time. Cached for LOOK_CACHE_KEPT identities.
LOOK_THUMBS_KEPT = 6
LOOK_THUMB_KEEP = 0.5
LOOK_THUMB_MIN_VECTORS = 3
LOOK_CACHE_KEPT = 4000
# identities whose content digest (looks.identity_key) is kept until a commit changes them
LOOK_IDENTITY_KEYS_KEPT = 50000
# A person's looks (appearance.split_looks; clothing changes): the tracklet means (>= LOOK_MIN_VECTORS vectors) split in
# two by appearance count as two looks only when the split is a change in time - before and after, at most
# LOOKS_MAX_MISPLACED of the tracklets on the wrong side, every middle instant of the earlier side before every one
# of the later (never two looks at one instant) - the two sides are >= LOOKS_MIN_SEP apart (1 - cosine), the
# smaller has >= LOOKS_MIN_SHARE of the vectors, and each side is >= LOOKS_MIN_TRACKLETS tracklets on >= LOOKS_MIN_CAMERAS
# cameras (a wrong person mixed in is usually one tracklet in one camera). A look is split again the same way, up to
# LOOKS_MAX looks; people with fewer than LOOKS_MIN_PERSON_TRACKLETS such tracklets have one look. Measured on felix
# 12-23 (59 reviewed people, recording model, 2026-12-03, experiments/reid_outfit_change): 6 people pass (11, 13, 16,
# 20, 34, 51), checked by eye on contact sheets: a jacket and bag on leaving, a mid-session change, one seated at the
# front desk then walking; at most 3 misplaced tracklets each (13: 3 of 144, one of them likely a wrong tracklet - it
# stays in "Look at these first"). Failing: a view through a rack (36: 5 tracklets, 2 cameras, interleaved), one-camera
# groups (17), 3 of 16 misplaced (54), a weak split (41: 0.14). Golden @refix: nobody passes. Scoring a tracklet by the
# best of a person's looks instead of the mean (eval_looks.py, leave one tracklet out): the right person first 70% ->
# 91% for the 6, 88.2% -> 88.0% for the others, golden unchanged. Each look's card shows LOOKS_THUMBS images.
LOOKS_MIN_SEP = 0.15
LOOKS_MIN_SHARE = 0.10
LOOKS_MAX_MISPLACED = 0.05
LOOKS_MIN_TRACKLETS = 2
LOOKS_MIN_CAMERAS = 2
LOOKS_MAX = 3
LOOKS_MIN_PERSON_TRACKLETS = 4
LOOKS_THUMBS = 4
# Looks a person answers for (appearance.split_looks ``said`` / ``ask``; looks.said_looks; questions kind ``looks``):
# a split the tests above refuse only for its size or a few tracklets on the wrong side (the smaller side's share has
# no floor, at most LOOKS_ASK_MAX_MISPLACED on the wrong side; LOOKS_MIN_SEP, the order in time and LOOKS_MIN_TRACKLETS
# on LOOKS_MIN_CAMERAS still hold) is not used until a person answers it: it is asked ("Did <name> change clothes?").
# Measured 2026-12-13 on the state then: 12-22 +5 people (2 automatic), 12-23 17:30 +8 (7 automatic; Person 3's arrival
# jacket among them, 0.4% + 1.0% of its vectors), golden @refix none. A person's yes makes each change a look boundary
# (LOOKS_MAX_SAID looks at most: a heavy jacket, a sweater, a shirt, the jacket again); a no keeps the machine from
# making a change within LOOKS_SAID_TOL instants of it. Answers about one change are matched within LOOKS_SAID_TOL
# (a boundary is the middle between two looks' tracklets, so it moves a little as tracklets join or are cut).
LOOKS_ASK_MAX_MISPLACED = 0.10
LOOKS_MAX_SAID = 4
LOOKS_SAID_TOL = 600
# "Look at these first": a tracklet with >= LOOK_FIRST_MIN_DETS detections and >= LOOK_MIN_VECTORS vectors whose
# mean is far from the rest of its person: cosine distance >= max(LOOK_FIRST_MIN_DIST, median + LOOK_FIRST_MAD x MAD of
# the person's tracklets; with looks, the rest of the look its time falls in); at most LOOK_FIRST_SHARE of them; the 3D
# agreement (propose.attach, the person measured
# without it) is added for the first LOOK_ATTACH_MAX.
LOOK_MIN_VECTORS = 3
LOOK_FIRST_MIN_DETS = 10
LOOK_FIRST_MIN_DIST = 0.12
LOOK_FIRST_MAD = 3.0
LOOK_FIRST_SHARE = 0.08
LOOK_ATTACH_MAX = 6
# Where a set of tracklets may go: propose.attach over its LOOK_SUGGEST_ATTACH largest tracklets (candidates with
# >= LOOK_SUGGEST_MIN_MATCH matching instants), and people with >= LOOK_SUGGEST_MIN_CLEAR clear detections whose mean
# vector is within cosine LOOK_SUGGEST_MIN_SIM of the set's; at most LOOK_SUGGEST_LIMIT cards.
LOOK_SUGGEST_ATTACH = 3
LOOK_SUGGEST_MIN_MATCH = 3
LOOK_SUGGEST_MIN_CLEAR = 20
LOOK_SUGGEST_MIN_SIM = 0.6
LOOK_SUGGEST_LIMIT = 12
# Gaps of a person: fragments seen within LOOK_GAP_PAD_S of the gap; one starting (ending) within LOOK_GAP_NEAR_S of
# where the person was last (first) seen, in that camera, gains LOOK_GAP_CONTINUITY; one seen by a camera that sees
# the person gains LOOK_GAP_CAMERA; one seen in the same camera at >= LOOK_GAP_CLASH common instants is a second object.
LOOK_GAP_PAD_S = 5.0
LOOK_GAP_NEAR_S = 10.0
LOOK_GAP_CONTINUITY = 0.3
LOOK_GAP_CAMERA = 0.05
LOOK_GAP_CLASH = 3
LOOK_GAP_LIMIT = 12
# Fragment cards (docs/REDESIGN.md 12.10) list their first LOOK_FRAGMENT_TRACKLETS tracklets and show
# LOOK_FRAGMENT_IMAGES images (one row at three quarters of the small image height: 5 at half height were too small to
# tell who it is), "More images" LOOK_MORE_IMAGES: one per tracklet (spread over them when there are more), the rest
# spread over time and cameras (looks._images).
LOOK_FRAGMENT_TRACKLETS = 4
LOOK_FRAGMENT_IMAGES = 4
LOOK_MORE_IMAGES = 16
# Split parts whose mean vectors are within cosine LOOK_PARTS_SAME get the same label; the 3D check measures at most
# LOOK_PARTS_CANDIDATES identities per label.
LOOK_PARTS_SAME = 0.8
LOOK_PARTS_CANDIDATES = 12

# ---------------------------------------------------------------------------------------------------------------
# lookalikes.py: the Person page's "Add look-alike pieces" (a labeler's button; owner's decision 2026-12-11)
# ---------------------------------------------------------------------------------------------------------------
# A FRAGMENT (an identity with < LOOKALIKE_FRAGMENT_MAX_DETS usable detections that no human `same` link holds) joins
# the PERSON (>= LOOKALIKE_FRAGMENT_MAX_DETS) whose look it is closest to, when that is the page's person, the cosine is
# >= LOOKALIKE_MIN_COS and the two are never seen at one instant in one camera. Looks are compared on STRICT views
# only: a clear view (the clear-view rule: not cut by the border, tall enough, no other kept box covering more than
# LINK_RANKING max_overlap = 20% of it, which also bounds the IoU with every other box at 0.2) with ALL
# LOOKALIKE_MIN_JOINTS joints at peak >= LOOKALIKE_JOINT_PEAK (a full pose, no occlusion), and a vector of the
# GENERIC model (pretrained; nothing learned from the recording, so the measured thresholds hold everywhere). A
# fragment needs >= LOOKALIKE_MIN_VIEWS strict views; a person's look is the mean over the strict views (at most
# LOOKALIKE_PERSON_VIEWS, spread) of its look tracklets: those a labeler's `same` holds, and every other tracklet whose
# own look (<= LOOKALIKE_TRACKLET_VIEWS strict views) has cosine >= LOOKALIKE_TRACKLET_MIN_COS with the person's
# (owner 2026-12-12: the button press is the labeler's check; "same" answers are not always asked). Looks from
# confirmed tracklets only (until 2026-12-12) gave 12 / 15 / 16 of 23 persons a look and joined 2,408 / 2,357 / 887
# detections; from these look tracklets (this module) 20 of 23, 3,073 / 3,062 / 1,050, none wrong, and no look took a
# detection of another person (all tracklets untrimmed: up to 2.1%; scratch refresh_1222/lk_src.py). Measured (confirmed only) on golden @refix (2026-12-11, scratch
# refresh_1222/lk_cos.py, this module on the State): 10 / 25 / 50% of the human answers kept at random, the rest
# hidden: at cosine >= 0.80 2,408 / 2,357 / 887 detections joined, NONE to a wrong person; at 0.70 246 / 16 / 16 of
# 3,366 / 3,685 / 1,381 went to a wrong person (one piece of 237 detections at 0.78 at 10%). IoU 0.1 instead of the
# clear-view rule's 20% coverage changed nothing; without the full-pose filter (scratch app_amp.py) 19 of 5,394 at 0.70.
LOOKALIKE_FRAGMENT_MAX_DETS = 1000
LOOKALIKE_MIN_COS = 0.80
LOOKALIKE_MIN_JOINTS = 17
LOOKALIKE_JOINT_PEAK = 0.3
LOOKALIKE_MIN_VIEWS = 3
LOOKALIKE_PERSON_VIEWS = 600
LOOKALIKE_TRACKLET_MIN_COS = 0.70
LOOKALIKE_TRACKLET_VIEWS = 60
LOOKALIKE_MIN_VECTOR_SHARE = 0.5  # vectors of fewer of the clear views: "appearance not ready" (embed.py)
LOOKALIKE_MODEL = "generic"
LOOKALIKE_THUMBS = 4

# ---------------------------------------------------------------------------------------------------------------
# reid_train.py (the recording's own re-identification model trained from the de2 state; appended by the re-id
# builder, 2026-11-28). Positives are cross-camera pairs of detections at one instant that can hardly be a
# mis-association (owner, 2026-11-28), within parts that geometry or a person vouches for; every filter is counted.
# ---------------------------------------------------------------------------------------------------------------
# Which machine links may make a training part is each rule's own declaration (de2.grouping.rules.SIMULTANEOUS and
# grouping.rules.IMPORTED / the recovery's RULE_SIMULTANEOUS), not a list here. A sample smaller than REID_MIN_CLASSES usable
# classes or REID_MIN_CROPS crops is a failure (the stage that removed everything is named), never trained on.
REID_MIN_CLASSES = 20
REID_MIN_CROPS = 1000
# 2. Clear views and keypoints: both boxes not cut by the border (REID_BORDER_PX), at least REID_MIN_HEIGHT_PX tall
# (the clear-view height), no other kept box of the frame overlapping it at all; >= REID_MIN_JOINTS of 17 joints with
# confidence >= JOINT_PEAK (the old engine's "reliable") in each, >= REID_MIN_JOINTS common; the triangulated joints'
# median reprojection residual (1280-scale px, both views) <= REID_RESIDUAL_SHARE x MAX_REPROJECTION_PX and their
# REID_RESIDUAL_HIGH_Q quantile <= MAX_REPROJECTION_PX; ray angle at the hips >= REID_MIN_ANGLE_DEG; in front of both
# cameras; hip height in RECOVER_ROOT_Z_RANGE_IN (inches).
REID_BORDER_PX = 4.0
REID_MIN_HEIGHT_PX = CLEAR_MIN_HEIGHT_PX
REID_MIN_JOINTS = 12
REID_RESIDUAL_SHARE = 0.25
REID_RESIDUAL_HIGH_Q = 0.9
REID_MIN_ANGLE_DEG = 15.0
# 1. No competitor: the best other pairing of either detection in the same two cameras at that instant (>=
# REID_COMPETITOR_MIN_JOINTS common joints) has a median residual > max(MAX_REPROJECTION_PX, REID_COMPETITOR_RATIO x
# the pair's); and no other part's triangulated hip centre at that instant projects within REID_PROJECTED_MARGIN_H box
# heights of either detection's box.
REID_COMPETITOR_MIN_JOINTS = 5
REID_COMPETITOR_RATIO = 3.0
# (only to save time: pairs whose hips do not meet within this many px are not tested further as competitors)
REID_PREFILTER_PX = 3 * MAX_REPROJECTION_PX
REID_PROJECTED_MARGIN_H = 0.25
# 3. Stability: the pair (same two tracklets) passes 1-2 over a run of >= REID_RUN_MIN_INSTANTS instants (gaps of at
# most REID_RUN_MAX_GAP), neither tracklet passes 2 with another tracklet of the other camera inside the run (no flip),
# and the instant is >= REID_MARGIN_INSTANTS from the run's ends, from either tracklet's first / last instant and from
# a box jump along either tracklet (centre shift in box heights + |log height ratio| > REID_JUMP_MAX between
# consecutive detections: a possible change of person; the appearance-based suspects are NOT used - that would let
# the base model choose).
REID_RUN_MIN_INSTANTS = 30
REID_RUN_MAX_GAP = 2
REID_MARGIN_INSTANTS = 10
REID_JUMP_MAX = 0.5
# Veto by the generic model (gross errors only): a pair is dropped when its generic cosine is below the
# REID_VETO_PERCENTILE percentile of the cosines of the pairs that passed 1-3 in the same camera pair (needs the dense
# generic vectors). Never adds a pair. OFF (0): on golden @refix, at 1 it dropped 101 of 9,604 pairs; the 11 with a
# reference were all one person, and 30 rendered were hard views (behind a post, back vs front, overlay text), no
# mis-association - the filters before it had already left 0 contamination.
REID_VETO_PERCENTILE = 0.0
# Classes: a run is cut into windows of REID_CLASS_WINDOW_INSTANTS; the windows of runs sharing a detection at an
# instant (3+ views) are one class. Crops: the pairs' detections at instants t % REID_STEP_INSTANTS == 0 (windows are
# short and certified instants few: golden @refix keeps 9,503 pairs; every 10th instant gave 744 crops, every 2nd
# about five times that), classes with 3+ views first when more than max_crops. Within-camera positives exist only inside a class (<= one window apart).
REID_CLASS_WINDOW_INSTANTS = 100
REID_STEP_INSTANTS = 2
# Negatives: two classes whose triangulated hip centres at >= APART_MIN_INSTANTS common instants are more than
# APART_M apart (median), or a human "different" between their tracklets.
REID_HOLDOUT_SHARE = 0.2
REID_RECIPE_OVERRIDES: dict = {}
# Training: epochs of REID_EPOCH_STEPS steps (the old 1500 steps = 6 epochs), a checkpoint after each and every
# REID_CHECKPOINT_MINUTES; GPU memory cap; crops cut in chunks of REID_CROP_CHUNK.
REID_EPOCH_STEPS = 250
REID_CHECKPOINT_MINUTES = 5.0
REID_MAX_GPU_GB = 8.0
REID_CROP_CHUNK = 1024
# reid-eval: time-gap bins (s) and pairs drawn per bin.
REID_EVAL_GAPS_S = (0.0, 10.0, 60.0, 300.0)
REID_EVAL_PAIRS = 4000

# ---------------------------------------------------------------------------------------------------------------
# GROUP_* / TWO_VIEW_* / CONSISTENT_*: the first grouping (de2/grouping/, the grouping builder, 2026-11-28). Values
# start from the old engine's measured RECIPE; a value changed from it says why (measurement in the grouping report).
# ---------------------------------------------------------------------------------------------------------------
# Two-view evidence (old RECIPE geometry / association, data_engine.solve.evidence): residual in accept units
# u = px / max(5 px, 0.025 x box height) (1280-scale); a sample needs >= 5 common body joints; implausible: behind a
# camera (fewer than 75% of the joints in front), torso below -30 in, body centre above the highest camera or more
# than 150 in outside the cameras' footprint.
TWO_VIEW_ACCEPT_PX = 5.0
TWO_VIEW_ACCEPT_REL = 0.025
TWO_VIEW_MIN_JOINTS = 5
TWO_VIEW_U_CLIP = 12.0
TWO_VIEW_FRONT_SHARE = 0.75
TWO_VIEW_FLOOR_IN = -30.0
TWO_VIEW_ROOM_MARGIN_IN = 150.0
# CONSISTENT_CONTRADICT: the grouping's "contradicted" (grouping/commit.py: at most this share within 4 accept units).
# CONSISTENT_MAX_INSTANTS: the two-view part of ``Geometry.measure`` reads at most this many common instants, evenly
# spread. CONSISTENT_MIN_SAMPLES is no longer read (the check's pooled count, replaced by APART_MIN_SECONDS per camera
# pair); it stays only because the group stage's recorded settings name every CONSISTENT_* value.
CONSISTENT_MIN_SAMPLES = 10
CONSISTENT_CONTRADICT = 0.5
CONSISTENT_MAX_INSTANTS = 200
# Partition (de2.grouping.partition): a raw tracklet is cut where either Autofit pass changes its track id and, only
# where Autofit is silent (no id on one side), where the tracker bridged more than GROUP_CUT_GAP_S or the box jumps by
# more than GROUP_CUT_JUMP (centre shift in box heights + |log height ratio|). Since 2026-12-04 (owner): cut everywhere,
# these two cut one verified person 1,322 times on golden and added no needed cut.
GROUP_CUT_GAP_S = 1.0
GROUP_CUT_JUMP = 0.75
# Trims (de2.grouping.trim): a remembered cut point is used where a conflict needs it - a side's conflicting
# detections all in pieces of at most GROUP_TRIM_MAX_PIECE detections costing at most GROUP_TRIM_SHARE of that
# side; the grouping repeats proposers + trims at most GROUP_TRIM_ROUNDS times.
GROUP_TRIM_MAX_PIECE = 20
GROUP_TRIM_SHARE = 0.25
GROUP_TRIM_ROUNDS = 2
# Pair evidence: cross-camera detection pairs whose torso-centre rays pass further apart than GROUP_PREFILTER_IN are
# counted as far samples without the joint-by-joint test (a body is ~20 in wide: no such pair is within the gate).
GROUP_PREFILTER_IN = 40.0
# autofit: tracklets of different cameras that BOTH passes hold in one track at >= this many common instants (old
# Constraints.external_min_common). Score = min(common, GROUP_AUTOFIT_CAP) / GROUP_AUTOFIT_CAP.
GROUP_AUTOFIT_MIN_COMMON = 5
GROUP_AUTOFIT_CAP = 50
# geometry (old association, solve/cluster.agglomerate): a tracklet pair is a candidate with >= GROUP_MIN_SAMPLES
# samples of which >= GROUP_SUPPORT lie within 2 accept units (plausible); the pooled evidence of the two groups must
# hold the same; a rival (another candidate of either tracklet that taking this one excludes) is comparably good unless
# its pooled share is GROUP_MARGIN lower, or this one has >= GROUP_STRONG within 1 unit and the rival's mean u is more
# than 2 x this one's + 0.25. Score = pooled share within 2 units.
GROUP_MIN_SAMPLES = 10
GROUP_SUPPORT = 0.8
GROUP_MARGIN = 0.25
GROUP_STRONG = 0.8
# Elimination: at most this many commit rounds per rule (each commits the unambiguous candidates whose groups no earlier
# commit of the round touched, then rivals are judged again on the new groups).
GROUP_MAX_ROUNDS = 40
# colocated (old recover.merge_colocated): identities measured at >= GROUP_COLOCATED_MIN_INSTANTS common instants with
# median root distance <= GROUP_COLOCATED_M and 80th percentile <= GROUP_COLOCATED_P80_M.
GROUP_COLOCATED_MIN_INSTANTS = 10
GROUP_COLOCATED_M = 0.254
GROUP_COLOCATED_P80_M = 0.457
# handoff (old recover.merge_handoffs): the later identity's first measured instant within GROUP_HANDOFF_OVERLAP before
# / GROUP_HANDOFF_GAP after the earlier's last, the two positions (median of 3) within GROUP_HANDOFF_M, and no other
# identity ending / beginning within GROUP_HANDOFF_CLEAR_M of them in that window (unique both ways). Sync instants, m.
GROUP_HANDOFF_OVERLAP = 15
GROUP_HANDOFF_GAP = 10
GROUP_HANDOFF_M = 0.508
GROUP_HANDOFF_CLEAR_M = 1.016
# handoff and continuation also test the identities' measured segments (grouping.rules.segments): an identity's
# measured instants split where they jump by more than GROUP_SEGMENT_GAP sync instants (1 s); a link between two
# segments of one identity is dropped.
GROUP_SEGMENT_GAP = 10
# attach: propose.attach's vote and propose.decisive (ATTACH_*), for tracklets alone in their identity with at least
# ATTACH_MIN_INSTANTS usable instants; the identity's pose also from up to GROUP_ATTACH_REACH instants earlier / later
# where it has none of its own (old refine.temporal_reach_frames).
GROUP_ATTACH_REACH = 10
# continuation (old solve/identity.link_components): identities with >= GROUP_CONT_MIN_MEASURED measured instants;
# the only continuation in both directions within GROUP_CONT_GAP_S and GROUP_CONT_RADIUS_M + GROUP_CONT_SPEED_MPS x gap,
# never farther than GROUP_CONT_MAX_M; or the same spot (GROUP_SPOT_M) within GROUP_SPOT_GAP_S, the only one within
# GROUP_SPOT_CLEAR_M both ways, nobody else measured within GROUP_SPOT_CLEAR_M of the spot in between. Never two
# identities whose spans overlap. Score = 1 - distance / (2 x the radius that admitted it), at least 0.05.
GROUP_CONT_MIN_MEASURED = 5
GROUP_CONT_GAP_S = 5.0
GROUP_CONT_RADIUS_M = 0.75
GROUP_CONT_SPEED_MPS = 2.0
GROUP_CONT_MAX_M = 1.5
GROUP_SPOT_GAP_S = 60.0
GROUP_SPOT_M = 0.4
GROUP_SPOT_CLEAR_M = 1.0
# The 3D rules (colocated, handoff, attach, continuation) are repeated while a round still joins, at most this often.
GROUP_REFINE_ROUNDS = 6
# Threads for the identities' 3D positions (triangulation is numpy work that releases the GIL in parts).
GROUP_THREADS = 8
# Alignment self-check (grouping.json 'alignment'; it corrects nothing): per camera and GROUP_ALIGN_BLOCK_S block, up to
# GROUP_ALIGN_PAIRS tracklet pairs with >= GROUP_ALIGN_MIN_SAMPLES samples and >= GROUP_ALIGN_SUPPORT within 2 units are
# re-tested with the camera shifted by up to +-GROUP_ALIGN_SHIFTS instants; flagged when a shift's median residual is
# below GROUP_ALIGN_FLAG x that of shift 0.
GROUP_ALIGN_BLOCK_S = 300.0
GROUP_ALIGN_MIN_SAMPLES = 30
GROUP_ALIGN_SUPPORT = 0.9
GROUP_ALIGN_SHIFTS = 10
GROUP_ALIGN_PAIRS = 40
GROUP_ALIGN_FLAG = 0.8
# propose: the proposers' index is first built in batches of PROPOSE_BUILD_BATCH identities, each under the State's
# lock (the pages and answers wait at most one batch; felix 2026-11-28: the whole build under one lock took minutes).
PROPOSE_BUILD_BATCH = 200
# derived state (de2.derived, docs/REDESIGN.md 5a): how many epochs' change records the State keeps (a cache stamped
# earlier is recomputed), and the bounds of the caches (entries, or rows of positions).
STATE_CHANGE_LOG = 20000
POSITIONS_CACHE_ROWS = 1_000_000  # content-keyed positions of groups (~290 B a row: <= ~0.3 GB)
MEASURE_CACHE_PAIRS = 20_000  # content-keyed results of Geometry.measure (a few KB each at most)
TORSO_MEMO_ROWS = 2_000_000  # torso-only triangulations of the checks (memory only): dropped whole beyond this
LINKS_CACHE_KEPT = 20000  # propose.links_cached entries (identities)
ATTACH_CACHE_KEPT = 50000  # the questions' attach candidates of lone tracklets
IDENTITY_CACHE_KEPT = 20000  # per-identity values (done, change pools, purity, prompts' crops)
TRACKLET_CACHE_KEPT = 200000  # per-tracklet content-keyed values (appearance sums, change ranks)
DESCRIPTORS_BYTES = 96 * 2**20  # the proposers' appearance descriptors next to a gap (a few KB each)

# ---------------------------------------------------------------------------------------------------------------
# pipeline/ (a new recording from its videos to a workspace a labeler can open; appended by the pipeline builder,
# 2026-11-28; docs/REDESIGN.md section 2)
# ---------------------------------------------------------------------------------------------------------------
# Wall-clock limit of each stage's child process (seconds; killed with its workers when exceeded, the stage is then
# `failed` with the message). Measured (felix hour, CPU): ingest 1-6 min (Drive catalog scan), calibration 1-3 min,
# align 2-3 min, tracklets 1-2 min, autofit 3-4 min (with look-ahead ~15 min per pass), group 6-12 min, warm 2-5 min.
PIPELINE_TIMEOUT_S = {"ingest": 3600, "detect": 600, "calibration": 2400, "align": 3600, "tracklets": 2400,
                      "autofit": 5400, "group": 7200, "reid": 3600, "warm": 3600}
# The library's check of an admin's corrected offset (check_correction: the changed windows), seconds.
PIPELINE_VERIFY_TIMEOUT_S = 1800
# Autofit's identity mode (the native tracker's AssignmentHints; measured 2026-12-10 on golden against the refix truth
# and on felix 12-22, C:/data_engine_data/_scratch/autofit_hints/RESULTS.md). On a recording with human statements the
# autofit stage gives Autofit every usable detection's identity: a detection is forced onto its identity's track within
# GATE x Autofit's match threshold, or anyway after REANCHOR_AFTER frames in which that track took none of them; a
# track never takes another identity's detection. Gate 3 + 1 frame: golden wrong-person share 0.29% -> 0.14% of the
# labelled detections at -0.4 points of coverage; 12-22 track ids 411 -> 114 (forward).
AUTOFIT_IDENTITY_GATE = 3.0
AUTOFIT_IDENTITY_REANCHOR_AFTER = 1
# Autofit's look-ahead at close calls (the native LookaheadTracker; both passes): at a match whose margin is below
# DELTA it also tries the frame without that match and keeps whichever of the two rolls out cheaper over FRAMES frames.
# FRAMES = 0: off. Measured 2026-12-10 with identity mode (gate 3 + 1 frame), both passes as the grouping combines them,
# against de2's identities in held-out 60 s blocks of felix 12-22: disagreement 0.183% -> 0.164% at the same coverage
# (golden, no identities: 0.19% -> 0.14%); about 2.7x the CPU time of a pass (12-22: ~6 -> ~16 min per pass, five at a
# time). C:/data_engine_data/_scratch/autofit_hints/RESULTS.md.
AUTOFIT_LOOKAHEAD_FRAMES = 10
AUTOFIT_LOOKAHEAD_DELTA = 0.10
# The group stage replaces a recording's state.sqlite3 and arrays: how long it waits for a running server to release
# them (de2.web.app checks for the rebuild marker on every request to the recording and every
# PIPELINE_RELEASE_CHECK_S seconds), in seconds.
PIPELINE_RELEASE_TIMEOUT_S = 120
PIPELINE_RELEASE_CHECK_S = 2.0
# Reset to the pristine state (de2.reset, docs/REDESIGN.md 19.5): how long the exchange waits for the state's files to
# be free after the server was asked to release them (the server answers within PIPELINE_RELEASE_CHECK_S; a request in
# flight may hold them a little longer; the labeler sees "being prepared" meanwhile, so far shorter than the
# pipeline's limit), and how recent a draft job's progress must be to count as "a draft is being built" (the job
# writes progress every few seconds; an older unfinished one was interrupted). Seconds.
RESET_RELEASE_TIMEOUT_S = 60
RESET_DRAFT_FRESH_S = 300
# The owner wants a person to validate every machine-proposed alignment at ingestion. True: a generation in which no
# stretch is flagged (the gate, ALIGN_* below) is confirmed by the gate (logged as such); False (default): it waits.
ALIGN_AUTO_CONFIRM = False
# The visual check of a stretch: moments with sharp motion (a wrist or ankle moving >= ALIGN_CHECK_MIN_SPEED box
# heights per frame, seen by two cameras whose torsos agree within ALIGN_CHECK_MATCH_PX of the epipolar lines), the
# best ALIGN_CHECK_MOMENTS per stretch, shown at shifts -ALIGN_CHECK_SHIFT..+ALIGN_CHECK_SHIFT frames; epipolar curves
# sampled at ALIGN_CHECK_DEPTHS depths between ALIGN_CHECK_DEPTH_IN (inches). A stretch without such a moment shows
# the fastest matched people below ALIGN_CHECK_MIN_SPEED, and without any matched person the whole frames
# (alignment._find_moments).
ALIGN_CHECK_MIN_SPEED = 0.04
ALIGN_CHECK_MATCH_PX = 25.0
ALIGN_CHECK_MOMENTS = 3
ALIGN_CHECK_SHIFT = 2
ALIGN_CHECK_DEPTHS = 48
ALIGN_CHECK_DEPTH_IN = (20.0, 1500.0)
# Calibration: mount-check samples per camera (the old stage's SAMPLES); statuses that need the admin.
CALIBRATION_SAMPLES = 9
CALIBRATION_ATTENTION = ("shifted", "moved", "inconclusive")
# GPU stages are submitted by the orchestrator through the owner's queue (never run here): estimates for gpuq submit.
# detect: RF-DETR 2XL + ViTPose-H one pass (TensorRT), frames per minute measured on the 4090 by the old engine.
DETECT_GPU_MEM_GB = 12
DETECT_FRAMES_PER_MINUTE = 1500
REID_FINETUNE_GPU_MEM_GB = 8
REID_FINETUNE_MINUTES = 60
# The alignment page lists a stretch that begins with a step of at least ALIGN_LOOK_STEP frames for a look (the
# visual check) even when the library does not flag it (e.g. after a file join).
ALIGN_LOOK_STEP = 2


# suggested selections (docs/REDESIGN.md 13): thresholds as measured on golden (2026-11-28/29), to be re-measured on use
LOOKALIKE_PRE_COS = 0.75        # B: a pre-ticked look-alike is this similar to the flagged tracklet...
LOOKALIKE_PRE_REL = 0.10        # ...and this much closer to it than to the rest of the person
LOOKALIKE_LIST_COS = 0.50       # B: the looser band, listed unticked
LOOKALIKE_LIST_MAX = 12
LOOKALIKE_PRE_MAX = 30          # B: at most this many tracklets pre-ticked (the most similar)...
LOOKALIKE_PRE_MAX_DETS = 5000   # ...and at most this many detections
PURITY_SCORE = 0.40             # A: two-group separation x min(1, minority share / PURITY_MIN_SHARE)
PURITY_MIN_SHARE = 0.05
PURITY_MIN_CLEAR = 20           # A: people this size and larger are checked
PURITY_SECONDS = 8.0            # A: what a purity prompt costs a person (leverage)
NEIGH_MIXED_IOU = 0.3           # C: "two people in one pose": overlaps another detection...
NEIGH_HEIGHT_TOL = 0.15         # ...and keeps the flagged image's box height
NEIGH_SAME_BOX_IOU = 0.6        # C: "not a person": the same box...
NEIGH_SAME_COS = 0.8            # ...the same appearance where both have a vector...
NEIGH_POSE_DIST = 0.15          # ...the same pose (mean joint distance / box height)
NEIGH_SMALL_SHARE = 0.5         # C: "unusable": small...
NEIGH_FEW_JOINTS = 5            # ...or few confident joints
NEIGH_PRESELECT_MAX = 300       # C: a longer stretch is offered, never pre-selected

# ---------------------------------------------------------------------------------------------------------------
# DECIDE_*: the join decision (de2/grouping/decide.py; the grouping builder, 2026-11-29). Measurements: the purity
# study (docs/REDESIGN.md section 13) and the join-decision study of 2026-11-29 (golden @refix against the
# reference, felix 12-22 inspected, human answers of golden and felix 12-23).
# ---------------------------------------------------------------------------------------------------------------
# Appearance split of a person: weighted spherical 2-means on the tracklet mean vectors (recording's model; a tracklet
# counts with >= DECIDE_SPLIT_MIN_VECTORS vectors, a person with >= DECIDE_SPLIT_MIN_CLEAR clear detections); score =
# separation x min(1, minority share / DECIDE_SPLIT_MIN_SHARE). Injected mixtures on golden: AUC 0.995, at 0.40
# precision / recall 0.96 / 0.96, 2 % of pure people flagged. The split is acted on only when at most DECIDE_BRIDGE_MAX
# machine links bridge the two groups (felix 12-22, old alignment, 21 such at 0.40: 11 two people, 6 one, 4 unclear;
# the 26 held by many links were mostly one person seen through racks / by another camera). Re-measured 2026-11-29 on a
# copy of felix 12-22 as rebuilt that day (native grouping, corrected alignment, dense vectors of its own model): flagged
# at 0.3 / 0.4 / 0.5: 74 / 49 / 33, of them held by 1-2 links 25 / 21 / 17. All 25 weak bridges inspected on contact
# sheets: score >= 0.5: 12 two people, 2 one, 3 unclear; 0.4-0.5: 1 / 1 / 2; 0.3-0.4: 1 / 1 / 2. A wrong cut costs one
# "same person?" comparison (it is raised with the cut), a missed mix is expensive -> 0.30, the lowest score measured
# (14 two-people bridges caught, 4 one-person cuts asked back). Many-link cases inspected: 3 one person, 1 a real mix
# (held by 31 links): not cut, see DECIDE_BRIDGE_MAX.
DECIDE_SPLIT_SCORE = 0.30
DECIDE_SPLIT_MIN_SHARE = 0.05
DECIDE_SPLIT_MIN_VECTORS = 3
DECIDE_SPLIT_MIN_CLEAR = 20
DECIDE_BRIDGE_MAX = 2
# looks_different: a WARNING on a person's join (State.register_warning; never a machine refusal - owner's decision
# 2026-11-29 "remove the refusal": as a refusal of machine joins on felix 12-22 it stopped 36 joins, 28 of them one
# person, 7 two, 1 unclear, with the same and the different cases over the same range of similarity): two groups, each
# with >= DECIDE_CHECK_MIN_VECTORS vectors, whose mean vectors (recording's model) have cosine below
# DECIDE_LOOKS_DIFFERENT_COS. Human answers: felix 12-23 "same" 1 of 54 below 0.3, "different" 329 of 400; golden "same"
# 4 of 27 (one of them wrong by the reference). DECIDE_CHECK_MIN_VECTORS also gates the across-time comparison below.
DECIDE_LOOKS_DIFFERENT_COS = 0.3
DECIDE_CHECK_MIN_VECTORS = 20
# Across time, ambiguous continuation: a suspicion when both models' group means agree at least this much. Felix 12-23
# human answers: 25 such pairs, 1 said different (46 % of the human "same" re-identifications) - not enough for an
# automatic join (target 99.5 %), hence a suspicion, its leverage multiplied by DECIDE_ALIKE_LEVERAGE.
DECIDE_ALIKE_RECORDING = 0.8
DECIDE_ALIKE_GENERIC = 0.8
DECIDE_ALIKE_LEVERAGE = 2.0
# The split rows are applied to a fixed point (a half that splits again is cut in the next round); felix 12-22: one round
# left 1 split of a half behind (a second pass cut it), so a rerun was not a no-op; at most this many rounds.
DECIDE_MAX_ROUNDS = 5

# ---------------------------------------------------------------------------------------------------------------
# GROUPS_*: suggested groups of unassigned people and their suggested person (de2/groups.py, docs/REDESIGN.md 12.11;
# measured on scratch copies of golden @refix and felix 12-23, 2026-11-30: see the spec section). Suggestions only:
# nothing here joins anything.
# ---------------------------------------------------------------------------------------------------------------
# Two unassigned people that follow each other on one single-camera tracker id with nothing else of that id between
# them, at most this far apart (seconds), are one group (the investigator's looser chains: 0.3 s 0.995 purity but many
# more groups, unlimited 0.915; with this rule 2 s measured 1.000 on golden: 164 + 192 members with truth in two populations).
GROUPS_CHAIN_GAP_S = 2.0
# A person's run right before / after an unassigned person's run on the same tracker id is its tracker neighbour when
# at most this far apart (seconds) and the box jumps at most this much (centre shift in box heights + |log height
# ratio|, de2.grouping.partition.jump).
GROUPS_NEIGHBOUR_GAP_S = 0.3
GROUPS_NEIGHBOUR_JUMP = 0.5
# Crowding at a junction (the cut-rule trial's measure): another kept detection in the same camera and frame with IoU
# >= GROUPS_CROWD_IOU or a centre closer than GROUPS_CROWD_DIST box widths. GROUPS_BREAK_CROWDED: no chain link across a
# crowded junction (decided by measurement, spec 12.11).
GROUPS_CROWD_IOU = 0.3
GROUPS_CROWD_DIST = 0.5
GROUPS_BREAK_CROWDED = False
# The background 3D work runs ahead of the page in list order by this many entries.
GROUPS_AHEAD = 120
# The 3D check measures at most this many of the members' tracklets (the largest).
GROUPS_ATTACH_TRACKLETS = 8
# 3D names a person only when its share of matching moments leads the runner-up's matches (over its comparisons) by
# this much (propose.decisive's rival rule; golden's bicycle row: 3D fits Person 1 and Person 4 alike, 10/10 and 9/9).
GROUPS_3D_MARGIN = 0.2
# Appearance names a person only this much ahead of the next one (cosine of mean vectors; LOOK_SUGGEST_MIN_SIM too).
GROUPS_LOOKS_MARGIN = 0.05
# The strength of a suggestion by which signals agree (the rest: weak). Measured precision per signature: spec 12.11.
# Golden @refix (the only truth with numbers; felix 12-23 has 19 units a person placed): appearance agreeing with another
# signal 29 of 29 right; the tracker neighbour on both sides 82 / 87 (members 203 / 209); with 3D agreeing 31 / 33 but
# members 44 / 60 (one 27-member group in the bicycle row where tracker and 3D confuse Person 1 and Person 4); 3D alone
# 41 / 44; one side + 3D 5 / 5 after, 1 / 5 before; one side alone 3 / 3 after, 3 / 5 before; appearance alone 6 / 7.
GROUPS_BANDS = {"both+looks": "strong", "both+3d+looks": "strong", "3d+looks": "strong", "after+looks": "strong",
                "before+looks": "strong", "after+3d+looks": "strong", "before+3d+looks": "strong",
                "both": "medium", "both+3d": "medium", "after+3d": "medium", "3d": "medium"}

# Recalibration of an imported recording (de2.recalibrate, docs/REDESIGN.md 16). The plan's measures, before and after:
# a 3D jump is two consecutive measured instants of one identity at most RECAL_JUMP_MAX_GAP_S apart whose root moved
# faster than RECAL_JUMP_MPS; the reprojection error per camera is read at every RECAL_REPROJ_STRIDE-th sync instant
# (1 s at 10 Hz); RECAL_SHARE_LISTED people (most clear detections first) are listed with their share of instants
# with 3D. Apply waits at most RECAL_FOLLOWUP_WAIT_S for answers' follow-ups still running (else it is refused: busy).
RECAL_JUMP_MPS = 4.0
RECAL_JUMP_MAX_GAP_S = 0.5
RECAL_REPROJ_STRIDE = 10
RECAL_SHARE_LISTED = 40
RECAL_FOLLOWUP_WAIT_S = 120.0

# Signing in (web/auth.py): GymView's values (data_management gymview.toml [auth], 2026-12-03), so both sites behave
# alike. A code expires after SIGNIN_CODE_TTL_MIN, allows SIGNIN_MAX_CODE_ATTEMPTS tries, can be asked for once per
# SIGNIN_CODE_RESEND_S per address, and at most SIGNIN_MAX_CODES_PER_HOUR are sent in all. A session lasts
# SIGNIN_EMAIL_SESSION_H after a code and SIGNIN_GOOGLE_SESSION_H (30 days) after Google.
SIGNIN_CODE_TTL_MIN = 10
SIGNIN_CODE_LENGTH = 6
SIGNIN_MAX_CODE_ATTEMPTS = 5
SIGNIN_CODE_RESEND_S = 60
SIGNIN_MAX_CODES_PER_HOUR = 30
SIGNIN_EMAIL_SESSION_H = 24
SIGNIN_GOOGLE_SESSION_H = 720

# Time spent (web/timespent.py): a person's active time in a recording is the sum of the pauses between their
# consecutive activity there (answers, undos, skips / not sure, and the page's activity signal) that are shorter than
# ACTIVITY_IDLE_S; a longer pause counts nothing. Source: the five mock labelers on the labeler-onboarding scratch root
# (2026-12-07/08; initiatives/labeler-onboarding/designs/time-spent.md): the longest pause inside a run was 285 s, no
# pause fell between 5 and 30 min, and every threshold below 5 min cut real work (2 min kept 49-96 % of it, 1 min
# 17-55 %). The mocks were agents, not people: re-measure on the labelers' first week.
# The page sends at most one signal per tab every 30 s (static/presence.js EVERY_MS) while the person uses it; the
# server keeps at most one row per person per recording every ACTIVITY_COALESCE_S (two tabs, a page that misbehaves).
ACTIVITY_IDLE_S = 300
ACTIVITY_COALESCE_S = 10
# the page kinds the signal may name (nothing else about the page is sent or kept)
ACTIVITY_PAGES = ("people", "person", "suggested", "log", "guide", "help", "admin", "recordings", "users")

# Kinematic activity prelabeler (de2.activity_kin; dormant: census and first prelabels only, not the activity model).
# Names start with ACTIVITY_KIN_ so that no stage's recorded settings include them. Every value below is a first
# guess (census 2026-12-03), not measured, unless its comment says otherwise.
# A gap in an identity's measured joints longer than this splits the series; shorter gaps are bridged linearly for
# the signal analysis only (never written as labels). First guess: 1 s (TRACK_GAP_S), not measured.
ACTIVITY_KIN_MAX_GAP_S = 1.0
# Sliding analysis window and its step. 12 s holds three reps of a 4 s period. First guess, not measured.
ACTIVITY_KIN_WINDOW_S = 12.0
ACTIVITY_KIN_STEP_S = 2.0
# Rep periods looked for (a rep lasts about 1.5-5 s; design brief 2026-12-03). First guess bounds.
ACTIVITY_KIN_PERIOD_MIN_S = 1.0
ACTIVITY_KIN_PERIOD_MAX_S = 8.0
# A window is periodic in a signal when the normalised autocorrelation peaks at a lag within the period range at or
# above this value. First guess, not measured.
ACTIVITY_KIN_ACF_MIN = 0.5
# Moving-average smoothing of every signal before analysis (3 instants at 10 Hz). First guess.
ACTIVITY_KIN_SMOOTH_S = 0.3
# Stationary: in a window the root's horizontal position stays within this distance of its median, and its median
# horizontal speed (over 1 s) stays below this. Walking at ~1 m/s fails both. First guesses, not measured.
ACTIVITY_KIN_MAX_TRAVEL_M = 0.6
ACTIVITY_KIN_MAX_SPEED_MPS = 0.3
# Least robust amplitude (90th - 10th percentile in a window) for a signal to count as cycling, per signal: metres
# for heights and distances, degrees for angles. Chosen above triangulation noise seen on golden (joint jitter of a
# few cm); first guesses, not measured.
ACTIVITY_KIN_MIN_AMPLITUDE = {"hip_height": 0.12, "shoulder_height": 0.12, "knee_angle": 30.0, "hip_angle": 30.0,
                              "elbow_angle": 40.0, "wrist_height": 0.20, "wrist_spread": 0.20,
                              "torso_incline": 25.0}
# Cycles needed for a candidate bout; bouts with ACTIVITY_KIN_LOW_CYCLES up to one fewer are kept, flagged low
# confidence. First guesses (3 and 2), not measured.
ACTIVITY_KIN_MIN_CYCLES = 3
ACTIVITY_KIN_LOW_CYCLES = 2
# Periodic windows closer than this join into one bout. First guess.
ACTIVITY_KIN_MERGE_GAP_S = 2.0
# Posture rules of the class guess (degrees of torso from vertical; metres). Lying: torso beyond SUPINE_DEG with the
# hips below SUPINE_HIP_M above the feet (a bench is ~0.45 m); bent over: torso between INCLINED_DEG and SUPINE_DEG.
# Overhead: wrists at least OVERHEAD_M above the shoulders. First guesses from body proportions, not measured.
ACTIVITY_KIN_SUPINE_DEG = 60.0
ACTIVITY_KIN_SUPINE_HIP_M = 0.8
ACTIVITY_KIN_INCLINED_DEG = 30.0
ACTIVITY_KIN_OVERHEAD_M = 0.15
# What each camera can see (de2.sight; the Person page's camera rows and floor view, docs/REDESIGN.md 12.5.2). A
# camera's floor view is measured from its own detections: the floor point under each detection's ankles (both ankle
# peaks >= JOINT_PEAK; inside the cameras' footprint plus TWO_VIEW_ROOM_MARGIN_IN, so mirror images are left out), at
# most SIGHT_SAMPLE_PER_CAMERA detections of each camera, evenly strided. Per SIGHT_BIN_DEG of bearing from the camera
# its far range is the SIGHT_RANGE_QUANTILE quantile of those points' distances (a bin with fewer than
# SIGHT_BIN_MIN_POINTS points sees nothing); beyond far range + SIGHT_RANGE_MARGIN_M a wall hides the floor. Measured
# on felix 12-22 (40 largest people, 354k triangulated instants): at 0.995 / 0.5 m / 10 points, 0.1-0.6% of the
# instants a camera DID see a person fall beyond its range (felix-4: 1.0%) (0.98 put up to 4%: occluded feet stretch the floor
# points outwards, so the high quantile is needed; clear views only were worse, too few points); a person whose hip
# centre projects outside the frame is half in view - the image test also tries the floor under them and a point
# SIGHT_HEAD_M above the hips.
SIGHT_SAMPLE_PER_CAMERA = 200_000
SIGHT_BIN_DEG = 2.0
SIGHT_BIN_MIN_POINTS = 10
SIGHT_RANGE_QUANTILE = 0.995
SIGHT_RANGE_MARGIN_M = 0.5
SIGHT_HEAD_M = 0.7
# The floor view's map: cells of SIGHT_FLOOR_CELL_M; a cell is floor where at least SIGHT_FLOOR_MIN_POINTS floor points
# of any camera fell. A position is drawn for an instant without one when a measured one is within SIGHT_NEAREST_S
# (shown as the nearest, never as measured there).
SIGHT_FLOOR_CELL_M = 0.2
SIGHT_FLOOR_MIN_POINTS = 3
SIGHT_NEAREST_S = 1.0
# The 3D row (de2.quality; the Person page's timeline, docs/REDESIGN.md 12.5.3). Per instant of a person and camera
# with a member detection, where the other cameras give a 3D (>= 2 of them used): the camera's leave-one-out distance
# (the 3D from the other cameras projected into it; median over its joints >= JOINT_PEAK, at least QUALITY_MIN_JOINTS of
# them, over its box height) and the share of its confident joints the triangulator used. The cell MISMATCHES when the
# distance is > QUALITY_LOO_INSTANT or the used share is < QUALITY_EXCLUDED_SHARE (of >= QUALITY_MIN_JOINTS confident
# joints). A mismatch NEEDS ACTION ("a camera doesn't match": named tracklet, listed under "What is left") when the cell's
# tracklet in this person has a median distance > QUALITY_LOO_TRACKLET over >= QUALITY_MIN_INSTANTS measured instants,
# or is excluded at >= QUALITY_EXCLUDED_TRACKLET_SHARE of >= QUALITY_MIN_INSTANTS judged cells; every other mismatch is
# "not used here (the others agree)", shown faintly and never listed. Measured 2026-12-08 on the practice clip (first
# 5 min of golden, machine grouping; 28 identities, 42,508 person-instants) against golden de2_golden_v1
# (initiatives/labeler-onboarding/designs/pose-quality-lane.md, "Measured before building"): right tracklets' medians
# p99 0.215; at 0.2 plus the excluded clause 9 of 13 wrong-person tracklets need action (the other 4 have no 3D from
# the other cameras), 29 suspect tracklets of which 8 right; the clean people's action time 1.25% (15 stretches), "no
# action" 10.2%, by eye all the right person half hidden. A "sustained stretch" rule (runs >= 1-3 s) added no wrong
# tracklet and doubled the clean action time; "fewer than 3 others" is carried by the "only 2 cameras" kind instead.
# Action stretches (listed under "What is left") are runs of one tracklet's action cells with gaps of at most
# QUALITY_BRIDGE instants (1 s) bridged, so a tracklet's stretch is listed once, not in pieces (a listing choice, not a
# measured threshold: at 0.5 s Persona 9's golden-2 2:44-2:50 came in four pieces).
QUALITY_LOO_INSTANT = 0.1
QUALITY_LOO_TRACKLET = 0.2
QUALITY_EXCLUDED_SHARE = 0.5
QUALITY_EXCLUDED_TRACKLET_SHARE = 0.5
QUALITY_MIN_JOINTS = 4
QUALITY_MIN_INSTANTS = 5
QUALITY_BRIDGE = 10
QUALITY_CACHE_PEOPLE = 64  # per-person quality kept by content (rows: ~100 B per instant and camera)
# Rows of a person's 3D row computed and memoised at a time (Geometry.quality_rows): what a newer version of the person
# reuses, and the most a computation it stops can lose. Found 2026-12-13 (felix 12-22, Person 56, ~32,000 rows): a join
# and its seven re-check statements started eight computations of nearly the same rows side by side, none memoised until
# it ended and none stopped when the person changed again; each crawled for minutes.
QUALITY_MEMO_BLOCK = 2000


# --------------------------------------------------------------------------- the valid area (de2.valid_area)
# Detections outside the site's approved valid area are MARKED OUTSIDE (absent for labelers; README "Valid area"). The
# geometry is data_management's (classification through de2.dm_adapter); these are the gates of de2's rule R and its
# guards, all from the depth study (initiatives/valid-area/designs/depth-workstream.md, measured 2026-12-13 on golden
# @refix, felix 12-23 and felix 12-22): rule R fired on 1 of 337,807, 94 of 1,733,195 and 391 of 1,613,946 detections
# whose multi-view position was inside.
AREA_ANKLE_CONF = 0.5  # both ankles at least this confident (the study's gate)
AREA_KNEE_CONF = 0.5  # both knees likewise ("legs seen")
AREA_ANKLE_EDGE_PX = 8  # an ankle this close to the image's left, right or bottom edge is cut off: not used
AREA_ANKLE_HEIGHT_M = 0.137  # the ankles' height above the floor: median of golden's labelled 3D ankles (5.4 in)
AREA_LEGS_HIP_ANKLE = 0.3  # the ankles at least this share of the box height below the hips ("legs seen")
AREA_ANKLE_MARGIN_M = 1.5  # the ankles' floor point at least this far outside the area's edge
AREA_ROBUST_SHIFT = 0.08  # ... and still AREA_ROBUST_MARGIN_M outside with the ankles moved this share of the box
AREA_ROBUST_SHIFT_MIN_PX = 6  # height (at least this many pixels) down the image, that is, nearer the camera
AREA_ROBUST_MARGIN_M = 1.0
AREA_VOTE_ROWS = 21  # the tracklet's vote: the median of the ankles' signed distance over this many detections
AREA_VOTE_MIN = 5  # centred on the detection (2 s at SYNC_HZ), from at least this many; it must be
AREA_VOTE_MARGIN_M = 1.0  # at least this far outside
AREA_GUARD_S = 1.0  # a measured INSIDE position of the same tracklet within this long keeps the detection
# A run of outside detections in a tracklet shorter than this (half a second at SYNC_HZ), next to kept ones, is kept
# unless the detection's own floor estimate (or an outside ray) puts it more than AREA_FAR_M outside: a few rows of
# pose noise in an inside tracklet must not leave it. On felix 12-23 (2026-12-14, 82 cells read by eye) every short-run
# cell estimated more than 1.0 m outside was outside; the wrongly hidden (a woman seated by window 19) and the
# undecidable (feet in door 7's doorway) were all between 0.3 and 1.0 m.
AREA_MIN_RUN = 5
# Far outside: a detection whose own floor estimate is more than this outside is kept by neither the short-run guard
# nor a measured INSIDE position nearby (that position comes from machine grouping; on felix 12-23 the 332 it kept
# this far out were people beyond door 7 or behind glass door 2, by eye).
AREA_FAR_M = 1.0
# Whether a detection a person's statement names is kept when it qualifies. Off since 2026-12-14 (owner: "Let's try
# hiding the ones that are named by a person for now"): outside the area a person's answer was unnecessary work, and
# on felix 12-23 it kept 5,472 outside detections shown. The person's statements stay as they are; a restore still
# keeps a detection, and a verdict given on a marked detection still shows it until the next plan.
AREA_KEEP_NAMED = False
# The floor estimate (de2.valid_area, identity-free): where a detection stands, from its own camera only. Two cues:
# the ankles' floor point (when both ankles are seen) and the hips' ray met at the height of a standing person's hips
# (a seated or crouching person's hips are lower, which moves the point TOWARDS the camera: it errs inside). On felix
# 12-23 the hip point at 0.84 m lies a median 0.07 m beyond the ankle point (10% / 90%: 1.2 m nearer / 0.5 m beyond).
AREA_HIP_HEIGHT_M = 0.84
AREA_FLOOR_MARGIN_M = 0.3  # both cues at least this far outside the area's edge
AREA_FLOOR_SINGLE_MARGIN_M = 0.6  # the one cue there is at least this far outside
# The stretch vote: the median of the detections' estimates (the more inside of the two cues; an inside ray counts as
# far inside, an outside ray as far outside) over AREA_VOTE_ROWS of the tracklet centred on the detection, from at
# least AREA_VOTE_MIN, at least this far outside; it carries a detection whose own cues are missing or weak, never one
# whose own estimate is inside by the same margin
AREA_STRETCH_MARGIN_M = 0.3


def valid_area_exempt() -> tuple:
    """The recordings (workspace names) that are never marked outside: the site setting ``valid_area_exempt``
    (engine.local.json; default none). Every other recording is held to its site's area whenever data_management
    enforces one for it (approved, the calibration in its world frame: ``dm_adapter.enforces``); owner, 2026-12-14:
    "Do both and auto-apply everything". The retired setting ``valid_area_enforcement`` is read by nothing."""
    from data_engine.config import load_site
    try:
        return tuple(str(x) for x in (load_site()["valid_area_exempt"] or ()))
    except KeyError:
        return ()


def valid_area_retired_setting() -> bool:
    """Does the site configuration still carry the retired ``valid_area_enforcement`` (ignored; said by the status)?"""
    from data_engine.config import load_site
    return "valid_area_enforcement" in load_site().values
