# Recovering 3D positions the footage supports (2026-11-18)

Goal: a track may lack a position only where the person is outside calibrated space or
genuinely unobserved. Engine code: `src/data_engine/solve/coverage.py`,
`src/data_engine/workers/recover_trt.py`, `src/data_engine/stages/recover.py`. This folder
holds the research scripts; outputs are in `C:\data_engine_data\_scratch\coverage\`.
Everything except `golden_single_view.py`, `golden_check.py` and `check_recovered.py` is
reference-free (no golden labels).

## 1. Where positions are missing (golden 600 s, engine solution)

375 gaps inside linked tracks, 4,561 missing person-frames (79,560 present); 318 gaps are one
second or shorter. With the neighbouring measured pose as a hint (interpolated if both sides
are within 3 s, held otherwise):

| Cause (interior missing frames) | Frames |
|---|---|
| No measured pose within 3 s (8 long gaps) | 2,190 |
| The place is visible in 2+ cameras but only one has a detection near it | 1,224 |
| Detections of this linked track, unassigned or post-filter-rejected reach 2+ views | 494 |
| Reaching two views would need a detection that sits on another linked track | 215 |
| Fewer than two cameras (8 degrees apart) see the place | 180 |
| Visible in 2+ cameras, no detection anywhere near | 152 |
| 2+ views carry this linked track's detection but the triangulation gates failed | 106 |

Only 53 of the "visible but undetected" frames look occluded. Of 10,418 golden
person-instants with a single labelled view, 8,862 already have a 3D position.

## 2. Levers

| Lever | Yield at the acceptance gate | Cost | Decision |
|---|---|---|---|
| 2: ViTPose on the hint's projected box, read twice | 816 of 5,065 missing frames | about 45 s of GPU per recorded hour plus one decode pass | **Adopted** |
| 1: existing raw detections near the hint (incl. post-filter-rejected) | +41 beyond lever 2 | none | Not adopted |
| 3: detector on a zoomed crop (YOLOv8x 3x / 5x, YOLO11l 5x), ViTPose on its boxes | +46 beyond levers 1+2 | about 14 min per recorded hour | Rejected (5x zoom halves recall) |

Fidelity: fed the stored detector boxes, the crop pass reproduces the stored keypoints
exactly. The second read (on the box of the first result) adds about 4%.

## 3. Acceptance gate and its evidence

A recovery is the engine's gated triangulation of the poses read (confident joints, 8
degrees, 12 px, leave-one-out), then:

* root height 15-55 in, no other linked track measured within 24 in;
* **tier A** (3+ cameras): 9+ body joints, at most one implausible bone, within 15 in of the hint;
* **tier B** (2 cameras): 8+ body joints, median residual 3 px, every view's mean joint
  peak 0.6+, at most two implausible bones, within 12 in of the hint, and only in a gap
  bracketed by measured poses at most 5 frames away;
* competitor rule: a crop is dropped when another measured person's box overlaps the hint
  box (IoU 0.4+) and the pose follows that person at least as well - this removed 22 of 23
  false accepts for 3 frames of yield.

| Test | Result |
|---|---|
| Withheld measured poses (3,005 hidden in runs of 1-20) | 91.0% recovered; root error p50 0.5 in, p90 2.0, p99 8.9; none beyond 24 in |
| Negative: hint displaced 20 / 39 / 79 in (2,000) | 0 unexplained accepts |
| Negative: person absent, hint held 10-60 s outside the lifetime (1,500) | 1 accept (two-camera, held hint; a real person the engine never tracked) |
| Negative: empty floor (3,000) | 0 accepts (29 with the plain 12 px gate: stick figures on the pull-up rack) |
| Golden boxes, research run (340 checkable views) | 331 right person, 6 another person, 3 low overlap |
| Golden boxes, engine stage (318 checkable views) | 309 right person, 6 another person (4 follow a track that is itself on the wrong person at that time), 3 low overlap |

Caveats: the withheld truth is the engine's own pose; gates were tuned on the same
negatives (no held-out set); one 10-minute recording whose detector was fine-tuned on it.

## 4. What remains missing (golden, after the engine stage)

749 recovered (622 tier A, 127 tier B); 4,316 remain: 2,190 without a hint, 245 seen by
fewer than two cameras, 145 where the crops follow another person, 810 with no consistent
pose in two cameras, 926 with a pose that the acceptance gate rejects.

Correction (2026-11-19): the research report called two accepted negative controls "real
people the engine never tracked". Checked against the tracks, that is wrong. One is linked track
9 inside a 1.2 s gap of its own track (measured 0.9 s before and 0.4 s after at that spot).
The other is a person with no position within 5 s at that spot while two tracks are
unmeasured there (one starts 6.6 s later, 6 m away; one has a 100 s gap). Both are people
who are tracked at other times and unmeasured at that instant - which is what recovery is
for. Everyone who is ever seen by two cameras has a track at some point.

## 5. Felix hour (no labels; `recovered_sanity.py`)

56,498 missing person-instants inside or next to tracks; 40,825 had a hint and two cameras
(177,540 crops, 19 min of GPU worker time including decode). 17,078 positions recovered
(15,471 tier A, 1,607 tier B): positions 376,511 -> 393,589 (+4.5%); missing frames inside
tracks 49,247 -> 33,493; gaps 5,337 -> 4,482. Not recovered: 14,389 without a hint, 1,284
seen by fewer than two cameras, 1,109 crops following another person, 9,286 without a
consistent pose in two cameras, 13,352 rejected by the acceptance gate.

Continuity check: the distance from a recovered root to the same person's measured root one
frame earlier or later is 0.07 m at the median and 0.46 m at p99 (maximum 0.72 m);
between adjacent measured roots it is 0.03 m and 0.28 m. Rendered examples
(`--sheets`) show the recovered pose on the same person as the neighbouring detections.

## 6. Recursion from the edges (2026-11-19)

The first version only looked where a measured pose was at most 3 s away. That limit is a
property of one pass, not of the method: every accepted recovery is itself a measured pose,
so the stage now runs in passes and each pass uses what the previous one found as the hint
for its neighbours. Gaps close from both edges inwards, and tracks are followed beyond where
they first appear and last disappear, until a pass accepts nothing.

Golden: 749 positions in one pass -> 1,125 in 7 passes (931 from three or more cameras,
194 from two). Of 422 camera views checkable against golden boxes, 407 are on the right
person, 9 on another person (2.1%; it was 1.9% for a single pass), 6 low overlap. Missing
inside tracks 4,561 -> 3,483.

Felix hour: 16,940 positions in the first pass -> 32,411 in 61 passes (29,367 from three or
more cameras, 3,044 from two); the last pass accepted nothing, the pass limit (400) is only a
safety bound. Positions 376,580 -> 408,991 (+8.6%); missing inside tracks 49,127 -> 22,645.
Continuity of the recursive result: recovered root to the same person's adjacent measured
root 0.07 m at the median, 0.49 m at p99, 0.78 m maximum - the same as for a single pass.

Beyond track ends (felix): 2,431 of the recovered positions lie before a track's first or
after its last measured position, in 94 extensions; 13 are longer than 5 s, the longest
38 s. These have a known pose on one side only (see limits in `docs/DESIGN.md`). Nine
rendered sheets of the five longest (`recovered_sanity.py --pick`) show the same, mostly
stationary, person throughout.

## 7. What is still missing, and what would change it (`rejected_impact.py`, golden)

Of the 3,483 instants still missing inside tracks:

* 2,210 were never within reach of a known pose: the recursion stopped earlier because the
  frames at the frontier did not yield an accepted pose.
* 1,273 were looked at: 622 gave no consistent pose in two cameras (the person is not
  readable in two views there), 67 had crops that follow another person, 584 triangulated
  but failed the acceptance gate.
* Independently of the cause: at 1,051 of 3,401 missing instants (31%) the same golden
  person IS measured at that instant under another engine linked track. Linking those
  linked tracks (the open re-identification and association questions) removes them without
  any recovery.

Gate-rejected recoveries (714 instants in 329 runs, inside tracks and beyond ends):

| Why the gate rejected it | Instants | Runs | What resolves it |
|---|---|---|---|
| Measurement fine, proof that it is this person missing (two cameras: residual over 3 px, low joint confidence, hint from one side only or far away) | 411 | 204 | A person saying "yes, both crops show this person" - the position is then an ordinary two-view triangulation. Or a third camera. |
| Poor measurement (implausible bone lengths, too few joints) | 238 | 175 | Pose correction (CVAT), not a yes/no. Otherwise it stays unmeasured. |
| Another linked track is already measured at that place | 65 | 28 | A linking / association answer; 63 of them have the same golden person under another linked track. |

So a yes/no review would add at most about 58% of the gate-rejected instants, one question
per run (a run is consecutive frames of one person). None of it is needed for a track to
exist or to carry its linked track: these are isolated frames inside tracks that already have
positions around them.

Felix hour, same breakdown (no labels, so no "same person under another linked track" figure).
28,411 instants remain missing inside or next to tracks after the recursion: 7,469 were never
within reach of a known pose; 20,942 were looked at (15,141 of them inside tracks): 9,053
gave no consistent pose in two cameras, 1,694 had crops that follow another person, 10,195
(in 4,180 runs) triangulated but failed the gate:

| Why the gate rejected it (felix) | Instants | Runs |
|---|---|---|
| Poor measurement | 4,872 | 2,842 |
| Measurement fine, proof missing (a yes/no would add them) | 4,129 | 1,877 |
| Another linked track is already measured at that place | 1,194 | 624 |

1,877 yes/no questions for 4,129 frames (1% of the positions) is too much review for what it
adds; these are not turned into tasks. They are kept in `recover_rejected.npz`.

## 8. Recovered poses and the detections under them (`coinciding_detections.py`, golden)

1,288 recovered camera poses lie on a kept raw detection (box IoU of at least 0.5). 1,043 of
those detections already belong to the same linked track. 206 are unassigned and show the same
pose (median joint distance at most 5% of the box height): at publication they take the
track's linked track instead of a second detection being written on top of them; where golden
labels exist the linked track is right for 50 of 52. 24 belong to another linked track and 9 show a
different pose: those detections are left as they are and counted; 6 would be adopted by two
linked tracks and are adopted by neither.

Felix hour (drafts of round 12, after the laps): 113,610 recovered camera poses; 82,919 are
written as new detections, 30,691 lie on a kept detection: 22,841 on one of the same
linked track, 5,037 adopted, 258 with a different pose, 97 adoption conflicts, and 2,399 (7.8%;
golden 1.9%) on a detection the solve gave to another linked track. The last group is not
resolved by the engine: either the two linked tracks are one person (felix has 197 open
identity-link questions) or one of the two assignments is wrong. It is counted in the draft
summary and is not yet used as evidence for linking or as a review question.

## 9. Recovered poses as detections for Autofit (the lap; `experiments/autofit/augmented.py`)

A recovered pose that does not lie on a kept detection is a detection the detector missed.
Autofit gets all kept detections plus these (without linked tracks) and tracks the whole
recording again; the solve and the recovery then run on its new track ids.

| | Golden 10 min | Felix hour, lap 1 | Felix hour, lap 2 |
|---|---|---|---|
| New detections for Autofit (share of its input) | 2,240 (0.7%) | 83,262 (5.9%) | 4,172 (0.28%) |
| Given detections Autofit put on a track (cumulative) | - | 81,181 of 83,262 | 84,917 of 87,434 |
| Autofit track ids | 45 -> 39 per 17 labelled people | 550 -> 394 | 394 -> 394 |
| Linked tracks of the solve | 33 -> 29 | 317 -> 270 | 270 -> 279 |
| Open identity-link questions | 17 -> 15 (bench) | 226 -> 193 | 193 -> 197 |
| Open association questions | - | 110 -> 105 | 105 -> 108 |
| Open swap questions | - | 43 -> 49 | 49 -> 35 |
| Measured positions | 79,558 -> 79,552 | 376,580 -> 376,791 | 376,791 -> 376,917 |
| Recovered positions | 1,125 -> 1,108 | 32,411 -> 31,549 | 31,549 -> 31,831 |
| Missing inside tracks after recovery | - | 22,645 -> 21,719 | 21,719 -> 21,474 |
| Cost (Autofit + solve + recovery) | 2.5 min + solve + recovery | 12 + 11 + 40 min | 12 + 17 + 37 min |

Golden: recovered poses on another golden person 9 of 422 -> 2 of 416 checkable views; bench
impure observations 84 -> 50. The gain of a lap is fewer, longer linked tracks and fewer
link questions, not more positions: totals stay within 0.2%.

The second felix lap did not pay: Autofit's tracks did not change in number and the solve
came out with 9 more linked tracks, which is within what tracking the hour again changes. The
decision rule let it run because the first lap had paid and 4,172 detections were above its
thresholds (500 and 0.1% of Autofit's input); the share threshold is now 0.5%, which keeps
the golden and first felix laps and drops this one. Three laps are the whole evidence for
that number. After lap 2 the recovery found 2,299 new detections (0.15%) and declined.

## 10. What the recovery says about linking and association (`recovery_as_identity_evidence.py`)

Not used by the engine yet. Running the solve again after the recovery changes nothing by
itself: recovered poses are not among its inputs (they reach it only through an Autofit
lap). But a recovered pose of linked track A that lies on a raw detection with the same pose is
direct evidence about that detection:

| Evidence | Golden 10 min | Felix hour |
|---|---|---|
| Unassigned tracklets under A's recovered poses, claimed by one linked track | 10 tracklets, 2,107 detections; the 7 labelled tracklets (2,101 detections) are A's golden person | 753 tracklets, 7,196 detections (2,213 directly under a pose) |
| Pairs A, B never measured at the same instant, at least 5 instants of evidence (link candidates) | 1, the same golden person | 21 (of 283 linked tracks) |
| Pairs measured at one place at the same instants (duplicates), at least 5 instants | 0 (1 weak, same golden person) | 9 |
| Pairs measured apart at the same instants (cannot be one person: a wrong recovery or a wrong assignment there) | 3 weak, all different golden people | 44 with at least 5 instants, 124 weak |

Golden's sample is small (one link, seven labelled tracklets, three conflicts), all consistent.

## 11. Re-identification from moved track ends (`links_after_recovery.py`)

The recovery moves where and when a track is first and last measured. Running the solve's own
linking rule (`solve/identity.py`, unchanged thresholds) on the final linked tracks with the
recovered positions added:

| | Golden 10 min | Felix hour |
|---|---|---|
| New links with measured positions only (check: must be 0) | 0 | 0 |
| New links with recovered positions added | 0 | 8 (283 -> 275 linked tracks) |
| Open track ends | 30 -> 30 | 533 -> 518 |
| Track ends moved later / starts moved earlier | 2 / 3, at most 2.4 s | 78 / 115, median 0.6 s, 12 by more than 5 s, at most 67 s |

Felix links: four by unique continuation (gaps 0.8-4.7 s), four by "same spot, nobody else"
(gaps 7-29 s). No labels on felix; the rule is the one the solve's existing machine links use.
The yield is limited by how far the recovery moves an end (it stops where two cameras stop
giving a consistent pose, usually where the tracker lost the person too) and by ambiguity: 113
felix open ends have a candidate within the automatic gap and radius that is not unique.

Swap check: of the 35 open felix swap moments (15 flagged, 20 unverified), 27 have recovered
positions of the two linked tracks within 2 s; in the unverified crossings they cover 364 of
753 unmeasured person-instants. The swap check does not read recovered positions; whether
they change verdicts is not tested.

In the engine since 2026-11-19 as the identity lap (`docs/DESIGN.md` section 4, item 12): the
solve keeps its association and links tracks again with the recovered positions; on felix
that lap takes about 2 minutes (solve 56 s, recovery 53 s) against about an hour for the
stages it reuses.

**The eight felix links were then viewed** (`link_sheets.py`: last crops of the earlier
track above first crops of the later one, per camera; one of them also in context):

| Link (earlier -> later) | Gap, distance | Rule | Seen |
|---|---|---|---|
| 1111 -> 141 | 0.1 s, 0.12 m | unique continuation | **two people**: a man in a white T-shirt stops being tracked and stays; a man in dark clothes walks past and his track starts there |
| 1320 -> 1328 | 4.7 s, 6.7 m | unique continuation | **two people**: a woman lying under a barbell, and someone standing elsewhere |
| 192 -> 2495 | 4.5 s, 0.06 m | unique continuation | same person (rower, white shirt) |
| 510 -> 543 | 0.1 s, 0.0 m | unique continuation | same person in the one camera that shows both ends alike; other views inconclusive |
| 1431 -> 6646 | 2.6 s, 0.23 m | unique continuation | same person |
| 346 -> 390, 359 -> 369, 367 -> 391 | 20-28 s, 0.17-0.31 m | same spot, nobody else | same person at the same rack or bench |

Two of eight wrong is not acceptable for an automatic link, so these links are proposals
(`RECIPE["relink"]["apply"] = False`): the earlier track becomes the first candidate of the
later track's re-identification question. Both failures have one cause, and it is not the
recovery: the rule takes "the only track that begins within reach" for the same person,
which is false when the earlier person is still there, untracked.

**The same check on the links the solve had already made on measured positions** (felix: 115
links, 27 farther than 0.75 m, 18 farther than 2 m; `link_sheets.py --measured 6,6`):

| Viewed | Result |
|---|---|
| The six farthest (4.7-9.2 m, gaps 2.5-4.9 s) | five join two different people (different clothing, or a person lying under a bar linked to someone walking), one plausible |
| 548 -> 566 (3.55 m) | two people |
| Three at 0.15-0.41 m | same person |

Golden's ten links are all right (labels) and the farthest spans 1.39 m: the part of the
rule that lets the radius grow to 10 m over 5 s was never exercised there. Automatic links
are now capped at 1.5 m (`temporal.auto_max_distance_m`); a farther unique continuation stays
a candidate of the question. Not viewed: felix links between 0.41 and 3.5 m, and all but
three of the short ones.

## Reproduce

Research: run the scripts with data_management's interpreter in the order given in each
docstring (`gap_classify.py`, `lever1.py`, `plan_jobs.py`, `run_pass.py`,
`eval_levers.py`, `final_eval.py`, ...). Engine stage on a golden workspace and its check:

```
python -m data_engine.cli run "golden_20250505071549_20250505080000@first600s"
python experiments/coverage/check_recovered.py "golden_20250505071549_20250505080000@first600s" golden_20250505071549_20250505080000
python experiments/coverage/gap_diagnosis.py WORKSPACE [GOLDEN_DATASET]
```
