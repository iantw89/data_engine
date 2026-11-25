# Head first: settle the clear, matchable detections into long tracks before the tail? (2026-11-22)

The owner's question: "We have a lot of tasks which attempt to work on grainy or distant or slivers of body fragments
or likely-to-be single camera detections. These are important but I wonder if we can try to solve the "head" first.
If we get 80%+ of clear and matchable detections into long-lived tracks first, then we'll have better ideas about who
could be where at what time and what their appearance features look like at various ranges and lighting conditions.
That would make the long tail of harder cases easier to deal with. Please evaluate this supposition. If it checks out,
research how we can use this principle in our task creation logic."

Owner's context, given during the work: 20-30 people are expected in the felix hour (the ~240-300 linked tracks are
fragments of them). Border-cut detections are often a whole skeleton fitted into two legs or an arm and a leg: report
them separately. A low failure rate of automatic decisions is acceptable where a later inconsistency would expose a wrong one.

Scripts: this folder (each documented at its top). Outputs and printed tables: `C:\data_engine_data\_scratch\head_first\`
(`report_*.txt`). The workspaces were only read; databases were copied through read-only connections.

## 1. Verdict: partly

* **What the head is.** Felix: 61.7% of the 1.40 M detections are clear views of a person seen by 2+ cameras. The
  tail is overlapped boxes 15.9%, single-view 9.5%, border-cut 6.1%, small 3.4% and partial 3.4%. Golden: 67.1% head.
* **Is 80% of the head in long-lived tracks already?** By duration, yes: felix 96.7% of the head is in linked tracks of
  60 s or more after the machine alone, golden 98.4%. Judged against the 20-30 people expected, no: felix
  had 64.9% of the head in the 30 largest linked tracks after the machine alone (r017) and 70.2% at r019. Solved
  again with the current code and every answer it is 60.4%. Golden is 98.4% (machine alone; 93.1% in each person's own
  main linked track). Felix is 10-20 points short. What blocks it is re-identification: of the 258 k head detections
  outside the 30 largest linked tracks, 198 k belong to linked tracks with an open re-identification question. 17
  fragments of 5-20 minutes and 47 of 1-5 minutes hold most of them.
* **Where the human work went.** Of 461 answers, 180 were head tasks (152 reviewer minutes) and 271 tail tasks (129
  minutes, 46%). The engine's priority is not the cause: within re-identification it already follows head
  volume (Spearman 0.92-0.97 in rounds 1, 12, 18, 19). The cause is the fixed per-type round budget, which asks
  cross-view, triage, pose and continuity questions every round. In round 19, 108 of the 165 tasks were tail tasks,
  while 54 head re-identification questions were held back.
* **Does a settled head make the tail easier?**
  (a) *Who could be where*: it shrinks the candidate lists but never decides. Golden single-camera tracklets have 16
  feasible engine linked tracks against 4 settled persons. The true person stays feasible in 100% of person tracklets, but
  exactly one candidate is never left. The candidates left are the rarely-tracked people, who are themselves tail.
  On felix, answering head questions first settles 6 of 178 tail re-identification questions, saves 5 of 13 tail
  answers against tail-first, and moves the candidates per tail question from 19.0 to 18.3.
  (b) *Appearance galleries*: yes, for single detections. Golden tail detections are assigned right in 95.0% (part
  colours) and 96.3% (the recording model) of cases among the persons allowed by presence (chance 19%), and nearly
  every tail detection can be compared. Today's rule (clear views only, around a gap) compares 1-3% of them.
  Appearance still carries information on 50-96 px boxes (87-93% for the two best methods). On felix head
  re-identification questions, galleries from long tracks order fast-reid's candidates 94% right against 83% today.
  But the single-camera tracklets the engine left unassigned come out only 21-24 of 29 right. Tracklets of nobody in the
  reference (53 of 82 items) cannot be told from real people by any similarity threshold, so nothing in the tail can
  be closed by appearance alone.
  (c) *Other*: there is no reliable closed world. Golden's rarely-seen people (4 of 17) and felix's single-camera
  people keep "who else could it be" open.
* **What deferring the tail costs.** Little for the head. Solving felix without the tail answers: head in 300 s+
  linked tracks 74.6% against 76.5%, in 20 min+ linked tracks 17.4% against 20.5%, in the 30 largest linked tracks 61.2%
  against 60.4%. The tail answers mainly closed tail unknowns (unassigned 262 → 232).
* **So:** adopt head-first as a coverage measure and a budget rule; it can be expected to get felix to person-long
  coverage with roughly 14-30 more head answers. Do not expect the tail to resolve itself. Savings on the tail come
  from changing the tail questions: grouped or rule closures with audits and validated gates, and persons with
  galleries as candidates instead of fragments.

## 2. Definitions (`common.py`)

| Term | Operational definition |
|---|---|
| clear view | `solve/link_ranking.py`'s rule: at least 13 of 17 joints found (peak at least the joint gate, inside the image), box not cut by the border (4 px), at most 20% of the box covered by another box of the same instant, box at least 96 px tall |
| multi-view | golden: the reference person is labelled in 2+ cameras within +-0.2 s (the cameras' labelled frames are not simultaneous: golden-6 at t = 1 mod 5, the others at 3 or 4); felix: the detection's component in the latest solution (r019, all answers) has detections in 2+ cameras at that instant |
| head | clear AND multi-view |
| tail class | first failing reason: single-view, border-cut, small (< 96 px), partial (< 13 joints), overlapped (> 0.2) |
| long-lived | linked-track span >= 60 s / 300 s / 600 s / 1200 s; **person-long**: among the K linked tracks holding the most head detections (K = 20, 30; 17 people on golden). An upper bound: a person split into two large linked tracks takes two places |
| head task | at least 100 head detections at stake (10 s at 10 Hz) and at least 50% of the detections at stake (`human_work.py`; other cut-offs below) |

## 3. Head and tail (`head_share.py`, `cut_views.py`)

| Class | felix detections | share | golden (labelled, 2 Hz) | share |
|---|---|---|---|---|
| head | 866,234 | 61.7% | 40,773 | 67.1% |
| single-view | 133,522 | 9.5% | 1,062 | 1.7% |
| border-cut | 84,993 | 6.1% | 5,487 | 9.0% |
| small (< 96 px) | 47,983 | 3.4% | 1,831 | 3.0% |
| partial (< 13 joints) | 47,229 | 3.4% | 2,302 | 3.8% |
| overlapped (> 0.2) | 222,936 | 15.9% | 9,312 | 15.3% |

Golden also has 5,063 detections on labelled frames that match no reference person (7.7%; 26% clear). These are false
detections or people the reference does not label.

**Border-cut detections.** On felix they are 98,216 (7.0%, counted without the exclusive order). 75.8% of them still
report at least 13 "found" joints (the fitted-skeleton effect the owner describes), 86.5% are multi-view and 91.8% are
in a 3D linked track. Border-cut views take part in 17.1% of all measured 3D joints of r019 (golden 28.1%); 84,852 of the
90,159 cut detections in the tracks contribute at least one joint. Joints measured with a cut view have a larger
worst-view reprojection residual: median 3.84 px against 3.06 px, p90 8.2 against 7.4 (golden 4.27 against 3.22).
This is an indication, not a test, because joints with more views have larger worst residuals. Whether leaving cut
views out of triangulation helps was not measured.

**Felix, head in long linked tracks by round.** Rounds 1-17 are machine work only (the code changed between them); the
reviewer's answers were applied in rounds 18 (160) and 19 (150).

| Round | linked tracks | >= 60 s | >= 300 s | >= 1200 s | 20 / 30 largest linked tracks | tail in >= 300 s |
|---|---|---|---|---|---|---|
| r001 | 657 | 81.6% | 27.3% | 0.0% | 25.7% / 32.4% | 17.1% |
| r002 | 430 | 93.7% | 58.9% | 4.0% | 39.0% / 49.6% | 47.2% |
| r005 | 370 | 95.1% | 66.0% | 9.2% | 46.1% / 56.8% | 53.2% |
| r011 | 273 | 96.8% | 76.7% | 30.5% | 56.6% / 67.6% | 62.4% |
| r017 (machine only) | 302 | 96.7% | 73.6% | 20.8% | 53.3% / 64.9% | 58.3% |
| r018 | 271 | 96.9% | 79.1% | 26.5% | 54.4% / 66.1% | 63.0% |
| r019 (310 answers) | 240 | 97.4% | 82.2% | 35.2% | 58.5% / 70.2% | 66.6% |

The bench with the current code and every answer (`without_tail.py`) gives 305 linked tracks and 60.4% in the 30
largest. r019 still used an association built before re-identification answers stopped joining detections
(`experiments/question_order`, "found on the way"), so r019 overstates what the current code gives.

**Golden, machine only (r008, 29 linked tracks):** 98.4% of the head is in linked tracks of 60 s or more and 94.3% in
300 s or more. 98.4% is in the 20 largest linked tracks, and 93.1% is in the person's own main linked track (74.4% at r000).

**The gap on felix (r019, `head_gap.py`).** 84,608 head detections short of 80%. The 199 linked tracks outside the 30
largest hold 257,854 head detections: linked tracks under 60 s hold 22,383 (135 linked tracks), 60-300 s 132,173 (47) and
300-1200 s 103,298 (17). The open unknowns naming those linked tracks: re-identification 183,340 detections, plus
14,447 with a swap; swap only 8,354; none 51,696. If every answer joined one of the 30, the 14 largest open
re-identification questions would reach 80% (the largest 40 add 19.5 points). Only 45 of 93 decided head
re-identification answers so far were "same", so about 30 answers is the realistic count.

## 4. Where the human work went (felix, `human_work.py`, `round19.py`)

461 answered tasks: 160 applied in round 18, 150 in round 19 and 149 pending. Each was placed on the solution the
reviewer saw. Reviewer seconds are the gap to the previous answer up to 10 minutes; a longer gap counts as a break and
gets the median of its type.

| Type | answered | head | tail | reviewer min, head / tail | answers to tail tasks |
|---|---|---|---|---|---|
| reidentify | 120 | 109 | 11 | 89 / 9 | same 10, none 1 |
| swap_check | 82 | 62 | 20 | 50 / 14 | same 19, none 1 |
| continuity | 27 | 0 | 27 | 0 / 28 | break 24, continuous 3 |
| cross_view_match | 109 | 8 | 101 | 13 / 44 | same 95 (94 had one candidate, 89 of them "same"), none 4 |
| detection_triage | 75 | 1 | 74 | 0 / 19 | person 73, unsure 1 (no "not a person") |
| pose_ownership | 38 | 0 | 38 | 0 / 13 | one person 32, two people 6 |
| policy / calibration | 10 | - | - | - | - |
| all | 461 | 180 | 271 | 152 / 129 | |

* The split is robust: with cut-offs of 30, 100, 300 or 1,000 head detections (at least 50% of the stake) it is
  199/252, 180/271, 174/277 and 166/285 head/tail. Tail tasks put 36 k head detections at stake in total; head tasks
  put 1.35 M at stake.
* Images shown that were clear views: head re-identification 58%, tail cross-view 68%, triage 8%, pose ownership 8%,
  continuity 21%.
* The continuity tasks are tail by this measure, but they follow from "someone else" flags raised in head tasks
  (24 of 27 confirmed a switch). They protect the purity of head tracks.
* Tail tasks answered while a head task naming one of the same linked tracks was still unanswered: 40 of 92 (batch 18),
  45 of 86 (batch 19), 30 of 92 (pending).

**The order.** Within re-identification, the engine's priority (detections at stake) correlates with head detections
at stake: Spearman 0.92 (round 1), 0.92 (12), 0.96 (18), 0.97 (19). Within that type, volume order is already
head-first. Across types it is not, because every type has its own budget.

**Round 19's open set** (the unknowns the round-19 tasks were chosen from):

| Kind | open | head | tail | asked (head / tail) | held back (head / tail) |
|---|---|---|---|---|---|
| identity_link | 210 | 88 | 122 | 34 / 6 | 54 / 116 |
| identity_swap | 25 | 23 | 2 | 23 / 2 | 0 / 0 |
| association | 75 | 0 | 75 | 0 / 40 | 0 / 35 |
| unassigned | 146 | 0 | 139 (+7 policy) | 0 / 25 | 0 / 114 |
| pose_ownership | 17 | 0 | 17 | 0 / 15 | 0 / 2 |
| tracklet_purity | 21 | 0 | 21 | 0 / 20 | 0 / 1 |

The engine asked 165 tasks: 57 head and 108 tail, with 428,704 head detections at stake. A head-first choice of 165
would ask all 111 head unknowns and 54 tail ones, with 466,887 head detections at stake (+9%). The two choices share 68
unknowns. The held-back head questions are small: 30 k head detections in total.

## 5. Does a settled head make the tail easier?

### 5a. Who could be where

**Golden (`presence.py`; the reference stands in for a settled head).** Every 3D component of r008 is given its
reference person, and a person's settled track is the union of their components. A candidate is excluded from a tail
item when at max(2, 10%) of the item's instants it is measured elsewhere: its projected joints miss the box
(IoU < 0.05), or for a fragment it is more than 1 m away. When it is unmeasured, it is excluded if it could not have
walked to the item from its positions before and after (12 m/s, the engine's candidate gate, or 2.5 m/s, plus 0.5 m).
At 12 m/s:

| Tail item (truth) | items | today: engine linked tracks, median feasible (truth feasible) | settled persons: median feasible (truth feasible) | exactly one left |
|---|---|---|---|---|
| single-camera tracklet (a person) | 24 | 16 (96%) | 4 (100%) | 0 |
| single-camera tracklet (nobody in the reference) | 53 | 15 | 4 | 0 |
| short fragment < 60 s (a person) | 5 | 15 (100%) | 4 (80%) | 0 |
| short fragment (nobody) | 2 | 14 | 4 | 0 |

At 2.5 m/s the results are within one item of these. The four persons left are the true one plus golden's
rarely-tracked people (persons 13-16: 75 to 923 labelled detections, 6-50% head). They are feasible almost everywhere
because they are almost never measured. If only linked tracks of 60 s or more are settled, these people drop out of the
pool and 23 to 25 of the 53 "nobody" tracklets have exactly one feasible person left: all wrong. Elimination is unsafe;
the engine's rule "no identity by elimination" stands.

**Felix (`replay_order.py`, the `experiments/question_order` bench).** Re-identification questions only, answered from
the record. At the start, 149 questions are head and 178 tail.

| Order | round size | answers (head / tail) | tail questions settled without an answer | feasible candidates per tail question, after all answerable head questions |
|---|---|---|---|---|
| engine (volume) | 10 | 26 / 8 | 8 | 18.3 (start 19.0) |
| head first | 10 | 26 / 8 | 8 | 18.3 |
| tail first | 10 | 27 / 13 | 2 | 18.2 |
| any of the three | 40 | 26 / 13 | 2 | 18.2 |

Head first saves 5 tail answers of 13 against tail first, but only when questions are answered in small rounds; the
engine's volume order already behaves this way. The record can settle only 26 of 149 head questions, so the felix head
is far from settled in this test and the tail's candidate lists barely shrink. Golden: 14 questions (5 head, 9 tail),
14 answers in every order.

### 5b. Appearance by range, visibility and camera

**Golden (`gallery.py`).** A gallery is a person's HEAD detections in the query's camera, at least 30 s away from the
query. "Today" is the candidate's clear views 3-60 s around the query, and only for a clear query (the engine's
rule). The candidates are the persons allowed by presence (median 5; truth always included) or all 17. The table is
for the 9,818 tail queries of the last 300 s (1,196 groups of person, camera and 10 s). `ft_g0` is fast-reid
fine-tuned on the engine's own tracks of the first 300 s, with no reference labels.

| Method | gallery | candidates | comparable | right of comparable |
|---|---|---|---|---|
| fast-reid | head gallery | all 17 | 100% | 74.8% |
| fast-reid | head gallery | presence | 100% | 88.4% |
| fast-reid | head gallery, range-matched | presence | 100% | 89.6% |
| part colours | head gallery | presence | 99% | 95.0% |
| ft_g0 (recording model) | head gallery | presence | 100% | 96.3% |
| any of the three | today (window, clear query) | presence | 1% | 99-100% |

Chance is 6% among all 17 and 19% among the presence candidates. Head queries for comparison: 98.5% / 99.4% / 99.6%.
Matching the gallery to the query's range adds about one point for fast-reid and nothing for the others.

Tail queries by box height (all 600 s; ft_g0 last 300 s; presence candidates):

| Box height | queries | fast-reid | part colours | ft_g0 |
|---|---|---|---|---|
| < 64 px | 51 | 76.5% | 90.2% | 86.4% (22) |
| 64-96 | 1,918 | 74.7% | 91.0% | 92.9% |
| 96-128 | 3,807 | 78.6% | 87.1% | 87.3% |
| 128-192 | 7,361 | 86.6% | 96.5% | 99.3% |
| 192-256 | 2,704 | 93.2% | 97.6% | 99.2% |
| >= 256 | 4,153 | 94.3% | 96.6% | 98.4% |

Other cuts (part colours / ft_g0):
* border-cut: 96.6 / 99.0 against 93.5 / 95.1 for uncut, so appearance works on them; their keypoints are the
  problem (section 3);
* overlap above 0.8: 84.8 / 87.8;
* single-view: 83.8 / 98.2, fast-reid 57.6;
* cameras range from 86.5% (golden-2) to 99.7%.

Within golden's range (50 px and up) there is no box size below which appearance carries nothing. Felix's 3,181
boxes under 64 px were not tested.

**Whole items** (the single-camera tracklets and fragments of 5a; mean similarity over the item, presence candidates):
the right person comes first for 21 (fast-reid), 23 (ft_g0) and 24 (part colours) of 29 person items. A threshold that
keeps every right item assigned (fitted on this set) still assigns 43, 38 and 20 of the 53 "nobody" items. The
leftover single-camera tracklets are much harder than the average tail detection, and appearance has no usable open-set
"nobody" decision.

**Felix (`felix_gallery.py`; truth: the reviewer).** Questions with a "same" and a "different" candidate. "Window":
today's comparison, clear views within 10 s of the shown images. "Settled": the candidate's head detections in the
r019 linked track, minus every detection of the reference's identity, so the task's own answer cannot leak into the
gallery.

| Questions | method | window: right pairs | fragment gallery | settled gallery |
|---|---|---|---|---|
| head re-identification (42 tasks) | fast-reid | 76/92 (83%) | 74/81 (91%) | 98/104 (94%) |
| | part colours | 84/92 (91%) | 79/81 (98%) | 100/104 (96%) |
| | ft17 (felix model) | 88/92 (96%) | 78/81 (96%) | 102/104 (98%) |
| tail re-identification (10) | all | 25-27/27 | 21-25/25 | 21-26/26 |
| swap, head (56) | all | 56/56 | 35/35 | not meaningful (the continuation is the reference's own identity) |
| cross-view, tail (6 with two candidates) | all | 8-10/10 | 5-6/6 | 5-6/6 |

**Cross-view questions with one candidate** (91 with a verdict). The candidate's rank among every r019 linked track's
head gallery in that camera, with the tracklet taken out of the galleries:

| Method | verdict | tasks | ranked 1st | ranked <= 10 | ranks of the rejected |
|---|---|---|---|---|---|
| fast-reid | same | 88 | 47 | 80 | |
| fast-reid | none | 3 | 0 | 0 | 83, 94, 112 |
| ft17 | same | 88 | 45 | 88 | |
| ft17 | none | 3 | 0 | 0 | 49, 111, 133 |

The top-10 cut-off was chosen after looking, and 3 negatives cannot bound a false-accept rate (the 95% upper bound
with 0 of 3 is 63%).

### 5c. Other things the head gives

People present at once: golden median 15 (17 in total); felix median 11 tracked linked tracks, max 21. A count does not
close the world. Golden has rarely-tracked people (person 14: 94% of their detections in one camera, 6% head), and 53
of 77 single-camera tracklets are nobody the reference labels. Entries and exits were not modelled.

## 6. What deferring the tail costs (`without_tail.py`)

The felix hour was associated again without the constraints of the 280 tail tasks (128 same, 75 different, 54
undeterminable, 55 bad pose, 24 split, 20 duplicate, 10 not a person removed). Autofit's evidence is the replay with
every answer as a hint in both solves, so the tail answers still reach the "head only" solve through the tracker.

| Solve (current code) | linked tracks | head in >= 300 s | head in >= 1200 s | 30 largest | open association / unassigned / re-identification |
|---|---|---|---|---|---|
| every answer | 305 | 76.5% | 20.5% | 60.4% | 209 / 232 / 276 |
| head answers only | 306 | 74.6% | 17.4% | 61.2% | 216 / 262 / 279 |

* The tail answers moved the head by 2-3 points on duration and not at all on person-long share.
* Wasted tail work: withdrawn (superseded) tasks cost no answers. The 74 triage "person" answers resolved their
  unknowns without adding identity information.
* Single-camera people never reach the head (golden person 14). A head-first gate must therefore open the tail on a
  deadline, not only on coverage.

## 7. Proposals for task creation

The engine's rules stay: no invented labels, human answers authoritative, and closures only by rules validated with a
measured error. These go in `RECIPE` with a decision-log entry. Task order changes no label.

| # | Proposal | Evidence | Expected saving | Risk; what would expose a wrong closure |
|---|---|---|---|---|
| 1 | **Head-coverage measure** in `solve.json` and on the dashboard: head detections (clear + multi-view) in the K largest linked tracks, K = expected people (new per-dataset operator input), plus head in 20 min+ linked tracks and the count of open head questions | felix 64.9% → 70.2% (r017 → r019), current code 60.4%; golden 98.4% | none by itself: it tells when to switch phase | K is a guess; it is an upper bound (a person in two large linked tracks counts twice) |
| 2 | **Head/tail class on every unknown** (`stages/solve.py: extract_unknowns`): `n_head` and `head_share` of the detections at stake, as in `human_work.StakeFinder`; priority = `n_head`, and for `identity_link` the head detections of the whole linked track, so long fragments join first | within re-identification the priority already correlates 0.92-0.97 with head volume | small within a type | none (order only) |
| 3 | **Phases instead of per-type budgets** (`stages/tasks.py: ROUND_BUDGET`). Before the gate: one round budget filled by `n_head` over the head kinds (head `identity_link`, `identity_swap` between linked tracks of 60 s or more, `identity_conflict`, `tracklet_purity` that follows a flag in a head task), with at most about 10% for tail kinds. Gate: coverage >= 80%, or no head unknown open or answerable, or N rounds (liveness for single-camera people). The reviewer is told "head phase: joining long tracks; N single-camera questions wait for it" | 46% of reviewer minutes went to tail; round 19: 57 head / 108 tail asked, 54 head held back; without the tail answers the head is 2-3 points lower on duration and not lower on person-long share; head first settles 6 of 178 tail re-identification questions | about 100 tail tasks per round moved after the head; felix needs about 14-30 head answers for 80% | tail labels arrive later; tail kinds are listed, not dropped |
| 4 | **Triage of single-camera tracklets closed by rule** ("a person seen by one camera, identity unknown"), with a 10% audit sample, instead of one question per tracklet | 74 of 74 decided answers "person", 0 "not a person" (95% upper bound on the error about 4%) | about 65 of 75 answers so far (19 min) | a wrong closure keeps a false detection as a single-camera person; no logic exposes it, only the audit. Keep the rule off for border-cut tracklets |
| 5 | **Single-candidate cross-view questions pre-selected**, ranked by the head gallery of the recording model; automatic closure only after validation on at least 30 rejections (golden association questions and further felix answers) | 89 of 94 "same"; the candidate in ft17's top 10 for 88 of 88 "same", 0 of 3 "none" (cut-off chosen after looking) | now: faster answers; after validation up to about 85 of 94 answers | exposed by later "someone else" flags on the tracklet's images in that linked track's questions, by the tracklet's mismatch with the person's projected 3D pose when other views measure them, and by the swap and continuity checks. Rule-closed tracklets must never become training labels of the recording model |
| 6 | **After the gate: tail linking questions name settled persons, not fragments**, ranked by presence + head gallery (part colours or the recording model), always with "nobody of these" | golden: 16 → 4 candidates per tracklet, truth kept 100%; per detection 95-96% right; whole tracklets 21-24 of 29 | fewer "none of these" rounds (not measured) | no closure: elimination and open-set appearance both measured unsafe (20-43 of 53 nobody tracklets would be assigned) |
| 7 | **Train or retrain the recording model on the settled head only** (clear, multi-view, linked tracks of 300 s or more) at the gate, and use its galleries for the tail ranking | ft_g0: 96.3% of golden tail detections; wrong tracks teach their errors (`experiments/reid_finetune`) | better ranking of tail questions | still an order, never a decision |
| 8 | **Pose ownership deferred to the tail phase**, unchanged | 32 of 38 "one person" (84%): not closable | 38 answers move later | none |
| 9 | **Border-cut detections**: a cut box's "found" joints should not count as clear, and they should not be shown as reference images; whether to exclude cut views from triangulation needs its own test | 76% of cut boxes report >= 13 joints; cut views feed 17% of felix 3D joints; their joints' residuals are higher | not measured | dropping them loses 3D where only cut views exist |

The 120 s re-identification candidate window (`temporal.candidate_gap_s`) cuts real matches. 48 of 109 head
re-identification answers were "none of these". Widening the window for head questions once coverage is high was not
measured here.

## 8. What this does not show

* One felix hour and one 10-minute golden clip. Golden's head is already settled by the machine, so golden can test
  the mechanisms only with the reference standing in for perfect head answers.
* The felix truth is the reviewer's answers to the questions the engine chose to show. Single-image flags before
  2026-11-19 22:11 undercount (used only for exhaustive batches).
* Person-long coverage is an upper bound (the K largest linked tracks, K guessed). The felix number depends on the solve:
  r019 70.2%, current code 60.4%.
* The replay simulates re-identification questions only. The record can answer 36 of 327, so the test of "head
  settles tail" is small. Cross-view, triage and pose questions were not replayed.
* `without_tail.py` keeps Autofit's hints from every answer, so it measures a lower bound of what the tail answers add.
* The golden per-detection appearance numbers are per detection and correlated in time (9,818 queries, 1,196 groups).
  The leftover tracklets are harder.
* No proposal was implemented. The savings in section 7 are inferences from these measurements.
* Reviewer seconds are inferred from answer timestamps.

## 9. Reproduce

From the repository root with `PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv\Scripts\python.exe`:

```
experiments/head_first/head_share.py golden ; head_share.py felix   # tables 3 (builds the detection tables)
experiments/head_first/cut_views.py felix ; cut_views.py golden
experiments/head_first/head_gap.py                                   # the gap to 80%
experiments/head_first/human_work.py                                 # section 4; writes tasks_classified.json
experiments/head_first/round19.py
experiments/head_first/presence.py                                   # 5a golden; writes presence_items.json
experiments/head_first/replay_order.py golden 1 10                   # needs question_order's association caches
experiments/head_first/replay_order.py felix 10 40                   #   (read only); about 10 min
experiments/head_first/gallery.py                                    # 5b golden (CPU, about 10 min; after presence.py)
experiments/head_first/felix_gallery.py ; felix_gallery.py single    # 5b felix (after human_work.py)
experiments/head_first/without_tail.py                               # section 6 (associates the hour again, about 11 min)
```

Appearance caches are read from `experiments/part_appearance` (crops, part colours, fast-reid, `ft_g0`, `ft17`) and
`experiments/reid` (golden fast-reid). Printed tables are in `C:\data_engine_data\_scratch\head_first\report_*.txt`.
