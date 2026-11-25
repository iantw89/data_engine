# Generalising human answers into automatic decisions; from rounds to a dynamic model (2026-11-22)

Question: can an answer be adopted for "safely similar" situations, how should questions be designed so one
answer settles a class, and what would a continuous model need in place of fixed rounds?

Scripts: `common.py`, `build_table.py`, `clusters.py`, `analysis.py`, `golden.py`, `alternation.py`.
Outputs: `C:\data_engine_data\_scratch\answer_generalisation` (`clusters.txt`, `analysis.txt`, `golden.txt`,
`felix_tracklets.txt`, `alternation.txt`, `detectability.txt`). Data: the felix hour (461 answered tasks, 257 min
of answering measured as time between answers, pauses over 5 min replaced by the type's median) and golden's
first 10 minutes (reference = truth). Nothing was written to a workspace.

## 1. Verdict

* The largest repetition is not similarity but **identity**: 83 of 451 answers (18%, about 47 min) were given to
  a question whose subject had already been answered and applied; 72 got the same answer again. Fix first.
* **Evidence classes generalise; situation clusters do not.** Three classes have one answer so far (section 3).
  Clusters of "same people / place / camera stretch" predict nothing the class does not, and for
  re-identification and swap checks adopting a neighbour's answer is wrong 20-50% of the time.
* The owner's example (a raw tracklet hopping between the same few people) is real: about 1% of tracked detections
  carry 25% of reviewer time. One decision per scene is the right unit; it is a proposal, not yet measured.
* A dynamic model is feasible in three levels. As the engine is wired today, every answer makes the whole chain
  stale; logically 51 answers need nothing, 79 identity only, 184 an association window, 137 the tracker input.
* The record is too small to adopt anything at a 1% bound (needs 299 answers without exception; the best class
  has 103 including golden).

## 2. How repetitive the work is

Answers and time per type: re-identification 120 (90 min, median 34 s), cross-view 109 (57 min, 14 s), swap
check 82 (56 min, 25 s), triage 75 (12 min, 4 s), pose ownership 38 (13 min, 7 s), continuity 27 (28 min, 48 s).

### 2a. The same question again (`clusters.txt` A)

| Type | Answers | Subject answered before | Same outcome | Minutes |
|---|---|---|---|---|
| swap check | 82 | 32 | 32 | 21.5 |
| re-identification | 120 | 26 | 15 (others: "unsure" or "none" then a match among new candidates) | 18.3 |
| cross-view | 109 | 12 | 12 | 0.8 |
| pose ownership | 38 | 8 | 8 | 2.1 |
| continuity | 27 | 5 (share a reference image) | 4 | 4.3 |

Round 19 has 58 open unknowns whose question was answered and applied (swap 19, identity link 14, association
12, unassigned 7, pose ownership 6). Why, as far as traced:

* Swap check: `_human_verified` needs a human "same" across the moment for both linked tracks of a crossing; the
  question asks about one. Of 45 applied "stay" answers, 26 still have an unverified entry at the same moment in
  round 19; exchanges are excluded from human verification (9 of 9 stay flagged). Read from code and counts,
  not run.
* Cross-view: 13 "same" constraints have the tracklet without linked track in round 19 (e.g. constraint 341: joined to
  linked track 744 in round 18, alone again in round 19). The tracklets are open because of `same_camera_overlap`.
  Not traced further.
* Pose ownership: 5 of 20 "duplicate" constraints leave two linked tracks; "two people" never closes the unknown.
* Human constraints the round-19 solution violates outright: 20 (11 "someone else" flags inside one linked track,
  5 duplicates, 3 same, 1 split) of 662.

### 2b. Situation clusters (`clusters.txt` B/C)

Single linkage within a type. "People": share a round-19 linked track; "place": reference within 1.5 m (or 150 px in
one camera); "camera": same reference camera. Answers after a cluster's first:

| Definition | re-id | cross-view | swap | triage | pose own. | continuity |
|---|---|---|---|---|---|---|
| people, 30 s | 21 | 42 | 56 | 0 | 12 | 10 |
| people, 120 s | 31 | 52 | 63 | 0 | 13 | 12 |
| place, 120 s | 20 | 46 | 27 | 28 | 10 | 2 |
| camera, 30 s | 51 | 50 | 63 | 17 | 13 | 9 |

So 25-75% of answers follow a similar earlier one, depending on the definition. Much of the swap and pose
ownership clustering is the re-asks of 2a.

## 3. Would adopting a confirmed result have been right

### 3a. Within situation clusters (adopt after the first answer; contradicted / covered)

| Definition | re-id (match / none) | cross-view | swap (stay / not) | pose own. | continuity |
|---|---|---|---|---|---|
| people, 30 s | 6 / 21 (29%) | 0 / 42 | 11 / 56 (20%) | 0 / 12 | 1 / 10 |
| people, 120 s | 12 / 31 (39%) | 1 / 52 | 20 / 63 (32%) | 0 / 13 | 1 / 12 |
| place, 120 s | 4 / 20 (20%) | 0 / 46 | 0 / 27 | 0 / 10 | 1 / 2 |
| camera, 30 s | 21 / 51 (41%) | 0 / 50 | 18 / 63 (29%) | 0 / 13 | 1 / 9 |

Where the cluster is right, "always the commonest answer of the type" is right on nearly the same answers
(cross-view 42 of 42, triage all). Requiring 2-3 confirmations leaves under 30 covered answers per cell with
upper bounds of 13-25%. Swap by place (0 of 27, bound 12.5%) is mostly the same moment re-asked. Clusters carry
no usable information beyond the class on this record.

### 3b. Evidence classes (`analysis.txt` 5)

| Class | Answers | Expected answer | Exceptions | 95% bound | Outside the class |
|---|---|---|---|---|---|
| cross-view: one candidate, projected 3D pose, >= 10 frames, >= 50% matching | 92 (12 repeats) | first candidate | 0 | 4.0% | 6 of 15 other |
| same class on golden, against the reference | 11 | first candidate right | 0 | with felix: 2.9% | - |
| triage: single-camera tracklet | 74 | real person | 0 | 4.9% | - |
| swap: crossing, no raw tracklet contradicting, >= 0.3 m | 38 (17 repeats) | stay | 0 | 9.2% | 13 of 44 not stay |
| pose ownership: both poses in 2+ frames | 22 | duplicate | 1 | 21.8% | one frame: 5 of 16 two people |
| re-identification | 106 | - | 55 match / 51 none | no class found | - |

Logical closure inside a batch: 1 of 422 re-identification verdicts was implied by earlier answers on the
questions as shown (the question_order bench found 6 of 39 after re-deciding the linked tracks). The swap-check
"implied" figures in `analysis.txt` 2 are trivial and should be ignored.

### 3c. How far one statement may be spread (golden, truth; `golden.txt`)

| Unit | Detections | Not the unit's main person |
|---|---|---|
| solver tracklet | 60,023 | 12 (0.020%) |
| clear run (overlap <= 0.2, gap <= 5 frames) | 46,976 | 32 (0.068%) |
| whole raw tracklet | 60,280 | 1,845 (3.06%) |

Consecutive labelled detections of one tracklet are different people in 0 of 31,427 pairs without overlap, 1 of
14,055 under 20%, 7 of 10,095 at 20-50%, 4 of 2,817 above 50%. Overlap is the risk factor; the tracklet is a safe
unit.

### 3d. Would a wrong adoption be exposed (`detectability.txt`)

* Swap: of 13 answers that were not "stay", 11 had a contradicting raw tracklet and 12 had some swap cue; with no
  swap cue, 30 stay and 1 not (a "both": one person tracked twice). The cues are the net; the class without a
  contradicting raw tracklet had 49 stay and 2 not.
* Cross-view: all 6 exceptions lie outside the class (two-view geometry, 2+ candidates, 0% matching). No wrong
  adoption exists inside it, so detectability inside is unmeasured.
* Pose ownership: 5 of 6 "two people" are one-frame cases, outside the adoptable class.
* "Someone else" flags (77, exhaustive period): 51 on boxes covered >= 20% by another person, 26 on clear views;
  42 carried the group's linked track, so the labelling itself gave no sign. Flag rate rises from 1.5% (no overlap)
  to 7.2% (over 60% covered).
* Triage has no independent check (one camera): audit by sample only.

## 4. Task designs

Proposals; only the audit arithmetic is replayed on the record.

* **Class audit instead of members.** Warm-up of N agreeing answers, then 1 in k audited; an exception suspends
  the class. Replay (person answers / total): cross-view class 26-27 of 92 at N = 10-20; triage 22-25 of 74;
  swap class 15-21 of 38. No automatic answer wrong in these three. With N = 10 on the two weak classes the
  scheme makes 1 (pose ownership 2+ frames) and 4 (swap, everything else) wrong automatic answers: N must match
  the bound wanted (3/N: 10 gives 26%, 30 gives 9.5%, 59 gives 5%).
* **Which member to ask.** Audit the least certain members (lowest matching share, closest distance, most
  overlap), not a random one, plus a random share to keep the estimate unbiased. Not measured.
* **Swap check.** Ask about both parties on one screen (A before and B before, against the two after), so one
  answer verifies the crossing. Removes the 32 repeats.
* **Scene question for hopping raw tracklets.** One screen per scene: the interval, the cameras, the N people as the
  3D tracks have them; "are these N the people here; is this raw tracklet unreliable during the interval". The
  answer detaches the raw tracklet's detections in the interval for geometry to assign one by one. A 10-crop strip
  with 5-7 switches (11 of 27 strips, 100-250 s each) cannot say where the unsampled detections between crops
  belong.
* **On a contradiction.** Suspend the class, ask its nearest members by evidence, then look for the cause: a bad
  pose on the reference, an earlier link, a mount shift. By-catch matters: 11 of 52 cross-view class answers
  carried a pose flag; 20 of 49 triage answers a "someone else".

## 5. Root causes (`alternation.txt`)

Alternating stretch: 3+ label changes at most 5 s apart in one raw tracklet, with a label coming back.

* felix, round-19 linked tracks (no truth): 249 stretches, 1,427 changes, 13,871 detections, 2,218 camera-seconds;
  3-4 linked tracks typical; felix-2 has 138, felix-5 50.
* Answered questions with an image inside one (2 s margin): 90 of 461, 64.6 min: swap 32 of 82, re-identification
  24 of 120, triage 17 of 75, continuity 12 of 27, cross-view 5 of 109.
* 28 scenes; 16 have questions, 7 have five or more; 92 questions, 76 beyond the first of a scene. Largest:
  2-36 s (13 questions), 540-642 s (12), 3510-3578 s (11), 3026-3087 s (10).
* golden (truth): 5 true stretches, all in golden-2, 55 labelled detections; the solution labels 35 right, 17
  without linked track, 3 wrong. The solution's own labelling finds 2 of the 5 and 7 of its 9 are not true
  stretches, so the detector over-reports. The felix count is an upper estimate.

Not shown: that one scene decision would have removed those 76 questions. Many are re-identifications of
fragments the hopping produces; whether detaching the raw tracklet removes the fragments needs a solve.

## 6. Dynamic model

What each answer logically forces (`analysis.txt` 4): nothing 51; identity only 79; association 184; tracker
input (rejected or bad pose) 137. 337 of 451 change a label. Today any same / different / split / not_person /
duplicate / bad_pose constraint makes Autofit and the solve stale: rounds 18 and 19 took 61 and 54 min (solve
19-26, recovery 31-33); the identity lap takes 1-2.5 min in the engine, 5-15 s on the bench.

Proposed levels and triggers:

| Level | Trigger | Cost | Fired on the record |
|---|---|---|---|
| close | every answer: mark its unknown closed, withdraw questions it settles | immediate | 461 |
| identity | answer touching identity links or a swap moment | seconds on the kept association | 400 |
| association window | K pending answers that move detections, or their label volume above a share | minutes if windowed (not built) | 33 / 17 / 8 for K = 5 / 10 / 20 |
| lap | M pending tracker-input answers, a failed class audit, calibration or alignment decision, violated constraints above a count | about an hour | 6 / 3 / 1 for M = 20 / 40 / 80 |

Discrepancy measures available now: human constraints the solution violates (20 of 662 in round 19),
answered-and-applied questions still open (58), class audit failures, automatic decisions contradicted by a
later answer.

Queue staleness: a full round closed 149 and opened 115 unknowns in round 18 (132 and 95 in round 19) against
about 590 open; identity links alone 49 closed and 62 opened in round 18. A queue built before a lap is
therefore about a fifth stale after it; inside the identity level the bench saw 2 questions disappear and 165
of 288 lose a candidate over 39 answers, so open questions must be refreshed, not rebuilt.

Needed: an `adoptions` record (class, rule version, the human answers it rests on, the members decided, state
adopted / audited / revoked); automatic decisions stored as `machine:<class>` constraints, never as human ones,
revoked by deactivating them when an audit fails or a human answer contradicts; a check after every solve that
each applied answer closed its unknown; a windowed association (does not exist); the web app applying an
answer on submit and refreshing open tasks. Unchanged: append-only human evidence keyed by detection keys,
"different" never bypassed, thresholds in `config.RECIPE`, the full lap as the only path for tracker input.

## 7. Design proposal

1. Make answers close their questions (2a). Expected: up to 83 of 451 answers, 47 min. No error risk.
2. Evidence classes as machine rules backed by answers. Adopt now, with 1-in-10 audit: the cross-view class
   (0 of 103, bound 2.9%; exceptions seen only outside it) and triage "real person" (0 of 74, bound 4.9%; no
   net, so audit is the only protection, and never "one person"). Saving at warm-up 20: 65 and 49 answers,
   about 33 and 8 min; 22 and 6 such unknowns are open now.
3. Swap "no contradicting raw tracklet, >= 0.3 m": adopt only after step 1, because 17 of its 38 answers are
   repeats; the cue net caught 11-12 of 13 real exceptions.
4. Do not adopt: re-identification by any cluster, pose ownership (22 answers, 1 exception), swap outside the
   class, anything by situation cluster.
5. Pilot the scene question on the six largest scenes and measure questions removed by a solve.
6. Dynamic levels as in section 6, the close and identity levels first.

Risks: one recording, one reviewer; classes defined after seeing the answers (no held-out test); bounds of 3-9%
are not 1%; automatic answers lose image flags.

## 8. What this does not show

* No held-out validation: the classes were found and scored on the same answers. A second recording, or the
  next felix batch, is the test.
* Detectability inside the adoptable classes is unmeasured (no wrong member exists). Injecting wrong attaches
  and counting how many geometry or a constraint check exposes would settle it.
* The causes of the re-asks are read from code and counts, not confirmed by running the solver.
* felix has no truth: "alternating stretch" uses round-19 linked tracks, which fragment about 20-30 people into
  about 270 linked tracks; the golden check says the detector over-reports.
* Windowed association cost is an assumption; it is not implemented.
* The scene question and the two-party swap screen are untested designs.
* Image flags before 2026-11-19 22:11 undercount; flag tables use later answers only.

## 9. How to reproduce

From the repository root, `PYTHONPATH=src`, `PYTHONIOENCODING=utf-8`, `.venv\Scripts\python.exe`:

    experiments\answer_generalisation\build_table.py                 (tasks.json, captions.json)
    experiments\answer_generalisation\clusters.py    > clusters.txt
    experiments\answer_generalisation\analysis.py    > analysis.txt
    experiments\answer_generalisation\golden.py      > golden.txt
    experiments\answer_generalisation\golden.py felix > felix_tracklets.txt
    experiments\answer_generalisation\alternation.py > alternation.txt

`detectability.txt` came from an inline run over `tasks.json` (swap cues parsed from each task's "why" text);
it has no script yet.
