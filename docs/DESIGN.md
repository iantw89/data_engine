# Data Engine design

Status: first version, 2026-11-18. Working example: `felix_20251223173052_20251223183103`
(7 cameras, 2048x1536, 10 fps, about 60 minutes, a class of roughly 20 people).

## Terms

| Term | Meaning |
|---|---|
| raw tracklet | the single-camera tracker's (BoT-SORT) output for one id, as the `tracklets` stage writes it; it may hold several people |
| tracklet | a 2D sequence of detections of one camera tied to one person: the part of a raw tracklet the solver handles as a unit after the cuts at gaps, box jumps and switches |
| track | a continuous 3D unit: tracklets of several cameras associated at the same time (`tracks3d.npz`); a track may be seen by one camera only (a single-camera track) |
| linked track | a chain of tracks the solve links over time (motion links, re-identification, human answers, joins); usually still incomplete |
| identity, global track | a linked track that is complete: no other track has detections of this person and it holds all of them (a person who is done, `tasks/done.py`) |

Some persisted names keep older words, so that existing workspaces, stored answers and the web API keep
working: npz and json keys (`identity_{camera}` in `solution.npz`, `tracklet` arrays), unknown kinds and task
types (`identity_link` is about linking tracks; also `identity_swap`, `identity_conflict`, `tracklet_purity`),
the `identity` lap and module names such as `solve/identity.py`.

## 1. Principles (from the golden-set work)

| Learning from `cvat_labeling` / `data_management` | What the engine does |
|---|---|
| Iteration worked: resolved assignments made undecidable ones decidable. | The solve stage is a fixpoint loop; a human round adds constraints and reruns it. Progress is the shrinking unknown ledger. |
| Unknown is not negative; "unresolved" is a valid state; no identity by elimination, no new-person default. | Unknowns are first-class records. "Unsure" is a valid answer and creates no constraint. Elimination only removes *competitors*; the remaining candidate still has to pass its own evidence gate. |
| Human negatives are never bypassed; evidence is never deleted. | Constraints are append-only; a later human answer supersedes with provenance. `different` pairs are forbidden before any machine merge. Rejected detections stay in the raw store. |
| Answers bind to the detections actually shown, not to track numbers. | Every constraint and unknown subject is made of detection keys `camera/frame/index` into the immutable raw store. |
| Tracker ids are proposals; a missed switch is expensive, a wrong cut is cheap. | Raw tracklets are cut at tracker gaps and box jumps; tracklets are re-joined only by evidence. |
| Two-view geometry has epipolar ambiguity; low reprojection error is not plausibility. | Pairwise evidence only bootstraps. Merges need pooled N-view support; plausibility vetoes (floor, ceiling, room); then 3D-first refinement by projection. |
| Never interpolate or invent; absent means unmeasured. | Triangulation gates (2+ views, 8 degrees, 12 px, positive depth); failed joints are NaN. |
| Never silently change models, thresholds, calibration or timing. | The recipe is hashed into every stage's input hash and manifest; the post-filter and tracker settings are read from `prelabel_policy.json` and must equal the recipe. Mount corrections are applied only on a human decision. |
| Resending an identical unclear page teaches nothing. | A question answered "unsure" is not re-asked with the same evidence. |
| Evidence images must show measured keypoints next to an unobscured person, plus room context. | The renderer draws thin skeletons on crops and offers the full frame. |
| Recording-specific offsets and calibration must not be reused blindly. | Alignment is estimated per dataset over the whole recording; a mount check runs per dataset. |

## 2. State machine

Stages are functions of (recipe section, upstream outputs, active constraints). Each run
stores an input hash; a stage is *fresh* while its hash is unchanged, *stale* otherwise.
`Engine.advance()` applies answered tasks, runs every stale stage in order, turns the
remaining unknowns into tasks and closes the round with a summary. A stage may ask for a
*lap*: earlier stages run again within the same round because it produced something they
consume (`StageResult.rerun`). The stage judges whether a lap is worth its cost; the engine
bounds the laps of a round and keeps an unserved request for the next one. Tasks are built
once, after the last lap. The recover stage asks for two kinds of lap: an *Autofit lap*
(Autofit, the whole solve, the recovery: about an hour per recorded hour) and an *identity
lap* (the solve links tracks again on its kept association, the recovery continues
from its previous result: seconds to minutes).

| Stage | Runs | Produces | Owns unknowns |
|---|---|---|---|
| `ingest` | once | `dataset.json`: per camera the ordered files with verified overlap trims; file boundaries the catalog could not verify are compared pixel by pixel (`overlap.py`); frame index | `stream_layout` |
| `detect` | once | detection shards per camera (boxes, 17 keypoints, raw heatmap peaks), every native frame | - |
| `calibration` | once, again on a human decision (base: the dataset's stored calibration in data_management, else the site default) | `calibration/calibration.json`, mount check | `calibration` |
| `align` | once, again when calibration geometry changes | `alignment.json` (label payload), `sync_table.npz`, report | `alignment` |
| `tracklets` | once | post-filter + BoT-SORT + over-split, per camera | - |
| `autofit` | whenever reviewer answers change its hints (a *replay*); again as a lap when `recover` produced enough detections it has not seen | `evidence/autofit/labels.npz` and `evidence/autofit/reverse/labels.npz`: Autofit raw track id per detection from a forward and a backward pass, `hints.npz` (what reviewers said, as the tracker takes it), `tracker.json` (CPU; per pass Autofit's native C++ tracker when it reproduces the Python one on 300 sync frames of the recording with the same hints and direction: 80 s per pass for the felix hour, 12 s for golden's 10 min; otherwise the Python tracker: 13 min per pass for the felix hour, 2.5 min for golden's 10 min); input: the kept detections minus those reviewers rejected, plus `evidence/autofit/extra.npz` (recovered poses). Autofit's global track merger is not run | - |
| `solve` | every round; again as an identity lap when `recover` measured positions that make more tracks linkable (association reused from `solve_state/`) | `solution.npz`, `tracks3d.npz`, `solve.json` (with `answer_check`: did the answers take effect), `alignment_check.json`, `swap_check.json` | `association`, `identity_link`, `unassigned`, `pose_ownership`, `tracklet_purity`, `coverage`, `alignment`, `identity_swap`, `identity_conflict`, `answer_conflict`, `pose_quality` |
| `recover` | every round, after `solve` | `tracks3d_recovered.npz` (positions triangulated from poses read at each track's expected place), `recover_rejected.npz`, `recover.json` (incl. the decisions about an Autofit lap and an identity lap); crop poses cached in `recovered/`. After an identity lap it keeps its previous positions and looks again only around the people whose tracks were joined | - |
| `tasks` | every round | human tasks: a budget per task type, largest label volume first; closes single-camera triage by rule once the recording has earned it | - |
| `publish` | on request | label-set drafts / published sets | - |

The dashboard shows the round as it happens ("This round"): every stage run in the order
it ran, grouped into the first pass and the laps, with the running stage, its progress and
the stages expected next (`Engine.timeline()`; the expectation is a prediction - a stage
whose output did not change leaves its dependants alone, and the recovery can add a lap).
Earlier rounds are listed with what ran and how long each stage took. The stage cards
below it show only the latest run of each stage.

Dataset phases (dashboard banner): `new` → `machine_pending` → `running` →
`waiting_for_human` → `answers_pending` → … → `ready_to_publish` → `published`, or
`blocked` when a stage failed.

Data structures (SQLite, `engine.sqlite3`): `rounds` (with the open-unknown summary per
round), `stage_runs` (status, input hash, metrics, manifest), `unknowns`, `tasks`,
`constraints`, `events`, `adoptions` (a machine rule that rests on reviewers' answers: its
state and evidence). Every stage run also writes a manifest under `manifests/` with the
recipe, input identities, outputs and code identity.

## 3. Taxonomy

### Unknown kinds (`taxonomy.KINDS`)

| Kind | Meaning | Machine steps tried first | Human task |
|---|---|---|---|
| `stream_layout` | Files cannot be ordered/trimmed into one verified sequence | main-channel rebuild, verified overlap trim | operator decision |
| `calibration` | View moved since calibration, or check inconclusive | rotation-only mount fit, residual audit | calibration review |
| `alignment` | A camera's offset is unresolved, unstable or stale | audio + pose-motion lag over the whole recording | alignment review |
| `tracklet_purity` | A tracklet holds two people: a reviewer marked two of its crops as different people | gap/jump cuts, consensus switch detection (before any question) | continuity |
| `association` | Which simultaneous tracklets are the same person is ambiguous | pairwise geometry with margin, pooled N-view support, elimination, projection | cross-view match |
| `identity_link` | A track starts inside the recording without a unique predecessor | unique motion continuity | re-identification |
| `identity_conflict` | Human answers make one person of two tracks that are measured at the same time in different places | the join is held, not applied | re-identification at the moment the two are apart |
| `answer_conflict` | A person's "same" between two tracks is held because a person's "different" stands between detections of the same two tracks (as the engine has the tracklets) | the "different" stands, the "same" is held | `answer_conflict`: which of the four statements is wrong (one question per pair of tracks; none once a person said a track holds two people) |
| `identity_swap` | Two tracks came within reach (or exchanged places) and nothing independent of the 3D tracker confirms who is who afterwards | step-by-step 3D continuity, heading, body proportions, raw tracklets in separated views, (appearance) | swap check |
| `unassigned` | A tracklet of confident detections belongs to no track | projection onto 3D tracks | detection triage / policy decision |
| `pose_ownership` | Two poses in one camera claim one person: two tracks measured at one place share a camera, or a person's "same" joins two tracklets that the camera shows at the same instants with different poses | pose suppression, 3D co-location, one pose at every shared instant (a double detection) | pose ownership |
| `coverage` | A tracked person projects into a view without a detection | guided re-detection (`recover` stage) fills what triangulates; the rest is counted, not yet asked | visibility check (no generator yet) |
| `pose_quality` | A reviewer reported a pose as wrong ("bad pose" flag); its keypoints are left out of 3D | - | pose correction (CVAT; hand-off not built, the unknown stays open) |
| `audit` | Random sample awaiting spot check | - | audit |

### Human task types (`taxonomy.TASK_TYPES`)

Five UI kinds render all types: **decision** (pick an option), **strip** (a time-ordered row
of crops; click the first different one), **groups of images** (a reference group and
candidate groups; below), **frame picker**, **cluster** (the person built so far and the
tracks that look most like it: rule in, rule out, or leave). Pose correction is carried out
in CVAT because it needs a skeleton editor.

| Task type | Question | Answer becomes |
|---|---|---|
| `operator_decision` | A policy or input decision | `undeterminable` / `alignment` constraint |
| `calibration_review` | Which calibration should this camera use? | `calibration` constraint → calibration stage |
| `alignment_review` | Which frame shows the same instant? | `alignment` constraint |
| `continuity` | Do all crops show one person? If not, where does a different person start (several places possible)? | `same`; per switch `split` (+ `different`), `same` within each run and for a person who comes back; `not_person` for marked crops |
| `cross_view_match` | Which tracked person, if any, is the person in A? (several possible) | `same` / `different`; none and no further candidate: single-camera track |
| `cluster` | Build a person: which of these tracks show the same person as A, the person built so far? Each is ruled in, ruled out, or left. Made on demand by the web server (`tasks/cluster.py`), one screen at a time, not by the tasks stage | in: `same` between the crops shown (it joins linked tracks, like a re-identification); out: `different`; left: nothing. Any crop - also of a track's popup - can be flagged as on the groups screen; a popup crop left unflagged records nothing |
| `reidentify` | Which earlier tracks are A's person? (several possible) | `same` / `different`; none and no further candidate: separate person |
| `swap_check` | Which candidate (after) is A (before)? (one, neither, or both) | no swap: `same`; swap: `same` + `split`; neither: `split`; both: `same` twice, then for the other track before the moment `same` (one person tracked twice) or `split` (it moved onto this person) |
| `detection_triage` | Is this a real person? | `not_person`, or single-view person |
| `answer_conflict` | A and B were said to be one person, C and D different people, but A and C are in one track and B and D in another. Which is wrong? | "same" wrong: `different`(A, B), the old `same` superseded; "different" wrong: `same`(C, D), the old `different` superseded and what it said about detections not shown recorded again; a track holds two people: `different`(A, C) or (B, D), both answers stand |
| `pose_ownership` | One person detected twice, or two people? | `duplicate` (with the better pose): the two tracks are merged; or `different`: they stay apart and the question is closed |
| `visibility_check` | Is the projected person visible here? | `undeterminable` (occluded / out of view) or a pose task |
| `pose_correction` | Fix the skeleton (CVAT) | corrected keypoints, training data |
| `audit` | Is this label correct? | `different` / `not_person`; precision estimate |

Tasks are generated one per unknown, with a per-round budget: the next round usually
resolves many remaining unknowns by itself. Open tasks are rebuilt from the current solve at
the end of every round; answered ones are never touched. Each task type has a budget of open
questions (`ROUND_BUDGET`), filled in the ledger's order (largest label volume first); what does not
fit waits in the ledger and is opened between rounds as the queue empties (`tasks/live.py`).

**The head measure** (`solve/head.py`, `RECIPE["head"]`, `experiments/head_first/REPORT.md`). The
*head* is the clear, matchable part of the recording:
detections that are clear views (the rule of the link ranking below: 13 of 17 joints, not cut
by the image border, not overlapped, 96 px tall) of a person seen by two or more cameras at
that instant in the current solution - 62% of the felix detections. A box cut by the border is
never head. Everything else is the *tail* (single-camera tracklets, slivers, overlapped and small
boxes).

Every solve measures (written to `solve.json` under `head`, to the stage's metrics
and shown on the dashboard):

* per unknown, the detections it puts *at stake* and how many of them are head detections
  (`detail["head"]`: `n_head`, `n_stake`, `share`, `class`). At stake: for an identity link every
  detection of the linked track whose start is in question (so long fragments join first); for a
  swap check both linked tracks for 5 minutes from the moment; for a held answer the tracks
  involved; for a continuity question the stretch shown; for a single-camera tracklet the tracklet.
  A *head question* has at least 100 head detections at stake and they are at least half of
  the stake; a swap check only between linked tracks of 60 s or more; a held answer always; a
  continuity question when its stretch lies in a linked track with 100 head detections (it
  protects the purity of a head track). Grouped and operator questions are class `policy`.
* *head coverage*: the share of head detections in **settled** linked tracks - linked tracks no
  open linking question is about: not the track whose start is in question (`identity_link`),
  not a party of an open swap check, not a track of a held answer. Being offered as the earlier
  track in somebody else's question does not unsettle a linked track. A short track is settled as
  soon as its question is closed, by a join or by "none of these": someone who walks out after
  a minute does not count against the measure. Next to it: the share in linked tracks with an open
  head question and with only other linking questions open. Between rounds `tasks/live.py`
  works the settled share out again on the people index.
* a *people range* instead of an expected number of people (an hour can hold one class, or a
  class leaving, another arriving, staff and passers-by). At most: the linked tracks the solution
  has. At least: the fewest people that could be all of them - two linked tracks can be one person
  unless they are measured apart at the same instants (`temporal.apart_*`), a reviewer called
  them different, or the later one starts out of reach of where the earlier one ended
  (`temporal.max_speed_mps`); the fewest chains of linked tracks, each next allowed after the one
  before, is a minimum path cover (linked tracks minus a maximum matching). It is a true lower
  bound for the tracks as they are (the 120 s window for link candidates is deliberately not
  used: someone can come back later), people seen by one camera only are not counted, and it
  narrows from both sides: a join removes a linked track, a "different" or "none of these"
  removes a way two linked tracks could be one person. Felix round 19: 14 to 240.

Which questions are asked first changes no label; the measure orders nothing.

**Single-camera triage closed by rule, with an audit** (`tasks/triage_rule.py`,
`RECIPE["triage_rule"]`, `experiments/answer_generalisation/REPORT.md`). The reviewer answered
"a person" to 74 of 74 decided triage questions on felix; the answer links no track. Once
reviewers have answered `warmup` (60) triage questions "a person" in a row on the recording,
the rule gives that answer itself: for an open `unassigned` unknown it records what the human
answer records (`tasks/apply.py`) - an `undeterminable` constraint with reason
`single_view_person` on the same detection keys - with source `machine:triage_rule:v1`, and
closes the unknown with that resolution. Nothing is joined, nothing is given a linked track, and it
never says the tracklets of a chain show one person. The constraint is *ledger only*: it closes a
question and is no input of any stage, so nothing goes out of date. What keeps it honest, as
one camera offers no logical net for a wrong closure:

| Guard | What it does |
|---|---|
| warm-up | 60 agreeing answers in a row, no exception: with 0 exceptions in n answers the error rate is below about 3/n at 95% (5%). Every triage answer counts, also about tracklets the rule leaves alone |
| audit | 10% of the class is still asked, drawn by a hash of dataset and subject (reproducible). The payload says it is an audit (`unknown.audit`); the screen does not. Audits are always asked, whatever the budget |
| suspension | an audit answered anything but "a person", or any "not a person" to a triage question, suspends the rule: its closures since the last passed audit (the rounds after the one that audit was drawn in, and the failed question's own round) are deactivated, their unknowns are open again and asked nearest in evidence first (same camera and place in the image, then time). Reported as an error event and as an alert on the dashboard. Only an operator resumes it (`data-engine triage-rule DATASET --resume`); `--revoke` switches it off and re-opens everything |
| border-cut tracklets | a tracklet with more than 20% of its detections cut by the image border is never closed by the rule (a cut box holds a skeleton fitted into a limb) |
| human answers | a question a person answered in any way is never the rule's; a human constraint that names a detection of a closure withdraws it, and a "not a person" among those suspends the rule |
| training | detections of closed tracklets are kept out of the re-identification training sample (`reid_finetune/sample.py: rule_closed_rows`); they belong to no linked track anyway |

State and evidence (`collecting`, `adopting`, `suspended`, `revoked`; the answers it rests on,
exceptions, audits, every change) are one row of `adoptions`; what it closed are its
constraints (kept, inactive, when withdrawn).

**A pre-selected candidate** (`stages/tasks.py: preselected`, `RECIPE["preselect"]`). A
cross-camera match with exactly one candidate (none held back), found by projecting that
person's 3D pose into the camera, compared on at least 10 frames with at least half of them
matching, was confirmed 92 of 92 times on felix and 11 of 11 against the golden reference. It
is not closed automatically. The task says so (`payload["preselect"]`: class, numbers, why)
and opens with the candidate set to "same" next to a note with the reason; the reviewer
confirms with Enter or changes it, and flags images as in any task. The stored answer records
`preselected`: the class, what was offered, and whether it was sent as offered - so that
confirmed pre-selections can be told from unprompted answers when the class is validated.

**An applied answer closes its question** (`experiments/reasks`). Once a person has answered, the engine
does not ask the same thing again unless what the answer rested on has changed (candidates that were not
shown, other images). Where it cannot do what the answer says, it asks about what stands in the way:

| Answer | What stood in its way | What the engine does |
|---|---|---|
| cross-view "same", continuity "same", swap "same" | the two groups of tracklets have detections of one camera at the same instants (the track already has a pose there), so the association did not join them; the linking step did, but a single-camera tracklet never carried a linked track and counted as free | a tracklet a person's answer joined to a track's linked track carries that linked track (`stages/solve.identified`): it is in the person's linked track, has no 3D positions of its own, and is not asked about. Where at every shared instant the two detections show one pose - the detector reported the person twice while the single-camera tracker handed over - the association takes the tracklet into the track itself (`association.double_detection`) |
| any "same" | a person's "different" between the same two groups | held; an `answer_conflict` unknown, asked as the question of that name. Candidates a person rejected are not offered again |
| any "same" | neither step can apply it and no other answer stands against it (not seen on felix) | the two poses of one camera that stand in the way are a `pose_ownership` question; the tracklet is not asked about again |
| pose ownership "one person" / "two people" | one of the two detections has no tracklet (it was attached by projection), so no pair of tracklets stood for the answer | answers about pairs of detections also reach the solver on the detections themselves (`Labels.said_duplicate`, `said_different`): the two tracks are merged, or kept apart and not asked about again; a detection called someone else is not attached to that track by projection |
| swap check, any answer | the moment needed a "same" across it for BOTH linked tracks; the question asks about one | one linked track that a person compared before and after the moment settles it, also for an exchange of places (section 4, item 9) |
| triage "real person" with an image flagged "someone else" | the flagged image's tracklet came back as a triage of its own | "someone else" is a clean detection of a person: that tracklet is closed as well |
| "real person, this camera only", "none of the tracked people", "nobody tracked before" | a later solve cut the tracklets differently, and the question was recognised by a few representative detections | closed also when the tracklet holds a detection the answer named, when a tracklet of its chain does (an answer covers the chain of someone who stays in place), or when the track holds one within 8 s of its start |

Answers that decide nothing on purpose keep their question open: "unsure", "keep open", and "none of these"
while further candidates are held back (re-identification shows four at a time; the next four are a new
question about the same track).

After every solve the stage checks itself (`stages/solve.answer_check`, written to `solve.json` as
`answer_check`, logged, counted in the stage's metrics and message): every applied answer that decided
something and whose unknown is open all the same (same subject, or anchored on a detection its reference
showed) - by kind, with the task and the reason where known; the questions an answer left open; and the
human constraints the solution does not honour, by kind (`violated_constraints`: a "same" in two tracks, a
"different" in one, a rejected detection still in a track). The first should be zero.

**Groups of images** (`cross_view_match`, `reidentify`, `swap_check`, `detection_triage`,
`pose_ownership`; answer model 2, `taxonomy.IMAGE_FLAGS`, `tasks/apply.py: _groups`). Each
group is a set of crops the engine believes to be one person. The person answers in two
layers, and the screen says in words what the answer will do before it is sent.

1. *Any single image can be flagged.* Four flags take the image out of its group, and the
   question is then answered with the images that remain; the fifth leaves it in.

   | Flag | Means | Becomes | Follow-up |
   |---|---|---|---|
   | Someone else | a clean detection of another person: the grouping is wrong here | `different(image, rest of its group)` | the solve regroups; if image and rest lie in one single-camera tracklet, a `tracklet_purity` unknown and a `continuity` task ask where the tracklet changes person |
   | Two people in one pose | the skeleton takes joints from two people | `not_person(image, mixed_pose)`, that detection only | - |
   | Not a person | reflection, poster, equipment | `not_person(image)`: that detection, or its tracklet when every image of the group is flagged | - |
   | Unsure | too little of the person is visible to tell whether the image belongs | nothing: the answer does not cover the image, and it stays where the engine put it | a group with no other image left counts as "unsure": the question stays open and is not asked again with the same images |
   | Bad pose | the right person, keypoints wrong | `bad_pose(image)`: its keypoints give no rays (no part in 3D), the detection keeps its linked track | a `pose_quality` unknown, open until pose correction exists |

2. *A verdict on what remains.* Per candidate: same, different or unsure
   (`pose_ownership`: one person / two people / unsure, and for one person which pose is
   better; `detection_triage`: real person / not a person / unsure). A candidate with no
   image left needs no answer. With no image left of the reference the flags are the whole
   answer.

There is no "reference unusable" and no "none of these". The first is what flagging the
reference's images says, image by image and with a reason. The second is what "different"
for every candidate says; what follows from it is the engine's business: if it holds
further candidates back (`more_candidates`), the question stays open and they are asked
next; if not, the question is closed as it stands (the tracklet stays a single-camera track,
the person stays a separate linked track, the track is cut at the swap moment). "Unsure" for
any candidate keeps the question open and still records every "different".

Several candidates can be the same person in `reidentify` (a track that broke more than
once) and in `cross_view_match` (one person tracked twice in a camera).

**An answer may contradict the tracks.** Two candidates that the engine tracks at the same
time in different places (at least 5 common instants, more than 0.5 m apart;
`temporal.apart_*`) can both be marked as the reference's person: the reviewer judges
images, and a track can be wrong. The screen says what the answer contradicts and takes
it (`contradicts` in the stored answer). A re-identification "same" joins two tracks across
time; it is applied where tracks are linked (`Constraints.across_time`), where each
track's positions are known - not as a must-link of the association, which groups
detections before any position exists and would merge two people into one track on two
contradicting answers. The solver then does not put one linked track in two
places: of the human links that would do so, it applies what fits and *holds* the rest
(`Links.conflicts`, `solve/identity.py`) - either link alone is true to the images judged;
only together they are impossible. Each held link is an `identity_conflict` unknown. Its
question is built from the images that were judged, not from components (after a solve the
reference and the candidate that was joined are one component): reference A is the images
of the held answer; B is the track A now belongs to and C the track A was also said to
be, both at the moment they are apart; the images at which C was judged are shown for
comparison. The answers:

| Answer | Recorded | Effect |
|---|---|---|
| B is A's person there, C is not | `same(A, B there)`, `different(A, C there)`, and `different(C where it was judged, C there)` | C was A's person where it was judged and is not there: it changes person in between. The last constraint makes the solver separate C between the two (or, inside one tracklet, raises the continuity question); the held link then fits |
| C is, B is not | `same(A, C there)`, `different(A, B there)` | A's own track changes person between that moment and A |
| neither | both `different`s, and the one inside C | both tracks are separated from A at that time |
| both | `same` to both and `same` between the two (`despite_apart`) | one person tracked twice with positions that disagree: said on images of one instant, so the link is applied |

Nothing else is closed by this question, and it is not asked again once a `different`
exists between the tracks involved. A human `same` is also held while a human `different`
stands between detections of the same two tracks: a "different" is never joined over.

**Candidates of a re-identification are ranked** (`solve/link_ranking.py`,
`RECIPE["link_ranking"]`, `experiments/links/REPORT.md`). Every earlier track that had ended
and could physically have reached the spot (12 m/s, within 120 s) is a candidate; the four
likeliest are shown, the rest follow when those are rejected. The order adds two
log-likelihood ratios (same person against a different person):

* *motion* - the distance between the candidate's last and the new track's first position
  for the time that passed: people mostly stay where they are, or walk;
* *appearance* - ReID similarity of the 10 s of each track next to the gap, **only on clear
  views**: at least 13 of 17 joints found, the box not cut by the image border, not
  overlapped by another person's box, at least 96 px tall. Tracks seen in the same camera are
  compared there (the reliable comparison); otherwise their views are pooled. Without a
  clear view of both tracks appearance is *unknown* (zero), never "different".

The card of each candidate says what its place rests on ("appearance alike (0.71, same
camera)", "appearance not compared (no clear view of both)"). The ranking joins, excludes
and closes nothing; a link proposed after the coverage recovery still comes first.

**Which frame of a track a question shows** (`solve/view_choice.py`,
`RECIPE["task_images"]`, `experiments/images/REPORT.md`). A group shows one detection per
camera, picked where the question is: a track's start or end, the middle of a tracklet, just
before or after a crossing. Those are the moments with the worst views; 41% of the images
shown were clear views although 68% of all tracked detections are. The detection is
therefore exchanged for the nearest clear view of the *same tracklet of the same camera's
raw tracklet* within the time the rule may choose in (0.4 s away in the median). Cameras and
tracklets stay what the question chose, so a wrong grouping is still shown; single-detection
problems (a mixed pose, a sliver) are shown less often, which is intended: questions about
tracks find those by chance only. A question is still recognised by the nearest frames
(its subject and its closure), so the change re-asks nothing. One question in five keeps
the nearest frames (`control_share`, fixed per question; `image_choice` in the task
payload), so that answers keep measuring what the clearer frames hide.

**What a person said about an image is used at once and again later.** One track is a
candidate in many questions and every question shows the same few images of it. A flag is
therefore pre-set on the same image in every other open question, marked "you said so in
#N" and undoable (`tasks/carry.py`; "someone else" only next to at least one image it was
said about). At the next round the answer is applied: an image flagged "someone else" may
not share a track with the rest of its group (cannot-link in the association), so its tracklet
leaves the track; an image left out as "unsure" is not shown again where the track has
another one.

**Strips** (`continuity`; `validate.strip_segments`, `tasks/apply.py: _strip`). A strip is
a time-ordered row of crops of one single-camera tracklet. The person marks every crop at
which a different person starts; the crops between two marks are one run. A run is one
person (`same`), neighbouring runs are different people (`split`: the tracklet is cut at
the first judged crop of the later run, and the two are kept apart). The tracker can hop
onto a passer-by and back, so a run from the third on can be said to show an earlier
person again (`same` across the stretch in between) or nobody seen before in the strip
(`different` from every earlier one); when neither is said, nothing is recorded between
runs that are not neighbours. Single crops can be taken out, as images can in a group:
unclear (nothing recorded), not a person, two people in one pose (`not_person` for that
detection; for the tracklet when every crop is marked not a person). Marked crops are on
neither side of a switch.

The tracklet is the part of the camera's raw tracklet the solver handles as a unit; the
single-camera tracker may have followed the same box for longer. When, after the solve,
at least 5 detections of that raw tracklet within 15 s of the flagged image are
still in the track, a `tracklet_purity` unknown asks a `continuity` question on that
stretch, with the flagged image marked among the crops (`stages/solve.py: left_behind`;
felix dry run: 4 of 23 flagged images, 9 to 78 detections each). "The track changes person
at crop n" cuts the raw tracklet there and keeps each side together; "all one person" joins
the neighbours to the flagged image, and they leave the track with it. Detections beyond a
cut a person already confirmed are not asked about again.

`swap_check` takes both: after the moment the two tracks then show one person. The reference
is joined to both, and one more answer is asked for on the same screen, about the images of
the other track just before the moment (shown for comparison in every swap check): the same
person (one person tracked twice: joined), someone else (the other track moved onto this
person: it is cut at the moment, `split`), or unsure (nothing recorded about its earlier
part). Without such images the follow-up is not asked.

The comparison images are a group like the others (`validate.flag_groups`): any of them can
be flagged (someone else, two people in one pose, not a person, unsure, bad pose), with the
same effect as elsewhere. The follow-up binds only the images left; with none left it is
not asked and nothing is recorded about the other track's earlier part.

Not yet: flags on the images of the strip and decision screens; the CVAT hand-off that
would close `pose_quality`.

## 4. Solve stage

0. **Independent tracker** (`stages/autofit.py`, `solve/pipeline.with_external_units`).
   Autofit tracks detections frame by frame in 3D with its learned human prior, so it does
   not inherit single-camera tracker switches. Every raw tracklet is cut where Autofit's raw
   track id changes, and tracklets that one Autofit track holds together for at least five
   instants are linked - below human evidence, and only if the solver's own geometry does
   not contradict the pair or put two simultaneous detections of one camera together.
   Autofit's merged (global) ids are not used and its merger is not run.
   Evidence: `experiments/RESULTS.md`.

   *Replay* (`autofit_hints.py`, `RECIPE["autofit_replay"]`, `experiments/autofit/REPLAY.md`).
   The tracker is not run once: what reviewers said is one of its inputs, through Autofit's
   own interface for it (`trackers/assignment_hints.py`), and it runs again when that
   changes. Three things are passed. Detections a reviewer rejected (not a person, two
   people in one pose) or reported as a bad pose are left out of its input. Detections that
   show one person get a group label: the judged detection and its *safe range*, the
   stretch of its raw tracklet around it in which its box overlaps no other box
   by more than `safe_overlap` of its area and no gap exceeds `max_gap_frames`, never across
   a cut a reviewer confirmed. Pairs of groups a reviewer called different people
   ("different", a confirmed cut) are then never put into one track. Nothing is forced
   into a track, and re-identification across a gap gives no hint (it joins linked tracks, not
   detections). Because a tracker carries its state on, the detections around a
   correction come out right more often too.

   The recording is tracked twice, first frame to last and last to first, each with the
   same hints. The passes are not reconciled with each other: both are evidence. A
   detection's evidence id is the pair (forward track, backward track)
   (`autofit_hints.combine`), so a raw tracklet is cut wherever EITHER pass changes person
   and tracklets are linked only where BOTH hold them together. A detection one pass did not
   track has no id and stays with the tracklet it is in. The passes fail in different places
   (a tracker is confused after a crossing, and "after" is the other side in the other
   direction), which is what makes the second pass worth its time.
1. **Pair evidence** (`solve/evidence.py`). For every pair of simultaneous detections in
   two cameras, the two-view residual of the common reliable body joints, normalised to
   accept units (`u <= 1`: 5 px / .025 box height; `u <= 2`: review gate). Samples that are
   behind a camera, below the floor, above the cameras or outside the room count as
   contradicting. Residual histograms are pooled per (tracklet, tracklet, 2 s window).
2. **Agglomeration** (`solve/cluster.py`). Atoms (tracklets) merge along *supported*
   edges (80% of samples within the review gate) when: no same-camera overlap, no
   contradicted pair, no human `different`; the *pooled* evidence between the two components
   is supported (N-view consistency); and no competing atom is comparably good. Competitors
   whose component can no longer contain the atom are **eliminated**, and the loop repeats -
   this is the recursion that makes previously undecidable links decidable. Human answers come
   first: `different` pairs are forbidden, `same` pairs are joined - also across a few instants
   at which one camera shows both groups, when the two detections show one pose there (a double
   detection; `pipeline.one_pose_test`). A `same` that would join over a `different`, or over
   two different poses of one camera, is held and reported (`Solution.blocked`), never forced;
   the linking step (item 6) joins the two tracks of such an answer unless a `different` or
   the measured positions stand against it, and a single-camera tracklet joined that way carries
   the linked track (`stages/solve.identified`).
3. **Consensus switch detection** (`refine_cuts`). A tracklet supported by component
   X for a sustained run of windows and by a different component Y for another run is cut
   between the runs; a run contradicted by its own component is detached. (A single pair
   flipping is *not* a switch: two people on one epipolar line stay consistent for seconds.)
4. **3D** (`solve/tracks3d.py`): gated N-view triangulation with leave-one-out view
   rejection; nothing interpolated.
5. **3D-first refinement** (`solve/recover.py`), repeated to a fixpoint: components measured
   at the same place at the same time merge (unless one camera shows both - then it is a
   pose-ownership question, and its answer is applied here: "one person" merges the two,
   "two people" keeps them apart for good); a component that ends where and when another begins is merged
   (tracker hand-off); single-camera tracklets and untracked detections attach to the person
   whose *projected* 3D pose they match, by voting over the tracklet's lifetime, including the
   pose measured up to 1 s earlier or later for a person who stays put.
6. **Linking** (`solve/identity.py`): components link across gaps when the continuation is
   unique in both directions within walking reach and at most 1.5 m away
   (`temporal.auto_max_distance_m`), or when the person is measured again at
   the same spot (0.4 m) within 60 s and nobody else was measured within 1 m in between;
   lifetimes that overlap are never linked. Other starts inside the recording are reported
   with their candidates. Where a track was "last measured" includes the positions of the
   coverage recovery once they exist (item 12).
8. **Alignment check** (`solve/alignment_check.py`): per camera and 5-minute block, the
   estimated offset must be the best-agreeing frame shift; blocks that disagree are the only
   alignment unknowns.
9. **Swap check** (`solve/swap_check.py`). Geometry cannot see two people exchanging
   tracks where they meet. For every pair of linked tracks and every step between instants at
   which both are measured, keeping the labels is compared with exchanging them (summed
   movement, on 5-frame medians). A step where exchanging is clearly cheaper is an
   *exchange of places* (flagged); a step where neither is clearly cheaper - the two are
   within reach, or one was unmeasured for a while - is a *crossing*, tested with evidence
   that does not come from the 3D tracker: heading through the crossing, 3D body
   proportions before and after, raw tracklets in views where the two stay apart,
   and appearance (`appearance.py`: fast-reid embeddings of up to six crops per camera
   before and after, computed only for the moments the other cues did not verify). Two cues
   for "stay" and none for "swap" verify a crossing; otherwise a person compares before and
   after. The question shows one linked track before the moment and both after it. Its answer
   settles the moment: two tracks can only have exchanged people if neither kept its person,
   so one linked track that a person compared before and after the moment (a `same` with one side
   before and the other after) verifies it - for an exchange of places too, where continuity
   says "swapped" and the person who saw the images says no. A confirmed swap cuts and re-joins
   the tracks; on the re-labelled tracks the same answer holds the person together across the
   moment. A track that ends within reach
   of an established one is checked the same way, one-sided (takeover). Pairs that share a
   spot for their whole common life are one person tracked twice and are skipped.
10. **Coverage recovery** (`stages/recover.py`, `solve/coverage.py`), in passes. For every
   instant missing inside a track (and 1 s beyond its ends) with a known pose at most 3 s
   away - measured, or recovered by an earlier pass - that pose says where to look: it is
   projected into each camera that should see the
   person, the top-down pose model reads a pose from each box (twice), and a position is
   accepted only as a gated triangulation of those poses - three or more cameras (tier A),
   or two cameras with strong image evidence inside a bracketed gap (tier B). A crop is
   dropped when another measured person overlaps the box and the pose follows them. The
   hint never enters a position. Passes repeat until one accepts nothing.
11. **Autofit lap** (`autofit_refresh.py`). A recovered pose that does not coincide with a
   kept detection is a new detection. Autofit gets these as ordinary detections - without
   linked tracks; it associates them itself - and tracks again; the solve then works from
   longer independent tracks and the recovery from fewer, longer linked tracks. The recover
   stage asks for the lap only when it is worth about a round of compute: enough
   detections Autofit has not seen (count and share of its input), the previous lap
   removed linked tracks, and the round's laps are not used up. The detections accumulate
   across laps (valid for one alignment and calibration), so Autofit's input never
   shrinks.
12. **Identity lap** (`stages/recover.py: consider_relink`, `pipeline.identify`). The
   recovery measures positions before a track's first and after its last measured
   position. Two tracks that were too far apart in time or space for the linking rule of
   item 6 can then be a unique continuation of each other. After a recovery that does not
   warrant an Autofit lap, the recover stage runs the linking rule on the linked tracks with
   and without the recovered positions; if the recovered positions add a link, it asks for
   an identity lap. The solve then reuses its association (`solve_state/`, valid for the
   hash of what the association reads), adds the recovered positions to the person-frames
   the linking step summarises and keeps every link it accepted on the measured positions.
   What it does with the additional links is `RECIPE["relink"]["apply"]`:
   * `False` (current): they are **proposals**. The earlier track is shown as the first
     candidate of the later track's re-identification question, with the gap and distance
     measured from the recovered positions; linked tracks are unchanged.
   * `True`: they are accepted (`after_recovery` in `solve.json`); the recovery that
     follows starts from its previous result - positions are tied to components, not
     linked-track numbers - and looks again only around the joined people, where the gap
     between the two tracks is now inside one track. Laps repeat while they join tracks.
   Proposals only, because on the felix hour two of the eight links join two different
   people (decision log, 2026-11-19).
7. **Unknowns** (`stages/solve.py`): free tracklets with hypotheses → `association`; free
   tracklets without → `unassigned` (short ones are grouped into one policy question per
   camera); unexplained starts → `identity_link`; co-located duplicates → `pose_ownership`.

## 5. Keeping what humans teach

* Constraints are durable and reapplied on every solve; they also survive detector or
  tracker changes because they reference raw detections.
* `same`/`different` pairs come with the geometry statistics that failed to decide them:
  they are the calibration set for the association gates (accept/review/margin).
* `not_person` crops are detector hard negatives; single-view people and `visible` answers
  are recall positives; corrected skeletons (CVAT) extend the curated pose dataset. The
  fine-tuning itself stays in `cvat_labeling/finetuning` (its rule); a new checkpoint is
  adopted by changing the site model path, which invalidates `detect` and everything after
  it through the input hash.
* The recording's own ReID model (`reid_finetune/`, `data-engine reid-finetune DATASET`, an
  explicit GPU job): a copy of fast-reid fine-tuned on what the engine knows about the
  recording - detections of one linked track are the same person, linked tracks that coexist or
  that a reviewer called different are different people, everything else is unknown and never
  a negative. It sees each person with the other people's bodies blanked (drawn from their
  skeletons). Where a workspace has one, it orders the candidates of re-identification
  questions. It never joins, cuts or verifies anything: trained on a track that mixes two
  people it gets exactly those two wrong (`experiments/reid_finetune/REPORT.md`).

## 6. Known limits of this version

* Alignment offsets are solved on a 10 Hz grid (0.1 s steps); sub-frame refinement from
  linked 3D tracks is planned. One-frame shifts barely change residuals in this scene.
* Coverage: recovery stops where the frames at the frontier of what is known do not yield
  an accepted pose; poses that triangulate but fail the acceptance gate are recorded
  (`recover_rejected.npz`) and not shown to a person; recovered positions feed back into
  linking (item 12) but not into association: they do not let the solve attach more
  detections (only the detection directly under a recovered pose takes the linked track, at
  publication), and a recovered pose that lies on another linked track's detection is counted,
  not used (`experiments/coverage/REPORT.md` section 10). A track followed
  beyond its end has no measured pose on the far side to anchor it: nothing but frame-to-
  frame continuity and the absence of another measured linked track ties a 30 s extension to
  the same person (the nine longest on felix were viewed and are the same person).
* Autofit lap: the recovered detections reach the solver only through Autofit's track ids
  on the raw detections around them. They are not solver rows, so the single-camera
  tracker does not see them and the solve does not triangulate from them (their positions
  come from the recover stage). Making them first-class detections of the store would
  touch every row-indexed artifact; not done. Autofit's own assignment of each recovered
  pose (`extra_raw`) is written but not yet used to cross-check the recovery's linked track.
* Autofit replay: detections reported as bad poses are left out of the tracker's input. A bad
  pose may still help to localise a person seen by two cameras; its wrong projections may
  equally confuse the tracker. Not measured; open.
* Track links are decided by physics alone: "the only track that begins within reach of
  where this one ended" is taken for the same person. It fails when the earlier person is
  still there but no longer tracked and somebody else's track begins nearby. The 1.5 m cap
  removes the cases seen on felix beyond 3.5 m; one wrong link was seen at 0.12 m (two
  people side by side, through recovered positions), so short links can be wrong too and
  nothing independent (appearance, body proportions) checks an automatic link today
  (appearance only orders the candidates of the questions). Of the felix links at most
  0.41 m apart, the three viewed are right.
* Re-identification candidates end 120 s before the new track at most
  (`temporal.candidate_gap_s`). Someone away for longer is never offered, and "none of
  these" then closes the question as a separate person. Felix answers confirm matches up to
  118 s, so the limit cuts real matches off; it was left alone until the ranking has been
  used for a round (a wider window multiplies the candidates of every question).
* After the question about a contradiction is answered "one of them", the other track is
  separated between the moment it is not the person and the images at which it was judged
  to be: by the solver's own evidence where the two lie in different tracklets (not at
  a place a person confirmed), by a continuity question where they lie in one. "Both"
  leaves a linked track with two positions at those instants (one of them wrong); which one is
  used in the 3D track is not decided by anything yet.
* A verdict "group A is not group B" can contradict the single-camera tracker in the same
  way a flag on an image can: an image of A lies in a raw tracklet whose neighbouring detections
  are in B's track (felix dry run: 14 cases). It is not asked about yet; unlike a flag on
  one image, "all one person" would there contradict the verdict itself.
* The ranking's motion model uses round numbers and its appearance curve was fitted on
  the golden recording; on the felix answers appearance orders well and motion adds little
  beyond what distance already gave (`experiments/links/REPORT.md`).
* Answers that contradict each other (`answer_conflict`) are asked about one pair of answers per pair of
  tracks at a time; further pairs between the same two tracks follow in later rounds. The reviewer picks
  one statement as wrong; where two are wrong (both tracks hold two people) the second shows up as a new
  contradiction. After "this track holds two people" the "same" stays held until that track is separated:
  by a continuity question where both detections lie in one single-camera tracklet, by the next association
  where they lie in different tracklets. Where neither happens the pair stays listed (not asked) and the two
  constraints stay in `answer_check`. Where both answers name the same detection of a track, the two answers
  together already imply that the other track holds two people; the engine does not conclude that by itself
  (one of the answers may be the wrong one) - it asks.
* The double-detection rule applies to a person's "same" only. For machine links one camera at one instant
  is still one person, so the first answer about one of two overlapping tracklets of a camera frees the other
  tracklet, which is then asked about. Letting machine links pass a double detection would save those
  questions; not measured. The 5% tolerance is publication's: on golden no pair of two different people with
  overlapping boxes in one frame is within 10% (15,326 pairs, closest 11%), on felix 5 of the 33 overlaps
  behind answers the association holds are within 5%, 15 within 10%, 26 within 20% (two boxes of different
  extent around one person give slightly different skeletons). A tracklet outside the tolerance is joined by
  the linking step only: it carries the linked track, its detections do not add rays to the 3D track, and at
  the shared instants the linked track has two detections in that camera (publication splits such tracklets);
  nothing asks whether both are the person.
* A swap moment is asked again when its extent grew beyond the detections a person compared (the tracks
  changed since the answer): one linked track must have been compared before AND after the whole moment.
* Re-identification shows four candidates at a time: "none of these" with further candidates held back
  keeps the question open, and the next four are asked as the same question again (most of the repeated
  re-identification questions on felix).
* Swap check: its body and appearance thresholds were fitted on one recording, and its
  recall is known only for injected swaps. A swap of two people who pass within about
  0.3 m with similar builds and similar clothes rests on the raw tracklet cue or a person.
  A confirmed swap cuts the track at the reviewed
  detection (within about 10 s of the swap), not at the exact frame.
* Tracks that hand off with a short overlap (one person tracked twice for a moment) are
  recognised and skipped by the swap check but are not yet offered to track linking as
  the obvious candidate (38 such cases on the felix hour).
* A file boundary with a *gap* (frames missing between two files) or a re-encoded overlap
  is not measurable by pixel comparison. The geometric alignment check then reports the
  camera's later blocks as `alignment` unknowns, but a human alignment checkpoint is
  recorded only: applying it (or the lag the check measured) to the camera's clock is not
  implemented.
* `coverage`, `pose_quality`, `continuity` and `audit` tasks have UI and answer handling
  but no generator yet; the CVAT pose-correction hand-off is not implemented.
* Head first: the people range is wide (felix 14 to 240): the lower bound only uses what
  makes two tracks certainly two people, and nothing says yet that two tracks minutes apart
  are different people. Head coverage counts a linked track as unsettled while its own start is
  in question, however long it is (felix round 19: 20% settled, although 82% of the head is
  in linked tracks of 5 minutes or more). The gate, the round size and the round limit are first
  values, not measured ones.
* Triage rule: the class and its warm-up were found on one recording; an automatic "a
  person" loses the image flags a reviewer would have given (31 "someone else" in 75 triage
  answers) and would have closed the one tracklet the reviewer could not judge ("unsure").
  Nothing but the audit can expose a wrong closure.
* Appearance ReID was tested and is not reliable enough to decide (0.5-1% wrong in its best
  case, `experiments/reid/REPORT.md`): linking across long gaps goes to a human. It orders
  the candidates that person is shown (above), on clear views only.
* People that only one camera can see (outside the 3D-covered floor) need a scope decision
  per tracklet today; grouping them into one decision per camera region is implemented but only
  triggers where no 3D-tracked person ever appears in that part of the image.
* Thresholds marked NEW in `config.RECIPE` are provisional and unvalidated on other rooms.
* A person seen by only two cameras that lie on the same epipolar plane as another person
  can be mis-associated by geometry alone; such two-view-only components should be
  over-sampled by audit tasks.

## 7. Decision log

* **2026-11-18 - catalog mixes main and sub stream for camera 8-7.** The catalog groups
  both channels under one camera id, the overlap check fails and the mount check was
  inconclusive. Ingest rebuilds such cameras from channel 0; with that, felix-6's layout
  verifies (15-frame overlap) and its mount check reads 0.85 px (unchanged).
* **2026-11-18 - pairwise flip is not an identity switch.** Splitting raw tracklets where one
  pair flipped between consistent and contradicted produced 65 "switches" in 40 s and
  manufactured consistent-looking tracklets. Replaced by consensus detection (2 events).
* **2026-11-18 - merges require pooled N-view support and physical plausibility**
  (ceiling and room bounds added to the golden floor veto).
* **2026-11-18 - distortion model is not invertible in some image corners** (camera 0,
  camera 6): rays from those pixels are discarded, and projections are verified by a
  round trip so people outside a view are not folded back into it.
* **2026-11-18 - dependants stay fresh when a stage's output is unchanged** (a calibration
  decision that keeps the standard calibration does not re-run alignment).
* **2026-11-18 - a link must not silently rule out an equally good alternative.** Unit
  tests on synthetic scenes showed that taking the strongest two-view edge first could merge
  two people on one camera ray even when a third camera disagreed. An edge now stays open
  while any supported neighbour it would exclude is comparably good on the *pooled*
  component evidence; an alternative is dismissed only if this edge is firmly corroborated
  by a third view, the alternative is not, and the alternative has its own counterpart in
  the same camera. Cost on the 40 s pilot: automatic 3D coverage of detections fell from
  74% to 62% and association questions rose from 17 to 39 - the price of not guessing.
* **2026-11-18 - bridge short dropouts in place.** Cutting every tracker gap over 1 s
  doubled the number of tracklets. A gap of up to 5 s is now bridged when the box reappears
  in place (IoU >= .5) and nothing else overlaps the old box.
* **Known limit - switch inside a window.** Consensus switch detection works on 2 s
  windows; a switch inside a window can leave up to about 2 s of 2D detections on the
  wrong track (their 3D joints are still gated per frame). Kept as a strict expected
  failure in `tests/test_solve_cluster.py`.
* **2026-11-18 - Autofit raw tracks become the association backbone.** On the golden bench
  the geometry-on-raw-tracklets solver assigned 1,246 observations to the wrong person, 1,016 of
  them inside raw tracklets that contained two people (74 of 808 raw tracklets). Autofit alone
  made 192. Cutting raw tracklets at Autofit id changes and linking on shared Autofit tracks
  (geometry may veto) gives 94 wrong observations, coverage 89% -> 97% and questions
  194 -> 87. Autofit global ids and "different tracks" as negative evidence were rejected.
* **2026-11-18 - adopted on the bench:** pose reach of 1 s, hand-off merge, same-spot link
  up to 60 s, geometric alignment check (questions 87 -> 74, wrong observations 94 -> 84).
* **2026-11-18 - file boundaries are verified by pixels when packets do not match.** The
  geometric alignment check flagged felix-5 for the whole second half-hour of the felix
  recording; a lag scan gave a clear best shift of -6 frames in every 5-minute block after
  the camera's second file starts and 0 before. The catalog had placed that file right
  after the first ("continuation without overlap evidence"). Decoded frames show its first
  6 frames are identical to the first file's last 6 (difference 0.0 grey levels, next best
  alignment 0.43). Ingest now measures such repeats (`Part.overlap`; decided only for an
  exact, unique repeat of at least 2 frames), the frames stay in the frame index (it must
  equal data_management's, and the detection store is keyed by it) and the alignment
  worker takes them off the timeline. Two independent measurements (geometry, pixels)
  agree; neither is a guess.
* **2026-11-18 - swap check added; the first rule was rejected after looking at felix.**
  Research on golden (`experiments/switches`): the engine solution has no track-level swap
  there (its 26 error episodes are 25 single-camera contaminations and one identity-link
  takeover), so recall was measured by exchanging labels after real encounters. A rule
  "two of motion / body / tracklet cues over 10 s chunks of every encounter under 1 m"
  flagged 97% of injected swaps at 3 questions per 10 min on golden - and 210 per hour on
  felix, where rendered examples showed people walking together (position-only motion cue)
  and duplicate tracks of one person. Replaced by step-wise continuity: only steps where
  exchanging the labels is not clearly costlier are candidates. Golden: 6 moments, 2
  questions per 10 min; felix: 107 moments, 81 questions per hour (10 exchanges of places -
  at least one a real swap between two people at adjacent rowers); injected swaps while
  apart 100/100 flagged on both, none verified; at crossings none of 86 injected swaps
  and 1 of 86 takeovers verified on felix.
* **2026-11-18 - coverage recovery by guided top-down pose.** Research on golden
  (`experiments/coverage`): of 5,065 missing person-frames, 2,190 are in gaps longer than
  3 s; of the rest most have a detection in only one of the cameras that see the place.
  ViTPose on the projected box recovered 816 at a gate with 0 false accepts in 6,500
  negative controls for three-camera recoveries (one for two-camera, on a held hint - hence
  tier B requires a bracketed gap), median error 0.5 in against withheld poses. Existing
  low-score detections add about 5%, zoomed-ROI detectors (YOLOv8x, YOLO11l) another 5% at
  14 min per recorded hour: not adopted. In the engine: 749 positions on golden, 97% of
  318 checkable camera views on the right golden person (4 of the 6 others follow a track
  that is itself on the wrong person).
* **2026-11-19 - recovery recurses from the edges; recovered 2D poses are published.** The
  3 s reach of a single pass is not a limit of the method: each accepted recovery is a
  measured pose and is the hint for its neighbours in the next pass (`max_passes`). Golden:
  749 -> 1,125 positions over 7 passes, 96% of checkable views on the right person (2.1% on
  another person, 1.9% before). The 2D poses the positions were triangulated from are now
  published as 2D detections with their own provenance (`data_engine.recover.*`), their own
  tracklets and membership in the 3D track; a pose that coincides with an already published
  detection (IoU >= 0.5) is not published twice (that detection keeps its own assignment).
  Every instant that was looked at and is still missing is written with its reason
  (`recover_rejected.npz`); see `experiments/coverage/REPORT.md` for what a human answer
  would and would not change.
* **2026-11-19 - appearance cue in the swap check.** Appearance alone is not reliable
  enough to decide identity, but as one of two required independent cues at a known
  moment between two known tracks it removes questions: on the felix hour 81 -> 51 swap
  questions (verified 26 -> 56 of 107 moments). Injected swaps with the cue: 100/100
  flagged while apart; at crossings 0 of 86 swaps verified, 3 of 86 takeovers verified
  (all three at moments the check had flagged on the real data, i.e. where the real
  track already looks swapped). Embeddings are computed only for unverified moments.
* **2026-11-19 - a detection under a recovered pose takes the linked track.** 37% of the
  recovered pose views on golden coincide with a detection the detector had made: 1,043
  the track's own single-view detection (the two pose readings agree to 0.6% of the box
  height at the median), 215 belonging to no linked track. Where labelled, those unassigned
  detections are the track's golden person 50 of 52 times - the same rate as recovery
  itself - so at publication an unassigned detection whose own keypoints show the same
  pose (median joint distance <= 5% of box height) takes the track's linked track, with the
  recover provenance as its tracklet provenance (206 on golden). Detections of another
  linked track under a recovered pose (24) are left alone and counted.
* **2026-11-19 - the pass limit is a safety bound.** With a limit of 40 passes felix was
  still recovering about 30 positions per pass (two tracks being followed 1 s per pass
  beyond their ends). The limit is now 400 and the summary says when it is hit.
* **2026-11-19 - Autofit runs again with the recovered poses (a lap), when worth it.**
  Experiment on golden (`experiments/autofit/augmented.py`): 2,240 recovered poses that are
  not kept detections (0.7% of Autofit's input) took Autofit from 45 to 39 track ids over
  the 17 labelled people (labelled detections on a track that is mostly someone else:
  0.32% -> 0.29%) and the bench solve from 31 to 27 linked tracks, impure observations
  84 -> 50, link questions 17 -> 15. In the engine the lap ran end to end on golden:
  33 -> 29 linked tracks; recovered poses on another golden person 9 of 422 -> 2 of 416
  checkable views; the second recovery found 23 new detections and correctly declined a
  further lap. Positions did not increase on golden (79,558 -> 79,552 measured, 1,125 ->
  1,108 recovered): the gain there is consolidation and purity, not coverage. Autofit is
  cheap here (2.5 min golden, 13 min per felix hour, CPU); the cost of a lap is the solve
  and recovery that follow, hence the conditions in `RECIPE["autofit_refresh"]`.
* **2026-11-19 - the lap on the felix hour; share threshold 0.1% -> 0.5%.** Lap 1: 83,262
  new detections (5.9% of Autofit's input), Autofit track ids 550 -> 394, linked tracks
  317 -> 270, identity-link questions 226 -> 193, about an hour (Autofit 12 min, solve
  11, recovery 40). Lap 2: 4,172 new detections (0.28%), Autofit track ids unchanged,
  linked tracks 270 -> 279, identity-link 193 -> 197, 66 min. The rule had let lap 2 run
  because lap 1 paid; it could only have been stopped by its size. `min_new_share` is now
  0.5%: it keeps golden's lap (0.7%) and felix lap 1 and drops felix lap 2. Positions
  barely move in any lap (felix 408,991 -> 408,748 in total); the lap buys consolidation.
  Table in `experiments/coverage/REPORT.md` section 9.
* **2026-11-19 - answers of the group tasks redesigned (answer model 2).** Before: per
  candidate same / different / unsure, a "reference unusable" switch, "none of these", and a
  problem menu per group taken over from the exploratory CVAT tasks. Now: flags on single
  images (someone else, two people in one pose, not a person, bad pose) and a verdict on
  what remains; closing a question when no candidate fits is derived from the answers and
  from whether the engine has more candidates, not asked. Reasons: a wrong image in a
  group does not make the group unusable; "none of these" and "every candidate is
  different" were two ways to say one thing with different effects; a mixed pose and a bad
  pose are different facts with different consequences. Re-identification takes several
  "same" answers. Pose ownership asks which pose is better. Answers given under model 1
  keep their meaning (`apply._reference_candidates`).
* **2026-11-19 - re-identification candidates ranked by motion and clear-view appearance;
  image flags carried between open tasks.** Before: candidates within reach, nearest
  first, four at a time, appearance unused. The reviewer's answers on felix showed that
  distance orders well only for people who barely moved (11 of 23 confirmed matches within
  0.25 m, 8 between 1.9 and 8.8 m among the rejected ones) and that 9 of 23 questions had no
  match among the four shown. Now the order is motion + appearance (`link_ranking`,
  recipe section added). Appearance counts only on clear views - the reviewer's
  observation that ReID is useless on partial skeletons and heavy occlusion, measured on
  the golden reference: with only partial or overlapped crops the right person is first in
  66% of galleries, with clear views in 80%. A new section of the recipe, no label
  threshold: nothing is joined, excluded or closed by it. Its embeddings are a cache of
  their own (`evidence/appearance_links`), so the swap check's cue values are untouched.
  Flags on images are pre-set in the other open tasks that show the same image, and
  images left out as "unsure" are not shown again where the track has others: the
  reviewer was flagging the same image of a candidate track in question after question
  (9 of 58 flags on felix), because answers take effect only at the next round.
* **2026-11-21 - the Autofit stage tracks with Autofit's native (C++) tracker.** A port of
  the replay path (`native/` in the Autofit repository) gives every detection the same
  tracker id as the Python tracker on five full replays of the felix hour (1,631,820
  detections each: plain, with hints, backwards, backwards with hints, forced assignment)
  and on golden, in 80 s instead of 10 minutes alone. The Python tracker remains the
  reference: each run first tracks the first 300 sync frames with both and uses the native
  one only if every assignment is equal, else the Python one, with a warning (tested with
  corrupted weights). Its ray-net weights are an export of the Python checkpoint
  (`models.autofit_raynet_native`); the check is what catches a stale export. Not ported:
  the global track merger (its ids are not used) and the progress file.
* **2026-11-21 - Autofit is replayed with what reviewers said, forward and backward; its
  merger is not run.** Its tracks were computed once and reused, so at the places a reviewer
  corrected it kept supplying the wrong grouping as evidence (flagged "someone else": same
  Autofit track as the rest of the group in 60 of 93 answers; confirmed swaps: one unbroken
  Autofit track in 19 of 19). Now the answers are an input (section 4, item 0), passed
  through an interface of Autofit made for it (`trackers/assignment_hints.py`), not by
  overriding its costs from outside. How far a statement about one detection may be spread
  was measured: a whole raw tracklet is not trustworthy (of 162 judged pairs
  inside one raw tracklet called different people it would join all), the stretch in which the
  box overlaps no other box joins 7. Nothing is forced into a track ("bind" was tried and
  adds nothing).
  Measured in the solve on answers it was not given (`experiments/autofit/REPLAY.md`
  section 5): the hints make no difference beyond the spread between tracker runs - the
  solver applies the answers itself - and the backward pass makes a large one: held-out
  "different" pairs in separate linked tracks 62-69% -> 90-96% on felix, wrongly grouped
  observations 63 -> 44 on golden, for about 50% more open questions on felix (fragments
  where the passes disagree) and 20% more fragments on golden. Both are on: correctness
  first, and the hints cost minutes. Reading the two passes more gently (each on its own, a
  link needing one for it and the other not against it) saved under 10% of the questions
  and cost purity on golden; rejected. Autofit's global merger was right about as often as
  wrong on pairs a reviewer judged (5 against 4) and its ids were never used: it is no
  longer run.
  Two errors of the tracker found while porting it were fixed in Python and in the native
  tracker (a new track's first position used another keypoint's confidence; a rebuilt
  ray-net state saw the current empty frame twice). They change 0.2% of golden's and 9% of
  the felix hour's assignments and improve nothing measured here (REPLAY.md section 6).
* **2026-11-21 - an answer may contradict the tracks; the solver holds what would put one
  person in two places (answer model 6).** The re-identification screen refused to mark two
  candidates as the same person when the engine tracked them apart at the same time. The
  reviewer's point: both can show the reference's person, and then it is a track that is
  wrong. The refusal also hid that the solver had no check of its own - a human `same` was
  joined unconditionally, so two such answers would have produced a linked track in two
  places. Now the answer is taken with a note, the conflicting join is held
  (`temporal.apart_min_common`, `apart_m`: the numbers the screen's refusal used), and a
  question about the moment of the conflict follows (`identity_conflict`). Which of two
  conflicting links is applied and which held is not meaningful (the first in the
  solver's order): each alone agrees with the images that were judged.
  A full solve of felix with simulated contradicting answers showed where they really went
  wrong: re-identification "same" answers were must-links of the association, which merged
  the two tracks (seen by different cameras, so nothing blocked it) before the linking
  step could hold anything. They are applied at the linking step only now. Cross-view,
  swap and continuity answers stay must-links of the association: they are statements
  about detections of one moment or one tracklet.
* **2026-11-21 - a strip takes several switches and marks on single crops (answer model 5).**
  One "first different crop" could not describe a tracker that hops onto someone and back,
  or two changes in a row, and a crop that was a mixed pose or not a person could only be
  called unclear. Non-neighbouring runs are left unrelated unless the person says who it
  is: "different from the run before" does not say "different from the run before that".
* **2026-11-20 - questions show the clearest frame of the same tracklet; a control share keeps
  the nearest.** The reviewer found many images hard (slivers, cut or overlapped poses) and
  asked whether easier images would hide the problems being caught. Measured on the 720
  images of 84 answered tasks (`experiments/images/REPORT.md`): 62% of the unclear images had
  a clear view of the same tracklet 0.4 s away; three quarters or more of the unclear images
  drew no flag (the reviewer tired of flagging part-way through, so single-image flags of
  this batch are undercounts; exhaustive from the next answers on); of 31 "someone else"
  flags, 20
  were on images the rule leaves alone and 10 of the other 11 could be checked: the exchanged
  frame leaves the track with the flagged one every time;
  the single-detection flags that would be lost reach under 0.1% of such detections anyway.
  Adopted in the narrowest form (same camera, same tracklet) for re-identification, cross-view,
  triage and swap questions, with 20% of the questions as a control. The broader choice
  made for re-identification candidates the day before (any tracklet of the camera, cameras
  with clear views first) is withdrawn: it would have hidden at least 2 of the 31.
* **2026-11-20 - neighbours of a flagged image; human cuts land on the right tracklet.** A
  "someone else" flag takes the image's tracklet out of its track; the rest of the
  raw tracklet around it could stay. It is now asked about (continuity question,
  above). The answer "breaks here" records, besides the cut, that each side is one person
  (`same` per side): the screen shows the answer that way, and without it the tracklets between
  the flagged image and the cut were bound to nothing. Found on the way and fixed
  (`pipeline.unit_cuts`): a human cut names the raw tracklet, but the solver's tracklets
  are renumbered when Autofit evidence is used, so the cut was applied to an unrelated
  tracklet and the intended one stayed whole. No cut had been applied in a real round yet
  (felix: 2 waiting from swap checks).
* **2026-11-19 - the comparison images of a swap check can be flagged (answer model 4).**
  The "other person before" images were display only; a mixed pose or another person among
  them could not be reported, and the "both" follow-up would have joined or cut on them.
* **2026-11-19 - image flag "unsure"; a swap check can be answered "both".** A sliver of a
  person can be impossible to assign; "unsure" on the image leaves it out of the answer and
  records nothing (unknown is not negative, and not positive either). In a swap check both
  candidates can show the reference's person (two tracks on one person); the single-choice
  rule forced a false "different". "Both" asks one follow-up about the other track before the
  moment, because joining it without that answer would assume its earlier part is the same
  person. Also fixed: a triage answered "unsure" was asked again with the same images.
* **2026-11-19 - linking after the recovery (identity lap); links through recovered
  positions are proposals.** The recovery moves track ends (felix: 78 ends and 115 starts,
  median 0.6 s, at most 67 s), which made the linking rule accept 8 more links on the felix
  hour and none on golden. The lap that applies them costs about 2 minutes on felix because
  the solve keeps its association (`solve_state/`, 384 MB for the hour) and the recovery
  continues from its previous result. Viewed (`experiments/coverage/link_sheets.py`), two
  of the eight join two different people, so `relink.apply` is `False`: the links are the
  first candidate of the re-identification question. Using the recovered positions in the
  swap check was evaluated and not adopted (`experiments/switches/REPORT.md` 3c).
* **2026-11-19 - automatic track links capped at 1.5 m (`temporal.auto_max_distance_m`).**
  Found while viewing the links above: of the links the solve had made on measured
  positions on the felix hour (115; 18 beyond 2 m), six of the seven viewed beyond 3.5 m
  join two different people; the three viewed up to 0.41 m are right. The rule ("the only
  track that begins within reach") assumes the earlier person left; in a busy room they
  are often still there, untracked. Golden's ten links are right and span at most 1.39 m,
  so the bench never exercised the long range. With the cap felix has 95 links (farthest
  1.26 m), 299 linked tracks instead of 279 and 203 open re-identification questions instead
  of 197; the six links still proposed through recovered positions are the six that looked
  right. Golden is unchanged (29 linked tracks, 10 links). Felix links between 0.41 and
  1.26 m were not viewed, and no independent cue checks a link.
* **2026-11-19 - hand-offs singled out by the 2D trackers.** 38 track endings on the felix
  hour had another track born at the same spot within a few frames - one person tracked
  twice - that neither the hand-off merge nor track linking joined: in a crowd the
  pairing is not unique by position, and the rule compared 1 s endpoint medians, which are
  about a metre apart for someone walking. The rule now also merges when the positions at
  the hand-off (last / first three frames) are within 20 in and raw tracklets in
  at least two cameras continue from the ending component into the starting one and into no
  other candidate (`refine.handoff_tracklets`). Golden bench: linked tracks 32 -> 31, questions
  78 -> 77, wrongly assigned observations unchanged (84); the second golden case is blocked
  by a same-camera clash and stays a question. (The earlier, rejected `external_rebirth`
  option accepted one camera and no 3D proximity.)
* **2026-11-18 - rejected on the bench:** limb-length veto (no gain), single-camera identity
  bridge (no effect), duplicate recognition (no fewer questions), keeping tracklets across
  Autofit track re-creation (one more mixed linked track), "only candidate" identity
  elimination (unsafe: about 400 wrongly assigned observations), ReID decisions (0.5-1%
  wrong), Autofit global ids for linking (2-4 wrong links). All remain as off-by-default
  options with their measurements in `experiments/RESULTS.md`.
* **2026-11-19 - calibration is stored with the dataset, in data_management.** A recording
  can have its own calibration (`data_management/data/calibrations/<dataset>/`, per-camera
  overrides over the default, derived-from sha256 recorded; see data_management's README).
  The calibration stage now takes its base from data_management's resolver (worker
  `calibration_store_dm.py --mode resolve`, since the engine core does not import
  data_management): a dataset with a stored calibration starts from it and the mount check
  measures against it; every other dataset starts from the site default as before. If the
  default changed after the stored calibration was derived the resolver refuses and the
  stage fails rather than mixing geometries. A decided workspace calibration becomes the
  dataset's only through the explicit `data-engine store-calibration DATASET [--replace]`
  (worker `--mode store`): it refuses while any `calibration` unknown is open, while the
  stage is stale, for excluded cameras (a per-run decision, not geometry), for pilot slices,
  and if the workspace calibration was derived from something other than what the dataset
  resolves to now; provenance (workspace, round, per-camera status/decision/constraint,
  mount-check numbers, base sha256) goes into the record. Nothing stores automatically, and
  the stage does not rerun by itself afterwards (`run --force calibration`). A `use_corrected`
  decision whose correction the stored calibration already carries is satisfied
  (`applied: stored ...`), since measured against it the camera is no longer shifted.

* **2026-11-22 - the recording's own ReID model, as an order only.** Fine-tuning fast-reid
  on the engine's own tracks of one recording (`src/data_engine/reid_finetune/`; fine-tuning
  this one model lives here by the owner's decision, detector and pose fine-tuning stay in
  `cvat_labeling/finetuning`). Measured (`experiments/part_appearance`,
  `experiments/reid_finetune`): golden held out by time, decisions between two people whose
  boxes overlap 92.9% -> 99.1% right (three seeds 98.6-99.2); most of what is gained under
  heavy overlap comes from blanking the other people in the crop, which needs no training
  (95.4%). In the engine's re-identification questions on felix the gain is small: the right
  earlier track among the four shown in 33 of 34 questions (29 with fast-reid), wrongly
  ordered pairs 12 instead of 25 of 481, no fewer answers for a simulated reviewer. New recipe
  `reid_finetune` (sampling and training) and `link_ranking.recording_model` (on: a workspace
  that has a trained model orders its link candidates with it, on the same clear views, with
  the similarity curve fitted on golden; without a model nothing changes). Rejected: comparing
  unclear views with it (worse: 32 of 34), and any use that checks the tracks it was trained on
  - with identity switches written into its training tracks it gets 94.5% / 91.5% of the
  decisions between the switched people right against 100% / 98.4% trained on the right ones.
  Crops are kept under `evidence/reid_crops` (about 6 GB for the felix hour) so that a newly
  trained model does not cost another decoding pass.
* **2026-11-22 - the head is asked about first: phases instead of a budget per task type.**
  The head-first study (`experiments/head_first/REPORT.md`): 62% of the felix detections are
  clear views of people seen by 2+ cameras, 46% of the reviewer's minutes went to tail
  questions that barely move them, and in round 19 the fixed budgets asked 108 tail tasks of
  165 while 54 head re-identification questions were held back. Now every unknown carries its
  head detections at stake and a class, and while the head is not settled the round is filled
  with head questions by stake, with 10% for the rest (section 3). New recipe sections `head`
  (what a head question is: 100 head detections at stake and half of the stake; swaps between
  linked tracks of 60 s or more) and `task_phases` (150 tasks a round, 10% tail share, gate 80%,
  at most 6 rounds of answers in the head phase). Order and selection change no label, so
  these are not label thresholds; they are in the recipe to be recorded with every tasks run.
  Replayed on the stored rounds of felix (`experiments/task_creation/replay_phases.py`): round
  18 would have asked 135 head and 15 other questions instead of 60 and 90 (head detections at
  stake of the head questions 713 k instead of 518 k), round 19 125 and 15 instead of 72 and 93
  (684 k instead of 540 k); both rounds are in the head phase. A rehearsal of the next
  round's tasks stage on a copy of the workspace (`rehearse_next_round.py`, no solve): head
  phase, 58 new head questions, the 9 audits of the triage rule, and no other new question,
  because the 16 cross-camera tasks still open fill the 10% share (4 of them open with their
  candidate pre-selected). The tasks stage now has recipe sections among its inputs, so on an
  existing workspace it shows as out of date once and runs again in the next round.
* **2026-11-22 - no expected number of people; a range and a coverage that need none.** The
  study measured the head against "the 30 largest identities". The owner: the count cannot be
  given - a group leaving and another arriving, staff and passers-by can be 60 people in an
  hour. So the solve estimates a range from its own tracks (at most the linked tracks, at least a
  minimum path cover of "could be the same person"; felix round 18: 14 to 271, round 19: 14 to
  240) and coverage is the share of head detections in settled linked tracks (round 18: 14.1%,
  round 19: 20.5%; 82.3% and 74.5% in linked tracks with an open head question). The "K largest
  identities" figure is still written for K at both ends of the range, for comparison only.
  A coverage by duration (head in linked tracks of 5 minutes or more: 82%) was not used for the
  gate: it would call a recording settled whose long tracks all still have open questions.
* **2026-11-22 - single-camera triage is closed by a machine rule with an audit.** 74 of 74
  decided triage answers on felix were "a person" (20 of them about tracklets cut by the border).
  The owner accepts a low failure rate of automatic decisions and prefers ones a later
  inconsistency would expose; this class has no such net, hence the audit (section 3). Chosen:
  warm-up 60 (bound 4.9%, what the study reported when the rule was accepted; felix has 74),
  audit share 10% (owner), no closure above 20% border-cut detections (the answered tracklets are
  bimodal: 55 of 75 at most 20% cut, 17 more than half), an audit answered "unsure" fails like
  one answered "not a person", and only an operator resumes a suspended rule. New recipe
  section `triage_rule`; a new table `adoptions`; closures are `ledger_only` constraints that
  the input hashes leave out. Replayed on felix (`replay_triage.py`): in answer order the rule
  would have started after the 61st answer and decided 11 of the remaining 14 itself (all 11
  "a person"; 3 border-cut tracklets stay with the reviewer); of the 146 unassigned unknowns open
  after round 19 it would close 90 and leave 15 border-cut, 9 audits, 25 already answered and
  7 policy questions.
* **2026-11-22 - a cross-camera match with one candidate by pose is pre-selected, not closed.**
  The class (one candidate, projected 3D pose, at least 10 frames compared, at least half
  matching) was confirmed 92 of 92 times on felix (`replay_preselect.py`: 94 answered tasks of
  the class, 2 of them answered with flags only) and 11 of 11 on golden; outside it 6 of 15
  answers were something else. The owner's decision: make it fast, do not close it. New
  recipe section `preselect`; the answer records whether the pre-selection was kept, which is
  what a later decision to close the class would be validated on. 22 open questions on felix
  are in the class.
* **2026-11-22 - a stage can be held on a machine.** The owner asked that no detection recovery runs
  while the GPU is occupied by other work. `hold_stages` in the machine's `engine.local.json` (not in the
  recipe: it is about the machine, not about how labels are made) lists stages every round skips; the round
  goes on, a stage that requires a held one waits as for any unfinished stage, `--force` does not override
  it, and the round summary names what was held. What the stage produced before is kept: with `recover`
  held, the solve keeps using the positions recovered earlier where they still belong to today's tracks,
  and nothing new is recovered until the entry is removed.
* **2026-11-23 - frames can be decoded on the GPU, and they are the CPU reader's frames.** The owner, on the
  entry below: "Please do the GPU decoding work." `video_gpu.py` (`experiments/throughput/RESULTS.md`, section
  11). Two facts carry it. *Decoding H.264 is specified bit-exactly*: NVDEC's Y and UV planes equal
  libavcodec's (golden, felix, a clip with reordered frames). *The CPU readers' colour conversion is a table*:
  for yuv420p -> bgr24 at the same size libswscale computes a pixel from its own Y and its chroma sample alone
  (nearest chroma, limited-range BT.601 whatever the stream says, its own rounding), so the conversion is
  16.7 million (Y, U, V) -> BGR entries, and the table is made by asking libswscale itself; OpenCV's reader
  gives exactly that table too (checked for every value on a lossless clip). `Nv12ToBgr` looks it up on the
  GPU. `GpuDecoder` demuxes and seeks with PyAV as `ExactDecoder` does, identifies frames by presentation time,
  feeds NVDEC (PyNvVideoCodec 2.2.4, added to data_management's interpreter and its `live` extra - nothing
  else there changed). Frames compared with `ExactFrameReader`, value for value: golden's seven cameras, eight
  files of six recordings in three sizes, a clip with reordered frames including its last frames and seeks.
  **One exception, and what is done about it.** A picture whose bitstream is damaged is shown differently by
  the two decoders (what to show then is not specified): found on the first picture of one segment file whose
  first key frame is stored twice. NVDEC knows which pictures those are; the package only prints it.
  `ErrorWatch` counts those lines, and the workers act on them: the detect worker writes shards only while no
  damaged picture has been reported and otherwise stops (exit 3) so that the stage reads the rest with the CPU
  reader; the recovery worker reads a request again on the CPU. Only package versions whose report was seen
  (`video_gpu.VERIFIED`) are used. So a GPU-decoded store holds what a CPU-decoded one holds; how each detect
  run decoded is recorded all the same (`detections/decoder.json`, next to the pose model's pin).
  *Setting*: `throughput.decode` `"cpu"` (default) or `"gpu"`, `gpu_decoders`; an interpreter without the
  package, or without a GPU, decodes on the CPU and says so. Measured: dense decoding 639 frames/s for seven
  streams with the frames left on the GPU (one NVDEC engine; CPU `FrameFeed` 221-283) - but **for the
  recovery's scattered frames it is no faster** than twelve CPU threads (a request of 1,393 frames: 15.1 s
  against 14.8 s; outputs identical), and the detect stage could not be timed end to end on the day (memory),
  where the detector, not decoding, was the limit. So the default stays `"cpu"`.
  *Not done*: the pass that embeds every detection still decodes on the CPU - its crops are cut on the CPU in
  processes, so frames decoded on the GPU would have to be downloaded again.
* **2026-11-23 - recovery and the re-id passes decode what they need, side by side; nothing they produce
  changes.** The owner: "can we parallelize the process that decodes and cuts. Or better yet, can we move that
  to GPU too? Let's also optimize the recovery implementation through parallelization, GPU usage, and anything
  else we can do." Profiles first (`experiments/throughput/RESULTS.md`): felix's big recovery round read 62
  crops a second because OpenCV's reader walks a file at 15 to 60 frames a second and pays a seek plus forty
  frames for a frame out of reach, because the worker (Python, TensorRT engine) was started again for each of
  40 passes, and because the pose model was fed nine crops a call; a further 15 minutes went to planning and
  judging the cases, one after the other in Python. What was built - **none of it changes a result** (golden,
  recovery from nothing: `tracks3d_recovered.npz`, `recover_rejected.npz` and the pose cache identical array
  for array; decoded frames identical byte for byte on 398 golden and 273 felix frames):
  *Frames* (`video.py`): `ExactDecoder` decodes with libav (PyAV, the library behind OpenCV's reader, the same
  libswscale conversion), seeks to the key frame before a wanted frame and identifies frames by presentation
  time as before; `FrameFeed` runs many of them over stretches of the wanted frames in threads, with a bounded
  queue (frames are 9.4 MB: a design that keeps frames needs a budget, so nothing keeps them).
  *Recovery*: the worker stays up for all passes (`--serve`, `stages/ingest.WorkerSession`; it ends when the
  engine's pipe closes), uploads each frame in the thread that decoded it and gathers 32 frames per call of
  the model; the pose cache is looked up by row bytes; a case is judged from its own inputs
  (`coverage.accept_case`), so `AcceptPool` judges the cases of a pass and projects the hints of a plan in
  processes (same outcome, same order); tables that walked every measured row each pass no longer do.
  *Re-id*: `reid.extract_embeddings` and `reid_finetune.crops.cut` read through `FrameFeed`;
  `reid_finetune/dense.py` is the pass that embeds every kept detection (processes decode and cut, crops come
  back through shared memory, fixed batches on the GPU, only vectors kept, resumable).
  *Settings* (`SITE_DEFAULTS["throughput"]`, not the recipe - they change no label): `decoders`,
  `accept_processes`, `recover_frames`, `cut_processes`.
  *Not built*: decoding on the GPU. NVDEC alone decodes this video at 536 frames a second per stream, against
  about 300 to 400 over 12 to 24 CPU threads; but the worker runs in data_management's interpreter (a new
  package there), and the frames would have to be converted to BGR exactly as libswscale does for results to
  stay what they are (PyAV's own hardware path differs in a quarter of the values). And: cutting re-id crops
  in the detect worker, where the frame is on the GPU anyway - specified in RESULTS.md, not contained (the
  re-id model in data_management's runtime, masks from detections that are not yet post-filtered).
  Ideas that would change WHAT is recovered (fewer passes, not re-reading a crop whose hint moved by a pixel)
  are listed there and are recipe changes.
* **2026-11-23 - "Suspected inconsistencies" on the task page.** Three "different" answers on felix that both
  models called the same person and that the owner had since contradicted on a Build-people screen were real
  mistakes; the owner asked for a section that surfaces such suspicions. `tasks/inconsistency.py` lists, from the
  evidence store, the Build-people index and its state (no model runs; kept until an answer changes it):
  *clash* - a human "different" that a chain of human "same" answers contradicts, one item per SUSPECT answer (the
  one appearance speaks against most), since one wrong answer clashes with many (felix: 55 contradicted pairs of
  tracks, 10 suspects); *appearance* - an answer both models rate the other way with nothing contradicting it yet;
  *same_time* - joins Build people holds (`State.held`, whatever it calls held); *two_people* - a track whose
  earlier and later crops look unlike (`split_max` 0.45); *odd_crop* - an unflagged crop unlike the rest of its
  track (`crop_max` 0.25). Thresholds are `RECIPE["inconsistency"]`; they choose what is shown and change no label.
  Measured (`experiments/inconsistencies/RESULTS.md`): the three known mistakes are found and the suspect is the
  "different" in each; the appearance rule would call a right answer wrong 0 times in 61 pairs of tracks on golden
  and once in 1,197 on felix; of felix's 4 tracks and 10 crops listed, by eye 3 and 6 show a real problem, and 8
  further crops under the threshold had already been flagged by the owner. Dropped: failed audits of the join
  rule as a kind of its own (they are a "different" both models call the same: listed already), jumps in 3D.
  *A suspicion is never a fact and decides nothing.* A verdict is an answered task of type `inconsistency`,
  applied by a round like any answer: "this answer was wrong" records the opposite on the crops shown and
  supersedes the answer (the supersede is by a later explicit human answer; what a "different" said about crops
  not shown is said again); a cut is a `split`; a crop is an image flag. "Nothing is wrong" and "not sure" record
  no evidence (the first hides the item and moves a clash to its next suspect, the second hides it from that
  person). A verdict can be taken back until a round has applied it. A pending Build-people join that was taken
  back is superseded whichever of the two the round applies first (`inconsistency.settle`, called by
  `apply_task_answer`). A "same" recorded across a gap carries task type `reidentify` (`origin_task_type:
  inconsistency`): `stages/solve.py` and `autofit_hints.py` tell a join of linked tracks by the task type.
  Before the round, `review.marks` gives Build people what can take effect at once (pairs kept apart, crops not
  shown); a "different" taken back stands until the round (`pending_withdrawn` names those rows for
  `cluster.state_of`, which this change did not touch). Who: everybody who may see the dataset sees the list; the
  verdict is a People task (labeler while the dataset is theirs, validator at the check, admin); labelers and
  validators get no similarity numbers and only their own name. The solve's `answer_conflict` questions are
  unchanged: they are raised after a round; this list finds the clash before it.
* **2026-11-23 - the engine moves to ViTPose-Huge; a workspace keeps the pose model of its detections.** The
  owner, on the comparison below: "Let's use the larger model (huge). Machine time is much less expensive than
  people time", with the ten accepted active-learning jobs as training data, and a correction: golden, felix,
  curated v6 and v7 are all the same site (the comparison had read two evaluation sets as two sites; curated v6
  is the first 30 s of one recording, and that half minute is what a fine-tune on it learns).
  *The model* (`experiments/vitpose_h/REPORT.md` section 9): ViTPose+-H, body expert only, fine-tuned on
  `curated_v8_al` (cvat_labeling's own collection and dataset scripts, unchanged; 527 train images / 4,436
  people) with two later recordings held out whole for validation and the checkpoint rule fixed beforehand
  (lowest validation loss; 15 epochs, epoch 5). On 818 test people of two recordings nothing was trained or
  selected on, joints off by more than 10% of the box: 5.4% with the current B, 4.2% with B on the same data,
  2.9% with H+ (H+ - B current: +2.5 points, [+1.9, +3.2] over images; half of it the data, half the size). The
  engine's triangulation keeps more joints with it in six of six one-minute windows of felix and golden (+0.2
  to +1.1 points) at a 4-9% lower residual; B on the same data does not get that. Production path (ONNX,
  TensorRT fp16) scores as the checkpoint. Detect: 51 frames per second staged against 73 for B on a busy
  machine - about 82 minutes for a one-hour, 7-camera recording.
  Released as `C:\data_engine_data\_models\vitpose\vitpose-plus-huge-curated-v8-9daf041ffba4` (522 files; `manifest.json`).
  *A model is all of its bytes* (`pose_model.py`): the weights of a large export are files next to the `.onnx`;
  the identity a run records is a hash over the `.onnx` and every weight file it names (a single-file model:
  its file hash, unchanged - curated v6's identity and with it felix's recovery cache stay valid). The TensorRT
  cache key is data_management's and covers the `.onnx` alone; not changed there - one directory per release,
  named after the content hash, keeps two exports apart.
  *A workspace keeps its model*: detect pins the model with the detections (`detections/pose_model.json`);
  detect (resumed) and recover read with the pinned model or fail, saying so - never with another one. A
  workspace from before the pin (felix, golden) reads with `models.vitpose_onnx_legacy` (curated v6) and must
  match the hash its detect run recorded. `models.vitpose_onnx` is the model of datasets without detections.
  Not a recipe threshold: no label of an existing dataset changes.
  *Switched on 2026-11-23* (the owner had decided for Huge before the fine-tune; the numbers above confirmed
  it): `SITE_DEFAULTS["models"]["vitpose_onnx"]` is the release, so a dataset without detections is read with
  H+; felix and golden keep curated v6 (`vitpose_onnx_legacy`, checked against the hash their detect run
  recorded). Not yet run: a whole new dataset through the detect stage with the release. *Not built*: re-reading an existing recording with H+ (a refine-only pass into a second
  generation of the detection store; everything after detect goes stale; human evidence stays attached to its
  detection keys) - written down in the report. The labelling recipe in cvat_labeling still names curated v6.
* **2026-11-23 - tracked at the same time is not "two people"; a machine join is not feedback; the join rule
  is on for new recordings.** The owner on the join-rule report: "overlapping tracks can be legitimate if the
  cameras that saw the tracks aren't the same. That would mean a flaw in the tracklet merging logic, not an
  impossibility of simultaneous tracks. 14 and 16 are different. [...] Let's not use a machine-joined track as
  feedback. Yes let's switch it on for the next recording." Account and numbers:
  `experiments/identity_rules/RESULTS.md`.
  *Seen apart* (`solve/same_time.py`). The solve always held a reviewer's "same" only between tracks MEASURED
  APART (3D positions at 5+ common instants, more than 0.5 m). Build people, its index, the training sample of
  the recording's model and the join rule took "tracked at 5+ common instants" for two people instead - on felix
  that held 69 of the owner's joins. golden (reference, 310 same-time pairs): where both tracks are measured,
  one person tracked twice is within 0.35 m (3 pairs, tracked together for 6 to 348 s) and two people are 0.79 m
  or more apart (256 pairs), nothing in between; of the pairs not measured together 18 are two people and 4 one
  person. Neither "the cameras are disjoint" nor "one camera holds both" is a test by itself: the same-person
  pairs share a camera at 1-3% of their instants (double detections), and a track seen by one camera coexists
  camera-disjoint with other people for minutes. So a second way to see two tracks apart was added for pairs
  that are not measured together: the gap between them in a view (the one's 3D position projected into the
  other's camera, or two detections in one image), in body heights. Above 1.0
  (`RECIPE["reid_finetune"]["apart_heights"]`, NEW): golden 11 pairs of two people and 2 of one person, felix 74
  pairs the owner calls different and none he joined; 0.3 to 1.0 is mixed and stays unknown. Now: Build people
  holds a join only between groups seen apart, offers a same-time track that is not seen apart with a note, and
  takes its check track from those seen apart; only pairs seen apart are training negatives; the index keeps
  `overlap`, `distance`, `heights` beside `coexist` (= seen apart), and one written before behaves as before
  until `cluster-index --retime`. The join rule still leaves EVERY same-time pair to people (never measured).
  felix scratch copy after `--retime`: 2,409 same-time pairs -> 2,331 seen apart, 78 unknown; the owner's held
  joins 69 -> 15 (8 between groups measured 1.3 to 16 m apart - real contradictions; 7 held by the three
  contradicting "different" answers); people 55 -> 44 groups; training negatives 2,869 -> 2,766. The solve is
  unchanged. *Proposed, not adopted* (a `temporal` change): link components measured within 0.5 m at 5+ common
  instants as "tracked twice" (golden 3 of 3 right, felix 5 of 5 joined by the owner; golden linked tracks 27 ->
  24, impurity unchanged), fold such components into one 3D position, and let the solve's hold use the view
  test too.
  *Not feedback.* `reid_finetune/sample.from_round` cuts a linked track that a machine join holds together back
  into the parts people and geometry vouch for (components connected by the solve's non-machine links,
  `solve.json`); the parts are unknown to each other - not positives, not negatives. The rule's warm-up and audit
  count reviewers' answers only. A rule in `AGENTS.md`.
  *On for new recordings.* `RECIPE["reid_join"]`: `"enabled": True`, `"new_recordings_from": "2026-11-23"`;
  the rule acts where the workspace's database was created from that date on (`workspace_created`, recorded
  from now) or an operator ran `reid-join DATASET --enable`. Evidence at the switch: felix replay 91 joins, none
  against the owner; golden none wrong; the both-models condition confirmed necessary. No stage hashes
  `reid_join`, `reid_finetune` or `cluster`: nothing in felix or golden goes out of date.
  *Persons 14 and 16 of golden's reference are two people* (owner). The recording's model alone rates them at
  0.96-0.98 where the engine had not tracked person 14 (her track ended when she walked to the wall; it had 63
  crops of her in one situation); retraining without every crop near the hand-over does not change it, and it
  holds against a view with another background. The reference itself switches there (person 14 is labelled 16
  from t 2821). The model knows a person only from where the engine tracked them; a reviewer's join of such a
  tracklet is the feedback that repairs it.
* **2026-11-23 - a rule that joins tracks across a gap by appearance: built, measured, OFF.** (Switched on for
  new recordings the same day: the entry above.) After the owner
  lifted the prohibition (next entry) and the re-id check found a candidate (`experiments/reid_tracking/CHECK.md`
  section 3), the rule exists as `tasks/reid_join.py` with `RECIPE["reid_join"]["enabled"]` False. **The owner
  switches it on**; that is a recipe change of its own.
  *What it does.* On the Build-people index it joins two groups of tracks when EVERY pair of their tracks is
  alike by the recording's own model (cosine of the tracks' mean vectors >= `recording_min` 0.95) AND by the
  generic model (>= `generic_min` 0.75), every track has `min_crops` 6 clear crops, the groups are never tracked
  at the same time, no reviewer's "different" stands between them (also not through other joins), and no
  reviewer was shown the pair and left it undecided. The most alike pair of groups first, until none passes.
  The index now also holds the generic model's vectors of its crops (`solve/cluster_index.generic_vectors`).
  *A machine decision.* Recorded as `same(crops of the one, crops of the other)` with source
  `machine:reid_join:v1`, keyed by detection keys; the solve takes it as a track link of its own kind
  (`Constraints.machine_across`), made after every human answer and only where nothing stands against it - what
  a "different" or the measured positions contradict is not made, not asked about, reported
  (`Links.machine_held`) and withdrawn by the rule at the next round. `cluster.state_of` works the joins out on
  top of everything reviewers said, so a reviewer's answer wins at once, without superseding anything.
  *Warm-up, audit, suspension* (the pattern of the triage rule). Nothing is joined on a recording before its
  reviewers have joined `warmup` 20 pairs the rule would have joined, in a row. `audit_share` 10% of its joins
  (50% of those within 0.01 / 0.05 of a threshold), by a hash of dataset and pair, are not made: they stay
  ordinary Build-people questions, asked first, and nobody is told. Every pair the rule would join that a
  reviewer judges counts; one ruled out (`max_rejected` 0) suspends the rule and withdraws its joins since the
  last passed audit, until an operator resumes it (`data-engine reid-join DATASET --resume`).
  *Evidence* (`experiments/reid_join/RESULTS.md`; scratch copies only). felix, from the state before the owner's
  87 screens: 91 joins, none against anything the owner said (70 inside the owner's people, 21 between people the
  owner called the same on a screen but could not join because other tracks of theirs overlap in time); 76 of
  the owner's 141 joins; a reviewer answering as the owner did needs 85 screens instead of 102 and rules in 95
  tiles instead of 212. golden, the engine-trained model: 3 joins of its 27 tracks, all right; the rule's own
  procedure on finer units cut with the reference: 115 joins of a person's minutes and 243 of raw tracklets, none
  wrong, no group mixing two people. The recording's model alone joins golden's persons 14 and 16 (raw tracklets);
  the generic model puts that pair at up to 0.68 - hence 0.75, not the 0.7 the check read off: on felix it costs
  no join, on golden's units 7%.
  Real rounds on a golden copy with the rule on: its 3 joins recorded, the solve made 7 track links from
  them and held none, reference person 8 became one linked track instead of four and nothing else changed; a
  reviewer's "different" between crops of that (by then single) track withdrew all three joins at the next
  round's start, suspended the rule and gave the four linked tracks back.
  *Not proven.* The thresholds were read off the two recordings they are scored on; 17 and about 35 people, one
  site. By people the bound on wrong joins is a few percent, not a fraction of one. The warm-up, the audit and
  the suspension are what stands in for a third recording. On felix as it stands the rule would have nothing
  left to join (the owner did it); its use is the next recording, and felix after the next solve.
  *Cuts* are not a rule: a low before/after similarity inside a track is a reason to ask (RESULTS.md, last
  section).
* **2026-11-23 - appearance may join or cut where it is shown to be safe.** The rule of 2026-11-22 (the
  recording's re-id model "only orders candidates and offers guesses - it never joins, cuts or closes
  anything") was made with what was known then. The owner: "If we can safely use re-id to join or cut, then
  we should do it. It's not a universal rule." Nothing changes in the recipe with this entry: it removes the
  prohibition, not the need for evidence. A rule that lets appearance decide needs its precision measured on
  golden's reference and on the human answers of a recording it was not tuned on, a decision-log entry of
  its own, a machine source on what it records, and it gives way to any human answer (`AGENTS.md`).
  Being measured: re-id inside Autofit with its tracker parameters searched, re-id in the tracklet stage,
  and operating points for joining tracks across gaps.
* **2026-11-23 - the detect worker uploads a frame once; the pose refiner stays ViTPose-B for now.** The owner
  asked for a comparison of the refiner (ViTPose-Base, fine-tuned "curated v6") with ViT-H, a switch "if the
  improvement is compelling", and the best throughput. Measured (`experiments/vitpose_h/REPORT.md`):
  *Throughput.* `workers/detect_trt.py`: the decode thread stages the frame on the GPU and both models read
  that one upload (the live path already did; the worker uploaded every frame twice). Not a label change:
  boxes and keypoints identical on 2,100 felix frames, the worker's shards identical on 320 frames; 59 -> 89
  frames per second with B on a felix slice (a one-hour, 7-camera recording: about 70 -> 47 minutes).
  `--no-gpu-staging` gives the earlier behaviour.
  *Accuracy.* On felix people no model saw (448 people) joints off by more than 10% of the box: 4.5% with the
  current B, 2.2% with H+ fine-tuned on v6, 1.6% with an unfinished H+ fine-tune that saw felix images (v7);
  B retrained on v7: 2.8-3.5%. The engine's triangulation keeps about one point more joints with H+ - and the
  same with B on v7. H+ costs 1.8 times the detect time (staged) and 4-5 times the recovery pose time.
  *Not switched.* Nothing in production was changed; the model is a site setting (`models.vitpose_onnx`) and
  a switch on a processed dataset would mix models between detect and recovery (the detect stage's input
  hash does not hold the model). Open for the owner: a completed B fine-tune on v7 first, then L+ or H+.
* **2026-11-24 - done only when seen the whole recording; settled ranges.** Someone who leaves the cameras'
  view (another room) and comes back minutes later, perhaps in other clothes, is two people to every check, and
  nothing can tell automatically (owner). So a fifth check, **whole**: the person is seen from the start of the
  recording to its end (within `gap_s`). A person that passes complete, pure, covered and solved but not whole is
  *settled within its time* (`status` "settled_in_span"): nothing is open between its first and last instant, but
  it is not known whether it is also someone seen before or after. Each person also has `ranges` along its
  timeline - settled (a track no open question or suspicion is about, in the linked track the solve has as this
  person), open (with the reasons) or a gap over `gap_s` - and `settled`, the settled stretches merged across
  brief misses. The person page draws the timeline over the whole recording (stretches before the first and
  after the last instant hatched: not seen, unchecked) and says so in words; the board marks such a lane with a
  cyan tick and an asterisk; the tiles and the chart show the share of clear views in people settled within their
  time beside the share in people done. *Felix:* the one person that was done (track 29, seen 0:01-21:51 of the
  60:12 recording) is now settled within its time; 0 of 44 done; 18.2% of the clear views are in people seen the
  whole recording.
* **2026-11-24 - when a person is done, and how complete each one is.** Before, "done" was two things that
  meant neither: Build people's "finished" (the last screen about a person added nothing - a step of the
  workflow; the less alike tracklets, the purity of the tracks and the gaps are not looked at) and the engine's
  "settled" (no open linking question - it knows only what the solve chose to ask). The owner's definition
  (`tasks/done.py`, `RECIPE["done"]`): a person - a group of tracks as every answer has it now - is done when it
  is **complete** (no other track that could be this person is undecided, and no question about who it is is
  open), **pure** (no open question about the inside of its tracks, no suspected inconsistency on it),
  **covered** (no gap over 30 s in its timeline that nothing explains) and **solved** (the last solve has it as
  one linked track). Each check has an estimate: complete = clear views / (clear views + those it may be missing,
  each undecided track counted with its chance of being this person - the appearance score of the group means,
  calibrated by a logistic fit on the recording's own joined and ruled-out pairs); pure = the share of its clear
  views no open question or suspicion is about; covered = the share of its span outside open gaps; solved = the
  share in its largest linked track. A person's *estimated completeness* = complete x pure x covered (a round makes
  it solved). The board, the dashboard and the worker's home page show the share of clear views in done people
  and the clear-view-weighted mean of the estimates; each lane shows a tick or its estimate; the person page
  lists, under each check, what is still open (the likeliest undecided tracks with their chance, the open
  questions in plain words, the gaps). Build people's "finished" stays the workflow state that decides which
  screen comes next. *Felix:* 44 people, 1 done (3.8% of the clear views), estimated completeness 72.3%; by
  check (share of clear views passing): complete 44.4%, pure 11.4%, covered 33.2%, solved 5.2%; calibration on
  797 joined and 890 ruled-out pairs (joined median score 0.98, ruled out 0.08). *Not yet:* a gap's reason
  (left the calibrated space, not visible) needs the solve - until then every gap over 30 s is open; short
  tracklets outside the people index (tracks without enough clear crops) are not counted in complete.
* **2026-11-24 - no head and tail phases.** The owner: the "head phase" was his thinking, not a concept with a
  specific meaning; it and every reference to it go. The task stage and the top-up have one rule: a budget per
  task type (`ROUND_BUDGET`), each type's questions in the ledger's order (largest label volume first),
  priority = that volume; triage audits and re-opened questions first as before. Gone: `RECIPE["task_phases"]`
  (150 a round, 10% tail share, gate 80%, 6 rounds), the meta keys `task_phase` / `task_phase_history`, the
  phase line above every task, the gate on the dashboard, `RECIPE["live"]["live_phase"]`; Build people is always
  first in the runner. Kept: the head *measure* (`solve/head.py`, the settled share, `detail["head"]` per unknown)
  - a measure of how far people are settled that orders nothing. The tasks stage's input hash changes (its
  recipe no longer holds `task_phases`): it runs again at the next round. Open tasks keep their priorities until
  then (head ones 1e7 + stake); the round re-sets them to the label volume. The entries of 2026-11-22 and 2026-11-24
  below that describe phases are kept as history.
* **2026-11-24 - answers count the moment they are given; questions open and close with the state; a round
  runs on a signal.** The owner: tasks are as dynamic and up to date as possible, and a round is suggested and
  run only when solving again from scratch would pay off (it may settle many unknowns at once, or catch
  inconsistencies). Before this, only Build-people screens, person reviews and inconsistency verdicts counted
  before a round; an answer of any other type (a re-identification, a contradiction answered) waited for it,
  and so did closing the questions it answered and opening the ones held back. `tasks/live.py`:
  *Pending answers count.* `cluster.state_of` adds what every answered, unapplied task will record
  (`apply.outcome`: its "same"/"different", the crops it calls no person) and leaves out every constraint an
  answer takes back (`live.withdrawn`; before, only inconsistency verdicts). Build people, the people board,
  person pages and the suspected inconsistencies follow every answer. `state_of(pending=False)` is what the
  last solve had. The overview's cache now watches every task type (it missed verdicts).
  *Questions close.* After every answer (in the background, one at a time per dataset), every half minute from
  the server, and at the end of each round's task stage: an open question the live state answers is set
  `superseded`, with the reason in the meta key `live_closed` - a re-identification whose person, as built now,
  has a track that ends before the moment asked about, or whose candidate is already that person, or all of
  whose candidates are ruled out ("starved" when the solve holds more: only a solve can offer them); any
  question with a reference and candidates about whose very detections a person has already said "same" /
  "different", or whose reference was said to be no person; a contradiction one of whose two answers has been
  taken back. A question about the inside of one track (a continuity strip; a swap) is never closed by
  linked tracks. An open Build-people screen that an answer has overtaken (its person changed, a candidate was
  ruled out or now overlaps it) is made again. Nothing is written as evidence: the question is answered by
  answers people gave; the round makes them durable as before.
  *Questions open.* As the queue empties, the open unknowns of the last solve that are not asked are opened by
  the same budgets as the task stage (`stages/tasks.top_up`; the triage rule closes what it may first),
  without those the state answers and those a person skipped. A question closed while an answer stood that was
  taken back since is opened again this way. The round's task stage leaves out what the state answers too.
  A clash among the suspected inconsistencies that an open "two answers contradict each other" question asks is
  listed there only (`inconsistency._asked_elsewhere`), and comes back if that question closes unanswered.
  *A round on a signal* (`live.signal`, meta `round_signal`, on the dashboard with its reasons): people joined
  since the last solve that it has as separate linked tracks (head detections it would label differently, at
  least `min_head_share` 2% and `min_merges` 3), answers taken back that it still follows (`min_withdrawn` 1),
  starved questions (`min_starved` 5), open questions about people that changed (`min_touched_share` 25%), or
  answers waiting with nothing left to ask. The server starts a round for a dataset whose labeler finished a
  step only on the signal or when nothing is left for the labeler; otherwise the dataset goes back to them.
  The admin's button is unchanged; the dashboard makes it the main button when a round is suggested.
  *Measured on felix* (run on the live workspace on 2026-11-24, database backed up beside it first): 70 of the
  83 open re-identification questions closed (67: the person as built already has a track before that moment;
  3: every candidate ruled out), and the open Build-people screen (a candidate ruled out, another now overlapping the person); 10
  continuity questions opened in their place. Signal: suggest - 28 people the solve has in pieces, 500,331
  head detections (57.8%) it would label differently, 4 answers taken back that it still follows (constraints
  27, 210, 765, 766), 36 of 64 open questions about people that changed. A refresh takes 0.5 s (state 1.8 s
  the first time; then cached while nothing changes).
  *The ledger follows too* (same day, the owner's go). An open unknown whose question the state answers - or
  whose question is answered and waits for a round - is resolved as `machine:live` (why: meta `live_unknowns`)
  and opened again when that no longer holds. Not `human:`: a solve never re-opens a human resolution, so a
  question a solve still finds undecided (a join held by geometry) would be hidden for good. A `machine:`
  resolution is one the next solve re-opens when it still reports the question; then it is *disputed* - neither
  it nor its question is closed between rounds again, the solve has the say. A closing the next solve does not
  undo becomes its own (`machine:solve`).
  *The settled share between rounds* (`live.head_measure`, the solve's definition from `solve/head.py`): head
  detections in linked tracks that no still-open linking question is about, on the people index (865,644 of the
  solve's 867,694 head detections on felix; the same method gives 30.9% on what the solve left open, against its
  own 31.2%), reported as the solve's share moved by the change since; the dashboard shows both.
  *Measured on felix* (live, after the above): 146 unknowns resolved (134 identity links, 10 contradictions, 2
  held answers; 111 because the person as built has an earlier track, 30 answered and waiting, 5 every candidate
  ruled out); settled share 31.2% -> 84.3% (index 30.9% -> 84.0%); the
  top-up opened 86 questions held back (30 cross-camera matches, 27 re-identifications, 17
  single-camera tracklets, 6 swaps, 6 double poses): 150 open.
  *Not done.* Further candidates for a starved question and the questions of geometry (continuity, swaps,
  cross-camera matches) still come only from a solve: the signal counts them. The people range and the other
  parts of the head measure are the solve's.
* **2026-11-23 - a person's page and the board, for every role; skip is the flag; signals for the admin.**
  The owner: the validator is a final checker, not a live helper, so labelers must not wait on them; the
  person review and the completeness board are tools for all three roles; per-labeler signals are for the
  admin only for now; and there is no separate flag - **skipping a task sets it aside** (who and when is now
  kept with a skipped task), and the final check looks at what was set aside.
  *The board* (`/d/<id>/people`, `GET .../people`): the lane chart with a click through to each person, the
  tracklets left over, the pairs left undecided, open questions, answers waiting, and the tasks set aside; who
  may work on the dataset now can reopen one from there and answer it.
  *A person's page* (`/d/<id>/people/<track>`, `tasks/review.py`): every track joined into the person, in
  time order, four crops of each (24 where the person is one track, as after a round). Two marks, both a
  later human answer of their own (an answered task of type `person_review`), never an edit of an earlier
  answer: *this track is not this person* and *this image is not this person*. A crop or track left alone
  says nothing. Until a round applies them `cluster.state_of` reads the marks, so the chart and the next
  Build people screens follow at once, and a mark can be taken back (one's own; the admin: anybody's).
  Applied: `different` (the person's crops shown, the track's crops shown); the joins that had put the track
  into the person are **superseded** by it, and what such a join said about other tracks is recorded again
  (`carried_from`) - the supersede is by a later explicit human answer, as the rules require. Where the
  rest of the person hung together only through the track taken out (each was said to be the same as it),
  nothing but the reviewer's page says they are one person: that is recorded as `same` marked
  `kept_by_review` - the page showed them as one person and one track was taken out. A join made on a Build
  people screen is now tried with every track of the screen's person, not its first only, so a join is not
  lost when the first track has since been taken out. A marked image is recorded like the flag "someone
  else". Felix scratch copy: a three-track person, one track taken out and taken back, in the browser.
  *Signals* (`tasks/signals.py`, `GET .../signals`, the dashboard's Engine details): per person, answers and
  tasks set aside per type, "unsure" answers, the median seconds between answers, and for Build people the
  tracks ruled in, out and left, how often the check track was ruled in, crops flagged, review marks.
  Counts, not judgements; nothing is decided from them.
  *How to* (`/help`): the rules for all tasks and a section per kind of task, English and Spanish.
* **2026-11-23 - the task screens speak Spanish.** After the home page, the runner: everything it says itself
  (bar, chips, key hints, the help overlay, every screen kind with its status lines, warnings, flag menus, the
  enlarged image, empty pages, toasts, Build people with its popup) is read through keys, English and Spanish
  (`web/static/i18n_runner.js`, 435 keys as `key: [English, Spanish]`; `runner.js` imports it). The English
  words are the sentences the screens had, so an admin or an English-speaking worker sees no change; counted
  sentences have a form for one (`key.1`). *Texts that come with a task* (title, question, captions, option
  labels, what an answer will do) were finished English sentences in the payload. They stay, and next to each
  the server now writes a key with its values (`stages/tasks.text_key`: `<field>_key: [key, values]`, a value
  may be a key; evidence labels in `evidence_keys`, sentence values in `evidence_values`, the reasons of
  `cannot_both` in a list beside it, `cannot_both_keys`): Build people in full (title, why, evidence,
  captions), and the title, question, captions and outcome texts of the cross-camera match, the single-camera
  tracklet, re-identification, the two-tracks-apart question, contradicting answers, the swap check, pose
  ownership and the continuity strip. A reader in English is always shown the task's own text; another
  language gets the key's words, and the task's text when a task carries no key - every task made before
  this, until the tasks stage refreshes it - or the words are missing. A task type's general question and
  title are translated by type. A test reads the JavaScript as text: every key the runner uses exists in
  both languages with the same placeholders, every key the server writes exists, and for every builder the
  English words of a key say exactly what the task's English text says (so the Spanish translates what is
  shown). *Stays English:* the engine's explanation of why it could not decide (`why`, written by the solve
  in many variants; its heading is translated; Build people and the cross-camera match have their own), the
  evidence labels that come straight from the solver's facts (swap cues, candidate facts), messages of the
  server when it refuses an answer (the screen checks first, so they are rare), the admin's task types
  (operator decision, calibration, alignment) and the phase line. Nothing recorded changes: option values,
  flags and answers are the same strings. The Spanish is a first draft for a Spanish-speaking validator.
* **2026-11-23 - accounts and three roles; a dataset is one person's at a time.** The owner's design: the
  owner is the *admin* (creates datasets, calibration, stream layout, time alignment, operator decisions, the
  engine, publishing - knows everything); *labelers* and *validators* are external, know nothing of data
  layouts or files, and need to be told what to do and in what order, in English or Spanish. The validator
  is a final checker once the labeler is done, not a live helper: labelers must never wait on them. Access
  is through a tunnel (cloudflared); accounts are made by the admin, with passwords.
  *Accounts* (`accounts.py`, `<data_root>/app.sqlite3`): users with a role and a language, scrypt password
  hashes, sessions kept as the SHA-256 of a random cookie token (HttpOnly, SameSite=Lax, Secure behind
  https), five wrong passwords lock a name for five minutes, no sign-up. *The gate* (`web/access.py`): every
  page and API call needs a session; with no account at all the server answers only how to make the first
  admin (a tunnel's requests arrive from this computer like the owner's own, so "local" cannot be trusted);
  an admin reaches everything; anybody else reaches an explicit list of routes - the task screens of a
  dataset that is theirs, their home page, their own language and password - so a route added later is
  closed to them until it is listed; a call that changes something must carry the application's own header.
  Who answered is who is signed in (the free-text reviewer name is gone).
  *One dataset per person, for people building and the tasks after it* (owner; the alternative, a shared
  question queue, was set aside): a dataset has one labeler and one validator, and a labeler has at most one
  dataset in hand - one in a stage that waits for them. *Stages:* setup - people - engine - questions -
  check - handover - published. What a user is offered on a dataset follows its stage
  (`accounts.task_types`): at `people` only Build people - **the other questions are held until the people
  are built** (owner: most of them are withdrawn by the round that applies the people); at `questions` every
  labeler type; the validator at `check` also gets the adjudication types (`answer_conflict`, `audit`);
  operator decisions, calibration and alignment reviews are the admin's always.
  *Nobody waits to be asked* (owner): "I have finished this step" moves the dataset on (`POST .../done`:
  refused while something offered is still open); at `engine` the server starts the round itself
  (`conduct`, every half minute and after each finished step; one round at a time on the machine;
  `auto_rounds`, default true, with `hold_stages` still the admin's switch for what a round may use); when
  no answer waits any more the dataset goes back to its labeler if the round left something for them - once
  they have no other dataset in hand - else on to the check. While it waits, the labeler takes the next one.
  *Pages:* a worker's home ("My work", `home.js`): for the dataset in hand, what to do now, the numbers, the
  people chart, the open tasks; other datasets below, to look at. English and Spanish (`i18n.js`; the Spanish
  is a first draft for a Spanish-speaking validator to correct). The admin keeps the dataset list and the
  engine's dashboard, and has *Users* for accounts, stages and assignments.
  *Not done at that point (done since, see above and below):* the task screens in Spanish; the person
  review and completeness board for all roles; per-labeler signals for the admin; a how-to page.
* **2026-11-22 - the main page is the labelling worker's page.** The owner: with the person as the main
  builder, the page had accumulated every kind of status over time and was cluttered; a worker who does not
  know the engine's details should see what to do and how far the work is. Now, in this order: *what to do
  now* - one sentence and one button (build people while somebody still has a screen coming, `to_build` of
  `tasks/cluster.overview`; else the open questions; else the undecided again; else "everything open is
  answered", waiting for the engine) with "Run next round" beside it as the operator's button, never the
  main one while work is open; *five numbers* (share of clear views in a finished person, main people
  finished, tracklets left over, questions open, answers waiting for the engine); *the people* (the lane chart);
  *the open tasks* (Build people and every question type that has some open, each with a count and a
  button). Everything else - the round's steps, earlier rounds, the pipeline, convergence, the unknowns
  table, every task count, the engine's settled measure and people range, the triage rule, coverage tiles,
  cameras, events - is unchanged under one "Engine details" disclosure, closed by default and remembered
  per browser; the steps of a round are shown on top while it runs, and a suspended rule or a stuck stage
  still raises a line in the top card. Felix: the page is 1,640 px tall closed, 7,230 px open (as before).
  Words: "clear views" for head detections, "finished person" for a built lane, "tracklets left over".
* **2026-11-22 - the head area shows the people as built so far.** The owner asked for a chart of the main
  tracks, an indicator of the tracklets left, and a head coverage that moves while people are built (the
  engine's "settled" share is measured by a solve, so it stood still: felix 31.2% all day).
  `tasks/cluster.overview` (in `/status` as `build_people`): the index's tracks grouped by what reviewers
  have said, including the Build people screens no round has applied yet. *Lanes:* every group tracked for
  five minutes or more in all, with the stretches it is tracked in, how many tracks were joined into it,
  and whether it is built (the person's last screen added nothing). *Tracklets:* the groups tracked for less,
  drawn as one faint row, and the solution's tracks without enough clear crops to be offered. *Head
  coverage* on the dashboard is now the share of head detections in built lanes - what a reviewer has
  gathered. It is not "settled": that stays below, named as the engine's measure at the last solve, and
  only a round changes it. Felix, after the owner's first pass (87 screens): 29 lanes, all built, 95.8% of
  the head detections; 26 tracklets with clear views (3.9%), 94 without (0.2%); 13 pairs left undecided.
  The head-phase box is gone from the dashboard (not needed, the owner); Build people is the first row of
  the human tasks table instead of a box in the head area (its screens are made on demand, so it shows
  "on demand" for open tasks).
* **2026-11-22 - build people: the undecided can be gone through again; a track flagged before says so.**
  The owner: a reviewer gets to know the people of a recording as the work goes on, so a track declined at
  first may be decidable later. Until now a track left open for a person came back only after the next
  round (the memory of "left open" belongs to one index). When a pass is through - nobody left with a
  screen to make - the runner's empty page now shows how many pairs of a person and a track were left open
  (felix scratch copy, every screen skipped: 1,549) and a button that starts another pass
  (`tasks/cluster.look_again`, `POST .../cluster/again`; recorded in `meta` as `cluster_restarts`: the round
  and the id of the last screen of each pass, so the state is still a replay of the screens in order).
  Another pass keeps every join and every "out", forgets who was finished, and offers **only** what was
  left open before - not tracks that were never shown with that person, and a track tracked at the same
  time only if it was itself left open - marked in the title and the evidence line. Left open again, a pair
  stays undecided and a further pass offers it again; nothing negative is ever recorded for it. A new index
  (a round) starts from pass 1, as before.
  *Flagged before.* The owner had the impression that a flagged crop was shown again. Checked on felix's 33
  answered screens (25 flagged crops): none was shown again, but the same TRACK came back on later screens
  with other crops of it - track 1024 on three screens, flagged each time - because a flag takes the crop
  out of what is shown and the track itself stays as it is until a round has applied the flag. A tile now
  carries "(flag) n before" where crops of its track were flagged on earlier screens of this pass.
* **2026-11-22 - a track's popup: larger, it stays after an enlarged image, and an unflagged crop in it says
  nothing.** The owner, after the first screens on felix. *No signal:* the popup shows up to 12 more crops of
  a track next to everything else on the screen, and a bad detection among them is easily missed. So the
  absence of a flag there is not taken as approval of the track's grouping: a popup crop left alone is named
  by no constraint (`tasks/apply._cluster`, a test), and nothing may later treat a track as checked because
  its popup was open. What a verdict binds stays what it was: the crops always on screen (the person so far,
  the track's two). A join is still at the level of linked tracks - the track joins as the engine has it, on the engine's
  word, as after a re-identification answer; purity questions about it are raised as before.
  *The screen:* the popup is as large as the room under or over its tile allows, in one row or two (1680 x
  1050, 12 crops: 202 x 338 px each, before 90 x 178); under the tile, where the person so far stays in
  view, unless the crops get clearly (15%) larger over it. The magnifier works on its crops. After one of
  them was enlarged, closing the enlarged image (its button or Escape) leaves the popup open, also with the
  pointer elsewhere, until the pointer comes onto another image, a click lands outside the popup, or Escape
  is pressed again; Escape now closes the topmost thing only, on every screen. The gap between a tile and
  its popup belongs to the popup, so the pointer no longer closes it on the way in.
  *The whole track in one strip:* the popup starts with the tile's own two crops, marked "on the tile",
  followed by the others. Where one of the two is the crop that differs from all the rest, it is flagged
  there like any other (one flag state per crop, shown on the tile too); the verdict then binds the tile
  crop that is left. "No signal" is about the others only: the two on the tile are what a verdict is about.
  *Loading:* a popup made on the first hover filled in slowly - each crop is a video frame the server has to
  decode (0.25 to 0.7 s a frame alone, about 0.2 s with eight at once; nothing in between is cached). The
  runner now makes the popups ahead, hidden, one track after the other in the order of the tiles, once the
  screen's own images are there: about 2 s a track on felix, 27 s for a whole screen of 94 crops from a cold
  server; a popup hovered before its turn is made at once. The server keeps 1,024 rendered images instead
  of 256 (a screen with its popups is about 250). Not done: rendering the index's crops to disk when the
  index is built, which would also make the screen itself instant - it needs the track number drawn by the
  browser instead of into the image, so that a crop does not depend on where its track stands on a screen.
* **2026-11-22 - build people first: screens that gather one person's tracks.** The owner's decision: do
  this up front, to build the head as fast as possible, and because the people built are the corpus the
  recording's ReID model is fine-tuned on next. Felix had 290 linked tracks for an expected 20 to 30 people;
  a re-identification question joins at most one track, under half of them joined any (55 of 120), and it
  only looks 120 s back.
  *The screen* (`tasks/cluster.py`, ui `cluster`): the anchor - the largest group of tracks that is not
  finished, by head detections - and the `candidates` (8) tracks most similar to it by the recording's own
  model among those that can be the same person: never tracked at the same time as a track of the group
  (the fine-tune's rule: 5 common instants), not called different from it by a reviewer, and not left
  undecided for it in this pass. The reviewer rules tracks in or out and leaves the rest. Hovering a track
  (or V) opens a popover with up to 12 more of its crops over time; every crop on the screen can be flagged
  (someone else / two people in one pose / not a person / bad pose), which is how a track that holds a wrong
  detection is corrected where it is seen. Defaults, each an owner's or a recorded choice: **unmarked means
  unsure** - nothing is recorded, and the track is not offered to that person again in this pass; **what is
  ruled in joins at once** (in the generator's state; the labels change at the next round) and the next
  screen is about the same person, until a screen adds nothing - then the next person; **no engine round in
  between**: the server makes the next screen from the index and everything answered since
  (`GET .../cluster/next`), so a person is built in one sitting; **joins are at the level of linked tracks**: a cluster
  "same" is applied where tracks are linked, like a re-identification answer, never forced into the
  association; a join between tracks that are tracked at the same time, or that a "different" stands
  against, is held by the solver and asked about (`identity_conflict`, `answer_conflict`) - the generator
  does not make it either. Reopening a screen withdraws the screens made after it.
  *Who takes part* (`solve/cluster_index.py`, written next to the solution after every solve, or by
  `data-engine cluster-index`): a linked track with at least `min_crops` (4) crops that pass the fine-tune's
  gate on its grid; at most 24 are embedded, crops the store already holds first. Felix round 22: 196 of 290
  tracks, holding 865,644 of 867,694 head detections (99.8%); 3,795 crops, 718 of them cut anew; 2,409 of
  19,110 pairs of tracks coexist. Without a recording model there is no index and no screen. The embedder
  runs on the GPU when torch sees one and else on the CPU (about 3 crops per second on the day it was
  measured, with the machine busy: 20 minutes for felix where nothing is cached).
  *Decoys.* One track per screen that IS tracked at the same time as the anchor - the most similar one - is
  shown like a candidate. Cluster members never coexist, so a wrong join here cannot show up later as one
  person in two places: the decoy is the only running check of the reviewer's care. Ruled in, it is
  recorded as said (marked `decoy`, counted in the stored answer) and the solver holds the join. It is a
  signal, not a proof: of the 24 pairs of round-19 linked tracks that felix's round-20 answers call the same,
  7 are tracked at the same time (one person tracked twice).
  *Replay* (`experiments/cluster_build/REPORT.md`; the GPU was not available, so no model was trained for
  it and everything ran on the CPU). Golden, engine linked tracks cut into fragments of 20 to 120 s, the last
  300 s: 80 fragments of 14 people, 66 joins needed. An oracle reviewer, 8 candidates per screen, score
  `mean`: with fast-reid as it comes (no training: the lower bracket) 16 screens, 115 decisions, 65 of the
  66 joins, 98.9% of the detections gathered (4.1 joins per screen; 57% of the tracks offered are the
  person's); with the model fine-tuned on the first 300 s (it knows the people, not these moments: the upper
  bracket) 14 screens - one per person - 109 decisions, every join, 100% (4.7 joins per screen), and the
  decoy never scores above a track of the person (lower bracket: above 12% of them). Candidates per screen,
  upper bracket: 4 -> 22 screens, 71 decisions, 99.5%; 6 -> 16, 87, 100%; 8 -> 14, 109, 100%; 12 and 16 ->
  the same 14 screens with 160 and 203 decisions. Eight is where a person fits one screen.
  Felix, the workspace's model (trained on round 19) against the answers of round 20 it never saw: of the
  17 pairs called the same that are not tracked at the same time, the other track is among the first 8
  candidates of the larger one's first screen in 15 or 16, by any score (median place 3 to 5 of 114); of the
  69 called different, 3 are. The scores differ little: `mean` (cosine of the mean embeddings) is as good as the median or upper quartile of the crop pairs with a fine-tuned model and the cheapest; preferring pairs of one camera helps the untrained model (14 screens, 109 decisions, 100%) and not the fine-tuned one (15 screens). `mean` it is.
  *The corpus.* Nothing else is needed for the fine-tune to learn from the people built: after a round has
  applied the answers, a built person is one linked track (one class of `reid_finetune/sample.py`), every "out"
  is a reviewer's "different" (a known negative), and flagged crops are left out. Retrain with
  `data-engine reid-finetune DATASET` (a GPU job, explicit); the next solve's index then uses that model.
  *Not decided here:* whether a screen may show more than one decoy or none when the most similar coexisting
  track looks like the anchor (it would be among the first 8 on a third of felix's first screens - often
  the same person tracked twice); single-camera tracklets take no part (they have no linked track); the index is
  rebuilt by every solve, also the identity lap's.
* **2026-11-22 - answers that contradict each other are a question.** A "same" that a "different" stands
  against was held and listed (`answer_conflict`) with nothing to answer; the owner asked for a task. The
  solver reports the pair of tracks (the association and the linking step each, in both directions: 26
  entries on felix round 21). `solve/contradiction.py` names the two ANSWERS from the constraint rows -
  A, B: detections of the held "same"; C, D: detections of the standing "different"; A and C lie in one
  track, B and D in the other (a track: the linked track, or the component of a tracklet without one) - one pair of
  answers per pair of tracks, the oldest that is not explained: 26 entries -> 12 pairs of tracks, 10 asked.
  The question (`answer_conflict`, the decision screen with two captioned rows of images, one colour per
  track) offers the four statements of which one must be wrong: "A and B are different people" (the "same"
  was wrong), "C and D are the same person" (the "different" was wrong), "A and C are different people",
  "B and D are different people" (that track holds two people; both answers stand). Where both answers name
  the same detection of a track it is shown once and that track is not an option (5 of the 10).
  What is recorded: a person takes an answer back by a new, opposite constraint that supersedes the old one
  (kept, inactive, `superseded_by`; the new one carries `withdraws`). A withdrawn "different" often covers
  more detections than the screen showed (a flagged image against 46 others): what it said about those is
  recorded again (`carried_from`), so nothing a person said is dropped beyond what a person took back. "A
  track holds two people" adds a `different` inside that track and supersedes nothing; the pair is then
  *explained* and not asked again (2 of the 12 pairs on felix were explained by earlier answers), listed as
  held until the track is separated. Rules that stay: a "different" is never joined over and never dropped by
  the engine; the engine draws no conclusion from two answers that share a detection, it asks.
  In the head measure the question is a head question (a held join keeps both tracks open; both linked tracks
  count as unsettled: felix round 21, head detections in settled linked tracks 34.2% -> 31.2%), so it is shown
  among the head questions by its stake. It is asked in every phase with a budget of its own (20 per round,
  like operator decisions): taken from the round's head questions, none of felix's 10 was created, because
  the 135 head tasks of the round were already open. Severity: the detections of the
  smaller track (what the join would add).
* **2026-11-22 - an applied answer closes its question.** The answer-generalisation study found the same
  question asked again after its answer had been applied: 76 of 461 felix answers went to a subject that had
  been answered, 50 of them after an answer that decided the question (swap check 30, cross-view 12, pose
  ownership 8); the 26 repeated re-identifications follow "none of the four shown" or "unsure" and are how
  that question is meant to work. Causes, each reproduced on the round-19 state on a bench
  (`experiments/reasks`, nothing written to the workspace) and in a unit test:
  (1) *Swap check.* The question asks about one linked track, but a moment counted as confirmed by a person only
  with a "same" across it for both linked tracks, and never for an exchange of places: 14 crossings and 5
  exchanges answered "stays" were still open. Two tracks can only have exchanged people if neither kept its
  person, so one linked track that a person compared before and after the moment settles it.
  (2) *Cross-view.* A "same" between two groups of tracklets that share a camera for 1 to 8 frames was dropped
  by the association (40 tracklet pairs). The linking step joined the two tracks all the same, but a
  single-camera tracklet never carried a linked track and was listed as free again (12 questions). Such a tracklet
  now carries the linked track a person gave it (`identified`); where the shared frames show one pose - the
  detector reported the person twice while the single-camera tracker handed over - the association takes
  the tracklet into the track (new `association.double_detection`, the 5% measure of publication; 5 of the 33
  overlaps; on golden no two different people in one frame come within 10%).
  (3) *Pose ownership.* In every case that did not close, one of the two detections had no tracklet (it was
  attached by projection), and answers reached the solver through pairs of tracklets only. They now also act
  on the detections: "one person" merges the two tracks, "two people" closes the question, and a detection
  flagged "someone else" is not re-attached to that track (7 of the 11 violated flags).
  (4) *Triage.* An image flagged "someone else" came back as a triage of its own (4); the flag says it is a
  person.
  (5) *Closing answers* ("a real person seen by this camera only", "none of the tracked people", "nobody
  tracked before") were recognised by the representative detections of the tracklet or track; when a solve cuts
  the tracklets differently those change. A question is closed now also when its tracklet holds a judged
  detection, when a tracklet of its chain does, or when the track holds one near its start.
  Felix round 19, same Autofit evidence, code before -> after: answers that decided something and whose
  unknown is open all the same 40 -> 1 (a swap moment that grew beyond the detections compared); human
  constraints the solution does not honour 42 -> 13 of 690, none new - the 13 belong to answers that
  contradict each other, now listed (`answer_conflict`, 10; a new kind, no question yet); swap moments
  verified 61 -> 80 of 84 (unverified 18 -> 4, flagged 5 -> 0); linked tracks 231 -> 228 (two tracks of one
  person merged), detections in 3D tracks +245, person-frames with 3D -482 (0.13%: the merged tracks'
  frames count once). With the replayed Autofit tracks, which the next round will use: 26 -> 1 and 62 -> 14;
  with the 149 answers that wait applied as well: 38 -> 3 (two re-identifications whose reference lies in
  several tracks, one continuity answer), 98 -> 29 of 1,100, and open triage questions 223 -> 155: the replay
  cuts the tracklets differently, and an answered tracklet is now recognised by the judged detection it holds, not
  only by its representative detections (5). No constraint is violated that was honoured before, in any of
  the three comparisons.
  Golden bench unchanged (no human constraints there: coverage 97.0%, 60 wrongly grouped observations, 31
  linked tracks, 76 questions). After every solve `answer_check` counts both measures (solve.json, log, stage
  metrics and message). Not done: a question for `answer_conflict` (done since, see above); the double-detection rule for machine
  links (the first answer about one of two overlapping tracklets still frees the other, which is then asked).
* **2026-11-24 - new datasets are detected with RF-DETR 2XL at native resolution (+ ViTPose-H); a workspace keeps
  the detector of its detections; RF-DETR has its own score thresholds.** The owner, on the comparison below:
  "Let's officially switch detections over to rf-detr 2xl w/ native resolution and vitpose-h".
  *The model* (`experiments/rfdetr/RESULTS.md` section 11): RF-DETR 2XLarge (rfdetr-plus, PML 1.0 licence; the
  owner's use is personal, non-commercial experimentation) fine-tuned on curated v8's images decoded again at
  2048x1536 and cut to the centred 2040x1520 crop - no resize, no padding (padding shifted boxes by 1-3 px).
  Against YOLO retrained on the same images: felix windows, gaps of tracked people +9.9 points [+8.8, +11.0],
  people recovery had to go back for +5.2 [+3.8, +6.7], people already detected level; golden, people the store
  misses +5.3 [+1.5, +9.2], people it has +0.3; reviewed test recall 0.930 against 0.875. The same model
  fine-tuned at 1280x960 is no better than RF-DETR Large on real frames: the resolution of the fine-tune is what
  closes the gap. Cost: 14.2 ms a frame through TensorRT against 6.8 for YOLO (batch 8, fp16); the engine's
  worker runs it in PyTorch fp16 at about 20 frames a second (golden @refix: 52 minutes for 42,700 frames,
  boxes and ViTPose-H). Released as `C:\data_engine_data\_models\rfdetr\rfdetr-2xl-native-curated-v8-3492fe6f75d9`
  (`checkpoint.pth`, `manifest.json`); interpreter `C:\data_engine_data\_envs\rfdetr` (rfdetr 1.12.1,
  rfdetr-plus 1.3.0, torch 2.9.1+cu128).
  *A workspace keeps its detector* (`detector.py`, as `pose_model.py` for the pose model): the first detect run
  records workspace meta `detector`; a workspace with detections and no record is YOLO (felix, golden, every
  workspace before today); `models.detector` (now `rfdetr`) is the detector of datasets without detections. The
  RF-DETR path is two resumable workers (`detect_rfdetr_boxes.py`, the rfdetr interpreter; `detect_rfdetr_pose.py`,
  ViTPose in data_management's), written for the golden reference fix; their output shards are YOLO's, so every
  later stage reads them unchanged.
  *Recipe change - score thresholds* (`RECIPE["detector_scores"]["rfdetr"]`). Scores of two architectures are
  not on one scale; every gain above was measured at matched false positives. Each YOLO-scale threshold t is
  replaced by the RF-DETR score with as many false positives per validation image (129 reviewed images) as the
  production YOLO at t: post-filter floor 0.2 -> 0.392; BoT-SORT high / low / new 0.25 / 0.1 / 0.6 -> 0.428 /
  0.318 / 0.703; Autofit's tracker (its botsort_3d.yaml: 0.45 / 0.1 / 0.7) -> 0.595 / 0.318 / 0.788. At YOLO's
  own values RF-DETR makes 2.5 times the false positives (1.65 against 0.66 an image at 0.2) for 1.5% more people.
  They replace the policy's values in the tracklets stage (after the check that RECIPE equals
  `prelabel_policy.json`, which stays YOLO's) and Autofit's in the autofit stage; stage manifests record the
  values used. They enter a stage's input hash only for a workspace whose detector replaces them, so no YOLO
  workspace goes stale. The candidate floor of the raw store stays 0.15 (below every threshold). Golden @refix,
  detected with RF-DETR before this entry and tracked with the YOLO-scale values, is stale from tracklets on.
  *Not done*: a sweep of these thresholds on golden's tracks (they are matched on reviewed images, not tuned
  on the solve); a whole new dataset through the engine with them; the detector in the labelling recipe of
  cvat_labeling (still YOLO); TensorRT for the RF-DETR worker (2.1 times YOLO's time there; batch sizes other
  than 8 not measured).
* **2026-11-24 (later) - everything is RF-DETR; RF-DETR runs with the YOLO-scale thresholds; the detect workers
  decode on the GPU.** The owner: "remove the yolo fallback. everything is rf-detr. even new rounds in felix."
  The entry above is superseded where it says a workspace keeps YOLO: `detector.py` no longer chooses (no meta
  `detector`, no `models.detector`, no `yolo_onnx`); the detect stage runs only the RF-DETR workers. Felix is
  detected again with RF-DETR + ViTPose-H and its human work carried over by a one-time backfill (each YOLO
  detection a record refers to matched to the RF-DETR detection of the same frame by box overlap and keypoint
  agreement; constraints without a counterpart deactivated, never deleted; backup
  `C:\data_engine_data\_backups\felix_before_rfdetr_20261124`).
  *Thresholds reverted* (owner, on the comparison): `RECIPE["detector_scores"]` is empty, so the post-filter, BoT-SORT
  and Autofit keep their YOLO-scale values, and an empty section is no stage's input (`EMPTY_MEANS_ABSENT`).
  Golden @refix, same RF-DETR detections, scored against the golden reference, A = YOLO-scale, B = the values
  matched by false positives: without human answers B was better (29 against 53 linked tracks for 17 people, purity
  99.83 / 99.81%, cross-camera pair recall 92.8 / 89.4%, open unknowns 89 / 160, coverage 96.1 / 97.5%); with the
  reference's identities as answers B mixed people (purity 97.96 / 99.90%, recall 87.7 / 95.9%, wrong pairs 1,426 /
  201, answers not honoured 24 / 4); the floor alone (C) and the trackers alone (D) degraded too. The engine's path
  has answers, so A. Mechanism not found; one 10-minute recording; a finer sweep on golden and felix is open.
  *GPU decoding*: both RF-DETR workers decode with NVDEC (`video_gpu`, the CPU reader's own frames) and prepare
  frames on the GPU (RF-DETR: crop, BGR->RGB, scaling as a tensor into `predict`; ViTPose: the decoded frames are
  its sources, no upload); a reported damaged picture makes the stage read the rest on the CPU (exit code 3).
  Boxes identical to the CPU path on 480 felix frames (0.00 px). Felix boxes: 17.4 -> 28 frames a second (GPU busy
  55% -> 86%). Nsight: SMs 84% active but issue slots 18% used and Tensor Cores 21% active - unfused elementwise
  kernels (39% of kernel time) and sm80 kernels; TensorRT is the next step (14.2 ms a frame measured against about
  28 ms), not yet in the worker (its builder through the TensorRT Python API ran out of memory; ONNX Runtime's
  built it in 36 minutes with the GPU to itself).
* **2026-11-25 - Autofit's native tracker is checked by a test, not at every round.** The autofit stage used to
  run both trackers on 300 sync frames per direction and fall back to the Python one at any difference. On golden
  @refix (forward) 4 of 894,590 values differed: two detections at one frame swapped ids 4 and 15, a near-tie in the
  matching cost resolved the other way, and the whole pass ran in Python (the warning blamed stale weights). The
  stage now uses the native tracker wherever it is built (`RECIPE["autofit_replay"]["native"] = False` holds it
  back). Parity is Autofit's own test suite (`native/tests`: recorded Python runs replayed through the native
  tracker, and the network against the exported weights with `AUTOFIT_NATIVE_RAYNET_WEIGHTS`), run where the
  tracker changes.
* **2026-11-25 - continuity questions asked from a page; Build people replaces "Who came back?"; a pose gate.**
  *Asked at once* (`tasks/continuity.py`): a crop marked "not this person" on a person's page whose single-camera
  raw tracklet keeps 5 or more detections in the person within 15 s opens "one person all the way?" on that
  stretch when the marks are recorded, not at the next round (taking crops out says nothing about their
  neighbours; a suspected inconsistency resting on them stayed listed). A suspected inconsistency (clash, answer
  that looks wrong, join held at the same time) whose two groups share a raw tracklet offers "a tracklet here holds
  two people": it opens the same question around each change from one group to the other and records nothing
  itself; the item is not listed while the question waits. Such a task carries `asked_live`, which keeps it open
  while no unknown of the solve names it; taking the review back withdraws it. *Build people replaces "Who came
  back?"* (`RECIPE["cluster"]["replaces_reidentify"]`): where a Build-people index exists, a track start inside the
  room (`identity_link`) is not asked and open `reidentify` tasks are withdrawn; its candidates ignored what Build
  people knows, and a start nobody could have reached had none. It no longer keeps a person from complete
  (`tasks/done.py`); the undecided tracks do. The operator decision about short tracks is still asked. *Pose gate*
  (`RECIPE["tracklets"]["min_pose_joints"] = 2`): a detection needs 2 joints at peak >= .3 to be tracked; felix had
  798 tracked with at most one, mostly equipment (24 sampled: 18 the orange ring/plate stack or the rings, the rest
  a hand or a foot). The 2-3 band is about half people mostly hidden and stays. It changes the tracklets stage's
  inputs: each workspace re-runs from tracking at its next round.
* **2026-11-25 - a cross-camera match can be answered with several candidates.** Its candidates are tracked at
  the same instant, which is not two people (2026-11-23: only seen apart is). A candidate group can hold a wrong
  image; once it is taken out, the group can show the same person as another candidate. Single choice forced a
  false "different", and with the wrong image not a person (flag "not a person") there was no correct answer at
  all. "Same" to several records `same` between the reference and each. Open tasks built before say single choice;
  their type decides (`validate.SEVERAL_SAME`, the runner). A question with one candidate already known to be the
  reference's person is still settled by the live state: it is not kept open for the others.
* **2026-11-25 - one detect pass through TensorRT; the face-fixed ViTPose-H; triangulation in worker processes.**
  *One pass*: with `models.rfdetr.onnx` set (an ONNX export of the release, batch 8 at 1520x2040), the detect stage
  runs `workers/detect_rfdetr_trt.py`: NVDEC decodes each frame once, RF-DETR runs through ONNX Runtime's TensorRT
  execution provider (fp16, IO binding to torch tensors, engine cached beside the export), its postprocess is
  reproduced on the GPU (per-class sigmoid, top 300, scores above the floor, crop offset back to native pixels), and
  ViTPose-H refines the same GPU frames. Frames whose box shards already exist are only re-posed; the shard format
  is the two-phase workers', so either path resumes the other. Without the export the two phases run as before.
  Measured on felix 12-23: 42.9 frames a second for boxes + pose (about 20 before: 29 boxes, then 65 pose), 68 for
  RF-DETR alone; pose only 58-65 on felix (about 8-9 people a frame, about 635 crops a second against the refiner's
  ceiling of about 700). The rest of the time is inside the refiner's 8-source call (`data_management`, not changed).
  Keypoints agree with the two-phase path within ViTPose's own run-to-run fp16 noise (about 1.4% of joints over
  5 px, mostly occluded ones, also between two runs on identical boxes).
  *Face-fixed pose model* (owner approved): `models.vitpose_onnx` is
  `vitpose-plus-huge-curated-v8-face-5efe68ec51d7`; the first ViTPose-H release left the head joints unsupervised
  (felix 12-22: median head y 1.04 of the box height, 75% of head joints outside the box). After the re-pose: 0.13,
  about 6% (felix), 0.14, about 5% (12-22). All three felix workspaces were re-posed (`--force detect`, the boxes
  reused, so detection keys are unchanged); their headless shards are kept in
  `C:\data_engine_data\_backups\before_face_repose_20261125`. Felix after the re-pose (r025 against r024): answers
  still open 1 / 1, left open 8 / 8, human constraints not honoured 44 / 25 of about 1,860 (30 newly split "same"
  answers, 11 now honoured).
  *Triangulation in worker processes*: `triangulate_labels` was about two thirds of a cold solve. Joints are
  triangulated independently, so blocks of 2,000 labels run in a process pool (NumPy's small batched operations
  hold the GIL; threads did not help); the result is identical to a serial run (tested). Blocks travel through a
  pipe, so they are small and few are in flight: 20,000-label blocks, up to 32 in flight, exhausted Windows pipe
  resources (`WinError 1450`) and hung the golden solve. A failed or stuck pool (600 s per block) is abandoned and
  the rest runs serially. 252 -> 88 s per call on felix 12-22 (measured with 20,000-label blocks); felix's solve
  stage 19 minutes after the re-pose.
* **2026-11-25 - a Build people flag asks about its track at once; "one person or two?" asked once per pair.**
  *Build people flags* (`continuity.after_screen`): a crop flagged out of its group on a Build
  people screen raises the same continuity question as a crop marked on a person's page (`around_marked`, its
  thresholds), with that group's linked tracks as the person (the person so far, or the candidate's tracks), when
  the screen is answered - before, the flag only hid the crop on later screens and waited for the round. Every
  flag that takes a crop out asks, "mixed" and "unsure" too (owner: they are where the tracker most often changes
  person); a bad pose alone does not. `asked_live` names the screen;
  answering the screen again withdraws the questions it no longer asks, reopening it withdraws them all. A screen of
  an older index asks nothing. *Next (owner, 2026-11-25)*: once a strip is answered "break", try to associate the
  cut-off piece by machine first, and ask a cross-camera question only when every option conflicts or is ambiguous.
  *"One person or two?" once* (`solve.ownership_order`): the subject took the two poses in the order the pair was
  reached, so the same pair reached the other way round was a second question with A and B flipped (golden @refix:
  tasks 319/320, 346/347). The poses are now in key order, and the refused-merge path skips a pair a held answer
  already asks about.
