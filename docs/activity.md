# Activity labelling

Planned. Nothing on this page is built; state per item is in the root README [roadmap](../README.md#roadmap).

How de2 will label what each person is doing over time: which exercise, where each rep begins and ends, its phases,
side and quality. Back to the [root README](../README.md). The labelling guide labelers work from is
[labelling_guide.md](labelling_guide.md). Every rule in [AGENTS.md](../AGENTS.md) applies unchanged; this page says how
activity labels fit them.

## Scope and what is owned elsewhere

| Part | Owner |
|---|---|
| The taxonomy (`gym_v1`: squat, deadlift, bench press, overhead press, push press, clean, hang clean, row, pull-up, curl), its phase templates by family, fallback groups, reserved ids and versioning | data_management |
| The published label type `exercise_activity` (data file `activity.json`), its validator, the states and what each means for training, and the rule that derives sets | data_management: [activity_recognition.md](../../data_management/docs/activity_recognition.md) in that repository. The schema is not repeated here |
| The model that predicts activity (a joint task on the per-track token) | unified_perception |
| Statements, labelling tools, the [labelling guide](labelling_guide.md), prelabel ingest, publishing | de2 (this page) |

**States.** At any instant, for one identity, exactly one of:

- **a named exercise**: inside a rep (or hold) of a class of the taxonomy, or of a fallback group (`overhead_press_any`,
  `clean_any`: members share one phase family, so phases are still labelled);
- **other exercise**: exercise the person asserted is not one of the taxonomy's classes. It is a negative for every class
  of the taxonomy it was labelled under;
- **exercise, class not seen** (`any_exercise`): exercise, but the labeler could not see which. A reserved group (all
  classes plus other), the one group whose members do not share a family, so it carries no phases;
- **not exercising**: rest, walking, loading plates, unracking, setup. It exists only inside a reviewed span, where it is
  everything not labelled otherwise;
- **masked**: not reviewed, or the labeler could not tell whether the person was exercising. Not a class: excluded
  from training and metrics, and never published as a label.

There is no transition class and no unknown class. **Class is per rep**, not per set: a clean followed by hang cleans,
or strict presses turning into push presses, happen within one bout.

**Sets are derived**, never labelled, stored or published by de2. Where de2 needs sets (the blind QA report), it
derives them with data_management's shared rule, reimplemented against the parameters and test vectors in the taxonomy
file.

## Statements

Five planned evidence kinds in the `evidence` table. Each is a human statement made through the one edit path
(`edits.py`: `edit/preview`, `edit/commit`, `edit/undo`; [the edit path](../src/de2/README.md#what-a-person-can-say-and-the-one-edit-path)):
source human, append-only; a later human statement over the same time of the same identity, in the same layer
([blind QA](#blind-qa)), supersedes the earlier one (the preview lists it and needs an accept, as for any override);
undo is exact. There is no free-text field in any of them.

| Kind | Content | Meaning |
|---|---|---|
| `activity_rep` | range; class (a class id, a fallback group id, `any_exercise` or `other`, with the taxonomy version); side (`left`, `right`, `both`, or null = not visible; on every class); quality (`complete`, `partial`, `failed`); phases (ordered list of phase name and range), each only where the person acted on it | One rep. Phases exist only for a class or a fallback group, never under `any_exercise` or `other`, and come from the family's template; pauses are optional; a partial rep records only the phases present (negatives only = eccentric without concentric). Failed reps count and carry the flag. The row holds a phase only where the person edited that boundary or confirmed it while it was shown; the other phases stay machine proposals ([publishing](#publishing)). Provenance is therefore per phase |
| `activity_hold` | range; class | An isometric hold, reported by duration. No `gym_v1` class uses it |
| `activity_exercise` (working name) | range; class (`other` or `any_exercise`) | Exercise time whose reps were not marked: other exercise, or exercise of a class not seen. It means "reps were not marked", never "no reps happened" (published as an exercise span with `reps_marked: false`) |
| `activity_reviewed` | range | Within it, for this identity, every rep, hold and exercise span was labelled, so the rest is not exercising |
| `activity_cant_tell` | range | The labeler could not tell whether the person was exercising. de2 only, never published: the export cuts it out of reviewed spans, so it reaches the store as masked time. It goes to a review queue for the admin; the admin's later statement over that time supersedes it through the ordinary path |

One kind serves both kinds of exercise span, as one published primitive does: other exercise and exercise of a class
not seen differ only in their class.

**No reps inside other-exercise time in v1** (Ian, 2026-12-04): other exercise is labelled only as an
`activity_exercise` span, so counting of unlisted exercises is neither trained nor measured in v1. The `activity_rep`
kind and the published type keep class `other` on a rep for a later version.

**Explosive phases.** The explosive family (push press, clean, hang clean) has two phases in `gym_v1`, `lift` (rep
start to the catch or lockout) and `finish` (to the weight starting down or being dropped; may be empty), so the
labeler places one mark per rep; the visible events are defined in the
[guide](labelling_guide.md#explosive-reps-the-catch-or-lockout-mark). They were worked back from what a lifter or
coach needs (count and made or missed, lift time, touch-and-go versus reset), because the finer events last 2 to 3
frames at 10 fps. A later taxonomy may split `lift` (load, drive, pull-under) and `finish` (recover, return); labels
made under `gym_v1` stay valid at the coarse level (phase tree in data_management's taxonomy).

### Anchoring

Activity statements follow the pattern `src/de2/interest.py` already uses for of-interest statements: a statement is
anchored on detection ids, the only durable keys, never on an identity number, a tracklet number or a scene index.

- `seen`: the detections the person was shown (the cameras of the clip they watched).
- Every boundary (range start and end, every phase boundary the row holds) is stored as detection ids of that identity
  at that instant, one per camera that sees the person where available, so a retired or re-timed detection has
  fallbacks.
- Cached instants and identity numbers are stored for audit only and are never read back as the anchor.

At read time a planned module `src/de2/activity.py` resolves each statement to the identity that holds its detections
now, and each boundary to its detections' current scene index. A statement therefore survives merges, renumbering and a
new alignment generation.

| Event | What happens to activity statements |
|---|---|
| Two identities merged | Both keep their statements. Overlapping exclusive statements (two reps, or a rep and an exercise span, over the same time) become a conflict shown to the person; never resolved by the machine |
| A split separates a statement's detections | The statement is flagged `disagree` and asked again; the machine never picks a side. (Unlike an of-interest statement, which each part holding a seen detection keeps: a rep cannot belong to two people) |
| Re-alignment | Instants follow the detections; the statement is unchanged |
| A detection replaced by a better one | It inherits the id; the statement is unchanged |
| A boundary detection retired | The fallback detection of another camera is used; with none left, the statement is flagged |
| Undo | Exact: the statement and everything it superseded return to their state before |
| Identity not of interest | Statements are kept; they are not published |

A label needs no 3D position: a boundary may sit at any instant where the identity has a detection in any camera. When
the person is not detected at the instant wanted, the boundary snaps to the nearest instant with a detection, and the
rep carries no flag for it.

### Invariants

Enforced by a planned `activity.verify` and by tests, per layer:

- Reps, holds and exercise spans of one identity do not overlap each other: an exercise span covers only exercise time
  without marked reps.
- No rep, hold or exercise span overlaps a cant-tell statement, and each lies entirely inside one reviewed span or
  outside all of them, so none crosses a reviewed span's edge after the export's cuts.
- A cant-tell statement may lie inside a reviewed span (the export cuts the span around it). Reviewed spans of one
  identity do not overlap each other.
- The phases a row holds lie inside their rep, in template order, without overlap, with names valid for the class
  family; a rep of class `any_exercise` or `other` holds none.
- Every boundary detection belongs to the resolved identity.

### Side effects to decide at build time

- Evidence rows move `reconcile.fingerprint` (it hashes every row). Activity kinds are excluded from it, because they
  change no grouping.
- Evidence rows move the publish draft basis (`publish.basis_now`: `evidence_last_id`). Activity rows must not make an
  identities draft stale, and blind QA rows must not make any draft stale, so the basis's evidence position ignores
  activity kinds. Activity gets its own **activity fingerprint** in the basis, as interest has: a hash of the
  primary-layer activity statements only. The basis also names the prelabel producer and version (and the file's
  digest) whose machine phases the export would join; a change in any of them makes the draft stale.

### Machine prelabels are not statements

Prelabels are never stored in `evidence`, are never evidence, are never evaluation data, and never become a human label
without a person having seen the clip. Only what a person asserted is a human statement; a pre-filled value is not
([binding rules](../AGENTS.md#binding-rules)). The one place machine output reaches a publication is the machine phases
joined onto human reps at export, under the producer's machine provenance; consumers turn their loss off or down-weight
it.

## Prelabels and ingest

There is no skeleton teacher network in v1. Producers, in order:

| Producer | Runs | Use |
|---|---|---|
| Kinematic module `src/de2/activity_kin.py` | In de2, CPU, reads `Geometry.positions` | For the first labels: a finder of repetitive motion, and turning-point phase proposals on cyclic lifts only. Its class guess is not used (right in 6 of 38 checked bouts, [census](#kinematic-census-m0)): the person chooses the class |
| unified_perception's Stage A model, trained on the first human labels (M4) | Outside de2, under `gpuq` | The prelabeler from then on: rep proposals, class scores, phases, side; ingested |

**Hand-over format.** One format for every producer: an `exercise_activity`-shaped JSON with machine provenance and
per-rep class scores, made against a pinned identities set (and through it its frame_alignment). A planned command
`python -m de2 activity-ingest DATASET FILE` maps each (identity, aligned index) to detection ids and writes the result
into the recording's prelabel store, keyed by detection ids like statements. It refuses a file pinned to sets other than
those the recording published. The kinematic module writes the same store directly. Any GPU producer runs under `gpuq`;
the web application needs no GPU. Local models only.

**Prelabel store.** Prelabel files live per producer and version under the recording's `prelabels/activity/<producer>@<version>/`,
part of the recording's state and its backups, not under `cache/`: machine phases from them can be joined into a
publication, so they are not a rebuildable cache. A file is immutable once written; a new run is a new version. The
files a publication used are named, with their digest, in its draft basis and kept with the draft.

Prelabels order the work and pre-fill proposals in the tool. Pre-filled values the person did not act on are not
recorded as human.

## Labelling tools

Planned. Building needs the owner's approval of a mock-up and of a state × event table in the style of
[REDESIGN 12.7](REDESIGN.md) first. Strings in English and Spanish; keys through the single key map
([keys](../src/de2/web/README.md#keys)); checked on screen at 1400×900 and 1280×720.

**Clip cache.** The application has no video playback today; frames are decoded on demand from video
(`web/images.py`). A CPU job prerenders low-height JPEG frame sequences per identity and camera under `cache/clips/`
from the same image path. Proposed targets, in the spirit of [acceptance](design.md#acceptance): a clip starts in under
300 ms from the cache, scrubbing answers in under 100 ms.

**Timeline editor** (planned `static/tools/activity.js`, on the Person page):

- One lane for the identity: rep ticks, phase colouring, exercise spans, reviewed spans, cant-tell.
- A looping clip player at the native 10 fps, slower and faster.
- A camera picker. The best view is proposed: the camera where the identity's box is largest and its keypoints most
  confident at that time. The person can switch; the statement records the cameras shown, as `seen`.
- The skeleton overlay of `crop.js`.
- Boundaries dragged, or set by key on the current frame, snapping to instants where the identity has a detection.
- Each phase boundary is shown as machine or human. Acting on one boundary (moving it, or confirming it while shown)
  makes only that boundary human; the others stay machine proposals.
- Class, side and quality from the closed vocabulary only: the classes, the fallback groups, side with "not visible".
- Three distinct buttons that are never merged: **Other exercise** (`activity_exercise`, class `other`), **Exercise,
  can't see which** (`activity_exercise`, class `any_exercise`) and **Can't tell whether exercising**
  (`activity_cant_tell`). On a rep, Exercise, can't see which sets the rep's class instead; in v1 a rep cannot take
  Other exercise.
- The labelling guide entry for the selected class shown beside the clip.

**Prompts** (planned sibling queue module `src/de2/activity_questions.py`; not in `questions.py`, which the `warm` stage
fingerprints):

| Prompt | Shows | Answers |
|---|---|---|
| Confirm a proposed rep run | The clip | Yes, with a class · other exercise · exercise, can't see which · not exercise · can't tell whether exercising |
| Fix boundaries or phases | The timeline editor on the rep | Drag or key, then confirm |
| Sweep | Unreviewed time of an identity | Ends with a reviewed span |
| Conflict | Two statements in conflict after a merge or split | Which holds; the other is superseded |
| Can't tell (admin only) | The cant-tell statements of a recording | The admin's statement supersedes it, or it stays masked |

Activity work on an identity opens only when the identity is of interest and a person has said its identity work is
finished: the machine never says a person is done ([what is left](../src/de2/README.md#what-is-left-for-a-person)), and
a human statement that it is done is not designed yet (open decision). A mixed identity corrupts activity labels, while
a fragmented one only splits them.

### Blind QA

A blind re-label of a random sample of reviewed spans, made without seeing the first labels.

- **A separate layer.** QA statements are ordinary append-only human evidence rows with a layer mark. Resolve, export
  and the override logic read one layer and ignore the others, so a QA row never supersedes, conflicts with or changes
  a primary label.
- **Hidden.** Each labeler sees only their own layer, on the Log page and in the timeline.
- **Not a publish change.** QA rows do not make a publish draft stale (the basis's activity fingerprint covers the
  primary layer only).
- **Report**, per class: rep count exact and within one, class agreement, boundary difference in instants, phase
  agreement, with sets derived by the shared rule. Disagreements are listed for the owner. Proposed initiative
  checkpoint, not signed off: the blind re-count is exact on at least 90% of sets.
- **Who.** The admin or a manager can do it today. A second labeler on the same recording needs a change to
  one-labeler-per-recording ([accounts](../src/de2/web/README.md#accounts-and-signing-in)). Staffing is decided at M2.
- **In the store.** QA results may be published only as a set with purpose `qa_relabel`, never as ground truth.

**Accounts.** Otherwise the roles of [accounts and signing in](../src/de2/web/README.md#accounts-and-signing-in) apply as
they are: a labeler labels only the one recording given to them, a manager may label any recording, the admin
everything (including the cant-tell queue).

## Publishing

Activity labels publish as data_management's type `exercise_activity` (its schema and checks are in data_management's
[activity_recognition.md](../../data_management/docs/activity_recognition.md)). The type lands in data_management first;
de2 does not modify data_management. Two paths, both with a person's confirmation ([publishing](publishing.md)):

- **Add-on to an existing publication.** `D.exercise_activity.T_a<N>` beside publication tag T. Allowed only when a
  draft built now has set files byte-identical to T's published `identities`, `frame_alignment`, `three_d_tracks` and
  `two_d_tracklets`; the four are recorded as dependencies with their digests. This needs a one-kind publish path with
  its own confirmation screen and basis (a planned change in `publish.py` and on the Publish page; today
  `confirm_publish` publishes every kind in `KINDS` order).
- **Otherwise a full new version** of all sets (`next_tag`), with `exercise_activity` among them.

What is exported:

- **Whole recording, people of interest only.** Per identity: reps, holds, exercise spans (always `reps_marked: false`)
  and reviewed spans, in the form the type defines, from the primary layer. No sets.
- **Human statements only, plus machine phases.** A human rep's phases are the ones the person acted on, joined at
  export with the remaining phases of the prelabel file named in the basis, under that producer's machine provenance.
  When the person moved the rep's ends so the machine phases no longer tile it, they are clipped within a small
  tolerance, otherwise omitted. Machine phases are never evaluation data.
- **Can't tell is not published.** The type has no masked item: masked time is everything outside the reviewed spans
  that carries no label. The export cuts reviewed spans around each cant-tell statement.
- **One taxonomy version per set.** The export refuses statements of mixed taxonomy versions.
- **Join key.** Activity item → `identity_id` in the pinned identities set → that row's `track_id` → `three_d_tracks`.
  `track_id` is nullable: de2 writes it equal to the identity id when the identity has a measured 3D position
  (`publish.py`, `_identities_payload`), and consumers must not assume the equality. The 2D route goes through the
  row's members `(camera, tracklet_id, frame_range)` to `two_d_tracklets`.

**felix 12-23** is test-only for every unified_perception training. Before its activity labels can be published it
needs identity review finished, the recalibration roadmap item and a first publication.

## Kinematic census (M0)

Run on 2026-12-03 with the dormant kinematic prelabeler `src/de2/activity_kin.py` over scratch copies of the three
recordings (CPU, about 15 s per recording hour). Files: `C:\data_engine_data\_activity_census\2026-12-03\`
(`census.csv`, `summary.md`, the spot-check sample, judgements and 38 contact sheets).

**Method.** Per identity with at least 300 clear detections and 30 s of measured 3D root, the module reads
`Geometry.positions`, splits on joint gaps over 1 s, and derives eight signals (hip and shoulder height; knee, hip and
elbow angle; wrist height against the shoulders; wrist spread; torso incline). A 12 s window counts when the root stays
in place and one signal repeats with a period of 1 to 8 s; windows join into bouts, reps come from a cycle counter (at
least 3), and posture rules guess the class. The thresholds (`config.ACTIVITY_KIN_*`) are first guesses, not measured.

**The class guesses are not usable as counts per class.** In a by-eye check of 38 sampled bouts (fixed seed, at least
3 per class where that many existed) the class guess was right in 6, wrong in 23 and could not be judged in 9 (the
person was hidden by racks). 22 of the 38 were exercise of some kind, 8 were not, 8 could not be told. Read the table
as an upper bound on repetitive motion in place, not as reps per class. The numbers are small and are not extrapolated.

| Recording | Eligible identities (all of interest) | Person-minutes with 3D | Instants with an unmeasured body joint |
|---|---|---|---|
| golden @refix | 15 | 137.6 | 18.4% |
| felix 12-23 | 33 | 726.9 | 16.5% |
| felix 12-22 (machine grouping only) | 99 | 666.6 | 15.9% |

Candidate bouts with at least 3 reps: bouts / reps / person-minutes.

| Guess | golden | felix 12-23 | felix 12-22 | Total | Spot-check: class right / wrong / can't judge |
|---|---|---|---|---|---|
| squat | 0 | 8 / 37 / 2.5 | 33 / 330 / 25.9 | 41 / 367 / 28.4 | 1 / 2 / 0 |
| deadlift | 1 / 14 / 0.5 | 23 / 203 / 9.5 | 2 / 11 / 0.8 | 26 / 228 / 10.9 | 1 / 1 / 1 |
| bench press | 2 / 24 / 1.2 | 41 / 569 / 23.3 | 6 / 64 / 6.9 | 49 / 657 / 31.4 | 2 / 3 / 1 |
| overhead press | 0 | 1 / 3 / 0.3 | 3 / 17 / 0.9 | 4 / 20 / 1.2 | 0 / 3 / 0 |
| push press | 6 / 63 / 4.0 | 21 / 118 / 8.1 | 6 / 30 / 2.9 | 33 / 211 / 15.0 | 0 / 2 / 1 |
| clean | 13 / 149 / 8.0 | 6 / 61 / 5.3 | 4 / 30 / 4.9 | 23 / 240 / 18.2 | 0 / 2 / 1 |
| hang clean | 6 / 53 / 1.7 | 0 | 4 / 57 / 3.7 | 10 / 110 / 5.5 | 0 / 2 / 1 |
| row | 0 | 0 | 1 / 5 / 1.1 | 1 / 5 / 1.1 | 0 / 1 / 0 |
| pull-up | 0 | 1 / 3 / 0.1 | 0 | 1 / 3 / 0.1 | 0 / 1 / 0 |
| curl | 2 / 10 / 1.4 | 99 / 600 / 38.8 | 40 / 269 / 23.9 | 141 / 879 / 64.1 | 0 / 5 / 1 |
| fits no class | 35 / 354 / 18.6 | 69 / 444 / 30.7 | 64 / 484 / 37.1 | 168 / 1282 / 86.3 | 2 / 1 / 3 |

**What the sampled bouts really were.** Right: a barbell front squat, two dumbbell bench presses, a deadlift-like
hinge, push-ups and a band hinge (both correctly "fits no class"). Wrong: rowing machine (4, guessed squat, row, curl),
air bike (1 or 2, guessed curl), box step-ups, barbell hip thrust, kettlebell swing, pull-ups on rings, inverted row, a
barbell deadlift guessed clean, barbell cleans guessed "fits no class". Not exercise: floor stretching (2), loading
plates, standing and talking (4), lying down.

**What it supports.** Seen by eye among 38 bouts: squat, bench press, deadlift, clean and pull-up variants are present;
overhead press, push press, hang clean, row and curl were not seen. Movements outside the ten that look frequent:
rowing machine, air bike, kettlebell swing, box step-up, push-up, hip thrust, inverted row, mobility work. Recall was
not measured. golden's bouts come mostly from one class workout and are correlated; felix 12-22 identities may be
fragmented or mixed. The census neither confirms nor rejects the ten classes: the class list is to be confirmed by the
by-eye survey below.

### By-eye survey

Run 2026-12-04 on the 497 census bouts with 3 or more reps and 60 random 20-second windows of eligible identities
outside any candidate bout (20 per recording). Each was shown as a contact sheet (up to three cameras, 8 moments, no
kinematic guess) to two independent surveyors (Opus agents) with the closed list of the guide; a third looked at
every disagreement. Files: `C:\data_engine_data\_activity_census\2026-12-04-survey\` (`survey_results.csv` per
bout and window, `results_summary.txt`). The owner's blind check of 40 sheets (`ian_sample\`) is not yet done, so
these counts rest on agents only.

- **Agreement** of the two surveyors: 82.6% raw, Cohen's kappa 0.79 (bouts 80.7%, 0.77; windows 98.3%, 0.96);
  on exercising or not, 92.6%, kappa 0.83. Of the 97 disagreements the third surveyor sided with one of the two in
  75; 22 bouts stay unresolved.
- **Bouts** (497): not exercising 117, cardio machine 114, other exercise 43, deadlift 41, bench press 39, squat 36,
  exercise of a class not seen 14, row 10, hold 9, clean or hang clean (start not seen) 7, kettlebell swing 7,
  hang clean 6, kipping pull-up 5, pull-up 4, hip thrust 3, box jump 3, and 2 or fewer each of overhead press,
  push press, strict or push press (legs not seen), snatch, push-up, lunge, box step-up, sit-up, wall ball; can't
  tell 1; unresolved 22. So 140 bouts (28%) are one of the ten classes, and a periodic bout is not exercise almost
  one time in four.
- **Of the ten classes**: squat, deadlift, bench press, row, hang clean, pull-up, overhead press and push press are
  present; no bout was settled as clean (7 are clean or hang clean) or curl. Squat is only in felix 12-22 (36);
  deadlift (33 of 41) and bench press (36 of 39) are almost all in felix 12-23, the test-only recording; golden has
  7 deadlift, 6 hang clean, 3 row, 2 bench press, 2 overhead press, 2 push press.
- **Random windows** (60): not exercising 43, cardio machine 13, and one each of bench press, other exercise (a
  mobility drill), exercise of a class not seen, can't tell. The kinematic finder therefore misses steady cardio
  machine work and little else: 1 window in 60 held a listed exercise it did not propose.
- **Kinematic class guess** against the settled label, on the 140 bouts settled as one of the ten: right in 93.

## Known issues

- None yet: nothing is built.

## Open questions

Owner: Ian unless stated.

- Who staffs blind QA (decided at M2).
- Which movements `gym_v1` recognises beyond the ten classes: the movements listed in
  [section 7 of the labelling guide](labelling_guide.md#7-open-questions-for-the-owner).

### Extending golden to the full recording

Tied to the roadmap item "Self-contained recordings"; not settled, the owner decides.

- **Now.** The golden workspace is an imported 10-minute recording: 6,100 frames per camera of a 44-minute dataset.
  Extending it means a new pipeline recording of the same dataset.
- **Cost (estimates, not measured).** Detect about 2 h 15 min on the 4090 at 12 GB through `gpuq` (about 185,000
  frames at `DETECT_FRAMES_PER_MINUTE` 1500, plus the 10-minute allowance); reid-finetune about 60 min at 8 GB; embed
  about 60 min at 6 GB; the CPU stages are untimed at this length; two admin gates (calibration, alignment); roughly
  5 to 10 hours of identity review for the extra 34 minutes (scaled from about 1,070 human statements for the first 10).
- **The problem.** The existing human statements are keyed by detection ids of the imported store. A new recording has
  new ids unless its first 6,100 frames per camera adopt the old detection store byte-identically. Otherwise the first
  10 minutes are reviewed again, or the statements are ported by matching boxes (new code).
