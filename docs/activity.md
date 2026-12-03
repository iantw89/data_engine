# Activity labelling

Planned. Nothing on this page is built; state per item is in the root README [roadmap](../README.md#roadmap).

How de2 will label what each person is doing over time: which exercise, where each rep begins and ends, its phases,
side and quality. Back to the [root README](../README.md). The labelling guide labelers work from is
[labelling_guide.md](labelling_guide.md). Every rule in [AGENTS.md](../AGENTS.md) applies unchanged; this page says how
activity labels fit them.

## Scope and what is owned elsewhere

| Part | Owner |
|---|---|
| The taxonomy (`gym_v1`: squat, deadlift, bench press, overhead press, push press, clean, hang clean, row, pull-up, curl), its phase templates by family, coarse fallback groups and versioning | data_management |
| The published label type `exercise_activity` (data file `activity.json`), its validator and the rule that derives sets | data_management: [activity_recognition.md](../../data_management/docs/activity_recognition.md) in that repository. The schema is not repeated here |
| The model that predicts activity (a joint task on the per-track token) | unified_perception |
| Statements, labelling tools, the [labelling guide](labelling_guide.md), prelabel ingest, publishing | de2 (this page) |

Phase templates by family, as agreed (the taxonomy holds the authoritative copy):

| Family | Phases in order | Classes |
|---|---|---|
| Cyclic, lowering first | eccentric, bottom pause, concentric, top pause | squat, bench press |
| Cyclic, lifting first | concentric, top pause, eccentric, bottom pause | deadlift, overhead press, row, pull-up, curl |
| Explosive | load, drive, receive, recover, return | clean, hang clean, push press |
| Isometric | hold | none in `gym_v1` |

**States.** At any instant, for one identity, exactly one of:

- **a named exercise**: inside a rep (or hold) of a class of the taxonomy;
- **other exercise**: a person saw exercise that is not in the taxonomy;
- **not exercising**: rest, walking, loading plates, unracking, setup. It exists only inside a reviewed span, where it is
  everything not labelled otherwise;
- **masked**: not reviewed, or the labeler could not tell. Not a class: excluded from training and metrics.

There is no transition class and no unknown class. **Class is per rep**, not per set: a clean followed by hang cleans,
or strict presses turning into push presses, happen within one bout. **Sets are derived** from reps, not labelled
(recommended, [open question](#open-questions)).

## Statements

Five planned evidence kinds in the `evidence` table. Each is a human statement made through the one edit path
(`edits.py`: `edit/preview`, `edit/commit`, `edit/undo`; [the edit path](../src/de2/README.md#what-a-person-can-say-and-the-one-edit-path)):
source human, append-only; a later human statement over the same time of the same identity supersedes the earlier one
(the preview lists it and needs an accept, as for any override); undo is exact. There
is no free-text field in any of them.

| Kind | Content | Meaning |
|---|---|---|
| `activity_rep` | range; class (taxonomy key and taxonomy version); side (`left`, `right`, `both`); quality (`complete`, `partial`, `failed`); phases (ordered list of phase name and range) | One rep. The class may be a coarse fallback from the closed vocabulary ("overhead press of some kind"); fallback groups are defined in the taxonomy. Phases come from the class family's template; pauses are optional and may have zero length; a partial rep records only the phases present (negatives only = eccentric without concentric). Failed reps count and carry the flag |
| `activity_hold` | range; class | An isometric hold, reported by duration. No `gym_v1` class uses it |
| `activity_other` | range | Other exercise. No name |
| `activity_reviewed` | range | Within it, for this identity, every rep, hold and other exercise was labelled, so the rest is not exercising |
| `activity_cant_tell` | range | The labeler could not judge: masked, and queued for the owner (admin) |

### Anchoring

Activity statements follow the pattern `src/de2/interest.py` already uses for of-interest statements: a statement is
anchored on detection ids, the only durable keys, never on an identity number, a tracklet number or a scene index.

- `seen`: the detections the person was shown (the cameras of the clip they watched).
- Every boundary (range start and end, every phase boundary) is stored as detection ids of that identity at that
  instant, one per camera that sees the person where available, so a retired or re-timed detection has fallbacks.
- Cached instants and identity numbers are stored for audit only and are never read back as the anchor.

At read time a planned module `src/de2/activity.py` resolves each statement to the identity that holds its detections
now, and each boundary to its detections' current scene index. A statement therefore survives merges, renumbering and a
new alignment generation.

| Event | What happens to activity statements |
|---|---|
| Two identities merged | Both keep their statements. Overlapping exclusive statements (two reps, or a rep and an other-exercise span, over the same time) become a conflict shown to the person; never resolved by the machine |
| A split separates a statement's detections | The statement is flagged `disagree` and asked again; the machine never picks a side. (Unlike an of-interest statement, which each part holding a seen detection keeps: a rep cannot belong to two people) |
| Re-alignment | Instants follow the detections; the statement is unchanged |
| A detection replaced by a better one | It inherits the id; the statement is unchanged |
| A boundary detection retired | The fallback detection of another camera is used; with none left, the statement is flagged |
| Undo | Exact: the statement and everything it superseded return to their state before |
| Identity not of interest | Statements are kept; they are not published |

A label needs no 3D position: a boundary may sit at any instant where the identity has a detection in any camera. When
the person is not detected at the instant wanted, the boundary snaps to the nearest instant with a detection; the rep
gets no special flag ([open question](#open-questions)).

### Invariants

Enforced by a planned `activity.verify` and by tests:

- Reps, holds and other-exercise spans of one identity do not overlap each other.
- Phases lie inside their rep, in template order, without overlap, with names valid for the class family.
- A reviewed span may contain anything; cant-tell and reviewed spans do not overlap.
- Every boundary detection belongs to the resolved identity.

### Side effects to decide at build time

- Evidence rows move `reconcile.fingerprint` (it hashes every row). Plan: activity kinds are excluded from it, because
  they change no grouping.
- Evidence rows move the publish draft basis (`evidence_last_id`). Wanted: a draft goes stale when activity statements
  change, so this stays, and activity gets its own fingerprint in the basis as interest has.

### Machine prelabels are not statements

Prelabels are never stored in `evidence`, are never evidence, are never training or evaluation data, and never become a
human label without a person having seen the clip. Only what a person asserted is a human statement; a pre-filled value
is not ([binding rules](../AGENTS.md#binding-rules)).

## Prelabels and ingest

Prelabel files are kept per producer and version under the recording's `cache/activity/<producer>@<version>/`
(rebuildable, not backed up), keyed by detection ids like statements. Fields: candidate rep ranges, class scores,
proposed phase boundaries, side.

| Producer | Runs | Use |
|---|---|---|
| Kinematic prelabeler `src/de2/activity_kin.py` | In de2, CPU, reads `Geometry.positions` | The census and the first prelabels only |
| unified_perception's skeleton teacher, later the model itself (M4) | Outside de2 | Prelabels, ingested |

Outside producers are ingested by a planned command `python -m de2 activity-ingest DATASET FILE`. It maps (identity of
a named label set, aligned index) to detection ids and refuses a file made against a different publication or
alignment. Any GPU producer runs under `gpuq`; the web application needs no GPU. Local models only.

Prelabels order the work and pre-fill proposals in the tool. Pre-filled values the person did not look at are not
recorded.

## Labelling tools

Planned. Building needs the owner's approval of a mock-up and of a state × event table in the style of
[REDESIGN 12.7](REDESIGN.md) first. Strings in English and Spanish; keys through the single key map
([keys](../src/de2/web/README.md#keys)); checked on screen at 1400×900 and 1280×720.

**Clip cache.** The application has no video playback today; frames are decoded on demand from video
(`web/images.py`). A CPU job prerenders low-height JPEG frame sequences per identity and camera under `cache/clips/`
from the same image path. Proposed targets, in the spirit of [acceptance](design.md#acceptance): a clip starts in under
300 ms from the cache, scrubbing answers in under 100 ms.

**Timeline editor** (planned `static/tools/activity.js`, on the Person page):

- One lane for the identity: rep ticks, phase colouring, other-exercise and reviewed spans, cant-tell.
- A looping clip player at the native 10 fps, slower and faster.
- A camera picker. The best view is proposed: the camera where the identity's box is largest and its keypoints most
  confident at that time. The person can switch; the statement records the cameras shown, as `seen`.
- The skeleton overlay of `crop.js`.
- Boundaries dragged, or set by key on the current frame, snapping to instants where the identity has a detection.
- Class, side and quality from the closed vocabulary only, with the coarse fallbacks and "can't tell".
- The labelling guide entry for the selected class shown beside the clip.

**Prompts** (planned sibling queue module `src/de2/activity_questions.py`; not in `questions.py`, which the `warm` stage
fingerprints):

| Prompt | Shows | Answers |
|---|---|---|
| Confirm a proposed rep run | The clip | Yes · different class · not exercise · can't tell |
| Fix boundaries or phases | The timeline editor on the rep | Drag or key, then confirm |
| Sweep | Unreviewed time of an identity | Ends with a reviewed span |
| Conflict | Two statements in conflict after a merge or split | Which holds; the other is superseded |

Activity work on an identity opens only when the identity is of interest and `done` or `settled_in_span`
([done](../src/de2/README.md#done)): a mixed identity corrupts activity labels, while a fragmented one only splits them.

**Blind re-label QA.** An admin (or a second account) re-labels a random sample of reviewed spans without seeing the
first labels. The report gives per class: rep count exact and within one, class agreement, boundary difference in
instants, phase agreement. The first labels are not changed by it; disagreements are listed for the owner. Proposed
initiative checkpoint, not signed off: the blind re-count is exact on at least 90% of sets.

**Accounts.** The roles of [accounts and signing in](../src/de2/web/README.md#accounts-and-signing-in) apply as they
are: a labeler labels only the one recording given to them, a manager may label any recording, the admin everything
(including the cant-tell queue and blind QA). Today one labeler holds one recording, so a blind re-label by a second
labeler on the same recording is not possible without a change there ([open question](#open-questions)).

## Publishing

Activity labels publish as one more label set of a de2 publication: data_management's type `exercise_activity`
(its schema and checks are in data_management's `docs/activity_recognition.md`), depending on the `identities` and `frame_alignment` sets of the same tag. Whole recording, people
of interest only, with a person's confirmation as today ([publishing](publishing.md)).

- **Content, per identity:** reps (start and end aligned index, class or fallback group, side, quality, phases), holds,
  other-exercise spans and reviewed spans, in the form the type defines. Only human statements are published. No sets:
  they are derived by the shared rule data_management owns.
- **Can't tell is not published.** The type has no masked item: masked time is everything outside the reviewed spans
  that carries no label. A cant-tell statement therefore only keeps a reviewed span from covering its range (the export
  cuts reviewed spans around it), and a rep, hold or other-exercise span never crosses a reviewed span's edge, as the
  type requires.
- **Order:** the type lands in data_management first; de2 does not modify data_management.
- **Versions:** `next_tag` numbers a publication across all kinds (`publish.py`), so the first activity publication of a
  recording is a new version of all its sets.
- **Join key:** unified_perception reads people by `track_id` of `three_d_tracks`. The key joining activity rows to
  tracks must be fixed in the label contract ([open question](#open-questions)).
- **Taxonomy versions:** when a later taxonomy adds a class, earlier other-exercise spans are masked for that class
  until re-reviewed.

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

**What it supports.** It does not confirm or reject the ten classes. Seen by eye among 38 bouts: squat, bench press,
deadlift, clean and pull-up variants are present; overhead press, push press, hang clean, row and curl were not seen.
Movements outside the ten that look frequent: rowing machine, air bike, kettlebell swing, box step-up, push-up, hip
thrust, inverted row, mobility work. Recall was not measured. golden's bouts come mostly from one class workout and
are correlated; felix 12-22 identities may be fragmented or mixed.

## Known issues

- None yet: nothing is built.

## Open questions

Owner: Ian unless stated.

- Are sets derived from reps (recommended) or labelled?
- The join key between activity rows and `three_d_tracks` (`track_id` or identity).
- A new publication version of all sets, or an add-on set beside an existing publication?
- Who labels: the labeler role as it is, Spanish strings for class names and the guide, and a second account on the same
  recording for blind QA.
- Extending the golden workspace to the full 44 minutes (M1) interacts with the roadmap item "Self-contained
  recordings".
- Instants with no detection inside a rep: snap and say nothing (as planned), or flag the rep?
