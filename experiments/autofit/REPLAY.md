# Replaying Autofit with what reviewers said (2026-11-21)

Scripts: `replay.py` (`trust`, `build`, `evaluate`, `export-reid`), `merger.py`, `backward.py`,
`replay_solve.py`. Tracker interface: Autofit `trackers/assignment_hints.py` (Autofit commit `8d1ec64`);
worker flags `--hints`, `--reverse`, `--dump-tracks`, `--no-merger`. Outputs:
`C:\data_engine_data\_scratch\autofit_replay`.
The engine replays Autofit this way since 2026-11-21 (`autofit_hints.py`, `stages/autofit.py`,
`RECIPE["autofit_replay"]`): hints from all active reviewer answers, a forward and a backward pass, no
global merger. Sections 1 to 4 were measured before the two tracker fixes of section 6.

**Why.** Autofit's tracks were computed once and reused: reviewer answers were not among its
inputs. At the places the reviewer corrected, Autofit holds the wrong grouping (flagged
"someone else": same Autofit track as the rest of its group in 60 of 93 answers; confirmed
swaps: one unbroken Autofit track in 19 of 19) and keeps supplying it as evidence.

## 1. How far may a statement be spread along a raw tracklet?

A tracker carries a correction forward only if it persists, so a statement about one detection
has to cover a stretch. Judged pairs inside ONE raw tracklet that the reviewer called
different people: 162.

| Spread | Pairs wrongly put in one group |
|---|---|
| whole raw tracklet | 162 of 162 |
| "safe range": while the box overlaps no other box by more than 0.2 and no gap exceeds 0.5 s | 7 of 162 (4%) |

A safe range is 58 detections in the median (about 6 s); 20% of detections get none. Of 159
same-raw-tracklet pairs the reviewer called the same person, a safe range connects 22: the rule is
conservative.

## 2. Replays of the felix hour, hints from half of the answers, judged on the other half

Held out: 150 answers (not re-identification, not a repeat of a half-A answer). "Different
broken": pairs the reviewer called different that Autofit has in separate tracks. "Same kept":
pairs called the same that share a track.

| Replay | Held out: different broken | Held out: same kept | In sample: different | In sample: same |
|---|---|---|---|---|
| forward, no hints (as adopted) | 35 / 66 (53%) | 68 / 79 (86%) | 56% | 94% |
| rejected detections left out only (73 detections) | 53% | 86% | 55% | 95% |
| hints on the judged detections only | 39 / 61 (64%) | 72 / 78 (92%) | 100% | 97% |
| hints over safe ranges | 42 / 61 (69%) | 72 / 79 (91%) | 100% | 99% |
| safe ranges + forced assignment (`bind`) | 68% | 92% | 95% | 100% |
| hints over whole raw tracklets | 67% | 92% | 66% | 94% |
| backward, no hints | 48 / 64 (75%) | 74 / 75 (99%) | 64% | 100% |
| backward, hints over safe ranges | 54 / 63 (86%) | 74 / 75 (99%) | 98% | 99% |

* Corrections clean up their neighbourhood: answers never shown to the tracker come out right
  more often (53% -> 69% forward, 75% -> 86% backward).
* Leaving rejected detections out changes nothing measurable by itself.
* Whole-raw-tracklet hints contradict themselves (in-sample 66%); safe ranges do not.
* Forcing assignments adds nothing over forbidding them here.
* The backward pass looks better than the forward one on these answers, but the questions
  were raised where the forward pass (and the solve built on it) failed, so this comparison
  is biased towards backward. Section 3 is the unbiased one.

Cost: 11-13 min per pass for the felix hour alone; 18-23 min each with four or five running.

## 3. Forward against backward on the golden reference (truth known)

| Labelling | Coverage | Impure observations | Mixed labels | Labels |
|---|---|---|---|---|
| forward | 0.9815 | 172 | 4 | 40 |
| backward | 0.9794 | 129 | 3 | 38 |
| both: cut wherever either pass changes track | 0.9785 | 101 | 3 | 58 |

The two passes are about equally good and err in different places (4% of detections are
grouped differently). Cutting where either cuts removes 41% of the forward pass's impure
observations, for 18 more fragments that the solver has to re-join.

## 4. Autofit's global track merger (re-identification) against the reviewer's answers

294 re-identification answers on felix; many have a side in no Autofit track. Pairs judged:

| Merger | Global ids | Same: joined / apart | Different: wrongly joined / apart |
|---|---|---|---|
| as run (30 fps settings on 10 fps data, no appearance) | 211 | 5 / 34 | 4 / 172 |
| settings converted to 10 fps | 266 | 1 / 38 | 1 / 175 |
| 10 fps, 120 s memory | 143 | 6 / 33 | 8 / 168 |
| as run + margin 0.2 to the runner-up | 242 | 4 / 35 | 3 / 173 |

On the pairs a reviewer had to decide, the merger is right about as often as wrong at every
setting. Without appearance it has position only, which the engine's own linking already
uses. Half of the answers given to it as forced / forbidden pairs do not change the other
half (2 / 12 same, 1 / 88 different, with and without): re-identification statements are
pairwise and have no neighbourhood.

## 5. What it does to the solve (`replay_solve.py`)

In-memory solves on a copy of the engine database. Felix: the solve gets the answers of half A
(as its own constraints, and as tracker hints where stated) and is judged on half B at the level
of linked tracks: 71 pairs called different people, 79 pairs called the same person at one moment.
Golden: no answers, scored against the reference. Each cell: before / after the tracker fixes of
section 6 (two different tracker outputs, so the pair also shows the spread between runs).

| Felix, Autofit evidence | Different, in separate linked tracks | Same, in one linked track | Linked tracks | Open: association / unassigned / identity link |
|---|---|---|---|---|
| forward | 44 of 71 / 49 of 71 | 36 / 40 of 79 | 252 / 277 | 91, 165, 164 / 90, 179, 179 |
| forward, hints | 54 of 70 / 47 of 70 | 39 / 39 | 266 / 266 | 93, 171, 180 / 93, 174, 175 |
| both passes | 67 of 71 / 67 of 71 | 45 / 40 | 313 / 320 | 233, 239, 198 / 220, 247, 198 |
| both passes, hints | 67 of 70 / 63 of 70 | 44 / 40 | 317 / 306 | 224, 239, 202 / 222, 246, 189 |

| Golden, Autofit evidence | Wrongly grouped observations | Mixed linked tracks | Linked tracks (17 people) | Open: association / unassigned / identity link |
|---|---|---|---|---|
| forward | 51 / 63 | 4 / 4 | 255 / 251 | 12, 48, 15 / 12, 49, 15 |
| both passes | 41 / 44 | 4 / 4 | 305 / 300 | 18, 51, 15 / 16, 50, 15 |

* **The backward pass is what moves the solve.** Held-out "different" pairs that end in separate
  linked tracks: 62-69% with the forward pass, 90-96% with both; golden 19-30% fewer wrongly grouped
  observations. The price is fragments where the passes disagree: 40 to 60 more linked tracks to
  join and about 50% more open questions on felix (about 220 of 450), 20% more fragments and
  about 7 more questions on golden's ten minutes. (The held-out pairs are places where a solve
  built on the forward pass raised a question, so felix flatters the backward pass; golden does
  not.)
* **Hints do not show in the solve.** Between the four pairs of runs they add 10, subtract 2,
  add 0 and subtract 4 "different" pairs: the spread between two tracker outputs is as large. The
  solver applies every answer itself, so all a hint can add is the neighbourhood of a correction,
  and section 2 measures that on Autofit's own tracks only. They cost one replay per round of
  answers (felix: 4 to 6 minutes for both passes with the native tracker) and nothing else.
* **Reading the passes more gently does not pay** (before the fixes). Each pass read on its own -
  a link needs one pass for it and the other not putting the two detections into two tracks at a
  shared instant, optionally with the backward pass cutting only between tracks that coexist:
  felix 20 to 60 fewer open questions of about 670 with the same held-out agreement (65 of 71),
  golden 44 instead of 41 wrongly grouped observations and one more mixed linked track. Not adopted;
  the code was removed.

## 6. Two fixes of the tracker (Autofit `562091c`, `9366b03`; native `d3bee69`)

1. The 3D position a new track starts from weighted each joint's rays with the confidence of
   another keypoint (hips, shoulders, elbows, wrists). Alone it changes no assignment.
2. When a ray-net hidden state was rebuilt, the current empty frame was applied twice. Alone it
   is all of the change: 0.2% of golden's assignments, 9% of the felix hour's (every later
   detection of a track that differs from some point on counts).

Python and native tracker agree after the fixes: 0 of 1,631,820 detections differ on the felix
hour with hints (checked here, besides the seven runs in Autofit's `native/PARITY.md`).

The fixes are right; they are not an improvement by anything measured here.

| Golden, Autofit's own tracks: wrongly grouped observations | Before | After |
|---|---|---|
| forward | 172 | 183 |
| backward | 129 | 133 |
| both | 101 | 105 |

| Felix, held-out "different" pairs broken by Autofit's own tracks | Before | After |
|---|---|---|
| forward | 35 of 66 (53%) | 35 of 61 (57%) |
| forward, hints | 42 of 61 (69%) | 39 of 62 (63%) |
| backward | 48 of 64 (75%) | 46 of 65 (71%) |
| backward, hints | 54 of 63 (86%) | 51 of 65 (78%) |

## 7. Open

* Bad poses are left out of Autofit's input; whether keeping them (for localisation with two
  cameras) is better is open.
* The ray net was trained on people moving forward in time; the backward pass shows it people
  moving backward. Measured, the backward pass is not worse (golden, Autofit alone: 133 wrongly
  grouped observations against 183 forward) - but one recording does not say why.
* Whether the extra questions of the backward pass are worth their purity is a matter of what a
  reviewer's minute costs; `RECIPE["autofit_replay"]["backward"]` switches it.
* The merger was not given appearance embeddings; that is the test that could change its
  verdict. The engine does not run it.
