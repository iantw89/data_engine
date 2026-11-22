# Replaying Autofit with what reviewers said (2026-11-21)

Scripts: `replay.py` (`trust`, `build`, `evaluate`, `export-reid`), `merger.py`, `backward.py`.
Tracker interface: Autofit `trackers/assignment_hints.py` (Autofit commit `8d1ec64`); worker flags
`--hints`, `--reverse`, `--dump-tracks`. Outputs: `C:\data_engine_data\_scratch\autofit_replay`.
Nothing here is used by the engine yet.

**Why.** Autofit's tracks were computed once and reused: reviewer answers were not among its
inputs. At the places the reviewer corrected, Autofit holds the wrong grouping (flagged
"someone else": same Autofit track as the rest of its group in 60 of 93 answers; confirmed
swaps: one unbroken Autofit track in 19 of 19) and keeps supplying it as evidence.

## 1. How far may a statement be spread along a single-camera tracklet?

A tracker carries a correction forward only if it persists, so a statement about one detection
has to cover a stretch. Judged pairs inside ONE tracker tracklet that the reviewer called
different people: 162.

| Spread | Pairs wrongly put in one group |
|---|---|
| whole tracklet | 162 of 162 |
| "safe range": while the box overlaps no other box by more than 0.2 and no gap exceeds 0.5 s | 7 of 162 (4%) |

A safe range is 58 detections in the median (about 6 s); 20% of detections get none. Of 159
same-tracklet pairs the reviewer called the same person, a safe range connects 22: the rule is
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
| hints over whole tracklets | 67% | 92% | 66% | 94% |
| backward, no hints | 48 / 64 (75%) | 74 / 75 (99%) | 64% | 100% |
| backward, hints over safe ranges | 54 / 63 (86%) | 74 / 75 (99%) | 98% | 99% |

* Corrections clean up their neighbourhood: answers never shown to the tracker come out right
  more often (53% -> 69% forward, 75% -> 86% backward).
* Leaving rejected detections out changes nothing measurable by itself.
* Whole-tracklet hints contradict themselves (in-sample 66%); safe ranges do not.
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

## 5. Not done

* The engine does not use any of this yet: hints are not built in the autofit stage, and the
  solver takes one Autofit id per detection, not two passes.
* The effect on the solve (identities, open questions) is not measured; only Autofit's own
  tracks were judged.
* The merger was not given appearance embeddings; that is the test that could change its
  verdict.
* Bad poses are left out of Autofit's input; whether keeping them (for localisation with two
  cameras) is better is open.
