# Autofit's tracker settings searched on golden, with and without appearance (2026-11-23)

The owner: "Search over the autofit tracking parameters to find the set that gives the best results, including the
re-id parameters. If we still find that re-id doesn't help at that point, we can omit it. But I suspect it should
help." and, on the rule that appearance never joins or cuts: "If we can safely use re-id to join or cut, then we
should do it. It's not a universal rule."

Nothing was adopted and the Autofit repository was not changed: settings were passed in, other behaviour was tried
by monkeypatch from this directory. Outputs: `C:\data_engine_data\_scratch\autofit_search`.

## 1. Answers

* **Without appearance, Autofit's own settings are on a flat optimum.** 37 one-at-a-time changes and a joint grid:
  nothing beats them beyond single events, except a wider matching range (`match_thresh` 30 instead of 25), which
  joins a little more and is a little less pure. On golden's held-out half it is better on every measure (one wrong
  episode of 228 observations avoided); in the engine's solve it gives 27 instead of 31 linked tracks and 83 instead
  of 87 open questions, for one more mixed linked track; on felix it joins 24% more of what the owner joined and 22%
  more of what the owner separated. **Not a clear gain: keep Autofit's values.**
* **Autofit's own re-id path does nothing, for two reasons inside Autofit** (found by the "reid-check" fork, confirmed
  here: identical output with the appearance memory frozen or refreshed): a track never refreshes its appearance
  memory on the ray-net path, and the fusion can only lower a cost inside a 6 inch gate. `appearance_thresh` is
  never read. The earlier experiment's second setting (`proximity_thresh` 25) was no gate at all: the gate is
  compared with a distance already clipped at the matching range.
* **Appearance at matching time** (lowering inside wider gates, a veto, a weighted sum; memory refreshed, the
  track's own-camera memory) moves a handful of events either way and never beat noise. There is next to nothing
  to fix there: 37 wrong of 24,015 labelled matches on the first 240 s (reid-check).
* **Appearance does help in one place: "rebirth".** Autofit's tracks break while the person stays in view, and a
  new track is born from the person's detections within a few frames. When a new track is activated and looks like
  a lost one, it takes the lost track's id. On the held-out half: 24 -> 18 ids for 14 people, time recall
  0.937 -> 0.943, not one more impure observation; with the wider matching range as well 0.955. The generic model
  does as well as the fine-tuned one, and no rebirth of its own added more than two impure observations in six runs
  (the fine-tuned one made one wrong rebirth of 53 observations).
* **It does not reach the engine as the engine uses Autofit today.** The engine takes Autofit's ids only to cut
  raw tracklets and to link simultaneous tracklets; with rebirth the solve ends with the same linked tracks, questions and
  scores (11 fewer tracklets before the solve). **So: omit re-id inside Autofit for now.** It would cost the Python
  tracker (the native one has no re-id) and a vector for every detection, for no change after the solve.
* **What to take from it under the lifted rule:** the rebirth rule is a class of join that was safe on golden - a
  track that ends and a track that starts within seconds and within reach, alike in appearance, with no other
  candidate as alike. It belongs in the engine's own linking step (on the engine's tracks, where geometry can veto
  it), not in Autofit: the engine's linked tracks are purer than Autofit's ids (42 against 127 impure observations)
  but split more in time (time recall 0.84 against 0.91 with rebirth). Autofit's ids across gaps as such are not
  safe: on felix its forward ids join 65 pairs of tracks the owner joined and 433 pairs the owner separated.

## 2. Objective, fixed before the search

Golden (`golden_20250505071549_20250505080000@first600s`, 17 people, reference on every fifth frame). Settings are
chosen on the **tuning half** (sync t < 3054) and confirmed on the **held-out half** (t >= 3054, tracker started
there). `score.py`.

* **Primary: time recall** of the forward pass's ids - of all pairs of reference observations of one person, at any
  two moments and in any cameras, the share that carry one id. It is what matters once the engine may take joins
  across gaps.
* **Guard rails**: time precision, impure observations and mixed ids of the forward pass; and what the engine takes
  today from both passes together (`autofit_hints.combine`): links right / wrong between simultaneous tracklets
  (the engine's rule on the tracklets of golden's adopted solution), tracklets after cutting raw tracklets at id changes,
  mixed tracklets and impure observations in tracklets. None may get worse beyond single events.
* **The real thing for finalists**: the engine's solve on a scratch copy of golden with the configuration's ids put
  where the Autofit stage keeps its own (`solve.py`; the copy has no recovered poses as extra detections; recovery
  held). Check: Autofit's settings put in this way give exactly what the engine's own stage gives.
* **Second recording**: felix, against the people the owner built (`felix.py`, section 7).

**Noise.** The tracker is deterministic (the native and the Python tracker give identical ids), so the spread is
that of single events. One wrong episode of about 60 observations on the tuning half flips with almost any
perturbation (score thresholds, buffer, clustering distance): a difference of 60 impure observations is one event.
Time recall moves by 0.001 for settings that should not matter and by 0.01-0.02 for one joined break of a person
who is present throughout. Bootstrap over the people (section 6) gives intervals that start at zero.

## 3. Harness

`sweep.py run BATCH` runs the configurations of `configs.py` in parallel worker processes, cached per configuration
and pass, and scores them; `analyze.py` (differences, bootstrap over people); `af_native.py` (Autofit's native
tool with settings passed in), `af_worker.py` (the Python tracker: settings, appearance memory, fusions, rebirth).
Memory rules of 2026-11-23 are in the runner: a worker starts only if 8 GB of commit stay free after it, at most
4 native or 3 Python workers at once, one thread each, vectors memory-mapped, all workers in a job that ends with
the runner. Measured: 0.18 GB a native worker, 1.2-1.3 GB a Python worker; 0.02-0.06 s a frame native and
0.06-0.13 s Python on the loaded machine (the stage's own figures on a quiet one: 80 s against 11 min per pass of
an hour).

**The native tracker stands in for the Python one** wherever no appearance is involved: identical ids on all
362,339 detections of the tuning half for Autofit's settings and for six changed ones (`match_thresh` 15,
`track_buffer` 300, score thresholds, keypoint confidence 0.2, clustering distance 6, re-initialisation off).

## 4. Settings without appearance (native tracker, both passes)

Live settings: `track_high_thresh` 0.45, `track_low_thresh` 0.1, `new_track_thresh` 0.7, `track_buffer` 60 (2 s at
10 Hz), `match_thresh` 25 (inches, mean joint-to-ray distance); in code: keypoint confidence for matching 0.3,
clustering distance of new tracks 4.0, the ray net's re-initialisation (on, minimum age 32, window 16). Not live:
`weight_position` / `weight_velocity` / `association_match_thresh` (evaler only), `appearance_thresh` (never read),
`_POSE_REJECT_ANGLE` (defined, unused), `fuse_score` (off; the native tracker refuses it).

Tuning half, forward pass unless "both"; differences from Autofit's values (0.9170 time recall, 0.9961 precision,
118 impure, 34 ids; both passes: 43 impure, 1691 right / 17 wrong links, 700 tracklets, 2 mixed tracklets):

| setting | time recall | impure | ids | both: impure | links right / wrong | remark |
|---|---|---|---|---|---|---|
| track_high_thresh 0.25 / 0.35 / 0.55 / 0.65 | +0.001 / 0 / 0 / +0.001 | -62 / -61 / -7 / -13 | -1 / -1 / -2 / -3 | -1 / 0 / +3 / -1 | -22 / -11 / -17 / -33, wrong 0 | the 60-observation event |
| track_low_thresh 0.02 / 0.05 / 0.2 | 0 | 0 | 0 | 0 | 0 | no effect |
| track_low_thresh 0.3 | -0.014 | -5 | +4 | -2 | -290 | worse |
| new_track_thresh 0.5 / 0.6 | 0 | 0 | 0 | 0 | 0 | no effect |
| new_track_thresh 0.8 / 0.9 | 0 / -0.001 | -68 / -67 | -1 / -3 | 0 / +1 | -2 / -44 | the event |
| track_buffer 15 / 30 / 120 | 0 | 0 | -2 / -2 / -1 | +8 / +8 / 0 | 0 | |
| track_buffer 300 / 900 / 3000 | 0 | -60 / -58 / -56 | -1 / -1 / 0 | 0 | -5 / -18 / -33 | the event; more tracklets (+10 / +17 / +45) |
| match_thresh 10 / 15 / 20 | -0.108 / -0.065 / -0.004 | -61 / -23 / -22 | +60 / +16 / +5 | +6 / +13 / 0 | -400 / -146 / -48 | worse |
| match_thresh 30 | +0.001 | +4 | -3 | +7 | +15, wrong 0 | |
| match_thresh 40 | +0.019 | +13 | -6 | +75 | +9, wrong +3 | joins more, less pure |
| match_thresh 60 | +0.005 | +337 | -11 | +107 | -17, wrong +6 | worse |
| keypoint confidence 0.1 / 0.2 / 0.4 / 0.5 | 0 | +8 / +1 / +1 / -8 | -2 / -1 / 0 / 0 | +6 / +2 / 0 / -6 | -30 / -16 / -27 / -44 | fewer links either way |
| clustering distance 2 / 3 | 0 | -68 / -68 | -5 / -5 | -1 / 0 | -7 / -1 | the event; fewer ids |
| clustering distance 6 / 8 | 0 / -0.001 | 0 / -1 | 0 / +4 | 0 / - | +1 / +68, wrong +15 | 8: the native tracker gives up backward |
| re-initialisation off | -0.780 | +1213 | +102 | +192 | -743 | essential |
| re-initialisation age 16 / 64, window 8 / 32 | -0.003 / -0.086 / -0.006 / -0.088 | | +4 / +6 / -2 / +20 | | | worse |

Joint grid of what moved anything (`match_thresh` 25 / 30 / 35 x `track_buffer` 60 / 300 x clustering 3 / 4) and a
finer look at the matching range, both halves, difference from Autofit's values:

| setting | tuning: time recall | impure | ids | both: impure | held-out: time recall | impure | ids | both: impure |
|---|---|---|---|---|---|---|---|---|
| clustering 3 | +0.000 | -68 | -5 | 0 | 0 | 0 | 0 | 0 |
| match 30 | +0.001 | +4 | -3 | +7 | +0.008 | -228 | -2 | 0 |
| match 28, clustering 3 | +0.000 | -56 | -5 | +6 | +0.008 | -229 | -2 | 0 |
| **match 30, clustering 3** | +0.013 | -56 | -7 | +6 | +0.008 | -228 | -2 | 0 |
| match 32, clustering 3 | +0.014 | -54 | -7 | +6 | +0.008 | -228 | -2 | 0 |
| match 35, clustering 3 | +0.014 | -53 | -8 | +11 | +0.008 | -228 | -1 | 0 |
| match 40, clustering 3 | +0.019 | -47 | -6 | +15 | +0.008 | -227 | -3 | +2 |

(A buffer of 300 adds tracklets and nothing else.) Best without appearance: `match_thresh` 30 with clustering distance
3 - on the held-out half the matching range alone does it. What it is worth is in sections 6 and 7.

## 5. Appearance

Vectors: one per kept detection of golden (`experiments/reid_tracking`: `general_blank`, the generic fast-reid model
on crops with the other people blanked; `g0_blank`, fine-tuned on golden's first half with the reference's
identities - an upper bracket on the tuning half, and it knows the same people on the held-out half). All rows
below: Python tracker, forward pass, tuning half; memory refreshed and compared camera by camera unless said.

| what appearance may do | time recall | precision | impure | ids | links right / wrong (forward ids) |
|---|---|---|---|---|---|
| nothing (no vectors) | 0.9170 | 0.9961 | 118 | 34 | 1766 / 31 |
| Autofit's own fusion, memory frozen (Autofit as it is) | 0.9170 | 0.9961 | 118 | 34 | 1766 / 31 |
| Autofit's own fusion, memory refreshed | 0.9170 | 0.9961 | 118 | 34 | 1766 / 31 |
| lower a cost inside 12 in / 18 in | 0.9173 / 0.9055 | 0.9965 / 0.9967 | 113 / 108 | 34 / 36 | 1760 / 26, 1760 / 22 |
| forbid a pair that looks unlike (cosine distance >= 0.6 / 0.8) | 0.9113 / 0.9169 | 0.9962 / 0.9961 | 116 / 118 | 38 / 34 | 1631 / 30, 1753 / 31 |
| weighted sum, weight 0.2 (generic / fine-tuned) | 0.9182 / 0.9059 | 0.9966 / 0.9965 | 111 / 112 | 32 / 32 | 1763 / 31, 1759 / 27 |
| lost tracks kept 60 s, no vectors | 0.9168 | 0.9963 | 61 | 34 | 1752 / 29 |
| lost tracks kept 60 s / 300 s, brought back by appearance only | 0.9179 / 0.9179 | 0.9963 | 63 / 63 | 31 / 30 | 1763 / 29, 1762 / 29 |

Where the lost recall is: three people present throughout (reference people 6, 8 and 11) whose tracks break for a
few frames and continue under a new id, and people who are in view briefly. A lost track does not get the
detections back by matching, because the new track is already there and explains them.

**Rebirth** (`af_worker.py`, `rebirth`): when a new track is activated, it is compared with the lost tracks that are
within reach of where they were last seen (40 in + 6 in a frame lost, or anywhere); if the most alike is within a
cosine distance and the next one is less alike by a margin, the new track takes its id and its memory, and the lost
track is retired. Lost tracks are kept 300 s and cannot be matched by distance after 2 s.

| rebirth, tuning half, forward | rebirths | time recall | impure | ids |
|---|---|---|---|---|
| none | - | 0.9170 | 118 | 34 |
| generic, <= 0.2 / 0.3 / 0.4 (in reach, margin 0.05) | 0 / 2 / 4 | 0.9170 / 0.9170 / 0.9215 | 118 / 119 / 120 | 34 / 33 / 31 |
| generic, <= 0.4 / 0.5, anywhere, margin 0.1 | 6 / 8 | 0.9275 / 0.9275 | 120 / 120 | 29 / 27 |
| fine-tuned, <= 0.2 / 0.3 | 4 / 6 | 0.9215 / 0.9428 | 120 / 120 | 31 / 29 |
| fine-tuned, <= 0.4 / 0.5 / 0.6 | 10 / 12 / 12 | 0.9430 | 209 / 211 / 211 | 25 / 24 / 24 |
| fine-tuned, <= 0.4, anywhere, margin 0.2 | 2 (12 ambiguous) | 0.9171 | 119 | 32 |

Chosen on the tuning half: generic <= 0.4 anywhere with margin 0.1; fine-tuned <= 0.3 in reach with margin 0.05
(looser: one wrong rebirth of 90 observations and no more recall).

## 6. Finalists on both halves

Forward pass; "both" = the ids of both passes together, which is what the engine cuts and links with.

| configuration | tuning: time recall | precision | impure | ids | both: time recall | both: impure | held-out: time recall | precision | impure | ids | both: time recall | both: impure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Autofit's settings | 0.9170 | 0.9961 | 118 | 34 | 0.9129 | 43 | 0.9366 | 0.9903 | 305 | 24 | 0.9342 | 58 |
| match 30, clustering 3 | 0.9300 | 0.9961 | 62 | 27 | 0.9165 | 49 | 0.9442 | 0.9939 | 77 | 22 | 0.9417 | 58 |
| Autofit's + rebirth, generic | 0.9275 | 0.9961 | 120 | 29 | 0.9206 | 43 | 0.9434 | 0.9902 | 305 | 18 | 0.9395 | 58 |
| Autofit's + rebirth, fine-tuned | 0.9428 | 0.9961 | 120 | 29 | 0.9386 | 43 | 0.9445 | 0.9903 | 305 | 20 | 0.9403 | 58 |
| match 30, clustering 3 + rebirth, generic | 0.9404 | 0.9961 | 63 | 22 | 0.9393 | 49 | 0.9548 | 0.9940 | 77 | 18 | 0.9523 | 58 |
| match 30, clustering 3 + rebirth, fine-tuned | 0.9345 | 0.9961 | 70 | 22 | 0.9332 | 52 | 0.9549 | 0.9940 | 77 | 19 | 0.9519 | 58 |

What the engine takes today, both halves (links right / wrong, tracklets, mixed tracklets, impure in tracklets): Autofit's
settings 1691 / 17, 700, 2, 26 and 1344 / 24, 572, 3, 28; match 30 with clustering 3: 1704 / 17, 702, 2, 26 and
1356 / 24, 559, 3, 28; rebirth leaves links and purity as they are and removes 3 to 11 tracklets.

Rebirths per run (generic): 6, 5 (tuning forward, backward), 9, 8 (held-out); impure observations exactly as
without vectors in every run but one (+2). Fine-tuned: 6, 11, 7, 9, with one wrong rebirth of 53 observations in the
backward pass of the tuning half.

Uncertainty, held-out half, difference from Autofit's settings, 95% interval from resampling the 14 people:
match 30 with clustering 3: time recall +0.008 [0.000, +0.024], impure -228 [-675, +2]; rebirth generic +0.007
[0.000, +0.020], fine-tuned +0.008 [0.000, +0.022], impure 0; both together +0.018 [0.000, +0.056]. Rebirth on top
of match 30: +0.011 [0.000, +0.032]. The gains are a few events in a few people; none of the differences is
negative on either half.

Whole recording (611 s), and the engine's linked tracks after its solve on the same measures:

| labelling | ids | time recall | precision | impure | mixed |
|---|---|---|---|---|---|
| Autofit forward, its settings | 46 | 0.888 | 0.9954 | 181 | 4 |
| Autofit forward, match 30, clustering 3 | 34 | 0.901 | 0.9953 | 126 | 5 |
| ... + rebirth, generic / fine-tuned (11 rebirths each) | 25 / 25 | 0.912 / 0.908 | 0.9954 / 0.9953 | 127 / 134 | 5 / 6 |
| both passes, + rebirth generic | 39 | 0.910 | 0.9960 | 106 | 4 |
| the engine's linked tracks (solve with Autofit's settings) | 31 | 0.844 | 0.9988 | 42 | 4 |

Eleven rebirths over the recording (generic): nine ids fewer for one more impure observation.

## 7. What reaches the solve, and felix

The engine's solve on the copy of golden (17 people):

| Autofit ids from | tracklets | components | linked tracks | open questions | mixed linked tracks | impure | fragments / person | pair precision | pair recall | time recall |
|---|---|---|---|---|---|---|---|---|---|---|
| the engine's own stage | 2332 | 1236 | 31 | 87 | 4 | 42 | 1.82 | 0.99840 | 0.9003 | 0.844 |
| Autofit's settings, put in | 2332 | 1236 | 31 | 87 | 4 | 42 | 1.82 | 0.99840 | 0.9003 | 0.844 |
| match 30, clustering 3 | 2333 | 1242 | 27 | 83 | 5 | 45 | 1.59 | 0.99833 | 0.9099 | 0.832 |
| ... + rebirth, generic | 2322 | 1241 | 27 | 83 | 5 | 45 | 1.59 | 0.99833 | 0.9099 | 0.832 |
| ... + rebirth, fine-tuned | 2328 | 1241 | 27 | 83 | 5 | 45 | 1.59 | 0.99833 | 0.9099 | 0.832 |

Open questions by kind, Autofit's settings -> match 30 with clustering 3: association 17 -> 16, identity link
16 -> 14, pose ownership 2 -> 1, unassigned 51 -> 51. The wider matching range: four linked tracks and four questions
fewer, one more mixed linked track, three more impure observations, time recall of the linked tracks down. Rebirth: the
same result as without it.

Felix (the whole hour, native tracker, no hints; a scratch copy made by the reid-check fork, the live workspace was
not opened): the 196 tracks of the Build-people index of round 22 and the people the owner built from them. A pair
of tracks counts as joined by Autofit when one id has five or more detections of each.

| ids | setting | pairs the owner joined (570): joined | pairs known to be different (17,096): joined | tracker ids |
|---|---|---|---|---|
| forward | Autofit's | 65 | 433 | 425 |
| forward | match 30, clustering 3 | 81 | 588 | 356 |
| both passes | Autofit's | 41 | 137 | 943 |
| both passes | match 30, clustering 3 | 51 | 167 | 901 |

The wider range joins more of both kinds in the same proportion. And Autofit's ids carried across the engine's
tracks are wrong far more often than right on felix - the reason the engine cuts and links with them and never
takes them across a gap.

## 8. Recommendation

* **Recipe**: no change. Autofit's tracker settings stay (`RECIPE["autofit_tracker"]` empty). The mechanism to
  change them exists on this branch (commit "The recipe may replace settings of Autofit's tracker"): the five
  settings both trackers read (`track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`,
  `match_thresh`) are written to a file both workers get; empty, it changes no hash and no behaviour. If the owner
  wants the wider matching range tried in production it is `{"match_thresh": 30}` and one round on a copy of
  felix. The tracker settings that must equal `cvat_labeling/prelabel_policy.json` are the tracklet stage's
  (BoT-SORT); Autofit's are not in that file ("native Autofit unchanged").
* **Re-id inside Autofit**: omit for now. What would have to change in Autofit to use it at all:
  1. `HumanKeypointsTrack.update` / `re_activate` (`trackers/human_bot_sort.py`) must call `update_features` on the
     ray-net path (today a track's appearance memory is the detections it was born from);
  2. compare a detection with the track's memory of the detection's own camera (`matching.embedding_distance`
     uses the mean over cameras);
  3. the gate of `get_dists` must be applied to the real distance (it is compared with a cost clipped at the
     matching range, so `proximity_thresh` >= `match_thresh` is no gate), and `appearance_thresh` should either be
     used or go;
  4. rebirth as in section 5, at the activation of a new track;
  5. the native tracker takes no vectors: the same there, or the Python tracker (about 3 to 8 times slower).
  Measured value of all of it on golden: Autofit's own ids 24 -> 18 on the held-out half with its settings (34 -> 25
  over the recording with the wider matching range) at no cost in purity - and nothing after the engine's solve.
* **For the engine, under the lifted rule**: put the rebirth rule into the linking step as a machine join
  (source `machine:...`, giving way to any human answer): a track that ends and one that starts within a few
  seconds and within reach (40 in + 6 in a frame), most alike in appearance by a margin, never tracked at the same
  time. In Autofit's hands the rule made 28 joins on golden's two halves with the generic model (both passes), and none
  that added more than two impure observations.
  Its precision on the engine's own tracks and on felix is what the reid-check fork's operating points measure;
  it needs that measurement before it is adopted.

## 9. Not done

* **Appearance on felix.** There are no vectors for felix's 1.41 million kept detections (an 80-minute pass with
  the earlier script, GPU and about 10 GB of commit that the machine did not have on the day). Rebirth and the
  fusions were therefore measured on golden only: one recording, 17 people, ten minutes.
* A fine-tuned model that has not seen the reference (trained on the engine's own tracks): `g0` was used; the
  generic model, which has seen nothing, does as well in rebirth.
* The solve on felix with a configuration's ids; hints (reviewer answers) in the replays - all runs here are
  without hints, as a first round is.
* Rebirth thresholds were chosen from a handful of events; the lost-track variants of `configs.reacquire` and the
  generic-vector variants of `configs.reid_first` beyond those in section 5 were not run (memory).
* A joint search by a model-based optimiser: the one-at-a-time sweep showed an optimum so flat that a larger
  search would have fitted single events.

## 10. Reproduce

    set DATA_ENGINE_CONFIG=<a site file that names the sibling repositories>
    python experiments/autofit_search/sweep.py run sensitivity --jobs 4 --passes dev_f,dev_b
    python experiments/autofit_search/sweep.py run parity --jobs 3 --passes dev_f
    python experiments/autofit_search/sweep.py run reid_core --jobs 3 --passes dev_f      (also rebirth, rebirth2, joint, native_test)
    python experiments/autofit_search/sweep.py run finalists --jobs 3 --passes dev_f,dev_b,test_f,test_b
    python experiments/autofit_search/sweep.py run finalists_all --jobs 3 --passes all_f,all_b
    python experiments/autofit_search/analyze.py delta sensitivity --window dev
    python experiments/autofit_search/analyze.py boot finalists "default" "match 30, cluster 3" --window test
    python experiments/autofit_search/solve.py copy
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\autofit_search\solve\site.json
    python experiments/autofit_search/solve.py stage
    python experiments/autofit_search/solve.py run finalists_all "default" "match 30, cluster 3" ...
    python experiments/autofit_search/felix.py run default C:\data_engine_data\_scratch\autofit_search\felix\default.json
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\reid_check\felix_site.json
    python experiments/autofit_search/felix.py score default best_native
