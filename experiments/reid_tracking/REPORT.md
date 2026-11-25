# Appearance (re-id) inside the two trackers that run before the solve: golden, 2026-11-23

The owner proposed using re-id vectors in the single-camera tracker (BoT-SORT, the tracklet stage) and in Autofit,
and the recording's fine-tuned model in particular. Both run with re-id off today. This experiment measures both on
`golden_20250505071549_20250505080000@first600s` against its reference. Nothing in production was changed: not
`RECIPE`, not `cvat_labeling/prelabel_policy.json`, not the Autofit repository, not the engine's stages. Scripts are in
this directory; outputs in `C:\data_engine_data\_scratch\reid_tracking`.

## Short answers

* **Raw tracklets.** With BoT-SORT's own gate (`proximity_thresh` 0.5: appearance only re-orders candidates that already
  overlap the predicted box by half) appearance changes little. With the gate widened to IoU >= 0.1 it removes a
  good part of the raw tracklets that mix people: generic model 44 -> 26 mixed raw tracklets over the two scored windows (the
  setting chosen on one window and confirmed on the other), fine-tuned model 44 -> 24, with the number of raw tracklets
  unchanged within 3%. After the engine's own solve the gain is modest and is in the joining, not the purity:
  28 -> 26 linked tracks for 17 people, 84 -> 77 open questions, pair recall 0.900 -> 0.933, mixed linked tracks 4 -> 3,
  impure observations 43 -> 35 of 61,467; a control without appearance left the solve where it was (section 4).
  **Recommendation: adopt, after one confirming run on felix**, with the generic model on crops with the other
  people blanked, `with_reid`, `proximity_thresh` 0.1, `appearance_thresh` 0.7. The price is an embedding pass over
  every kept detection (about 80 minutes for an hour of recording) and a tracker-policy change in cvat_labeling.
  The fine-tuned model is purer still at raw tracklet level but ends about where the generic one does after the solve:
  not worth a second tracklet pass by itself.
* **Autofit.** Leave off. At Autofit's own `proximity_thresh` (6.0) the vectors change nothing (identical assignments
  for all 132,680 detections of the window with the generic model; 8 rows with the fine-tuned one). With the gate
  opened to the whole matching range the tracks get longer but less pure, and what the engine takes from Autofit
  (cuts and simultaneous links) gets slightly worse. The engine's stage also runs Autofit's native tracker, which has
  no re-id.

## 1. What was run

**Vectors** (`embed.py`): every kept detection of golden, 334,424 crops, cut as the fine-tune cuts them (384 x 128,
`reid_finetune.regions`), three sets of 2048-d unit vectors:

| set | model | input |
|---|---|---|
| `general_plain` | fast-reid as it comes (msmt SBS R50) | the crop |
| `general_blank` | the same | the crop with the other people's body regions blanked |
| `g0_blank` | fine-tuned on golden's first 300 s (`experiments/reid_finetune`, "g0") | the same |

No 3D tracks were used for the blanking (before a solve there are none): the person with the lower feet is in
front. `g0` was trained with the reference's identities of the first half: it is an upper bracket for a model
trained on the engine's own tracks, and it has seen the first half - the second half (sync t >= 3054) is scored
separately throughout. `general_plain` has vectors for the first 65% of the slots only (see section 8).

**How the vectors reach BoT-SORT** (ultralytics 8.3.228, not patched): with `with_reid: True` and `model: "auto"`
(its "native features" path) `tracker.update(results, img, feats)` takes one vector per detection; the engine's
vectors on the engine's crops go in as they are (`tracklets.py`). What it does with them: cost = min(IoU cost,
cosine distance / 2); the appearance term is dropped where cosine distance / 2 > 1 - `appearance_thresh` or where
IoU < 1 - `proximity_thresh`. The second association (low-score boxes) uses IoU only.

**Variants** are the stage's own loop (`stages/tracklets.track_camera`, including the over-splitting) with settings
replaced. Check: the adopted settings over the whole recording reproduce the stage's artifact row for row on all
seven cameras (`tracklets.py check`).

**Windows and the reference.** The reference labels every fifth native frame: 61,467 observations of 17 people matched
to engine detections, 89 person-camera pairs. "first": sync t < 2400 (24,624 observations, 86 pairs; seen by `g0`);
"second": t >= 3054, tracker started there (30,057 observations, 74 pairs; not seen by `g0`); "full": all of it.

**Measures.** For the raw tracker ids and for the raw tracklets after the engine's over-splitting. *mixed*: units with
three or more observations of a person who is not the unit's majority. *impure*: those observations. *frag/pair*:
units a person's observations lie in, per person and camera. *breaks/min*: (fragments - pairs) per minute of
reference observations. *switch/min*: changes of unit along a person's observations in time.

## 2. Do the vectors separate people at a tracker's time scale?

One camera, half a second apart (`separation.py`): cosine similarity to the same person, and to every other person
whose box overlaps (IoU >= 0.1) - the candidates a tracker can confuse. Halves split at t = 3054.

| set, half | pairs | same person: 5% / median | rival: median / 95% | contested cases | same person not the most similar | same below 0.6 | rival at least 0.6 |
|---|---|---|---|---|---|---|---|
| general_plain, first | 26,109 | 0.493 / 0.774 | 0.373 / 0.595 | 4,817 | 127 (2.6%) | 15.0% | 4.7% |
| general_blank, first | 26,109 | 0.489 / 0.773 | 0.302 / 0.526 | 4,817 | 90 (1.9%) | 15.4% | 1.1% |
| general_blank, second | 24,277 | 0.494 / 0.771 | 0.322 / 0.536 | 4,058 | 56 (1.4%) | 14.7% | 1.1% |
| g0_blank, first (seen) | 26,109 | 0.725 / 0.971 | 0.021 / 0.416 | 4,817 | 39 (0.8%) | 2.3% | 1.2% |
| g0_blank, second (not seen) | 24,277 | 0.743 / 0.966 | 0.032 / 0.463 | 4,058 | 32 (0.8%) | 1.9% | 1.3% |

Appearance alone picks the right person in 98 to 99% of the contested cases. Blanking the other people helps the
generic model (2.6% -> 1.9% wrong); the fine-tuned model is as good on the half it has not seen as on the one it has.
BoT-SORT's default `appearance_thresh` 0.8 means cosine similarity >= 0.6: with the generic model 15% of the true
continuations fall below it.

## 3. Raw tracklets

### The adopted tracker, and re-id at BoT-SORT's default gate

| variant | ids | frag/pair | breaks/min | switch/min | mixed ids | impure | coverage | raw tracklets | frag/pair | breaks/min | mixed raw tracklets | impure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adopted, full | 491 | 7.08 | 1.076 | 1.354 | 71 | 4935 | 0.9818 | 808 | 10.01 | 1.595 | 44 | 1845 |
| general_blank, full | 512 | 7.18 | 1.093 | 1.318 | 63 | 3647 | 0.9821 | 810 | 9.96 | 1.584 | 43 | 1684 |
| g0_blank, full | 516 | 7.13 | 1.086 | 1.292 | 61 | 3075 | 0.9819 | 811 | 9.87 | 1.569 | 39 | 1221 |
| adopted, second | 236 | 4.04 | 0.915 | 1.093 | 36 | 2298 | 0.9822 | 378 | 5.57 | 1.374 | 20 | 862 |
| general_blank, second | 242 | 4.00 | 0.902 | 1.081 | 32 | 1651 | 0.9828 | 376 | 5.53 | 1.361 | 19 | 736 |
| g0_blank, second | 248 | 4.09 | 0.931 | 1.073 | 30 | 1405 | 0.9824 | 378 | 5.50 | 1.353 | 17 | 749 |
| adopted, first | 261 | 3.85 | 1.214 | 1.576 | 39 | 1391 | 0.9834 | 404 | 5.21 | 1.794 | 24 | 262 |
| general_plain, first | 276 | 3.92 | 1.244 | 1.506 | 31 | 977 | 0.9836 | 405 | 5.12 | 1.754 | 23 | 232 |
| general_blank, first | 272 | 3.85 | 1.214 | 1.477 | 29 | 1037 | 0.9834 | 402 | 5.09 | 1.744 | 22 | 265 |
| g0_blank, first | 272 | 3.80 | 1.194 | 1.442 | 30 | 1137 | 0.9835 | 401 | 5.06 | 1.729 | 22 | 345 |

(ids and raw tracklets: those that hold reference observations.) The raw tracker ids get purer (impure -26% to -38%
over the recording); the engine's over-splitting already removes most of that difference (mixed raw tracklets 44 -> 43 /
39). Fragmentation does not change: appearance does not make this tracker hold on to people longer.

### How far from the predicted box it may match, and how alike it has to look

Raw tracklets after over-splitting; each window separately and their sum (`tracklets.py grid`). `prox` is
`proximity_thresh` (appearance is used for IoU >= 1 - prox; 0.0 means anywhere), `app` is `appearance_thresh`
(cosine similarity >= 2 * app - 1).

| vectors | setting | first: mixed | impure | frag/pair | second: mixed | impure | frag/pair | both: mixed | impure | raw tracklets |
|---|---|---|---|---|---|---|---|---|---|---|
| none (adopted) | - | 24 | 262 | 5.21 | 20 | 862 | 5.57 | 44 | 1124 | 782 |
| general_blank | prox 0.5, app 0.9 | 24 | 270 | 5.21 | 22 | 758 | 5.49 | 46 | 1028 | 783 |
| general_blank | prox 0.5, app 0.8 (default) | 22 | 265 | 5.09 | 19 | 736 | 5.53 | 41 | 1001 | 778 |
| general_blank | prox 0.5, app 0.7 | 23 | 337 | 5.19 | 18 | 691 | 5.58 | 41 | 1028 | 792 |
| general_blank | prox 0.3, app 0.9 | 23 | 275 | 5.15 | 20 | 814 | 5.49 | 43 | 1089 | 780 |
| general_blank | prox 0.3, app 0.8 | 24 | 456 | 5.10 | 12 | 393 | 5.46 | 36 | 849 | 781 |
| general_blank | prox 0.3, app 0.7 | 27 | 414 | 5.20 | 12 | 589 | 5.42 | 39 | 1003 | 780 |
| general_blank | prox 0.1, app 0.9 | 23 | 275 | 5.15 | 19 | 753 | 5.49 | 42 | 1028 | 781 |
| general_blank | prox 0.1, app 0.8 | 25 | 361 | 5.17 | 11 | 543 | 5.51 | 36 | 904 | 790 |
| **general_blank** | **prox 0.1, app 0.7** | 17 | 236 | 5.29 | 9 | 427 | 5.53 | **26** | **663** | 801 |
| general_blank | prox 0.0, app 0.9 | 23 | 261 | 5.35 | 18 | 756 | 5.80 | 41 | 1017 | 820 |
| general_blank | prox 0.0, app 0.8 | 15 | 183 | 6.09 | 8 | 422 | 6.39 | 23 | 605 | 929 |
| general_blank | prox 0.0, app 0.7 | 17 | 200 | 8.80 | 14 | 497 | 9.64 | 31 | 697 | 1365 |
| g0_blank | prox 0.5, app 0.9 | 23 | 357 | 5.12 | 20 | 865 | 5.58 | 43 | 1222 | 781 |
| g0_blank | prox 0.5, app 0.8 (default) | 22 | 345 | 5.06 | 17 | 749 | 5.50 | 39 | 1094 | 779 |
| g0_blank | prox 0.5, app 0.7 | 20 | 358 | 5.05 | 17 | 779 | 5.55 | 37 | 1137 | 783 |
| g0_blank | prox 0.3, app 0.9 | 20 | 346 | 5.03 | 14 | 489 | 5.50 | 34 | 835 | 773 |
| g0_blank | prox 0.3, app 0.8 | 20 | 285 | 5.05 | 15 | 595 | 5.47 | 35 | 880 | 777 |
| g0_blank | prox 0.3, app 0.7 | 17 | 167 | 5.07 | 17 | 715 | 5.50 | 34 | 882 | 782 |
| g0_blank | prox 0.1, app 0.9 | 16 | 297 | 5.05 | 10 | 233 | 5.47 | 26 | 530 | 778 |
| g0_blank | prox 0.1, app 0.8 | 15 | 225 | 5.17 | 9 | 294 | 5.55 | 24 | 519 | 800 |
| g0_blank | prox 0.1, app 0.7 | 12 | 176 | 5.20 | 12 | 409 | 5.54 | 24 | 585 | 800 |
| g0_blank | prox 0.0, app 0.9 | 9 | 158 | 5.01 | 9 | 471 | 5.35 | 18 | 629 | 774 |
| g0_blank | prox 0.0, app 0.8 | 9 | 192 | 5.42 | 8 | 175 | 5.70 | 17 | 367 | 832 |
| g0_blank | prox 0.0, app 0.7 | 7 | 97 | 6.10 | 6 | 266 | 6.68 | 13 | 363 | 959 |

* **Generic model.** One cell stands out (prox 0.1, app 0.7: mixed 44 -> 26, impure 1124 -> 663, raw tracklets +2%). It
  is the best cell on the first window among those that keep fragmentation, and the second window - not used for
  the choice - confirms it (20 -> 9 mixed, 862 -> 427 impure). Its neighbours are weaker (36 to 43 mixed) and move
  in opposite directions on the two windows (prox 0.3, app 0.8: 456 impure on the first window, worse than no
  re-id; 393 on the second, half of it): a single slide onto a neighbour is hundreds of impure observations, and
  which slides happen changes with any setting. With no spatial gate at all (prox 0.0) and a loose appearance gate
  the tracker joins anybody who looks alike and the over-splitting then cuts everything apart (1,365 raw tracklets).
* **Fine-tuned model.** The gain is larger and does not depend on the cell: every setting with prox 0.1 gives 24 to
  26 mixed raw tracklets (44 without), on the half it has not seen 9 to 12 (20 without), with the same number of
  raw tracklets. With no spatial gate and app 0.9 it is purer still (18) at no cost in fragments.

### The three thresholds of the 2026-11-10 sweep

`track_buffer` (300, 3600) and `new_track_thresh` (0.45) change nothing with or without appearance (mixed raw tracklets
over both windows 45 / 44 / 44 without; 41 / 41 / 42 with the generic set at the default gate). A stricter
`match_thresh` adds raw tracklets (0.8: 941 instead of 782) and, with the widened gate, purer raw ids:

| vectors | setting | both windows: mixed raw tracklets | impure | raw tracklets |
|---|---|---|---|---|
| none | match 0.8 | 40 | 1017 | 941 |
| none | match 0.9 | 42 | 1307 | 820 |
| general_blank | prox 0.1, app 0.8, match 0.8 | 29 | 875 | 853 |
| general_blank | prox 0.1, app 0.8, match 0.9 | 34 | 1060 | 813 |
| g0_blank | prox 0.1, app 0.8, match 0.8 | 17 | 564 | 822 |
| g0_blank | prox 0.1, app 0.8, match 0.9 | 20 | 497 | 819 |

Nothing here argues for moving the three adopted thresholds.

## 4. What reaches the solve

The engine's own solve (`data-engine run --force autofit solve --until solve`) on a scratch copy of golden with a
variant's raw tracklets put in (`solve_check.py`; the association state removed each time; recovery held). Linked-track-level
scores against the reference over the whole recording:

| raw tracklets from | raw tracklets | tracklets | components | linked tracks | open questions | mixed linked tracks | impure | fragments/person | pair precision | pair recall | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adopted | 993 | 2322 | 1234 | 28 | 84 | 4 | 43 | 1.65 | 0.99840 | 0.9004 | 0.9673 |
| control: adopted with `track_buffer` 3600, no appearance | 998 | 2326 | 1238 | 28 | 85 | 4 | 43 | 1.65 | 0.99840 | 0.9004 | 0.9673 |
| general_blank, default gate | 1029 | 2349 | 1265 | 26 | 82 | 4 | 41 | 1.53 | 0.99829 | 0.9486 | 0.9741 |
| general_blank, prox 0.1, app 0.7 | 1083 | 2534 | 1425 | 26 | 77 | 3 | 35 | 1.53 | 0.99853 | 0.9328 | 0.9648 |
| g0_blank, default gate | 1039 | 2374 | 1305 | 25 | 82 | 3 | 38 | 1.47 | 0.99834 | 0.9304 | 0.9669 |
| g0_blank, prox 0.1, app 0.7 | 1084 | 2522 | 1440 | 25 | 77 | 3 | 36 | 1.47 | 0.99834 | 0.9500 | 0.9747 |

Second half only (the half `g0` has not seen): mixed linked tracks 2 / 3 / 2 / 2 / 2 and impure 21 / 26 / 23 / 22 / 20
in the order adopted, general default, general prox 0.1, g0 default, g0 prox 0.1 - no gain in purity there.
Open questions by kind, adopted -> general prox 0.1 -> g0 prox 0.1: association 16 -> 10 -> 7, identity link 15 ->
14 -> 12, unassigned 50 -> 52 -> 55, pose ownership 2 -> 0 -> 1, identity swap 0 -> 0 -> 1.

The control (the adopted tracker with one unrelated setting changed: five more raw tracklets, the same purity) gives the
same linked tracks and the same scores, and one more question: the solve does not move by itself, so the differences
of the re-id rows come from the raw tracklets. It is a weak control, though - its raw tracklets differ far less than any
re-id variant's (36 to 91 more raw tracklets).

What the purer raw tracklets buy after the solve: two or three linked tracks fewer for 17 people (28 -> 25 / 26), fewer
fragments per person (1.65 -> 1.47 / 1.53), pair recall 0.90 -> 0.93 to 0.95, and with the widened gate seven
questions fewer (association 16 -> 7 / 10). Purity is about the same (4 -> 3 mixed linked tracks; 43 -> 35 to 41
impure observations; nothing on the second half): Autofit's cuts and the solve's geometry already repair most of
what the raw tracklets get wrong (44 mixed raw tracklets become 4 mixed linked tracks without any appearance). The widened
gate hands the solve 9% more tracklets. The fine-tuned model ends one linked track below the generic one and otherwise
the same.

## 5. Autofit

**How it would consume vectors.** `PersonDetections.features` (one vector per detection); Autofit's tracker
(`centroid_bot_sort.get_dists`) then uses cost = min(distance cost, cosine distance / 0.5) for a track and a
detection at most `proximity_thresh` apart. Autofit's own configuration (`configs/trackers/botsort_3d.yaml`) has
`with_reid: True`, `proximity_thresh: 6.0`, `match_thresh: 25`; the engine's worker forces `with_reid` off because
the detection store holds no vectors. `autofit_worker.py` is a copy of the engine's worker that hands the vectors
over (the Autofit repository is not changed). Two things the copy cannot do from outside:

* the engine's stage tracks with Autofit's **native** tracker (C++, about eight times faster), forward and backward,
  and `autofit_native.tracker_config` refuses `with_reid` - the native tracker has no re-id. Using vectors means
  the Python tracker for both passes (an hour of recording: 11 min a pass instead of 80 s, before the cost of the
  vectors) or re-id written into the native tracker in the Autofit repository;
* the global merger's appearance cue (`ReIDMatcher`) is calibrated for another model's similarities (same person
  0.78, different 0.67) and the engine does not use global ids.

**Result** on the first 240 s (sync t < 2400; one forward pass of the Python tracker, kept detections, no hints; the
fine-tuned model has seen this stretch, so its rows are an upper bracket). A: the raw ids against the reference.
Links: pairs of simultaneous tracklets of different cameras the engine's rule would link (same single Autofit id on five
or more common instants) among all such pairs of golden's adopted solution - right / wrong. Cuts: the tracklets after
cutting the raw tracklets wherever the Autofit id changes.

| variant | tracker ids | coverage | impure | mixed ids | pair precision | pair recall | fragments/person | links right / wrong | tracklets after cuts | mixed tracklets | impure in tracklets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no vectors | 33 | 0.9766 | 37 | 3 | 0.99638 | 0.9739 | 1.71 | 1488 / 21 | 562 | 1 | 25 |
| general_blank, proximity 6 (Autofit's) | 33 | 0.9766 | 37 | 3 | 0.99638 | 0.9739 | 1.71 | 1488 / 21 | 562 | 1 | 25 |
| g0_blank, proximity 6 | 33 | 0.9766 | 37 | 3 | 0.99638 | 0.9738 | 1.71 | 1488 / 21 | 563 | 1 | 25 |
| general_blank, proximity 25 | 35 | 0.9736 | 55 | 3 | 0.99529 | 0.9714 | 1.82 | 1470 / 21 | 608 | 1 | 26 |
| g0_blank, proximity 25 | 25 | 0.9754 | 70 | 6 | 0.99498 | 0.9723 | 1.31 | 1464 / 22 | 605 | 2 | 29 |

(tracker ids: of the 240 s run; the run without vectors was over the whole recording, 54 ids, scored on the same
window - the tracker is causal; its 33 is taken from the identical proximity-6 run.) At Autofit's own proximity the
generic vectors change no assignment at all (identical for all 132,680 detections fed) and the fine-tuned ones 8
rows. With the gate at the whole matching range the fine-tuned model makes the tracks longer (1.71 -> 1.31
fragments per person, 33 -> 25 ids) and less pure (impure 37 -> 70, mixed ids 3 -> 6), and both things the engine
takes from Autofit get slightly worse. The engine does not use what improved: it takes Autofit's ids as cuts and
as simultaneous links, never across a gap. The 2048-d vectors also slow the Python tracker (0.10 s a frame
without, 0.12 to 0.50 with, on a machine that was busy with other jobs: not a clean timing).

## 6. Cost of the vectors

A tracker needs a vector for every detection it associates, so "clear views only" (the fine-tune's gate: golden
4,280 crops, felix 14,139) is no option here.

| | golden 611 s | felix hour |
|---|---|---|
| kept detections = crops to embed | 334,424 | 1,411,377 |
| of them contested (another kept box overlaps, IoU >= 0.1) | 68,114 (20%) | 316,559 (22%) |
| storage, 2048-d half precision, one set | 1.28 GB | 5.38 GB |

Measured: the model alone embeds 1,700 to 1,800 crops a second on the GPU at full precision (2,600 to 3,100 at half
precision), about 0.5 to 0.8 GB of GPU memory for one model; the pass as a whole - decoding every frame and cutting
the crops in one process per camera, three sets - ran at about 300 crops a second while the GPU was free. For the
felix hour that is about 80 minutes of wall time per pass (14 minutes of it GPU for one set), unless the crops are
cut where the frames are decoded anyway (the detect worker). Embedding only the contested detections would cut the
GPU part to a fifth, not the decoding; the tracker would then need a rule for detections without a vector.
On the CPU the model ran at 6 crops a second on the day: not an option.

## 7. What it would take, if adopted for the tracklets

* an embedding pass between detect and tracklets (generic model, others blanked without depth), and the vectors
  handed to `tracker.update`;
* `with_reid`, `proximity_thresh`, `appearance_thresh` are part of `association_tracking.parameters` in
  `cvat_labeling/prelabel_policy.json`, which the engine's recipe must equal: a policy change there and in `RECIPE`,
  with a decision-log entry;
* a confirming run on felix first (no reference there: compare tracklets, linked tracks, open questions and held joins of
  one solve with and without, on a copy);
* the generic model is the one that exists before a solve. The fine-tuned model is trained on the engine's tracks,
  so it can only serve a second tracklet pass - which makes Autofit and the association out of date (a full round)
  - and it would change the owner's rule of 2026-11-22 that this model "only orders candidates and offers guesses"
  (the tracker's ids are proposals that the engine over-splits and the solve re-joins, but they do decide which
  detections start out together). On golden it buys one linked track over the generic model after the solve.

## 8. Could not be measured, and caveats

* One recording, 17 people, ten minutes; the reference labels two frames a second.
* The raw tracklet numbers are sensitive to single events: section 3's cells differ by hundreds of impure observations
  for settings that should hardly matter. Differences of a few mixed raw tracklets between two rows are not evidence;
  the setting recommended was chosen on one window and confirmed on the other. The solve was run once per variant.
* `g0` is an upper bracket (reference identities; half of the recording seen). A model trained on the engine's own
  tracks was not trained here (no training in this experiment).
* The GPU was shared with another job that at times filled it: the embedding pass stalled for minutes at a time,
  failed once with a CUDA error and was resumed; the last 117,322 crops were embedded at half precision in batches
  of 16 and without the `general_plain` set, which therefore has vectors for the first 65% of the slots only (it is
  reported on the first window and in section 2).
* Autofit with vectors over the whole recording, with the backward pass, with hints and with the native tracker was
  not run: the Python tracker fell to 0.5 s a frame on the busy machine, and the first window - where the fine-tuned
  model is at its best - already shows no gain in what the engine uses.
* The solve check ran with the engine's native Autofit tracker forward and backward, as the stage does; the copy's
  first solve is close to golden's adopted numbers but not the same (28 linked tracks here, 29 in the live
  workspace's last round, which had gone through recovery laps).

## 9. Reproduce

    set DATA_ENGINE_CONFIG=<a site file that names the sibling repositories>
    python experiments/reid_tracking/embed.py                      (GPU; about 20 min alone; resumable)
    python experiments/reid_tracking/separation.py
    python experiments/reid_tracking/tracklets.py run              (CPU, 7 processes; about 30 s a variant)
    python experiments/reid_tracking/tracklets.py check | table | grid
    python experiments/reid_tracking/autofit_eval.py run           (Autofit's interpreter, CPU)
    python experiments/reid_tracking/autofit_eval.py table
    python experiments/reid_tracking/solve_check.py copy
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\reid_tracking\solve\site.json
    python experiments/reid_tracking/solve_check.py run adopted/full general_blank/full/prox0.1_app0.7 ...
    python experiments/reid_tracking/solve_check.py table
    python experiments/reid_tracking/cost.py
