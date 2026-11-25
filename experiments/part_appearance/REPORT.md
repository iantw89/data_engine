# Comparing people by their own visible body parts (2026-11-22)

Question: the engine's guesses (tracklet continuity, swap check, re-identification ranking) compare people with a
general ReID embedding (fast-reid SBS R50-NL, MSMT17) of the detection box. When two people overlap, both boxes hold
both people and the embedding does not know which skeleton a crop is about. Can the pose fix that - sample only
around the keypoints of the skeleton in question that are not hidden - and is a model specific to the recording
better still?

Scripts: this folder (each documented at its top; order in section 14). Outputs:
`C:\data_engine_data\_scratch\part_appearance\`. Nothing under `src/`, `tests/`, `docs/` or the workspaces was
changed. Truth: the golden reference (`golden ...@first600s`, 17 people) and the reviewer's answers on the felix
hour (read from a scratch copy of the database taken 2026-11-21 23:44).

## 1. Verdict

* **The pose fixes the overlap problem, and a colour histogram per body part is enough to show it.** Two-candidate
  decisions on golden where the other candidate's box covers at least 20% of the query box (4,451 held-out queries,
  200 encounters): fast-reid on the box **92.9%** right, part colours **98.2%**; at 50% cover and more 85.4% against
  96.8%. With no overlap at all part colours are also ahead (99.4% against 98.7%).
* **The gain comes from sampling at the skeleton, not from colour as such**: the same histograms taken from three
  stripes of the box (no pose) score 87.5%, below fast-reid.
* **Adapting fast-reid without training helps half as much**: blanking the other people's body regions in the crop, or
  pooling its feature map over the person's own region, gives 95.4-95.8% (all variants within a point).
* **A recording-specific model is the best thing measured, for the people it was trained on.** Fine-tuning fast-reid
  for two minutes on labels the engine has for free (its own tracks at clear moments = same, tracks that coexist =
  different; no reviewer answer, no reference) on the first 300 s of golden and testing on the last 300 s: decisions
  under overlap **99.4%**, re-identification across a gap right person first in **99.8%** of galleries (fast-reid
  84%, part colours 93%), tracklet changes found at 1 false alarm per 1,000 boundaries 74% (fast-reid 10%, part
  colours 45%). A 1.6 M-parameter CNN trained from scratch on the same labels reaches 97.4% / 99.8%.
  For people it was **not** trained on it is no better than the pretrained model (section 8): it memorises the
  recording's people, which is what a per-recording model is for, and its only label source is the engine's own
  tracks.
* **On the felix hour, against the reviewer's answers** (other day, other people, nothing tuned there): swap checks
  with one "same" and one "different" candidate 43 / 47 right with fast-reid, **47 / 47** with part colours;
  re-identification, a confirmed match scored above a rejected candidate in 88% of 116 pairs with fast-reid, **95%**
  with part colours; where the reviewer marked a tracklet change, the guess lies in the marked interval in 79%
  (fast-reid) against **88-92%** of 73 stretches; judged pairs inside one tracklet AUC 0.78 against **0.92**.
  A felix-specific fine-tune (labels from the solve before any answer was applied): 47 / 47, 99% of the pairs in
  the right order, cross-camera AUC 0.98 (fast-reid 0.78), a wrongly grouped image told from its group with AUC
  0.96 (0.77).
* **What it does not change today:** the swap check's own appearance cue. Over its 10 s windows of six crops per
  camera both cues agree (the check asks 30 questions with either; 59 without). The benefit there is that part
  colours need no GPU.
* **Detection of tracklet changes without a prior hint stays weak** for every training-free method (part colours
  find 45-65% of the changes at 1-5 false alarms per 1,000 boundaries): usable as a guess inside a stretch that is
  known to change, not as an automatic purity check.

Recommendation (section 10): wire part colours into the continuity guess and the re-identification ranking now (CPU,
2 ms per crop), keep fast-reid's cue in the swap check and add part colours as its cue where there is no GPU, and
try the recording-specific fine-tune as the next experiment inside the engine, behind the same "orders and guesses
only" rule.

## 2. Methods

A detection = box + 17 keypoints. *Parts* (left and right merged): head, torso, upper arms, forearms, thighs, shins,
feet - regions around the keypoints sized by the torso length (`parts.py`; check sheet
`<scratch>/sheet_parts_golden.jpg`).

| Name | What is compared | Training |
|---|---|---|
| `reid` | fast-reid embedding of the box crop, cosine - the engine's comparison (cached GPU vectors of the engine's extraction on golden; on felix recomputed through the crop store, cosine 0.98 to the engine's vectors) | none |
| `boxhist` | Lab colour histograms of three horizontal stripes of the box | none |
| `parts_plain` | Lab histogram (6 x 7 x 7 bins) per part; a part counts when its keypoints were found (peak >= 0.3, inside the image). Two descriptors are compared by the mean Bhattacharyya agreement over the parts visible in both (for a decision: in the query and in every candidate) | none |
| `parts_occ2d` | ... and pixels under any other skeleton of the frame are dropped | none |
| `parts_occ3d` | ... and only pixels under a skeleton that is nearer to the camera (the engine's 3D track roots; box bottom where a person has no 3D) | none |
| `vote_*` | per decision: which candidate's part colours explain the query's pixels better (naive-Bayes vote) | none |
| `fr_own` | fast-reid on the crop with everything outside the person's own (grown) part regions replaced by the mean colour | none |
| `fr_noother` | fast-reid on the crop with the other people's body regions replaced by the mean colour | none |
| `fr_pool_own`, `fr_pool_noother`, `fr_updown` | fast-reid's 24 x 8 feature map of the plain crop, pooled over the own region / over everything but the others / upper and lower body separately | none |
| `lin_*` | fast-reid vectors, reduced to 256 components and whitened by the within-identity covariance of the recording (closed form, CPU) | the engine's tracks |
| `small_*` | a 1.6 M-parameter CNN trained from scratch (192 x 64 input) | the engine's tracks |
| `ft_*` | fast-reid fine-tuned (layer3, layer4, neck; 1,500 steps of 64 crops) | the engine's tracks |
| `A + B` | weighted sum of two scores (weight fitted on the tuning half) | |

Suffix of a learned model: `:plain` = box crop as it is, `:noother` = other people blanked (both seen in training).
Free labels (`finetune_reid.py`): *same* = two trusted detections (overlap <= 0.2, 9+ joints, 64+ px) of one linked track
of the engine's solution; *different* = two linked tracks with five or more common instants in `tracks3d.npz`;
linked tracks that never coexist are *unknown* and never used as negatives. No reviewer answer and no reference label
enters training (on felix see section 8 for the one way they could, and how it was closed).

Choices of the part heuristic (histogram smoothing 0.7 bins, a part needs 40% of its region and 24 pixels, equal part
weights, change window of 3 detections) were looked at on the tuning half only (`tune_parts.py`, `tune_change.py`):
none moves the result by more than a point, so the first values were kept.

## 3. Evaluation sets and splits

| Set | Truth | Size | Hold-out |
|---|---|---|---|
| Golden decisions (`build_decisions.py`) | reference person of every detection | 56,937 queries on the labelled frames (2 Hz), 7 cameras; each against the true person and the one or two nearest other people in the frame; a candidate is known from up to six clear views in the same camera 3-30 s away | tuning half 0-300 s (28,495), test half 300-600 s (28,442); a gallery never crosses the halves. Everything fitted (fusion weights, thresholds, learned models with `g0` in the name) saw only the first half |
| Golden tracklets (`eval_continuity.py`) | reference | 621 single-camera tracklets, 78 changes of person with runs of 1.5 s or more on both sides (47 tuning, 31 test), 54,154 boundaries inside one-person runs | by time, as above |
| Golden windows (`eval_reid.py`) | reference | 858 ten-second windows of 17 people, 350,109 pairs (the protocol behind the engine's ranking; `experiments/links/REPORT.md`); last 300 s only: 427 windows, 82,506 pairs | learned models are reported on the last 300 s only |
| Person hold-out (`golden_person_split.py`) | reference (decides only who is left out) | a model trained on the even-numbered people of the first half, tested on decisions between odd-numbered people of the second half, and the reverse | by person and by time |
| Felix answers (`eval_felix.py`) | the reviewer | 57 swap checks (113 judged pairs), 84 re-identifications (303 pairs), 80 cross-view matches (88 pairs), 27 continuity strips (73 change stretches), 311 judged pairs inside one tracklet, 63 images flagged "someone else" | another day and other people than anything tuned; a model trained on golden is tested here as "another recording" |

Queries of one encounter are consecutive frames, so intervals are from resampling whole encounters (camera,
person, other person).

## 4. Decisions between two or three nearby people (golden, test half)

Accuracy (%) of "which candidate is this detection" by the share of the query box that the other candidate's box
covers. `eval_decisions.py report`.

| Method | apart (0) | 0-0.2 | 0.2-0.5 | 0.5-0.8 | 0.8-1 | **>= 0.2** | all |
|---|---|---|---|---|---|---|---|
| queries | 17,325 | 6,666 | 3,799 | 581 | 71 | 4,451 | 28,442 |
| `reid` (baseline) | 98.7 | 98.8 | 94.2 | 87.3 | 70.4 | **92.9** | 97.8 |
| `boxhist` | 98.5 | 97.7 | 89.9 | 71.9 | 87.3 | 87.5 | 96.6 |
| `fr_own` | 98.3 | 98.5 | 96.0 | 95.0 | 85.9 | 95.7 | 98.0 |
| `fr_noother` | 98.7 | 98.8 | 95.5 | 95.5 | 88.7 | 95.4 | 98.2 |
| `fr_pool_own` | 98.2 | 98.6 | 96.0 | 95.5 | 88.7 | 95.8 | 97.9 |
| `fr_pool_noother` | 98.6 | 98.8 | 95.5 | 95.5 | 85.9 | 95.4 | 98.2 |
| `fr_updown` | 98.0 | 98.4 | 95.7 | 94.5 | 92.9 | 95.5 | 97.7 |
| `parts_plain` | 99.4 | 99.4 | 98.5 | 96.0 | 94.4 | 98.1 | 99.2 |
| `parts_occ2d` | 99.4 | 99.4 | 98.5 | 97.8 | 88.4 | 98.2 | 99.2 |
| `parts_occ3d` | 99.4 | 99.4 | 98.5 | 97.6 | 90.0 | **98.2** | 99.2 |
| `vote_occ3d` | 99.1 | 99.0 | 98.7 | 97.6 | 90.0 | 98.4 | 99.0 |
| `reid + parts_occ3d` | 99.6 | 99.5 | 98.9 | 97.8 | 90.0 | 98.6 | 99.4 |
| `lin_g0:noother` | 99.3 | 99.1 | 96.7 | 96.4 | 91.5 | 96.6 | 98.8 |
| `small_g0:noother` | 99.7 | 99.4 | 97.8 | 95.4 | 95.8 | 97.4 | 99.3 |
| `ft_g0:plain` | 99.8 | 99.7 | 97.1 | 85.4 | 80.3 | 95.3 | 99.1 |
| `ft_g0:noother` | 99.7 | 99.7 | 99.5 | 99.0 | 95.8 | **99.4** | 99.7 |
| `ft_g0:noother + parts_occ3d` | 99.8 | 99.8 | 99.8 | 99.0 | 95.7 | 99.6 | 99.8 |

Part methods could not compare 28 of the 28,442 queries (no part visible on both sides); they are left out of
their rows. `fr_plain` (the baseline through this experiment's crop store) gives 92.7% at >= 0.2: the crop store
costs nothing.

With 95% intervals over encounters (200 at cover >= 0.2, 90 at >= 0.5):

| Method | cover >= 0.2 | cover >= 0.5 |
|---|---|---|
| `reid` | 92.9 (89.9-95.5) | 85.4 (77.9-90.8) |
| `fr_noother` | 95.4 (92.8-97.7) | 94.8 (91.3-97.3) |
| `parts_occ3d` | 98.2 (97.2-99.1) | 96.8 (93.9-98.7) |
| `small_g0:noother` | 97.4 (94.7-99.1) | 95.4 (90.2-98.6) |
| `ft_g0:noother` | 99.4 (99.0-99.7) | 98.6 (97.1-99.6) |

Three candidates (4,205 queries at cover >= 0.2): `reid` 90.4, `fr_noother` 93.1, `parts_occ3d` 97.5,
`small_g0:noother` 96.5, `ft_g0:noother` 98.4, `ft_g0:noother + parts_occ3d` 99.1. Queries of which a person in front
hides 20% or more of the part regions (890 at cover >= 0.2): `reid` 86.7, `fr_noother` 95.4, `parts_occ3d` 97.3,
`ft_g0:noother` 98.5.

Reading:

* Of 4,447 comparable overlapped queries fast-reid gets 313 wrong and part colours 78; 35 are wrong with both.
* Masking matters more than the model: the fine-tuned model without masking (`ft_g0:plain`) is as lost as the
  pretrained one once the cover passes 50% (85.4%); with the other people blanked it is at 99.0%.
* The explicit occlusion handling adds little to part colours: keypoints found (98.1) against pixels under a nearer
  skeleton dropped (98.2); between 50% and 80% cover 96.0 against 97.6, above 80% the order reverses on 71 queries.
  The pose model's own keypoint confidence already drops most hidden parts. The 3D depth order was not better than
  dropping everything under any other skeleton (`occ2d`).
* What is left wrong with part colours (viewed, `<scratch>/sheet_decision_fail.jpg`): the skeleton itself sits on the
  other person (the pose follows the person in front), only the head is visible, or the two people wear the same
  (two men in dark shirts on neighbouring bikes account for 15 of the 59 errors at cover >= 0.3).

## 5. Where a tracklet changes person

### Golden (engine tracklets, 2 Hz, test half; `eval_continuity.py`)

A. A stretch known to change once (the change with up to 10 s of each run, cut to random lengths; 31 test stretches;
a blind guess is right within 1 s in 35%). "window": the boundary with the highest change score; "ends": every
detection is compared with the two ends of the stretch and the best split is taken (`change.segment_guess`).
Guess on the boundary / within 0.5 s / within 1 s:

| Method | window, test | ends, test | ends, tuning half (47) |
|---|---|---|---|
| `reid` | 52 / 58 / 61% | 65 / 71 / 77% | 64 / 83 / 89% |
| `fr_own` | 65 / 68 / 74% | 77 / 81 / 81% | 74 / 87 / 91% |
| `fr_noother` | 58 / 61 / 65% | 65 / 71 / 74% | 68 / 83 / 89% |
| `parts_plain` | 58 / 68 / 77% | 77 / 81 / 84% | 85 / 94 / 96% |
| `parts_occ3d` | 58 / 68 / 74% | 77 / 77 / 81% | 83 / 94 / 98% |
| `small_g0:noother` | 68 / 74 / 81% | 81 / 87 / 87% | (trained there) |
| `ft_g0:noother` | 84 / 90 / 94% | 87 / 94 / 94% | (trained there) |

B. Every boundary of every tracklet, no prior hint. Thresholds from the tuning half at 1 and 5 false alarms per 1,000
boundaries inside one-person runs (27,335 such boundaries in the test half):

| Method | false alarms per 1,000, test | changes found of 31 | AUC |
|---|---|---|---|
| `reid` | 0.7 / 3.7 | 3 (10%) / 6 (19%) | 0.965 |
| `fr_own` | 0.8 / 4.0 | 8 (26%) / 15 (48%) | 0.988 |
| `fr_noother` | 0.8 / 3.6 | 3 (10%) / 9 (29%) | 0.971 |
| `parts_plain` | 0.5 / 3.1 | 13 (42%) / 18 (58%) | 0.991 |
| `parts_occ3d` | 0.5 / 3.3 | 14 (45%) / 20 (65%) | 0.992 |
| `lin_g0:noother` | 0.7 / 2.2 | 7 (23%) / 17 (55%) | 0.981 |
| `small_g0:noother` | 1.5 / 8.1 | 18 (58%) / 25 (81%) | 0.995 |
| `ft_g0:noother` | 1.1 / 6.2 | 23 (74%) / 27 (87%) | 0.997 |

The samples are small (31 test changes). Even 1 false alarm per 1,000 boundaries is 27 false alarms against 31 real
changes in these five minutes at 2 Hz, so none of the training-free scores is an automatic purity check. The changes
they miss are again the neighbours in the same clothes (the reference moves a box between two men on adjacent
bikes while the crop does not change); their false alarms are a person appearing from behind a pillar, bending
over, or turning (`<scratch>/sheet_change_missed.jpg`, `sheet_change_false.jpg`). Longer windows, a gap at the
boundary and a contrast with each side's own spread were tried on the tuning half and did not help
(`tune_change.py`). The sum `reid + parts` is worse than parts alone here (42% at the second threshold).

### Felix (the reviewer's continuity answers, 10 Hz; `eval_felix.py continuity`)

24 strips answered "breaks" give 73 stretches of two neighbouring runs of crops (median 19 detections); the true
change lies between two shown crops, which is 57% of a stretch on average - the blind-guess rate. Ten strips have
exactly one marked change (median 68 detections, blind guess 15%).

| Method | guess inside the marked interval (window) | (ends) | one-change strips (ends) | change intervals against one-person intervals, AUC (75 / 159) |
|---|---|---|---|---|
| `reid` | 48 / 73 (66%) | 58 / 73 (79%) | 5 / 10 | 0.727 |
| `fr_noother` | 47 / 73 (64%) | 59 / 73 (81%) | 4 / 10 | 0.775 |
| `fr_own` | 57 / 73 (78%) | 60 / 73 (82%) | 5 / 10 | 0.830 |
| `parts_plain` | 60 / 73 (82%) | 67 / 73 (92%) | 7 / 10 | 0.838 |
| `parts_occ3d` | 64 / 73 (88%) | 64 / 73 (88%) | 7 / 10 | 0.851 |

Judged pairs inside one single-camera tracklet (152 "same", 159 "different", windows of 0.6 s around each judged
image; `eval_felix.py pairs`): AUC `reid` 0.777, `fr_noother` 0.812, `fr_own` 0.864, `parts_plain` 0.902,
`parts_occ3d` **0.917**.

## 6. Re-identification across a gap

### Golden (`eval_reid.py`; all 600 s for the training-free methods)

"First": the right person is the best-scored of all people at one earlier time. "Moved": the same, only where the
person's boxes in the two windows are more than a box height apart (10,348 of 23,671 galleries with any crop) - the
background in the crop is then different.

| Crops | Method | AUC same camera | AUC cross camera | first | first, moved |
|---|---|---|---|---|---|
| any (48+ px) | `reid` | 0.956 | - | 81.6% | 63.5% |
| | `fr_own` | 0.964 | - | 82.9% | 65.9% |
| | `parts_occ3d` | 0.977 | - | **92.5%** | **86.6%** |
| clear views (the engine's gate) | `reid` | 0.954 | 0.694 | 80.4% | 60.2% |
| | `fr_own` | 0.962 | 0.720 | 81.4% | 62.7% |
| | `parts_occ3d` | 0.976 | 0.787 | 91.5% | 84.1% |
| only unclear crops | `reid` | 0.916 | 0.753 | 65.7% | 47.3% |
| | `fr_own` | 0.921 | 0.790 | 66.2% | 49.4% |
| | `parts_occ3d` | 0.936 | 0.883 | 77.0% | 66.1% |

The `reid` rows reproduce `experiments/links/REPORT.md` (0.956 / 82%, 0.955 / 80%, 0.916 / 66%) and its fitted curve
(16.6 x (s - 0.46), 4.4 x (s - 0.34)). Fast-reid loses most when the person has moved (63.5% against 81.6%): part of
its similarity is the place and the pose. Part colours lose much less. The standardised sum `reid + parts` is worse
than parts alone (87.5% with any crop). Curves for part colours, same form: same camera 34 x (s - 0.82); cross
camera 8.7 x (s - 0.715) on clear views, 15.9 x (s - 0.726) on unclear ones.

Last 300 s only (427 windows, 14 people), with the models trained on the first 300 s:

| Method | first (any crop) | first, moved | only unclear crops: first | cross camera AUC (unclear) |
|---|---|---|---|---|
| `reid` | 84.2% | 67.5% | 67.5% | 0.742 |
| `parts_occ3d` | 93.4% | 87.4% | 77.9% | 0.886 |
| `lin_g0:noother` | 95.9% | 90.7% | 81.9% | 0.905 |
| `small_g0:noother` | 99.8% | 99.5% | 97.1% | 0.993 |
| `ft_g0:noother` | 99.8% | 99.7% | 99.2% | 0.998 |

### Felix (the reviewer's verdicts; `eval_felix.py groups`)

A judged image stands for the detections of its tracklet within 4 s. 84 questions, 303 judged pairs (69
"same"). "Order": among the questions with a "same" and a "different" candidate, how often the best-scored
candidate is a "same", and the share of (same, different) pairs in the right order.

| Crops | Method | AUC same camera (same / different) | AUC cross camera | best-scored is a same | same above different |
|---|---|---|---|---|---|
| any | `reid` | 0.906 (57 / 160) | 0.783 (12 / 74) | 32 / 37 | 88% of 116 |
| | `fr_own` | 0.898 | 0.810 | 33 / 37 | 89% |
| | `parts_occ3d` | 0.956 | 0.893 | 35 / 37 | **95%** |
| clear views | `reid` | 0.917 (39 / 121) | 0.831 (17 / 72) | 22 / 27 | 86% of 81 |
| | `parts_occ3d` | 0.992 | 0.801 | 25 / 27 | 91% |
| the shown image only | `reid` | 0.851 | 0.755 | 26 / 37 | 77% of 116 |
| | `parts_occ3d` | 0.971 | 0.805 | 36 / 37 | 96% |

With clear views only, 54 of the 303 pairs cannot be compared at all; with any crop all can, and part colours on any
crop (95%) order better than fast-reid on clear views (86% of the 81 comparable pairs). Across cameras part colours
are not reliably better (0.80 against 0.83 on clear views, 0.89 against 0.78 on any crop; 12-17 "same" pairs).
The baseline row is close to what the engine's own ranking measured on its 10 s windows (89% with clear views,
`experiments/links/REPORT.md`).

Cross-view matches (80 questions, 88 pairs, 78 "same"; the comparison is across cameras at one instant): AUC `reid`
0.911, `fr_own` 0.949, `parts_occ3d` 0.957 (61 / 9 pairs, any crop). Images flagged "someone else" against the rest
of their group (39 flagged and 904 unflagged images in the answers with exhaustive flags; `eval_felix.py flags`):
AUC `reid` 0.72-0.77, `fr_own` 0.76-0.83, `parts_plain` 0.80-0.87 - the comparison is mostly across cameras and, for
the training-free methods, too weak to pick out the wrong image of a group.

## 7. Swap check

**The reviewer's answers** (57 answered questions; `eval_felix.py groups`). 47 have one "same" and one "different"
candidate: 44 "stays", 3 real swaps (the other 10: both, neither, or one judged). Images as in section 6, the
reference only before the moment, the candidates only after.

| Method | right of 47 (any crop) | AUC same camera, any crop (58 / 46) | right of 47 (shown image only) |
|---|---|---|---|
| `reid` | 43 | 0.871 | 41 |
| `fr_noother` | 43 | 0.891 | 41 |
| `fr_own` | 47 | 0.952 | 43 |
| `parts_plain` | 47 | 0.984 | 47 |
| `parts_occ3d` | 47 | 0.998 | 47 |

The three real swaps are found by every method; fast-reid's four errors are "stays" it scores as swaps. The engine's
cue value (swap minus stay): part colours put the 44 stays at -0.50 ... -0.06 and the 3 swaps at +0.12 ... +0.30;
fast-reid puts four stays at +0.05 ... +0.12, next to its lowest swap (+0.15).

**The engine's own check** (`swap_cue.py`; `solve/swap_check.py` unchanged, its appearance cue replaced at run time;
the felix solution of round 19; the engine's windows: 10 s either side, six crops per camera). Thresholds for the
part cue by the engine's rule on 910 golden encounters of the first 300 s (flag -0.076, stay +0.076; fast-reid by
the same rule -0.111 / +0.111, the recipe has -0.089 / +0.043); on the 779 encounters of the last 300 s both cues say
"stay" for 98-99% of the untouched ones and "swap" for all exchanged ones.

| | no appearance cue | fast-reid (recipe thresholds) | part colours |
|---|---|---|---|
| Moments (crossing / exchange / ending) | 83 (74 / 6 / 3) | 83 | 83 |
| Verified by two independent cues | 24 | 53 | 53 |
| Review questions (flagged / unverified) | 59 (8 / 51) | 30 (6 / 24) | 30 (7 / 23) |
| Appearance says stay / swap | - | 80 / 3 | 79 / 4 |
| Injected swap at a crossing: verified (missed) | 0 / 74 | 0 / 74 | 0 / 74 |
| Injected takeover at a crossing: verified (missed) | 0 / 74 | 0 / 74 | 0 / 74 |

Over the engine's windows the two cues agree (values correlate 0.89; they differ on three moments next to the
threshold) and remove the same number of questions. Fast-reid's errors under overlap average out over 10 s and
several cameras; they show on the short windows of single judged images above. So the part cue is no reason to
change the swap check where a GPU is available; it gives the check its appearance cue where none is.

## 8. Recording-specific models: what each hold-out says

| Trained on | Tested on | Decisions, cover >= 0.2 | Re-identification, first (any crop) | Note |
|---|---|---|---|---|
| nothing (`fr_noother`) | golden, last 300 s | 95.4 | 84.2 | pretrained, others blanked |
| nothing (`parts_occ3d`) | golden, last 300 s | 98.2 | 93.4 | |
| golden first 300 s, all people (`ft_g0:noother`) | golden, last 300 s: **same people, other time** | **99.4** | **99.8** | 14,000 crops, 24 engine linked tracks, 110 s |
| ... small CNN from scratch (`small_g0:noother`) | same | 97.4 | 99.8 | 71 s |
| ... closed-form head (`lin_g0:noother`) | same | 96.6 | 95.9 | CPU |
| felix hour (`ft_felix:noother`) | golden, last 300 s: **another recording, nobody seen** | 96.9 | 92.8 | 187 felix linked tracks; its labels include the reviewer's felix answers, which is fair for a test on golden |

Hold-out by person inside golden (test half; decisions between people of one parity at cover >= 0.2;
re-identification among those people only):

| | odd-numbered people: decisions (1,044; 47 encounters) | first | even-numbered people: decisions (1,293; 40 encounters) | first |
|---|---|---|---|---|
| `reid` | 95.7 | 92.3 | 91.6 | 87.8 |
| `fr_noother` (pretrained) | 98.3 | 92.0 | 94.0 | 88.3 |
| `parts_occ3d` | 99.3 | 98.2 | 97.8 | 91.9 |
| fine-tuned, **never saw these people** | 98.2 | 91.0 | 94.4 | 83.0 |
| fine-tuned, saw them in the first half | 99.7 | 100.0 | 99.2 | 99.1 |

A model fine-tuned on 6-9 people is no better than the pretrained one on people it has not seen (and worse at
re-identification: 83.0 against 88.3); the gain is entirely for the recording's own people. Fine-tuned on a
whole other recording of the same room (felix: 187 linked tracks) it does carry over: re-identification 92.8% against
84.2%, decisions under overlap 96.9% against 95.4% - about what part colours give with no training.

**Felix, against the reviewer's answers.** The latest felix solution (round 19) already contains the reviewer's
answers (867 constraints applied), so labels taken from it leak the answers into training: a model trained that way
scored 47 / 47 and 99% and is **not reported** (its vectors are set aside as
`<scratch>/emb/answers_in_labels__felix_ftfelix`). The models below take their labels from the solution of round 17,
before any identity answer was applied, and never train on a judged detection or its 4 s window
(`--round r017 --exclude felix_rows_judged.npz`): 14,000 crops, 228 engine linked tracks. Windows of any crop;
`ftgold` is the model trained on golden (another recording).

| Method | Swap checks: right of 47 | Re-identification: AUC same / cross camera | a same above a different (116 pairs) | Cross-view AUC | Pairs inside one tracklet, AUC | Change guess inside the interval (ends, 73) | Flagged image against its group, AUC (shown image) |
|---|---|---|---|---|---|---|---|
| `reid` | 43 | 0.906 / 0.783 | 88% | 0.911 | 0.777 | 79% | 0.77 |
| `parts_occ3d` | 47 | 0.956 / 0.893 | 95% | 0.957 | 0.917 | 88% | 0.87 |
| `ftgold:noother` | 46 | 0.941 / 0.877 | 90% | 0.967 | 0.891 | 81% | 0.83 |
| `lin17:noother` | 43 | 0.963 / 0.883 | 96% | 0.971 | 0.834 | 81% | 0.81 |
| `small17:noother` | 47 | 0.990 / 0.984 | 99% | 0.971 | 0.904 | 86% | 0.92 |
| `ft17:noother` | 47 | 0.990 / 0.982 | **99%** | **0.993** | **0.942** | 85% | **0.96** |

The felix-specific fine-tune is ahead wherever the comparison crosses cameras or time (re-identification across
cameras 0.98 against 0.78 and 0.89; the wrongly grouped image 0.96 against 0.77 and 0.87). For locating a change
inside one tracklet it is not better than part colours (85% against 88%; one-change strips 6 against 7 of 10).
The people of the judged detections are in its training data (other moments, the engine's labels) - that is the
intended use, and it is why the golden person hold-out above matters.

## 9. What did not help, and what failed

* **Explicit occlusion reasoning** (other skeletons, 3D depth order): within a point of plain keypoint confidence
  for part colours; the depth order no better than treating every other skeleton as an occluder.
* **The per-decision pixel vote** (the "model specific to the decision" in its simplest form): no better than plain
  part agreement (98.4 against 98.2 under overlap, 99.0 against 99.2 overall).
* **Fitted part weights**: the fit is close to equal weights; every part helps, none carries the result (single
  parts 85-95% under overlap on the tuning half).
* **Adding fast-reid to part colours**: +0.4 points on decisions, but worse than parts alone for re-identification
  and for change detection.
* **Part-pooled fast-reid features** (upper / lower body): no better than blanking the others in the image.
* **The closed-form head on frozen vectors**: +1 point on decisions, +12 points on re-identification on the
  recording's own people; no gain on felix swap checks (43 / 47); far from fine-tuning.
* **Change detection without a hint**: weak for all training-free methods (section 5); longer windows, a gap, and a
  contrast term made it worse.
* **Appearance where two people wear the same**: no training-free method separates them; the recording-specific
  models score well on those decisions on golden, which was not checked by eye.
* **A fine-tune on few people does not generalise** (section 8).
* **Cross-camera comparison** stays the weak side of part colours (clear views on felix: 0.80).

## 10. What to wire into the engine, and where

All of it stays guesses and orders: nothing here is safe enough to join, cut or close anything (the best
training-free number is 98%, and the errors concentrate where people wear the same or the pose is on the wrong
person).

1. **Continuity guess** (`stages/solve.py: left_behind`, `human_unknowns` -> `stages/tasks.py: purity_task`). Today
   the strip shows ten evenly spaced crops and no guess. Add `change.segment_guess` on part colours over the
   stretch's detections (10 Hz): pre-mark the guessed crop, and place more of the ten crops around it. Measured:
   guess inside the reviewer's interval in 88-92% of 73 felix stretches (fast-reid 79%), 7 of 10 one-change strips
   (blind 15%), within 1 s in 81-98% on golden. Cost: descriptors for the stretch (2 ms each) and 50 ms.
2. **Re-identification ranking** (`solve/link_ranking.py: descriptors`, `similarity`, `appearance_evidence`;
   `RECIPE["link_ranking"]`). Replace the similarity by part colours and drop the clear-view gate for it (a part
   that is not visible is simply not compared): on felix every judged pair becomes comparable (54 of 303 are not
   today) and a match is above a rejected candidate in 95% instead of 88%. Curves: same camera 34 x (s - 0.82),
   cross camera 8.7 x (s - 0.715), from golden; they need the same check on the next felix answers as the present
   ones did. Keep fast-reid where the only comparison is across cameras and both tracks have clear views.
3. **Swap check** (`solve/swap_check.py: cue_appearance`, `appearance.embedder`). No change where a GPU is
   available. Without one the check has no appearance cue today: use part colours there (thresholds -0.076 / +0.076
   from golden; same questions as fast-reid on felix, no injected swap verified).
4. **An embedder for part colours next to `appearance.embedder`**: same interface (rows per camera -> cached
   descriptors per row), same frame reading (`reid._frame_iterator`), no model; 7 x 294 counts per detection,
   about 0.6 KB compressed. `parts.py`, `descriptors.py` and `change.py` are written to be lifted.
5. **Next, as an engine experiment: the recording-specific model.** After the first solve, cut the trusted
   detections of the linked tracks (about every 3 s), fine-tune fast-reid for two minutes
   (`finetune_reid.py`), embed with the others blanked. It is the only thing measured that separates people in the
   same clothes, finds most tracklet changes unprompted, and compares across cameras (felix 0.98). Open before it
   can be relied on: it learns whatever the tracks say, including their errors (section 13); it was measured on one
   golden clip and one felix hour; and `AGENTS.md` places fine-tuning in `cvat_labeling/finetuning`, so where this
   would live is the owner's decision.

## 11. Cost

| Step | Cost |
|---|---|
| Part descriptor | 1.7 ms per crop, one CPU thread (regions 0.3, histograms 1.4), all three occlusion modes at once; plus cutting the crop from a decoded frame |
| Comparison | 0.24 ms for a two-candidate decision (query + two galleries of six); 0.13 ms per boundary; 50 ms for the change guess of a 300-detection stretch |
| Frame decoding (the real cost, shared with fast-reid) | 130 frames/s sequential per camera, 0.3 s per seek |
| fast-reid, GPU (RTX 4090, float32, batch 128) | 0.85 ms per crop and pass, about 2.2 GB; the masked variants need the same part regions (3 ms per crop on one thread as written) |
| fast-reid, CPU (8 threads) | 200 ms per crop and pass |
| Fine-tune | 10-20 s to load 14,000 crops, 70-140 s for 1,500 steps (batch 64, mixed precision); GPU memory of the training not measured separately; weights 95 MB. Small CNN: 4,000 steps in 70-145 s, 6.5 MB |
| Felix hour, part colours for what a round embeds today | the engine's caches hold about 15,000 crops for the ranking and 6,000-8,000 for the swap check: under a minute of CPU on top of the decoding |
| Felix hour, recording-specific model | one decoding pass for the training sample (43,000 crops every 3 s: 14 min with four processes here), 2-3 min training, then the round's crops as today with two passes instead of one |

## 12. GPU experiments and downloads

Run on the GPU (each bounded to minutes; scripts as documented): `reid_variants.py` on golden (65,830 crops) and
felix (83,983 + 8,021), `finetune_reid.py` for `ft_g0`, `ft_g0_even`, `ft_g0_odd`, `small_g0`, `ft_gold`,
`ft_felix` (labels with the answers: used for the golden test only), `ft_felix17`, `small_felix17`, and the
embeddings with each. One seed each; no run was repeated.

Would want approved next:

* the fine-tune repeated with other seeds and step counts, and with training on plain crops only (how much of
  99.4% is the blanking during training);
* the fine-tune inside a full round on felix (does the ranking put the reviewer's matches first; does the change
  score find the tracklets the reviewer cut), retrained after each round's answers;
* one gym-wide model trained on several recordings (the felix-trained model already gives +8 points of
  re-identification on golden's unseen people).

Downloads: **none were made.** The approval to download reached this work only relayed through another agent, and a
download needs the owner's own confirmation; the results above did not depend on one. What would be worth fetching,
for the owner to confirm (sizes approximate, to be checked at the source):

| What | Source | Size | Why |
|---|---|---|---|
| KPR, keypoint-promptable ReID (ECCV 2024) weights | github.com/VlSomers/keypoint_promptable_reidentification (authors' release) | a few hundred MB | built for exactly this ambiguity (which person of a crop, given keypoints); needs the authors' torchreid fork, a package this work may not install |
| DINOv2 ViT-S/14 | huggingface.co/facebook/dinov2-small | about 90 MB | patch features pooled per body part: a part descriptor with texture, runs with the installed `transformers` |
| SAM 2 (hiera small) | huggingface.co/facebook/sam2-hiera-small | about 180 MB | real silhouettes from the keypoints instead of capsule-shaped regions; needs the `sam2` package (not installed) |

## 13. What this does not show

* One golden clip (10 min, 17 people) and one felix hour; the golden hold-out for learned models is by time (same
  people) or by person within the same ten minutes; the golden reference is provisional and the detector was
  fine-tuned on that recording.
* Golden galleries are clean (reference identities, clear views). The felix numbers use windows of the engine's own
  tracklets from the latest solution, which the reviewer's answers have already cut at confirmed changes.
* The felix answers are the questions the engine chose to ask and the images it chose to show; "unsure" answers are
  not in any sample. Single-image flags before 2026-11-19 22:11 undercount; the flag table uses the later answers.
* The recording-specific model trusts the engine's tracks. Golden's are 99.9% pure; what a model trained on tracks
  that mix two people does to exactly those two was not measured. Its felix labels come from an older solve
  (round 17) than the engine runs today.
* No end-to-end round was run with any of this: the effect on the number of questions, or on what the reviewer is
  shown first, is not measured except for the swap check (section 7).
* Colour depends on the cameras' colour processing staying put within a recording; across recordings or with
  changing light it was not tested (the comparison is always within one recording).
* One training run per model; no seed was repeated.

## 14. Reproduce

Run from the repository root with `PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv\Scripts\python.exe`; `<s>` is the
scratch folder.

```
experiments/part_appearance/extract_crops.py golden            # crops of the labelled frames (3 min)
experiments/part_appearance/describe.py golden                 # part colours (CPU)
experiments/part_appearance/reid_variants.py golden            # fast-reid variants (GPU; --device cpu works)
experiments/part_appearance/build_decisions.py
experiments/part_appearance/tune_parts.py ; tune_change.py     # tuning half only
experiments/part_appearance/finetune_reid.py golden --half 0 --out ft_g0
experiments/part_appearance/reid_variants.py golden --weights <s>\models\ft_g0.pt --out golden_ft_g0
experiments/part_appearance/finetune_reid.py golden --half 0 --arch small --steps 4000 --out small_g0
experiments/part_appearance/reid_variants.py golden --arch small --weights <s>\models\small_g0.pt --out golden_small_g0
experiments/part_appearance/linear_head.py golden --half 0 --out lin_g0
experiments/part_appearance/golden_person_split.py             # then finetune_reid.py golden --half 0 --exclude
                                                               #   <s>\golden_exclude_train_even.npz --out ft_g0_even (and odd)
experiments/part_appearance/eval_decisions.py scores ; eval_decisions.py report [--people odd|even] [--half 0]
experiments/part_appearance/eval_continuity.py ; eval_reid.py [--half 1] [--people odd|even]
experiments/part_appearance/felix_rows.py
experiments/part_appearance/extract_crops.py felix <s>\felix_rows.npz ; describe.py felix ; reid_variants.py felix
experiments/part_appearance/finetune_reid.py golden --out ft_gold      # then reid_variants.py felix --weights ... --out felix_ftgold --only plain,noother
experiments/part_appearance/finetune_reid.py felix --round r017 --exclude <s>\felix_rows_judged.npz --out ft_felix17
                                                               # then reid_variants.py felix --weights ... --out felix_ft17 --only plain,noother
                                                               # (same with --arch small -> felix_small17; linear_head.py felix --round r017 --exclude ... --out lin17)
experiments/part_appearance/eval_felix.py groups | continuity | pairs | flags
experiments/part_appearance/swap_cue.py thresholds ; swap_cue.py rows felix    # then extract / describe / embed as its docstring says
experiments/part_appearance/swap_cue.py run felix --inject 100
experiments/part_appearance/cost.py ; parts.py sheet golden
```

The printed tables of the runs behind this report are in `<s>\report_*.txt`; the job chains as they were run are
`<s>\chain1.sh` and `<s>\chain3.sh`.

## 15. KPR (keypoint-promptable ReID), added 2026-11-22

KPR (Somers et al., ECCV 2024) takes the target's keypoints as positive prompts and the other people's keypoints as negative prompts, which is this report's question built into a model. It is tested here cross-domain: the authors' demo weights (Swin-v2 base, ImageNet pretraining, trained on Occluded-PoseTrack), with no training on our data.

**Setup** (`kpr_export.py`, `kpr_embed.py`, in KPR's own environment):
- **Input:** the detection box crop resized to 256 x 128, as KPR expects.
- **Keypoints:** the detector's COCO-17 points in crop pixels, with the heatmap peak as confidence. KPR ignores points at or below `cfg.model.kpr.keypoints.vis_thresh` = 0.3, the engine's own joint gate, so the peaks were passed unchanged. Points outside the crop get confidence 0.
- **Negative prompts:** the keypoints of the other kept detections of the frame whose box touches the box widened by 12% (the same "others" as sections 2-4).
- **Output:** a foreground embedding plus eight part embeddings (512-d each) and binary part visibility.

**Variants:**
- `kpr_posneg`: positive and negative prompts (the intended use).
- `kpr_pos`: positive prompts only.
- `kpr_none`: no prompt.

**Comparison:**
- No suffix: KPR's own (`compute_distance_matrix_using_bp_features`: mean Euclidean distance of the unit part embeddings over the parts visible on both sides), with a gallery pooled per part.
- `_pairs`: the same against each gallery crop, averaged.
- `_fg`: plain cosine of the foreground embedding.
- `_cat`: plain cosine of all nine embeddings concatenated, visibility ignored.

Sets and splits are those of section 3; KPR saw none of the data, so every number is held out.

### Decisions between two or three nearby people (golden, test half)

| Method | apart (0) | 0-0.2 | 0.2-0.5 | 0.5-0.8 | 0.8-1 | **>= 0.2** | all |
|---|---|---|---|---|---|---|---|
| queries | 17,325 | 6,666 | 3,799 | 581 | 71 | 4,451 | 28,442 |
| `reid` | 98.7 | 98.8 | 94.2 | 87.3 | 70.4 | 92.9 | 97.8 |
| `fr_noother` | 98.7 | 98.8 | 95.5 | 95.5 | 88.7 | 95.4 | 98.2 |
| `parts_occ3d` | 99.4 | 99.4 | 98.5 | 97.6 | 90.0 | 98.2 | 99.2 |
| `ft_g0:noother` | 99.7 | 99.7 | 99.5 | 99.0 | 95.8 | 99.4 | 99.7 |
| `kpr_none` | 98.6 | 98.3 | 94.2 | 88.8 | 85.9 | 93.3 | 97.7 |
| `kpr_pos` | 99.2 | 99.1 | 97.6 | 95.9 | 94.4 | 97.3 | 98.9 |
| `kpr_posneg` | 99.2 | 99.1 | 97.7 | 96.2 | 97.2 | **97.5** | 98.9 |
| `kpr_posneg_pairs` | 98.6 | 98.5 | 97.0 | 94.0 | 87.3 | 96.4 | 98.3 |
| `kpr_posneg_fg` | 99.1 | 98.7 | 96.3 | 93.6 | 97.2 | 96.0 | 98.5 |
| `kpr_posneg_cat` | 99.3 | 98.9 | 96.9 | 94.5 | 94.4 | 96.5 | 98.8 |
| `kpr_none_fg` | 98.4 | 97.9 | 93.0 | 86.1 | 78.9 | 91.9 | 97.2 |
| `kpr_posneg + parts_occ3d` | 99.6 | 99.5 | 98.5 | 98.1 | 94.3 | 98.4 | 99.4 |
| `kpr_posneg + reid` | 99.4 | 99.2 | 98.0 | 96.2 | 97.2 | 97.8 | 99.1 |

With 95% intervals over encounters (200 at cover >= 0.2, 90 at >= 0.5):

| Method | cover >= 0.2 | cover >= 0.5 |
|---|---|---|
| `reid` | 92.9 (89.9-95.5) | 85.4 (77.9-90.8) |
| `kpr_none` | 93.3 (90.5-95.7) | 88.5 (84.0-92.5) |
| `kpr_pos` | 97.3 (95.6-98.7) | 95.7 (91.9-97.9) |
| `kpr_posneg` | 97.5 (95.7-98.8) | 96.3 (92.8-98.2) |
| `parts_occ3d` | 98.2 (97.2-99.1) | 96.8 (93.9-98.7) |
| `kpr_posneg + parts_occ3d` | 98.4 (97.1-99.5) | 97.7 (94.6-99.5) |

- **Three candidates** (4,205 at cover >= 0.2): `kpr_posneg` 96.7, `kpr_pos` 96.4, `kpr_none` 91.1 (`reid` 90.4, `parts_occ3d` 97.5, `ft_g0:noother` 98.4).
- **Queries hidden 20% or more by a person in front** (890): `kpr_posneg` 97.8, `kpr_none` 93.1 (`reid` 86.7, `parts_occ3d` 97.3).
- **Errors** of 4,447 comparable overlapped queries: `reid` 313, `fr_noother` 201, `kpr_posneg` 112, `parts_occ3d` 78, `ft_g0:noother` 26. KPR and part colours are both wrong on 26.

Reading:
- **The prompt is what works.** Without it KPR is fast-reid (93.3 against 92.9); with the target's keypoints it gains four points and passes the masked fast-reid variants (95.4).
- **Negative prompts add almost nothing here.** They change 6 of 4,447 decisions (all six for the better); on average the embedding barely moves (cosine 0.997 to the positive-only one).
- **KPR's own part-wise distance is the best way to compare its output**, a point or more above the plain cosines.
- **It does not pass part colours** (97.5 against 98.2, intervals overlap), except above 80% cover (97.2 against 90.0 on 71 queries).

### Re-identification across a gap (golden)

All 600 s (KPR is not trained here, so this is fair). "First" and "moved" as in section 6.

| Crops | Method | AUC same camera | AUC cross camera | first | first, moved |
|---|---|---|---|---|---|
| any | `reid` | 0.956 | - | 81.6% | 63.5% |
| | `parts_occ3d` | 0.977 | - | 92.5% | 86.6% |
| | `kpr_none` | 0.939 | - | 77.4% | 54.5% |
| | `kpr_pos` | 0.947 | - | 82.8% | 64.5% |
| | `kpr_posneg` | 0.948 | - | 82.9% | 64.7% |
| | `kpr_posneg_fg` | 0.962 | - | 84.4% | 67.1% |
| | `kpr_posneg + parts_occ3d` | 0.970 | - | 87.5% | 74.2% |
| clear views | `reid` | 0.954 | 0.694 | 80.4% | 60.2% |
| | `parts_occ3d` | 0.976 | 0.787 | 91.5% | 84.1% |
| | `kpr_posneg` | 0.945 | 0.594 | 81.6% | 61.0% |
| | `kpr_posneg_fg` | 0.957 | 0.663 | 81.8% | 61.8% |
| only unclear crops | `reid` | 0.916 | 0.753 | 65.7% | 47.3% |
| | `parts_occ3d` | 0.936 | 0.883 | 77.0% | 66.1% |
| | `kpr_posneg` | 0.898 | 0.762 | 69.2% | 48.6% |
| | `kpr_posneg_fg` | 0.920 | 0.825 | 70.6% | 50.9% |
| | `kpr_none` | 0.892 | 0.715 | 63.7% | 40.4% |

Last 300 s only (first / first-moved, any crop): `reid` 84.2 / 67.5, `kpr_posneg` 84.4 / 66.0, `kpr_posneg_fg` 86.9 / 70.8, `kpr_none` 78.6 / 55.7, `parts_occ3d` 93.4 / 87.4, `ft_g0:noother` 99.8 / 99.7.

- **Across a gap KPR is fast-reid**: 83-84% first against 82%, with the same collapse when the person has moved (65% against 64%; part colours 87%).
- **Across cameras on clear views it is worse than fast-reid** (0.59-0.66 against 0.69).
- **Here the plain foreground cosine is slightly better than the part-wise distance**, the reverse of the overlap decisions.
- **Adding it to part colours makes part colours worse** (87.5% against 92.5%).

### Where a tracklet changes person

Golden, test half (31 changes). With a hint: guess on the boundary / within 0.5 s / within 1 s. Without a hint: changes found at the thresholds for 1 and 5 false alarms per 1,000 clean boundaries.

| Method | with a hint, window | with a hint, ends | found at 1 / 5 false alarms per 1,000 | AUC |
|---|---|---|---|---|
| `reid` | 52 / 58 / 61% | 65 / 71 / 77% | 3 (10%) / 6 (19%) | 0.965 |
| `parts_occ3d` | 58 / 68 / 74% | 77 / 77 / 81% | 14 (45%) / 20 (65%) | 0.992 |
| `ft_g0:noother` | 84 / 90 / 94% | 87 / 94 / 94% | 23 (74%) / 27 (87%) | 0.997 |
| `kpr_none` | 55 / 65 / 77% | 58 / 68 / 74% | 1 (3%) / 4 (13%) | 0.966 |
| `kpr_pos` | 55 / 65 / 71% | 65 / 71 / 74% | 0 (0%) / 8 (26%) | 0.988 |
| `kpr_posneg` | 61 / 71 / 74% | 71 / 74 / 74% | 1 (3%) / 8 (26%) | 0.990 |
| `kpr_posneg_fg` | 61 / 74 / 81% | 65 / 74 / 77% | 3 (10%) / 11 (35%) | 0.975 |
| `kpr_posneg + parts_occ3d` | 65 / 71 / 81% | 77 / 77 / 81% | 12 (39%) / 16 (52%) | 0.995 |

With a hint KPR is level with fast-reid and below part colours. Without one it finds fewer changes than part colours at the false-alarm rates that matter (26% against 65%), although its AUC is high. The sum is worse than part colours alone.

### Felix, against the reviewer's answers

Windows of any crop, as in section 8; `ft17:noother` is the felix-specific fine-tune.

| Method | Swap checks: right of 47 | Re-identification: AUC same / cross camera | a same above a different (116 pairs) | Cross-view AUC | Pairs inside one tracklet, AUC | Change guess inside the interval (ends, 73) | Flagged image against its group, AUC (shown image) |
|---|---|---|---|---|---|---|---|
| `reid` | 43 | 0.906 / 0.783 | 88% | 0.911 | 0.777 | 79% | 0.77 |
| `parts_occ3d` | 47 | 0.956 / 0.893 | 95% | 0.957 | 0.917 | 88% | 0.87 |
| `ft17:noother` | 47 | 0.990 / 0.982 | 99% | 0.993 | 0.942 | 85% | 0.96 |
| `kpr_none` | 39 | 0.873 / 0.633 | 73% | 0.800 | 0.776 | 79% | 0.69 |
| `kpr_pos` | 43 | 0.909 / 0.774 | 85% | 0.885 | 0.874 | 79% | 0.81 |
| `kpr_posneg` | 43 | 0.909 / 0.786 | 84% | 0.891 | 0.879 | 82% | 0.83 |
| `kpr_posneg_fg` | 43 | 0.908 / 0.864 | 83% | 0.845 | 0.840 | 82% | 0.81 |

- **Swap checks:** same-camera AUC `kpr_posneg` 0.921 (`reid` 0.871, `parts_occ3d` 0.998).
- **Change guess, window:** `kpr_posneg` 84% (`reid` 66%, `parts_occ3d` 88%); one-change strips 6 of 10 (`reid` 5, `parts_occ3d` 7).
- **Change intervals against one-person intervals, AUC:** `kpr_posneg` 0.852, `parts_occ3d` 0.851, `reid` 0.727.

On the reviewer's questions KPR with prompts equals fast-reid on swap checks, re-identification and cross-view matches. It is between fast-reid and part colours wherever the comparison stays inside one tracklet. It is below part colours on every column, and far below the felix-specific fine-tune.

### Cost

| | KPR | for comparison |
|---|---|---|
| Model, GPU | 6.1 ms per crop and variant (batch 64, GPU otherwise nearly idle); 8-12.6 ms at batch 16 with three processes and other jobs on the GPU | fast-reid 0.85 ms |
| Preparation, CPU (the repository's own transforms and keypoint heatmaps) | 5-10 ms per crop with two threads; 58 ms with default threads on a loaded machine | part colours 1.7 ms in all |
| GPU memory | 5.2 GB peak (8.4 GB reserved) at batch 64; 1.7 GB peak (2.4 GB reserved) at batch 16 | fast-reid about 2.2 GB |
| Weights | 403 MB | fast-reid 95 MB |

All three variants of 65,830 golden and 40,916 felix crops took about 80 minutes of wall time on the shared GPU.

### Verdict

- **KPR loses to part colours on every set and is not better than fast-reid except under overlap.** Its keypoint prompt does what the paper says: it settles which person a crop is about (93.3% to 97.5% under overlap). That is the same gain the simpler adaptations give (blanking the others: 95.4%; part colours: 98.2%).
- **The embedding behind the prompt has fast-reid's weaknesses on this footage.** Across a gap, across cameras and when the person has moved it performs like fast-reid. The authors warn about cross-domain use in their demo.
- **It costs 7 to 15 times fast-reid per crop** and needs its own environment (a torchreid fork, Python patches).
- **Negative prompts and the sum with part colours are not worth their cost here.**
- **Not adopted.** The ranking of section 1 stands: part colours with no training, the recording-specific fine-tune where a GPU and trustworthy tracks are available.
- **Not tested:** KPR fine-tuned on a recording's own tracks (its training code needs its dataset format and human-parsing labels), and the SOLIDER-backbone weights from the authors' Drive folder (not downloaded). Since a two-minute fine-tune of fast-reid with the others blanked already reaches 99.4% and 99.8%, neither looks worth the effort on this evidence.

Reproduce (after sections 14's `extract_crops.py`; `<s>` is the scratch folder):

```
experiments/part_appearance/kpr_export.py golden
experiments/part_appearance/kpr_export.py felix --rows <s>\felix_rows_judged.npz
cd C:\data_engine_data\_scratch\kpr\repo      (PYTHONPATH=. MPLBACKEND=Agg WANDB_MODE=disabled HF_HUB_OFFLINE=1)
..\venv\Scripts\python.exe ..\run_safe.py <repo>\experiments\part_appearance\kpr_embed.py golden --batch 16 --threads 2
..\venv\Scripts\python.exe ..\run_safe.py <repo>\experiments\part_appearance\kpr_embed.py felix --batch 16 --threads 2
experiments/part_appearance/eval_decisions.py kpr ; eval_decisions.py report
experiments/part_appearance/eval_reid.py --only kpr [--half 1] ; eval_continuity.py --only kpr
experiments/part_appearance/eval_felix.py groups|continuity|pairs|flags --only kpr
```

The printed tables are `<s>\report_kpr_*.txt`; costs are in `<s>\kpr_emb\<store>\cost_*.json`.

Downloads and installs made for this section (approved by the owner, 2026-11-22), all under
`C:\data_engine_data\_scratch\kpr\` and none in the engine's environment:

| What | Source | Size |
|---|---|---|
| KPR code (shallow clone; one local patch of a dataclass default for Python 3.12) | github.com/VlSomers/keypoint_promptable_reidentification | 59 MB |
| `kpr_occ_pt_IN_82.34_92.33_42323828.pth.tar` (the authors' demo weights) | the Google Drive link in the repository's `demo.py` | 403 MB |
| Its own Python 3.12 environment: torch 2.9.1+cu128, torchvision, numpy 1.26, timm, albumentations 1.3.1, yacs, monai, torchmetrics, scikit-image, scikit-learn, pandas, matplotlib 3.8.4, wandb, gdown and their dependencies | PyPI, download.pytorch.org | 5.3 GB |
| `segment_anything`, `cosine_annealing_warmup` (imported by the repository) | github.com/facebookresearch/segment-anything, github.com/katsura-jp/pytorch-cosine-annealing-with-warmup | small |

The checkpoint is loaded with `torch.load(weights_only=True)` and only the three plain-data classes it holds allowed
(`run_safe.py` in that folder). KPR's code is under the Hippocratic License 3.0, which restricts use; that would
need reading before any use beyond this test.
