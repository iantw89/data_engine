# The recording's own re-identification model, inside the engine (2026-11-22)

`experiments/part_appearance` found that a copy of fast-reid fine-tuned on one recording, shown each person with
the other people blanked, tells that recording's people apart far better than the general model. This experiment
moves that into the engine (`src/data_engine/reid_finetune/`, command `data-engine reid-finetune DATASET`) and asks
three things the first experiment left open:

1. Does the engine's own code reproduce the result, and does it depend on the seed?
2. What does a model trained on WRONG tracks do to the people whose tracks were wrong?
3. Does it help where the engine would use it first: the order of the candidates in re-identification questions?

Scripts: this folder (`train.py`, `eval_golden.py`, `rank_questions.py`, `check_engine_path.py`). Outputs:
`C:\data_engine_data\_scratch\reid_finetune\` (`report_*.txt` are the printed tables). The workspaces were only read.

## 1. Verdict

* **The result holds in the engine's code and does not depend on the seed.** Golden, trained on the first 300 s
  (4,072 crops of 25 engine linked tracks, two minutes), tested on the last 300 s, decisions where the other person's
  box covers 20% or more of the box: general model 92.9%, general model with the others blanked 95.4%, the
  recording's model 99.1% (three seeds: 99.1 / 99.2 / 98.6).
* **Blanking is needed when the model is used, not when it is trained.** The fine-tuned model on the plain box is
  no better than the general one once the cover passes 50% (80.5% against 85.6%); trained without any blanking but
  shown blanked crops it scores 98.9%.
* **Wrong tracks hurt exactly the people who were mixed.** Trained on tracks in which two people exchange labels
  half-way (an identity switch), the model gets 94.5% and 91.5% of the decisions between those people right, where
  a model trained on the right tracks gets 100% and 98.4%. Everyone else is nearly unaffected (97.6-98.4% against
  99.1%). So the model must not be used to check the tracks it learnt from (swap check, tracklet purity): it has
  been taught their errors.
* **In the engine's re-identification questions on felix the gain is small.** 34 open questions have a right
  earlier track the record knows. It is among the four candidates shown first in 33 with the recording's model
  (29 with fast-reid as today, 30 with motion alone), and a right track is ordered above a wrong one in 97.5% of
  481 pairs (94.8% today): the wrongly ordered pairs halve, 12 against 25. A simulated reviewer does not need
  fewer answers (section 4). Motion already puts the right track among the first four in 30 of 34, so there is
  little left for appearance to win here, and 34 questions cannot show a difference of this size reliably.
* **Adopted, as an order only:** where a workspace has a trained model, it orders the candidates
  (`RECIPE["link_ranking"]["recording_model"]`). Training stays an explicit command.

## 2. The engine's code reproduces the result (golden)

`train.py golden --half 0`, `eval_golden.py`. The decisions are those of `experiments/part_appearance`: a
detection of the last 300 s against the true person and the nearest other person, each known from up to six clear
views in the same camera 3-30 s away; 28,442 decisions, 4,451 with cover >= 0.2 (200 encounters). Accuracy in %
with a 95% interval over encounters. "blank" = the other people's body regions replaced by the mean colour.

| Model | Input | apart | cover >= 0.2 | cover >= 0.5 | all |
|---|---|---|---|---|---|
| general (fast-reid, MSMT17) | box | 98.6 | 92.9 (90.0-95.6) | 85.6 (78.5-90.8) | 97.8 |
| general | blank | 98.6 | 95.4 (92.5-97.5) | 94.5 (90.7-97.1) | 98.2 |
| recording's, seed 0 | box | 99.7 | 94.9 (91.8-97.3) | 80.5 (72.3-89.1) | 99.0 |
| recording's, seed 0 | blank | 99.7 | **99.1 (98.7-99.6)** | 98.9 (97.8-99.7) | 99.6 |
| recording's, seed 1 | blank | 99.7 | 99.2 (98.6-99.6) | 98.3 (96.9-99.4) | 99.7 |
| recording's, seed 2 | blank | 99.7 | 98.6 (97.7-99.3) | 96.6 (93.8-98.5) | 99.6 |
| trained without blanking | blank | 99.7 | 98.9 (98.1-99.5) | 98.5 (97.1-99.3) | 99.6 |
| trained without blanking | box | 99.7 | 94.6 (91.5-97.3) | 79.9 (71.5-89.5) | 98.9 |

The first two rows are the numbers of `experiments/part_appearance` (92.9 / 95.4), so the engine's crop and mask
code is the experiment's. The recording's model was trained there on 14,000 crops (99.4%); here on the 4,072 the
engine's sampling gives for 300 s (one detection of every linked track per camera every 3 s).
`check_engine_path.py`: what a round calls (`reid_finetune.model.embedder`: frames decoded, crops cut and kept,
others blanked, embeddings cached) gives the same vectors as the experiment for 292 detections (cosine 1.0000),
and a second call is served from the cache.

## 3. Trained on wrong tracks

`train.py --swap SHARE`: that share of the linked tracks exchange their labels with a linked track they coexist with,
from a random common moment on - both tracks then hold both people, as after an identity switch the engine did not
notice. `--merge SHARE`: two such linked tracks are trained as one. The wrong tracks are in the first 300 s; the
test is on the last 300 s, on decisions between exactly the people who were mixed (engine linked track -> reference
person by majority), cover >= 0.2, input blanked.

| Trained on | Wrong tracks | Decisions between the mixed people | Same decisions, model trained on right tracks | Same, general model | Decisions between other people (right tracks: 99.1) |
|---|---|---|---|---|---|
| 20% switched | 5 tracks, 4 pairs of people | 94.5% of 128 (90.1-100) | 100% | 100% | 97.6% |
| 40% switched | 9 tracks, 7 pairs of people | 91.5% of 258 (76.3-100) | 98.4% | 88.4% | 98.4% |
| 20% merged | 4 tracks, 3 pairs of people | none in the test | - | - | 98.9% |

The samples are small (4 and 7 pairs of people), but the direction is plain: the model learns the error. In one
of the two tests it is worse on those people than not fine-tuning at all. For ordering the candidates of a
question this is tolerable (a person still decides); for verifying a track it is not.

## 4. The engine's re-identification questions (felix)

`rank_questions.py felix`. The bench of `experiments/question_order`: the hour associated once with every answer
except the re-identification answers, which are taken away. That leaves 325 track starts with 5,735 candidate
earlier tracks (median 12 per question; four are shown at a time, likeliest first). The record - the last solve
with every answer - knows the right earlier track of 34 of them; of all candidates it calls 44 the same person,
869 a different person and 4,822 unknown. The model was trained on THAT solution (linked tracks without any
re-identification answer; 14,000 crops, 270 linked tracks, 3,375 of 36,315 pairs known different; no answer used as
a label), so it has not seen what it is scored on. Every method is run through `solve/link_ranking.py` as a round
would (motion + appearance, appearance limited to 6).

| Appearance | Views compared | Right track first (of 34) | Among the first 4 | Mean place | A right track above a wrong one (481 pairs) | ... by appearance alone | Similarity, all right against all wrong pairs (AUC) |
|---|---|---|---|---|---|---|---|
| none (motion only) | - | 22 | 30 | 2.00 | 92.7% | - | - |
| general, as today | clear | 24 | 29 | 1.94 | 94.8% | 90.8% of 412 | 0.914 |
| general | any | 25 | 32 | 1.74 | 96.3% | 93.1% of 481 | 0.927 |
| general, others blanked | clear | 23 | 30 | 1.91 | 94.4% | 91.5% of 412 | 0.918 |
| general, others blanked | any | 25 | 32 | 1.74 | 96.0% | 93.5% of 481 | 0.931 |
| **recording's** | clear | 25 | **33** | **1.56** | **97.5%** | **97.5% of 412** | **0.949** |
| recording's | any | 23 | 32 | 2.03 | 96.3% | 95.7% of 481 | 0.944 |
| recording's, box as it is | any | 23 | 32 | 2.00 | 96.3% | 95.8% of 481 | 0.950 |

"clear" = `link_ranking`'s clear views (most of the skeleton, not cut, not overlapped); "any" = every view 48 px
tall with five joints. Letting appearance weigh twice as much (limit 12) changes nothing (25 / 33 / 1.59).

* The recording's model on clear views is the best row in every column, by a little: four more questions with the
  right track among the first four than today, 12 wrongly ordered pairs instead of 25.
* For the recording's model, adding unclear views makes it worse, not better; for the general model it helps
  (32 instead of 29 among the first four). That second finding is about today's ranking and was not acted on here:
  it rests on the same 34 questions.
* "Right track first" is held down by candidates the record calls unknown: a candidate ranked above the right
  track may be the same person without anyone having said so.

**Simulated reviewer** (`rank_questions.py felix simulate`, the loop of `experiments/question_order`: the open
questions are asked in the engine's order, the record answers those it can, tracks are linked again, until the
record can answer no more):

| Order of candidates | Round size | Answers given | "same" | "none of these" | Questions left open | Linked tracks |
|---|---|---|---|---|---|---|
| general, as today | 40 | 39 | 30 | 9 | 291 | 312 |
| recording's | 40 | 44 | 32 | 12 | 287 | 310 |
| general, as today | 10 | 33 | 21 | 12 | 291 | 314 |
| recording's | 10 | 36 | 23 | 13 | 287 | 310 |

With the recording's order the record can answer four more questions (the right track is shown where it was not
before) and closes two to four more linked tracks, for three to five more answers. Per answer nothing is saved. The
simulation only counts questions the record can answer, so it cannot show a "same" found one round earlier.

**Golden** as a second bench says nothing: 13 track starts, 4 with a right track, every method perfect.

## 5. What it costs

| Step | Cost |
|---|---|
| Crops (decoding; kept under `evidence/reid_crops`, 196 KB each) | felix: 14,000 training crops in 17 min, 17,458 ranking crops in 10 min (seven cameras side by side; the GPU and the disk were shared with other jobs). Kept, so paid once: about 6 GB for felix |
| Fine-tuning | 1,500 steps: 115 s alone on the RTX 4090, 255-330 s while it was shared with other jobs |
| Embedding with a new model | from the kept crops: seconds (292 crops in 8 s including loading the model) |
| A round, first time | the decoding above; afterwards only crops of new tracks |

## 6. What this does not show

* One felix model (one seed) and 34 questions with a known right track. The differences in section 4 are within
  what 34 questions can produce by chance; only their direction is consistent.
* The felix tracks the model learnt from come from Autofit replayed with every reviewer answer as a hint, and the
  re-identification "different" answers shape those tracks. No "same" answer is in them.
* The model was trained once, on the solution before any re-identification answer. In use it would be trained
  again as answers arrive; that was not simulated.
* Section 3 damages a quarter to half of the tracks of a 17-person clip; real recordings have fewer wrong tracks
  and more people. The size of the harm on a real error was not measured.
* The swap check and the tracklet continuity guess were not connected to the model. `experiments/part_appearance`
  measured them offline (part colours locate a change better than the fine-tune: 88-92% against 85% of 73
  stretches), and section 3 is a reason not to.

## 7. What was adopted, and what would settle the open question

* `src/data_engine/reid_finetune/`: sampling (same = one linked track; different = coexisting linked tracks or a
  reviewer's "different"; the rest unknown), crops with the others blanked, fine-tuning, embedding with a kept crop
  store. `data-engine reid-finetune DATASET` trains on the latest solved round, with the reviewer's "different"
  answers as known negatives.
* `RECIPE["link_ranking"]["recording_model"]`: where the workspace has a model, it orders the candidates of
  re-identification questions on clear views. Without a model nothing changes.
* Not adopted: any use that verifies or cuts tracks.

The honest test of whether this saves answers is the next felix round: train the model, then every
re-identification answer given afterwards is a question the model had not seen. Recording the place each method
would have given the chosen candidate (both orders are cheap to compute) would turn each answered question into
a measurement; that is not built.

## 7a. Border-cut detections, reported poses and fragment linked tracks (added 2026-11-22)

The owner's observations: detections heavily cut by the image border often carry a whole skeleton fitted into
two legs or an arm, and the 270 linked tracks the felix model was trained on are fragments of perhaps 20-30 people.

**Cut detections** (`cut_detections.py`). A box that touches the border is let into the training sample when it
passes the rest of the gate (9 joints found, at most 20% covered, 64 px tall).

| | Count | Result |
|---|---|---|
| golden: gate-passing detections that are cut | 4,987 of 48,113 (10.4%) | engine linked track right for 4,986 (uncut: 43,115 of 43,126) |
| felix: training sample of section 4 | 997 of 14,000 cut (7.1%) | none of its crops was reported as a bad pose |
| felix: detections shown in answered tasks, reported "bad pose" | 91 | 15 cut (16.5%); of the 2,944 shown and not reported, 268 cut (9.1%) |
| felix: reported bad poses that pass the training gate | 49 of 91 | the gate counts joints; it does not see that they are wrong |

So the linked track of a cut detection is as trustworthy as any other, and a partial view of the right person is a
legitimate training example. What is less trustworthy is its skeleton: a cut detection is reported as a bad pose
about twice as often as an uncut one (5.3% against 2.8% of those shown), though most reported bad poses (76 of 91)
are not cut at all. The model never reads keypoints; the skeleton matters where it draws the mask of the other
people in a crop.

Changed in `reid_finetune`: detections a reviewer reported on are not trained on (wrong pose, the worse pose of a
duplicate, not a person, an image flagged as somebody else than its group), and a skeleton reported as wrong draws
nothing - as another person it blanks nothing, as the detection itself it protects nothing. Not built: recognising
without a reviewer that a skeleton was squeezed into a cut-off box. Reported poses before 2026-11-19 22:11
undercount.

**Fragment linked tracks.** The training never assumes that two linked tracks are different people: only pairs that
coexist (or that a reviewer called different) are negatives - 3,375 of 36,315 pairs (9%) on felix; the other 91%
are unknown and never pushed apart. What fragmentation does cost is the other side: "same" is only known within a
fragment, which is one person at one time and mostly one place, so the model is taught little about how a person
looks across places and times - exactly what a re-identification question asks. That fits the results: on golden,
where 25 linked tracks cover 17 people for whole minutes, the model is near perfect (section 2); on felix, across
fragments, it is only somewhat better than the general model (section 4, AUC 0.949 against 0.914). Each confirmed
link turns two fragments into one linked track with positives across the gap, so the model should be trained again as
answers come in; how much that gains was not measured.

## 8. Reproduce

From the repository root with `PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv\Scripts\python.exe`:

```
experiments/reid_finetune/train.py golden --out g0 --half 0                 # also --seed 1|2, --blank-share 0,
                                                                            #   --swap 0.2|0.4, --merge 0.2
experiments/reid_finetune/eval_golden.py cut
experiments/reid_finetune/eval_golden.py score g0 g0_s1 g0_s2 g0_noblank g0_merge20 g0_swap20 g0_swap40
experiments/reid_finetune/eval_golden.py score g0 --pairs-of g0_swap20      # right-track models on the mixed pairs
experiments/reid_finetune/check_engine_path.py g0
experiments/reid_finetune/rank_questions.py felix prepare
experiments/reid_finetune/rank_questions.py felix train base
experiments/reid_finetune/rank_questions.py felix rank base [--limit 12]
experiments/reid_finetune/rank_questions.py felix simulate general 40 10    # and: simulate base 40 10
experiments/reid_finetune/cut_detections.py golden                          # and: felix
```
