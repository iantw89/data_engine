# RF-DETR against the fine-tuned YOLOv8x-pose-p6 as the engine's person detector (2026-11-23/24)

The owner asked: can person recall be improved by using RF-DETR Large / XXL ("whatever largest one is") instead of
the fine-tuned yolov8x-p6, with RF-DETR fine-tuned for fairness. Experiment only: nothing in production, in
`data_management`, `cvat_labeling`, `Autofit`, the live workspaces or the label store was changed. Scripts: this
directory. Outputs: `C:\data_engine_data\_scratch\rfdetr`.

## 1. Verdict

* **The detector the engine runs today misses a quarter of the people on recordings it was not trained on, and
  most of that is the training data, not the architecture.** On 818 reviewed people of two recordings no model
  here saw, the production YOLO (curated v6) finds 75.2%. The same YOLO recipe on the curated v8 images finds 87.5%
  (+12.3 points, interval +9.9 to +14.8). On felix's own frames it finds 76% of the people the recover stage had to
  go back for; the production model finds 6% of them.
* **RF-DETR Large, fine-tuned on the same images at 1280, is better still on the reviewed images**: 91.0%, +3.4
  points over the retrained YOLO (paired interval +1.7 to +5.1) with fewer false positives (0.50 against 0.80 an
  image), the same box quality, and 1.5 times YOLO's speed through TensorRT.
* **On the engine's real frames that margin mostly disappears.** Felix windows, RF-DETR minus the retrained YOLO:
  people recovery had to go back for +0.6 points (interval -0.8 to +2.0), gaps of tracked people +3.0 (+1.9 to
  +4.1), people already detected -0.4 (-0.7 to -0.1). Golden: -1.2 points of the people already detected.
* **Recommendation: do not switch architecture now; switch the weights.** Retrain the existing YOLOv8x-pose-p6 on
  curated v8 in cvat_labeling and export it: it is a drop-in (same interface, same score scale, same speed) and
  brings nearly all of the gain. RF-DETR Large at 1280 is a credible second step - faster, Apache-2.0, a few
  points better on hard cases (people cut by the image border, crowded people) - but it needs a new detector class
  in `data_management`, thresholds re-derived for a different score scale, and it has not shown a clear gain where
  the engine measures it. Section 8 says what a switch takes.
* **Update 2026-11-24: RF-DETR 2XL, fine-tuned on the recordings' full 2048 x 1536 frames, is the first detector
  that beats the retrained YOLO where the engine measures it** (section 11). Felix: gaps of tracked people +9.9
  points (+8.8 to +11.0), people recovery had to go back for +5.2 (+3.8 to +6.7), people already detected level.
  Golden: +0.3 points of the people already detected, +5.3 of those the store misses. Reviewed test: 93.0%, +5.5
  points over the retrained YOLO. The same model fine-tuned at 1280 x 960 is no better than Large on real frames:
  **the resolution of the fine-tune, not the model size, is what closes the gap on real frames.** Cost: 2.1 times
  YOLO's detector time through TensorRT (14.2 against 6.8 ms a frame), about +0.1 - 0.3 extra boxes a frame, and
  the PML licence (owner: personal, non-commercial experimentation).

## 2. Which RF-DETR, and its licence

`rfdetr` 1.12.1 (PyPI, 2026). Detection sizes today:

| size | class | parameters | resolution | licence |
|---|---|---:|---|---|
| Nano / Small / Medium | `RFDETRNano` ... | 30.5 - 33.7 M | 384 - 576 | Apache-2.0 |
| **Large** | `RFDETRLarge` | 33.9 M | 704 x 704 | **Apache-2.0** |
| XL | `RFDETRXLarge` | 126.4 M | 700 x 700 | PML 1.0 (`rfdetr[plus]`) |
| **2XL** (the largest) | `RFDETR2XLarge` | 126.9 M | 880 x 880 | PML 1.0 (`rfdetr[plus]`) |

* **Apache-2.0** (the package, Large and smaller): free use, including commercial and self-hosted.
* **PML 1.0** (Roboflow Platform Model License, text saved as `<scratch>/PML_LICENSE.txt`): "You may only use,
  reproduce, modify, or distribute the Software if you ... have accepted and are complying with the terms ... of a
  separate platform plan, subscription, order form, or other agreement" with Roboflow; use stops when the account
  is not in good standing; usage tracking may not be bypassed. Roboflow's summary: commercial use is included when
  deployed on Roboflow, commercial self-hosting needs the Enterprise add-on. So XL / 2XL cannot be used here, even
  for an experiment, without the owner having such an agreement. ~~Not downloaded, not run.~~ On 2026-11-24 the
  owner created a Roboflow account, reviewed the licence and confirmed use for non-commercial, personal
  experimentation; 2XL was then run (section 11).
* Run instead: **RF-DETR Large**, the largest that may be used freely. (Its published COCO AP50:95 is 56.5 against
  60.1 for 2XL.) The published weights were fetched by the package into `C:\Users\iantw\.roboflow\models`.
* For comparison: Ultralytics YOLOv8 is AGPL-3.0.

Installed into a new environment, `<scratch>/venv` (torch 2.9.1+cu128, rfdetr[train,onnx] 1.12.1); no other
environment was touched.

## 3. Data, and what was trained

All from `cvat_labeling/finetuning/data/curated_v8_al` (reviewed boxes and keypoints, images 1280 x 960: the
recordings' frames scaled by 0.625), with the recording-disjoint parts of `experiments/vitpose_h/vp_release.py`:

| part | images | people | use |
|---|---:|---:|---|
| train | 440 | 3,722 | training (138 images of the first 30 s of 20250505071549; 302 active-learning images of six felix recordings) |
| val_gym + val_felix | 42 + 87 | 341 + 714 | checkpoint selection and thresholds, for both detectors |
| test_old + test_new | 55 + 47 | 448 + 370 | scoring only: two recordings (20251210, 20260429) no model here trained or selected on |

What the existing YOLO weights were trained on (`cvat_labeling/finetuning/README.md`): **production, curated v6** -
138 images / 1,056 people, all from the first 30 s of one recording (selected epoch 29 of 30); **v7_al** - those
plus 190 active-learning images, 328 / 2,699 (selected epoch 9, stopped at 41); never exported or deployed.

Trained here, on the same 440 images, selected on the same 129:

| variant | what | run |
|---|---|---|
| `yolo_v8fair_1280` | cvat_labeling's own recipe, unchanged (`train_pose.py --augment-and-select --epochs 120`: regional loss, synchronized augmentation, selection by validation end-to-end PCK), run through `train_yolo.py`, which only points the data set and the output directory at scratch | selected epoch 28, stopped at 45 by validation loss; 55 minutes |
| `rfdetr_l_ft_704` | RF-DETR Large at its own resolution; the package's recipe (AdamW 1e-4, EMA, multi-scale, effective batch 16), best validation mAP of the EMA weights | all 60 epochs, best epoch 58 (validation mAP50:95 0.633); about 100 minutes of training (plus a 3.5 hour stall when the machine was overloaded) |
| `rfdetr_l_ft_1280` | the same at 1280 x 1280 (batch 1, accumulation 16) | all 40 epochs, best epoch 37 (0.706, still rising slowly: a floor, not a ceiling); 75 minutes |

Evaluated as they are: `yolo_v6_1280` (production weights, `runs/curated_v6/weights/best.pt`, the checkpoint the
policy file names for the production model), `yolo_v7al_1280`, `yolo_coco_1280` (the published yolov8x-pose-p6),
`rfdetr_l_coco_704` / `_1280` (published RF-DETR Large, COCO class person).

**People without a pose label.** 107 training regions are people whose joints were too few for a pose label
("ignore regions"). YOLO's regional loss looks away there. A set-prediction loss cannot look away, so for RF-DETR
they are training boxes (they are people with a box): 3,829 boxes against 3,722 for YOLO. Scoring ignores these
regions for every detector. Uncertain people were already masked out of the pixels by cvat_labeling.

## 4. Recall on the reviewed images (test: 102 images, 818 people)

A person is found when a box overlaps the reviewed box with IoU >= 0.5 (one box per person, best score first).
**Operating point**: the engine keeps a YOLO box with score >= 0.2 (`RECIPE["postfilter"]`, equal to
`prelabel_policy.json`). Scores of two architectures are not on one scale, so every other variant is read at the
score where it makes as many false positives per VALIDATION image as the production YOLO does at 0.2 (0.66).
Intervals: bootstrap over images.

| variant | score | recall [95%] | false positives / image | recall at 0.25 / 0.5 / 1 FP per image | recall at any score | AP50 | against production [95%] | finds only it / only production |
|---|---:|---|---:|---|---:|---:|---|---|
| YOLO production (curated v6), 1280 | 0.200 | 0.752 [0.723, 0.781] | 0.88 | 0.674 / 0.725 / 0.760 | 0.807 | 0.777 | - | - |
| YOLO as published (COCO), 1280 | 0.240 | 0.753 [0.716, 0.791] | 0.65 | 0.647 / 0.729 / 0.769 | 0.851 | 0.812 | +0.1 [-3.4, +3.6] | 79 / 78 |
| YOLO v7_al, 1280 | 0.263 | 0.831 [0.805, 0.858] | 1.00 | 0.704 / 0.779 / 0.836 | 0.914 | 0.878 | +7.9 [+5.9, +10.0] | 73 / 8 |
| **YOLO on v8 (fair), 1280** | 0.265 | 0.875 [0.852, 0.896] | 0.79 | 0.779 / 0.841 / 0.886 | 0.925 | 0.901 | +12.3 [+9.9, +14.8] | 108 / 7 |
| YOLO on v8, run at 1920 | 0.393 | 0.815 [0.787, 0.843] | 1.02 | 0.703 / 0.774 / 0.814 | 0.922 | 0.876 | +6.4 [+3.4, +9.5] | 96 / 44 |
| RF-DETR Large as published, 704 | 0.487 | 0.652 [0.615, 0.690] | 0.40 | 0.609 / 0.669 / 0.722 | 0.872 | 0.789 | -10.0 [-13.1, -6.8] | 52 / 134 |
| RF-DETR Large as published, 1280 | 0.463 | 0.743 [0.709, 0.779] | 0.55 | 0.661 / 0.740 / 0.801 | 0.924 | 0.853 | -0.9 [-4.3, +2.5] | 77 / 84 |
| RF-DETR Large on v8, 704 | 0.454 | 0.863 [0.833, 0.890] | 0.72 | 0.754 / 0.818 / 0.880 | 0.979 | 0.912 | +11.1 [+8.2, +13.9] | 120 / 29 |
| **RF-DETR Large on v8, 1280** | 0.440 | 0.910 [0.887, 0.930] | 0.50 | 0.868 / 0.910 / 0.928 | 0.991 | 0.954 | +15.8 [+13.2, +18.4] | 137 / 8 |

**The fair comparison**, both fine-tuned on the same images, RF-DETR against `yolo_v8fair_1280` (paired):

| | recall | against the retrained YOLO [95%] | finds only it / only YOLO | false positives / image |
|---|---:|---|---|---:|
| RF-DETR Large, 704 | 0.863 | -1.2 [-3.5, +1.0] | 40 / 50 | 0.73 |
| RF-DETR Large, 1280 | 0.910 | **+3.4 [+1.7, +5.1]** | 47 / 19 | 0.50 (YOLO 0.80) |

By kind of person (recall at the operating point):

| people | production YOLO | YOLO v7_al | YOLO on v8 | RF-DETR on v8, 704 | RF-DETR on v8, 1280 |
|---|---:|---:|---:|---:|---:|
| all (818) | 0.752 | 0.831 | 0.875 | 0.863 | 0.910 |
| under 100 px tall (347) | 0.628 | 0.746 | 0.818 | 0.769 | 0.847 |
| 100 - 200 px (258) | 0.822 | 0.872 | 0.907 | 0.903 | 0.930 |
| 200 px and more (213) | 0.869 | 0.920 | 0.930 | 0.967 | 0.986 |
| half or more of the labelled body joints occluded (48) | 0.354 | 0.479 | 0.604 | 0.542 | 0.583 |
| cut by the image border (184) | 0.652 | 0.783 | 0.837 | 0.875 | 0.946 |
| crowded: another reviewed box at IoU >= 0.2 (113) | 0.628 | 0.743 | 0.841 | 0.788 | 0.903 |
| test_old (448) | 0.763 | 0.848 | 0.886 | 0.875 | 0.917 |
| test_new (370) | 0.738 | 0.811 | 0.862 | 0.849 | 0.900 |

Reading it:

* **Data first.** The production model equals the never fine-tuned COCO model on these recordings (0.752 / 0.753):
  what it learned from 30 seconds of one recording did not carry over. v7_al (+190 images) adds 7.9 points, v8
  (+112 more in this split) 12.3.
* **Resolution second.** RF-DETR at 704 loses to YOLO at 1280 on small, occluded and crowded people and wins on
  large ones; at 1280 it wins everywhere except the 48 mostly occluded people (level). The published model shows the
  same: 0.652 at 704, 0.743 at 1280 without any training.
* **Architecture third.** At equal data and equal pixel scale RF-DETR Large is +3.4 points, mainly people cut by
  the image border (+10.9) and crowded people (+6.2), and it proposes a box for 99.1% of the people at SOME score
  (YOLO: 92.5%) - its misses are a matter of score, YOLO's are people it does not propose at all.
* **YOLO at 1920** on these 1280-wide images is upsampling and is worse (0.815); see section 5 for real frames.
* **Input shape.** The 1280 model was trained on images squashed to a square. Run at 960 x 1280 without retraining
  it drops to 0.895: use it square, or train a 4:3 variant (not done).
* With IoU >= 0.3 as "found" the picture is the same (production 0.781, YOLO on v8 0.900, RF-DETR 704 0.912,
  RF-DETR 1280 0.927; `evaluation_final_iou30.txt`).
* The test is 102 images of two recordings; the reviewed boxes are corrected prelabels of the YOLO lineage, which
  favours YOLO's box convention if anything.

**Box quality** (ViTPose reads its pose from this box), people both detectors find, IoU with the reviewed box:

| against production YOLO | mean IoU | difference [95%] | IoU >= 0.75 | IoU >= 0.9 |
|---|---:|---|---:|---:|
| production YOLO itself | 0.838 | - | 0.80 | 0.36 |
| YOLO on v8 | 0.871 | +0.033 [+0.027, +0.039] | 0.88 | 0.53 |
| RF-DETR on v8, 704 | 0.851 | +0.011 [+0.004, +0.019] | 0.85 | 0.36 |
| RF-DETR on v8, 1280 | 0.872 | +0.034 [+0.027, +0.041] | 0.91 | 0.48 |
| either published model | 0.76 - 0.77 | -0.08 | 0.57 - 0.65 | 0.07 - 0.09 |

RF-DETR at 1280 against the retrained YOLO directly: 0.864 against 0.859 (+0.005, interval -0.001 to +0.012).
A model that is not fine-tuned draws COCO-style boxes, visibly looser than the reviewed convention.

**What the misses are** (`<scratch>/montage/only_*.jpg`). Only RF-DETR 1280 finds (47): legs or bodies cut by the
top border under the camera's timestamp, people half behind a post, people lying down, bodies behind a bench.
Only the retrained YOLO finds (19): mostly small people seen through the bars of a rack.

## 5. Where the engine knows a person is (real frames, 2048 x 1536)

Every detector over the same frames, written once as PNG (`engine_frames.py`): felix, three 60 s windows (sync
6000, 18000, 30000), two frames a second, 2,503 frames; golden, two 90 s windows, the reference's labelled frames,
2,520 frames. Each variant at its operating score of section 4. YOLO scales the frame to 1280 as the detect stage
does; RF-DETR to its square.

**felix** (no reference; `engine_gaps.py`). People the engine's solution (round 22) has at those instants:
*recovered* - the recover stage later read a pose there, so a visible person had been missed (1,718);
*gap* - the track has a measured 3D position, this camera should see the person by the engine's own view test and
has no detection (5,267; many of these are people hidden behind equipment, whom nobody can find);
*held* - the track has a detection of this camera (11,889). Found = IoU >= 0.3 with the expected box.

| variant | recovered | gap | held | extra boxes on nothing the store has, per frame |
|---|---:|---:|---:|---:|
| YOLO production (rerun) | 5.8% | 8.4% | 97.8% | 0.01 |
| YOLO v7_al | 71.1% | 34.3% | 94.7% | 0.38 |
| **YOLO on v8, 1280** | 75.6% | 37.6% | 96.1% | 0.44 |
| YOLO on v8, run at 1920 | 77.0% | 41.2% | 95.1% | 0.80 |
| RF-DETR on v8, 704 | 62.4% | 30.7% | 90.0% | 0.47 |
| **RF-DETR on v8, 1280** | 76.3% | 40.5% | 95.8% | 0.42 |

RF-DETR 1280 minus YOLO on v8, frame by frame (bootstrap over frames): recovered +0.6 points [-0.8, +2.0];
gap +3.0 [+1.9, +4.1]; held -0.4 [-0.7, -0.1]; extra boxes -0.03 a frame [-0.05, 0.00].

* The rerun of the production weights reproduces the stored detections (97.8% of held; the rest is presumably the
  difference between Ultralytics and the production ONNX / TensorRT path - not looked into).
* **Three quarters of what recovery had to go back for is found directly by either detector trained on v8.**
* RF-DETR at 704 would LOSE 10% of what is detected today: on a real frame a person is a third of the size they
  are for YOLO at 1280. Not a candidate.
* YOLO at 1920 buys 1 - 4 points for twice the extra boxes; the model was trained at the 1280 scale.
* **The extra boxes are mostly real people** (60 sampled for the retrained YOLO and for RF-DETR 1280,
  `<scratch>/montage/extra_felix_*.jpg`): about 50 of 60 are people the production detector does not find at all -
  lying on a bench press, bent over, behind a rack, legs at the top border; five to seven are a person seen through
  glass or as a reflection; RF-DETR's sample holds one dog. The engine has no track for these people, so the gap
  numbers understate what a better detector adds - and reflections would be new work for the post-filter.
* **Caveat.** 42 active-learning images of this very recording are in the v8 (and v7_al) training set (frames
  within 10 native frames of them were left out of the windows). The rows of v8-trained detectors are optimistic against
  the production row; the comparison between the two v8-trained detectors is not affected.

**golden** (reference boxes on labelled frames; 18,253 the stored detections have, 761 they miss):

| variant | reference people the stored detector has | ... it misses | extra boxes on nothing the store has, per frame |
|---|---:|---:|---:|
| YOLO production (rerun) | 99.2% | 6.0% | 0.00 |
| YOLO v7_al | 98.5% | 79.8% | 0.16 |
| YOLO on v8, 1280 | 98.9% | 71.0% | 0.24 |
| YOLO on v8, run at 1920 | 97.9% | 82.0% | 0.53 |
| RF-DETR on v8, 704 | 93.8% | 48.9% | 0.76 |
| RF-DETR on v8, 1280 | 97.7% | 51.1% | 0.37 |

* **Do not read the middle column as recall.** The reference's added people came from "source + v7 recall + v6
  gap-filling re-detections" (`cvat_labeling/docs/pipeline/README.md`): they are, to a large part, what the v7 YOLO
  found. A YOLO finding them again is circular; RF-DETR finding half of them and other people instead says little.
* What golden does show: RF-DETR 1280 keeps 97.7% of the people already detected against 98.9% for the retrained
  YOLO (-1.2 points, interval -1.4 to -1.0), and makes more extra boxes (+0.13 a frame). Golden's recording is also
  the one the 138 gym training images come from.

## 6. Speed and memory

TensorRT fp16 through ONNX Runtime, batch 8, input already on the GPU (`speed.py`, run in `data_management`'s
interpreter, engines cached in scratch; quiet GPU):

| detector | ms per image | images per second | GPU memory of the engine |
|---|---:|---:|---:|
| YOLOv8x-pose-p6 production ONNX, 1280 x 1280 | 6.76 | 148 | 3.2 GB |
| RF-DETR Large, 1280 x 1280 (fine-tuned) | 4.58 | 218 | 1.5 GB |
| RF-DETR Large, 960 x 1280 | 3.16 | 317 | 0.7 GB |
| RF-DETR Large, 704 x 704 | 1.06 | 943 | 0.6 GB |

* RF-DETR Large exports cleanly with the package's exporter (opset 17, about 125 MB, one file), also at the
  non-square 960 x 1280; the engines build in 1.5 - 6 minutes (YOLO's: 14 minutes).
* RF-DETR at 1280 takes 0.68 of YOLO's execution time. **Not measured in the detect pipeline** (that needs the
  detector class of section 8): YOLO is the limit of the staged pipeline with ViTPose-B (about 18 of 23.5 s on
  2,100 frames), so with RF-DETR the limit would move to decoding (about 104 frames a second) - an estimate of
  100 to 110 frames a second instead of 89; with ViTPose-H, where the GPU is the limit, roughly 55 instead of 50.
* No NMS is needed (a set-prediction model returns its top queries); the post-processing is a top-k and a box
  conversion.
* Training: RF-DETR Large took 5 - 6 GB of GPU memory at batch 2 (704) or batch 1 (1280) and 8.5 GB of commit; the
  YOLO recipe 7 GB and 12.4 GB.

## 7. What the engine uses of YOLO

`workers/detect_trt.py` runs `RefinedPoseDetector(RollingPoseDetector(yolo), vitpose)`: YOLO's boxes and scores
go on, its own keypoints are replaced by ViTPose's for every box (`live_vitpose`), and the stored keypoints, the
post-filter's pose suppression and everything after read ViTPose's. So the engine needs from its detector **boxes
and scores only** - a box-only detector fits. What is tied to YOLO is the score scale: the post-filter's floor
(0.2), the detector's own candidate floor (0.15 in `live_detection`, 0.1 in the policy), and BoT-SORT's thresholds
(0.25 / 0.1 / 0.45).

## 8. What a switch would take

**Retrained YOLO (recommended now).** A proper run in cvat_labeling on curated v8 (its own train / validation
protocol; the run here held two recordings out for validation and is an experiment), its ONNX export
(`export_model.py` / `scripts\export_live_pose.py`), `models.yolo_onnx` in the engine's site configuration, and
the policy file's model entry. Same interface and score scale; the thresholds should still be checked, because
the matched score here was 0.265 rather than 0.2 (at 0.2 it makes more false positives than today's model). As
with the pose model, a workspace should keep the detector its detections were made with (`pose_model.py` does this
for ViTPose only): detection keys are camera/frame/index over the DETECTOR's boxes, so a re-read of an existing
recording is a new detection store and a new solve - human evidence keyed on the old boxes would have to be
carried over by overlap, which nothing does today. For felix and golden that argues for staying on what they have.

**RF-DETR Large (a second step, if wanted).** In addition to the above:
* a detector class in `data_management` beside `RollingPoseDetector` (ONNX Runtime TensorRT, square input or a
  4:3 model, top-k instead of NMS, boxes and scores out, no keypoints) and `RefinedPoseDetector` accepting it;
* a fine-tuning recipe for it in cvat_labeling (this experiment's `make_data.py` / `train_rfdetr.py` are the
  starting point; decide how people without a pose label are treated; train longer than 40 epochs, and a 4:3 model);
* thresholds re-derived on its score scale: the post-filter floor (about 0.44 matched today's false positives
  here), the candidate floor, and BoT-SORT's three score thresholds - a recipe and policy change with its own
  sweep on golden;
* a decision about the prelabelling policy in cvat_labeling and the backbone registered in unified_perception
  (YOLO-pose there supplies keypoints too);
* XL / 2XL only with a Roboflow platform agreement (Enterprise add-on for self-hosting).

## 9. Not done, and caveats

* XL (2XL: section 11). RF-DETR's keypoint model (preview, Apache-2.0) was not tried.
* The detect pipeline's frames per second with RF-DETR; a whole recording through the engine with either new
  detector (tracks, linked tracks, recovery load, human questions) - the window counts are the nearest measure.
* RF-DETR at 1280 stopped at its 40-epoch cap while still improving slowly; no 4:3 model; one seed per run.
* The operating score of each variant is matched on 129 validation images; a different matching (for instance by
  boxes per frame on real video) moves every row a little.
* felix is partly in the training data of every v8-trained detector; golden's reference favours the YOLO lineage;
  the reviewed test is 102 images of two recordings.
* The post-filter's pose suppression was not applied to any variant (it needs ViTPose on every box).
* Machine: the first YOLO run was stopped by me after one epoch when free commit fell to 2 GB and was run again
  later; the RF-DETR 704 run stood almost still for 3.5 hours while the machine was overloaded.

## 10. Reproduce

    <engine venv>        python experiments/rfdetr/make_data.py
    <cvat_labeling venv> python experiments/rfdetr/train_yolo.py --name yolo_v8split_b      (from cvat_labeling/finetuning)
    <scratch venv>       python experiments/rfdetr/train_rfdetr.py --name rfdetr_l_ft_1280 --resolution 1280 --batch 1 --accum 16 --epochs 40
    <either venv>        python experiments/rfdetr/predict.py yolo|rfdetr ... --name NAME
    <engine venv>        python experiments/rfdetr/evaluate.py NAME ... [--baseline NAME --floor S] [--iou 0.3] [--montage]
    <engine venv>        python experiments/rfdetr/engine_frames.py felix --windows 6000 18000 30000 --length 600 --step 5
    <either venv>        python experiments/rfdetr/engine_predict.py felix yolo|rfdetr ... --name NAME
    <engine venv>        python experiments/rfdetr/engine_gaps.py felix NAME:SCORE ... [--pair A:S B:S] [--montage]
    <scratch venv>       python experiments/rfdetr/export_onnx.py --name N --weights CKPT --resolution 1280 --batch 8
    <data_management venv> python experiments/rfdetr/speed.py NAME=model.onnx ...

`wait_memory.py` gates a job on free commit and GPU memory (the machine was shared). Kept in
`C:\data_engine_data\_scratch\rfdetr`: `runs/` (RF-DETR checkpoints, 1.2 GB), `yolo/runs/yolo_v8split_b` (the
retrained YOLO), `onnx/`, `trt_cache/`, `predictions/`, `engine/`, `montage/`, `evaluation_final*.txt`, `logs/`,
`frames/` (the window frames as PNG, 23 GB - can be deleted and rebuilt), `venv/`.

## 11. RF-DETR 2XL (2026-11-24)

The owner accepted the PML licence for non-commercial, personal experimentation (section 2) and asked for 2XL,
compared as Large was. Then, since RF-DETR had lost ground on the real 2048 x 1536 frames, the owner asked whether
that was because it was fine-tuned at 1280. So 2XL was fine-tuned twice: at 1280 x 960 and at the frames' native size.

**Model.** `rfdetr-plus` 1.3.0 `RFDETR2XLarge` (pulled in by `rfdetr[plus]` into the scratch venv), weights
`rf-detr-xxlarge.pth` (484 MB, checksum verified) into `C:\Users\iantw\.roboflow\models`; no API key needed.
Patch 20 with two windows: image sides must be multiples of 40.

**Two runs, same 440 / 129 images, same recipe as Large** (batch 1, accumulation 16, 40 epochs, EMA, best validation
mAP of the EMA weights):

| variant | input | best epoch (of 40) | validation mAP50:95 | training time |
|---|---|---:|---:|---|
| `rfdetr_2xl_ft_960x1280` | curated v8's 1280 x 960 images, aspect kept | 37 | 0.704 | 72 minutes |
| `rfdetr_2xl_ft_native` | the same images decoded again at 2048 x 1536, centred crop 2040 x 1520 | 34 | 0.736 | 110 minutes |

(Validation mAP is measured at each run's own resolution, so the rows are not comparable.)

* **Aspect kept, no squashing.** Large was trained on 1280 x 1280 squares (the package's default
  `square_resize_div_64`). Both 2XL runs keep 4:3. This needs three settings: `square_resize_div_64=False`;
  `multi_scale="per-sample"`, because the default per-batch multi-scale resizes every batch to a square; and the
  non-square transform's long-side cap (`rfdetr.datasets.coco._COCO_MAX_SIZE`, 1333) raised at run time
  (`train_rfdetr.py --keep-aspect`, where `--resolution` is then the short side). 2XL against Large therefore
  differs in model AND in aspect.
* **A padding bias, found and fixed.**
  * Symptom: the first keep-aspect run validated 0.06 mAP50:95 below a squashed run, with the same mAP50. Its boxes
    sat 1.3 - 3.3 px too far right, more so further across the image (edge errors measured on validation; mean
    IoU 0.823 against 0.842).
  * Cause: a padded batch takes its valid-size ratios from the padding mask downsampled to the 20 px patch grid,
    which rounds by up to a patch.
  * Fix: every training image is resized to the nearest multiples of 40, so nothing is padded (`--keep-aspect`
    does this). Full frames are CROPPED at inference, never padded (`predict.py --crop`, `engine_predict.py --crop`).
  * After the fix the shift is 0.3 - 0.6 px and flat, and left / right edge errors (3.45 / 3.61 px) are as good as
    the squashed run's. The run with the bias (8 epochs) and the squashed run (5 epochs) were stopped and are not
    reported.
* **Native frames** (`make_native.py`). curated v8 stores every image scaled by 0.625, so each was decoded again
  from its video.
  * The 491 active-learning images were decoded at their `native_frame`. All matched exactly: grey difference 0.0
    against the stored image once scaled down.
  * The 180 gym images store no frame number of the video. Each was FOUND among the first 420 frames of its
    camera's video: median difference 3.8 grey levels, maximum 4.1 (JPEG), and the chosen frame is a strict minimum.
  * Training images are the centred 2040 x 1520 crop (4 px off left and right, 8 px off top and bottom), with boxes
    scaled by 1.6 and shifted. Inference cuts frames the same way.
  * The reviewed test images are scored on their native frames too (`predict.py --native --crop`); the boxes are
    scaled back to 1280 x 960 for `evaluate.py`.

**Reviewed test** (as in section 4: each variant at the score that matches production's false positives on
validation; paired against the retrained YOLO):

| variant | score | recall [95%] | FP / image on test | recall at 0.25 / 0.5 / 1 FP per image | AP50 | against the retrained YOLO [95%] | only it / only YOLO |
|---|---:|---|---:|---|---:|---|---|
| YOLO on v8 (fair), 1280 | 0.265 | 0.875 [0.853, 0.896] | 0.79 | 0.779 / 0.841 / 0.886 | 0.901 | - | - |
| RF-DETR Large on v8, 1280 (square) | 0.440 | 0.910 [0.888, 0.930] | 0.50 | 0.868 / 0.910 / 0.928 | 0.954 | +3.4 [+1.7, +5.1] | 47 / 19 |
| RF-DETR 2XL on v8, 1280 x 960 | 0.448 | 0.914 [0.892, 0.935] | 0.52 | 0.857 / 0.911 / 0.929 | 0.952 | +4.0 [+2.1, +6.1] | 53 / 20 |
| **RF-DETR 2XL on v8, native 2040 x 1520** | 0.392 | 0.930 [0.913, 0.948] | 0.75 | 0.862 / 0.913 / 0.933 | 0.963 | **+5.5 [+3.6, +7.5]** | 55 / 10 |

* 2XL 1280 x 960 minus Large: +0.6 points [-1.0, +2.1].
* Native minus 2XL 1280 x 960: +1.6 [+0.2, +3.0], or +1.8 [+0.7, +3.1] at IoU 0.3.
* **Caveat:** on test, the native model makes more false positives than its validation-matched score predicted
  (0.75 an image against 0.52). At equal false positives per image the two 2XL runs are nearly level (0.913 / 0.911
  at 0.5 an image). So most of native's gain on the reviewed images is a looser operating point. The signs that do
  not depend on a threshold are its AP50 (0.963 against 0.952) and its box quality.

| people | YOLO on v8 | Large 1280 | 2XL 1280 x 960 | 2XL native |
|---|---:|---:|---:|---:|
| all (818) | 0.875 | 0.910 | 0.914 | 0.930 |
| under 100 px tall (347) | 0.818 | 0.847 | 0.847 | **0.893** |
| 100 - 200 px (258) | 0.907 | 0.930 | 0.946 | 0.938 |
| 200 px and more (213) | 0.930 | 0.986 | 0.986 | 0.981 |
| half or more of the labelled body joints occluded (48) | 0.604 | 0.583 | 0.646 | 0.667 |
| cut by the image border (184) | 0.837 | 0.946 | 0.940 | **0.973** |
| crowded (113) | 0.841 | 0.903 | 0.867 | 0.876 |

Box quality against production YOLO, on the people both find (mean IoU; share at IoU >= 0.9):

| variant | mean IoU | share >= 0.9 |
|---|---:|---:|
| retrained YOLO | 0.871 | 0.53 |
| Large | 0.872 | 0.48 |
| 2XL 1280 x 960 | 0.868 | 0.48 |
| **2XL native** | 0.875 | 0.52 |

**Engine frames** (section 5's windows; found = IoU >= 0.3; each variant at its operating score). Large and the
1280 x 960 model see each frame scaled down; native sees it cropped to 2040 x 1520, with nothing resized:

| variant | felix recovered | felix gap | felix held | felix extra / frame | golden: stored has it | golden: stored misses it | golden extra / frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO on v8, 1280 | 75.6% | 37.6% | 96.1% | 0.44 | 98.9% | 71.0% | 0.24 |
| RF-DETR Large, 1280 (square) | 76.3% | 40.5% | 95.8% | 0.42 | 97.7% | 51.1% | 0.37 |
| RF-DETR 2XL, 1280 x 960 | 76.8% | 40.8% | 95.3% | 0.49 | 98.6% | 69.8% | 0.44 |
| **RF-DETR 2XL, native** | **80.8%** | **47.5%** | **96.2%** | 0.55 | **99.2%** | **76.2%** | 0.58 |

Paired, frame by frame (95% intervals, bootstrap over frames):

| | felix recovered | felix gap | felix held | golden: has | golden: misses | extra / frame (felix; golden) |
|---|---|---|---|---|---|---|
| 2XL native minus YOLO on v8 | +5.2 [+3.8, +6.7] | +9.9 [+8.8, +11.0] | +0.0 [-0.3, +0.3] | +0.3 [+0.1, +0.5] | +5.3 [+1.5, +9.2] | +0.11; +0.34 |
| 2XL native minus 2XL 1280 x 960 | +4.0 [+2.8, +5.3] | +6.7 [+5.8, +7.7] | +0.9 [+0.6, +1.2] | +0.6 [+0.4, +0.7] | +6.4 [+3.5, +9.4] | +0.07; +0.14 |
| 2XL 1280 x 960 minus YOLO on v8 | +1.2 [-0.2, +2.7] | +3.2 [+2.0, +4.4] | -0.9 [-1.2, -0.6] | -0.3 [-0.5, -0.1] | -1.2 [-5.2, +2.8] | +0.04; +0.20 |
| 2XL 1280 x 960 minus Large 1280 | +0.6 [-0.6, +1.6] | +0.3 [-0.8, +1.3] | -0.5 [-0.8, -0.2] | +0.9 [+0.7, +1.1] | +18.7 [+15.2, +22.1] | +0.07; +0.08 |

* **The owner's hypothesis holds.** With the same model and data, fine-tuning and running at native resolution
  adds 4 - 7 points on felix and 6 points of golden's missed people. It is also the only RF-DETR variant that loses
  none of what is detected today: held is level with the retrained YOLO, while the 1280 models lose 0.4 - 0.9.
* **2XL at 1280 x 960 is Large again** on felix: level on recovered and gap, -0.5 on held. On golden it is far
  better than Large on the people the store misses (+18.7). The likely cause is the aspect (Large squashed the
  frames into a square, 2XL kept 4:3) rather than the size, but the two were not separated here.
* **Extra boxes rise** with recall: native makes +0.11 a frame on felix and +0.34 on golden against the retrained
  YOLO. Section 5's samples found most extras to be real people the engine has no track for, and some reflections.
  This model's extras were NOT sampled.
* Section 5's caveats apply: felix is partly in the training data, and golden's reference favours the YOLO lineage.
  Neither affects the comparison between the RF-DETR rows. Against YOLO, golden's "misses" column is circular in
  YOLO's favour, and native still leads it.

**Speed** (TensorRT fp16 through ONNX Runtime, batch 8, input on the GPU, `speed.py`, quiet GPU, exclusive gpuq job;
`<scratch>/speed_2xl.json`):

| detector | ms per image | images per second | GPU memory of the engine | engine build |
|---|---:|---:|---:|---:|
| YOLOv8x-pose-p6 production ONNX, 1280 x 1280 | 6.78 | 148 | 3.2 GB | cached |
| RF-DETR Large, 1280 x 1280 | 4.61 | 217 | 1.2 GB | cached |
| RF-DETR 2XL, 960 x 1280 | 4.54 | 220 | 1.5 GB | 1.6 minutes |
| **RF-DETR 2XL, 1520 x 2040 (native crop)** | **14.22** | **70** | 1.9 GB | 36 minutes |

* 2XL at 960 x 1280 runs as fast as Large at 1280 x 1280 (fewer pixels make up for the bigger model).
* **2XL native takes 2.1 times YOLO's time** per frame (3.1 times Large's). Exports are about 465 MB each (opset 17,
  one file). Building the native engine took 36 minutes and briefly held about 21 GB of GPU memory (TensorRT trying
  tactics); the built engine needs 1.9 GB.
* Estimate for the detect pipeline (not measured; section 6's figures): with ViTPose-B, YOLO takes about 18 of 23.5
  s on 2,100 frames, so 2XL native would take about 38 s - roughly 55 frames a second instead of 89, the detector
  becoming the limit. With ViTPose-H, roughly 35 instead of 50. Per hour of a seven-camera recording at 30 fps,
  if every frame is detected: 7 x 30 x 3,600 / 55 = about 3.8 hours of detect against 2.4 at 89.

**What a switch to 2XL native would take**, beyond section 8's list for Large:
* a 4:3 detector at 2040 x 1520 (crop 4 / 8 px, never pad);
* the PML licence (non-commercial here; commercial self-hosting needs Roboflow's Enterprise add-on);
* its speed in the detect pipeline.

Not measured: a whole recording through the engine with it.

Reproduce (in addition to section 10):

    <scratch venv> python experiments/rfdetr/train_rfdetr.py --name rfdetr_2xl_ft_960x1280 --size 2xlarge --batch 1 --accum 16 --epochs 40 --keep-aspect --resolution 960
    <engine venv>  python experiments/rfdetr/make_native.py
    <scratch venv> python experiments/rfdetr/train_rfdetr.py --name rfdetr_2xl_ft_native --size 2xlarge --batch 1 --accum 16 --epochs 40 --keep-aspect --resolution 1520 --data data_coco_native
    <scratch venv> python experiments/rfdetr/predict.py rfdetr --size 2xlarge --weights CKPT --resolution 1520 --native --crop --name rfdetr_2xl_ft_native
    <scratch venv> python experiments/rfdetr/engine_predict.py felix rfdetr --size 2xlarge --weights CKPT --resolution 1520 --crop --name rfdetr_2xl_ft_native

The whole sequence is `<scratch>/chain_2xl_aspect.ps1`; export and speed are `<scratch>/speed_2xl.ps1` (run
through gpuq). Kept in scratch until this is settled, both rebuildable: `frames/` (23 GB) and `native/` (the 2048
frames).
