# ViTPose-B against ViTPose-H as the engine's pose refiner (2026-11-23)

The owner asked: compare the refiner the engine uses now - ViTPose-Base, fine-tuned ("curated v6"), 256x192,
run through TensorRT by `data_management/live_vitpose.py` - with ViT-H, fine-tuned if fine-tuning helped, and
make the detect stage as fast as it can be. Nothing in production was changed. Everything ran on the owner's
GPU while other jobs used it (section 8 says what that cost).

Scripts: this directory. `vp_experiment.py` (evaluation and fine-tunes), `export_onnx.py`, `summarize.py`,
`step_timing.py`, `profile_detect.py`, `trt_parity.py`, `multiview_consistency.py`.
Outputs: `C:\data_engine_data\_scratch\vitpose_h\runs` (tables for every model: `runs\summary_all.txt`).

## 1. Verdict

* **H+ is better, by a real but moderate margin.** On people of recordings no model saw (felix test, 448
  people, 3,910 joints) the share of body joints off by more than 10% of the box goes from 4.5% (current B)
  to 2.2% (H+ fine-tuned with the curated v6 recipe) and to 1.6% for an H+ fine-tune that also saw felix
  images (stopped early). The gain sits in occluded joints, ankles, small people and boxes cut by the border.
* **At the engine's level the effect is about one point.** With the same boxes, the engine's triangulation
  accepts 92.4% of body joints with the current model and 93.1-93.5% with H+ on felix (96.8% -> 97.2-97.6% on
  golden). B retrained with felix images (v7) reaches the same share (93.3% / 97.5%) at no runtime cost.
* **It costs 1.8 times the detect time** of B once the frame-staging change below is in (85 against 47
  minutes for a one-hour, 7-camera recording; today's worker: 70), and four to five times the recovery
  stage's pose time.
* **My recommendation: not compelling enough to switch the engine to H+ now.** Take the two cheap steps first:
  the staging change (51% faster, identical output) and a B fine-tune on v7 (about half of H+'s gain on the
  test, the same gain in triangulated joints, same speed). If a larger model is still wanted after that, L+ is
  the better trade than H+ as far as measured: as published it equals H+ on the test (0.975 both) at 62
  against 49 frames per second and fits one ONNX file; its fine-tune did not finish (section 8).
* Existing datasets (felix) should not be switched in either case (section 7).

## 2. How curated v6 was trained and scored

`cvat_labeling/finetuning/vitpose/experiment.py`, run of 2026-11-01
(`C:\cvat_labeling_data\20250505071549\pilot\vitpose_curated_v6_20261101\training`):

* **Data** `finetuning/data/curated_v6`: 180 reviewed images of the recording 20250505071549 (six cameras, the
  first 30 s, one image a second). Train 138 images / 1,056 people (frames 0..220); validation 42 images / 341
  people (frames 240..300, one frame of buffer). No test set.
* **Model** `usyd-community/vitpose-base-simple` (COCO), whole network trained: AdamW, 2e-5 backbone / 2e-4
  head, batch 16, at most 40 epochs, cosine to 10%, stop after 10 epochs without a lower validation loss. The
  checkpoint kept is the one with the highest validation PCK on the detector's boxes.
* **Metric**: annotated body joints (COCO 5..16), visible or occluded. A joint counts when it is within 10% of
  the diagonal of the person's reviewed box (PCK@.10); also the mean error in px (1280x960 images).
  *Oracle*: the reviewed boxes. *Detector*: the boxes of the curated v6 YOLO, the same for every model; a
  missed person counts as missed joints, so recall cannot change with the pose model.
* **Did fine-tuning help B?** On its own site, yes: oracle PCK@.10 0.924 -> 0.982, 5.2 -> 2.7 px. On felix
  people it did not move PCK@.10 at all (0.955 both; mean error 4.17 -> 3.72 px): it learned the site.

`vp_experiment.py` imports that script's own functions (crop: box padded to 3:4, x1.25, 256x192; augmentation;
loss; HF decode; metric), so the numbers are comparable; B fine-tuned reproduces that run to the digit
(0.9817 oracle / 0.9114 detector).

## 3. Models and data

* **H** is ViTPose+-H (`usyd-community/vitpose-plus-huge`, Apache-2.0), the only published H in this format:
  one backbone trained on six datasets with one expert per dataset; the COCO body expert (index 0) is used.
  Also downloaded: ViTPose+-L and -B. Revisions: `hf_download\downloads.json`.
* **v6** = curated v6 train (above). The owner's condition "fine-tuned, if that improved performance" holds on
  v6's validation, so H+ was fine-tuned with the same recipe on v6.
* **v7** = `curated_v7_al` train: v6 plus 190 active-learning images (1,643 people) of nine felix recordings.
  Both are reported because the v6 fine-tune only helps on its own site, while the engine's datasets are
  felix: v7 is what a fine-tune for the engine would use.
* **val** - curated v6 validation, 341 people / 3,161 joints. No model was trained on these images, but every
  fine-tuned checkpoint here (curated v6 itself too) was *selected* on them: optimistic for fine-tunes.
* **test** - the `test` split of `curated_v7_al`: 448 people / 3,910 joints in 55 images drawn at random from
  two felix recordings (20251210, 20260429). No model here was trained or selected on these images or
  recordings. **Label bias:** its labels are reviewed prelabels of the curated v6 models: 20% of its joints lie
  within 0.5 px of what the current B outputs, 7% for the pretrained models. At fine thresholds the set
  favours the current model; the gains of the others are, if anything, understated.

## 4. Accuracy

Oracle boxes: PCK@.10 / PCK@.05 / mean px. "det": PCK@.10 on the detector's boxes, missed people included.

| model | fine-tuned on | val .10 | val .05 | val px | val det | test .10 | test .05 | test px | test det |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B pretrained | - | 0.924 | 0.861 | 5.22 | 0.883 | 0.955 | 0.891 | 4.17 | 0.844 |
| **B fine-tuned (current)** | v6 | 0.982 | 0.946 | 2.71 | 0.911 | 0.955 | 0.899 | 3.72 | 0.844 |
| B fine-tuned | v7 | 0.981 | 0.942 | 3.05 | 0.913 | 0.965 | 0.918 | 3.57 | 0.848 |
| B fine-tuned, lowest-loss checkpoint | v7 | 0.982 | 0.943 | 2.85 | 0.910 | 0.972 | 0.924 | 3.37 | 0.849 |
| B+ pretrained | - | 0.937 | 0.877 | 4.70 | 0.894 | 0.966 | 0.908 | 3.68 | 0.851 |
| L+ pretrained | - | 0.949 | 0.898 | 4.21 | 0.897 | 0.975 | 0.925 | 3.30 | 0.853 |
| H+ pretrained | - | 0.949 | 0.889 | 4.32 | 0.901 | 0.975 | 0.923 | 3.33 | 0.854 |
| **H+ fine-tuned** | v6 | 0.992 | 0.961 | 2.33 | 0.915 | 0.978 | 0.931 | 3.14 | 0.858 |
| H+ fine-tuned, lowest-loss checkpoint | v6 | 0.992 | 0.962 | 2.30 | 0.913 | 0.974 | 0.925 | 3.24 | 0.856 |
| H+ fine-tuned, stopped at epoch 5: epoch 1 | v7 | 0.989 | 0.947 | 2.68 | 0.917 | 0.983 | 0.944 | 2.90 | 0.858 |
| H+ fine-tuned, stopped at epoch 5: epoch 4 | v7 | 0.990 | 0.960 | 2.43 | 0.915 | 0.984 | 0.946 | 2.85 | 0.860 |

The four models asked for are B pretrained, B fine-tuned (v6), H+ pretrained, H+ fine-tuned (v6: 23 epochs,
30 minutes, checkpoint of epoch 8 by the same rule).

Paired on the same joints, oracle boxes (95% interval by bootstrap over joints; joints of one person are not
independent, so read the intervals as optimistic):

| comparison | set | PCK@.10 | mean px | joints lost / gained |
|---|---|---|---|---|
| H+ fine-tuned (v6) - B current | test | +2.3 points [+1.8, +2.9] | -0.58 [-0.81, -0.37] | 24 / 115 |
| H+ fine-tuned (v6) - B current | val | +1.0 [+0.5, +1.5] | -0.38 [-0.53, -0.24] | 13 / 44 |
| H+ pretrained - B current | test | +2.0 [+1.4, +2.6] | -0.40 [-0.63, -0.18] | 29 / 107 |
| H+ pretrained - B current | val | -3.3 [-4.1, -2.4] | +1.61 | 138 / 34 |
| B fine-tuned (v7, lowest loss) - B current | test | +1.7 [+1.2, +2.3] | -0.35 [-0.53, -0.18] | 34 / 101 |
| H+ (v7, epoch 4) - B current | test | +2.9 [+2.3, +3.5] | -0.88 [-1.11, -0.66] | 17 / 130 |
| H+ (v7, epoch 4) - B (v7, lowest loss) | test | +1.2 [+0.7, +1.7] | -0.52 [-0.72, -0.35] | 26 / 72 |
| H+ fine-tuned (v6) - L+ pretrained | test | +0.3 [-0.2, +0.8] | -0.17 | 43 / 54 |
| H+ pretrained - L+ pretrained | test | -0.05 [-0.5, +0.4] | +0.02 | 33 / 31 |

Where H+ fine-tuned (v6) differs from the current B, test: occluded joints 0.899 -> 0.958; ankles 0.934 ->
0.984; people under 100 px tall 0.917 -> 0.955; boxes at the image border 0.930 -> 0.966; hips 0.945 -> 0.974.
Val: occluded 0.955 -> 0.983.

Reading it:

* Size alone, without fine-tuning, already beats the current model on another site (H+ and L+ as published:
  +2.0 points on felix), and loses to it on its own site (-3.3 on val).
* Fine-tuning H+ on v6 adds what it added for B on val (0.949 -> 0.992) and nearly nothing on felix (+0.3,
  interval includes 0) - the same pattern as B.
* Felix images in training help both sizes. The two checkpoints of the one B v7 run differ by 0.7 points on
  the test: that is the selection noise on 448 people. H+ on v7 after 4 of at most 40 epochs is the best row.
* On the detector's boxes everything is compressed (0.844 -> 0.858-0.860), because the 11-12% of joints lost
  there belong to people YOLO did not find; no pose model recovers those.
* The test is 55 images of two recordings.

**Through the production path** (`trt_parity.py`: exported ONNX, TensorRT fp16, GPU crop kernel, production
decode; oracle boxes): B current val 0.981 / test 0.954 (2.74 / 3.72 px); H+ pretrained 0.947 / 0.975;
H+ fine-tuned (v6) 0.991 / 0.978 (2.35 / 3.13 px). The same as the Hugging Face path to within 0.002:
the export and half precision lose nothing.

## 5. Without labels: do the joints of one person agree across cameras?

`multiview_consistency.py`: a 60 s window of a solved workspace; every (identity, instant) seen by two or more
cameras, with the boxes the detector stored; every model reads the same boxes; the body joints are
triangulated with the engine's own routine. *Gated* = the engine's rule (peak >= 0.3, 2+ views, ray angle,
every used view within 12 px, worst view dropped): the share of joints it triangulates and their residual.
*All views* = no gate, no rejection: mean and 90th-percentile reprojection residual, px at 1280 scale.

felix, round 22, instants 12000..12599: 5,328 groups, 18,888 detections, 63,936 joints.

| model | gated: triangulated | gated: residual | all views: mean | all views: p90 |
|---|---:|---:|---:|---:|
| stored keypoints (production path, current B) | 92.38% | 2.91 | 4.85 | 10.73 |
| B current, read by this script | 92.38% | 2.92 | 4.85 | 10.72 |
| B fine-tuned (v7) | 93.32% | 2.91 | 4.74 | 10.60 |
| H+ pretrained | 93.28% | 2.82 | 4.41 | 9.67 |
| H+ fine-tuned (v6) | 93.46% | 2.81 | 4.49 | 9.74 |
| H+ fine-tuned (v7, epoch 4) | 93.07% | 2.77 | 4.43 | 9.59 |

golden (the site of curated v6), round 8, instants 3000..3599: 7,988 groups, 30,552 detections, 95,856 joints.

| model | gated: triangulated | gated: residual | all views: mean | all views: p90 |
|---|---:|---:|---:|---:|
| stored keypoints (production path, current B) | 96.83% | 2.84 | 4.73 | 10.57 |
| B current, read by this script | 96.85% | 2.85 | 4.73 | 10.54 |
| B fine-tuned (v7) | 97.52% | 2.87 | 4.78 | 10.73 |
| H+ pretrained | 97.56% | 2.66 | 4.18 | 9.14 |
| H+ fine-tuned (v6) | 97.15% | 2.54 | 4.46 | 10.05 |

* The script's reading of the current B and the keypoints the detect stage stored agree, so the comparison is
  the production one.
* H+ lowers the all-view residual by 5-12% and lets the gate keep 0.3-1.1 points more joints (felix: 814-930
  joints gained against 238-239 lost with H+ pretrained / fine-tuned v6, of 63,936).
* B on v7 gains the same share of triangulated joints, without the lower residual.
* Fine-tuning H+ does not improve on H+ as published here; on golden - the fine-tune's own site - it is
  slightly worse in the all-view residual. Agreement with the reviewed labels (section 4) and agreement
  between cameras are not the same thing; on the second, the gain comes from model size.
* One 60 s window per recording; tracks, identities and recovered positions were not recomputed, so the effect
  on what the engine publishes is not measured beyond this. H+ v7 was not run on golden.

## 6. Throughput

felix (7 cameras, 2048x1536 H.264), 300 frames per camera from frame 6000, 7.56 people a frame, with the
objects the detect worker uses (`profile_detect.py`). RTX 4090; my own training was suspended for these runs
and no other job was computing on the GPU.

**The refiner alone**, TensorRT fp16, crops per second: the engine alone / with upload, crop and download.

| model | batch 32 | batch 64 | batch 96 |
|---|---:|---:|---:|
| B (current) | 4,018 / 1,713 | 4,072 / 1,817 | 4,536 / 2,074 |
| L+ (body expert only) | 1,525 / 945 | 1,445 / 995 | 1,465 / 1,017 |
| H+ (body expert only) | 795 / 616 | 735 / 584 | 767 / 621 |

H+ costs 1.3 ms a crop against 0.24: 5.1 to 5.9 times B. L+: 2.6 to 3.1 times. Batch size barely matters.

**ViTPose+ evaluates six dataset experts in every block and multiplies five by zero.** Leaving them out
(`export_onnx.py` and `vp_experiment.py` do) changes nothing in the output (maximum difference 0.0, checked on
the CPU with the B+ checkpoint) and removes 262 of 899 million parameters: a training step of four samples
takes 0.32 instead of 0.59 s and holds 9.6 instead of 13.6 GB. All H+ and L+ numbers in this report are
without them.

**The detect pipeline** (decode + YOLO at 1280 + refiner), frames per second over the seven cameras:

| refiner | worker as it is | frame uploaded once, in the decode thread (this branch) |
|---|---:|---:|
| B (current) | 59.2 - 60.0 | **89.3** |
| L+ | 49.6 | 62.3 |
| H+ | 38.5 - 39.6 | 49.1 |

Where the time went (B, worker as it is: 2,100 frames in 35 s): the video decodes at 104 frames per second
with seven threads; YOLO's TensorRT execution takes 17 s, ViTPose's 10 s - and 8.7 s go into uploading every
frame to the GPU a second time for ViTPose, after YOLO's thread uploaded it once (4 ms a frame each). The live
path stages a frame once and both models read it; the engine's worker did not use that.

**The change** (`src/data_engine/workers/detect_trt.py`, the only code change, commit 0cd7925): the decode
thread calls `detector.gpu_preparer.stage(image)` and hands the upload on as `VideoFrame.gpu`.
`--no-gpu-staging` gives the earlier behaviour. Same pixels, same result:

* `profile_detect.py --staging 0 1`: 2,100 frames, boxes and keypoints identical, largest difference 0.0,
  with B and with H+;
* the real worker on 320 frames of two cameras wrote identical shards (2,878 detections) with and without it;
* engine test suite on the branch: 595 passed, 8 skipped, 2 xfailed.

**A one-hour, 7-camera recording** (felix: 250,761 frames; 1,544,386 boxes refined, 6.16 a frame; its detect
stage took 104.5 minutes at 40 frames per second when it ran, with the GPU shared). Projected from the slice,
which has more people per frame than the hour's average:

| | frames per second | detect stage |
|---|---:|---:|
| B, worker as it is | 60 | 70 min |
| B, staged | 89 | 47 min |
| L+, staged | 62 | 67 min |
| H+, staged | 49 | 85 min |
| H+, worker as it is | 39 | 107 min |

With B staged, YOLO is the limit (18 of 23.5 s of wall time); with H+ the GPU is (YOLO 29 s + ViTPose 34 s of
execution in 43 s). The recovery stage reads every crop twice with the same model: felix's first pass is 170
thousand crops, a full recovery about half a million - four to five minutes of pose time with B, 15 to 20
with H+.

Not done, in the order I would try: a larger YOLO batch (its TensorRT profile ends at 8, in
data_management); refining only boxes with score >= 0.2, which is all the post-filter keeps (fewer crops, but
it changes what the raw store holds: a recipe decision); hardware video decode (decode is not the limit).

## 7. What a switch involves

* **Model files.** `export_onnx.py` (3-4 minutes on the CPU); the first run builds the TensorRT engine (8-10
  minutes here with the GPU shared), cached next to the model: 1.28 GB for H+, 0.62 GB for L+, 0.17 GB for B.
  `live_vitpose.py` runs it unchanged (same input and output names, full TensorRT execution verified). Run-time
  GPU memory was not measured in isolation.
* **H+ does not fit one ONNX file**: 2.4 GB of weights are written as 521 files next to a 1.3 MB `.onnx`.
  It moves as a directory, and both the sha the detect stage records and the key of the engine cache cover the
  `.onnx` file only, not the weight files beside it. L+ (1.2 GB) is a single file.
* **Setting**: `models.vitpose_onnx` in the site configuration. Detect and recovery both read it, so they stay
  on one model. `models.vitpose_hf` names the Hugging Face checkpoint.
* **Detection keys stay valid**: boxes come from YOLO and a key is camera/frame/index over those boxes. Only
  keypoints change.
* **Datasets already processed.** The detect stage skips existing shards, and its input hash does not hold
  the model. Changing the setting would therefore leave felix's detections as they are while felix's recovery
  starts reading with the other model - a mix. Either pin the model per workspace (not implemented) or keep
  the site on B until a re-read is wanted. Re-reading felix means: the hour decoded again (85 minutes with H+;
  a refine-only pass over the stored boxes would skip YOLO - not written), a second detection store (the raw
  store is immutable), and every later stage again, because the post-filter's pose suppression reads
  keypoints: tracklets, Autofit, solve, recovery. The human answers stay attached to their detection keys; the
  tracks they are about can come out differently, as after any re-solve.
* **Policy.** cvat_labeling owns the fine-tuning recipe, its decision log and `prelabel_policy.json`, which
  names the ViTPose model of the external labelling recipe. Nothing was written there. A fine-tune of H+ or L+
  in that repository needs the two additions of `vp_experiment.py` (expert index 0; unused experts left out)
  and gradient accumulation; whether the labelling recipe follows the engine is the owner's decision.
* **Fine-tune first.** The checkpoints here are experiments: H+ v6 is selected on 341 people of the other
  site, H+ v7 stopped at epoch 5. A model to switch to should be a completed v7 run.

Files kept under `C:\data_engine_data\_scratch\vitpose_h` (nothing a switch needs was deleted):

| what | path | size |
|---|---|---:|
| H+ fine-tuned v6 (HF checkpoint, epoch 8 / lowest loss) | `runs\h_plus_ft_v6\best`, `best_loss` | 3.4 GB each |
| H+ fine-tuned v6, ONNX + TensorRT engine | `onnx\h_plus_ft_v6` | 3.6 GB |
| H+ fine-tuned v7, epoch 1 / epoch 4 (incomplete run) | `runs\h_plus_ft_v7\best`, `best_loss` | 3.4 GB each |
| B fine-tuned v7 (selected / lowest loss) | `runs\b_ft_v7\best`, `best_loss` | 0.33 GB each |
| L+ fine-tuned v7, epoch 3 (incomplete, not evaluated) | `runs\l_plus_ft_v7` | 3.3 GB |
| H+ / L+ pretrained, ONNX + engine | `onnx\h_plus_pretrained_pruned`, `onnx\l_plus_pretrained_pruned` | 3.6 / 1.8 GB |
| downloads (H+, L+, B+) | `hf_download` | 5.6 GB |
| not needed again: unpruned H+ export; copies of the production ONNX and engine caches | `onnx\h_plus_pretrained`, `prod_copy` | 3.4 / 1.4 GB |

## 8. Cost of the experiments, and what did not get done

* **Memory of the H+ fine-tune.** With the recipe's batch of 16 and all experts it needs about 20 GB; the
  first attempt held 18.5 GB dedicated plus 1.6 GB of shared (system) memory beside other jobs and finished no
  epoch in 12 minutes. Stopped. Fix: unused experts left out, and each batch of 16 split into two parts of 8
  whose gradients are accumulated, weighted by their supervised joints - the same update as the whole batch
  (the model has no batch-dependent layer). Peak 13.4 GB; 23 epochs in 30 minutes (70-80 s an epoch on a
  quiet GPU). B on v7: 26 epochs, 25 minutes, 3.3 GB.
* **"The paging file is too small" (os error 1455)** ended the H+ v6 run after its selected checkpoint was
  evaluated, while loading the lowest-loss checkpoint: the machine's commit charge was nearly full (22 of 167
  GB free; other jobs). Both checkpoints were on disk; the lowest-loss one was evaluated in a separate process
  afterwards. Nothing lost.
* **B on v7, first attempt**: CUDA out of memory beside my own H+ run and engine build; rerun alone.
* **H+ on v7 stopped at epoch 5.** Epochs 1-4 took 97-145 s; then another job on the GPU took 80-88% of it,
  epoch 5 took 684 s and no further epoch finished in 16 minutes. I stopped it to have the GPU for the
  remaining evaluations. Kept: epoch 1 (highest validation PCK) and epoch 4 (lowest loss), both in the table.
* **L+ on v7 not finished**: three epochs in 28 minutes on the shared GPU; stopped at the coordinator's time
  limit. Epoch 3 is on disk, not evaluated. L+ fine-tuned is therefore an open question, and so is whether a
  completed H+ v7 run beats epoch 4.
* **Not measured**: H+ v7 on golden's multi-view window; the effect on tracks, identities and recovery of a
  whole recording; run-time GPU memory per model in isolation.
* A stop command of mine matched one of my own job chains by a substring and ended it early; its last step
  (golden multi-view for two models) was run by hand afterwards. No one else's process was touched.
* Written outside the scratch directory and this branch: nothing. cvat_labeling, data_management and Autofit
  were read and their code imported (which may refresh Python's own `__pycache__` files there); the
  production ONNX files and engine caches were copied to `prod_copy` and only the copies were run.
