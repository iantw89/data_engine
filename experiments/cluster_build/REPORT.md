# Build a person: replay before the screens were built (2026-11-22)

The owner decided to gather each person's tracks up front, by appearance: an anchor (the largest group of tracks
not finished) and the N tracks most similar to it among those never tracked at the same time; the reviewer rules
tracks in or out and leaves the rest; what is ruled in joins at once, until a screen adds nothing. This replay set
two parameters before the screens were built - how a track is compared with the person so far, and how many tracks
a screen shows - and measured what a decoy would tell. Script: `replay.py` (golden, felix). Nothing is written to a
workspace; outputs are under `C:\data_engine_data\_scratch\cluster_build`.

## 1. What could and could not be run

The owner's GPU was busy from early in this work, and nothing may be trained. So:

* The golden model that was planned - fine-tuned on the fragments themselves, exactly as the engine would, never
  told that two fragments are one person - was not trained. Two models bracket it: fast-reid as it comes (told
  nothing: the lower bracket) and the model fine-tuned earlier on the first 300 s of golden with whole identities
  (`experiments/reid_finetune`, g0), scored on fragments of the last 300 s only (it knows the people, not these
  moments: the upper bracket).
* Everything on golden ran on the CPU (about 3 crops per second with the machine busy), so only the last 300 s
  were embedded: 4,280 crops per model, 54 minutes in all.
* The felix replay had already run on the GPU (14,139 crops, a minute) when the constraint arrived.

Golden's engine linked tracks are few (31 for 17 people), so each was cut into fragments of 20 to 120 s (145
fragments; 80 of 14 people in the last 300 s, 66 joins needed; 967 of 3,160 pairs coexist). Artificial cuts are
kinder than real track breaks: no occlusion or change of camera at the cut. A fragment's person is the reference's
majority over its labelled detections (99.9% of them agree).

## 2. Golden: an oracle reviewer builds the people

The oracle rules every offered track in (the anchor's person) or out. A screen with nothing ruled in finishes the
anchor. Scores: `mean` - cosine of the mean embeddings of the two groups' crops; `median`, `q75` - of the cosines
of all crop pairs; `same_camera` - the median over pairs of one camera where there are four or more.

Eight candidates per screen:

| model | score | screens | decisions | joins of 66 | joins per screen | offered tracks that are the person's | detections gathered | decoy above a true member | decoy scores first |
|---|---|---|---|---|---|---|---|---|---|
| fast-reid, no training | mean | 16 | 115 | 65 | 4.06 | 56.5% | 98.9% | 12.3% | 12.5% |
| fast-reid, no training | median | 16 | 118 | 65 | 4.06 | 55.1% | 98.9% | 15.4% | 12.5% |
| fast-reid, no training | q75 | 16 | 115 | 65 | 4.06 | 56.5% | 98.9% | 12.3% | 12.5% |
| fast-reid, no training | same_camera | 14 | 109 | 66 | 4.71 | 60.6% | 100% | 18.2% | 7.1% |
| fine-tuned on the first 300 s | mean | 14 | 109 | 66 | 4.71 | 60.6% | 100% | 0% | 0% |
| fine-tuned on the first 300 s | median | 14 | 109 | 66 | 4.71 | 60.6% | 100% | 0% | 0% |
| fine-tuned on the first 300 s | q75 | 14 | 109 | 66 | 4.71 | 60.6% | 100% | 0% | 0% |
| fine-tuned on the first 300 s | same_camera | 15 | 110 | 66 | 4.40 | 60.0% | 100% | 0% | 6.7% |

Candidates per screen (fine-tuned, `mean`; the untrained model with `same_camera` in brackets):

| candidates | screens | decisions | joins | detections gathered |
|---|---|---|---|---|
| 4 | 22 (26) | 71 (91) | 65 (65) | 99.5% (96.9%) |
| 6 | 16 (18) | 87 (94) | 66 (65) | 100% (98.9%) |
| 8 | 14 (14) | 109 (109) | 66 (66) | 100% (100%) |
| 12 | 14 (14) | 160 (160) | 66 (66) | 100% (100%) |
| 16 | 14 (14) | 203 (203) | 66 (66) | 100% (100%) |

With eight candidates a person fits one screen (14 screens for 14 people); more only adds decisions; six costs two
more screens and saves 22 decisions. Even the untrained model gathers 99 to 100% in 14 to 16 screens: on this
material the constraint "never tracked at the same time" does much of the work (31% of the pairs coexist).

## 3. Felix: the workspace's model against answers it never saw

The model was trained on round 19 before the 149 answers of round 20 were applied. Units: the 138 round-19
linked tracks with four or more crops among the 14,139 the crop store held on the training grid (1,642 of 9,453 pairs
coexist). Those answers name 24 pairs of such linked tracks as the same and 94 as different. For each pair that is
not tracked at the same time: where does the other track land among the larger one's candidates (median 114)?

| score | same: pairs | in the first 4 | in the first 8 | in the first 16 | median place | different: pairs | in the first 8 | median place | first screens whose decoy would be among the first 8 |
|---|---|---|---|---|---|---|---|---|---|
| mean | 17 | 8 | 15 | 17 | 5 | 69 | 3 | 46 | 50 of 138 |
| median | 17 | 8 | 16 | 17 | 5 | 69 | 3 | 46 | 46 of 138 |
| q75 | 17 | 9 | 16 | 17 | 4 | 69 | 3 | 46 | 50 of 138 |
| same_camera | 17 | 10 | 15 | 17 | 3 | 69 | 3 | 43 | 49 of 138 |

7 of the 24 "same" pairs and 25 of the 94 "different" pairs are tracked at the same time; such pairs are never
offered as candidates.

## 4. What was chosen, and what the numbers say against it

* **Score: `mean`.** With a fine-tuned model - the index needs one - it is as good as the median or the upper
  quartile of the crop pairs and the cheapest. Preferring pairs of one camera helps the untrained model and not
  the fine-tuned one. On felix the four differ by one or two pairs of 17.
* **Candidates per screen: 8.** One screen per person on golden; it fits the screen in two rows with the decoy.
* **Decoys: one per screen, and a signal only.** Cluster members never coexist, so a wrong join cannot show up
  later as one person in two places; the decoy is the only running check. But on felix 7 of 24 pairs the reviewer
  called the same are tracked at the same time (one person tracked twice), and the most similar coexisting track
  would be among the first 8 on a third of the first screens. A decoy ruled in is recorded and held by the
  solver; it is not counted as a mistake.
* **Who takes part: tracks with 4 or more clear crops.** On felix round 22 that is 196 of 290 tracks, holding
  865,644 of 867,694 head detections (99.8%).

## 5. Felix, round 22: the index and the first screens (built in a scratch copy)

196 tracks, 3,795 crops, 2,409 of 19,110 pairs coexist; 198 s with most embeddings reused (718 crops cut anew, 724
embedded on the CPU); about 20 to 25 minutes on the CPU with nothing cached. A new screen is made in 0.55 s.

1. Anchor track 3949 (13:44 to 37:26, 34,838 head detections): eight candidates with similarity 0.976 to 0.996,
   tracked 5:42-13:42, 37:33-45:21, 0:00-1:52, 59:20-60:12, 46:16-49:47, 4:15-5:43, 45:20-46:06 and 48:27-59:20 -
   together with the anchor nearly the whole hour. The decoy (25:22-33:31) scores 0.14.
2. Anchor track 29 (0:01 to 21:51, 33,173): the best candidate scores 0.43, the others below 0.4.
3. Anchor track 5296 (30:50 to 53:36, 30,041): seven candidates at 0.93 to 0.99, one at 0.58; the decoy 0.21.

## 6. Reproduce

    set CUDA_VISIBLE_DEVICES=
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\cluster_build\site.json   (a worktree is not next to the sibling repositories)
    python experiments/cluster_build/replay.py golden     (54 min on the CPU; crops of the fragments are cut once, 1.6 GB)
    python experiments/cluster_build/replay.py felix      (reads the crop store of the workspace; embeds 14,139 crops)
    python experiments/cluster_build/scratch_copy.py      (the copy the index and the screens were tried on)

Outputs: `replay_golden.log`, `replay_felix.log`, `golden/report.json`, `felix/report.json`, `index_felix.log`.
