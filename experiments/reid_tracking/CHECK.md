# Re-id in the trackers: three results the owner did not trust, checked (2026-11-23)

The owner, about `REPORT.md` of this directory: "Something is wrong if re-id changes no assignment among 132,680 in
autofit. That's a red flag - double check your experiment and figure this out. I also don't trust the result that
the fine-tuned RE-ID is not better. I think it may be a small sample size? ... Are you batching the RE-ID work as
big as possible?" During the check the owner also lifted the rule that appearance never joins or cuts ("If we can
safely use re-id to join or cut, then we should do it"), so the fine-tuned model is also measured as a rule that
joins and cuts. Nothing in production was changed; the live felix workspace was only read (a backup of its database
and copies of its files). Scripts: this directory. Outputs: `C:\data_engine_data\_scratch\reid_check`.

## Short answers

1. **Autofit: the red flag was right, and it is not our wiring.** Every vector reaches Autofit as the vector of
   the right detection (checked four ways). Autofit's own re-id path cannot do anything at its settings, for two
   reasons inside Autofit: a track's appearance memory is never updated after the track is born (0 of 82,866
   track updates over golden refresh it - the update is skipped on the "ray-net" path, which is the default), and
   appearance may only LOWER a matching cost, only for a detection within 6 inches of the track, on a scale that
   needs cosine similarity above 0.88. Result over the whole of golden: 0 of 317,409 matches change with the
   generic model. So "re-id does not help Autofit" was never measured - "Autofit's re-id is switched off in
   effect" was. With the memory refreshed and a cost that adds appearance to distance, a first try removes 8 to 19
   of 65 wrong links at the cost of 15 to 42 right ones (of 2,940). The full parameter search is another agent's
   (`reid_check/autofit_handover.md` has everything it needs).
2. **Fine-tuned against generic: the owner was right; the earlier "not better" was a measurement that could not
   see a difference.** It compared the two models only as input to the single-camera tracker, half a second ahead,
   where geometry does nearly all the work, and the solve it then ran never used the fine-tuned model at all. Its
   intervals were wide: fine-tuned minus generic, mixed raw tracklets -2 with a 95% interval of -13 to +9; one solve
   per variant, and a neighbouring setting of the generic model gives the "fine-tuned" result (25 linked tracks).
   Where re-identification is the question - the same person again after a minute or more - the fine-tuned
   model is much better on both recordings:
   * golden, frames it has not seen (17 people; it has seen the people): ranking same person over others, AUC
     0.995 against 0.837 (difference +0.157, interval +0.129 to +0.188); the model the engine trains by itself
     on golden's own tracks, never shown the reference, does the same: 0.997 (+0.160, +0.129 to +0.191);
   * felix, the recording's own model (trained on the engine's tracks, no reference) against the owner's
     Build-people answers, 35 people, 176 tracks: AUC 0.985 against 0.934 (+0.051, interval +0.025 to +0.082).
   As a rule that joins, the recording's model alone is NOT shown safe: on golden the engine-trained model puts
   one pair of people (of 136) at 0.95 or more, and it is only ever taught to separate people who are tracked at
   the same time - not the pairs a join across a gap decides about. Asking both models (recording's model 0.95 or
   more AND generic model 0.7 or more) made no wrong join on either recording and would have made 98 of the
   owner's 141 joins on felix. The evidence is not yet enough to switch such a rule on (section 3).
3. **Batching: no, it was not as big as possible, and batch size was not the limit anyway.** The experiment's pass
   ran three forward passes per crop at full precision in batches of at most 48 to 64; the engine's embedder uses
   128 at full precision and builds every input on the CPU. But today's passes are bound by decoding (about 60
   frames a second per camera) and, in the engine, by decoding one camera after another - not by the model. The
   earlier "80 minutes for an hour of recording" was the cost of that experiment's pass on a busy GPU, not a
   floor: decode and cut in seven processes deliver about 3,300 crops a second, which is 7 to 12 minutes for
   felix's 1.41 million crops. The parallel / GPU decode-and-crop path is another agent's
   (`reid_check/batching_measurements.md`).

## 1. Autofit

### Was the experiment wired wrongly? No (`check_export.py`, `autofit_probe.py`)

* The vector file's slots are the scene's kept detections, the camera index is the position the worker assumes,
  and a row of the worker is the same row of the scene (same box) on all seven cameras.
* The vectors belong to their rows: within a camera, same person / other people median similarity is 0.489 / 0.238
  (generic) and 0.926 / -0.021 (fine-tuned); with the rows shifted by one slot 0.268 / 0.248 and 0.016 / -0.004.
* Inside the tracker (monkeypatched, the Autofit repository unchanged): in every one of 50,271 matching calls of
  the first 240 s every track has an appearance memory and every detection its vector (132,842 of 132,842).
* The probe recomputes Autofit's cost from the same inputs: largest difference 1.1e-6.

### What Autofit does with the vectors

Per camera, three matching steps (high-score detections against tracked and lost tracks; low-score detections
against tracked tracks; remaining high-score detections against tracks born in the last frame). Re-id is used in all
three and in the removal of duplicate tracks; not when new tracks are formed from unmatched detections.

    cost = distance / 25                       (mean distance of the track's joints to the detection's rays)
    prob = max(0, 1 - cosine_distance / 0.5)
    prob = 0 where distance > proximity_thresh (6)
    cost = min(cost, 1 - prob)

So appearance never raises a cost (it cannot veto), never reaches beyond 6 inches, and inside that gate - where
the distance cost is already at most 0.24 - it only wins where similarity is above 0.88.

The memory: `HumanKeypointsTrack.update` returns on its ray-net path without calling `BOTrack.update`, the only place
`update_features` runs for a live track. The track keeps the vectors of the detections it was born from.

Golden, first 240 s (2,400 frames, 124,499 matches):

| | generic | fine-tuned | generic, memory refreshed by the probe | fine-tuned, refreshed |
|---|---|---|---|---|
| track updates / on the ray-net path / memory refreshed by Autofit | 32,232 / 32,232 / 0 | same | same | same |
| similarity of a matched detection to the memory: 5% / median / 95% | 0.18 / 0.43 / 0.69 | 0.46 / 0.90 / 0.98 | 0.48 / 0.67 / 0.80 | 0.63 / 0.95 / 0.99 |
| track-detection pairs inside the gate | 113,501 | 113,474 | 113,501 | 113,431 |
| of them with similarity above 0.88 | 1 | 63,204 | 266 | 90,864 |
| pairs whose cost appearance lowered | 0 | 42,316 | 0 | 71,026 |
| matching calls with a track with two candidates inside the gate | 107 of 50,271 | 107 | 107 | 107 |
| matching calls whose assignment differs from distance alone | 0 | 5 | 0 | 13 |

Whole recording (6,109 frames, 317,409 matches): generic 0 matches changed, fine-tuned 32; scores identical to no
appearance (REPORT.md's table stands as a measurement, its reading "leave off" does not).

### How much is there to fix?

Of 24,015 matches with a reference label in the first 240 s, 37 put a detection on a track of another person
(0.15%). Of 1,904 labelled cases where a track had a right and a wrong candidate in range in one camera, the nearest
was the wrong one in 6. "The most alike wins" by itself would break far more than it fixes (generic 23, fine-tuned
7, against 4 to 5 fixed): geometry must stay in charge, appearance has to act where geometry is undecided. What the
engine takes from Autofit over the two scored windows: 65 wrong links of about 3,000, 4 mixed tracklets, 63 impure
observations in tracklets. That is the whole target.

### One demonstration that a different fusion moves it (not a search)

Memory refreshed, the track's memory of the detection's own camera, cost = 0.7 x distance + 0.3 x (1 - similarity)
anywhere in matching range; whole recording, links in the two scored windows:

| | matches changed | links right / wrong | mixed tracklets | impure in tracklets |
|---|---|---|---|---|
| no appearance (= Autofit's own fusion with generic vectors) | 0 | 2,940 / 65 | 4 | 63 |
| generic, weighted sum 0.3 | 758 | 2,925 / 57 | 4 | 58 |
| fine-tuned, weighted sum 0.3 | 985 | 2,898 / 46 | 3 | 62 |
| generic, veto below similarity 0.2 | 132 | 2,923 / 65 | 4 | 63 |

Single runs of hand-picked settings; the fine-tuned model has seen the first window. Using any of this in the engine
needs the Python tracker (the stage runs Autofit's native tracker, which has no re-id) or re-id in the native one.

## 2. Fine-tuned against generic

### What the earlier comparison could and could not see

* **Where it looked.** `REPORT.md` fed both models to BoT-SORT (one camera, the next frame) and then ran the
  engine's solve. In that solve appearance orders candidates and is one cue of the swap check; the copy it ran on
  has no recording model, so the solve used the generic model in every variant. "After the solve the fine-tuned
  model ends where the generic one does" compares two sets of raw tracklets, not two models at re-identification.
* **Raw tracklets, with intervals** (`sample_check.py tracklets`; both scored windows; block bootstrap over the 17
  people / over 30 s blocks of time):

  | | mixed raw tracklets | 95% interval (people) | 95% interval (time) |
  |---|---|---|---|
  | no appearance | 44 | 21 to 68 | 30 to 59 |
  | generic, widened gate | 26 | 10 to 47 | 14 to 39 |
  | fine-tuned, widened gate | 24 | 7 to 46 | 16 to 32 |
  | generic minus no appearance | -18 | -37 to -2 | -28 to -7 |
  | fine-tuned minus generic | -2 | -12 to +10 | -13 to +9 |

  Re-id against no re-id is a real difference. Fine-tuned against generic is not measurable here: anything smaller
  than about 10 mixed raw tracklets (of 26) is inside the noise; 58% of the impure observations sit in the three worst
  people.
* **The solve, with replicates** (`solve_check.py`; neighbouring tracker settings as replicates, a whole solve
  each, same recording):

  | raw tracklets from | linked tracks (17 people) | open questions | mixed linked tracks | impure | pair recall |
  |---|---|---|---|---|---|
  | no appearance: adopted; `track_buffer` 3600; `track_buffer` 300 | 28, 28, 27 | 84, 85, 83 | 4, 4, 4 | 43, 43, 43 | 0.900, 0.900, 0.895 |
  | generic: default gate; prox 0.1 app 0.7; prox 0.1 app 0.8; prox 0.3 app 0.8 | 26, 26, 25, 24 | 82, 77, 77, 76 | 4, 3, 3, 3 | 41, 35, 36, 36 | 0.949, 0.933, 0.924, 0.957 |
  | fine-tuned: default gate; prox 0.1 app 0.7; prox 0.1 app 0.8 | 25, 25, 25 | 82, 77, 78 | 3, 3, 3 | 38, 36, 36 | 0.930, 0.950, 0.948 |

  Re-id against none is outside the spread of the replicates (2 to 4 linked tracks, 5 to 8 questions fewer).
  Generic against fine-tuned is inside it: the generic model's settings give 24 to 26 linked tracks, the fine-tuned
  model's 25; the "one linked track" of REPORT.md disappears at the next setting. (Four more replicates were queued; a
  solve took 14 to 29 minutes on the busy machine and the queue was stopped after these ten.) So yes -
  that comparison was within noise, in both directions: it shows neither that the fine-tuned model is better at
  this stage nor that it is not.

### Re-identification across a gap, golden against the reference (`sample_check.py gaps`)

Every person's observations in one camera cut into 10 s chunks; for a chunk, every chunk 60 s or more away (any
camera) is ranked by similarity. Second half only (frames the fine-tuned model has not seen; 14 people, 1,753
queries); intervals by bootstrap over people.

| | same person ranked above others (AUC) | the most alike chunk is the same person |
|---|---|---|
| generic | 0.837 (0.806 to 0.869) | 0.961 (0.943 to 0.977) |
| fine-tuned with the reference's identities of the first half (g0) | 0.995 (0.991 to 0.998) | 0.993 (0.985 to 0.998) |
| trained by the engine on round 8's tracks, no reference ("own") | 0.997 (0.993 to 1.000) | 0.996 (0.992 to 1.000) |
| g0 minus generic | +0.157 (+0.129 to +0.188) | +0.031 (+0.017 to +0.046) |
| own minus generic | +0.160 (+0.129 to +0.191) | +0.035 (+0.020 to +0.053) |

The whole recording gives the same picture (AUC 0.835 / 0.995 / 0.998). The fine-tuned vectors of one person stay
alike over minutes (g0: median similarity within a camera 0.93; generic 0.49 - at half a second the generic model
has 0.77). g0 was trained with the reference's identities of these people, so it is an upper bracket; "own"
(`golden_own.py`) is the model the engine trains for itself - `data-engine reid-finetune` on a scratch copy of
golden: 8,352 crops of round 8's 29 linked tracks, 310 of the 406 pairs of linked tracks known to be different people -
and it has never seen a reference label. It is trained on the whole recording, as the engine does it, and scored on
the 60,767 reference-labelled detections. It is as good as g0.

### The recording's own model on felix, against the owner's answers (`felix_check.py`)

The model the engine trained on felix (round 19's tracks; positives are crops of one track, negatives only tracks
known to be other people) against the generic model, on the same 3,795 crops of the 196 tracks of the Build-people
index. Truth: the 35 people the owner built from two or more tracks (176 tracks, 570 same-person pairs of tracks -
all but one joined on Build-people screens, after the model was trained). For a track: its person's other tracks
against tracks known to be someone else (ruled out by the owner, or tracked at the same time as another track of
the person). Intervals: bootstrap over the 35 people.

| | same person ranked above known others (AUC) | the most alike track is the same person |
|---|---|---|
| generic | 0.934 (0.896 to 0.963) | 0.875 (0.796 to 0.931) |
| recording's model | 0.985 (0.971 to 0.994) | 0.915 (0.842 to 0.963) |
| recording's model minus generic | +0.051 (+0.025 to +0.082) | +0.040 (-0.005 to +0.086) |

Against only the tracks the owner ruled out on screens - which the recording's model itself had put among its eight
most alike, its hardest cases - the difference is the same (+0.051, +0.026 to +0.082). Blanking the other people
makes no difference on these crops (they are clear views).

What leaks, honestly: (a) the same-person pairs were found on screens whose candidates the recording's model
chose (its eight most alike); a pair it ranks low was never shown, so never joined - this favours the recording's
model, by an amount this data cannot tell (95.8% of the head detections are in built people, so little is left to
find); (b) the model was trained on these crops' tracks (not on the joins); (c) 69 times the owner said "same" and
the join was held because the two people are tracked at the same time (or were called different elsewhere). The 487
track pairs between such people are left out of every number here - 161 of them have similarity 0.9 or more with
the recording's model: the owner and the model agree, the tracks say otherwise. Those are either one person tracked
twice at the same time or tracks that mix two people, and worth a look of their own.

## 3. Appearance as a rule that joins or cuts (not implemented)

### Joining two tracks across a gap

**felix** (`felix_joins.py`): the 16,701 pairs of tracks never tracked at the same time: 570 same person, 14,200
known other, 1,444 never judged, 487 left out (above). Similarity of the tracks' mean vectors.

| threshold | recording's model: right / wrong | joins of the owner's 141 it makes | generic: right / wrong | joins it makes |
|---|---|---|---|---|
| 0.97 | 336 / 0 | 90 | 1 / 0 | 1 |
| 0.95 | 388 / 0 | 100 | 9 / 0 | 8 |
| 0.90 | 424 / 11 | 109 | 176 / 0 | 73 |
| 0.80 | 476 / 28 | 122 | 378 / 37 | 105 |
| 0.70 | 495 / 58 | 128 | 464 / 515 | 118 |

No never-judged pair is joined at 0.9 or more by either model. Joining whole groups instead of pairs (the two groups
whose least alike pair of tracks is most alike, never two groups tracked at the same time): at 0.95 the
recording's model makes 72 joins, 0 wrong (and 24 more between people the owner called the same but could not join);
at 0.90, 78 right and 1 wrong. Generic: 5 / 0 at 0.95, 42 / 0 at 0.90, 62 / 0 at 0.85, 67 / 1 at 0.80.

Adding the motion evidence of `solve/link_ranking.py` (gap and distance between the nearest ends of the two tracks)
does not help here: the gaps are long (median 700 s), where a person was 12 minutes ago says little (motion alone
AUC 0.76; recording's model + motion 0.992 against 0.996 without). It may matter for short gaps; not separated.

**golden** (`golden_joins.py`), second half, against the reference. Units: the adopted tracker's raw tracklets with a
clear majority person (222; 1,460 same-person pairs 10 s or more apart, 15,254 other pairs), and a person's minute
(68 units, 132 same pairs, 1,716 other):

| threshold | raw tracklets, fine-tuned: right / wrong | recall | raw tracklets, generic | recall | person-minutes, fine-tuned | generic |
|---|---|---|---|---|---|---|
| 0.95 | 718 / 0 | 49% | 7 / 0 | 0.5% | 111 / 0 | 20 / 0 |
| 0.90 | 964 / 0 | 66% | 56 / 0 | 4% | 127 / 0 | 61 / 0 |
| 0.85 | 1,119 / 1 | 77% | 102 / 0 | 7% | 131 / 0 | 92 / 0 |
| 0.80 | 1,253 / 7 | 86% | 186 / 8 | 13% | 131 / 0 | 106 / 21 |

Whole recording, raw tracklets, g0 at 0.95: 4,573 right, 0 wrong of 116,235 other pairs; at 0.90: 6,353 / 2.

**The recording's own model alone, and asking both models** (`golden_own_wrong.py`, `both_models.py`). The
engine-trained model of golden, whole recording: raw tracklets at 0.95: 5,333 right, 9 wrong; a person's minutes at
0.95: 707 right, 5 wrong (g0 and the generic model: none). All of its wrong person-minute pairs are ONE pair of
people (of 136): reference persons 14 and 16. Round 8 never put the two into one track; their tracks overlap for
5 seconds, so the fine-tune even counted them as known to be different - and still they come out alike. Why was
not established: two look-alikes that 63 crops of one of them did not separate, or one person the reference
labels as two (the two labels share only 3 labelled instants; one ends as the other begins). The generic model
does not put them above 0.6. Either way the lesson for a rule is the same, and it has a structural side too: the
fine-tune pushes apart only people known to be different, which means people who are tracked together (golden:
310 of 406 pairs of linked tracks; felix: 2,600 of 18,915) - a join across a gap decides about the others. The
generic model is weaker but was not trained on the recording's tracks, so ask both:

| recording's model at least | generic at least | golden, person-minutes: right / wrong | golden, raw tracklets: right / wrong | felix, track pairs: right / wrong | felix: joins of the owner's 141 |
|---|---|---|---|---|---|
| 0.95 | - | 707 / 5 | 5,333 / 9 | 388 / 0 | 100 |
| 0.95 | 0.6 | 691 / 0 | 3,138 / 2 | 386 / 0 | 99 |
| 0.95 | 0.7 | 659 / 0 | 1,942 / 0 | 381 / 0 | 98 |
| 0.95 | 0.8 | 576 / 0 | 864 / 0 | 350 / 0 | 92 |
| 0.90 | - | 722 / 6 | 7,412 / 13 | 424 / 11 | 109 |
| 0.90 | 0.7 | 672 / 0 | 2,179 / 0 | 400 / 4 | 106 |
| 0.90 | 0.8 | 585 / 0 | 918 / 0 | 359 / 0 | 97 |

(golden: the engine-trained model, whole recording, 737 same pairs of person-minutes and 9,515 of raw tracklets; felix:
the recording's model, 570 same pairs.) With the generic model at 0.7 or more beside the recording's model at 0.95
there is no wrong join on either recording: 89% of the person-minute pairs, 20% of the raw tracklet pairs (short
single-camera raw tracklets are what the generic model is weak on), 67% of felix's track pairs - 98 of the owner's 141
joins.

**How sure is "no wrong join"?** With 0 wrong among n joins the 95% upper bound on the share of wrong joins is
3 / n: felix at 0.95, 388 pairs -> under 0.8%; golden second half, 718 -> under 0.4%. But pairs are not
independent - they come from 35 and 14 people - so the honest count is people, not pairs: by groups, felix 0 wrong
of 72 joins -> under 4%. And a threshold set at "just above the most alike pair of different people" does not carry
over: chosen on half of the people and tried on the other half it lets a wrong join through in about half of the
splits (2% of the joins on felix), because one look-alike pair of people decides it. A fixed, conservative threshold
(0.95) had no wrong join on either recording; 0.90 had 11 wrong pairs on felix, between 3 pairs of people, all
three ruled out by the owner on a screen (look-alikes, or an answer to look at again).

### Cutting: does a track that mixes two people look like it?

**golden** (`golden_joins.py cuts`): for every raw tracklet with six or more embedded detections, the lowest similarity
between what comes before and what comes after a point in time. Second half, 267 raw tracklets, 12 of them mixed (three
or more observations of another person):

| | AUC | flagging 1% of the pure raw tracklets (3) catches | flagging 5% (13) catches |
|---|---|---|---|
| generic | 0.80 | 1 of 12 | 5 of 12 |
| fine-tuned | 0.986 | 10 of 12 | 10 of 12 |

Raw tracker ids, second half (162 ids, 20 mixed): fine-tuned 13 of 20 at 1% (2 false), 18 of 20 at 5%; generic 1
and 6. Whole recording, raw tracklets: fine-tuned 23 of 44 at 1% (7 false), 33 at 5%.

**felix**: the 30 crops the owner flagged as "someone else" on Build-people screens against the other crops of
their tracks, by similarity to the rest of the track: recording's model AUC 0.97, 21 of 30 flagged crops lie below
the 1% point of the unflagged crops (generic: 0.92, 4 of 30). No flagged crop lies below every unflagged one.

### What a safe automatic rule could be, and what is missing

A rule worth proposing, from these numbers: **join** two tracks never tracked at the same time when the recording's
model puts the similarity of their mean vectors at 0.95 or more AND the generic model at 0.7 or more, both have
several clear views, and no human answer or geometry speaks against it; join groups only when every pair of their
tracks passes (complete linkage); everything else stays a question, ordered by similarity as today. The recording's
model alone should not join: it produced golden's only wrong pairs, and what it is trained to separate is not what
the rule decides about. **Cut**: not automatic yet - a
low before/after similarity is a very good reason to ASK (10 of 12 mixed raw tracklets at 3 false alarms), and a
flagged-crop score a good reason to show a crop first.

Missing before it is switched on:
* the two thresholds (0.95 and 0.7) were read off the same two recordings they are scored on: they need a
  recording that had no part in choosing them;
* golden's persons 14 and 16: SETTLED 2026-11-23 - two different people (the owner), so the engine-trained model
  made 5 wrong joins. Why it calls them alike (a person it had seen in one situation only, where her track ended;
  and a switch in the reference at t 2821): `experiments/identity_rules/RESULTS.md` section 2;
* the fine-tune could be given negatives between people who never coexist (the generic model's clearly unlike
  pairs, the reviewers' "different" answers) - not tried;
* more people: 14 and 35 people, one site, two recordings. The error bound by people is about 4%, not 0.4%. A
  third recording, or golden's whole hour;
* look-alikes: the 11 wrong pairs at 0.90 on felix are 3 pairs of people - look at them (same clothes? a mixed
  track? an answer that is wrong?) before trusting 0.95;
* the 69 held joins (21 pairs of people; and 31 pairs of tracks that are tracked at the same time have
  similarity 0.9 or more - one person tracked twice?): decide what an automatic join does when appearance and the owner say "same" and the tracks
  overlap in time (today: nothing, and that is right for a join rule);
* short gaps, where motion evidence should add something, measured separately;
* a join made by the rule must be recorded as the machine's (source `machine:<rule>`), audited by a sample, and
  give way to any human answer - as the rules for machine decisions already say.

## 4. Batching and throughput (measurement only; `embed_bench.py`)

Details and the notes for the throughput work: `reid_check/batching_measurements.md`.

| pass | batch | precision | measured | bound by |
|---|---|---|---|---|
| generic model in the solve (`reid.extract_embeddings`) | 64 | full | felix: 7 to 22 crops a second | a seek and decode per sparse frame, one camera after another |
| recording's model (`reid_finetune`: crops for the fine-tune, link ranking, Build-people index) | 128, input built per crop on the CPU | full | 14,000 crops cut in 889 s; 718 cut and 724 embedded in 192 s | the same; cutting is Python in threads |
| this experiment's pass over every kept detection (`embed.py`) | 48 to 64 | full, three forward passes per crop | 100 to 300 crops a second | the GPU (and another job on it) |

* Decoding: 62.7 frames a second per camera in one process (2048x1536, CPU busy). Cutting a crop and its mask:
  0.52 ms (1,937 a second in one thread). One camera decoded and cut: 476 crops a second; seven side by side about
  3,300. Felix's 1.41 million kept detections: about 10 minutes of decoding per camera, side by side.
* The model alone, free GPU (the morning's measurement, batch 32 and 64): 1,700-1,800 crops a second at full
  precision, 2,600-3,100 at half. This afternoon the GPU was never free; sharing it: 400-800 and 600-1,200, no gain
  from batches of 128 to 512, channels-last no gain, half precision 1.5 to 2 times full. A clean curve against batch
  size could not be measured today.
* The engine's per-crop input on the CPU against the same batch prepared on the GPU: 157 against 343 crops a second
  (shared GPU); the vectors agree to 0.00012 (cosine 0.9999998), at half precision to 0.0010 (cosine 0.99997).
* cudnn's exhaustive search (`cudnn.benchmark`) took 18 GB of workspace in the benchmark and pushed every job on the
  GPU into shared memory: a pass that shares the GPU should leave it off or cap its memory.
* For the tracker's use (a vector for every kept detection) the crops should be cut where the frame already is on
  the GPU - the detect worker: no second decode, about 9 minutes of GPU for felix at half precision.

## Not done, and caveats

* The Autofit parameter search (another agent's). Section 1's last table is a demonstration.
* Golden's engine-trained model has vectors for the reference-labelled detections only (every fifth frame); the
  cut measure was not scored with it.
* The solve was not run with a rule that joins by appearance; section 3 scores pairs and groups, not a solve.
* The join numbers on felix rest on the owner's answers being right and on tracks being pure; 10 answer conflicts
  are open in that workspace.
* One site, two recordings, 17 and about 35 people.
* `reid_finetune/model.py` gained `embed_crops` (a whole batch prepared on the device, half precision) on this
  branch; it is used by the scripts here and not wired into the engine's embedder (the throughput agent's call).

## Reproduce

    set DATA_ENGINE_CONFIG=<a site file that names the sibling repositories>
    python experiments/reid_tracking/check_export.py
    python experiments/reid_tracking/autofit_check.py run general_blank.none general_blank.autofit6 ...   (CPU, parallel)
    python experiments/reid_tracking/autofit_check.py table | probe
    python experiments/reid_tracking/sample_check.py tracklets | gaps
    python experiments/reid_tracking/golden_joins.py joins | cuts
    python experiments/reid_tracking/golden_own.py embed ; golden_own_wrong.py ; both_models.py golden | felix
                                                          (after data-engine reid-finetune on a scratch copy of golden)
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\reid_check\felix_site.json      (a scratch copy of felix)
    python experiments/reid_tracking/felix_check.py embed | analyse ; python experiments/reid_tracking/felix_joins.py
    python experiments/reid_tracking/embed_bench.py model | paths | cut                   (GPU)
