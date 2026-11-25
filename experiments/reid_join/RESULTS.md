# A rule that joins tracks across a gap by appearance: built, replayed, off (2026-11-23)

The owner lifted the rule that appearance never joins or cuts ("If we can safely use re-id to join or cut, then we
should do it. It's not a universal rule."). The re-id check (`experiments/reid_tracking/CHECK.md`, section 3) found a
candidate: join two tracks when the recording's own model says 0.95 or more AND the generic model 0.7 or more. This
is that rule built into the engine as an audited machine rule - `src/data_engine/tasks/reid_join.py`,
`RECIPE["reid_join"]`, **switched off** - and what it does when it is replayed on felix and golden. Everything ran on
scratch copies (`C:\data_engine_data\_scratch\reid_join`); the live workspaces were only read (felix's database
through a read-only backup). Nothing in `RECIPE` is switched on, recovery stayed held.

## 1. Short answers

* **What it does.** On the Build-people index (tracks with clear crops, embedded by the recording's own model) it
  joins two groups of tracks when every pair of their tracks is alike by BOTH models, and nothing a reviewer said
  or the tracks' times speak against it. The joins show at once in People and in the next Build-people screens;
  the next round records them as `machine:reid_join:v1` and the solve applies them.
* **felix, replayed from before the owner's 87 Build-people screens:** 91 joins, **none against anything the owner
  said**. 70 lie inside the people the owner built; 21 join two of the owner's people that the owner also called
  the same on a screen, where the screen's join was held because other tracks of the two overlap in time. The
  joins make 76 of the owner's 141. A reviewer who answers as the owner did would need 85 screens instead of 102
  (17% fewer) and rule in 95 tiles instead of 212 (55% fewer).
* **golden, the model the engine trained itself (not g0):** 3 joins of its 27 tracks, all right (9 would be
  needed; only 7 same-person pairs of tracks are never tracked at the same time). The rule's own procedure on
  finer units cut with the reference: a person's minutes 115 joins of 140 needed, raw tracklets 243 of 544 - **no
  wrong join, no group that mixes two people**, on the whole recording and on its second half.
* **The recording's model alone is not safe, and 0.7 is close to the edge.** Without the generic model the rule
  joins golden's persons 14 and 16 (raw tracklets). The generic model puts raw tracklets of that pair at up to 0.68. The
  proposed `generic_min` is therefore **0.75**, not 0.7: on felix it costs no join, on golden's units 7% of them.
* **On felix as it stands the rule has nothing left to do** (the owner made every join it would make); it would go
  straight to "adopting" there (99 pairs it would join were ruled in by the owner, none ruled out). Its use is the
  next recording, and felix after its next solve.
* **A side finding for the owner:** three "different" answers of re-identification tasks (rounds 18 to 20) stand
  between tracks that both models put at 0.99 / 0.91-0.93 and that the owner later called the same person on
  Build-people screens (felix tracks 5196/5681, 7490/9051, 3760/4047). The rule leaves them alone - a
  "different" is never joined over - but one of the two answers of each pair is wrong.

## 2. The rule

`RECIPE["reid_join"]` (proposed values; `enabled` False):

| setting | value | meaning |
|---|---|---|
| `recording_min` | 0.95 | cosine of the two tracks' mean vectors, the recording's own model |
| `generic_min` | 0.75 | the same by the generic model (fast-reid as it comes, other people blanked) |
| `min_crops` | 6 | clear crops a track needs to take part (the index holds tracks from 4) |
| `warmup` | 20 | pairs the rule would have joined that reviewers joined themselves, in a row, before it joins anything on a recording |
| `audit_share` / `audit_share_near` | 0.1 / 0.5 | share of its joins left to people; of those within `near_recording` 0.01 / `near_generic` 0.05 of a threshold |
| `max_rejected` | 0 | pairs it would join that a reviewer may rule out before it is suspended |
| `evidence_crops` | 6 | detection keys per track a recorded join names |

**Joining.** Groups are what reviewers have joined so far (applied answers, the screens answered since, person
reviews). Two groups may be joined when EVERY pair of their tracks passes both thresholds (complete linkage), every
track has enough crops, and none of this holds between them: tracked at the same time (the index's `coexist`); a
reviewer's "different" between any two of their tracks; a pair a reviewer was shown and left undecided; a join a
reviewer said that was held; a track of a join that was withdrawn before. The most alike pair of groups is joined
first (by the least alike pair of tracks across them), then again, until no pair passes. Because a blocked pair
stays blocked through every later join, a join that would put two tracks a reviewer separated into one person -
directly or through other joins - is never made.

**Where it acts.**
* `cluster.state_of` works the joins out on top of everything reviewers have said, each time: the lane chart, the
  board and the next screens include them at once, and a reviewer's later "different" (a screen, a person review)
  takes a track out again without anybody superseding anything. `state_of(..., machine=False)` is what reviewers
  said, alone. Once a solve has applied a join its tracks are one track of the next index; a "different" between
  its crops is then judged, at the next round's start, on the index the join was made on.
* `Engine.advance`, after the reviewers' answers became constraints and before any stage: `reid_join.review`
  (withdraw what a reviewer or the last solve contradicted, count the evidence, decide the state), then
  `reid_join.adopt` (record the joins). A recorded join is `same(crops of the one group, crops of the other)`,
  source `machine:reid_join:v1`, never `human`, keyed by detection keys, with the two similarities, the thresholds
  and the least alike pair in its detail.
* The solve reads it as a track link of its own kind (`Constraints.machine_across`, not `same`): made after
  every human answer, and only where no "different" and no measured position stands against it. What it cannot
  make is neither a held answer nor a question: it is reported (`Links.machine_held`, `solve.json`), and the rule
  withdraws that join at the next round and leaves its tracks to people.
* The Build-people index holds the generic model's vectors of its crops (`cluster_index.generic_vectors`). An
  index written before has none and the rule stays idle; `data-engine cluster-index DATASET` rebuilds it (felix:
  42 s on the scratch copy; identical tracks, crops and recording vectors, generic vectors equal to the check's
  to a cosine of 0.9999998).

**Warm-up.** State `collecting` until reviewers have, on this recording and this index, joined `warmup` pairs the
rule would have joined, in a row; any such pair ruled out starts over (and, with `max_rejected` 0, suspends).

**Audit.** A hash of the dataset and the least alike pair decides, reproducibly, which joins are left to people.
A sampled join is simply not made - nor is anything that would put its two groups into one person behind the
reviewer's back - so the pair stays an ordinary Build-people question, and the groups of sampled pairs are asked
about first. The reviewer is not told which candidates are audits; nothing about it is in the task. The evidence is
every pair the rule would join that a reviewer judges on a screen, sampled or not: "in" confirms, "out" rejects.
The dashboard's Engine details (admin only) show the state, the confirmed and rejected counts and the 95% upper
bound on the share of wrong joins (0 wrong of n: about 3 / n); `data-engine reid-join DATASET` prints the same.

**Suspension.** More than `max_rejected` rejections - a screen's "out" on a pair it would join, or a reviewer's
"different" between tracks it had joined - suspend the rule on the recording: its joins since the last passed
audit are withdrawn (kept, inactive, with the reason) and it joins nothing until an operator resumes it
(`--resume`; it then needs the warm-up anew). `--revoke` withdraws everything.

**Switching it on:** `RECIPE["reid_join"]["enabled"] = True` in `src/data_engine/config.py`, with a decision-log
entry; then `data-engine cluster-index DATASET` for a dataset whose index was written before 2026-11-23.

## 3. felix (`replay_felix.py`)

The index of round 22: 196 tracks, 3,795 crops. The owner's 87 answered screens built 35 people of two or more
tracks with 141 joins, ruled out 830 pairs, left 18 undecided, and said 69 joins that were held (two people called
the same who are tracked at the same time somewhere). Truth for a join: **right** - inside one of the owner's
people; **wrong** - some pair of its tracks is known to be two people (ruled out, or their people are tracked at
the same time and the owner did not call them the same); **said the same, held** - between two of the owner's
people whom the owner called the same on a screen; **never judged**.

**From the state before the screens** (the applied answers of round 22 only: 281 "different" pairs, one group):

| | joins | right | wrong | said the same, held | never judged | of the owner's 141 joins |
|---|---|---|---|---|---|---|
| the rule, no audit | 91 | 70 | 0 | 21 | 0 | 76 |
| the rule with its audit sample | 85 (+12 left to people) | 65 | 0 | 20 | 0 | 72 |

The 12 left to people: 8 right, 4 said-the-same-held. The least alike join made: 0.951 / 0.758. The 21 joins
between two of the owner's people are at 0.957 to 0.997 by the recording's model: the owner said these are one
person, the screen could not join them because OTHER tracks of the two are tracked at the same time, and the rule
joins the tracks that are not. Whether such a pair of people is one person tracked twice or holds a mixed track is
the open question CHECK.md already raised; the rule's own groups never contain two tracks tracked at the same time.

**Screens.** A reviewer who answers every tile as the owner did (rule in what the owner called the same person,
rule out what is known to be someone else, leave the rest), until nobody is left to build:

| | screens | tiles shown | tiles ruled in |
|---|---|---|---|
| without the rule | 102 | 905 | 212 |
| with the rule, no audit | 85 | 752 | 95 |
| with the rule and its audit | 88 | 781 | 100 |

The rule takes over more than half of the ruling-in and a sixth of the screens: most screens are not spent on
joining but on the one screen per person and per loose tracklet on which nothing is added.

**Thresholds** (no audit, from the state before the screens; wrong joins in every cell: 0):

| recording_min | generic_min none | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 |
|---|---|---|---|---|---|---|
| 0.93 | 97 joins / 80 of the owner's | 97 / 80 | 95 / 79 | 93 / 77 | 93 / 77 | 86 / 71 |
| 0.94 | 95 / 79 | 94 / 78 | 93 / 78 | 91 / 76 | 91 / 76 | 85 / 71 |
| 0.95 | 94 / 78 | 93 / 77 | 92 / 77 | 91 / 76 | **91 / 76** | 85 / 71 |
| 0.96 | 87 / 73 | 86 / 72 | 86 / 72 | 86 / 72 | 86 / 72 | 82 / 68 |
| 0.97 | 83 / 69 | 82 / 68 | 82 / 68 | 82 / 68 | 82 / 68 | 79 / 65 |

`min_crops` at 0.95 / 0.7: 4 and 6 crops 91 joins, 8 crops 88, 12 crops 83 (196 / 184 / 167 / 152 tracks have that
many). felix cannot tell the cells apart by errors - there are none, also not for the recording's model alone
(complete linkage over groups is stricter than the pairs CHECK.md counted: 11 wrong pairs at 0.90 there).

**On top of everything the owner has said:** nothing. The rule would add no join today (also not if the 18 pairs
left undecided were not protected). Three pairs it would otherwise join are kept apart by earlier "different"
answers (section 1, the side finding).

**Warm-up and audit as they would have gone.** Of the pairs the owner judged on the 87 screens, 99 are pairs the
rule would have joined: all 99 ruled in, none ruled out (95% bound on the share of wrong joins: 3.0%); 11 of them
fall in the audit sample. The warm-up of 20 would have been reached on the 11th screen.

**The engine's path** on the scratch database (`replay_felix.py engine`: the rule on for that process, `review`
then `adopt` as a round's start does): state `adopting` (confirmed 99 in a row, rejected 0), 0 joins recorded - as
above, nothing is left - and the summary, the overview and the next screen come out as without the rule.

## 4. golden (`replay_golden.py`, `golden_units.py`)

The copy holds round 8 (no human answer in it) and the model the engine trained on round 8's tracks
(`experiments/reid_tracking/golden_own.py`), never shown the reference. Truth: the reference person most of a
track's labelled detections show (the least pure track: 98.6%).

**Tracks.** 27 of the 29 tracks have clear crops; 17 people, so 9 joins are needed, but only 7 same-person pairs
of tracks are never tracked at the same time (51 pairs of different people are not). The rule: **3 joins, all
right** (the four tracks of reference person 8), one of them in the second half only; the same in every cell of
the grid 0.93-0.97 x 0.6-0.75 and for 4, 8 or 12 crops; 2 joins at generic 0.8; the recording's model alone at
0.93 adds one join with a track that has no reference label. The most alike pair of tracks of different people is
at 0.837 / 0.715. (Persons 14 and 16 are tracked at the same time for 5 s: at track level the rule cannot join
them at all.)

**The rule's own procedure on finer units** cut with the reference (pure by construction; vectors of every
labelled detection, up to 24 per unit): a person's minute, 157 units, 140 joins needed, never two units of one
minute; the adopted tracker's raw tracklets with a clear majority person, 561 units, 544 joins needed, never two
raw tracklets less than 10 s apart.

| recording_min | generic_min | minutes: joins | wrong | raw tracklets: joins | wrong | groups that mix two people |
|---|---|---|---|---|---|---|
| 0.95 | none | 130 | 0 | 311 | 1 (persons 14, 16) | 1 |
| 0.95 | 0.6 | 128 | 0 | 287 | 1 (14, 16) | 1 |
| 0.95 | 0.65 | 126 | 0 | 277 | 1 (14, 16) | 1 |
| 0.95 | 0.7 | 124 | 0 | 261 | 0 | 0 |
| **0.95** | **0.75** | **115** | **0** | **243** | **0** | **0** |
| 0.95 | 0.8 | 109 | 0 | 216 | 0 | 0 |
| 0.93 | 0.7 | 126 | 0 | 276 | 0 | 0 |
| 0.93 | 0.75 | 115 | 0 | 254 | 0 | 0 |
| 0.97 | 0.7 | 117 | 0 | 228 | 0 | 0 |
| 0.90 | 0.7 | 127 | 0 | 287 | 0 | 0 |
| 0.90 | none | 137 | 0 | 368 | 1 (14, 16) | 1 |

Second half only (units after t = 3054), at 0.95 / 0.75: 21 and 30 joins, none wrong. Every pair of units of
different people that the recording's model puts at 0.9 or more is persons 14 and 16 (6 pairs of minutes, 13 of
raw tracklets); the generic model gives those at 0.95 or more 0.43 to 0.61 (minutes) and 0.08 to 0.68 (raw tracklets).
So the generic model is what keeps the two apart, and 0.7 is 0.02 above the worst case: **0.75** leaves a
margin and costs 9 of 124 and 18 of 261 joins here, none on felix.

**A real round with the rule on** (`replay_golden.py round`; no warm-up, since golden has no Build-people answers
to warm up on, and no audit sample; recovery held): see section 5.

## 5. What the engine does with the joins (golden copy, a real round)

Three rounds on the scratch copy, each `Engine.advance` with Autofit and the solve forced (11 to 13 minutes;
recovery held, so no recovery laps - round 8 of the live workspace had them, which is why its numbers differ a little
from all three):

| | round 8 (as copied) | round 9: the rule on | round 11: a reviewer contradicts a join |
|---|---|---|---|
| joins of the rule in force | - | 3 | 0 (3 withdrawn) |
| track links the solve made from them / could not make | - | 7 / 0 | - |
| linked tracks in the solution | 29 | 25 | 28 |
| linked tracks of reference person 8 | 4 | 1 (2,677 labelled detections, 99.96% person 8) | 4 |
| fragments per person | 1.59 | 1.47 | 1.65 |
| linked tracks that mix people / impure observations | 4 / 50 | 4 / 43 | 4 / 43 |
| pair precision / recall (simultaneous, across cameras) | 0.9980 / 0.902 | 0.9984 / 0.9004 | 0.9984 / 0.9004 |
| coverage | 0.9694 | 0.9673 | 0.9673 |
| open questions (of them identity links) | 77 (15) | 81 (12) | 84 (15) |

* **Round 9** (`replay_golden.py round`). At the round's start the rule recorded three joins - tracks 470 + 553
  (0.998 / 0.927), 6 + 769 (0.997 / 0.884), then the two pairs (0.995 / 0.766) - as `machine:reid_join:v1`. The
  solve made seven track links from them (a join names several tracklets), held none, and nobody was asked
  anything about them: reference person 8 is one linked track instead of four. The new round's index was built by the
  solve with the generic vectors, and shows the four tracks as one.
* **Round 11** (`replay_golden.py contradict`) is also the control. A "different" as a person review records it,
  between two crops of what had been tracks 470 and 553 - by then inside ONE track. At the round's start the rule,
  looking at the joins on the index they were made on, found the contradiction, withdrew all three joins of that
  person (kept, inactive, with the reason "a reviewer said two of the tracks it joined are different people";
  nothing says which of the three was wrong) and suspended itself. The solve made no machine link; the person is
  four linked tracks again and the "different" stands. Every score that does not count linked tracks is the same in
  rounds 9 and 11: the joins changed nothing but the three linked tracks they merged (and three identity-link
  questions fewer).
* Found and fixed on the way: with no warm-up the rule failed at its first review; a "different" inside a track
  that a solve had already merged was not seen as a contradiction (the first contradiction round, stopped, ran
  that code: the solve respected the "different", but the rule would only have withdrawn two of the three joins a
  round later and would not have suspended). Both have tests now.

## 6. Proposal

* The recipe values of section 2. They are the candidate rule moved one step to the careful side where that was
  free or nearly free (`generic_min` 0.75, `min_crops` 6); nothing was tuned to remove an error - there was none to
  remove at the candidate.
* Switch on per the owner's decision; the first recording it runs on should be watched through the dashboard box
  (confirmed / rejected, joins, audits).

## 7. What is still unproven

* **The thresholds come from the two recordings they are scored on.** 17 people on golden, about 35 on felix, one
  site, one day each. Counted by people, 0 wrong joins bounds the share of wrong joins at a few percent, not at a
  fraction of one. No third recording had a part in this. The warm-up (20 of the reviewers' own joins on each new
  recording), the audit sample and the suspension at the first rejected pair are the rule's substitute for it.
* **Look-alikes.** One pair of people on golden (reference persons 14 and 16) defeats the recording's model. The
  generic model separated them (at most 0.68), and nothing says the next pair of look-alikes stays under 0.75.
  **Settled 2026-11-23: they are two different people** (the owner: "both wearing black and in a similar area,
  but not the same"). The recording's model fails on person 14 where the engine had not tracked her: its track of
  her ended when she walked to the brick wall, it had seen her in one situation only (63 crops), and her 77
  observations at the wall come out at 0.96-0.98 to person 16 - also after retraining without every crop near the
  hand-over, and also against a view with another background. The reference has a switch there too (it labels
  person 14 as 16 from t 2821). So the second model is necessary, not a precaution; the account is
  `experiments/identity_rules/RESULTS.md` section 2.
* **The 21 joins between people the owner "called the same but could not join".** They agree with what the owner
  said; they are right only if those pairs of people really are one person tracked twice. The rule never puts two
  tracks that are tracked at the same time into one group, but it does decide which of the non-overlapping tracks
  go together.
* **The model is trained on the engine's tracks**, and a join the rule makes becomes one track of the next solve,
  on which the next fine-tune trains. A wrong join would teach the model that two people are one. The generic
  model is not trained and is the brake on that loop; it was not measured over several rounds.
* **The screens saved are a replay**, not a measurement: one simulated reviewer who answers as the owner did.
* **felix's own solve with machine joins was not run** (a felix round takes 75 to 100 minutes and there is
  nothing for the rule to join there today); the rounds were run on golden, where the rule had three joins to
  make. A round with dozens of machine joins has not been seen.
* **The dashboard box and the command** were checked by their code and tests, not looked at in a browser with the
  rule on.
* **Motion** between the two tracks is not used. CHECK.md found it adds nothing at felix's gap lengths; short
  gaps were not separated.

## 8. Cuts: what a question "this track may hold two people" would need (not built)

CHECK.md: the lowest similarity between what comes before and what comes after a point in a track finds 10 of 12
mixed raw tracklets on golden's unseen half at 3 false alarms (fine-tuned model; the generic model 1 of 12), and 21 of
the 30 crops the owner flagged as "someone else" on felix lie below the 1% point of the unflagged crops. That is a
reason to ask, not to cut. A question type for it would need:

* **Where the score comes from:** per track of the index, the crops in time order and the cosine between the mean
  vector before and after each point; the lowest value and its place. It needs a vector for more than the index's
  24 crops per track to place the cut (the index samples; a cut needs the neighbourhood of the candidate point
  embedded densely - the throughput work on embedding decides whether that is cheap).
* **The question:** the crops before and after the point side by side ("is this the same person?"), with the
  answers the engine already has: *same* (nothing recorded - unknown is not negative, or a `same` that protects
  the track from being asked again), *different* (a human `split` at that detection: `stages/solve.load_constraints`
  already cuts the tracklet there and records `different(before, after)`), *one crop is someone else* (the
  existing image flag).
* **Which tracks to ask about:** those below a threshold set on the recording's own distribution (the 1% point of
  tracks nobody flagged), most detections at stake first; never a track a reviewer has already confirmed on a
  person's page.
* **What it must not do:** cut by itself. A track that mixes two people is rare (golden: 12 of 267 raw tracklets, 4
  mixed linked tracks after the solve), the false alarms are of the same order as the hits, and a wrong cut costs a
  reviewer's join to repair.
* **Its evidence:** as for the join rule - the share of asked tracks a reviewer cuts, per recording, before
  anything more is built on the score.

## 9. Reproduce

    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\reid_join\felix_site.json
    python -m data_engine.cli cluster-index felix_20251223173052_20251223183103
    python experiments/reid_join/replay_felix.py replay
    python experiments/reid_join/replay_felix.py engine
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\reid_join\golden_site.json
    python -m data_engine.cli cluster-index golden_20250505071549_20250505080000@first600s
    python experiments/reid_join/replay_golden.py replay
    python experiments/reid_join/golden_units.py
    python experiments/reid_join/replay_golden.py round
    python experiments/reid_join/replay_golden.py contradict
    .venv\Scripts\python.exe -m pytest tests/test_reid_join.py -q

Outputs: `felix_replay.json`, `felix_engine.json`, `golden_replay.json`, `golden_units.json`, `golden_round.json`,
`golden_contradict.json` in `C:\data_engine_data\_scratch\reid_join`.
