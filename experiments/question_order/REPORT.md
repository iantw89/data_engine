# Does the order of re-identification questions matter? (2026-11-21)

Question: questions are asked in order of label volume. An answer "this is the earlier person E"
also takes E out of contention in other questions. Would an order that counts this need fewer
answers?

Script: `simulate.py`. Outputs: `C:\data_engine_data\_scratch\question_order`.

## Method

The recording is associated once (all answers, Autofit forward and backward); after that only
tracks are linked again, which is all a re-identification answer changes (5 to 15 s). Start:
no re-identification answer. Each round the open questions are ordered by a policy, the first N
that can be answered are answered, tracks are linked again.

* **felix**: answers come from the record. Two tracks are the same person when the solve with all
  answers has them in one linked track, different when the reviewer said so or the linked tracks are
  tracked at the same time, unknown otherwise. A question with an unknown candidate and no "same"
  is never asked. The record can answer 36 of the 327 questions of the start.
* **golden**: the reference answers every question.

Orders: `volume` (the engine's), `contention` (volume + expected volume of other questions that
lose a candidate, probability from the ranking score), `contention_oracle` (the same with the true
answer known: an upper bound), `random`.

## Results

Felix: questions asked until the record has nothing left to answer (all runs end in the same
state: 290 open questions, 312 to 314 linked tracks).

| Order | 1 per round | 10 per round | 40 per round |
|---|---|---|---|
| volume | 33 | 34 | 39 |
| contention | 33 | 35 | 39 |
| contention, true answer known | 33 | 34 | 39 |
| random (two seeds) | 34 | 38, 38 | 39, 39 |

Felix: open label volume (start 820,854) after 10 and after 20 answers, 10 per round.

| Order | After 10 | After 20 |
|---|---|---|
| volume | 711,577 | 678,487 |
| contention | 712,590 | 680,952 |
| contention, true answer known | 706,682 | 681,375 |
| random | 752,180 / 773,078 | 725,301 / 737,091 |

Golden (14 questions, 17 people): every order and round size needs 14 or 15 answers.

* **Counting contention changes nothing**, not even with the true answer known.
* **Round size does**: 39 answers at 40 per round, 33 one at a time (15% fewer). The six are
  questions that another answer of the same round settles.
* Volume order shrinks the open volume faster than a random order, as intended.

## Why

Contention is everywhere, and it almost never settles a question.

* 302 of the 327 questions have their own track shown as a candidate in another question.
* The 39 answers (29 "same") took 382 candidate entries out of other questions, about 13 per
  "same", and 165 of the 288 questions left lost at least one. Two questions disappeared.
* The lists are long: 12 feasible candidates in the median, 15 or more in 127 questions; 256 of
  288 had more than the four that are shown, 10 fell to four or fewer.
* What does settle questions is a chain: a person whose track broke twice (A, B, C) has a question
  for B (candidate A) and one for C (candidates A and B). "C is A and B" answers B's question.
  The record knows 25 questions that another question's answer settles.

## Limits

* felix: 36 of 327 questions can be answered from the record, so the test is small, and the
  unanswerable questions keep their candidates in contention throughout.
* golden: 14 questions.
* Only re-identification was simulated; cross-view questions were not.

## Found on the way

The association kept in the felix workspace (`solve_state`, round 19) was built before
re-identification answers stopped joining detections (commit `351e98c`): 64 of the 69
re-identification "same" pairs lie inside one component there, 10 in an association made with the
current code. The key of the kept state hashes inputs, not code, so the round-19 solve reused it.
`STATE_VERSION` is raised to 2; the next solve associates again.
