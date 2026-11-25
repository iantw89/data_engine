# Suspected inconsistencies: what is listed, how often it is right, how it is resolved (2026-11-23)

The owner: "Each of the three track inconsistencies you flagged are indeed problems. I marked them wrong. This is a
good catch and it proves we can catch some problems. Add a section on the task page which surfaces suspected
inconsistencies."

Code: `src/data_engine/tasks/inconsistency.py` (the detector and the verdicts), `web/static/inconsistencies.js` (the
section), routes in `web/app.py`. Scripts here: `measure.py` (the numbers below), `sheets.py` (contact sheets to
look at a sample). Everything was measured on scratch copies (`C:\data_engine_data\_scratch\inconsistencies`): felix
with a read-only backup of the live database taken 2026-11-23 19:56 and the round-22 index that holds both models'
vectors; golden as the join-rule work left it (round 11). Nothing was written to a live workspace.

## 1. What a suspicion is

A *statement* is one "same" or "different" a person made: an active human constraint, or what an answered task that
no round has applied yet will record. felix has 601 "same" and 1,269 "different" statements over 196 indexed tracks.
Every item is a suspicion, never a fact, and nothing is decided from it: a person looks and gives a verdict, which is
a new answer of its own.

| kind | what is listed | felix | golden |
|---|---|---:|---:|
| clash | a "different" between two tracks that a chain of "same" answers also joins; one item per answer suspected | 10 | 0 |
| appearance | an answer nothing contradicts yet that both models rate the other way | 0 | 1 |
| same_time | a join a reviewer made that Build people holds because the two people are tracked at the same time | 12 | 0 |
| two_people | a track whose earlier and later crops look unlike each other | 4 | 0 |
| odd_crop | a crop that looks unlike the rest of its track and that nobody has flagged | 10 | 2 |

**The suspect of a clash.** A clash has two or more answers that cannot all hold. felix has 55 pairs of tracks with a
contradicted "different"; most hang on a few answers, so the list is by suspect, not by pair: the answer appearance
speaks against most (a "different" between tracks that look alike, a "same" between tracks that look unlike), with
the other answers shown as what it stands against. A person who says the suspect is right ("nothing is wrong")
moves the clash to the next most suspect answer.

**"Looks like".** The recording's model and the generic model, on the mean vectors of the two sides' tracks (for an
image flag: the flagged crop against the rest), with six or more clear crops a side. *Same person*: the join rule's
thresholds (0.95 and 0.75). *Different people*: both models low (at most 0.3 and 0.6).

## 2. Hit rates

### The three known mistakes
All three are found, as clashes, at positions 5, 6 and 7 of 36; in each the suspect is the earlier "different"
(tracks 5196/5681, 7490/9051, 3760/4047; recording model 0.991, generic 0.91-0.94) and the item says "looks like the
same person". The four items above them are "same" answers that clash with 47, 18, 11 and 5 other answers.

### What the appearance rule would say about answers whose truth is known
Every pair of indexed tracks that are not tracked at the same time, as if a person had answered about it:

| | pairs | "looks same" | "looks different" | nothing strong |
|---|---:|---:|---:|---:|
| golden, one person by the reference | 7 | 6 | 0 | 1 |
| golden, two people by the reference | 54 | 0 | 43 | 11 |
| felix, one person as the owner built them | 570 | 372 | 1 | 197 |
| felix, two people by the owner's "different" | 630 | 3 | 310 | 317 |

* A right answer would be called wrong 0 times in 61 on golden and once in 1,197 on felix (the three "two people
  that look the same" on felix are the three known mistakes themselves).
* A wrong "different" would be caught 6 times in 7 (golden) / 65% (felix); a wrong "same" 43 in 54 / 49%.
* On golden the one answer listed is the "different" the join-rule test put between tracks 570 and 672: both are
  reference person 8.

### Clashes, by eye (contact sheets; my reading of small crops, not the owner's)
* Every clash is real by construction: the answers named cannot all hold. What can be wrong is the suspect.
* Of the ten suspects: three confirmed by the owner. One more looks wrong to me (a Build-people join of tracks 922
  and 7423: a man in shorts and a man in long trousers; appearance 0.34 / 0.50, just above the thresholds).
* The four "same" answers at the top are not clear by eye. In two of them (5432/5674, 1690/4082) the crops of the
  answer itself look like one person while the tracks as wholes look unlike: more likely a track that holds two
  people than a wrong answer. The similarity is of the tracks, because the crops of an old re-identification answer
  are mostly not in the index; the screen says "to the computer the two sides look like different people", and
  "nothing is wrong with this answer" is offered.

### Tracks that may hold two people
* felix: 4 of 184 scored tracks at 0.45 or less. By eye: two clearly hold two people (1489: a man in a white shirt,
  then a man in a black shirt and green shorts; 1024 likewise - both are also in clashes), one holds a single crop of
  somebody else from another camera (4210), one is unclear (7282).
* golden: none of the index's 26 tracks is raised, and none is mixed by the reference among its indexed crops: no
  false alarm, nothing to find. At raw-tracklet level (`experiments/reid_tracking/CHECK.md`) the same score found 10 of
  12 mixed raw tracklets on the unseen half at 3 false alarms.

### Crops unlike their track
* felix, at 0.25: 20 crops. Eight of them the owner had already flagged "someone else" on other screens, without
  this list (of 24 such flags among indexed crops): those are not listed again. Of the ten listed (two more belong
  to the tracks above), by eye six show somebody else or several people, four are unclear.
* golden: two of 582 crops raised, both without a reference label; none of the 526 labelled crops is raised, and
  none of them shows another person than its track.
* At 0.4 it would be 42 crops with 10 of the owner's flags; at 0.2, 14 with 4. 0.25 is where half of what is raised
  is known or looks wrong.

### Joins held for being at the same time
Twelve pairs of people from the 69 held joins of felix (24 of the 69 also have a "different" between them and are
listed as clashes). Overlaps from 1.3 s to 119.5 s. Two looked at: an orange shirt and blue shorts on both sides for
two minutes - one person tracked twice; a woman in a dark top and a figure in a white jacket - unclear. No hit rate
is claimed: the owner pointed out that two tracks at one time can be one person seen by different cameras, and the
rule for that is being changed elsewhere. The section lists whatever `State.held` calls held and will follow it.

### Left out
* *Machine joins that failed their audit* as a kind of its own: a pair the rule would join that a reviewer rules
  out is a "different" both models call the same person - it is listed as `appearance` (or `clash`) already. The rule
  is off everywhere, so there was nothing to measure.
* *A jump in 3D position*: not built. The swap check owns motion evidence; nothing here measured it.
* *A "same" that looks unlike but is tracked at the same time* is listed under `same_time`, not twice.

## 3. The section

* **Where.** On the task page: a chip with the count next to the task types, and a section under the task
  (closed until opened). The same list as a page (`/d/<id>/inconsistencies`), linked from *My work*, *People* and
  the dashboard's open tasks, each with the count. *How to* has a short section. English and Spanish.
* **An item** opens a compact view over the page: the answers involved, each with the crops of its two sides side
  by side (the runner's own figures: magnifier, room view, enlarge), what was said and when, what the computer makes
  of it in plain words, and the ways to resolve it. A track: its earlier crops against its later ones. A crop: the
  crop against the rest of its track.
* **Who.** Everybody who may see the recording sees the list. A verdict needs the task type `inconsistency`, which
  goes with Build people: the labeler while the recording is theirs (they do not wait for anybody), the validator at
  the check, the admin always. Others can look.
* **What a labeler or validator gets**: no similarity numbers, no question types or round numbers, no paths; whose
  answer it was only where it is their own ("A reviewer said ..."). The admin sees names and numbers.

## 4. Resolving

Every verdict is an answered task of type `inconsistency`; the next round applies it. Earlier answers are never
edited. Until a round has applied it a verdict can be taken back (one's own; the admin: anybody's).

| verdict | records | effect |
|---|---|---|
| "This was wrong" on an answer | the opposite ("same" for a "different" and the other way round) on the crops shown | the answer is superseded by it when the round applies it; what a "different" said about crops that were not shown is said again |
| "Two people: A and B are different" (track) | `split` between the crops shown before and after | the solve cuts the track |
| "A is someone else" / "not a person" (crop) | as the image flags of any question | as there |
| "Nothing is wrong" / "one person" | nothing | the item is not listed again for anybody; a clash moves to its next suspect |
| "Not sure" | nothing | not shown to this person again; others still see it |

* The item leaves the list at once. Build people follows at once where it can: an answer "same" that was taken back
  keeps the two apart, a crop called someone else is not shown again. A "different" that was taken back still
  stands until the round supersedes it (`inconsistency.pending_withdrawn` names those rows; `cluster.state_of`
  could leave them out - it is being changed elsewhere and was not touched).
* A "same" recorded between tracks that are not tracked at the same time is a join across a gap: it carries the
  task type `reidentify` (and `origin_task_type: inconsistency`), which is how `stages/solve.py` and
  `autofit_hints.py` tell a join of linked tracks from a join of detections.
* A pending Build-people join that is taken back has no constraint yet: whichever of the two a round applies
  first, the join is superseded by the verdict's "different" (`inconsistency.settle`).
* The existing `answer_conflict` questions (ten are open on felix) stay as they are: the solve raises them after a
  round, for the validator. This list finds the same kind of clash before a round, from the answers as they stand;
  a clash resolved here is not reported by the next round.

## 5. Verified

* Tests: `tests/test_inconsistency.py` (18: every kind, every verdict, the round applying it in either order, taking
  back, the roles over the web); the whole suite passes (672 passed, 2 skipped, 2 xfailed).
* In the browser, scratch copy of felix, port 8616: as the labeler (Spanish) the list of 36, the chip and the
  section on the task page, an item's view; "this was wrong" on 5196/5681 (36 -> 35, listed under verdicts not
  applied yet) and "not sure" on a track (34 for her, still 35 for the admin). As the admin (English): names and
  numbers shown, the magnifier on a crop, Escape closes, both verdicts taken back (36 again). No console errors.
  Screens: `C:\data_engine_data\_scratch\inconsistencies\screens`.
* Speed on felix: making the list 0.4 s plus the Build-people state (0.3 to 2 s) the first time after an
  answer; kept until something changes (3 to 6 ms); over HTTP 43 ms the list, 26 ms an item. No model runs.
* The live felix database, read-only at about 20:20: the three "different" answers (constraints 27, 562, 870) are still
  active and nothing has been recorded about them; the only answer since is one image marked on a person's page at
  19:44. There was no way to record "this answer was wrong" before this section, so all three are listed, and
  "This was wrong: it is the same person" on each records it.

## 6. Open

* No round has applied a verdict on real data (unit tests only); a solve with the superseded answers was not run.
* The similarity of an answer is that of its tracks; where a track holds two people the suspect can be the wrong
  one of a clash (section 2). Showing the answer's own crops is what guards against it.
* The thresholds come from felix and golden, the recordings they are scored on.
* `same_time` will change with the definition of "at the same time" (same camera only).
* The Spanish is a first draft.
