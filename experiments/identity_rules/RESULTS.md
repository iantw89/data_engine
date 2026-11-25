# Who is one person: four rules after the join-rule report (2026-11-23)

The owner, on the report of the re-id join rule (`experiments/reid_join/RESULTS.md`):

> Note, overlapping tracks can be legitimate if the cameras that saw the tracks aren't the same. That would mean a
> flaw in the tracklet merging logic, not an impossibility of simultaneous tracks. 14 and 16 are different. They
> are both wearing black and in a similar area, but not the same. Let's not use a machine-joined track as
> feedback. Yes let's switch it on for the next recording. Each of the three track inconsistencies you flagged are
> indeed problems. I marked them wrong.

Four changes followed. Everything was measured on scratch copies (`C:\data_engine_data\_scratch\identity_rules`:
golden round 8 with its reference, felix round 22 with a read-only backup of the live database of 19:45); the live
workspaces were only read.

## 1. Two tracks at the same time are not automatically two people

### What stood for "cannot be one person" before

| place | test before | now |
|---|---|---|
| the solve's linking step (`solve/identity.py`: a reviewer's "same" is held) | measured apart: 3D positions at 5+ common instants, median distance over 0.5 m | unchanged |
| Build people (`tasks/cluster.py`: a join is held, a track is never offered, the check track) | tracked at 5+ common instants | seen apart (below) |
| the Build-people index (`ClusterIndex.coexist`) | tracked at 5+ common instants | seen apart; `overlap`, `distance`, `heights` kept beside it |
| the training sample of the recording's model (`reid_finetune/sample.py`: known negatives) | tracked at 5+ common instants | seen apart |
| the join rule (`tasks/reid_join.py`: never joins such groups) | tracked at 5+ common instants | unchanged: every same-time pair is left to people |

So the solve already let one person be tracked twice (felix round 22: 14 linked tracks hold two components at the
same instant, 1,769 instants in all); the screens, the index and the fine-tune did not, and on felix that held 69
of the owner's joins.

### What the pairs are (golden, the reference)

310 pairs of tracks share 5 or more instants (`overlap.py`). 7 of them are one person.

| 3D positions at the common instants | two people | one person | unlabelled |
|---|---|---|---|
| measured, more than 0.5 m apart (the closest pair of two people: 0.79 m) | 256 | 0 | 20 |
| measured, within 0.5 m (0.06, 0.10 and 0.35 m) | 0 | 3 | 0 |
| not measured together (one of the two has no 3D position then) | 18 | 4 | 9 |

* **Distance decides where both are measured**, with nothing in between: one person tracked twice is within
  0.35 m, two people are 0.79 m or more apart.
* **"The cameras are not the same" is the usual case for one person tracked twice, but it is no test.** The three
  measured pairs of one person are tracked together for 6, 134 and 348 seconds, and each track is seen by cameras
  of its own nearly all of that time - a camera holds a detection of BOTH at 1 of 64, 36 of 1,340 and 62 of 3,482
  instants (a double detection: box overlap 0.2 to 0.5). But tracks of two people are also seen by disjoint
  cameras: a track seen by one camera only has no 3D position, and golden's track 48 (reference person 14, camera
  golden-6 alone) is tracked for two minutes beside six other people's tracks without sharing a camera with them.
* **One camera holding a detection of each is no proof of two people either**: 5 of the 7 same-person pairs have
  such instants (double detections); one pair of "one person" has two boxes that do not touch in two cameras for
  12 seconds (tracks 9 and 32, reference person 13 - not looked at; a reflection or a reference slip would explain
  it).

### Seen apart in a view (`solve/same_time.py`)

For the pairs that are not measured together the 3D position of the one is projected into the camera of the other
and compared with the other's detection; where one camera holds a detection of each, the two detections are
compared. The gap between the hip centres is counted in box heights ("body heights"), the median over all such
views, with views at 5 or more instants (`views.py`).

| gap in a view, pairs not measured apart in 3D | golden: two people / one person / unlabelled | felix: the owner says different / joined them / not judged |
|---|---|---|
| up to 0.3 | 0 / 4 / 0 | 3 / 18 / 0 |
| 0.3 to 1.0 | 0 / 0 / 3 | 18 / 2 / 4 |
| more than 1.0 | 11 / 2 / 5 | 74 / 0 / 31 |
| no view to compare | 7 / 1 / 1 | 15 / 13 / 5 |

Above one body height the labelled pairs are two people 85 times of 87. The two exceptions are golden's tracks 9
and 32 (above) and tracks 7 and 125 (a hand-over of 3.7 s at the end of a track whose last positions are off).
`RECIPE["reid_finetune"]["apart_heights"]` is 1.0. Between 0.3 and 1.0 the pairs are mixed and stay unknown.
The 3 pairs on felix at a gap under 0.1 that the owner's groups call different were not looked at (a wrong
"different", or one person standing behind the other).

**The rule.** Two tracks tracked at the same time are *seen apart* - certainly two people - when they are
measured more than `apart_m` apart, or more than `apart_heights` body heights apart in a view. Everything else is
unknown: possibly one person tracked twice.

* Build people: a join of two groups that are seen apart is held, as the solve holds it; a group that is tracked
  at the same time as the person without being seen apart is offered like any other, with a "same time" chip and
  a note; a reviewer's join of it is made. The check track is one that IS seen apart.
* The recording's model: only pairs seen apart are negatives.
* The join rule: unchanged. It leaves every pair tracked at the same time to people - whether one person tracked
  twice can be told by appearance was never measured (its replays excluded those pairs), and by geometry 18 of
  the 22 labelled pairs on golden that are not measured together are two people.
* An index written before today has only "tracked at the same time" and behaves as it did.
  `data-engine cluster-index DATASET --retime` adds the tables without embedding anything.

### The 69 held joins of the owner on felix, again (`felix_held.py`)

Round 22's index, the owner's 87 screens, before and after `--retime` on the scratch copy:

| | before | after |
|---|---|---|
| pairs of tracks kept apart for their time | 2,409 | 2,331 seen apart (2,226 in 3D, 105 more in a view); 78 possibly tracked twice |
| joins of the owner that are held | 69 | 15 |
| groups of tracks (people) | 55 | 44 |
| the largest people, in tracks | 17, 14, 10, 10, 9 | 18, 17, 15, 13, 11 |

* **54 joins are released**: nothing measured stands against them.
* **8 stay held because tracks of the two groups are measured apart**, by 1.3 to 16 m: the people of tracks
  3 / 786 and 3 / 7221 (15 and 16 m), 992 / 1817 (9.6 m), 39 / 889 (11.9 m), 7 / 18 (5.2 m) and 1024 / 1186
  (1.3 to 1.6 m, three joins). Either such a join is wrong or one of the two groups holds a track of somebody
  else: these are real contradictions, and what a section of suspected inconsistencies should show.
* **7 stay held because a reviewer's "different" stands between tracks of the two groups** - the three pairs of
  the join-rule report (5196 / 5681, 7490 / 9051, 3760 / 4047) and what was joined to them since.
* The 78 pairs that stay unknown: the owner joined 33, calls 36 different, and has not judged 9. Half of them
  overlap for 1.5 s or less (a hand-over at the ends of two tracks).
* Training sample of the recording's model: 2,869 known negatives before, 2,766 now; the 103 pairs that are no
  longer negatives include the 33 pairs the owner joined.

### Why the views were not merged, and a proposal

The three golden pairs that are one person in one place are each a long track (five or six cameras) and a second
track of two or three cameras running inside it for 6 to 348 seconds, ten to thirty-five centimetres away. The two
tracks alternate in the cameras they share, and at 1 to 3% of the instants one camera reports the person twice
(two boxes of different extent). The association joins two tracklets of one camera only if they show one pose at
EVERY instant they share (`solve/pipeline.one_pose_test`), so a few such instants keep the two components apart
for their whole length. This was read from the pairs' rows, not traced through the association's log.

**Proposal, not adopted** (a change of `RECIPE["temporal"]`, which makes every solve out of date): a track
link "tracked twice" for two components measured within a radius at 5 or more common instants.

| "measured within 0.5 m at 5+ common instants: one person" | pairs | right | wrong |
|---|---|---|---|
| golden (reference) | 3 | 3 | 0 |
| felix (the owner joined them) | 5 | 5 | 0 |

golden's linked-track scores with those three joins (`tracked_twice.py`): linked tracks that hold reference observations
27 -> 24, extra fragments 10 -> 7, impure observations 50 -> 50, coverage unchanged. Eight pairs is the whole
evidence, and the radius would be chosen on them.

**Also not built: one 3D position for a linked track that is tracked twice.** The solve joins the linked track but keeps
both components, so `tracks3d.npz` holds two positions for the person at such an instant. Folding the two
components into one (the union of their views, triangulated again; a camera that holds both is a pose-ownership
question as today) belongs in the solve's cheap part, after the track links; it changes the layout the
recovery, the coverage numbers and the publication read, and was left for a change of its own.

**And the solve does not use the view test.** A reviewer's "same" between tracks that are apart in a view but not
measured apart in 3D is held by Build people and applied by the solve (which then asks about the two poses in
one image). Using `same_time` in the solve's hold is the consistent end state; it is a `temporal` change too.

## 2. Golden's reference persons 14 and 16 are two different people

The owner: "They are both wearing black and in a similar area, but not the same." So the recording's model alone
rates two different people at 0.95 or more, and the second model of the join rule is necessary, not a precaution.

What the coordinator established on the re-id check's golden copy (scripts `experiments/reid_tracking/
persons_14_16_*.py`; outputs in `C:\data_engine_data\_scratch\reid_check`), after the owner pointed at a switch:

* **The switch is in the reference.** Person 14 walks from the rack to the brick wall (sync t about 2390), stands
  there until about t 2800 and walks back. The reference follows her as 14 until t 2801, labels her as 16 at
  t 2821 on golden-6 (confirmed by the owner) and does not label her afterwards; seven more observations of "16"
  on golden-0 at t 2874..2979 look like person 14 to the generic model (not verified). Scores that involve
  persons 14 and 16 in t 2801..2980 are therefore slightly off. The labels live in data_management's store and
  were not corrected.
* **The engine's tracks are not mixed** by anything found: linked track 48 (person 14; 302 labelled observations)
  ends at t 2375, linked track 337 (person 16; 841) starts at the wall later, and her time at the wall - seen by one
  camera - is in no linked track. The fine-tune had the two as known to be different and trained on 63 and 167 crops.
* **All of the model's confusion is that block**: person 14 at the wall, 77 labelled observations on golden-6.
  Engine-trained model: 0.11 to her own minutes at the rack, 0.96 to 0.98 to person 16 (g0: 0.19-0.24 against
  0.76-0.81; generic: 0.50-0.62 against 0.55-0.66).
* **Removing what could be a mis-association does not change it.** The engine-trained model retrained without any
  crop of linked tracks 48 and 337 in t 2250..3100, scored without the 8 doubtful reference observations: "person 14
  at the wall" to person 16 0.980 before and 0.984 after; to her own minutes at the rack 0.107 and 0.044.
* **It is not only the background either**: the block is 0.96 to person 16 seen from golden-5, a top-down view
  with another background.
* **What the evidence supports**: the model knows a person only from where the engine tracked them. It saw
  person 14 in one situation (63 crops, behind the rack's uprights and plates), because her track ended when she
  moved; seen clearly elsewhere she is not recognised and falls onto the nearest look-alike the model knows well.
  A short track of a single situation is where the recording's model fails.

Consequences: the both-models condition stays necessary. A reviewer's join of her tracklet at the wall (Build
people) is exactly the feedback that repairs the model - a human answer, which is what the model may learn from
(section 3).

## 3. A machine join is never feedback

`reid_finetune/sample.from_round` - the one place the recording's model gets its labels - now cuts every linked track
that a machine join holds together back into the parts that people and geometry vouch for
(`without_machine_joins`): the solve records the source of each track link (`solve.json`), and a part is the
linked track's components connected by the links that are not a machine rule's (the solve's motion links, reviewers'
answers). The parts get identities of their own - never positives - and two identities are negatives only on
evidence (seen apart, a reviewer's "different") - so the parts are unknown to each other, exactly as two tracks
that were never joined. A detection of such a linked track that lies in no component is not trained on.

What else learns from tracks, checked:

| what | reads | machine joins |
|---|---|---|
| the recording's model (`data-engine reid-finetune`) | the round's linked tracks | cut back, as above |
| the join rule's warm-up and audit counts | reviewers' answers on Build-people screens | never counted (`reid_join.judged`: answered tasks only) |
| the triage rule's evidence | reviewers' answers to triage questions | not involved |
| the similarity curves of `link_ranking` | fixed recipe values | not fitted on a recording |
| the Build-people index | the round's linked tracks | a joined track is one track on the screens - display, no label |

Test (`tests/test_identity_rules.py`): the same recording as two rounds, one with a machine join and one without,
gives the same training sample - the same crops, the same pairs of one person, the same known negatives.
What the test cannot show: a motion link the solve made only because a machine join had removed a competing
candidate counts as geometry here. No replay of a fine-tune on the golden copy was run (no GPU time was spent).

## 4. On for the next recording

`RECIPE["reid_join"]["enabled"]` is True with `new_recordings_from` "2026-11-23". The rule acts in a workspace
whose database was created on or after that date (the database now records `workspace_created`), or where an
operator switched it on: `data-engine reid-join DATASET --enable` (`--disable` switches it off; what it joined
stays until `--revoke`). felix and golden were created before: off, and `data-engine reid-join felix...` says why.
No stage hashes this section of the recipe (nor `reid_finetune`, nor `cluster`), so no stage of an existing
workspace goes out of date; `temporal` was not touched.

## The three answers the owner marked

Read from a backup of the live felix database taken at 20:07:

| pair of tracks | "different" | "same" | now |
|---|---|---|---|
| 5196 / 5681 | #27, round 18, active | #456, round 19, active | open question #876 "Two answers contradict each other" |
| 7490 / 9051 | #562, round 19, active | #947, round 20, active | open question #877 |
| 3760 / 4047 | #870, round 20, active | on a Build-people screen, not applied yet | the next round will hold the join and ask |

Nothing in the database supersedes any of the three "different" answers. The only answer recorded since the
Build-people screens is a person review of 19:44 (task #973, person of track 18): one image, `felix-1/2399/5` -
a crop of track 1147 - marked "not this person". So the next round will not treat the three pairs as resolved:
each "different" stands, the "same" is held, and Build people keeps holding the seven joins that depend on them.
The way to say which answer is wrong is the question itself (#876, #877; a third after the next round): choosing
the wrong one there is the later explicit answer that supersedes it.

## With the section of suspected inconsistencies (`tasks/inconsistency.py`, merged meanwhile)

* A verdict there that takes an answer back counts in Build people at once: `cluster.state_of` leaves out the
  constraints of `inconsistency.pending_withdrawn` (the round that supersedes them makes it durable).
* A "same" recorded by a verdict joins linked tracks, like a re-identification or Build-people answer - also between
  tracks that are tracked at the same time: the crops of a verdict are not views of one moment, and "one person
  tracked twice" is a track link the solve makes unless the two are measured apart. `stages/solve.py` treats
  the task type `inconsistency` as across-time, and a verdict's "same" is always recorded as such.
* Its list "Joined, but tracked at the same time" is `State.held` minus what a "different" explains, so it follows
  the new definition. On the retimed felix copy it is empty: all 15 joins still held also have a reviewer's
  "different" between their two groups and are listed as clashes (10 items) - among them the 8 whose groups are
  measured 1.3 to 16 m apart. The section does not show that distance (`ClusterIndex.distance` has it).

## Reproduce

    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\identity_rules\golden_site.json
    python experiments/identity_rules/overlap.py golden
    python experiments/identity_rules/views.py golden
    python experiments/identity_rules/tracked_twice.py golden
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\identity_rules\felix_site.json
    python experiments/identity_rules/overlap.py felix          (the index as it was written)
    python experiments/identity_rules/felix_held.py            (retimes the scratch index)
    python experiments/identity_rules/views.py felix
    python experiments/identity_rules/tracked_twice.py felix
    .venv\Scripts\python.exe -m pytest tests/test_identity_rules.py -q
