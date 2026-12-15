# de2: the system

The stored state of a recording, the three actors that change it, and everything derived from it. Back to the
[root README](../../README.md). Neighbours: [pipeline/](pipeline/README.md) (how a state is created),
[web/](web/README.md) (pages and tools), [publishing](../../docs/publishing.md), [design principles](../../docs/design.md).
Detail: [docs/REDESIGN.md](../../docs/REDESIGN.md) sections 1-8, 12-15.

## Parts

One stored state per recording. Three kinds of actor change it, each through one door:
- the pipeline creates it;
- the machine's rules add and withdraw machine links;
- people make statements.

Everything a page shows is derived from that state.

| Part | Owns | Reads | Changes the state through |
|---|---|---|---|
| Stored state (`state.py`) | Detections, flags, the tracklet partition, links, the statement log | — | — |
| Pipeline ([pipeline/](pipeline/README.md)) | A new recording's inputs and stage manifests | Video, data_management's alignment and calibration | Creating the state (grouping); a change path for a new alignment or calibration |
| Grouping and join decision (`grouping/`, `propose.py`, `reconcile.py`, `sametime.py`) | The machine's rules and the one decision over their evidence | Detections, geometry, appearance | Machine links, added or withdrawn, always through the state's checks |
| Geometry (`geometry3d.py`) | 3D positions and the geometric checks | Detections, calibration, alignment | Nothing; it warns and vetoes |
| Appearance (`appearance.py`, `embed.py`, `reid_train.py`, `looks.py`) | Per-detection vectors from a generic and a recording-specific model; a person's looks (clothing changes) | Crops | Nothing; it ranks, suggests and raises suspicions |
| Edit path (`edits.py`) | The catalogue of what a person can say; preview, commit, undo | The state, geometry, appearance | Human statements, one atomic answer each |
| Prompts (`questions.py`) | Which question to ask next and when it is settled | The state, proposers | Nothing; an answer goes through the edit path |
| Pages and tools ([web/](web/README.md)) | What the person sees and the one pending edit | Everything above, over HTTP | The edit path only |
| What is left and publishing (`done.py`, `publish.py`, `interest.py`) | What is left for each person (never a verdict that one is done); label drafts | The state | Nothing in the state; writes drafts, and at publication writes to data_management ([publishing](../../docs/publishing.md)) |

**Life of an answer.**

1. The person selects or marks something in a tool; the edit bar holds it as the one pending edit.
2. The page asks for a **preview**: the effect in plain words, its size, what stands against it, and suggestions.
3. The person confirms. The server **commits** one atomic answer storing what was seen. The machine then re-attaches
   what was detached, only where it is decisive.
4. Derived state is invalidated; the page refreshes in place.
5. The open prompt is re-checked against the state. If it is settled, the next one comes. If it is still open, it
   stays with its subject highlighted and a "Saved… Still open…" line.
6. The answer appears in Recent answers with Undo.

## The stored state

One workspace per recording holds the state: a detection table, two per-detection arrays and one database. Large
immutable inputs (video, detection shards, alignment) are shared and read in place, never copied. A calibration is a
hash-verified local copy of its data_management version. Everything recomputable sits in `cache/` and can be deleted.
Layout: [REDESIGN 2](../../docs/REDESIGN.md); where workspaces live: [operations](../../docs/operations.md#data-root-and-workspaces).

**What is stored.**

- **Detections.** A stable integer id per detection, never reused, with camera, frame, the sync instant, a generation
  number, whether the view is *clear* (most joints, not cut by the border, not overlapped, tall enough), and whether it
  passed the post-filter. Boxes and keypoints are read from the shared store.
- **Flags per detection.**
  - Not a person.
  - Two people in one pose (mixed).
  - Bad pose: right person, keypoints wrong. No rays; the identity is kept.
  - Retired.
  - Unusable: still a person, but too blurry, small or hidden to judge. Never a training negative, never evidence or a
    reference image, left out of publication.

  A detection flagged not-a-person, mixed, retired or unusable belongs to no identity but keeps its tracklet.
- **The tracklet partition.** Each camera's detections divided into tracklets. A cut makes the later part a new
  tracklet.
- **Links.** `same` or `different`, between two anchor detections, made by a person or by a named machine rule with a
  score. The machine keeps every link its rules support, one per tracklet pair per rule, so an identity does not hang on
  a single spanning link.
- **The statement log.** Append-only. Each entry records who, when (the time the statement was made), what kind, what
  the person saw, what it changed, and its status: applied, no change, superseded or retracted.
- **Asked rows.** What a person skipped or was not sure about, per user. The question is set aside for that user
  until it comes back by rule, and it is listed until the state settles it ([set-aside
  questions](#set-aside-questions)).

**What is derived, never stored as truth.**

- An **identity** is a connected group of tracklets over the active `same` links.
- A **track** is a time-contiguous part of an identity (gaps up to `config.TRACK_GAP_S`), named in time order.
- **3D positions** are triangulated per identity per instant from its member detections; nothing is interpolated.
- **Looks** (`appearance.split_looks`): when a person's tracklets split by appearance into a before and an after (a
  jacket taken off, a bag picked up to leave), seen on two or more cameras each, the person has two (up to three)
  looks. Every appearance score against a person uses its best look, not a blend of all of them: suggestions, the link
  ranking, "Look at these first" (a tracklet against the rest of the look its time falls in) and the person cards (a
  row of images per look). A person with looks gets no "looks like two people" prompt. Tracklets on the wrong side of
  a change are never a look's image and stay in "Look at these first". A shorter look (an arrival jacket worn a few
  minutes, under the share the machine needs to use it on its own) is ASKED, never used until answered: "Did <name>
  change clothes?" on Suggested. A yes makes the changes looks everywhere (up to four: a jacket, a sweater, a shirt,
  the jacket again) and holds the looks together as one person; a no keeps the machine from making that change; a
  look that is someone else opens "Not this person" on it. The rule and its measurement: `config.LOOKS_*`,
  [REDESIGN 13.4](../../docs/REDESIGN.md) and 13.4.1.
- **Appearance vectors are current or say they are not** (`embed.status`, the appearance section of `embed.py`). A
  dense vector applies only while its detection keeps the observation it was cut from, so a pass is judged by what is
  there now, whatever made it (the pipeline, a requested re-embed, a hand run): current (a finished pass covers at
  least `config.EMBED_MIN_CURRENT_SHARE` of the views it would embed now), stale (the detections changed under it),
  partial (running or stopped) or missing, and missing on purpose for a recording made with `--no-reid` (prelabels
  only). Admins see it on every recording of the Recordings page. A replace of the detections (`de2.redetect`) that
  leaves the pass void requests it again (`embed.request`: the queue lines in `cache/appearance/embed.request.json`;
  nothing is submitted by de2), and `de2 embed` sets a void pass aside itself (`dense.stale-<time>`) before it plans.
  Without current vectors the questions, the join decision and the look-alikes quietly compare almost nothing: on
  2026-12-12 felix 12-22 and 12-23 17:30 had 0.1% for two days after their re-detection, and nothing said so.

**Requirements.**

- One writer at a time per recording. Every operation is one transaction plus atomic array writes, so a crash leaves
  the previous state.
- Separating two things inside one identity uses a minimum cut: human links have infinite weight, machine links their
  score. If only human links connect them, the person is shown the chain.
- A self-check (`python -m de2 verify`) recomputes identities from scratch and asserts the invariants: no active human
  `different` inside an identity, no flagged detection in an identity.
- Replacing detections keeps ids. A new observation matching an old one in the same frame inherits its id and bumps
  its generation; unmatched old ones are retired (`python -m de2 replace-detections`).

## What a person can say, and the one edit path

There are three things a person can change, so there are three tools and one server path (`edits.py`; routes
`edit/preview`, `edit/commit`, `edit/undo`). Every page and prompt uses it; no page has its own route for an action.

| Level | Statement | Notes |
|---|---|---|
| Detection | Not a person · two people in one pose · bad pose · unusable · fine | The same set on any image anywhere. The latest verdict on a detection wins; "fine" clears an earlier one. |
| Detection range | The same verdicts over a stretch of one tracklet | ONE statement however long. The tracklet is not cut, and the covered ids are stored compactly. A later verdict on one image inside it wins for that image only. |
| Tracklet | It changes person here (cut, several allowed) · it is not a person · it is one person all the way |  |
| Membership | These tracklets ARE this person · ARE NOT this person · these two people are one · are not one | One relation between two sides, each seen as one object. Never a bag of pairs. "Someone else" on an image is a membership statement about its tracklet. |
| Identity | Rename · of interest or not (for publishing) |  |
| Activity (planned) | Reps, holds, other exercise, reviewed and cant-tell spans of an identity | Not built; [activity statements](../../docs/activity.md#statements) |
| (not a statement) | Not sure · skip | About the decision, not the object. Nothing is recorded as evidence; it is remembered per user and set aside for them ([set-aside questions](#set-aside-questions)). |

**What the person saw.** Every membership statement stores, per side, the detection ids that were on the screen, the
tracklets and identity they stood for, and the state version. A split (painted or at an instant) states things about
the tracklets it splits only (owner, 2026-12-03): the cut, who each part is, and the person a part stays with or goes
to, each as the session showed them (their card images). A move ("Not this person", "Belongs to") is said against the
person as the edit bar shows them with it, their card images (`card`), never an image of what moves. The rest of the
person on the page is never a side of a split's or a move's statements: it only tells the partition which side stays the
person (`person_seen`), so a later fix of the person never meets the answer as an earlier answer. It never stands
against the person's own choice either: a group they send with what moved goes, images on the screen included; only a
group holding a card image cannot ([REDESIGN 15.2](../../docs/REDESIGN.md)). A comparison of two
shown things (a same-time prompt's "Not the same") states about those two bodies. Splits made before that rule were
narrowed once (`python -m de2 narrow-splits`); moves made before 2026-12-07 still hold human links to the rest they showed. It takes effect on whole tracklets, and it speaks for a
tracklet through the images it saw there: after a later cut it stays only with the parts that contain seen detections,
and where every image it saw is flagged out by a verdict (not a person, two people in one pose, unusable) it says
nothing until one of them is unflagged ([REDESIGN 12.12](../../docs/REDESIGN.md); answers given before 2026-12-12 are
brought under the rule once per recording with `python -m de2 silent-answers`). An edit whose seen detections no longer lie in the objects
named is refused as stale: reload.

**Preview → commit → undo.**

- **Preview** computes, without changing anything: identities merged or split, the number of detections changing
  identity, machine links cut or re-activated, and what stands against the edit.
- **Commit** applies it as one atomic answer: all or nothing, one answer id, one undo. An edit may combine actions. For
  example, a painted split combines cuts, who each part is, and a range verdict per painted stretch.
- **Undo** restores everything the answer caused: statements it superseded return, machine links it cut return, cuts
  re-join. Undo has its own preview: when it cannot be undone now, the reason is shown.

**What can stand against a statement.**

| Against it | Preview shows | On commit |
|---|---|---|
| Nothing | The effect | Applied |
| Machine links only | What splits off or joins | Machine links give way |
| One earlier human statement | That statement: who, when, the images it saw. If the two saw different images of one tracklet: "both may be right, the tracklet changes person between them", with the split offered first | With acceptance, the earlier one is superseded whole and comes back on undo |
| Several human statements that only together contradict it (a chain) | The chain, link by link | Blocks until the person names the link that gives way, or splits a tracklet of the chain. A chain that includes machine links does not block: a machine link gives way by default |
| Measured geometry (seen apart, two poses in one camera, cameras disagreeing) | A warning with the instant and both images. A join's same-time conflict names each pair of tracklets that causes it (camera, time, which person each is in, both images) and offers first to take the suspect tracklet(s) out and then join, as one answer ([REDESIGN 14.3](../../docs/REDESIGN.md)) | Never blocks. "Same person anyway" (the accept) holds: every pair the warning was about is recorded and never cut or asked again |
| Appearance (the two groups look different) | A warning with example images | Never blocks; only a person's join meets it |
| Another person's earlier statement | Listed | Applied, and listed for review |
| An earlier statement that saw only images the answer (or an earlier verdict) flags out | A note: "1 earlier answer no longer applies here" | Not against it: nothing is asked. It is not replaced; it applies again when a flag is taken off |

**Guards.**
- The preview always states the size of the effect.
- An edit that overrides earlier answers lists them and needs an explicit accept.
- The same pair going back and forth is noted.
- Every image a warning shows must be a current, unflagged member of the person it is shown for.

**After a commit: the follow-up.** Tracklets that were detached or cut off leave together as groups and keep the links
among themselves. The machine re-attaches a group only where it is decisive. Otherwise the page asks "Where do these
go?" inline, under the edit, and only for tracklets the person acted on. Untouched tracklets are never auto-attached to
a third person. Re-attachment never merges two existing identities as a side effect.

**The re-check after an answer** (`grouping/recheck.py`). In the same follow-up job, after the trims and the same-time
rule, the grouping's rules (autofit, co-located, hand-off, attach, continuation, small fragments) run where tracklets
changed hands with the answer - fall-off pieces included - and join what now fits. Its links follow the answer: undo
withdraws them. Recent answers says "Then the machine's re-check joined N more tracklets to Person X." It does not run
the geometry rule; the full grouping still does ([REDESIGN 20](../../docs/REDESIGN.md)). It runs last in the job: the
same-time result and the suggestions for detached pieces come first, and its lines arrive afterwards
(`recheck_pending`). A piece still waiting for an answer in "Where do these go?" that the re-check joined is shown as
placed.

**Add look-alike pieces** (`lookalikes.py`, edit action `identity.lookalikes`; owner's decision 2026-12-11). A
labeler's button on the Person page, used at their discretion. It lists the small unassigned pieces (fewer than 1,000
usable detections, none placed by a person's "same") whose look is closest to this person's, compared only on full,
unoccluded views: the clear-view rule (not cut by the border, tall enough, no other box covering more than 20% of it)
plus all 17 joints found, with the generic re-id model. A person's look comes from the tracklets a labeler's "same"
holds and every other tracklet of the person that looks like the rest (a tracklet that looks unlike them is left out),
so it works before any "same" is asked; pressing the button is the labeler's check that the person is one person. A piece is never listed when it is seen at the same moment
as the person, when it is closer to another person, or when a person said it is not this one. The labeler unticks what
looks wrong and adds the rest as ONE answer: a `lookalikes` row says what was asked, and the links are its machine
follow-up (rule `lookalike`, never a human `same`), so Undo in Recent answers takes them all back and redo gives them
again. Measured on golden @refix with 10, 25 and 50% of the answers kept: 7,185 detections joined, none to a wrong
person (`config.LOOKALIKE_*`). A grouping rerun (reconcile) keeps its links as a kept rule, re-added without the answer:
after one, Undo no longer takes them (the same holds for the re-check's links).

**What the server is working on** (`activity.py`, `GET /api/r/{dataset}/activity`). Long work says what it is on,
with progress: the questions' warm-up, the People page's check of every person, an answer's follow-up and re-check.
The requests in flight are counted too. Each task of an answer's follow-up names the answer, from the commit until
the job ends. The endpoint takes no lock and needs no worker thread, so it answers even when every other request
waits. A page shows it in a strip while it waits, and while the work of its own answer runs
([the strip](web/README.md#what-the-server-is-working-on)).

**What happens to the others.** When a move or split takes something out of a person, the preview lists the
machine-linked tracklets that hang on it. They are grouped by why they are attached, and each group has a default
(follow, stay, or become unassigned) the person can change before approving the whole operation. What nothing but the
moved tracklet held to the person is one group per piece, largest first, decided from what each piece shows; the
largest piece left keeps the person's number and name. Withdrawn machine
links are recorded as machine consequences of the answer, never as human statements, and no fall-off prompts follow
([REDESIGN 15](../../docs/REDESIGN.md)).

## The machine's grouping and the join decision

The machine builds the first set of people from nothing but detections, geometry and appearance, and later repairs
after a person's edit. It follows one decision everywhere:
- the first grouping;
- the re-attachment after an edit;
- the reconcile;
- the change path after a new alignment or calibration.

`grouping/` is fingerprinted as a whole (every `*.py`, [pipeline fingerprints](pipeline/README.md#fingerprints)), so
it has no README of its own; this section documents it.

**The tracklets** (`grouping/partition.py`). Each raw single-camera tracker run is cut where either Autofit pass
changes its track id. Where Autofit is silent (no Autofit id on one side of two consecutive detections) it is also cut
at a gap over `GROUP_CUT_GAP_S` (1 s) or a box jump over `GROUP_CUT_JUMP` (0.75: centre shift in box heights plus
|log height ratio|), because a switch onto a body Autofit does not track is invisible to Autofit. Where Autofit gives
the same id on both sides, a gap or a jump does not cut: on golden those cuts split one verified person 1,322 times
and caught no switch Autofit missed, and no machine rule can rejoin the pieces of 1-4 detections they leave
([REDESIGN 12.11](../../docs/REDESIGN.md)).

**Trims** (`grouping/trim.py`). The tracker's other gaps and jumps are remembered as possible cut points
(`grouping/cut_points.npy`). A piece of a tracklet is cut out (a machine cut, `machine:trim`) only where a conflict
needs it: two detections of one camera at one instant in what is, or would become, one person. Each conflicting
detection of the cheaper side must lie in a piece of at most `GROUP_TRIM_MAX_PIECE` (20) detections costing at most
`GROUP_TRIM_SHARE` of that side; a longer stretch is two people side by side, and nothing is cut. Trims run in the
grouping (on links refused for a clash and on every conflict inside an identity, up to `GROUP_TRIM_ROUNDS` times) and
after every answer, before the same-time rule. A trim never links, and a human `same` that saw both sides refuses it.
Reconcile's rerun of the rules does not trim.

**Rules produce evidence; one decision acts on it** (`grouping/rules.py`, `grouping/decide.py`). The rules:
- both Autofit passes agree;
- simultaneous geometry;
- co-located views;
- a hand-off between cameras;
- attaching a tracklet to a person whose projected 3D pose it matches;
- a unique continuation across a gap;
- a lone small fragment that fits one person in 3D with nobody stacked (below).

**Two people at once.** The commit step's `clash` (two groups that may never be joined) needs one camera to show a
detection of each at >= `APART_MIN_INSTANTS` (5) common instants that are not a double detection - the count the
State's two-poses check and the same-time rule use. Fewer instants are a moment the tracker took the neighbour: the
groups may join, and the trims cut that moment out. Unlike those two, the clash does not also ask for a hip-centre gap
above `VIEW_APART_HEIGHTS`: people stacked one behind the other in a camera are close in the image and still two
people (whether to add the gap test is open: docs/REDESIGN.md section 21). Until 2026-12-11 the commit step refused at one
instant; a rerun of the rules (reconcile, the change path) then split people the first grouping had joined, because
its order of joins differed (felix 12-22: 52 people of 1000+ detections instead of 37).

**Order of joins.** The hand-off and continuation rules test where identities begin and end. A rerun joins the long
identities first, so a piece that belongs in a gap of one lies inside its span, and identity ends never meet it. The
two rules therefore also test the identities' measured *segments* (`rules.segments`: an identity's measured instants
split where they jump by more than `GROUP_SEGMENT_GAP`, 1 s); a link between two segments of one identity is dropped.
Measured 2026-12-11 (scratch, both changes with the trims above): golden @refix rerun with its answers hidden from
the machine, detections outside the 18 people 2.60% -> 2.46% at unchanged wrong person (0.594%) and fragments per
person (1.813), its `same` pairs reproduced 20.2% -> 24.0%; with its answers in place it stays as it is; felix 12-22 with the owner's 639 answers hidden from the
machine, his `same` pairs reproduced 18.4% -> 24.2%, his `different` pairs kept apart 91.2% -> 90.6% (one continuation
link joined a pair he had separated).

**Small fragments** (`grouping/fragments.py`, `python -m de2 fragments DATASET [--apply]`). A lone tracklet of at most
`FRAGMENT_MAX_DETS` (4) detections - an unassigned person on its own - joins the person whose projected 3D pose it
matches at every one of its instants, when no other person matches it at any instant, that person has no detection of
its own in that camera then, and that person's projected body overlaps nobody else's projected body in that camera
(`FRAGMENT_STACK_IOU` = 0). A single detection is also refused when crowded or when the single-camera tracker hands it
to another person. The overlap test exists because on cameras that look down a row of machines two people one behind
the other are in nearly the same pose and the one behind is often in no other camera; any overlap is refused (the
owner's choice). Measured: golden @refix 672 joins right / 0 wrong; the owner's felix reviews 29 yes / 0 no / 1 unsure
at zero overlap, 2 wrong of 41 at an IoU below 0.2. Joins are machine links (`machine:fragment`). It runs by hand on a
workspace and in the re-check after an answer; it is not a step of the group stage
([REDESIGN 20](../../docs/REDESIGN.md)).

Each rule declares whether its evidence is *simultaneous* (the same instants from different cameras). That is the only
kind strong enough to train on.

| Evidence about a pair or a candidate | Outcome |
|---|---|
| Simultaneous geometry, or both Autofit passes, nothing against | Join |
| A unique continuation within reach, or a hand-off | Join |
| A person the machine joined whose appearance splits into two looks, the halves held together by only one or two machine links | That bridge is withdrawn; the two halves are raised as one "same person?" question with the reason |
| Across a gap, ambiguous, both appearance models agree strongly | Never joined; raised as a question, ranked first |
| A comparably good rival, or below the pooled threshold | Nothing applied; shown as a candidate |
| Seen apart, two poses in one camera, inconsistent, or a human "not the same" | Nothing |

**Requirements.**

- Every machine link is committed through the state's checks, so the geometry vetoes apply to the machine as to a
  person.
- **Appearance never stops a machine join pair by pair.** An occluded fragment's mean vector is weak evidence;
  geometry at the same instant is strong. Appearance acts against a machine join only at the level of a whole person
  with two looks and a weak bridge ([measurements](../../docs/design.md#measurements-that-set-current-behaviour)).
- Appearance is not accurate enough to join on its own, so it ranks, suggests and raises questions.
- A person's "same" is never withdrawn by the machine, and a "not the same" is never overridden.
- A rerun on unchanged evidence changes no identity. Supporting links are added first; old links are removed last and
  only where the two ends stay joined.
- Questions for withdrawn bridges are raised after the last round of splitting, so a raised question always names two
  people that exist.
- When appearance vectors appear or change, the decision is run again as a cheap step (the `decide` stage), not a full
  regroup. Without vectors it runs on geometry alone and says so.

**One measurement of "two people"** (`Geometry.measure`, [REDESIGN 6.1](../../docs/REDESIGN.md)). Every geometric
judgement uses the same function:
- machine admission (grouping, attach, follow-ups, reconcile's adds and re-admission);
- the warning on a person's join;
- proposal exclusions;
- recalibration's "human answers the geometry measures apart".

It compares the same torso joints on both sides against their own triangulation uncertainty, decides two-view evidence
per camera pair over distinct seconds, and lets only 3D say "one body". Camera pairs that disagree conclude nothing.
"Apart" means "not machine-joined", surfaced through ordinary questions; a human answer is never altered. Why it was
rebuilt: [lessons](../../docs/design.md#lessons-and-dead-ends).

**Same-time rule** (`sametime.py`, [REDESIGN 14](../../docs/REDESIGN.md)). Two tracklets of one camera that share at
least 5 instants with a median hip gap over 1.0 body heights are two people.
- Where such a pair sits inside one person and only machine links join the two sides, one minimum cut over those links
  separates them. It runs after every answer and from Admin → Reconcile (plan, then apply).
- Where a human path joins the sides, nothing is cut. The person gets one purity prompt ("Same" / "Not the same").
- An accepted conflict ("Same person anyway" on a join, "Same" on the purity prompt) is recorded for every pair the
  warning was about and takes no part in the rule afterwards: it holds nothing, is never cut and never asked again
  (`sametime._classify` is the one place that honours it). Undoing the answer un-accepts it.
- A person's join that meets a conflict is offered, first, to take the suspect tracklet(s) out and then join: "Not
  this person" for them, left unassigned, and the join, as ONE answer (one undo). Which tracklets: those that remove
  every overlap with the fewest tracklets confirmed by other cameras of their own person, then the fewest detections;
  when that is not clear both choices are offered and none is recommended (`sametime.take_out_choice`,
  [REDESIGN 14.3](../../docs/REDESIGN.md)).
- The per-tracklet check runs before the groups' measurement on every merge (`geometry3d.register`): when both would
  fire, the warning is the one that names tracklets.

**Reconcile** (`reconcile.py`, `python -m de2 reconcile`, Admin → Reconcile). A deliberate, locked recomputation of
the machine's rules with all human statements fixed. It returns a plan to inspect and accept: links to add, links to
remove, people that would merge or split, detections changing person. It never runs silently. On the imported
recordings, review its plan item by item before applying: it also drops old-engine links that today's checks refuse,
and its geometric removals are where calibration is weakest.

## Prompts and the Suggested queue

A prompt is the machine opening the right tool on the right objects with one sentence (`questions.py`). It is not a
separate question type with its own answer route. An answer given inside a prompt is an ordinary edit that carries the
prompt as context.

| Kind | Asks | Opens | "Nothing (more) wrong here" answer |
|---|---|---|---|
| Compare | Which of these candidates are the same person as this reference? | Reference card and up to 8 candidate cards, each Same / Not the same / Not sure; any card unfolds into a full viewer | Per card; "None of the others is <name>" marks every unmarked card |
| Change | Does this tracklet change person around this point? | The person's viewer with the split session open on that tracklet, zoomed at the suggested point | "One person all the way" |
| Person | Is this lone tracklet a person? | The tracklet tool | "Yes, a person" |
| Purity | Some of these tracklets of <name> may be someone else | The person view with the suspects unfolded and pre-selected, everything else folded to one line | "They are all <name>", covering only the selected suspects |
| Suspicion | The machine separated or did not join these two; are they the same? | A compare, with the reason ("two looks held by one link", "they look alike across a gap") and what is at stake | As compare |
| Fall-off | After your edit this part came loose; where does it go? | A compare for that part, carrying its cause | As compare |

**Ordering.** By leverage: clear detections expected to be settled, per expected second of work. Across-gap suspicions
rank first among comparisons. One reference is kept until it is built, so the person stays with one individual.

**When a prompt ends.** After every commit and undo the page asks the server whether *that* prompt is settled.

- **Settled** means what raised it no longer holds in the stored state, or the person answered it on its own subject.
  Suggested then moves on, after any open follow-up of the last answer.
- **Not settled** means it stays on screen, refreshed in place. It shows only its open part, and keeps the selection,
  folds, scroll and an open split session.
- An unrelated fix made while a prompt is open never ends it. An answer on the prompt's own subject always does. For a
  change prompt, that is any statement on that tracklet made with the suspected point in view (a cut, one person, a
  painted stretch, not a person), or one side of the point being flagged out.
- Undo re-opens whatever it had settled by the same rule. No "answered" bookkeeping exists.
- Skip and Not sure are explicit acts, remembered per user ([set-aside questions](#set-aside-questions)). While the
  page holds an unsaved edit they ask first, like every act that replaces the prompt
  ([Suggested](web/README.md#pages)).

### Set-aside questions

A "not sure" or a skip keeps the question out of that user's queue. It never ends the question for anyone else.
Details are in [REDESIGN 12.4.1](../../docs/REDESIGN.md); the code is `aside.py`.

- **It comes back by rule.** A skip comes back when the user's queue has nothing else. A "not sure" comes back when a
  person's answer later changes what was judged: the candidate of a pair (joined to something, or something moved out
  of it), or a prompt's tracklet. A plain "not the same as someone else" does not bring it back. On felix 12-23 this
  brought back 6 of 32 still-open pairs, each once.
- **It is listed until it is settled**, on the Person page under the check it keeps open, with Look again (the Suggested page's
  review run). A note from the edit bar's "not sure" outside a prompt is listed until a person's statement touches
  those tracklets, or its author removes it.
- **"Can't tell"** (a manager's, on a pair two or more people were not sure about) takes the pair out of every queue.
  "What is left" lists the pair under Possible matches with that note, not as a match to decide, and the export's
  notes name it. It is not evidence: the
  two stay apart.

**An open prompt always shows what it asks.** Every prompt carries its *subject*: the tracklet with the suspected point,
the suspects still open, or the candidates still undecided. It also carries what *remains*, formed by the server from
the state. The page takes its highlight from the prompt, never from a selection. After a commit that leaves it open, a
line says "Saved: … Still open: …". A prompt whose subject can no longer be named is either settled or re-formed on the
part that still holds the question.

**One source of open questions.** Every suspicion and hint is an open prompt, and there is no second store:
- Suggested serves them by leverage;
- People marks the lanes involved and can sort "with open questions first";
- the Person page lists them under "What is left for this person".

**A prompt raised because of a statement** is answered against that statement: a reply that contradicts it supersedes
it. The person is never asked to arbitrate between a question and its own follow-up.

## Derived state and caches

Every copy of what the stored state implies follows one discipline ([design principle 13](../../docs/design.md),
[REDESIGN 5a](../../docs/REDESIGN.md)). A copy is exact when it is either keyed by everything it is computed from, or
registered in one place and dropped by one counter. That must hold after every event that can reach it, on every path
that reads it.

- **One registry.** All derived state in memory lives in `state.derived` (`derived.py`): content-keyed caches,
  identity- and epoch-stamped ones, and the per-State objects (geometry, the proposers' index, the questions' engine,
  the follow-ups, the activity board).
- **One counter for advisory caches** (candidate lists, the proposers' index, "what is left", look-alike pages). The
  counter moves whenever committed memory changes, failure paths included. There are no hand-written lists of "people
  affected". Advisory values are re-checked under the lock before a machine commit trusts them.
- **Content keys name every input.** That means the detections and their flags, plus every input outside the state the
  value depends on: the cameras' digest (`Geometry.cal_key`), the version of the computation, the time window. Never
  counts, sums, or person or tracklet numbers. Geometry's caches are all of this kind: triangulated instants, group
  positions, torso rows, measurements of two groups, detection rays. Appearance is keyed by a tracklet's exact usable
  detections. The cameras' view model behind the Person page's camera rows (`sight.py`) is keyed by the
  cameras' digest, a digest of the detection columns it reads, the frame sizes, its thresholds and its version; it is
  kept in memory only. A check or a machine commit computes from the state as it is, through these.
- **The Person page's 3D row** (`quality.py`, [REDESIGN 12.5.3](../../docs/REDESIGN.md)) adds two copies: the quality memo
  (per member row and camera: joints used, joints usable, leave-one-out distance; on disk in `cache/positions` beside the
  triangulation memo) and the per-person classified result (registry content cache `quality.person`). How each stays
  exact:

  | Event | Quality memo (per member row) | Person's result (`quality.person`) | The page's 3D row |
  |---|---|---|---|
  | Commit (move, join, split, cut) | keyed by the row's member content keys: changed rows are new keys, computed; the rest are hits | key = members + bad_pose bits + each member's tracklet + `cal_key` + thresholds + `VERSION`: a new key, classified again | the change bus re-asks `edit/quality` with `have=`; a new key, redrawn |
  | Undo | the earlier rows' keys again: hits | the earlier key: a hit when still held | same |
  | Rolled-back attempt (preview, refused commit) | not reached: nothing reads or writes it inside an attempt; it reads the State as committed | not reached | not reached |
  | Verdict letter | P / M / U take the member out, B makes its key negative: new rows for those instants only | a new key | change bus |
  | Detection change (redetect, recover) | content keys carry generation and store: replaced detections are new keys | the read's detection epoch is in the key | change bus |
  | Calibration change | the memo folder is emptied (fingerprint); a closed Geometry writes nothing | `cal_key` in the key | change bus; another key |
  | Settings change | gates are in the folder fingerprint; another `QUALITY_MEMO_FORMAT` removes the shards | thresholds and `VERSION` in the key | another key |
  | Restart or crash | shards loaded and checked per row by key; torn shards removed | memory only: computed again (from the memo) | the page reloads |
  | Another thread or process | the memo's own lock around it; the background thread holds no State lock while computing | content-keyed: whichever thread computes first, the value is the same | another tab: the change bus |

  The page keeps no copy of its own beyond the last reply (its `key`); the tracklet list's time filter is page state,
  not derived state (off on every new page; kept, and re-counted, across a commit, an undo and the change bus).

- **Derived data on disk** (`cache/`: the triangulation memo, the server's detection rays) records the inputs outside
  the state it was computed with: the folder's fingerprint, the cameras' digest per shard. Each entry is checked at
  every read against the detection's current content. Shards are written whole and renamed, never changed in place.
  A superseded owner (a Geometry closed by a calibration change) writes nothing more. Unreadable shards are removed.
- **Background readers read committed copies**, swapped in at commit, so they never see a trial run in progress.
- **A page's view is a copy too.** It is read again after every answer or undo on the page and after a change made
  elsewhere (the page watches the State's version, `GET epoch`); a pending edit's preview is valid for one version
  ([when the recording changes](web/README.md#when-the-recording-changes)).
- **An incrementally maintained structure must provably equal a rebuild.**
- **The lock.** One writer at a time holds the State's lock briefly. Background work yields to an answer between its
  steps (`edits.pause_for_answers`), but never while it holds the lock: the answer it would wait for needs that lock.
  Long work reports on the activity board (`activity.py`).
- **Enforced by tests.** `test_cache_discipline.py` and `test_cache_fuzz_real.py` run random previews, commits, undos,
  verdicts and machine attaches with reader threads running, and check that every cached read equals a fresh
  computation and that every change of content moves the counter. They also check that no container of derived state
  exists outside the registry. Events they do not simulate are covered by targeted tests: the on-disk rays across a
  detection change, other cameras, a restart and a closed owner (`test_geometry3d.py`); waiting under the lock
  (`test_edits.py`). A new kind of copy or event extends these tests.
- A cache must earn its place by measurement. Those that save nothing are deleted.

## What is left for a person

The machine never says that a person, or a recording, is done (owner, 2026-12-08: "we don't really know when something
is done. That's for a human to decide"). It reads only some kinds of evidence, so an empty list is not a verdict.
`done.py` (`python -m de2 done`, `GET done`) lists, per person, the open items it can see:

- **Possible matches**: undecided candidates the questions would offer (`p >= config.DONE_MIN_P`), and pairs a manager
  marked "can't tell" (listed with that note).
- **Possible switches inside**: an open request to mark where a tracklet changes person, and pairs of its tracklets one
  camera sees as two people at the same moments (the same-time rule's measurement).
- **Not seen for more than `config.DONE_GAP_S` s**: gaps in its timeline.
- **Seen from–to of the recording's length**: a measurement, not a check.

The Person page shows them, with the open questions about the person and what was set aside, under "What is left
for this person"; People shows the counts on each lane. A person of interest with something listed needs the
publisher's acknowledgement ([publishing](../../docs/publishing.md)). Suggested shows how many people there are, never a
share "settled". A human statement that a person is done is not built (an open decision).

## The valid area

A site's valid area is the floor region where people count. data_management owns it: the outline, its versions, a
person's approval, and all of the geometry ([publishing](../../docs/publishing.md#boundary-with-data_management)).
de2 marks the detections outside it (owner, 2026-12-13: "Let's just hide outside detections entirely and not expose
that messiness to the labeler. If we discover a problem with this, then it's something for me as the developer to deal
with systematically."). **Every recording is held to its site's area** (owner, 2026-12-14: "Do both and auto-apply
everything"): the mark is made and kept up to date by the machine, and no recording is locked by it.

- **What a marked detection is.** One machine statement per application (a `reject` with reason `outside`, source
  `machine:valid_area`) names the detections and pins the area version and sha256, the calibration and the geometry
  version. Its detections carry the flag `OUTSIDE` (32). The flag is in `OUT`, so the detection is in no identity, has
  no 3D and is not published. It is also `HIDDEN`: `State.dets_of` does not return it, a tracklet's `n`, `n_clear`,
  times and frames do not count it, a person's range verdict does not cover it, and the room view does not draw its
  box. A tracklet that is partly outside shows its kept part; one that is wholly outside has nothing shown, is in no
  identity and is unknown to the pages. Nothing is deleted: the detection keeps its id, its row and its place in its
  tracklet (`dets_of(t, hidden=True)`).
- **Labelers see nothing of it**: no image, no count, no question, no report. The test of this is an oracle: the
  state and the pages of a recording with detections marked outside equal those of a recording made without them
  (`test_valid_area.py`).
- **What may mark a detection** (`valid_area.decide`; the first that applies):
  1. the ray class of its box is `outside` (outside at every plausible depth);
  2. rule R: the ray leaves through an opening the box fits (vertical aperture test; `unknown` never passes), both
     ankles are found and not cut off, the legs are seen, the ankles' floor point is more than 1.5 m outside and still
     1.0 m outside with the ankles moved nearer, and the tracklet's 2 s vote is at least 1.0 m outside. The gates are
     in `config.py` (`AREA_*`) with their source.
  3. the floor estimate (owner, 2026-12-13: "We should be able to discard almost everything without losing good
     detections"): where the detection stands by its own camera alone, from two cues, the ankles' floor point (both
     ankles found) and the mid-hip ray met at a standing person's hip height (`AREA_HIP_HEIGHT_M`; a seated or
     crouching person's hips are lower, which moves the point towards the camera, so the cue errs inside). The ray
     must leave through an opening the box can pass (`does_not_fit` never). Both cues more than 0.3 m outside, or the
     one cue there is more than 0.6 m outside; when the cues disagree the more inside one counts.
  4. the stretch vote: the median of the tracklet's estimates over 2 s around the detection (a row whose ray can only
     be inside counts as far inside, an outside ray as far outside), from at least 5, more than 0.3 m outside. It
     carries the rows of a stretch beyond an opening whose own cues are missing (legs hidden behind a rack, hips
     occluded); it never marks a row whose own estimate is inside by the same margin. A tracklet that crosses an
     opening is cut by the vote where its estimates cross.

  All read the detection and its own tracklet only, never a machine link. A measured 3D position is the 3D of the
  detection's identity, which the machine's grouping made, so it never marks a detection (a machine join is never
  evidence); it only keeps one (below). Pairing a detection, without identities, with every other camera's detection
  at that instant is no substitute: a ray through an opening crosses the room first, so an outside person "agrees"
  with whoever stands on that ray inside (on felix 12-23, 431 of a sample of 800
  detections the short-run guard kept paired inside, though those seen by eye stand beyond a door).
- **What keeps a detection that qualifies**: an admin restored it; its
  tracklet has a measured inside position within 1 s (its own included); its ray leaves through a window and its tracklet has inside
  evidence; fewer than `AREA_MIN_RUN` consecutive qualifying detections next to kept ones (a few rows of pose noise
  must not take an inside tracklet out). The inside-position and short-run guards do not keep a detection that is far
  outside: an outside ray, or its own floor estimate more than `AREA_FAR_M` (1.0 m) outside. Owner, 2026-12-14: "Why
  keep short runs?" On felix 12-23, of 82 short-run cells read by eye, every one estimated more than 1.0 m outside
  was outside; the 5 wrongly hidden (a woman seated by window 19, 0.6 to 0.8 m) and the undecidable (feet in door
  7's doorway, 0.3 to 1.0 m) were all nearer; the inside-position guard rests on machine grouping, and the 12 cells
  it kept this far out were all beyond door 7 or behind glass door 2 (one undecidable). `boundary`, `behind_wall`
  and whatever no evidence settles are ordinary detections.
- **A detection a person named is marked like any other** (`AREA_KEEP_NAMED` off; owner, 2026-12-14: "Let's try
  hiding the ones that are named by a person for now"). The person's statements stay; the detection leaves the
  pages and its identity, and undo gives both back. With the setting on, a named detection is never marked and one
  named since the plan is left out at apply.
- **Which recordings.** A recording is held to an area exactly when data_management says the area version is
  approved and the recording's calibration is in its world frame (`dm_adapter.enforces`), unless the site setting
  `valid_area_exempt` names it ([operations](../../docs/operations.md#settings); the golden recordings are exempted
  there, never in code). A draft area, a recording of no site and a calibration in another or unknown frame
  are held to nothing: no mark, no error (`valid-area DATASET` says why). An unreachable data_management is an error
  and changes nothing. `valid_area.enforcement` is the one answer.
- **Kept up to date** (`valid_area.refresh`, author `valid-area (automatic)`). A mark in force is up to date when it
  was made with what a plan made now would pin: the area version and sha256, the calibration's sha256,
  data_management's geometry version, the thresholds, `RULE_VERSION` (raised with any change to `decide` or `gather`),
  the detections and their instants. Then nothing happens. Otherwise the mark is undone, a plan made and applied; a
  plan that marks nothing is remembered with its pins. An exempt or unenforceable recording loses a mark in force.
  People's edits (verdicts, cuts, joins) do not make a mark stale: the rule reads each detection and its own
  tracklet, and is re-run whenever a pin moves. A refresh runs:
  - at the end of the pipeline: the warm stage refreshes before it marks the recording READY, so a new or regrouped
    recording is never seen unmarked;
  - at the end of a re-detection (`replace-detections` and its rollback), a recalibration and a pipeline change (the
    change path's rebase). They are not refused while a mark is in force: inside their recording lock they lift the
    mark first (`valid_area.lifting`: an automatic undo), do their work, and refresh before they let go. Their plans
    (the recalibration's and the change's preview) lift it on their copy too, so the apply still does exactly the plan.
    One that fails midway is undone by its own rollback and leaves the recording consistent and unmarked; its error
    says so and the next refresh marks it again;
  - on demand: `valid-area DATASET --refresh`, `valid-area --all --refresh` (every recording, one after another;
    one that fails does not stop the others).
  An automatic refresh takes no backup (the application is one machine statement with an exact undo; the operations
  that run it back up themselves); `--refresh --backup` takes one, and an explicit `--apply` always does.
- **Plan, apply, undo, list, restore** (`python -m de2 valid-area`, [operations](../../docs/operations.md#the-valid-area)).
  The plan writes `<workspace>/valid_area/plan_<id>.json` (counts per camera, per deciding evidence and per opening;
  tracklets wholly and partly outside; identities that disappear; what each guard kept; how many detections named by
  people would have qualified) and `.npz`, and changes no state. Apply backs the state up
  (`_backups/<recording>.before_valid_area-<time>`) and commits the one statement; restored detections are left
  out. Undo retracts the statement: flags, tracklet statistics, links and the identity partition are
  as before (an identity that had disappeared may come back under a new id). Restore brings detections or whole
  tracklets back and records them so that no later application marks them. `--sheets` writes contact sheets of a
  plan for judging it by eye (per camera and evidence, per opening, nearest the edge, the largest tracklets, what
  each guard kept, and each person of the People page who loses images; make them before applying). What is in force
  is the state's `meta` row `valid_area` (with the restored detections, which every later plan keeps). Apply also
  checks that data_management still enforces the very area version the plan pins, and is refused for an exempt
  recording. A person's `--undo` lasts until the next refresh; a recording that must stay unmarked is listed in
  `valid_area_exempt`. A reconcile and the same-time rule change links only and leave the mark as it is (the marked
  detections are in no identity).
- **A person's answer wins.** A verdict that names a marked detection explicitly (a page loaded before the
  application; nothing shown after it offers one) replaces the mark for that detection and it is shown again; no
  later plan marks it. Pages get the images of links, checks, statements and samples through `edits.dets_info`, which
  leaves marked detections out, so a machine link whose end is marked shows no image of it.
- The problems are the developer's: there is no page for this. An admin's pages show exactly what a labeler's show
  (the hiding is in the state, not in a role); the admin's view of what is hidden is the command's `--list` and the
  contact sheets.

## Files

| File | Purpose |
|---|---|
| `state.py`, `graph.py`, `workspace.py`, `detstore.py`, `clear_view.py` | The stored state and its checks; union-find and minimum cut; workspace paths; reading boxes and keypoints by detection id; the clear-view rule |
| `derived.py` | The one registry of derived state |
| `geometry3d.py` | Positions and the "two people" measurement |
| `quality.py` | The Person page's 3D row: per instant how well the person's cameras agree, which camera does not match and whether that needs action ([REDESIGN 12.5.3](../../docs/REDESIGN.md)) |
| `sight.py` | What each camera can see (its far range per bearing, from where its people stand) and, per person and instant, seen / outside its view / in view but not seen ([web](web/README.md#camera-rows-and-floor-plan)) |
| `grouping/` | The first grouping: inputs, partition into tracklets, rules, the join decision, committing |
| `propose.py`, `reconcile.py`, `sametime.py`, `suspects.py` | Proposals and re-attachment, reconcile, the same-time rule, which tracklet to look at first |
| `edits.py`, `questions.py`, `looks.py`, `groups.py`, `others_measure.py` | The edit path, prompts, the reads behind the tools and suggestions, suggested groups, a measurement script for "what happens to the others" |
| `appearance.py`, `embed.py`, `reid_train.py` | Appearance vectors, dense embedding (GPU, queue only), the recording's re-id model |
| `media.py` | The data root's media store: one copy of crops, re-id models and vectors per media, referenced by every recording on it ([pipeline](pipeline/README.md#the-media-store)) |
| `recover.py`, `redetect.py` | Recovery of missed detections as first-class detections; replacing detections while keeping ids |
| `reset.py` | A recording back to its marked pristine state while a server serves it: the mark, the exchange through the pipeline's release marker, the backup of the work, the record ([operations](../../docs/operations.md#resetting-a-recording-to-its-pristine-state), [REDESIGN 19.5](../../docs/REDESIGN.md)) |
| `recalibrate.py` | A new calibration version for an imported recording ([pipeline](pipeline/README.md#calibration)) |
| `done.py`, `interest.py`, `publish.py`, `compare_ref.py`, `dm_adapter.py`, `dm_migrate.py` | What is left for a person; publishing and the data_management boundary ([publishing](../../docs/publishing.md)) |
| `activity_kin.py` | Dormant: candidate rep bouts with a class guess from an identity's 3D joints, for the census and first prelabels only; nothing imports it ([activity](../../docs/activity.md#kinematic-census-m0)) |
| `valid_area.py`, `valid_area_worker.py` | Marking the detections outside the site's approved valid area: the rule, plan / apply / undo / restore, contact sheets; the worker runs in data_management's interpreter and only calls its geometry ([above](#the-valid-area)) |
| `config.py` | Every threshold, with where its value comes from |
| `cli.py` | `python -m de2 ...` ([operations](../../docs/operations.md#commands)) |
| `pipeline/`, `web/` | [pipeline/README.md](pipeline/README.md), [web/README.md](web/README.md) |

## Known issues

- **Tracklet split tool: a "not a person" paint does not cut the painted part out.** The cut is designed and waits
  for the owner (roadmap).
- The "these look different" warning on a person's join fires on most joins of occluded fragments and does not
  discriminate. It and the join decision's `two_looks` suspicion (`grouping/decide.py`, fingerprinted) still compare
  blended means, not looks: a person who changed clothes can still be warned about or raised as two looks there.
- A person's looks and look images need the appearance vectors: while they load after a server start, cards show
  plain thumbnails until the page is read again.
- Large people are slow to refresh in place: about 2 s for a 3,000-tracklet view. A "Not the same" preview on a
  3,000-tracklet person takes over 1 s.
- A mixed person held together by many machine links is neither cut nor raised; a low-priority purity hint for those
  is parked by the owner's choice.
- The re-check after an answer takes about 10 s after an answer on a big person of felix 12-22 (Person 4, 158,000
  detections), about half of it the small-fragment gate. While it commits, other requests of that recording wait for
  the State's lock (the activity strip says so).
- The Person page's floor plan and camera views come from this recording's own detections; there is no site registry,
  so two recordings of one site each draw their own, and a corner nobody walked in reads as outside every view. A
  camera row is unknown wherever the person was seen by one camera only (no 3D position).
- 409 refusals are not logged, so a refused answer cannot be explained after the fact.
- The reset to the pristine state ([operations](../../docs/operations.md#resetting-a-recording-to-its-pristine-state))
  has not been run inside the server's Linux container; its file-system steps were measured on that mount from Linux
  and the whole on native Windows ([REDESIGN 19.5](../../docs/REDESIGN.md)). Run it there first on a throwaway copy of
  a practice recording. A reset whose process is killed leaves the recording answering "being prepared" until
  `reset DATASET --recover`; nothing settles it automatically. A failed reset leaves the backup it took. There is no
  reset on the Admin page: the command line only.
- The 3D row's thresholds are measured on one 5-minute clip of one site (golden), with no held-out set. Its "only 2
  cameras" rule (shown only where another camera has the place in view and does not see the person) is unchecked on a
  two-camera scene such as felix. It cannot see a swap all cameras make together, nor judge a camera when the others
  give no 3D. The page part (row, filter, "What might be missing here?" with other people's tracklets) has been checked
  by tests and `node --check` only, never on screen; the held-tracklet list offers only what the two-view measurement
  finds consistent, so a missing view the geometry cannot measure (rays too parallel, under `APART_MIN_SECONDS`) is not
  offered.
- The differential cache test does not simulate detection changes, calibration changes or restarts with the on-disk
  caches. Only targeted tests cover those events.
- The imported recordings have never had the machine rules re-run. Their old-engine links surface through normal
  questions and the same-time rule.
- Recovery of missed detections as first-class detections (`recover-plan` / `recover-run` / `recover-apply`) is built
  but has not been run on a real recording.
- 3D pose quality has no per-joint "solved" status (roadmap).
- The valid area ([above](#the-valid-area)). Known limits:
  - The crop, room and caption routes answer for any detection id, marked or not: a page that was loaded before the
    application can still show a marked detection until it is reloaded.
  - A range verdict made while detections are marked outside does not cover them; after an undo they come back
    without that verdict.
  - New detections from a recovery (`recover-apply`) stay unclassified until the next refresh (`--refresh`): the
    recovery does not refresh by itself.
  - A refresh that re-plans from the command line holds the recording "preparing" for the plan's minutes (about 3
    with the evidence cache, 10 without, on felix 12-23); one that is up to date does not touch it. Inside a
    re-detection, recalibration or pipeline change the plan runs under that operation's recording lock.
  - A regroup from scratch (a pipeline change on a recording without human statements) makes a new state: the warm
    stage marks it again, but an admin's restores of the old state are not carried over.
  - Publishing does not record the area in the label sets (`valid_area` entry of data_management's records).
  - No page shows the marked detections; the tools are the command's `--list`, `--restore` and `--sheets`.
</content>
