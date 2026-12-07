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
| Done and publishing (`done.py`, `publish.py`, `interest.py`) | Whether a person and a recording are finished; label drafts | The state | Nothing in the state; writes drafts, and at publication writes to data_management ([publishing](../../docs/publishing.md)) |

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
  a change are never a look's image and stay in "Look at these first". The rule and its measurement:
  `config.LOOKS_*`, [REDESIGN 13.4](../../docs/REDESIGN.md).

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
person (`person_seen`), so a later fix of the person never meets the answer as an earlier answer. A comparison of two
shown things (a same-time prompt's "Not the same") states about those two bodies. Splits made before that rule were
narrowed once (`python -m de2 narrow-splits`); moves made before 2026-12-07 still hold human links to the rest they showed. It takes effect on whole tracklets. After a later cut it
stays only with the parts that contain seen detections. An edit whose seen detections no longer lie in the objects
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
| Measured geometry (seen apart, two poses in one camera, cameras disagreeing) | A warning with the instant and both images | Never blocks |
| Appearance (the two groups look different) | A warning with example images | Never blocks; only a person's join meets it |
| Another person's earlier statement | Listed | Applied, and listed for review |

**Guards.**
- The preview always states the size of the effect.
- An edit that overrides earlier answers lists them and needs an explicit accept.
- The same pair going back and forth is noted.
- Every image a warning shows must be a current, unflagged member of the person it is shown for.

**After a commit: the follow-up.** Tracklets that were detached or cut off leave together as groups and keep the links
among themselves. The machine re-attaches a group only where it is decisive. Otherwise the page asks "Where do these
go?" inline, under the edit, and only for tracklets the person acted on. Untouched tracklets are never auto-attached to
a third person. Re-attachment never merges two existing identities as a side effect.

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

**Rules produce evidence; one decision acts on it** (`grouping/rules.py`, `grouping/decide.py`). The rules:
- both Autofit passes agree;
- simultaneous geometry;
- co-located views;
- a hand-off between cameras;
- attaching a tracklet to a person whose projected 3D pose it matches;
- a unique continuation across a gap.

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
- Where a human path joins the sides, nothing is cut. The person gets one purity prompt ("Same" / "Not the same"), and
  an accepted conflict is recorded and not asked again.

**Reconcile** (`reconcile.py`, `python -m de2 reconcile`, Admin → Reconcile). A deliberate, locked recomputation of
the machine's rules with all human statements fixed. It returns a plan to inspect and accept: links to add, links to
remove, people that would merge or split, detections changing person. It never runs silently. On the imported
recordings, review its plan item by item before applying: it also drops old-engine links that today's checks refuse,
and its geometric removals are where calibration is weakest.

## Prompts and the Work queue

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
  Work then moves on, after any open follow-up of the last answer.
- **Not settled** means it stays on screen, refreshed in place. It shows only its open part, and keeps the selection,
  folds, scroll and an open split session.
- An unrelated fix made while a prompt is open never ends it. An answer on the prompt's own subject always does. For a
  change prompt, that is any statement on that tracklet made with the suspected point in view (a cut, one person, a
  painted stretch, not a person), or one side of the point being flagged out.
- Undo re-opens whatever it had settled by the same rule. No "answered" bookkeeping exists.
- Skip and Not sure are explicit acts, remembered per user ([set-aside questions](#set-aside-questions)).

### Set-aside questions

A "not sure" or a skip keeps the question out of that user's queue. It never ends the question for anyone else.
Details are in [REDESIGN 12.4.1](../../docs/REDESIGN.md); the code is `aside.py`.

- **It comes back by rule.** A skip comes back when the user's queue has nothing else. A "not sure" comes back when a
  person's answer later changes what was judged: the candidate of a pair (joined to something, or something moved out
  of it), or a prompt's tracklet. A plain "not the same as someone else" does not bring it back. On felix 12-23 this
  brought back 6 of 32 still-open pairs, each once.
- **It is listed until it is settled**, on the Person page under the check it keeps open, with Look again (Work's
  review run). A note from the edit bar's "not sure" outside a prompt is listed until a person's statement touches
  those tracklets, or its author removes it.
- **"Can't tell"** (a manager's, on a pair two or more people were not sure about) takes the pair out of every queue.
  The person's Complete check passes with the pair listed, and the export's notes name it. It is not evidence: the
  two stay apart.

**An open prompt always shows what it asks.** Every prompt carries its *subject*: the tracklet with the suspected point,
the suspects still open, or the candidates still undecided. It also carries what *remains*, formed by the server from
the state. The page takes its highlight from the prompt, never from a selection. After a commit that leaves it open, a
line says "Saved: … Still open: …". A prompt whose subject can no longer be named is either settled or re-formed on the
part that still holds the question.

**One source of open questions.** Every suspicion and hint is an open prompt, and there is no second store:
- Work serves them by leverage;
- People marks the lanes involved and can sort "with open questions first";
- the Person page lists them under "What is left for this person".

**A prompt raised because of a statement** is answered against that statement: a reply that contradicts it supersedes
it. The person is never asked to arbitrate between a question and its own follow-up.

## Derived state and caches

All derived state lives in one registry (`derived.py`, [REDESIGN 5a](../../docs/REDESIGN.md)):

- **A check or a machine commit computes from the state as it is.** Geometry keeps no per-person cache. Its only cache
  is keyed by the exact detections at an instant, which cannot alias.
- **Content keys for appearance.** A tracklet's cached appearance is keyed by the exact set of usable detections, never
  by counts or sums.
- **Content keys for the cameras' view model** behind the Person page's camera rows (`sight.py`): the cameras' digest,
  a digest of the detection columns it reads, the frame sizes, its thresholds and its version. It is kept in memory only.
- **One registry, one counter, for advisory caches** (candidate lists, the proposers' index, "what is left", look-alike
  pages). The counter moves whenever committed memory changes, including failure paths. There are no hand-written lists
  of "people affected".
- **Advisory values are re-checked under the lock** before a machine commit trusts them.
- **Background readers read committed copies**, swapped in at commit, so they never see a trial run in progress.
- **A page's view is a copy too.** It is read again after every answer or undo on the page and after a change made
  elsewhere (the page watches the State's version, `GET epoch`); a pending edit's preview is valid for one version
  ([when the recording changes](web/README.md#when-the-recording-changes)).
- **An incrementally maintained structure must provably equal a rebuild.**
- **Enforced by tests** (`test_cache_discipline.py`, `test_cache_fuzz_real.py`). After random previews, commits and
  undos with reader threads running, every cached read equals a fresh computation. Any change to the state's content
  moves the counter. No cache of derived state exists outside the registry.
- A cache must earn its place by measurement. Those that save nothing are deleted.

## Done

A person is **done** when complete, pure, covered, solved, and seen for the whole recording (`done.py`,
`python -m de2 done`). A person seen only part of the time is at most "settled within its time" and is never reported
as done for the whole range. "What is left for this person" lists exactly what stands between the person and done,
including open questions about them. A recording's progress is the share of clear detections that are settled.

## Files

| File | Purpose |
|---|---|
| `state.py`, `graph.py`, `workspace.py`, `detstore.py`, `clear_view.py` | The stored state and its checks; union-find and minimum cut; workspace paths; reading boxes and keypoints by detection id; the clear-view rule |
| `derived.py` | The one registry of derived state |
| `geometry3d.py` | Positions and the "two people" measurement |
| `sight.py` | What each camera can see (its far range per bearing, from where its people stand) and, per person and instant, seen / outside its view / in view but not seen ([web](web/README.md#camera-rows-and-floor-plan)) |
| `grouping/` | The first grouping: inputs, partition into tracklets, rules, the join decision, committing |
| `propose.py`, `reconcile.py`, `sametime.py`, `suspects.py` | Proposals and re-attachment, reconcile, the same-time rule, which tracklet to look at first |
| `edits.py`, `questions.py`, `looks.py`, `groups.py`, `others_measure.py` | The edit path, prompts, the reads behind the tools and suggestions, suggested groups, a measurement script for "what happens to the others" |
| `appearance.py`, `embed.py`, `reid_train.py` | Appearance vectors, dense embedding (GPU, queue only), the recording's re-id model |
| `recover.py`, `redetect.py` | Recovery of missed detections as first-class detections; replacing detections while keeping ids |
| `recalibrate.py` | A new calibration version for an imported recording ([pipeline](pipeline/README.md#calibration)) |
| `done.py`, `interest.py`, `publish.py`, `compare_ref.py`, `dm_adapter.py`, `dm_migrate.py` | Done; publishing and the data_management boundary ([publishing](../../docs/publishing.md)) |
| `activity_kin.py` | Dormant: candidate rep bouts with a class guess from an identity's 3D joints, for the census and first prelabels only; nothing imports it ([activity](../../docs/activity.md#kinematic-census-m0)) |
| `config.py` | Every threshold, with where its value comes from |
| `cli.py` | `python -m de2 ...` ([operations](../../docs/operations.md#commands)) |
| `pipeline/`, `web/` | [pipeline/README.md](pipeline/README.md), [web/README.md](web/README.md) |

## Known issues

- **Tracklet split tool records what the person did not assert.** It records its pre-filled "Still Person X" as a
  "same" statement, and its "not a person" paint does not cut the painted part out. A fix is designed and waits for the
  owner (roadmap).
- The "these look different" warning on a person's join fires on most joins of occluded fragments and does not
  discriminate. It and the join decision's `two_looks` suspicion (`grouping/decide.py`, fingerprinted) still compare
  blended means, not looks: a person who changed clothes can still be warned about or raised as two looks there.
- A person's looks and look images need the appearance vectors: while they load after a server start, cards show
  plain thumbnails until the page is read again.
- Large people are slow to refresh in place: about 2 s for a 3,000-tracklet view. A "Not the same" preview on a
  3,000-tracklet person takes over 1 s.
- A mixed person held together by many machine links is neither cut nor raised; a low-priority purity hint for those
  is parked by the owner's choice.
- The imported recordings have never had the machine rules re-run. Their old-engine links surface through normal
  questions and the same-time rule.
- Recovery of missed detections as first-class detections (`recover-plan` / `recover-run` / `recover-apply`) is built
  but has not been run on a real recording.
- The Person page's floor plan and camera views come from this recording's own detections; there is no site registry,
  so two recordings of one site each draw their own, and a corner nobody walked in reads as outside every view. A
  camera row is unknown wherever the person was seen by one camera only (no 3D position).
- 3D pose quality has no per-joint "solved" status, and no floor area of interest is defined (roadmap).
</content>
