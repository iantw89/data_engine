# Data Engine (de2)

The Data Engine turns multi-camera gym video into complete, pure person identities. A machine proposes, a person
decides, and every human statement takes effect the moment it is given. Its label sets are the ground truth for model
training, published through data_management.

This README is for two kinds of reader: agents working in this repository, and applications or agents that use the
engine's inputs and outputs. The goal, the nomenclature and the operating constraints ([AGENTS.md](AGENTS.md)) are the
owner's and take precedence over everything else in these documents. The detailed build spec is
[docs/REDESIGN.md](docs/REDESIGN.md); the READMEs link into its sections.

## Goal (the owner's words)

The engine's job is to take a set of videos from a site and produce a set of identities and complete tracks for those identities. It produces the ground truth for all model training, so it must be as accurate as possible. However, it must balance accuracy against cost ($ and time).

The engine can use state-of-the-art models for detection, tracking (both in 2d and 3d), re-identification combined with physical laws and reasoning to automatically produce results. It can also produce tasks for people to complete when something is undecidable automatically.

A one hour recording from multiple cameras has millions of detections. The system works as a human-in-the-loop system, generalizing the human responses to combine with the information it already has to apply those choices at scale, keeping the human input to a tractable amount.

Data Engine currently uses custom fine-tuned RF-DETR 2XL, ViTPose-H, and RE-ID models along with a BoTSort 2D tracker and autofit (a physics & model-based 3d tracker) along with camera alignments and calibration to autogenerate raw tracks/tracklets.

## What it is and why

**What it is.** A human-in-the-loop labeler for multi-camera recordings of people. From raw video it produces one
identity for every person in the room. That identity holds all of the person's detections, in every camera, for the
whole recording, and nothing of anyone else. The chain it works along is detection → tracklet → track → identity.

**Why it exists.** The labels train and evaluate perception models. A mixed identity (two people under one name) is
poison; a fragmented identity is only incomplete. The product is therefore biased: a wrong cut is cheap, a missed mix is
expensive.

**Who uses it.**

- **The owner / admin.** A power user and co-designer. Confirms calibration and alignment for a new recording, labels,
  reviews, decides publication; can view the application as any user, read-only, to support them
  ([viewing as someone](src/de2/web/README.md#viewing-as-someone-admins)).
- **A manager.** Sees every recording and gives recordings to labelers; may label any of them.
- **A labeler.** Possibly new, possibly Spanish-only. One labeler per recording. Must be able to work from the prompt
  sentence, the pictures and the buttons alone.

**What success looks like.**

- Every person in a recording ends as one identity that is *complete* and *pure*, for as long as they are in the room.
  Whether a person is there is for a person to decide: the engine lists what is left for each person
  ([what is left](src/de2/README.md#what-is-left-for-a-person)) and never says one is done.
- A person's answer takes effect at once, visibly, and can be undone exactly. There are no rounds to wait for.
- A new recording goes from video to "ready for labeling" through one resumable pipeline, with a human confirming only
  what needs a human.
- A first-time labeler is never asked something they cannot answer from what is on the screen. They are never left in a
  state where it is unclear what they are answering.
- Acceptance is measured on the refixed golden recording ([docs/design.md](docs/design.md#acceptance)).

**Non-goals for now.** Other object classes (people only, but nothing may hard-code "person" into schema or logic).
Several labelers on one recording. Publishing parts of a recording. The retired engine: its code is removed and de2 is
the system of record.

## Nomenclature

Owner's definitions; do not drift.

| Term | Meaning |
|---|---|
| Site | A collection of cameras and calibrations (intrinsic and extrinsic) which define a viewing area and 2d-3d correspondence. |
| Scene | A set of images from all cameras in a site, where the images are taken at the same time (cameras are never perfectly timed, this really means that the images are sufficiently close). Scenes are indexed by 0, 1, 2... |
| Alignment | A mapping of images from each camera into their scene index. |
| Detection | A single box (and keypoints) on the image from one camera at a specific time, indicating the existence of an object. Has a stable id that survives re-detection. |
| Tracklet | A sequence over time of 2d detections from a single camera which represent the same physical object. |
| Track | One or more tracklets across all cameras which together are contiguous and possibly overlapping in time, all representing the same physical object. E.g. cameras 0 and 1 may see the same object at indices 0 - 5, then camera 2 sees the same object from 5-10, while cameras 0 and 1 lose sight of it. This track then exists from indices 0-10. An identity may be fragmented into several tracks. A container for viewing, never an edit unit. |
| 3D Track | A Track that has an estimated 3D position (based on 2D-3D correspondence or 2D + depth signals). A Track can be 3D during part of its frames and have no 3D position estimate for other parts. |
| Identity | A unique physical object (a person, a weight, etc) which Tracks and Tracklets are intended to represent. Tracks or Tracklets may be incomplete, fragmented, or come and go, but the identity is always fixed whether the object is being observed or not. Class `person` today. |
| Raw | A raw track or tracklet is not confirmed to accurately follow the same identity throughout its duration. It may have an identity switch, detect a non-object, or have detections which mix two objects together. |
| Pure | A track or tracklet which is confirmed to only follow one identity without any defects described in Raw. |
| Fragmented | A track or tracklet which doesn't group all possible detections. If two track(lets) follow the same object, one from 0-5 and the other from 5-10, they are fragmented. Alternatively, if two tracks both follow an object from 0-10, but each track holds different cameras, they are fragmented. |
| Complete | A track(let) which is pure and not fragmented. |
| Look | A stretch of an identity's time with one appearance: a person who arrives in a jacket and takes it off has two looks, one before and one after. Derived from appearance and time, never stored or edited; at most three per identity. |

Not used: piece, component, atom, cluster, linked track, global track.

## Interfaces to other applications

| Direction | What | Where it is defined |
|---|---|---|
| In | Video references and the confirmed time alignment of a dataset | `data_management` |
| In | Camera calibration: versioned, one active version per dataset | `data_management` calibration store |
| In | Detections, poses and 3D proposals from the detector, pose model, 2D tracker and Autofit | the engine's [pipeline stages](src/de2/pipeline/README.md) |
| Out | Label sets per recording: frame alignment, 2D tracklets, identities (with the of-interest mark), 3D tracks (with per-position source and number of views) | `data_management` label store |
| Out | The calibration version a recording's labels were made with, registered and activated for the dataset | `data_management` calibration store |

A consumer of labels needs only `data_management`. It lists a dataset's video references, alignment, active calibration
and label sets. The field-by-field label interface (units, clocks, scope, how to use the of-interest mark when training)
is data_management's `docs/dataset_interface.md` (in the data_management repository). It is not repeated here. What
the engine exports, and how, is in [docs/publishing.md](docs/publishing.md).

**Published so far.** Golden: `golden_20250505071549_20250505080000.{frame_alignment,two_d_tracklets,three_d_tracks,identities}.de2_golden_v1`
(2026-12-02, people of interest only, calibration `v12_static_S9all`) is the current golden reference. The CVAT-era
`cvat_identity` sets of that dataset remain in the store, untouched; de2 never replaces or supersedes them.

## Where to read

| Area | What it covers | Read |
|---|---|---|
| Rules for agents | Binding rules, how a change is designed, built, verified and released, operating constraints, keeping these documents current | [AGENTS.md](AGENTS.md) |
| Design | Design principles, acceptance, measurements on record, lessons and dead ends | [docs/design.md](docs/design.md) |
| The system | Parts and how they change the state, the stored state, the edit path, the machine's grouping and join decision, prompts, derived state, what is left for a person | [src/de2/README.md](src/de2/README.md) |
| A new recording | Pipeline stages, fingerprints, alignment, calibration and recalibration, re-identification | [src/de2/pipeline/README.md](src/de2/pipeline/README.md) |
| Pages and tools | Pages, the shared tools, keys, errors and language | [src/de2/web/README.md](src/de2/web/README.md) |
| Publishing | Label sets, of interest, confirmation, the boundary with data_management, calibration | [docs/publishing.md](docs/publishing.md) |
| Activity labelling | Planned design: statements, tools, prelabels, publishing | [docs/activity.md](docs/activity.md) |
| Labelling guide | How to recognise each exercise and its phases, for labelers | [docs/labelling_guide.md](docs/labelling_guide.md) |
| Labeler guide | How a labeler works in a recording, step by step (Spanish master, English copy); shown on the Guide page, published with `guide-publish` ([operations](docs/operations.md#the-labelers-guide)) | [docs/labeler_guide/](docs/labeler_guide/) |
| Operations | Checkouts, running, settings, data root, backups and restore, the imported recordings, the machine | [docs/operations.md](docs/operations.md) |
| Support library | `src/data_engine`: what de2 still runs of the retired engine | [src/data_engine/README.md](src/data_engine/README.md) |
| Tests | Commands, duration, what the suite enforces | [tests_de2/README.md](tests_de2/README.md) |
| Build spec | Section by section detail, measurements, owner's decisions | [docs/REDESIGN.md](docs/REDESIGN.md) |

## Repository layout

```
src/de2/              the system: state, geometry, grouping, proposers, prompts, edits, export, CLI   -> src/de2/README.md
  grouping/           the machine's rules and the join decision (fingerprinted as a whole)           -> src/de2/README.md
  pipeline/           a new recording from video to READY                                            -> src/de2/pipeline/README.md
  web/                the web application (FastAPI + static pages, no build step)                    -> src/de2/web/README.md
src/data_engine/      support library kept from the retired engine (partly fingerprinted)            -> src/data_engine/README.md
tests_de2/            the test suite (CPU)                                                            -> tests_de2/README.md
docs/                 design, operations, publishing, the build spec
  labeler_guide/      the labelers' guide (guia.md, guide.en.md, images/), published to <data root>/_guide
```

## Quick start

```powershell
$env:PYTHONPATH = "src"; $env:CUDA_VISIBLE_DEVICES = ""
$py = "C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe"
& $py -m de2 --help                    # every command
& $py -m de2 serve --port PORT         # the web application (port 8610 is the owner's server: a container built from the live checkout, docs/operations.md)
& $py -m de2 new DATASET               # the pipeline of a new recording (resumable)
& $py -m de2 pipeline DATASET          # its state per stage
& $py -m de2 backup DATASET            # back up a recording's state now (while the container serves: inside it, docs/operations.md)
& $py -m de2 reset DATASET --by NAME --note TEXT   # dry run: back to the marked pristine state, the server running (--apply does it)
```

Which checkout to run from, the settings and the full command list: [docs/operations.md](docs/operations.md). Tests:
[tests_de2/README.md](tests_de2/README.md).

## Roadmap

Planned and parked work, most valuable first. Kept current in the same change that starts, finishes, reorders or
rescopes an item (rule in [AGENTS.md](AGENTS.md)). An item leaves this table when it is released; the decisions and rules
it produces move into the README that owns them. Known defects without a plan are in each area's "Known issues".

| Item | Why | State |
|---|---|---|
| Autofit with the State's identities | Human statements improve Autofit's other decisions: identity mode, look-ahead at close calls, no height ceiling, native tracker only ([pipeline](src/de2/pipeline/README.md#autofit)); the change path shows its plan before applying | Live since 2026-12-10 (data_engine `7b9658f`; Autofit `main` `1da38fe`, which every de2 release now packages); the default for every new recording, with ViTPose+-H curated v10 + COCO. Re-applying it to recordings with human answers (felix 12-22) is still being worked out: a reconcile rerun loses some of the links the State holds |
| Add look-alike pieces | Multiply the labelers' answers: replaying Autofit and the grouping with their answers measured no gain beyond the answers themselves (golden @refix, 10 / 25 / 50% of the answers kept, 2026-12-11). Appearance anchored on the person's own tracklets (those unlike the rest left out), on full unoccluded views only, joined 7,185 more detections with none to a wrong person. A Person-page button at the labeler's discretion, one answer, one Undo ([the edit path](src/de2/README.md#what-a-person-can-say-and-the-one-edit-path)) | Live 2026-12-11; looks from all the person's tracklets since 2026-12-12 (owner: "same" answers are not always asked) |
| Self-contained recordings | golden @refix and felix 12-23 still read about 1 GB of shared inputs (detections, frame index, tracklets, alignment, re-id model) from the retired engine's workspaces ([operations](docs/operations.md#the-two-imported-recordings)). Move them into each recording, byte-identical because detection ids are row numbers, then delete the old workspaces. This item also removes the last import-era traces: the `import:assoc` / `import:link` rule names the log and chain view show as "earlier engine", the `import/` snapshot, and the `old_workspace` / `round` / `snapshot` fields of their `source.json` | Planned; next |
| Media store: the remaining steps | Step 1 is built: re-id crops, models and vectors are stored once per data root and referenced ([the media store](src/de2/pipeline/README.md#the-media-store)). Remaining, in order: embed only the rows no entry holds yet (today a plan that differs by one row is embedded in full); on-demand JPEG crops by media key; the frame index by video; detection stores inside the store, read-only; the detection base copy by key; the sweep that removes entries no recording or backup names (until then nothing is ever deleted from `_media`). "Self-contained recordings" above should move the shared inputs into the store rather than into each recording (the owner decides) | Step 1 built on branch `build-shared-media`, not released; the rest proposed |
| Off-disk copy of state backups | A backup is the only rebuild path for golden @refix and felix 12-23. Backups on the same volume hard-link every file but the database, so they do not survive a lost disk ([operations](docs/operations.md#backing-up-and-restoring-a-recordings-state)) | Proposed |
| Show why Publish is disabled | The Publish button is disabled while something blocks publication; the blocking reason should be shown beside the button | Proposed |
| Kinematic prelabeler and class census | Proposes where reps and their turning-point phases are, so labelers mark reps faster ([prelabels](docs/activity.md#prelabels-and-ingest)) | Dormant module exists; planned role: finder of repetitive motion and turning-point phase proposals (class chosen by the person); by-eye survey of its 497 bouts done by agents, the owner's blind check of 40 sheets pending ([survey](docs/activity.md#by-eye-survey)) |
| Labelling guide per exercise | Labelers are not exercise scientists and work from a closed vocabulary and a written guide ([labelling guide](docs/labelling_guide.md)) | Outline with the 2026-12-04 rulings; the owner's open items, reference clips and Spanish text remain |
| Activity statements | Reps, holds, exercise spans, reviewed spans and can't-tell statements, anchored on detection ids ([statements](docs/activity.md#statements)) | Planned (activity initiative M1) |
| Golden workspace extended to the full recording | Activity labels need the whole 44 minutes of golden, and today's human statements are keyed by the imported store's detection ids ([extending golden](docs/activity.md#extending-golden-to-the-full-recording)) | Open design, the owner decides; depends on "Self-contained recordings" (activity initiative M1) |
| Clip cache and timeline editor | There is no video playback today; reps are labelled on looping clips in a per-identity lane ([labelling tools](docs/activity.md#labelling-tools)) | Planned (activity initiative M2; needs the owner's mock-up approval) |
| Review prompts and blind re-label QA | Prompts order the activity work; a blind re-label measures label agreement ([labelling tools](docs/activity.md#labelling-tools)) | Planned (activity initiative M2) |
| Publish the activity label set | Activity labels reach training as an add-on set beside an unchanged publication, or in a full new version of all sets ([publishing](docs/activity.md#publishing)) | Planned (activity initiative M2; after data_management's type) |
| Ingest model prelabels | unified_perception's Stage A model, trained on the first human labels, becomes the prelabeler ([prelabels](docs/activity.md#prelabels-and-ingest)) | Planned (activity initiative M4) |
| New recording for felix 12-23 15:30 | Its detection store exists in a retired-engine workspace (kept for this); adopt it into a new pipeline recording (`new --detections-from`) | Planned by the owner |
| Recalibrate felix 12-23 in the engine | It still uses the previous calibration; the dataset's active version is the new per-date one (Admin → Calibration, by version) | Waiting for the owner |
| People first; Work renamed Suggested | The owner's decision (2026-12-08): "Let's make the main workflow be on the 'People' tab". On the practice clip the change questions of the questions page were false alarms 89 of 89 times, and labelers made their progress on People and Person. People is the first tab and where a recording opens; the questions page is **Suggested** / **Sugerencias**, second ([pages](src/de2/web/README.md#pages)) | Built, waiting for release; the labelers' guide still names the page "Trabajo" (the guide writer's) |
| View as a user (admins) | The owner (2026-12-08): "a mode for admins only where i can impersonate a user to see what they see", to support the two Spanish-speaking labelers starting now. Read-only, one resolution of the request's user ([viewing as someone](src/de2/web/README.md#viewing-as-someone-admins)) | Built from tests, waiting for the owner's look on screen and release (needs a server restart) |
| Time spent per labeler | The owner pays the labelers for their time and wants to see it, honestly: answers alone miss reading, looking and browsing ([time spent](src/de2/web/README.md#time-spent)) | Built on branch `build-time-spent` (2026-12-08), waiting for the owner's review; the 5-minute pause limit to re-measure on the labelers' first week |
| Tracklet split tool | No part pre-chosen in the split session or the whole-track split (the server's suggestion a one-click choice); a "not a person" paint does not cut ([known issue](src/de2/README.md#known-issues)) | No pre-choice: built, waiting for release (owner approved 2026-12-08); the cut: designed, the owner is investigating further |
| Calibration, cameras 0 and 2 together | One weak region remains (camera 0 upper middle, camera 2 lower right). The corrected measurement still refuses one owner-confirmed link on golden there, and three links on felix 12-23 ([REDESIGN 6.1](docs/REDESIGN.md)) | Deferred by the owner; options are a few static points or a refit from listed track segments |
| Camera-shift check in data_management | Run on a per-date calibration version it would offer the same rotation again; the engine no longer offers it, data_management's command line still would | Proposed |
| Remaining root comparisons | The proposers' "tracked twice" feature and the choice of re-id training negatives still compare roots; move them onto the corrected measurement ([REDESIGN 6.1](docs/REDESIGN.md)) | Small follow-up |
| 3D pose status | No per-joint "solved" status; short-gap interpolation exists only in the export | Open design |
| The valid area | Detections outside the site's approved floor area can be marked and hidden from every page ([de2](src/de2/README.md#the-valid-area)): built as a test bed for one recording, applied by command. To do if the owner keeps it: a pipeline stage, the area in publications, a refusal of re-detection and recalibration while a mark is in force, an identity-free measured position | Test bed |
| Boxes of unlabeled people as ignore regions | Only needed if a model is trained to find every person in a frame from a partial publication | Idea |
| data_management over the network | The engine runs data_management's code directly through its interpreter; a small service would let it talk to the container instead | Idea; contained by `dm_adapter.py` |
| Dead code in fingerprinted files | `data_engine/stages/ingest.py` keeps an unused old `run`; `questions.Engine.progress` still computes `clear_settled` / `settled_share`, which no page shows since the done badge was removed (2026-12-08). Removing them changes stage fingerprints of every recording | At the next deliberate fingerprint change |
</content>
</invoke>
