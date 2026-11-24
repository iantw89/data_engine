# Data Engine

A repeatable, human-in-the-loop workflow that turns a multi-camera recording into labels:
camera **time alignment**, **2D pose detections and tracklets**, and **3D person tracks**
with persistent identities. It runs every machine step it can, reports exactly what it
could not decide, asks a person only those questions, feeds the answers back as constraints
and repeats until nothing is unknown.

```
provide data ─► ingest ─► 2D detection ─► calibration check ─► time alignment ─► 2D tracklets ─► Autofit 3D tracking
                                                                                     │
        ┌────────────────────────────── every round ───────────────────────────────┐ │
        │  3D association + identity + swap check ─► coverage recovery ─► human     │◄┘
        │            ▲                              tasks ─► answers ─► constraints │
        │            └──────────────────────────────────────────────────────────┘   │
        └────────────────────────────────────────────────────────────────────────────┘
                                       │ no open unknowns
                                       ▼
                                    publish  (data_management label sets)
```

It builds on what the golden-set work in `cvat_labeling` and `data_management` established
(see [docs/DESIGN.md](docs/DESIGN.md) for the mapping from learnings to design):

| Piece | Reused from |
|---|---|
| Dataset catalog, verified chunk layouts, exact frame access | `data_management` catalog / frame index (file joins it cannot verify are checked by pixel comparison) |
| Detector (fine-tuned YOLOv8x-pose-p6 + ViTPose, TensorRT) | `data_management` live path, `cvat_labeling` curated v6 weights |
| Detection post-filter and 10 fps BoT-SORT settings | `cvat_labeling/prelabel_policy.json` (read at run time; must equal the engine recipe) |
| Time alignment | `data_management.alignment_generator` driven over the whole recording, then verified by geometry |
| Detection-level 3D tracking with a human prior | `Autofit` (`HumanBotSort`), run as an evidence stage on CPU |
| Mount-shift check | `data_management.mount_check` |
| Camera model, triangulation gates, physical veto | `cvat_labeling` `pseudo3d.geometry` / `identity_triangulation` contract (tested for equality) |
| Label publication | `data_management` label store |

## Quick start

```powershell
cd C:\Users\iantw\git\data_engine
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m data_engine.cli init felix_20251223173052_20251223183103
.venv\Scripts\python.exe -m data_engine.cli run  felix_20251223173052_20251223183103
.venv\Scripts\python.exe -m data_engine.cli serve --port 8600
```

Then open <http://127.0.0.1:8600>: the dashboard shows the state of every dataset, the
pipeline, the open unknowns and the human tasks; **Review tasks** opens the task runner.
After answering, press **Run next round** (or `data-engine run <dataset>` again).

**Head first.** The questions about long, clear tracks come first: while less than 80% of the
*head* detections (clear views of people seen by two or more cameras) lie in settled
identities, a round asks the head questions - who a long track is - largest stake first, and
only a tenth of the round goes to everything else. The dashboard ("Head first") shows the
coverage against the gate, how many people the tracks could be (a range estimated from the
tracks; nobody enters a number), and the phase with its reason; the task runner shows the
phase above every task ("Head phase: joining long tracks. 342 other questions wait"). What
waits stays listed as open. A cross-camera match whose only candidate has strong pose evidence
opens with that candidate pre-selected as "same" and says why: check the images and press
Enter, or change the answer.

In a task, the **Time** slider (keys `,` `.` one step of 0.1 s, `<` `>` one second, `;` back) moves
every image earlier or later, up to 10 s, each along the single-camera tracklet of its person:
what happened before and after the moment in question, e.g. someone walking into or out of an
occlusion. Where the tracklet has no detection the frame is shown at the spot it is tracked
nearest in time, without a skeleton, marked "not tracked". The slider only changes what is shown;
answers are about the images of the moment itself.

**Accounts and roles.** Every page needs a sign-in; there is no sign-up. Create the first admin on the
computer that runs the server, then everything else on the *Users* page or with the same command:

    data-engine user add NAME --role admin          (asks for the password twice; never an argument)
    data-engine user add NAME --role labeler --language es
    data-engine assign DATASET --stage people --labeler NAME --validator NAME

* **admin** - sets a dataset up, runs the engine, publishes; sees everything (the pages described here).
* **labeler** - external; sees only *My work*: the one dataset in their hands, what to do now, the people as
  built so far, the task screens. One dataset at a time; English or Spanish (the task screens too:
  `web/static/i18n_runner.js`; a task made before the translation shows its own English text until refreshed).
* **validator** - external; the final check once the labeler is done. May do everything a labeler does.

A dataset moves through stages: `setup` (only the admin sees it) - `people` (the labeler builds people; all
other questions are held back) - `engine` (the answers are applied) - `questions` (what the round raised) -
`check` (the validator) - `handover` (back with the admin) - `published`. A labeler or validator presses "I
have finished this step" and the dataset moves on by itself; nobody waits to be asked. At `engine` the server
starts the round on its own, one at a time on the machine (`auto_rounds`, default true; set it false in
`engine.local.json` to press "Run next round" yourself). `hold_stages` still decides what a round may run.
While a dataset waits for the engine or the check, its labeler can be given the next one.
For access from outside, keep the server on 127.0.0.1 and point a tunnel (cloudflared) at it: the session
cookie is marked Secure when the tunnel says the page was served over https. Accounts and assignments live in
`<data_root>/app.sqlite3`; passwords are stored as scrypt hashes.

**People, for everybody.** *People* (`/d/DATASET/people`, linked from *My work* and the dashboard) is the
completeness board: the lane chart, what is left over, what was left undecided, and the tasks that were set
aside - a skipped task is how a labeler puts something aside for the final check, and who skipped it is kept.
A click on a lane opens that person: every track joined into it, in time order, with crops. Whoever is working
on the dataset can mark a track or a single image as "not this person" there; it is recorded as a later answer
of its own (the track leaves the person at once, the others stay together), and can be taken back until a
round has applied it. What is left alone says nothing. *How to* (`/help`) explains every kind of task in
English and Spanish. Under *Engine details* the admin sees *Labelers*: how each person has been answering.

**Tracks joined by appearance (on for new recordings).** `RECIPE["reid_join"]` holds an audited machine rule
that joins two groups of tracks across a gap when the recording's own model AND the generic model call every pair
of their tracks alike (`tasks/reid_join.py`; measured in `experiments/reid_join/RESULTS.md`). The owner switched
it on for recordings created from 2026-11-23 on; a workspace made before (felix, golden) stays off unless an
operator runs `data-engine reid-join DATASET --enable`. It never joins two groups that are tracked at the same
time, and what it joins is never training data for the recording's model. It joins nothing on a recording before
reviewers themselves have joined 20 pairs
it would have joined; its joins show at once in *People* and in the next Build-people screens, and the next round
records them as `machine:reid_join:v1` and the solve applies them; a share of its joins is left to people as
ordinary screens (its audit, asked first); a reviewer's "different" always wins, and one pair it would join that a
reviewer rules out suspends it. `data-engine reid-join DATASET` shows its state. It needs an index with the
generic model's vectors: `data-engine cluster-index DATASET` rebuilds one written before 2026-11-23.

**Suspected inconsistencies.** The task page has a section (and a chip with its count) that lists places where
what people said cannot all be right, or where an answer looks wrong: a "different" that a chain of joins
contradicts (one item per answer suspected, the one appearance speaks against first), a join held because the two
people are tracked at the same time, a track whose earlier and later crops look unlike, a crop unlike the rest of its
track. The same list is a page (`/d/DATASET/inconsistencies`), linked from *My work*, *People* and the dashboard.
They are suspicions, never facts: an item opens a compact view with the crops side by side and the ways to resolve
it - "this answer was wrong" (the opposite is recorded on the crops shown and supersedes it), "two people" (a cut),
"someone else", "nothing is wrong" (not listed again), "not sure" (not shown to that person again). A verdict is a
new answer of its own (`tasks/inconsistency.py`), applied by the next round; it can be taken back until then.
Everybody who may see the recording sees the list; a verdict goes with Build people (labeler while the recording is
theirs, validator at the check, admin). Measured hit rates: `experiments/inconsistencies/RESULTS.md`.

**Build people.** With the recording's own model in place, the task runner offers *Build people*
(first in the head phase; also on the dashboard): the largest track not yet finished and the eight
tracks that look most like it and are never seen somewhere else at the same time. A track that is tracked
while the person is - without being seen apart from them - carries a "same time" chip: it may be the same
person tracked twice by other cameras, and ruling it in joins it (`experiments/identity_rules/RESULTS.md`;
an index written before 2026-11-23 needs `data-engine cluster-index DATASET --retime` for that). Click a track (or press its
number) to rule it in, Shift+number to rule it out, leave the rest - they stay open. Hover a track
(or V) for more of its crops; any crop can be flagged, and one left unflagged there says nothing
(only the crops always on screen are judged). After enlarging one of them the popup stays open
until the pointer is on another image or you click outside it. Enter takes the answer and shows the next
screen for the same person with what was ruled in, until a screen adds nothing; then the next
person. When everybody has had a turn, *Go through the undecided again* starts another pass over
the tracks that were left open - and only those; what was ruled in or out stays. The next round joins what was ruled in; afterwards `data-engine reid-finetune` learns from
the people built. One track on every screen is a check: it is tracked at the same time as the
person, so it should not be ruled in unless that person is tracked twice
([experiments/cluster_build/REPORT.md](experiments/cluster_build/REPORT.md)).

Once a recording has a solved round, `data-engine reid-finetune DATASET` trains its own
re-identification model (GPU, a few minutes plus one pass over the video): fast-reid fine-tuned on
the engine's tracks of this recording, each person seen with the others blanked. From the next round
on it orders the candidates of re-identification questions; it decides nothing
([experiments/reid_finetune/REPORT.md](experiments/reid_finetune/REPORT.md)).

A pilot on a slice of a recording uses a tagged workspace:

```powershell
.venv\Scripts\python.exe -m data_engine.cli init "felix_20251223173052_20251223183103@pilot40s" --limit-frames 400
```

| Command | What it does |
|---|---|
| `data-engine list` | Workspaces with phase, round, open unknowns and tasks |
| `data-engine init DATASET[@tag] [--limit-frames N]` | Create a workspace (idempotent) |
| `data-engine run DATASET [--until STAGE] [--force STAGE …]` | One round: apply answers, rerun what changed, create tasks |
| `data-engine status DATASET [--json]` | Phase, stages, unknowns, tasks, next actions |
| `data-engine tasks DATASET` | List human tasks |
| `data-engine serve` | Web dashboard and task runner |
| `data-engine reid-finetune DATASET [--round N]` | Fine-tune the re-identification model on this recording (GPU, a few minutes; explicit). It only orders candidates and offers guesses |
| `data-engine cluster-index DATASET [--round N]` | Build the index of the *Build people* screens for a solved round (the solve stage does it after every solve; needs the recording's model) |
| `data-engine reid-join DATASET [--enable \| --disable \| --resume \| --revoke]` | State and evidence of the rule that joins tracks across a gap by appearance. It is on for recordings created from `RECIPE["reid_join"]["new_recordings_from"]` (2026-11-23) on; `--enable` / `--disable` switch it for this recording, `--resume` after a suspension, `--revoke` withdraws every join it made |
| `data-engine cluster-index DATASET --retime` | Add what is known about two tracks at the same time (tracked together / seen apart) to a Build-people index written before 2026-11-23; nothing is embedded |
| `data-engine triage-rule DATASET [--resume \| --revoke]` | State and evidence of the rule that closes single-camera triage questions as "a person seen by one camera"; `--resume` after a suspension, `--revoke` switches it off and re-opens what it closed |
| `data-engine publish DATASET` | Build and validate label-set drafts at 10 Hz (every frame); publish only when enabled |

**The pose model.** `models.vitpose_onnx` (site configuration) is the pose refiner of datasets that have no
detections yet. A workspace keeps the model its detections were made with: the detect stage records it in
`detections/pose_model.json` (path and a hash over the `.onnx` and all of its weight files), and detect and
recover read with that model or stop with a message - they never read with another one. Workspaces from before
that record read with `models.vitpose_onnx_legacy` (curated v6). A released model is a directory of its own under
`C:\data_engine_data\_models\vitpose` with a `manifest.json` (`experiments/vitpose_h/release_model.py`). To move
new datasets to ViTPose-Huge (fine-tuned on curated v8, `experiments/vitpose_h/REPORT.md` section 9), set
`"vitpose_onnx"` in `SITE_DEFAULTS["models"]` (`src/data_engine/config.py`) or under `"models"` in
`engine.local.json` to `C:\data_engine_data\_models\vitpose\vitpose-plus-huge-curated-v8-9daf041ffba4\model.onnx`.

## How it decides when it is done

Every stage reports the **complete set of things it could not decide** (the *unknown
ledger*). A dataset is complete when no unknown is open: each one is resolved by a machine
rule, resolved by a human answer, or explicitly marked *undeterminable* (occluded, out of
view, too little evidence to measure). One machine rule rests on the reviewers' own answers:
after 60 triage answers "a person" in a row on a recording, single-camera pieces are closed
as "a person seen by one camera, identity unknown" - recorded as `machine:triage_rule`, never
as a human answer; a tenth stays asked as an audit, and an audit answered anything else
suspends the rule and re-opens what it closed (shown as an alert on the dashboard). The engine never interpolates, extrapolates or
assumes a value to close an unknown. Each round's open set is recorded; a round that does
not shrink it is flagged on the dashboard, because the recursion is only justified while
it converges.

An answer closes its question. After every solve the stage checks that (`answer_check` in
the round's `solve.json`, counted in the stage's metrics and message): answered questions
that are open all the same, and human constraints the solution does not honour. Where the
solver cannot do what an answer says, it asks about what stands in the way (two poses of
one camera: pose ownership; another answer: an `answer_conflict`, which shows the two answers
and asks which statement is wrong), not the question again.

## Layout

```
src/data_engine/
  engine.py        state machine: stages, freshness, rounds, status
  db.py            per-dataset SQLite: rounds, stage runs, unknowns, tasks, constraints, events
  taxonomy.py      unknown kinds and human task types
  config.py        site paths and the frozen machine recipe (hashed into every manifest)
  stages/          ingest, detect, calibration, align, tracklets, autofit, solve, recover, tasks, publish
  workers/         steps that run in another repository's interpreter (TensorRT, catalog, label store)
  solve/           evidence, clustering, 3D tracks, refinement, identity, swap check, coverage recovery,
                   head measure (clear multi-view detections: coverage, stake per question, people range)
  tasks/apply.py   answers -> constraints
  tasks/triage_rule.py  single-camera triage closed by rule, with warm-up, audit and suspension
  reid_finetune/   the recording's own re-identification model: training data from the solution, fine-tuning, embedding
  web/             dashboard + task runner (FastAPI, static JS)
tests/             pytest (no GPU or recordings needed, except the calibration file for geometry tests)
docs/DESIGN.md     design, taxonomy, algorithms, decision log
```

Workspaces live under `C:\data_engine_data\<dataset>[@tag]\` (state database, immutable
detection shards, per-round artifacts, one run manifest per stage run). Site paths and
interpreters are in `config.py` and can be overridden with `engine.local.json`. The same file can
set how much of the machine the heavy passes take (`"throughput": {"decoders": 12, "accept_processes": 6,
"recover_frames": 32, "cut_processes": 8}` - decoding threads, processes that judge the recovery's cases,
frames per call of the pose model in the recovery, processes that cut re-id crops; none of them changes a
result; `"decode": "gpu"` makes the detect and recover workers decode video with NVDEC into GPU memory -
`video_gpu.py`: the same frames value for value, a recording with a damaged picture is read on the CPU from
there on, and without PyNvVideoCodec in data_management's interpreter they decode on the CPU) and
hold stages back on this machine: `{"hold_stages": ["recover"]}` makes every round skip coverage
recovery (the pose detector on the GPU) until the entry is removed; the positions recovered before
stay as they are, the round goes on, and `--force` does not override it. The solve still uses the GPU
briefly for the ReID embeddings of new crops.

## Evidence for the solver's rules

Every rule that decides something without a human was scored against the golden identities
(`experiments/bench/`); what was adopted and what was rejected, with numbers, is in
[experiments/RESULTS.md](experiments/RESULTS.md). To re-run the bench after a change:

```powershell
.venv\Scripts\python.exe experiments\bench\bench.py adopted
```

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```
