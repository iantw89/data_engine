# de2: the redesigned Data Engine core (build spec)

The detailed build spec every builder works from; the READMEs (map in [README.md](../README.md)) summarize it and link
into its sections. The owner's decisions are recorded, quoted, in the sections they shaped.

## 0. Ground rules (binding)

* Nomenclature (owner's, do not drift): **detection** (one box + keypoints, one camera, one time),
  **tracklet** (detections of ONE camera over time, one object), **track** (tracklets of any cameras,
  contiguous in time, one object), **identity** (the physical object itself; class `person` for now, other
  classes will come - never hard-code "person" into schema or logic). raw / pure / fragmented / complete as in
  the owner's nomenclature table in [README.md](../README.md#nomenclature). Do not use: piece, component, atom, cluster, linked track, global track (except when naming
  an old file's field, e.g. in an imported recording's `import/` snapshot).
* Never publish labels into the real data_management label store without the admin's explicit confirmation (section
  17: typed tag, every gate passed, the site setting `publish_real_store_cleared`). Never print or commit credentials.
* Do not stop or start processes you did not start. The old engine is retired (its web server, rounds, solver and
  task screens were removed 2026-12-02); its workspaces under `C:\data_engine_data\<dataset>` stay READ ONLY (the
  two imported recordings read from them in place, 19.3; a pipeline may adopt a detection store from one). `src/data_engine` is now only the support library
  de2 runs (section 19); five of its files are fingerprinted by the pipeline and must not change (19.1).
* GPU work only through the owner's GPU queue (`gpuq`): the pipeline writes queue lines and `python -m de2 gpu-stage`
  refuses to run outside `gpuq run`; the web application and the test suite need no GPU.
* Human evidence is append-only and keyed by detection ids. A human statement is only ever superseded by a
  later explicit human statement (a `retract` row, or an answer to a conflict question).
* Never invent labels: no interpolation, no default identity. (One owner's exception, 2026-12-02: the export fills 3D
  gaps of at most 5 instants and marks every such position `interpolated`, section 17.4.)
* New code lives in `src/de2/` and `tests_de2/` only. State lives under `C:\data_engine_data\_next\`.
* Python: `C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe` with `PYTHONPATH=<checkout>\src`
  ([docs/operations.md](operations.md)); tests: [tests_de2/README.md](../tests_de2/README.md). Do NOT create a venv, a
  `.venv` junction or symlink in a worktree, and do not `pip install` anything.
* Each builder works in its own worktree on a branch made from `main`; never push, and never touch another
  worktree or the stable `live` checkout ([AGENTS.md](../AGENTS.md)).
* Keep it minimal: no feature flags, no legacy paths, no speculative options. Every threshold in `de2/config.py`.

## 1. The idea

The stored state is the authority. Machine rules propose; human statements are applied the moment they are
given, as local edits; a conflict is reported at once. A full recomputation ("reconcile") is a deliberate,
locked operation that returns a difference to accept (later milestone).

State = (detections, a partition of each camera's detections into tracklets, a set of edges between
detections). Everything else is derived:

* an **identity** is a connected component of tracklets over the active `same` edges;
* a **track** is a maximal time-contiguous part of an identity (its tracklets' time intervals, united, with
  gaps of at most `config.TRACK_GAP_S`); tracks are derived, named `<identity>.<k>` in time order;
* 3D positions are triangulated per identity per sync instant from its member detections.

## 2. Workspace layout  (`de2/workspace.py`, already written)

`C:\data_engine_data\_next\<dataset>\`

| Path | What |
|---|---|
| `source.json` | absolute paths + fingerprints of shared immutable inputs (old workspace dir, detection store, `dataset.json`, calibration, sync table, videos) and of the old round imported |
| `arrays/det.npz` | detection table (section 3) |
| `arrays/tracklet_of.npy`, `arrays/flags.npy` | per-detection state, written atomically (temp + `os.replace`) |
| `state.sqlite3` | WAL; evidence, edges, tracklets, identities, asked, meta |
| `import/` | copies of the small derived files taken from the old workspace at import (snapshot) |
| `cache/` | anything recomputable (3D positions, appearance vectors, rendered crops) |

Large immutable inputs (detection shards, video, alignment) are read in place from the old workspace; never copied, never
written. A calibration is a verified local copy of its data_management version (`<data root>/_dm_cache/calibrations/
<sha256>.json`, section 18).

### 2.1 A new recording: the pipeline's workspace (`de2/pipeline/`, 2026-11-28)

`python -m de2 new DATASET [--until S] [--from S] [--detections-from OLD_WORKSPACE] [--no-reid] [--limit-frames N]`
makes a workspace from the recording's videos with no dependency on the old engine's solve;
`python -m de2 pipeline DATASET` shows it per stage. Besides the table above, such a workspace holds:

| Path | What |
|---|---|
| `source.json` | `origin: pipeline`; names what other modules read: `dataset_json`, `frame_index`, `videos`, `detection_store` (read in place: the workspace's own `detections/raw`, or SHARED with an old workspace by `--detections-from`, then also `detections_from`), `calibration` (a data_management calibration VERSION descriptor, or a de2 candidate: section 18), `calibration_decision`, `sync_table` (the confirmed generation's own table) and `alignment_generation`, `tracklets`, `autofit`; `pending` holds a newly confirmed generation / calibration / pair of Autofit passes while the State has human statements (2.2) |
| `inputs/dataset.json`, `inputs/frame_index/` | ingest: data_management's catalog, verified chunk layout, exact frame times |
| `inputs/detect.json` (+ `inputs/detections/pose_model.json`) | detect: the store used, its fingerprint, coverage, the pose model |
| `inputs/calibration/` | `mount_check.json`, `decision.json` (its `base`: the pinned data_management version; per camera: check numbers, choice, state, who / when), `decision_note.json`, `statements.jsonl`, `calibration_<check>_<choices>.json` (only for a decision that corrects or excludes a camera: the de2 candidate source.json then names) and `calibration.json` (a copy for the old tools; nothing in de2 reads it) |
| `inputs/alignment/gen_NNN/` | an alignment generation: `alignment.json` (data_management's `Alignment.to_dict()`: per camera and 30 s window the offset, status solved / carried / unresolved, the objective's curve), `sync_table.npz`, `timeline.npz` (frame indices and clock times: what `alignment_record.save_confirmed` needs), `settings.json`, `library.json` (data_management's commit), `run.json`, `status.json` (gate and state per STRETCH - runs of equal offset, an alternation near a half frame being one stretch - parent), `check/` (the visual check's moments, each of a kind: fast, slow or plain; a derived cache under `alignment.CHECK_VERSION`); `statements.jsonl` beside them; `sync_table.npz`, `alignment.json`, `provenance.json` of the generation in use (the old workers' and the drafts' format) |
| `inputs/tracklets/` | the old tracklets stage's output (post-filter + BoT-SORT, cvat_labeling's policy) |
| `inputs/autofit/forward/`, `reverse/` (or `run-<time>/` while pending) | Autofit's two passes (native tracker); with a State also `rows.npz` (the detection of every store row), `tracklets/` (the State's kept mask) and, with human statements, `hints.npz` (identity mode; [pipeline README](../src/de2/pipeline/README.md#autofit)) |
| `pipeline/manifests/<stage>.json` | written atomically when a stage completes: its inputs' fingerprint (upstream output digests, settings, decisions, code version), outputs and their digest, metrics, code identity, timings |
| `pipeline/progress/<stage>.json`, `logs/`, `gpu/<job>.json` + `.done`, `first_prompts.json`, `ready.json` | progress for the web; logs; GPU queue lines and completion markers; the first 20 prompts; READY |

Stages (`pipeline/core.py`), each in a child process with a wall-clock limit (`config.PIPELINE_TIMEOUT_S`), DONE only
while its manifest matches its current inputs, safe to kill and rerun: `ingest` (old ingest worker) -> `detect` (GPU
queue job, or adopt `--detections-from` after checking file layout and coverage) -> `calibration` (data_management's mount
check against the recording's pinned calibration VERSION - `new --calibration-version V`, else the dataset's active version
at the first run; a DECISION, unchanged cameras confirmed automatically, the others by the admin; no correction is offered
for a camera the version already gives a per-dataset pose; section 18) -> `align` (an ALIGNMENT GENERATION by
data_management's `solve_recording` (2026-11-29: one solver, windows); gated on the solver's own evidence (flagged stretches: unresolved, long carried, weak, a step not at a file join); confirmed by the admin stretch by stretch or as a whole when nothing is flagged, or
corrected - a new generation; `config.ALIGN_AUTO_CONFIRM` False) -> `tracklets` -> `autofit` (on the confirmed
generation) -> `group` (`de2.grouping` from `inputs/`; creates the State; its alignment self-check must agree with the
generation: a flagged block is held against it where the camera is at one solved offset; a camera the library's stretch
gives as between two neighbouring offsets is explained by a shift of one instant, even where a short last block holds
one window of it, `stages.alignment_agreement`) -> `reid` (optional; CPU prepare, then fine-tune and embed as queue jobs) -> `warm` (positions, proposers,
first prompts; then READY: only then do labelers see the recording - `workspace.datasets()`; admins see it as
preparing). A stage waiting for the admin or for a GPU job stops what depends on it; independent stages go on.

### 2.2 New inputs on a workspace that already has a State (`pipeline/change.py`)

New inputs are a confirmed alignment generation, a calibration decision or a pair of Autofit passes. Without human
statements: regroup from scratch (the group and warm stages). With them: one `State.change_detections` statement
(source `machine:generation`) names the new inputs in source.json (and sets every detection's sync instant from a new
table), the geometry is rebuilt when instants or cameras moved, and `de2.reconcile` plan / apply reruns the grouping
rules with the statements fixed, then the same-time rule (under the recording lock). The plan lists statements made on
detections whose instant moved. It is shown first (`--change --preview`: computed on a copy, with a baseline of the
same rules without the new inputs, kept with a fingerprint) and applied exactly (`--change --apply --plan`) after a
backup. At a confirmed publication `pipeline/writeback.py` writes the confirmed alignment generation back to
data_management through the store publication opened (section 18). It does not write the calibration: a calibration
is registered and activated only by the publisher's explicit choice in that confirmation (17).

### 2.3 The media store: one copy of what is computed from immutable media (`de2/media.py`, 2026-12-08)

The owner's rule: "project state and caches should be project-specific, but the immutable underlying media shouldn't
ever be duplicated (here and whenever we use the same media for multiple projects)". Several recordings of one data
root can be built on the same videos and detections (a practice copy per labeler). What is a pure function of that
media and of model weights is stored once, in `<data root>/_media/`, under a key that names everything it was computed
from, and each recording references it. Built so far (step 1): the re-id training crops, the training sample, the
fine-tuned model and both models' dense vectors with their ranking copies. Measured on three 5-minute copies of
golden: 6.71 GB became 1.96 GB; a further recording on the same media costs 87 s of CPU (86 s of it building its
sample), 4 MB and no GPU job, where it cost about 9 GPU minutes, 5 minutes of crop cutting and 2.1 GB.

**Keys.** `media.Keys(ws)` reads the recording's table once and gives every key; nothing else computes one.

| Part of a key | What it is | Why it is in the key |
|---|---|---|
| store id | sha256 over a detection store's shard names and bytes (20 hex), per generation; remembered in the recording's `cache/media/store_ids.json` against the shards' sizes and modification times | the detections themselves; a store with other bytes is another store |
| gdk | generation, camera, frame, row of a detection in its store (one int64); `-(det+1)` for a detection of the recording's own recovered store, which is never shared | two recordings give one detection the same key whatever their det ids are |
| rows | digest of an ordered row set's gdks and of the store ids of its generations | a plan or a sample as media, in order |
| context | digest of every live detection of the shared stores with its `kept` and bad-pose flag, plus the depth order's source on imported recordings | a recording model's crop blanks the other kept people of its frame (`embed.prepare_context`); a person's bad-pose report changes it |
| cut recipe | digest of the old engine's `regions.py`, `context.py`, `dense.py` (line ends normalised), the input size, `embed.CUT_VERSION` | what a crop is |
| videos | per camera its frame count and its parts' file names, trims and counts (no path) | which frames; a content id is data_management's to give (open) |

| Entry | Path under `_media/` | Key |
|---|---|---|
| training crops | `reid_crops/<store id>/<digest(cut recipe, context, videos)>/c<digest of the chunk's gdks>/` | above; rows inside a chunk are found by gdk |
| training sample | `reid_samples/<sample id>.npz` | what the training reads of the sample: each crop's gdk, class and sync instant, and the class pairs known different. Not the held-out split: it is read only by `reid-eval`, from the recording's own `sample.npz` (measured: after `decide` a recording has more parts and a longer split array, with the same crops, classes and negatives) |
| re-id model | `reid_models/<train id>/{model.pt, model.json, done.json}` | sample id, crops id, base weights sha256, recipe, steps, seed |
| vectors | `vectors/<store id>/<weights sha256[:20]>/<rows id>/{key, vec, ok, why, r<k>, r<k>.basis}.npy`, `done.json` | the plan's rows, the model's weights, cut recipe, videos, the ranking copy's settings, `embed.VECTOR_VERSION`, and for the recording model the context |

The vectors entry holds one plan's rows as a whole. A recording whose plan differs by one row (a person's bad-pose
report) gets its own entry, embedded in full. Embedding only the rows no entry holds (the design's append-only
segments) is not built ([roadmap](../README.md#roadmap)).

**Write once.** An entry is written under a temp name beside its place (`tmp-<name>-<pid>-<random>`) and renamed into
place only if the place is free (`media.put_dir`, `media.put_file`). Its files get the read-only attribute. Nothing
overwrites an entry and nothing in de2 deletes one (the sweep is a later step). No hard links: `embed.run` opens a
recording's own `<model>.vec.npy` with `r+` and `w+`, which through a link would write into every recording. The
entry is only ever opened for reading, through `embed.vector_files` and `reid_train.model_file`.

**What a recording keeps.** Its state, its `sample.npz` (its det ids and its held-out split), its embed plan and
per-chunk done-markers, `model.json` and the dense `manifest.json` (each with `media`: the reference, and
`reused_from` when another recording made the entry), and `source.json` `media` (the same references, written by the
reid stage and by `media-adopt`; backups hold `source.json`). A recording built before the store keeps its own
`model.pt` and `<model>.vec.npy`, read exactly as before, until `python -m de2 media-adopt` moves them.

**The person** (the admin or agent building recordings; labelers see no difference). States: no recording on this
media yet; a first one built; a second being built.

| Event | Outcome the person sees |
|---|---|
| Build the first recording on some media | as before: the reid stage waits with two queue lines; after the two jobs its model and vectors are in the store and the checkpoints are gone |
| Build a second recording whose first grouping gives the same sample | the reid stage is done after its CPU step, with no queue line. Admin → Pipeline shows it done; its two markers carry `reused_from` (which entry, made by which recording, when) and no job id |
| The second recording's sample differs (answers, another alignment) | two queue lines; its crops are already in the store (nothing is cut); it trains its own model |
| The second recording's model is the same but its plan differs | one queue line (`embed`) |
| Rerun of the stage or of a job | nothing happens: markers that exist are never rewritten, entries that exist are referenced |
| A job is killed | rerun the same line. A model or a vector pass reaches the store only when complete |
| Two recordings are built at once | both may spend the GPU (they could not see each other's result yet); one entry results, both reference it. Queue their jobs in order to avoid the double work |
| Answers change the sample later | nothing by itself. Deleting `cache/reid/sample.npz` and running the stage again trains on today's state: a new sample id, a new model entry; the old entry stays |
| A recording is deleted | only its folder goes. Entries stay (other recordings and backups may name them) until the sweep exists |
| A backup is restored | its `source.json` names the entries; they are still there |
| An entry is deleted by hand | a recording that references it fails with `media.entry_missing` naming the entry (model), or loads without dense vectors (the sparse cache is used); making it again is the normal job |
| `media-adopt` on a recording built before the store | dry run lists moves, references and what is kept and why; `--apply` does it. Nothing is recomputed |

**The system.** Copies: **S** an entry in the store; **R** a recording's references (`model.json`, dense
`manifest.json`, its plan and markers, `source.json` `media`); **L** a recording's own files while a job runs (its
`<model>.vec.npy`, its checkpoints, `manifest.json` `media_key`: the key fixed when the pass started); **K** the
store-id memo (`cache/media/store_ids.json`); **M** the server's memory (vectors memory-mapped by `appearance`); **B**
a backup's `source.json`.

| Event | S | R | L | K | M | B |
|---|---|---|---|---|---|---|
| First build: `reid-finetune` job finishes | `model.pt` moved in under its train id (rename, only if absent) | `model.json` gets `media` | checkpoints deleted; no `model.pt` left | – | the server never loads the model | – |
| First build: `embed` job finishes | each model's vectors and ranking copy moved in under `media_key` | manifest gets `media`; markers already there | files gone (moved, not copied) | – | a server that had the old file mapped keeps it open: the move fails, the vectors stay the recording's own and are read as before (said in the log); `media-adopt` moves them later | – |
| Second build, same keys (CPU, the reid stage) | read only | `model.json`, plan, markers from the entry's row masks, manifest with `media` and `reused_from`; job markers by `gpu.reuse_marker`; `source.json` `media` | never created | computed once | maps the entry's files read-only | – |
| Rerun | untouched (`put_dir` returns at once) | unchanged; existing job markers are not rewritten, so no stage becomes stale | – | reused while sizes and times match | – | – |
| Job killed mid-way | no entry, or a `tmp-*` beside it that readers never look at | unchanged | chunks with markers / checkpoints resume as before | – | – | – |
| A pass resumed after the table changed (flags, detections) | not published: `share` sees the key differ from `media_key` and drops it | manifest complete, no `media` | the vectors stay the recording's own | – | – | – |
| The rename into place fails for another reason than "already there" (a scanner holds a new file) | retried for 2 s; then no entry, the temp copy is removed | unchanged, no `media` | the files moved into the temp copy are handed back first (`put_dir(rescue=)`): the model or vectors stay the recording's own and are read as before | – | – | – |
| A queue line submitted before the stage found the result runs later | read only | the job makes nothing (`from_store`, or no chunk to do) and `gpu.run_job` keeps the existing marker, so nothing downstream becomes stale | – | – | – | – |
| Two writers of one key | one rename wins; the other removes its temp copy and references the winner (same crops and weights: equivalent vectors, not bit-identical across runs) | both reference one entry | the loser's files are dropped | – | – | – |
| Model retrained (new sample) | new train id, new entry; new weights sha gives new vector keys | `embed.run` sees another model: `invalidate` drops the reference (never the entry), the pass runs into the recording's own file and is published under its own key | as a first build | – | appearance caches are keyed by the vectors: new | names the old entries |
| Detections replaced (a new generation) | new store id and gdks: new keys; old entries untouched | a plan made before is not current: nothing is shared for it (`plan_is_current`) until it is planned again | – | recomputed (new store) | – | – |
| A person's bad-pose report, a flag | context changes: the recording model's vectors and the crops get new keys at the next job; the generic vectors' key changes only if the plan's rows do | references stay valid for what they were computed from (the plan and its content keys decide which rows are still read, as before) | – | – | – | – |
| Calibration, alignment | no entry depends on calibration. The sample's sync instants are in the sample id | – | – | – | – | – |
| Cut or vector code changed | `CUT_VERSION` / `VECTOR_VERSION` / the hashed files change every key: new entries, nothing collides | old references keep reading old entries | – | – | – | – |
| Store shards rewritten in place (must not happen) | – | – | – | sizes or times differ: the id is computed again and differs | – | – |
| Recording deleted | untouched | gone | gone | gone | released | backups still name the entries |
| Backup restored | untouched | `source.json` from the backup; the cache's references are as they were | – | – | reopened as today | – |
| Restart, crash | files only | files only | files only | file | rebuilt on demand | – |
| `media-adopt` | creates an entry only from a recording that is as it was when its files were made (no human statement, the plan made again equals the saved one); otherwise only references an entry with the same rows and the same sha256 | references written; `source.json` `media` | own files moved or, when identical, removed; checkpoints removed | computed | files a reader has mapped are left and reported | – |

**Waiting.** Nothing here holds the recording's lock. The reid stage's CPU step (the sample, the keys, the lookups)
runs in the stage's child process and reports through the stage's progress line. A lost rename costs nothing but the
temp copy.

**Fingerprints.** No fingerprinted file changed. The reid stage's output is still the two markers' `finished` times: a
recording that reuses media gets markers written now, so its `decide` runs once, as after a real job. Markers that
exist are never rewritten, so golden @refix and the felix recordings are not stale and need no migration (checked:
`python -m de2 pipeline` on scratch copies gives the same ten stages done before and after adoption, with this code
and with `main`).

## 3. Detections  (`arrays/det.npz`)

A detection has a stable integer id `det` (0..N-1), never reused. Columns (arrays of length N):
`cam` (int16, index into `cameras` list stored in the npz), `frame` (int32 native frame), `idx` (int32 row in
frame in the current detection store), `t` (int32 sync instant, -1 if the frame has none), `gen` (int16
generation of the observation, 0 at import), `clear` (bool: a clear view by the old engine's rule - >=13 of 17
joints, not cut by the border, not overlapped, >=96 px tall), `kept` (bool: passed the post-filter).
The old key string `"<camera>/<frame>/<idx>"` maps to `det` and back through `State.det_of_key` / `key_of_det`.
Boxes and keypoints are read from the shared store by (cam, frame, idx).
Replacing detections with better ones (later milestone): a new observation that matches an old one in the
same frame inherits its `det` and bumps `gen`; unmatched old ones are retired (flag), new ones get new ids.
Design everything so that only `det` ids are durable. Anything derived from observations is keyed by the
detections' content key (`detstore.content_key`: det, gen, store, idx, frame) or by `State.det_epoch()` (5a): a
replaced, retimed or appended detection reaches every cache (geometry, appearance tables, the proposers' index).

Flags (`flags.npy`, uint8 bitmask per det): 1 `not_object` (not a person: reflection, poster, equipment),
2 `mixed` (pose takes joints from two objects), 4 `bad_pose` (right object, keypoints wrong: gives no rays),
8 `retired`. A det with flag 1, 2 or 8 belongs to no identity; its tracklet membership is kept.

## 4. SQLite schema  (`state.sqlite3`)

```
tracklets(id INTEGER PRIMARY KEY, camera TEXT, t0 INT, t1 INT, f0 INT, f1 INT, n INT, n_clear INT,
          identity INT, rejected INT DEFAULT 0, origin TEXT)       -- origin: 'import:<old id>' | 'cut:<parent>'
identities(id INTEGER PRIMARY KEY, cls TEXT DEFAULT 'person', label TEXT, n INT, n_clear INT,
           t0 INT, t1 INT, n_tracklets INT)                         -- maintained cache of the component
edges(id INTEGER PRIMARY KEY, kind TEXT,          -- 'same' | 'different'
      a INT, b INT,                               -- anchor detection ids
      ta INT, tb INT,                             -- tracklets of a and b now (maintained on cuts)
      source TEXT,                                -- 'human' | 'machine:<rule>'
      score REAL, evidence INT, active INT DEFAULT 1, cut_by INT)   -- cut_by: evidence id that deactivated it
evidence(id INTEGER PRIMARY KEY, ts TEXT, author TEXT, source TEXT,   -- 'human' | 'import:human' | 'machine:<rule>'
         kind TEXT,                               -- same | different | cut | reject | unreject | retract
         payload TEXT,                            -- JSON: {a:[det..], b:[det..], at:det, reason, force, context}
         status TEXT,                             -- applied | conflict | noop | retracted
         result TEXT, retracts INT)               -- result JSON: what changed (for feedback, undo, audit)
asked(id INTEGER PRIMARY KEY, shape TEXT, anchors TEXT, state TEXT, by TEXT, ts TEXT, evidence TEXT)
meta(key TEXT PRIMARY KEY, value TEXT)
```

Evidence rows are never updated except `status` (applied -> retracted, conflict -> applied/retracted) and
`result`. Every row has the time the statement was made (`ts`), not the time it was applied.

## 5. Core API  (`de2/state.py`, class `State`)

`State.open(workspace)`; one process-wide instance per workspace, one writer lock (`threading.RLock`);
every operation is one SQLite transaction plus atomic array writes; a crash leaves the previous state.

Read side (all cheap, from memory): `identity_of(tracklet)`, `tracklets_of(identity)`,
`tracklet_of_det(det)`, `dets_of(tracklet)` (sorted by time), `identity_summary(id)`, `identities(min_clear=0)`,
`tracks_of(identity)` -> list of `{k, t0, t1, tracklets}`, `edges_between(identity_a, identity_b, kind)`,
`det_of_key(str)`, `key_of_det(det)`, `evidence(id)`, `log(limit, offset)`.

Operations. Each appends ONE evidence row and returns
`Outcome(evidence_id, status, changes, conflict)` where `changes` =
`{merged: [[kept_id, absorbed_id]], split: [[kept_id, new_id]], cut: [[tracklet, new_tracklet]],
detached: [tracklet ids now alone and open to re-association], identities: [ids touched],
dets: number of detections whose identity changed, ranges: [[identity, t0, t1]]}` and `conflict` (when status
is `conflict`) = `{kind, evidence: [ids of the statements it contradicts], detail}`.

* `say_same(a, b, author, source='human', force=False, context=None)` - `a`, `b` lists of dets: all of them show
  one object. Edges: a spanning star over the distinct tracklets of a+b (anchored on the given dets).
  Already one identity -> edges added, status `noop` if nothing changes. Before merging two identities run the
  checks in order: (1) an active human `different` edge between the two identities -> conflict
  `said_different` naming that evidence; `force` never overrides it. (2) each registered geometric check
  (`State.checks`, callables `(state, tracklets_a, tracklets_b) -> conflict dict | None`; registered by
  `de2/geometry3d.py`) -> conflict `seen_apart` / `two_poses`; `force=True` (a human saying "same despite
  that") overrides these. On conflict the evidence row is stored with status `conflict` and the state is unchanged.
  Merge: the identity with more detections keeps its id.
* `say_different(a, b, author, source='human', odd=None, context=None)` - no det of `a` shows the object of
  any det of `b`. Pairwise `different` edges between the distinct tracklets (cap 64 pairs, the rest implied by
  identity). Different identities -> edges only. Same identity, different tracklets -> separate them by a
  minimum cut over the identity's `same` edges with human edges of infinite weight and machine edges weighted
  by `score` (`odd`: 'a' or 'b' - prefer to detach that side when the cut is otherwise a tie): the cut machine
  edges get `active=0, cut_by=<evidence>`; if only human `same` edges connect them -> conflict `said_same`
  naming the evidence on the shortest human path. A det of `a` and a det of `b` in the SAME tracklet ->
  conflict `same_tracklet` with that tracklet (the UI then asks where it changes).
* `cut(at, author, source='human', keep_apart=True, context=None)` - `at`: a det; the detections of its tracklet
  from `at`'s time on become a new tracklet (earlier part keeps the id). Edge columns `ta/tb` follow their
  anchors. With `keep_apart` a `different` edge is added between the two parts and applied as above. Returns
  the new tracklet in `cut` and whatever became `detached`.
* `reject(dets=None, tracklet=None, reason, author, ...)` - reason `not_object` | `mixed` | `bad_pose`;
  sets flags; a whole tracklet rejected as `not_object` leaves its identity. `unreject` is done by `retract`.
* `retract(evidence_id, author)` - appends a `retract` row; the target becomes `retracted`; its edges are
  deactivated; machine edges it cut are re-activated where no active `different` forbids; a cut is re-joined
  when both parts are still adjacent and nothing else refers to the boundary (otherwise the cut stays and only
  its `different` goes). Components recomputed for the touched identities only. Machine evidence can be
  retracted by anyone; human evidence only by a human author.
* `add_machine_edges(rule, edges)` - bulk commit of machine `same` edges `(a, b, score)`; each merge runs the
  same checks; conflicting ones are skipped and returned.
* `rebuild()` - recompute identities from tracklets + active edges from scratch; `verify()` asserts the
  incremental state equals it and that the invariants hold (no active human `different` inside an identity, no
  flagged det in an identity, caches consistent). Used by tests and by the CLI.
* Listeners: `State.subscribe(fn)`; after every operation `fn(outcome)` is called (the web layer, lifecycle events
  such as `closed`). NO cache follows outcomes: derived state is validated against the epoch (5a).

Scale to design for: 2.1 M detections, 26 k tracklets, 14 k identities (most tiny), 3 k evidence rows.
Target: any single operation under 100 ms on felix, `State.open` under 5 s.

### 5a. Derived state: one registry, one epoch (2026-11-30; replaces every earlier per-cache rule)

Why: an audit found every cache with its own rules - keyed by ids that edit attempts make again for other things,
invalidated only by the identities each operation chose to list in its outcome (a bad_pose verdict listed none),
readers on other threads reading the flags of an attempt in progress, an appearance cache keyed by a sum of flags, a
proposers' index whose first build differed from its updates. The owner: one discipline, enforced by tests, the old
mechanisms deleted. As built (`de2/derived.py`, `state.py`):

* **The epoch.** `State.epoch()`: an in-memory counter moved in ONE place, `State._bump`, wherever committed memory
  changes - after the COMMIT of every operation (answers, undos, old-path statements, machine commits, detection
  changes; a bad_pose verdict like any other), on every (re)load of memory (open, the reload after a failed operation
  in `_run`, after a failed rollback in `_abort`, after a failure that follows COMMIT in an answer's array publish),
  `rebuild()` and `notify_reset`. Never an evidence id: `version()` (the largest evidence id) is what a page saw, never a
  cache key - read inside an attempt it is the id the next commit takes again. A rolled-back attempt (a preview, a
  refused commit, an undo preview) moves nothing: its journal puts memory back exactly. `det_epoch()`: the epoch of the
  last detection-table change (or load).
* **What changed.** With each epoch `_bump` records the identities (old and new ids) the commit changed, read from the
  operation's JOURNAL of memory changes - members, identity rows (labels), tracklets (parts, statistics, identity),
  detection flags and tracklet membership, edges at tracklets - never from an outcome's lists; every operation, old
  path included, runs with a journal. A reload, a rebuild, a detection change or a reset records "everything".
  `changed_since(epoch)` -> the union since, or None (everything, or older than `config.STATE_CHANGE_LOG` epochs).
  The same record is kept per identity (written by `_bump` with the log, 2026-11-30): `changed_any(ids, epoch)` (did any
  of these change after `epoch`; True after a reload / rebuild / detection change / reset, or for an epoch older than
  the log - so it keeps no stamp older than the log, at most the identities the log names) and
  `changed_nothing_since(epoch)` answer what `changed_since` would, in O(len(ids)) / O(1) without building the union
  (the per-identity check of every identity-stamped cache; enforced against `changed_since` at every past epoch).
  `tracklet_epoch()`: the epoch of the last change of the detections' tracklets (`tracklet_of`), like `det_epoch()`.
* **Readers.** Under the State's lock a reader sees the State as it is (inside an attempt, that thread's own memory: the
  checks). Without it, `State.flags`, `tracklet_of`, `det`, `n_det`, `tracklet_of_det`, `key_of_det` return the
  COMMITTED arrays, copied at `_bump` when an operation rewrote them; every other read (`dets_of`, summaries, edges,
  SQL) takes the lock. So no reader on another thread ever observes an attempt; there is no other unlocked path.
* **One registry.** Everything derived lives in `state.derived` (closed with the State), bounded: content caches
  (keyed by what the value is computed from, hashed - valid forever, inside attempts too), identity caches (stamped
  with the epoch the computation began at and the identities the value depends on; valid while none of them is in
  `changed_since(stamp)` - checked with `changed_any` - or by an exact rule a cache states; an exact rule may also bring
  an entry up to date from what changed since its stamp, `stale_entry`), epoch caches (valid at one epoch), and the
  per-State objects (geometry, proposers' index, questions' engine, follow-ups, appearance tables). Epoch- and identity-stamped
  caches describe committed states only: inside an attempt they are neither read nor written (`Registry.strict` makes
  that raise in tests). Advisory values only propose: every machine merge (attach, follow-up attach, grouping, recover,
  reconcile) goes through `add_machine_edges` with the State's checks computed fresh under the lock.
* **Every input, every event, every path** (2026-12-07, after the server's detection rays were first read on a path
  that skipped their check, and could outlive a calibration change). A content key names everything the value is
  computed from: the detections and flags, and every input outside the State (the cameras' digest `cal_key`, the
  computation's version, the window). Derived data on disk (`cache/positions`: the memo, the server's rays) records
  those outside inputs (the folder fingerprint, the cameras' digest per shard). It is checked against the detections'
  current content keys at every read, written whole and renamed, and not written by a closed owner. A value several
  paths read has one entry point that checks it (the rays: `RayCache.get` / `ensure` + `rays_of`, used by the checks,
  triangulation and the grouping evidence a reconcile builds). The events each copy must survive: commit, undo, a
  rolled-back attempt, a detection change, a calibration or settings change, a restart or crash, another thread or
  process.
* **The lock.** Work holding the State's lock is short and never waits. Background work yields to an answer between its
  steps (`edits.pause_for_answers`), but returns at once when its own thread holds the lock (2026-12-06: a People page
  ranking under the lock paused 1 s per candidate behind an Undo preview that waited for that lock, tens of minutes).
  Long work reports on the activity board (`de2/activity.py`, read without the lock).
* **Enforced** (`tests_de2/test_cache_discipline.py`, `test_cache_regressions.py`, `test_cache_fuzz_real.py` on
  demand): every cached read equals a fresh computation from a reload after random edit sequences with background
  threads and forced interleavings; any content change moves the epoch and is named by `changed_since` (failure paths
  included); no container of derived state outside the registry (an AST scan with a justified allow-list of
  content-keyed / immutable-input ones); checks inside attempts never touch stamped caches; the audit's reproductions;
  the per-identity record says what `changed_since` says; the features of some rows are the full computation's; an
  attach brought up to date equals one measured now; pooled sums brought up to date equal a rebuild's bit for bit. The
  random sequences do not include detection changes, calibration changes or restarts: those events have targeted
  tests (the rays: `test_geometry3d.py`; waiting under the lock: `test_edits.py`).

## 6. Geometry  (`de2/geometry3d.py`)

Reuses `data_engine.geometry` and `data_engine.solve.tracks3d` (gated N-view triangulation; nothing
interpolated) with the calibration and sync table named in `source.json`.
`positions(identity, t0=None, t1=None)` -> per sync instant the root position and the joints.
`seen_apart(tracklets_a, tracklets_b)` -> `{kind, detail}` when the measurement of 6.1 finds the two groups to be two
people (kind `seen_apart` / `two_poses` / `inconsistent`: the part that decided), else None. `geometry3d.check` (the
State check) is `seen_apart` on the parts of the two groups that overlap in time. Registers itself in `State.checks`,
together with the same-time rule's per-pair view test (`sametime.check`, section 14: a merge that would put two
tracklets one camera shows as two people at once in one identity).

### 6.1 The measurement: are these two groups measurably two people? (`Geometry.measure`, `MEASURE_VERSION` 2)

One function serves every use: machine admission (`State._run_checks` via `geometry3d.check`: grouping, attach,
follow-ups, reconcile's adds and re-admission), a person's join (the geometry warning of 12.2), proposal exclusions
(`propose._rank`), reconcile's reason detail, recalibration's "human answers the geometry measures apart"
(`recalibrate`, via `check`) and every kind in `grouping.decide.MEASURED_APART` that comes from it. Its meaning is
unchanged: "apart" = not machine-joined, surfaced through ordinary questions; a human answer is never altered.

At the groups' common instants every instant is measured once, by the best measurement it allows:
* **3D** (both groups triangulated at the instant). Compared like for like: the torso joints (shoulders, hips) that BOTH
  sides have, at least `APART_MIN_JOINTS` (2); d = the distance between their centres. Judged against its own
  uncertainty: each side's joint covariance is the inverse of the information of its cameras' rays,
  sum over cameras of (I - r r^T) / (sigma z / f)^2 (r the unit ray to the triangulated joint, z its depth, f the focal
  length in 1280-scale px, sigma the larger of the detection's keypoint noise max(5 px, 0.025 x box height) - the
  two-view unit - and that ray's own observed residual: a camera is trusted no more than it fits); the centre's
  covariance is the mean of its joints' (not divided by their number: one detection's joint errors are correlated),
  the two sides' summed; s = its standard deviation along the separation. z = (d - `APART_M`) / s, `APART_M` = 0.5 m
  being the least distance between two different people's torso centres. With >= `APART_MIN_INSTANTS` instants the
  median z decides: > `APART_SIGMAS` (2) apart, < -2 together, else unknown.
* **Two views** (the other common instants: a group not triangulated there). Each pair (a detection of one group, one
  of the other, of two different cameras, same instant) is a `two_view` sample: the median ray residual of their common
  body joints in keypoint-noise units (an implausible sample - behind a camera, below the floor, outside the room -
  counts as `TWO_VIEW_U_CLIP`; a sample whose rays are nearer parallel than `MIN_RAY_ANGLE_DEG` measures nothing and is
  no sample). Decided PER CAMERA PAIR (unordered), over its effective sample size: the distinct `APART_BUCKET_S`
  (1 s) windows with a sample, at least `APART_MIN_SECONDS` (5). Median <= `APART_TOGETHER_U` (2) consistent, >
  `APART_TWO_VIEW_U` (4) apart, else unknown. Any camera pair consistent: the part concludes nothing (its camera pairs
  disagree among themselves - a pair's calibration or timing, not two people); else any apart: apart. Two views
  measure only across the epipolar plane, so agreement there is consistency, never "one body": it does not overrule
  the 3D or one-view part (measured: letting it do so dropped felix 12-23's caught different identities from 283 to 224
  of 348, and golden's from 69 to 63 of 208). At most `CONSISTENT_MAX_INSTANTS` common instants are read (evenly spread).
* **One view** (`two_poses`): one camera shows a detection of each at >= `APART_MIN_INSTANTS` instants that are not
  double detections, median hip-centre gap above `VIEW_APART_HEIGHTS` body heights (the same-time rule's measurement).

Verdict: `together` if the 3D part measures together (the one part that measures all three dimensions, so the one
that can say "one body"); else `apart` if any part measures apart (kind: the first of `seen_apart`, `two_poses`,
`inconsistent`); else unknown. The parts therefore cannot contradict each other in the result: a pair measured as one
body is never two people, and camera pairs that disagree conclude nothing.

Measured (scratch copies, 2026-12-02, CPU; `h.py`/`an.py`/`var.py` of the builder's scratchpad), new calibration:
3D, golden same-person group pairs of the reconcile replay: like-for-like d median 0.08 m, max 0.59 m; z max +0.11
(none over +2; the root comparison flagged 3 of 22). Different identities (human `different`): d >= 0.95 m, z >= +7.8
(margin about 5.7 standard deviations). Human-same tracklet pairs flagged: golden 0 of 139 (old measurement 2);
felix 12-23 1 of 424, a one-view (same-time) pair one camera shows 1.6 body heights apart at 69 instants (unchanged).
Caught (new / old measurement): golden different identities 69 / 71 of 208, human-different tracklet pairs 102 / 125
of 207; felix 12-23 different identities 283 / 287 of 348, tracklet pairs 512 / 627 of 908 (the loss is the
effective-size minimum: two-view samples within one second are not independent). Human answers the geometry measures
apart: golden 0 (old 2; old calibration 3); felix 12-23 2 (old 2), both over tracklets 33067/33068, which one camera
shows as two people at once.
Golden reconcile re-admission refuses 1 of the 10 owner-confirmed links (old measurement: 10): person 13, tracklet 727
(camera 0 alone, box 122 px) against camera 2, median 5.99 units over exactly 5 s, in the region where the calibration
of cameras 0 and 2 is weak (another person there measures median 1.97 units, 28% beyond 4, where pairs elsewhere
measure about 0.3). Felix 12-23 reconcile re-admission (no owner confirmation there): 16 two-view refusals -> 3
(old calibration 18 -> 3), each one camera pair over 5-13 s (medians 5.3-12 units; in one, another camera pair measures
2.1). Calibration quality per region is not yet part of the noise model (open: a regional residual of
the camera pair, from content-keyed one-body samples).
Not yet decided by the measurement: the proposers' "tracked twice" feature (`propose.pair_features`: root distance
<= `LINK_TWICE_M`) and the re-identification negatives (`reid_train`: root distance > `APART_M`) still compare roots;
they rank and sample, they do not decide whether a link is admitted.
Everything here is keyed by CONTENT (5a; 2026-11-30, replacing per-identity positions, summaries, torso rows and
look-up tables that an edit attempt could alias): the memo by each instant's member detections (content key, bad_pose
encoded; on disk), the torso-only memo of the checks (memory, bounded), and the positions of a GROUP of tracklets by a
hash of its usable detections, their bad_pose bits and `det_epoch()` (registry `geometry.positions`, bounded by rows).
A group is read in one locked read, so its key and its value come from one state. `positions(identity)` keeps the
group's content key per identity (registry `geometry.identity_key`, an identity cache stamped before the read: valid
while the identity is not in `changed_since`), so an unchanged identity's positions are found without reading all its
detections again; never inside an attempt (the group is read there). The checks compute from the State
as it is, inside an attempt or not, from the memos alone (`measure`, 6.1, over the groups' common
span). The ray cache: the grouping run's (per detection id, memory) is dropped when `det_epoch()` moves; the web
server's (`RayCache` with a directory, 2026-12-07) keeps every computed ray on disk in `cache/positions/rays_*.npz`
(shards like the memo's) stamped with its detection's content key, and uses an entry only while that key is the
detection's current one, checked at every read (`get`, and `ensure`/`rays_of` for the grouping evidence a reconcile
builds; inside an attempt too). A shard also carries the cameras' digest (`cams_key`) and each ray's detection id and
camera: a shard of other cameras, or a ray whose detection is now of another camera, is not taken. A closed Geometry's
cache writes nothing more (a thread still holding it after a calibration change cannot leave old-camera rays), and the
memo folder's fingerprint deletes the shards with the memo's. Stored rays are read during the warm-up, not under the
State's lock. Unreadable shards (torn, an earlier layout) are removed. A stored ray is the value computing it again
gives. On felix 12-22 it took the measurement of Person 4 against a neighbour from 20 s to 3.7 s. `Geometry.measure`
results are also remembered by content (`geometry.measure`: both groups' `_read` keys, their spans, `cal_key`,
`MEASURE_VERSION`), so a pair tried again (a committer's next round, a re-check) is not measured again.
Positions are assembled from the memo through `Geometry._sane`: a joint not finite in every coordinate, or more than
`POSITION_MAX_OUTSIDE_M` (100 m) outside the room, is not measured (NaN). Applied on read, so no memo row (shard, seed)
can bring such a value into a position, a check or an export, and the memo needs no new fingerprint (measured
2026-12-02: no such joint on golden or felix 12-23). `Cam.project` / `Cam.normalized` judge their redistortion check
with `np.hypot` (`data_engine.geometry._within`): a point far outside a camera's calibrated field of view maps to
coordinates beyond 1e160, which a norm by squares overflowed (a RuntimeWarning; the point was and is not projectable).

## 7. Proposers  (`de2/propose.py`)

Pure functions over the state; they never write. `attach(tracklet)` -> identities whose projected 3D pose the
tracklet's detections match, with score and number of instants compared. `links(identity)` -> identities that
could be the same object at another time: not overlapping while seen apart, no human `different`, reachable
(speed), ranked by motion and appearance (vectors imported from the old workspace where they exist), each with
a probability. `auto_attach(tracklets)` commits an attach through `add_machine_edges` (rule `attach`) only when
the best candidate is unique and above `config.ATTACH_*`; used after a cut on the `detached` tracklets.
No other machine joins in this milestone.
Kept (5a): the proposers' index (registry `propose.index`: per identity span, clear count, first / last measured
position, appearance rows and pooled mean - one mean per look for a person with looks, 13.4) - every row ONE function
of the identity's content (`_Index._read`; the pooled sum is every usable vector of the identity in row order, in
float64; a pair's pooled similarity is the best over the two identities' looks), brought up to date from
`changed_since(index epoch)` (everything after a reload / detection change), so an updated index equals one built from
scratch (2026-11-30: the first build had counted a tracklet again for each member without vectors before it). An update
costs what changed: the vectors' grouping by tracklet (int64 like the ids looked up in it - an int32 table was cast
whole on every lookup, 3 ms each, most of a cold start: felix 600 s -> 45 s) is read again only when
`tracklet_epoch()` moved, and whether a
vector is usable is read for the rows of the identities read. With float16 vectors (the dense ranking copies; no
component above 1) every pooled sum of fewer than 2**29 vectors is exact in float64 whatever the order, so a changed
identity's sum is the kept one plus the vectors it gained minus those it lost - bit for bit the sum of all of them
(enforced against a rebuild); other vectors are summed whole. The appearance descriptors next to a gap (one function of
an identity's content and a window) are an identity cache (registry `propose.descriptors`, stamped with the epoch the
index rows describe).
`links_cached` (registry `propose.links`): a list stamped at epoch e is used while the identity, every identity the
ranking examined, and no identity changed since whose new pair would now rank before the last listed one (or at all
when the list is short) - a pair's features depend on its two rows only, so the rule misses nothing; it replaces "dirty
only if a listed candidate was touched", which could not see someone else becoming a better candidate. The check
computes the features of the changed rows alone (`pair_features(rows=...)`: the full computation's per-row arithmetic,
O(changed) not O(identities)); every feature is bit for bit the full one's - the similarity to a pooled mean too: it is
`propose.pooled_similarity` (einsum, one per-row loop), never a BLAS product, whose float32 value for a row depended on
how many rows were in it (also between two epochs of the full ranking) - so the comparison is exact. `attach_cached` (registry
`propose.attach`): valid while none of the identities it measured (and the tracklet's own) changed and no changed
identity is alive during the tracklet's span; an entry that is not valid is brought up to date - when the tracklet's
own identity did not change - by measuring only the candidates that changed or are new (a candidate's result is a
function of the tracklet, its identity and that candidate's detections; the kept results of the others are used - the
entry keeps those that matched, the deps name every candidate measured), else measured whole. The questions' engine keeps what these gave per epoch and uses an older entry only
when they confirm it is still exact (else it is stale: pages say `pending`, the background refill asks again). A page
that takes the kept value either way (prompt/next, the progress figure while the refill runs) does not ask for the
confirmation - the value is the same; confirming is the refill's, once per entry and epoch (2026-11-30: pages had
re-checked every person's entries on every call after a commit, and rebuilt the lone tracklets' best attach for each
reference; `_attach_best` is now kept per epoch and per state of the attach entries, `IdentityCache.gen`). A value
returned with "settled" (a Person page's candidates, `done.of_identity`'s `pending`) is settled only when it was computed
entirely inside one settled epoch: the epoch and what it depends on are read as exact BEFORE it is computed and the
epoch is the same after (a refill finishing, or a commit, during the computation leaves it pending). The proposers'
index is never brought up to date inside an edit attempt (`Registry.strict` raises). The refill
asks first for the links of the people changed since the last settled state (a Person page computes its person's at
once when they are not known yet), then every lone tracklet's attach, then every person's links.

## 8. Questions  (`de2/questions.py`)

Generated on demand from the state; nothing is rebuilt in bulk. Four shapes:

| shape | asks | answer -> operations |
|---|---|---|
| `conflict` | a statement just given contradicts an earlier one (or the geometry): which is wrong? | retract one; or "this tracklet holds two" -> a `cut` question; or `force` |
| `same` | a reference (an identity) and up to 8 candidates (identities or unattached tracklets): which show the same object? in / out / unsure per candidate; any image can be flagged | `say_same`, `say_different`, `reject` |
| `cut` | a strip of one tracklet's detections in time order: where does a different object start? | `cut` (several), `say_same` for "all one" |
| `object` | is this a person? (an unattached tracklet) | `reject(not_object)` or "yes" (recorded in `asked`) |

`next_question(user)` returns the open question with the highest leverage =
(clear detections expected to be settled by the answer) / (expected seconds for that shape); conflicts first.
`asked` remembers answered / unsure / skipped by anchor detections, so "unsure" survives every state change.
`answer(question, answer, user)` validates, performs the operations, runs `auto_attach` on what was detached,
and returns the outcomes plus a human-readable summary of what changed (as an i18n key + values).

## 9. Web  (`de2/web/`), port 8610

FastAPI + static vanilla JS, no build step. Pages: recordings; People (a lane per identity over time, largest first; the
first tab and where a recording opens: the main workflow is there, the owner 2026-12-08); Suggested (the machine's
questions, one layout for all four shapes; the second tab, `/r/<recording>/suggested`, the earlier `/work` redirecting
to it); Person (its tracks and tracklets with
crops; direct edits: join with another person, "not this person" on a tracklet or image, cut here, not a
person, bad pose); Log (the evidence log with undo = retract). Every answer and edit shows what it changed.
Crops come from the shared video through the old package's `data_engine.render` / `data_engine.video`.
Every user-visible string, including errors, is an i18n key with English and Spanish text; the server returns
`{code, values}` for errors, never English prose. Sign-in (owner, 2026-12-03: "the same auth system as gymview") is
GymView's: Google or a one-time code e-mailed through Resend, admitting only addresses with an account, in
`C:\data_engine_data\_next\app.sqlite3`. Roles: admin (only the addresses in the private `signin.toml`), manager (every
recording; gives recordings to labelers) and labeler (only the recording given to them, or none); one labeler per
recording. The admin adds and removes manager and labeler accounts on the Users page. Detail: `de2/web/auth.py`.

**Viewing as someone (owner, 2026-12-08: "a mode for admins only where i can impersonate a user to see what they see
... i should be able to exit the impersonation, but otherwise everything else will look to me as it would for that
user").** The admin's session carries "viewing as <account>"; the one resolution of a request's user (`Auth.resolve`)
returns the account viewed as the effective user, so every page and route behaves for that person without knowing
about the mode. Read-only: every call that is not a read is refused at the gate, except those that store nothing
(previews, images, hints, error reports, sign-out); nothing is recorded under the person or the admin. Admins only,
judged on the real user at every request; it ends at Exit, sign-out, or when the person can no longer sign in. The
rules, the person's table and the system's: [web README](../src/de2/web/README.md#viewing-as-someone-admins).

**The labelers' guide (owner, 2026-12-07: "I will retire the labeling guides md server. Instead put the new guide on
data engine now").** A Guide page for every signed-in role shows the guide in the interface's language, rendered by the
server from Markdown to safe HTML (`de2/web/guide.py`). Its source is `docs/labeler_guide/` (owned by the guide
writer); the server reads `<data root>/_guide/` at each request, which `guide-publish` fills, so a corrected guide
needs no release. How it is used: [web README](../src/de2/web/README.md#pages), [operations](operations.md#the-labelers-guide).

**Errors are told truthfully (2026-11-30, `static/report.js`, `errors.py`).** The owner was told twice "Something went
wrong on the server" after Done when the server had saved the answer and the PAGE had failed (the Suggested page showed any
browser-side exception as `error.internal`). Now every failure says which of three it is: a refusal or crash of the
server (its code's sentence; a crash during a commit: "your answer was NOT saved"), the server not reached ("it is not
known whether your answer was saved: reload and look at Recent answers"), or the page's own code (`error.page`, never
"the server"). After an answer that was saved, a failure to show what comes next says so: "Your answer was saved. The
page could not show what comes next ... Reload" (`error.page_after_save`), with a Reload button, in place of the prompt
(the Suggested page's draw), or at the top of the page (a change-bus listener, an uncaught error). Suggested never shows an endless
"getting ready" when the server refuses `prompt/next`. Browser-side errors are reported (window `error` /
`unhandledrejection` and the caught ones above): `POST /api/client-error` (every signed-in role; at most 16 KB; 30 per
user and minute on the server, 5 per minute and 20 per page load on the page; only `where`, `message`, `stack`,
`route`, `recording`, `prompt`, `saved` are kept, clipped; no cookie or header is written) appends them to
`<data root>/_logs/errors.log` with the marker `CLIENT`, beside the server's own unhandled errors.

**Time spent (owner, 2026-12-08: "instrument user activity so that as an admin i can see how much time a labeler has
spent on a project ... check if there are any blind spots"; built on branch `build-time-spent`, `de2/web/timespent.py`,
`static/presence.js`).** A project is a recording. Before, only answers were recorded per person (the statement log and
the `asked` rows, in the recording's state); nothing a person read or looked at was, and sessions keep no last-seen. The
finding, with the measurement on the five mock labelers, is
`initiatives/labeler-onboarding/designs/time-spent.md`.
- *Definition (one function, `timespent.active_seconds`).* A person's moments in a recording are their answers, undos,
  skips / not sure (`evidence` with `source='human'`, `asked` rows) and the page's activity signal. Active time = the
  sum of the pauses between consecutive moments shorter than `config.ACTIVITY_IDLE_S` (5 min); a longer pause counts
  nothing. Two tabs or devices are one list. Server clock only. Computed on every read from the stored events, so it is
  never a counter that drifts (26 ms for the real data root's three recordings, 2026-12-08).
- *Across a reset (19.5).* A reset replaces the recording's state, and with it the answers the definition reads. It
  first copies those rows into the recording (`resets/<id>.events.json`); the table adds them (`timespent.with_kept`),
  so a person's time and answer counts are the same after a reset as before it.
- *The signal.* `POST /api/presence {recording, page, ago_ms}`, at most once per 30 s per tab, only on the person's own
  input (key, pointer down or move, wheel, scroll, a field or slider) and only while the tab is visible; an open tab
  nobody uses, polling and prefetch send nothing. Appended to `user_activity` in `app.sqlite3` (person's e-mail,
  recording or '' outside one, page kind, time), never under a recording's lock; at most one row per person and
  recording every `config.ACTIVITY_COALESCE_S` (10 s): about 120 rows per hour of work, at most 360 (188 bytes a row
with its index: about 45 MB per full-time labeler-year; one write 3 ms, measured 2026-12-08). Nothing in dev
  mode, nothing for a signed-out page, nothing while an admin views as a user (`timespent.viewing_as`, the one hook for
  the view-as mode).
- *Admin only.* `GET /api/time-spent?tz=` and a section on the Users page: per person per recording the active time,
  per day, first and last activity, answers / undone / skipped, and how much of the time answers alone show; a day with
  answers and no signal says "answers only, undercounts" (every day before the signal existed). Labelers see nothing.

| Person's state | Signal | Counted |
|---|---|---|
| Using a visible tab of the recording | ≤ 1 per 30 s | yes, pauses < 5 min |
| Tab visible, untouched (reading without touching, away) | none | the pause, only if the next moment comes within 5 min |
| Tab hidden or minimised | none | as above |
| Two tabs / two devices in use | one per tab, coalesced to ≤ 1 per 10 s | once (one list) |
| Signed out, session expired | refused (401), dropped | no |
| Offline | lost, never retried | no |
| An admin viewing as a user | not recorded | no, for nobody |
| Recordings list, Users, Guide or Help outside a recording | recorded with no recording | in its own row, never added to a recording |

| Copy | Commit / undo | Retry rolled back | Detection change | Restart | Another tab or process | Account removed |
|---|---|---|---|---|---|---|
| `user_activity` rows | not touched (answers are read where they are) | not touched | not touched | kept (sqlite) | appended, coalesced by the stored last row | kept under the e-mail |
| The time table | computed on read from both | a rolled-back answer has no row | answers keep their moment | nothing kept | read afresh | the person's row stays, without a role |

## 10. CLI  (`python -m de2 ...`)

`python -m de2 --help` lists them: `new` / `pipeline` (a new recording), `status`, `verify`, `warm`,
`serve [--port P]`, `user add NAME --role R`, the admin operations (reconcile, recalibrate, publish drafts, recovery,
re-id, embed, dm-migrate, align-confirm), `gpu-stage` (only under gpuq), `group` (from a pipeline's inputs) and
`backup` (19.4), `pristine` and `reset` (19.5), `guide-publish` (the labelers' guide into `<data root>/_guide`, section 9). Old engine workspaces are no longer imported (owner, 2026-12-02: "no more imports").

## 11. What is planned

Planned and parked work is tracked in the Roadmap table of the root [README](../README.md#roadmap), not here.

## 12. Edit tools (owner's decisions of 2026-11-27; replaces sections 8 and 9 wherever they differ)

Why: the edit surfaces grew by rounds of fixes (Suggested shapes, conflict panel, split picker, Person buttons, People
join), each with its own option set, routes and undo. There are three things a person can change, so there are
three tools, and one server path per action. Nothing here may be solved by a special case in one page.

### 12.1 What a person can say

* **Detection verdict** (any image, anywhere, always the same set): `not_object` (not a person), `mixed` (two
  people in one pose), `bad_pose` (right person, keypoints wrong: no rays, box and identity kept), `unusable`
  (NEW flag 16: the image is too blurry / small / hidden to judge - still a person, so NEVER a training negative;
  out of identities, never used as evidence, reference image or appearance, and left out of publication
  altogether), and `fine` (clears an earlier verdict). The latest verdict on a detection wins.
* **Not sure** is not a verdict: it is about the decision, not the detection. Nothing is recorded as evidence; it
  is remembered (`asked`): set aside for that user until it comes back by rule, and listed until settled (12.4.1).
* **Tracklet, intrinsic**: it changes person at these detections (`cut`, several allowed); it is not a person
  (`not_object` for the tracklet); it is one person all the way.
* **Membership**: ONE relation between two sides, each of which the person saw as ONE object:
  "these tracklets ARE this person" / "these tracklets ARE NOT this person" / "these two people are one" / "are
  not one". Never a bag of pairs. "Someone else" on a single image is a membership statement about its tracklet.
* **Identity**: rename.

Every membership statement stores WHAT THE PERSON SAW: per side the detection ids that were on the screen
(`seen`), the objects they stood for then (tracklet ids, identity id) and the state version. The statement takes
effect on whole tracklets, but its warrant is the seen detections: after a later cut it stays with the pieces
that contain seen detections; a piece without one carries no human statement - and neither does a tracklet where
every detection it saw is flagged out by a verdict (12.12). The server never substitutes
representative detections the person did not see, and refuses an edit whose seen detections no longer lie in
the objects named (the page is stale: reload).

### 12.2 Later answer wins, after a preview - there are no held statements

`State.preview(edit)` computes, without changing anything, what the edit would do: identities merged / split,
detections changing identity (count), machine links cut or re-activated, and what stands against it. Then
`State.commit(edit, accept)` applies it as ONE atomic answer (all of it or nothing; one answer id; one undo).

| What stands against the new statement | Preview shows | Commit |
|---|---|---|
| nothing | the effect | applied |
| machine links only | what splits off or joins | machine links cut (min cut) / a machine `different` gives way |
| ONE earlier human statement about the same two objects | a warning with that statement, who, when, the images it saw. If the two statements saw DIFFERENT detections of one tracklet: "both may be right: the tracklet changes person between them", with the split offered first | with `accept`, the earlier statement is SUPERSEDED whole (status `superseded`, `superseded_by`); it stays in the log and comes back when the answer is undone |
| SEVERAL earlier human statements that only together contradict it (a chain: A=B, B!=C, now A=C) | the chain: its tracklets and links, each link a statement | BLOCKS until the person names which link gives way (or splits a tracklet of the chain); that choice is part of the same answer |
| measured geometry (seen apart, two poses of one camera) | a warning with an instant where both are visible | with `accept`: same anyway (a button clicked on purpose, never Enter: 14.5) |

Consequences: the status `conflict`, `retry`, the automatic retries of held statements and the stand-alone
conflict question are REMOVED. A statement is `applied`, `noop`, `superseded` or `retracted`. Undo of an answer
restores everything the answer caused: statements it superseded come back, machine links it cut come back, cuts
re-join. A prompt raised BECAUSE OF a statement (12.4 `cause`) is answered against that statement: a reply that
contradicts it supersedes it - the person is never asked to arbitrate between a question and its own follow-up.
Guards: the preview always states the size of the effect; a multi-target edit that overrides earlier answers
lists them and needs an explicit accept; the same pair flipped twice is flagged for a second opinion; an
override of ANOTHER person's statement is listed for review (`State.overrides()`).
Machine rules never override a human statement; a machine proposal a human statement forbids is dropped
silently. Re-attachment after a detach or cut is suggested per GROUP that left together (tracklets that leave
together keep the links they have among themselves) and never merges two existing identities as a side effect.

### 12.3 One edit path  (`de2/edits.py`; routes `POST /api/r/{ds}/edit/preview`, `/edit/commit`, `/edit/undo`)

The catalogue of actions per level (12.1), validation, translation to State operations, the follow-up
(suggested assignment of what was detached or cut off: the machine commits only where `propose.decisive` holds,
otherwise the suggestion is returned for the person to confirm or change inline), and the plain-language result.
Every page and prompt calls it; the routes it replaces (`work/answer`'s per-shape handlers, `work/split`,
`work/move-out`, `say-same`, `say-different`, `cut`, `reject`, `retract`, `retry`, `rename`) are deleted once
ported. A test enumerates that every context offers the full action set of the level and that each action has
exactly one server implementation.

### 12.4 Prompts instead of question shapes  (`de2/questions.py`)

A prompt is `{id, sentence (i18n key + values), tool, targets, subject, remains, focus, cause}` (`subject` / `remains`:
what it asks about and the question still open, 12.7): the machine opening the right
tool on the right objects. Kinds: compare an identity with candidates (the identity tool's "same person as…"
with a reference and candidates, each in / out / not sure); look at a tracklet that may change person (tracklet
tool focused on the split, zoomed at the suggested place); is this a person (tracklet tool); a reconcile item
(later). Leverage ordering, the `asked` memory for not sure / skip, and keeping one reference until it is built
stay as they are. `asked` rows are per ANSWER (never overwritten in place by a repeat). A prompt ends when its question
is settled in the state (12.7, rule 1); an answer given inside it records nothing in `asked` (since 2026-11-29: the
prompt is only the answer's `context.prompt`).

### 12.4.1 Set-aside questions  (`de2/aside.py`, `static/tools/aside.js`; owner's go-ahead 2026-12-03)

"Not sure" and skip stay what they were, rows in the per-user `asked` memory and never evidence. What they mean is
derived from those rows and the state by ONE module, `aside.py` (one snapshot per State epoch and number of rows). The
queue reads it through `questions.Engine._set_aside_keys` / `_excluded_pairs`, the pages through `aside.items`, and
`done` through `aside.set_aside_pairs` / `cant_tell_pairs`.
* **An item** is the latest row of one user for one question:
  * a pair (`same.pair`), mapped through its detections to the people they are in now, keyed `people:<a>,<b>`;
  * a prompt (`object` / `change` / `purity`), keyed by the prompt's key;
  * a note (`edit.unsure`: "not sure" in the edit bar with no prompt open), keyed by the selected detections.

  A compare prompt's own key row (`same:`) sets nothing aside: its pairs do (prompt_unsure and prompt_skip write a
  pair row for every candidate).
* **Settled items are not items.** That is a pair whose people are one now, that a person said are not the same, or
  one of whose people is gone; a prompt `questions._current` settles; a note that a later statement of a person
  touched, or that its author dismissed.
* **A skip comes back** when the user's queue has nothing else: `_prompt_options` asks a second time with skips let
  through and marks those prompts `returned: aside.back_skipped`.
* **A "not sure" comes back** when a person's answer after it changed what was judged. For a pair that is the
  candidate: the side `evidence.judged` names, recorded since this release (prompt_unsure and prompt_skip store the
  reference first, the edit tools' Compare cards the card first). Rows from before fall back to the smaller person
  now. For a prompt it is its tracklets. "Changed" is `State.people_changes`: a `same` link made, or a link withdrawn,
  by a statement of a person still in force. A plain "not the same as someone else" is not a change. Measured on
  felix 12-23 (2026-12-03, its 55 rows, side `b` as the candidate): 6 of the 32 still-open pairs would have come back,
  each once, after their candidate was changed. The rule "any statement touching the candidate" brought 25 of 43 back,
  half within 9 minutes. A prompt that came back carries `returned {code, values}`, and Suggested says it ("Asked again:
  …").
* **The Person page lists** what is still open under the check it keeps open: pairs under Complete, purity and
  change prompts under Pure, is-this-a-person prompts and notes on their own lines. It is the user's own with whose
  and when; others' are one folded line for a labeller and shown for a manager. Each item has **Look again**, which
  opens the Suggested page's review run at that item. A note has Show (its tracklets in the viewer) and Remove note.
* **The Suggested page's review run** (`/suggested?aside=1`, of one person with `&person=N`; from Look again, from the head's "Set aside
  by you: N", or from the end of a person run that set something aside) goes through the user's items in the list's
  order: what came back first, then what two or more people were not sure about, then the most clear images at stake.
  Each is shown with `prompt/show?review=1`, which returns the server's `now`, and its status is asked with
  `since=now`. Only what the user sets aside during the review closes it ("Still not sure" and Skip write new rows and
  move on); a real answer settles it as always. The run ends, said in a line, back where it started. Every prompt
  says when this user set it aside before (`set_aside`, from `aside.set_aside_by`, whatever the rows were stored
  under).
* **"Can't tell"** is a manager's, offered on a pair two or more people were not sure about (`POST prompt/cant-tell`,
  refused otherwise). It takes the pair out of everybody's queue (also user None, so the progress counts it decided),
  and "What is left" lists the pair under Possible matches with that note (`complete.cant_tell`), not as a match to
  decide. The identities set's production
  notes list such pairs among the exported identities. It is not evidence and joins nothing: the two stay apart.
  `POST prompt/reopen` takes it back.
* States and events (per user): open → "not sure" → set aside; open → skip → skipped; any → a real answer by anyone
  → settled (leaves the list); set aside → a person's answer changes the candidate → back in the queue (marked);
  skipped → nothing else left → back (marked); back or opened → "not sure" again → set aside, with the return rule
  counting from the new row; settled → its answer undone → what the latest row says; a change prompt formed again
  under a new id after a cut → a new question (offered again).

### 12.5 The three tools in the page  (`static/tools/detection.js`, `tracklet.js`, `identity.js`)

* One component per level, used by every page; pages only compose them. The tracklet tool is always
  multi-select. A TRACK is a container, not an edit unit: an identity is shown as its few tracks (time-contiguous
  stretches), each expandable into its tracklets per camera; selecting a track selects its tracklets.
* Decision support, the same in all three. ALWAYS VISIBLE: the images at the user's size, camera and time on
  each, the object's name, the preview line of what the pending edit will do. ONE KEY AWAY: skeleton (K),
  room view (C), magnifier (L), earlier / later along the tracklet (, .), enlarge, the whole tracklet over time.
  FOLDED AWAY, opened on demand: earlier statements about this object, the chain, the machine's reasons and
  scores, ids (admin). Nothing in the folded part is needed for the common decision.
* One set of hotkeys for all tools, shown on the buttons and in a "?" sheet that lists only the keys that work where
  the person is now; every action reachable by keyboard (one key map, `static/tools/keys.js`, its decisions in
  `keyroute.js`: 12.7, rule 4). A key whose action is unavailable says why in place, never nothing.
* A first-time labeler (possibly Spanish only) must be able to work from the prompt sentence and the buttons.

#### 12.5.1 The Person page's camera rows and floor view (2026-12-07; `de2/sight.py`, `static/tools/sight.js`)

Owner's request (2026-12-07): under the Tracks row of the person's timeline, one row per camera saying, at each instant
of the person's span, whether that camera saw the person, could not have (outside its view, a wall included; never a
passing occlusion by another person or a movable object), or could have and did not; a slider over the rows, and below
them a small floor plan of the site with the cameras, the person's place at the slider's time and a line from each
camera that sees them. Built:

* **The four states, per camera and instant** (`sight.codes`; the person's instants are the State's 10 Hz instants from
  its first to its last detection). *Seen*: one of the person's detections at that instant is in this camera. Else, from
  the person's 3D position (the identity's `Positions`: measured at an instant two or more cameras saw them; between
  measurements the nearest measured position within `SIGHT_NEAREST_S`): *outside its view* when the body (hips, the
  floor under them, or `SIGHT_HEAD_M` above the hips) projects outside the camera's frame, or the place lies beyond the
  camera's far range at that bearing; otherwise *in view, not seen*. *Unknown* when there is no position (a
  single-camera stretch, or no calibration) - never guessed. People and equipment that pass in front of the camera are
  not walls: the far range is where the camera's view of the floor stops for good, not where it is blocked now.
* **The wall model is measured, not drawn** (`sight.build`, `far_range`; thresholds in `config.py` with their
  measurement). For each camera, the floor point under the ankles of its kept detections (both ankle peaks >=
  `JOINT_PEAK`, the mean ankle ray down to the floor, inside the room's footprint, which drops mirror images); per
  `SIGHT_BIN_DEG` bearing bin the `SIGHT_RANGE_QUANTILE` distance is how far the camera sees the floor, plus
  `SIGHT_RANGE_MARGIN_M`; a bin with fewer than `SIGHT_BIN_MIN_POINTS` points sees nothing. Measured on felix 12-22 (the
  40 largest people, 354k triangulated instants): the camera's own sightings of them fall beyond its far range 0.1-0.6%
  of the time per camera at q = 0.995 (felix-4: 1.0%; q = 0.98: up to 4%; using only clear detections was worse). It needs no
  site map: the site's walls show up as where every camera's people stop. The floor plan's shading is the same points,
  counted per `SIGHT_FLOOR_CELL_M` cell (where people stand in this recording).
* **One model per recording's content** (5a): content-keyed by the cameras' `cal_key`, the digest of the detection
  columns it reads (cam, kept, gen, store, frame, idx; memoized per `det_epoch`), the dataset's frame sizes, the
  thresholds and `sight.VERSION`; registry content cache `sight.model` (bound 2), computed under its own lock, never the
  State's (~1.7 s on felix 12-22). Memory only - nothing on disk, so nothing to outlive its inputs. A person's reply is
  computed per request from the model and the identity's positions (themselves content-keyed); its `key` digests the
  model key and the person's instants, detections per camera and positions, and a page that already holds that key gets
  `{same: true}` (`GET edit/sight?identity=&have=`).
* **The page** (`tools/sight.js`, composed by `identity.js`): the rows are drawn on a canvas under the Tracks row on the
  same time axis; a range slider (one instant per arrow key, Shift 1 s, Page 10 s) and a pointer press or drag on any row
  move one cursor across all rows; the floor plan (north up) moves its dot and lines with it in the next animation
  frame, without asking the server. Hovering a row or a camera shows that camera's view region. A hollow dot means the
  nearest measured position, no dot means no position. The page asks again after every commit or undo (the identity
  tool's refresh) and keeps the slider's time; an answer to an older request is dropped. The labeler reaches the route.
* Known limits: the floor plan is this recording's floor (no site registry: another recording of the same site draws
  its own), and a camera row is unknown wherever the person was seen by one camera only.

#### 12.5.3 The Person page's 3D row (2026-12-08; `de2/quality.py`, `static/tools/sight.js`)

Owner's decision (2026-12-08, on initiatives/labeler-onboarding/designs/pose-quality-lane.md: "I like your design and
recommendations, you can build it"): a row on the existing timeline saying, per instant, how well the person's cameras
agree, from the export's own triangulation; one more camera-row state, "doesn't match", naming the tracklet; a measurement
over time, never a total, share or verdict. Thresholds and their measurement: `config.py` `QUALITY_*` and the design
document's "Measured before building, 2026-12-08". Built (server):

* **Per member row and camera** (`Geometry._quality_rows`): from the same gathering (`_views_of`) and triangulator with
  de2's gates (`_solve`) as the positions the export publishes - one implementation, so the page and the export cannot
  drift (a test holds that the cameras it counts are the positions' `n_views`): the joints the triangulator used, the
  usable joints (>= `JOINT_PEAK`, with a ray; a bad_pose member gives none), and the leave-one-out distance (the joints
  triangulated without the camera, projected into it; the median pixel distance over its usable joints, at least
  `QUALITY_MIN_JOINTS`, over its box height; only where 2+ other cameras are present).
* **Classified per person** (`quality.classify`): a cell mismatches where >= 2 other cameras were used and its distance
  is > `QUALITY_LOO_INSTANT` or the triangulator used < `QUALITY_EXCLUDED_SHARE` of its usable joints. It **needs action**
  when its tracklet in this person is a suspect (median distance > `QUALITY_LOO_TRACKLET` over >=
  `QUALITY_MIN_INSTANTS` measured instants, or excluded at >= `QUALITY_EXCLUDED_TRACKLET_SHARE` of its judged cells):
  "a camera doesn't match", named. Every other mismatch is "not used here (the others agree)": the export already
  leaves that camera out; shown faintly, never listed, never selects anything. The 3D row's kind per instant: *one
  camera only* (<= 1 camera has a member); *a camera doesn't match*; *the cameras don't meet* (2+ cameras, no 3D);
  *only 2 cameras* (2 cameras used and another camera has the person's place in view without seeing them: sight's "in
  view, not seen"; owner's decision 2: shown only then - unchecked on a two-camera scene such as felix); otherwise *the
  cameras agree*. Interpolated export instants are not on the page: it shows what is measured.
* **Stretches**: an action stretch is a run of one suspect tracklet's action cells, gaps up to `QUALITY_BRIDGE` bridged
  (listed under "What is left" on the Person page, with camera, tracklet and times); a too-few-views stretch is a run
  of "only 2 cameras" or "one camera only".
* **Copies and events** (the system table: [src/de2/README.md](../src/de2/README.md#derived-state-and-caches)). The per-row
  values are a memo keyed by the row of member content keys, like the positions memo, on disk beside it in shards of
  their own format (`quality<QUALITY_MEMO_FORMAT>_*.npz`; another calibration or gate empties the folder, another
  format removes the shards; checked, written whole and renamed, not written by a closed owner). A person's classified
  result is a content cache (`quality.person`) keyed by the members, their bad_pose bits, each member's tracklet, the
  cameras' digest, the thresholds and `quality.VERSION`. An edit recomputes only the rows whose members changed; a
  split or a move that keeps the members recomputes no row, only the classification.
* **Waiting.** `GET edit/quality?identity=&have=` answers at once: ready (with a `key`; `have=` that key -> `same`), or
  `computing` with done/total while one background thread per person computes it (`quality.prepare`: started when the
  Person page's person data is read, and by the route; no State lock held while computing - the lock only for the
  member read, ~4 ms on a 3,000-instant person -; yields to answers between blocks; on the activity board). Measured on
  the practice clip (CPU): 0.5-1.4 ms per instant cold (a 3,000-instant person 1.6-3.8 s), a verdict on 48 detections
  recomputes 48 rows in 0.1 s, warm 3 ms.

Built (page; `static/tools/sight.js` draws, `qrow.js` holds the rules, `viewer.js` the filter, `identity.js` wires,
`pages/person.js` lists; `tests_de2/test_quality_page.py`):

* **One timeline, three groups, a legend under each kind of row.** The "3D" row sits between the Tracks row and
  the camera rows, on their time scale:
  green *the cameras agree*, pale yellow *only 2 cameras*, magenta *one camera doesn't match*, red hatched *the cameras
  don't meet: no 3D*, thin grey *one camera only: no 3D* (magenta, not the design's orange: orange is already the
  camera rows' "in view, not seen"). A camera row adds *seen, doesn't match* (magenta, full height) and, faint, *seen,
  not used here*; hovering names the tracklet. The Tracks row, the 3D row and the camera rows are three groups with space between
  them. The 3D row's five kinds are explained right under it (shown and hidden with the row); the camera rows' legend,
  under them, holds the camera states, with the two the 3D row adds. The row's label and
  tooltip say: it shows how well the cameras agree, not whether the person is right. The green label is "the cameras
  agree", not the design's "3 or more": by decision 2 two cameras without a missed third are green too.
* **Waiting is said.** Until the reply is ready the row says "Working out the 3D row… k of n moments" (read again every
  1.5 s); after a change the old row is drawn faded and the camera rows drop its states until the new one arrives -
  never an old row shown as current, never an unexplained blank. No geometry: no row (the camera rows already say why).
* **A click on a stretch that is not green** (on green it only moves the slider): the slider to its start (not a
  slider move of the person's: the filter does not turn into "this moment"), the tracklet list filtered to its span
  with a line saying what is there; *a camera doesn't match* also selects that camera's tracklet (revealed, the edit
  bar ready for it); *only 2 cameras* / *one camera only* offer "What might be missing here?": the gap panel on that
  stretch (not one of the gaps: its head names the kind and times, previous / next go to the gaps before and after it,
  `gaps.js around`). There the panel also lists **other people's tracklets measured at the person's place**
  (`GET edit/gap ... &held=1`, `looks.held_candidates`): sizeable people's tracklets in a camera where this person has
  nothing then (the gap rule's clash) that `Geometry.measure` - the State's check - finds consistent with the person in
  a camera pair and never apart, best residual first. Each card shows the tracklet in the stretch and the holder at
  other moments; "Take it from <holder>: this is <name>" is the edit bar's `belongs` (not the holder as the card shows
  them, and this person), previewed by preview.js with what it changes and what it opposes, then committed.
* **"What is left"** on the Person page lists "Where a camera doesn't match": one line per camera (the timeline's
  order), its action stretches as small buttons with their times, in time order (the tracklet in the tooltip; a click
  is the same as on the row; one already opened is marked while the page is open). Never a share or total, nothing on the People page, not part of
  `de2.done`: the publish acknowledgement is unchanged (the design's option to count it there is left to the owner).
* **The time filter** of the tracklet list (`viewer.js`), one explicit state: off | an instant (follows the slider) |
  a span. A chip says it while on ("Tracklets at the slider's time (1:39) · 6 of 81 · Show all ✕", or "Nothing left in 0:44–1:04"), with
  the stretch's line and action. While off, the list's header offers it where it acts: "Only the tracklets at
  the slider's time (1:39)" (the list is far below the slider, so both texts name the slider; kept current as it moves); while on, the chip in the same place ends it. A selected tracklet outside it
  stays listed and marked ("selected, outside this moment"; the chip counts them): a selection is never dropped
  silently. States (`qrow.js nextFilter`, tested):

  | event \ state | off | instant | span |
  |---|---|---|---|
  | slider moved (by the person) | nothing filtered | follows (redrawn once the slider rests 120 ms) | becomes the instant |
  | "Only the tracklets at the slider's time (<time>)" (list header) | -> instant | not shown | not shown |
  | chip "Show all ✕" | - | -> off | -> off |
  | a stretch clicked (row or "What is left") | -> span, slider to its start | -> span | -> the new span |
  | "Look at these first" opened or stepped | stays off | -> off, "Showing all (to review the suspects)" | same |
  | a selected tracklet outside it | - | listed, marked | listed, marked |
  | commit / undo / change bus | - | kept, re-counted ("No tracklet at 1:39 now") | kept ("Nothing left in …") |
  | gap panel opened (on a gap or a stretch) | unchanged | unchanged | unchanged |
  | navigate away and back | off (page state is not kept) | off | off |
* **Prepared before it is opened:** when the row arrives the strips of the first mismatching tracklets are made
  (`V.hintStrips`, scope `quality`), as for "Look at these first". No key: the free letters near the slider are taken
  (`I` is "More"); the toggle and the chip are buttons.

### 12.6 What the two imported recordings hold

golden @refix and felix 12-23 were imported from the retired engine (19.3); nothing is imported any more. Their
state holds an old human answer only where it mapped onto 12.1 exactly: a detection verdict on detections
that exist; a cut inside one tracklet; a membership statement whose two sides were each ONE object on the old
screen, whose shown images are known from the old task payload, and which no other imported statement
contradicts (directly or through a chain) - of a contradicted pair of answers both are dropped. Everything else
was dropped and counted in the import report (`import/report.json`, `import/dropped.json`). No hints were kept.
The old machine grouping is their machine links (rules `import:assoc`, `import:link`).

### 12.7 Edit flows: when a prompt ends, one pending edit, one split session, one key map, results beside the work (built 2026-11-29)

Owner's decision (2026-11-29) after nine reports of the old flows (a purity prompt lost when another tracklet was
fixed; a result bar covering the edit bar; a zoom that jumped the page and killed the keys; a dialog opened over a
change prompt; a flagged-image banner that outlived its edit; ...). Modules: `tools/keys.js` (new), `tools/session.js`
(new; replaces `split.js`'s split view), `tools/tracksplit.js` (the track split, moved), `tools/answers.js` (new),
`tools/followup.js` (new; the card that was in kit's result bar), `tools/registry.js` (new); rewritten
`editbar.js`, `someone.js`, `detection.js` (no listener of its own), `kit.js` (no result bar), `pages/work.js`,
`person.js`; `crop.js` lost its key listener. Server: `questions.prompt_status` / `GET prompt/status`,
`State.undo_preview` / `GET edit/undo-preview`, `edits.recent` / `GET edit/recent`; `edits._flagged_inside` and the
request field `flagged` are gone.

**Rule 1 - a prompt ends when its question is settled, never because something was committed.** Every commit made
while a prompt is open (from any tool, key or popup of the page: `kit.commit` adds `prompt`) stores it as the answer's
`context.prompt` (log, undo) and marks nothing. After every commit and undo the page asks `GET prompt/status?id=`:
settled -> the next prompt (after the follow-up card of the last answer, when one is still open: "This question is
settled. Next question (Enter)"); not settled -> the same prompt, refreshed in place from the state (only its open
part: the candidates still undecided, the suspects not yet answered), selection, folds, scroll and an open split
session kept. An undo whose answer was given in another prompt brings that prompt back when it is open again. The
condition per kind (`questions._current`) and the "nothing (more) wrong here" answer each kind offers:

| kind | settled when | "nothing (more) wrong" answer (what it records) |
|---|---|---|
| compare (also fall-off, suspicion two_looks / moves_and_looks_alike) | no candidate left undecided: each is in the reference now, or a person's "not the same" is in force, or this user said not sure / skipped the pair; a fall-off / suspicion also when the machine withdrew it (its cause undone) | Same / Not the same / Not sure per card (belong / not_belong / asked); "None of the others is <name>" (Shift+X) marks every unmarked card Not the same |
| change | a person answered it ON THE TRACKLET with the suspected point in view (below), or nothing is left on one side of the point, or the point is gone / the tracklet is cut exactly there / it is in no person, or "one person all the way" is in force on it | "One person all the way" (Y, or 5 in the split): `one_object` |
| person | no longer a lone sizeable tracklet (joined, cut, not a person), or a person's `fine` verdict is in force on at least half of the images the prompt shows, or "one person all the way" is in force on it | "Yes, a person" (Y): `fine` on the images shown |
| purity | no suspect left that is still in the person and not vouched for (an active human `same` link from it to another tracklet of the person), or the suspects left the person together | "They are all <name>" (Y): `belong` (all_this) |
| looks | every change it showed is answered (a `looks` answer within LOOKS_SAID_TOL holds for the person), or the person no longer splits there (13.4.1) | "Yes, changed clothes" (Y) / "No, same clothes" (X): identity action `looks`; per look "Someone else": "Not this person" on that look |

**What settles a change prompt (2026-11-30, replaces "a painted stretch does not end it").** A change prompt asks about
ONE suspected point `at` in one tracklet. It is settled by a person's statement ON THAT TRACKLET made with the point in
view - the statement's detections (what it stores as what the person saw, or what it covers) lie on both sides of `at`
(frames before and from `at`): a cut (`seen` + `at`), "one person all the way" (`seen`), a membership statement (each
side of one is ONE object; its sides' `seen`), a range verdict (its covered detections: one painted stretch, whatever
verdict) or "not a person" on the tracklet (`seen`). Whichever the person chose, they looked at the point and said what
is there. Plain verdicts on listed images never count (they are about images, not the tracklet), nor does a statement
whose detections lie on one side only, or on another tracklet. It is also settled when the question lost its
substance: every detection on one side of `at` is out of every identity (flagged), so there is no before and after left.
What the split session stores: a painted split's cut and memberships carry every image the session loaded (the strip
around `at` - a change prompt opens it zoomed there - the parts' thumbnails, the tracklet's first and last image); a
painted stretch is one range verdict (`seen` = its two ends, covered = the stretch); "one person" carries the loaded
images. The owner's answer of 2026-11-30 (golden @refix, answer 763 on `change:103439,125851,103517`: the first 15 images
"two people in one pose", the rest kept: ONE range verdict over 0..14, the point at 8) settles it both ways. Undo
restores the state, so the same rule re-opens the prompt. A cut that did not answer it (its detections on one side of
the point) re-forms it on the part that still holds the point - a new id, the same question; the part is a descendant of
the asked tracklet through `cut:<parent>` origins. Review of the other kinds by the same principle: a person prompt now
also ends with "one person all the way" said of its tracklet; a compare's lone-tracklet candidate said "not the same"
is no longer offered again (the attach path skipped the check that `_undecided` makes); a purity prompt stays about the
person the page shows (`people`), so a suspect that went to another person never turns it into a question about that
person. Old `answered` asked rows (the old rule wrote one whenever an answer carried a prompt id) are ignored: such a
prompt comes back while its condition holds (golden: `purity:217090`, "answered" by an edit of another tracklet, is
open again); `answered` / `undone` rows are no longer written; not sure / skipped rows keep their meaning (per user).

**An open prompt always shows what it asks (2026-11-30).** Every prompt carries `subject` ({identity, tracklets,
candidates, at}: the tracklet holding the suspected point, the suspects still open, the candidates still undecided)
and `remains` (the question still open, i18n), formed by the server from the state; `prompt/status` of an open prompt
always returns both (tested per kind after a paint, a cut elsewhere, a move of one of several suspects, one candidate
of several decided), and a prompt whose subject cannot be named is settled. The page takes its highlight from the
prompt, never from a selection or a split session, which a commit clears: the lost highlight of the owner's report was
the change prompt's refresh running INSIDE the commit (kit.commit awaits the change bus) while the confirming split
session was still the pending edit, so it did not re-open it, and the bar's `done()` then closed the session and cleared
the selection. Now the viewer has a `subject` ring (`.trk-row.subject`, "asked about") no commit takes away, and each
prompt view's `subject()` re-applies it - after the status check and again after the edit bar's commit has finished
(`onCommitted`); for a change prompt it re-opens the split session on the subject (unless one is open there or still
committing). After a commit that leaves the prompt open, the answer bar (and, while the subject is selected, its edit
bar) says "Saved: <the answer>. Still open: <remains>", the sentence is the server's, and a line above the buttons says
what they are about. A page whose server predates `subject` falls back to the prompt's targets.

**Rule 2 - one in-progress intention, one holder.** Outside the stored State a page holds exactly one pending edit per
edit bar (plus view state: selection, folds, zoom). "Someone else" on an image starts a pending edit in the viewer that
holds its tracklet (not this person; a split session with a mark there when the tracklet is long) and nothing is
remembered after the commit (the page-wide flagged list and the server's "still inside" banner are gone). A new
intention on the same tracklet joins the pending edit; on another target, while the pending edit holds content (a
touched split session, a "not this person" with a destination chosen), the bar asks inline: "You have <the unsaved
edit>. Discarding it starts: <the new one>." - Enter keep it, D discard it. A pending edit lives only while its holder
is on the page: the leave guard (`kit.guardLeave`) of a split session or edit bar whose element is no longer on the page
is silent (as `registry.sessionFor` and the key map already treat it), and the person's viewer that "someone else"
opens in a dialog asks before closing over an unsaved edit (`modal`'s `dirty`, and its own Close button) and discards
that edit on close (`bar.discard`). Before 2026-12-03 a session removed without `close()` - a dialog closed, a host
redrawn - kept asking "leave and lose it?" on every navigation until a reload.

**An act that replaces the prompt asks the same question (2026-12-07).** Found while testing the labelers' guide:
Skip (button or N) and the clicked "Not sure" posted `prompt/skip` / `prompt/unsure` and loaded the next prompt at
once, never consulting the edit bar, so a started split vanished without a word (key 4 was safe only because the
session's digits take it); the session's guard was read only by navigation and `beforeunload`. Now Suggested has ONE gate
(`work.js` `replacing`) for every act of the person that replaces the prompt shown: Skip, Not sure / Still not sure,
Next question, and the prompt an undo brings back. While a viewer's edit bar holds an unsaved edit (`bar.unsaved()`),
that bar asks the one unsaved-edit question with the act as what discarding starts (`bar.ask`: "You have <it>.
Discarding it starts: <skipping this question>." Enter keep · D discard); the act runs only after Discard, through
the gate again; nothing is posted before. A prompt settled by a change made elsewhere while an edit is held does not
move on: it shows "Next question", which goes through the gate. Kept, an undo's prompt is not shown (it comes back
in the queue by the usual rule). A compare's card marks (Same / Not the same / Not sure, kept on the page until Done)
are an unsaved edit of the same kind: Not sure and Skip set the whole prompt aside on the server, so before this the
marks were lost without a word while the answer bar claimed the acts were about "the N unmarked cards" (counting every
card). A holder of the gate is anything with `unsaved()` and `ask(act)`: every viewer's edit bar, and the compare view
itself (`view.unsaved` / `view.ask`: the same question inside the sticky answer bar, as an edit bar's sits in its sticky dock, and while it
is open the bar shows only it, so no button of the bar reads as its answer; Enter / Esc keep · D discard, scope
question); Discard drops the marks, then the act runs through the gate again. The marks also guard leaving the page
(`kit.guardLeave`). While Done's commit runs they are being saved, not held (its own settle moves on), and a commit
that went through clears them; a refused or failed one keeps them. With marks, the answer bar says Not sure and Skip
are about the whole question and ask about the marks first; without marks nothing changed.

**A pending edit follows the State (2026-12-07).** The owner's report: on People, a "same person" preview showed a
conflict; the person split the offending tracklet in that person's Closer viewer, and the bar still showed the conflict
that was gone. Every holder of a pending edit (the edit bar, the People page's bar, the identity tool, the split
session, the track split) kept its preview until its own selection changed, and the page noticed no change made by
another person or a machine job. Now one event reaches every copy on a page, the change bus, after an answer or undo
here and after a change seen elsewhere (`GET epoch`, every 5 s while the page is in view), in two phases: the page's
parts re-read, then the floating holders follow (`kit.afterChanged`). A holder's targets are looked up in the fresh
read (those gone leave the selection, said), its preview is asked again (a preview is valid for one request at one
State version, `kit.stateVersion`), the person's choices are kept; a split session on a changed tracklet offers Reload,
a track split on a changed track closes, an edit being saved is left alone. **Being saved is a state of the bar**
(`editbar.js` render): from the click until the save ends the bar keeps the selection's size and the sentence being
saved and says "Your answer is being saved"; it derives nothing from the selection (the page has re-read by then and
what moved has left it), asks the server nothing, and its actions, ✕ and Esc do nothing. A pending edit on the
selection with nothing selected is not a state: nothing is drawn or asked for it. The People page keeps open Closer viewers
across its redraw. ([web README](../src/de2/web/README.md#when-the-recording-changes).)

**Rule 3 - one split session per tracklet, one implementation** (`session.js`, opened by `editbar.openSession` from
every entry path: Split… (3), a change prompt (a normal viewer + bar, nothing moved out of it), "split it first", the
done box, "someone else" on a long tracklet, an image verdict whose neighbours look the same). Never a dialog over a
task (a page with no host of the person at all, the Log, opens the person's viewer in a dialog). The session always
has parts (one whole part whose person is not said, to begin with; see "no pre-chosen label" below); every image verdict on an image of its tracklet - key, menu,
enlarged image, badge - goes into it: on a person part a stretch around the image (the image at once; the neighbours
check's stretch, as far as they look the same, when it answers; over NEIGH_PRESELECT_MAX offered as "Paint all N"); the
same verdict on a painted stretch takes it back, another repaints it, Fine takes it back. "Someone else" is a mark (from
that image on: a new label B, unanswered; the person parts of the same
person up to the next change take B; a verdict stretch among them stays painted, positionally in B's part). The first
image shows "tracklet starts here". One confirm = ONE answer (cuts where the person changes, who each part is, a range
verdict per painted stretch), one undo, the prompt context like any commit. One row: the strip is one row that scrolls
sideways (12 images spread over what it shows, at least 12 slots), so zooming never changes its height. A fold ("N
between") never hides fewer than `config.STRIP_FOLD_MIN` images - `GET edit/strip?folds=1` returns a smaller gap whole,
and the session's marks and the place a prompt points at (`keep`) are always among the images. That place (`zoomAt`)
is ringed and labelled "Asked about here", in the middle of the strip when the session opens; it is a pointer for the
eye, never a mark, a paint or part of the answer.

No pre-chosen label (owner, 2026-12-08). Only what the person asserted is a human statement, so no label of the session
starts with a choice: every part starts unanswered, and `choose()` (the chooser's pick, the suggestion's button) is the
one place a label gets one; a suggestion clicked while that label's chooser is open closes the chooser. Each label shows
the server's suggestion (`GET edit/split-parts`: stays / person / unknown, with its why) as a one-click "Suggested: ..."
choice, never applied by itself; the server's "stays" for a part other than the first is shown like any other. With a
cut, the preview is not asked for, the confirm button is off and says why, and Enter says the same, until every part's
person is said. Anything that changes the session (a cut, a paint, a choice) takes back what Enter would confirm at once,
before the new preview is drawn. A single whole part with no cut still serves verdict paints and "one person all the
way". Every entry path opens the same session and so starts the same way: Split... and a change prompt (one unanswered
part, no cut), "split it first" and the done box (likewise), "someone else" on a long tracklet (two unanswered parts,
each with its suggestion), an image verdict whose neighbours look the same (a verdict stretch, no cut: Enter works). The
whole-track split (`tracksplit.js`) follows the same rule: who it is from the moment on starts unanswered; until the
person picks (a person, a new one, or "I don't know yet") no preview is asked, the confirm button says why, and Enter
(the edit bar's, reading the view's `commitNow` / `why`) says it too. It has no per-part suggestion of its own: the
chooser it opens lists the suggested people first.

**Rule 4 - one key map** (`keys.js`): one keydown listener at document level; the tools register layers; the "?"
sheet is drawn from them. Routing by the image under the pointer and by the open tool, never by focus. Scope order:
unsaved-edit question > person chooser > image under the pointer > chain view > split session > edit bar > prompt >
viewer > page > global. The decision is `tools/keyroute.js` (no DOM; `tests_de2/test_keys_route.py` runs it under node).
Rules as built (2026-11-30, after the owner's "Pressing Enter for done doesn't work on a work page", twice: the Suggested
page's prompt layer handed the open view only digits and letters, never Enter, and every Enter binding gave up when a
button had the focus - after a mouse click the clicked button keeps the focus, so Enter pressed it again):
* **Enter / Space and the focus.** A control (button, link, summary, checkbox) the person reached BY KEYBOARD (Tab /
  Shift+Tab, or a tool's own arrow keys: `kit.focusByKeyboard`) is pressed by the browser, as everywhere on the web: no
  scope sees the key. A control that has the focus because it was clicked, or because a redraw or a closing dialog put
  the focus back (`kit.keyboardFocused` is false; keepPlace carries keyboard focus over a redraw), does NOT capture
  Enter / Space: the scopes get the key as if nothing had the focus, and the control is not pressed again even when no
  scope takes the key. No binding tests the focus itself.
* **A focused slider steps itself** (2026-12-07, the Person page's camera rows): the arrow, Home / End and Page keys on
  a focused `input[type=range]` or `[role=slider]` are native, whatever put the focus there - no scope sees them (the
  viewer's ArrowLeft / ArrowRight layer took them before). Other keys route as usual. Like a menu or a text field, the
  slider may listen for keydown on itself (never the document), only for keys the key map leaves to it: the Person
  page's slider steps 1 s with Shift and 10 s with Page keys (`test_one_key_map_and_one_split_session`).
* **A layer's keys are what works now.** A binding may have `on()` (whether it applies here at all) and a layer's keys
  may be a function (Suggested: ONE prompt layer - settled: Enter = Next question; otherwise the open view's own keys, Enter
  = its primary answer, then Not sure and Skip; a compare's digits are the cards there are). The "?" sheet lists the
  live layers' applicable bindings and leaves out a key that a higher scope's live binding takes.
* **An unavailable action explains itself.** `why(e)` returns the sentence its button's state shows (Done: nothing
  marked yet / the preview still coming / a link to pick first / the preview refused / being saved; a split session:
  no marks - say "one person all the way" (5) / a part without a person; the edit bar: where to first / the preview
  coming or refused; purity Y: no suspect selected; a disabled "Do it": its own text); keys.js shows it as one line
  next to the binding's `at()` element. Enter never confirms a previous preview's request while a new one is coming.
Final table:

| keys | where | does |
|---|---|---|
| F P M B U O | image under the pointer / enlarged / focused | fine · not a person · two people · bad pose · unusable · someone else (into the split session of its tracklet when one is open) |
| V · , . (Shift ±10) | image | its menu · step along its tracklet |
| K C L | anywhere | skeleton · room view · magnifier |
| 1-8, 9, 0, +, Esc | person chooser | a card · a new person · I don't know yet · more · cancel |
| Enter / D | unsaved-edit question | keep it / discard it |
| 1-9, Shift+P/M/U, P/M/U over a part, 5, Enter, Esc | split session | paint A, B… (all digits are the session's while it is open) · verdict paints · paint that part · one person all the way (no marks) · confirm · cancel (asks when touched) |
| 1 2 3 4, Enter, Esc | edit bar (a selection) | not this person · not a person · split · not sure (in a prompt) · do it · cancel the pending edit, then clear the selection |
| Y | prompt | its "nothing (more) wrong" answer; on a compare card: Same |
| X, Q, Shift+X, 1-8, Enter | compare prompt | not the same · not sure (this card) · none of the others · choose a card · Done |
| 2 | person prompt (no selection) | not a person |
| 4 (Q outside a compare) · N | prompt | not sure (the whole prompt) · skip |
| ↑ ↓ ← → Space A W E T I | viewer under the pointer | move · fold / unfold (also one-line rows) · select · all · track · lane · over time · more |
| J R | Person page | same person as… · rename |
| S / Shift+S, G, Shift+G, Esc | a chain view (12.8) | next / previous link · open / close it · this one is wrong · back one level |
| Z (Ctrl+Z is routed as Z) | where Recent answers is on the page | undo the newest answer; anywhere else it says where answers are undone (listed in the sheet only where it undoes) |
| ? | anywhere | this sheet |

The X / N collision is resolved: X is "not the same" everywhere (compare card = identity `apart`); the identity
catalogue's "not sure" moved from N to Q; N is Skip only. The same keys do the same on Suggested and Person.

**Rule 5 - results never cover the work.** "Recent answers" (`answers.js`): a column on the right (15rem; folds to a
strip, folded by default under 1100 px; on a narrow screen opened it overlays), the last 8 answers of this person on
this recording, newest first, one sentence each (the commit's result; from another tab what its statements said), Undo
beside each; Z undoes the newest still in force. Z works only where this panel is on the page, for the recording in
view (2026-12-07: before, Ctrl+Z ran the binding directly past the key map, and Help, Users, Recordings and Admin kept
the recording of the last page opened, so Z there undid an answer the person could not see, and on the Guide Ctrl+Z
asked `/api/r/null/edit/undo`). Now the router sets the recording in view from the address for every page (null on
pages with none, and on the Guide), no page sets it; Ctrl+Z goes through the same routing as Z (`keyroute.routed`);
the one Z binding (`answers.js`) says where answers are undone wherever the panel is not on the page; the key map is
loaded on every page by the shell. For each answer in force the panel asks `GET edit/undo-preview`
(`State.undo_preview`: the undo's steps, rolled back): "Cannot be undone now: <why>" (a later answer was given in reply
to it, a part it cut changed again, ...) with the button disabled, or what else it brings back. Skip / not sure are
noted there without Undo. The follow-up "Where do these go?" is in the flow of the page, under the edit it belongs to
(the viewer's top, the People page above its list).

**Rule 6 - a redraw never moves what the person is looking at** (2026-11-30, after the owner's "when I use a detection
hotkey on an image in a tracklet with a horizontal scroller, it kicks me back to the leftmost slider position"; an
earlier report of the same family, "expand in the splitter shifts the scroll", had been fixed for that one place). Any
redraw - caused by the person's own action or a state refresh (a detection key, the aids K C L, expand / collapse, a
commit, an undo, a prompt-status refresh, the Recent answers panel repainting) - keeps every scroller's position,
vertical and horizontal, and the keyboard cursor on the same detection; when the image looked at is gone, its nearest
surviving neighbour takes its place.
* WHY the strips jumped: every strip is drawn as a NEW element (`session.js makeStrip` fills its box with a new `<ol>`
  on each draw; the viewer's "Over time" strip is the same element taken out and put back by `viewer.render`'s `fill`,
  and an element taken out of the page loses its scroll offset; previews re-render their chain strips the same way).
  A detection key commits, the change bus re-reads the person, the viewer redraws, the strip came back at 0.
* ONE mechanism, in the one redraw helper `kit.fill(node, ...)`: before replacing the children it notes every scroller
  in the part - an element marked `data-scroll="<what it shows>"` (`session:<tracklet>`, `look:<tracklet>`,
  `track-lane:<camera>`, `ring:<tracklet>`, `recent`) - with its offsets and the images in view (`data-slot`, else
  `data-det`; whole images first: one cut by the edge may change size), and afterwards scrolls the scroller with the same
  key so that the first of those images still there is where it was (images arriving late or changing size - a room
  view - are placed again as they load and at a few moments up to 3 s, until the person scrolls it themselves). None
  left: the nearest surviving neighbour along the tracklet (a slot's key is `<tracklet>:<index>`), else the old
  offsets. A scroller a redraw removed for a moment (a "thinking..." line before the new preview) gets its place back
  when a redraw within 5 s draws it again. A scroller that stays while its content is taken away - the edit box showing
  "thinking..." while a choice inside it is previewed again - cannot be scrolled, so the browser puts it at its start:
  its place waits (`PLACE_WAIT_MS`, 2 minutes: a large preview takes a while) and is given back when content it can
  scroll arrives. The focus: the focused control inside the part, by the image or row it
  belongs to, is focused again with `preventScroll`, keyboard focus staying keyboard focus and click focus staying click
  focus (rule 4: it never makes a control capture Enter / Space). The aids K C L change how every image is drawn
  without a redraw: they run inside `kit.keepView` (the window's place by `notePlace` / `restorePlace` plus every
  scroller, again while the images arrive; the window by the image under the pointer when there is one). The window's
  own place on change-bus redraws stays `kit.keepPlace`'s.
* The scrollers the pages create (and what redrew them): the split session's strip `.ss-strip` (`session:` - its own
  draw on every paint / mark / zoom, and the viewer's redraw after a commit); the "Over time" strip and the chain view's
  tracklet strip `.ss-strip` (`look:` - the viewer's redraw after a commit, the preview's redraw on every pick); the
  track split's camera lanes `.ts-thumbs`; the Suggested page's neighbour strip of a person prompt `.ring-strip`; the Recent
  answers panel `.recent` (vertical); the edit box `.dock` (`dock`, vertical - the edit bar's and the People page's:
  pinned to the bottom of the window, so never taller than the window, because the window's own scrolling moves the
  page behind a pinned box and cannot bring the rest of it into view; what does not fit scrolls inside it. A box that
  lies in the page - a split, "not this person" - has no limit: the window scrolls it); the window (vertical;
  `keepPlace`). On a long page the window has "Back to top" (`tools/totop.js`, one for the app): a button floating at
  the top centre of the page's column while the person scrolls UP, more than 1.5 window heights from the top; it stays
  4 s after the scrolling stops (longer while the pointer or the keyboard is on it) and goes away on scrolling down.
  Only the person's own scrolling counts (wheel, finger, scrollbar): a redraw moving the window does not, and neither
  does scrolling with the keyboard (rule 4: only `keys.js` listens for keys; Home goes to the top). Not scrollers: `.tl-crops` / `.filmstrip`
  (clipped, `overflow: hidden`). `tests_de2/test_scroll_rule.py` keeps it so: every CSS class that scrolls is created
  with `data-scroll`, and no page or tool replaces children of a part of the page except through `fill`.
* Measured in a browser on golden @refix (scratch copy; `tests_de2/test_scroll_browser.py`, on demand): before, a
  verdict key (B) in the "Over time" strip scrolled to the right sent it back to the start; after, the image looked at
  stays at the same pixel for B F K C L, in the split session for K C L P M U B F (P opening another stretch: the
  nearest neighbour took the place), in the Suggested page's neighbour strip (`suggested?det=`) for B F K C, and in the track
  split's lanes when the moment moves (▶, ◀◀ 1 s) and for K; the page did not move under the image looked at (the aids:
  `keepView` keeps the image under the pointer in place, `.img-cell.hot`), the Recent panel kept its scroll through a
  repaint, and an Unassigned box stays in place when it expands or folds.

**One-line folds.** While a pre-selection is shown (purity, look-alikes), or a change prompt's subject, every other
track, lane and tracklet row is one line of 28 px (time range, camera, count, a fold icon) until unfolded by click or →.
Two or more such rows in a row are ONE line ("26 other tracklets", their time range and count; ▸ lists them, a click
selects them all), so the rows between the top of a lane and the subject never stand between the question and what it
asks about. An unfolded row folds back the same way (its ▾, or ←), closing what it had open; selected, subject and
suggested rows are always shown whole.

State table (what the person sees; every pending edit lives in one edit bar):

| state \ event | select / Space | image verdict key | someone else | starts here / paint | confirm (Enter) | cancel (Esc) | undo (Z) | skip / not sure | navigate away | another prompt arrives | Stale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no pending edit | selection; bar shows actions | neighbours check: stretch -> split session opens with it painted; none -> committed at once | short tracklet: "not this person" pending; long: split session with the mark | - | - | clears selection | newest answer undone; its prompt back if open again | recorded, next prompt | leaves | not shown until this one is settled / skipped | - |
| pending selection edit (not this person / not a person) | the edit follows the selection (joins) | image of another tracklet: committed at once (or a session asks first when the pending holds a destination) | same tracklet: joins; another: asked keep / discard | - | preview -> commit | edit dropped (asked first if a destination is chosen) | as above, pending kept; an undo that brings another prompt back asks keep / discard first when a destination is chosen | with a destination chosen: asked keep / discard, posted only after Discard; without: recorded, next prompt | asked "leave and lose it?" when it holds content | - | the preview says the page is stale; nothing saved |
| split session open | another selection: asked keep / discard (untouched: just closes) | image of its tracklet: painted in the session; other tracklet: as "no pending edit" (a new session there asks first) | its tracklet: a mark | parts repainted, preview redrawn | one answer | asked "discard?" when touched | as above, session kept; an undo that brings another prompt back asks keep / discard first when touched | touched: asked keep / discard (Skip, Not sure by click, Next question), posted only after Discard; untouched: recorded, next prompt | asked | - | "This tracklet changed since …" + Read it again (marks kept if the tracklet is the same) |
| chooser open | - | acts on the image | as above | - | (pick first) | chooser closed | as above | as above | as above | - | - |
| preview shown | edit follows selection | as above | as above | redrawn | commit | dropped | as above | as above | as above | - | refused in place |
| committing | (waits) | (queued in the session) | - | - | - | - | - | - | - | - | refused, kept |
| follow-up open | as no pending edit | as no pending edit | as no pending edit | - | "Do it" per group | per group "Change" closes | its answer undone: the card goes | prompt settled: "Next question" waits for it | the card goes with the page (the groups stay unassigned, the machine and later prompts take them) | - | the card says the server's refusal |
| prompt settled | - | - | - | - | Enter = next question (asks keep / discard first while an edit bar or a compare's card marks hold an unsaved edit) | - | re-opens it when its condition holds again | - | - | the next one is shown (not while an unsaved edit is held: "Next question" waits) | - |
| prompt still open | refreshed in place after every commit / undo | | | | | | | | | | |

The flipped-answer note ("gone back and forth N times") and its counting rule are unchanged. A split session's paints
are one answer, so in the owner's R9 flow (two people on an image, then fine, then a not-a-person stretch, all inside
one session) no answer of that person supersedes another and the note does not appear; before, each of those keys
outside a session committed its own answer and the later ones superseded the earlier.

### 12.8 The chain view: every link judgeable, every tracklet inspectable (built 2026-11-30)

Owner's report: the chain showed a small thumbnail per tracklet, no keypoints, no enlarging, no way to see the tracklet,
so a link could not be judged. A chain (12.2) asks the person which earlier answer is wrong, so the view now shows, per
LINK, what it was based on and, per TRACKLET, more than one image. Modules: `tools/chainview.js` (new: the view),
`tools/chainlayout.js` (its DOM-free decisions: row layout, `chainKeep`, `stepLink`, `whoGivesWay`, `escLevel`,
`pairCaption`), `preview.js` (calls it); server: `edits._against` adds per link `basis` and per tracklet `strip`.

* **Overview**: the one-row diagram as before (long chains collapsed); clicking a tracklet opens its strip. Under it
  **every link on one compact line** (however long the chain): the two tracklets (camera, time), who said what and when
  (or "the machine: <rule in words> · strong / medium / weak link"), and the link's OWN choice: "This one is wrong" on a
  person's answer (the only decision, as before: `give_way`), "gives way by default" / "stays" on a machine link. A
  blocking (all-human) chain says plainly that one earlier answer of a person has to give way, and names who gave them.
  The links marked wrong are the pending edit's (`memo.picks`) and enter every request at ONE place, `preview.asked`
  (preview and commit alike, with the take-out of 14.5): a tool never writes `give_way` itself
  (`tests_de2/test_pending_choices_sent.py`).
* **A link's evidence** (opened by its line or G; collapsed by default; images load only then, after one batch render
  `POST crops`): a person's statement - who, when, where it was given (`origin`: a "same person?" compare, a purity /
  change / person prompt, a split, the edit tools, an imported answer with its old task type), and the images that
  person SAW, per side ("What X saw: these images… are / are not the same person as these"; those lying in the link's
  two tracklets first and ringed); seen detections that can no longer be shown are counted by cause (retired,
  replaced by a newer observation since the statement - `State.replaced_since` -, gone), and when none is left the
  link says so in words. The edit's own link shows what is on the screen now (the request's seen). A machine link:
  the rule in words, its strength (the score never reaches the page, not even an admin's), the rule's anchor pair with
  a caption (the same moment from two cameras; two cameras / one camera a little apart; last seen - first seen for the
  joins across time), the grouping's measurements where it kept them (`grouping/links.json`: the merging links of the
  first grouping; else "the rule's measurements were not kept for this link"), and the same for every other machine
  link between the same two tracklets.
* **A tracklet in context**: "Show this tracklet" opens, inside the chain, the read-only strip of the viewer's "Over time"
  (`session.lookStrip`, 12 spread images with camera and time, zoomable, the same fold rule); a part the answer itself cuts off shows its
  parent with a line saying which part. "Find it in the list" where an open viewer of the page lists it
  (`registry.viewerHolding` over the hosts every viewer registers): the viewer reveals and scrolls to it, the pending
  edit, its preview and the chain's state stay (the edit bar no longer re-fetches a preview when the same selection is
  told again), and a "Back to your unsaved answer (Esc)" button at the bottom of the window returns to the chain. On a
  page where no viewer lists it (a compare card about other people) the in-chain strip is the context. "Split this
  tracklet instead" is a link, on every page: it opens the page of the person who holds the tracklet in a NEW window
  (`/r/{dataset}/people/{id}?split=<tracklet>&at=<a detection of the node>`; the node's `strip.identity` names the
  person), where the Person page opens the split session on that tracklet, placed at it, and drops the query. The
  answer being worked on stays as it is in the first window. (Before, the button started the split in the same edit
  bar: over an unsaved answer that asks "keep or discard?" at the head of the box - out of view in a tall box, so
  nothing seemed to happen - and going on would have thrown the answer away.) A tracklet that left the person
  meanwhile: the page says so.
* **The diagram's tracklet images** are plain images inside the node buttons (`kit.thumbImg(det, '', {pose: true})`:
  no nested controls) with the detection's skeleton drawn over them (`crop.poseOver`, the same layer as `<de-crop>`'s:
  K switches it, it fades while the pointer is over the person). The people view's "Look at these first" images
  (viewer.js `lookFirst`) use the same option.
* **Images in the chain are for looking** (`imageCell(det, size, {look: true})`): skeleton K, room view C, magnifier L,
  enlarge, , . work; no corner menu, no badge x, and the verdict keys F P M B U O and V say "for looking: save or
  cancel this answer first" (also in the enlarged image) instead of acting. Decision: a verdict there would be a second
  intention while an edit is pending; 12.7 allows one pending edit, and a verdict on a chain image would change the very
  chain being decided (an image put out of identities can dissolve a link) under the person's open choice. Such images
  are never counted as what an edit saw (no `data-row`; the viewer's rest skips them).
* **Keys** (keys.js scope `chain`, after `image`, before `session` and `bar`): S / Shift+S next / previous link (stops
  at the ends), G open / close the link in focus, Shift+G "this one is wrong" on it, Esc back one level - from the list
  back to the chain, else the last strip opened, else the open link in focus, else every open link; when nothing is
  open Esc goes on to the split session / edit bar (cancel). S and G are used by no other scope; digits and Enter stay
  the session's and the bar's.

### 12.9 Statements that say the same thing are one link (built 2026-11-30)

Owner's report (golden @refix, answer 905, joining Person 2048 to Person 4): the preview showed a chain; he marked link
3 ("ian said different") wrong; a SECOND box appeared, identical but for the time of link 3, and he had to pick the same
link again. Cause: two imported answers (evidence 101 and 341, byte-identical sides) said the same thing; the State
resolves one contradiction at a time, so after 101 gave way 341 was a second one. Decision (orchestrator): statements
that say the same thing about the same things are ONE link.

* **Equivalence** (`State._footprint`, `_equivalents`). A statement gives way WHOLE, so two statements are interchangeable
  only when giving one way without the other would leave the identical contradiction: they put the same edges between
  the same tracklets, as the state stands NOW (edges follow their anchors through cuts). The footprint of a statement
  is what its active human edges assert: the unordered tracklet pairs of its `different` edges, and the groups of
  tracklets its `same` edges join (a star over {A, B, C} centred on A and one centred on C say the same: either keeps
  the three together). Active human statements (applied / noop, this answer's own excluded) with equal non-empty
  footprints are equivalent, whoever said them and whatever images they saw. NOT equivalent: a statement that says the
  same AND more (not_belong({1, 4}, {2}) next to not_belong({1}, {2})): giving it way would also drop "4 is not 2",
  which the person did not judge, so it stays its own link and, if it still holds the contradiction, is asked about as
  a second conflict. "One person all the way" statements (no edges) spanning the point a cut is made at all say "no
  change here": they are one obstacle at that cut.
* **One link.** A chain link (and the lone-statement obstacle, the machine chain's human links) carries `equivalent`:
  every member with author and time, `evidence` the smallest id. The page draws one link: "ian said not the same · 2
  answers", each time (and author, when they differ) in the link's line; "What was it based on?" says "The same answer
  was given 2 times" and lists each one's origin, with its images when they differ from the first's.
* **Choosing it.** `give_way`, `accept` or the prompt's `cause` naming ANY member makes the whole set give way in the
  one commit: each is `superseded` by the new answer (the answer row's `result.superseded` lists them all, and
  `result.answer.gave_way` the sets: `[[101, 341]]`), each other author's statement is an `other_author` item and in
  `overrides()`. Undo restores all of them (undo_preview lists them in `restored`). The flip count follows the chain of
  `superseded_by` from any member, so a set giving way is ONE flip. A stale page that named one member still gets the
  set as it is at the commit (they are one claim). Imported `noop` statements count like applied ones: they have edges.
* **Asked again only for another contradiction.** When a choice leaves a genuinely different contradiction, the preview
  has two chains; the page numbers them in the order to answer ("Conflict 1 of 2 / 2 of 2"), folds the settled one to
  one line ("Settled by your choice: 3. ian said: not the same person is wrong", reopened by "Show it / change the
  choice"), and the later one says what differs ("Your choice in conflict 1 stays. This is another contradiction that
  is still left: tracklets not in the earlier conflict: ... Links not in the earlier conflict: 3."), tagging those
  tracklets and links "new here" (`chainlayout.conflictDiff`). The button says "Pick the answer that is wrong in
  conflict 2 of 2 first". A folded chain takes no keys (keys.js `when`): S / G act on the one still to answer. A chain
  with a chosen link is titled ✓, one still to answer ⛔. Checked in a browser on a scratch copy of golden with four
  statements made for it (A = B, B ≠ D, A = C, C ≠ D, then D joined to A): one chain first (Enter does nothing, "Pick the
  answer that is wrong first"); S S S + Shift+G marks its link 3; conflict 1 folds, conflict 2 appears with C's tracklet
  and links 1, 3 "new here" and Enter still does nothing; "Show it / change the choice" reopens conflict 1; taking link 3
  back leaves one chain again; choosing link 1 there and link 3 of conflict 2 by keys enables "Do it", and Enter commits
  ONE answer superseding exactly those two (`gave_way` [[A = B], [C ≠ D]]).
* **What the person reads afterwards.** The commit's notes: "It replaces 1 earlier answer that had been recorded 2 times
  (...)" (`edit.note.replaced_repeated`; `edit.note.replaced` when nothing was repeated), shown in Recent answers with
  the result; the commit reply carries `gave_way`. Undo and its preview count earlier ANSWERS back per set ("earlier
  answers in force again: 1").
* **How common** (read-only count, 2026-11-30, active human statements with edges): golden @refix 504 statements, 10
  sets of 2+ (25 statements: 8 `different`, 2 `same`; sizes 2 x8, 4, 5; 9 of 10 imported); felix 12-23 1,486
  statements, 72 sets (169 statements: 38 `different`, 34 `same`; sizes 2 x51, 3 x19, 4, 6; all imported); felix 12-22
  none (no human statements with edges). Pairs of statements that share a link but are NOT equivalent (one says more):
  golden 15, felix 12-23 532 - those can still make a second conflict over the same two tracklets; it is then marked
  as another answer ("new here").

### 12.10 The Unassigned people: boxes for selecting, the Person page for investigating (built 2026-11-30)

Owner's request: "Open" loaded the whole person view inside a small box (nearly unreadable); instead show a few more
representative images and let the person number link to the full Person page - keep the rapid multi-edit flow (adding
several boxes to another person) on Unassigned, and the heavy investigation / split on the person's own page. Also "show a
few more images per chip". As built (`tools/identity.js fragmentCard`, `pages/people.js`, `looks._images`,
`looks.more_images`, `GET edit/more-images`):

* **One image rule** (`looks._images`): one image per tracklet (the card's old rule, `_det_middle`: a clear view near its
  middle; spread evenly over the tracklets in time order when there are more than the slots), the slots left spread over
  time and cameras among the person's other detections (`questions._spread`, the thumbnails' rule without vectors), in
  time order, each with camera and time. The collapsed box shows `LOOK_FRAGMENT_IMAGES` = 4 at three quarters of the
  small image height (was: one per tracklet of the first 4, i.e. one image for most boxes, which have one tracklet).
  Compared side by side at 1400x900: 5 at half height kept ~10 boxes on a screen but were too small to tell who it is
  (the skeleton covers the person); 4 at three quarters show clothing and build, ~8 boxes on a screen. "More images"
  shows `LOOK_MORE_IMAGES` = 16 at the same height and says "16 of 340 images · from 12 of 40 tracklets · the rest on
  the person's page". A box of one tracklet with 3 detections shows those 3, also expanded.
* **Images load near the window, a few at a time** (`crop.js loadNear`, ONE loader for every `de-crop` and `thumbImg`
  of the tools): an image gets its `src` only within `LOAD_MARGIN` of the window, at most `LOAD_MAX` = 4 crops are on
  their way at once (the server decodes crops with few threads, and a burst slowed every other request), and an image
  that leaves the window before its turn waits again - one already on its way is cancelled (its `src` taken away) - so
  scrolling fast past boxes queues nothing. Measured on a scratch copy of golden, Unassigned, 1400x900 (before: native
  `loading=lazy`, 5 images per box; after: the loader, 4 per box):

  | | first screen complete | crop requests in the first 5 s | an edit preview while images load | requests started by a fast scroll past the page |
  |---|---|---|---|---|
  | before, cold crops | 6.8 s | 229 | 2.52 s | 312 |
  | before, warm | 1.0 s | 229 | 0.16 s | 312 |
  | after, cold crops | 2.7 s | 14 | 0.22 s | 48 (cancelled as they leave) |
  | after, warm | 0.8 s | 20 | 0.02 s | 90 (most land at once) |
* **More images ▸ / Fewer images ▾** expands the box IN ITS OWN GRID CELL (the grid aligns cells at the top: the other
  boxes keep their places, what is above does not move; boxes below the row move down). The expansion's images are for
  LOOKING (`imageCell(..., {look: 'tools.frag.look_only'})`: K C L, enlarge, , . through the one key map; the verdict
  keys and V say "These images are for looking ..." instead of acting). The box's own six images keep the full image
  tools as before. The control is a button: clicked, it never takes Enter / Space (12.7 rule 4); it stops the click from
  toggling the box's selection, so expanding never changes the multi-selection. Expanded boxes are remembered by the
  page (`view.looks`: which, and what they loaded): through the list's windowing (a page recycled into a spacer comes
  back expanded), a change of selection, and a commit (the list is read again, the expanded boxes stay expanded and
  read their images again).
* **The name links to the Person page in a NEW tab** (`target=_blank`): the pending selection, the scroll and the
  expanded boxes here survive looking closer. The codebase's convention for leaving a page with an unsaved edit is
  `kit.guardLeave` ("leave and lose it?" when the pending edit holds content, 12.7): the Unassigned bar now registers
  one when "These belong to…" has a chosen person; a bare selection is not asked about (as on every other page).
* **What the person saw** of a box (the `seen` of "These belong to…" and "Not a person"): its own images and, while
  expanded, its more images - they show that very person on the screen. "Not a person" names every tracklet, so it
  needs an image of every tracklet on the screen; if one is missing it says "use More images on their box (or open
  their page from the name) first" (before: "open them first", which the inline view never satisfied).
* **No inline viewer any more**: the box is no host (`someone.host`), so "Someone else" on one of its images, or an image
  verdict whose neighbours open a split session, opens that person's viewer in a dialog (the existing path for a page
  with no host of the person, 12.7 rule 3) - the full-width viewer, closed after the commit; the list behind it, its
  selection and expanded boxes stay. The gap panel of the Person page ("What might be missing here?") uses the same box, with the same ticks: "These are <name>" / "None of these is <name>" says it of every chosen box, one statement per box in ONE answer (previewed first for "These are"); each box's own buttons still answer for it alone.
* **Moving between the gaps** (owner, 2026-12-08: "there's no way to move between the gaps"; `static/tools/gaps.js`,
  `identity.js`, `tests_de2/test_gap_nav.py`). A gap is a stretch of more than 1 s where the person has no track
  (tracks already join stretches up to `TRACK_GAP_S` apart), between two tracks, before the first or after the last;
  overall, not per camera. The panel's head reads "Gap i of n · 1:04–1:39 (35 s)" between previous (Shift+N) and next
  (N), which stop at the ends and say so. It opens at the longest gap inside the person's time (else the longest), where
  something is most likely missing, and moves in time order, which is what previous / next mean to a person. The
  suggestions are read again for each gap (GET `edit/gap`); the next gap the way the person last moved is read ahead
  (`prefetch.js` remember / recall: once within 15 s, never across a change) and its card images hinted (scope
  `gap:<person>`). States:

  | state \ event | open (button, timeline gap, "What is left" gap) | previous / next | answer arrives | commit or undo here, change elsewhere (change bus) | Close / Esc |
  |---|---|---|---|---|---|
  | closed | opens at that gap (the button: the starting gap; none: "No gaps" and why) | keys not live | - | nothing | - |
  | loading a gap ("Looking for unassigned people seen …", the activity strip after 1.5 s) | chosen gap, read again | the other gap, its own read; this one's answer is dropped when it comes | used only if it is the latest request | the gap re-chosen as below, read again | closes; the answer is dropped |
  | showing a gap's suggestions (ticks, a pending "These are") | as loading | ticks and preview dropped (they belong to one gap, as on Close) | - | answered cards leave at once; the gap re-chosen: the one overlapping it most (shrunk or split), else the next after it, else the last; ticks kept when it is the same gap; "updating…" while read again | closes |
  | no gaps ("This person is not missing for more than 1 s …") | stays | say why | - | a gap that appears (an undo) is chosen as on opening | closes |
* **Suggested groups of boxes**: built in 12.11 (a frame around boxes, keyed by identity in the same `view.fragSel` /
  `view.looks`; no new selection model).

### 12.11 Suggested groups in Unassigned: one single-camera track, one decision (built 2026-11-30, branch `groups`)

Owner (2026-11-30): "The fragments finding is great, we should apply it." The finding (investigator, golden @refix):
1,761 unassigned people, 1,644 with no clear detection, 91 % without an appearance vector - below every existing
mechanism's size floor (`UNATTACHED_MIN_CLEAR`, `QUESTION_MIN_CLEAR` 20, `ATTACH_MIN_INSTANTS` 5,
`moves_and_looks_alike`), so each was one box and one decision. Many of them are pieces of ONE single-camera track
(BoT-SORT) that the tracklet partition cut (box jumps, gaps): presented together they are one decision. The cut rule is
NOT changed (the version that removes most cuts mixes people 15 % of the time). **Changed 2026-12-04 (owner), more
narrowly:** the gap and box-jump cuts now apply only where Autofit is silent (no Autofit id on one side); where
Autofit gives the same id on both sides they do not cut, an Autofit id change still cuts (`grouping/partition.py`).
Measured on golden against its published people: unneeded cuts 1,488 -> 426, pieces of 1-4 detections 2,460 -> 1,936,
the same 118 switches cut, and none of today's cuts between a verified person and anyone else dropped (removing every
cut drops 906 of those: the blunt version above). Scripts: `C:\data_engine_data\_scratch\smallfrag\cutvariants*.py`.
Modules: `de2/groups.py` (new),
`web/static/tools/groups.js` (new), `pages/people.js` (the Unassigned list), `api_edit.py` (`GET edit/unassigned`,
`GET edit/unassigned-refresh`), `config.GROUPS_*`, State `_apply_batch` (one answer of N statements with one
destination, planned as one batch), `crop.js` (images loaded first).

**Nothing here is a machine join.** A group and its suggested person are SUGGESTIONS a person confirms through the
existing edit path; a confirmed suggestion is one membership statement per chosen box (identity `same_as` of that
person with Person 4: 12.1, each side seen as one object), all in one answer, one undo - the form the bar's "These
belong to…" over chosen boxes always had. No new statement kind. The machine records nothing.

**What the person sees** (People -> Unassigned, order "Suggested groups first", the new default):
* A **group** is a frame around its boxes. Header: "One single-camera track · golden-2 · 7:05–7:08 · 19 unassigned
  people · 19 tracklets · 30 detections", "Show every box ▸", and why: "Grouped because the camera's tracker followed
  them as one object (gaps under 2 s). Each image is one unassigned person; untick any that is someone else."
  COLLAPSED (default): one image per member in time order (the middle clear view of its largest tracklet; at most 24,
  then "+N more: Show every box"), each with its own tick, name (opens the Person page in a new tab), time and size; on
  the right, the suggested person's images to COMPARE: the image of that person's track right before / right after the
  group on the same tracker id, or the 3D match at the same moment, each captioned (for looking: K C L, enlarge; the
  verdict keys say why not). EXPANDED: the members' ordinary boxes (four images, More images), inside the frame.
* The **suggestion line**: "Suggested: Person 4 [strong | medium | weak suggestion: look closely] · Person 4's track in
  this camera runs right before and right after these · 3D position matches Person 4 at 6 of 6 moments", or "No
  suggestion: the signs point at different people. the track says Person 4 · 3D says Person 1", or "No suggestion.
  nothing measured points at a person"; "3D fits Person 1 and Person 4 alike (people in a line seen from this camera)"
  when it does; "· checking 3D…" while that part is computed (asked again every 2.5 s, redrawn in place, never moved).
* **Actions** (on the group's ticked members, or all of them when none is ticked): "These are Person 4" (Y),
  "Another person…" (the chooser, the suggestion first), "Not Person 4" (X), "Not sure: later" (Q), "Not a person".
  Each (but Not sure, which states nothing and is committed at once) becomes the bar's
  ordinary pending edit (the selection is set to those members; boxes chosen elsewhere are let go and the bar says so;
  when the pending edit already holds a destination for another selection, the bar asks first: Keep it (Enter) /
  Discard it (D), 12.7 rule 2); the preview, then Enter: one answer. A **lone box** with a suggestion has the same line
  under its images (Y "This is Person 12", X).
* **Keys** (keys.js, scope `page`, on the entry under the pointer, else the current one; read from the catalogue so
  that none means something else here): Y = these are the suggested person (Y is a prompt's yes / a compare card's
  Same), X = not the suggested person (X is "not the same" everywhere), N / Shift+N = next / previous entry (N is a
  prompt's Skip: "go on"), Q = not sure (the identity catalogue's not-sure key); the bar's 1, 2, Enter, Esc unchanged;
  the image keys F P M B U O V , . on the strip's images
  as on any box's. An unavailable key says why ("There is no suggested person here: …"). Enter / Space never go to a
  clicked control (12.7 rule 4).

**Decisions and why.**
* *What it records: one statement PER chosen box, all in ONE answer.* "These are Person 4" (Y, or the bar's "These
  belong to…" over any selection) = one identity `same_as` (State `belong`) per chosen person, side a = that person's
  images on the screen, side b = Person 4's comparison images; "Not Person 4" (X, or the bar's "Not …") = one identity
  `apart` (`not_belong`) per chosen person; "Not sure" (Q) = one identity `not_sure` per member (asked pairs, nothing
  stated). One answer, one Undo. Why per member: a statement gives way WHOLE (12.2), and the unit of the person's
  judgement in a group accept is each ticked box - they untick what is someone else; if one member later turns out to
  be someone else, only that member's statement gives way and the others stand (a statement over the group would take
  all of them with it). The bar's existing "These belong to…" keeps exactly this form.
* *How one answer of N statements with the same destination is planned* (State `_apply_batch`, inside the one
  edit path `_apply_edit`, so for previews and commits alike): when every statement is a join (or every one a `not_belong`) to the same
  side b, and each side a is one person, the N joins are made as ONE batch with ONE settle instead of N. The checks are
  still run per statement k, against side b's person joined with the statements before it - exactly what the
  sequential plan checks - and whatever fires is resolved in statement k's turn: the same warnings, the same `against`
  items, a refused one blocks at k with the statements before it standing. A check marked `local_in_time` (the 3D check:
  it reads only the two groups' common instants) is given only the tracklets of side b's person that overlap member
  k's time - the same result, read from a few tracklets instead of all of a 10,000-tracklet person's (the 3D check
  applies the same span filter itself); the appearance warning, marked `quiet_unless` (by geometry3d, where it is
  registered: grouping/decide.py is the group stage's fingerprint and is not touched), is not run for a member with
  too few vectors to be compared at all - it would say nothing whatever P is. Rows, edges and the machine `different` links that give way are made in the order
  the sequential plan makes them (same evidence ids, edge ids, statuses, effect and undo). When equality cannot be
  shown cheaply - a human `different` lies between a member and P, a side spans two people, an absorbed person is
  labeled, or P would not keep its id - nothing has been touched and the answer goes the sequential way.
  `tests_de2/test_batch_plan.py` proves the equality: two identical worlds get the same random answers (members that
  conflict with P by geometry and by appearance, held apart from it by a human `different`, conflicting with each
  other, already joined; `belong` and `not_belong`), one planned as a batch and one sequentially; every preview,
  commit (blocked ones too), accepted commit, undo and the State after each must be identical (3 seeds x 150 rounds).
* *The bound.* One answer holds at most `edits.MAX_REQUESTS` = 200 requests: the batch costs about 3 ms per joined
  member on felix (its per-member checks), so 200 hold the State's lock under a second. Beyond it the page says "N are
  chosen; one answer holds at most 200: untick some and answer the rest after" instead of the preview (felix's largest
  group is 81). `edit.unseen_person` is gone: it existed for the one-statement form only; per statement, a member with
  no image on the screen is caught by the page before any request ("N chosen boxes are not on the screen") and by the
  server's existing `seen` validation.
* *Rejection* rests on the same model: a statement about the objects belongs in the evidence (like a compare card's
  "Not the same"); every person a member was said not to be is left out of its suggestion, so it never comes back.
* *Not sure* ("Not sure: later", Q) is the existing not-sure answer: identity `not_sure` with the suggested person -
  the `same.pair` row a compare's Not sure / Skip writes (`questions.record_unsure`), nothing stated, per user. The
  entry sinks below every other one for this person (as a skipped prompt is not served again), stays in the list and
  says "You were not sure about this suggestion"; for everyone else nothing changes.
* *The group is judged as one object.* Group member purity against the truth is 1.000 (below); a member's own 3D
  over 1-3 moments is right ~70 % of the time in golden's bicycle row. So the suggestion is the group's (signals summed
  over its members), no per-member suggestion, no automatic split; a member whose neighbours name another person makes
  the group's neighbour signal "between Person 1 and Person 4" (no suggestion); the person unticks what is someone
  else, and that member stays unassigned (alone, or in what is left of its chain) after the commit.
* *Which body is meant.* Every image of a group (strip, comparison images) draws the detection's skeleton by default,
  as every image does (crop.js; checked on golden's crowded 28-member bicycle-row group: the meant body is marked
  without a key). In a crowded group (the crowding reason below) the skeleton stays drawn even when the person
  switched skeletons off with K (`.grp-crowded`): in a small crop of several overlapping people it is the only mark
  of who is meant; it still fades under the pointer to show the body.
* *Which members are said to be seen.* A member of a collapsed group is "seen" by its strip image only; a member past
  the strip's 24 is not seen, so an action that includes it says "N chosen boxes are not on the screen: Show every box
  first"; "Not a person" needs an image of every tracklet as before ("Show every box", then "More images").
* *Order "Suggested groups first"*: strong WITHOUT 3D first (the tracker neighbours and the appearance name the same
  person: rank 0), then neighbours on both sides (1), one side (2), groups (3), boxes alone (4), each by detections;
  everything this person was not sure about after all of them (+10). The order is a function of what is exact at the
  epoch without waiting - the chains, the neighbours, the appearance (content-keyed, per vector set: epoch cache
  `groups.strong`) and this person's not-sure rows - never of 3D, which is not known for every entry at once (felix:
  hours of CPU) and arrives while the page is open: it changes a suggestion in place, never a position. Every page
  carries `order_key` (epoch, vector set, not-sure count); a page read under another key makes the list read again from
  the top, so pages never overlap or skip. Strong suggestions that need 3D (3d+looks) are not pulled up.
* *Bands* (`GROUPS_BANDS`, by which signals agree; measured): strong = appearance agrees with another signal; medium =
  the tracker neighbour on both sides (with or without 3D), one side + 3D, 3D alone; weak = the rest. "Medium" is NOT
  called confident: it measured 0.94 (members 0.92), under the ~0.95 a confident band needs. A crowded junction (below)
  caps the band at medium and adds "people overlap here, the camera's tracker may have swapped them: look closely".

**Where it is computed** (the one registry, 5a).
* The tracker's ids: an immutable input (`tracklets/<camera>.npz` column `tracker`, by raw store row: the old workspace's
  for an imported recording, `inputs/tracklets/` for a pipeline one); det id = camera offset + row for generation 0,
  store 0 (checked per camera: one contiguous range as long as the file); later generations / recovered detections
  have none. Content cache `groups.tracker` keyed by `det_epoch()`. A recording without the files: no groups, the head
  says "This recording has no single-camera tracks: the boxes are not grouped.", lone suggestions (3D, appearance) only.
* The chains: epoch cache `groups.chains` (valid at its epoch only, so exact after any commit, undo, reload). A snapshot
  of the committed State under its lock (tracklet / flag / instant arrays, identities, active human `different` links;
  felix 0.1 s), the rest outside the lock (felix ~0.3-0.9 s once per epoch, golden 0.1 s). Inside an edit attempt it is
  never computed (`_snapshot` refuses; the registry's epoch caches refuse too).
* 3D: `propose.attach_cached` per member tracklet (registry `propose.attach`, exact by its rule), the members' 8
  largest; a page never waits: entries whose 3D is not exact say `pending` and the registry object `groups.worker`
  (one thread per recording, pausing for answers via `propose.PAUSE`) computes them - first what a page asked for, then
  the next `GROUPS_AHEAD` = 120 entries in list order; the page asks `edit/unassigned-refresh` again. Appearance:
  `looks.vectors` and `looks.similarity` (a person's best look, 13.4; content-keyed). The
  suggested person's brief: identity cache `groups.brief` (deps: that person). Crowding: content cache `groups.frames`
  (who else is in each frame, by det_epoch).
* *Settled only inside one epoch* (5a's flaw class: a flag read after the computation). A page's suggestions are made
  of the chains of epoch e, kept 3D results, vectors and briefs read one after another; when the State's epoch is not
  e any more at the end, EVERY suggestion of the reply says `pending` (and `settled` is false) and the page asks again -
  never a mix of epochs reported as settled. Enforced: `test_cache_discipline.test_every_incremental_structure_...`
  reads the Unassigned page and `refresh` (the route `edit/unassigned-refresh`) at every step of the random sequence
  while the refill and the groups' worker run, and every settled suggestion must equal a blocking computation from
  chains computed now (it compares 20+ settled suggestions per run); `test_groups` forces a commit inside a page's
  computation; `test_cache_fuzz_real` (on demand) does the same on a real copy, with the page read from the reader
  thread.
* *The worker and the questions' refill* share the proposers' kept results (`propose.attach`): what one measures the
  other reuses; neither holds the State's lock while measuring (only `attach_cached`'s short reads), the worker pauses
  while an answer is applied, and both are CPU in one process (the GIL): on a freshly started server they slow each
  other and the warm-up (measured below).
* Tested: `cache_world.compare` (the differential test of 5a) compares `groups.chains` and the suggestions with a
  fresh computation from a reload after random edit sequences; a check inside an attempt refuses; undo brings a group
  back with the same key (`tests_de2/test_groups.py`).

**The rule.** Runs = consecutive detections of one tracker id (time order) in one identity (flagged detections and
those in no tracklet left out). Two runs of two different unassigned people that follow each other, with nothing of
that id between them, <= `GROUPS_CHAIN_GAP_S` = 2 s apart, are linked (never across an active human `different`; a
chain that would hold such a pair is not formed). A person's run right before / after an unassigned person's run on the
same id, <= `GROUPS_NEIGHBOUR_GAP_S` = 0.3 s apart and box jump <= `GROUPS_NEIGHBOUR_JUMP` = 0.5, is its tracker
neighbour. The suggestion's signals: neighbours (one person on both sides `both`, one side `before` / `after`, two
people -> none), 3D (attach summed per person over the members; names a person only when its share of matching
moments leads the runner-up's matches over its comparisons by `GROUPS_3D_MARGIN` = 0.2, else "fits A and B alike"),
appearance (members' mean vector vs people seen within 10 s and not in the same camera at the same time; >=
`LOOK_SUGGEST_MIN_SIM`, `GROUPS_LOOKS_MARGIN` ahead). Signals naming different people: no suggestion, both said.

**States and transitions** (what the person sees; one pending edit in the bar, 12.7):

| state | action | next state |
|---|---|---|
| nothing chosen | Y / "These are P" on a group | its members chosen (all, or the ticked ones), bar: "→ P", preview (says so when P's comparison images have not loaded yet); Enter commits ONE answer, one statement per member |
| any | Q / "Not sure: later" | committed at once (a same.pair row, nothing stated); the entry sinks below the rest for this person and says "You were not sure" |
| nothing chosen | X / "Not P" | members chosen, bar: "≠ P · Records that these N … will not be suggested as P again", preview; Enter: one answer (one identity apart per member) |
| more than 200 chosen | Y / X / the bar's destination | "N are chosen; one answer holds at most 200: untick some and answer the rest after" (no preview) |
| some members of the group ticked | Y / X / Another / Not a person | acts on the ticked ones only |
| boxes chosen elsewhere (no destination yet) | Y on a group | the selection becomes the group's members; the bar says "N boxes chosen elsewhere were let go" |
| a pending edit with a destination on another selection | Y / X / … on a group | the bar asks: "You have an unsaved answer: … Discarding it starts the new one" - Enter keep / D discard |
| a member already chosen alone (its own tick) | Y on its group | acts on the group's ticked members (that one included); tick the others or untick all first to take the whole group |
| pending group edit | untick / tick a member (strip, box, "choose all") | the edit FOLLOWS the selection: preview asked again (12.7 table, "the edit follows the selection") |
| pending group edit | "Show every box" | the members' seen images change: preview asked again |
| group of more than 24 members, collapsed | Y | bar: "4 chosen boxes are not on the screen … Show every box first" (nothing seen is never stated) |
| preview with a conflict (an earlier human statement, a chain, geometry) | - | the existing preview (12.2, 12.8, 12.9): accept / choose the link / split; the geometry warning (golden cameras 5/6 calibration fault included) unchanged |
| preview shown | Enter | commit; members leave Unassigned; the list is read again as far as it was loaded, page height kept meanwhile, the boxes looked at (or their nearest surviving neighbours) stay at their pixel (12.7 rule 6): what else was in view stays where it was (with nothing else in view, the next entry takes the group's place) and the next entry becomes current; expanded boxes stay expanded; Recent answers: "N changes were made as one answer (M detections changed person)" with Undo |
| after commit, members left unticked | - | they stay unassigned; their chain is computed again (alone, or a smaller group; a neighbour now = P) |
| after commit | Z / Undo | the group comes back as it was (same members, same key: expanded / current state keyed by it survive); the window stays on what was looked at |
| a suggestion that changed while the page was open (another tab's edit) | refresh / commit | `unassigned-refresh` returns `gone` or other members: "This changed since the list was read. Read the list again"; a commit naming an identity that no longer holds the seen detections is refused `edit.stale` (existing) |
| pending 3D | wait | "checking 3D…"; the line is redrawn in place when known (may become a disagreement: then no suggestion); a pending edit made from it is previewed again |
| no geometry (no calibration) | - | 3D never pending; neighbours and appearance only |
| any | N / Shift+N | current entry moves, scrolled to the top; Y / X then act on it when the pointer is not over another entry |

**Measured** (scratch copies of golden @refix and felix 12-23, 2026-11-30, with this code; `scratchpad/grp/measure.py`).
Truth: golden's reference (persons 14 and 16 excluded; a unit's reference purity >= 0.99) and human answers (the person
a human joined a unit to); felix 12-23 has 19 units a human placed, felix 12-22 none, so the precision below is
golden's. Two populations: PROD = what the Unassigned page shows now (truth: reference only); EVAL = the investigator's
units (machine-only components below `PEOPLE_MIN_CLEAR`, 1,885 on golden; truth: human, else reference), labels =
units, persons' appearance means without any unit's detections (no leakage).

| | golden | felix 12-23 |
|---|---|---|
| unassigned people / boxes shown before | 1,761 / 705 | 13,742 / 6,940 |
| groups / their members (shown boxes + single images now shown in a group) | 270 / 1,371 (541 + 830) | 2,363 / 10,372 (5,151 + 5,221) |
| entries shown now (one decision each) | 434 | 4,152 |
| unassigned detections inside groups | 88 % | 69 % |
| group size median / max / over 24 | 3 / 37 / 3 | 3 / 81 / 17 |
| group member purity | PROD 1.000 (164 members with truth, 32 groups with 2+); EVAL 1.000 (192, 45 groups with 2+) | EVAL 1.000 (4 members) |
| chains per epoch / snapshot under the lock | 0.1 s / < 0.05 s | 0.4-0.9 s / ~0.1 s; peak ~140-200 MB while computing |
| 3D per member tracklet (one thread) | 31 ms | ~75 ms once the people's positions are in memory; up to ~10 s each while they are not (a fresh process before the warm-up has read them: 350 ms average over a 1,488-tracklet sample) |
| `edit/unassigned` page of 40 entries (warm, in process / on the server) | 0.2 s / 0.2 s | 0.17-0.5 s / 0.8-1.5 s (4.3 s first call) |
| preview / commit / undo of a group accept, 81 statements in one answer (in process; the State's lock is held for the whole of each; machine busy with other jobs) | | batch: 0.30 s / 0.26 s / 0.03 s with the CPU half busy; 0.9-1.0 s / 1.1 s / 0.1 s with it at 100 % (2026-12-01). Sequential, same moments: 9-11 s / 10-11 s. Of the batch's time ~80 % is the 81 per-member 3D checks (each member against P's tracklets of its own time) |
| "Not P" over the same 81, one answer | | batch: 0.03-0.09 s / 0.03-0.15 s / 0.03-0.17 s (sequential: 0.9-2.4 s / 1.0-3.0 s) |

Suggestion precision (entries: suggested person = the majority truth of the entry; members: per member with truth):

| band | golden PROD | golden EVAL | felix 12-23 EVAL (human) |
|---|---|---|---|
| strong | 3/3 (members 4/4) | 24/24 (31/31; Wilson lower bound 0.86) - with the crowding cap | 1/1 |
| medium | 65/69 = 0.94 (131/142 = 0.92) | 96/102 = 0.94 (169/183 = 0.92) | 2/3 |
| weak | 1/4 | 12/16 = 0.75 | 1/3 |
| entries per band, shown | strong 7, medium 212, weak 37, disagree 76, none 102 | | sample of 500: strong 10, medium 210, weak 78, disagree 81, none 121 |

By signature (golden PROD + EVAL): both 82/87 (members 203/209), both+3d 31/33 (members 44/60: one 27-member group in
the bicycle row where the tracker and 3D both say Person 1 and the reference says Person 4), 3d 41/44, after+3d 5/5,
before+3d 1/5, after 3/3, before 3/5, any agreement with appearance 29/29, appearance alone 6/7. The 3D margin rule
removed the bicycle row's wrong 3D "tops" (Person 1 10/10 vs Person 4 9/9); golden PROD still has 76 entries where
the signals disagree (no suggestion, both said).

Clicks: a group accepted is Y + Enter instead of ticking each box, 1, a pick and Enter: golden's 270 groups (mean 5.1
members) save ~4 actions each and put 830 single images that were hidden into a decision at all.

**The Suggested page** (proposed, NOT built): a confident group could be served as a prompt by leverage (detections settled
per expected second). Golden PROD: the strong band is 7 entries holding 62 detections (felix sample: 10 of 500 entries,
618 detections); medium 212 entries holding 1,806 detections (~8.5 per decision). Suggested serves only what is worth a
person's attention without looking around; medium (0.94) is not confident and the strong band holds a handful, so
groups stay in Unassigned only. To revisit when a confident band holds more (more vectors: appearance is the signal
that makes suggestions strong).

**Crowded scenes** (the cut-rule trial's measure: another kept detection in the same camera and frame with IoU >= 0.3
or a centre closer than 0.5 box widths, at either side of a junction; a suggestion is crowded when a junction inside its
chain, or the junction to the tracker neighbour that names the person, is). Golden, this code:

| | crowded | not crowded |
|---|---|---|
| entries on the page now (PROD) | 266 of 434 | 168 |
| PROD medium | 51/55 = 0.93 (members 117/128) | 14/14 |
| PROD weak / strong | 0/3 / - (capped) | 1/1 / 3/3 |
| EVAL medium | 64/68 = 0.94 | 32/34 = 0.94 |
| EVAL weak / strong | 3/6 / - (capped) | 9/10 / 24/24 |
| all wrong suggestions (PROD + EVAL) | 14 of 132 (10.6 %) | 3 of 86 (3.5 %) |
| group member purity, groups with a crowded inner junction / without | 1.000 (PROD 151 members, 221 groups; EVAL 169, 227) | 1.000 (13, 49; 37, 53) |

felix 12-23: 1,850 of 2,359 groups have a crowded inner junction (no truth to split precision). The errors gather in
crowded scenes (3x the rate), but crowding is the ordinary case in a gym (61 % of golden's entries), and a crowded
junction did not make a group impure (320 members with truth, 0 wrong). So: a crowded suggestion is never called
strong and says "people overlap here, the camera's tracker may have swapped them: look closely"; chains are NOT broken
at crowded junctions (`GROUPS_BREAK_CROWDED` False: breaking would split 221 of 270 golden groups for no purity gained).
The one known wrong suggestion (golden, a 28-member bicycle-row group: neighbours and 3D say Person 1, the reference
labels 10 of its detections Person 4 and 2 Person 1): contact sheet `scratchpad/grp/contact27.html` - each member beside
Person 1 and Person 4 at the same moment - for the owner to say which is right.

**Decision support: the comparison images load first.** The suggested person's images (their track just before / after,
the 3D match) are what the person judges by. They were requested in page order, after the members' strip (crop.js
`loadNear`: at most 4 at a time, near the window, first come first served), so on a cold crop cache they arrived after
the members' images (the grey placeholders of the first screenshots). Now they carry `priority` (imageCell -> de-crop
-> `loadNear({first})`): near the window they go before every other image. Measured on golden, crop cache emptied and
the server restarted for each run, 1400x900, Playwright: before - the first member image 1.2 s after the list showed,
the comparison images of the group in view 2.3-2.6 s after it (4 member images were in by then); after - the comparison
images 1.4-1.8 s after the list showed and before ANY member image. Y may still be pressed before they arrive: the
preview then says "The images of Person 4 to compare with have not loaded yet: look at them before you say Do it."
(the line goes when they arrive) and Enter is not blocked - the person may know the person already, and blocking the
key would make a slow image server stop the work.

**A freshly started server.** The first Unassigned page waited for the warm-up (geometry, the proposers' index, the
questions' engine), which takes the State's lock in batches: the page took the lock once per read (fragments, strips,
briefs, appearance - hundreds of times), so it waited behind hundreds of batches - felix 28 s, golden 10-46 s. Now it
holds the lock once per entry (median 3 ms, at most 11 ms warm; 8 ms / 284 ms on the very first page, the briefs being
computed) and reads the appearance of every entry it orders through kept values: felix first page 6.6 s, every
suggestion settled (3D included) after 27 s; golden 1.4 s and 14 s. After a commit the felix page costs 0.98 s (was 4.0
s: crowding is kept per detection, the appearance per entry). The worker runs ahead in list order (the next 120
entries) and the questions' refill reuses what it measured (the same `propose.attach` entries) and vice versa; both are
CPU in one process, so on a fresh server they slow each other and the warm-up - the numbers above are with all of them
running.

**Against the investigator's numbers.** The chain rule here is stricter than the investigator's (which linked a
fragment's end to the next fragment start on the id whatever lay between): a person's run between two unassigned
people breaks the chain (they are then that person's tracker neighbours, i.e. a suggestion, not a group). EVAL: 785
shown units -> 413 entries (223 groups, 190 alone) at member purity 1.000, against the investigator's 280 entries at
0.975 (bicycle row 0.96).

**Not done / open.**
* felix 12-23 has almost no truth for small people (19 units): its precision row is anecdotal; golden is the evidence.
* Strong suggestions that need 3D are not pulled to the top (the order must not wait for 3D).
* The 3D of a whole recording is not computed ahead: what a page shows, then the next 120 entries.

### 12.12 An answer speaks through the images it saw (owner's decision 2026-12-12)

**The report.** Splitting a tracklet of felix 12-22, the owner joined its two good ends to Person 45, painted the
stretch between them "two people in one pose" and the last image "unusable". The preview refused: "you said earlier
that Person 45 is not the image at 8:11". That earlier "not the same" (a compare prompt) had been given looking at
three images of the tracklet - all three inside what the same edit flags out.

**Cause.** A membership statement takes effect on whole tracklets, its warrant being the detections seen (12.1). The
rule for a CUT follows the warrant (a part without a seen detection carries no statement); a VERDICT had no such rule,
so a statement kept speaking for the whole tracklet after every image it was given about was declared not to show one
person. And the page listed the split's join before its verdicts, so the join was weighed before the flags existed.

**The rule** (`State._voice`, the one place). A membership statement in force speaks for a tracklet through the
detections it saw there that no verdict flags out (`SILENT`: not a person, two people in one pose, unusable). Its
human links are ON exactly between the tracklets it speaks for - `different`: every pair (side a, side b); `same`: the
tracklets it speaks for are connected by its own links (when the centre of its star falls silent the others are linked
to each other) - and OFF at a tracklet where every detection it saw is flagged. The cut rule of 12.1 is the same rule:
a part holds the statement by the usable images seen in THAT part. The statement is never changed by this (status,
payload, log): it is silent there, not replaced. Images RETIRED by a re-detection do not silence it - the machine never
takes a person's answer away. `bad_pose` does not either (the image still shows the person).

**One answer is true all at once.** What an answer flags out is out before its joins and moves are weighed
(`edits.translate` puts requests that are only verdicts first, whatever order the page lists them in).

| Event | What the person sees | The links (system) |
|---|---|---|
| A verdict flags the last usable image an earlier answer saw in a tracklet | Preview and result: "1 earlier answer no longer applies here: every image it was given about is flagged now" (a note; nothing is asked, nothing blocks) | That answer's links at the tracklet go off (`cut_by` = the verdict); the identities are recomputed and settled as for any change |
| The same answer also joins / moves that tracklet | The join is weighed without the silent answer | Verdicts of the answer are applied first |
| Preview rolled back, reload, restart | Nothing changed | Links are stored state; a rollback restores them like every edge |
| The verdict is undone | Undo's preview; if a later answer now contradicts the returning one, undo is refused with the reason (as for any undo) | Flags fold back, `_voice` turns the links on again |
| An image it saw is said Fine | It speaks again. If that contradicts a later answer, the usual "these cannot all be true" is shown and the person picks (12.2) | `_voice`, then the settle asks; nothing is dropped silently |
| The tracklet is cut / a cut is undone | - | Each part is spoken for by the usable images seen in it; a part without one gets no link |
| A re-detection retires the images | - | Nothing: the answer still speaks |
| The answer itself is replaced or undone | As always | All its links go; when it comes back `_voice` decides where it speaks |
| `verify` | - | For every statement in force: links on exactly where it speaks |

**Answers given before the rule.** `State.silent_answers` (`python -m de2 silent-answers DATASET [--apply]`) applies
the rule to every statement in force as one logged machine statement (kind `voice`, source `machine:silent_answers`);
dry run by default, lists each answer and tracklet, which tracklets would change person, and refuses if it would put a
"different" inside a person. Until it has run on a recording that holds such answers, `verify` fails there and names
the command. Measured read-only 2026-12-12 (active links at a tracklet the answer is silent about): felix 12-22 6,
felix 12-23 51, golden @refix 23, @labeler-a 2, @labeler-b 0.

**Tests.** `tests_de2/test_answer_speaks_by_images.py`: the report as one answer; one usable image is enough; undo
and Fine; a returning answer is asked about, never dropped; the star re-link; cuts; retired images; the one-off;
verdicts first.

## 13. Suggested selections: neighbours, look-alikes, purity hints (built 2026-11-29)

A person flags ONE thing - one image ("two people in one pose", "not a person", "unusable"), one tracklet ("not
this person") - or the machine points at one part of a person. The machine pre-selects the other things that look
the same, **inside the tool that is already open** (the split view, the tracklet list, the person view); the person
confirms or trims. No new interface, no editor that opens another editor. The suggestion is never stored and never
evidence: only what the person confirms is (a machine join is never feedback). Suggestions never slow selecting or
flagging: the selection or verdict shows at once and the suggestion arrives after it.

One behaviour, the **suggested selection** (`static/tools/suggest.js`), is shared: the pre-selected set (rows tagged
"suggested"), the listed set (shown unticked, tagged "similar"), one reason line in plain words, the caps said in
words, "Untick all", the ordinary preview counting exactly what is selected (with its fall-off notes), and one
confirm = ONE answer with ONE undo. Nothing happens to what stays unticked. Thresholds are in `config.py`
(`LOOKALIKE_*`, `NEIGH_*`, `PURITY_*`, `LOOK_MIN_VECTORS`).

### 13.1 Neighbours check, inside the split view (`looks.neighbours`, `GET edit/neighbours`)

* A detection verdict "two people in one pose" / "not a person" / "unusable" on one image first asks whether the
  neighbouring images of its tracklet look the same (at most 600 ms; late or none = the verdict applies to the one
  image at once, as before). When they do, the split session (12.7, rule 3) opens on that tracklet in the viewer that
  holds it, with the suggested STRETCH marked ("stretch starts", "back to the person") and painted with the verdict;
  both sides stay the person. The person moves the marks, repaints, or confirms. Inside an open session the same check
  runs on every verdict key and extends the stretch there (the image itself is painted at once).
* The stretch is the contiguous run around the flagged image whose images look like it, as far as they keep looking
  the same (no time window): "two people" = overlaps another detection (IoU >= 0.3) and keeps the flagged box height
  (+-15 %); "not a person" = the same box (IoU >= 0.6, height +-15 %), the same appearance where both have a vector,
  the same pose where both show joints - never "standing still", never the whole tracklet by default; "unusable" =
  small (< 0.5 x the tracklet's median height) or <= 5 confident joints, like the flagged image.
* A stretch over 300 images is OFFERED in the session ("Paint all N"), never pre-selected: only the one image is
  painted. A stretch that is the whole tracklet is painted as one part over the whole tracklet (a range verdict with
  its ends, which means what "not a person" on the tracklet means).
* Inside the session a verdict key on an image paints a stretch around it, P / M / U over a part's button paint that
  whole part, and "someone else" is a mark (12.7). A person paint cuts and assigns; a verdict paint does NOT cut: the
  "after" bars show one lane with a hatched gap.
* What it records: each verdict-painted part is a RANGE VERDICT (State `verdict_range`: one statement however long,
  the tracklet not cut; covered ids stored packed); person paints are the existing painted `split`; both in ONE
  answer, one undo. Measured on the owner's own hand marks (golden @refix, Person 17, tracklet 391): his 16 and 6
  marks all fall inside the 45- and 14-image suggestions (the box height was the signal that changes).

### 13.2 Look-alikes, pre-ticked rows (`looks.lookalikes`, `GET edit/lookalikes`)

* Trigger: ONE tracklet selected with "Not this person" (directly, from an image flag on a short tracklet, or the
  part cut off by a split). Its look-alikes in the same person become pre-ticked rows of the same viewer (unfolded,
  tagged "suggested"); the looser band is listed unticked; the edit bar gains one line with the count, the reason
  and "Untick all".
* Strict rule (pre-ticked): cos(tracklet mean, flagged mean) >= 0.75, at least 0.10 closer to it than to the rest of
  the person, >= 3 vectors (measured on golden's injected mixtures: precision 0.999, recall 0.645). Listed band:
  cos >= 0.50 and closer to it than to the rest, at most 12.
* Caps: at most 30 tracklets and 5,000 detections pre-ticked, best first (one too big for the detection cap is
  skipped and the next most similar tried), never more than half of the person. Beyond: "19 of 435 look-alike
  tracklets are ticked - the most similar, at most 30 tracklets and 5,000 detections at once"; the rest listed
  unticked, grouped by camera lane with counts, each lane unfoldable, and an explicit "Tick all 435 (109,268
  detections)" the person must choose. After the move, if look-alikes remain, the result line offers "Look at the
  remaining N". No vectors on the flagged tracklet: said plainly, nothing offered.
* What it records: nothing new - the tracklet-level `belongs` / `not_this` over the whole selection, `seen` per row.

### 13.3 Purity hints and the machine's suspicions: open prompts (`looks.purity`, `questions`)

* Imported recordings' old links: a person whose tracklet mean vectors fall into two groups (weighted 2-means,
  score = separation x min(1, minority share / 0.05) >= 0.40, people with >= 20 clear detections; never a person with
  looks, 13.4) gets a prompt
  `purity:<det>,...`. It opens the PERSON VIEW with the suspect tracklets unfolded and pre-selected and the rest
  folded, under one sentence ("Some of these tracklets of <name> may be someone else"), with the tracklet tool's
  actions (1 Not this person -> where do they go), "They are all <name>" (Y), Not sure, Skip; the other tracks, lanes
  and tracklets are one line each. A compare prompt that uses the person waits until the hint is settled (12.7) or
  skipped.
* "They are all <name>" RECORDS a statement (tracklet action `all_this`): one `belong` between the suspect tracklets
  and the rest of the person (seen = what was on screen of each side); membership does not change (the plan is a
  noop) but the human same links are stored and undo removes them. Its preview warns when the two sides look unlike.
  Owner's decision 2026-11-30: it covers ONLY the SELECTED suspects (they arrive pre-selected, so by default all); the
  request names the unselected ones in `left_open`: they are on neither side - the server leaves their images out of
  side b even when sent as rest, and a target also left open is refused - so no human link reaches them and the prompt
  stays open with them as its subject ("Saved: ... Still open: ..."). Side b's `seen` is the page's "rest" strip (an
  image of each of the person's six largest other tracklets, shown above the buttons: the other rows are one line
  without images) plus any other shown image of a non-suspect tracklet; b names exactly the tracklets holding them
  (naming tracklets without a seen image is `edit.unseen_tracklet`). The button and the preview say how many it
  covers ("These 2 are <name>"; "... the suspects you left unselected (1) are still open"); Enter does its "Do it".
* Natively grouped recordings: the join decision (`de2/grouping/decide.py`) raises "same person?" comparisons itself
  (`questions.raise_suspicion`), with two reasons: `two_looks` (a person the machine joined whose appearance splits
  into two looks held together by at most `DECIDE_BRIDGE_MAX` machine links: that bridge is withdrawn and the halves
  compared; values `score` - the split score - `links` - the links that held them - and `count` = links for the
  sentence's plural) and `moves_and_looks_alike` (an ambiguous continuation across a gap that both models find alike;
  never joined). Suggested renders them as compare prompts with the reason and what is at stake (the smaller side).
* Appearance never stops a machine join pair by pair (owner's decision 2026-11-29, "remove the refusal"): no machine
  path - the first grouping, reconcile's rerun, the attach after a person's edit, `propose.auto_attach`, the change
  path - refuses a join because the two groups' mean vectors differ. On felix 12-22 that pairwise refusal stopped 36
  joins: 28 one person (mostly a short single-camera tracklet seen through rack bars or past a post while the person is
  seen from 4+ cameras at the same instants), 7 two people, 1 unclear, with no threshold between them. The person-level
  `two_looks` rule is the only place appearance acts against a machine join.
* Where they show - ONE source, the open prompts Suggested serves by leverage (`GET prompt/open`, which carries each
  suspicion's reason and stake from `questions.open_suspicions`): Suggested; the People page (a marker "N open questions"
  on the lanes involved, opening that person's questions in Suggested, and the order "With open questions first"); the
  Person page's "What is left for this person". From People and from the Person page, Suggested runs through that person's
  open questions only (a person run, `?person=N` in the address: skipped and not-sure ones are set aside for the user
  and passed), then returns to the person's page; leaving through any navigation ends the run. Person numbers are not
  followed through edits: when the number no longer exists the run ends and says so.
* Edit previews show `looks_different` (the two groups' mean appearance below `DECIDE_LOOKS_DIFFERENT_COS`) like the
  geometry warning, with example images of both sides; it never blocks. It is a State WARNING
  (`State.register_warning`): only a person's join meets it, never a machine merge.

### 13.4 Looks: a person who changes clothes (`appearance.split_looks`, `looks.appearances`; built 2026-12-03)

People take a jacket off after arriving, put one on and pick up a bag to leave, or change mid-session. One blended
vector per person then sits between the outfits, and a tracklet in the second outfit looks unlike its own person.

* **The rule** (`appearance.split_looks`, the one implementation; `config.LOOKS_*`): over a person's tracklets with
  >= LOOK_MIN_VECTORS vectors, in time order, the weighted 2-means split of their means (`appearance.two_groups`) is a
  look change only when it is a change in time: one cut leaves at most LOOKS_MAX_MISPLACED of the tracklets on the
  wrong side, every middle instant of the earlier side is before every one of the later (never two looks at one
  instant), the sides are >= LOOKS_MIN_SEP apart, the smaller has >= LOOKS_MIN_SHARE of the vectors, and each side is
  >= LOOKS_MIN_TRACKLETS tracklets on >= LOOKS_MIN_CAMERAS cameras (a wrong person mixed in is usually one tracklet in
  one camera). A look is split again the same way, up to LOOKS_MAX. Each look has a **core** (the tracklets that made
  it: its images and its mean) and its **tracklets** (every tracklet whose middle instant falls in it). Tracklets that
  took part but are in no core are on the wrong side of a change. Two consecutive looks' times meet at the middle of
  an overlap, so a card never says "until 12:57 ... from 12:42".
* **Inputs are the same everywhere**: float64 sums of the stored vectors per tracklet (exact whatever the order), so
  the pages (`looks.appearances`, content-keyed) and the proposers' index (`propose._Index._set_looks`) find the same
  looks. The model is the first of recording / generic with vectors (the generic model's splits follow camera angle).
* **Who reads it**: `looks.similarity(identity, u)` - the best cosine over the looks' means, or the mean - is every
  person-level appearance score of the pages (`looks.suggest`, `gap_candidates`, `part_suggestions`, `groups._looks`);
  the link ranking keeps one pooled row per look and scores a pair by its best two looks (exact as before: per-row
  `pooled_similarity`, then a max); `looks.agreement` compares a tracklet with the rest of the look its time falls in
  (a tracklet on the wrong side stands out; one a human `same` statement holds in the identity is left out - the
  review bar's "Looks right", purity's "They are all" - and counted as `vouched`); `looks.purity` is empty for a person with looks; `looks.look_thumbs` gives
  a card LOOKS_THUMBS images per look from its core, and `looks.thumbs` takes the looks' images in turn.
* **Not changed**: the join decision's `two_looks` suspicion and the `looks_different` warning
  (`grouping/decide.py`, fingerprinted) still compare blended means. A person's yes to a looks question (13.4.1) adds a
  human `same` between the looks, so the decision never withdraws the bridge between looks a person confirmed.
* **Measured** (felix 12-23, 59 reviewed people, `experiments/reid_outfit_change`): 6 people have looks, checked by eye
  on contact sheets (a jacket and bag on leaving, mid-session changes, one seated at the front desk then walking).
  Splits that fail: a view through a rack (5 tracklets, interleaved), one-camera groups, 3 of 16 tracklets on the wrong
  side, a weak split. Leave one tracklet out, right person first: 70% -> 91% for the 6, 88.2% -> 88.0% for the
  others; golden @refix has no look change and is unchanged. "Look at these first" on the 6: second-look tracklets
  flagged fell (person 11: 13 -> 5, 13: 11 -> 6, 34: 4 -> 0) and wrong-side tracklets now come up; the count per person is the
  rule's share as before.

#### 13.4.1 Looks a person answers for (owner, 2026-12-13; `looks.ask`, `looks.said_looks`, questions kind `looks`)

Short looks are the common case the rule above refuses: an arrival jacket worn three minutes is 1-2% of an hour's
vectors, under LOOKS_MIN_SHARE, which exists so that one wrong piece mixed into a person is never taken for an
outfit. Measured on the state of 2026-12-13, dropping that floor (and allowing up to 10% on the wrong side) adds 5
people on 12-22, 8 on 12-23 17:30 (Person 3's arrival jacket, 0.4% + 1.0% of its vectors, among them) and none on
golden @refix. Some are real changes, some are wrong pieces (12-22 Person 649: a "look" six seconds long). The
machine cannot tell them apart; a person sees it at once. So the floor stays for what the machine does on its own,
and the rest is ASKED.

* **The question** (`looks.ask`; `split_looks(ask=True)`): the person's looks with the relaxed test
  (`_split_once(ask=True)`: no share floor, at most LOOKS_ASK_MAX_MISPLACED on the wrong side; LOOKS_MIN_SEP, the
  order in time and LOOKS_MIN_TRACKLETS on LOOKS_MIN_CAMERAS still hold), up to LOOKS_MAX_SAID looks, each split made
  on a whole stretch of time (the stretch's tracklets on the wrong side included: a heavy jacket, then a sweater,
  then a shirt are three looks, not one look whose jacket tracklets were set aside by the first split). Each look's
  core is the tracklets of its stretch nearer its mean than another look's. It is asked when one of its changes is
  neither answered nor one the machine makes on its own. Prompt id `looks:<det>,...` (one detection per look). Every
  sizeable person is scanned in the background (registry `questions.looks`, an identity cache). A person asked about
  whom a change touched since (an answer to the question above all) is read again by the request that lists the
  questions, never shown from the value kept before the change: the answered question would come straight back. One
  that had no question is left to the scan, as any question that arises.
* **The answers** (Work, `looksPrompt`): Y "Yes, changed clothes" and X "No, same clothes" answer for every change
  shown (identity action `looks`, the images of each look shown as seen); a yes is also one `belong` between the later
  looks' images and the first look's (a later regroup never cuts a person a person vouched for between their looks).
  Each change can also be answered on its own (owner, 2026-12-13: the question sometimes shows the same clothes in
  other light or from another angle beside a real change): "New clothes" / "Same clothes as Look n" on each look after
  the first, previewed at once, Enter to record. The changes marked new clothes are recorded as above with the looks
  between them taken as one; each change marked same clothes is a `looks` answer no about that change; a change left
  unmarked stays asked. A change answered "same clothes" never hides another: the search for changes goes on in the
  stretches of time on either side of it (`split_looks`' `find`).
  A look that is someone else: its "Someone else" button selects the look's core tracklets in the viewer and opens
  "Not this person" at once (owner, 2026-12-13); the look leaving settles the question. Not sure / Skip as for every
  prompt (set aside under Pure).
* **What an answer means** (`State` action `looks`, evidence kind `looks`, no membership change): it holds for the
  identity holding most of its images now (like the interest statement), so it survives merges and renumbering; per
  change the latest answer within LOOKS_SAID_TOL wins. `split_looks(said=...)`: a confirmed change is a look
  boundary whatever the tests say (the tracklets cut there by time, each part's core its tracklets nearer its own
  mean), the tests then split the parts further; a split within LOOKS_SAID_TOL of a change a person said is not one is
  never made, even one the machine would make on its own; up to LOOKS_MAX_SAID looks once a person confirmed one.
  Undo takes it back like any answer.
* **Nothing goes stale**: the answer's commit (and its undo) marks the identity changed, so every identity cache, the
  link ranking's rows (`propose._Index._set_looks`, read with the same answers) and the 3D row's validity follow; and
  the answers that hold for an identity (their evidence ids) are part of its content key (`looks.identity_key`), so
  every content-keyed value (the looks, their cards, "Look at these first", the question itself) is read again.
  The cards mark a confirmed change ✓ (`look_thumbs`' `said`).

## 14. The same-time rule: one camera, two people at once (owner's rules R1-R7 of 2026-11-30; `de2/sametime.py`)

Why: an audit found the geometric checks ran only when a write merged two DIFFERENT groups. Never checked: the import's
bulk machine links (`State.create`), any link whose ends were already in one identity (a grouping's supporting links,
imported answers replayed as no-ops, "they are all", a painted split's "stays" + rest, split pieces), and the links an
undo or retract switched back on; nothing re-checked a link once it existed. Measured: felix 12-23 (imported) held
1,055 same-camera two-pose pairs in 4 people (Person 5: 1,051). Owner: "don't overindex on this example ... always think
about the fundamentals - our state, how we got into it, how we are modifying it, and the user decision presentation
and decision support". So this is a standing rule of the state, not a repair of one person, and the person meets it
only through the existing prompt kinds, actions, views and keys.

### 14.1 Definitions

* **Conflict pair** (the ONE measurement, `sametime.pair` / `pairs_among`): two tracklets of ONE camera whose usable
  detections (no flag in `OUT`) share at least `config.APART_MIN_INSTANTS` (5) sync instants that are not double
  detections (`one_pose`) and whose median hip-centre gap at those instants is above `config.VIEW_APART_HEIGHTS` (1.0)
  body heights - the view test of `Geometry.seen_apart`, per tracklet pair. A function of the two tracklets' detections
  and flags only (content-cached: `sametime.pair` keyed by both tracklets' detections + OUT bits + `det_epoch`), never of
  the identity they are in. It is what `done.pure` lists (one source: `done._suspicions` now reads it). The 3D and
  two-view parts of the group measurement (6.1) never make a pair and never unmake one (R6): a same-time pair is the
  one-view measurement of two tracklets alone. Those parts decide only the GROUP verdict of `Geometry.measure` - where the
  3D part measures the two groups together it also keeps the one-view part from concluding "two people" for the group -
  which vetoes a merge everywhere it is used (6.1); no box-size guard; nothing special for any camera.
* **Human path / "a human path joins the two sides"**: the identity's active human `same` links (any source `human` or
  `import:human`, any statement status in force) partition its tracklets into human-link components. A pair is
  **held** when both its tracklets are in one component: a chain of people's answers says they are one. The answers
  that hold it are the FEWEST statements whose links join them (`_statement_path`, the chain search of 12.2).
* **Accepted** (orchestrator's decision B, 2026-11-30): what a person affirms with `accept: ['geometry']` across a
  measured pair is "the two parts this person is measured into are one person", so the answer records EVERY pair of
  the identity at the time of the answer (each lies between its measured sides), not only the one shown:
  `result.answer.accepted_conflicts_z` (per pair the two detections of its strongest instant, as an ordered int64 list,
  zlib + base64 - `state.pack_ints`; `accepted_conflicts_n` the count). A pair is accepted while such an answer is in
  force and its two tracklets hold those detections (`State.answer_accepts`); undoing the answer un-accepts them. Pairs
  that arise later (new detections, a later join) are new measurements and are asked anew. An accepted pair is still
  counted (`accepted`) but takes no part in the status: it holds nothing, is never cut, never asked again and does not
  make the person impure - `_classify` decides on the unaccepted pairs only (the one place; an identity whose pairs are
  all accepted is `clear`). An imported
  statement records no accept (it never saw the measurement). The geometry item says the claim: "One camera shows both
  at once, as two people, at N moments; between these two parts there are P such overlaps in K cameras. One person
  anyway? Your answer covers all of them." (`edit.geometry.two_poses_sides`).
* **Status of one identity** (`sametime.status`): `clear` (no pair) - `held` (some pair is held: the machine cuts
  NOTHING in that identity; R2's "if any human path joins the two sides") - `odd` (no pair held, but the pairs cannot be
  split into two sides: an odd cycle over tracklets, or over human-link components; three or more people at once;
  nothing cut) - `cut` (the pairs two-colour over the human-link components; each colour component is oriented to the
  cheaper cut against the largest, greedily - the audit's orientation; ONE minimum cut over the machine links separates
  the colours: `state.min_separation`, the same function and capacities as every other cut - human links infinite,
  machine links by score, at least `CUT_MIN_WEIGHT`, the side moving fewer detections).
* **Why nothing can remain unexplained** (R7's "prove it or handle it"): after a `cut` withdrawal every pair has one end
  on each side of the cut, so no pair is left inside any identity. A pair can only stand inside an identity when (a) it
  is held - asked through its answers (14.4) - (b) it is in a `held` identity without being held itself - it waits on
  that identity's prompt (counted there: "N more overlaps of this person wait on this answer"), or (c) the identity is
  `odd` - asked as the pair itself (14.4, no statement). Accepted pairs are settled. Between an answer's commit and
  the pass that follows it a `cut` identity can be seen with its pair: then nothing reports it settled or pure -
  `done.of_identity(wait=False)` marks it `pending` (and `checks.pure.pending`), the Person page shows "still being
  worked out", never Pure ✓ (decision D).

### 14.2 The one pass (R1, R2, R3) and where it runs

`sametime.enforce(state, identities=None)` = `plan` (show only) + `apply`. A plan item per identity with a pair; `apply`
withdraws each `cut` item as ONE `State.retract_edges` statement (kind `unlink`, source `machine:same_time`) whose
context records the measurement (`same_time: {identity, pairs, measurement: {camera, tracklets, instants, heights, t,
example: [det, det]}, sides, links}`). When both sides' main parts (the identity holding most of each side's clear
detections) have >= `PEOPLE_MIN_CLEAR` clear detections, ONE compare prompt is raised between them with reason
`same_time` (`questions.raise_suspicion`; values camera, time, instants, links) - R3; a smaller part is left
unassigned and reaches the person through the Unassigned view and candidates as any lone group.

Enforcement point (decided after reading): the measurement is a State CHECK and a State STANDING rule, the repair a
pass outside the State's lock.
* `sametime.check` is registered beside `seen_apart` (`State.checks`), BEFORE it: every merge of two groups meets it -
  every machine merge through `add_machine_edges(checks=True)` (grouping, attach, follow-up, recover, reconcile's adds)
  is refused at the source when it would put a pair in one identity, and a person's join meets it as the existing
  geometry warning (12.2), carrying every pair the merge would put together (`detail.across`: side a first, the two
  tracklets, camera, instant, both detections, each tracklet's size). Being first, its warning (the one that names
  tracklets) is the one shown when the groups' 3D measurement would also fire.
* `sametime.standing` is registered as `State.standing` (new, beside checks / warnings): an answer's OWN human `same`
  links meet it once, after all its actions, whichever identities they are in (14.3, R4).
* The repair (`enforce`) runs after every operation that can leave machine links holding a pair: the import (over every
  identity, after the replay), every answer and undo (`edits.commit` / `undo`:
  the identities `State.changed_since(epoch before)` names - the journal's record, so a verdict or a noop belong counts),
  `reconcile.apply` (what it changed), the change path (`pipeline/change.py`: every identity, instants moved),
  `redetect` (every identity), and the admin's pass over every person (14.6). After an answer or undo the pass is the
  FIRST step of the answer's follow-up job (`FollowUps`, the existing "where do these go?" worker): the reply returns at
  once with `same_time_pending`, and the Recent answers panel adds the pass's line ("Then the machine separated ...") to
  that answer's row when `GET edit/follow-up?answer=` carries it (`same_time: {pending, notes, raised, withdrawn}`),
  then re-reads the page (decision C; the mechanism fits: one worker per recording, answers in order, guarded). The
  minimum cut (2.9 s on felix's Person 5) is computed outside the State's lock on what one locked read returned (`State.identity_links`) and applied only
  while the identity is unchanged since that read (`State.changed_any`; else read and computed again, at most 3 times):
  5a's discipline. It lives outside `grouping/` so the group stage's fingerprint (`grouping/*.py`) does not change and
  `run_group` refuses nothing new on workspaces with statements; native grouping needs no pass of its own (its every
  merge meets the check).
* What stops a loop: the pass only ever withdraws machine links, and no machine path re-adds a link across a pair (the
  check). Retracting the withdrawal re-activates its links; the next pass withdraws them again while the measurement
  stands (one new row per pass, nothing repeats on its own). A person who wants them together answers the comparison
  "same" (a human link the machine never cuts).
* An edit that removes the conflict's evidence (a verdict on the images, a cut, a re-detection): nothing is re-joined
  automatically - the withdrawal is the machine's statement and stays; its comparison stays open while the two people
  are apart and undecided (the compare settle rule, 12.7) and the person answers "same" if they are one.

### 14.3 A person's answer across a measured conflict (R4)

`State._standing_check` after an answer's actions: the pairs the answer's own human links CROSS are those it brings
together - their two tracklets are in one identity only through the answer's own links (a join of two people) - and
those whose two tracklets its identity's human links join after the answer and either did not before it or have an end
among the tracklets the answer links. (Only the second kind was counted before 2026-12-08: a join of two people whose
pair was not joined by human links recorded no accept, and the pass after it cut the join apart - the golden practice
case, Persona 151 + 13.) Any such pair -> ONE geometry item (`check: two_poses`, the strongest pair: camera, instant,
both detections - the preview shows them with each image's room view highlighting the other box) unless the answer
already shows a geometry item (a join of two identities): once per answer. Without `accept` 'geometry' the answer is
blocked (`NeedsAccept`), with it the answer records what it crossed (14.1 Accepted). It applies to every in-identity
path: "they are all" (`all_this`), a painted split's "stays" + rest, split pieces (`split_track`), and to joins.
**Rest images** (the page's sample standing for the person) never make a link across a measured conflict
(`edits._rest_apart`): a "this person" link (`all_this`, a painted split's stays) joins the targets only to rest images
whose tracklets are not measured apart from a target; the result and the preview say "N images of the rest of this
person were left out: one camera shows those tracklets apart from these at the same moments. This person may hold
someone else: see What is left for this person" (`edit.note.rest_apart`); if every rest image is apart nothing is
linked (`edit.rest_all_apart`). The pair a same-time purity prompt asks about is not a sample: its "rest" image is the
measured other tracklet itself and a "they are all" across it meets the accept. A `not_belong` asserts nothing within a
side and crosses no measurement: its rest is unchanged.

**Taking the suspect out first** (owner's decision 2026-12-08, proposal A: "proposal A sounds good, but we should still
allow people to manually accept despite the conflict if they really need to"). A join's geometry item with
`detail.across` lists every pair (`edits._take_out`: `pairs`, each side with its tracklet, person, camera, span, the
image at the pair's instant) and `take_out`: which tracklets to take out of their person first, as ready requests -
"Not this person" (`not_this`) for them against their person's card images (a few images of its largest other
tracklets, shown with the offer), left unassigned: exactly the statements that tool and "I don't know yet" record; no
new kind of statement. The page puts them before its own requests in ONE answer (`{requests: [...]}`, 12.1): one
preview that says both (`parts`), one commit, one undo. The choice (`sametime.take_out_choice`, exhaustive over at most
14 tracklets): a set with an end of every pair that takes out (1) the fewest tracklets confirmed by other cameras of
their own person at those moments (`edits._confirmed`: `Geometry.measure` against the rest of the person, two-view
verdict `consistent` and no camera pair `apart`), then (2) the fewest detections; never a tracklet the answer names
(the images the person joined with). `clear` when every other set takes out more confirmed tracklets, or as many and
at least `SAME_TIME_TAKE_OUT_CLEAR` (2) times the detections: then it is the main button and Enter. Not clear: both
sets are offered, each naming its person, neither recommended, with "it is not clear which one is the mistake". No
offer (the warning still names the pairs) when the warning measured tracklets the recording does not have as such (the
answer itself cuts them: a split), when every set would take out a named tracklet, or when a person would be left with
nothing. Size alone is not the signal: in the traced case the wrong box had 201 detections and the person's own
tracklet 100; the confirmation decided it (347: two camera pairs consistent, two apart; 354: four consistent, none
apart - one case, not a measured rate). "Same person anyway" stays as a secondary button and holds (14.1 Accepted).

**Enter never confirms over a warning** (owner 2026-12-08, on 1 then Enter joining two different people one camera
showed at once, with no tracklet to take out: "I accept removing the 'Enter' as default"). One rule, `preview.enterOf`
(pages whose Enter is their own: the edit bar, the split session, the whole-track split, the Suggested compare's Done)
with `previewButtons` / `enterBinding` (pages that press the preview's `.pv-commit`: the People bar, the identity
tool, the Suggested purity prompt), for every preview whose `against` has a warning the accept `geometry` passes (a
same-time conflict with or without offers, other measured geometry, `looks_different`): its override is `.pv-anyway`,
never `.pv-commit`, never primary, no Enter hint, enabled; Enter does the clear take-out if there is one, else says
the missing pick if one is missing, else says "Enter does not confirm over a warning. If you are sure, click
“{button}”" (`tools.pv.enter_warned`, the override's own label) and does nothing. Not a warning, and unchanged: an
earlier human answer's "Proceed: my new answer replaces it" (the person's later answer supersedes, 12.2).

The person (one pending join whose preview has the warning):

| state | event | outcome |
|---|---|---|
| warning shown, offer clear | "Take that tracklet out and join" / Enter | the choice is kept with the pending edit (`memo.takeOut`); the preview is asked again for the batch and shows "First that is taken out (left unassigned), then the two people are joined:" with both sentences, and "Don't take anything out" |
| warning shown, offer not clear | a "Take out the one in P and join" button | as above, for that person's tracklets |
| warning shown | "Same person anyway" (a click) | commit with accept: joined; every pair the warning was about accepted; never cut, never asked |
| warning shown, offer not clear or no offer | Enter | nothing recorded; in place: "Enter does not confirm over a warning. If you are sure, click “Same person anyway”" |
| warning shown | Cancel / Esc / navigate away | nothing recorded |
| batch preview | Commit / Enter | ONE answer: not_this (left unassigned) + the join; the follow-up asks "where do these go?" for the tracklet as for any "Not this person" |
| batch preview | "Don't take anything out" | back to the plain join's preview (the warning again) |
| batch preview, another conflict remains | a further take-out | added to the same choice (both taken out, one answer) |
| any | another selection, other marks, another target | the choice belongs to the request it was offered for: dropped (`preview.asked` compares the requests) |
| any | the recording changes (change bus) | the preview is asked again with the choice; tracklets that changed -> stale, said in place; cancel and ask again |
| committed batch | Undo | the whole answer: the tracklet back in its person, the two people apart again, as before the answer |
| committed "same anyway" | Undo | the join and its accept go; the pass after it cuts only what machine links alone still hold |

The system (copies of the same-time pairs):

| copy | read by | events | how it stays exact |
|---|---|---|---|
| `sametime.pair` (content cache) | every check, status, the warning | detection / flag change | keyed by both tracklets' detections + OUT bits + det_epoch |
| `sametime.pairs`, `sametime.status`, `sametime.components` (identity caches) | the pass, prompts, done | any answer, undo, pass, detection change | valid while the identity is not in `changed_since` |
| `sametime.accepts` (epoch cache) | `_classify`, `open_pairs`, `pair_of` | an answer with accept, its undo, a redo | epoch cache; read fresh inside an attempt; a redo records exactly what the answer recorded |
| `detail.across` / `pairs` / `take_out` in a preview | the page | anything | a preview is valid for one request at one version (12.1); a commit re-runs the check inside its attempt; stale tracklets are refused |
| `memo.takeOut` (the page) | `preview.asked` | the request changes; the change bus | dropped when the request differs; re-previewed on every change; the server checks the requests as any |

### 14.4 What the person sees: existing kinds only (R3, R5, R7)

* **R3, after a withdrawal**: the existing compare prompt (`compare:`; `questions.raise_suspicion`), reason `same_time`,
  its own sentence ("Camera {camera} showed two people at the same moments ({instants} moments, for example at {time})
  inside {name}, so the machine took away the {count} links that held them together. Same person as {name}?") and the
  Suggested page's line "Why this is asked: one camera showed both as two people at the same moments ...". Answers as any compare:
  Same (the join meets the geometry item - accept), Not the same, Not sure, Skip; settled by the compare rule.
* **R5 / R7, what the machine could not cut**: the existing PURITY prompt, reason `same_time`, about ONE pair - the unit
  is the conflict and the answer that holds it, never a pre-selected mass of tracklets. Id `purity:<da>;<db>` (da: a
  detection of the suspect tracklet - the pair's one with fewer clear detections - db: the other tracklet's, at the
  strongest instant). One prompt per person: for a held person, of the groups of pairs held by the same answers, the one
  held by the FEWEST answers (ties: the strongest), its strongest pair; for an odd person its strongest pair. The purity
  view shows the suspect pre-selected and, as its "rest", the two images at that instant side by side (C: the whole
  camera view with BOTH boxes, `GET room?det=&also=`), the line "Camera X shows the selected tracklet and the one below
  as two people at the same moments ... Two people: X Not the same (the preview shows how this person divides and any
  earlier answer that joined them; you say which one was wrong). One person anyway: Y Same.", and "N more overlaps of this person wait on this
  answer". The sentence names the holding answer ("... but an earlier answer (ian, 2026-11-30) keeps them together").
  The view shows a PAIR, so its answers carry the comparison's words and keys: **X "Not the same"** and **Y "Same"**
  (`tools.work.not_same` / `tools.work.same`, the compare card's).
  - **X "Not the same"** (decision A) = the existing `not_this` request with exactly the two tracklets shown
    (`not_belong(suspect | the other tracklet)`, seen = the two detections of the measured instant; no chooser, no
    look-alikes). The person says "these are two people" and MOVES nothing. Its preview shows the answer(s) holding
    them - one statement item (who, when, what they saw), or the existing chain view when several hold it (equivalent
    statements one link, 12.9) - and the person marks the wrong one there; never pre-picked. Then the separation is
    the standing rule's own (`State.separations`, registered by `sametime.separation`; `State._settle` asks it for a
    person's `different` of a not_belong that lies across the identity's measured pairs): if a human path still joins
    two tracklets of a measured pair, that pair's answers are the next obstacle in the same answer (nothing is cut while
    one holds); else R2's ONE cut between the measured sides, with the person's `different` as one more pair (it is
    one of them already when they judged the measured pair). NOT a per-pair minimum cut of the two named tracklets and
    NOT `_carried_along` - the owner's 2026-11-29 rule governs moves made with the tracklet tool; here the machine's
    rule acts on its measurement exactly as it would have without the holding answer. Every other not_belong keeps
    the ordinary settle. Invariant: after the holding answer gives way, the state is exactly what the standing rule
    makes of that identity plus the person's `different`, which its cut satisfies (tested on random mixtures:
    `test_negative_answer_equals_undo_then_pass_then_different_on_held_mixtures`). The preview says it in the unit of
    the decision: "Person 5 becomes two people: N tracklets (M detections) stay, n tracklets (m detections) become a new
    person, as the cameras measured them. Machine links withdrawn: k." (`edit.effect.same_time_apart`; the result
    `edit.result.same_time_apart`), with the earlier answer's item and the room view of the pair above the buttons; no
    fall-off list, no fall-off prompt, no "where do these go?" card (`edits.same_time_negative`).
  - **Y "Same"** = the existing `all_this` across the measurement: the geometry item (the two-parts claim, 14.1
    Accepted), accepted (R4), recorded: "it stands" - settled, never asked again for any pair between the parts.
  - Not sure / Skip as for any prompt. Settled (`prompt/status`, `prompt.settled.same_time`) when the two tracklets
    are no longer in one person, the measurement no longer holds, or an answer in force accepted it; `subject` = the
    suspect, `remains` = "is the highlighted tracklet {name}, although camera {camera} shows it apart from the other one
    at {time}?".
  It replaces the person's appearance purity prompt while open (one purity prompt per person) and holds compares about
  the person like any purity prompt.
* **Imported answers accepted wholesale at import** are asked like native ones (owner: ask again where flagged).
* **The Person page's Pure item** lists the open prompts with reason `same_time` (`prompt/open`: the one source - the
  comparison and the measured pair) and, when measured pairs exist that no open prompt is about yet, "N pairs of its
  tracklets are seen by one camera as two people at the same moments; they come up as questions". The old list of view
  test pairs revealing only `tracklets[0]` is gone.
* `questions._unvouched` (R7; `_vouched` is gone): a suspect is vouched for when people's `same` links join it - a path,
  since "they are all" is a star over the suspects and the rest - to a tracklet of the person that is NOT a suspect;
  links among the suspects alone vouch for none of them, and where an unaccepted measured pair still stands on a
  suspect nothing vouches. Measured on felix 12-23 as it stands (decision E): suspects hidden by a person's link,
  Person 5: 49 of 464 before, 5 now; all 24 people with appearance suspects: 73 of 639 before, 29 now (the 29 are joined
  by people's links to tracklets that are not suspects).
* The Log words the withdrawal: "the machine took away N links: camera X shows two people at the same moments (m:ss)".
  An answer's reply says "Then the machine separated {name}: ..." (`edit.note.same_time`) when the pass after it cut.

### 14.5 Flows (state -> action -> next state)

| state | action | next state |
|---|---|---|
| import: machine links hold a pair, no answer joins it | import | pass: one un-link per person (measurement), comparison if both parts >= 50 clear, a small part unassigned |
| import: an imported answer joins the pair | import | held: nothing cut; one purity prompt (same_time) naming that answer |
| two people A, B | a person joins them, a pair across | geometry item naming every pair and offering the take-out; take out -> one answer: those tracklets unassigned, the rest joined; accept ("same anyway") -> joined, every pair accepted (never cut, never asked); without -> not recorded (NeedsAccept) |
| one person, a pair held by machine links only | any edit touching it | pass after the commit: cut, as at import |
| one person | "they are all" / painted "stays" naming a tracklet of a pair (no rest image apart) | geometry item -> accept -> recorded + accepted; else blocked |
| one person | "they are all" / painted "stays", some rest images apart | those rest images left out, the note; the link made to the others |
| one person | "they are all", every rest image apart | nothing linked: `edit.rest_all_apart` |
| one person | split pieces (split_track belong) across a pair | geometry item, as above |
| answer accepted across a pair | undo it | its links and accept go; the pass cuts what machine links still hold (none when only the answer held it) |
| machine withdrawal in force | retract it | links back; the next pass withdraws them again while measured |
| human answer that cut a machine link across a pair | undo it | the link comes back (undo); the pass after the undo withdraws it again, the reply says so |
| withdrawal in force | a verdict / cut removes the measurement | nothing re-joined; the comparison stays open while undecided |
| person held by an answer | an edit creates a new pair (a "fine" verdict) | still held: cut nothing; the prompt is about the pair held by the fewest answers |
| comparison (R3) open | Same | join with the geometry item; accept -> one person, accepted pairs |
| comparison open | Not the same / Not sure / Skip | a human different / set aside for this user / skipped (compare rules) |
| purity same_time open | X Not the same | statement / chain view; the person marks the wrong answer; it is superseded and R2's one cut between the measured sides follows in the same answer (another holding answer: asked next, nothing cut); one answer, one undo |
| purity same_time open | Y Same | geometry item (every pair between the two parts) accepted; settled ("it stands") for all of them |
| purity same_time open | Not sure / Skip | set aside for this user |
| a superseding answer | undo | the held answer is in force again; the prompt open again |
| two authors | either answers | the existing other_author item / `overrides()`; prompts are per state, not per author |
| any page open | a pass withdraws (by another session or the admin) | the epoch moves; the next prompt/status and the Person page's refresh show it; a stale edit is refused as stale (12.1) |

### 14.6 Existing recordings: the same pass, widest scope (admin)

`POST /api/r/{recording}/admin/same-time/plan` (no body) -> `{fingerprint, epoch, counts {cut, held, odd}, items: [per
person: status, pairs, accepted, measurement (camera, tracklets, instants, heights, t, example), time; cut: links [{edge,
rule, score}], sides [{tracklets, clear}], comparison; held: [{statements [{evidence, author, ts, kind, source}], pairs,
measurement}], waiting, asked {statements, measurement}; odd: measurement], plan_s}`. Show only; the plan is kept with
the State. `POST .../same-time/apply {fingerprint}` applies exactly that plan under the recording lock (`reconcile.hold`:
changing requests get `recording.locked` meanwhile) after a backup (`reconcile.snapshot` into
`<data root>/_backups/<recording>.before_same_time-<YYYYmmdd-HHMMSS>/ws/`: the database by SQLite backup, arrays linked);
409 `same_time.stale` when anything was stated since the plan (plan again), 404 `same_time.no_plan`. Returns `{backup,
withdrawn: [{identity, evidence, links, measurement, parts, dets_changed, raised}], comparisons, held: [{identity, asked:
[statement ids]}], odd, skipped: [{identity, why}], changed: {identities, dets}, apply_s}`. Idempotent (a second plan
lists only held / odd people). It never supersedes a human answer: held people are only put to the person (14.4). Open
pages: each withdrawal is a commit (epoch, listeners); the Suggested page's next `prompt/status` / `prompt/next` and the Person page's
next read show the new state; an edit prepared on the old state is refused as stale.

### 14.7 Measurements (scratch copies, 2026-11-30)

* felix 12-23 with answer 1670/1671 undone (`sim` copy): plan in 4.1-5.6 s over 210 people with 2+ tracklets: `cut` P5
  (1,051 pairs; withdraws exactly the 2 `import:assoc` links 12502, 22184; parts of 2,294 and 1,034 tracklets, no
  fall-off, 119,072 detections change person; one `same_time` comparison P5 / 13934), P10 (2 links 4626, 22627; a part
  of 168 detections, 0 clear: no comparison, left unassigned), P6 (1 link 5395; 35 detections, 3 clear: no
  comparison); `held` P4 (1 pair, held by 316 - its equivalent 915 is one link in the preview). Apply 0.08 s; a second
  plan: P4 held only; `verify` ok.
* Stability on the `sim` copy after the withdrawals: reconcile's plan (556 s, show only) proposes 96 adds, none of them a
  withdrawn link and none joining the two people of a withdrawn pair (its adds meet `sametime.check`); the join
  decision's appearance pass (it withdrew 26 bridges of its own) re-joined nothing; the rule afterwards: P4 held only.
* felix 12-23 as it stands (1671 in force): `held` P5 (1,051 pairs, 14 groups of holding answers, all through 1671;
  the prompt is about the group held by 1671 alone: 7 pairs, the strongest 461 instants on felix-0), `held` P4;
  `cut` P6 and P10 as above. Nothing cut on P5.
* felix 12-22 (native): 310 people with 2+ tracklets, nothing withdrawn, nothing asked (0.8 s). golden @refix: 32,
  nothing withdrawn, nothing asked (1.2 s) - statement 119 (flagged only through cameras 5/6 by the 3D test) is not
  asked: only the view test makes a pair.
* R4: answer 1670's actions replayed on the `sim` copy as a page would send them now: `NeedsAccept` with ONE geometry
  item, with or without every statement accepted; nothing recorded.
* Injected mixtures (the audit's harness on golden: two reference people, k = 1, 2, 3, 5 machine bridges, links as
  they are or all machine; 624 trials) with the implemented rule: the two people separated in 624 / 624; detections
  cut away from a true person 32,439 of 3.86 M per variant set (the audit's sketch 34,776); trial by trial 595 equal, 16
  better, 13 worse (by at most 333 detections) - the difference is only which of two equal-value minimum cuts is taken
  (here the one moving fewer detections, as every cut of the State; the sketch took an orientation-dependent one).
* Timings, felix 12-23 copy, side by side with a947e10 on the same machine and load (medians / max, ms; two rounds,
  the machine was busy): prompt/next 313 / 1,143 vs 330 / 720 and 477 / 1,324 vs 472 / 858; prompt/open of P5 52 vs
  70, 70 vs 80; what is left (done, page) 2.7 vs 2.5, 3.6 vs 4.5; preview of a "they are all" (standing check inside,
  under the lock) 31 vs 41, 32 vs 52; commit of a "not this person" 80 vs 99, 104 vs 156 (of which the pass after the
  commit, outside the lock: median 15, max 101 ms); undo 55 vs 94, 146 vs 114. Memory 3.0 vs 3.03 GB. The whole-
  recording plan: 2.8 s cold, 0.01 s warm. When the pass must compute a cut on a big person (P5: the greedy
  orientation's cuts plus the final one, 4-5 s) the reply waits for it outside the lock.

### 14.8 The negative answer on a held person: decided (orchestrator, 2026-11-30)

Before decision A, "Not this person" on felix 12-23's Person 5 ran the ordinary not_belong settle: its preview showed
answer 1671 and then 186 machine links cut, Person 5 broken into 19 people, 232 tracklets falling off. Now (14.4 X "Not
the same") on the same copy as it stands: the preview (3.1-4.5 s under the lock: R2's orientation cuts) says "Person 5
becomes two people: 2,294 tracklets (150,992 detections) stay, 1,034 tracklets (119,072 detections) become a new person,
as the cameras measured them. Machine links withdrawn: 2." with answer 1671 as the one statement item; the commit
supersedes 1671 and withdraws exactly the 2 `import:assoc` links of the as-imported repair (12502, 22184): the same two
people as the repair of the `sim` copy (2,294 / 1,034 tracklets, no fall-off), `verify` ok, ONE answer; its undo restores
1671 (status as before) and Person 5 whole (3,328 tracklets), `verify` ok. What differs from the as-imported repair:
answer 1670's own cut and its `not_belong` (1672) stay in force (the repair's copy had 1670 undone, so that cut was
re-joined there); 1671 is superseded (it comes back on undo) instead of undone; no `same_time` comparison is raised
(the person has just said "not the same"); the withdrawal is the answer's (cut_by = the answer), not a machine row.
The reply is not held for the follow-up pass (4.7 s state, the pass after it pending). Person 4 (316 / 915 equivalent,
one link): preview 0.2 s, "Person 4 becomes two people: 1,410 tracklets (124,895 detections) stay, 13 tracklets (801
detections) become a new person. Machine links withdrawn: 2." with "2 earlier answers would be replaced" (reviewer: 2,
both may be right: split it first); commit supersedes 316 and 915 together, withdraws links 3247 and 22604, 0.07 s;
undo restores both, `verify` ok (before: 34 tracklets falling off, 523 detections).

## 15. What happens to the others: one partition when a person moves something out (built 2026-12-01, branch `others`)

Owner (2026-12-01): "When a user says to split the tracklet out, we can present them with a list of other machine-linked
tracklets and let them choose to either follow the tracklet they moved, become unassociated, or stay. [...] if that
default goes against a human-specified previous answer, you can put the conflict resolver widget under it. Then they can
approve the whole operation." Approved after the mock-up: "Yes you can finish the bulk move as presented with your
suggestions." Conditions: (1) "follow" is never a human statement about tracklets the person did not see; (2) the choice
is per GROUP formed by evidence, with a default and images; (3) "unassociated" lands in Unassigned. Decisions of
2026-12-01: below, each where it applies.

### 15.1 The model
* **One partition.** A moving statement (a person's `not_belong` whose `different` lies inside an identity I: Not this
  person, Belongs to, a painted split's leaving part, a track split's later part, a same-time X) divides I into classes:
  **A** = what the person selected, closed over people's `same` links (what earlier answers join to it moves with it),
  plus its **followers**; **S** = the person; **U** = unassigned; **apart:k** = each part of the rest that falls apart
  without what moved. It is realised by withdrawing EXACTLY the machine links whose two ends are in different classes
  (`cut_by` = the statement) and putting a machine `different` (source `machine:direction`, owned by the statement,
  never human) at the same two detections: no machine rule - a reconcile's rerun, the grouping, a follow-up attach -
  re-joins across the person's direction, a person's later join overrides it (a machine `different` gives way to a human
  join), undo takes both away with the answer. Nothing is ever linked by a direction: a follower with no link to what
  moved ends on its own and the preview says so. Links inside U are kept (pieces stay together as the machine had them;
  each is a box in Unassigned, picked up by the suggested groups of 12.11).
* **Defaults = the released rules**, so the released behaviour is the special case: measured sides (`State.separations`
  'cut', 14.4) - the side of R2's cut holding what moved follows; otherwise what the minimum cut would carry along is U
  (2026-11-29). An answer without choices withdraws the same links as before, link for link (tests); `_carried_along` and
  the separate same-time branch of `_settle` are gone: `State._others` / `_others_fix` is the one mechanism. The
  unattended same-time pass is the same partition with only the measured default and nobody to ask (`sametime.enforce`).
* **Groups** (disjoint, unions of people's-link components - a choice never splits what a person's answer joins):
  `measured` (default follow), `only_through` (one group per PIECE that nothing but what moved held to the person:
  default on its own), `mostly_through` (U whose own links to the rest the cut took; unassigned, may stay), `held`
  (joined by people's answers to the rest seen in the person's MAIN part; default stay; sending it away puts the
  resolver under the group), `linked` (other machine links hold them to the person; default stay). Precedence by the
  model: a tracklet joined by a person's answer to the main part's rest is connected to it, so it is never a piece of
  its own; one joined to a rest image in a part that fell apart is in that part (`only_through`, never `held`).
* **Pieces and the main part (owner, 2026-12-07).** Without what moved, the person may fall into parts: the parts of the
  staying side and the pieces that hung on what moved alone (no link of their own to the staying side). They are ONE
  kind to the person - "Held to X only by what you moved" - one group each, largest first, every option the links allow
  (follow with a link to what moved and no measured pair against it; "Still X" as the person's own statement, Decision
  3; on its own). The LARGEST of them (most detections) is the main part: it stays the person and keeps the number and
  name. Why: until 2026-12-07 a piece hanging on what moved (`only_through`, unassigned) and a part of the rest cut off
  by it (`rest_split`, a separate person, never follow) were told apart by whether they held an image the person had
  been shown as the person, and the main part was the one holding most of those images; with hundreds of tracklets
  on the screen nobody remembers which images those were, so the headings drove defaults the person could neither
  predict nor check. Unassigned and a separate person end the same way in the State (a component of its own: under
  People, or Unassigned below `PEOPLE_MIN_CLEAR`), so "on its own" is one choice. Old rows keep `rest_split` as their
  recorded reason (its words are those of `only_through`).
  Options from the links that exist (follow needs a link to A, stay a link to S). Look-alikes (13.2) are not a group:
  the pre-ticked rows are the person's selection (seen, their statement), shown once, in the viewer.
* **Decision 1 (owner, 2026-12-01).** "Joined only / mostly through what you moved" stays UNASSIGNED by default (the
  2026-11-29 rule) although injected mixtures favour follow (15.3: 99.9 %); to be revisited when real "Not this person"
  answers can be replayed: `python -m de2.others_measure DATASET --data-root <scratch root>` reruns the replay.
* **Decision 3. "Still <name>"** for a piece (`only_through`; until 2026-12-07 a `rest_split` part): the person's OWN statement (a human `belong` row in the same
  answer, `action.still` = the group key) between the part's images shown in its box (`samples`) and the person's
  summary images shown next to the choice (`others_seen`, at most 3 in the main part); offered only when both have
  some, else the button says why. Until 2026-12-03 it used the rest sample on the screen (up to 80 images), which tied
  the part to every tracklet those touched (owner: narrowed, as for splits). The same holds for "Stay" on a group nothing holds to the person but what moved (only through / mostly through
  with no machine link to the rest; owner, 2026-12-03): the statement is made of the group's images shown in its box
  (`samples`) and the person's summary images shown next to the choice (`others_seen`, at most 3 in what stays the
  person) - never the rest sample, which would tie the group to every tracklet it touches. `stay_person` marks such a
  group (the page fetches the summary images), `stay_said` that "Stay" is offered as that statement.
* **Decision 4 and its scope.** For a MOVE (a request with a rest shown as the person: Not this person, Belongs to, a split's leaving part) the number and name follow the part holding that rest; for a COMPARISON of two shown things (the request says `compare`: a same-time prompt's X "Not the same", whose two images are the two bodies at the measured instant, neither shown as "the person") the larger part keeps them, as every machine path does; its summary reads "Person X divides as you said: N tracklets keep the number and name, n become a new person" (`edit.others.summary_compare`). Mechanism, for moves:
  The number and name stay with what is left of the person - the main part (the largest piece, see "Pieces and the
  main part"; before 2026-12-07 the part holding the rest the person SAW as the person) (`_assign_ids` `keep`: the
  person's move only), not with what moved even when it is larger; the summary says so when the moved part is larger
  (`edit.others.name_stays`). Every machine path (the same-time pass, the grouping, reconcile, attaches) keeps the
  larger-overlap rule (nobody saw anything). Undo gives the number back to the part that held it (`keep_back`).
  Consequence to note: in a same-time prompt the "rest" is the measured other tracklet, so its side keeps the name
  (on a same-time prompt this does NOT apply: it is a comparison - Person 4's 1,410-tracklet part stays Person 4).
* **What one answer records.** The action keeps `others: {group key: choice}` and `others_exact`; the row's
  `result.others` keeps `follow_z` / `unassoc_z` (the decided sets as detection ids, packed like `verdict_range`), counts
  and per group key, reason, default, choice, size. A redo replays the SETS (`_others_z`), never the groups; "Still" is its own row and replays itself. Group keys = a digest
  of their tracklets' first detections; a commit with `others_exact` naming a group that is not there, or missing one,
  is `edit.stale`. Decided once per statement and identity (earlier answers that give way later in the settle only
  remove human links). Batch planning (12.11) is untouched (a not_belong inside one person is never batched).
* **A split's statements are about its tracklet only** (owner, 2026-12-03). Its not_belong is between the leaving
  part and the parts of the same tracklet that stay; the person's other images on the page go with it as
  `person_seen`: during the settle they are scaffold links (the partition's side that stays the person, exactly as a
  side b was), never the end of a chain of earlier answers, and they are dropped afterwards - the move is held by the
  partition's machine:direction links. A part that stays is "this person as shown" (the person's card images in the
  split session), as a part that goes is "that person as shown". Why: the rest sample stood for the person as it was;
  a person with a not-yet-split tracklet (felix 12-23, person 7: felix-5 14:27-14:30, partly person 17) froze that
  mistake into two human statements of an unrelated split, which then blocked the fix as "an earlier answer" and a
  chain. Old splits: `State.narrow_split_statements` (`python -m de2 narrow-splits DATASET [--apply]`), one logged
  `narrow` row, not retractable; the narrowed rows keep `payload.narrowed.b_before`.
* **A move's statement is about the person as shown with it** (2026-12-07, the owner's go-ahead on the felix 12-22
  case). "Not this person" and "Belongs to" state `not_belong` between what moves and the person's card images that the
  edit bar shows with the pending edit (`card`, at most `EDIT_CARD_MAX`, never an image of a selected tracklet); the
  rest of the person on the page goes with it as `person_seen`, exactly as for a split: scaffold during the settle, the
  partition's side that stays, dropped afterwards. Why: felix 12-22 answer 313 ("Not this person" on a felix-3 tracklet
  of a man in an olive jacket inside Person 51) recorded human `different` links to all 14 Person 51 tracklets on the
  screen, two of them the olive-jacket man himself in felix-2; those false statements then kept him in Person 51 as an
  earlier answer. A comparison (`compare`) keeps its two shown bodies as the sides. Without a card (none left outside
  the selection) the move records no human link and is held by its machine:direction links. Moves made before this
  rule keep their links (not narrowed). An action whose `person_seen` filters to nothing stores none, so its redo is
  the same action.
* **Splits.** A painted split or a track split whose leaving part a not_belong of the same answer moves: the cuts are made first, the moves next (their partition meets the cut's own `different`: `then_moves`), the rest of the answer after; and when the leaving part is apart already (all its links hang on it), the partition is still made over the two persons that held the one person (`_apart_already`), so what hangs on the part alone is shown and, by default, becomes unassigned instead of being carried along silently (before this release a split carried it with the part).
* **The direction is machine evidence.** Each withdrawn link gets one `different` at the same two detections, source `machine:direction`, owned by the answer (`evidence` = the moving statement). It is NOT human evidence: no footprint, never an earlier answer in a preview, never in `overrides()`; `_settle`'s rule "a machine `different` held inside by human links gives way" applies, so a person's later join across it is applied without asking (it is cut by that join); a machine merge meets it like any `different` and is refused (reconcile, grouping, follow-up attaches); undo removes it with the answer; the proposers and the suggested groups read only HUMAN `different`s, so "the machine said different" is never a reason shown to anyone. Count = withdrawn links (Person 5's X: 2; golden's 2434/86 move: 17): rows in `edges` and one adjacency entry per end. Considered instead: consulting the answers' recorded sets in the machine-merge check - exact too, but a second standing structure the caches would have to follow; the edge reuses the existing `different` semantics and the journal, so it is the simpler exact one.
* **Redo accepts nothing the answer did not accept** (docs 14.1). A redo is the state as it was before the undo: it reproduces the answer's effect (its checks pass as they passed then) and records exactly the measured pairs THAT answer recorded as accepted (`accepted_conflicts_z`) - none when it recorded none, so its conflicts stay held and are asked about, as they were. Refusing with a needs-accept preview was the alternative; it would make redo something other than "as before". Accepts are recorded only for a person's own answer given now (`source human`), never for an imported statement.
* **An already-apart move** (the split case below) cannot have a `held` group: anything joined by people's answers to the person and linked to what moved would connect them, so they would not be apart; the code resolves one like the other path all the same.
* **Old requests** (no `others` field) keep the released result including fall-off prompts; every page sends the field
  since this release, so that path remains for API compatibility and the tests only.

### 15.2 The page (preview.js `othersView`: the edit bar, the split session, the track split, the Suggested page's same-time X)
One section under the preview, only when there are others: per group the reason in words, tracklets / detections /
cameras / time, four images for looking, the three-way choice with the default marked (an impossible option disabled,
saying why - in its tooltip, and a measured pair or a card image in the group also as a line in the group), "Look inside (n)" (rows with images; ticking one selects that tracklet in the viewer: the person's own
statement, as the pre-ticks; if its image is no longer on the screen the bar says so and offers "Show them" instead of
Do it). A LARGE group (it moves more detections than were selected, or >= 1,000) is drawn first with a warning; groups
that change nothing are ONE folded line (decision 6) - never a `linked` group carrying detections (decision 2: it is the
moved person about half the time in mixtures; shown with its images). A resolver under a group: the existing statement
item / chain view, its closing link reading as the person's choice ("your choice: they become unassigned"). One summary
in the unit of the decision ("Person X keeps N tracklets (M detections); you move n you selected (...); k go with them;
u become unassigned; l machine links are taken away" + what earlier answers joined + whose name stays), "Do it: with k
that follow". No prompt for what became unassigned (decision 5: it was shown before Do it).
The rest the page sends as the person is read once per selection (a re-preview after a choice names the same groups); a choice whose group is not there any more is said ("the groups changed: N choices no longer apply"), never applied silently.
**The person's choice for a group is what happens to it** (2026-12-08). A group may hold tracklets the page showed as
the person: (a) only on the screen (`person_seen`, a scaffold end) - "goes with what I moved" then moves it, and its
scaffold link is dropped when the partition is decided (`_others`): where the person is never stands against the
person's own choice (before: the group was silently left behind, or the preview failed with "no link to cut" when
another piece was larger - felix 12-23); (b) one of the card images the answer names (a human `different` of this very
answer) - "goes with" is not offered (`said_apart`, said in the group: to move it too, tick its tracklets), since the
answer would contradict itself. A request may carry choices for up to `config.OTHERS_MAX_GROUPS` groups (the partition
has no cap; a commit names every group shown).
**A preview that cannot be had** (the server failed or was not reached, or refused the request) is said in place of
the preview with "Try again" and, when the person changed a group's choice, "Try again with the suggested choices for
the others"; the pending edit, the selection and the destination are kept.
Admin: the reconcile page has a same-time panel (plan, then apply with the plan's fingerprint) - the pass is this
mechanism with nobody to ask.

### 15.3 Measured (scratch copies, 2026-12-01; `de2.others_measure`, scratchpad `others/`)
* Injected mixtures, golden (two reference people joined by 1-3 machine bridges, one tracklet of the smaller moved; 162
  joins): measured - follow 586,590 / 586,819 labelled detections are the moved person (1.000), held stay 0.999, linked
  stay 0.99; without the measurement - only_through (default unassigned) 436,190 / 436,286 are the moved person,
  mostly_through 0.999, linked (stay) 0.48.
* Real answers replayed (`others_measure`): golden 7 (held stay 23,253 / 23,253, linked stay 2,259 / 2,259), felix
  12-23 1 (no groups), felix 12-22 none.
* Sizes (random moves on the largest people): felix 12-22 (native) linked median 3 tracklets in 93 of 96 moves,
  only_through median 25 (max 166), rest_split median 161 (max 579); felix 12-23 held median 46, only_through 18 (max
  114); golden rest_split 26.
* Time under the State's lock: random moves - felix 12-22 preview median 11 ms / p90 39 / max 154, felix 12-23 26 / 62 /
  812, golden 3.6 / 7.7 / 60; Person 5's same-time X (felix 12-23, 1,007 followers): preview 1.9 s -> 1.2-1.3 s (the
  orientation's ~200 cut values now on one network built once, `graph.CutNetwork`, bit-identical values), commit 1.35 s,
  undo 0.07 s (final code); ~93 % of preview and commit is the orientation's 198 max-flows (one per colour component and side) over Person 5's 3,328-tracklet graph, ~6 ms each; Person 4: 0.3 s / 0.3 s / 0.1 s. What bounds it: one max-flow over the whole identity per colour
  component of the measured pairs (99 on Person 5).

## 16. A new calibration for an imported recording (built 2026-12-01, branch `recal`; `de2/recalibrate.py`)

Owner (2026-12-01): a new calibration was adopted; golden's 3D must be recomputed before export, with every human answer
kept exactly. An IMPORTED recording (no pipeline) reads its calibration from `source.json["calibration"]`: a data_management
calibration VERSION (the version the old workspace's file is, resolved at import or by `dm-migrate`; a verified local
copy; section 18); the generation-change path of 2.2 does not reach it (no `pending`, no decision). This is the
operation that does, built from the body of `pipeline/change.rebase` with the calibration as the only input that moves.

### 16.1 The state, how it changes

* **One machine statement** (`switch`): `State.change_detections(update=None, source_update={calibration: new,
  calibration_imported: old (kept once)})`, kind `detections`, source `machine:calibration`, context
  `{recalibration: {old, new, id}}` with both descriptors (path, sha256, size, mtime_ns). Nothing in the detection
  table changes; the statement moves `det_epoch` and records "everything changed" (5a), and source.json is staged with
  the arrays (crash-safe, roll-forward at open).
* **Then the machine rules that depend on geometry**, in change.rebase's order: `reconcile.plan` / `apply` (every
  machine link re-checked by the State's checks with the new cameras - seen apart, two poses, inconsistent; lone
  tracklets attached again; the join decision and its comparisons; human links are never touched), `sametime.enforce`
  over every person (the view test is in image pixels and does not depend on the calibration; run for what reconcile
  changed and, as change.rebase does, for all), `State.verify`.
* **Plan, then apply exactly as shown** (the same-time admin panel's pattern, 14.6): `plan(state, path)` validates the
  file, takes `reconcile.snapshot` (the recording stays usable; nothing of it changes), runs the whole sequence on the
  copy and returns the difference with a fingerprint = sha1(`reconcile.fingerprint` (every statement and status), the
  calibration in use, the new file's sha256). `apply(state, fingerprint)` refuses unless that is still the recording's
  (`recalibration.stale`) and the file's bytes are unchanged (`recalibration.file_changed`); waits for answers'
  follow-ups still committing (`recalibration.busy` after `RECAL_FOLLOWUP_WAIT_S`); takes a backup
  (`reconcile.snapshot` into `<data root>/_backups/<recording>.before_recalibration-<YYYYmmdd-HHMMSS>/ws/`: the database
  by SQLite backup, the arrays and source.json linked - they are only ever replaced, never written in place); makes the
  switch in the same hold of State.lock as the checks; applies the PLAN's reconcile difference (the same items,
  revalidated: on the same state they all stay open) instead of computing it again; runs the same-time pass and verify;
  then compares `digest` (every identity's tracklets and the active edge ids) with the plan's and records `exact`. A
  record goes to `<workspace>/recalibrate/<id>.json`.
* **Validation** (`validate`): imported recordings only (`recalibration.pipeline`: a pipeline workspace decides its
  calibration in its own stage, 2.1 - see 16.6), nothing pending, a readable file in the same frame conventions as the
  one in use (canvas, convention, output resolution, padding, scale, world units: `recalibration.other_frame`), every
  camera of the recording with K 3x3, a lens vector OpenCV takes (4, 5, 8, 12 or 14 terms), rvec / tvec of 3, finite
  (`missing_cameras` / `bad_cameras`), not the file in use (`same_file`). The v12 files are in the engines' schema:
  D has 14 terms of which the last 9 are 0 (a 5-term model written in the rational layout); `data_engine.geometry.
  load_calibration` and OpenCV take them as they are - no conversion.
* **Undo** = a recalibration back to the previous file (the panel names it; the rules run again, so the people are what
  the rules make of the old cameras with every answer since - not a time machine). A bare retract of the switch (Log) is
  refused (`recalibration.use_panel`): it would restore source.json without rerunning anything. The backup is the
  safety net (restore = stop the server, copy the backup's `ws/` over the workspace).

### 16.2 Invariants (and the test that holds each, `tests_de2/test_recalibrate.py`)

* Human evidence is append-only and never altered: every human row (id, kind, status, payload) is identical before and
  after (`test_plan_changes_nothing_and_apply_does_exactly_the_plan`). Only machine links are withdrawn; machine merges
  still meet human `different`s and every check. A held conclusion that the new geometry contradicts leaves the human
  answer standing: two tracklets a person joined stay one person and their human links stay active while the machine
  links around them give way (`test_human_answers_stand_and_machine_links_give_way`).
* The plan changes nothing (digest, source.json, the log, human rows) and removes its copy; apply does exactly the plan
  (`exact`), records the old and new descriptor and sha256 in the evidence, takes the backup (same test).
* Apply refuses a state that moved since the plan or a file that changed, leaving the recording as it was and unlocked
  (`test_apply_refuses_a_moved_state_or_file`); validation refusals (`test_validation`).
* Locked while applied, no deadlock: the lock marker is set for every step, including the ones that run without
  State.lock; two background threads running the follow-up's same-time pass, locked reads and positions all the while
  never block it (90 s deadline with a stack dump) (`test_locked_while_applied_and_no_deadlock_with_background_passes`).
* Undo is a recalibration back; the switch alone cannot be retracted (`test_the_switch_cannot_be_retracted_alone_...`).
* Publishing describes the calibration the positions were made with (`test_publish_*`, 16.5).
* The Admin routes: admin only, refusals at once, plan then apply through the background job (`test_admin_routes_...`).

### 16.3 Every cache that depends on the calibration, and how it is invalidated by construction

The switch is a detection-table change, so the 5a discipline applies whole: `det_epoch` moves (every content cache keyed
by it is unreachable), `changed_since` says "everything" (every identity and epoch cache is invalid). On top of that,
deny by default: `Registry.reset(KEEP_CACHES, KEEP_OBJECTS)` empties every registry cache and drops every per-State object
except those listed, each with why it does not depend on the cameras; a cache added later is emptied unless someone lists
it. What depends on the cameras, by name:

| Cache | Keyed by | After a calibration change |
|---|---|---|
| `geometry` (registry object: cameras, ray cache, room bounds, torso memo) | one per State | dropped and closed; built again from source.json |
| `geometry.positions` (content) | group's usable dets, bad_pose bits, `det_epoch`, and now the cameras' digest `Geometry.cal_key` | emptied; a value of other cameras can never be found again (cal_key), even by a thread still holding the old Geometry |
| `geometry.identity_key` (identity) | identity, stamped; its value is the group key incl. cal_key | emptied; a key of other cameras is not used (`positions` checks cal_key) |
| memo on disk `cache/positions/memo_*.npz` | detections' content keys; folder fingerprint `memo.json` = source.json's calibration descriptor, gates, key format | the next Geometry deletes the shards (fingerprint differs; `memo.json` is replaced, never written in place: a snapshot may link it); a closed Geometry writes nothing (`_closed`) |
| rays on disk `cache/positions/rays_*.npz` (the web server's `RayCache`) | detections' content keys and cameras, checked at every read; the cameras' digest per shard; the memo's folder fingerprint | deleted with the memo shards (fingerprint differs); a shard of other cameras is never taken; a closed cache writes nothing |
| `geometry.measure` (content) | both groups' usable dets, bad_pose bits, `det_epoch`, spans, `cal_key`, `MEASURE_VERSION` | a value of other cameras is never found (cal_key) |
| memo seed `import/tracks3d.npz` (the old round's triangulation) | detections | used only while the calibration is the import's (`geometry3d.seed_path`, `calibration_imported`) |
| `propose.index` (object: first / last measured position per identity), `propose.attach`, `propose.links`, `propose.descriptors` | object rebuilt when its Geometry differs; identity caches | dropped / emptied |
| `questions.*` (links, attach, memo, purity, same_time_prompt, change_*), `groups.*` (3D votes, briefs, strong), `done.*` (suspicions, timelines), `sametime.status` / `components` / `multi` / `accepts`, `looks.table` | identity / epoch | emptied (and invalid anyway) |
| the State's checks (`seen_apart`, `inconsistent`) | computed from the Geometry as it is | the new cameras |

Kept (`KEEP_CACHES`): `looks.*`, `decide.looks`, `suspects.vectors` (appearance), `groups.tracker` / `frames` / `crowd`,
`done.span`, `state.replaced` (detection table), `sametime.pair` (the same-time measurement is in image pixels). Kept
objects (`KEEP_OBJECTS`): the follow-ups, the groups worker, the questions' engine (users' sticky references and asked
rows; its values live in registry caches), thread bookkeeping, this operation's job and plan. Not recomputed: the dense
appearance vectors (a GPU job; the old round's depth order was used only to blank other people) - stated, not a cache.
Outside the registry nothing depends on the cameras (5a's allow-list: detection stores, rendered JPEGs, file tables).
Enforced: `test_no_geometry_dependent_value_survives_a_calibration_change` (after a warm-up of positions, checks,
same-time status and proposers: only listed caches kept, Geometry rebuilt, every position equals a fresh computation with
the new cameras and differs from the old, a reload gives the same, memo.json names the new calibration),
`test_keep_lists_name_caches_that_exist`, `test_a_closed_geometry_writes_nothing_to_the_memo`, and 5a's tests with the
new key (`test_cache_discipline`).

### 16.4 What the admin sees (Admin -> Calibration, imported recordings only; routes `admin/recalibration*`)

The recording's version (id, sha256; "matched by content" with the recording file's own sha256 when its file was the
version plus the old engine's note) and the import's when different; from data_management: the dataset's ACTIVE version
and whether it differs ("Active differs: ... This recording keeps its own until you switch it here"; data_management
unreachable: said, the recording keeps working with its verified copy), and the dataset's versions as the choices of
**Switch this recording to version** - no path is typed (`POST admin/recalibration/plan {version}`; the version is
resolved and copied through `de2.dm_adapter`, verified by sha256); **Show the plan** (a background job on a copy;
progress shown; refusals at once: `dm.unknown_version`, `recalibration.same_file`, ...); the plan: old -> new version and hash; machine links taken away
by reason and added by rule, links separated by the same-time rule, supporting links; people that would split / join,
detections changing person, and per person why (the reasons of the links that moved); new questions for people; 3D
positions, the people's median share of moments with 3D, 3D jumps (> 4 m/s); reprojection error per camera (median / p90,
before / after); per large person the share of moments with 3D; human `same` answers the new geometry measures as two
(16.6); the time. **Apply exactly this plan** (background job, the recording locked meanwhile: changing requests get
`recording.locked`); the result line (by, when, from -> to, exact or not, backup) and the undo sentence. CLI:
`python -m de2 recalibrate DATASET VERSION [--apply] [--backup-root DIR]`. i18n: `recal.*`, `recalibration.*`.

### 16.5 Publishing reads one calibration

`publish._inputs` took the descriptor from the OLD workspace's `calibration/calibration.json` while the Geometry read
source.json's path; after a recalibration the draft would have described another file than its positions. Now both read
source.json, and `build_draft` asserts source.json's sha256 = the file's bytes now = the Geometry's own descriptor
(`publish.calibration_mismatch`). The published calibration descriptor names which calibration made the labels
(`publish.calibration_identity`, from source.json's descriptor): `version` and `sha256` (the contract), `match` and
`file_sha256` (for a recording made with the version plus the old engine's note: its own file's sha256 beside the
version's), `base_version` (a candidate's), `file`. No sidecar file is read. A descriptor without a version (recorded
before the boundary, not migrated) names no version and blocks publication (`publish.blocked.calibration_unregistered`).

### 16.6 Open (owner's decisions)

* **Human answers the new geometry measures as two people** are listed in the plan, never changed, and not re-asked: no
  existing prompt kind fits a 3D (not same-time) contradiction inside one person. Options: (a) leave them listed (now);
  (b) raise the existing purity prompt for the pair with a new reason; (c) a reconcile `keep` row.
* **Pipeline workspaces**: the same operation could serve them (one Calibration panel for both kinds), but their
  calibration is a DECISION against data_management's resolved base with a write-back at publication; a chosen
  per-recording file would bypass the mount check. data_management's default became v12 on 2026-12-01: de2 never asks
  for it at run time (the server does not import data_management; the calibration stage's fingerprint is its decision
  only), so nothing changes until a pipeline calibration stage reruns, which would then resolve the golden default (no
  per-recording file) - see the 2026-12-01 report.
* **What the calibration causes vs what any reconcile would do now**: built (16.8).

### 16.7 Measured (scratch copies, 2026-12-01; CPU, 4 threads; scratchpad `recal/`)

New files: golden `v12_static_S9all.json` (714c54e2), felix 12-23 `v12_static_S9all_felix_20251223173052.json`
(128a7d5b); in use before: the old workspaces' copies (golden 822b3aab = v5_tracks_ransac, felix 8aa8239b).

| | golden @refix | felix 12-23 |
|---|---|---|
| plan / apply / verify | 75 s / 3.1 s / 0.1 s (the web panel: 77 s, apply in the background, exact) | 450 s (reconcile plan ~200 s, after-measures 116 s: the memo is cold for the new cameras) / 17.8 s / 0.5 s |
| exact (apply's result = the plan's) | yes | yes |
| machine links taken away | 10 (3 seen apart, 7 cameras disagree) | 16 (cameras disagree) |
| links added | 2 attach (+5 supporting) | 96 attach (+3 supporting) |
| join decision (appearance, inside reconcile.apply) | nothing | 22 bridges withdrawn, 22 two-looks + 1 moves-and-looks-alike comparisons raised |
| same-time rule | nothing | nothing (1 person held, as before) |
| people split / joined, detections changing person | 4 / 2, 3,948 (6 people) | 31 / 19, 3,497 (127 people) |
| 3D positions | 82,315 -> 82,933 | 440,598 -> 439,543 |
| 3D jumps (> 4 m/s) | 152 -> 142 | 678 -> 566 |
| people (>= 50 clear) median share of moments with 3D | 0.994 -> 0.991 | 0.331 -> 0.063 (bimodal: many small people near 0; the 25 largest unchanged within 0.002) |
| reprojection median / p90 px, every camera | better on all 7 (cam 6: 3.58 / 6.29 -> 2.52 / 4.47) | better on all 7 (cam 6: 4.04 / 6.53 -> 2.71 / 5.04) |
| human `same` answers measured as two | 3 -> 2 (statement 119, flagged through cameras 5/6, no longer) | 2 -> 2 |
| caused by the calibration (vs a reconcile of the same state with the old file) | none of the 12 link items is new; it AVOIDS 3 removals on Person 16 (its 3D share 0.013 -> 0.112) | 5 new (4 attaches, 1 removal on Person 17), 7 avoided (4 attaches, 3 removals); 107 of 112 the same |

Golden's largest change, Person 3 losing 3,760 detections through 3 seen-apart removals, is a reconcile of today's
state, not the calibration (it is in the old-calibration baseline too). The v12 files' D vectors have 14 terms (last 9
zero): loaded as they are.

### 16.8 The plan in two parts: what any re-run does, what the calibration causes (2026-12-01)

State fact: an imported recording never had its machine rules re-run, so a re-run on today's state has changes of its
own (pending debt), whatever the camera file. The plan therefore runs, in the same background job, a BASELINE: the same
rules (reconcile, the join decision, the same-time rule) on a second copy with the calibration in use (`_baseline`). The
changes of each run are compared as items (`_changes`: a reconcile link item by op, rule and its two tracklets; a person
the join decision split; a person the same-time rule separated) and the plan's `cause` says:
`independent` - in both runs: "would happen with any re-run of the machine rules today (independent of the
calibration)"; `calibration.new` - in the plan only; `calibration.avoided` - in the baseline only; each with its count,
counts by kind and per-person list. API, CLI (`cause` in the printed plan) and the Admin panel show the two parts first
and then the whole plan. The fingerprint and apply are unchanged: apply does the whole plan. Plan time about doubles
(the baseline's reconcile plan and apply). Tests: `test_the_plan_separates_what_any_rerun_does_from_what_the_calibration_causes`
(a debt link two people stand apart on is accounted for; independent + new = the plan's link items),
`test_a_file_that_changes_nothing_has_an_empty_calibration_part`. Not built, on purpose: a "geometry only, skip the rules"
mode (positions without the conclusions measured with them would leave the state's machine links contradicting its own
geometry).
Measured (scratch copies, 2026-12-01):
* golden -> v12_static_S9all: plan 102 s (baseline 27 s). Independent: 12 changes (3 removals measured apart in 3D on
  Person 3, 7 removals cameras disagree on Persons 12/13/14, 2 attaches into Persons 2 and 4). Caused by the calibration:
  new 0; avoided 3 (removals, cameras disagree, Person 16). Evidence sheet: scratchpad `recal/golden_plan_sheet/`.
* felix 12-23 -> its v12 registration file: plan 656 s (baseline 207 s). Independent: 135 changes (92 attaches, 15
  removals cameras disagree, 28 splits by the join decision) over 135 people. Caused by the calibration: new 5 (4
  attaches, 1 removal on Person 17), avoided 7 (4 attaches, 3 removals on Persons 13, 16, 36).

## 17. Exporting a recording to data_management (built 2026-12-02, branch `export`; `de2/publish.py`, `interest.py`, `dm_adapter.py`, `compare_ref.py`)

Owner (2026-12-02): the owner publishes a recording's labels to data_management from the app, on a confirmation screen,
with every person marked "of interest" or not and every 3D position's provenance. **The consumer's description of the
sets is data_management's `docs/dataset_interface.md`**; this section says what de2 does and why, not the field
definitions.

### 17.1 State and flow

* **Draft** (`build_draft`, a background process: `POST publish/draft`; ~14 s on golden): four sets in a workspace folder
  `drafts/<tag>` - `frame_alignment`, `two_d_tracklets`, `three_d_tracks`, `identities` (the publication order:
  dependencies first) - plus `draft.json` (names, provenances, dependencies, notes, `basis`, calibration, `supersedes`),
  `summary.json` (counts, check, digest) and `check.json` (`check_draft`: data_management's own validator in a throw-away
  store, every set published there; ~62 s on golden, 0 errors).
* **Tag** `de2_<short>_v<N>`: short = the dataset's scene (`golden`); N = 1 + the highest de2 version among the store's
  sets of the dataset, so a version is never reused; the new sets name the previous de2 version's sets in `supersedes`
  (never `cvat_identity` or any other producer's).
* **Basis**: the state's last evidence id, the calibration sha256, the fingerprint of the of-interest statements. A draft
  whose basis moved, whose files changed (`digest`) or whose names are no longer the next version is **stale** and refused.
* **Confirmation** (`preconditions` -> `confirm_publish`, admin only; `GET publish/preconditions`, `POST publish/confirm`):
  the screen shows the draft's counts, share in 3D, interpolated share, check result, calibration version + hash, the four
  set names, what blocks, the differences (17.5); the admin types the tag to confirm. Refused unless: typed = tag; nothing
  blocks; every open person of interest acknowledged one by one. Blocks: a change being applied right now (the recording
  lock), `verify`, a stale draft, a failed check, the store's format (data_management reports three_d_tracks v3, the
  identities kind, calibration versions), the real store not cleared (the site setting `publish_real_store_cleared` in
  engine.local.json, default false: "The data management app must be updated before the first publication in the new
  format"), the calibration (17.4, `publish.blocked.calibration_unregistered`). Nothing in
  the export asks for, triggers or assumes a reconcile or a recalibration.
* **Publication** (a background thread): a fresh `check_draft`; the calibration version registered when new; the
  provenances registered; the sets published in order with `replace=False`; on any failure the sets this publication made
  are deleted in reverse order (nothing else), nothing is activated; the store's `validate` (a failure rolls back the same
  way); the calibration activated for the dataset when the publisher chose the recording's own; a pipeline workspace's
  write-back (2.2). Recorded as human evidence of kind `publish` (who, when, digest, sets, acknowledged identities,
  calibration; a retract is refused: `publish.no_undo`) and as `drafts/<tag>/publish.json`. **No undo**: a correction is a
  newer version (said on the screen).

### 17.2 What is exported for which identity

**Scope (owner, 2026-12-02, "for now"; `config.PUBLISH_ONLY_OF_INTEREST` = True): only the identities of interest at
draft time are exported** (17.10). With the constant off, every identity is exported, of interest or not, as follows. In 2D every detection keeps its identity, also one seen by one camera
only (`PUBLISH_REQUIRE_3D` now means only: 3D tracks are made for identities with 3D positions). The `identities` set has
one row per identity with published members: members (camera, tracklet, frame range), `track_id` (its 3D track, null
when it has no measured 3D position), `class`, `of_interest`, `interest_note` (where the mark comes from: "set by <who>
on <date>[: note]" or "machine default: ..."; only on of_interest true). 3D tracks carry `of_interest` and the note too.

### 17.3 "Of interest": a person's statement, else the machine's suggestion (`de2/interest.py`)

* **Statement** (`State.say_interest(seen, of_interest, author, note)`, `POST publish/interest`, keys I / N on the row
  under the pointer): evidence kind `interest`, source human, append-only, anchored on the detections the publisher saw
  (the row's images). It holds for the identity that contains any of its seen detections NOW (it survives merges,
  renumbering - by detection keys - like a membership statement's warrant, 12.1); a piece split off
  without a seen detection carries none. Among an identity's statements the latest wins; a retract withdraws one. People
  marked differently and then joined: the latest wins and the row says "statements disagree".
* **Default** (never written as a statement): of interest iff lived >= `INTEREST_MIN_SPAN_S` (30 s), >=
  `INTEREST_MIN_CLEAR` (300) clear detections and **placed in the scene** (owner: short 3D is tolerated when the long-lived
  2D part is consistent with the 3D placement): 3D on >= half its instants with >= 10 measured instants; or >=
  `PLACE_MIN_3D` measured instants and >= `PLACE_MIN_SHARE` of >= `PLACE_MIN_CHECKED` checked single-view detections
  consistent (`placement`: a detection within `PLACE_WINDOW_S` of a measured instant whose body rays pass within
  `PLACE_RAY_M + PLACE_SPEED_MPS x dt` of the measured root, interpolated in time, and whose apparent torso there is
  `PLACE_TORSO_M` long); else >= 10 measured instants when there is too little single-view 2D to check. The row says why
  in a few words, with how much was checked ("167 of 168 checked single-view detections agree"). The placement test is
  one more fixed-threshold geometric test, kept in `interest.placement` with its constants in config and used for nothing
  but this suggestion; it should move onto the engine's corrected ray-consistency measurement when that lands.
* **Gate**: only open identities OF INTEREST (something listed under "What is left", `done.py`'s `open`; never a verdict
  that a person is done, owner 2026-12-08) hold publication back (each acknowledgeable); one not of interest is
  exported flagged, whatever its state.

### 17.4 Provenance and calibration

* **3D positions** (owner, 2026-12-02: "include the joints that are measured even without the root"): a position is
  MEASURED at every instant whose root OR at least one joint is measured (`publish.observed`); `xyz` is null when the
  root is not (the joints it has are in `keypoints`), `source` "measured", `n_views` = cameras whose rays measured at
  least one joint at that instant (Geometry's own count). An instant WITHOUT a measured position is filled channel by
  channel (the root, each joint): between two consecutive instants where that channel is measured with at most
  `PUBLISH_INTERPOLATE_MAX` (5) instants between them, by linear interpolation; a root-less measured position is a
  measured neighbour for the joints it has, never for the root; a measured position is never changed (its missing
  joints / root stay null); never extrapolated; `source` "interpolated", `n_views` 0, and `xyz` null when only joints
  could be filled. Consequences: an identity whose only 3D is root-less positions IS a 3D track (all its positions xyz
  null; `identities.track_id` set); the page's 3D share and the of-interest default count instants with a measured ROOT
  ("placed": the floor map, the why text "measured in 3D for N s"); an identity with joints but never a root is "Never
  placed: only joints measured in 3D (N s)", not of interest by default; comparisons (17.5, `publish.compare`) compare
  roots and skip root-less positions; done / covered read detections and tracks, not positions (unchanged).
* **2D human-reviewed**: a detection's identity assignment is human-reviewed when its tracklet is an endpoint of an
  active human `same` statement inside its current identity (imported human answers count as human). Such detections
  name the provenance `human_review.labeling_engine.tracklets.v1` (kind human) in `tracklet_provenance`; the others take
  the file's machine provenance. The sentence is in the provenance's description.
* **Calibration**: three_d_tracks names `{version, sha256}` of the calibration the Geometry used (asserted equal to
  source.json's and the file's bytes, 16.5): the data_management version the recording names. Only a de2 CANDIDATE (a
  pipeline decision that corrected or excluded a camera) is new to data_management: it is registered at publication as
  `<base version>.<dataset>.<sha12>` (base_version recorded). When the version is not the dataset's active one the screen
  shows both and blocks until the publisher chooses to publish with the recording's own, which then becomes the
  dataset's active version (`activate`, with who and why) - the only activation de2 ever makes.

### 17.5 Differences shown before confirming (`de2/compare_ref.py`, `GET publish/compare`)

Against the dataset's reference set (`<dataset>.three_d_tracks.cvat_identity`, read through the adapter): detections
matched per camera and native frame one to one by box IoU >= `PUBLISH_MATCH_IOU` (0.5); identities and reference tracks
mapped one to one by the matched detections' votes; per reference track the share in its identity, in others, in none;
3D ROOT positions compared at the same native frames of one camera (each side's own alignment; root-less positions
are skipped, not compared per joint). Against the previous de2
publication of this workspace: `publish.compare` (same tracklets and clock). Kept as `compare.json` keyed by the draft's
digest and the reference's name and time.

### 17.6 The data_management adapter (`de2/dm_adapter.py`)

The one module that knows data_management (the whole boundary: section 18): `DMStore` runs each operation in
data_management's interpreter (sets, set info, provenance, publish replace=False, delete, validate, calibration resolve /
versions / find by sha256 / history / register / activate, dataset describe, video references, alignment read, confirmed
alignment save), `FakeStore` is the same interface in-process (tests, trials). Real-store guard: `open_store` refuses data_management's real label
store unless `real_ok` (the confirmation) or `read_only` (a draft reads names and versions; writes then refused), and never
while `DE2_PUBLISH_FORBID_REAL` is set (the test suite); the script refuses the real store on its side too, and a scratch
label store never touches the real calibration store. Dataset ids drop the workspace suffix (`@refix`).

### 17.7 Caches

`interest.facts` (registry identity cache, stamped before the read: summary, cameras, 3D instants, floor cells, placement,
image heatmap) is valid while the identity is not in `changed_since`; a calibration change records everything (16.3), so
nothing of another calibration survives. Statements are read fresh on every call. `compare.json` is keyed by content (the
draft's digest). `publish._PUBLISHING` (running publications) is bookkeeping (5a allow-list). Tested in
`test_export.py` (`test_identity_facts_are_kept_until_the_identity_changes`) and `test_cache_discipline.py`.

### 17.8 Tests (`tests_de2/test_export.py`, `test_publish.py`; browser: `browser_publish_check.py`)

Interpolation never crosses a gap > 5 and never extrapolates, per joint only between measured neighbours; positions carry
source and n_views equal to Geometry's; default vs a person's statement, the latest wins, a retract falls back; a
statement stays with the detections it saw across a cut; joined people marked differently disagree; the draft carries
the human provenance, the identities set (a single-camera identity keeps its identity in 2D, no track) and the
calibration equal to the Geometry's; refusal when unconfirmed, blocked (calibration, format), stale (a statement since);
an open person of interest needs its own acknowledgement; the real store is never opened by tests and a reader cannot
write; a confirmed publication makes the four sets, activates the chosen calibration, records the evidence, cannot be
undone, and the next draft is the next version superseding it; a failure part way removes only the sets just made; the
cross-clock comparison on a synthetic reference (shifted clock, renumbered tracklets).

### 17.9 Measured (scratch copy of golden @refix, 2026-12-02, CPU)

Draft 13.9 s, check 61.9 s (0 errors, data_management 50c9e8b's validator): 401,406 detections (89% in 3D tracks, 45%
human-reviewed), 18 tracks, 82,520 positions of which 205 interpolated (0.25%), 1,710 identities (17 of interest by
default, 18 with a track). Calibration of the recording: `v5_tracks_ransac_822b3aab` (the old workspace's file, not the
registered v5 file); the dataset's active version is v12_static_S9all: the screen blocks until the publisher chooses.
One open person of interest (14) to acknowledge. Against cvat_identity: 62,293 of 64,385 reference detections matched
(96.8%), all 17 reference tracks mapped one to one (share in the mapped identity 0.84 - 0.999; track 3 -> Person 11 has
796 detections in no identity), positions at 15,924 common frames: median 1.03 in, p90 3.53 in.
With root-less positions (2026-12-02, same scratch state): 83,597 positions (82,520 before): 82,403 with a root, 1,194
with xyz null (1,049 measured root-less, 145 interpolated joints only), 233 interpolated (205 before; 88 of them with a
root: e.g. Person 9's 14 former interpolated roots are measured root-less positions now); per joint -44 to +730
positions (largest gains: the wrists +363 / +730 and the left knee +309; a joint that the old rule interpolated along
with the root between two roots is now filled only between its own measured neighbours). Persons 14 / 16 / 17 / 22: positions 3,073 -> 3,098 / 80 -> 983 / 117 -> 222 / 145 -> 145;
share of instants with a measured position (root or joints) 0.618 -> 0.629 / 0.013 -> 0.145 / 0.014 -> 0.037 / 0.103
-> 0.103 (the share with a measured root, shown on the page, unchanged). Check 0 errors. Reference comparison: 15,917
root positions compared, median 1.03 in, p90 3.53 in. The floor maps: one extent for every row, cropped to where the
people of interest were measured (98% of their positions), the long side across, >= 2 px per 25 cm cell (golden: 184 x
112 px), grey = where anyone on the page was measured. Identity list 0.46 s
cold, 0.01 s warm. Felix 12-23: 42 of interest by default; identity list 2.5 s cold, 0.08 s warm (181 rows, 13,670
small single-camera identities folded into the tail).

### 17.10 Only the people of interest (built 2026-12-02, branch `export2`; `config.PUBLISH_ONLY_OF_INTEREST`)

Owner: "for now let's only export the identities that are marked of interest. The vast majority of the people are just
short 2d fragments that we didn't associate ... and they don't add to 3d coverage. That noise will corrupt the model."

* **What a publication holds.** The identities of interest at draft time (`interest.effective`: a person's statement,
  else the machine default): their 2D detections (two_d_tracklets; recovered ones included), their `identities` rows,
  their 3D tracks and positions. Every other detection - of an identity not of interest, or of no identity - is left out
  of all four sets (`kept` is cleared for it before the per-camera file is built, so the dense tracklet numbering, the
  members and their frame ranges come out of the filtered rows alone and stay consistent; data_management's validator
  passes). Nobody of interest: no draft (`publish.nobody_of_interest`). Every exported identity / track has
  `of_interest` true; the field and `interest_note` (who set it, or the machine default) stay, so the format is unchanged.
* **The sets say so.** Each set's production notes begin with the scope sentence (`publish.SCOPE_TEXT`): "Scope:
  of_interest_only - only the identities of interest are labeled ...; the images also show people who are NOT labeled in
  this set ...: a missing label is not evidence of absence, and an unlabeled person in a frame is not a negative", with
  the counts left out; the state's machine provenance carries the same sentence and `config.scope`. `draft.json` /
  `summary.json` carry `scope` = {kind, identities exported (ids, draft.json only), exported {identities, detections},
  left_out {identities, detections}, previous {tag, kind}, differs_from_previous}.
* **Staleness.** The basis also holds `of_interest_set` (`interest.membership`: who is of interest now, statements and
  defaults alike): a default whose outcome moved (new answers changing a person's span, a threshold) makes the draft stale
  even when no interest statement changed (`publish.stale.of_interest_set`).
* **The screen.** The confirmation leads with "N of M people are exported (of interest); K people and D detections are
  left out" and that the sets say so; the toggle reads "Export this person" (I / N: export / do not export); the folded
  tail says its people are not exported; the intro says only the people of interest are exported.
* **Blockers.** Unchanged: only open people of interest hold publication back. Nothing else iterates over identities that
  are not exported: the validator sees only the filtered sets (identities depend on tracklets that are in two_d).
* **Comparison.** A reference detection that matches none of the draft's is matched against the detections the draft
  left out (read from the state: `compare_ref.left_out_boxes`); a reference track whose person is not exported is
  `not_exported` (with that person), never `unmatched` / missing. The previous-publication comparison says when the scope
  differs; a later publication of another scope is still a newer version (`supersedes` the previous de2 sets).
* **Measured** (scratch copy of golden @refix, v12_static_S9all, 2026-12-02): everyone / of interest only:
  identities 1,707 / 18 (1,689 left out); detections 401,406 / 357,169 (44,237 left out; per camera golden-0..6 left out
  14,898 / 1,059 / 9,746 / 7,280 / 2,711 / 7,628 / 915); human-reviewed share 45.2% / 49.0%; share in 3D tracks 89.0% /
  100%; 3D tracks 18 / 18, positions 83,706 / 83,706 (134 interpolated, 693 without root); draft 242 MB / 221 MB; build
  15.6 s / 11.4 s, check 66.0 s / 61.5 s, both 0 errors. Against cvat_identity: all 17 reference tracks mapped (none not
  exported), 60,781 of 64,385 reference detections matched (62,293 with everyone: the rest are in fragments not exported).
* **Tests** (`test_export_scope.py`): only p1's detections, rows and track in the sets, dense tracklets, members in two_d,
  the counts and the notes / provenance; nobody of interest -> no draft; a moved default -> stale (`of_interest_set`);
  the comparison says `not_exported`; a later publication of the other scope is v2, supersedes v1, says the scope
  differs; data_management's check passes on a scoped draft.

## 18. Boundary with data_management (built 2026-12-02, branch `dmapi`; `de2/dm_adapter.py`, `de2/dm_migrate.py`)

Owner (2026-12-02): "Update data engine to interact with data management via APIs to fetch data and to write the labels,
calibrations, and alignments ... remove those [hard-coded paths] and respect the separation of concerns -- getting our
paths via the data_management APIs." Earlier: anybody reading a dataset goes to data_management for the video
references, the active calibration, the alignment and the label sets; "the caller of autofit gives the dataset reference
and calibration version identifier".

* **One module.** Every read and write of data_management goes through `de2.dm_adapter`, which runs data_management's
  own code in its own interpreter (`dataset_api`, `calibration_store`, `label_sets`, `alignment_record.save_confirmed`).
  The only configured thing is how to reach it: the site's `interpreters.data_management`. de2 holds no data path of
  data_management - no recordings root, no labels / calibrations / catalogue directory, no cvat_labeling calibration file,
  no Autofit registry (`test_dm_boundary.py` scans de2 and the old-engine code it runs for such paths). Workers that run
  in data_management's interpreter (ingest, mount check, alignment) get the dataset id and the calibration version id and
  ask data_management themselves (`dataset_api.time_range`, `calibration_store.get_calibration`); Autofit gets `--dataset D
  --calibration-version V` (its `dm_calibration`; `DATA_MANAGEMENT_PYTHON` names the interpreter).
* **Identifiers.** A dataset is its id (`dm_adapter.dataset_id`: the workspace name without `@...`, the one mapping). A
  calibration is a VERSION id with its sha256. `source.json["calibration"]` = `{version, sha256, dataset, path,
  base_version, cameras_overridden}`; `path` is a local copy (`<data root>/_dm_cache/calibrations/<sha256>.json`) verified
  against the sha256 when copied and whenever it is opened (`dm_adapter.calibration_file`; a missing copy is fetched
  again through data_management and checked against the recorded sha256). A recording made with the version plus the old
  engine's note has `match: "content"` and its own file's `file_sha256` beside the version's sha256. A de2 CANDIDATE (a
  pipeline decision that corrected or excluded a camera) is `{version: null, candidate: true, base_version, base_sha256,
  sha256, path: the workspace file}`; workers get that file; it becomes a version only at publication.
* **Invariants.** Labels name the calibration version they were made with (version + sha256, plus the file's own sha256
  for a content match). A recording never changes calibration when the dataset's active version changes in
  data_management: a pipeline pins its base version in its decision (`new --calibration-version`, else the active one at
  the first run); an imported recording keeps its version; the panel shows "active differs" and the admin switches (16.4,
  plan -> apply). data_management is written only by a confirmed publication (the sets; a candidate registered; the
  version activated only when the publisher chose the recording's own; the confirmed alignment generation through
  `save_confirmed` WITHOUT a calibration - with one it would register and activate it unasked) or an explicit admin
  action. The mount check measures the dataset against the calibration CAPTURE: for a camera the base version already
  gives a per-dataset pose (`cameras_overridden`, e.g. felix's per-date rotations of v12_static_S9all) its correction is
  that rotation again, so none is offered there (use_standard = the version's own pose).
* **Failure modes (what the user sees).** data_management unreachable (`dm.unreachable`): pages and geometry keep working
  from the verified local copy; the panel says data_management could not be asked; publishing is blocked
  (`publish.blocked.store`); a pipeline stage that resolves a version fails with the message. Version missing
  (`dm.unknown_version`): refused at once in the panel / CLI; a pipeline stage fails. Hash mismatch (`dm.hash_mismatch`):
  the file is never used - no geometry for the recording (logged), refusal in the panel, publication blocked. An
  unmigrated recording (a file, no version): geometry works from the file (verified by its recorded sha256); publication
  is blocked (`publish.blocked.calibration_unregistered`); a pipeline's calibration stage refuses
  (`pipeline.calibration_unmigrated`).
* **Migration** (`python -m de2 dm-migrate [--apply] [--recording NAME]`, `de2/dm_migrate.py`): dry run first; rewrites
  source.json's `calibration` / `calibration_imported` / `pending.calibration` and a pipeline decision's `base` from file
  paths into versions (sha256 match, else content equal without the `data_engine` note), keeps the old descriptor
  (`calibration_file_before_dm`, `*.before_dm` files), reports files that are no registered version (registers nothing),
  idempotent. The positions memo survives it (`geometry3d.memo_identity`: the same calibration).
* **Gate.** Publishing into the real store needs the site setting `publish_real_store_cleared` and the store's own
  `format()` answer.
* **The site's valid area (2026-12-13).** Marking the detections outside it is described in
  [src/de2/README.md](../src/de2/README.md#the-valid-area) (`de2.valid_area`; the flag `OUTSIDE` = `HIDDEN` of the
  stored state; `dm_adapter.classify_detections` runs `valid_area_worker.py` in data_management's interpreter, geometry
  1.2.0 or later). The read path: data_management (4987632,
  `docs/valid_area.md`) holds a site record per gym and the versions of its valid area: immutable documents, a DRAFT until
  a person approves, one active version per site, each in the site's world frame. The adapter reads them and nothing
  else: `site(dataset)`; `valid_area(dataset, version=None, calibration_version=None, base_version=None)` = the area to
  SHOW (the named version, else the active one; may be a draft); `enforced_valid_area(dataset, calibration_version,
  base_version=None, version=None)` = the area to ENFORCE (data_management's `get_enforced_valid_area`: the active or
  named version if approved, else the unbounded area with `reason`), always with data_management's frame check of the
  calibration the positions are in (a candidate gives the version it derives from); `valid_area_versions(dataset)`;
  `valid_area_frame_check(dataset, calibration_version, base_version=None)`. An answer is data_management's own summary
  (`{site, dataset, version, sha256, status, source, active, enforceable, unbounded, reason, units, boundary_tolerance,
  world_frame, calibration, geometry_version, geometry_digest, approval, activated_at, provenance, path}` +
  `frame_check`). `dm_adapter.enforces(area)` is the one decision: approved, not unbounded, frame check `same`; a draft, a
  site without a version, a dataset of no site and a calibration in a different or unknown frame enforce nothing.
  `materialize_valid_area(area)` copies the version's document to `<data root>/_dm_cache/valid_areas/<sha256>.json`
  (verified on copy; `valid_area_file(desc)` verifies on every use and fetches a missing copy again by version).
  Failures: unreachable = `dm.unreachable`, raised, never read as "no area" (a verified copy keeps working); unknown
  version = `dm.unknown_version`; a stored file or copy that is not its sha256 = `dm.hash_mismatch`, never used; a
  scratch label store without its own site store = `publish.real_store`. No write of a site or an area exists in the
  adapter; no geometry exists in de2. The mark is kept up to date by `valid_area.refresh` (the warm stage, the end of a
  re-detection, recalibration or pipeline change, `valid-area --refresh`). Not built: a page, the area in a publication.
* **Tests.** `tests_de2/test_dm_boundary.py` (fake store; data_management's own code on temporary stores; the path scan;
  migration dry run / apply / idempotence / never writing data_management; hash mismatch refused; stage arguments, no model
  run); `test_recalibrate.py` (the panel by version); `test_dm_valid_area.py` (every answer on the fake AND on
  data_management's own code on temporary stores: no area, a draft, approved, a calibration in a different or unknown
  frame, the verified copy, unreachable).

## 19. What de2 still runs of the old engine (`src/data_engine`, pruned 2026-12-02)

The old engine (rounds, solver, task screens, its web application on port 8600, `data-engine` CLI) was removed on
2026-12-02 (owner: "you can now remove all old defunct code"); git history has it, including `docs/DESIGN.md` and
`experiments/`. What remains in `src/data_engine` is the code de2 imports or launches, unchanged in behaviour. It is a
package of its own (not moved under `de2/`) because the workers below run in other repositories' interpreters and
import `data_engine.*` from `src/` by their own path, and because the pipeline fingerprints file contents (19.1).

| Part | Used by |
|---|---|
| `dataset.py`, `video.py`, `video_gpu.py`, `overlap.py`, `store.py` | the recording's catalog and frame index, exact frame reading (CPU, and NVDEC giving the CPU reader's frames), the raw detection store: everywhere |
| `config.py` (`RECIPE`, `load_site`, `engine.local.json` / `$DATA_ENGINE_CONFIG`) | site settings (repositories, interpreters, models, data root, `publish_real_store_cleared`) and the inherited recipe sections de2 reads |
| `geometry.py`, `solve/scene.py`, `solve/link_ranking.py`, `solve/same_time.py`, `solve/coverage.py` | calibration loading, triangulation, the clear-view rule, `hip_centre`, the recovery's acceptance (`de2.recover`) |
| `workspace.py`, `db.py`, `engine.py` (`Context`, `StageResult`), `stages/` | the old stage functions the pipeline calls on an `OldView` (`de2/pipeline/oldview.py`): `ingest.verify_boundaries`, `tracklets.run`, `detect.run_rfdetr`, `calibration.reusable_mount_check` / `describe`, `autofit.tracker_settings` / `native_worker` |
| `pose_model.py`, `detector.py` | the pose model a workspace's detections were made with (pinned; a resumed detect never mixes models) |
| `appearance.py`, `reid.py`, `reid_finetune/` (`regions`, `context`, `dense`, `train`), `evaluation.py` | the generic fast-reid model, crops with the others blanked, the recording's model (`de2.embed`, `de2.reid_train`) |
| `accounts.py`, `render.py`, `provenance.py` | sign-in and roles (`de2.web.auth`), crop windows (`de2.web.images`), the code identity in manifests and provenance |
| `workers/publish_dm.py` | export formats and provenance records (`de2.publish`, `compare_ref`), run inside data_management's interpreter for validation |
| `workers/ingest_dm.py`, `calibration_dm.py` | ingest and the mount check (data_management's interpreter) |
| `workers/detect_rfdetr_trt.py` (+ `detect_rfdetr_boxes.py`, `detect_rfdetr_pose.py`, `detect_trt.py`), `recover_trt.py` | the `detect` GPU job and the recovery's pose reads (data_management's interpreter; the two-phase box worker in `models.rfdetr.interpreter`; only under gpuq) |

### 19.1 Fingerprinted files

`de2/pipeline/stages.py` hashes the contents of `data_engine/stages/ingest.py`, `stages/tracklets.py`,
`workers/ingest_dm.py` and `workers/calibration_dm.py` into its stage fingerprints. Any edit makes that stage stale on
every recording. `stages/ingest.py` still holds the old stage's `run`, which reads the removed site setting
`video_root` and is never called: it is to be removed at the next deliberate fingerprint change.

### 19.2 Inherited decisions that still hold (from the old decision log)

* **Detector and pose model** (owner, 2026-11-24: "Let's officially switch detections over to rf-detr 2xl w/ native
  resolution and vitpose-h"; "everything is rf-detr"): RF-DETR 2XLarge fine-tuned on curated v8 at native 2040x1520
  (no resize), then ViTPose+-H inside its boxes (since 2026-12-07 the curated v10 + COCO release, owner approved; before
  it the curated v8 face-fixed release of 2026-11-25; recipe and results in cvat_labeling `finetuning/vitpose_h`); one TensorRT
  pass when `models.rfdetr.onnx` is set (both workers' shard format is the same, so either path resumes the other).
  Measured then: RF-DETR found +9.9 points of the gaps of tracked people on felix and +5.3 on golden against YOLO
  retrained on the same images; ViTPose+-H had 2.9% of joints off by >10% of the box against 5.4% for the old B.
* **Score thresholds**: `RECIPE["detector_scores"]` is empty: the post-filter, BoT-SORT and Autofit keep their
  YOLO-scale values from `cvat_labeling/prelabel_policy.json` (the tracklets stage refuses when RECIPE and the policy
  differ). Thresholds matched by false positives were measured and rejected: with human answers they mixed people on
  golden (purity 97.96% against 99.90%). The raw store's candidate floor is 0.15, below every threshold.
* **A workspace keeps its pose model** (2026-11-23): detect pins it (`detections/pose_model.json`); detect (resumed)
  and recover read with the pinned model or fail. A model's identity covers every weight file next to its `.onnx`.
* **GPU decoding gives the CPU reader's frames** (2026-11-23): NVDEC's planes equal libavcodec's and the colour
  conversion is libswscale's own table; a damaged picture is reported and the worker falls back to the CPU (exit 3).
  `throughput.decode` defaults to `"cpu"`.
* **Autofit** (2026-11-21, 2026-11-25, 2026-12-10): forward and backward passes, no global merger (its ids were never
  used); Autofit's native C++ tracker only (the Python tracker is retired, owner 2026-12-10); its ray-net
  triangulation prior has no height ceiling (ropes and high bars); with human statements it gets the State's
  identities (identity mode, [pipeline README](../src/de2/pipeline/README.md#autofit)).
* **File boundaries** (2026-11-18): a camera file that repeats the previous file's last frames is measured by pixels
  (exact, unique repeat of >= 2 frames, `Part.overlap`); the frames stay in the frame index and are taken off the
  timeline. A catalog that mixes main and sub stream is rebuilt from channel 0.
* **Mount corrections are never applied on their own**: only an explicit admin decision (sections 2.1, 18).
* **Re-identification** (owner, 2026-11-22/23): the recording's own fast-reid model is trained here only on what is
  known about that recording; a machine join is never training data or evidence for a rule; appearance may join or
  cut only where measured safe against golden's reference and human answers, with a machine source, always giving way
  to a human answer. "Tracked at the same time" alone is not two people: they must be SEEN APART (section 14).
* **Units**: the calibration and the old code work in inches (`INCH = 0.0254` m); de2's `*_M` settings are metres.

### 19.3 No more imports; the two imported recordings

Owner (2026-12-02): "No longer matters, delete, no more imports"; on rebuilding them: "Remove it, we can use state
backups." A new recording comes only from the pipeline (2.1); `new --detections-from OLD_WORKSPACE` still adopts an
existing detection store (read in place, checked for layout and coverage), as felix 12-22 was made. There is no
import, re-import or other rebuild from an old workspace.

golden @refix and felix 12-23 were imported (their `source.json` names `old_workspace`, `old_database`, `round`,
`snapshot`). At run time they read from the old workspace in place: the detection store, `dataset.json`, frame index,
tracklets, the old cluster index's appearance vectors and the recording's old re-id model (`detstore`, `web/images`,
`embed`, `groups`, `recover`, `appearance`, `publish`); so those old workspaces under `C:\data_engine_data` must stay.
Their machine links carry the import rules `import:assoc` / `import:link` (`grouping.rules.IMPORTED`), which the log
and the chain view still name ("earlier engine"); `import/` holds the snapshot of the old round taken at import. Their
only rebuild path is a state backup (19.4).

### 19.4 Backing up and restoring a recording's state

* **What a backup is.** `reconcile.snapshot`: under the State's lock, `state.sqlite3` by SQLite's backup API (a
  consistent copy, also while the server runs), `arrays/` (`det.npz`, `tracklet_of.npy`, `flags.npy`, `arrays.gen`),
  `source.json` and `import/`, into `<backup>/ws/`. Files other than the database are HARD-LINKED when the backup is
  on the same volume (they are only ever replaced, never written in place, so a link keeps the old content); a link
  costs no space but does not protect against a lost disk - copy `_backups` elsewhere for that. Not in a backup:
  caches (`cache/`: positions, appearance vectors, crops - recomputed by `python -m de2 warm` and on demand), reports
  (`grouping/`, `reconcile/`, `recalibrate/`) and a pipeline workspace's `inputs/` and `pipeline/` (they are inputs, not
  state). State-only sizes on 2026-12-02: golden @refix 44.7 MB, felix 12-23 200.2 MB (115 MB of it the import
  snapshot's `tracks3d.npz`), felix 12-22 59.3 MB.
* **Where.** `<data root>\_backups\<recording>.<why>-<YYYYmmdd-HHMMSS>\ws\` (`C:\data_engine_data\_next\_backups`).
* **Taken automatically** by the operations that rewrite much of a state at once: a recalibration's apply
  (`.before_recalibration-`, 16) and the same-time rule's admin apply (`.before_same_time-`, 14.6).
* **On demand**: `python -m de2 backup DATASET [--backup-root DIR]` (`reconcile.backup`; `.backup-`): the same
  snapshot without caches; refused while a locked operation (reconcile, recalibration, detection replacement, the
  same-time apply) holds the recording; prints the path, evidence and identity counts and size. Take one before any
  operation on golden @refix or felix 12-23 that is not backed up automatically.
* **Reset to the pristine state, the server running**: 19.5. The restore below remains for every other case (any
  backup, a recording with no pristine mark, a damaged state the checks of 19.5 refuse).
* **Restore** (the owner stops the server that has the recording open first): move the recording's `state.sqlite3`,
  `state.sqlite3-wal`, `state.sqlite3-shm`, `arrays\`, `source.json` and `import\` aside, copy the backup's `ws\`
  contents into the recording's folder (`cache\` may stay: the positions memo is keyed by detection content and the
  calibration descriptor, `geometry3d.memo_folder`), then
  `python -m de2 verify DATASET` (the stored state against a full rebuild) and `python -m de2 status DATASET`
  (identities) before starting the server again.
* **Checked** (2026-12-02, scratch copies of all three recordings): a `backup` restored into a fresh folder passes
  `verify` and has the same evidence count and the same identities (each identity's summary compared) as the state it
  was taken from: golden 1,079 evidence rows / 1,711 identities, felix 12-23 1,769 / 13,851, felix 12-22 42 / 12,032.
  `tests_de2/test_backup.py` repeats this on a synthetic state and checks the refusal while locked.

### 19.5 Resetting a recording to its pristine state while it is served (`de2/reset.py`, owner 2026-12-08)

**Why.** Labelers practise on their own recordings and are told a recording can always be put back. The only restore
was 19.4's, which starts with stopping the server; agents never stop the owner's server. The cause is not a missing
copy of the data (a backup holds it) but that the restore exchanged files a running process holds open, with nothing
that asks the process to let go. That mechanism existed for the pipeline (2.1: `pipeline/rebuild.json`, the server's
`release_recording`, `pipeline/released.json`, 409 `recording.preparing`); the reset is a second user of it, not a
second mechanism.

**Which state is pristine is said, never guessed.** A recording has several backups, some from before its last
pipeline step. `python -m de2 pristine DATASET BACKUP --by NAME [--note TEXT]` (`reset.mark`) writes
`<recording>/pristine.json`: the backup's folder name, a digest of its files, the pipeline's results at that moment
(each stage's output digest and the READY state version), what it holds (statements, identities), who and when. It
refuses: a backup whose folder is not `<this recording>.<why>-<time>` (`pristine.other_recording`); one that lacks the
database, the arrays or `source.json` (`pristine.incomplete`), or has write-ahead content beside the database
(`pristine.in_use`: someone opened the backup as a workspace); one whose `source.json` differs from the recording's
in anything but the pipeline's time stamp, or whose detection table is not the recording's
(`pristine.inputs_changed`); one whose last statement is older than the state the pipeline's last step left
(`pristine.pipeline_changed`); one that does not pass `State.verify` on a copy (`pristine.not_consistent`).
`python -m de2 pristine DATASET` shows the mark and lists the recording's backups with their counts. The mark lives
in the recording because that is what a reset reads and does not replace; a backup stays a plain copy.

**The reset**: `python -m de2 reset DATASET --by NAME --note TEXT` is a dry run (the refusals, and what would
happen); `--apply` does it; `--recover` only settles an interrupted one. The order puts everything that can refuse or
fail without touching the recording first:

1. *Refusals* (`reset.check`, one function for the dry run and the reset): no mark (`reset.no_pristine`); the marked
   backup gone (`reset.pristine_missing`) or not what was marked (`reset.pristine_changed`, the digest); the checks
   of the mark again, and the pipeline's results now against those of the mark (`pristine.pipeline_changed`); the
   pipeline's run lock held (`reset.pipeline_running`); the recording not READY or already released for a pipeline
   stage (`reset.being_prepared`); a locked operation (`reset.locked`: reconcile, recalibration, detection
   replacement, same-time apply); a publication whose record says `publishing`, or a draft job that wrote progress in
   the last `RESET_DRAFT_FRESH_S` seconds (`reset.publication_in_progress`); another reset (`reset.busy`); no `--by`
   or `--note` (`reset.who_and_why`).
2. `resets/lock` (created exclusively: of two resets one runs, the other is refused), the pipeline's `run.lock` (a
   pipeline run started meanwhile says busy) and the journal `resets/journal.json`.
3. The pristine files are **copied** (never linked: the backup stays as it is) into `reset.staging-<id>/` inside the
   recording and verified there with `State.verify`, the check `python -m de2 verify` runs.
4. The rebuild marker is written (stage `reset`). A server closes everything it holds on the recording within
   `PIPELINE_RELEASE_CHECK_S`, writes `released.json` and answers 409 `recording.preparing`; the recording leaves the
   recordings list (`pipeline.core.is_ready` is false for every recording with the marker, pipeline-made or not).
   With no server nobody answers and the reset goes on after three checks.
5. **The work is kept**: `reconcile.snapshot` of the current state into
   `_backups/<recording>.before_reset-<time>/` - taken after the release, so the database and the arrays are of one
   moment (a snapshot taken by a second process beside a serving one could catch them at different commits). The
   people's events go to `resets/<id>.events.json` (below, time spent).
6. Nobody else may have the database open (`reset._held`: SQLite removes the write-ahead log when the last connection
   closes, so a log that survives our own open-and-close belongs to another process). On Windows a held file also
   refuses the rename; on Linux this check is the only thing that would tell. Waits up to `RESET_RELEASE_TIMEOUT_S`.
7. *The exchange*, journal phase `swapping`: `state.sqlite3-wal`, `-shm`, `state.sqlite3`, `arrays/`, `source.json`
   and `import/` move to `reset.aside-<id>/` (renames inside the recording's folder). The database set aside is
   checked once more for another connection (Linux renames a file a process has open, and that process then writes
   into the moved file) and compared with the backup of step 5 (statement and question counts and last ids): an answer that a request in
   flight saved after the backup fails the reset (`reset.changed_meanwhile`) and everything goes back with the answer
   in it. Then the staged files move in and the state is verified again in place.
8. *Commit*: journal phase `committed`; the record `{id, at, by, note, pristine, before (the backup and its counts),
   after, events_kept, server_released, seconds}` is appended to `resets/log.jsonl` and written beside the step-5
   backup (`reset.json`); the aside and staging folders, the marker, the locks and the journal go. The next request
   makes the server open the recording; every opening of a State has its own token in the pages' version
   (`GET epoch` = `<opening>.<epoch>`; an object address could repeat, and the epoch starts again), so open pages
   re-read through the change bus.

**All-or-nothing.** A refusal touches nothing. Any failure in 3-7 runs `reset._rollback` and raises: files kept aside
return to their place (a staged file that took the place gives way; the database returns last and write-ahead files
are only deleted while the database is still aside, so a rollback interrupted in the middle can be run again), the
folders and the marker go. A failed reset may leave the backup it took: a plain backup of the unchanged state. A crash
leaves the journal; the next `reset` (or `reset --recover`) rolls back (`preparing`, `swapping`) or finishes
(`committed`) before anything else. Until then the marker stays and the server answers `recording.preparing`.

**Untouched.** `app.sqlite3` (accounts, assignments, sessions, the activity signal), `signin.toml`, `_guide`,
`_media`, and in the recording `cache/` (content-keyed, 5a; the manual restore keeps it too), `inputs/`, `pipeline/`
(the marker apart), `grouping/`, `drafts/` (a draft is checked against the state before it can be published),
`pristine.json` and `resets/`.

**Time spent** (section 9, `web/timespent.py`). The table reads answers, undos, skips and "not sure" from the
recording's `state.sqlite3`; a reset replaces that file, so those moments, and with them part of the labeler's paid
time, would vanish (the page signal in `app.sqlite3` stays, but a day worked before the signal existed is answers
only). The reset copies exactly the rows the table reads (`evidence` with source `human`: author, time, kind, answer
number; `asked` rows that name a person: by, time, answer) into `resets/<id>.events.json`, and the table adds them
(`timespent.with_kept`). A kept answer is numbered `<reset>:<answer>` because answer numbers start again after a
reset; an event that is in two places is counted once (same person, moment, kind and answer number): one that is in the
state again (the backup put back by hand or by a reset to it), and one that two resets kept (the work was put back
and reset again). Measured on a copy of the practice recording @mock1: 3,918.2 s, 37 answers and 59 set aside before the reset
and after it. Alternative not taken: the table reading the reset's backups - they live outside the recording, can be
deleted or moved off the disk, and each read would open every backup. What remains: deleting the recording's folder
deletes its kept events with it, as it deletes its state; while a reset runs (seconds) the recording's row is missing
from the table, as for a recording being prepared.

**Alternatives not taken.** (a) A route in the server that swaps the files itself: one process, no marker - but the
overseer's way in is `docker exec`, a route needs a signed-in admin, and the pipeline's marker mechanism would have a
twin. A route can still call `reset.reset` in a worker process later. (b) Replaying the pristine state as statements
(undo everything): the statement log would keep the practice answers and identity numbers would not return to the
pristine ones. (c) Taking the backup before the release, beside the serving process: no wait for the labeler, but not
one moment (above). (d) Guessing the pristine backup (oldest, newest, the last without human statements): on the real
server one practice recording has two backups from before its last pipeline step.

**The person.**

| State of the person | Event | What they see, and can do |
|---|---|---|
| Labeler, a page of the recording open, idle | the reset runs (measured 0.9 s on a 5-minute recording; the wait for held files is at most `RESET_RELEASE_TIMEOUT_S`) | nothing during it (the page's quiet version check gets 409 and keeps what it has); within 5 s after it the version check sees another version and every part of the page re-reads: the pristine people, prompts and Recent answers. No reload |
| Labeler, reading or opening something | a request falls into the reset | the toast "This recording is being prepared again; it comes back by itself in a few minutes." and that part's own failure line where it has one; after the reset the page re-reads as above |
| Labeler, an answer being sent | the server released the recording before the answer was saved | the answer is refused with the same toast and is not saved; the pending edit stays on the page and follows the re-read (12.7): targets that no longer exist leave the selection |
| Labeler, an answer being sent | the answer was saved after the reset's backup (a request in flight) | the answer is saved; the reset fails (`reset.changed_meanwhile`), nothing is reset, the page continues on the unchanged recording; the overseer runs the reset again |
| Labeler, on a Person page of someone who exists only in their own work | after the reset | the page's re-read finds no such person and says so, as when a person is merged away by someone else's answer; People shows the pristine people |
| Labeler, tab in the background | after the reset | the version is checked when the tab comes back into view: the page re-reads then |
| Labeler, recordings list | during the reset | the recording is not listed; a reload after it lists it |
| Labeler, any page | the reset crashed and nobody has settled it | every request to the recording says "being prepared"; it does not come back by itself: the overseer runs `reset DATASET --recover` |
| Admin / overseer | dry run | the mark, the pristine and the current counts, the steps; or the refusal and its reason; nothing changes |
| Admin / overseer | `--apply` | the steps as they happen, then the record (the backup's path, counts before and after); exit 0. Refused: exit 1, "nothing was changed". Failed: exit 2, "the recording is as it was before" |
| Admin | Users → Time spent after the reset | the labeler's time and answer counts as before the reset |
| Admin | wants the labeler's work back | marks `<recording>.before_reset-<time>` pristine, resets to it, and marks the real pristine backup again (checked on the scratch server); or the manual restore (19.4), server stopped |

**The system.** Copies of the truth: the state files; the server's open State and everything derived from it; the
pages' views; the pristine backup; the mark; the staged copy; the files kept aside; the backup of the work; the kept
events; the journal.

| Event | State files | Server's State and caches | A page's view | Backups, mark, kept events |
|---|---|---|---|---|
| Refusal | not touched | not touched (no marker is written) | unchanged | unchanged |
| Marker written | not touched | closed on the next request or within `PIPELINE_RELEASE_CHECK_S` (`release_recording`: the State with the registry's geometry, proposers and engine, the detection store's memory maps, the image source and detection tables); requests answer 409 | kept as it was; reads fail with a toast | unchanged |
| A labeler answers during the reset | before the release: saved, and in the backup. After the release: refused, 409. Saved by a request in flight after the backup: seen at the comparison in step 7, the reset fails and rolls back with the answer in place | a State a late request reopened is closed again by the next check; the rename waits for it (Windows) or the open-connection check does (Linux) | the page keeps the pending edit | the backup of a failed reset stays, a plain backup |
| The exchange | live files aside, staged files in, verified in place | closed; nothing of the old state is in memory | - | the backup of the work is complete before the first file moves |
| Commit | the pristine state | opened afresh by the next request: a new State object, new registry, empty caches; on-disk caches are content-keyed and checked at read (5a) | the version token of the new opening differs: the change bus re-reads everything | record in `resets/log.jsonl` and beside the backup; events kept |
| Failure before the commit | put back exactly (`_rollback`) | reopened from the same files after the marker goes | another opening: the page re-reads the same content | the mark is unchanged; no record, no kept events |
| Two resets at once | one runs | - | - | the second is refused at `resets/lock` (`reset.busy`) |
| A pipeline run or a locked operation starts during the reset | the pipeline finds `run.lock` (`pipeline.busy`); a locked operation in the server cannot start, the recording is released and its routes answer 409 | - | - | - |
| Crash of the reset process | as far as it got: files aside or half exchanged, never deleted | released, answering 409 while the marker is there | reads fail with the "being prepared" toast | the journal names the phase; the next `reset` or `reset --recover` rolls back or finishes |
| Crash during the rollback | the rollback is idempotent: run again by `--recover` | as above | as above | as above |
| Server restart during the reset | not touched by the server: start-up warms only READY recordings and the marker makes it not READY | nothing to release; requests answer 409 until the marker goes | pages reload against the new process | - |
| Server restart after the reset | - | opens the pristine state | another opening: re-read | - |
| A second process reads the state (`status`, the time table, `is_locked`) during the exchange | read-only connections; they can delay a rename on Windows (retried) and leave an empty write-ahead file, which belongs to no content | - | - | - |
| Detections replaced, recalibration, a pipeline step after the mark | - | - | - | the next reset is refused (`pristine.inputs_changed` / `pristine.pipeline_changed`) until a backup of the new state is marked |
| The marked backup edited or deleted | - | - | - | refused (`reset.pristine_changed` / `reset.pristine_missing`) |

**Checked** (2026-12-08, scratch root `de2_reset_check`, a copy of the 5-minute practice recording @mock1 with its
pristine backup, a server on 127.0.0.1:8631, the reset from a second process, native Windows): 0.9 s; the server
answered 409 for under a second and then 200 without a restart, with another version token; after it 964 identities,
no human statement, `verify` consistent (before: 965 identities, 39 human statements); the `before_reset` backup
restored into a fresh folder verifies with the 39 statements; the time table shows the same time and counts; a failure
forced at five steps left the files identical and the server serving; with six clients reading the people and the
recordings list in a loop during a reset: 706 answers 200, 14 answers 409, none 5xx, nothing in the error log. The
file-system primitives the reset relies on were run with a holder process on the Windows-drive mount as Linux sees
it (WSL's 9p `/mnt/c`, the mount the container uses; stdlib script, no de2): the open-connection check says held /
not held correctly; a rename of an open database file SUCCEEDS there and the holder's later write lands in the moved
file (hence the two checks); a rename of a folder with a memory-mapped file inside is refused as on Windows (the
reset retries, then fails and rolls back); exclusive create, rename-once, hard links, the immutable read and
SQLite's backup work. **Not checked:** the reset itself inside the Linux container (de2 does not run in the bare WSL
distribution), and a page on screen.

## 20. Small fragments and the re-check after an answer (owner, 2026-12-06; `grouping/fragments.py`, `grouping/recheck.py`)

**Small fragments** (the small-fragment note). A lone tracklet of at most `FRAGMENT_MAX_DETS` detections joins the
person whose projected 3D pose matches it at every instant, with no rival, that person absent from the camera then,
and that person's projected body overlapping nobody else's in that camera (`FRAGMENT_STACK_IOU` = 0, the owner's
words: "only allow cases with 0 IoU overlap"). Measured on golden @refix and felix 12-23 (scratch `smallfrag`): golden
672 right / 0 wrong; the owner's two felix review sets 29 yes / 0 no / 1 unsure at zero overlap (at IoU < 0.2:
golden 857 / 0 but 2 no of 41, both felix-5, a person behind another). A fit margin over the other people does not
separate right from wrong (wrong joins fit 3-5x better than any person with a 3D pose: the real owner is usually not
triangulated). Applied to a scratch copy of felix 12-22 (regroup_b): 6,157 lone fragments, 430 joined; refused:
no fit 4,285, stacked 679, rival 305, crowded 301, tracker 155.

**The re-check after an answer.** The owner's question: "Why wouldn't we re-check or suggest pieces that fall off?"
- *When*: in the answer's follow-up job, right after the trims and the same-time pass (14), while the answer is in
  force; not after an undo.
- *Where*: where tracklets changed hands. `recheck.membership` (each tracklet's identity) is taken before the answer
  commits; `recheck.moved` names the tracklets that, by the job's start, are new, away from the part of their old
  person that kept most of it, or in a person most of which was someone else (fall-off pieces included). Their spans
  widened by `RECHECK_REACH_S` are the focus. A candidate needs one side in a changed identity, the other in an
  identity alive in the focus, and an anchor in the focus. A changed person's whole span is not the focus: an
  hour-long person would re-check the whole recording (measured: 170-270 s on felix's two biggest people).
- *What*: the grouping's rules through `Committer` - autofit, colocated, handoff, attach, continuation - then small
  fragments; rounds on what each round moved, up to `RECHECK_ROUNDS`. No geometry rule (its two-view table is
  whole-recording, ~90 s) and no clash table (the State's same-time check refuses those merges at commit).
- *Belongs to the answer*: every link is committed with `follows` = the answer, so undo withdraws it in the same
  transaction; a human statement is never overridden. Then trims and the same-time pass run again on what it joined.
- *Shown*: one line per person it joined something to (`edit.note.recheck`, "Then the machine's re-check joined N more
  tracklets to Person X.") with the same-time lines in Recent answers; a detached group it placed shows as joined with
  `edit.why.recheck`. A group it did not place still gets the follow-up's own decisive attach.
- *Cost* (scratch copy of felix 12-22, CPU, one "not this person" each on eight people of 4 to 828 tracklets):
  2.5-8.5 s per answer in the background job, focus 21-398 s of recording; the lone-fragment gate is about half.

## 21. Reruns that do not depend on the order of joins (2026-12-11; `grouping/commit.py`, `grouping/rules.py`)

- *Why*: the 12-22 refresh preview (Autofit identity mode + look-ahead, 2026-12-10) left more people in pieces than the
  State it would replace: 52 people of 1000+ detections against 37, 5.6% of detections outside them against 4.9%. The
  passes were not the cause (the same rerun with the old passes split people as much). The rules' rerun joined in a
  different order from the first grouping, and two rules depended on that order:
  1. the commit step refused two groups that showed one camera's detections at ONE instant (`clash`), while the State's
     two-poses check and the same-time rule need `APART_MIN_INSTANTS` (5). A join the first grouping made before a
     moment of tracker overlap entered a group was refused in the rerun;
  2. hand-off and continuation tested identity ends only. After the long identities were joined, 82 of the 168 pieces
     the first grouping had joined by a hand-off lay inside the span of the identity they belong to.
- *What*: `clash` counts `APART_MIN_INSTANTS` instants; hand-off and continuation also run on the identities' measured
  segments (split at gaps over `GROUP_SEGMENT_GAP`), never linking two segments of one identity; the grouping's trim
  rounds also cut conflicts inside identities (the short overlaps the commit step now joins across).
- *Measured* (scratch `_scratch/refresh_1222`, `exp.py`; rerun = every machine link withdrawn, kept rules re-added,
  rules rerun, as reconcile does):

  | | golden @refix, answers hidden: wrong person / outside the 18 / fragments per person / `same` together | 12-22 people 1000+ | outside them | 12-22 owner's answers hidden: `same` together / `different` apart |
  |---|---|---|---|---|
  | State today | 0% / 1.21% / 1.0 / - | 37 | 4.9% | - |
  | rerun, 1-instant clash | 0.594% / 2.60% / 1.813 / 20.2% | 63 | 6.1% | 18.4% / 91.2% |
  | rerun, these changes | 0.594% / 2.46% / 1.813 / 24.0% | 37 | 5.2% (new passes) | 24.2% / 90.6% |

  With golden's answers in place the rerun keeps it as it is (wrong person 0%, outside 1.21% -> 1.20%). Golden's
  hidden `different` pairs stay apart at 88.7% in both reruns. (An earlier version of this table measured golden on
  the @labeler-a workspace; measurements use @refix.)

  Not adopted yet: the clash with the same-time rule's hip-gap test as well (a pair less than `VIEW_APART_HEIGHTS`
  apart in the image is no clash). 12-22 outside 5.2% -> 4.8%, but the owner's hidden `different` pairs apart
  90.6% -> 90.2% - stacked rowers are close in the image and two people. On golden @refix (answers hidden) it measured
  better: outside 2.46% -> 2.33%, fragments per person 1.813 -> 1.746, wrong person unchanged; open until 12-22 is
  resampled with it.

  The one extra wrong join under the hidden answers is a continuation link (tracklets 7750 -> 5095 of 12-22) that joins
  a person the owner had separated (answer evidence 1065); with his answers in place the State refuses it.

