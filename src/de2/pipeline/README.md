# pipeline: a new recording from video to READY

How a recording's state is created and kept in step with its inputs, how alignment and calibration are confirmed, and
how the recording's re-id model is made. Back to [src/de2/README.md](../README.md) and the
[root README](../../../README.md). Detail: [docs/REDESIGN.md](../../../docs/REDESIGN.md) sections 2, 2.1, 2.2, 16, 18.

## Life of a recording

`python -m de2 new DATASET [--until STAGE] [--from STAGE] [--detections-from OLD_WORKSPACE] [--calibration-version V]
[--no-reid] [--limit-frames N]` runs it (resumable); `python -m de2 pipeline DATASET` shows it per stage. There is no
dependency on the retired engine's solve. A new recording comes only from here; nothing is imported from old
workspaces.

1. **Ingest** (`ingest`): the videos and exact frame times, from data_management's catalogue.
2. **Detect** (`detect`): people and poses as a GPU queue job. Alternatively, `--detections-from` adopts an existing
   detection store, read in place after checking file layout and coverage.
3. **Calibration** (`calibration`): data_management's mount check against the recording's pinned calibration version.
   Unchanged cameras are confirmed automatically, the rest by the admin.
4. **Alignment** (`align`): data_management's solver proposes a generation; the admin confirms it stretch by stretch,
   or corrects it into a new generation.
5. **Tracklets** (`tracklets`), then the two **Autofit** passes (`autofit`) on the confirmed alignment
   ([Autofit](#autofit)).
6. **Group** (`group`): the machine's rules produce evidence; the join decision commits what it is confident of. This
   creates the state.
7. **Re-id** (`reid`, optional, GPU queue): train the recording's model on strictly vouched pairs, then embed every
   clear detection. A recording on media another recording of the data root was built on references that one's
   model and vectors instead and needs no GPU job ([the media store](#the-media-store)).
8. **Decide again** (`decide`) with appearance: weak bridges between two looks are withdrawn and raised as questions;
   look-alikes across gaps are raised first.
9. **Warm** (`warm`): positions, proposers, first prompts. The recording becomes READY and labelers see it.

Labeling and publishing follow: [src/de2/README.md](../README.md), [publishing](../../../docs/publishing.md).

**Requirements.**

- Each stage writes a manifest when it completes: the fingerprint of its inputs (upstream outputs, settings, decisions,
  code), its outputs, metrics and timings. A stage is done only while its manifest matches its current inputs. A
  changed input makes it stale and it reruns.
- Every stage runs in a child process with a wall-clock limit and is safe to kill and rerun. A stage waiting for the
  admin or for a GPU job stops only what depends on it.
- Labelers see a recording only when warm has marked it READY. Admins see it as preparing, with stage and progress
  (Admin → Pipeline).
- The server does not need stopping for a pipeline step. It releases the recording while a stage rewrites its state,
  and answers "preparing" until it is READY again. The mechanism is a marker, no call between the processes: the
  writer puts `pipeline/rebuild.json`; the server, on every request to the recording and every
  `PIPELINE_RELEASE_CHECK_S`, closes everything it holds on the recording's files, writes `pipeline/released.json` and
  answers 409 `recording.preparing` while the marker is there (`core.is_ready` is false for any recording with it).
  The reset to the pristine state uses the same marker and takes the pipeline's `run.lock`, so a pipeline run and a
  reset exclude each other ([operations](../../../docs/operations.md#resetting-a-recording-to-its-pristine-state)).
- A rebuild that would discard human statements needs an explicit instruction naming who asked and why. The old state
  is kept aside (`replaced/`).
- GPU stages (`detect`, `reid-finetune`, `embed`, and the recovery's `recover-run`) are only written as queue lines
  (`pipeline/gpu/<job>.json`). They run only under the owner's queue (`gpuq run`); `python -m de2 gpu-stage` refuses
  to start outside it.

## Fingerprints

`stages.py` hashes the contents of these files into the stage fingerprints. Changing any of them (even a comment)
makes that stage stale on every recording. Downstream stages then rerun too wherever its outputs change, because
`core.py` adds upstream output digests to every fingerprint.

| Stage | Files whose bytes are hashed |
|---|---|
| ingest | `src/data_engine/workers/ingest_dm.py`, `src/data_engine/stages/ingest.py` |
| calibration | `src/data_engine/workers/calibration_dm.py` |
| align | `src/de2/pipeline/workers/align_worker.py` |
| tracklets | `src/data_engine/stages/tracklets.py`, `src/data_engine/adopted_cvat/prelabel_policy.json` (kept byte for byte: [why](../../data_engine/adopted_cvat/README.md)) |
| autofit | `src/de2/pipeline/workers/autofit_shim.py`; outside, Autofit's native worker (`native/tools/run_native_worker.py`) |
| group | every `src/de2/grouping/*.py` (the directory as a whole, by `glob("*.py")`) |
| decide | `src/de2/grouping/decide.py` |
| warm | `src/de2/questions.py` |

The fingerprints also cover settings (`config.py` values, the inherited `RECIPE` sections, `grouping.settings()`), the
admin's decisions, GPU job completion markers, and the detection store's file sizes and modification times. Only files
named above are hashed. A README or other non-`.py` file in `grouping/` or here changes nothing, but the convention is
to document `grouping/` from [src/de2/README.md](../README.md). Change a fingerprinted file only on purpose, and say in
the commit that it makes stages stale. Pending removals wait for the next such change (roadmap: dead code in
fingerprinted files).

## Alignment

data_management owns the alignment logic (one windowed solver, used by batch and by the live feed). The engine owns the
human confirmation.

- One solver proposes a *generation*: per camera and window an offset and a status (solved, carried, unresolved). The
  admin confirms it stretch by stretch on Admin → Alignment, which shows the evidence and a visual check. Correcting it
  produces a new generation.
- **The visual check** (`alignment.check`) shows, for a stretch, the same instant in the stretch's camera and in
  another one, with the stretch's camera at the proposed offset and two frames either side. It always shows the best
  moment the detections allow, and says which kind it is: *fast* (a wrist or ankle moving at least
  `config.ALIGN_CHECK_MIN_SPEED` box heights per frame on a person two cameras see; the other camera's joints are
  drawn as epipolar curves, and a wrong offset shows as joints off their curves), else *slow* (the fastest person two
  cameras see, same picture; neighbouring offsets look almost alike), else *plain* (no person matched in two cameras:
  the whole frames with their detections, no curves). Nothing is shown only when the camera has no video in the
  stretch, has no calibration, or no other camera has a frame there. The moments are cached per stretch in
  `gen_NNN/check/` under `alignment.CHECK_VERSION`; a cache of another version is recomputed. `python -m de2 align-confirm` does what the confirm button does. Nothing is confirmed
  automatically (`config.ALIGN_AUTO_CONFIRM` is False). Only the current format is supported; older generations are
  not read.
- **Change path** (`change.py`). New inputs on a recording that has human statements (a confirmed generation, a
  calibration decision, [Autofit passes](#autofit)) wait under `source.json` `pending`. `python -m de2 pipeline DATASET
  --change --preview` computes on a copy what applying them does, split into what any re-run of the machine rules does
  today and what the new inputs cause, and prints a fingerprint; `--change --apply --plan FINGERPRINT` applies exactly
  that plan after a backup (`<data root>/_backups/<recording>.before_change-<time>`), refuses when a statement came in
  since, and reports whether the result is the planned one. Applying is one machine statement that names the inputs
  (and re-times every detection for a new generation), the geometry rebuilt when instants or cameras moved, then
  reconcile and the same-time rule. Without human statements the recording is simply regrouped.
- **Write-back** (`writeback.py`). The confirmed generation is written back to data_management at publication
  ([publishing](../../../docs/publishing.md)).
- Improvements to alignment are made in data_management, correctly and from scratch, not preserved for compatibility.

## Calibration

data_management holds calibration, versioned, with one active version per dataset. A recording names a calibration
**version id and its sha256** and reads a hash-verified local copy. It holds no calibration file path into
data_management ([boundary](../../../docs/publishing.md#boundary-with-data_management)).

- **Standard since 2026-12-01: `v12_static_S9all`.** One lens model per camera, shared across dates (camera 6 is a
  different camera model with its own lens). It was fitted from static scene points the owner clicked plus vouched
  people. Each recording date has its own small per-camera rotation, measured by registering person-free background
  images against golden; the version carries these per-dataset poses. Held-out static error is 1 to 3 px on six
  cameras. The previous standard (`v5_tracks_ransac`, kept for rollback) was up to 150 px off in places.
- **A pipeline recording** pins its base version at its first calibration run: `new --calibration-version V`, else the
  dataset's active version at that moment. The mount check then decides per camera. No correction is offered for a
  camera whose pose the version already gives for that dataset. A decision that corrects or excludes a camera makes a
  de2 *candidate*, which becomes a data_management version only at publication.
- **A recording never changes calibration when the dataset's active version changes.** Admin → Calibration shows
  "Active differs", and the admin switches by version.
- **Recalibrating an imported recording** (`recalibrate.py`; Admin → Calibration, or `python -m de2 recalibrate
  DATASET VERSION [--apply]`). The plan is made on a copy; apply carries out exactly that plan, with a backup first. It
  rebuilds geometry and re-runs the machine rules; human statements are never altered. The plan separates what any
  re-run of the rules would do today from what the new calibration causes. Undo is a recalibration back to the previous
  version. Review its link removals item by item: the weak region of cameras 0 and 2 still refuses links there
  (roadmap).
- Recordings made before the data_management boundary are moved from file paths to versions with
  `python -m de2 dm-migrate [--apply]` (dry run first; never writes data_management).

## Autofit

The `autofit` stage runs Autofit's native tracker forward and backward (CPU, Autofit's interpreter, through
`workers/autofit_shim.py`). The Python tracker is retired: without the native build or its ray-net weights the stage
fails.

- **The store**: the recording's current detection store (`source.json` `detection_store`, after a replace its new
  generation), else the store the pipeline detected or adopted.
- **With a State** (`stages.autofit_state_inputs`) the worker takes the State's `kept` mask for that store (the shim's
  `--tracklets`), and the passes come with `rows.npz` (`det_<camera>`: the detection of every row), through which
  `grouping._autofit_by_det` reads them. Passes without it are read as the import's block: one detection per row,
  camera after camera.
- **Identity mode, with human statements.** Autofit gets the identity of every detection that is in a tracklet and not
  flagged out (`hints.npz`). Within `config.AUTOFIT_IDENTITY_GATE` x its match threshold a detection goes to its
  identity's track, or anyway once that track has taken none of them for `AUTOFIT_IDENTITY_REANCHOR_AFTER` frames; a
  track never takes another identity's detection; an identity with a track starts no second one; its track is kept
  while the identity appears later. Measured on golden against the refix truth: the wrong-person share of the labelled
  detections halves (0.29% -> 0.14%) at -0.4 points of coverage; felix 12-22: 411 -> 114 track ids forward
  ([config](../config.py)).
- **Look-ahead at close calls** (`config.AUTOFIT_LOOKAHEAD_*`, both passes): where a match was a close call Autofit
  also tries the frame without it and keeps the branch that rolls out cheaper over the next 10 frames. Felix 12-22,
  both passes combined, held-out blocks: disagreement with de2's identities 0.183% -> 0.164%; ~2.7x the CPU time.
- **The State's identities are not part of the stage's fingerprint**: every answer would make Autofit and the
  grouping stale. They are read when the stage runs. With human statements the new passes go to
  `inputs/autofit/run-<time>/` and wait as `pending` while the passes in use stay in use; the change path applies
  them. To refresh a recording's passes with its current identities: `python -m de2 new DATASET --from autofit --until
  autofit`, then `pipeline DATASET --change --preview` and `--change --apply --plan FINGERPRINT`.

## Re-identification

- Dense vectors for every clear detection, from a generic model and from a model trained on this recording
  (`reid-finetune`, then `embed`; `reid-eval` evaluates on the CPU).
- Training positives must be near-certain: only pairs vouched by simultaneous evidence or by people. A machine join is
  never a positive or a negative.
- Roles: ranking candidates, look-alike and purity suggestions, the two-looks rule, the across-gap suspicion, and a
  non-blocking warning on a person's join. Never an automatic join or veto ([lessons](../../../docs/design.md#lessons-and-dead-ends)).
- GPU stages run only through the queue, preemptible and resumable in chunks, with a memory cap and a watchdog.

### The media store

The owner's rule: project state and caches are per recording; the immutable underlying media is never duplicated.
What is computed only from the media (videos and detections) and from model weights is stored once per data root, in
`<data root>\_media\`, and referenced by every recording built on that media ([REDESIGN 2.3](../../../docs/REDESIGN.md)
has the keys and the states-and-transitions tables; `de2/media.py`).

- **Shared:** the re-id training crops, the training sample, the fine-tuned model, and both models' dense vectors with
  their ranking copies. **Per recording:** the state, the embed plan and its done-markers, `sample.npz`, the small
  records that hold the references (`cache/reid/model.json`, the dense `manifest.json`, `source.json` `media`).
- **Keys name every input**: the detection store's bytes (store id), each detection by generation, camera, frame and
  row (not by a recording's det id), the cut recipe, the other people of every frame (a crop blanks them), the model's
  weights, the training recipe and seed. Two recordings share an entry exactly when they agree on all of these.
- **The reid stage asks the store first, on the CPU.** A model trained from the same sample and vectors of the same
  plan are referenced; the job's marker is written with `reused_from` and no queue line. Measured on a 5-minute copy
  of golden: 87 s of CPU and 4 MB for a second recording, no GPU job.
- **A finished pass the detections changed under is embedded again.** A vector applies only while its detection keeps
  the observation it was cut from, so a re-detection (`de2.redetect`: new observations for the matched detections)
  voids nearly all of them while the pass's marker stays. The reid stage checks the share of the views it would embed
  now that have a current vector (`embed.current_share`); under `config.EMBED_MIN_CURRENT_SHARE` (0.9) it sets the
  pass aside (`dense.stale-<time>`), removes the marker and queues a fresh pass. Found 2026-12-12: felix 12-22 and
  12-23 17:30 had 0.1% after their re-detection, and every appearance user (questions, decide, look-alikes) read
  almost nothing. Note that `decide` runs again after new vectors: on a recording with answers, run the pipeline
  only with the owner's yes.
- **Write once.** An entry is written under a temp name and renamed into place only if absent, is read-only, and is
  never overwritten or deleted by de2. Never hard-link a recording's vector file to an entry: `embed.run` reopens its
  own `<model>.vec.npy` for writing.
- **After training, the checkpoints are deleted** (0.5 GB per recording; they only serve a resume).
- **Vectors of two runs on the same crops and weights are equivalent, not bit-identical** (the design's measurement:
  dot product at least 0.99996). Recordings that reference one entry read the same bytes.
- **A recording built before the store** keeps its own files and is read as before. `python -m de2 media-adopt
  DATASET [--apply]` moves them into the store, or replaces them by a reference when the store already holds the same
  rows and bytes (dry run by default; CPU; inside the container for a recording the server has open).

## Files

| File | Purpose |
|---|---|
| `core.py`, `child.py` | Manifests, staleness, progress, the stage runner; one stage in its own process |
| `stages.py` | Each stage's `fingerprint_<name>` and `run_<name>` |
| `alignment.py`, `calibration.py` | Alignment generations; the calibration decision |
| `change.py`, `writeback.py` | A new generation on a recording with a state; write-back at publication |
| `gpu.py` | Queue lines and completion markers, also for a job whose result the media store already held (starts no GPU work) |
| `oldview.py` | Runs the retired engine's stage functions on a pipeline workspace ([src/data_engine](../../data_engine/README.md)) |
| `workers/align_worker.py`, `workers/autofit_shim.py` | Run in data_management's and Autofit's interpreters (both fingerprinted) |

## Known issues

- The reid stage can ask the media store only where the site's generic re-id weights are readable (their sha256 is
  part of every model and vector key). Where they are not, it writes the queue lines as before and the jobs
  themselves find the entries and return without using the GPU.
- A recording that waits for its re-id jobs with crops cut before the media store has them in its own
  `cache/reid/crops`; the next run of the stage cuts them again into the store. `media-adopt` moves them instead.
- Stage fingerprints hash working-tree bytes. `src/de2/grouping/trim.py` and `src/de2/questions.py` have LF line ends
  in the `data_engine` checkout while a fresh checkout on Windows (`core.autocrlf=true`) gives CRLF, which makes
  `group` and `warm` stale on every recording. Do not re-checkout those files; a clone is not a place to judge
  staleness from.

- The de2 image takes Autofit (native tracker, `debug` package) from Autofit's `main` as committed at release time
  (services `hosts/<host>/de2-release.sh` archives it; the image records the commit as `AUTOFIT_GIT_COMMIT`). A
  commit to Autofit's `main` is not a release: it reaches the server with the next de2 release.

- The data_management containers still run the previous calibration until their configuration is switched (a
  data_management task).
</content>
