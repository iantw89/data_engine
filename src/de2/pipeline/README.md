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
5. **Tracklets** (`tracklets`), then the two **Autofit** passes (`autofit`) on the confirmed alignment.
6. **Group** (`group`): the machine's rules produce evidence; the join decision commits what it is confident of. This
   creates the state.
7. **Re-id** (`reid`, optional, GPU queue): train the recording's model on strictly vouched pairs, then embed every
   clear detection.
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
  and answers "preparing" until it is READY again.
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
| tracklets | `src/data_engine/stages/tracklets.py`; outside this repository `cvat_labeling/prelabel_policy.json` |
| autofit | `src/data_engine/workers/autofit_tracks.py`, `src/de2/pipeline/workers/autofit_shim.py`; outside, Autofit's native worker when built |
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
  produces a new generation. `python -m de2 align-confirm` does what the confirm button does. Nothing is confirmed
  automatically (`config.ALIGN_AUTO_CONFIRM` is False). Only the current format is supported; older generations are
  not read.
- **Change path** (`change.py`). A new confirmed generation on a recording that has human statements re-times every
  detection in one machine statement, rebuilds geometry, and runs reconcile as a plan to accept. Without human
  statements the recording is simply regrouped.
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

## Re-identification

- Dense vectors for every clear detection, from a generic model and from a model trained on this recording
  (`reid-finetune`, then `embed`; `reid-eval` evaluates on the CPU).
- Training positives must be near-certain: only pairs vouched by simultaneous evidence or by people. A machine join is
  never a positive or a negative.
- Roles: ranking candidates, look-alike and purity suggestions, the two-looks rule, the across-gap suspicion, and a
  non-blocking warning on a person's join. Never an automatic join or veto ([lessons](../../../docs/design.md#lessons-and-dead-ends)).
- GPU stages run only through the queue, preemptible and resumable in chunks, with a memory cap and a watchdog.

## Files

| File | Purpose |
|---|---|
| `core.py`, `child.py` | Manifests, staleness, progress, the stage runner; one stage in its own process |
| `stages.py` | Each stage's `fingerprint_<name>` and `run_<name>` |
| `alignment.py`, `calibration.py` | Alignment generations; the calibration decision |
| `change.py`, `writeback.py` | A new generation on a recording with a state; write-back at publication |
| `gpu.py` | Queue lines and completion markers (starts no GPU work) |
| `oldview.py` | Runs the retired engine's stage functions on a pipeline workspace ([src/data_engine](../../data_engine/README.md)) |
| `workers/align_worker.py`, `workers/autofit_shim.py` | Run in data_management's and Autofit's interpreters (both fingerprinted) |

## Known issues

- The data_management containers still run the previous calibration until their configuration is switched (a
  data_management task).
</content>
