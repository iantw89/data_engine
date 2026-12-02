# Data Engine agent guidance

This repository is de2 (`src/de2`, tests in `tests_de2`), the system of record for labelling multi-camera
recordings, plus `src/data_engine`, the support library de2 runs from the retired old engine. Read
[README.md](README.md) and the spec [docs/REDESIGN.md](docs/REDESIGN.md) first; its section 0 has the ground rules
and the owner's nomenclature (detection, tracklet, track, identity - do not drift).

## Rules

- Human evidence is append-only and keyed by detection ids. A human statement is superseded only by a later
  explicit human statement (a retract, or an answer to a conflict). Only what a person asserted is recorded as a
  human statement; anything a machine rule records carries a machine source (`machine:...`) and gives way to any
  human answer.
- Never invent labels: no interpolation, no default identity (the one owner's exception, export gap filling, is in
  REDESIGN section 17.4).
- Never publish into the real data_management label store without the admin's explicit confirmation (REDESIGN
  section 17: typed tag, every gate passed, the site setting `publish_real_store_cleared`).
- Every read and write of data_management goes through `de2/dm_adapter.py`. No data path of data_management
  (recordings, labels, calibrations, catalogue) in de2 or in the old-engine code it runs; `tests_de2/test_dm_boundary.py`
  scans for them.
- GPU work only through the owner's gpuq queue (see the global GPU allocation rules). The pipeline only writes the
  queue lines; `python -m de2 gpu-stage` refuses to run outside `gpuq run`.
- Do not modify `data_management`, `cvat_labeling` or `Autofit` from this repository's work unless the owner asks.
- `src/data_engine/stages/ingest.py`, `stages/tracklets.py`, `workers/ingest_dm.py`, `workers/calibration_dm.py` and
  `workers/autofit_tracks.py` are fingerprinted by the pipeline: an edit makes that stage stale on every recording
  (REDESIGN 19.1). Change them only on purpose.
- Every de2 threshold lives in `de2/config.py`, with where its value comes from.
- Checkouts:
  - `C:\Users\iantw\git\data_engine-live` (branch `live`) is the STABLE checkout the owner's server (port 8610) runs
    from. `live` moves only by fast-forward to a `redesign` commit that passed the full suite, when the owner says he
    is about to restart. Never edit it, and never stop or restart the server: the owner restarts it himself - say when
    a restart is needed.
  - `C:\Users\iantw\git\data_engine-next` (branch `redesign`) is the builders' main. Each builder works in its own
    git worktree on a branch made from `redesign`.
  - `C:\Users\iantw\git\data_engine` (the main checkout) holds the shared `.venv` and `engine.local.json` and is
    not worked in.
- Python: `C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe` with `PYTHONPATH=<checkout>\src`. Never create a
  venv, a `.venv` junction or a symlink in a worktree, and never run `git worktree remove` or `git clean` near one (a
  forced remove once followed a junction and deleted part of the shared venv).
- Real workspaces under `C:\data_engine_data\_next` and the old engine's workspaces under `C:\data_engine_data` are
  read only for builders; work on scratch copies.
- Tests: `-m pytest tests_de2 -q -p no:cacheprovider` (CPU, about five minutes).
