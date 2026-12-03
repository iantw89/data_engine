# Data Engine (de2)

Human-in-the-loop labelling of multi-camera recordings: 2D detections, tracklets, tracks and identities, built by
machine rules and corrected by people, then exported as label sets into data_management.

The specification is [docs/REDESIGN.md](docs/REDESIGN.md) (section 0: ground rules and nomenclature).

## Layout

| Path | What |
|---|---|
| `src/de2/` | the system: state (`state.py`), geometry, grouping, proposers, questions, edits, export (`publish.py`), the data_management boundary (`dm_adapter.py`), the pipeline of a new recording (`pipeline/`), the web application (`web/`), the CLI (`cli.py`) |
| `src/data_engine/` | the support library de2 runs from the retired old engine: video and detection store readers, calibration and triangulation helpers, the old stage functions the pipeline calls, and the workers that run in data_management's and Autofit's interpreters (REDESIGN section 19) |
| `tests_de2/` | the test suite (no GPU, no models; a few tests read golden or real workspaces when present and skip otherwise) |
| `docs/REDESIGN.md` | the specification |

Workspaces live under `C:\data_engine_data\_next\<dataset>` (the data root is a site setting). Site settings
(repositories, interpreters, models, data root) are in `src/data_engine/config.py` (`SITE_DEFAULTS`), overridden by
`engine.local.json` at the repository root or `$DATA_ENGINE_CONFIG`.

## Checkouts

| Checkout | Branch | What |
|---|---|---|
| `C:\Users\iantw\git\data_engine-live` | `live` | the stable checkout the owner's server (port 8610) runs from; moves only by fast-forward to a `redesign` commit that passed the full suite, when the owner is about to restart |
| `C:\Users\iantw\git\data_engine-next` | `redesign` | the builders' main; each builder works in its own worktree on a branch made from it |
| `C:\Users\iantw\git\data_engine` | | holds the shared `.venv` and `engine.local.json`; not worked in |

## Running

Use the shared interpreter `C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe` with `PYTHONPATH=<checkout>\src`
(no venv in a checkout).

```powershell
$env:PYTHONPATH = "src"; $env:CUDA_VISIBLE_DEVICES = ""
C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe -m de2 --help
C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe -m de2 serve --port PORT     # the web application (8610 is the owner's, from live)
C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe -m de2 new DATASET           # pipeline of a new recording
C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe -m de2 pipeline DATASET      # its state per stage
```

GPU stages (`detect`, `reid-finetune`, `embed`, `recover-run`) are only written as queue lines and run only under
the owner's GPU queue (`gpuq run`); `python -m de2 gpu-stage` refuses to start outside it.

## Backing up and restoring a recording's state

A state backup is the only way to rebuild a recording's state; for golden @refix and felix 12-23 (imported from the
retired engine) there is no other. Details in REDESIGN section 19.4.

- **What:** `state.sqlite3` (SQLite backup API, consistent while the server runs), `arrays\`, `source.json`, `import\`
  in `<backup>\ws\`; no caches. Files other than the database are hard links when on the same volume: copy
  `_backups` elsewhere to survive a lost disk.
- **Where:** `C:\data_engine_data\_next\_backups\<recording>.<why>-<time>\ws\`.
- **Automatic:** before a recalibration's apply and before the same-time rule's admin apply.
- **On demand:** `python -m de2 backup DATASET` (refused while a reconcile, recalibration, detection replacement or
  same-time apply holds the recording).
- **Restore**, with the server that has the recording open stopped: move the recording's `state.sqlite3*`, `arrays\`,
  `source.json` and `import\` aside, copy the backup's `ws\` contents into the recording's folder, then check with
  `python -m de2 verify DATASET` and `python -m de2 status DATASET` before starting the server.

## Tests

```powershell
$env:PYTHONPATH = "src"; $env:CUDA_VISIBLE_DEVICES = ""
C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe -m pytest tests_de2 -q -p no:cacheprovider
```

About five minutes on the CPU.
