# Operations

Where the engine runs from, its settings and data, its commands, and how a recording's state is backed up and
restored. Back to the [root README](../README.md). The rules about these (who may edit or restart what) are in
[AGENTS.md](../AGENTS.md).

## Checkouts

| Checkout | Branch | What |
|---|---|---|
| `C:\Users\iantw\git\data_engine` | `main` | The main line. Each change is made in its own git worktree on a branch made from `main` and merged back into `main`. This checkout also holds the shared `.venv`. |
| `C:\Users\iantw\git\data_engine-live` | `live` | The stable checkout the owner's server (port 8610) runs from. It moves only by fast-forward to a `main` commit that passed the full suite, when the owner is about to restart. |

**The owner restarts his server himself**, when told a release is ready. Pages and server must come from the same
commit.

## Running

Use the shared interpreter `C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe` with `PYTHONPATH=<checkout>\src`.
There is no venv in a checkout. Set `CUDA_VISIBLE_DEVICES=""` for everything but a queued GPU job.

### Commands

`python -m de2 --help` is authoritative. As of this writing:

| Command | Does |
|---|---|
| `serve [--port P]` | The web application |
| `user add EMAIL --role manager\|labeler`, `user remove EMAIL`, `user list` | Accounts (also on the Users page; admins only come from `signin.toml`, [below](#signing-in)) |
| `new DATASET [...]`, `pipeline DATASET`, `align-confirm` | A new recording ([pipeline](../src/de2/pipeline/README.md)) |
| `group` | Group a pipeline recording natively (no human input) |
| `status`, `verify`, `done` | What a workspace holds; the stored state against a full rebuild; what is left |
| `warm` | Appearance vectors, 3D positions and the proposers' index |
| `reconcile`, `recalibrate`, `replace-detections` | Locked operations that show a plan, then apply it |
| `backup DATASET [--backup-root DIR]` | Back up a recording's state now |
| `publish` | Build label-set drafts only (publication is confirmed on Admin → Publish) |
| `dm-migrate [--apply]` | Move recordings from calibration file paths to data_management versions |
| `recover-plan`, `recover-apply`, `fit-links`, `reid-eval` | CPU sides of recovery, the link model, re-id evaluation |
| `recover-run`, `embed`, `reid-finetune`, `gpu-stage` | GPU work: only under `gpuq run` |

### GPU work

All GPU work goes through the owner's queue (`gpuq`). The pipeline writes the queue lines
(`pipeline/gpu/<job>.json`), and `gpu-stage` refuses to run outside `gpuq run`. The web application and the tests need
no GPU.

## Settings

- **Site settings** (repositories, interpreters, models, `publish_real_store_cleared`) default to `SITE_DEFAULTS` in
  `src/data_engine/config.py`. They are overridden by `engine.local.json` at the root of the checkout the process runs
  from, or by the file `$DATA_ENGINE_CONFIG` names. Each checkout therefore has its own: the `live` checkout's
  `engine.local.json` is what the owner's server reads. A builder's worktree has none and runs on the defaults
  (publishing refused).
- **Thresholds** are in `src/de2/config.py`, each with where its value comes from.

### Signing in

Sign-in works like GymView's: Google, or a one-time code e-mailed through Resend. Only addresses with an account
get in. The behaviour and the roles are described in [web/](../src/de2/web/README.md#accounts-and-signing-in).

- **`<data root>\signin.toml`** (private, never in a repository; re-read when it changes):
  ```toml
  admin_emails = ["..."]                  # the only admins; nothing else makes one
  email_from = "Autofit Data Engine <login@getautofit.com>"
  # public_url = "https://..."            # optional: the Google redirect is <public_url>/oauth2callback;
                                          # without it, the address the browser used
  resend_api_key = "..."                  # GymView's key (C:\srv\fitcam\config\gymview.secrets.toml)
  [google]                                # GymView's OAuth client; leave out to offer only e-mailed codes
  client_id = "..."
  client_secret = "..."
  ```
  The Google client needs `<public address>/oauth2callback` among its authorized redirect URIs. Without the file
  nobody can sign in.
- **The server** for the tunnel: `python -m de2 serve` (no `--dev`) on 127.0.0.1:8610. cloudflared connects on
  loopback and sends `X-Forwarded-Proto: https`, so the session cookie is marked Secure. `--dev` turns sign-in off
  and makes everybody who reaches the port the admin: never run it while the tunnel routes to 8610.
- Codes live in the server's memory, so a restart discards codes that were sent but not used. Sessions are kept in
  `app.sqlite3` and survive restarts.

## Data root and workspaces

- de2's data root is `C:\data_engine_data\_next` (`DE2_DATA_ROOT` overrides it; `src/de2/workspace.py`). It holds one
  workspace per recording (`<data root>\<dataset>`; golden's is `golden_20250505071549_20250505080000@refix`), the accounts database `app.sqlite3`, the
  private sign-in settings `signin.toml` ([signing in](#signing-in)), `_backups\`, `_logs\` and `_dm_cache\`. A recording in preparation is hidden from labelers.
- The retired engine's workspaces under `C:\data_engine_data\<dataset>` are read only. Two recordings still read from
  them (next section), and a pipeline may adopt a detection store from one (`new --detections-from`).

### Error log

`<data root>\_logs\errors.log` holds unhandled server errors and reported browser errors (marked `CLIENT`), with
request, stack, recording and prompt, so a reported failure can be read afterwards.

## The two imported recordings

golden @refix and felix 12-23 were imported from the retired engine. Imports no longer exist: the importer and the
retired engine's code are removed, and a new recording comes only from the pipeline. Until the roadmap item
"self-contained recordings" is done, these two recordings:

- read at run time from their old workspace in place: the detection store, `dataset.json`, frame index, tracklets, the
  old appearance vectors and the old re-id model. Those workspaces must stay.
- carry import-era traces: machine links with the rules `import:assoc` / `import:link` (shown as "earlier engine"), the
  `import/` snapshot, and `old_workspace` / `round` / `snapshot` in `source.json`.
- **can be rebuilt only from a state backup.** There is no other way.

What their state kept of the old human answers: [REDESIGN 12.6, 19.3](REDESIGN.md).

## Backing up and restoring a recording's state

Detail: [REDESIGN 19.4](REDESIGN.md).

- **What:** `state.sqlite3` (SQLite backup API, consistent while the server runs), `arrays\`, `source.json` and
  `import\`, in `<backup>\ws\`. Caches, reports and a pipeline workspace's `inputs\` / `pipeline\` are not included.
  Files other than the database are **hard links** when on the same volume: a backup costs no space but does not
  survive a lost disk. Copy `_backups` elsewhere for that (roadmap: off-disk copy).
- **Where:** `<data root>\_backups\<recording>.<why>-<YYYYmmdd-HHMMSS>\ws\`.
- **Automatic:** before a recalibration's apply and before the same-time rule's admin apply.
- **On demand:** `python -m de2 backup DATASET`. It is refused while a reconcile, recalibration, detection replacement
  or same-time apply holds the recording. Take one before any operation on golden @refix or felix 12-23 that is not
  backed up automatically.
- **Restore.** The owner first stops the server that has the recording open.
  1. Move the recording's `state.sqlite3`, `state.sqlite3-wal`, `state.sqlite3-shm`, `arrays\`, `source.json` and
     `import\` aside.
  2. Copy the backup's `ws\` contents into the recording's folder. `cache\` may stay.
  3. Check with `python -m de2 verify DATASET` and `python -m de2 status DATASET` before the server starts again.

Pipeline steps that rewrite a recording keep the replaced state aside (`replaced\`) in the workspace.

## Machines

- **Main workstation:** one RTX 4090 (24.5 GB), shared with the owner's own experiments.
- **Second machine:** an RTX 5090, which runs Linux containers only.

Check free GPU memory and free commit before starting anything heavy ([AGENTS.md](../AGENTS.md#operating-constraints)).
</content>
