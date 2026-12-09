# Operations

Where the engine runs from, its settings and data, its commands, and how a recording's state is backed up and
restored. Back to the [root README](../README.md). The rules about these (who may edit or restart what) are in
[AGENTS.md](../AGENTS.md).

## Checkouts

| Checkout | Branch | What |
|---|---|---|
| `C:\Users\iantw\git\data_engine` | `main` | The main line, where changes are made and committed (no separate worktree per change). This checkout also holds the shared `.venv`. |
| `C:\Users\iantw\git\data_engine-live` | `live` | The stable checkout the owner's server (port 8610) is built from. It moves only by fast-forward to a `main` commit that passed the full suite, when the owner is about to release. |

**The owner releases and restarts his server himself**, when told a release is ready. Pages and server must come from
the same commit.

## The server container

The owner's server runs as the container `de2-de2-1` (stack `de2`, managed in Portainer) on the WSL Docker engine of
the workstation, published on 127.0.0.1:8610 for the Cloudflare tunnel, `restart: unless-stopped`. It is never
started natively while the container exists. The image is defined here (`docker/Dockerfile`, built FROM
data_management's `fitcam-gpu` image, which holds data_management's and Autofit's interpreters); the stack and the
host's values are in the services repository (`stacks/de2/compose.yml`, `hosts/ian-4090/de2.env`).

**A recording can be built inside the container** (since 2026-12-08), with the same CPU stages as on the workstation:
the image adds BoT-SORT (`ultralytics`, CPU torch) for tracklets, and Autofit's `debug` package and NATIVE tracker
(built for Linux from the Autofit checkout, build context `autofit`) for the autofit stage. Measured on the 5-minute
golden clip against a Windows-native build: tracklets byte-identical; Autofit's track assignments identical, its 3D
poses within 0.003 in (floating point). GPU stages still run natively through the queue. The image takes Autofit's
native source at build time: after a change in `Autofit/native`, rebuild the image (a release does).

- **Release = fast-forwarding `live`.** A watcher on the workstation (systemd timer `autofit-de2-watch` in WSL,
  services `hosts/wsl/de2-watch.sh`) compares `live`'s commit with the running container's every minute and, when
  they differ, runs `de2-release.sh`: it builds the image from `live` (a few minutes), records the commit for
  publication provenance, and recreates the container (sessions survive; e-mailed codes not yet used do not). A
  failed build leaves the old container serving and is not retried for that commit (`journalctl -u
  autofit-de2-watch`). A container stopped on purpose (Portainer) is left stopped. By hand:
  `wsl -d Ubuntu -- sh /mnt/c/Users/iantw/git/services/hosts/ian-4090/de2-release.sh`. A restart alone (Portainer)
  keeps the old code.
- **Mounts:** `C:\data_engine_data` at `/data_engine_data` (the data root is `/data_engine_data/_next`; the retired
  engine's workspaces are read beside it), Google Drive through the host's export directory at `/drive`
  (`mydrive` read only, `data` = data_management's store, `gpuq`), `C:\cvat_labeling_data` read only, data_management's
  cache `C:\srv\fitcam\cache`, and `C:\srv\de2\config` with the container's `engine.local.json` (a copy: edit both
  when a site setting changes).
- **Paths:** recordings store absolute workstation paths. The container reads them through `DE2_PATH_MAP` and writes
  them back in the workstation's form (`src/data_engine/site_paths.py`, applied by `Workspace.source`, the pipeline's
  `read_json` / `write_json`, the state's `source.json` writes and `Dataset`), so native processes keep working on the
  same files. The alignment worker hands `dataset.json` to data_management's library, which reads the file itself: under
  a map it gets a translated copy (`cache/align_dataset.local.json`), never the stored file. GPU queue lines name the workstation's interpreter and checkout (`DE2_GPU_PYTHON`, `DE2_GPU_SRC`). Model paths of the site configuration are translated the same way (`Site.model`).
- **Commands while the container serves:** run every command that writes a recording inside it,
  `docker exec de2-de2-1 de2-entrypoint de2 <command> ...` (for example `backup DATASET`). SQLite locks and process
  ids are not shared between Windows and the container, so a native writer next to the container can corrupt a
  state or start a second pipeline. GPU stages (`gpu-stage` under `gpuq run`) stay native: they only exchange files.
  `de2-entrypoint check` prints the resolved paths and mounts.

## Running

Use the shared interpreter `C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe` with `PYTHONPATH=<checkout>\src`.
There is no venv in a checkout. Set `CUDA_VISIBLE_DEVICES=""` for everything but a queued GPU job.

### Commands

`python -m de2 --help` is authoritative. As of this writing:

| Command | Does |
|---|---|
| `serve [--port P]` | The web application |
| `user add EMAIL --role manager\|labeler`, `user remove EMAIL`, `user list` | Accounts (also on the Users page; admins only come from `signin.toml`, [below](#signing-in)) |
| `guide-publish [--from DIR]` | The labelers' guide into `<data root>\_guide` ([below](#the-labelers-guide)); native, beside the container |
| `new DATASET [...]`, `pipeline DATASET`, `align-confirm` | A new recording ([pipeline](../src/de2/pipeline/README.md)) |
| `group` | Group a pipeline recording natively (no human input) |
| `status`, `verify`, `done` | What a workspace holds; the stored state against a full rebuild; what is left |
| `warm` | Appearance vectors, 3D positions and the proposers' index |
| `reconcile`, `recalibrate`, `replace-detections` | Locked operations that show a plan, then apply it |
| `backup DATASET [--backup-root DIR]` | Back up a recording's state now |
| `publish` | Build label-set drafts only (publication is confirmed on Admin → Publish) |
| `dm-migrate [--apply]` | Move recordings from calibration file paths to data_management versions |
| `recover-plan`, `recover-apply`, `fit-links`, `reid-eval` | CPU sides of recovery, the link model, re-id evaluation |
| `media-adopt DATASET [--apply]` | Move a recording's own re-id model, vectors and training crops into the data root's media store, or replace them by a reference to an identical entry; delete its re-id checkpoints. CPU, nothing recomputed, dry run by default ([the media store](../src/de2/pipeline/README.md#the-media-store)) |
| `recover-run`, `embed`, `reid-finetune`, `gpu-stage` | GPU work: only under `gpuq run` |

### GPU work

All GPU work goes through the owner's queue (`gpuq`). The pipeline writes the queue lines
(`pipeline/gpu/<job>.json`), and `gpu-stage` refuses to run outside `gpuq run`. The web application and the tests need
no GPU.

## Settings

- **Site settings** (repositories, interpreters, models, `publish_real_store_cleared`) default to `SITE_DEFAULTS` in
  `src/data_engine/config.py`. They are overridden by `engine.local.json` at the root of the checkout the process runs
  from, or by the file `$DATA_ENGINE_CONFIG` names. Each checkout therefore has its own: the `live` checkout's
  `engine.local.json` is what the owner's server reads. The `data_engine` checkout has none and runs on the defaults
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
- **The server** for the tunnel: `python -m de2 serve` (no `--dev`) on 127.0.0.1:8610 ([the container](#the-server-container)
  serves on 0.0.0.0 inside it, published on the host's 127.0.0.1:8610). cloudflared connects on
  loopback and sends `X-Forwarded-Proto: https`, so the session cookie is marked Secure. `--dev` turns sign-in off
  and makes everybody who reaches the port the admin: never run it while the tunnel routes to 8610.
- Codes live in the server's memory, so a restart discards codes that were sent but not used. Sessions are kept in
  `app.sqlite3` and survive restarts, with an admin's "viewing as someone" on them
  ([web](../src/de2/web/README.md#viewing-as-someone-admins)); the session table's three columns for it are added in
  place the first time a server with that feature opens the database.

## Data root and workspaces

- de2's data root is `C:\data_engine_data\_next` (`DE2_DATA_ROOT` overrides it; `src/de2/workspace.py`). It holds one
  workspace per recording (`<data root>\<dataset>`; golden's is `golden_20250505071549_20250505080000@refix`), the accounts database `app.sqlite3` (accounts, sessions, assignments and the pages' activity signal for [time spent](../src/de2/web/README.md#time-spent)), the
  private sign-in settings `signin.toml` ([signing in](#signing-in)), `_backups\`, `_logs\`, `_dm_cache\`,
  `_guide\` (the labelers' guide the Guide page shows, [below](#the-labelers-guide)) and `_media\`. A recording in preparation is hidden from labelers.
- `_media\` is the media store: re-id crops, models and appearance vectors computed from the videos and detections,
  one copy per media, referenced by every recording built on it ([pipeline](../src/de2/pipeline/README.md#the-media-store)).
  Its entries are read-only and written once. Never edit, overwrite or delete anything in it by hand: several
  recordings and their backups may read the same entry, and nothing removes entries yet (a sweep that checks every
  recording and backup is on the roadmap). Deleting a recording's folder leaves its entries.
- The retired engine's workspaces under `C:\data_engine_data\<dataset>` are read only. Two recordings still read from
  them (next section), and a pipeline may adopt a detection store from one (`new --detections-from`).

### Error log

`<data root>\_logs\errors.log` holds unhandled server errors and reported browser errors (marked `CLIENT`), with
request, stack, recording and prompt, so a reported failure can be read afterwards.

### The labelers' guide

The guide's text lives in this repository, `docs/labeler_guide/` (`guia.md`, the Spanish master; `guide.en.md`;
screenshots in `images/`, referred to as `images/<name>.png`). The guide writer owns its content and commits it on
`main`. The Guide page does not read the repository: the server reads `<data root>\_guide\` at every request, so a
corrected guide reaches the labelers without a release or a restart.

- **Publish:** from the `data_engine` checkout, `python -m de2 guide-publish` (default `--from` this checkout's
  `docs\labeler_guide`, default data root `C:\data_engine_data\_next`). The next load of the Guide page shows it.
- **What it copies:** the `.md` files at the top of the folder and the images (`.png`, `.jpg`, `.jpeg`, `.gif`,
  `.webp`) in `images\`. Hidden files (`.gitkeep`) are skipped. Anything else (another folder, another type, a link)
  refuses the whole copy and changes nothing. The folder must hold `guia.md` or `guide.en.md`.
- **How:** the files are written to a new folder `_guide.new-<time>-<pid>` beside `_guide`, which is then renamed aside,
  the new one renamed into place, and the old one deleted. A rename that fails because the server has a file open is
  retried for 5 s. In the instant between the two renames a page load says "The guide is not available yet"; a reload
  shows the new guide.
- **Natively, beside the container.** Commands that write a recording run inside the container because SQLite locks
  and process ids are not shared between Windows and it. `guide-publish` writes only `_guide` and its two temporary
  folders: no recording, no database, no process marker; the server only reads `_guide`. The container sees the same
  files through its bind mount of `C:\data_engine_data` (WSL's `/mnt/c`, 9p/drvfs; files written by Windows show
  there as readable by everyone, checked 2026-12-07), as it already reads the natively edited `signin.toml`. The image holds `src`
  only, not `docs`: inside the container the command would need `--from` a mounted folder (not tried).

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
  The media store (`_media\`) is not backed up per recording: a backup's `source.json` names the entries the recording
  used (`media`), and they stay in the store. A lost store is remade by the GPU jobs.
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
