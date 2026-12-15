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
(built for Linux from Autofit's committed `main`, build context `autofit`, never the checkout's current branch) for the autofit stage. Measured on the 5-minute
golden clip against a Windows-native build: tracklets byte-identical; Autofit's track assignments identical, its 3D
poses within 0.003 in (floating point). The image takes Autofit's native source at build time: after a change in
`Autofit/native`, rebuild the image (a release does).

**The GPU stages run in the same image**, in service `de2-gpu` of the stack: one container per gpuq job, with the GPU
(NVDEC included) and the server's mounts and settings, so a job runs the released code on the server's files. The image
adds CUDA torch to de2's venv (re-id training, embedding) and to data_management's (the detect worker, with the base's
TensorRT 10.9 and ONNX Runtime GPU; NVDEC through PyNvVideoCodec), and fast-reid's working tree (build context
`fastreid`). The server's container never sees the GPU (`CUDA_VISIBLE_DEVICES` empty). Nothing runs from a workstation
checkout or interpreter. Measured on felix 12-08 (2026-12-14, 2,000 frames of each of 6 cameras, against the
workstation's detections): the same speed (38 frames/s), 85,711 detections against 85,697; TensorRT builds its own
engine on Linux, so the values are not identical (fp16): matched boxes within 0.28 px median, 3.3 px p99; scores
within 0.002 median; joints both sides are sure of (confidence > 0.5) within 0.09 px median, 1.9 px p99 (the
large differences are joints below 0.5 jumping between two peaks). TensorRT engines are cached next to each model (`.cache/`), built per platform.

- **Release = fast-forwarding `live`.** A watcher on the workstation (systemd timer `autofit-de2-watch` in WSL,
  services `hosts/wsl/de2-watch.sh`) compares `live`'s commit with the running container's every minute and, when
  they differ, runs `de2-release.sh`: it builds the image from `live` (a few minutes), records the commit for
  publication provenance, and recreates the container (sessions survive; e-mailed codes not yet used do not). A
  failed build leaves the old container serving and is not retried for that commit (`journalctl -u
  autofit-de2-watch`). A container stopped on purpose (Portainer) is left stopped. By hand:
  `wsl -d Ubuntu -- sh /mnt/c/Users/iantw/git/services/hosts/ian-4090/de2-release.sh`. A restart alone (Portainer)
  keeps the old code.
- **Mounts:** the WSL disk's `/srv/de2/data` at `/data_engine_data` (the data root is `/data_engine_data/_next`; the
  models `_models` and the retired engine's workspaces are beside it), builders' scratch `C:\data_engine_data\_scratch`
  at `/data_engine_data/_scratch`, Google Drive through the host's export directory at `/drive`
  (`mydrive` read only, `data` = data_management's store, `gpuq`), `C:\cvat_labeling_data` read only, data_management's
  cache `C:\srv\fitcam\cache`, and `C:\srv\de2\config` with the container's `engine.local.json` (a copy: edit both
  when a site setting changes).
- **Paths:** recordings store absolute paths in the workstation's form (`C:\data_engine_data\...`, `G:\My Drive\...`).
  The container reads them through `DE2_PATH_MAP` and writes them back in that form (`src/data_engine/site_paths.py`,
  applied by `Workspace.source`, the pipeline's `read_json` / `write_json`, the state's `source.json` writes and
  `Dataset`), so stored values and fingerprints stay as they were. `C:\data_engine_data` is only the stored name of
  `/data_engine_data`: the files are on the WSL disk, and nothing on Windows reads or writes them. The alignment worker hands `dataset.json` to data_management's library, which reads the file itself: under
  a map it gets a translated copy (`cache/align_dataset.local.json`), never the stored file. GPU queue lines name the host's launcher (`DE2_GPU_LAUNCH`, [GPU work](#gpu-work)) and the container's paths. Model paths of the site configuration are translated the same way (`Site.model`).
- **Commands while the container serves:** run every command that writes a recording inside it,
  `docker exec de2-de2-1 de2-entrypoint de2 <command> ...` (for example `backup DATASET`, `reset DATASET ...`). SQLite locks and process
  ids are not shared between Windows and the container, so a native writer next to the container can corrupt a
  state or start a second pipeline. GPU stages run in their own container of the image ([GPU work](#gpu-work)).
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
| `valid-area DATASET [--refresh \| --plan \| --apply PLAN \| --undo \| --list \| --restore \| --sheets DIR --of PLAN]`, `valid-area --all --refresh` | Mark the detections outside the site's approved valid area; kept up to date by the machine ([below](#the-valid-area)) |
| `pristine DATASET [BACKUP --by NAME [--note TEXT]]` | Show, or set, which backup is the recording's pristine state ([reset](#resetting-a-recording-to-its-pristine-state)) |
| `reset DATASET --by NAME --note TEXT [--apply]`, `reset DATASET --recover` | Put a recording back to its pristine state, also while the server serves it; a dry run without `--apply` |
| `publish` | Build label-set drafts only (publication is confirmed on Admin → Publish) |
| `dm-migrate [--apply]` | Move recordings from calibration file paths to data_management versions |
| `recover-plan`, `recover-apply`, `fit-links`, `reid-eval` | CPU sides of recovery, the link model, re-id evaluation |
| `media-adopt DATASET [--apply]` | Move a recording's own re-id model, vectors and training crops into the data root's media store, or replace them by a reference to an identical entry; delete its re-id checkpoints. CPU, nothing recomputed, dry run by default ([the media store](../src/de2/pipeline/README.md#the-media-store)) |
| `recover-run`, `embed`, `reid-finetune`, `gpu-stage` | GPU work: only under `gpuq run` |

### GPU work

All GPU work goes through the owner's queue (`gpuq`). The pipeline writes the queue lines
(`pipeline/gpu/<job>.json`), a replace of the detections writes a re-embed's (`cache/appearance/embed.request.json`,
shown on the Recordings page as "recomputing requested"), and `recover-plan` prints the recovery's. The web
application and the tests need no GPU.

- **The lines** (`de2.pipeline.gpu.queue_lines`, one builder for every GPU command): `gpuq submit ... --preemptible
  --resumable`, then `gpuq run <JOB_ID> --wait --detach -- <launcher> <de2 command> --data-root <root>`. gpuq runs the
  launcher on IAN-4090: services `hosts/ian-4090/de2-gpu.cmd` (`DE2_GPU_LAUNCH`) hands the job id to WSL and runs
  `de2-gpu.sh`, which starts `docker compose run --rm de2-gpu de2 <de2 command>`, a container named
  `de2-gpu-<job id>`. Paths after the launcher are the container's.
- **Only under the queue.** `gpu-stage`, `recover-run`, `embed` and `reid-finetune` on the GPU start only with a
  queue job id (`de2.pipeline.gpu.in_queue`). gpuq stops the process it started when a job is cancelled, which does
  not reach the container, so the job reads its record in the queue every minute and ends itself (exit 143) when the
  queue no longer runs it. Every job resumes where it stopped when it runs again.

## Settings

- **Site settings** (repositories, interpreters, models, `publish_real_store_cleared`) default to `SITE_DEFAULTS` in
  `src/data_engine/config.py`. They are overridden by `engine.local.json` at the root of the checkout the process runs
  from, or by the file `$DATA_ENGINE_CONFIG` names. Each checkout therefore has its own: the `live` checkout's
  `engine.local.json` is what the owner's server reads. The `data_engine` checkout has none and runs on the defaults
  (publishing refused).
- `valid_area_exempt` (a site setting, default `[]`): the recordings (workspace names) that are never marked outside
  the site's valid area. Every other recording whose site has an approved area in its calibration's frame is
  ([below](#the-valid-area)). The container's copy of `engine.local.json` is the one its commands read. The retired
  setting `valid_area_enforcement` is ignored (an old file that has it loads as before; `valid-area DATASET` notes it):
  remove it when convenient.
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

- de2's data root is `/data_engine_data/_next` in the containers: on the WSL disk `/srv/de2/data/_next` (ext4; from
  Windows `\\wsl.localhost\Ubuntu\srv\de2\data\_next`, for reading and for editing `signin.toml` only). It was on
  `C:` until 2026-12-14: SQLite and file reads through the WSL mount of a Windows drive cost ~50 ms a full table scan,
  and Windows SQLite next to the container once lost a recording's WAL file ([design](design.md#lessons-and-dead-ends)).
  `DE2_DATA_ROOT` overrides it (`src/de2/workspace.py`; its default `C:\data_engine_data\_next` serves the
  workstation's tests and scratch copies). It holds one
  workspace per recording (`<data root>\<dataset>`; golden's is `golden_20250505071549_20250505080000@refix`), the accounts database `app.sqlite3` (accounts, sessions, assignments and the pages' activity signal for [time spent](../src/de2/web/README.md#time-spent)), the
  private sign-in settings `signin.toml` ([signing in](#signing-in)), `_backups\`, `_logs\`, `_dm_cache\`,
  `_guide\` (the labelers' guide the Guide page shows, [below](#the-labelers-guide)) and `_media\`. A recording in preparation is hidden from labelers.
  A recording's folder may also hold `pristine.json` (which backup is its pristine state) and `resets\` (every reset:
  who, why, and the people's events it kept for the time table); neither is part of a backup, and a reset or a
  restore leaves both ([reset](#resetting-a-recording-to-its-pristine-state)).
- `_media\` is the media store: re-id crops, models and appearance vectors computed from the videos and detections,
  one copy per media, referenced by every recording built on it ([pipeline](../src/de2/pipeline/README.md#the-media-store)).
  Its entries are read-only and written once. Never edit, overwrite or delete anything in it by hand: several
  recordings and their backups may read the same entry, and nothing removes entries yet (a sweep that checks every
  recording and backup is on the roadmap). Deleting a recording's folder leaves its entries.
- The retired engine's workspaces beside it (`/data_engine_data/<dataset>`: felix 12-22, felix 12-23 17:30, golden
  @refix, the ones recordings still name) are read only. Two recordings still read from
  them (next section), and a pipeline may adopt a detection store from one (`new --detections-from`).

### Error log

`<data root>\_logs\errors.log` holds unhandled server errors and reported browser errors (marked `CLIENT`), with
request, stack, recording and prompt, so a reported failure can be read afterwards.

### The labelers' guide

The guide's text lives in this repository, `docs/labeler_guide/` (`guia.md`, the Spanish master; `guide.en.md`;
screenshots in `images/`, referred to as `images/<name>.png`). The guide writer owns its content and commits it on
`main`. The Guide page does not read the repository: the server reads `<data root>\_guide\` at every request, so a
corrected guide reaches the labelers without a release or a restart.

- **Publish:** `wsl -d Ubuntu -- sh /mnt/c/Users/iantw/git/services/hosts/ian-4090/de2-guide-publish.sh` runs
  `de2 guide-publish --from` the `data_engine` checkout's `docs/labeler_guide` (mounted read only) in a one-off
  container of the image, into the server's data root. The next load of the Guide page shows it.
- **What it copies:** the `.md` files at the top of the folder and the images (`.png`, `.jpg`, `.jpeg`, `.gif`,
  `.webp`) in `images\`. Hidden files (`.gitkeep`) are skipped. Anything else (another folder, another type, a link)
  refuses the whole copy and changes nothing. The folder must hold `guia.md` or `guide.en.md`.
- **How:** the files are written to a new folder `_guide.new-<time>-<pid>` beside `_guide`, which is then renamed aside,
  the new one renamed into place, and the old one deleted. A rename that fails because the server has a file open is
  retried for 5 s. In the instant between the two renames a page load says "The guide is not available yet"; a reload
  shows the new guide.
- **In a container.** The data root is on the WSL disk, so nothing on Windows writes `_guide`; `guide-publish` writes
  only `_guide` and its two temporary folders (no recording, no database, no process marker).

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
  survive a lost disk.
- **Off the disk, nightly:** every recording's `state.sqlite3` and `source.json`, `app.sqlite3` and `signin.toml`, at
  03:30 (Pacific), to `G:\My Drive\FitnessData\backups\de2\de2-<UTC time>.tar.gz` (kept 30 days; ~35 MB each).
  services `hosts/wsl/de2-backup.sh` (systemd timer `autofit-de2-backup`, installed by `install-de2-backup.sh`) takes
  the copies inside the server container with SQLite's backup API, checks each (`integrity_check`), then archives them
  to Drive; when Drive is unreachable the run fails and the snapshot stays in `/srv/de2/data/_nightly`
  (`journalctl -u autofit-de2-backup`). Arrays, detections and caches are not in it: the pipeline rebuilds them. To
  restore a recording's answers, unpack the archive and put its `state.sqlite3` in place with the server stopped.
- **Where:** `<data root>\_backups\<recording>.<why>-<YYYYmmdd-HHMMSS>\ws\`.
- **Automatic:** before a recalibration's apply, before the same-time rule's admin apply and before an explicit
  valid-area `--apply` (not before the machine's own refreshes of the mark: [below](#the-valid-area)).
- **On demand:** `python -m de2 backup DATASET`. It is refused while a reconcile, recalibration, detection replacement
  or same-time apply holds the recording. Take one before any operation on golden @refix or felix 12-23 that is not
  backed up automatically.
- **Reset to the pristine state:** the server keeps running ([next section](#resetting-a-recording-to-its-pristine-state)).
- **Restore** (any backup; the way for every case the reset refuses: no pristine mark, another backup than the
  marked one, inputs that changed). The owner first stops the server that has the recording open.
  1. Move the recording's `state.sqlite3`, `state.sqlite3-wal`, `state.sqlite3-shm`, `arrays\`, `source.json` and
     `import\` aside.
  2. Copy the backup's `ws\` contents into the recording's folder. `cache\` may stay.
  3. Check with `python -m de2 verify DATASET` and `python -m de2 status DATASET` before the server starts again.

Pipeline steps that rewrite a recording keep the replaced state aside (`replaced\`) in the workspace.

## The valid area

What it is and what may mark a detection: [de2 README](../src/de2/README.md#the-valid-area). The commands (inside the
container while it serves, like every command that writes a recording):

```
de2 valid-area DATASET                       what is in force, the area it is held to (or why none), whether up to date
de2 valid-area DATASET --refresh [--by WHO] [--backup]   bring the mark up to date (nothing when it is)
de2 valid-area --all --refresh [--by WHO]    the same for every recording of the data root
de2 valid-area DATASET --plan                what would be marked now: <workspace>/valid_area/plan_<id>.json + .npz
de2 valid-area DATASET --sheets DIR --of ID  contact sheets of that plan (reads video frames one at a time)
de2 valid-area DATASET --apply ID --by WHO   back up, then the one machine statement
de2 valid-area DATASET --list                what is marked, per tracklet
de2 valid-area DATASET --restore --by WHO [--det N ...] [--tracklet T ...]
de2 valid-area DATASET --undo --by WHO       retract the application (until the next refresh)
```

- **Nothing needs running by hand.** The pipeline's warm stage, a re-detection, a recalibration and a pipeline change
  refresh the mark themselves. `--refresh` is for what nothing refreshes: a newly approved area version or calibration
  frame in data_management, a changed `valid_area_exempt`, a release that changed the rule or its thresholds, and a
  recovery's new detections. `--all --refresh` goes through every recording and reports each (`none`, `applied`,
  `undone`, `nothing_to_mark`, `failed`); exit 1 when one failed. The author is `valid-area (automatic)` unless `--by`.
- A refresh that is up to date reads only. One that re-plans asks a serving process to let go first and the recording
  answers "preparing" until the plan is applied (minutes). An automatic refresh takes no backup; `--backup` takes one.
- `--plan` changes no state; it takes minutes on an hour of seven cameras (it measures every identity's 3D and has
  data_management classify every detection) and keeps the evidence in the workspace's cache.
- `--apply` is refused for a recording `valid_area_exempt` names, and unless data_management still enforces the very
  area version the plan pins (approved, the recording's calibration in its world frame), the detections and the
  calibration are the plan's, and no application is in force. It writes `_backups\<recording>.before_valid_area-<time>` first.
- `--apply`, `--undo`, `--restore` and a `--refresh` that writes ask a serving process to let go of the recording while they write, with the
  pipeline's marker ([pipeline](../src/de2/pipeline/README.md)): for those seconds the recording answers "preparing",
  then the server opens the state again from the files. A request in flight is not lost, but a person in the middle
  of an edit sees one failed request and must repeat it. They are refused while a pipeline run or a reset holds the
  recording. `--no-release` skips the marker: only when no server serves the recording.
- The exact undo is `--undo`. The backup is for a state that no longer verifies: restore it as any backup
  ([above](#backing-up-and-restoring-a-recording-s-state)).
- A mark in force locks nothing: a re-detection, a recalibration and a pipeline change lift it inside their own lock
  and refresh it at their end ([de2 README](../src/de2/README.md#the-valid-area)); their record (`valid_area`) says
  what the refresh did. If one fails midway the recording is left unmarked and consistent, its error says so, and
  `--refresh` marks it again.
- `--sheets` reads each frame from the recording's videos. On this workstation stage the videos locally one file at a
  time (the videos are on Google Drive) and delete the copies; the CLI itself reads them in place, one reader.

## Resetting a recording to its pristine state

For a labeler's practice recording: back to the state it was handed out in, **while the server serves it**. No stop,
no restart. Design, refusals and the tables of who sees what: [REDESIGN 19.5](REDESIGN.md); code `src/de2/reset.py`.
While the container serves, run the commands inside it (`docker exec de2-de2-1 de2-entrypoint de2 ...`); natively
they work on a data root no container serves.

1. **Say which backup is pristine** (once per recording; never guessed from the oldest or newest):
   `de2 pristine DATASET` lists the recording's backups with what each holds;
   `de2 pristine DATASET <backup folder name> --by NAME --note TEXT` marks one (`<recording>\pristine.json`). Refused
   for another recording's backup, a backup taken on other inputs or before the recording's last pipeline step, and a
   state that does not verify.
2. **Dry run:** `de2 reset DATASET --by NAME --note TEXT` prints the mark, the pristine and the current counts and the
   steps, or the refusal. Nothing changes.
3. **Reset:** the same with `--apply`. It copies and verifies the pristine state, asks the server to release the
   recording, **backs up the current state** into `_backups\<recording>.before_reset-<time>\` (the labeler's work is
   never lost), exchanges the files, verifies in place and records who and why in `<recording>\resets\log.jsonl` and
   beside that backup. About a second on a 5-minute recording.
- **Refused** (exit 1, nothing changed): no mark; the marked backup gone or changed; inputs or pipeline results
  changed since the mark; the pipeline working on the recording or the recording not READY; a reconcile,
  recalibration, detection replacement or same-time apply running; a publication or a draft in progress; another
  reset; no `--by` or `--note`.
- **Failed** (exit 2): everything is put back and the recording is as it was; the message says why
  (`reset.files_held`: a process kept a file open for 60 s; `reset.changed_meanwhile`: an answer was saved during the
  reset, run it again). The backup a failed reset took stays; it is a plain backup.
- **Interrupted** (the command was killed): the recording answers "being prepared" until `de2 reset DATASET --recover`
  (or the next reset) puts it back or finishes it.
- **What the labeler sees:** for about a second requests answer "This recording is being prepared again"; an open
  page then notices the change by itself (its version check, every 5 s) and shows the pristine state. No reload. An
  answer sent in that second is not saved.
- **What stays:** accounts, assignments, sessions, the guide, the media store, the recording's caches, inputs and
  drafts. **Time spent** stays too: the reset keeps the people's answer events in `resets\`, and the admin's table
  counts them ([web](../src/de2/web/README.md#time-spent)).
- **To give the work back** with the server running: mark `<recording>.before_reset-<time>` as pristine, reset to
  it, then mark the real pristine backup again (the mark is one per recording; the time table counts the returned
  work once). Or restore that backup as above, server stopped.
- **It needs the release that contains it, once.** The command runs from the container's code, and the pages'
  version token and the recordings-list rule for a released recording are part of the same change. After that release
  no reset needs a restart.

## Machines

- **Main workstation:** one RTX 4090 (24.5 GB), shared with the owner's own experiments.
- **Second machine:** an RTX 5090, which runs Linux containers only.

Check free GPU memory and free commit before starting anything heavy ([AGENTS.md](../AGENTS.md#operating-constraints)).
</content>
