# Data Engine agent guidance

This repository is de2 (`src/de2`, tests in `tests_de2`), the system of record for labelling multi-camera
recordings. It also holds `src/data_engine`, the support library de2 runs from the retired engine. Read
[README.md](README.md) first: the goal, the nomenclature (do not drift) and the map of the other READMEs. Then read
the README of the area you change, and the section of [docs/REDESIGN.md](docs/REDESIGN.md) it links to.

## Keeping the READMEs current

The READMEs are the source of truth for how the engine is and how to work in it. Chat and briefs are
not. The build spec ([docs/REDESIGN.md](docs/REDESIGN.md)) holds the detail the READMEs link into.

- **Always keep the READMEs up to date.** A change that alters behaviour, an interface, a command, a flag, a setting, a
  rule, a threshold quoted in a README, a file's place, a known issue or the roadmap updates the README that owns that
  fact in the same commit. Update the REDESIGN section it links to in the same commit as well. A change is not finished
  until the documents describe it. Before you finish, search the docs for what you changed and fix every stale
  statement.
- **Each fact lives in one place.** The map in [README.md](README.md#where-to-read) says which README owns which kind of
  fact. Other files link to it rather than repeat it.
  - Goal, nomenclature, interfaces, roadmap: the root README.
  - Rules for agents: this file.
  - Principles, acceptance, measurements and lessons: [docs/design.md](docs/design.md).
  - The system and its state: [src/de2/README.md](src/de2/README.md).
  - The pipeline: [src/de2/pipeline/README.md](src/de2/pipeline/README.md).
  - Pages and tools: [src/de2/web/README.md](src/de2/web/README.md).
  - Publishing and data_management: [docs/publishing.md](docs/publishing.md).
  - Checkouts, settings and backups: [docs/operations.md](docs/operations.md).
  - Tests: [tests_de2/README.md](tests_de2/README.md).
  - Activity labelling (planned): [docs/activity.md](docs/activity.md); the labelling guide:
    [docs/labelling_guide.md](docs/labelling_guide.md).
  - How a labeler works (the guide the Guide page shows; the guide writer's): [docs/labeler_guide/](docs/labeler_guide/).
    The Help page links to it; pages and READMEs do not repeat it.
- **Current state only.** READMEs describe the system as it is, not how it got there. History appears only as a known
  risk or dead end to avoid repeating ([docs/design.md](docs/design.md#lessons-and-dead-ends)). Remove what a change
  makes obsolete; do not mark it as "was".
- **Roadmap.** The root README's Roadmap table is the owner's tracker. Update it in the same commit whenever an item
  starts, finishes, changes scope or order, or a new direction is agreed. A released item leaves the table.
- **Known issues.** Each area README ends with "Known issues". Add what you find, and remove an item in the change that
  fixes it.
- Never put a README (or any file) inside `src/de2/web/static/` (packaged and scanned by the tests) or change a
  fingerprinted file to edit documentation ([pipeline fingerprints](src/de2/pipeline/README.md#fingerprints)).

## Binding rules

**Standing constraints from the owner.**

- Never publish labels into the real `data_management` label store without human confirmation.
- Never print or commit credentials. Do not stop processes that are not yours: the engine's web server (the container `de2-de2-1` on port 8610), the data management and Reolink-downloader containers, gymview and TensorBoard are the owner's. The containers are never started natively. While the de2 container runs, a de2 command that writes a recording runs inside it (`docker exec de2-de2-1 de2-entrypoint de2 ...`), never natively ([operations](docs/operations.md#the-server-container)).
- Human evidence is append-only and keyed by detection keys; a human answer is only ever superseded by a later explicit human answer.
- All GPU work goes through the owner's GPU allocation queue (`gpuq`), preemptible and resumable by default; cloud GPUs need the owner's approval per job.

**Never traded away.**

- **The machine never overrides a person.** A machine proposal that a human statement forbids is dropped silently.
- **Only what a person asserted is a human statement.** Anything a machine rule records carries a machine source
  (`machine:...`) and gives way to any human answer. A pre-filled label, a default or a sibling the person said nothing
  about is not a human statement.
- **A machine join is never evidence**: not training data, not support for a later rule. Only human statements and
  measured geometry are.
- **Never invent labels.** No interpolation, no default identity. What cannot be measured is unknown. The one
  exception is the owner's: the export fills 3D gaps of at most 5 instants and marks them `interpolated`
  ([publishing](docs/publishing.md#what-is-exported)).
- **Publishing needs a person's confirmation, and covers whole recordings only.** In code, writing to the real store
  needs the confirmation screen and the setting `publish_real_store_cleared` ([publishing](docs/publishing.md)).
- **Detections are replaced, never invalidated.** Better detections inherit the ids of the ones they replace, so
  statements keep their meaning.
- **Only detection ids are durable.** Tracklet and identity numbers change with edits and must never key anything that
  has to last.
- **Two tracks at the same time are two people only when they are seen apart** (measured apart in 3D, or apart in one
  view). Being tracked twice at once proves nothing.
- **Nothing in the interactive application needs a GPU.** GPU stages only write queue lines; `python -m de2 gpu-stage`
  refuses to run outside `gpuq run`.

**Repository rules.**

- Every read and write of data_management goes through `src/de2/dm_adapter.py`. No data path of data_management
  (recordings, labels, calibrations, catalogue) in de2 or in the old-engine code it runs; `tests_de2/test_dm_boundary.py`
  scans for them.
- Do not modify `data_management`, `cvat_labeling` or `Autofit` from this repository's work unless the owner asks.
- Fingerprinted files change only on purpose. An edit to any file the pipeline hashes makes that stage stale on every
  recording ([the list](src/de2/pipeline/README.md#fingerprints)).
- Every de2 threshold lives in `src/de2/config.py`, with where its value comes from.
- Checkouts ([docs/operations.md](docs/operations.md#checkouts)): never edit the stable `live` checkout, and never stop
  or restart the owner's server. The owner restarts it himself; say when a restart is needed. Work in the standard
  `data_engine` checkout on `main`; do not make a separate worktree per feature or bug (the `live` checkout is what
  protects the server). Agents working there at the same time touch only their own files and commit only their own.
- Python: the shared interpreter with `PYTHONPATH=<checkout>\src`. Never create a venv, a `.venv` junction or a symlink
  in a checkout. Never run `git worktree remove` or `git clean` near the checkouts: a forced remove once followed a
  junction and deleted part of the shared venv.
- Real workspaces (the data root on the WSL disk, `/data_engine_data/_next` in the containers) and the retired engine's
  workspaces beside it are read only for builders; work on scratch copies (`C:\data_engine_data\_scratch`, which the
  containers see at `/data_engine_data/_scratch`). Nothing on Windows opens the real data root. Before any operation on golden @refix or felix 12-23 that is not
  backed up automatically, take a backup ([operations](docs/operations.md#backing-up-and-restoring-a-recordings-state)).

## How a change is made

The owner's standing instruction: "Don't allow many small bugfixes to accumulate into a patchwork of buggy solutions." and "Make sure the answers fit into the complete data model and consider the full range of user flows. The states we could be in, and where we could go, and what will be interpretable for the human."

**Designed.**

- **Cause before fix.** First trace a report to its cause in the code and the data, with a reproduction where
  possible. Never patch a symptom where it shows.
- **Think in states and transitions: the person's and the system's.** The owner's instruction above covers both. Do
  it on paper for every change, before building it.
  - *The person.* Write down the states a person can be in and every event that can arrive in each (select, image
    verdict, someone else, paint, confirm, cancel, undo, skip, not sure, navigate away, another prompt arriving, the
    server saying the page is stale). Every cell must have a defined outcome a person can interpret. The edit-flow
    state table in [REDESIGN 12.7](docs/REDESIGN.md) is the model.
  - *The system.* List every copy of the truth the change makes or reads: the stored state, a value kept in memory or
    on disk, a background job's snapshot, a page's view. For each copy, list every event that can reach it: a commit,
    an undo, an attempt that is rolled back, a detection change, a calibration or settings change, a restart or crash,
    another thread or process, and every other code path that reads or writes it. Every cell must say how the copy
    stays exact (keyed by everything it is computed from, or checked or dropped when that event arrives), or why the
    event cannot reach it. A new kind of copy, event or path extends the one discipline
    ([derived state](src/de2/README.md#derived-state-and-caches), [REDESIGN 5a](docs/REDESIGN.md)) and its tests;
    it never sits beside them. A page's copies, and everything floating on it that is about them (a pending edit, its
    preview, a selection), are reached by one event, the change bus, which also carries changes made elsewhere
    ([when the recording changes](src/de2/web/README.md#when-the-recording-changes)).
  - *Waiting.* Say who holds what while the work runs (the recording's lock above all) and what everyone waiting
    sees. Work that holds the lock is short and never waits on anything. Long work runs without it and says what it is
    doing. A person sees progress or a truthful reason, never an unexplained "Loading…". Better still, they do not
    wait: the person's table says what they will most likely do next in each state, and that is prepared in the
    background before they do it (design principle 16). A new view, panel or step of a flow names what it makes
    likely next, and its hint goes through the one mechanism ([prepared before it is opened](src/de2/web/README.md#prepared-before-it-is-opened)).
- **Every way in and every way out.** A tool reachable by six paths must behave the same from all six. A value that
  several code paths read is checked the same way on all of them, through one entry point rather than a check repeated
  at each. When one path behaves differently, the design is wrong, not that path.
- **Ask what the human will understand.** After every commit: is it clear what was saved, what is still being asked,
  and what the buttons now refer to?
- **Look for the duplicate.** When the same intention is represented in two places, or one task type has two
  implementations, remove one. Do not guard the second.
- **Fit the data model.** A fix must be expressible in terms of detections, tracklets, links and statements. If it
  needs a special case, the model or the principle is missing something: say so and decide it, do not improvise.
- **Design-level changes are proposed first.** A plan, and a mock-up where it is visual, goes to the owner for approval
  before building. Plain defects with a clear cause are fixed and reported.

**Built.**

- The orchestrating agent keeps the top-level design and delegates building to lower-cost builder agents with complete
  briefs; it verifies their work and is the final arbiter.
- A builder that finds the approved design wrong or incomplete stops that part and reports with options. It does not
  invent a special case.
- Builders work on scratch copies of recordings. The owner's workspaces and running servers are read-only to them.
- Delete what is replaced. Old mechanisms are removed in the same change, and the spec and READMEs are rewritten to
  describe the system as built, not its history.
- Every run needs a deadline, and a long wait needs inspecting. Background agents have stalled for a whole night on a
  hung test suite, on a server that never exits, and on unbounded parallel jobs. Agents sharing one scratch folder
  overwrote each other's files: use your own.

**Verified.**

- **Measure, do not assume.** Set thresholds from measurements on real recordings and record them with the
  measurement. Judge a machine rule by inspecting cases by eye (contact sheets) as well as by score.
- **Compare the grouping before and after**, not only the state's self-check. A passing invariant check once hid 81
  wrongly split people.
- **Tests enforce the principle, not the instance** ([tests_de2/README.md](tests_de2/README.md)).
- **Check it on screen, with real keys and clicks**, in English and Spanish, at 1400×900 and 1280×720. Reports say what
  was seen on screen and what only in tests.
- **Report honestly.** State plainly what was not checked, what failed, and what was only inferred. Long reports start
  with a summary.

**Released.**

- Builders edit the `data_engine` checkout, never `live`. The owner's server runs from the stable `live` checkout, which moves forward only
  to a commit that passed the full suite, and only when the owner is about to restart.
- Pages and server must always match. Serving from a folder being edited caused false errors three times.

## Operating constraints

**Optimization (the owner's words).**

- Always optimize your implementations before running long workloads. Especially when using the GPU. Profile the GPU and ensure you are maximizing SM occupancy and utilization and seek to achieve the highest throughput.
- Check things such as: Does moving video/image decoding/encoding onto the GPU help? Have you elided all unnecessary copies between CPU / GPU? Have you tried using smaller float widths in the GPU? Have you torch compiled? Are you using ONNX and TensorRT? Have you parallelized tasks on the CPU? And all standard optimization techniques in algorithms / data structures.

**Before starting anything heavy,** check free GPU memory and free commit (the machine runs out of commit before RAM).
Run tests and experiments under a memory guard. A process that grows past the guard is stopped and diagnosed, not
rerun. The machines are described in [docs/operations.md](docs/operations.md#machines).
</content>
