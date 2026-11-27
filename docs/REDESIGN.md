# de2: the redesigned Data Engine core (build spec)

Status: in progress, started 2026-11-26. This file is the contract every builder works from.
Owner's decisions are in the "Redesign in progress" section of the Data Engine handoff doc.

## 0. Ground rules (binding)

* Nomenclature (owner's, do not drift): **detection** (one box + keypoints, one camera, one time),
  **tracklet** (detections of ONE camera over time, one object), **track** (tracklets of any cameras,
  contiguous in time, one object), **identity** (the physical object itself; class `person` for now, other
  classes will come - never hard-code "person" into schema or logic). raw / pure / fragmented / complete as in
  the handoff doc. Do not use: piece, component, atom, cluster, linked track, global track (except when naming
  an old file's field in the importer).
* Never publish labels into the real data_management label store. Never print or commit credentials.
* Do not stop or start processes you did not start. The web server on port 8600 and every workspace under
  `C:\data_engine_data\<dataset>` belong to the current engine: READ ONLY. Never write there. The old package
  `src/data_engine` in this worktree is frozen at commit 6d8f18f: do not edit it; you may import from it.
* No GPU work of any kind (the machine's GPU is managed by a queue; nothing here needs it).
* Human evidence is append-only and keyed by detection ids. A human statement is only ever superseded by a
  later explicit human statement (a `retract` row, or an answer to a conflict question).
* Never invent labels: no interpolation, no default identity.
* New code lives in `src/de2/` and `tests_de2/` only. State lives under `C:\data_engine_data\_next\`.
* Python: `C:\Users\iantw\git\data_engine\.venv\Scripts\python.exe` with
  `PYTHONPATH=C:\Users\iantw\git\data_engine-next\src`. Tests:
  `... -m pytest tests_de2 -q` from `C:\Users\iantw\git\data_engine-next`. Do NOT create a venv, a `.venv`
  junction or symlink in this worktree, and do not `pip install` anything.
* Do not `git commit`, `git push`, switch branches or touch other worktrees. Only edit the files you own (your
  brief names them). If you need a change in someone else's file, say so in your report.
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

Large immutable inputs (detection shards, video, calibration, alignment) are read in place from the old
workspace / site paths; never copied, never written.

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
Design everything so that only `det` ids are durable.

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
* Listeners: `State.subscribe(fn)`; after every operation `fn(outcome)` is called (the positions cache and the
  web layer use it).

Scale to design for: 2.1 M detections, 26 k tracklets, 14 k identities (most tiny), 3 k evidence rows.
Target: any single operation under 100 ms on felix, `State.open` under 5 s.

## 6. Geometry  (`de2/geometry3d.py`)

Reuses `data_engine.geometry` and `data_engine.solve.tracks3d` (gated N-view triangulation; nothing
interpolated) with the calibration and sync table named in `source.json`.
`positions(identity, t0=None, t1=None)` -> per sync instant the root position and the joints, cached per
identity and invalidated by the `ranges` of each outcome. `seen_apart(tracklets_a, tracklets_b)` -> the two
groups are measured at >= `config.APART_MIN_INSTANTS` common instants more than `config.APART_M` apart (0.5 m),
or a camera shows both at the same instants with different poses (not a double detection). Registers itself in
`State.checks`.

## 7. Proposers  (`de2/propose.py`)

Pure functions over the state; they never write. `attach(tracklet)` -> identities whose projected 3D pose the
tracklet's detections match, with score and number of instants compared. `links(identity)` -> identities that
could be the same object at another time: not overlapping while seen apart, no human `different`, reachable
(speed), ranked by motion and appearance (vectors imported from the old workspace where they exist), each with
a probability. `auto_attach(tracklets)` commits an attach through `add_machine_edges` (rule `attach`) only when
the best candidate is unique and above `config.ATTACH_*`; used after a cut on the `detached` tracklets.
No other machine joins in this milestone.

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

FastAPI + static vanilla JS, no build step. Pages: recordings; Work (the question runner, one layout for all
four shapes); People (a lane per identity over time, largest first); Person (its tracks and tracklets with
crops; direct edits: join with another person, "not this person" on a tracklet or image, cut here, not a
person, bad pose); Log (the evidence log with undo = retract). Every answer and edit shows what it changed.
Crops come from the shared video through the old package's `data_engine.render` / `data_engine.video`.
Every user-visible string, including errors, is an i18n key with English and Spanish text; the server returns
`{code, values}` for errors, never English prose. Sign-in reuses `data_engine.accounts` with its own database
under `C:\data_engine_data\_next\app.sqlite3`; roles admin and labeler; one labeler per recording.

## 10. CLI  (`python -m de2 ...`)

`import DATASET [--round N]`, `status DATASET`, `verify DATASET`, `serve [--port 8610]`, `user add NAME --role R`.

## 11. Later milestones (not now)

Reconcile with a reviewable difference; replacing detections (`gen`); comparison against the old solution and
the golden @refix reference; publishing whole recordings; measured machine join rules; recovery of missed
detections as first-class detections.
