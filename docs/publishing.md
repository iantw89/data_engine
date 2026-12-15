# Publishing and the boundary with data_management

How a recording's labels leave the engine, and how the engine talks to data_management. Back to the
[root README](../README.md) (which lists the interfaces and what is published so far). Detail:
[REDESIGN 17 and 18](REDESIGN.md). Code: `src/de2/publish.py`, `interest.py`, `compare_ref.py`, `dm_adapter.py`,
`dm_migrate.py`, `pipeline/writeback.py`.

**For consumers.** The field-by-field description of the label sets (units, clocks, scope, how to use the of-interest
mark) is data_management's `docs/dataset_interface.md`, in the data_management repository. This document says what the
engine does and why, not the fields.

## What is exported

- Whole recordings only, as a NEW label set. A publication never replaces an existing set, and in particular never the
  CVAT-era `cvat_identity` sets. It goes through data_management's label store, never by writing files into it. A
  correction is a newer version: tag `de2_<scene>_v<N>`, which names the previous de2 version's sets in `supersedes`.
  There is no undo.
- Four sets, in publication order: `frame_alignment`, `two_d_tracklets`, `three_d_tracks`, `identities`. An activity
  label set is planned as a fifth ([activity publishing](activity.md#publishing)).
- **Scope: only the identities of interest** (owner, 2026-12-02, "for now"; `config.PUBLISH_ONLY_OF_INTEREST` = True).
  Their 2D detections, identity rows and 3D tracks are exported; everyone else is left out of all four sets. Each set's
  production notes begin with the scope sentence and the counts left out. The images therefore contain people with no
  label: an unlabeled person is not a negative.
- **Of interest** is a human statement about an identity, made by the publisher on Admin → Publish (keys I / N on the
  row under the pointer). It is anchored on the detections the publisher saw, so it survives merges and renumbering.
  Without a statement, the machine suggests a default: long-lived (30 s), clear (300 clear detections) and placed in the
  scene in 3D. People only ever seen in 2D are not of interest by default.
- Every 3D position carries its source (`measured` or `interpolated`) and the number of cameras that measured it. A
  position is measured when its root or at least one joint is. Gaps of up to 5 instants inside a track are interpolated
  per channel and marked; longer gaps stay absent; nothing is extrapolated. This is the owner's one exception to "never
  invent labels".
- A 2D identity assignment is marked human-reviewed when its tracklet is an endpoint of an active human `same` inside
  its identity, and machine-assigned otherwise.
- Unusable detections are left out altogether. Single-camera identities keep their identity in 2D and have no 3D
  positions.
- Published labels name the calibration version and sha256 that produced them.

## The flow on Admin → Publish

Publish is a section of the Admin page.

1. **Draft** (a background job; `python -m de2 publish` builds drafts only). The four sets are written to the
   workspace's `drafts/<tag>/`, with `draft.json`, `summary.json`, and `check.json`. The check is data_management's own
   validator run in a throw-away store.
2. **Differences** against the dataset's reference set (`cvat_identity` for golden) and against the previous de2
   publication.
3. **Confirmation** (admin only). The screen shows:
   - the draft's counts, with "N of M people are exported (of interest)";
   - the check result and the calibration version and hash;
   - the exact set names;
   - what blocks, and the differences.

   The admin types the tag to confirm. Each open person of interest (one with something listed under "What is left":
   [what is left](../src/de2/README.md#what-is-left-for-a-person); the engine never calls a person done) needs its own
   acknowledgement. The confirmation is recorded as human evidence of kind `publish`.
4. **Publication.** A fresh check runs first. Then data_management is written, in order:
   - a de2 calibration candidate is registered as a new version;
   - the provenances are registered;
   - the sets are published (`replace=False`), and the store's `validate` runs;
   - the calibration is activated for the dataset, only when the publisher chose the recording's own;
   - a pipeline recording's confirmed alignment generation is written back.

   On any failure the sets this publication made are deleted, and nothing else.

**What blocks:**
- a change being applied right now;
- a failed `verify` or a failed check;
- a stale draft;
- the store's format;
- an unregistered or non-active calibration, until the publisher chooses;
- an open person of interest who is not acknowledged;
- the real store not cleared (below).

**A draft goes stale** on any new answer: its basis is the state's last evidence id, the calibration sha256, the
of-interest statements, and who is of interest now. A changed basis, changed files, or a version that is no longer the
next one also makes it stale. A stale draft is refused; build a new one.

**The real store is guarded in code.**
- `dm_adapter.open_store` refuses data_management's real label store without the confirmation.
- Publishing into it also needs the site setting `publish_real_store_cleared` = true. That setting is read from
  `engine.local.json` at the root of the checkout the server runs from: for the owner's server, the `live` checkout
  ([operations](operations.md#settings)).
- The test suite sets `DE2_PUBLISH_FORBID_REAL`, which forbids the real store whatever else is set.

## Boundary with data_management

- **One module.** Every read and write of data_management goes through `src/de2/dm_adapter.py`. It runs
  data_management's own code (`dataset_api`, `calibration_store`, `label_sets`, `alignment_record`) in data_management's
  interpreter (site setting `interpreters.data_management`). That covers the dataset description, video references,
  alignment, calibration versions and label sets. de2 holds no data path into data_management: no recordings root, no
  label, calibration or catalogue directory. `tests_de2/test_dm_boundary.py` scans de2 and the old-engine code it runs
  for such paths.
- **Identifiers.** A dataset is its id: the workspace name without `@...` (golden @refix is
  `golden_20250505071549_20250505080000`). A calibration is a version id with its sha256. The recording reads a local
  copy under `<data root>/_dm_cache/calibrations/<sha256>.json`, verified against the sha256 whenever it is opened.
- **Who holds calibration.** data_management, versioned, with one active version per dataset. Every application
  (Autofit included) resolves calibration through data_management by dataset and version. A calibration is registered
  or activated there only when a person confirms a publication. A recording never follows a change of the dataset's
  active version; the admin switches it by version ([pipeline](../src/de2/pipeline/README.md#calibration)).
- **When data_management fails.** If it is unreachable, pages and geometry keep working from the verified copy and
  publishing is blocked. A missing version is refused. A hash mismatch means the file is never used. Details:
  [REDESIGN 18](REDESIGN.md).
- **The site's valid area.** data_management holds each site's valid area (the floor
  region where people count), versioned, a draft until a person approves it (its `docs/valid_area.md`). Since
  2026-12-13 the adapter can read it: the site of a dataset, the versions, the version to show (may be a draft), the
  version to enforce (an approved one, else explicitly unbounded with the reason), whether a calibration is in the
  area's world frame (`same`, `different` or `unknown`), and a local copy of the version's document under
  `<data root>/_dm_cache/valid_areas/<sha256>.json`, verified against the sha256 on copy and whenever it is opened.
  `dm_adapter.enforces` is the one answer to "may anything be discarded by this area": only an approved version with
  the calibration in its world frame. The adapter never writes a site or an area, and holds no geometry:
  `classify_detections` hands the detections' boxes, 2D poses and measured positions to a worker that runs in
  data_management's interpreter and only calls its library (`src/de2/valid_area_worker.py`; geometry 1.2.0 or later,
  an older one is refused). The one caller is `de2.valid_area`, which marks the detections outside the approved area
  on every recording the site setting `valid_area_exempt` does not name ([de2 README](../src/de2/README.md#the-valid-area)). No page shows the
  area, and a publication does not record it yet.

## Known issues

- The valid-area read path has no setting for the site store that goes with a scratch `dm` label store
  (`PUBLISH_STORE_ROOT`): opened by configuration, such a store refuses valid-area reads (`publish.real_store`) rather
  than answer from the real site store. Only a `DMStore` built with `sites_root` (the tests) reads a temporary one.
  `describe()` passes data_management's answer through, which now carries `site` and `valid_area` read from
  data_management's default site store whatever the label store.
- A data_management older than its valid-area store answers the valid-area reads with `publish.store_failed`; no
  message of its own says "too old".

- The rule for "placed in the scene" in the of-interest default is a fixed-threshold geometric test of its own. It
  should move onto the corrected measurement.
</content>
