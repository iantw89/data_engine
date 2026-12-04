# data_engine: the support library from the retired engine

The parts of the retired engine that de2 still imports or launches, unchanged in behaviour. The retired engine itself
(rounds, solver, task screens, its web application, the `data-engine` CLI, the importer) is removed; git history has it.
Back to the [root README](../../README.md). What each file is used by: [REDESIGN 19](../../docs/REDESIGN.md).

**Why it is a separate package, not part of `de2/`:**
- its workers run in other repositories' interpreters (data_management's, Autofit's) and import `data_engine.*` from
  `src/` by path;
- the pipeline hashes some of its files' contents.

**What a builder must know.**

- **Five files are fingerprinted**: `stages/ingest.py`, `stages/tracklets.py`, `workers/ingest_dm.py`,
  `workers/calibration_dm.py`, `workers/autofit_tracks.py`. An edit (even a comment) makes that pipeline stage stale on
  every recording ([full list](../de2/pipeline/README.md#fingerprints)).
- `config.py` holds the site settings (`SITE_DEFAULTS`, `load_site`, `engine.local.json`;
  [operations](../../docs/operations.md#settings)) and the inherited `RECIPE` sections de2 reads.
- `site_paths.py` translates stored workstation paths for the container (`DE2_PATH_MAP`;
  [operations](../../docs/operations.md#the-server-container)). It lives here because `dataset.py` uses it.
- New code goes in `src/de2/`, not here. Remove what de2 stops using; do not add fallbacks.
- No data path of data_management may appear here either: `tests_de2/test_dm_boundary.py` scans the files de2 runs.
- Decisions inherited from the retired engine that still hold (detector and pose model, score thresholds, a workspace
  keeps its pose model, GPU decoding, Autofit settings, file boundaries, units in inches) are in
  [REDESIGN 19.2](../../docs/REDESIGN.md).

## Known issues

- `stages/ingest.py` keeps an unused old `run` that reads a removed setting, and `workers/autofit_tracks.py`'s
  docstring names a removed script. Both wait for the next deliberate fingerprint change (roadmap).
</content>
