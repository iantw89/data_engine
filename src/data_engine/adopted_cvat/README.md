# Adopted from cvat_labeling

The two things the tracklets stage (and `de2/redetect.py`) used to load from a `cvat_labeling` checkout, kept here
since 2026-12-08 so the engine runs wherever its own repository is (the server container has no such checkout):

| File | What it is |
|---|---|
| `prelabel_policy.json` | The approved post-filter and BoT-SORT thresholds. The stage refuses to run when they differ from `config.RECIPE`. |
| `cvat_workflow/detection_postprocess.py` | `keep_indices`: score floor, then suppression of duplicate boxes whose poses coincide. numpy only. |

`Site.repo("cvat_labeling")` points here by default (`config.SITE_DEFAULTS`).

**Both files are kept byte for byte** (`.gitattributes`: `-text`). The policy file's sha256 is part of the tracklets
fingerprint: a changed byte, line ends included, makes tracklets stale on every recording. Change either file only on
purpose, with the recipe, and say so in the commit. cvat_labeling's own copies are no longer read by the engine.

The tracker itself is the public `ultralytics` package (BoT-SORT), installed in the engine's interpreter; the image
pins the workstation's version (`docker/Dockerfile`).
