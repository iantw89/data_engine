"""Autofit's tracker settings and native worker, as de2's autofit stage uses them (``de2.pipeline.stages``).

de2 runs ``workers/autofit_tracks.py`` (Autofit's Python tracker) or Autofit's native port
(``native/tools/run_native_worker.py``, same inputs and outputs, about eight times faster) through
``de2/pipeline/workers/autofit_shim.py`` in Autofit's interpreter, CPU only, forward and backward. ``tracker_settings``
is the recipe's tracker settings with RF-DETR's score thresholds (``detector.py``); ``native_worker`` says whether the
native tracker is usable here (``RECIPE["autofit_replay"]["native"] = False`` keeps the Python reference).
"""

from __future__ import annotations

from pathlib import Path

from .. import detector
from ..config import RECIPE


# Settings of Autofit's tracker the recipe may replace (RECIPE["autofit_tracker"]): the ones both trackers read from
# configs/trackers/botsort_3d.yaml. Anything else (appearance, the clustering distance of new tracks) is a change
# inside the Autofit repository.
TRACKER_SETTINGS = ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer", "match_thresh")


def tracker_settings() -> dict:
    """The recipe's tracker settings, checked, with RF-DETR's score thresholds in place of Autofit's YOLO-scale ones
    (detector.py). Empty: Autofit's own configuration."""
    settings = {**(RECIPE.get("autofit_tracker") or {}), **detector.score_settings("autofit_tracker")}
    unknown = sorted(set(settings) - set(TRACKER_SETTINGS))
    if unknown:
        raise ValueError(f"RECIPE['autofit_tracker'] has settings the trackers do not take from outside: {unknown}")
    return {name: float(value) for name, value in settings.items()}


def native_worker(site) -> tuple[Path, Path] | None:
    """(worker script, ray-net weights) of Autofit's native tracker, or None when it is not usable here."""
    repo = site.repo("autofit")
    tool = repo / "native" / "tools" / "run_native_worker.py"
    module = repo / "native" / "python" / "autofit_native"
    try:
        weights = site.model("autofit_raynet_native")
    except KeyError:
        return None
    built = module.is_dir() and any(module.glob("_core*.pyd")) or any(module.glob("_core*.so"))
    wanted = (RECIPE.get("autofit_replay") or {}).get("native", True)  # False: always the Python reference
    return (tool, weights) if wanted and tool.is_file() and built and weights.is_file() else None
