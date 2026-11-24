"""The batches of the search (experiments/autofit_search): each function returns {name: spec} for ``sweep.py``."""
from __future__ import annotations

NATIVE_DEFAULTS = {"track_high_thresh": 0.45, "track_low_thresh": 0.1, "new_track_thresh": 0.7, "track_buffer": 60, "match_thresh": 25}
CONSTANT_DEFAULTS = {"match_keypoint_confidence": 0.3, "cluster_distance_threshold": 4.0, "reinit_enabled": True,
                     "reinit_min_age": 32, "reinit_window": 16}


def base() -> dict:
    return {"default": {}}


def parity() -> dict:
    """The same settings with both trackers: the native one may stand in for the Python one only where these agree."""
    found = {}
    for label, part in (("default", {}), ("match15", {"config": {"match_thresh": 15}}), ("buffer300", {"config": {"track_buffer": 300}}),
                        ("high0.3_new0.5", {"config": {"track_high_thresh": 0.3, "new_track_thresh": 0.5}}),
                        ("kpconf0.2", {"constants": {"match_keypoint_confidence": 0.2}}),
                        ("cluster6", {"constants": {"cluster_distance_threshold": 6.0}}),
                        ("noreinit", {"constants": {"reinit_enabled": False}})):
        found[f"native {label}"] = {"tracker": "native", **part}
        found[f"python {label}"] = {"tracker": "python", **part}
    return found


SENSITIVITY = {
    "track_high_thresh": (0.25, 0.35, 0.55, 0.65),
    "track_low_thresh": (0.02, 0.05, 0.2, 0.3),
    "new_track_thresh": (0.5, 0.6, 0.8, 0.9),
    "track_buffer": (15, 30, 120, 300, 900, 3000),
    "match_thresh": (10, 15, 20, 30, 40, 60),
}
SENSITIVITY_CONSTANTS = {
    "match_keypoint_confidence": (0.1, 0.2, 0.4, 0.5),
    "cluster_distance_threshold": (2.0, 3.0, 6.0, 8.0),
    "reinit_enabled": (False,),
    "reinit_min_age": (16, 64),
    "reinit_window": (8, 32),
}


def sensitivity() -> dict:
    """One setting at a time around Autofit's values, native tracker."""
    found = {"default": {}}
    for name, values in SENSITIVITY.items():
        for value in values:
            found[f"{name}={value}"] = {"config": {name: value}}
    for name, values in SENSITIVITY_CONSTANTS.items():
        for value in values:
            found[f"{name}={value}"] = {"constants": {name: value}}
    return found
