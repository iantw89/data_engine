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


# ---------------------------------------------------------------- appearance (Python tracker)
def py(vectors=None, fusion=None, memory="refresh", config=None, constants=None, alpha=None) -> dict:
    spec = {"tracker": "python"}
    if vectors:
        spec.update(vectors=vectors, memory=memory)
    if fusion is not None:
        spec["fusion"] = fusion
    if config:
        spec["config"] = config
    if constants:
        spec["constants"] = constants
    if alpha is not None:
        spec["alpha"] = alpha
    return spec


def reid_first(vectors: str = "general_blank", base_config: dict | None = None) -> dict:
    """What appearance can do, one idea at a time, around a spatial configuration (generic vectors)."""
    c = dict(base_config or {})
    own = {"feature": "same_camera"}
    found = {"no vectors": py(config=c),
             # Autofit as it is: its own fusion, frozen memory / memory refreshed
             "autofit's own, memory frozen": py(vectors, None, "frozen", {**c, "with_reid": True}),
             "autofit's own, memory refreshed": py(vectors, None, "refresh", {**c, "with_reid": True}),
             # vectors handed over but never used in a cost: what the new-track grouping does with them
             "vectors unused in costs": py(vectors, {"feature": "same_camera"}, "refresh", c)}
    for prox in (6, 12, 18, 24):
        found[f"lower prox {prox} combined"] = py(vectors, {"prox_tracked": prox, "feature": "combined"}, config=c)
        found[f"lower prox {prox}"] = py(vectors, {"prox_tracked": prox, **own}, config=c)
    for scale in (0.35, 0.8):
        found[f"lower prox 18 scale {scale}"] = py(vectors, {"prox_tracked": 18, "scale": scale, **own}, config=c)
    for veto in (0.5, 0.6, 0.7, 0.8):
        found[f"veto {veto}"] = py(vectors, {"veto": veto, **own}, config=c)
    for weight in (0.2, 0.4):
        for scale in (0.6, 1.0):
            found[f"weight {weight} scale {scale}"] = py(vectors, {"weight": weight, "scale": scale, **own}, config=c)
    # lost tracks: kept longer, brought back by appearance only
    for buffer, label in ((300, "10 s"), (1800, "60 s"), (9000, "300 s")):
        found[f"buffer {label}, no vectors"] = py(config={**c, "track_buffer": buffer})
        for max_dist in (0.2, 0.3):
            found[f"buffer {label}, back by appearance <= {max_dist}"] = py(
                vectors, {"prox_lost": 40, "lost_growth": 4, "lost_after": 20, "lost_max_dist": max_dist, "lost_offset": 0.3,
                          "scale": 0.5, **own}, config={**c, "track_buffer": buffer})
    return found


def reid_first_g0() -> dict:
    return reid_first("g0_blank")


def reid_core(vectors: str = "general_blank") -> dict:
    """The owner's question first, in the order of interest (memory is short: three Python runs at a time)."""
    own = {"feature": "same_camera"}
    back = {"prox_lost": 40, "lost_growth": 4, "lost_after": 20, "lost_offset": 0.3, "scale": 0.5, **own}
    return {
        "no vectors": py(),
        "autofit's own, memory refreshed": py(vectors, None, "refresh", {"with_reid": True}),
        "buffer 60 s, back by appearance <= 0.3": py(vectors, {**back, "lost_max_dist": 0.3}, config={"track_buffer": 1800}),
        "lower prox 18": py(vectors, {"prox_tracked": 18, **own}),
        "veto 0.6": py(vectors, {"veto": 0.6, **own}),
        "weight 0.2 scale 1.0": py(vectors, {"weight": 0.2, "scale": 1.0, **own}),
        "buffer 60 s, no vectors": py(config={"track_buffer": 1800}),
        "autofit's own, memory frozen": py(vectors, None, "frozen", {"with_reid": True}),
        "buffer 300 s, back by appearance <= 0.3": py(vectors, {**back, "lost_max_dist": 0.3}, config={"track_buffer": 9000}),
        "buffer 60 s, back by appearance <= 0.2": py(vectors, {**back, "lost_max_dist": 0.2}, config={"track_buffer": 1800}),
        "lower prox 12": py(vectors, {"prox_tracked": 12, **own}),
        "veto 0.8": py(vectors, {"veto": 0.8, **own}),
    }
