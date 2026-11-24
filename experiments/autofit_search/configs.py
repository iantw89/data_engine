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


BACK = {"prox_lost": 40, "lost_growth": 4, "lost_after": 20, "lost_offset": 0.3, "scale": 0.5, "feature": "same_camera"}


def reacquire(vectors: str = "general_blank") -> dict:
    """Lost tracks kept for longer and brought back by appearance: how long, how alike, on which terms."""
    found = {"no vectors": py()}
    for buffer, label in ((9000, "300 s"), (30000, "1000 s")):
        found[f"buffer {label}, no vectors"] = py(config={"track_buffer": buffer})
        for max_dist in (0.15, 0.2, 0.25, 0.3, 0.4):
            found[f"buffer {label}, <= {max_dist}"] = py(vectors, {**BACK, "lost_max_dist": max_dist}, config={"track_buffer": buffer})
    for offset in (0.0, 0.6):
        found[f"buffer 300 s, <= 0.3, offset {offset}"] = py(vectors, {**BACK, "lost_max_dist": 0.3, "lost_offset": offset},
                                                            config={"track_buffer": 9000})
    found["buffer 300 s, <= 0.3, combined memory"] = py(vectors, {**BACK, "lost_max_dist": 0.3, "feature": "combined"},
                                                       config={"track_buffer": 9000})
    found["buffer 300 s, <= 0.3, distance still counts"] = py(vectors, {**{k: v for k, v in BACK.items() if k != "lost_after"},
                                                                         "lost_max_dist": 0.3}, config={"track_buffer": 9000})
    found["buffer 300 s, <= 0.3, + weight 0.2"] = py(vectors, {**BACK, "lost_max_dist": 0.3, "weight": 0.2, "scale": 1.0},
                                                    config={"track_buffer": 9000})
    return found


def reacquire_g0() -> dict:
    return reacquire("g0_blank")


def rebirth(vectors: str = "general_blank") -> dict:
    """A new track that looks like a lost one takes its id (tracks break while the person stays in view, and the new
    track is born at once - golden: persons 6, 8 and 11 on the tuning half)."""
    own = {"feature": "same_camera"}

    def spec(max_dist, buffer=9000, margin=0.05, speed=6, reach=40, lost_after=20, more=None, v=vectors):
        fusion = {**own, "rebirth": {"max_dist": max_dist, "margin": margin, "reach": reach, "speed": speed}, **(more or {})}
        if lost_after is not None:
            fusion["lost_after"] = lost_after
        return py(v, fusion, config={"track_buffer": buffer})

    found = {"no vectors": py(), "buffer 300 s, no vectors": py(config={"track_buffer": 9000})}
    for max_dist in (0.3, 0.2, 0.4):
        found[f"rebirth <= {max_dist}"] = spec(max_dist)
    found["rebirth <= 0.3, g0 vectors"] = spec(0.3, v="g0_blank")
    found["rebirth <= 0.3, distance still counts for lost tracks"] = spec(0.3, lost_after=None)
    found["rebirth <= 0.3, margin 0.15"] = spec(0.3, margin=0.15)
    found["rebirth <= 0.3, anywhere in the room"] = spec(0.3, reach=2000)
    found["rebirth <= 0.3, + weight 0.2"] = spec(0.3, more={"weight": 0.2, "scale": 1.0})
    found["rebirth <= 0.3, buffer 1000 s"] = spec(0.3, buffer=30000)
    found["rebirth <= 0.2, g0 vectors"] = spec(0.2, v="g0_blank")
    found["rebirth <= 0.3, + back by appearance <= 0.3"] = spec(0.3, more={**{k: v for k, v in BACK.items() if k != "feature"},
                                                                          "lost_max_dist": 0.3})
    return found


def rebirth2() -> dict:
    """Rebirth, second round: how alike, how far, both vector sets; with the weighted sum at matching time."""
    own = {"feature": "same_camera"}

    def spec(v, max_dist, margin=0.05, reach=40, speed=6, more=None, buffer=9000):
        return py(v, {**own, "lost_after": 20, "rebirth": {"max_dist": max_dist, "margin": margin, "reach": reach, "speed": speed},
                      **(more or {})}, config={"track_buffer": buffer})

    w = {"weight": 0.2, "scale": 1.0}
    found = {"no vectors": py()}
    for max_dist in (0.4, 0.5, 0.6):
        found[f"g0 <= {max_dist}"] = spec("g0_blank", max_dist)
    found["g0 <= 0.4, room"] = spec("g0_blank", 0.4, reach=2000)
    found["g0 <= 0.4, room, margin 0.2"] = spec("g0_blank", 0.4, reach=2000, margin=0.2)
    found["g0 <= 0.4, room, margin 0.2, + weight 0.2"] = spec("g0_blank", 0.4, reach=2000, margin=0.2, more=w)
    for max_dist in (0.4, 0.5):
        found[f"generic <= {max_dist}, room, margin 0.1"] = spec("general_blank", max_dist, reach=2000, margin=0.1)
    found["generic <= 0.4, room, margin 0.1, + weight 0.2"] = spec("general_blank", 0.4, reach=2000, margin=0.1, more=w)
    found["generic <= 0.5, margin 0.1"] = spec("general_blank", 0.5, margin=0.1)
    found["g0 weight 0.2 only"] = py("g0_blank", {**own, **w})
    found["g0 weight 0.4 only"] = py("g0_blank", {**own, "weight": 0.4, "scale": 1.0})
    return found


def joint() -> dict:
    """The settings that moved anything in the one-at-a-time sweep, together (native tracker)."""
    found = {"default": {}}
    for match in (25, 30, 35):
        for buffer in (60, 300):
            for cluster in (3.0, 4.0):
                if (match, buffer, cluster) == (25, 60, 4.0):
                    continue
                config = {k: v for k, v in (("match_thresh", match), ("track_buffer", buffer)) if v != NATIVE_DEFAULTS[k]}
                found[f"match {match}, buffer {buffer}, cluster {cluster:g}"] = {
                    "config": config, **({"constants": {"cluster_distance_threshold": cluster}} if cluster != 4.0 else {})}
    return found


# ---------------------------------------------------------------- finalists (chosen on the tuning half, 2026-11-23)
BEST_NATIVE = {"config": {"match_thresh": 30}, "constants": {"cluster_distance_threshold": 3.0}}


def _rebirth(vectors, max_dist, margin, reach, base=None):
    base = base or {}
    return py(vectors, {"feature": "same_camera", "lost_after": 20,
                        "rebirth": {"max_dist": max_dist, "margin": margin, "reach": reach, "speed": 6}},
              config={**base.get("config", {}), "track_buffer": 9000}, constants=base.get("constants"))


def finalists() -> dict:
    return {
        "default": {},
        "match 30, cluster 3": dict(BEST_NATIVE),
        "cluster 3": {"constants": {"cluster_distance_threshold": 3.0}},
        "default + rebirth, fine-tuned vectors": _rebirth("g0_blank", 0.3, 0.05, 40),
        "default + rebirth, generic vectors": _rebirth("general_blank", 0.4, 0.1, 2000),
        "match 30, cluster 3 + rebirth, fine-tuned vectors": _rebirth("g0_blank", 0.3, 0.05, 40, BEST_NATIVE),
        "match 30, cluster 3 + rebirth, generic vectors": _rebirth("general_blank", 0.4, 0.1, 2000, BEST_NATIVE),
    }


def finalists_all() -> dict:
    f = finalists()
    return {name: f[name] for name in ("default", "match 30, cluster 3", "match 30, cluster 3 + rebirth, fine-tuned vectors",
                                       "match 30, cluster 3 + rebirth, generic vectors")}


def native_test() -> dict:
    """Which of the two changes of the best native set does the work, and is 30 the right matching range?"""
    c3 = {"cluster_distance_threshold": 3.0}
    return {"default": {}, "match 30, cluster 3": dict(BEST_NATIVE), "cluster 3": {"constants": c3},
            "match 30": {"config": {"match_thresh": 30}}, "match 28, cluster 3": {"config": {"match_thresh": 28}, "constants": c3},
            "match 32, cluster 3": {"config": {"match_thresh": 32}, "constants": c3},
            "match 35, cluster 3": {"config": {"match_thresh": 35}, "constants": c3},
            "match 40, cluster 3": {"config": {"match_thresh": 40}, "constants": c3}}
