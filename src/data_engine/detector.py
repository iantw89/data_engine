"""The engine's person detector and the score thresholds that go with it.

Since 2026-11-24 every workspace is detected with RF-DETR 2XL at native resolution (``models.rfdetr``; the
2040x1520 centred crop, no resize, no padding) and read with ViTPose-H (owner: "everything is rf-detr").

RF-DETR's scores are not on YOLO's scale. ``cvat_labeling/prelabel_policy.json`` and the ``postfilter`` /
``tracklets`` sections of the recipe that must equal it keep YOLO's values (the labelling recipe's detector);
``RECIPE["detector_scores"]`` replaces their score thresholds, section by section, wherever the engine uses them.
"""
from __future__ import annotations

from typing import Any

from .config import RECIPE

NAME = "rfdetr"


def score_settings(section: str) -> dict[str, Any]:
    """The score thresholds of recipe ``section`` that RF-DETR replaces."""
    return dict(RECIPE["detector_scores"].get(section, {}))


def effective(section: str) -> dict[str, Any]:
    """``RECIPE[section]`` with RF-DETR's score thresholds in place."""
    return {**RECIPE[section], **score_settings(section)}
