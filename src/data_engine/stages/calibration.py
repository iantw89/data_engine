"""The mount check's reading, as de2's calibration stage uses it (``de2.pipeline.calibration``).

``workers/calibration_dm.py`` (data_management's interpreter) runs data_management's mount check (SIFT background
match against the calibration capture, rotation fit) per camera into ``mount_check.json``. ``reusable_mount_check``
says whether a previous check was made from exactly the same inputs; ``describe`` turns one camera's check into what
the admin is shown. A correction is never applied on its own: only an explicit admin decision applies it (de2).
"""

from __future__ import annotations

import json
from pathlib import Path

SAMPLES = 9  # frames per camera of the mount check; equals de2.config.CALIBRATION_SAMPLES


def reusable_mount_check(path: Path, dataset_sha: str, calibration_sha: str, cameras: list[str]) -> dict | None:
    """The previous mount check, if it was made from exactly these inputs (it is the slow part)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    meta = data.get("data_engine", {})
    if (meta.get("dataset_json_sha256") == dataset_sha and meta.get("calibration_sha256") == calibration_sha
            and meta.get("samples") == SAMPLES and all(c in data.get("cameras", {}) for c in cameras)):
        return data
    return None


def describe(camera: str, check: dict, frames: int) -> dict:
    status = check["status"]
    shift, rotation, residual = check.get("median_shift_px"), check.get("rotation_deg"), check.get("residual_px")
    correction = bool(check.get("corrected_rvec") and check.get("corrected_tvec"))
    numbers = {"status": status, "median_shift_px": shift, "rotation_deg": rotation, "residual_px": residual,
               "matches": check.get("matches"), "inliers": check.get("inliers"), "reason": check.get("reason", ""),
               "pan_tilt_roll_deg": check.get("pan_tilt_roll_deg"), "correction_available": correction}
    options = [{"value": "use_standard", "label": "Keep the standard calibration for this camera"}]
    if correction:
        options.append({"value": "use_corrected", "label": "Use the rotation-corrected extrinsics from the mount check"})
    options.append({"value": "exclude_camera", "label": "Leave this camera out of the calibration (and the 3D solve)"})
    if status == "shifted":
        explanation = (f"{camera}'s static background is displaced by about {shift} px (rotation {rotation} deg) from the "
                       "calibration capture, and a pure rotation explains it (residual "
                       f"{residual} px). The camera has probably slipped in its mount. The corrected extrinsics may "
                       "fix triangulation; the standard ones would be off by about that much. Check that the projected "
                       "reference geometry lines up with the image, then choose.")
    elif status == "moved":
        explanation = (f"{camera} differs from the calibration capture by more than a mount slip can explain "
                       f"(shift {shift} px, residual {residual} px): the camera was moved, or the scene changed. "
                       "No correction is offered; either accept the standard calibration knowingly or exclude the camera.")
    else:
        explanation = (f"The mount check could not decide for {camera} ({check.get('reason') or 'too few distributed matches'}). "
                       "The standard calibration may or may not fit. Inspect the camera view against the reference "
                       "geometry and choose.")
    return {"camera": camera, "calibration_id": check.get("calibration_id"), "frames": frames, "mount_check": numbers,
            "options": options, "explanation": explanation,
            "what_would_resolve": "A calibration_review decision: use_standard, use_corrected or exclude_camera."}
