"""The "new recording" pipeline: from a recording's videos to a workspace a labeler can open, with no human input
beyond the admin's validation of the machine's alignment and calibration proposals, and nothing of the old engine's
solve (docs/REDESIGN.md section 2: the layout and the stage list).

    python -m de2 new DATASET [--until STAGE] [--from STAGE] [--detections-from OLD_WORKSPACE] [--no-reid]
                              [--limit-frames N]
    python -m de2 pipeline DATASET [--change [--apply]]      status; the generation-change path (change.py)
    python -m de2 gpu-stage DATASET detect|reid-finetune|embed   the GPU side, only under `gpuq run`

Stages (``core.STAGES``): ingest -> detect (GPU queue, or ``--detections-from``) -> calibration (decision) -> align
(generation, confirmed by the admin) -> tracklets -> autofit -> group (creates the State) -> reid (optional, GPU
queue) -> warm (then READY). Modules: ``core`` (manifests, staleness, the runner), ``stages``, ``alignment``,
``calibration``, ``gpu``, ``change`` (a new generation on a workspace that already has statements), ``writeback``
(publication's write-back to data_management; unreachable until publication is enabled), ``oldview`` (the old stages'
code on ``inputs/``), ``workers/`` (scripts run in data_management's and Autofit's interpreters).
"""
from .core import STAGES, Pipeline, is_ready, run, status  # noqa: F401
