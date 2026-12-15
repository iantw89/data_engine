"""GPU stages through the owner's queue (gpuq): the pipeline only BUILDS the jobs and waits for their completion
markers; the orchestrator submits them. Nothing here starts GPU work.

``job(p, name, ...)`` writes ``pipeline/gpu/<name>.json`` with the exact lines (``queue_lines``): ``gpuq submit ...
--preemptible --resumable`` (the job id it prints goes in place of ``<JOB_ID>``), ``gpuq run <JOB_ID> --wait --detach
--cwd <launcher folder> -- <launcher> gpu-stage DATASET <name> --data-root <root>`` and ``gpuq wait <JOB_ID>``. gpuq
runs the launcher on the GPU machine (``DE2_GPU_LAUNCH``: the host's ``de2-gpu.cmd`` in the services repository); it
starts a container of the released de2 image with the GPU and the server's mounts, so the job runs the server's code
on the server's files, under the container's paths. Nothing runs from a checkout or interpreter of the workstation.

``python -m de2 gpu-stage`` (``run_job``) and every other GPU command start only under ``gpuq run`` (``in_queue``: no
``GPUQ_JOB_ID``, no start). gpuq stops what it started when a job is cancelled, but the container outlives the
launcher it stops, so ``in_queue`` also watches the job's record in the queue and ends the process when the job is
no longer running there. Every GPU job is resumable (the old detect worker skips finished shards; reid-finetune
checkpoints; embed and recover-run keep done-markers per chunk) and on success writes the marker
``pipeline/gpu/<name>.done`` (atomic) that the stage then adopts. When the data root's media store already holds a
job's result for the same inputs (``de2.media``), the reid stage writes the marker itself (``reuse_marker``, with
``reused_from``) and no queue line: nothing runs.

Jobs: ``detect`` (RF-DETR 2XL + ViTPose-H in one TensorRT pass, the old detect stage's worker and pinned pose model,
into ``<workspace>/detections/raw``), ``reid-finetune`` (``de2.reid_train.run``: the recording's model), ``embed``
(``de2.embed.run``: both models' dense vectors). The recovery's ``recover-run`` and a re-embed's ``embed`` take the
same lines (``queue_lines``).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

from data_engine.site_paths import canonical

from .. import config
from .core import SRC, Pipeline, now, read_json, write_json

GPUQ = Path(os.environ.get("GPUQ_HOME", r"G:\My Drive\gpu-allocation")) / "gpuq.py"
JOBS = ("detect", "reid-finetune", "embed")
# What gpuq runs on the GPU machine: the host's launcher of a GPU container of the de2 image (services repository,
# hosts/<host>/de2-gpu.cmd), as that machine names it. The stack sets it; the default is IAN-4090's.
LAUNCH = os.environ.get("DE2_GPU_LAUNCH") or r"C:\Users\iantw\git\services\hosts\ian-4090\de2-gpu.cmd"
# How often a GPU job reads its record in the queue (in_queue), seconds.
QUEUE_CHECK_SECONDS = 60.0
_watching: list[str] = []


def job_path(p: Pipeline, name: str) -> Path:
    return p.dir / "gpu" / f"{name}.json"


def marker(p: Pipeline, name: str) -> Path:
    return p.dir / "gpu" / f"{name}.done"


def done(p: Pipeline, name: str) -> dict | None:
    return read_json(marker(p, name))


def reuse_marker(p: Pipeline, name: str, reused_from: dict, result: dict) -> dict:
    """The completion marker of a job that did not have to run: the data root's media store already held its
    result (``de2.media``), made from the same inputs for another recording. Same shape as ``run_job``'s marker
    (the reid stage's output is its ``finished`` time, so ``decide`` runs once, as after a real job), with
    ``reused_from`` saying where the result came from and no job id. Any queue line of the job is removed: there is
    nothing to submit."""
    value = {"name": name, "finished": now(), "seconds": 0.0, "job": None, "reused_from": reused_from,
             "result": json.loads(json.dumps(result, default=str))}
    job_path(p, name).unlink(missing_ok=True)
    write_json(marker(p, name), value)
    return value


def queue_lines(args: str, title: str, data_root, mem_gb: float, minutes: int, data: str, owner: str) -> dict:
    """The gpuq lines that run ``de2 <args> --data-root <data_root>`` in a GPU container of the de2 image (nothing is
    submitted). ``args`` and ``data_root`` name the container's paths (the launcher mounts what the server mounts);
    gpuq's own arguments are the GPU machine's (``LAUNCH`` and its folder, the queue's folder)."""
    launch = LAUNCH
    folder = launch.rsplit("\\", 1)[0] if "\\" in launch else launch.rsplit("/", 1)[0]
    cmd = f'"{launch}" {args} --data-root "{Path(data_root).as_posix()}"'
    gpuq = f'python "{canonical(str(GPUQ))}"'
    submit = (f'{gpuq} submit --title "{title}" --mem {mem_gb} --minutes {int(minutes)} --executors ian-4090 '
              f'--priority normal --owner "claude-code / data_engine-next / de2 {owner}" --repo "{folder}" '
              f'--cmd "{cmd.replace(chr(34), chr(92) + chr(34))}" --data "{canonical(data)}" --preemptible --resumable')
    return {"submit": submit, "run": f'{gpuq} run <JOB_ID> --wait --detach --cwd "{folder}" -- {cmd}',
            "wait": f"{gpuq} wait <JOB_ID>", "mem_gb": mem_gb, "minutes": int(minutes),
            "note": "submit prints the job id; put it in place of <JOB_ID>. The launcher starts a GPU container of the "
                    "released de2 image; the job is resumable: rerun the same line."}


def in_queue(what: str, log=print) -> str:
    """The one gate of GPU work: the job id gpuq gave this process (``GPUQ_JOB_ID``), or ``RuntimeError``
    ``<what>.not_in_queue``. Also starts (once per process) the watch on the job's record: when the queue no longer
    has the job running (a cancel requested, or the job done, failed, cancelled or stale), the process ends with exit
    code 143. A record it cannot read (Drive reconnecting, a job id the queue does not know) stops nothing. The
    work is resumable, so nothing is lost but the chunk in hand; markers are written only on success."""
    job = os.environ.get("GPUQ_JOB_ID")
    if not job:
        raise RuntimeError(f"{what}.not_in_queue: GPU work starts only under 'gpuq run' (no GPUQ_JOB_ID)")
    if job not in _watching:
        _watching.append(job)
        threading.Thread(target=_watch, args=(job, GPUQ.parent / "jobs" / f"{job}.json", log), daemon=True,
                         name=f"de2-gpuq-watch-{job}").start()
    return job


def queue_says_stop(record: Path) -> str | None:
    """Why the queue no longer runs this job (a reason), or None while it does, or when the record cannot be read
    (Drive is slow or reconnecting: the next check decides)."""
    try:
        value = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    status = value.get("status")
    if value.get("cancel_requested"):
        return "cancel requested"
    if status in ("done", "failed", "cancelled", "stale"):
        return f"the queue has it {status}"
    return None


def _watch(job: str, record: Path, log) -> None:
    while True:
        time.sleep(QUEUE_CHECK_SECONDS)
        reason = queue_says_stop(record)
        if reason:
            log(f"gpuq job {job}: {reason}; stopping (the work resumes when the job runs again)")
            os._exit(143)


def job(p: Pipeline, name: str, mem_gb: float, minutes: int, title: str, data: str) -> dict:
    """The queue lines for one job (written to ``pipeline/gpu/<name>.json``; nothing is submitted here)."""
    if name not in JOBS:
        raise ValueError(name)
    value = {"name": name, **queue_lines(f"gpu-stage {p.dataset} {name}", title, p.data_root, mem_gb, minutes, data,
                                         f"pipeline {name}"),
             "marker": canonical(str(marker(p, name))), "created": now()}
    held = read_json(job_path(p, name))
    if held and all(held.get(k) == value[k] for k in ("submit", "run")):
        value["created"] = held.get("created", value["created"])
    write_json(job_path(p, name), value)
    return value


def detect_minutes(p: Pipeline) -> int:
    from data_engine.dataset import Dataset
    frames = sum(c.frame_count for c in Dataset.load(p.dataset_json).cameras.values())
    return int(math.ceil(frames / config.DETECT_FRAMES_PER_MINUTE)) + 10


# --------------------------------------------------------------------------- the GPU side (queue only)
def run_job(dataset: str, name: str, data_root=None, log=print) -> dict:
    """``python -m de2 gpu-stage DATASET NAME``: ONLY inside ``gpuq run``. Writes the marker on success."""
    in_queue("gpu_stage", log)
    p = Pipeline(dataset, data_root)
    started = time.time()
    if name == "detect":
        result = _detect(p, log)
    elif name == "reid-finetune":
        from .. import reid_train
        from ..state import State
        result = reid_train.run(p.ws, State.open(p.ws), log=log)
    elif name == "embed":
        from .. import embed
        result = embed.run(p.ws, ["recording", "generic"], log=log)
    else:
        raise ValueError(f"unknown GPU job {name!r}; jobs: {', '.join(JOBS)}")
    held = done(p, name)
    made_nothing = bool(result.get("from_store")) if name == "reid-finetune" else \
        (name == "embed" and result.get("chunks_todo") == 0)
    if held and made_nothing:
        # a job that found its result already there (a rerun, or a line queued before the reid stage found the
        # result in the media store): the marker stays as it is, so nothing downstream becomes stale for no change
        log(f"{name}: nothing to do; the marker of {held.get('finished')} is kept")
        return held
    value = {"name": name, "finished": now(), "seconds": round(time.time() - started, 1),
             "job": os.environ.get("GPUQ_JOB_ID"), "result": json.loads(json.dumps(result, default=str))}
    write_json(marker(p, name), value)
    return value


def _detect(p: Pipeline, log) -> dict:
    """The old detect stage's one-pass worker on the pipeline's dataset.json, into the workspace's own store, with
    the pose model pinned there (``data_engine.pose_model``)."""
    from data_engine import pose_model
    from data_engine.stages import detect as old

    from .core import file_sha256
    from .oldview import OldContext
    store = p.root / "detections" / "raw"
    store.mkdir(parents=True, exist_ok=True)
    ctx = OldContext(p, "detect", store)
    view = ctx.workspace  # the old stage's rfdetr_boxes and pose_model.json go to inputs/detections/
    vitpose, source = pose_model.choice(view)
    pose = pose_model.resolve(view)
    pose_model.pin(view, pose, "detect")
    inputs = {"vitpose_onnx": str(vitpose), "vitpose_onnx_source": source, "vitpose_onnx_sha256": pose.sha256,
              "dataset_json_sha256": file_sha256(p.dataset_json)}
    from data_engine.workers.detect_trt import pending_shards
    from data_engine.dataset import Dataset
    dataset = Dataset.load(p.dataset_json)
    pending = sum(e - s for c in dataset.cameras.values() for s, e in pending_shards(c, store))
    failed = old.run_rfdetr(ctx, inputs, vitpose, pending, store) if pending else None
    if failed is not None:
        raise RuntimeError(failed.message)
    return {"pending_frames_at_start": pending, **{k: v for k, v in inputs.items() if k != "rfdetr"}}
