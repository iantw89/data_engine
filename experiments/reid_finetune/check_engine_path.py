"""The engine's embedding path gives the vectors the experiments measured (GPU, a minute).

    python experiments/reid_finetune/check_engine_path.py NAME      # NAME = <scratch>/models/NAME, trained on golden

``reid_finetune.model.embedder`` (what a round calls: frames decoded, crops cut and kept, others blanked, cache written)
is run on a few hundred detections of one golden camera and compared with the vectors ``eval_golden.py`` got for
the same detections from its crop store. Its cache is written to the scratch directory, not into the workspace.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import eval_golden  # noqa: E402

from data_engine.reid_finetune import model  # noqa: E402


class ScratchEvidence:
    """The workspace, with ``evidence/`` redirected to the scratch directory."""

    def __init__(self, workspace, root: Path):
        self._workspace, self._root = workspace, root

    def path(self, *parts: str) -> Path:
        if parts and parts[0] == "evidence":
            target = self._root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            return target
        return self._workspace.path(*parts)

    def __getattr__(self, name):
        return getattr(self._workspace, name)


def main() -> None:
    name = sys.argv[1]
    ws, scene = common.open_workspace("golden")
    picked, valid = np.load(eval_golden.OUT / "picked.npy"), np.load(eval_golden.OUT / "valid.npy")
    reference = eval_golden.vectors(ws, name, True)
    camera = 2
    mine = np.flatnonzero((picked[:, 0] == camera) & valid)[::17][:300]
    rows = picked[mine, 1]
    proxy = ScratchEvidence(ws, common.SCRATCH / "engine_path")
    embed = model.embedder(proxy, scene, print, directory=f"check_{name}",
                           state_file=common.SCRATCH / "models" / name / "model.pt")
    slot, table = embed({camera: rows})[camera]
    held = slot[rows] >= 0
    cosine = (table[slot[rows[held]]] * reference[mine[held]]).sum(axis=1)
    print(f"{int(held.sum())} of {len(rows)} detections embedded by the engine path; cosine to the experiment's vectors: "
          f"median {np.median(cosine):.4f}, minimum {cosine.min():.4f}")
    again = embed({camera: rows})[camera]
    print("second call served from the cache:", bool(np.array_equal(again[1], table)))


if __name__ == "__main__":
    main()
