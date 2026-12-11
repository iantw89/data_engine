"""One stage in its own process: ``python -m de2.pipeline.child DATASET STAGE --data-root R`` (started by
``core.run_stage_child`` with a wall-clock limit). Writes ``pipeline/results/<stage>.json`` (the Result) and exits."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # no GPU work in any pipeline process (docs/REDESIGN.md section 0)
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("stage")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--upstream-as-is", action="store_true", help="new --from: earlier stages count as they are")
    args = parser.parse_args()
    from .core import Pipeline, run_stage_here, write_json
    p = Pipeline(args.dataset, args.data_root)
    result = run_stage_here(p, args.stage, args.upstream_as_is)
    write_json(p.dir / "results" / f"{args.stage}.json", asdict(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
