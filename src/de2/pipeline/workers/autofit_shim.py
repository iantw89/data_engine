"""Run one of the Autofit workers on a pipeline workspace. Runs in Autofit's interpreter, from Autofit's repository.

    autofit_shim.py --store STORE [--tracklets DIR] -- WORKER.py --workspace INPUTS [worker arguments...]

The worker (Autofit's native tracker, ``native/tools/run_native_worker.py``) reads
``<workspace>/dataset.json``, ``alignment/sync_table.npz``, ``tracklets/<camera>.npz`` and the detection store at
``<workspace>/detections/raw``. A pipeline workspace keeps the first three in ``inputs/`` and reads the store in place
where ``source.json`` names it (never copied). The shim loads the worker as a module, gives it a ``Path`` whose
``<workspace>/detections/raw`` is the store (and, with ``--tracklets``, whose ``<workspace>/tracklets/<camera>.npz`` are
the files of DIR: the State's kept mask for the store, when it is not the one the tracklets stage ran on), and calls
its ``main()``: the worker's logic runs unchanged.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

_BASE = type(pathlib.Path())


class RedirectPath(_BASE):
    MAP: dict = {}

    def __truediv__(self, key):
        result = super().__truediv__(key)
        target = self.MAP.get(os.path.normcase(str(result)))
        return _BASE(target) if target is not None else RedirectPath(result)


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv or argv[:1] != ["--store"]:
        sys.exit("usage: autofit_shim.py --store STORE [--tracklets DIR] -- WORKER.py --workspace DIR [args]")
    ours = argv[:argv.index("--")]
    store = ours[1]
    tracklets = ours[ours.index("--tracklets") + 1] if "--tracklets" in ours else None
    worker, rest = argv[argv.index("--") + 1], argv[argv.index("--") + 2:]
    workspace = rest[rest.index("--workspace") + 1]
    RedirectPath.MAP[os.path.normcase(str(_BASE(workspace) / "detections" / "raw"))] = store
    if tracklets is not None:
        for path in _BASE(tracklets).glob("*.npz"):
            RedirectPath.MAP[os.path.normcase(str(_BASE(workspace) / "tracklets" / path.name))] = str(path)
    sys.path[0] = str(_BASE(worker).resolve().parent)  # as when the worker itself is run
    spec = importlib.util.spec_from_file_location("autofit_worker", worker)
    module = importlib.util.module_from_spec(spec)
    sys.modules["autofit_worker"] = module
    spec.loader.exec_module(module)
    module.Path = RedirectPath
    sys.argv = [worker, *rest]
    return int(module.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
