"""Migration of existing recordings to the data_management boundary (``python -m de2 dm-migrate [--apply]``).

Before 2026-12-02 a recording's ``source.json["calibration"]`` named a calibration FILE by path (an old workspace's
``calibration/calibration.json``, a cvat_labeling file, a pipeline decision file), and a pipeline decision's base was the
site's calibration file. This step rewrites those references into data_management calibration VERSIONS, read-only on
data_management (it never registers, activates or writes anything there):

* ``source.json["calibration"]`` (and ``calibration_imported``, ``pending.calibration``): the registered version the
  file is - ``match: "sha256"`` (its bytes are the version) or ``match: "content"`` (its JSON without the old engine's /
  de2's ``data_engine`` decision note equals the version's) - as ``{version, sha256 (the version's), dataset, path (the
  verified local copy), match, file_sha256 (the recording file's own), file_path}``; the old descriptor is kept as
  ``calibration_file_before_dm``. A file that is no registered version is REPORTED (what would need registering:
  path, sha256, the nearest version by camera geometry) and left as it is.
* a pipeline's ``inputs/calibration/decision.json`` base: ``{source: "data_management", version, sha256, path,
  base_version, cameras_overridden}`` when its file is a registered version.

Dry run by default (prints what it would do); ``--apply`` writes (each file atomically, the previous one kept beside it
as ``*.before_dm``). Idempotent: a second run reports nothing to do. Labels keep naming the calibration they were made
with: the version id and sha256, and for a content match the recording file's own sha256 beside it.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from . import dm_adapter

KEYS = ("calibration", "calibration_imported")


def _sha(path: Path) -> str:
    return dm_adapter._sha256(Path(path))


def _geometry(data: dict) -> str:
    return hashlib.sha256(json.dumps({c: {k: v.get(k) for k in ("K", "D", "rvec", "tvec")}
                                      for c, v in (data.get("cameras") or {}).items()}, sort_keys=True).encode()
                          ).hexdigest()


def _nearest(store, dataset: str, path: Path) -> str | None:
    """The registered version with the same camera geometry (K, D, rvec, tvec), for the report only."""
    try:
        mine = _geometry(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    for row in store.calibration_versions(dataset):
        try:
            c = store.calibration_file(dataset, row["version"])
            if _geometry(json.loads(Path(c["path"]).read_text(encoding="utf-8"))) == mine:
                return row["version"]
        except (dm_adapter.StoreError, OSError, ValueError):
            continue
    return None


def resolve(store, dataset: str, desc: dict | None, data_root: Path, apply: bool, memo: dict) -> tuple[dict | None, dict]:
    """(new descriptor or None when nothing changes, report row) for one source.json calibration descriptor."""
    if not desc:
        return None, {"state": "absent"}
    if desc.get("version"):
        return None, {"state": "already", "version": desc["version"], "sha256": desc.get("sha256")}
    path = Path(desc.get("path") or "")
    if not path.is_file():
        return None, {"state": "missing_file", "path": str(path), "sha256": desc.get("sha256")}
    have = _sha(path)
    if desc.get("sha256") and have != desc["sha256"]:
        return None, {"state": "file_changed", "path": str(path), "recorded": desc["sha256"], "now": have}
    key = (dataset, have)
    if key not in memo:
        memo[key] = dm_adapter.match_version(store, dataset, path)
    found = memo[key]
    if found is None:
        return None, {"state": "unregistered", "path": str(path), "sha256": have,
                      "same_geometry_as": _nearest(store, dataset, path),
                      "would_need": "registering in data_management (not done here)"}
    row = {"state": "rewrite", "version": found["version"], "match": found["match"], "file": str(path),
           "file_sha256": have, "version_sha256": found["sha256"]}
    if not apply:
        return None, row
    new = dm_adapter.materialize(store, dataset, found["version"], data_root)
    if new["sha256"] != found["sha256"]:
        raise dm_adapter.StoreError("dm.hash_mismatch", found["version"])
    new.update(match=found["match"], file_sha256=have, file_path=str(path))
    return new, row


def _write(path: Path, value: dict) -> None:
    backup = path.with_name(path.name + ".before_dm")
    if not backup.exists():
        shutil.copy2(path, backup)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def migrate_recording(root: Path, store, apply: bool = False, memo: dict | None = None) -> dict:
    """One recording workspace (``root``): what is (or would be) rewritten, and what cannot be."""
    root = Path(root)
    memo = {} if memo is None else memo
    dataset = dm_adapter.dataset_id(root.name)
    out = {"recording": root.name, "dataset": dataset, "source": {}, "decision": None, "changed": False}
    src_path = root / "source.json"
    if not src_path.is_file():
        out["error"] = "no source.json"
        return out
    src = json.loads(src_path.read_text(encoding="utf-8"))
    data_root = root.parent
    updates = {}
    for key in KEYS:
        new, row = resolve(store, dataset, src.get(key), data_root, apply, memo)
        out["source"][key] = row
        if new is not None:
            updates[key] = new
    pend = (src.get("pending") or {}).get("calibration")
    new, row = resolve(store, dataset, pend, data_root, apply, memo)
    out["source"]["pending.calibration"] = row
    if new is not None:
        updates["pending"] = {**src["pending"], "calibration": new}
    if updates:
        before = {k: src.get(k) for k in updates if k != "pending"}
        src.update(updates)
        src.setdefault("calibration_file_before_dm", before)
        _write(src_path, src)
        out["changed"] = True
    dec_path = root / "inputs" / "calibration" / "decision.json"
    if dec_path.is_file():
        dec = json.loads(dec_path.read_text(encoding="utf-8"))
        base = dec.get("base") or {}
        new, row = resolve(store, dataset, base if base.get("path") or base.get("version") else None, data_root,
                           apply, memo)
        out["decision"] = row
        if new is not None:
            dec["base_before_dm"] = base
            dec["base"] = {"source": "data_management", **new}
            _write(dec_path, dec)
            out["changed"] = True
    return out


def recordings(data_root: Path) -> list[Path]:
    return sorted(p for p in Path(data_root).iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "source.json").is_file())


def run(data_root: Path, store, apply: bool = False, only: list | None = None) -> dict:
    memo: dict = {}
    rows = [migrate_recording(r, store, apply, memo) for r in recordings(data_root) if not only or r.name in only]
    todo = [r["recording"] for r in rows if any(v.get("state") == "rewrite" for v in [*r["source"].values(),
                                                                                  r["decision"] or {}])]
    unregistered = [{"recording": r["recording"], "where": k, **v} for r in rows
                    for k, v in [*r["source"].items(), ("decision", r["decision"] or {})]
                    if v.get("state") == "unregistered"]
    return {"apply": apply, "recordings": rows, "to_rewrite": todo, "unregistered": unregistered,
            "nothing_to_do": not todo}
