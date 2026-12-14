"""The ONE place de2 talks to data_management (docs/REDESIGN.md "Boundary with data_management", 17.6): dataset
description and video references, alignment, calibration versions, label sets - reads and writes.

de2 never imports data_management (another interpreter, another repository that changes on its own schedule): every
operation runs in data_management's interpreter as a small script (``_OP``), exactly as ``publish.check_draft`` does.
de2 knows no data path of data_management: the only configured thing is how to reach it (the site's
``interpreters.data_management``); data_management decides where its files live. de2 addresses everything by dataset id
(``dataset_id``: the workspace name without ``@...``) and calibration VERSION id + sha256. A calibration file de2 reads
is a local copy of the version data_management resolved (``materialize``: ``<data root>/_dm_cache/calibrations/
<sha256>.json``, verified by hash on copy and on every use: ``calibration_file``).

Two implementations of one interface:

* ``DMStore(root)`` - data_management itself, in its interpreter (label store at ``root``; ``root=None`` = its default
  store = the REAL one).
* ``FakeStore(root)`` - an in-process stand-in of the same interface (JSON files under ``root``) for tests and trials;
  it models data_management 50c9e8b's format plus the calibration versions being built there.

Interface: ``real`` (bool), ``format()`` -> {ok, missing: [...]} (does the store take the export's format: three_d_tracks
v3, the identities kind, calibration versions), ``sets(dataset)`` -> [{name, label_type, producer, produced_at}],
``register_provenance(record)``, ``publish_set(name, kind, dataset, notes, producer, dependencies, source_dir,
supersedes)`` (never replaces: ``replace=False``), ``delete_set(name)``, ``validate()`` -> {ok, errors},
``calibration(dataset, version=None)`` -> {version, sha256, active} | None (the active one without ``version``),
``calibration_versions(dataset)`` -> [{version, sha256, datasets, base_version, for_dataset, active}],
``calibration_file(dataset, version=None)`` -> {version, sha256, path (data_management's stored file, to COPY only),
base_version, cameras_overridden, active}, ``find_version(sha256)`` -> id | None, ``calibration_history(dataset)``,
``register_calibration(dataset, path, version, provenance, base_version=None)``, ``activate_calibration(dataset,
version, by, reason)``, ``describe(dataset)`` (data_management's ``dataset_api.describe`` without videos),
``video_references(dataset)``, ``alignment(dataset)`` -> {set, data} | None (the confirmed alignment, else the newest),
``save_alignment(plan)`` (``alignment_record.save_confirmed`` of a confirmed generation, never with a calibration: a
calibration is registered / activated only by the confirmed publication's explicit choice), ``worker_env()`` (the
environment for workers run in data_management's interpreter, so they see the same stores).

The site's valid area (data_management ``docs/valid_area.md``; READ ONLY here; the caller is ``de2.valid_area``):
``site(dataset)`` -> {id, name, scenes, datasets, world_frame} | None (no site claims the dataset),
``valid_area(dataset, version=None, calibration_version=None, base_version=None)`` -> the area to SHOW (the named
version, else the site's active one; may be a DRAFT), ``enforced_valid_area(dataset, calibration_version,
base_version=None, version=None)`` -> the area to ENFORCE (the active or named version if a person approved it, else
explicitly unbounded with ``reason``), ``valid_area_versions(dataset)`` -> [{version, site, sha256, status, active,
approval, units, boundary_tolerance, world_frame, calibration, registered_at}], ``valid_area_frame_check(dataset,
calibration_version, base_version=None)`` -> "same" | "different" | "unknown". An area is data_management's own summary:
{site, dataset, version, sha256, status ("approved" | "draft" | "none"), source, active, enforceable, unbounded, reason,
units, boundary_tolerance, world_frame {id, units, calibration_versions}, calibration {version, sha256},
geometry_version, geometry_digest, approval, activated_at, provenance, path (data_management's stored file, to COPY
only)}, plus ``frame_check`` {calibration_version, base_version, result} when a calibration was named (always for
``enforced_valid_area``; a candidate calibration, not registered yet, passes the version it derives from as
``base_version``). ``enforces(area)`` is the ONE answer to "may anything be discarded by this area": approved, not
unbounded, and the calibration in its world frame ("same"). A draft, a site without an area, a dataset of no site and a
calibration in a different or unknown frame enforce nothing. The file de2 reads is a local copy
(``materialize_valid_area``: ``<data root>/_dm_cache/valid_areas/<sha256>.json``, verified by hash on copy and on every
use: ``valid_area_file``). de2 holds no geometry of its own: classification is data_management's, reached through
``store.classify_detections(area_file, sha256, calibration_file, inputs, workdir)`` -> the arrays of
``de2/valid_area_worker.py`` (that file's docstring: it runs in data_management's interpreter and only calls
``data_management.valid_area``; a geometry older than 1.2.0 is refused as ``dm.unreachable``). The fake store has no
geometry: it answers with what a test registered (``FakeStore.classifier``), else ``dm.unreachable``.

Failure codes (``StoreError.code``, i18n keys): ``dm.unreachable`` (no interpreter / no answer), ``dm.unknown_version``,
``dm.hash_mismatch`` (a resolved or cached file whose bytes are not the version's sha256), ``publish.real_store``,
``publish.store_failed``. An unreachable data_management is an error, never "no valid area": only data_management's own
answer says a dataset is unbounded.

The real-store guard: ``open_store(real_ok=False)`` refuses data_management's real label store unless ``real_ok`` (only
the confirmed publication passes it) and never while ``DE2_PUBLISH_FORBID_REAL`` is set (the test suite sets it); the
script itself refuses the real store unless told ``real_ok`` (a second guard on the far side). Publishing into the real
store additionally needs the site setting ``publish_real_store_cleared`` (``config.publish_real_store_cleared()``) and
the store's own answer that it takes the export's format (``format()``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config

FORMAT_NEEDS = ("three_d_tracks>=3", "identities", "calibration_versions")


class StoreError(RuntimeError):
    """A store operation was refused or failed; ``code`` is an i18n key, ``detail`` the store's message."""

    def __init__(self, code: str, detail: str = "", **values):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail, self.values = code, detail, values


def dataset_id(workspace_dataset: str) -> str:
    """The store's dataset id of a workspace: without the workspace suffix (``golden_..._080000@refix`` ->
    ``golden_..._080000``)."""
    return str(workspace_dataset).split("@", 1)[0]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def interpreter() -> Path:
    """How de2 reaches data_management: its interpreter, from the site configuration (the only configured thing)."""
    from data_engine.config import load_site
    return Path(load_site().interpreter("data_management"))


_ROOTS: dict = {}


def default_roots(python: Path | None = None) -> dict:
    """data_management's OWN default stores, as it reports them ({labels, calibrations}); used only to recognise the
    real store when a caller names a directory, never to build a path into it. Asked once per process."""
    if "roots" not in _ROOTS:
        _ROOTS["roots"] = _call(python or interpreter(), "roots", {"root": None})["roots"]
    return _ROOTS["roots"]


def is_real(root: Path | None) -> bool:
    """Is ``root`` data_management's real label store? ``None`` (= its default) is. A named directory is compared with
    what data_management reports; when it cannot answer, the directory is treated as real (refused in tests)."""
    if root is None:
        return True
    try:
        return os.path.normcase(str(Path(root).resolve())) == os.path.normcase(
            str(Path(default_roots()["labels"]).resolve()))
    except Exception:
        return True


def open_store(kind: str | None = None, root: Path | None = None, real_ok: bool = False, read_only: bool = False):
    """The store given by configuration (``config.PUBLISH_STORE_KIND`` / ``PUBLISH_STORE_ROOT``) or by the arguments.
    The real store: for reading (``read_only``: a draft names the next version and the calibration version), or
    writable with ``real_ok`` (the confirmed publication); never while ``DE2_PUBLISH_FORBID_REAL`` is set."""
    kind = kind or config.PUBLISH_STORE_KIND
    root = root if root is not None else config.PUBLISH_STORE_ROOT
    real = kind == "dm" and is_real(root)
    if real and (os.environ.get("DE2_PUBLISH_FORBID_REAL") or not (real_ok or read_only)):
        raise StoreError("publish.real_store")
    if kind == "fake":
        if root is None:
            raise StoreError("publish.real_store")
        return FakeStore(Path(root))
    if kind == "dm":
        cal_root = getattr(config, "PUBLISH_CALIBRATION_ROOT", None)
        return DMStore(None if root is None else Path(root), real=real, writable=not (real and not real_ok),
                       calibration_root=None if cal_root is None else Path(cal_root))
    raise ValueError(f"unknown store kind {kind!r}")


def reader():
    """The configured store for READING (dataset description, versions, alignment): ``open_store(read_only=True)``."""
    return open_store(read_only=True)


# --------------------------------------------------------------------------- data_management, in its interpreter
_OP = r"""
import json, os, sys
from pathlib import Path
op, args = sys.argv[1], json.loads(sys.argv[2])
from data_management.label_sets import store as S
from data_management.label_sets.store import LabelSetDraft, LabelStore, Provenance
root = Path(args["root"]) if args.get("root") else S.default_root()
real = root.resolve() in (S.default_root().resolve(), S.DEFAULT_ROOT.resolve())
if real and not args.get("real_ok"):
    print(json.dumps({"ok": False, "code": "publish.real_store", "error": "the real label store"})); sys.exit(0)
store = LabelStore(root)
try:
    from data_management import calibration_store as C
except Exception:
    C = None
def out(**v):
    print(json.dumps({"ok": True, **v}, default=str))
cal_kw = {"root": Path(args["cal_root"])} if args.get("cal_root") else {}
if op.startswith("calibration") and not real and not cal_kw:
    # a scratch label store never writes data_management's real calibration store
    print(json.dumps({"ok": False, "code": "publish.real_store", "error": "the real calibration store"})); sys.exit(0)
site_kw = {"sites_root": Path(args["sites_root"])} if args.get("sites_root") else {}
if (op == "site" or op.startswith("valid_area")) and not real and not (site_kw and cal_kw):
    # a scratch label store never answers from data_management's real site store (nor its real calibration store)
    print(json.dumps({"ok": False, "code": "publish.real_store", "error": "the real site store"})); sys.exit(0)
area_kw = {**site_kw, **({"calibration_root": cal_kw["root"]} if cal_kw else {})}
va_root = {"root": site_kw["sites_root"]} if site_kw else {}
try:
    if op == "format":
        from data_management.label_sets import types as T
        missing = []
        t3 = T.BUILTIN_TYPES.get("three_d_tracks") or {}
        if int(t3.get("version", 0)) < 3:
            missing.append("three_d_tracks>=3")
        if "identities" not in T.BUILTIN_TYPES:
            missing.append("identities")
        if C is None or not all(hasattr(C, n) for n in ("get_calibration", "register_version", "activate",
                                                     "list_versions", "find_version_by_sha256")):
            missing.append("calibration_versions")
        out(missing=missing, real=real)
    elif op == "sets":
        found = store.find(dataset=args.get("dataset")) if store.sets_dir.is_dir() else []
        out(sets=[{"name": s.name, "label_type": s.label_type, "producer": s.producer, "produced_at": s.produced_at,
                   "supersedes": list(s.supersedes)} for s in found])
    elif op == "set_info":
        s = store.get(args["name"])
        if s is None:
            raise KeyError(args["name"])
        d = store.data_dir(s.name)
        out(info={"name": s.name, "label_type": s.label_type, "dependencies": list(s.dependencies),
                  "produced_at": s.produced_at, "files": {rel: str(d / rel) for rel in s.data_files}})
    elif op == "provenance":
        r = args["record"]
        store.init()
        store.register_provenance(Provenance(name=r["name"], kind=r["kind"], description=r["description"],
                                             reproduction=r["reproduction"]))
        out()
    elif op == "publish":
        store.init()
        s = store.publish(LabelSetDraft(name=args["name"], label_type=args["kind"], dataset=args["dataset"],
                                        production_notes=args["notes"], producer=args["producer"],
                                        dependencies=args["dependencies"], supersedes=args.get("supersedes") or [],
                                        source_dir=Path(args["source_dir"])), replace=False)
        out(name=s.name)
    elif op == "delete":
        out(deleted=store.delete(args["name"]))
    elif op == "validate":
        from data_management.label_sets.validate import validate_store
        rep = validate_store(store)
        out(valid=rep.ok, errors=[str(p) for p in rep.errors][:200])
    elif op == "calibration":
        # data_management 9492767: the named version, else the dataset's active one, else the store's default
        try:
            r = C.get_calibration(args["dataset"], version=args.get("version"), **cal_kw)
        except C.CalibrationStoreError as exc:
            if args.get("version"):
                print(json.dumps({"ok": False, "code": "dm.unknown_version", "error": str(exc)[:2000]})); sys.exit(0)
            r = None
        active = None
        try:
            active = C.get_calibration(args["dataset"], **cal_kw).version
        except C.CalibrationStoreError:
            pass
        out(calibration=None if r is None else {
            "version": r.version, "sha256": r.sha256, "path": str(r.path), "source": r.source,
            "active": r.version == active, "active_version": active, "base_version": getattr(r, "base_version", None),
            "cameras_overridden": list(getattr(r, "cameras_overridden", None) or []),
            "lens_sha256": getattr(r, "lens_sha256", None)})
    elif op == "calibration_versions":
        try:
            active = C.get_calibration(args["dataset"], **cal_kw).version
        except C.CalibrationStoreError:
            active = None
        rows = []
        for v in C.list_versions(**cal_kw):
            if not v.get("sha256"):
                continue
            ds_ = list(v.get("datasets") or [])
            rows.append({"version": v["id"], "sha256": v["sha256"], "datasets": ds_,
                         "base_version": v.get("base_version"), "for_dataset": (not ds_) or args["dataset"] in ds_,
                         "active": v["id"] == active,
                         "registered_at": (v.get("provenance") or {}).get("registered_at")})
        out(versions=rows)
    elif op == "calibration_find":
        out(version=C.find_version_by_sha256(args["sha256"], **cal_kw))
    elif op == "calibration_history":
        out(history=C.calibration_history(args["dataset"], **cal_kw))
    elif op == "calibration_register":
        v = C.register_version(args["path"], args["version"], provenance=args["provenance"],
                               datasets=[args["dataset"]], base_version=args.get("base_version"), **cal_kw)
        out(version=v["id"])
    elif op == "roots":
        out(roots={"labels": str(S.default_root()), "calibrations": str(C.STORE_DIR) if C is not None else None})
    elif op == "describe":
        from data_management import dataset_api as ds
        out(description=ds.describe(args["dataset"], labels_root=root, videos=bool(args.get("videos")), **(
            {"calibration_root": cal_kw["root"]} if cal_kw else {})))
    elif op == "video_references":
        from data_management import dataset_api as ds
        out(videos=ds.video_references(args["dataset"]))
    elif op == "alignment":
        from data_management import dataset_api as ds
        a = ds.get_alignment(args["dataset"], labels_root=root)
        out(alignment=None if a is None else {"set": a[0], "data": a[1]})
    elif op == "save_alignment":
        import numpy as np
        from data_management.alignment import Alignment
        from data_management.label_sets.alignment_record import save_confirmed
        plan = args["plan"]
        alignment = Alignment.from_dict(json.loads(Path(plan["alignment"]).read_text(encoding="utf-8")))
        with np.load(plan["timeline"]) as z:
            cams = [str(c) for c in z["cameras"]]
            clocks = {c: z[f"times_{c}"] for c in cams}
            frames = {c: z[f"frames_{c}"] for c in cams}
        out(written=save_confirmed(plan["dataset"], alignment, clocks=clocks, frame_indices=frames,
                                   confirmed_by=plan["confirmed_by"], confirmed_at=plan["confirmed_at"],
                                   evidence=plan["evidence"], notes=plan.get("notes", ""), calibration=None,
                                   store_dir=root))
    elif op == "calibration_activate":
        C.activate(args["dataset"], args["version"], by=args["by"], reason=args["reason"], **cal_kw)
        out()
    elif op == "site":
        from data_management import dataset_api as ds
        r = ds.get_site(args["dataset"], **site_kw)
        out(site=None if r is None else {"id": r["id"], "name": r["name"], "scenes": list(r["scenes"]),
                                         "datasets": list(r["datasets"]), "world_frame": r["world_frame"]})
    elif op == "valid_area":
        # data_management 4987632: the area to SHOW (active or named; may be a draft) or, with "enforced", the one to
        # ENFORCE (approved, else explicitly unbounded); its own summary, without the geometry
        from data_management import dataset_api as ds
        from data_management.valid_area import store as VS
        get = ds.get_enforced_valid_area if args.get("enforced") else ds.get_valid_area
        try:
            r = get(args["dataset"], args.get("version"), **area_kw)
        except VS.UnknownValidAreaVersionError as exc:
            print(json.dumps({"ok": False, "code": "dm.unknown_version", "error": str(exc)[:2000]})); sys.exit(0)
        v = r.summary()
        if args.get("frame_check"):
            v["frame_check"] = {"calibration_version": args.get("calibration_version"),
                                "base_version": args.get("base_version"),
                                "result": r.frame_check(args.get("calibration_version"),
                                                        base_version=args.get("base_version"))}
        out(valid_area=v)
    elif op == "valid_area_versions":
        from data_management import dataset_api as ds
        from data_management.valid_area import store as VS
        site = ds.get_site(args["dataset"], **site_kw)
        rows = []
        for v in (VS.list_versions(site["id"], **va_root) if site is not None else []):
            if "error" in v:
                rows.append({"version": v["id"], "site": site["id"], "error": v["error"]})
                continue
            rows.append({"version": v["id"], "site": v["site"], "sha256": v["sha256"], "status": v["status"],
                         "active": v["active"], "approval": v["approval"], "units": v["world_units"],
                         "boundary_tolerance": v["boundary_tolerance"], "world_frame": v["world_frame"],
                         "calibration": v["calibration"],
                         "registered_at": (v.get("provenance") or {}).get("registered_at")})
        out(versions=rows)
    elif op == "valid_area_frame_check":
        from data_management import dataset_api as ds
        from data_management.valid_area import store as VS
        site = ds.get_site(args["dataset"], **site_kw)
        out(result="unknown" if site is None else VS.calibration_frame_check(
            site["id"], args.get("calibration_version"), base_version=args.get("base_version"), **va_root,
            **({"calibration_root": cal_kw["root"]} if cal_kw else {})))
    else:
        raise ValueError("unknown op " + op)
except Exception as exc:
    print(json.dumps({"ok": False, "code": "publish.store_failed", "error": (type(exc).__name__ + ": " + str(exc))[:6000]}))
"""


def _call(python: Path, op: str, payload: dict, timeout: float = 120.0) -> dict:
    """One operation in data_management's interpreter (its own environment: no PYTHONPATH of ours)."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    payload = {"real_ok": True, **payload} if op == "roots" else payload
    try:
        p = subprocess.run([str(python), "-c", _OP, op, json.dumps(payload)], capture_output=True, text=True,
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise StoreError("dm.unreachable", f"{op} timed out after {timeout:.0f} s") from None
    except OSError as exc:  # no interpreter
        raise StoreError("dm.unreachable", f"{op}: {exc}") from None
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise StoreError("dm.unreachable", (p.stderr or "")[-2000:]) from None
    if not r.get("ok"):
        raise StoreError(r.get("code") or "publish.store_failed", r.get("error", ""))
    return r


class DMStore:
    WRITES = ("provenance", "publish", "delete", "calibration_register", "calibration_activate", "save_alignment")

    def __init__(self, root: Path | None, real: bool, interpreter: Path | None = None,
                 calibration_root: Path | None = None, writable: bool = True, sites_root: Path | None = None):
        self.root, self.real, self.writable = root, real, writable
        self._python = interpreter
        self.calibration_root = calibration_root
        self.sites_root = sites_root  # the site store that goes with a scratch label store (None = its default)

    @property
    def python(self) -> Path:
        if self._python is None:
            self._python = interpreter()
        return Path(self._python)

    def _run(self, op: str, timeout: float = 1800.0, **args) -> dict:
        if op in self.WRITES and not self.writable:
            raise StoreError("publish.real_store", f"{op}: opened for reading")
        payload = {"root": str(self.root) if self.root is not None else None,
                   "real_ok": self.real and (self.writable or op not in self.WRITES),
                   "cal_root": str(self.calibration_root) if self.calibration_root is not None else None,
                   "sites_root": str(self.sites_root) if self.sites_root is not None else None, **args}
        return _call(self.python, op, payload, timeout)

    def worker_env(self) -> dict:
        """Arguments workers in data_management's interpreter take to use THIS store's calibrations (none for the
        real one: data_management's own default)."""
        return {"calibration_root": str(self.calibration_root) if self.calibration_root is not None else None}

    def describe(self, dataset: str) -> dict:
        return self._run("describe", timeout=300, dataset=dataset_id(dataset))["description"]

    def video_references(self, dataset: str) -> dict:
        return self._run("video_references", timeout=1800, dataset=dataset_id(dataset))["videos"]

    def alignment(self, dataset: str) -> dict | None:
        return self._run("alignment", timeout=300, dataset=dataset_id(dataset))["alignment"]

    def save_alignment(self, plan: dict) -> dict:
        return self._run("save_alignment", timeout=600, plan=plan)["written"]

    def calibration_file(self, dataset: str, version: str | None = None) -> dict:
        """The version (or the dataset's active one) with data_management's stored file: StoreError
        ``dm.unknown_version`` when data_management has no such version / nothing for the dataset."""
        c = self._run("calibration", timeout=120, dataset=dataset_id(dataset), version=version)["calibration"]
        if c is None:
            raise StoreError("dm.unknown_version", f"{dataset_id(dataset)}: no calibration")
        return c

    def find_version(self, sha256: str) -> str | None:
        return self._run("calibration_find", timeout=120, sha256=sha256)["version"]

    def calibration_history(self, dataset: str) -> list:
        return self._run("calibration_history", timeout=120, dataset=dataset_id(dataset))["history"]

    def format(self) -> dict:
        r = self._run("format", timeout=120)
        return {"ok": not r["missing"], "missing": r["missing"]}

    def sets(self, dataset: str) -> list[dict]:
        return self._run("sets", timeout=120, dataset=dataset)["sets"]

    def set_info(self, name: str) -> dict:
        """{name, label_type, dependencies, produced_at, files: {relative: absolute path}} (to READ its data)."""
        return self._run("set_info", timeout=120, name=name)["info"]

    def register_provenance(self, record: dict) -> None:
        self._run("provenance", timeout=120, record=record)

    def publish_set(self, name, kind, dataset, notes, producer, dependencies, source_dir, supersedes=()) -> None:
        self._run("publish", name=name, kind=kind, dataset=dataset, notes=notes, producer=producer,
                  dependencies=list(dependencies), source_dir=str(source_dir), supersedes=list(supersedes))

    def delete_set(self, name: str) -> bool:
        return bool(self._run("delete", timeout=600, name=name)["deleted"])

    def validate(self) -> dict:
        r = self._run("validate")
        return {"ok": bool(r["valid"]), "errors": r["errors"]}

    def calibration(self, dataset: str, version: str | None = None) -> dict | None:
        return self._run("calibration", timeout=120, dataset=dataset, version=version)["calibration"]

    def calibration_versions(self, dataset: str) -> list[dict]:
        return self._run("calibration_versions", timeout=120, dataset=dataset)["versions"]

    def register_calibration(self, dataset: str, path: str, version: str, provenance: dict,
                             base_version: str | None = None) -> str:
        return self._run("calibration_register", timeout=300, dataset=dataset, path=str(path), version=version,
                         provenance=provenance, base_version=base_version)["version"]

    def activate_calibration(self, dataset: str, version: str, by: str, reason: str) -> None:
        self._run("calibration_activate", timeout=120, dataset=dataset, version=version, by=by, reason=reason)

    # the site's valid area: read only (the module docstring has the shapes)
    def site(self, dataset: str) -> dict | None:
        return self._run("site", timeout=120, dataset=dataset_id(dataset))["site"]

    def valid_area(self, dataset: str, version: str | None = None, calibration_version: str | None = None,
                   base_version: str | None = None) -> dict:
        """The area to SHOW (may be a draft: check ``status``). StoreError ``dm.unknown_version`` for a version the
        site does not have."""
        return self._run("valid_area", timeout=120, dataset=dataset_id(dataset), version=version, enforced=False,
                         frame_check=calibration_version is not None or base_version is not None,
                         calibration_version=calibration_version, base_version=base_version)["valid_area"]

    def enforced_valid_area(self, dataset: str, calibration_version: str | None, base_version: str | None = None,
                            version: str | None = None) -> dict:
        """The area to ENFORCE with the calibration the positions are in (``calibration_version``; a candidate gives
        None and the version it derives from as ``base_version``): always with ``frame_check``. Ask ``enforces``."""
        return self._run("valid_area", timeout=120, dataset=dataset_id(dataset), version=version, enforced=True,
                         frame_check=True, calibration_version=calibration_version,
                         base_version=base_version)["valid_area"]

    def valid_area_versions(self, dataset: str) -> list[dict]:
        return self._run("valid_area_versions", timeout=120, dataset=dataset_id(dataset))["versions"]

    def classify_detections(self, area_file: Path, sha256: str, calibration_file: Path, inputs: dict,
                            workdir: Path, timeout: float = 3600.0) -> dict:
        """data_management's classification of detections against a valid-area document (a verified local copy):
        ``inputs`` and the answer are the arrays ``valid_area_worker.py`` documents. Runs that worker in
        data_management's interpreter; files go to ``workdir`` and are removed."""
        import time

        import numpy as np
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        tag = f"{os.getpid()}_{time.time_ns()}"
        src, dst = workdir / f"classify_in_{tag}.npz", workdir / f"classify_out_{tag}.npz"
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        try:
            np.savez(src, **inputs)
            try:
                p = subprocess.run([str(self.python), str(VALID_AREA_WORKER), "--area-file", str(area_file),
                                    "--sha256", sha256, "--calibration", str(calibration_file), "--input", str(src),
                                    "--output", str(dst)], capture_output=True, text=True, timeout=timeout, env=env)
            except subprocess.TimeoutExpired:
                raise StoreError("dm.unreachable", f"classification timed out after {timeout:.0f} s") from None
            except OSError as exc:
                raise StoreError("dm.unreachable", f"classification: {exc}") from None
            if p.returncode != 0 or not dst.is_file():
                raise StoreError("dm.unreachable", (p.stderr or p.stdout or "")[-2000:])
            with np.load(dst, allow_pickle=False) as z:
                out = {k: z[k] for k in z.files}
        finally:
            for f in (src, dst):
                f.unlink(missing_ok=True)
        _check_geometry(str(out["geometry_version"]))
        return out

    def valid_area_frame_check(self, dataset: str, calibration_version: str | None,
                               base_version: str | None = None) -> str:
        return self._run("valid_area_frame_check", timeout=120, dataset=dataset_id(dataset),
                         calibration_version=calibration_version, base_version=base_version)["result"]


# --------------------------------------------------------------------------- the fake (tests, trials)
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FakeStore:
    """The interface in-process, under ``root``: ``sets/<name>.json`` + ``data/<name>/``, ``provenance/<name>.json``,
    ``calibrations.json``, ``sites.json`` + ``valid_areas/<site>/<version>.json``. ``fail_on`` (set names) makes
    publish_set fail there (tests of the rollback). Checks what the store checks that a draft could get wrong across sets: names unused, dependencies published, provenances
    registered (immutable), a tracklet in at most one identity."""

    real = False

    def __init__(self, root: Path, supported: bool = True):
        self.root = Path(root)
        self.supported = supported
        self.fail_on: set = set()
        for d in ("sets", "data", "provenance"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def _write(self, path: Path, value) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def format(self) -> dict:
        return {"ok": self.supported, "missing": [] if self.supported else list(FORMAT_NEEDS)}

    def sets(self, dataset: str) -> list[dict]:
        out = []
        for p in sorted((self.root / "sets").glob("*.json")):
            s = json.loads(p.read_text(encoding="utf-8"))
            if s["dataset"] == dataset:
                out.append({k: s.get(k) for k in ("name", "label_type", "producer", "produced_at", "supersedes")})
        return out

    def set_info(self, name: str) -> dict:
        s = json.loads((self.root / "sets" / f"{name}.json").read_text(encoding="utf-8"))
        d = self.root / "data" / name
        return {"name": name, "label_type": s["label_type"], "dependencies": s["dependencies"],
                "produced_at": s["produced_at"],
                "files": {p.relative_to(d).as_posix(): str(p) for p in sorted(d.rglob("*")) if p.is_file()}}

    def register_provenance(self, record: dict) -> None:
        p = self.root / "provenance" / f"{record['name']}.json"
        body = {k: record[k] for k in ("name", "kind", "description", "reproduction")}
        if p.is_file():
            if json.loads(p.read_text(encoding="utf-8")) != body:
                raise StoreError("publish.store_failed", f"provenance {record['name']} exists with other content")
            return
        self._write(p, body)

    def publish_set(self, name, kind, dataset, notes, producer, dependencies, source_dir, supersedes=()) -> None:
        if name in self.fail_on:
            raise StoreError("publish.store_failed", f"injected failure at {name}")
        meta = self.root / "sets" / f"{name}.json"
        if meta.exists() or (self.root / "data" / name).exists():
            raise StoreError("publish.store_failed", f"label set {name} already exists")
        for d in dependencies:
            if not (self.root / "sets" / f"{d}.json").is_file():
                raise StoreError("publish.store_failed", f"dependency {d} is not published")
        refs = set()
        for f in Path(source_dir).rglob("*.json"):
            refs |= _provenance_refs(json.loads(f.read_text(encoding="utf-8")))
        missing = [r for r in refs if not (self.root / "provenance" / f"{r}.json").is_file()]
        if missing:
            raise StoreError("publish.store_failed", f"unregistered provenance {missing}")
        if kind == "identities":
            owner = {}
            for i in json.loads((Path(source_dir) / "identities.json").read_text(encoding="utf-8"))["identities"]:
                for m in i["members"]:
                    k = (m["camera"], m["tracklet_id"])
                    if owner.setdefault(k, i["identity_id"]) != i["identity_id"]:
                        raise StoreError("publish.store_failed", f"tracklet {k} in two identities")
        shutil.copytree(source_dir, self.root / "data" / name)
        self._write(meta, {"name": name, "label_type": kind, "dataset": dataset, "production_notes": notes,
                           "producer": producer, "dependencies": list(dependencies), "supersedes": list(supersedes),
                           "produced_at": _now()})

    def delete_set(self, name: str) -> bool:
        for p in (self.root / "sets").glob("*.json"):
            if name in json.loads(p.read_text(encoding="utf-8")).get("dependencies", []):
                raise StoreError("publish.store_failed", f"{name} is a dependency of {p.stem}")
        meta, data = self.root / "sets" / f"{name}.json", self.root / "data" / name
        existed = meta.exists() or data.exists()
        meta.unlink(missing_ok=True)
        shutil.rmtree(data, ignore_errors=True)
        return existed

    def validate(self) -> dict:
        errors = []
        names = {p.stem for p in (self.root / "sets").glob("*.json")}
        for p in (self.root / "sets").glob("*.json"):
            s = json.loads(p.read_text(encoding="utf-8"))
            errors += [f"{s['name']}: dependency {d} missing" for d in s["dependencies"] if d not in names]
            if not (self.root / "data" / s["name"]).is_dir():
                errors.append(f"{s['name']}: no data")
        return {"ok": not errors, "errors": errors}

    # calibrations.json: {"versions": {id: {sha256, datasets, base_version, cameras_overridden, provenance}},
    # "datasets": {dataset: {active, history}}}; the files under calibrations/<id>.json (as registered, byte for byte)
    def _cal(self) -> dict:
        p = self.root / "calibrations.json"
        cal = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        cal.setdefault("versions", {})
        cal.setdefault("datasets", {})
        return cal

    def worker_env(self) -> dict:
        return {"calibration_root": None, "fake": str(self.root)}

    def calibration_file(self, dataset: str, version: str | None = None) -> dict:
        cal = self._cal()
        ds_ = cal["datasets"].get(dataset_id(dataset)) or {}
        active = ds_.get("active") or cal.get("default")
        v = version or active
        if not v or v not in cal["versions"]:
            raise StoreError("dm.unknown_version", f"{dataset_id(dataset)}: {v or 'no calibration'}")
        rec = cal["versions"][v]
        return {"version": v, "sha256": rec["sha256"], "path": str(self.root / "calibrations" / f"{v}.json"),
                "source": "pinned" if version else "dataset", "active": v == active, "active_version": active,
                "base_version": rec.get("base_version"), "cameras_overridden": list(rec.get("cameras_overridden") or [])}

    def calibration(self, dataset: str, version: str | None = None) -> dict | None:
        try:
            c = self.calibration_file(dataset, version)
        except StoreError:
            if version:
                raise
            return None
        return {k: c[k] for k in ("version", "sha256", "active")}

    def calibration_versions(self, dataset: str) -> list[dict]:
        cal = self._cal()
        active = (cal["datasets"].get(dataset_id(dataset)) or {}).get("active") or cal.get("default")
        return [{"version": k, "sha256": v["sha256"], "datasets": list(v.get("datasets") or []),
                 "base_version": v.get("base_version"),
                 "for_dataset": not v.get("datasets") or dataset_id(dataset) in v["datasets"], "active": k == active,
                 "registered_at": v.get("registered_at")} for k, v in sorted(cal["versions"].items())]

    def find_version(self, sha256: str) -> str | None:
        return next((k for k, v in sorted(self._cal()["versions"].items()) if v["sha256"] == sha256), None)

    def calibration_history(self, dataset: str) -> list:
        return list((self._cal()["datasets"].get(dataset_id(dataset)) or {}).get("history") or [])

    def register_calibration(self, dataset: str, path: str, version: str, provenance: dict,
                             base_version: str | None = None, datasets=None, cameras_overridden=()) -> str:
        cal = self._cal()
        sha = _sha256(Path(path))
        have = cal["versions"].get(version)
        if have is not None and have["sha256"] != sha:
            raise StoreError("publish.store_failed", f"calibration version {version} exists with other content")
        if have is None:
            (self.root / "calibrations").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, self.root / "calibrations" / f"{version}.json")
            cal["versions"][version] = {"sha256": sha, "provenance": provenance, "registered_at": _now(),
                                        "datasets": list(datasets) if datasets is not None else
                                        ([dataset_id(dataset)] if dataset else []),
                                        "base_version": base_version, "cameras_overridden": list(cameras_overridden)}
            self._write(self.root / "calibrations.json", cal)
        return version

    def activate_calibration(self, dataset: str, version: str, by: str, reason: str) -> None:
        cal = self._cal()
        if version not in cal["versions"]:
            raise StoreError("publish.store_failed", f"no calibration version {version}")
        d = cal["datasets"].setdefault(dataset_id(dataset), {"active": None, "history": []})
        d["history"].append({"version": version, "by": by, "reason": reason, "at": _now(), "previous": d["active"]})
        d["active"] = version
        self._write(self.root / "calibrations.json", cal)

    def set_default(self, version: str) -> None:
        cal = self._cal()
        cal["default"] = version
        self._write(self.root / "calibrations.json", cal)

    # datasets, videos, alignment
    def describe(self, dataset: str) -> dict:
        try:
            c = self.calibration_file(dataset)
            cal = {k: c[k] for k in ("version", "sha256", "base_version")}
        except StoreError as exc:
            cal = {"error": exc.detail}
        a = self.alignment(dataset)
        return {"dataset": dataset_id(dataset), "calibration": cal, "calibration_history":
                self.calibration_history(dataset), "alignment_set": a and a["set"], "label_sets": self.sets(dataset_id(
                    dataset))}

    def video_references(self, dataset: str) -> dict:
        p = self.root / "videos.json"
        videos = (json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}).get(dataset_id(dataset))
        if videos is None:
            raise StoreError("publish.store_failed", f"dataset {dataset_id(dataset)} is not in the catalogue")
        return videos

    def alignment(self, dataset: str) -> dict | None:
        p = self.root / "alignments" / f"{dataset_id(dataset)}.json"
        if p.is_file():
            return {"set": f"{dataset_id(dataset)}.frame_alignment.confirmed", "data": json.loads(
                p.read_text(encoding="utf-8"))["alignment"]}
        sets = [s for s in self.sets(dataset_id(dataset)) if s["label_type"] == "frame_alignment"]
        if not sets:
            return None
        s = sorted(sets, key=lambda s: s["produced_at"])[-1]
        return {"set": s["name"], "data": json.loads((self.root / "data" / s["name"] / "alignment.json").read_text(
            encoding="utf-8"))}

    def save_alignment(self, plan: dict) -> dict:
        (self.root / "alignments").mkdir(parents=True, exist_ok=True)
        target = self.root / "alignments" / f"{dataset_id(plan['dataset'])}.json"
        self._write(target, {"plan": plan, "alignment": json.loads(Path(plan["alignment"]).read_text(encoding="utf-8")),
                             "saved_at": _now()})
        return {"alignment_set": str(target), "calibration": None}

    # sites and their valid area (data_management 4987632, docs/valid_area.md). sites.json: {"sites": {id: {name,
    # scenes, datasets, world_frame}}, "areas": {site: {"active", "history", "versions": {id: {sha256, world_units,
    # boundary_tolerance, calibration, approval, geometry_digest, provenance}}}}}; the documents under
    # valid_areas/<site>/<id>.json (as given, byte for byte). The interface only reads; add_site / add_valid_area /
    # approve_valid_area / activate_valid_area set a test's store up (in data_management those are a person's acts
    # in its own CLI).
    GEOMETRY_VERSION = "1.2.0"  # data_management's valid_area.GEOMETRY_VERSION at 7d8f4b6, which this models

    def _sites(self) -> dict:
        p = self.root / "sites.json"
        s = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        s.setdefault("sites", {})
        s.setdefault("areas", {})
        return s

    def _site_of(self, dataset: str) -> str | None:
        """A site listing the dataset id, else the site listing its scene (``<scene>_<start>_<end>``)."""
        name, sites = dataset_id(dataset), self._sites()["sites"]
        m = re.match(r"^(?P<scene>.+)_\d{8,14}_\d{8,14}$", name)
        scene = m["scene"] if m else name
        return next((k for k, v in sorted(sites.items()) if name in v["datasets"]),
                    next((k for k, v in sorted(sites.items()) if scene in v["scenes"]), None))

    def _in_frame(self, site: dict) -> set:
        """The site's world-frame calibration versions and every version derived from them."""
        known, versions = set(site["world_frame"]["calibration_versions"]), self._cal()["versions"]
        grew = True
        while grew:
            grew = False
            for k, v in versions.items():
                if v.get("base_version") in known and k not in known:
                    known.add(k)
                    grew = True
        return known

    def _frame_check(self, site: str | None, calibration_version: str | None, base_version: str | None) -> str:
        sites = self._sites()["sites"]
        if site is None:
            return "unknown"
        for candidate in (calibration_version, base_version):
            if candidate is None or candidate not in self._cal()["versions"]:
                continue
            if candidate in self._in_frame(sites[site]):
                return "same"
            return "different" if any(candidate in self._in_frame(v) for k, v in sites.items() if k != site) \
                else "unknown"
        return "unknown"

    def _area(self, site: str | None, dataset: str, version: str | None, source: str, reason: str = "") -> dict:
        s = self._sites()
        rec = s["sites"].get(site) if site is not None else None
        frame = None if rec is None else {k: rec["world_frame"][k] for k in ("id", "units", "calibration_versions")}
        out = {"site": site, "dataset": dataset_id(dataset), "version": None, "sha256": None, "status": "none",
               "source": "none", "active": False, "enforceable": False, "unbounded": True, "reason": reason,
               "units": frame and frame["units"], "boundary_tolerance": None, "world_frame": frame,
               "calibration": None, "geometry_version": self.GEOMETRY_VERSION, "geometry_digest": None,
               "approval": None, "activated_at": None, "provenance": {}, "path": None}
        if version is None:
            return out
        area = s["areas"].get(site) or {}
        v = (area.get("versions") or {}).get(version)
        if v is None:
            raise StoreError("dm.unknown_version", f"site {site} has no valid-area version {version!r}")
        active = area.get("active") == version
        path = self.root / "valid_areas" / site / f"{version}.json"
        return {**out, "version": version, "sha256": v["sha256"], "status": "approved" if v["approval"] else "draft",
                "source": source, "active": active, "enforceable": bool(v["approval"]), "unbounded": False,
                "reason": "", "units": v["world_units"], "boundary_tolerance": float(v["boundary_tolerance"]),
                "calibration": v["calibration"], "geometry_digest": v["geometry_digest"], "approval": v["approval"],
                "activated_at": (area.get("history") or [{}])[-1].get("at") if active else None,
                "provenance": dict(v["provenance"]), "path": str(path)}

    def _checked(self, area: dict, calibration_version: str | None, base_version: str | None) -> dict:
        return {**area, "frame_check": {"calibration_version": calibration_version, "base_version": base_version,
                                        "result": self._frame_check(area["site"], calibration_version, base_version)}}

    def site(self, dataset: str) -> dict | None:
        k = self._site_of(dataset)
        return None if k is None else {"id": k, **{f: self._sites()["sites"][k][f] for f in (
            "name", "scenes", "datasets", "world_frame")}}

    def valid_area(self, dataset: str, version: str | None = None, calibration_version: str | None = None,
                   base_version: str | None = None) -> dict:
        site = self._site_of(dataset)
        if site is None:
            area = self._area(None, dataset, None, "none", "no registered site holds this dataset")
        elif version is not None:
            area = self._area(site, dataset, version, "pinned")
        else:
            active = (self._sites()["areas"].get(site) or {}).get("active")
            area = self._area(site, dataset, active, "active", "" if active else
                              f"site {site} has no active valid area")
        if calibration_version is None and base_version is None:
            return area
        return self._checked(area, calibration_version, base_version)

    def enforced_valid_area(self, dataset: str, calibration_version: str | None, base_version: str | None = None,
                            version: str | None = None) -> dict:
        shown = self.valid_area(dataset, version)
        if not (shown["unbounded"] or shown["enforceable"]):
            shown = self._area(shown["site"], dataset, None, "none", f"valid area {shown['site']}/{shown['version']} "
                               "is a draft (not approved): nothing is enforced")
        return self._checked(shown, calibration_version, base_version)

    def valid_area_versions(self, dataset: str) -> list[dict]:
        site = self._site_of(dataset)
        if site is None:
            return []
        s = self._sites()
        area = s["areas"].get(site) or {}
        rows = [{"version": k, "site": site, "sha256": v["sha256"], "status": "approved" if v["approval"] else "draft",
                 "active": area.get("active") == k, "approval": v["approval"], "units": v["world_units"],
                 "boundary_tolerance": v["boundary_tolerance"], "world_frame": s["sites"][site]["world_frame"]["id"],
                 "calibration": v["calibration"], "registered_at": v["provenance"].get("registered_at")}
                for k, v in (area.get("versions") or {}).items()]
        return sorted(rows, key=lambda r: (r["registered_at"] or "", r["version"]))

    def valid_area_frame_check(self, dataset: str, calibration_version: str | None,
                               base_version: str | None = None) -> str:
        return self._frame_check(self._site_of(dataset), calibration_version, base_version)

    classifier = None  # a test's stand-in for data_management's geometry: fn(area_file, sha256, calibration, inputs)

    def classify_detections(self, area_file: Path, sha256: str, calibration_file: Path, inputs: dict,
                            workdir: Path, timeout: float = 3600.0) -> dict:
        if _sha256(Path(area_file)) != sha256:
            raise StoreError("dm.hash_mismatch", f"{Path(area_file).name} is not {sha256[:12]}")
        if self.classifier is None:
            raise StoreError("dm.unreachable", "the fake store has no geometry (set FakeStore.classifier)")
        out = self.classifier(area_file, sha256, calibration_file, inputs)
        _check_geometry(str(out["geometry_version"]))
        return out

    def add_site(self, site: str, units: str, calibration_versions, scenes=(), datasets=(), name: str | None = None):
        s = self._sites()
        if site in s["sites"]:
            raise StoreError("publish.store_failed", f"site {site} already exists")
        s["sites"][site] = {"name": name or site, "scenes": sorted(scenes), "datasets": sorted(
            dataset_id(d) for d in datasets), "world_frame": {
                "id": f"{site}_world", "units": units, "up_axis": "z", "floor_z": 0.0,
                "calibration_versions": sorted(calibration_versions)}}
        s["areas"][site] = {"active": None, "history": [], "versions": {}}
        self._write(self.root / "sites.json", s)

    def add_valid_area(self, site: str, version: str, path, provenance: dict | None = None) -> str:
        """A new DRAFT version from a document file ({world_units, boundary_tolerance, calibration: version id,
        polygons, ...}); refuses other units than the site's and a calibration outside its world frame."""
        s = self._sites()
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        frame = s["sites"][site]["world_frame"]
        cal = doc["calibration"]["version"] if isinstance(doc.get("calibration"), dict) else doc.get("calibration")
        if doc.get("world_units") != frame["units"] or cal not in self._in_frame(s["sites"][site]):
            raise StoreError("publish.store_failed", f"valid area refused: units or calibration not of site {site}")
        if version in s["areas"][site]["versions"]:
            raise StoreError("publish.store_failed", f"valid-area version {site}/{version} already exists")
        target = self.root / "valid_areas" / site / f"{version}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        s["areas"][site]["versions"][version] = {
            "sha256": _sha256(target), "world_units": doc["world_units"],
            "boundary_tolerance": doc["boundary_tolerance"],
            "calibration": {"version": cal, "sha256": self._cal()["versions"][cal]["sha256"]}, "approval": None,
            "geometry_digest": hashlib.sha256(json.dumps(doc.get("polygons"), sort_keys=True).encode()).hexdigest(),
            "provenance": {"registered_at": _now(), **(provenance or {"produced_by": "test"})}}
        self._write(self.root / "sites.json", s)
        return version

    def approve_valid_area(self, site: str, version: str, approved_by: str, quote: str) -> None:
        s = self._sites()
        v = s["areas"][site]["versions"][version]
        if v["approval"] is not None:
            raise StoreError("publish.store_failed", f"valid area {site}/{version} is already approved")
        v["approval"] = {"site": site, "version": version, "sha256": v["sha256"], "approved_by": approved_by,
                         "approved_at": _now(), "quote": quote, "recorded_by": approved_by}
        self._write(self.root / "sites.json", s)

    def activate_valid_area(self, site: str, version: str | None, by: str, reason: str) -> None:
        s = self._sites()
        area = s["areas"][site]
        if version is not None and version not in area["versions"]:
            raise StoreError("dm.unknown_version", f"site {site} has no valid-area version {version!r}")
        area["history"].append({"version": version, "at": _now(), "by": by, "reason": reason,
                                "previous": area["active"]})
        area["active"] = version
        self._write(self.root / "sites.json", s)


def _provenance_refs(value) -> set:
    out = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("provenance", "position_provenance", "tracklet_provenance") and isinstance(v, str):
                out.add(v)
            else:
                out |= _provenance_refs(v)
    elif isinstance(value, list):
        for v in value:
            out |= _provenance_refs(v)
    return out


# --------------------------------------------------------------------------- calibration files de2 reads
NOTE_KEY = "data_engine"  # the old engine's / de2's decision note inside a workspace calibration file


def cache_dir(data_root: Path | None = None) -> Path:
    """Where resolved calibration versions are copied (``<data root>/_dm_cache/calibrations``): keyed by sha256."""
    if data_root is None:  # read now (not at import): tests and trials point DE2_DATA_ROOT at a scratch root
        from .workspace import DATA_ROOT
        data_root = os.environ.get("DE2_DATA_ROOT") or DATA_ROOT
    return Path(data_root) / "_dm_cache" / "calibrations"


def _verified_copy(src: Path, sha256: str, target: Path, what: str) -> Path:
    """``target`` is data_management's file ``src`` with that sha256: kept when it already is, else copied and checked
    (StoreError ``dm.hash_mismatch`` when the stored file or the copy is not its sha256; nothing is left behind)."""
    if not (target.is_file() and _sha256(target) == sha256):
        if _sha256(src) != sha256:
            raise StoreError("dm.hash_mismatch", f"{what}: data_management's file is not its sha256")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        shutil.copyfile(src, tmp)
        if _sha256(tmp) != sha256:
            tmp.unlink(missing_ok=True)
            raise StoreError("dm.hash_mismatch", f"{what}: the copy is not its sha256")
        os.replace(tmp, target)
    return target


def materialize(store, dataset: str, version: str | None = None, data_root: Path | None = None,
                target_dir: Path | None = None) -> dict:
    """Resolve ``version`` (None: the dataset's active one) through data_management and copy its file into the local
    cache, verified by its sha256. Returns the descriptor a recording keeps in source.json: {version, sha256, dataset,
    path (the cached copy), base_version, cameras_overridden, active_at_resolve}."""
    c = store.calibration_file(dataset, version)
    target = (Path(target_dir) if target_dir is not None else cache_dir(data_root)) / f"{c['sha256']}.json"
    _verified_copy(Path(c["path"]), c["sha256"], target, c["version"])
    return {"version": c["version"], "sha256": c["sha256"], "dataset": dataset_id(dataset), "path": str(target),
            "base_version": c.get("base_version"), "cameras_overridden": list(c.get("cameras_overridden") or []),
            "resolved_at": _now()}


def calibration_file(desc: dict, store=None, data_root: Path | None = None) -> Path:
    """The local file of a source.json calibration descriptor, its bytes verified against the descriptor's sha256
    (StoreError ``dm.hash_mismatch`` otherwise). A version whose cached copy is missing is materialized again through
    ``store`` (the configured reader when None); a candidate / legacy descriptor (no version) is its own file."""
    if not desc:
        raise FileNotFoundError("the recording names no calibration")
    path = Path(desc["path"]) if desc.get("path") else None
    if path is not None and path.is_file():
        if _sha256(path) != desc.get("sha256"):
            raise StoreError("dm.hash_mismatch", f"{path.name}: not the recording's calibration "
                                                 f"{str(desc.get('sha256'))[:12]}")
        return path
    if not desc.get("version"):
        raise FileNotFoundError(str(path))
    # fetched again into the folder the recording's copy was in (else the data root's cache)
    got = materialize(store if store is not None else reader(), desc.get("dataset") or "", desc["version"], data_root,
                      target_dir=path.parent if path is not None and data_root is None else None)
    if got["sha256"] != desc.get("sha256"):
        raise StoreError("dm.hash_mismatch", f"{desc['version']}: data_management has {got['sha256'][:12]}, the "
                                             f"recording names {str(desc.get('sha256'))[:12]}")
    return Path(got["path"])


def content_without_note(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop(NOTE_KEY, None)
    return data


def match_version(store, dataset: str, path: Path) -> dict | None:
    """The registered version a calibration FILE is: {version, sha256 (the version's), match: "sha256" | "content",
    file_sha256}. ``sha256``: the file's bytes are the version; ``content``: the file is the version plus de2's / the old
    engine's decision note (its JSON without ``data_engine`` equals the version's JSON). None: no registered version."""
    sha = _sha256(Path(path))
    v = store.find_version(sha)
    if v:
        return {"version": v, "sha256": sha, "match": "sha256", "file_sha256": sha}
    mine = content_without_note(path)
    for row in store.calibration_versions(dataset):
        try:
            other = store.calibration_file(dataset, row["version"])
        except StoreError:  # a version fitted for another dataset
            continue
        if json.loads(Path(other["path"]).read_text(encoding="utf-8")) == mine:
            return {"version": row["version"], "sha256": row["sha256"], "match": "content", "file_sha256": sha}
    return None


# --------------------------------------------------------------------------- valid-area files de2 reads
def enforces(area: dict | None) -> bool:
    """May anything be discarded, masked or excluded by this area (an ``enforced_valid_area`` answer or its
    descriptor)? Only an APPROVED version, with the calibration of the positions in the area's world frame
    (``frame_check.result == "same"``). A draft, the unbounded area and a calibration in a different or unknown frame
    enforce nothing. The one place this is decided."""
    return bool(area and not area.get("unbounded") and area.get("enforceable") and area.get("status") == "approved"
                and area.get("version") and (area.get("frame_check") or {}).get("result") == "same")


VALID_AREA_WORKER = Path(__file__).resolve().parent / "valid_area_worker.py"
VALID_AREA_GEOMETRY_MIN = (1, 2, 0)  # outside_possible, the exit crossing, the aperture test, fields of view


def _check_geometry(version: str) -> None:
    try:
        got = tuple(int(x) for x in version.split(".")[:3])
    except ValueError:
        got = (0,)
    if got < VALID_AREA_GEOMETRY_MIN:
        raise StoreError("dm.unreachable", f"data_management's valid-area geometry is {version}; de2 needs "
                                           f"{'.'.join(map(str, VALID_AREA_GEOMETRY_MIN))} or later")


def valid_area_cache_dir(data_root: Path | None = None) -> Path:
    """Where resolved valid-area versions are copied (``<data root>/_dm_cache/valid_areas``): keyed by sha256."""
    return cache_dir(data_root).parent / "valid_areas"


def materialize_valid_area(area: dict, data_root: Path | None = None, target_dir: Path | None = None) -> dict:
    """The descriptor a consumer keeps of an area data_management resolved (``store.valid_area`` /
    ``enforced_valid_area``): the answer itself with ``path`` = a local copy of the version's document, verified by its
    sha256, and ``resolved_at``. The unbounded area has no file (``path`` None): recorded as it is, with its reason."""
    target = None
    if not area.get("unbounded"):
        target = (Path(target_dir) if target_dir is not None else valid_area_cache_dir(data_root)) / \
            f"{area['sha256']}.json"
        _verified_copy(Path(area["path"]), area["sha256"], target, f"valid area {area['site']}/{area['version']}")
    return {**area, "path": None if target is None else str(target), "resolved_at": _now()}


def valid_area_file(desc: dict, store=None, data_root: Path | None = None) -> Path | None:
    """The local document of a valid-area descriptor, its bytes verified against the descriptor's sha256 (StoreError
    ``dm.hash_mismatch`` otherwise); None for the unbounded area. A missing copy is fetched again through ``store``
    (the configured reader when None) BY VERSION and checked against the recorded sha256; with data_management
    unreachable an existing verified copy is still returned and a missing one is ``dm.unreachable``."""
    if not desc or desc.get("unbounded"):
        return None
    path = Path(desc["path"]) if desc.get("path") else None
    what = f"valid area {desc.get('site')}/{desc.get('version')}"
    if path is not None and path.is_file():
        if _sha256(path) != desc.get("sha256"):
            raise StoreError("dm.hash_mismatch", f"{what}: {path.name} is not {str(desc.get('sha256'))[:12]}")
        return path
    got = (store if store is not None else reader()).valid_area(desc.get("dataset") or "", desc["version"])
    if got["sha256"] != desc.get("sha256"):
        raise StoreError("dm.hash_mismatch", f"{what}: data_management has {str(got['sha256'])[:12]}, the descriptor "
                                             f"names {str(desc.get('sha256'))[:12]}")
    again = materialize_valid_area(got, data_root, target_dir=path.parent if path is not None and data_root is None
                                   else None)
    return Path(again["path"])


if __name__ == "__main__":  # pragma: no cover
    sys.exit("library module")
