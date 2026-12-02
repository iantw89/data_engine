"""The ONE place de2 talks to data_management's label store and calibration store (docs/REDESIGN.md 17.6).

de2 never imports data_management (another interpreter, another repository that changes on its own schedule): every
operation runs in data_management's interpreter as a small script (``_OP``), exactly as ``publish.check_draft`` does.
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
``calibration_versions(dataset)`` -> [{version, sha256}], ``register_calibration(dataset, path, version, provenance)``,
``activate_calibration(dataset, version, by, reason)``.

The real-store guard: ``open_store(real_ok=False)`` refuses data_management's real label store unless ``real_ok`` (only
the confirmed publication passes it) and never while ``DE2_PUBLISH_FORBID_REAL`` is set (the test suite sets it); the
script itself refuses the real store unless told ``real_ok`` (a second guard on the far side). Publishing into the real
store additionally needs ``config.PUBLISH_REAL_STORE_CLEARED`` (data_management's builder confirms that the old readers
in the running containers read a store upgraded to the new format; until then it stays False).
"""
from __future__ import annotations

import hashlib
import json
import os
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


def real_label_root() -> Path:
    """data_management's real label store (FITCAM_LABELS_ROOT when set, else the repository's ``data/labels``)."""
    env = os.environ.get("FITCAM_LABELS_ROOT")
    if env:
        return Path(env).resolve()
    from data_engine.config import load_site
    return (load_site().repo("data_management") / "data" / "labels").resolve()


def is_real(root: Path | None) -> bool:
    if root is None:
        return True
    try:
        return Path(root).resolve() == real_label_root()
    except Exception:  # no site configuration: a path that cannot be compared is treated as real (refused in tests)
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
        return DMStore(None if root is None else Path(root), real=real, writable=not (real and not real_ok))
    raise ValueError(f"unknown store kind {kind!r}")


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
        # data_management 9492767: the named version, else the dataset's active one, else the site default
        try:
            r = C.get_calibration(args["dataset"], version=args.get("version"), **cal_kw)
        except C.CalibrationStoreError:
            r = None
        out(calibration=None if r is None else {"version": r.version, "sha256": r.sha256, "path": str(r.path),
                                                "source": r.source, "active": r.source in ("dataset", "default")})
    elif op == "calibration_versions":
        out(versions=[{"version": v["id"], "sha256": v["sha256"]} for v in C.list_versions(**cal_kw) if v.get("sha256")])
    elif op == "calibration_register":
        v = C.register_version(args["path"], args["version"], provenance=args["provenance"],
                               datasets=[args["dataset"]], **cal_kw)
        out(version=v["id"])
    elif op == "calibration_activate":
        C.activate(args["dataset"], args["version"], by=args["by"], reason=args["reason"], **cal_kw)
        out()
    else:
        raise ValueError("unknown op " + op)
except Exception as exc:
    print(json.dumps({"ok": False, "code": "publish.store_failed", "error": (type(exc).__name__ + ": " + str(exc))[:6000]}))
"""


class DMStore:
    WRITES = ("provenance", "publish", "delete", "calibration_register", "calibration_activate")

    def __init__(self, root: Path | None, real: bool, interpreter: Path | None = None,
                 calibration_root: Path | None = None, writable: bool = True):
        self.root, self.real, self.writable = root, real, writable
        self._python = interpreter
        self.calibration_root = calibration_root

    def _run(self, op: str, timeout: float = 1800.0, **args) -> dict:
        if op in self.WRITES and not self.writable:
            raise StoreError("publish.real_store", f"{op}: opened for reading")
        if self._python is None:
            from data_engine.config import load_site
            self._python = load_site().interpreter("data_management")
        payload = {"root": str(self.root) if self.root is not None else None,
                   "real_ok": self.real and (self.writable or op not in self.WRITES),
                   "cal_root": str(self.calibration_root) if self.calibration_root is not None else None, **args}
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        try:
            p = subprocess.run([str(self._python), "-c", _OP, op, json.dumps(payload)], capture_output=True,
                               text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            raise StoreError("publish.store_failed", f"{op} timed out") from None
        try:
            r = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise StoreError("publish.store_failed", (p.stderr or "")[-2000:]) from None
        if not r.get("ok"):
            raise StoreError(r.get("code") or "publish.store_failed", r.get("error", ""))
        return r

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

    def register_calibration(self, dataset: str, path: str, version: str, provenance: dict) -> str:
        return self._run("calibration_register", timeout=300, dataset=dataset, path=str(path), version=version,
                         provenance=provenance)["version"]

    def activate_calibration(self, dataset: str, version: str, by: str, reason: str) -> None:
        self._run("calibration_activate", timeout=120, dataset=dataset, version=version, by=by, reason=reason)


# --------------------------------------------------------------------------- the fake (tests, trials)
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FakeStore:
    """The interface in-process, under ``root``: ``sets/<name>.json`` + ``data/<name>/``, ``provenance/<name>.json``,
    ``calibrations.json``. ``fail_on`` (set names) makes publish_set fail there (tests of the rollback). Checks what
    the store checks that a draft could get wrong across sets: names unused, dependencies published, provenances
    registered (immutable), a tracklet in at most one identity."""

    real = False

    def __init__(self, root: Path, supported: bool = True):
        self.root = Path(root)
        self.supported = supported
        self.fail_on: set = set()
        for d in ("sets", "data", "provenance"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def _cal(self) -> dict:
        p = self.root / "calibrations.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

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

    def calibration(self, dataset: str, version: str | None = None) -> dict | None:
        c = self._cal().get(dataset) or {}
        v = version or c.get("active")
        if not v or v not in (c.get("versions") or {}):
            return None
        return {"version": v, "sha256": c["versions"][v]["sha256"], "active": v == c.get("active")}

    def calibration_versions(self, dataset: str) -> list[dict]:
        c = self._cal().get(dataset) or {}
        return [{"version": k, "sha256": v["sha256"]} for k, v in sorted((c.get("versions") or {}).items())]

    def register_calibration(self, dataset: str, path: str, version: str, provenance: dict) -> str:
        cal = self._cal()
        c = cal.setdefault(dataset, {"versions": {}, "active": None, "history": []})
        sha = _sha256(Path(path))
        have = c["versions"].get(version)
        if have is not None and have["sha256"] != sha:
            raise StoreError("publish.store_failed", f"calibration version {version} exists with other content")
        c["versions"][version] = {"sha256": sha, "provenance": provenance}
        self._write(self.root / "calibrations.json", cal)
        return version

    def activate_calibration(self, dataset: str, version: str, by: str, reason: str) -> None:
        cal = self._cal()
        c = cal[dataset]
        if version not in c["versions"]:
            raise StoreError("publish.store_failed", f"no calibration version {version}")
        c["active"] = version
        c["history"].append({"version": version, "by": by, "reason": reason, "at": _now()})
        self._write(self.root / "calibrations.json", cal)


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


if __name__ == "__main__":  # pragma: no cover
    sys.exit("library module")
