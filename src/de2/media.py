"""The media store of a data root: ``<data root>/_media/``. One copy of what is computed from immutable media
(detections + videos + model weights), shared by every recording of the data root that is built on the same media.

The owner's rule: project state and caches are per recording; the immutable underlying media is never duplicated.
A recording keeps its state, its plan and its done-markers; the large results live here once and each recording
REFERENCES them (``cache/reid/model.json`` ``media``, ``cache/appearance/dense/manifest.json`` ``media``, and
``source.json`` ``media``, which backups carry). Nothing is copied into a recording and nothing is hard-linked:
``embed.run`` reopens a recording's own ``<model>.vec.npy`` with ``r+``/``w+``, which through a link would write
into every recording.

Entries (docs/REDESIGN.md 2.3 has the states-and-transitions tables):

=================  ================================================================  =================================
kind               path under ``_media/``                                            key = everything it is made from
=================  ================================================================  =================================
re-id crops        ``reid_crops/<store id>/<crops id>/c<rows>/``                     detections (gdk), cut recipe, the
                                                                                     other people of the frame
training sample    ``reid_samples/<sample id>.npz``                                  gdks, classes, instants, negatives
re-id model        ``reid_models/<train id>/{model.pt,model.json,done.json}``        sample id, crops id, base weights,
                                                                                     recipe, steps, seed
vectors            ``vectors/<store id>/<weights sha>/<rows id>/{key,vec,ok,why,     the plan's gdks, model weights,
                   r<k>,r<k>.basis}.npy + done.json``                                cut recipe (+ the other people for
                                                                                     the recording model), rank copy
=================  ================================================================  =================================

* **store id**: sha256 over a detection store's shard bytes (first 20 hex), computed once per recording and store
  and remembered in ``cache/media/store_ids.json`` against the store's sizes and modification times.
* **gdk** ("global detection key"): generation, camera, frame, row of a detection in its store, as one int64. Two
  recordings on the same store give the same detection the same gdk whatever their det ids are. Detections of the
  recording's own recovered store (``store`` 1) have no gdk: nothing about them is shared.
* A key also names the stores' ids of the generations its rows come from, so a gdk is never read against another
  store.
* **Write once.** An entry is written under a temp name beside its place and renamed only if the place is free
  (``put_dir`` / ``put_file``); it is never overwritten and nothing here deletes an entry (the sweep is a later
  step). Files are given the read-only attribute, so a write in place fails loudly. Two writers of one key write
  the same content: one wins, the other drops its temp copy and uses the winner's.
* Keys hold no absolute path and no recording name, so the native workstation and the container (which sees the data
  root through its bind mount) compute the same keys. Code that is hashed into a key is hashed with its line ends
  normalised, for the same reason.

This module is outside ``grouping/`` and is not fingerprinted; nothing here changes a stage fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
import uuid
from pathlib import Path

import numpy as np

ROOT_NAME = "_media"
VERSION = 1  # of the layout and of how keys are made: a change makes new keys, never reinterprets old entries


def root(ws) -> Path:
    """The media store of the data root this workspace is in."""
    return Path(ws.root).parent / ROOT_NAME


def rel(ws, path: Path) -> str:
    """A reference as recordings store it: relative to the media root, forward slashes."""
    return Path(path).relative_to(root(ws)).as_posix()


def resolve(ws, reference: str) -> Path:
    return root(ws) / reference


# --------------------------------------------------------------------------- write once
def _readonly(path: Path) -> None:
    for p in ([path] if path.is_file() else [x for x in path.rglob("*") if x.is_file()]):
        try:
            os.chmod(p, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        except OSError:  # a mount that has no such attribute: the write-once rule still holds in code
            pass


def _remove(path: Path) -> None:
    """Remove a TEMP file or directory of ours (never an entry): read-only files included."""
    def retry(fn, p, _exc):
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        fn(p)

    if path.is_dir():
        shutil.rmtree(path, onerror=retry)
    elif path.exists():
        try:
            path.unlink()
        except PermissionError:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            path.unlink()


def _temp(final: Path) -> Path:
    return final.parent / f"tmp-{final.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def put_dir(final: Path, fill, rescue=None) -> bool:
    """Create the entry directory ``final`` if it is absent: ``fill(tmp)`` writes it under a temp name beside it,
    then it is renamed into place. False (and the temp copy removed) when the entry already existed or another writer
    got there first. Never replaces an entry. ``rescue(tmp)``: called before the temp copy is removed because the
    rename FAILED (not because the entry exists) - a caller that moved a recording's only copy of a file into the
    temp directory takes it back there."""
    final = Path(final)
    if final.is_dir():
        return False
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp(final)
    tmp.mkdir()
    filled = False
    try:
        fill(tmp)
        filled = True
        _readonly(tmp)
        for attempt in range(8):
            try:
                os.rename(tmp, final)  # fails when final exists (Windows: always; POSIX: a non-empty directory)
                return True
            except OSError:
                if final.is_dir():  # another writer got there first: the same key, the same content
                    _remove(tmp)
                    return False
                if attempt == 7:
                    raise
                time.sleep(0.25)  # Windows: a scanner or indexer briefly holds a new file
        return False  # not reached
    except BaseException:
        if filled and rescue is not None and tmp.is_dir():
            for p in tmp.rglob("*"):
                if p.is_file():
                    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            rescue(tmp)
        _remove(tmp)
        raise


def put_file(final: Path, write) -> bool:
    """As ``put_dir`` for one file: ``write(tmp_path)``; linked into place only if the name is free."""
    final = Path(final)
    if final.is_file():
        return False
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp(final)
    try:
        write(tmp)
        _readonly(tmp)
        try:
            os.link(tmp, final)  # create-if-absent on every platform; the temp name is removed below
            created = True
        except FileExistsError:
            created = False
        except OSError:  # a mount without links: rename, which on Windows fails if the name is taken
            try:
                os.rename(tmp, final)
                return True
            except OSError:
                if not final.is_file():
                    raise
                created = False
        return created
    finally:
        _remove(tmp)


def move_in(src: Path, dst: Path) -> None:
    """Move a recording's own file into a temp entry directory (a rename on one volume, else a copy)."""
    try:
        os.replace(src, dst)
    except OSError:
        shutil.copyfile(src, dst)
        os.unlink(src)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:20]


def code_id(paths) -> str:
    """sha256 of source files with their line ends normalised (a Windows checkout and the container's agree)."""
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).name.encode())
        h.update(Path(p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:20]


# --------------------------------------------------------------------------- store ids
def _store_signature(store: Path) -> tuple[list, str]:
    files = sorted(p for p in Path(store).rglob("*") if p.is_file())
    sig = [[p.relative_to(store).as_posix(), p.stat().st_size, p.stat().st_mtime_ns] for p in files]
    return files, digest(sig)


def store_ids(ws) -> dict[int, str]:
    """{generation: store id} of the recording's shared detection stores. The id is a sha256 over every shard's
    relative name and bytes; it is remembered in ``cache/media/store_ids.json`` while the store's sizes and
    modification times are unchanged (a store is immutable: the pipeline's detect fingerprint checks the same)."""
    from .detstore import stores

    memo_path = Path(ws.cache) / "media" / "store_ids.json"
    try:
        memo = json.loads(memo_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        memo = {}
    out, changed = {}, False
    for g, directory in sorted(stores(ws).items()):
        files, sig = _store_signature(Path(directory))
        if not files:
            raise FileNotFoundError(f"media.store_missing: detection store of generation {g} has no files: {directory}")
        held = memo.get(str(g))
        if not held or held.get("signature") != sig:
            h = hashlib.sha256()
            for p in files:
                h.update(p.relative_to(directory).as_posix().encode())
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        h.update(block)
            held = memo[str(g)] = {"id": h.hexdigest()[:20], "signature": sig, "files": len(files)}
            changed = True
        out[int(g)] = held["id"]
    if changed:
        memo_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = memo_path.with_name(f"{memo_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(memo, indent=1), encoding="utf-8")
        os.replace(tmp, memo_path)
    return out


# --------------------------------------------------------------------------- keys of a recording
def gdk(cols: dict, dets) -> np.ndarray:
    """int64 per det: generation (5 bits), camera (8), frame (26), row in the frame (24). A detection of the
    recording's own recovered store (``store`` 1) has no media key: it gets ``-(det + 1)``, which never names a
    shared observation (no crop is cut and no vector is planned for such a detection)."""
    d = np.asarray(dets, np.int64)
    gen = np.asarray(cols["gen"])[d].astype(np.int64) if "gen" in cols else np.zeros(len(d), np.int64)
    key = (gen << 58 | np.asarray(cols["cam"])[d].astype(np.int64) << 50
           | np.asarray(cols["frame"])[d].astype(np.int64) << 24 | np.asarray(cols["idx"])[d].astype(np.int64))
    if "store" in cols:
        key = np.where(np.asarray(cols["store"])[d] != 0, -(d + 1), key)
    return key


class Keys:
    """The media keys of one recording as its table is NOW (read once: ``arrays/det.npz``, ``arrays/flags.npy``,
    the stores). Everything a shared entry is computed from goes through here, so two recordings agree on a key
    exactly when they agree on the inputs."""

    def __init__(self, ws, cols: dict | None = None, flags: np.ndarray | None = None):
        from . import embed
        from .state import BAD_POSE, RETIRED

        self.ws = ws
        if cols is None or flags is None:
            cols, _, flags = embed.read_table(ws)
        n = len(cols["cam"])
        self.cols = {**cols, "gen": cols.get("gen", np.zeros(n, np.int16)), "store": cols.get("store", np.zeros(n, np.int8))}
        self.flags = np.asarray(flags)
        self.stores = store_ids(ws)
        self.base = self.stores[0]
        self._bad, self._retired = BAD_POSE, RETIRED
        self._context = None

    def gdk(self, dets) -> np.ndarray:
        return gdk(self.cols, dets)

    def shared(self, dets) -> np.ndarray:
        return np.asarray(self.cols["store"])[np.asarray(dets, np.int64)] == 0

    def _stores_of(self, dets) -> dict:
        gens = np.unique(np.asarray(self.cols["gen"])[np.asarray(dets, np.int64)]).tolist() if len(dets) else [0]
        return {str(int(g)): self.stores[int(g)] for g in gens}

    def videos(self) -> str:
        """What identifies the videos behind the store, without a path: per camera its name, frame count and the
        file names and frame ranges of its parts. (A content id of a video is data_management's to give; until it
        does, the store id - detections computed from those very frames - carries the identity.)"""
        from . import embed
        ds = embed._dataset(self.ws)
        return digest({name: [int(c.frame_count), [[str(p.path).replace("\\", "/").rsplit("/", 1)[-1], int(p.trim),
                                                     int(p.count)] for p in c.parts]]
                       for name, c in sorted(ds.cameras.items())})

    def context(self) -> str:
        """The other people of every frame, as a crop sees them (``embed.prepare_context``): every live detection
        of the shared stores with its store, (camera, frame, row), ``kept`` and bad-pose flag, and the depth order's
        source for imported recordings. A recording model's crop blanks the other kept people of its frame, so this
        is part of what such a crop (and its vector) is computed from."""
        if self._context is None:
            c = self.cols
            live = np.flatnonzero((np.asarray(c["store"]) == 0) & ((self.flags & self._retired) == 0))
            live = live[np.lexsort((c["idx"][live], c["frame"][live], c["cam"][live]))]
            h = hashlib.sha256()
            h.update(json.dumps(self._stores_of(live), sort_keys=True).encode())
            h.update(np.ascontiguousarray(self.gdk(live)).tobytes())
            kept = np.asarray(c["kept"])[live].astype(bool) if "kept" in c else np.ones(len(live), bool)
            h.update(np.ascontiguousarray(kept).tobytes())
            h.update(np.ascontiguousarray((self.flags[live] & self._bad) != 0).tobytes())
            src = self.ws.source()
            t3 = Path(self.ws.imported) / "tracks3d.npz"
            if not t3.is_file():
                t3 = Path(((src.get("round") or {}).get("files") or {}).get("tracks3d.npz", {}).get("path", "") or "-")
            if t3.is_file() and src.get("calibration"):  # embed._depths: who is in front
                h.update(sha256_file(t3).encode())
                h.update(str((src.get("calibration") or {}).get("sha256") or (src.get("calibration") or {}).get("path")).encode())
            self._context = h.hexdigest()[:20]
        return self._context

    def rows(self, dets) -> str:
        """Digest of an ordered row set (a plan, a sample): the stores of its generations and each row's gdk."""
        h = hashlib.sha256()
        h.update(json.dumps(self._stores_of(dets), sort_keys=True).encode())
        h.update(np.ascontiguousarray(self.gdk(dets)).tobytes())
        return h.hexdigest()[:20]


def cut_recipe() -> str:
    """The crop cut: the old engine's region and context code, the input size, and ``embed.CUT_VERSION`` (raised by
    hand when ``embed.prepare_context``, ``_cutter`` or ``generic_crop`` change what a crop is)."""
    import data_engine.reid_finetune as rf

    from . import embed
    base = Path(rf.__file__).parent
    return digest({"code": code_id([base / "regions.py", base / "context.py", base / "dense.py"]),
                   "input_hw": list(embed.INPUT_HW), "cut_version": embed.CUT_VERSION, "media": VERSION})


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json_file(path: Path, value) -> None:
    Path(path).write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")


def references(ws) -> dict:
    """What this recording uses from the store, read from its own records (the model's ``model.json`` and the dense
    manifest). ``stages.run_reid`` copies it into ``source.json`` (``media``), which backups hold: the later sweep
    keeps every entry a recording or a backup names."""
    out: dict = {}
    model = read_json(Path(ws.cache) / "reid" / "model.json") or {}
    if model.get("media"):
        out["reid_model"] = model["media"]
        for k in ("sample", "crops"):
            if (model.get("media_inputs") or {}).get(k):
                out[f"reid_{k}"] = model["media_inputs"][k]
    dense = (read_json(Path(ws.cache) / "appearance" / "dense" / "manifest.json") or {}).get("media") or {}
    if dense:
        out["vectors"] = {m: v["entry"] for m, v in sorted(dense.items())}
    return out


# --------------------------------------------------------------------------- adopting a recording built before the store
def _size(paths) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())


def adopt(ws, apply: bool = False, log=print) -> dict:
    """``python -m de2 media-adopt DATASET [--apply]``: move what a recording built before the store keeps of its
    own (re-id model, vectors and ranking copies, training crops) into the store under its keys and reference it;
    delete its re-id checkpoints. Nothing is recomputed and no GPU is used. Dry run unless ``apply``.

    A key says what an entry was computed from, and a recording's table may have changed since (a person's bad-pose
    flag changes the other people a crop blanks). So an entry is CREATED from a recording's files only when the
    recording is as it was when they were made: no human statement, and its embed plan made again today equals the
    saved one (``pristine``). Otherwise its files are only REPLACED by a reference to an entry that already holds
    the same rows and the same bytes (sha256): a labeled copy of the same media gives up its duplicate, and what
    is its own stays its own. Returns what was (or would be) done, with bytes.

    On a recording the server has open this runs inside the container, like every write to a recording
    (docs/operations.md); files a reader has mapped are left and reported."""
    from . import embed, reid_train
    from .detstore import content_key
    from .pipeline.core import Pipeline

    report: dict = {"dataset": ws.dataset, "apply": bool(apply), "actions": [], "freed_bytes": 0, "kept": []}
    keys = Keys(ws)
    out = embed.default_out(ws)
    manifest = embed.read_manifest(out) or {}
    p = embed.load_plan(out)
    statements = Pipeline(ws.dataset, Path(ws.root).parent).human_statements()
    plan_same = False
    if p is not None:
        now = embed.plan(ws)
        plan_same = bool(now["n_det"] == p["n_det"] and np.array_equal(now["det"], p["det"])
                         and np.array_equal(now["key"], p["key"]))
    pristine = statements == 0 and plan_same
    report["pristine"] = {"human_statements": int(statements), "plan_unchanged": plan_same, "is": pristine}

    def act(kind: str, what: str, freed: int, do) -> None:
        report["actions"].append({"kind": kind, "what": what, "freed_bytes": int(freed)})
        report["freed_bytes"] += int(freed)
        log(f"media-adopt {ws.dataset}: {kind}: {what} ({freed / 1e6:.1f} MB freed)" + ("" if apply else " [dry run]"))
        if apply:
            do()

    def keep(what: str, why: str) -> None:
        report["kept"].append({"what": what, "why": why})
        log(f"media-adopt {ws.dataset}: kept {what}: {why}")

    # ---- vectors
    for m in sorted(manifest.get("models") or {}):
        if (manifest.get("media") or {}).get(m):
            left = [x for x in [out / f"{m}.vec.npy", *out.glob(f"{m}.r*.npy")] if x.is_file()]
            if left:  # referenced earlier while a reader still had the recording's own files mapped

                def drop_left(left=left):
                    for x in left:
                        try:
                            x.unlink()
                        except OSError as exc:
                            log(f"media-adopt {ws.dataset}: {x.name} is still in use ({exc})")
                act("delete", f"{m} vectors' old files (the store's entry is referenced)", _size(left), drop_left)
            continue
        local = out / f"{m}.vec.npy"
        red = (manifest.get("reduced") or {}).get(m)
        if p is None or not local.is_file() or not (manifest.get("complete") or {}).get(m) or not red:
            keep(f"{m} vectors", "the pass is not complete here")
            continue
        if not embed.plan_is_current(keys.cols, p):
            keep(f"{m} vectors", "detections of the plan were replaced since")
            continue
        identity = manifest["models"][m]
        files = [local, out / red["file"], out / f"{m}.r{red['dim']}.basis.npy"]
        _, ok = embed.done_mask(out, p, m)
        local_sha = sha256_file(local)
        gdks = keys.gdk(p["det"])

        def same(entry: Path) -> bool:
            info = read_json(entry / "done.json") or {}
            return bool((info.get("sha256") or {}).get("vec.npy") == local_sha
                        and np.array_equal(np.load(entry / "key.npy"), gdks) and np.array_equal(np.load(entry / "ok.npy"), ok))

        entry = embed.vector_entry(ws, keys, p, m, identity)
        found = entry if (entry / "done.json").is_file() and same(entry) else next(
            (e for e in sorted(entry.parent.glob("*")) if (e / "done.json").is_file() and same(e)), None) \
            if entry.parent.is_dir() else None
        if found is not None:
            act("reference", f"{m} vectors = {rel(ws, found)} (same rows, same bytes)", _size(files),
                lambda found=found, m=m, identity=identity: embed.use_vectors(ws, out, p, m, found, identity, True, log))
        elif (entry / "done.json").is_file():
            keep(f"{m} vectors", f"the store's entry {rel(ws, entry)} holds other bytes (equivalent vectors of "
                                 f"another run); delete the recording's copy by hand to use the entry")
        elif pristine:
            def publish(m=m, entry=entry):
                mf = embed.read_manifest(out) or {}
                mf.setdefault("media_key", {})[m] = rel(ws, entry)
                embed._write_json(out / "manifest.json", mf)
                embed.publish_vectors(ws, out, p, m, log)
            act("move", f"{m} vectors -> {rel(ws, entry)}", 0, publish)
        else:
            keep(f"{m} vectors", "the recording changed since they were made and the store holds no identical copy")

    # ---- the model, its sample, its checkpoints
    d = reid_train.reid_dir(ws)
    info = read_json(d / "model.json") or {}
    sample = reid_train.load_sample(d / "sample.npz")
    if (d / "model.pt").is_file() and not info.get("media") and sample is not None:
        if info.get("recipe") is not None and json.loads(json.dumps(info["recipe"], default=str)) != \
                json.loads(json.dumps(reid_train.recipe(), default=str)):
            keep("re-id model", "it was trained with another recipe than today's")
        else:
            ident = reid_train.media_identity(ws, sample, keys, epochs=info.get("epochs"), seed=int(info.get("seed", 0)),
                                              base={"base": info.get("base"), "base_weights_sha256": info["base_weights_sha256"]})
            entry = Path(ident["entry"])
            held = read_json(entry / "model.json") or {}
            cands = [entry] if held.get("weights_sha256") == info.get("weights_sha256") else [
                e for e in sorted((root(ws) / "reid_models").glob("*"))
                if (read_json(e / "model.json") or {}).get("weights_sha256") == info.get("weights_sha256")
                and (e / "done.json").is_file()] if (root(ws) / "reid_models").is_dir() else []
            if cands:
                made_from = (read_json(cands[0] / "model.json") or {}).get("inputs") or {}  # what IT was made from
                use = {**ident, **{k: made_from[k] for k in ("sample", "crops") if made_from.get(k)},
                       "entry": cands[0], "model": rel(ws, cands[0])}
                act("reference", f"re-id model = {use['model']} (same weights sha256)",
                    _size([d / "model.pt"]) + _size((d / "train").rglob("*")),
                    lambda use=use: reid_train.use_model(ws, use, reused=True, log=log))
            elif (entry / "done.json").is_file():
                keep("re-id model", f"the store's entry {ident['model']} holds other weights")
            elif pristine:
                def publish_model(ident=ident):
                    reid_train.publish_sample(ws, sample, ident, keys)
                    reid_train.publish_model(ws, ident, log)
                act("move", f"re-id model -> {ident['model']}; checkpoints deleted", _size((d / "train").rglob("*")),
                    publish_model)
            else:
                keep("re-id model", "the recording changed since it was trained and the store holds no identical copy")
    elif (d / "train").is_dir() and reid_train.model_file(ws) is not None:
        import shutil
        act("delete", "re-id checkpoints (the model is made; they only serve a resume)", _size((d / "train").rglob("*")),
            lambda: shutil.rmtree(d / "train", ignore_errors=True))

    # ---- training crops (the recording's old cache: chunks keyed by its det ids)
    old = d / "crops"
    if old.is_dir():
        cache = reid_train.crop_cache(ws, keys)
        base_dir = cache.dir.parent
        for c in sorted(x for x in old.glob("c*") if (x / "done.json").is_file()):
            dets, ck = np.load(c / "det.npy"), np.load(c / "key.npy")
            if not (len(dets) == 0 or (dets.max() < len(keys.cols["cam"]) and (content_key(keys.cols, dets) == ck).all())):
                keep(f"crops {c.name}", "detections were replaced since they were cut")
                continue
            g = keys.gdk(dets)
            name = "c" + hashlib.sha256(g.tobytes() + g.tobytes()).hexdigest()[:16]
            images_sha = sha256_file(c / "images.npy")
            twin = next((e for e in sorted(base_dir.glob(f"*/{name}")) if (e / "done.json").is_file()
                         and sha256_file(e / "images.npy") == images_sha), None) if base_dir.is_dir() else None

            def drop(c=c):
                _remove(c)

            if twin is not None:
                act("reference", f"crops {c.name} = {rel(ws, twin)} (same rows, same bytes)", _size(c.glob("*")), drop)
            elif pristine:
                def move(c=c, g=g):
                    cache.add(g, g, np.load(c / "images.npy", mmap_mode="r"), np.load(c / "others.npy", mmap_mode="r"),
                              np.load(c / "valid.npy"))
                    _remove(c)
                act("move", f"crops {c.name} -> {rel(ws, cache.dir)}/{name}", 0, move)
            else:
                keep(f"crops {c.name}", "the recording changed since they were cut and the store holds no identical copy")
        if apply and old.is_dir() and not any(old.iterdir()):
            old.rmdir()

    if apply:
        refs = references(ws)
        raw = json.loads(ws.source_json.read_text(encoding="utf-8"))  # as written (no path is re-mapped)
        if refs and raw.get("media") != refs:
            raw["media"] = refs
            tmp = ws.source_json.with_name(f"source.json.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            os.replace(tmp, ws.source_json)
        report["references"] = refs
    return report
