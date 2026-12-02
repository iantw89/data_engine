"""Derived state of one State: the ONE registry every cache lives in (docs/REDESIGN.md section 5a).

The State is the authority; everything computed from it is derived and lives here, in ``state.derived``, under one
discipline:

* **The epoch.** ``State.epoch()`` is an in-memory counter that moves wherever COMMITTED memory changes - every
  committed operation (an answer, an undo, a machine commit, a detection change, a bad_pose verdict like any other), every
  reload of memory (open, a failed operation's reload, ``rebuild``), a reset. Never an evidence id (a rolled-back
  attempt's ids are made again). An edit attempt that is rolled back (a preview, a refused commit) moves nothing: its
  memory is put back exactly (the epoch property test checks both directions).
* **What changed.** With each epoch the State records, in ONE place (``State._bump``), the identities whose content the
  commit changed, read from the commit's journal of memory changes (members, tracklets, detection flags and tracklet
  membership, edges, labels; old and new ids) - never from an operation's own outcome lists. A reload, a rebuild, a
  detection change or a reset records "everything". ``State.changed_since(epoch)`` -> a set, or None (everything / too
  old).
* **Readers.** Without the State's lock a reader sees the last COMMITTED arrays (``State.flags``, ``tracklet_of``,
  ``det``, ``n_det`` return committed copies swapped in at commit); under the lock it sees the State as it is (the
  attempt in progress when its own thread runs one: a check). So no reader on another thread ever sees an attempt.

Kinds of cache (every one bounded):

* ``content_cache(name, bound)`` - keyed by a CONTENT key (what the value is computed from, hashed: e.g. the usable
  detections of a group, their flags, the detection table's epoch); valid forever, inside an attempt too. LRU.
* ``identity_cache(name, bound)`` - entries keyed by an identity (or any key) and stamped with the epoch their
  computation began at, with the identities their value depends on (``deps``, default the key); an entry is valid while
  none of its deps is in ``changed_since(stamp)``; a custom ``still_valid(entry, changed)`` may accept more (it must be
  exact: proposers' candidate lists, see propose.links_cached). LRU.
* ``epoch_cache(name, bound)`` - valid only at the epoch it was computed at (wholesale invalidation).
* ``object(name, factory)`` - the per-State singletons (geometry, proposers' index, questions' engine, follow-ups,
  appearance tables); they keep their own content-keyed or epoch-checked state; ``close()`` closes them.

Epoch- and identity-stamped caches describe COMMITTED states only: inside an edit attempt (the attempt's own thread,
which holds the lock while memory is half-changed) they are neither read nor written - a computation there uses the
content-keyed caches or none. ``Registry.strict`` (tests) makes such an access raise ``AttemptAccess``.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

_MISSING = object()
NOTHING_CHANGED = object()  # IdentityCache.entry(still_valid=NOTHING_CHANGED): valid only while nothing changed at all


class AttemptAccess(RuntimeError):
    """An epoch- or identity-stamped cache was touched inside an edit attempt (Registry.strict)."""


@dataclass
class Entry:
    epoch: int
    value: object
    deps: frozenset = field(default_factory=frozenset)
    extra: object = None


class _Bounded:
    """An LRU dict bounded by entries, or by the total `weigh(value)` when given."""

    def __init__(self, reg: "Registry", name: str, bound: int, weigh=None):
        self.reg, self.name, self.bound, self.weigh = reg, name, int(bound), weigh
        self._d: OrderedDict = OrderedDict()
        self._w: dict = {}
        self.weight = 0
        self._gen = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._d)

    def clear(self) -> None:
        with self._lock:
            self._gen += 1
            self._d.clear()
            self._w.clear()
            self.weight = 0

    def _store(self, key, value) -> None:
        w = 1 if self.weigh is None else int(self.weigh(value.value if isinstance(value, Entry) else value))
        with self._lock:
            self._gen += 1
            self.weight -= self._w.pop(key, 0)
            self._d[key] = value
            self._d.move_to_end(key)
            self._w[key] = w
            self.weight += w
            while self._d and self.weight > self.bound and len(self._d) > 1:
                k, _ = self._d.popitem(last=False)
                self.weight -= self._w.pop(k, 0)

    def _peek(self, key):
        with self._lock:
            v = self._d.get(key, _MISSING)
            if v is not _MISSING:
                self._d.move_to_end(key)
            return v

    def keys(self) -> list:
        with self._lock:
            return list(self._d)


class ContentCache(_Bounded):
    """Values keyed by their content key: valid forever (a different content has a different key)."""

    def get(self, key, default=None):
        v = self._peek(key)
        return default if v is _MISSING else v

    def put(self, key, value) -> None:
        self._store(key, value)


class EpochCache(_Bounded):
    """Values valid only at the epoch their computation began at."""

    def get(self, key, default=None):
        if not self.reg._usable(self.name):
            return default
        e = self._peek(key)
        if e is _MISSING or e.epoch != self.reg.st.epoch():
            return default
        return e.value

    def put(self, key, value, epoch: int) -> None:
        """Store a value computed from reads that began at `epoch` (kept only while that is still the epoch)."""
        if self.reg._usable(self.name) and epoch == self.reg.st.epoch():
            self._store(key, Entry(epoch, value))


class IdentityCache(_Bounded):
    """Values stamped with the epoch their computation began at and the identities they depend on."""

    def entry(self, key, still_valid=None):
        """The entry when still valid (re-stamped at the current epoch), else None. ``still_valid(entry, changed)``
        (when given) decides whenever anything changed since the stamp: return True only when the value is exactly
        what a computation now would give. ``still_valid=NOTHING_CHANGED``: valid only while no identity changed at
        all since the stamp.

        Without a rule the check is ``State.changed_any(deps, stamp)`` (the per-identity record of the same changes:
        O(deps), no union of the log built)."""
        if not self.reg._usable(self.name):
            return None
        e = self._peek(key)
        if e is _MISSING:
            return None
        st = self.reg.st
        now = st.epoch()
        if e.epoch == now:
            return e
        if still_valid is None:
            if st.changed_any(e.deps, e.epoch):
                return None
        elif still_valid is NOTHING_CHANGED:
            if not st.changed_nothing_since(e.epoch):
                return None
        else:
            changed = st.changed_since(e.epoch)
            if changed is None:
                return None
            if e.deps & changed:
                if not still_valid(e, changed):
                    return None
            elif changed and not still_valid(e, changed):
                return None
        fresh = Entry(now, e.value, e.deps, e.extra)
        with self._lock:
            if self._d.get(key) is e:
                self._d[key] = fresh
        return fresh

    @property
    def gen(self) -> int:
        """How many values were stored so far (a memo of something built from this cache's values keys by it)."""
        return self._gen

    def get(self, key, default=None, still_valid=None):
        e = self.entry(key, still_valid)
        return default if e is None else e.value

    def put(self, key, value, epoch: int, deps=None, extra=None) -> None:
        """Store a value computed from reads that began at `epoch`; deps: the identities it depends on (default
        {key})."""
        if not self.reg._usable(self.name):
            return
        d = frozenset(int(x) for x in (deps if deps is not None else (key,)) if x is not None)
        self._store(key, Entry(int(epoch), value, d, extra))

    def stale_entry(self, key):
        """The entry whatever its validity (its stamp says what changed since: a value brought up to date from it), or
        None."""
        if not self.reg._usable(self.name):
            return None
        e = self._peek(key)
        return None if e is _MISSING else e

    def stale_value(self, key, default=None):
        """The value whatever its validity (a page that must answer at once and says it is pending)."""
        if not self.reg._usable(self.name):
            return default
        e = self._peek(key)
        return default if e is _MISSING else e.value

    def items(self) -> list:
        with self._lock:
            return list(self._d.items())


class Registry:
    """The derived state of one State (``state.derived``)."""

    strict = False  # tests: an epoch- / identity-stamped cache touched inside an edit attempt raises AttemptAccess

    def __init__(self, st):
        self.st = st
        self._lock = threading.RLock()
        self._objects: dict = {}
        self._caches: dict = {}
        self._failed: dict = {}

    # ------------------------------------------------------------------ caches
    def _cache(self, cls, name, bound, weigh=None):
        with self._lock:
            c = self._caches.get(name)
            if c is None:
                c = self._caches[name] = cls(self, name, bound, weigh)
            elif not isinstance(c, cls):
                raise TypeError(f"cache {name!r} is a {type(c).__name__}")
            return c

    def content_cache(self, name: str, bound: int, weigh=None) -> ContentCache:
        return self._cache(ContentCache, name, bound, weigh)

    def epoch_cache(self, name: str, bound: int) -> EpochCache:
        return self._cache(EpochCache, name, bound)

    def identity_cache(self, name: str, bound: int, weigh=None) -> IdentityCache:
        return self._cache(IdentityCache, name, bound, weigh)

    def caches(self) -> dict:
        with self._lock:
            return dict(self._caches)

    def _usable(self, name: str) -> bool:
        if not self.st.in_attempt():
            return True
        if Registry.strict:
            raise AttemptAccess(f"cache {name!r} touched inside an edit attempt")
        return False

    # ------------------------------------------------------------------ per-State objects
    def object(self, name: str, factory):
        """The per-State object `name`, made by factory() on first use (a factory that raises is not remembered)."""
        with self._lock:
            o = self._objects.get(name, _MISSING)
        if o is not _MISSING:
            return o
        made = factory()
        with self._lock:
            o = self._objects.setdefault(name, made)
        if o is not made and hasattr(made, "close"):
            made.close()
        return o

    def peek(self, name: str, default=None):
        with self._lock:
            return self._objects.get(name, default)

    def put(self, name: str, obj) -> None:
        with self._lock:
            old = self._objects.get(name, _MISSING)
            self._objects[name] = obj
        if old is not _MISSING and old is not obj and hasattr(old, "close"):
            old.close()

    def drop(self, name: str) -> None:
        with self._lock:
            old = self._objects.pop(name, _MISSING)
            self._failed.pop(name, None)
        if old is not _MISSING and hasattr(old, "close"):
            old.close()

    def failed(self, name: str) -> bool:
        with self._lock:
            return bool(self._failed.get(name))

    def set_failed(self, name: str) -> None:
        with self._lock:
            self._failed[name] = True

    def reset(self, keep_caches: dict, keep_objects: dict) -> dict:
        """Empty every cache and drop (close) every per-State object EXCEPT those named in `keep_caches` /
        `keep_objects` (name or ``prefix.*`` -> why it does not depend on what changed). Deny by default: a cache or
        object added later is emptied unless it is listed. Cache handles stay valid (their contents go). Returns
        {cleared: [names], dropped: [names], kept: [names]} (de2.recalibrate: a calibration change)."""
        def listed(name, keep):
            return any(name == k or (k.endswith(".*") and name.startswith(k[:-1])) for k in keep)
        with self._lock:
            caches = dict(self._caches)
            objects = list(self._objects)
        out = {"cleared": [], "dropped": [], "kept": []}
        for name, c in sorted(caches.items()):
            if listed(name, keep_caches):
                out["kept"].append(name)
            else:
                c.clear()
                out["cleared"].append(name)
        for name in sorted(objects):
            if listed(name, keep_objects):
                out["kept"].append(name)
            else:
                self.drop(name)
                out["dropped"].append(name)
        return out

    def close(self) -> None:
        with self._lock:
            objs = list(self._objects.items())[::-1]
            self._objects.clear()
            self._caches.clear()
        for _name, o in objs:
            if hasattr(o, "close"):
                try:
                    o.close()
                except Exception:  # closing never fails the State's close
                    pass
