"""The discipline of derived state (docs/REDESIGN.md 5a), enforced:

1. differential: after random sequences of previews (kept and cancelled), commits, undos, undo previews, cuts, moves,
   single and range verdicts (bad_pose among them), "they are all", one person all the way, skips and machine attaches
   - with the questions' warm-up and refill and a reader thread running, and a forced interleaving of that reader with
   edit attempts - every cached read equals a fresh computation from a State loaded again from the stored files, and
   the in-memory State equals that reload (``cache_world.compare``). The long version on real copies:
   ``test_cache_fuzz_real.py`` (on demand).
2. the epoch: any change of the State's content moves the epoch, and every identity whose content changed is in
   ``changed_since`` - over the same random sequences and over the failure paths (a failing operation, a failing
   rollback, a failure after COMMIT); a rolled-back attempt leaves content and epoch as they were.
3. one registry: no module-level, class-level or instance container holding derived state exists outside
   ``state.derived`` except the content-keyed / immutable-input ones listed below, each with its reason.
4. every State check runs inside edit attempts with epoch- and identity-stamped caches made to raise (Registry.strict).
"""
from __future__ import annotations

import ast
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from cache_world import compare, content_hash, identity_signatures, make_world, random_edit
from de2 import done, edits, looks, propose, questions, suspects
from de2.derived import AttemptAccess, Registry
from de2.grouping import decide
from de2.state import EditError, NeedsChoice, State
from synthetic import fingerprint

USER = "ana"
SRC = Path(__file__).resolve().parents[1] / "src" / "de2"


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


def _step(st, rng, answers, mode=None):
    """One random operation through the public API; returns its name."""
    mode = rng.random() if mode is None else mode
    try:
        if mode < 0.08 and answers:
            a = answers[int(rng.integers(max(0, len(answers) - 6), len(answers)))]
            st.undo(a, USER)
            answers.remove(a)
            return "undo"
        if mode < 0.14 and answers:
            st.undo_preview(answers[-1], USER)
            return "undo_preview"
        if mode < 0.18:
            lone = [st.tracklets_of(r["id"])[0] for r in st.identities() if r["n_tracklets"] == 1 and r["n"] >= 5]
            if lone:
                propose.auto_attach(st, lone[:3], author="machine")
            return "auto_attach"
        if mode < 0.21:
            opts = questions.prompt_options(st, USER, scan=False)
            if opts:
                questions.prompt_skip(st, opts[0]["id"], USER)
            return "skip"
        acts, kind = random_edit(st, rng)
        if acts is None:
            return "none_" + kind
        if mode < 0.55:
            try:
                answers.append(st.commit(acts, USER, accept=True).answer)
                return "commit_" + kind
            except NeedsChoice:
                return "needs_choice"
        st.preview(acts, USER)
        if rng.random() < 0.3:  # a second preview right after (the owner's sequence)
            acts2, _ = random_edit(st, rng)
            if acts2:
                st.preview(acts2, USER)
        return "preview_" + kind
    except (EditError, KeyError):
        return "refused"


def _quiet(st, timeout=60):
    """Wait until the questions' background work is over and everything is known at the State's epoch."""
    eng = questions.Engine.of(st)
    end = time.time() + timeout
    while time.time() < end:
        t = eng._refill_thread
        if t is not None and t.is_alive():
            t.join(1)
            continue
        if getattr(eng, "_purity_running", False):
            time.sleep(0.01)
            continue
        if not eng._fresh():
            eng._refill()
            continue
        return
    raise AssertionError("background work did not finish")


# --------------------------------------------------------------------------- 1. differential
def test_every_cached_read_equals_a_fresh_computation_from_a_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(questions.Engine, "background", True)
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    suspects.install(st, suspects._vecs(st))
    questions.Engine.of(st).warm()
    rng = np.random.default_rng(11)
    pause, paused, stop = threading.Event(), threading.Event(), threading.Event()
    errors = []
    # the forced interleaving (the audit's e4): the reader pauses right after a tracklet read until an edit attempt
    # is half-done (a check inside it), then goes on with its lock-free reads while the attempt still holds the lock
    inside, release = threading.Event(), threading.Event()
    real_dets_of = State.dets_of

    def dets_of(self, tracklet):
        out = real_dets_of(self, tracklet)
        if threading.current_thread().name == "reader" and inside_wanted[0] and not inside.is_set():
            release.wait(2)
        return out

    inside_wanted = [False]

    def check(state, ta, tb):  # registered first: runs inside every attempt that merges
        if state is st and inside_wanted[0] and threading.current_thread() is threading.main_thread():
            release.set()
            time.sleep(0.01)  # the reader reads flags / positions now, without the lock
        return None

    monkeypatch.setattr(State, "dets_of", dets_of)
    State.checks.insert(0, check)

    def reader():
        rr = np.random.default_rng(99)
        while not stop.is_set():
            if pause.is_set():
                paused.set()
                time.sleep(0.005)
                continue
            paused.clear()
            try:
                ids = [r["id"] for r in st.identities()]
                i = int(rr.choice(ids))
                op = rr.random()
                if op < 0.3:
                    g.positions(i)
                elif op < 0.4:
                    g.summary(i)
                elif op < 0.5:
                    done.of_identity(st, i, wait=False)
                elif op < 0.6:
                    looks.mean_vector(st, i)
                elif op < 0.7:
                    lk = decide.looks_of(st)
                    lk.group("recording", st.tracklets_of(i))
                elif op < 0.8:
                    g.seen_apart(st.tracklets_of(i), st.tracklets_of(int(rr.choice(ids))))
                elif op < 0.9:
                    questions.Engine.of(st)._links_of(i, stale_ok=True)
                else:
                    propose.links_cached(st, i, limit=4)
            except KeyError:
                pass
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    th = threading.Thread(target=reader, name="reader", daemon=True)
    th.start()
    answers, ops = [], []
    try:
        for step in range(1, 61):
            inside_wanted[0] = step % 3 == 0
            release.clear()
            ops.append(_step(st, rng, answers))
            if step % 20 == 0:
                pause.set()
                assert paused.wait(10)
                _quiet(st)
                problems = compare(w)
                assert not problems, (step, problems[:10], ops)
                pause.clear()
    finally:
        stop.set()
        release.set()
        th.join(10)
        State.checks.remove(check)
    assert not errors, errors[:5]
    assert any(o.startswith("commit") for o in ops) and any(o.startswith("preview") for o in ops), ops


# --------------------------------------------------------------------------- 2. the epoch
def _assert_epoch_covers(st, h0, s0, e0, what):
    h1, s1 = content_hash(st), identity_signatures(st)
    if h1 != h0:
        assert st.epoch() > e0, f"{what}: the content changed and the epoch did not move"
    changed = {i for i in set(s0) | set(s1) if s0.get(i) != s1.get(i)}
    rec = st.changed_since(e0)
    if rec is not None:
        assert changed <= rec, f"{what}: identities changed without a record: {sorted(changed - rec)}"


def _reloaded_equal(st):
    fs = State(st.ws)
    try:
        assert fingerprint(st)["mem"] == fingerprint(fs)["mem"]
    finally:
        fs._conn.close()


def test_any_content_change_moves_the_epoch_and_names_what_changed(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st = w.state
    rng = np.random.default_rng(3)
    answers = []
    for step in range(80):
        h0, s0, e0 = content_hash(st), identity_signatures(st), st.epoch()
        what = _step(st, rng, answers)
        _assert_epoch_covers(st, h0, s0, e0, what)
        if what.startswith(("preview", "undo_preview")) or what in ("refused", "needs_choice"):
            assert content_hash(st) == h0, f"{what} left memory changed"
    # rebuild and reset: everything
    e0 = st.epoch()
    st.rebuild()
    assert st.epoch() > e0 and st.changed_since(e0) is None
    _reloaded_equal(st)


def test_the_failure_paths_move_the_epoch_and_leave_memory_as_stored(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st, dets = w.state, w.dets
    from de2 import state as state_mod

    class Boom(RuntimeError):
        pass

    # (a) an old-path operation failing after it changed memory (_run reloads)
    real_finish = State._finish_row

    def finish_then_fail(self, *a, **k):
        real_finish(self, *a, **k)
        raise Boom()

    h0, e0 = content_hash(st), st.epoch()
    monkeypatch.setattr(State, "_finish_row", finish_then_fail)
    with pytest.raises(Boom):
        st.add_machine_edges("x", [(dets["p2c3"][0], dets["p2c0"][0], 0.9)])
    monkeypatch.setattr(State, "_finish_row", real_finish)
    assert st.epoch() > e0 and st.changed_since(e0) is None and content_hash(st) == h0
    _reloaded_equal(st)

    # (b) a preview whose rollback fails (_abort reloads)
    real_restore = state_mod._Journal.restore

    def restore_fails(self, s):
        raise Boom()

    e0 = st.epoch()
    monkeypatch.setattr(state_mod._Journal, "restore", restore_fails)
    with pytest.raises(Boom):
        st.preview([{"action": "verdict", "dets": dets["p0c0"][:5], "verdict": "mixed"}], USER)
    monkeypatch.setattr(state_mod._Journal, "restore", real_restore)
    assert st.epoch() > e0 and st.changed_since(e0) is None
    _reloaded_equal(st)

    # (c) an answer whose array publish fails after COMMIT (memory reloaded from what is stored: the answer)
    real_publish = State._publish_arrays
    calls = []

    def publish_fails(self, staged):
        if staged and not calls:
            calls.append(1)
            raise Boom()
        return real_publish(self, staged)

    e0 = st.epoch()
    monkeypatch.setattr(State, "_publish_arrays", publish_fails)
    with pytest.raises(Boom):
        st.commit([{"action": "verdict", "dets": dets["p0c1"][:5], "verdict": "not_object"}], USER)
    monkeypatch.setattr(State, "_publish_arrays", real_publish)
    assert calls and st.epoch() > e0 and st.changed_since(e0) is None
    assert int(st.flags[dets["p0c1"][0]]) != 0  # committed: the reload has it
    _reloaded_equal(st)

    # a reset moves it too
    e0 = st.epoch()
    st.notify_reset("test")
    assert st.epoch() > e0 and st.changed_since(e0) is None


def test_readers_without_the_lock_see_committed_arrays_only(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st, dets = w.state, w.dets
    seen = {}

    def check(state, ta, tb):  # inside the attempt (its thread holds the lock): another thread reads
        def other():
            seen["flags"] = int(st.flags[dets["p0c0"][0]])
            seen["tl"] = int(st.tracklet_of[dets["p0c0"][20]])
        t = threading.Thread(target=other)
        t.start()
        t.join()
        seen["inside"] = int(st.flags[dets["p0c0"][0]])
        return None

    State.checks.insert(0, check)
    try:
        nt = st.next_tracklet_id()
        st.preview([{"action": "verdict", "dets": dets["p0c0"][:3], "verdict": "mixed"},
                    {"action": "cut", "tracklet": w.tracklets["p0c0"], "at": [dets["p0c0"][20]]},
                    {"action": "belong", "a": {"tracklets": [nt], "seen": [dets["p0c0"][20]]},
                     "b": {"tracklets": [w.tracklets["p1c0"]], "seen": [dets["p1c0"][0]]}}], USER)
    finally:
        State.checks.remove(check)
    assert seen["inside"] != 0, "the attempt's own thread sees its memory"
    assert seen["flags"] == 0 and seen["tl"] == w.tracklets["p0c0"], "another thread saw the attempt"


# --------------------------------------------------------------------------- 3. one registry
# Containers holding derived state outside state.derived, allowed because they are keyed by content or by an immutable
# input's version (or hold no derived state at all). Each entry: why.
ALLOWED = {
    "state.State._instances": "the process-wide open States themselves (the authority, not derived)",
    "state.State.checks": "registered check functions (code, not data)",
    "state.State.warnings": "registered warning functions (code, not data)",
    "detstore.DetStore._by_root": "detection store handles per workspace; every observation is checked against "
                                  "detstore.content_key, the base table again whenever State.det_epoch moves",
    "detstore.DetStore._overlay": "observations keyed by detection AND its content key (checked on every read)",
    "detstore.DetStore._loaded": "camera stores keyed by (camera, generation): immutable files",
    "web.app._INSTANTS": "det.npz column t keyed by the file's mtime (an immutable input's version)",
    "web.images.Images._tables": "the detection table per recording, keyed by the file version",
    "edits._measures_cache": "grouping/links.json keyed by its mtime (an immutable input's version)",
    "web.api_admin._JOBS": "running admin jobs (bookkeeping, not derived state)",
    "web.api_admin._RUNS": "admin runs (bookkeeping, not derived state)",
    "propose._Index": "the proposers' index: a registry object; every row one function of the identity's content, "
                      "brought up to date from State.changed_since (equal to a rebuild: test_cache_regressions e8)",
    "propose._Groups": "an index over given groups for fit_links: built once, never updated",
    "derived": "the registry itself",
    "state.State._dirty": "the arrays an operation must write (its bookkeeping, not derived state)",
    "edits._PERSON": "the i18n catalogue's person sentence, read once from a file shipped with the code",
    "edits._busy": "how many answers are being applied (the background work waits for them)",
    "pipeline.alignment._Store._held": "detection store and calibration per pipeline workspace (immutable inputs)",
    "pipeline.alignment._TABLES": "sync tables of alignment generations (immutable files)",
    "pipeline.workers.autofit_shim.RedirectPath.MAP": "path redirections of a worker process",
    "publish._JOBS": "running publish jobs (bookkeeping)",
    "reconcile.Job._jobs": "running reconcile plan jobs (bookkeeping)",
    "reconcile._active": "the recording lock markers (bookkeeping)",
    "recover.RecoveredStore._cache": "recovered detections keyed by the store's file signature (content)",
    "web.auth._dummy": "a dummy password hash for timing-safe sign-in (not derived state)",
    "web.errors._client_sent": "client error reports per user and minute (rate limit)",
    "web.images.Images._memory": "rendered JPEGs keyed by detection, size and generation (content)",
}
CACHE_NAME = re.compile(r"(?i)(cache|memo|^_links$|^_attach$|^_pos$|_tpos|^_summary$|_lut|^_dirty|pooled|_rank|_made|"
                        r"^_pool$|_purity|^_vectors$|^_looks$|_indexes|_by_state|_loaded|_overlay|_table)")
CONTAINERS = {"dict", "OrderedDict", "defaultdict", "set", "list", "WeakKeyDictionary", "WeakValueDictionary",
              "WeakSet", "deque"}
MUTATORS = {"setdefault", "pop", "update", "clear", "add", "append", "popitem", "discard", "remove", "extend",
            "appendleft", "move_to_end"}


def _is_container(node) -> bool:
    if isinstance(node, (ast.Dict, ast.Set, ast.List, ast.DictComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if any(isinstance(x, ast.Attribute) and x.attr == "derived" for x in ast.walk(f)):
            return False  # a handle of the registry itself
        return name in CONTAINERS
    return False


def _mutated(tree, name: str, owners=("self", "cls")) -> bool:
    for n in ast.walk(tree):
        target = None
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(t, ast.Subscript):
                    target = t.value
                    if (isinstance(target, ast.Name) and target.id == name) or \
                            (isinstance(target, ast.Attribute) and target.attr == name):
                        return True
        if isinstance(n, ast.Delete):
            for t in n.targets:
                if isinstance(t, ast.Subscript) and ((isinstance(t.value, ast.Name) and t.value.id == name) or
                                                     (isinstance(t.value, ast.Attribute) and t.value.attr == name)):
                    return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS:
            v = n.func.value
            if (isinstance(v, ast.Name) and v.id == name) or (isinstance(v, ast.Attribute) and v.attr == name):
                return True
    return False


def _scan() -> list:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        mod = ".".join(path.relative_to(SRC).with_suffix("").parts)
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for n in ast.walk(tree):  # lru_cache / cache decorators, a State's __dict__ used as a store
            if isinstance(n, ast.Attribute) and n.attr in ("lru_cache", "cache") and isinstance(n.value, ast.Name) \
                    and n.value.id == "functools":
                found.append(f"{mod}:functools.{n.attr}")
            if isinstance(n, ast.Attribute) and n.attr == "__dict__":
                found.append(f"{mod}:__dict__ (line {n.lineno})")
            if isinstance(n, ast.Name) and n.id in ("WeakKeyDictionary", "WeakSet", "WeakValueDictionary"):
                found.append(f"{mod}:{n.id} (line {n.lineno})")
        for node in tree.body:  # module level
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _is_container(node.value):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(t, ast.Name) and _mutated(tree, t.id):
                        found.append(f"{mod}.{t.id}")
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for node in cls.body:  # class level
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _is_container(node.value):
                    for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                        if isinstance(t, ast.Name) and _mutated(tree, t.id):
                            found.append(f"{mod}.{cls.name}.{t.id}")
            for n in ast.walk(cls):  # instance attributes with a cache-like name holding a container
                if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and _is_container(n.value):
                    for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" \
                                and CACHE_NAME.search(t.attr):
                            found.append(f"{mod}.{cls.name}.{t.attr}")
    return sorted(set(found))


def _allowed(item: str) -> bool:
    return any(item == k or item.startswith(k + ".") for k in ALLOWED)


def test_no_derived_state_outside_the_registry():
    bad = [x for x in _scan() if not _allowed(x)]
    assert not bad, "derived state outside state.derived (or add it to ALLOWED with the reason): " + ", ".join(bad)
    # and every allowed entry still exists (the list does not rot)
    names = {x.split(" ")[0] for x in _scan()}
    stale = [k for k in ALLOWED if not any(n == k or n.startswith(k + ".") for n in names)]
    assert not stale, f"ALLOWED names something that is gone: {stale}"


# --------------------------------------------------------------------------- 4. checks inside attempts
def test_checks_inside_attempts_never_touch_stamped_caches(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st = w.state
    suspects.install(st, suspects._vecs(st))
    questions.Engine.of(st).warm()  # every cache warm: a check that consulted one would be caught
    monkeypatch.setattr(Registry, "strict", True)
    rng = np.random.default_rng(7)
    answers, ops = [], []
    for _ in range(50):
        ops.append(_step(st, rng, answers, mode=0.25 + 0.75 * rng.random()))  # edits only (previews and commits)
    assert any(o.startswith("commit") for o in ops) and any(o.startswith("preview") for o in ops)

    # the guard itself: a check consulting an identity-stamped cache inside an attempt raises
    def nosy(state, ta, tb):
        state.derived.identity_cache("test.nosy", 4).get(1)

    State.checks.insert(0, nosy)
    try:
        d = w.dets
        with pytest.raises(AttemptAccess):
            st.preview([{"action": "belong", "a": {"tracklets": [w.tracklets["p2c3"]], "seen": [d["p2c3"][0]]},
                         "b": {"tracklets": [w.tracklets["s1"]], "seen": [d["s1"][0]]}}], USER)
    finally:
        State.checks.remove(nosy)
