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
from de2 import done, edits, looks, propose, quality, questions, suspects
from de2.derived import AttemptAccess, Registry
from de2.grouping import decide
from de2.state import EditError, NeedsChoice, State
from synthetic import fingerprint

USER = "ana"
SRC = Path(__file__).resolve().parents[1] / "src" / "de2"


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


def _step(st, rng, answers, mode=None, groups=False):
    """One random operation through the public API; returns its name (groups: group answers among the edits)."""
    mode = rng.random() if mode is None else mode
    try:
        if mode < 0.08 and answers:
            a = answers[int(rng.integers(max(0, len(answers) - 6), len(answers)))]
            u = st.undo(a, USER)
            answers.remove(a)
            if rng.random() < 0.4:  # a redo (undo of the undo): the answer again, with exactly what it accepted
                answers.append(st.undo(u.answer, USER).answer)
                return "redo"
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
        acts, kind = random_edit(st, rng, groups=groups)
        if acts is None:
            return "none_" + kind
        if any(a.get("action") == "not_belong" for a in acts) and rng.random() < 0.5:
            # what happens to the others (docs/REDESIGN.md 15): a random choice per group the preview shows
            shown = st.preview([dict(a, others={}) if a.get("action") == "not_belong" else a for a in acts], USER)
            ch = {g["key"]: str(rng.choice(g["options"])) for o in shown.get("others") or [] for g in o["groups"]}
            acts = [dict(a, others=ch) if a.get("action") == "not_belong" else a for a in acts]
            kind += "_others"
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
                if op < 0.2:
                    g.positions(i)
                elif op < 0.3:
                    quality.compute(st, g, g.person_rows(i))  # the Person page's 3D row, as the background makes it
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
            ops.append(_step(st, rng, answers, groups=True))
            if step % 20 == 0:
                inside_wanted[0] = False  # the forced interleaving is over for this step: the reader must not wait
                release.set()             # in dets_of for an attempt that will not come while it is asked to pause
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
        what = _step(st, rng, answers, groups=True)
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
    "dm_adapter._ROOTS": "data_management's own default store directories as it reports them (configuration of the "
                         "machine, not derived from any State; used only to recognise the real store)",
    "state.State.checks": "registered check functions (code, not data)",
    "state.State.warnings": "registered warning functions (code, not data)",
    "state.State.standing": "registered standing measurements an answer's links meet (code, not data)",
    "state.State.separations": "registered separations across a standing measurement (code, not data)",
    "detstore.DetStore._by_root": "detection store handles per workspace; every observation is checked against "
                                  "detstore.content_key, the base table again whenever State.det_epoch moves",
    "detstore.DetStore._overlay": "observations keyed by detection AND its content key (checked on every read)",
    "detstore.DetStore._loaded": "camera stores keyed by (camera, generation): immutable files",
    "web.app._APPEARANCE_BUSY": "the recordings whose appearance status a background thread is making now (which work is in "
                                "flight, not data; the status itself is embed.status's file, keyed by its inputs' mtimes)",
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
    "pipeline.gpu._watching": "the queue jobs this GPU process watches (bookkeeping of a worker, not derived state)",
    "publish._PUBLISHING": "running confirmed publications (bookkeeping)",
    "reconcile.Job._jobs": "running reconcile plan jobs (bookkeeping)",
    "reconcile._active": "the recording lock markers (bookkeeping)",
    "recover.RecoveredStore._cache": "recovered detections keyed by the store's file signature (content)",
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


# --------------------------------------------------------------------------- 5. the per-identity record, the row features
def test_the_per_identity_record_answers_like_changed_since(tmp_path, monkeypatch):
    """``State.changed_any`` / ``changed_nothing_since`` (what identity-stamped caches check, docs/REDESIGN.md 5a) say
    exactly what ``changed_since`` says, for every identity at every past epoch, over random sequences (previews,
    commits, undos, machine attaches), a rebuild and a reset."""
    w = make_world(tmp_path, monkeypatch)
    st = w.state
    rng = np.random.default_rng(5)
    answers, epochs, ids = [], [st.epoch()], set(identity_signatures(st))

    def check():
        for e in epochs:
            rec = st.changed_since(e)
            for i in ids:
                assert st.changed_any([i], e) == (rec is None or i in rec), (e, i)
            assert st.changed_any(sorted(ids), e) == (rec is None or bool(ids & rec)), e
            assert st.changed_nothing_since(e) == (rec == set()), e

    for _ in range(60):
        _step(st, rng, answers)
        ids |= set(identity_signatures(st))
        epochs.append(st.epoch())
        check()
    st.rebuild()
    epochs.append(st.epoch())
    check()
    st.notify_reset("test")
    epochs.append(st.epoch())
    check()


def test_the_features_of_some_rows_are_the_full_computation(tmp_path, monkeypatch):
    """``propose.pair_features(rows=...)`` (what ``_still_ranked`` checks a kept links list with) gives, for each row,
    the full computation's features and score, every one bit for bit - after random edits, for every identity as the
    query."""
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    rng = np.random.default_rng(13)
    answers = []
    for _ in range(25):
        _step(st, rng, answers, mode=0.25 + 0.3 * rng.random())  # commits
    idx = propose._index(st, g)
    checked = 0
    with st.lock:
        slots = np.flatnonzero(idx.valid)
        for r in st.identities():
            _, q, full = propose.pair_features(st, r["id"], idx)
            if q is None:
                continue
            for rows in (slots, np.sort(rng.choice(slots, max(1, len(slots) // 3), replace=False))):
                _, _, part = propose.pair_features(st, r["id"], idx, rows=rows)
                for name, arr in full.items():
                    a, b = arr[rows], part[name]
                    if a.dtype.kind == "f":
                        assert np.array_equal(a, b, equal_nan=True), name
                    else:
                        assert np.array_equal(a, b), name
                assert np.array_equal(propose.link_logit(full)[rows], propose.link_logit(part))
                checked += 1
    assert checked > 10


def test_an_attach_brought_up_to_date_equals_one_measured_now(tmp_path, monkeypatch):
    """``propose.attach_cached`` re-measures only the candidates that changed or are new when the tracklet's identity
    did not change: after random commits every lone tracklet's kept attach equals one measured from a reload, and the
    update path was taken (fewer candidates measured than a whole attach)."""
    from cache_world import reload
    w = make_world(tmp_path, monkeypatch)
    st = w.state
    rng = np.random.default_rng(17)
    answers, partial = [], 0
    calls = []
    real = propose._measure

    def counting(*a):
        calls.append(a[-1])
        return real(*a)

    monkeypatch.setattr(propose, "_measure", counting)

    def lone():
        return [st.tracklets_of(r["id"])[0] for r in st.identities() if r["n_tracklets"] == 1]

    for t in lone():
        propose.attach_cached(st, t)
    for step in range(1, 41):
        _step(st, rng, answers, mode=0.25 + 0.3 * rng.random())
        for t in lone():
            n0 = len(calls)
            propose.attach_cached(st, t)
            whole = len(propose._overlapping(st, w.geometry, *_span(st, t))) if _span(st, t) else 0
            partial += 0 < len(calls) - n0 < whole
        if step % 10 == 0:
            fs, _g2 = reload(w)
            try:
                for t in lone():
                    assert propose.attach_cached(st, t) == propose.attach(fs, t), (step, t)
            finally:
                fs._conn.close()
    assert partial, "no attach was brought up to date by re-measuring part of its candidates"


def _span(st, t):
    d, tt = propose._tracklet_obs(st, t)
    return (int(tt[0]), int(tt[-1])) if len(tt) else None


def test_pooled_sums_brought_up_to_date_are_the_sums_of_every_vector(tmp_path, monkeypatch):
    """With float16 vectors (the dense pass's ranking copies) the proposers' index brings a changed identity's pooled sum
    up to date from the vectors it gained and lost (``_Index._delta_sum``, exact in float64); after random commits every
    kept sum and pooled mean is bit for bit the one an index built from a reload computes, and that path was taken."""
    from cache_world import reload
    from de2 import appearance
    w = make_world(tmp_path, monkeypatch)
    half = {m: (d, v.astype(np.float16)) for m, (d, v) in w.vectors.items()}
    monkeypatch.setattr(appearance, "load", lambda state: {m: (d.copy(), v) for m, (d, v) in half.items()})
    st, g = w.state, w.geometry
    used = []
    real = propose._Index._delta_sum

    def counting(*a):
        s = real(*a)
        used.append(s is not None)
        return s

    monkeypatch.setattr(propose._Index, "_delta_sum", staticmethod(counting))
    propose._index(st, g)
    rng = np.random.default_rng(23)
    answers = []
    for _ in range(30):
        _step(st, rng, answers, mode=0.25 + 0.3 * rng.random())
        propose._index(st, g)
    live = propose._index(st, g)
    fs, _g2 = reload(w)
    try:
        fresh = propose._Index(fs, _g2)
        fresh.refresh()
        for m in fresh._pooled_vec:
            assert set(live._pooled_vec[m]) == set(fresh._pooled_vec[m]), m
            for i, v in fresh._pooled_vec[m].items():
                assert np.array_equal(live._pooled_vec[m][i], v), (m, i)
            assert set(live._sums[m]) == set(fresh._sums[m]), m
            for i, s in fresh._sums[m].items():
                assert np.array_equal(live._sums[m][i], s), (m, i)
    finally:
        fs._conn.close()
    assert any(used), "no pooled sum was brought up to date"


@pytest.mark.parametrize("dim", [256, 2048])
def test_pooled_similarities_do_not_depend_on_the_other_rows(dim):
    """At realistic sizes (felix: ~12,000 identities, 256-d ranking copies; 2048-d full vectors) a row's similarity is
    bit for bit the same in the full product, in a subset, alone, and with another row count; a BLAS product (``@``)
    fails this (its float32 blocking depends on the number of rows), and pair_features computes none."""
    rng = np.random.default_rng(dim)
    m = 12000 if dim == 256 else 3000
    x = rng.normal(size=(m + 5, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mat = x.astype(np.float16).astype(np.float32)
    q = mat[7]
    full = propose.pooled_similarity(mat[:m], q)
    rows = np.sort(rng.choice(m, m // 9, replace=False))
    assert np.array_equal(full[rows], propose.pooled_similarity(mat[rows], q))
    assert np.array_equal(full, propose.pooled_similarity(mat, q)[:m])
    assert all(full[r] == propose.pooled_similarity(mat[r:r + 1], q)[0] for r in rows[:50])
    tree = ast.parse((SRC / "propose.py").read_text(encoding="utf-8-sig"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pair_features")
    assert not any(isinstance(n, ast.MatMult) for n in ast.walk(fn)), "a matrix product in pair_features"

def test_a_page_never_reports_a_list_built_from_stale_entries_as_settled(tmp_path, monkeypatch):
    """``candidates_known`` (the Person page's "what is left") is settled only for a list computed inside one settled
    epoch. Forced interleavings: the refill finishes while the list is being computed from stale attach entries; a change
    is committed while it is computed. Neither may come back settled unless it equals the candidates now."""
    monkeypatch.setattr(questions.Engine, "background", False)
    w = make_world(tmp_path, monkeypatch, name="race")
    st = w.state
    eng = questions.Engine.of(st)
    lone = eng._lone_now()
    assert lone
    x, xi, _ = lone[0]
    ref = next(r["id"] for r in st.identities() if r["id"] != xi)
    phase = [1]

    def fake_attach(state, tl):
        if phase[0] == 1 and tl == x:
            return [{"identity": ref, "score": 0.9, "n_compared": 10, "n_match": 9, "n_overlap": 0, "anchor": None}]
        return []

    monkeypatch.setattr(questions, "_attach", fake_attach)
    monkeypatch.setattr(questions, "_links", lambda state, i: [])
    eng.warm()
    out, settled = eng.candidates_known(ref)
    assert settled and any(c.get("tracklet") == x for c in out)
    real_candidates, real_refill = questions.Engine.candidates, questions.Engine._refill

    # (a) the refill finishes during the computation
    phase[0] = 2
    st.notify_reset("test")
    monkeypatch.setattr(eng, "_refill", lambda: None)  # not finished yet when the page starts

    def then_refill(self, r, user, excluded=None):
        got = real_candidates(self, r, user, excluded)
        real_refill(self)
        return got

    monkeypatch.setattr(questions.Engine, "candidates", then_refill)
    out, settled = eng.candidates_known(ref)
    monkeypatch.setattr(questions.Engine, "candidates", real_candidates)
    truth = eng.candidates(ref, None)
    assert not settled or out == truth, "a stale list reported as settled"
    assert eng.candidates_known(ref) == (truth, True)

    # (b) a change committed during the computation
    def then_change(self, r, user, excluded=None):
        got = real_candidates(self, r, user, excluded)
        st.notify_reset("test")
        return got

    monkeypatch.setattr(questions.Engine, "candidates", then_change)
    _out, settled = eng.candidates_known(ref)
    assert not settled
    monkeypatch.setattr(questions.Engine, "candidates", real_candidates)
    monkeypatch.setattr(done, "_known_candidates", lambda s, i: (st.notify_reset("test"), ([], True))[1])
    assert done.of_identity(st, ref, wait=False)["pending"] is True


def test_an_attempt_never_reaches_the_proposers_index_refresh(tmp_path, monkeypatch):
    """The proposers' index (and its tracklet grouping, kept by State.tracklet_epoch) describes committed states only:
    an index behind the State is not brought up to date from inside an edit attempt (it raises under Registry.strict,
    is left as it is otherwise), so nothing an attempt holds in memory is filed under a committed epoch."""
    w = make_world(tmp_path, monkeypatch)
    st, g, d, t = w.state, w.geometry, w.dets, w.tracklets
    suspects.install(st, suspects._vecs(st))
    idx = propose._index(st, g)
    nt = st.next_tracklet_id()
    st.commit([{"action": "cut", "tracklet": t["p0c0"], "at": [d["p0c0"][20]]}], USER)  # the index is behind now
    behind = idx.epoch
    assert behind != st.epoch()
    seen = []

    def check(state, ta, tb):
        if state is st:
            seen.append(propose._index(st, g).epoch)
        return None

    State.checks.insert(0, check)
    try:
        acts = [{"action": "belong", "a": {"tracklets": [nt], "seen": [d["p0c0"][20]]},
                 "b": {"tracklets": [t["p1c0"]], "seen": [d["p1c0"][0]]}}]
        st.preview(acts, USER)
        assert seen and set(seen) == {behind}, "the index was refreshed inside the attempt"
        monkeypatch.setattr(Registry, "strict", True)
        with pytest.raises(AttemptAccess):
            st.preview(acts, USER)
    finally:
        State.checks.remove(check)
        monkeypatch.setattr(Registry, "strict", False)
    assert idx.epoch == behind
    problems = compare(w, engine=False)
    assert not problems, problems[:10]


def test_the_per_identity_record_stays_within_the_log(tmp_path, monkeypatch):
    """With a short change log (7 epochs) the per-identity record still says exactly what changed_since says (an epoch
    older than the log is "everything") and keeps no stamp older than the log."""
    from de2 import config
    monkeypatch.setattr(config, "STATE_CHANGE_LOG", 7)
    w = make_world(tmp_path, monkeypatch)
    st = w.state
    rng = np.random.default_rng(9)
    answers, epochs, ids = [], [st.epoch()], set(identity_signatures(st))
    for _ in range(40):
        _step(st, rng, answers, mode=0.25 + 0.3 * rng.random())
        ids |= set(identity_signatures(st))
        epochs.append(st.epoch())
        for e in epochs:
            rec = st.changed_since(e)
            for i in ids:
                assert st.changed_any([i], e) == (rec is None or i in rec), (e, i)
            assert st.changed_nothing_since(e) == (rec == set()), e
        assert len(st._changed_at) <= 7 * 64 and min(st._changed_at.values(), default=st.epoch()) >= \
            st._changes_log[0][0] - 7, "stamps older than the log are kept"


def _groups_quiet(st, timeout=60):
    """Wait until the groups' background 3D work is over."""
    from de2 import groups
    w = groups.Worker.of(st)
    end = time.time() + timeout
    while w.busy() and time.time() < end:
        time.sleep(0.01)
    assert not w.busy(), "the groups' worker did not finish"


def _groups_page_is_exact(st, step, must_settle=False) -> int:
    """de2.groups' page path (``unassigned``, ``refresh``: the route edit/unassigned-refresh) reports a suggestion as
    settled only when it is what a blocking computation from chains computed now gives (5a: never a flag read after
    the computation); chains kept at the epoch equal chains computed now. With must_settle (the background work
    done, nothing changing) the page must be settled."""
    from de2 import groups
    got = groups.unassigned(st, sort="suggested", limit=12)
    ref = groups.refresh(st, [e["key"] for e in got["entries"]])
    if must_settle:  # what the first read asked of the worker is done, the vectors are loaded: settled now
        _groups_quiet(st, timeout=900)
        end = time.time() + 600
        while not looks.vectors_ready(st) and time.time() < end:
            time.sleep(0.1)
        got = groups.unassigned(st, sort="suggested", limit=12)
        ref = groups.refresh(st, [e["key"] for e in got["entries"]])
        assert got["settled"] and ref["settled"], (step, [e["suggestion"] for e in got["entries"]
                                                          if e["suggestion"]["pending"]][:2])
    with st.lock:
        if st.epoch() != got["epoch"]:
            return 0
        fresh = groups._compute(st)
        kept = groups.chains(st)
        assert (kept.groups, kept.neigh, kept.crowded_links) == (fresh.groups, fresh.neigh, fresh.crowded_links), step
        n = 0
        for e in got["entries"]:
            s = e["suggestion"]
            r = ref["entries"][e["key"]]
            if s["pending"]:
                continue
            n += 1
            want = groups.decide(groups.signals(st, fresh, e["members"], wait=True))
            assert (s["person"]["identity"] if s["person"] else None, s["band"], s["disagree"]) == \
                (want["person"], want["band"], want["disagree"]), (step, e["key"])
            if ref["settled"]:
                assert r["suggestion"]["band"] == s["band"], (step, e["key"])
    return n


@pytest.mark.parametrize("half", [False, True])
def test_every_incremental_structure_equals_a_from_scratch_computation(tmp_path, monkeypatch, half):
    """After every step of a random sequence (commits, previews, undos, machine attaches, skips, a rebuild, a reset),
    with the questions' refill running in the background and pages reading through the Engine: the proposers' index
    (pooled means, exact sums, vector rows, tracklet grouping) equals one built now on the same State; every kept
    descriptors entry and geometry.identity_key entry that is valid equals a computation now; kept links and attach
    equal a ranking / measurement now; the page path (Engine without confirmation, the kept _attach_best) gives what a
    blocking computation gives, and a settled page list is the blocking one."""
    from de2 import appearance, config
    monkeypatch.setattr(questions.Engine, "background", True)
    w = make_world(tmp_path, monkeypatch, name="inc")
    if half:
        hv = {m: (d, v.astype(np.float16)) for m, (d, v) in w.vectors.items()}
        monkeypatch.setattr(appearance, "load", lambda state: {m: (d.copy(), v) for m, (d, v) in hv.items()})
    st, g = w.state, w.geometry
    suspects.install(st, suspects._vecs(st))
    eng = questions.Engine.of(st)
    eng.warm()
    rng = np.random.default_rng(31 + half)
    answers = []
    lim = 2 * config.QUESTION_MAX_CANDIDATES
    compared = []
    for step in range(1, 36):
        if step == 12:
            st.rebuild()
        elif step == 24:
            st.notify_reset("test")
        else:
            _step(st, rng, answers, groups=True)
        ids = [r["id"] for r in st.identities()]
        refs = [r["id"] for r in st.identities(config.QUESTION_MIN_CLEAR)]
        # the page path while the refill may still run: values only (no confirmation), and a settled list is exact
        for i in refs[:4]:
            out, settled = eng.candidates_known(i)
            if settled:
                with st.lock:
                    assert out == eng.candidates(i, None), (step, i)
        _groups_page_is_exact(st, step)  # the Unassigned page while its worker and the refill may run
        _quiet(st)
        _groups_quiet(st)
        compared.append(_groups_page_is_exact(st, step, must_settle=True))
        live = propose._index(st, g)
        fresh = propose._Index(st, g)
        fresh._MEMO = False
        fresh.refresh()
        with st.lock:
            for i in ids:
                for m in fresh._pooled_vec:
                    for a, b in ((live._pooled_vec[m].get(i), fresh._pooled_vec[m].get(i)),
                                 (live._sums.get(m, {}).get(i), fresh._sums.get(m, {}).get(i)),
                                 (live.app[m].get(i), fresh.app[m].get(i))):
                        assert (a is None) == (b is None) and (a is None or np.array_equal(a, b)), (step, m, i)
            for m, b in fresh._groups.items():
                a = live._groups[m]
                assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2]), (step, m)
            memo = st.derived.caches().get("propose.descriptors")
            for key in (memo.keys() if memo is not None else []):
                held = memo.get(key)
                if held is not None and key[0] == fresh._vec_key:
                    now = fresh.descriptors(*key[1:])
                    assert set(held) == set(now) and all(np.array_equal(held[c], now[c]) for c in now), (step, key)
            keys = st.derived.caches().get("geometry.identity_key")
            for i in ids:
                held = keys.get(i) if keys is not None else None
                assert held is None or held == g._read(st.tracklets_of(i))[4] + (g.cal_key,), (step, i)
        for t in [st.tracklets_of(r["id"])[0] for r in st.identities() if r["n_tracklets"] == 1]:
            assert propose.attach_cached(st, t) == propose.attach(st, t), (step, t)
        for i in ids:
            got = propose.links_cached(st, i, limit=lim)
            with st.lock:
                assert got == propose._rank(st, fresh, i, lim)[0], (step, i)
        # the Engine: kept values as a page takes them = as the refill confirmed them; the kept _attach_best = a build
        for i in refs:
            assert eng._kept(eng._links_c, i, lambda k: questions._links_known(st, k), confirm=False)[0] == \
                eng._links_of(i, stale_ok=False), (step, i)
        with st.lock:
            kept_best = eng._attach_best()
            built = {}
            for tl, i, n in eng._lone():
                c = eng._attach_of(tl, False)
                if c and questions._exists(st, c[0]["identity"]):
                    built.setdefault(c[0]["identity"], []).append((tl, i, n, c[0]))
            assert kept_best == built, step
    assert sum(compared) > 20, compared  # the groups' page path was really compared (settled suggestions)
