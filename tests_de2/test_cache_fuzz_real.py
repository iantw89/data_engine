"""The long version of the differential test (test_cache_discipline, 1) on a real workspace COPY, on demand:

    set DE2_FUZZ_WORKSPACE=C:\\data_engine_data\\_next\\_cache_scratch\\golden_e   (a scratch copy: it is edited)
    set DE2_FUZZ_STEPS=200
    python -m pytest tests_de2/test_cache_fuzz_real.py -q -p no:cacheprovider

Random previews / commits / undos / undo previews / machine attaches / skips with the questions' warm-up and refill
and a reader thread running; every DE2_FUZZ_CHECK steps the identities the run touched (and a sample of the rest) are
compared with a fresh computation from a State loaded again from the stored files: positions, the proposers' index
rows, links and attach as kept, the questions' entries, the in-memory State. Never point it at an owner's workspace.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from de2 import edits, groups, propose, questions
from de2.state import State
from de2.workspace import Workspace
from synthetic import fingerprint

def _rss_gb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**30
    except Exception:  # noqa: BLE001
        return -1.0


ROOT = Path(os.environ.get("DE2_FUZZ_WORKSPACE", r"Z:\no-fuzz-workspace-given"))
STEPS = int(os.environ.get("DE2_FUZZ_STEPS", "120"))
CHECK = int(os.environ.get("DE2_FUZZ_CHECK", "40"))
SAMPLE = int(os.environ.get("DE2_FUZZ_SAMPLE", "60"))


@pytest.mark.skipif(not (ROOT / "state.sqlite3").is_file() or "_scratch" not in str(ROOT),
                    reason="no scratch copy named in DE2_FUZZ_WORKSPACE")
def test_real_copy_every_cached_read_equals_a_reload(monkeypatch):
    from test_cache_discipline import _groups_page_is_exact, _groups_quiet, _quiet, _step
    groups_checked = []
    from de2.geometry3d import Geometry
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(questions.Engine, "background", True)
    st = State.open(Workspace(ROOT.name, ROOT))
    g = Geometry.of(st)
    eng = questions.Engine.of(st)
    eng.warm()
    rng = np.random.default_rng(int(os.environ.get("DE2_FUZZ_SEED", "1")))
    stop, pause, paused = threading.Event(), threading.Event(), threading.Event()
    errors, problems = [], []

    def reader():
        rr = np.random.default_rng(7)
        while not stop.is_set():
            if pause.is_set():
                paused.set()
                time.sleep(0.01)
                continue
            paused.clear()
            try:
                ids = [r["id"] for r in st.identities(30)]
                i = int(rr.choice(ids))
                [lambda: g.positions(i), lambda: eng._links_of(i, stale_ok=True),
                 lambda: g.seen_apart(st.tracklets_of(i), st.tracklets_of(int(rr.choice(ids)))),
                 lambda: groups.unassigned(st, sort="suggested", offset=int(rr.integers(0, 200)), limit=8)
                 ][int(rr.integers(4))]()
            except KeyError:
                pass
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    answers, touched = [], set()
    try:
        for step in range(1, STEPS + 1):
            e0 = st.epoch()
            _step(st, rng, answers, groups=True)
            touched |= st.changed_since(e0) or set()
            if step % CHECK:
                continue
            pause.set()
            paused.wait(30)
            _quiet(st, timeout=600)
            fs = State(st.ws)
            g2 = Geometry(fs, g.cams, g.boxes, g.kp, cache_dir=None)
            g2.memo = g.memo  # content-keyed (bad_pose in the key): shared, triangulation is not what is tested here
            fs.derived.put("geometry", g2)
            try:
                if fingerprint(st)["mem"] != fingerprint(fs)["mem"]:
                    problems.append(("state", step))
                ids = [r["id"] for r in fs.identities(30)]
                pick = sorted((set(ids) & touched)) + [int(x) for x in rng.choice(ids, min(SAMPLE, len(ids)), False)]
                live = propose._index(st, g)
                fresh = propose._Index(fs, g2)
                fresh.refresh()
                for i in dict.fromkeys(pick):
                    p, q = g.positions(i), g2._compute(fs.tracklets_of(i))
                    if not (np.array_equal(p.t, q.t) and np.array_equal(p.dets, q.dets)):
                        problems.append(("positions", step, i))
                    k, k2 = live.pos_of.get(i), fresh.pos_of.get(i)
                    for m in fresh._pooled_vec:
                        a, b = live._pooled_vec[m].get(i), fresh._pooled_vec[m].get(i)
                        if (a is None) != (b is None) or (a is not None and not np.allclose(a, b, atol=1e-9)):
                            problems.append(("index_pooled", step, i))
                    if k is not None and k2 is not None and (live.first_t[k], live.t0[k], live.n_clear[k]) != \
                            (fresh.first_t[k2], fresh.t0[k2], fresh.n_clear[k2]):
                        problems.append(("index_row", step, i))
                    if eng._links_of(i, stale_ok=False) != propose.links(fs, i, limit=questions.LINKS_LIMIT):
                        problems.append(("engine_links", step, i))
                # suggested groups (de2.groups): chains kept at the epoch = chains from the reload; the page settled
                # = a blocking computation (_groups_page_is_exact asserts)
                cg, fg = groups.chains(st), groups._compute(fs)
                if (cg.groups, cg.neigh, cg.crowded_links) != (fg.groups, fg.neigh, fg.crowded_links):
                    problems.append(("groups_chains", step))
                _groups_quiet(st, timeout=900)
                try:
                    groups_checked.append(_groups_page_is_exact(st, step, must_settle=True))
                except AssertionError as e:
                    problems.append(("groups_page", step, str(e)[:200]))
            finally:
                fs.close()  # with its Geometry (whose atexit flush otherwise keeps it, its State and caches alive)
            pause.clear()
            print(f"[fuzz] step {step}: {len(problems)} problems, epoch {st.epoch()}, rss {_rss_gb():.2f} GB, "
                  f"groups suggestions compared {sum(groups_checked)}", flush=True)
    finally:
        stop.set()
        th.join(10)
    assert not errors, errors[:5]
    assert not problems, problems[:20]
