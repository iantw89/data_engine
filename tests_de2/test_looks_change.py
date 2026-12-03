"""A person's looks (a change of clothes): appearance.split_looks and what reads it.

Principles enforced (owner 2026-12-03; measured in experiments/reid_outfit_change):
- a look change is a change in TIME: the two looks are apart, before and after; looks that interleave, or that are worn
  at the same instants, are not looks;
- a wrong tracklet is never shown as a look: a side seen in one camera, or made of one tracklet, is not a look;
- a tracklet on the wrong side of a change is never one of a look's images, and is still put first to look at;
- a person with looks is never asked "do these look like two people" for its looks, and a tracklet in the second outfit
  is compared with the second outfit (suggestions, link ranking), not with a blend of both.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from de2 import appearance, config, looks, propose
from synthetic import make_tiny
from test_prompt_settle import vectors

RNG = np.random.default_rng(7)
BASES = {g: RNG.normal(size=16) for g in "abcz"}


def person(spec):
    """spec: [(look, camera, t0, t1)] -> the split_looks inputs, ten vectors per tracklet around the look's base."""
    ids, sums, counts, t0, t1, cams = [], [], [], [], [], []
    for k, (g, c, a, b) in enumerate(spec):
        x = BASES[g] + 0.05 * RNG.normal(size=(10, 16))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        ids.append(k), sums.append(x.sum(0)), counts.append(10), t0.append(a), t1.append(b), cams.append(c)
    return ids, np.stack(sums), counts, t0, t1, cams


def seq(g, n, start, cams=(0, 1, 2)):
    return [(g, cams[k % len(cams)], start + 40 * k, start + 40 * k + 30) for k in range(n)]


# --------------------------------------------------------------------------- the rule
def test_before_and_after_on_several_cameras_are_two_looks():
    got = appearance.split_looks(*person(seq("a", 12, 0) + seq("b", 5, 1000)))
    assert got is not None and [g["core"] for g in got] == [list(range(12)), list(range(12, 17))]
    assert got[0]["t1"] < got[1]["t0"] and abs(sum(g["share"] for g in got) - 1) < 1e-6


def test_looks_that_interleave_in_time_are_not_looks():
    spec = [("a" if k % 3 else "b", k % 3, 40 * k, 40 * k + 30) for k in range(18)]
    assert appearance.split_looks(*person(spec)) is None


def test_two_looks_at_the_same_instants_are_not_looks():
    spec = [("a" if k < 6 else "b", k, 0, 30) for k in range(9)]  # nine cameras at once
    assert appearance.split_looks(*person(spec)) is None


@pytest.mark.parametrize("minority", [
    [("b", 0, 1000, 1030), ("b", 0, 1040, 1070), ("b", 0, 1080, 1110)],  # one camera
    [("b", 1, 1000, 1300)],                                              # one tracklet
])
def test_a_wrong_group_is_never_a_look(minority):
    assert appearance.split_looks(*person(seq("a", 12, 0) + minority)) is None


def test_a_tracklet_on_the_wrong_side_is_in_no_core_but_in_the_look_of_its_time():
    spec = seq("a", 24, 0) + seq("b", 6, 2000)
    spec[10] = ("b", spec[10][1], spec[10][2], spec[10][3])  # looks like after, seen before
    got = appearance.split_looks(*person(spec))
    assert got is not None and len(got) == 2
    assert all(10 not in g["core"] for g in got) and 10 in got[0]["tracklets"]
    spec[11] = ("b", spec[11][1], spec[11][2], spec[11][3])  # 3 of 30 on the wrong side: more than LOOKS_MAX_MISPLACED
    spec[12] = ("b", spec[12][1], spec[12][2], spec[12][3])
    assert 3 > config.LOOKS_MAX_MISPLACED * 30
    assert appearance.split_looks(*person(spec)) is None


def test_the_times_of_two_looks_never_contradict_each_other():
    spec = seq("a", 12, 0) + seq("b", 5, 1000)
    spec[11] = ("a", spec[11][1], spec[11][2], 1100)  # a long last tracklet in look a, still seen after b began
    got = appearance.split_looks(*person(spec))
    assert got is not None and got[0]["t1"] <= got[1]["t0"]


def test_up_to_three_looks_in_time_order():
    got = appearance.split_looks(*person(seq("a", 10, 0) + seq("b", 10, 1000) + seq("c", 10, 2000)))
    assert got is not None and [len(g["core"]) for g in got] == [10, 10, 10]
    assert got[0]["t1"] < got[1]["t0"] and got[1]["t1"] < got[2]["t0"]


def test_the_result_does_not_depend_on_the_input_order():
    ids, sums, counts, t0, t1, cams = person(seq("a", 12, 0) + seq("b", 5, 1000))
    p = RNG.permutation(len(ids))
    a = appearance.split_looks(ids, sums, counts, t0, t1, cams)
    b = appearance.split_looks(np.asarray(ids)[p], sums[p], np.asarray(counts)[p], np.asarray(t0)[p],
                               np.asarray(t1)[p], np.asarray(cams)[p])
    assert a == b


# --------------------------------------------------------------------------- what reads it
A_N, B_N, WRONG = 21, 6, 9   # person X: 21 tracklets in look a, then 6 in look b; tracklet 9 looks like b, seen in a's time
OTHER = A_N + B_N            # an unassigned tracklet that looks like b


@pytest.fixture()
def changer(tmp_path: Path, monkeypatch):
    spans = [(k % 3, 40 * k, 40 * k + 29) for k in range(A_N)] + \
            [(k % 3, 2000 + 40 * k, 2000 + 40 * k + 29) for k in range(B_N)] + [(3, 5000, 5029)]
    edges = [(k, k + 1, 0.9) for k in range(A_N + B_N - 1)]
    st, d = make_tiny(tmp_path, spans, edges=edges)
    groups = {k: "a" for k in range(A_N)} | {A_N + k: "b" for k in range(B_N)} | {WRONG: "b", OTHER: "b"}
    vectors(monkeypatch, st, groups)
    return st, d


def test_cards_show_each_look_from_its_core(changer):
    st, d = changer
    x = st.identity_of(0)
    got = looks.appearances(st, x)
    assert got is not None and len(got) == 2
    b = looks.brief(st, x, 4)
    assert len(b["looks"]) == 2 and all(lk["thumbs"] for lk in b["looks"])
    shown = {int(st.tracklet_of[t]) for lk in b["looks"] for t in lk["thumbs"]}
    assert WRONG not in shown
    assert shown & set(range(A_N)) and shown & set(range(A_N, A_N + B_N))
    first_two = {int(st.tracklet_of[t]) >= A_N for t in b["thumbs"][:2]}
    assert first_two == {False, True}  # two images are enough to see both outfits


def test_no_purity_suspects_for_looks_and_the_wrong_side_tracklet_is_first_to_look_at(changer):
    st, d = changer
    x = st.identity_of(0)
    assert looks.purity(st, x, admin=True)["suspects"] == []
    flagged = [i["tracklet"] for i in looks.agreement(st, x)["look_first"]]
    assert WRONG in flagged and not set(flagged) & set(range(A_N, A_N + B_N))


def test_the_second_outfit_is_compared_with_the_second_look(changer):
    st, d = changer
    x = st.identity_of(0)
    u = looks._unit(sum(looks._raw_tracklet_stats(st, [OTHER])[OTHER][0:1]))
    assert looks.similarity(st, x, u) > 0.9 > float(looks.mean_vector(st, x) @ u)
    assert x in [c["identity"] for c in looks.suggest(st, [OTHER])]


def test_link_ranking_keeps_one_row_per_look_exactly(tmp_path, monkeypatch):
    """The synthetic 3D world with person 1 changing clothes at instant 30 (its tracklets cut there and joined again):
    the links index keeps one row per look; a subset of rows gives the full computation's features bit for bit; an index
    kept up to date through edits equals one built from scratch."""
    from cache_world import make_world, reload
    from de2 import appearance as app_mod
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    one = [k for nm, k in w.tracklets.items() if st.identity_of(k) == st.identity_of(w.tracklets["p1c0"])]
    rng = np.random.default_rng(3)
    jacket = rng.normal(size=16)
    vectors_ = {}
    for model, (keep, v) in w.vectors.items():
        v = v.copy()
        later = np.isin(st.tracklet_of[keep], one) & (st.det["t"][keep] >= 30)
        v[later] = jacket + 0.3 * rng.normal(size=(int(later.sum()), 16))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        vectors_[model] = (keep, v.astype(np.float32))
    monkeypatch.setattr(app_mod, "load", lambda state: {m: (d.copy(), v) for m, (d, v) in vectors_.items()})
    joins = []
    for k in one:
        d = np.asarray(st.dets_of(k))
        tt = st.det["t"][d]
        if tt.min() < 30 <= tt.max():
            at = int(d[tt >= 30][0])
            st.cut([at], "test", keep_apart=False)
            joins.append((int(d[tt < 30][-1]), at, 0.9))
    st.add_machine_edges("link", joins, checks=False)
    x = st.identity_of(w.tracklets["p1c0"])
    assert all(st.identity_of(int(st.tracklet_of[b])) == x for _, b, _ in joins)
    idx = propose._index(st, g)
    with st.lock:
        ks, _ = idx.pooled["recording"]
        assert (ks == idx.pos_of[x]).sum() == 2
        slots = np.flatnonzero(idx.valid)
        for r in st.identities():
            _, q, full = propose.pair_features(st, r["id"], idx)
            if q is None:
                continue
            rows = np.sort(rng.choice(slots, max(1, len(slots) // 2), replace=False))
            _, _, part = propose.pair_features(st, r["id"], idx, rows=rows)
            for name in ("sim_recording", "sim_generic", "known_recording"):
                assert np.array_equal(full[name][rows], part[name]), name
    from test_cache_discipline import _step
    answers = []
    for _ in range(20):
        _step(st, rng, answers, mode=0.25 + 0.3 * rng.random())
        propose._index(st, g)
    live = propose._index(st, g)
    fs, g2 = reload(w)
    try:
        fresh = propose._Index(fs, g2)
        fresh.refresh()
        for m in fresh._pooled_vec:
            assert set(live._pooled_vec[m]) == set(fresh._pooled_vec[m]), m
            for i, v in fresh._pooled_vec[m].items():
                assert np.array_equal(live._pooled_vec[m][i], v), (m, i)
    finally:
        fs.close()
