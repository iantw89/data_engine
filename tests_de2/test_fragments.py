"""Small fragments (de2/grouping/fragments.py): a lone tracklet of at most FRAGMENT_MAX_DETS detections joins the
person its 3D fits at every instant, only when nobody else's projected body overlaps that person's; a machine join that
a person's statement forbids is never made."""
from __future__ import annotations

import numpy as np
import pytest

from de2 import config
from de2.grouping import fragments
from test_geometry3d import build_scene


@pytest.fixture()
def scene(tmp_path, monkeypatch):
    # f1: person 1 seen by camera 3 alone for 3 instants (its own unassigned person); f5: 5 instants (too long)
    sc = build_scene(tmp_path, extra=[("f1", 3, 1, 40, 42, 0), ("f5", 3, 1, 50, 54, 0)])
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 20)
    return sc


def _ident(sc, name):
    return sc.state.identity_of(sc.tracklets[name])


def test_a_lone_fragment_that_fits_one_person_joins_it(scene):
    sc = scene
    st, g = sc.state, sc.geometry
    p1 = _ident(sc, "p1c0")
    big = {r["id"] for r in st.identities() if r["n_clear"] >= config.PEOPLE_MIN_CLEAR}
    assert sc.tracklets["f1"] in fragments.lone_fragments(st, big)
    assert sc.tracklets["f5"] not in fragments.lone_fragments(st, big)  # 5 detections: not a small fragment
    got = fragments.decide(st, g, sc.tracklets["f1"], big)
    assert got["why"] == "join" and got["join"] == p1
    rep = fragments.run(st, apply=True)
    assert rep["committed"] >= 1
    assert _ident(sc, "f1") == p1
    edges = st.edges_of_tracklet(sc.tracklets["f1"], kind="same")
    assert edges and all(e["source"] == "machine:fragment" for e in edges)


def test_any_overlap_with_another_projected_body_refuses_the_join(scene, monkeypatch):
    sc = scene
    st, g = sc.state, sc.geometry
    big = {r["id"] for r in st.identities() if r["n_clear"] >= config.PEOPLE_MIN_CLEAR}
    monkeypatch.setattr(fragments, "stacked", lambda *a, **k: 0.01)  # someone's body overlaps P's a little
    assert fragments.decide(st, g, sc.tracklets["f1"], big)["why"] == "stacked"
    assert fragments.run(st, apply=True)["committed"] == 0
    assert _ident(sc, "f1") != _ident(sc, "p1c0")


def test_a_persons_statement_is_never_overridden(scene):
    sc = scene
    st = sc.state
    p1 = _ident(sc, "p1c0")
    st.say_different([sc.dets["f1"][0]], [sc.dets["p1c0"][40]], "tester")
    rep = fragments.run(st, apply=True)
    assert _ident(sc, "f1") != p1
    assert rep["committed"] == 0
