"""The geometric checks inside edit attempts (previews, refused commits): what a dry run reads is never kept.

The owner's report (2026-11-30): joining two people gave a "conflicting views" warning whose picture was a third
person's, and the warning itself was false. Cause: Geometry kept look-up tables and positions it had computed from a
preview's dry run (a cut and a move inside it) after the dry run was rolled back, and later dry runs make the same new
tracklet and identity ids again for other things - a later check answered with the first dry run's detections."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from de2 import edits
from de2.web.app import create_app
from de2.web.auth import Book
from test_geometry3d import build_scene

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


@pytest.fixture()
def rec(tmp_path: Path):
    """The synthetic 3D room (test_geometry3d.build_scene) plus 'p2c3' (person 2 seen by camera 3 alone, its own
    identity) and 'q0'..'q2': person 1 tracked a second time by cameras 0-2, joined into one identity of its own (one
    person tracked twice: the same place, the same instants). Person 2 stands elsewhere at those instants."""
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
    sc = build_scene(data, name="geo", extra=[("p2c3", 3, 2, 32, 59, 0), ("q0", 0, 1, 0, 59, 2),
                                              ("q1", 1, 1, 0, 59, 2), ("q2", 2, 1, 0, 59, 2)])
    q = sc.dets
    sc.state.add_machine_edges("link", [(q["q0"][0], q["q1"][0], 0.9), (q["q1"][0], q["q2"][0], 0.9)], checks=False)
    yield data, sc
    sc.geometry.close()


def client(data: Path) -> TestClient:
    c = TestClient(create_app(data), follow_redirects=False)
    assert c.post("/api/login", json={"name": "boss", "password": PASSWORD}, headers=POST).status_code == 200
    return c


def preview(c, body) -> dict:
    r = c.post("/api/r/geo/edit/preview", json=body, headers=POST)
    assert r.status_code == 200, r.text
    return r.json()


def move_part(sc, name: str, at_t: int, to: str) -> dict:
    """A painted split of tracklet `name` at instant `at_t`: the later part is the person of tracklet `to`."""
    st, d = sc.state, sc.dets[name]
    t, cut = sc.tracklets[name], d[at_t - int(st.det["t"][d[0]])]
    other = sc.dets[to]
    return {"level": "tracklet", "action": "split", "targets": [t], "seen": {str(t): [d[0], cut]}, "at": [cut],
            "identity": st.identity_of(t), "rest": [],
            "parts": [{"paint": "A", "seen": [d[0]]}, {"paint": "B", "seen": [cut]}],
            "paints": {"A": {"kind": "stays"},
                       "B": {"kind": "person", "identity": st.identity_of(sc.tracklets[to]), "seen": [other[0]]}}}


def split_track(sc, names: list, at_t: int, to: str | None) -> dict:
    """A track split at instant `at_t` over the tracklets `names` (one identity): what comes after is the person of
    tracklet `to` (None: left unassigned)."""
    st = sc.state
    ts = [sc.tracklets[n] for n in names]
    t0 = {n: int(st.det["t"][sc.dets[n][0]]) for n in names}
    body = {"level": "tracklet", "action": "split_track", "targets": ts, "identity": st.identity_of(ts[0]),
            "at_t": at_t, "seen": {str(sc.tracklets[n]): [sc.dets[n][0], sc.dets[n][at_t + 5 - t0[n]]] for n in names},
            "rest": []}
    if to is not None:
        body["other"] = {"identity": st.identity_of(sc.tracklets[to]), "seen": [sc.dets[to][-1]]}
    return body


def geometry_items(p: dict) -> list:
    return [x for x in p["against"] if x["kind"] == "geometry"]


def assert_examples_belong(sc, plan_dets: list, sides: list) -> None:
    """Each example detection of a geometry warning is a current, unflagged member of one side's tracklets (as the
    stored state has them, plus the tracklets the previewed answer cut from them)."""
    st = sc.state
    members = set()
    for side in sides:
        for t in side:
            members |= set(int(x) for x in st.dets_of(t))
    for x in plan_dets:
        assert x["det"] in members, (x, "is in neither side of the warning")
        assert not (int(st.flags[x["det"]]) & 0b11011), x


def test_a_preview_leaves_nothing_behind_for_the_next_check(rec):
    """The owner's case: a cancelled preview that cut and moved a track; then another preview, whose own cut parts
    get the same new tracklet and identity ids inside its dry run. Its warning must be about what it moves."""
    data, sc = rec
    st, g = sc.state, sc.geometry
    c = client(data)
    # the later part of person 0's camera-1 tracklet is (wrongly) said to be person 1, then cancelled: a true warning
    # (camera 1 shows both at once, as two people), with an image of person 0 and one of person 1
    p1 = preview(c, move_part(sc, "p0c1", 5, "p1c0"))
    i1 = st.identity_of(sc.tracklets["p1c0"])
    [w1] = geometry_items(p1)
    assert_examples_belong(sc, w1["dets"], [[sc.tracklets["p0c1"]], st.tracklets_of(i1)])
    # the later part of person 1's second camera-1 tracking is said to be person 1: true, nothing stands against it
    # (the old code answered for this part with the first preview's part - person 0, a third person - and showed a
    # false "one camera shows both at once" with person 0's image as this side's)
    p2 = preview(c, move_part(sc, "q1", 5, "p1c0"))
    assert geometry_items(p2) == [], geometry_items(p2)
    # every cached value is the committed state's
    for i, pos in list(g._tpos.items()) + [(i, q) for i, q in g._pos.items() if i not in g._dirty]:
        mine = set()
        for t in (st.tracklets_of(i) if st.has_identity(i) else []):
            mine |= set(int(x) for x in st.dets_of(t))
        assert set(int(x) for x in pos.dets[pos.dets >= 0]) <= mine, i
    st.verify()


def test_examples_always_belong_to_the_sides_they_are_shown_for(rec):
    """Invariant: for every geometry warning a preview returns, each example detection is a current, unflagged member
    of the side it is shown for - over a sequence of previews (cuts, moves, joins) with the caches warm and cold."""
    data, sc = rec
    st = sc.state
    c = client(data)
    names = ["p0c1", "p0c0", "p1c0", "p1c1", "p1c2", "p2c0", "p2c1", "p2c3", "q0", "q1", "q2"]
    seen = 0

    def check(p, side_a, side_b):
        nonlocal seen
        for item in geometry_items(p):
            seen += 1
            assert_examples_belong(sc, item["dets"], [side_a + side_b])
            dets = [x["det"] for x in item["dets"]]
            assert any(st.tracklet_of_det(x) in side_a for x in dets), item  # an image of each side
            assert any(st.tracklet_of_det(x) in side_b for x in dets), item

    for a in names:
        for b in names:
            ia, ib = st.identity_of(sc.tracklets[a]), st.identity_of(sc.tracklets[b])
            if ia == ib:
                continue
            t0 = int(st.det["t"][sc.dets[a][0]])
            if t0 + 12 <= int(st.det["t"][sc.dets[a][-1]]):  # a cut and a move, previewed (never committed)
                check(preview(c, move_part(sc, a, t0 + 5, b)), [sc.tracklets[a]], st.tracklets_of(ib))
            p = preview(c, {"level": "identity", "action": "same_as", "targets": [ia], "seen": [sc.dets[a][0]],
                            "other": {"identity": ib, "seen": [sc.dets[b][0]]}})
            check(p, st.tracklets_of(ia), st.tracklets_of(ib))
    assert seen  # the scene does have people seen apart


def test_attempt_identities_names_what_the_dry_run_changed(rec):
    _, sc = rec
    st = sc.state
    assert st.attempt_identities() is None
    seen = {}
    i1 = st.identity_of(sc.tracklets["p1c0"])

    def spy(state, ta, tb):
        seen.setdefault("changed", state.attempt_identities())
        return None

    st.checks.insert(0, spy)
    try:
        d = sc.dets["p1c0"]
        nt = st.next_tracklet_id()
        st.preview([{"action": "cut", "tracklet": sc.tracklets["p1c0"], "at": [d[10]]},
                    {"action": "not_belong", "a": {"tracklets": [nt], "seen": [d[10]]},
                     "b": {"tracklets": [sc.tracklets["p1c0"]], "seen": [d[0]]}},
                    {"action": "belong", "a": {"tracklets": [nt], "seen": [d[10]]},
                     "b": {"tracklets": [sc.tracklets["p2c0"]], "seen": [sc.dets["p2c0"][0]]}}], "boss")
    finally:
        st.checks.remove(spy)
    assert i1 in seen["changed"] and len(seen["changed"]) >= 2  # person 1 and the part's new identity
    assert st.attempt_identities() is None
