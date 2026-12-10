"""The Person and People pages' server side (docs/REDESIGN.md 12.5): the reads of de2.looks over HTTP (thumbnails by
medoid, agreement, suggestions, the chooser's pool, gap candidates, the unassigned listing, split parts, a track at an
instant), the painted split and the track split as one answer with undo, the verdict badge sequences the owner found
broken in the mock-up (the badge always reflects the server), and what a labeler may fetch. Throwaway accounts in a
temporary data root."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from de2 import config, edits, looks, suspects
from de2.state import NOT_OBJECT, UNUSABLE, State
from de2.web.app import STATIC, create_app
from accounts import accounts, login
from synthetic import make_tiny, state_hash

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
# person X = tracklets 0, 1, 2 (three cameras, t 0..29, machine links); 3 = X later in camera 0 (t 40..49, linked);
# 4 = a fragment in camera 1 during X's gap (t 32..37); 5 = a one-detection fragment; 6 = someone else at t 0..29
SPANS = [(0, 0, 29), (1, 0, 29), (2, 0, 29), (0, 40, 49), (1, 32, 37), (2, 60, 60), (3, 0, 29)]
EDGES = [(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9)]


def known(code: str) -> bool:
    return code in CATALOG or f"{code}.other" in CATALOG


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 40)  # X is a person, the rest are fragments


@pytest.fixture()
def rec(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler", language="es")
        book.assign("tiny", "ana", by="boss")
    st, d = make_tiny(data, SPANS, edges=EDGES, name="tiny")
    return data, st, d


def client(data: Path, who: str = "boss") -> TestClient:
    c = TestClient(create_app(data), follow_redirects=False)
    assert login(c, who).status_code == 200
    return c


def call(c, route, body, status=200):
    r = c.post(f"/api/r/tiny/{route}", json=body, headers=POST)
    assert r.status_code == status, (route, r.status_code, r.text)
    out = r.json()
    if status != 200:
        assert known(out["code"]), out
    return out


def read(c, route, status=200):
    r = c.get(f"/api/r/tiny/{route}")
    assert r.status_code == status, (route, r.status_code, r.text)
    return r.json()


def no_internals(payload) -> None:
    text = json.dumps(payload)
    assert '"score"' not in text and '"details"' not in text and '"dist"' not in text and '"fit"' not in text, text[:400]
    assert not re.search(r"[A-Za-z]:\\\\|/home/|/Users/|\.npz|\.sqlite", text), text[:400]


def fake_vectors(monkeypatch, st, outlier: int | None = None, groups: dict | None = None):
    """Unit vectors for every detection: one direction per tracklet group (default: by identity), plus noise; the
    detection `outlier` points far away. Installed as the appearance vectors (suspects._vecs)."""
    rng = np.random.default_rng(0)
    n = st.n_det
    base = {}
    vec = np.zeros((n, 8), np.float32)
    for d in range(n):
        t = int(st.tracklet_of[d])
        key = (groups or {}).get(t, st.identity_of(t) if t >= 0 else -1)
        if key not in base:
            base[key] = rng.normal(size=8)
        vec[d] = base[key] + 0.05 * rng.normal(size=8)
    if outlier is not None:
        vec[outlier] = -base[(groups or {}).get(int(st.tracklet_of[outlier]), st.identity_of(int(st.tracklet_of[outlier])))]
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    held = (np.arange(n, dtype=np.int64), vec, None)
    monkeypatch.setattr(suspects, "_vecs", lambda s: held)
    suspects.install(st, held)  # loaded: looks.vectors_ready
    return vec


# --------------------------------------------------------------------------- the verdict badge (owner's bug)
def badge(c, det):
    return read(c, f"edit/verdicts?dets={det}")["verdicts"][str(det)]


def verdict(c, det, v):
    return call(c, "edit/commit", {"level": "detection", "action": v, "targets": [det]})


def test_verdict_then_undo_clears_the_badge_and_the_x_is_a_no_op(rec):
    data, st, d = rec
    c = client(data)
    det = d[0][5]
    flags0 = st.flags.copy()
    out = verdict(c, det, "not_object")
    assert badge(c, det) == "not_object" and st.flags[det] & NOT_OBJECT
    call(c, "edit/undo", {"answer": out["answer"]})
    assert badge(c, det) is None                       # the badge is drawn from this: it is gone after Z
    assert np.array_equal(st.flags, flags0)
    again = verdict(c, det, "fine")                    # the x on a badge that is no longer there: nothing changes
    assert again["notes"] and again["notes"][0]["code"] == "edit.note.no_change"
    assert badge(c, det) is None and np.array_equal(st.flags, flags0)
    st.verify()


def test_verdict_then_x_and_verdict_then_other_then_fine_end_the_same(rec):
    data, st, d = rec
    c = client(data)
    flags0 = st.flags.copy()
    det = d[1][3]
    verdict(c, det, "not_object")
    verdict(c, det, "fine")                            # the badge's x = Fine
    assert badge(c, det) is None and np.array_equal(st.flags, flags0)
    verdict(c, det, "mixed")
    verdict(c, det, "unusable")                        # the latest verdict wins
    assert badge(c, det) == "unusable" and st.flags[det] & UNUSABLE and not st.flags[det] & 2
    verdict(c, det, "fine")
    assert badge(c, det) is None and np.array_equal(st.flags, flags0)
    st.verify()


# --------------------------------------------------------------------------- reads
def test_thumbnails_are_medoids_never_an_outlier_and_follow_membership(rec, monkeypatch):
    data, st, d = rec
    x = st.identity_of(0)
    out_det = d[0][14]
    fake_vectors(monkeypatch, st, outlier=out_det)
    got = looks.thumbs(st, x, 6)
    assert got and out_det not in got
    cams = {int(st.det["cam"][g]) for g in got}
    assert len(cams) >= 3                              # per camera
    assert got == sorted(got, key=lambda g: st.det["t"][g])  # spread over time, in time order
    c = client(data, "ana")
    b = read(c, f"edit/thumbs?identities={x},999999&k=3")["people"]
    assert b[str(x)]["thumbs"] == got[:3] and b["999999"] is None
    no_internals(b)
    # membership changes: the cache follows (tracklet 0 leaves X)
    call(client(data), "edit/commit", {"level": "tracklet", "action": "not_this", "targets": [0], "seen": {"0": [d[0][3]]},
                                        "identity": x, "rest": [d[1][3], d[2][3]]})
    x2 = st.identity_of(1)
    assert not set(looks.thumbs(st, x2, 6)) & set(d[0])


def test_thumbnails_without_vectors_are_clear_views_spread_over_time(rec):
    data, st, d = rec
    got = looks.thumbs(st, st.identity_of(0), 3)
    assert len(got) == 3 and all(st.tracklet_of[g] in st.tracklets_of(st.identity_of(0)) for g in got)


def test_agreement_names_the_tracklet_that_looks_least_like_the_person(rec, monkeypatch):
    data, st, d = rec
    x = st.identity_of(0)
    fake_vectors(monkeypatch, st, groups={2: "odd"})  # tracklet 2 looks like someone else
    c = client(data, "ana")
    got = read(c, f"edit/agreement?identity={x}")
    assert [i["tracklet"] for i in got["look_first"]] == [2]
    assert all(known(r["code"]) for i in got["look_first"] for r in i["reasons"])
    no_internals(got)
    admin = read(client(data), f"edit/agreement?identity={x}")
    assert "details" in admin


def test_a_flagged_tracklet_said_to_be_the_person_leaves_the_look_first_list(rec, monkeypatch):
    """The review nav's "Looks right" (tools/reviewnav.js): tracklet all_this for the flagged tracklet against the
    person's summary images. The statement holds it in the person, so it is no longer listed; an undo lists it again."""
    data, st, d = rec
    x = st.identity_of(0)
    fake_vectors(monkeypatch, st, groups={2: "odd"})
    c = client(data, "ana")
    assert [i["tracklet"] for i in read(c, f"edit/agreement?identity={x}")["look_first"]] == [2]
    rest = [t for t in read(c, f"edit/thumbs?identities={x}&k=5")["people"][str(x)]["thumbs"] if t not in d[2]]
    out = call(c, "edit/commit", {"level": "tracklet", "action": "all_this", "targets": [2], "seen": {"2": [d[2][0]]},
                                  "identity": x, "rest": rest, "left_open": []})
    got = read(c, f"edit/agreement?identity={st.identity_of(2)}")
    assert got["look_first"] == [] and got["vouched"] == 1
    call(c, "edit/undo", {"answer": out["answer"]})
    assert [i["tracklet"] for i in read(c, f"edit/agreement?identity={x}")["look_first"]] == [2]


def test_suggest_people_and_the_chooser_pool(rec, monkeypatch):
    data, st, d = rec
    fake_vectors(monkeypatch, st, groups={4: st.identity_of(0)})  # the fragment looks like X
    c = client(data, "ana")
    got = read(c, "edit/suggest?tracklets=4")["suggested"]
    assert got and got[0]["identity"] == st.identity_of(0) and known(got[0]["why"]["code"])
    no_internals(got)
    pool = read(c, "edit/people?limit=5")
    assert pool["total"] >= 1 and all(p["n_clear"] >= 40 for p in pool["people"])
    found = read(c, f"edit/people?q=%23{st.identity_of(5)}")  # a search looks at every identity
    assert [p["identity"] for p in found["people"]] == [st.identity_of(5)]
    timed = read(c, "edit/people?t0=55&t1=70")
    assert all(p["t0"] <= 70 and p["t1"] >= 55 for p in timed["people"])
    cam = read(c, "edit/people?camera=cam3")
    assert all("cam3" in p["cameras"] for p in cam["people"])


def test_every_host_keeps_one_chooser_while_it_is_open():
    """Labelers' report (2026-12-08): in a split session's "Who is B?" the list showed "Thinking…", loaded and moved,
    and a click landed on another person. Cause: the session made a new chooser on every redraw (a mark's suggestion,
    the card images, a neighbours check arriving): the search emptied, the lists were asked again and the cards came
    back in a new order under the pointer. The one chooser (tools/chooser.js) is now only reachable through
    keptChooser: a host drawing itself again gets the same element while it is open; a pick or a cancel (or
    closeChooser) closes it, so the next opening starts empty. A search answer for older text never replaces a newer
    one, failed or not."""
    tools = STATIC / "tools"
    src = (tools / "chooser.js").read_text(encoding="utf-8")
    assert "export function keptChooser(holder, key, options)" in src and "export function chooser" not in src
    assert "root.closed = true; given.onPick(c)" in src and "root.closed = true; given.onCancel()" in src
    assert "!kept.el.closed" in src
    search = src[src.index("input.addEventListener('input'"):]
    search = search[:search.index("}, 180);")]
    # the staleness check comes after the request, failed or not, and before anything is drawn
    assert search.index("catch (_)") < search.index("if (input.value.trim() !== q) return;") < search.index("st.found = data.people")
    js = {p.relative_to(STATIC).as_posix(): p.read_text(encoding="utf-8")
          for p in list((STATIC / "pages").glob("*.js")) + list(tools.glob("*.js"))}
    hosts = {name for name, s in js.items() if "from './chooser.js'" in s or "from '../tools/chooser.js'" in s}
    assert {"tools/identity.js", "tools/editbar.js", "tools/session.js", "tools/followup.js", "tools/tracksplit.js",
            "pages/people.js"} <= hosts
    for name in hosts:
        s = js[name]
        assert "keptChooser(" in s and "chooserEl" not in s, name  # no host keeps (or rebuilds) a chooser by hand
        assert not re.search(r"(?<![A-Za-z])chooser\(", s), name


def test_the_chooser_draws_its_cards_once_and_a_drawn_card_never_moves():
    """Labelers' report (2026-12-08, owner approved the fix: "Accepted"): the people seen around that time were drawn
    first and the suggestions, arriving later, were put above them, so every card moved down under the pointer. Now
    the list is held (one placeholder in a reserved card row) until both lists are known or SUGGEST_WAIT_MS passed,
    and drawn once; anything later keeps every drawn card in its place (arranged(): drawn order first, newcomers
    after). A failed request counts as known. Only a quick filter (the person's own act) ranks afresh. Keys pressed
    while the list is held say why. The card images above "Where does it go?" have a slot from the start."""
    tools = STATIC / "tools"
    src = re.sub(r"(?m)^\s*//.*$", "", (tools / "chooser.js").read_text(encoding="utf-8"))
    assert re.search(r"const SUGGEST_WAIT_MS = \d+;", src) and "setTimeout(release, SUGGEST_WAIT_MS)" in src
    draw = src.split("function draw() {")[1].split("\n  }\n")[0]
    held = draw.split("if (st.held) {")[1].split("return;")[0]
    assert "visible = []" in held and "tools.thinking" in held and "card(" not in held  # nothing drawn while held
    after = draw.split("if (st.held) {")[1].split("return;", 1)[1]
    assert "arranged()" in after and "ranked()" not in after and "st.order = visible.map((p) => p.identity)" in after
    arr = src.split("function arranged() {")[1].split("\n  }\n")[0]
    assert arr.index("st.order.filter") < arr.index("list.filter((p) => !drawn.has(p.identity))")
    # both requests end through settled(), success or failure (a failure counts as known), never by drawing directly
    pool = src.split("async function loadPool(reset) {")[1].split("\n  }\n")[0]
    assert pool.index("catch (_)") < pool.index("st.poolKnown = true") < pool.index("settled()")
    sug = src.split("get(`/edit/suggest?")[1].split(";\n")[0]
    assert ".catch(() => { st.suggested = []; })" in sug and "settled()" in sug and "draw()" not in sug
    settled = src.split("const settled = () =>")[1].split("\n")[0]
    assert "st.poolKnown && !st.loading" in settled and "release()" in settled
    # the order is reset only by the person's own filter
    assert src.count("st.order = []") == 1 and src.index("st.order = []") > src.index("st.filters[k] = !st.filters[k]")
    assert "if (root.closed) return;" in draw
    for k in ("'1', '2', '3'", "'+', '='"):
        line = src.split(f"{{ keys: [{k}")[1].split("\n    { keys:")[0]
        assert "st.held ? t('tools.ch.held')" in line, k
    css = (tools / "tools.css").read_text(encoding="utf-8")
    assert re.search(r"\.ch-cards \{[^}]*min-height", css) and re.search(r"\.card-line \{[^}]*min-height", css)
    bar = (tools / "editbar.js").read_text(encoding="utf-8")
    line = bar.split("function cardLine(p) {")[1].split("\n  }\n")[0]
    assert "return null" not in line and "tools.bar.card_coming" in line and "tools.bar.card_none" in line
    for key in ("tools.ch.held", "tools.bar.card_coming", "tools.bar.card_none", "tools.thinking"):
        assert CATALOG[key]["en"] and CATALOG[key]["es"], key

def test_gap_candidates_rank_what_fits_and_leave_out_what_cannot_be_this_person(rec, monkeypatch):
    data, st, d = rec
    x = st.identity_of(0)
    fake_vectors(monkeypatch, st, groups={4: x})
    c = client(data, "ana")
    got = read(c, f"edit/gap?identity={x}&t0=30&t1=40")
    ids = [f["identity"] for f in got["candidates"]]
    assert ids[0] == st.identity_of(4)
    assert all(known(r["code"]) for f in got["candidates"] for r in f["reasons"])
    no_internals(got)
    # "Not the same" records it: then it is never a candidate again
    f = got["candidates"][0]
    call(c, "edit/commit", {"level": "identity", "action": "apart", "targets": [f["identity"]],
                            "seen": [f["tracklets"][0]["det"]], "other": {"identity": x, "seen": [d[1][2]]}})
    assert st.identity_of(4) not in [g["identity"] for g in read(c, f"edit/gap?identity={x}&t0=30&t1=40")["candidates"]]


def test_unassigned_listing_filters_sorts_pages_and_hides_single_images(rec):
    data, st, d = rec
    c = client(data, "ana")
    got = read(c, "edit/unassigned")
    small = {st.identity_of(t) for t in (4, 5, 6)}
    ids = [f["identity"] for f in got["people"]]
    assert set(ids) == small - {st.identity_of(5)} and got["singles_hidden"] == 1
    assert ids == sorted(ids, key=lambda i: -st.identity_summary(i)["n"])
    assert set(f["identity"] for f in read(c, "edit/unassigned?singles=true")["people"]) == small
    assert [f["identity"] for f in read(c, "edit/unassigned?camera=cam3")["people"]] == [st.identity_of(6)]
    assert [f["identity"] for f in read(c, "edit/unassigned?t0=31&t1=38")["people"]] == [st.identity_of(4)]
    page = read(c, "edit/unassigned?limit=1&offset=1&sort=time")
    assert page["total"] == 2 and len(page["people"]) == 1
    f = got["people"][0]
    assert f["tracklets"] and all(x["det"] is not None for x in f["tracklets"]) and f["all_shown"]
    no_internals(got)


def test_no_piece_in_what_a_person_reads():
    """The owner's terminology: tracklet / track / person (identity), never "piece" (nor "pieza") in any language."""
    bad = {k: v for k, v in CATALOG.items() if re.search(r"(piece|pieces|pieza|piezas)", json.dumps(v, ensure_ascii=False), re.I)}
    assert not bad, sorted(bad)
    assert "unassigned people" in CATALOG["tools.frag.selected.other"]["en"]


def test_card_images_and_more_images_follow_one_rule(rec, monkeypatch):
    """A card's images and its "More images" (docs/REDESIGN.md 12.10) are ONE rule (looks._images): one image per
    tracklet first (all of them when they fit), the rest spread over time and cameras, in time order, at most the cap,
    the number not shown said; a person with more tracklets than the cap gets one image of each of `cap` tracklets
    spread over them. A labeler may read it; an unknown person is a 404 with words."""
    data, st, d = rec
    c = client(data, "ana")
    small = st.identity_of(6)  # one tracklet of 30 detections
    f = [x for x in read(c, "edit/unassigned")["people"] if x["identity"] == small][0]
    assert len(f["images"]) == config.LOOK_FRAGMENT_IMAGES and f["all_shown"]
    assert {x["tracklet"] for x in f["images"]} == {6} and [x["t"] for x in f["images"]] == sorted(x["t"] for x in f["images"])
    more = read(c, f"edit/more-images?identity={small}")
    assert len(more["images"]) == config.LOOK_MORE_IMAGES and more["more"] == more["n"] - config.LOOK_MORE_IMAGES
    assert more["tracklets_shown"] == more["n_tracklets"] == 1
    assert all(x["camera"] and x["t"] >= 0 for x in more["images"])
    single = read(c, f"edit/more-images?identity={st.identity_of(5)}")  # one detection: that image, nothing more
    assert len(single["images"]) == 1 and single["more"] == 0
    x = st.identity_of(0)  # the person: four tracklets
    got = looks.more_images(st, x, k=3)  # fewer slots than tracklets: one image of each of 3 tracklets, spread
    assert len(got["images"]) == 3 and got["tracklets_shown"] == 3 and got["n_tracklets"] == 4
    got = looks.more_images(st, x)
    assert got["tracklets_shown"] == 4 and len(got["images"]) == config.LOOK_MORE_IMAGES
    r = c.get("/api/r/tiny/edit/more-images?identity=99999")
    assert r.status_code == 404 and known(r.json()["code"])
    no_internals(more)


def test_strip_step_split_parts_and_track_instant(rec, monkeypatch):
    data, st, d = rec
    c = client(data, "ana")
    s = read(c, "edit/strip?tracklet=0&lo=5&hi=15&n=4")
    assert [x["i"] for x in s["dets"]] == [5, 8, 12, 15]
    # a strip that folds what lies between two images never folds fewer than STRIP_FOLD_MIN: a short stretch comes
    # whole, the kept indices (marks, the place a prompt points at) are always there, a long gap stays folded
    n0 = s["total"]
    assert [x["i"] for x in read(c, "edit/strip?tracklet=0&lo=5&hi=15&n=4&folds=1")["dets"]] == list(range(5, 16))
    got = [x["i"] for x in read(c, f"edit/strip?tracklet=0&lo=0&hi={n0 - 1}&n=2&folds=1&keep=3,{n0 + 5}")["dets"]]
    gaps = [b - a - 1 for a, b in zip(got, got[1:]) if b - a > 1]
    assert {0, 1, 2, 3, n0 - 1} <= set(got) and max(got) == n0 - 1, got  # (3 kept, 1-2 unfolded; a keep outside: ignored)
    assert all(g >= config.STRIP_FOLD_MIN for g in gaps), (got, gaps)
    assert len(got) < n0 or n0 - 5 < config.STRIP_FOLD_MIN, (got, n0)
    assert read(c, f"edit/step?det={d[0][3]}&by=2")["det"] == d[0][5]
    fake_vectors(monkeypatch, st, groups={0: "x"})
    parts = read(c, f"edit/split-parts?tracklet=0&at={d[0][10]},{d[0][20]}")
    assert [p["n"] for p in parts["parts"]] == [10, 10, 10]
    assert len({p["label"] for p in parts["parts"]}) == 1  # they look alike: one label suggested
    assert parts["labels"][0]["suggestion"]["kind"] == "stays"
    no_internals(parts)
    inst = read(c, "edit/track-instant?tracklets=0,1,2&t=15")
    assert sorted(inst["cuts"]) == sorted([d[0][15], d[1][15], d[2][15]])
    assert {x["camera"] for x in inst["lanes"]} == {"cam0", "cam1", "cam2"}


# --------------------------------------------------------------------------- the new answers
def test_painted_split_is_one_answer_and_undo_restores_everything(rec):
    data, st, d = rec
    c = client(data)
    x = st.identity_of(0)
    h0 = state_hash(st)
    body = {"level": "tracklet", "action": "split", "targets": [0], "seen": {"0": [d[0][0], d[0][10], d[0][20]]},
            "identity": x, "rest": [d[1][0], d[2][0]], "at": [d[0][10], d[0][20]],
            "parts": [{"paint": "A", "seen": [d[0][0]]}, {"paint": "B", "seen": [d[0][10]]}, {"paint": "A", "seen": [d[0][20]]}],
            "paints": {"A": {"kind": "stays"}, "B": {"kind": "person", "identity": st.identity_of(6), "seen": [d[6][0]]}}}
    p = call(c, "edit/preview", body)
    assert p["sentence"]["code"] == "edit.effect.split_painted" and state_hash(st) == h0
    out = call(c, "edit/commit", body)
    assert out["answer"] and len({r["answer"] for r in st.log(limit=20) if r["answer"]} & {out["answer"]}) == 1
    assert st.identity_of(st.tracklet_of[d[0][15]]) == st.identity_of(6)            # B went to that person
    assert st.identity_of(st.tracklet_of[d[0][25]]) == st.identity_of(1)            # both A parts stayed
    assert st.identity_of(st.tracklet_of[d[0][5]]) == st.identity_of(1)
    st.verify()
    call(c, "edit/undo", {"answer": out["answer"]})
    assert state_hash(st) == h0
    # a part painted "unusable": that verdict on every detection of the part, in the same answer
    body["paints"]["B"] = {"kind": "unusable"}
    out = call(c, "edit/commit", body)
    assert all(st.flags[x_] & UNUSABLE for x_ in d[0][10:20]) and not st.flags[d[0][9]] & UNUSABLE
    call(c, "edit/undo", {"answer": out["answer"]})
    assert state_hash(st) == h0
    # no mark painted differently: the whole tracklet painted "stays" = one person all the way
    one = {**body, "at": [], "parts": [{"paint": "A", "seen": [d[0][0]]}], "paints": {"A": {"kind": "stays"}}}
    out = call(c, "edit/commit", one)
    assert out["result"]["code"] == "edit.result.split_painted"
    st.verify()


def test_a_split_states_things_about_its_tracklet_only(rec):
    """Owner, 2026-12-03: a split records statements about the tracklet being split (its parts, the person a part stays
    with and the person a part goes to, each as shown in the session) - never about the rest of the person on the screen, which stands for the person as it was,
    mistakes included. The case: tracklet 3 (person X) really turns into Y at t 45 but is not split yet; a split of
    tracklet 0 sends part of it to Y with an image of 3's later part among the rest; splitting 3 afterwards, its later
    part to Y as well, meets no earlier answer."""
    data, st, d = rec
    c = client(data)
    x, y = st.identity_of(0), st.identity_of(6)
    first = {"level": "tracklet", "action": "split", "targets": [0], "seen": {"0": [d[0][0], d[0][15]]},
             "identity": x, "rest": [d[1][0], d[2][0], d[3][2], d[3][7]], "at": [d[0][10]],
             "parts": [{"paint": "A", "seen": [d[0][0]]}, {"paint": "B", "seen": [d[0][15]]}],
             "paints": {"A": {"kind": "stays", "seen": [d[1][0]]}, "B": {"kind": "person", "identity": y, "seen": [d[6][0]]}}}
    out = call(c, "edit/commit", first)
    assert st.identity_of(st.tracklet_of[d[0][15]]) == y and st.identity_of(st.tracklet_of[d[0][5]]) == x
    assert st.identity_of(1) == x and st.identity_of(3) == x  # the rest stays the person (the partition)
    allowed = set(d[0]) | {d[6][0], d[1][0]}  # the split tracklet, and each person (stays / goes to) as shown
    for row in st.log(limit=50):
        if row["answer"] == out["answer"] and row["kind"] in ("member", "tracklet_cut", "one_object"):
            assert set(edits.seen_of(row)) <= allowed, row["kind"]
    st.verify()
    second = {"level": "tracklet", "action": "split", "targets": [3], "seen": {"3": [d[3][2], d[3][7]]},
              "identity": x, "rest": [d[1][0], d[2][0]], "at": [d[3][5]],
              "parts": [{"paint": "A", "seen": [d[3][2]]}, {"paint": "B", "seen": [d[3][7]]}],
              "paints": {"A": {"kind": "stays"}, "B": {"kind": "person", "identity": y, "seen": [d[6][0]]}}}
    p = call(c, "edit/preview", second)
    assert not p["against"] and not p["needs_choice"] and not p["blocked"]
    call(c, "edit/commit", second)
    assert st.identity_of(st.tracklet_of[d[3][7]]) == y and st.identity_of(st.tracklet_of[d[3][2]]) == x
    st.verify()


def test_old_splits_are_narrowed_to_their_tracklet(rec):
    """A split recorded before 2026-12-03 compared its parts with the rest of the person; the one-off narrowing
    (State.narrow_split_statements) leaves only what is about the split tracklet, keeps the old sides in the row,
    changes nothing else, and finds nothing on a second run."""
    data, st, d = rec
    x, y = st.identity_of(0), st.identity_of(6)
    rest = [d[1][0], d[2][0], d[3][2]]
    side = lambda i, seen: {"tracklets": None, "identity": i, "seen": seen}  # noqa: E731
    old = [{"action": "cut", "tracklet": 0, "at": [d[0][10]], "seen": [d[0][0], d[0][10], d[0][15]],
            "then_moves": True},
           {"action": "not_belong", "a": side(x, [d[0][15]]), "b": side(x, rest + [d[0][0]])},
           {"action": "belong", "a": side(x, [d[0][0]]), "b": side(x, rest)},
           {"action": "belong", "a": side(x, [d[0][15]]), "b": side(y, [d[6][0]])}]
    ans = st.commit(old, "ana", accept=True)
    rows = {r["id"]: r for r in st.log(limit=20) if r["answer"] == ans.answer and r["kind"] == "member"}
    dry = st.narrow_split_statements("test", dry_run=True)
    assert len(dry["narrowed"]) == 2 and st.log(limit=1)[0]["kind"] != "narrow"  # a dry run writes nothing
    st.narrow_split_statements("test")
    st.verify()
    fam = {int(st.tracklet_of[d[0][0]]), int(st.tracklet_of[d[0][15]])}
    after = {r["id"]: r for r in st.log(limit=30) if r["id"] in rows}
    for sid, r in after.items():
        p = r["payload"]
        if p["b"]["identity"] == y:  # the destination as shown: untouched
            assert r["status"] == rows[sid]["status"] and "narrowed" not in p
            continue
        assert p["narrowed"]["b_before"]["seen"] == rows[sid]["payload"]["b"]["seen"]
        assert all(int(st.tracklet_of[q]) in fam for q in p["b"]["seen"])
        assert (r["status"] == "retracted") == (not p["b"]["seen"])
        for e in st.edges_of_evidence(sid):
            assert {e["ta"], e["tb"]} <= fam
    assert st.identity_of(st.tracklet_of[d[0][15]]) == y and st.identity_of(1) == x
    assert not st.narrow_split_statements("test", dry_run=True)["narrowed"]


def test_track_split_at_a_moment_is_one_answer_and_undo_restores_it(rec):
    data, st, d = rec
    c = client(data)
    x = st.identity_of(0)
    h0 = state_hash(st)
    targets = [0, 1, 2]
    inst = read(c, "edit/track-instant?tracklets=0,1,2&t=15")
    body = {"level": "tracklet", "action": "split_track", "targets": targets, "identity": x, "at_t": 15,
            "at": inst["cuts"], "seen": {str(t): [d[t][2], d[t][25]] for t in targets}, "rest": [d[3][2]]}
    p = call(c, "edit/preview", body)
    assert p["sentence"]["code"] == "edit.effect.split_track" and state_hash(st) == h0
    out = call(c, "edit/commit", body)
    before = {st.identity_of(st.tracklet_of[d[t][2]]) for t in targets}
    after = {st.identity_of(st.tracklet_of[d[t][25]]) for t in targets}
    assert len(before) == 1 and len(after) == 1 and before != after                 # cut in every camera at once
    # the rest of the person on screen is not the later part (its only link was to the later part: now alone)
    assert st.identity_of(st.tracklet_of[d[3][2]]) not in after
    st.verify()
    call(c, "edit/undo", {"answer": out["answer"]})
    assert state_hash(st) == h0
    # a stale page: the cuts it showed are not the server's
    bad = call(c, "edit/preview", {**body, "at": [d[0][3]]}, status=409)
    assert bad["code"] == "edit.stale"
    # the later part given to a person, in the same answer
    out = call(c, "edit/commit", {**body, "other": {"identity": st.identity_of(6), "seen": [d[6][1]]}})
    assert st.identity_of(st.tracklet_of[d[1][25]]) == st.identity_of(st.tracklet_of[d[6][1]])
    assert out["result"]["code"] == "edit.result.split_track_to"
    st.verify()


# --------------------------------------------------------------------------- access
def test_a_labeler_reaches_every_page_read_and_sees_no_internals(rec, monkeypatch):
    data, st, d = rec
    fake_vectors(monkeypatch, st)
    ana = client(data, "ana")
    x = st.identity_of(0)
    for route in (f"edit/verdicts?dets={d[0][0]}", f"edit/step?det={d[0][0]}&by=1", "edit/strip?tracklet=0",
                  f"edit/thumbs?identities={x}", f"edit/agreement?identity={x}", "edit/suggest?tracklets=4",
                  "edit/people", f"edit/gap?identity={x}&t0=30&t1=40", "edit/unassigned",
                  f"edit/split-parts?tracklet=0&at={d[0][10]}", "edit/track-instant?tracklets=0,1&t=10"):
        no_internals(read(ana, route))
    other = TestClient(create_app(data), follow_redirects=False)
    assert other.get("/api/r/tiny/edit/unassigned").status_code in (401, 303)


def test_two_painted_labels_told_apart_are_stated_apart_in_the_same_answer(rec):
    """Parts B and D painted with two different 'unknown' labels and not adjacent: the answer states them apart (the
    State validates each action after the cut of the same answer, so the parts can be named)."""
    data, st, d = rec
    x = st.identity_of(0)
    marks = [d[0][8], d[0][15], d[0][22]]
    body = {"level": "tracklet", "action": "split", "targets": [0], "seen": {"0": [d[0][0]] + marks}, "identity": x,
            "rest": [d[1][0]], "at": marks,
            "parts": [{"paint": "A", "seen": [d[0][0]]}, {"paint": "B", "seen": [d[0][8]]},
                      {"paint": "A", "seen": [d[0][15]]}, {"paint": "C", "seen": [d[0][22]]}],
            "paints": {"A": {"kind": "stays"}, "B": {"kind": "unknown"}, "C": {"kind": "unknown"}}}
    reqs, _ = edits.parse(body)
    acts, _ = edits.translate(st, reqs)
    apart = [a for a in acts if a["action"] == "not_belong" and set(a["a"]["seen"]) == {d[0][8]}
             and set(a["b"]["seen"]) == {d[0][22]}]
    assert apart
    c = client(data)
    out = call(c, "edit/commit", {**body, "accept": True})
    assert len({st.identity_of(st.tracklet_of[k]) for k in (d[0][0], d[0][8], d[0][22])}) == 3
    assert st.identity_of(st.tracklet_of[d[0][15]]) == st.identity_of(st.tracklet_of[d[0][0]])
    call(c, "edit/undo", {"answer": out["answer"]})
    st.verify()
