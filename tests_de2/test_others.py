"""What happens to the others (docs/REDESIGN.md 15): one partition of the identity a person moved something out of,
realised by withdrawing exactly the machine links that cross it. The defaults are the released rules (an answer
without choices is the released answer, link for link); a choice per group changes them; nothing is ever written about
a tracklet the person did not see; undo and redo are exact; a commit on groups the page never showed is stale."""
import json
from collections import defaultdict

import numpy as np
import pytest

from de2 import edits
from de2.state import EditError, NeedsAccept, Stale, State, min_separation
from synthetic import make_tiny, make_workspace, state_hash

CATALOG = json.loads((__import__("de2.web.app", fromlist=["STATIC"]).STATIC / "i18n.json").read_text(encoding="utf-8"))

# Person X = 0..5. 1 is what moves; 0 and 2 are the rest seen; 3-4 hang on 1 alone; 5 is linked to 1 strongly and to
# 0 weakly (a minimum cut would carry it along); 6 later, alone (another person).
SPANS = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29), (2, 20, 29), (1, 40, 49)]
EDGES = [(0, 1, 0.9), (1, 2, 0.9), (0, 2, 0.8), (1, 3, 0.9), (3, 4, 0.9), (1, 5, 0.9), (5, 0, 0.3)]


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


def known(code):
    return code in CATALOG or f"{code}.other" in CATALOG


def scene(tmp_path, edges=EDGES):
    return make_tiny(tmp_path, SPANS, edges=edges)


def move(st, d, t=1, rest=(0, 2), others=None, exact=False, other=None, person=None):
    body = {"level": "tracklet", "action": "belongs" if other is not None else "not_this", "targets": [t],
            "seen": {str(t): [d[t][1]]}, "identity": st.identity_of(t), "rest": [d[r][1] for r in rest],
            "card": [d[r][1] for r in rest]}  # the page shows the person's card with the move (edits._person_side)
    if other is not None:
        body["other"] = {"identity": st.identity_of(other), "seen": [d[other][1]]}
    if others is not None:
        body["others"] = others
        body["others_exact"] = exact
    if person is not None:
        body["others_seen"] = list(person)
    return body


def meaning(st):
    """The partition and the active links (what a state means), without the statements' wording (a page that showed
    the section records its choices in the action; an old page does not)."""
    with st.lock:
        first = {t: int(st.dets_of(t)[0]) for t in st._tracklets}
        idents = sorted(sorted(first[t] for t in st._members[i]) for i in st._identities)
        links = sorted((e.kind, e.a, e.b, e.source, e.active) for e in st._edges.values())
    return idents, links


def groups(pv):
    return {g["reason"]: g for g in (pv.get("others") or {}).get("groups", [])}


def test_one_tracklet_with_nothing_linked_shows_no_section(tmp_path):
    st, d = make_tiny(tmp_path, SPANS[:3], edges=[(0, 1, 0.9), (1, 2, 0.9), (0, 2, 0.9)])
    pv = edits.preview(st, move(st, d, others={}), "u")
    assert pv["others"] is None  # today's experience unchanged


def test_groups_formed_by_evidence_with_defaults_and_options(tmp_path):
    st, d = scene(tmp_path)
    h = state_hash(st)
    pv = edits.preview(st, move(st, d, others={}), "u")
    assert state_hash(st) == h
    g = groups(pv)
    assert set(g) == {"only_through", "mostly_through"}
    only, mostly = g["only_through"], g["mostly_through"]
    assert (only["tracklets"], only["default"], only["choice"]) == (2, "unassoc", "unassoc")
    # no link holds 3-4 to X except through 1: "stay" is the person's own statement against X's summary images, so
    # it waits for those on the screen
    assert only["options"] == ["follow", "unassoc"] and only["stay_person"] and not mostly.get("stay_person")
    assert (mostly["tracklets"], mostly["default"]) == (1, "unassoc")
    assert mostly["options"] == ["follow", "stay", "unassoc"]  # 5 has its own (weak) link to 0
    assert all(known(x["sentence"]["code"]) for x in g.values())
    assert [known(n["code"]) for n in pv["others"]["summary"]] == [True] * len(pv["others"]["summary"])
    assert all(len(x["samples"]) >= 1 and x["rows"] for x in g.values())


def test_defaults_are_the_released_answer_link_for_link(tmp_path):
    """The partition with every default = the released rule (minimum cut + what it would carry along withdrawn)."""
    st, d = scene(tmp_path)
    i = st.identity_of(1)
    with st.lock:
        nodes, es = st._identity_graph(i)
    S, T = [1], [0, 2]
    cut = min_separation(nodes, es, S, T, lambda x: st.tracklet_summary(x)["n"], "a")
    gone = {e.id for e in cut}
    adj = defaultdict(list)
    for u, v, e in es:
        if e.id not in gone:
            adj[u].append(v)
            adj[v].append(u)
    part, todo = {1}, [1]
    while todo:
        for v in adj[todo.pop()]:
            if v not in part:
                part.add(v)
                todo.append(v)
    carried = {e.id for u, v, e in es if e.id not in gone and (u in {1}) != (v in {1}) and u in part and v in part}
    out = edits.commit(st, move(st, d), "u")  # an old page: no section, no choices
    cut_by = {e.id for e in st._edges.values() if e.cut_by == out["answer"]}
    assert cut_by == gone | carried
    assert len({st.identity_of(t) for t in (3, 4)}) == 1 and st.identity_of(3) not in {st.identity_of(1), st.identity_of(0)}
    assert out["raised"]  # an old page: fall-off prompts as released
    st.verify()


def test_follow_keeps_links_writes_nothing_for_unseen_and_undo_redo_are_exact(tmp_path):
    st, d = scene(tmp_path)
    h0 = state_hash(st)
    pv = edits.preview(st, move(st, d, others={}), "u")
    keys = {x["reason"]: x["key"] for x in pv["others"]["groups"]}
    choice = {keys["only_through"]: "follow", keys["mostly_through"]: "stay"}
    pv2 = edits.preview(st, move(st, d, others=choice), "u")
    g2 = groups(pv2)
    assert g2["only_through"]["choice"] == "follow" and g2["mostly_through"]["choice"] == "stay"
    assert g2["only_through"]["outcome"]["moved"]["tracklets"] == 2
    out = edits.commit(st, move(st, d, others=choice, exact=True), "u")
    assert st.identity_of(3) == st.identity_of(4) == st.identity_of(1) != st.identity_of(0)
    assert st.identity_of(5) == st.identity_of(0)
    assert out["raised"] == []  # the section was shown: no fall-off prompt
    # nothing human about 3, 4, 5: the answer's own edges touch only what the person saw (1, 0, 2)
    rows = [e for e in st._edges.values() if e.evidence is not None and e.source == "human" and
            st.evidence(e.evidence)["answer"] == out["answer"]]
    assert rows and all({e.ta, e.tb} <= {0, 1, 2} for e in rows)
    row = st.evidence(out["answer"])
    rec = row["result"]["others"]
    assert rec["follow_n"] == 2 and rec["unassoc_n"] == 0 and {g["choice"] for g in rec["groups"]} == {"follow", "stay"}
    h1 = state_hash(st)
    st.verify()
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h0
    st.verify()
    undo_row = st.log(limit=1)[0]["id"]
    st.undo(undo_row, "u")  # redo: the decided sets, not the groups as they would be formed now
    assert state_hash(st) == h1
    st.verify()


def test_unassigned_pieces_keep_their_links_among_themselves(tmp_path):
    st, d = scene(tmp_path)
    edits.commit(st, move(st, d, others={}), "u")
    assert st.identity_of(3) == st.identity_of(4)  # one piece, as the machine had it


def test_a_commit_on_groups_the_page_never_showed_is_stale(tmp_path):
    st, d = scene(tmp_path)
    pv = edits.preview(st, move(st, d, others={}), "u")
    keys = [x["key"] for x in pv["others"]["groups"]]
    h = state_hash(st)
    with pytest.raises(Stale):
        edits.commit(st, move(st, d, others={keys[0]: "unassoc"}, exact=True), "u")  # one group missing
    with pytest.raises(Stale):
        edits.commit(st, move(st, d, others={**{k: "unassoc" for k in keys}, "deadbeef0000": "follow"}, exact=True),
                     "u")
    with pytest.raises(EditError):
        edits.commit(st, move(st, d, others={k: "elsewhere" for k in keys}, exact=True), "u")  # no such choice
    assert state_hash(st) == h


def test_a_group_held_by_an_earlier_answer_defaults_to_stay_and_its_override_meets_the_resolver(tmp_path):
    # 7 is linked by the machine to 1 and by a person to 0 (an earlier answer)
    spans = SPANS + [(3, 20, 29)]
    st, d = make_tiny(tmp_path, spans, edges=EDGES + [(1, 7, 0.9)])
    x = st.identity_of(0)
    edits.commit(st, {"level": "tracklet", "action": "all_this", "targets": [7], "seen": {"7": [d[7][1]]},
                      "identity": x, "rest": [d[0][1]]}, "ann")
    pv = edits.preview(st, move(st, d, others={}), "u")
    g = groups(pv)
    assert g["held"]["default"] == "stay" and g["held"]["held_by"][0]["author"] == "ann"
    key = g["held"]["key"]
    pv2 = edits.preview(st, move(st, d, others={key: "follow"}), "u")
    items = [i for i in pv2["against"] if i.get("group") == key]
    assert items and items[0]["kind"] == "statement"  # the resolver, under the group it is about
    shown = {x["key"]: x["choice"] for x in pv2["others"]["groups"]}
    with pytest.raises(NeedsAccept):
        edits.commit(st, move(st, d, others=shown, exact=True), "u")
    body = dict(move(st, d, others=shown, exact=True), accept=pv2["accept"])
    out = edits.commit(st, body, "u")
    assert st.identity_of(7) == st.identity_of(1) != st.identity_of(0)
    assert out["superseded"] and out["superseded"][0]["author"] == "ann"
    st.verify()


def test_random_worlds_defaults_equal_released(tmp_path):
    """On synthetic worlds: every not_this with the section's defaults gives the same state as without the section
    (the released rule), and the preview changes nothing."""
    with_groups = 0
    for seed in range(4):
        ws, st, truth = make_workspace(tmp_path / f"a{seed}", seed=seed, n_people=6)
        _, st2, _ = make_workspace(tmp_path / f"b{seed}", seed=seed, n_people=6)
        rng = np.random.default_rng(seed)
        for _ in range(6):
            ids = [i for i in st.identities() if i["n_tracklets"] >= 3]
            if not ids:
                break
            i = ids[int(rng.integers(len(ids)))]["id"]
            tls = st.tracklets_of(i)
            t = int(tls[int(rng.integers(len(tls)))])
            rest = [x for x in tls if x != t][:3]
            body = {"level": "tracklet", "action": "not_this", "targets": [t], "seen": {str(t): [int(st.dets_of(t)[0])]},
                    "identity": i, "rest": [int(st.dets_of(x)[0]) for x in rest],
                    "card": [int(st.dets_of(x)[0]) for x in rest]}
            h = state_hash(st)
            try:
                pv = edits.preview(st, {**body, "others": {}}, "u")
            except EditError:
                continue
            assert state_hash(st) == h
            shown = {g["key"]: g["choice"] for g in (pv["others"] or {}).get("groups", [])}
            with_groups += bool(shown)
            try:
                edits.commit(st, {**body, "others": shown, "others_exact": True, "accept": True}, "u")
                edits.commit(st2, {**body, "accept": True}, "u")
            except EditError:
                continue
            assert meaning(st) == meaning(st2)
        st.verify()
    assert with_groups >= 3  # the comparison is about answers that had others


def test_the_rest_falling_apart_is_its_own_group_shown_never_hidden(tmp_path):
    """1 was the only link between {0} and {2, 3}. The smaller part becomes its own person (the released outcome): one
    group, said as what only the moved held (the same kind as a piece hanging on it: the person decides from what it
    shows, not from which images they were shown - owner, 2026-12-07); every option the links allow is offered:
    'follow' (a machine link to 1), "Still" (the part's images and the person's summary images are shown)."""
    spans = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)]
    st, d = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9)])
    pv = edits.preview(st, move(st, d, rest=(0, 2), others={}, person=[d[2][4]]), "u")  # 2-3 keep the person
    g = groups(pv)
    assert set(g) == {"only_through"}
    rs = g["only_through"]
    # (0 is one of the card images the answer names: it can never go with what moved - see the tests below)
    assert rs["options"] == ["stay", "unassoc"] and rs["tracklets"] == 1 and known(rs["sentence"]["code"])
    out = edits.commit(st, move(st, d, rest=(0, 2), others={rs["key"]: "unassoc"}, exact=True), "u")
    assert len({st.identity_of(t) for t in (0, 1, 2)}) == 3 and st.identity_of(2) == st.identity_of(3)
    assert out["raised"] == []
    st.verify()


def _falling_apart(tmp_path, card):
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)], edges=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9)])
    body = dict(move(st, d, rest=(0, 2), others={}, person=[d[2][4]]), card=[d[t][1] for t in card])
    return st, d, body


def test_a_part_only_on_the_screen_follows_what_moved_when_the_person_says_so(tmp_path):
    """The person's choice for a group is what happens to it. 0 is a part of the rest that 1 alone held, and one of
    its images is on the screen as the person (not a card image: where the person is, not a statement). "Goes with
    what I moved" then moves it with 1 - the image on the screen does not stand against the person's own choice (felix
    12-23, 2026-12-08: the preview failed with "no link to cut", or the part was silently left behind). Nothing human
    is written about it; undo is exact."""
    st, d, body = _falling_apart(tmp_path, card=(2,))
    h0 = state_hash(st)
    rs = groups(edits.preview(st, body, "u"))["only_through"]
    assert rs["options"] == ["follow", "stay", "unassoc"] and not rs["said_apart"]
    chosen = dict(body, others={rs["key"]: "follow"})
    pv = edits.preview(st, chosen, "u")
    assert not pv["blocked"] and groups(pv)["only_through"]["choice"] == "follow" and state_hash(st) == h0
    out = edits.commit(st, dict(chosen, others_exact=True), "u")
    assert st.identity_of(0) == st.identity_of(1) != st.identity_of(2) == st.identity_of(3)
    human = [e for e in st._edges.values() if e.source == "human" and 0 in (e.ta, e.tb)]
    assert not human  # nothing a person said is recorded about 0
    st.verify()
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h0


def test_a_part_holding_a_card_image_never_goes_with_what_moved(tmp_path):
    """The answer says what moved is NOT the person on the card images: a part holding one of them cannot also go
    with what moved (the answer would contradict itself). The option is not offered, the page is told why, and a
    request that asks for it anyway is refused - never applied differently from what the page showed."""
    st, d, body = _falling_apart(tmp_path, card=(0, 2))
    h0 = state_hash(st)
    rs = groups(edits.preview(st, body, "u"))["only_through"]
    assert rs["options"] == ["stay", "unassoc"] and rs["said_apart"] and known("edit.others.cant.said")
    with pytest.raises(EditError) as err:
        edits.preview(st, dict(body, others={rs["key"]: "follow"}), "u")
    assert err.value.code == "edit.others_choice" and state_hash(st) == h0


def test_every_offered_choice_previews_and_commits_as_chosen(tmp_path):
    """In random worlds, with random card images and images on the screen: every option a group offers can be
    chosen - the preview never fails, and the commit puts the group where the choice said (with what moved, or not)."""
    rng = np.random.default_rng(7)
    tried = 0
    for w in range(200):
        n = int(rng.integers(4, 8))
        spans = [(t % 4, 0, 9) if t < 4 else (t % 4, 20, 29) for t in range(n)]
        edges = [(int(a), int(b), 0.9) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.45]
        base = tmp_path / f"w{w}"
        st, d = make_tiny(base, spans, edges=edges)
        x = st.identity_of(1)
        rest = [t for t in range(n) if t != 1 and st.identity_of(t) == x]
        if not rest:
            continue
        card = [t for t in rest if rng.random() < 0.5] or rest[:1]
        body = dict(move(st, d, rest=rest, others={}, person=[d[card[0]][4]]), card=[d[t][1] for t in card])
        pv = edits.preview(st, body, "u")
        for g in (pv.get("others") or {}).get("groups", []):
            for c in g["options"]:
                tried += 1
                st2, d2 = make_tiny(base / f"{g['key']}{c}", spans, edges=edges)
                chosen = dict(body, others={g["key"]: c})
                pv2 = edits.preview(st2, chosen, "u")  # never a server failure
                if pv2["blocked"] or pv2["against"]:
                    continue
                mem = [r["tracklet"] for r in g["rows"]]
                edits.commit(st2, chosen, "u")
                with_moved = [st2.identity_of(t) == st2.identity_of(1) for t in mem]
                assert all(with_moved) if c == "follow" else not any(with_moved), (w, g["reason"], c)
                st2.verify()
    assert tried > 80


def test_what_only_the_moved_held_is_one_group_per_piece_largest_first_and_the_largest_part_keeps_the_name(tmp_path):
    """1 joins three things and nothing else does: {0} (the rest the person saw), {2, 3} and {4} (the person saw none
    of them). Each is its own group of one kind, largest first; the largest part ({2, 3}) stays the person - sizes are
    what the person can see, which images they were shown is not (owner, 2026-12-07) - and keeps the number."""
    spans = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (4, 0, 4)]
    st, d = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9), (1, 4, 0.9)])
    x = st.identity_of(0)
    pv = edits.preview(st, move(st, d, rest=(0,), others={}), "u")
    gs = pv["others"]["groups"]
    pieces = [g for g in gs if g["reason"] == "only_through"]
    assert [g["tracklets"] for g in pieces] == [1, 1] and [g["dets"] for g in pieces] == [10, 5]  # {0}, {4}
    # ({0} holds the card image the answer names: it cannot go with what moved; {4} can)
    assert all(g["default"] == "unassoc" for g in pieces) and ["follow" in g["options"] for g in pieces] == [False, True]
    assert {g["reason"] for g in gs} - {"only_through"} <= {"linked"}  # {2, 3}: the person, linked to 1 as well
    out = edits.commit(st, move(st, d, rest=(0,), others={g["key"]: g["choice"] for g in gs}, exact=True), "u")
    assert len({st.identity_of(t) for t in (0, 1, 2, 4)}) == 4 and st.identity_of(2) == st.identity_of(3) == x
    st.verify()
    h = state_hash(st)
    edits.undo(st, out["answer"], "u")
    assert len({st.identity_of(t) for t in range(5)}) == 1 and state_hash(st) != h
    st.verify()


def test_a_recorded_direction_holds_against_machine_rules(tmp_path):
    """Non-default choices: no machine rule re-joins across the direction (its machine `different`s), while a person's
    later join overrides it."""
    st, d = scene(tmp_path / "a")
    pv = edits.preview(st, move(st, d, others={}), "u")
    keys = {x["reason"]: x["key"] for x in pv["others"]["groups"]}
    choice = {keys["only_through"]: "follow", keys["mostly_through"]: "stay"}
    edits.commit(st, move(st, d, others=choice, exact=True), "u")
    # a machine rule proposing 5 back to 1 (across the direction) is refused; a person's join is not
    out = st.add_machine_edges("machine:test", [(d[5][1], d[4][1], 0.9)], checks=True)
    assert st.identity_of(5) != st.identity_of(4) and out.changes.get("skipped")
    st.verify()


def test_the_number_and_name_follow_the_rest_the_person_saw(tmp_path):
    """What moves (1 + the one that follows it) is larger than what stays (0): the person keeps its id and label."""
    spans = [(0, 0, 4), (1, 0, 29), (2, 0, 2)]
    st, d = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9), (1, 2, 0.9)])
    x = st.identity_of(0)
    edits.commit(st, {"level": "identity", "action": "rename", "targets": [x], "label": "Ana"}, "u")
    pv = edits.preview(st, move(st, d, rest=(0,), others={}), "u")
    key = pv["others"]["groups"][0]["key"]
    pv = edits.preview(st, move(st, d, rest=(0,), others={key: "follow"}), "u")
    assert "edit.others.name_stays" in [n["code"] for n in pv["others"]["summary"]]
    edits.commit(st, move(st, d, rest=(0,), others={key: "follow"}, exact=True), "u")
    assert st.identity_of(0) == x and st.identity_summary(x)["label"] == "Ana"
    assert st.identity_of(1) == st.identity_of(2) != x
    st.verify()


def test_still_the_person_is_the_persons_own_statement_over_the_images_seen(tmp_path):
    spans = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)]
    st, d = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9)])
    h0 = state_hash(st)
    rs = groups(edits.preview(st, move(st, d, rest=(0, 2), others={}), "u"))["only_through"]
    # (0 is a card image: never "follow"; the summary images are not shown yet: no "Still")
    assert rs["options"] == ["unassoc"] and rs["still_why"] == "card"
    card = [d[0][4], d[2][4], d[1][4]]
    pv = edits.preview(st, move(st, d, rest=(0, 2), others={}, person=card), "u")
    rs = groups(pv)["only_through"]
    assert rs["options"] == ["stay", "unassoc"] and rs["still_why"] is None
    out = edits.commit(st, move(st, d, rest=(0, 2), others={rs["key"]: "stay"}, exact=True, person=card), "u")
    assert st.identity_of(0) == st.identity_of(2) == st.identity_of(3) != st.identity_of(1)
    rows = [r for r in st.log(limit=10) if r.get("answer") == out["answer"]]
    still = [r for r in rows if (r["payload"].get("action") or {}).get("still")]
    assert len(still) == 1 and still[0]["source"] == "human"
    # the part's images shown in its box and the person's summary images in the main part - not the rest sample
    assert set(still[0]["payload"]["a"]["seen"]) == {x["det"] for x in rs["samples"]}
    main = set(card) & {d[k][4] for k in (0, 2)}
    assert set(still[0]["payload"]["b"]["seen"]) and set(still[0]["payload"]["b"]["seen"]) <= main
    h1 = state_hash(st)
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h0
    st.undo(st.log(limit=1)[0]["id"], "u")
    assert state_hash(st) == h1
    st.verify()


def test_stay_for_what_only_the_moved_held_is_the_persons_own_statement(tmp_path):
    """A group nothing holds to the person but what moved: "Stay" is offered all the same (owner, 2026-12-03: "I'm
    visually inspecting them and I do want to stay"), as the person's own statement made of the group's images shown
    in its box and the rest of the person on the screen; undo and redo are exact."""
    st, d = scene(tmp_path)
    h0 = state_hash(st)
    # the person's summary images are not on the screen yet: not offered, and why
    only = groups(edits.preview(st, move(st, d, others={}), "u"))["only_through"]
    assert "stay" not in only["options"] and only["still_why"] == "card" and only["stay_person"]
    card = [d[0][4], d[2][4], d[1][4], d[3][4]]  # as the page shows them: one in what moves, one in the group itself
    pv = edits.preview(st, move(st, d, others={}, person=card), "u")
    only = groups(pv)["only_through"]
    assert only["options"] == ["follow", "stay", "unassoc"] and only["stay_said"]
    shown = {x["det"] for x in only["samples"]}
    choice = {g["key"]: g["choice"] for g in pv["others"]["groups"]} | {only["key"]: "stay"}
    out = edits.commit(st, move(st, d, others=choice, exact=True, person=card), "u")
    assert st.identity_of(3) == st.identity_of(4) == st.identity_of(0) != st.identity_of(1)
    rows = [r for r in st.log(limit=10) if r.get("answer") == out["answer"]]
    [still] = [r for r in rows if (r["payload"].get("action") or {}).get("still")]
    assert still["source"] == "human" and set(still["payload"]["a"]["seen"]) == shown
    # only the summary images in what stays the person - never the rest sample (d[0][1], d[2][1])
    assert set(still["payload"]["b"]["seen"]) == {d[0][4], d[2][4]}
    h1 = state_hash(st)
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h0
    st.undo(st.log(limit=1)[0]["id"], "u")
    assert state_hash(st) == h1
    st.verify()


def test_a_track_split_shows_what_happens_to_the_others_and_undoes_exactly(tmp_path):
    """The later part of a track leaves; tracklet 4 hangs on that later part alone: a group (unassigned by default),
    the same partition machinery as a move (the cut does not separate the parts by a minimum cut of its own first)."""
    from de2 import looks
    spans = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 12, 20)]
    st, d = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9), (1, 4, 0.9)])
    x = st.identity_of(0)
    h0 = state_hash(st)
    cuts = looks.track_cuts(st, [0, 1, 2], 5)
    body = {"level": "tracklet", "action": "split_track", "targets": [0, 1, 2], "identity": x, "at_t": 5,
            "at": list(cuts.values()), "seen": {str(t): [d[t][2], d[t][8]] for t in (0, 1, 2)}, "rest": [d[3][2]],
            "others": {}}
    pv = edits.preview(st, body, "u")
    g = groups(pv)
    assert "only_through" in g and g["only_through"]["default"] == "unassoc"
    out = edits.commit(st, {**body, "others": {x["key"]: x["choice"] for x in pv["others"]["groups"]},
                            "others_exact": True}, "u")
    assert st.identity_of(4) not in (st.identity_of(0), st.identity_of(st.tracklet_of[d[1][8]]))
    st.verify()
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h0
    st.verify()


def test_the_direction_is_machine_evidence_a_person_overrides_it_and_undo_removes_it(tmp_path):
    """docs/REDESIGN.md 15.1: one machine `different` (source machine:direction) per withdrawn link, owned by the answer;
    not human evidence (no footprint, never an earlier answer in a preview); a person's later join across it is not
    asked about (it gives way like any machine `different`); undo removes it."""
    st, d = scene(tmp_path)
    out = edits.commit(st, move(st, d, others={}), "u")  # defaults: 3-4 (and 5) become unassigned
    dirs = [e for e in st._edges.values() if e.source == State.DIRECTION]
    assert dirs and all(e.kind == "different" and e.active and e.evidence == out["answer"] for e in dirs)
    assert len(dirs) == len({(min(e.a, e.b), max(e.a, e.b)) for e in st._edges.values()
                             if e.cut_by == out["answer"] and e.kind == "same"})
    assert st._footprint(out["answer"]) is not None  # the person's own different is there...
    assert all(e.source != "human" for e in dirs)  # ...the direction is not human
    piece, person = st.identity_of(5), st.identity_of(0)  # 5 was linked to 0: a direction edge lies between
    req = {"level": "identity", "action": "same_as", "targets": [piece], "seen": [d[5][1]],
           "other": {"identity": person, "seen": [d[0][1]]}}
    pv = edits.preview(st, req, "v")
    assert not [x for x in pv["against"] if x["kind"] in ("statement", "chain")]  # no 'machine answer' to arbitrate
    j = edits.commit(st, req, "v")
    assert st.identity_of(5) == st.identity_of(0)
    assert any(not e.active and e.cut_by == j["answer"] for e in st._edges.values() if e.source == State.DIRECTION)
    edits.undo(st, j["answer"], "v")
    edits.undo(st, out["answer"], "u")
    assert not [e for e in st._edges.values() if e.source == State.DIRECTION and e.active]
    st.verify()


def test_a_move_states_only_about_the_persons_card_the_rest_on_screen_says_where_the_person_is(tmp_path):
    """"Not this person" is said against the person AS SHOWN WITH IT - their card images (edits._person_side) - never
    against the rest of the person on the screen, which stood for the person as it was, mistakes included (felix
    12-22, 2026-12-07: a tracklet of the moved body shown inside the person became a human `different` from it). The
    rest still says where the person is: the partition is the same as when the rest was a side (scaffold links during
    the settle, dropped after). A later answer about a rest tracklet then meets no earlier answer."""
    st, d = scene(tmp_path)
    x = st.identity_of(1)
    h0 = state_hash(st)
    wide = edits.preview(st, move(st, d, rest=(0, 2), others={}), "u")  # card = the whole rest (the old meaning)
    narrow = dict(move(st, d, rest=(0, 2), others={}), card=[d[0][1]])  # card: 0 only; 2 is just on the screen
    pv = edits.preview(st, narrow, "u")
    assert [g["tracklets"] for g in pv["others"]["groups"]] == [g["tracklets"] for g in wide["others"]["groups"]]
    out = edits.commit(st, narrow, "u")
    rows = [e for e in st._edges.values() if e.source == "human" and e.evidence is not None
            and st.evidence(e.evidence)["answer"] == out["answer"]]
    assert {(min(e.ta, e.tb), max(e.ta, e.tb)) for e in rows} == {(0, 1)}  # nothing human about 2
    assert st.identity_of(1) != x and st.identity_of(0) == st.identity_of(2) == x
    payload = st.evidence(out["answer"])["payload"]
    assert payload["b"]["seen"] == [d[0][1]] and d[2][1] in payload["action"]["person_seen"]
    # moving 2 to where 1 went now meets no earlier answer of a person (it was only on the screen)
    later = {"level": "tracklet", "action": "belongs", "targets": [2], "seen": {"2": [d[2][1]]}, "identity": x,
             "rest": [d[0][1]], "card": [d[0][1]], "other": {"identity": st.identity_of(1), "seen": [d[1][1]]},
             "others": {}}
    assert not [i for i in edits.preview(st, later, "u")["against"] if i["kind"] == "statement"]
    edits.undo(st, out["answer"], "u")
    assert state_hash(st) == h0
    st.verify()


def test_a_move_without_a_card_still_needs_the_person_somewhere(tmp_path):
    st, d = scene(tmp_path)
    body = dict(move(st, d, rest=(0, 2)), card=[], rest=[])
    with pytest.raises(EditError) as e:
        edits.preview(st, body, "u")
    assert e.value.code == "edit.nothing_left"
    # rest alone (the card not shown, e.g. no summary image left outside the selection): only where the person is,
    # no human link to it; the move is held by the partition's machine:direction links
    out = edits.commit(st, dict(move(st, d, rest=(0, 2), others={}), card=[]), "u")
    assert not [e for e in st._edges.values() if e.source == "human" and e.evidence is not None
                and st.evidence(e.evidence)["answer"] == out["answer"]]
    assert st.identity_of(1) != st.identity_of(0)
    st.verify()


def test_a_commit_names_every_group_however_many_pieces_the_person_falls_into(tmp_path):
    """The partition makes one group per piece with no cap: a commit that names all of them (as the page must) is
    accepted - never refused for their number (felix 12-23, 2026-12-08: 425 groups, every commit refused)."""
    n = 80
    spans = [(0, 0, 9), (1, 0, 9), (2, 0, 9)] + [(k % 4, 20 + 10 * k, 24 + 10 * k) for k in range(n)]
    edges = [(0, 1, 0.9), (0, 2, 0.9), (1, 2, 0.9)] + [(1, 3 + k, 0.9) for k in range(n)]
    st, d = make_tiny(tmp_path, spans, edges=edges)
    pv = edits.preview(st, move(st, d, others={}), "u")
    gs = pv["others"]["groups"]
    assert len(gs) >= n > 64
    edits.commit(st, move(st, d, others={g["key"]: g["choice"] for g in gs}, exact=True), "u")
    assert st.identity_of(1) != st.identity_of(0) == st.identity_of(2)
    st.verify()
