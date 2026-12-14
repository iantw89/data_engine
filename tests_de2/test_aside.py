"""Set-aside questions (de2/aside.py, docs/REDESIGN.md 12.4.1): a "not sure" or a skip keeps a question out of that
user's queue until it comes back by the rule - a skip when nothing else is left, a "not sure" when a person's answer
changed what was judged (never because of a plain "not the same" elsewhere) - and is listed until the state settles it;
a review run (``since``) is settled only by what was set aside during it; a manager's "can't tell" needs two people not
sure and takes the pair out of everybody's queue; notes to oneself are listed until a person's statement touches them.

Principles, not instances: every check goes through the public functions the pages call (prompt_options,
prompt_status, aside.items, done.of_identity)."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pytest

from de2 import aside, config, done, edits, questions
from de2.questions import BadAnswer, Engine
from de2.state import State
from de2.workspace import Workspace
from synthetic import make_scene, make_tiny
from test_questions import fake_links

ANA, BEN, CAL = "ana", "ben", "cal"


@pytest.fixture
def loose(tmp_path, monkeypatch):
    scene = make_scene(seed=3, n_people=5, n_switches=2)
    st = State.create(Workspace("loose", tmp_path / "loose"), scene.det, scene.tracklet_of, scene.tracklets, (),
                      source={"synthetic": True})
    monkeypatch.setattr(questions, "_links", fake_links(scene.truth))
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(edits.FollowUps, "background", False)
    Engine.of(st).warm()
    return st, scene.truth


def ident(st, det):
    return st.identity_of(st.tracklet_of_det(det))


def person(st, truth, identity):
    dets = np.concatenate([np.asarray(st.dets_of(t)) for t in st.tracklets_of(identity)])
    return Counter(truth.person_of_det[dets].tolist()).most_common(1)[0][0]


def seen(st, identity, k=3):
    return [int(d) for d in st.dets_of(st.tracklets_of(identity)[0])[:k]]


def compares(st, user):
    return [p for p in questions.prompt_options(st, user) if p["kind"] == "compare"]


def pairs_offered(st, user):
    return {(p["targets"]["identity"], c["identity"]) for p in compares(st, user) for c in p["targets"]["candidates"]}


def set_one_aside(st, user):
    """"Not sure" on the first candidate of the first compare: (prompt, reference, candidate)."""
    p = compares(st, user)[0]
    c = p["targets"]["candidates"][0]
    questions.prompt_unsure(st, p["id"], user, [c["n"]])
    return p, p["targets"]["identity"], c["identity"]


def tick():
    """Rows and statements are stamped to the millisecond; a person never answers twice within one."""
    time.sleep(0.003)


def join(st, a, b, user=BEN):
    tick()
    return edits.commit(st, {"level": "identity", "action": "same_as", "targets": [a], "seen": seen(st, a),
                             "other": {"identity": b, "seen": seen(st, b)}, "accept": True}, user)


def apart(st, a, b, user=BEN):
    tick()
    return edits.commit(st, {"level": "identity", "action": "apart", "targets": [a], "seen": seen(st, a),
                             "other": {"identity": b, "seen": seen(st, b)}, "accept": True}, user)


def item_of(st, user, x, y):
    for it in aside.items(st, user)["items"]:
        if it["kind"] == "same" and set(it["identities"]) == {x, y}:
            return it
    return None


def smaller(st, x, y):
    n = {i: len(st.tracklets_of(i)) for i in (x, y)}
    return min(n, key=lambda i: (n[i], -i))


def test_not_sure_is_listed_and_kept_out_of_that_users_queue_only(loose):
    st, truth = loose
    p, ref, cand = set_one_aside(st, ANA)
    assert (ref, cand) not in pairs_offered(st, ANA)
    assert (ref, cand) in pairs_offered(st, BEN)                       # others are still asked
    it = item_of(st, ANA, ref, cand)
    assert it and it["mine"]["state"] == "unsure" and it["returned"] is None and it["open"]
    # the item opens as a compare of exactly these two people, whoever the other user is
    shown = questions.resolve_prompt(st, it["open"])
    assert {shown["targets"]["identity"]} | {c["identity"] for c in shown["targets"]["candidates"]} == {ref, cand}
    assert item_of(st, BEN, ref, cand)["mine"] is None                  # ben sees it as someone else's


def test_a_change_to_the_judged_person_brings_it_back_and_a_plain_not_the_same_does_not(loose):
    st, truth = loose
    p, ref, cand = set_one_aside(st, ANA)
    small = smaller(st, ref, cand)
    others = [r["id"] for r in st.identities(config.QUESTION_MIN_CLEAR) if r["id"] not in (ref, cand)]
    stranger = next(i for i in others if person(st, truth, i) != person(st, truth, small))
    apart(st, small, stranger)                                         # changes nothing about who `small` is
    assert item_of(st, ANA, ref, cand)["returned"] is None
    assert (ref, cand) not in pairs_offered(st, ANA)
    mate = next((i for i in others if person(st, truth, i) == person(st, truth, small) and i != stranger), None)
    if mate is None:
        pytest.skip("no second piece of that person in this scene")
    join(st, small, mate)                                              # the judged person changed: it comes back
    small_now = ident(st, seen(st, small if small in [r["id"] for r in st.identities(0)] else mate)[0])
    it = next(x for x in aside.items(st, ANA)["items"] if x["kind"] == "same" and small_now in x["identities"]
              and x["mine"])
    assert it["returned"] and it["returned"]["code"] == "aside.changed"
    back = [q for q in compares(st, ANA) if q.get("returned")]
    assert back, "the pair is in ana's queue again, marked as come back"
    # "not sure" again: aside again, and the rule counts from the new answer
    q = back[0]
    questions.prompt_unsure(st, q["id"], ANA)
    assert not any(q2.get("returned") and q2["id"] == q["id"] for q2 in compares(st, ANA))


def test_the_changes_a_return_counts_follow_every_answer_and_its_undo(loose):
    """people_changes (the return rule's read, asked once per set-aside item) keeps the people's statements in force
    per epoch: after an answer and after its undo it reads exactly what the evidence table says then."""
    st, truth = loose
    from de2.state import HUMAN_SOURCES

    def fresh(tls, since):  # the table itself, nothing kept
        rows = st._conn.execute(f"SELECT id FROM evidence WHERE source IN ({','.join('?' * len(HUMAN_SOURCES))}) "
                                "AND status='applied' AND ts > ?", (*HUMAN_SOURCES, since)).fetchall()
        ids = {r[0] for r in rows}
        return sorted({int(x) for t in tls for i in st._adj.get(int(t), ()) for e in [st._edges[i]]
                       for x in ([e.evidence] if e.kind == "same" and e.evidence in ids else [])
                       + ([e.cut_by] if e.cut_by is not None and e.cut_by in ids else [])})

    ids = [r["id"] for r in st.identities(config.QUESTION_MIN_CLEAR)]
    a = ids[0]
    b = next(i for i in ids[1:] if person(st, truth, i) == person(st, truth, a))
    tls = list(st.tracklets_of(a)) + list(st.tracklets_of(b))
    since = "0"
    assert st.people_changes(tls, since) == fresh(tls, since)
    reply = join(st, a, b)
    after = st.people_changes(tls, since)
    assert after == fresh(tls, since) and set(after) & set(reply["statements"])  # the answer counts at once
    edits.undo(st, reply["answer"], BEN)
    assert st.people_changes(tls, since) == fresh(tls, since)


def test_a_settled_pair_leaves_the_list(loose):
    st, truth = loose
    p, ref, cand = set_one_aside(st, ANA)
    apart(st, cand, ref)                                                # a person decided it
    assert item_of(st, ANA, ref, cand) is None


def test_a_review_is_settled_only_by_what_was_set_aside_during_it(loose):
    st, truth = loose
    p, ref, cand = set_one_aside(st, ANA)
    it = item_of(st, ANA, ref, cand)
    tick()
    since = questions._now()
    tick()
    got = questions.prompt_status(st, it["open"], ANA, since=since)
    assert not got["settled"]                                           # the earlier "not sure" does not close it
    assert questions.prompt_status(st, it["open"], ANA)["settled"]      # (outside a review it is set aside)
    questions.prompt_unsure(st, it["open"], ANA)                        # "still not sure" during the review
    assert questions.prompt_status(st, it["open"], ANA, since=since)["settled"]
    again = item_of(st, ANA, ref, cand)                                 # still listed, as the same item
    assert again["key"] == it["key"] and again["mine"]["ts"] > it["mine"]["ts"]
    tick()
    questions.prompt_skip(st, it["open"], ANA)                          # a skip during a review is recorded too
    assert item_of(st, ANA, ref, cand)["mine"]["state"] == "skipped"


def test_skips_come_back_only_when_nothing_else_is_left(loose):
    st, truth = loose
    first = questions.prompt_options(st, ANA)[0]
    questions.prompt_skip(st, first["id"], ANA)
    assert first["id"] not in {p["id"] for p in questions.prompt_options(st, ANA)}
    for _ in range(200):                                                # skip everything else as well
        opts = questions.prompt_options(st, ANA)
        if not opts or all(p.get("returned") for p in opts):
            break
        questions.prompt_skip(st, opts[0]["id"], ANA)
    opts = questions.prompt_options(st, ANA)
    assert opts and all(p["returned"]["code"] == "aside.back_skipped" for p in opts)


def test_cant_tell_needs_two_people_and_takes_the_pair_out_for_everybody(loose):
    st, truth = loose
    p, ref, cand = set_one_aside(st, ANA)
    it = item_of(st, ANA, ref, cand)
    with pytest.raises(BadAnswer):                                      # one person not sure is not enough
        aside.cant_tell(st, CAL, it["a"], it["b"])
    questions.record_unsure(st, BEN, None, {"level": "identity", "targets": [cand], "seen": it["b"],
                                            "other": {"identity": ref, "seen": it["a"]}})
    assert item_of(st, ANA, ref, cand)["hard"]
    aside.cant_tell(st, CAL, it["a"], it["b"])
    for user in (ANA, BEN, CAL, "dan"):
        assert (ref, cand) not in pairs_offered(st, user)
    got = aside.items(st, ANA)
    assert item_of(st, ANA, ref, cand) is None and any(set(x["identities"]) == {ref, cand} for x in got["cant_tell"])
    entry = done.of_identity(st, ref)
    assert any(x["identity"] == cand for x in entry["checks"]["complete"]["cant_tell"])
    assert all(x["identity"] != cand for x in entry["checks"]["complete"]["likeliest"])
    aside.reopen(st, CAL, it["a"], it["b"])                             # taken back: a question again
    assert (ref, cand) in pairs_offered(st, "dan")
    assert item_of(st, ANA, ref, cand) is not None


def test_a_note_to_oneself_is_listed_until_a_statement_touches_it(loose):
    st, truth = loose
    i = st.identities(config.QUESTION_MIN_CLEAR)[0]["id"]
    tl = st.tracklets_of(i)[0]
    dets = seen(st, i)
    questions.record_unsure(st, ANA, None, {"level": "tracklet", "targets": [tl], "seen": dets})
    notes = [x for x in aside.items(st, ANA, i)["items"] if x["kind"] == "note"]
    assert len(notes) == 1 and notes[0]["tracklets"] == [tl]
    assert not [x for x in aside.items(st, BEN, i)["items"] if x["kind"] == "note"]  # a note is its author's own
    aside.dismiss(st, ANA, notes[0]["key"])
    assert not [x for x in aside.items(st, ANA, i)["items"] if x["kind"] == "note"]
    questions.record_unsure(st, ANA, None, {"level": "tracklet", "targets": [tl], "seen": dets})
    others = [r["id"] for r in st.identities(config.QUESTION_MIN_CLEAR) if r["id"] != i]
    mate = next((o for o in others if person(st, truth, o) == person(st, truth, i)), None)
    if mate is None:
        pytest.skip("no second piece of that person in this scene")
    join(st, i, mate)                                                   # a person's statement touched it: settled
    assert not [x for x in aside.items(st, ANA)["items"] if x["kind"] == "note"]


@pytest.fixture
def lonely(tmp_path, monkeypatch):
    spans = [(0, 0, 99), (1, 0, 99), (2, 200, 260), (0, 300, 330), (1, 400, 405)]
    st, dets = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9)])
    monkeypatch.setattr(questions, "_links", lambda st, i: [])
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(edits.FollowUps, "background", False)
    Engine.of(st).warm()
    return st, dets


def test_a_set_aside_prompt_is_listed_and_leaves_when_settled(lonely):
    st, dets = lonely
    p = next(p for p in questions.prompt_options(st, ANA) if p["kind"] == "person")
    questions.prompt_unsure(st, p["id"], ANA)
    assert p["id"] not in {q["id"] for q in questions.prompt_options(st, ANA)}
    got = [x for x in aside.items(st, ANA)["items"] if x["key"] == questions._prompt_key(p["id"])]
    assert len(got) == 1 and got[0]["kind"] == "person" and got[0]["open"] == p["id"] and got[0]["mine"]
    tick()
    t = p["targets"]["tracklets"][0]
    edits.commit(st, {"level": "tracklet", "action": "not_person", "targets": [t], "seen": {str(t): p["targets"]["seen"]},
                      "prompt": p["id"]}, BEN)                          # someone settled it
    assert not [x for x in aside.items(st, ANA)["items"] if x["key"] == questions._prompt_key(p["id"])]


def test_on_a_persons_page_an_item_shows_the_other_persons_images(loose):
    """From either person's page, a pair's images are the OTHER person's (owner, 2026-12-03: on the candidate's page
    every item showed that page's own person)."""
    st, truth = loose
    p, ref, cand = set_one_aside(st, ANA)
    for page, other in ((ref, cand), (cand, ref)):
        [it] = [x for x in aside.items(st, ANA, page)["items"] if x["kind"] == "same" and set(x["identities"]) == {ref, cand}]
        with st.lock:
            assert it["seen"] and {st.identity_of(int(st.tracklet_of[d])) for d in it["seen"]} == {other}, (page, it)
            assert {st.identity_of(int(st.tracklet_of[d])) for d in it["other_seen"]} == {page}
