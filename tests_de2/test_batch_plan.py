"""One answer of N statements with the same side b (a group accept, 'Not P', the bar over a selection) is planned as a
batch (State._apply_batch): the plan must be the one the statements make one after the other. Two identical worlds get
the same random answers, one planned as a batch and one sequentially (State.BATCH off); every preview, commit (also
blocked ones), undo and the State after each are compared. Selections include members that conflict with side b by
geometry and by appearance, members held apart from it by a human `different`, members that conflict with each other,
and members already joined (docs/REDESIGN.md 12.11)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cache_world import _ok, content_hash, make_world
from de2.state import EditError, NeedsAccept, NeedsChoice, State

USER = "batch-test"


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _attempt(st, fn):
    try:
        return "ok", fn()
    except (NeedsAccept, NeedsChoice) as e:
        return type(e).__name__, _norm(e.args[0] if e.args else None)
    except EditError as e:
        return type(e).__name__, str(e)


def _answer(a):
    return {"answer": a.answer, "statements": a.statements, "outcomes": [(o.evidence_id, o.status, _norm(o.changes))
                                                                         for o in a.outcomes],
            "plan": _norm(a.plan), "changes": _norm(a.changes)}


def _side(st, t, identity):
    return {"tracklets": [int(t)], "identity": identity, "seen": [int(_ok(st, t)[0])]}


def _draw(st, rng):
    """(acts, setup) of a random group answer: a person P, members (other people, some overlapping P in time, some
    already in P), all with the same side b; setup: acts to commit first (a human `different` from a member to P)."""
    with st.lock:
        ids = [r["id"] for r in st.identities() if r["n"] >= 6]
        if len(ids) < 3:
            return None, None
        big = sorted(ids, key=lambda i: -st.identity_summary(i)["n"])
        p = int(rng.choice(big[:3] if rng.random() < 0.8 else ids))  # mostly a large person, as on the page
        ptl = [t for t in st.tracklets_of(p) if len(_ok(st, t))]
        tb = int(rng.choice(ptl))
        n_p = st.identity_summary(p)["n"]
        others = [i for i in ids if i != p and (rng.random() < 0.1 or st.identity_summary(i)["n"] < n_p)]
        if len(others) < 2:
            return None, None
        k = int(rng.integers(2, min(7, len(others)) + 1))
        members = [int(x) for x in rng.choice(others, size=k, replace=False)]
        sides = []
        for m in members:
            tls = [t for t in st.tracklets_of(m) if len(_ok(st, t))]
            sides.append(_side(st, int(rng.choice(tls)), m))
        if rng.random() < 0.3 and len(ptl) > 1:  # a member already joined: another tracklet of P itself
            t = int(rng.choice([x for x in ptl if x != tb]))
            sides.insert(int(rng.integers(len(sides) + 1)), _side(st, t, p))
        b = _side(st, tb, p)
        kind = "belong" if rng.random() < 0.8 else "not_belong"
        acts = [{"action": kind, "a": a, "b": b} for a in sides]
        setup = None
        if kind == "belong" and rng.random() < 0.25:
            a = next(s for s in sides if s["identity"] != p)
            setup = [{"action": "not_belong", "a": dict(a), "b": dict(b)}]
        return acts, setup


@pytest.mark.parametrize("seed", [12, 7, 99])
def test_batch_plan_equals_sequential(tmp_path, monkeypatch, seed):
    wa = make_world(tmp_path / "a", monkeypatch, name="ba")
    wb = make_world(tmp_path / "b", monkeypatch, name="bb")
    sa, sb = wa.state, wb.state
    sb.BATCH = False
    assert sa.BATCH and not sb.BATCH
    taken = {"batch": 0, "fell_back": 0}
    real = State._apply_batch

    def counting(self, acts, ctx):
        got = real(self, acts, ctx)
        if self is sa and len(acts) > 1:
            taken["batch" if got else "fell_back"] += 1
            if got:  # what the batch itself planned (not handed to the sequential path)
                for key, hit in (("with_check", any(i["kind"] == "geometry" for i in ctx["against"])),
                                 ("with_looks", any(i.get("check") == "looks_different" for i in ctx["against"])),
                                 ("blocked", ctx["blocked"]), ("not_belong", acts[0]["action"] == "not_belong"),
                                 ("noop", any(a["status"] == "noop" for a in ctx["actions"]))):
                    taken[key] = taken.get(key, 0) + bool(hit)
        return got

    monkeypatch.setattr(State, "_apply_batch", counting)
    assert content_hash(sa) == content_hash(sb)
    rng = np.random.default_rng(seed)
    seen = {"geometry": 0, "blocked": 0, "noop": 0, "looks_different": 0, "applied": 0}
    answers: list = []
    for rnd in range(150):
        acts, setup = _draw(sa, rng)
        ts = f"2026-11-30T10:{rnd // 60:02d}:{rnd % 60:02d}.000+00:00"  # the same in both worlds
        if acts is None:  # too few people left: undo an answer
            if not answers:
                break
            aid = answers.pop()
            assert _attempt(sa, lambda: _answer(sa.undo(aid, USER, ts=ts))) == \
                _attempt(sb, lambda: _answer(sb.undo(aid, USER, ts=ts)))
            continue
        ts = f"2026-11-30T10:{rnd // 60:02d}:{rnd % 60:02d}.000+00:00"  # the same in both worlds
        if setup:
            ra = _attempt(sa, lambda: _answer(sa.commit(setup, USER, accept=True, ts=ts)))
            rb = _attempt(sb, lambda: _answer(sb.commit(setup, USER, accept=True, ts=ts)))
            assert ra == rb
        pa, pb = _norm(sa.preview(acts, USER)), _norm(sb.preview(acts, USER))
        assert pa == pb, f"round {rnd}: preview differs"
        for i in pa["against"]:
            for key in {i["kind"], i.get("check") or i["kind"]}:
                seen[key] = seen.get(key, 0) + 1
        ra = _attempt(sa, lambda: _answer(sa.commit(acts, USER, ts=ts)))
        rb = _attempt(sb, lambda: _answer(sb.commit(acts, USER, ts=ts)))
        assert ra == rb, f"round {rnd}: commit differs"
        if ra[0] != "ok":
            seen["blocked"] += 1
            ra = _attempt(sa, lambda: _answer(sa.commit(acts, USER, accept=True, ts=ts)))
            rb = _attempt(sb, lambda: _answer(sb.commit(acts, USER, accept=True, ts=ts)))
            assert ra == rb, f"round {rnd}: accepted commit differs"
        assert content_hash(sa) == content_hash(sb), f"round {rnd}: states differ after the commit"
        if ra[0] == "ok":
            for _, status, _ in ra[1]["outcomes"]:
                seen[status] = seen.get(status, 0) + 1
            answers.append(ra[1]["answer"])
        if answers and rng.random() < 0.6:  # undo one (the latest or an earlier one): people enough for the next
            aid = answers.pop(int(rng.integers(len(answers))))
            ua = _attempt(sa, lambda: _answer(sa.undo(aid, USER, ts=ts)))
            ub = _attempt(sb, lambda: _answer(sb.undo(aid, USER, ts=ts)))
            assert ua == ub, f"round {rnd}: undo differs"
            assert content_hash(sa) == content_hash(sb), f"round {rnd}: states differ after the undo"
    assert taken["batch"] >= 50 and all(taken.get(k) for k in ("with_check", "blocked", "not_belong", "noop")), taken
    assert seen["geometry"] and seen["blocked"] and seen["noop"], seen
    print("batch-vs-sequential:", taken, seen)
