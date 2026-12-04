"""looks.identity_key keeps each identity's content digest until a commit changes that identity (2026-12-03: hashing a
large person's every detection on each call was most of the Unassigned page's time). The kept digest must still change
whenever the content does: its tracklets, their detections, or their flags (a verdict)."""
from __future__ import annotations

from de2 import looks
from synthetic import make_tiny

SPANS = [(0, 0, 9), (1, 0, 9), (2, 20, 29)]


def key(st, i):
    with st.lock:
        return looks.identity_key(st, i)


def fresh(st, i):
    """The digest computed from scratch (the cache emptied)."""
    st.derived.identity_cache("looks.identity_key", 10)._d.clear()
    return key(st, i)


def test_the_kept_key_follows_every_change_of_content(tmp_path):
    st, d = make_tiny(tmp_path, SPANS, edges=[(0, 1, 0.9)])
    a, other = st.identity_of(0), st.identity_of(2)
    k0, o0 = key(st, a), key(st, other)
    assert key(st, a) == k0 == fresh(st, a)
    # a verdict on one detection (flags only): the key changes, and equals a fresh computation
    with st.lock:
        st.commit([{"action": "verdict_range", "tracklet": 0, "first": int(d[0][3]), "last": int(d[0][3]),
                    "verdict": "not_object", "seen": [int(d[0][3])]}], "u")
    k1 = key(st, a)
    assert k1 != k0 and k1 == fresh(st, a)
    assert key(st, other) == o0  # untouched identity: the same key
    # a cut (the tracklets change)
    with st.lock:
        st.commit([{"action": "cut", "tracklet": 1, "at": [int(d[1][5])], "seen": [int(d[1][5])]}], "u", accept=True)
    k2 = key(st, st.identity_of(0))
    assert k2 == fresh(st, st.identity_of(0))
    # undo: back to the content of before, and the key with it
    st.undo(st.log(limit=1)[0]["answer"], "u")
    assert key(st, st.identity_of(0)) == fresh(st, st.identity_of(0))
