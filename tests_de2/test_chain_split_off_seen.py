"""A person's earlier link in a chain shows only the images it saw that are in the link's two tracklets NOW. The others
(in another tracklet of that person, or split off since) are not part of the conflict: left out, and counted in words
(owner, 2026-12-03: a link showed an image split away from the tracklet it now joins)."""
from __future__ import annotations

from test_chain_evidence import _inline_follow_ups, every_link_explained, rec  # noqa: F401
from test_web_edit import apart, call, chain_ends_resolve, client, known, same_as


def test_a_link_shows_only_the_images_in_its_two_tracklets(rec):  # noqa: F811
    data, st, d = rec
    c = client(data)
    with st.lock:  # an answer that saw tracklet 0 and two images of the person: one in tracklet 1, one in tracklet 2
        ab = st.commit([{"action": "belong", "a": {"tracklets": [0], "identity": st.identity_of(0), "seen": [d[0][1]]},
                         "b": {"tracklets": None, "identity": st.identity_of(1), "seen": [d[1][1], d[2][1]]}}], "ian")
    call(c, "edit/commit", apart(st, d, 1, 3))
    call(c, "edit/commit", same_as(st, d, 3, 5))
    p = call(c, "edit/preview", same_as(st, d, 0, 5, kx=6))
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    [link] = [x for x in chain["links"] if x["evidence"] is not None and x["basis"].get("author") == "ian"]
    ends = {chain["tracklets"][link["from"]]["tracklet"], chain["tracklets"][link["to"]]["tracklet"]}
    assert 0 in ends and ends & {1, 2}, ends
    b = link["basis"]
    shown = [x["det"] for s in b["sides"] for x in s["seen"]]
    k = (ends - {0}).pop()  # the person's tracklet the link joins: its image only, not the other tracklet's
    assert sorted(shown) == sorted([d[0][1], d[k][1]]), shown
    assert b["elsewhere"] == 1 and "elsewhere" not in b["missing"] and known("tools.chain.elsewhere")
    assert [s["n"] for s in b["sides"]] == [1, 1]
    assert ab.answer

