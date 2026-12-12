"""de2.state schema 1 -> 2 on the owner's real workspaces: COPIES of them (state.sqlite3 + its WAL, arrays/,
source.json, import/; never cache/) open, gain the new columns once, verify, and take an edit + undo that returns the same state; no assertion
depends on what the workspace holds.
The real workspaces are only read (file copies). Skipped where they do not exist."""
import shutil
import sqlite3
from pathlib import Path

import pytest

from de2.state import NeedsChoice, State
from de2.workspace import Workspace
from synthetic import state_hash

REAL = Path(r"C:\data_engine_data\_next")
NAMES = ["felix_20251222153033_20251222163044", "felix_20251223173052_20251223183103",
         "golden_20250505071549_20250505080000@refix"]


def copy_workspace(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True)
    for name in ("state.sqlite3", "state.sqlite3-wal", "source.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    for name in ("arrays", "import"):
        if (src / name).exists():
            shutil.copytree(src / name, dst / name)


@pytest.mark.parametrize("name", NAMES)
def test_real_workspace_copy_migrates_and_verifies(tmp_path, name):
    src = REAL / name
    if not (src / "state.sqlite3").exists():
        pytest.skip(f"no workspace {src}")
    dst = tmp_path / name
    copy_workspace(src, dst)
    con = sqlite3.connect(str(dst / "state.sqlite3"))
    before = {r[1] for r in con.execute("PRAGMA table_info(evidence)")}
    n_rows = con.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
    con.close()
    ws = Workspace(name, dst)
    st = State.open(ws)
    cols = {r[1] for r in st._conn.execute("PRAGMA table_info(evidence)")}
    assert {"answer", "superseded_by", "follows"} <= cols and before <= cols
    assert st.meta_get("schema_version") == "3"
    assert {"answer", "appended"} <= {r[1] for r in st._conn.execute("PRAGMA table_info(asked)")}
    assert st._conn.execute("SELECT COUNT(*) FROM evidence").fetchone()[0] == n_rows
    # answers given before the rule of docs/REDESIGN.md 12.12 (an answer speaks through the images it saw) are brought
    # under it once per recording (`de2 silent-answers`): on the copy here; nothing to do once the recording had it
    rep = st.silent_answers("test", dry_run=True)
    assert rep["contradictions"] == []
    st.silent_answers("test", context={"test": True})
    st.verify()
    h = state_hash(st)
    st.close()
    st = State.open(ws)  # idempotent
    st.verify()
    assert state_hash(st) == h
    # an edit and its undo on the copy, whatever it holds: join a lone tracklet to the largest identity
    # a range verdict over most of the longest tracklet, and its undo (payload-only: no new column)
    longest = max(st._tracklets, key=lambda t: len(st.dets_of(t)))
    ld = st.dets_of(longest)
    if len(ld) >= 3:
        edit = [{"action": "verdict_range", "tracklet": int(longest), "first": int(ld[1]), "last": int(ld[-2]),
                 "verdict": "unusable", "seen": [int(ld[1]), int(ld[-2])]}]
        plan = st.preview(edit, "test")
        assert state_hash(st) == h and plan["effect"]["cut"] == []
        try:
            a = st.commit(edit, "test", accept=True)
        except NeedsChoice:
            assert state_hash(st) == h
        else:
            assert st.evidence(a.answer)["payload"]["range"]["n"] == len(ld) - 2
            st.verify()
            st.undo(a.answer, "test")
            assert state_hash(st) == h
    ids = st.identities()
    big = max(ids, key=lambda r: r["n_tracklets"])
    lone = [r for r in ids if r["n_tracklets"] == 1 and r["id"] != big["id"]]
    if not lone:
        st.close()
        return
    t1, t2 = st.tracklets_of(lone[0]["id"])[0], st.tracklets_of(big["id"])[0]
    edit = [{"action": "belong", "a": {"tracklets": [t1], "identity": lone[0]["id"], "seen": [int(st.dets_of(t1)[0])]},
             "b": {"tracklets": [t2], "identity": big["id"], "seen": [int(st.dets_of(t2)[0])]}}]
    plan = st.preview(edit, "test")
    assert state_hash(st) == h
    give = [x["evidence"] for i in plan["against"] if i["kind"] == "chain" and not i.get("machine")
            for x in i["links"] if x["evidence"]][:1]
    try:
        a = st.commit(edit, "test", accept=True, give_way=give)
    except NeedsChoice:
        assert state_hash(st) == h
    else:
        st.verify()
        st.undo(a.answer, "test")
        assert state_hash(st) == h
    st.verify()
    st.close()