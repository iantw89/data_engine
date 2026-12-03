"""``python -m de2 backup`` (reconcile.backup, docs/REDESIGN.md 19.4): the state as the automatic backups take it, without
caches; restoring it (copying its files back with the server stopped) gives a state that verifies and has the same
evidence and identities; refused while a locked operation runs."""
import json
import shutil
from pathlib import Path

import pytest

from de2 import cli, reconcile
from de2.state import State
from de2.workspace import Workspace
from synthetic import make_tiny

SPANS = [(0, 0, 9), (1, 0, 9), (0, 20, 29), (1, 20, 29)]
EDGES = [(0, 1, 0.9), (2, 3, 0.9), (0, 2, 0.5)]


def _counts(st):
    return len(st.log(limit=1 << 30)), sorted(json.dumps(x, sort_keys=True, default=str) for x in st.identities())


def test_backup_restores_to_a_verified_equal_state(tmp_path):
    st, d = make_tiny(tmp_path / "data", SPANS, edges=EDGES)
    st.reject(dets=[int(d[0][0])], reason="bad_pose", author="ana")  # a human statement in the evidence
    before = _counts(st)
    out = reconcile.backup(st, tmp_path / "backups")
    copy = Workspace(st.ws.dataset, Path(out["path"]))
    assert out["evidence"] == before[0] and out["identities"] == len(before[1]) and out["bytes"] > 0
    assert copy.db.is_file() and (copy.arrays / "det.npz").is_file() and not copy.cache.exists()
    st.close()
    # restore: the recording's state files replaced by the backup's (what docs 19.4 says to do with the server stopped)
    target = Workspace(st.ws.dataset, tmp_path / "restored" / st.ws.dataset)
    shutil.copytree(copy.root, target.root)
    restored = State.open(target)
    restored.verify()
    assert _counts(restored) == before


def test_backup_refused_while_locked(tmp_path):
    st, _ = make_tiny(tmp_path / "data", SPANS, edges=EDGES)
    with reconcile.hold(st, "boss", "reconcile"):
        with pytest.raises(reconcile.Locked):
            reconcile.backup(st, tmp_path / "backups")
    assert not (tmp_path / "backups").exists()


def test_cli_backup(tmp_path, capsys):
    st, _ = make_tiny(tmp_path / "data", SPANS, edges=EDGES)
    st.close()
    root = st.ws.root.parent
    assert cli.main(["backup", st.ws.dataset, "--data-root", str(root), "--backup-root", str(tmp_path / "b")]) == 0
    assert '"evidence"' in capsys.readouterr().out
    assert len(list((tmp_path / "b").iterdir())) == 1
