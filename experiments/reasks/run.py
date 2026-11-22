"""Does an applied answer close its question? The felix (or golden) solve decided again on a bench, and compared.

    python experiments/reasks/run.py solve felix round19 NAME [--associate FILE] [--apply-pending]
    python experiments/reasks/run.py compare NAME_BEFORE NAME_AFTER

``solve`` runs the solve stage's work after the association (identity, unknowns, swap check) with the code on
``PYTHONPATH`` and keeps what the measures need in ``<scratch>/dump_NAME.pkl``. Evidence ``round19``: the Autofit
tracks and the kept association of the workspace (round 19 as it ran); ``replay``: Autofit replayed forward and
backward with the reviewer's answers, and the association kept by ``experiments/question_order``. With
``--associate FILE`` the association is computed here with the code under test and kept in ``<scratch>/FILE``
(about 15 minutes for the felix hour; needed when the change alters the association). With
``--apply-pending`` the answers no round has applied yet are applied first, to the copy of the database.

``compare`` prints, for two dumps, the measures of the code on ``PYTHONPATH`` (``stages/solve.answer_check``):
answered-and-applied questions still open by kind, human constraints not honoured by kind, swap moments by
status, and what else moved (identities, links, detections in 3D tracks, open unknowns by kind).

The baseline is run from a ``git archive`` of the commit before the change: ``PYTHONPATH=<archive>/src``.
Nothing is written to a workspace (``bench.py``).
"""
from __future__ import annotations

import pickle
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402


def solve(argv: list[str]) -> None:
    which, evidence, name = argv[:3]
    associate = argv[argv.index("--associate") + 1] if "--associate" in argv else None
    started = time.time()
    b = bench.setup(which, evidence, name=name, associate=associate, apply_pending="--apply-pending" in argv,
                    log=lambda message: print(message, flush=True))
    print(f"set up in {time.time() - started:.0f} s; {b.applied} pending answers applied; constraints {b.info['used']}", flush=True)
    result = b.solve()
    dumped = bench.dump(b, result, bench.SCRATCH / f"dump_{name}.pkl")
    print(f"solved in {time.time() - started:.0f} s: {dumped['coverage']['identities']} identities, "
          f"open unknowns {({kind: len(items) for kind, items in result.unknowns.items() if items})}")
    print("swap check:", dumped["swap_summary"])


def compare(argv: list[str]) -> None:
    dumps = []
    for name in argv[:2]:
        with open(bench.SCRATCH / f"dump_{name}.pkl", "rb") as handle:
            dumps.append(pickle.load(handle))
    checks = [bench.measures(dumped) for dumped in dumps]

    def row(title: str, values) -> None:
        print(f"{title:58s} {str(values[0]):>30s}   {str(values[1]):>30s}")

    row("", argv[:2])
    row("answered and applied, still open (decided answers)", [c["still_open"]["count"] for c in checks])
    for kind in sorted({k for c in checks for k in c["still_open"]["by_kind"]}):
        row(f"    {kind}", [c["still_open"]["by_kind"].get(kind, 0) for c in checks])
    row("open because the answer left it open", [c["left_open"]["count"] for c in checks])
    for kind in sorted({k for c in checks for k in c["left_open"]["by_kind"]}):
        row(f"    {kind}", [c["left_open"]["by_kind"].get(kind, 0) for c in checks])
    row("human constraints checked", [c["constraints"]["checked"] for c in checks])
    row("human constraints not honoured", [c["constraints"]["violated"] for c in checks])
    for kind in sorted({k for c in checks for k in c["constraints"]["by_kind"]}):
        row(f"    {kind}", [c["constraints"]["by_kind"].get(kind, 0) for c in checks])
    row("swap moments", [d["swap_summary"]["moments"] for d in dumps])
    for status in ("verified", "unverified", "flagged", "verified_by_a_person"):
        row(f"    {status}", [d["swap_summary"].get(status, "-") for d in dumps])
    row("human 'same' applied in the association (piece pairs)", [d["human_links_applied"] for d in dumps])
    row("    of them across a double detection", [len(d["double_detections"]) for d in dumps])
    row("human 'same' held in the association (piece pairs)", [len(d["human_links_blocked"]) for d in dumps])
    for reason in sorted({e["reason"] for d in dumps for e in d["human_links_blocked"]}):
        row(f"    {reason}", [sum(e["reason"] == reason for e in d["human_links_blocked"]) for d in dumps])
    row("human links held at identity", [dict(Counter(c.get("kind", "apart") for c in d["links_held"])) for d in dumps])
    row("co-located merges refused", [dict(Counter(r["reason"] for r in d["refused"])) for d in dumps])
    for name in ("identities", "components_multi_camera", "detections_in_3d_tracks", "person_frames_with_3d_root",
                 "identity_links"):
        row(name, [d["coverage"][name] for d in dumps])
    for kind in sorted({k for d in dumps for k in d["unknowns"]}):
        row(f"open unknowns: {kind}", [len(d["unknowns"].get(kind, [])) for d in dumps])
    if "--list" in argv:
        for title, check in zip(argv[:2], checks):
            print(f"\\n-- {title}: still open")
            for entry in check["still_open"]["items"]:
                print(f"   task {entry['task']} ({entry['type']}) {entry['subject']}: {entry['why']}")
            print(f"-- {title}: constraints not honoured")
            for entry in check["constraints"]["items"]:
                print(f"   constraint {entry['id']} ({entry['kind']}, task {entry['task']}): {entry['why']}")
    violated = [{entry["id"]: entry["kind"] for entry in check["constraints"]["items"]} for check in checks]
    print("not honoured in the second only:", {k: v for k, v in violated[1].items() if k not in violated[0]})
    print("not honoured in the first only: ", {k: v for k, v in violated[0].items() if k not in violated[1]})
    # No human "different" may be violated by anything this change does.
    for title, check in zip(argv[:2], checks):
        different = sum(n for kind, n in check["constraints"]["by_kind"].items() if kind.startswith("different") or kind == "split")
        print(f"{title}: {different} human 'different' / 'split' not honoured")


if __name__ == "__main__":
    {"solve": solve, "compare": compare}[sys.argv[1]](sys.argv[2:])
