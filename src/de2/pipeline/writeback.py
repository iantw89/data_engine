"""Publication's write-back: the recording's CONFIRMED alignment generation goes back to data_management when the label
set is published (owner, 2026-11-28: "... then written back to data_management when we publish the label set").

Publication (``de2.publish.confirm_publish``, behind the admin's confirmation) calls ``write_back(p, store)`` with the
store it published into (``de2.dm_adapter``): the store's ``save_alignment`` makes data_management's one call,
``label_sets.alignment_record.save_confirmed(dataset, Alignment.from_dict(<generation's alignment.json>), clocks=,
frame_indices= (the generation's timeline.npz), confirmed_by=, confirmed_at=, evidence={generation, statements, sync
table digest, library commit}, calibration=None)``. The calibration is NOT written here: ``save_confirmed`` with a
calibration registers AND activates it, an activation nobody chose. A calibration reaches data_management only through
the publication itself - registered when new, activated only when the admin chose the recording's own (``publish.
_publish_sets``). Writing into the real store needs a store opened writable for it (``open_store(real_ok=True)``, the
confirmed publication's); any other refuses (``writeback.real_store``).
"""
from __future__ import annotations

from pathlib import Path

from .core import Pipeline, read_json


class Refused(RuntimeError):
    def __init__(self, code: str, **values):
        super().__init__(code)
        self.code, self.values = code, values


def plan(p: Pipeline) -> dict:
    """What would be written: built only from the confirmed generation and the confirmed calibration decision that
    the State uses (source.json), never from a pending or proposed one."""
    src = p.source()
    gen = src.get("alignment_generation")
    if not gen:
        raise Refused("writeback.no_alignment")
    if (src.get("pending") or {}):
        raise Refused("writeback.pending_generation")
    d = Path(gen["dir"])
    status = read_json(d / "status.json") or {}
    if not status.get("stretches") or not all(v.get("state") == "confirmed" for v in status["stretches"].values()):
        raise Refused("writeback.not_confirmed")
    said = [s for s in _statements(p) if s.get("gen") == gen["generation"]]
    confirmed_by = sorted({v["by"] for v in status["stretches"].values() if v.get("by")})
    confirmed_at = max(v["at"] for v in status["stretches"].values() if v.get("at"))
    notes = sorted({str((s.get("shown") or {}).get("note")) for s in said if (s.get("shown") or {}).get("note")})
    return {"dataset": p.source_dataset, "alignment": str(d / "alignment.json"), "timeline": str(d / "timeline.npz"),
            "confirmed_by": ", ".join(confirmed_by), "confirmed_at": confirmed_at, "notes": " | ".join(notes),
            "evidence": {"de2_generation": gen["generation"], "made_by": status.get("made_by"),
                         "statements": [s["id"] for s in said], "sync_table_sha256": status.get("sync_table_sha256"),
                         "library": status.get("library")},
            "calibration": None, "generation": gen["generation"]}


def _statements(p: Pipeline) -> list:
    from .alignment import statements
    return statements(p)


def write_back(p: Pipeline, store, *, real: bool = False) -> dict:
    """Save the plan through ``store`` (de2.dm_adapter). The real store only with ``real`` (publication's own call) and
    a store opened writable for it."""
    if getattr(store, "real", False) and not (real and getattr(store, "writable", True)):
        raise Refused("writeback.real_store")
    value = plan(p)
    return {"plan": value, "written": store.save_alignment(value)}
