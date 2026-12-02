"""What the frozen stage code (``stages/ingest.py``, ``stages/tracklets.py``, ``stages/detect.py`` ...) takes and returns.

The old engine's state machine (rounds, laps, its database) is gone; de2's pipeline calls these stage functions with
``de2.pipeline.oldview.OldContext`` in place of ``Context``. ``StageResult`` is what they return.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .workspace import Workspace


@dataclass
class StageResult:
    status: str = "done"  # 'done' | 'blocked' | 'failed' | 'skipped'
    metrics: dict = field(default_factory=dict)
    message: str = ""
    outputs: dict[str, str] = field(default_factory=dict)  # name -> path relative to workspace
    inputs: dict[str, Any] = field(default_factory=dict)  # hashes/identities of what was consumed
    # Complete open set per unknown kind owned by this stage (kinds absent are left untouched).
    unknowns: dict[str, list[dict]] = field(default_factory=dict)
    # Identity of what downstream stages consume. Default: every run counts as new output.
    # A stage that can tell its output did not change sets this, so dependants stay fresh.
    output_hash: str | None = None
    # Earlier stages that should run again (a lap); unused by de2's pipeline.
    rerun: tuple[str, ...] = ()


@dataclass
class Context:
    workspace: Workspace
    round: int
    stage: str

    @property
    def db(self):
        return self.workspace.db

    def log(self, message: str, level: str = "info") -> None:
        self.db.log(message, level=level, stage=self.stage)
        print(f"[{self.stage}] {message}", flush=True)
