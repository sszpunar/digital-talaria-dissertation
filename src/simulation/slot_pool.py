"""
slot_pool.py
------------
Process slots shared between the study run's orchestrator and a matrix it runs beside its rung searches.

The orchestrator (study_orchestrator) runs the rung searches and, in the slots they leave idle, one replicate_matrix
process at a time for the configurations that read no rung schedule. Both must hold the study run's limits together: at
most 8 working processes (searches and cells) and at most sequence_cap.SEQUENCE_CAP sasrec or transformer processes at
once. The matrix's own --processes and its own cap are fixed when it starts; the searches' needs change as they
finish. So the orchestrator offers the matrix tokens, and the matrix starts a cell only on a token it holds:

    - A token is an empty file. Offered: <pool>/offered/<kind>-<id>. Held: <pool>/held/<kind>-<id>~<owner>. The
      kinds: "slot" (one process) and "seq" (one sequence process; a sequence cell needs a slot and a seq token).
    - Only the orchestrator offers (creates offered tokens). The matrix claims one by renaming it from offered to held
      (os.rename: of two claims on one token, one succeeds), gives it back by renaming it to offered, and returns it
      by removing it when the cell's process has exited.
    - So the processes the matrix runs are at most the tokens it holds, and offered plus held tokens only fall
      between two offers. The orchestrator counts offered first, then held: a token moving between the two counts is
      counted twice, never missed. It offers only while its own processes, the slots it keeps for searches not yet
      started, and every offered and held token stay within the limits.

SLOT_POOL_ENV names the pool's directory in the matrix's environment; unset (every matrix run by hand, and every
matrix the orchestrator runs outside the rung phase), replicate_matrix runs without tokens.
"""

from __future__ import annotations

import os
import shutil
import uuid
from typing import Dict, Optional, Tuple

SLOT_POOL_ENV = "TALARIA_SLOT_POOL"
KINDS = ("slot", "seq")
OFFERED, HELD = "offered", "held"


class SlotPool:
    """The pool at `root` (module docstring)."""

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)
        self.offered = os.path.join(self.root, OFFERED)
        self.held = os.path.join(self.root, HELD)

    # -- the orchestrator's side -------------------------------------------------------------------------------
    def reset(self) -> None:
        """Every token removed (no process holding one may be running)."""
        if os.path.isdir(self.root):
            shutil.rmtree(self.root)
        os.makedirs(self.offered)
        os.makedirs(self.held)

    def offer(self, kind: str, n: int) -> None:
        if kind not in KINDS:
            raise ValueError(f"{kind!r} is not a token kind {KINDS}")
        for _ in range(max(0, n)):
            with open(os.path.join(self.offered, f"{kind}-{uuid.uuid4().hex}"), "xb"):
                pass

    def counts(self) -> Tuple[Dict[str, int], Dict[str, int]]:
        """(offered, held) per kind: offered listed first, then held (module docstring)."""
        offered = self._count(self.offered)
        held = self._count(self.held)
        return offered, held

    @staticmethod
    def _count(directory: str) -> Dict[str, int]:
        out = {k: 0 for k in KINDS}
        names = os.listdir(directory) if os.path.isdir(directory) else []
        for name in names:
            kind = name.split("-", 1)[0]
            if kind in out:
                out[kind] += 1
        return out

    # -- the matrix's side -------------------------------------------------------------------------------------
    def claim(self, kind: str, owner: str) -> Optional[str]:
        """An offered token of `kind`, now held by `owner`: its held path, or None if none is offered."""
        try:
            names = sorted(os.listdir(self.offered))
        except FileNotFoundError:
            return None
        for name in names:
            if not name.startswith(kind + "-"):
                continue
            held = os.path.join(self.held, f"{name}~{owner}")
            try:
                os.rename(os.path.join(self.offered, name), held)
                return held
            except OSError:   # claimed by another, or withdrawn: try the next
                continue
        return None

    def give_back(self, token: str) -> None:
        """A held token offered again, unused."""
        name = os.path.basename(token).split("~", 1)[0]
        try:
            os.rename(token, os.path.join(self.offered, name))
        except OSError:
            self.release(token)

    def release(self, token: str) -> None:
        """A held token returned: its cell's process has exited."""
        try:
            os.remove(token)
        except FileNotFoundError:
            pass


def from_env() -> Optional[SlotPool]:
    """The pool SLOT_POOL_ENV names, or None (a matrix run without tokens)."""
    root = os.environ.get(SLOT_POOL_ENV)
    return SlotPool(root) if root else None
