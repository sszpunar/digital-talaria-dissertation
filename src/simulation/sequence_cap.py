"""
sequence_cap.py
---------------
The cap on the memory-heavy sequence arms in the run plan.

sasrec and transformer peak at 4.47 GiB of working set per process, so eight at once would want about 35.8 GiB on a
31.9 GiB machine. At most SEQUENCE_CAP processes run a sasrec or transformer cell at any moment (the
two arms together); the other slots take lighter arms' cells.

The cap is scheduling only. A dispatcher that holds a list of cells in planned order asks first_startable for the
next one to start: the first not yet started in planned order, unless it is a sequence arm's and SEQUENCE_CAP of
those are running, in which case the first lighter cell after it. No cell's inputs, seeds or results depend on when
it starts: each cell is its own fresh process, seeded by its own seed pair or draw, so the cap changes when a
cell runs and nothing in it (tests/test_sequence_cap.py, S3 and S4).

Used by the dispatchers that run arm cells on more than one process: settings_sweep._run_cells (the settings sweep),
tuning_harness.run_trials (the tuning trials) and replicate_matrix._run_cells_parallel (run_matrix's parallel mode,
--processes 2 to 8). run_matrix's serial mode, the default, runs one cell process at a time.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

SEQUENCE_ARMS = ("sasrec", "transformer")   # the memory-heavy sequence arms, counted together
SEQUENCE_CAP = 2                            # at most 2 processes running a sequence arm's cell at once


def is_sequence_arm(arm: str) -> bool:
    """True for a sasrec or transformer cell."""
    return str(arm) in SEQUENCE_ARMS


def first_startable(unstarted: Sequence[int], arm_of: Callable[[int], str], sequence_running: int,
                    before: Optional[int] = None) -> Optional[int]:
    """The planned position to start next, or None if none may start now.

    unstarted: the positions not yet started, in planned order. arm_of(k): position k's arm. sequence_running: how
    many sequence-arm cells are running now. before: if given, only positions below it may start (a dispatcher's stop
    rule). The first position in planned order is taken unless it is a sequence arm's and SEQUENCE_CAP of those are
    running; then the first lighter position after it. The cap is read at call time."""
    for k in unstarted:
        if before is not None and k >= before:
            return None
        if is_sequence_arm(arm_of(k)) and sequence_running >= SEQUENCE_CAP:
            continue
        return k
    return None
