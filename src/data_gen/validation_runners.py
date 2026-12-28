"""
validation_runners.py
---------------------
Digital Talaria - the held-out runners every early-stopping arm validates on.

Every learned arm that stops early chooses the epoch whose weights it keeps on
the same held-out set, a random draw of whole training runners, one fixed seed
and one set shared across the arms and across training seeds. Each arm fits
every statistic it standardizes or scales with on its training runners
only, without the held-out ones.

The set is a function of the sorted set of runner ids alone, drawn from a
stream seeded from VALIDATION_SPLIT_SEED with SHA-256, so it never depends
on row order, on an arm's own random stream, on the training seed or on the
global NumPy generator.

The number held out is int(n x VALIDATION_FRACTION), rounded down, and at
least 1: 9 of the 48 training runners. A cohort of fewer than 2 runners
cannot hold one out and still train, and raises.

Leak discipline: like parity_features, this module imports nothing from
src.simulation.

Usage:
    from src.data_gen.validation_runners import validation_runners

    held_out = validation_runners(p.runner_id for p in training)
"""

from __future__ import annotations

import hashlib
import random
from typing import FrozenSet, Iterable, List, Tuple

from src.data_gen import evaluation_ranges   # no src.simulation import (leak discipline)

VALIDATION_SPLIT_SEED = 42
VALIDATION_FRACTION   = 0.20


def n_validation(n_runners: int) -> int:
    """The number of runners held out of n_runners: int(n x 0.20), at least 1."""
    if n_runners < 2:
        raise ValueError(
            f"{n_runners} training runner(s): at least 2 are needed to hold one out "
            f"for early stopping and still train on another"
        )
    return max(1, int(n_runners * VALIDATION_FRACTION))


def _stream() -> random.Random:
    key  = f"{VALIDATION_SPLIT_SEED}|validation-runners"
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")
    return random.Random(seed)


def validation_runners(runner_ids: Iterable[str]) -> FrozenSet[str]:
    """The held-out runners for the training runners runner_ids (any order, duplicates allowed). Refused if
    any runner is in an evaluation-only range (the confirmatory cohort's, or a registered stand-in's); none is
    at the default."""
    ids = sorted({str(r) for r in runner_ids})
    evaluation_ranges.refuse_evaluation_only(ids, "validation_runners")
    return frozenset(_stream().sample(ids, n_validation(len(ids))))


def split_runners(runner_ids: Iterable[str]) -> Tuple[List[str], List[str]]:
    """(training, held out) runner ids, each sorted."""
    ids      = sorted({str(r) for r in runner_ids})
    held_out = validation_runners(ids)
    return [r for r in ids if r not in held_out], sorted(held_out)
