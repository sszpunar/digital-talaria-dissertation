"""
evaluation_ranges.py
--------------------
Digital Talaria - the runner index ranges that are evaluation-only.

A runner in an evaluation-only range is simulated and scored, and nothing trains on it: the training split
(training_split.build_training_split), the held-out draw (validation_runners.validation_runners) and the behavior pick
(harness_action_space.behavior_pick) each refuse one, so that "a confirmatory store is never split" holds even for a
caller that bypasses src.simulation.run_stores.RunStores.

The ranges are:
  - the confirmatory cohort's filed range (profile_generator.in_confirmatory_range): indices 2,000,000 to 2,002,999;
  - any stand-in range a test registers through the test-only override (stand_in_range), for a stand-in member
    built by profile_generator.generate_confirmatory_member(..., test_only_override=TEST_ONLY_OVERRIDE). A stand-in
    range is also the confirmatory cohort for race_day_record.cohort_of while it is registered. None is registered
    outside a test.

At the study default no study runner is in a range (the ranges are disjoint), so nothing at the default moves.

Leak discipline: this module imports nothing from src.simulation, so validation_runners may import it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator, List, Optional, Tuple

from src.data_gen import profile_generator as pg

# Test-only: the stand-in ranges registered through the override, as (first index, size)
_STAND_INS: List[Tuple[int, int]] = []


class EvaluationOnlyRunner(ValueError):
    """A training-side read (the split, the held-out draw, the behavior pick) was given an evaluation-only runner."""


def stand_in_ranges() -> Tuple[Tuple[int, int], ...]:
    """The stand-in ranges registered now, as (first index, size)."""
    return tuple(_STAND_INS)


def in_stand_in_range(index: Optional[int]) -> bool:
    """Whether a cohort index is in a registered stand-in range."""
    return index is not None and any(lo <= index < lo + n for lo, n in _STAND_INS)


def is_evaluation_only(runner_id: str) -> bool:
    """Whether the runner is in the declared confirmatory range or a registered stand-in range."""
    index = pg.runner_index(str(runner_id))
    return index is not None and (pg.in_confirmatory_range(index) or in_stand_in_range(index))


def refuse_evaluation_only(runner_ids: Iterable[str], where: str) -> None:
    """Raise EvaluationOnlyRunner naming the count and the first few, if any runner is evaluation-only."""
    bad = sorted({str(r) for r in runner_ids if is_evaluation_only(str(r))})
    if bad:
        raise EvaluationOnlyRunner(
            f"refused: {where} was given {len(bad)} evaluation-only runner(s) (the confirmatory cohort's range, or "
            f"a registered stand-in range), first {bad[:3]}; a confirmatory store is simulated and scored only, and "
            f"never split, held out or picked from")


@contextmanager
def stand_in_range(first_index: int, size: int, *, test_only_override: object) -> Iterator[None]:
    """
    Test-only: register [first_index, first_index + size) as evaluation-only (and as the confirmatory cohort for
    race_day_record.cohort_of) inside the block. It takes profile_generator.TEST_ONLY_OVERRIDE only, and refuses a
    range touching the filed one, as generate_confirmatory_member's override does.
    """
    if test_only_override is not pg.TEST_ONLY_OVERRIDE:
        raise TypeError("stand_in_range takes TEST_ONLY_OVERRIDE only")
    first_index, size = int(first_index), int(size)
    if size < 1 or first_index < 0:
        raise ValueError(f"refused: first_index {first_index}, size {size}")
    if (first_index < pg.CONFIRMATORY_FIRST_INDEX + pg.CONFIRMATORY_SIZE
            and pg.CONFIRMATORY_FIRST_INDEX < first_index + size):
        raise ValueError("refused: a stand-in range never touches the confirmatory cohort's filed range")
    entry = (first_index, size)
    _STAND_INS.append(entry)
    try:
        yield
    finally:
        _STAND_INS.remove(entry)
