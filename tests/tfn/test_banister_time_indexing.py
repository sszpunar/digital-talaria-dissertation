"""
Banister encoder — decay by elapsed time, not by observation count.

The fitness and fatigue time constants are daily (tau = 45 and 15 days),
so each step of the recursion must decay the state by the number of days
that actually elapsed. The encoder previously applied exactly one day of
decay per log entry, which is correct only when the history contains one
entry per calendar day with no gaps.

Simulated cohorts are dense: 7 entries per runner-week, every gap one
day. The defect is therefore inert in simulation, and the tests below
pin that down — any change here must leave dense-log behavior bit
identical, or every result computed on a simulated cohort moves.

Real logs are sparse. On a four-week absence the old recursion
overstated fatigue roughly fivefold, because it charged four decay steps
for twenty-eight days of rest.

What these tests cover. compute_state and compute_rolling_states read the
log only: there is no device-TRIMP substitution and no readiness blend, so there
is no wearable path for these tests to be blind to. They
pin the log-only recursion -- the elapsed-day calendar, dense-history bit
identity with the legacy recursion, decay across gaps, and same-day entries.
The absence of a device input is asserted where it belongs, as a signature
check in tests/tfn/test_tfn.py ("wearable" not in compute_state's
parameters).
"""

from __future__ import annotations

import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.models.tfn.banister_encoder import (
    DECAY_FATIGUE,
    DECAY_FITNESS,
    BanisterEncoder,
    _compute_trimp,
    _elapsed_day,
)

RUNNER = "20-F-PA-01"


def _log(week: int, day: int, dist: float = 6.0) -> PerformanceLog:
    """A single completed easy run on the given week and day."""
    return PerformanceLog(
        runner_id=RUNNER,
        week_number=week,
        day_number=day,
        training_phase=MARATHON_PHASE_SCHEDULE.get(week, "base"),
        prescribed_activity_type="easy_run",
        prescribed_distance_mi=dist,
        prescribed_duration_min=dist * 10,
        prescribed_rpe_target=5,
        prescribed_weekly_volume_mi=dist * 6,
        weekly_volume_at_entry_mi=0.0,
        actual_distance_mi=dist,
        actual_duration_min=dist * 10,
        actual_rpe_reported=5,
        adherence_status="full",
        adherence_score=1.0,
        progressive_overload_compliant=True,
        periodization_compliant=True,
        ten_percent_rule_compliant=True,
    )


def _legacy_final(history):
    """The pre-fix recursion: one decay step per observation."""
    fitness = fatigue = 0.0
    for log in sorted(history, key=lambda e: (e.week_number, e.day_number)):
        trimp = _compute_trimp(log)
        fitness = fitness * DECAY_FITNESS + trimp
        fatigue = fatigue * DECAY_FATIGUE + trimp
    return fitness, fatigue


@pytest.fixture(scope="module")
def encoder() -> BanisterEncoder:
    return BanisterEncoder()


# --------------------------------------------------------------------
# The day index
# --------------------------------------------------------------------

@pytest.mark.parametrize(
    "week, day, expected",
    [(1, 1, 0), (1, 7, 6), (2, 1, 7), (3, 4, 17), (20, 7, 139)],
)
def test_elapsed_day_matches_training_calendar(week, day, expected):
    """Week 1 day 1 is day zero, matching simulated_timestamp()."""
    assert _elapsed_day(_log(week, day)) == expected


# --------------------------------------------------------------------
# Dense logs: the fix must change nothing
# --------------------------------------------------------------------

def test_dense_history_is_bit_identical_to_legacy(encoder):
    """
    Every simulated runner-week holds 7 entries with a one-day gap, so
    the new recursion must reproduce the old one exactly. A failure here
    means every published simulation result has moved.
    """
    history = [_log(w, d) for w in range(1, 21) for d in range(1, 8)]
    state = encoder.compute_state(history)
    legacy_fitness, legacy_fatigue = _legacy_final(history)

    assert state.fitness == round(legacy_fitness, 6)
    assert state.fatigue == round(legacy_fatigue, 6)


def test_dense_rolling_states_are_bit_identical_to_legacy(encoder):
    """The same guarantee for the rolling states used at training time."""
    history = [_log(w, d) for w in range(1, 21) for d in range(1, 8)]
    states = encoder.compute_rolling_states(history)

    fitness = fatigue = 0.0
    for i, log in enumerate(sorted(history, key=lambda e: (e.week_number,
                                                           e.day_number))):
        assert states[i].fitness == round(fitness, 6)
        assert states[i].fatigue == round(fatigue, 6)
        trimp = _compute_trimp(log)
        fitness = fitness * DECAY_FITNESS + trimp
        fatigue = fatigue * DECAY_FATIGUE + trimp


# --------------------------------------------------------------------
# Sparse logs: the fix must bite
# --------------------------------------------------------------------

def test_gap_decays_by_elapsed_days_not_by_one_step(encoder):
    """
    Two identical sessions 28 days apart. The state after the second
    must equal the first session's TRIMP decayed by 28 days, plus the
    second session's TRIMP.
    """
    history = [_log(1, 1), _log(5, 1)]
    trimp = _compute_trimp(history[0])

    state = encoder.compute_state(history)

    assert state.fitness == pytest.approx(trimp * DECAY_FITNESS ** 28 + trimp)
    assert state.fatigue == pytest.approx(trimp * DECAY_FATIGUE ** 28 + trimp)


def test_absence_no_longer_overstates_fatigue(encoder):
    """
    Four weeks of training, four weeks away, then a return session. The
    legacy recursion charged one decay step for the whole absence and so
    reported a returning runner as heavily fatigued rather than
    detrained.
    """
    history = [_log(w, d) for w in (1, 2, 3, 4) for d in (1, 3, 5)]
    history.append(_log(9, 1))

    state = encoder.compute_state(history)
    _, legacy_fatigue = _legacy_final(history)

    assert state.fatigue < legacy_fatigue / 4.0
    assert state.fatigue < state.fitness


def test_same_day_entries_do_not_decay(encoder):
    """
    Two sessions on one day give a gap of zero, so the TRIMPs add with
    no decay between them. A double day is not two days of recovery.
    """
    single = encoder.compute_state([_log(1, 1, dist=12.0)])
    double = encoder.compute_state([_log(1, 1, dist=6.0), _log(1, 1, dist=6.0)])

    # 12 miles at once and 6 + 6 on the same day differ in TRIMP because
    # duration scales with distance, so compare against the recursion
    # rather than against each other.
    pair = [_log(1, 1, dist=6.0), _log(1, 1, dist=6.0)]
    expected = sum(_compute_trimp(log) for log in pair)

    assert double.fitness == pytest.approx(expected)
    assert double.fatigue == pytest.approx(expected)
    assert single.fitness > 0.0
