"""
Exogenous week-to-week load variation.

The simulator's week-to-week variation was roughly nine times too small:
87.3% of the variation in the weekly executed/prescribed ratio was between
runners, leaving a within-runner SD of about 4.8% against 42 to 49%
measured in real logs. Three things depended on
fixing it, so the calibration is tested rather than assumed: an
acute-over-chronic hazard is inert without it, a pre-block observation
window is worthless without it, and it explains the weak load channel.

The multiplier is capped at 1.0, so three calibration tests below check the capped lognormal's closed form.
"""

from __future__ import annotations

import math
import statistics as st

import pytest

from src.simulation.seeding import replicate_seed
from src.simulation.week_context import (
    DISRUPTION_RATE,
    EXOGENOUS_CV,
    WeekContext,
    week_context,
)

RUNNERS = [f"R{i:04d}" for i in range(1500)]
WEEKS = range(1, 21)


def _capped_lognormal(cv):
    """Mean, SD and CV of min(Y, 1.0), Y lognormal with unit mean and this CV."""
    phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))  # noqa: E731
    s2 = math.log1p(cv * cv)
    s = math.sqrt(s2)
    mean = 2.0 * phi(-s / 2.0)
    sd = math.sqrt(math.exp(s2) * phi(-1.5 * s) + phi(-s / 2.0) - mean * mean)
    return mean, sd, sd / mean


@pytest.fixture(scope="module")
def blocks():
    """One 20-week block of contexts per runner."""
    return {r: [week_context(r, w, seed=0) for w in WEEKS] for r in RUNNERS}


# --------------------------------------------------------------------
# Determinism — the basis of paired comparisons across arms
# --------------------------------------------------------------------

def test_same_runner_week_and_seed_give_the_same_context():
    assert week_context("R0007", 5, seed=0) == week_context("R0007", 5, seed=0)


def test_seed_changes_the_world():
    assert week_context("R0007", 5, seed=0) != week_context("R0007", 5, seed=1)


def test_runner_and_week_are_both_part_of_the_draw():
    a = week_context("R0007", 5, seed=0)
    assert a != week_context("R0008", 5, seed=0)
    assert a != week_context("R0007", 6, seed=0)


def test_draw_does_not_depend_on_visit_order():
    """
    Derived by hashing rather than by advancing a shared generator, so a
    runner-week is identical whichever arm is running and in whatever
    order the simulation reaches it. This is what makes arms paired.
    """
    forward = [week_context(r, 3, seed=0) for r in RUNNERS[:50]]
    backward = [week_context(r, 3, seed=0) for r in reversed(RUNNERS[:50])]
    assert forward == list(reversed(backward))


def test_replicate_seed_sets_and_restores_the_stream():
    before = week_context("R0007", 5)
    with replicate_seed(991):
        inside = week_context("R0007", 5)
    assert week_context("R0007", 5) == before
    assert inside != before


# --------------------------------------------------------------------
# Calibration against real logs
# --------------------------------------------------------------------

def test_availability_mean_is_the_capped_lognormals(blocks):
    """
    The cap moves the ramp's level down, to the capped lognormal's mean (about 0.844 at EXOGENOUS_CV).
    """
    active = [c.executed_load_multiplier for b in blocks.values() for c in b if not c.lost]
    assert max(active) <= 1.0
    assert st.mean(active) == pytest.approx(_capped_lognormal(EXOGENOUS_CV)[0], abs=0.01)


def test_availability_cv_is_the_capped_lognormals_not_the_measured_target(blocks):
    """
    The sourced CV, 0.41, is not realized: the capped CV is about 0.217 at EXOGENOUS_CV.
    """
    active = [c.executed_load_multiplier for b in blocks.values() for c in b if not c.lost]
    cv = st.pstdev(active) / st.mean(active)
    assert cv == pytest.approx(_capped_lognormal(EXOGENOUS_CV)[2], abs=0.02)


def test_disruption_prevalence_matches_the_measured_target(blocks):
    """
    About 65% of runners lose at least one week in twenty, taken at the
    18-active-week threshold where the FitRec figure is least contaminated
    by app abandonment.
    """
    prevalence = st.mean([any(c.lost for c in b) for b in blocks.values()])
    assert prevalence == pytest.approx(0.655, abs=0.04)


def test_mean_lost_weeks_matches_the_measured_target(blocks):
    lost = [sum(1 for c in b if c.lost) for b in blocks.values()]
    assert st.mean(lost) == pytest.approx(1.04, abs=0.12)


def test_variation_is_the_capped_lognormals_and_above_what_it_replaced(blocks):
    """
    The simulator's within-runner SD was 0.048. Anything near that leaves
    the acute-over-chronic hazard inert, which is the defect this fixes.

    The cap roughly halves the SD, to the capped lognormal's (about 0.18 at EXOGENOUS_CV), about 3.8
    times the 0.048 it replaced. Whether that leaves the acute-over-chronic hazard enough memory signal is not tested here: unknown.
    """
    active = [c.executed_load_multiplier for b in blocks.values() for c in b if not c.lost]
    assert st.pstdev(active) == pytest.approx(_capped_lognormal(EXOGENOUS_CV)[1], abs=0.01)
    assert st.pstdev(active) > 0.048


# --------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------

def test_zero_cv_gives_an_undisturbed_week():
    ctx = week_context("R0001", 4, seed=0, cv=0.0, disruption_rate=0.0)
    assert ctx == WeekContext(executed_load_multiplier=1.0, disrupted=False)


def test_disruption_rate_zero_never_loses_a_week():
    assert not any(week_context(r, w, seed=0, disruption_rate=0.0).lost
                   for r in RUNNERS[:200] for w in WEEKS)


def test_disruption_rate_one_always_loses_the_week():
    ctx = week_context("R0001", 4, seed=0, disruption_rate=1.0)
    assert ctx.lost and ctx.executed_load_multiplier == 0.0 and ctx.disrupted


def test_cv_scales_the_spread():
    def spread(cv):
        vals = [week_context(r, 2, seed=0, cv=cv, disruption_rate=0.0).executed_load_multiplier
                for r in RUNNERS]
        return st.pstdev(vals)
    assert spread(0.1) < spread(EXOGENOUS_CV) < spread(0.8)


@pytest.mark.parametrize("cv, rate", [(-0.1, 0.05), (0.4, -0.01), (0.4, 1.5)])
def test_invalid_parameters_are_rejected(cv, rate):
    with pytest.raises(ValueError):
        week_context("R0001", 1, seed=0, cv=cv, disruption_rate=rate)


def test_availability_is_strictly_positive_on_ordinary_weeks(blocks):
    assert all(c.executed_load_multiplier > 0.0 for b in blocks.values()
               for c in b if not c.lost)


def test_lost_reports_disruption_rather_than_inferring_it_from_zero():
    """
    A near-zero ordinary week must not be counted as a disruption, so the
    flag is carried rather than derived from the multiplier.
    """
    ctx = WeekContext(executed_load_multiplier=0.001, disrupted=False)
    assert not ctx.disrupted and ctx.lost is False
