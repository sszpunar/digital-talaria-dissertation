"""
The LOAD_SPIKE personal volume baseline ROLLS with the target week.

The baseline is the mean of the four weeks preceding the target week, not a baseline frozen at the
mean of the log's earliest four weeks. test_anomaly_detector_conformance.py::test_threshold_boundary[LOAD_SPIKE]
catches the target week INSIDE its own baseline; it cannot see a freeze, because on its five-week log the
earliest four weeks and the four weeks preceding the target are the same four weeks.

So these tests are built where the two definitions come apart: a log long enough that the four weeks
preceding a late target are not the earliest four, and whose weekly volume MOVES, so different
windows have different means. A frozen baseline returns the same value for every target week on such
a log; a rolling one cannot. On a flat log the two agree, which is why the ramp is required.

Inputs are built in the test process from the real PerformanceLog type: one active entry per week,
carrying that week's volume. Nothing here calls a generator, the simulator or the gate.
"""

import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.models.tfn import anomaly_detector as ad


def _weeks(vols):
    """Weeks 1..len(vols), one active entry per week carrying that week's volume."""
    return [PerformanceLog(
        runner_id="bench-rolling", week_number=w, day_number=1,
        training_phase=MARATHON_PHASE_SCHEDULE[w], prescribed_activity_type="easy_run",
        prescribed_distance_mi=v, actual_distance_mi=v,
        prescribed_rpe_target=5, actual_rpe_reported=5,
        adherence_score=1.0, adherence_status="full") for w, v in enumerate(vols, start=1)]


# Week w carries 10 + w miles: 11, 12, ..., 29 over weeks 1-19, the gate's slice at current_week 20.
RAMP = [10.0 + w for w in range(1, 20)]


def test_baseline_for_a_late_week_differs_from_an_early_week_on_a_moving_log():
    """The freeze itself. Frozen: both targets read weeks 1-4 (12.5). Rolling: week 5 reads weeks
    1-4 (12.5) and week 19 reads weeks 15-18 (26.5)."""
    log = _weeks(RAMP)
    early = ad._personal_volume_baseline(log, 5)
    late = ad._personal_volume_baseline(log, 19)
    assert early == pytest.approx(12.5)
    assert late != pytest.approx(early), "the baseline did not move with the target week: it is frozen"
    assert late == pytest.approx((25.0 + 26.0 + 27.0 + 28.0) / 4)       # weeks 15-18, target 19 excluded
    # The precondition, shown: on a flat log a rolling baseline does not move either.
    flat = _weeks([20.0] * 19)
    assert ad._personal_volume_baseline(flat, 19) == pytest.approx(ad._personal_volume_baseline(flat, 5))


def test_an_intended_gradual_build_is_not_a_spike_late_in_the_plan():
    """The freeze's consequence through the check. Week 19 (29 mi) against the four weeks before it
    (26.5 mi) is a ratio of 1.09, under LOAD_SPIKE_FACTOR; against the frozen weeks 1-4 (12.5 mi) it
    is 2.32 and fires. No week of this ramp is 40% above its own preceding four."""
    log = _weeks(RAMP)
    r = ad.AnomalyDetector()._check_load_spike(log, 20, None)
    assert not r.anomaly_detected, f"a +1 mi/week build fired {r.anomaly_type} at week 20: {r.features}"
    # Bite inside the test: the same log with week 19 raised to 1.5 x its preceding four does fire,
    # so the silence above is the comparand's, not a dead check. (Clear of the 1.40 boundary, which
    # test_anomaly_detector_conformance.py::test_threshold_boundary pins; 1.40 x 26.5 lands under it
    # in floating point.)
    spiked = _weeks(RAMP[:18] + [1.5 * 26.5])
    assert ad.AnomalyDetector()._check_load_spike(spiked, 20, None).anomaly_type == "LOAD_SPIKE"
