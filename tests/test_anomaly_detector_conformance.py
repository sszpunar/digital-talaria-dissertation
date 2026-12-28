"""
Bench conformance harness for the AnomalyDetector's checks.

Seven _check_* methods produce eight anomaly types: _check_acwr_danger returns ACWR_DANGER
(critical) OR ACWR_WARNING (alert). Each type is driven here on PerformanceLog and WearableData
objects built in the test process: it must fire on its own trigger (through its method and
through detect()), stay silent at a clear value, behave at its threshold boundary, and stay
silent one record short of its minimum input length.

The two ACWR branches are asserted separately because a count of
anomaly_detected, which is True for both, is not a count of ACWR_DANGER; only DANGER is
critical, so only DANGER rests TFN (requires_rest).

RECOVERY_DEFICIT and HRV_DEPRESSION cannot fire at the live call site: TFN passes one wearable
record where they need 4 and 14. This file tests the methods given their inputs, which for those two is the only
evidence of their behavior there is; it does not test, change or make reachable what the call site passes.

Nothing here calls WearableSimulator, any generator, build_simulation_checkin or the gate. The expected
table and every threshold are written out here, so a change to the module fails this file.
"""

import math
from datetime import date, timedelta

import numpy as np
import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.wearable_data import CumulativeLoadMetrics, RecoveryMetrics, WearableData
from src.models.tfn import anomaly_detector as ad
from src.models.tfn.anomaly_detector import AnomalyDetector, AnomalyResult

# anomaly_type -> (method, severity, requires_rest, recommended_action)
EXPECTED = {
    "ACWR_DANGER":      ("_check_acwr_danger",      "critical", True,  "rest"),
    "ACWR_WARNING":     ("_check_acwr_danger",      "alert",    False, "reduce"),
    "ADHERENCE_CRASH":  ("_check_adherence_crash",  "critical", True,  "rest"),
    "LOAD_SPIKE":       ("_check_load_spike",       "alert",    False, "reduce"),
    "RECOVERY_DEFICIT": ("_check_recovery_deficit", "alert",    False, "reduce"),
    "RPE_INFLATION":    ("_check_rpe_inflation",    "warning",  False, "reduce"),
    "VOLUME_COLLAPSE":  ("_check_volume_collapse",  "warning",  False, "proceed"),
    "HRV_DEPRESSION":   ("_check_hrv_depression",   "warning",  False, "reduce"),
}
TYPES = list(EXPECTED)

THRESHOLDS = {
    "LOAD_SPIKE_FACTOR": 1.40, "ADHERENCE_CRASH_THRESHOLD": 0.85,
    "ADHERENCE_CRASH_DAYS": 3,
    "RPE_INFLATION_MARGIN": 2, "RPE_INFLATION_DAYS": 4, "RECOVERY_DEFICIT_THRESHOLD": 0.35,
    "RECOVERY_DEFICIT_DAYS": 4, "ACWR_WARNING_THRESHOLD": 1.30, "ACWR_DANGER_THRESHOLD": 1.50,
    "VOLUME_COLLAPSE_FACTOR": 0.40, "VOLUME_COLLAPSE_WEEKS": 2, "HRV_DEPRESSION_STD": 1.5,
    "MIN_HISTORY_FOR_STATS": 14,
}


# ---------------------------------------------------------------------------
# Inputs, built from the real types
# ---------------------------------------------------------------------------

def _log(week, day=1, dist=5.0, adh=1.0, rpe_t=5, rpe_a=5, act="easy_run"):
    return PerformanceLog(
        runner_id="bench-01", week_number=week, day_number=day,
        training_phase=MARATHON_PHASE_SCHEDULE[week], prescribed_activity_type=act,
        prescribed_distance_mi=dist, actual_distance_mi=dist,
        prescribed_rpe_target=rpe_t, actual_rpe_reported=rpe_a,
        adherence_score=adh, adherence_status="full")


def _wear(i, acwr=None, readiness=None, hrv=None):
    rec = (RecoveryMetrics(readiness_score=readiness, hrv_rmssd_ms=hrv)
           if readiness is not None or hrv is not None else None)
    cum = CumulativeLoadMetrics(acwr=acwr) if acwr is not None else None
    return WearableData(runner_id="bench-01", record_date=date(2026, 1, 1) + timedelta(days=i),
                        source_device="simulated", recovery=rec, cumulative_load=cum)


def _weeks(vols, start=1):
    """One active entry per week, carrying that week's volume."""
    return [_log(start + i, dist=v) for i, v in enumerate(vols)]


# Five ordinary sessions in week 1, read in week 2: no check can fire on it
CLEAR_LOG = [_log(1, d) for d in range(1, 6)]
HRV_BASE = [55.0, 65.0] * 6 + [55.0]            # 13 values


def _case(atype, v):
    """(log_history, current_week, wearable_history, profile_baseline_mi) in which only atype's
    check can fire, at level v."""
    if atype in ("ACWR_DANGER", "ACWR_WARNING"):
        return CLEAR_LOG, 2, [_wear(0, acwr=v)], None
    if atype == "ADHERENCE_CRASH":
        return [_log(1, 1, adh=0.2), _log(1, 2, adh=0.2), _log(1, 3, adh=v)], 2, [], None
    if atype == "LOAD_SPIKE":
        return _weeks([10.0, 10.0, 10.0, v]), 5, [], None
    if atype == "RECOVERY_DEFICIT":
        return CLEAR_LOG, 2, [_wear(i, readiness=0.2) for i in range(3)] + [_wear(3, readiness=v)], None
    if atype == "RPE_INFLATION":
        return [_log(1, d, rpe_a=7) for d in range(1, 4)] + [_log(1, 4, rpe_a=5 + v)], 2, [], None
    if atype == "VOLUME_COLLAPSE":
        return _weeks([v, v]), 3, [], 10.0
    if atype == "HRV_DEPRESSION":
        return CLEAR_LOG, 2, [_wear(i, hrv=b) for i, b in enumerate(HRV_BASE)] + [_wear(13, hrv=v)], None
    raise KeyError(atype)


TRIGGER = {"ACWR_DANGER": 1.6, "ACWR_WARNING": 1.4, "ADHERENCE_CRASH": 0.2, "LOAD_SPIKE": 20.0,
           "RECOVERY_DEFICIT": 0.2, "RPE_INFLATION": 2, "VOLUME_COLLAPSE": 3.0, "HRV_DEPRESSION": 30.0}
CLEAR = {"ACWR_DANGER": 1.0, "ACWR_WARNING": 1.0, "ADHERENCE_CRASH": 1.0, "LOAD_SPIKE": 10.0,
         "RECOVERY_DEFICIT": 0.8, "RPE_INFLATION": 0, "VOLUME_COLLAPSE": 10.0, "HRV_DEPRESSION": 60.0}


def _call(det, atype, log, week, wear, profile):
    """The type's own method, called directly with the inputs detect() would pass it."""
    m = EXPECTED[atype][0]
    if m == "_check_acwr_danger":
        return det._check_acwr_danger(log, wear)
    if m in ("_check_adherence_crash", "_check_rpe_inflation"):
        return getattr(det, m)(log)
    if m in ("_check_load_spike", "_check_volume_collapse"):
        return getattr(det, m)(log, week, profile)
    return getattr(det, m)(wear)


def _detect(det, log, week, wear, profile):
    return det.detect(log_history=log, current_week=week, current_day=1,
                      wearable_history=wear, profile_baseline_mi=profile)


def _hrv_z(values):
    """HRV_DEPRESSION's documented statistic: the newest value against the population mean and
    std of all values including it (std + 1e-6), positive when depressed."""
    return (np.mean(values) - values[-1]) / (np.std(values) + 1e-6)


def _hrv_at_z(z_target):
    """Adjacent newest values straddling z_target: z(lo) >= z_target > z(hi)."""
    lo, hi = 0.0, float(np.mean(HRV_BASE))
    assert _hrv_z(HRV_BASE + [lo]) >= z_target > _hrv_z(HRV_BASE + [hi])
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if _hrv_z(HRV_BASE + [mid]) >= z_target:
            lo = mid
        else:
            hi = mid
    return lo, hi


@pytest.fixture
def det() -> AnomalyDetector:
    return AnomalyDetector()


# ---------------------------------------------------------------------------
# T1 composition
# ---------------------------------------------------------------------------

def test_composition_pinned():
    checks = sorted(n for n in vars(AnomalyDetector) if n.startswith("_check_"))
    assert checks == sorted({row[0] for row in EXPECTED.values()}) and len(checks) == 7
    assert len(EXPECTED) == 8
    assert {k: getattr(ad, k) for k in THRESHOLDS} == THRESHOLDS
    rest = {s: AnomalyResult(anomaly_detected=s != "none", severity=s).requires_rest
            for s in ("none", "warning", "alert", "critical")}
    assert rest == {"none": False, "warning": False, "alert": False, "critical": True}
    act = {s: AnomalyResult(anomaly_detected=s != "none", severity=s).requires_intervention
           for s in ("none", "warning", "alert", "critical")}
    assert act == {"none": False, "warning": False, "alert": True, "critical": True}


# ---------------------------------------------------------------------------
# T2-T4 own trigger, through the method and through detect(); clear value
# ---------------------------------------------------------------------------

def _assert_is(r, atype):
    _, severity, rest, action = EXPECTED[atype]
    assert r.anomaly_detected and r.anomaly_type == atype
    assert (r.severity, r.requires_rest, r.recommended_action) == (severity, rest, action)


@pytest.mark.parametrize("atype", TYPES)
def test_fires_on_own_trigger_method(det, atype):
    _assert_is(_call(det, atype, *_case(atype, TRIGGER[atype])), atype)


@pytest.mark.parametrize("atype", TYPES)
def test_fires_on_own_trigger_detect(det, atype):
    _assert_is(_detect(det, *_case(atype, TRIGGER[atype])), atype)


@pytest.mark.parametrize("atype", TYPES)
def test_silent_at_clear_value(det, atype):
    inputs = _case(atype, CLEAR[atype])
    assert not _call(det, atype, *inputs).anomaly_detected
    assert not _detect(det, *inputs).anomaly_detected


# ---------------------------------------------------------------------------
# T5 boundaries
# ---------------------------------------------------------------------------

def _boundary(atype):
    """(level that must fire, level that must not, the type the firing level returns)."""
    if atype == "ACWR_DANGER":       # [1.5, inf) DANGER, [1.3, 1.5) WARNING: the branch boundary
        return 1.5, math.nextafter(1.5, -math.inf), "ACWR_WARNING"
    if atype == "ACWR_WARNING":
        return 1.3, math.nextafter(1.3, -math.inf), None
    if atype == "ADHERENCE_CRASH":   # strict: < 0.85
        return math.nextafter(0.85, -math.inf), 0.85, None
    if atype == "LOAD_SPIKE":        # ratio >= 1.40; 14/10 is 1.40 exactly
        return 14.0, 13.99, None
    if atype == "RECOVERY_DEFICIT":  # strict: < 0.35
        return math.nextafter(0.35, -math.inf), 0.35, None
    if atype == "RPE_INFLATION":     # delta >= 2
        return 2, 1, None
    if atype == "VOLUME_COLLAPSE":   # strict: < 0.40 x 10.0 = 4.0
        return math.nextafter(4.0, -math.inf), 4.0, None
    if atype == "HRV_DEPRESSION":    # z >= 1.5
        above, below = _hrv_at_z(1.5)
        return above, below, None
    raise KeyError(atype)


@pytest.mark.parametrize("atype", TYPES)
def test_threshold_boundary(det, atype):
    fires, silent, other = _boundary(atype)
    if atype == "LOAD_SPIKE":        # five weeks, so the target week is not in its own baseline
        on = det._check_load_spike(_weeks([10.0] * 4 + [fires]), 6, None)
        off = det._check_load_spike(_weeks([10.0] * 4 + [silent]), 6, None)
    else:
        on = _call(det, atype, *_case(atype, fires))
        off = _call(det, atype, *_case(atype, silent))
    _assert_is(on, atype)
    if other is None:
        assert not off.anomaly_detected
    else:
        _assert_is(off, other)


# ---------------------------------------------------------------------------
# T6 minimum input length: one short is silent even when every value triggers
# ---------------------------------------------------------------------------

def _min_length(atype):
    """(inputs one short, inputs at the minimum, the type expected at the minimum)."""
    if atype == "ACWR_DANGER":       # device: one record
        return (CLEAR_LOG, 2, [], None), (CLEAR_LOG, 2, [_wear(0, acwr=1.6)], None), "ACWR_DANGER"
    if atype == "ACWR_WARNING":      # log fallback: five log weeks, no device ACWR
        return ((_weeks([10.0, 10.0, 10.0, 20.0]), 5, [], None),
                (_weeks([10.0, 10.0, 10.0, 10.0, 14.0]), 6, [], None), "ACWR_WARNING")
    if atype == "ADHERENCE_CRASH":
        return (([_log(1, d, adh=0.2) for d in (1, 2)], 2, [], None),
                ([_log(1, d, adh=0.2) for d in (1, 2, 3)], 2, [], None), atype)
    if atype == "LOAD_SPIKE":        # the target week is current_week - 1
        return ((_weeks([10.0, 10.0, 10.0, 20.0]), 6, [], None),
                (_weeks([10.0, 10.0, 10.0, 20.0]), 5, [], None), atype)
    if atype == "RECOVERY_DEFICIT":
        return ((CLEAR_LOG, 2, [_wear(i, readiness=0.2) for i in range(3)], None),
                (CLEAR_LOG, 2, [_wear(i, readiness=0.2) for i in range(4)], None), atype)
    if atype == "RPE_INFLATION":
        return (([_log(1, d, rpe_a=7) for d in range(1, 4)], 2, [], None),
                ([_log(1, d, rpe_a=7) for d in range(1, 5)], 2, [], None), atype)
    if atype == "VOLUME_COLLAPSE":
        return (_weeks([3.0]), 2, [], 10.0), (_weeks([3.0, 3.0]), 3, [], 10.0), atype
    if atype == "HRV_DEPRESSION":
        return ((CLEAR_LOG, 2, [_wear(i, hrv=b) for i, b in enumerate(HRV_BASE[:12])] + [_wear(12, hrv=30.0)],
                 None),
                (CLEAR_LOG, 2, [_wear(i, hrv=b) for i, b in enumerate(HRV_BASE)] + [_wear(13, hrv=30.0)],
                 None), atype)
    raise KeyError(atype)


@pytest.mark.parametrize("atype", TYPES)
def test_minimum_input_length(det, atype):
    short, enough, expect = _min_length(atype)
    assert not _call(det, atype, *short).anomaly_detected
    _assert_is(_call(det, atype, *enough), expect)


# ---------------------------------------------------------------------------
# T7 the two-return method; T8 which ACWR it reads
# ---------------------------------------------------------------------------

def test_acwr_branches_are_distinguishable(det):
    danger = det._check_acwr_danger(CLEAR_LOG, [_wear(0, acwr=1.6)])
    warning = det._check_acwr_danger(CLEAR_LOG, [_wear(0, acwr=1.4)])
    # The trap: anomaly_detected cannot tell them apart
    assert danger.anomaly_detected and warning.anomaly_detected
    assert (danger.anomaly_type, warning.anomaly_type) == ("ACWR_DANGER", "ACWR_WARNING")
    assert (danger.severity, warning.severity) == ("critical", "alert")
    assert (danger.requires_rest, warning.requires_rest) == (True, False)


def test_acwr_reads_newest_device_value_before_the_log(det):
    assert not det._check_acwr_danger(CLEAR_LOG, [_wear(0, acwr=1.6), _wear(1, acwr=1.0)]).anomaly_detected
    _assert_is(det._check_acwr_danger(CLEAR_LOG, [_wear(0, acwr=1.6), _wear(1)]), "ACWR_DANGER")
    firing_log = _weeks([10.0, 10.0, 10.0, 10.0, 20.0])
    _assert_is(det._check_acwr_danger(firing_log, []), "ACWR_DANGER")
    assert not det._check_acwr_danger(firing_log, [_wear(0, acwr=1.0)]).anomaly_detected
