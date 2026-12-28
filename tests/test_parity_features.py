"""Tests for the observable parity features."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import pytest

from src.data_gen import parity_features as pf
from src.data_gen.training_load import HIGH_INTENSITY_MIN_GOAL_RPE


@dataclass
class E:
    """A minimal observable log entry."""

    week_number: int
    day_number: int
    prescribed_activity_type: str = "easy_run"
    prescribed_rpe_target: int = 4
    actual_distance_mi: float = 5.0
    actual_duration_min: float = 50.0
    actual_rpe_reported: int = 4
    adherence_status: str = "full"
    adherence_score: float = 1.0   # the protocol names adherence_score (the log's default, 1.0)
    prescribed_duration_min: float = 50.0   # share_lags reads it (share = actual / prescribed duration, on a non-rest entry with a positive prescribed duration); 50.0 is actual_duration_min's default, so a default entry is done as planned


def _rest(w: int, d: int) -> E:
    return E(w, d, "rest", 1, 0.0, 0.0, 1, "full")


def _skip(w: int, d: int) -> E:
    return E(w, d, "easy_run", 4, 0.0, 0.0, 1, "skipped")


def test_parity_module_never_imports_the_simulator():
    # Leak discipline as a property: a clean interpreter importing the parity
    # features must not have loaded the ground truth or anything simulator-side.
    code = ("import sys, src.data_gen.parity_features; "
            "bad = [m for m in sys.modules if m.startswith('src.simulation')]; "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_hand_computed_week():
    # Week 1: run, rest, hard run, skipped, run, cross-train, rest. Read at week 2 day 1 (d = 7).
    log = [
        E(1, 1, actual_distance_mi=5.0, actual_duration_min=50.0, actual_rpe_reported=4),
        _rest(1, 2),
        E(1, 3, "interval", 8, 4.0, 30.0, 8),
        _skip(1, 4),
        E(1, 5, actual_distance_mi=6.0, actual_duration_min=60.0, actual_rpe_reported=5),
        E(1, 6, "cross_train", 3, 3.0, 40.0, 3),
        _rest(1, 7),
    ]
    # missed_14d counts days with no entry, and a plan-maker
    # reads the view, where the skipped day is a gap.
    f = pf.parity_features(pf.observed(log), 2, 1)
    load = 4 * 50 + 8 * 30 + 5 * 60 + 3 * 40
    assert f.load_7d == load and f.load_28d == load
    assert f.days_since_rest == 1                # day index 6 was rest
    assert f.days_since_high == 7 - 2            # interval on day index 2
    assert f.volume_trend == pytest.approx(1.0)  # one week of history: both windows equal
    assert f.missed_14d == 1
    assert f.high_share_28d == pytest.approx(240 / load)


def test_only_days_before_the_reading_count():
    log = [E(1, d) for d in range(1, 8)]
    a = pf.parity_features(log[:3], 1, 4)
    b = pf.parity_features(log, 1, 4)
    assert a == b


def test_reported_rpe_drives_load_and_prescribed_rpe_drives_intensity():
    # Drift raises reported RPE: it enters the observable load, but a long
    # easy run that is reported hard is still not a high-intensity session.
    drifted = [E(1, 1, "long_run", 4, 20.0, 200.0, HIGH_INTENSITY_MIN_GOAL_RPE + 1)]
    f = pf.parity_features(drifted, 1, 2)
    assert f.load_7d == 200.0 * (HIGH_INTENSITY_MIN_GOAL_RPE + 1)
    assert f.high_share_28d == 0.0 and f.days_since_high == pf.DAYS_SINCE_CAP


def test_pre_log_reads_as_rested_with_no_high_work():
    f = pf.parity_features([], 1, 1)
    # The groups are 0.0 before the log; with no E-zone run pace_change_14d is 0.0 and no_pace_info_14d is 1.0.
    assert f == pf.ParityFeatures(0.0, 0.0, 1.0, pf.DAYS_SINCE_CAP, 1.0, 0.0, 0.0, 0.0, 1.0, (0.0,) * pf.ADHERENCE_LAGS_D,
                                  (0.0,) * pf.ADHERENCE_EARLY_LAGS_D, (0.0,) * pf.LOAD_LAGS_D, (0.0,) * pf.HIGH_LAGS_D, (0.0,) * pf.MILES_LAGS_D, (0.0,) * pf.MISSED_LAGS_D, (0.0,) * 2 * len(pf.EWMA_TAUS_D), (0.0,) * len(pf.BUSSO_TAU3_D) * len(pf.BUSSO_TAUS_D), (0.0,) * pf.SHARE_LAGS_D)
    three_runs = [E(1, d) for d in (1, 2, 3)]
    assert pf.parity_features(three_runs, 1, 4).days_since_rest == 4


def test_volume_trend_tracks_a_rising_week():
    steady = [E(w, d, actual_distance_mi=4.0) for w in (1, 2, 3, 4) for d in range(1, 8)]
    assert pf.parity_features(steady, 5).volume_trend == pytest.approx(1.0)
    rising = steady[:21] + [E(4, d, actual_distance_mi=8.0) for d in range(1, 8)]
    assert pf.parity_features(rising, 5).volume_trend == pytest.approx(8.0 / 5.0)
    # Non-running distance is not volume.
    xt = steady + [E(5, 1, "cross_train", 3, 30.0, 60.0, 3)]
    assert pf.parity_features(xt, 5, 2).volume_trend == pf.parity_features(steady, 5, 2).volume_trend


def test_windows_roll_off():
    log = [E(1, 1, actual_duration_min=100.0)]
    # Day index 0; a window of width w read at d covers days d-w .. d-1.
    assert pf.parity_features(log, 2, 1).load_7d == 400.0        # d = 7
    assert pf.parity_features(log, 2, 2).load_7d == 0.0          # d = 8
    assert pf.parity_features(log, 5, 1).load_28d == 400.0       # d = 28
    assert pf.parity_features(log, 5, 2).load_28d == 0.0
    # missed_14d counts days with no entry, so the log is dense but
    # for one gap, at day index 0 (a session missed, as the view shows it).
    gap = [E(w, d) for w in (1, 2, 3) for d in range(1, 8) if (w, d) != (1, 1)]
    assert pf.parity_features(gap, 3, 1).missed_14d == 1         # d = 14
    assert pf.parity_features(gap, 3, 2).missed_14d == 0
    assert pf.observed([_skip(1, 1)]) == []                      # the skipped session is the gap


def test_days_since_are_capped():
    log = [E(1, 1, "interval", 8, 4.0, 30.0, 8)] + [E(w, d) for w in range(1, 7) for d in range(1, 8)][1:]
    f = pf.parity_features(log, 7)
    assert f.days_since_high == pf.DAYS_SINCE_CAP and f.days_since_rest == pf.DAYS_SINCE_CAP


def test_feature_vector_order_is_declared():
    f = pf.ParityFeatures(*range(9), tuple(float(k) for k in range(9, 37)),
                          tuple(float(k) for k in range(37, 93)), tuple(float(k) for k in range(93, 177)), tuple(float(k) for k in range(177, 261)), tuple(float(k) for k in range(261, 289)), tuple(float(k) for k in range(289, 373)), tuple(float(k) for k in range(373, 395)), tuple(float(k) for k in range(395, 404)), tuple(float(k) for k in range(404, 488)))
    assert list(f.as_array()) == list(range(488))
    assert pf.FEATURE_NAMES[0] == "load_7d" and len(pf.FEATURE_NAMES) == 488
    assert pf.FEATURE_NAMES[7] == "pace_change_14d" and pf.FEATURE_NAMES[8] == "no_pace_info_14d"
    assert pf.FEATURE_NAMES[-1] == "share_lag_1d"
