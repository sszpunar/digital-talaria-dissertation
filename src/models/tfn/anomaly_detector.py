"""
anomaly_detector.py
-------------------
Digital Talaria – Safety Layer
Training Load Anomaly Detector

Detects abnormal patterns in a runner's training history that may
indicate overtraining, injury risk, or physiological distress — even
when the runner has not reported symptoms in their daily check-in.

Detection strategy:
    Rule-based pattern detection is the primary mechanism, operating
    on rolling windows of PerformanceLog entries and WearableData.
    An isolation-forest-style statistical threshold is used as a
    secondary signal on feature deviations from the runner's personal
    baseline.

    Rule-based detection is fast, interpretable, and requires no
    training data — critical for cold-start runners in weeks 1–4.
    Statistical detection improves as history accumulates (week 5+).

Detected patterns:
    LOAD_SPIKE        — single-week volume far above personal baseline
    ADHERENCE_CRASH   — multi-day consecutive skips or very low scores
    RPE_INFLATION     — reported RPE consistently above prescribed target
    RECOVERY_DEFICIT  — wearable readiness consistently below threshold
    ACWR_DANGER       — acute:chronic workload ratio in danger zone
    VOLUME_COLLAPSE   — sudden multi-week volume drop below baseline
    HRV_DEPRESSION    — HRV trend significantly below personal baseline

Output:
    AnomalyResult dataclass:
        anomaly_detected: bool
        anomaly_type:     str
        severity:         str  — "warning" | "alert" | "critical"
        confidence:       float — 0–1
        message:          str
        recommended_action: str
        features:         dict — values that triggered detection

References:
    Gabbett (2016)          — ACWR and injury risk
    Foster et al. (2001)    — Session RPE and training load monitoring
    Meeusen et al. (2013)   — Overtraining syndrome consensus statement
    Le Meur et al. (2013)   — Overreaching markers in endurance athletes
    Saw et al. (2016)       — HRV as a monitoring tool
"""

from __future__ import annotations

import operator

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.data_gen.performance_log import PerformanceLog


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

# Load spike — single week volume exceeds baseline by this factor
LOAD_SPIKE_FACTOR           = 1.40   # > 40% above personal baseline
# The operator _check_load_spike applies to the ratio and LOAD_SPIKE_FACTOR, named so that the panels
# (src/evaluation/panels.py) apply this one and hold no copy: ratio >= LOAD_SPIKE_FACTOR.
LOAD_SPIKE_OPERATOR         = operator.ge

# Adherence crash — consecutive days below this score
# Stated at the generator's own full/partial cut, FULL_COMPLETION_THRESHOLD.
ADHERENCE_CRASH_THRESHOLD   = 0.85
ADHERENCE_CRASH_DAYS        = 3      # days in a row

# RPE inflation — reported RPE exceeds prescribed by this margin, sustained
RPE_INFLATION_MARGIN        = 2      # points above prescribed
RPE_INFLATION_DAYS          = 4      # days in rolling window

# Recovery deficit — wearable readiness below threshold for sustained period
RECOVERY_DEFICIT_THRESHOLD  = 0.35
RECOVERY_DEFICIT_DAYS       = 4      # consecutive days

# ACWR danger zone (Gabbett 2016)
ACWR_WARNING_THRESHOLD      = 1.30
ACWR_DANGER_THRESHOLD       = 1.50

# Volume collapse — weekly volume falls below this fraction of baseline
VOLUME_COLLAPSE_FACTOR      = 0.40   # < 40% of baseline
VOLUME_COLLAPSE_WEEKS       = 2      # consecutive weeks

# HRV depression — current HRV below personal mean by this many std devs
HRV_DEPRESSION_STD          = 1.5

# Minimum history required for statistical detection
MIN_HISTORY_FOR_STATS       = 14     # days

# THE LOAD-RATIO CHECK, dormant in the study.
# _check_acwr_danger is the detector's load-ratio check. It returns its two
# load-ratio results, ACWR_DANGER (critical) and ACWR_WARNING (alert), from the
# device ACWR when the record carries one and otherwise from a ratio of logged
# weekly volumes (the log fallback). With load_ratio_rules_act False (a study
# run: tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT) detect() does not call it, so
# neither result is returned and the fallback does not run. The fallback is
# dormant with the device ACWR at the gate, because closing the device alone
# hands the read to the fallback, which fires about twenty times as often.
# The rules are dormant in the study,
# because the only load-ratio input they can read is fabricated; the product's
# gate is unchanged: AnomalyDetector() (load_ratio_rules_act=True, the default)
# runs the check first, as before.
LOAD_RATIO_ANOMALY_TYPES: Tuple[str, ...] = ("ACWR_DANGER", "ACWR_WARNING")

# THE NON-ACTING ALERTS, a dormancy flag. Nothing acts
# on an alert or a warning: the one caller in src/, TFN's gate, routes a week on
# requires_rest (critical severity) and reads nothing else of the result
# (AnomalyResult). Three non-acting alerts rest nobody: LOAD_SPIKE
# (alert), RPE_INFLATION and VOLUME_COLLAPSE (warnings). Under detect()'s
# first-match order every check after the adherence-crash check returns a
# non-critical result, so none of the three can mask a check that acts. The
# check that masks one, ACWR_WARNING (before the critical ADHERENCE_CRASH), is
# the load-ratio check above. This flag gates nothing in the detector: it
# declares the state, for every non-critical result, and both TFN gate sites
# read it through tfn_recommender.gate_routes. Off (False) is the behavior in
# the product and in the study; on raises at the gate, because no action for a
# non-critical result is wired (promotion and re-thresholding are one
# decision). Asserted in
# tests/test_tfn_load_ratio_dormant.py.
NON_ACTING_ALERT_TYPES: Tuple[str, ...] = ("LOAD_SPIKE", "RPE_INFLATION", "VOLUME_COLLAPSE")
NON_CRITICAL_RESULTS_ACT: bool = False


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnomalyResult:
    """
    Result of anomaly detection for a runner at a given point in time.

    anomaly_detected=False → no pattern detected.
    anomaly_detected=True  → pattern detected. What happens next is the
    caller's. In src/ the only caller is the TFN gate, and it reads requires_rest and
    nothing else of the result:
        critical → the gate returns the lowest-prescribed-RPE candidate of
                   the pool it is handed, without consulting the scorer.
                   That pool holds no rest candidate, so no rest day is
                   issued. Nothing is routed to the contraindication
                   engine, which runs before the detector.
        alert,   → no selection changes: nothing acts on an alert or a
        warning    warning. Under detect()'s first-match
                   order the one effect such a result can have on the gate
                   is to MASK a later critical check: ACWR_WARNING, an
                   alert, is checked before the critical ADHERENCE_CRASH and
                   hides it. An alert can suppress the gate's action and
                   never cause it.
    recommended_action, requires_intervention, confidence, message and
    features are read by no caller in src/.
    """
    anomaly_detected:   bool
    anomaly_type:       str   = "none"
    severity:           str   = "none"     # "warning" | "alert" | "critical"
    confidence:         float = 0.0        # 0–1
    message:            str   = ""
    recommended_action: str   = "proceed"  # "proceed" | "reduce" | "rest" | "refer"
    features:           Dict  = field(default_factory=dict)

    @property
    def requires_intervention(self) -> bool:
        return self.severity in ("alert", "critical")

    @property
    def requires_rest(self) -> bool:
        return self.severity == "critical"


# ---------------------------------------------------------------------------
# Feature extraction from log history
# ---------------------------------------------------------------------------

def _weekly_volumes(
    log_history: List[PerformanceLog],
    n_weeks:     int = 8,
) -> Dict[int, float]:
    """Return dict of week_number → actual weekly volume (miles)."""
    volumes: Dict[int, float] = {}
    for entry in log_history:
        if entry.prescribed_activity_type == "rest":
            continue
        w = entry.week_number
        volumes[w] = volumes.get(w, 0.0) + entry.actual_distance_mi
    # Return only the most recent n_weeks
    if not volumes:
        return {}
    max_week = max(volumes.keys())
    return {w: v for w, v in volumes.items() if w >= max_week - n_weeks + 1}


def _rolling_adherence(
    log_history: List[PerformanceLog],
    n_days:      int = 7,
) -> List[float]:
    """Return adherence scores for the last n active days."""
    active = [
        e for e in log_history
        if e.prescribed_activity_type != "rest"
    ]
    sorted_active = sorted(active, key=lambda e: (e.week_number, e.day_number))
    return [e.adherence_score for e in sorted_active[-n_days:]]


def adherence_crash_window(log_history: List[PerformanceLog]) -> Optional[List[float]]:
    """The adherence-crash check's window: the last ADHERENCE_CRASH_DAYS
    adherence scores of the logged non-rest sessions, or None when the check is not computable by its own window rule
    (fewer than ADHERENCE_CRASH_DAYS such sessions). _check_adherence_crash reads it; the panels import it."""
    scores = _rolling_adherence(log_history, n_days=ADHERENCE_CRASH_DAYS + 2)
    if len(scores) < ADHERENCE_CRASH_DAYS:
        return None
    return scores[-ADHERENCE_CRASH_DAYS:]


def _rolling_rpe_delta(
    log_history: List[PerformanceLog],
    n_days:      int = 7,
) -> List[float]:
    """Return (actual_rpe - prescribed_rpe) for last n active days."""
    active = [
        e for e in log_history
        if e.prescribed_activity_type != "rest"
    ]
    sorted_active = sorted(active, key=lambda e: (e.week_number, e.day_number))
    return [
        float(e.actual_rpe_reported - e.prescribed_rpe_target)
        for e in sorted_active[-n_days:]
    ]


def _personal_volume_baseline(
    log_history: List[PerformanceLog],
    target_week: int,
) -> Optional[float]:
    """Personal weekly volume baseline for target_week: the mean of the four
    log weeks PRECEDING it, excluding it, or None if no log week precedes it."""
    weekly = _weekly_volumes(log_history, n_weeks=999)
    preceding = sorted(w for w in weekly if w < target_week)[-4:]
    if not preceding:
        return None
    return float(np.mean([weekly[w] for w in preceding]))


def _personal_hrv_stats(
    wearable_history: List,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute personal HRV mean and std from wearable history.
    Returns (mean, std) or (None, None) if insufficient data.
    """
    hrv_values = []
    for w in wearable_history:
        hrv = w.primary_hrv() if hasattr(w, "primary_hrv") else None
        if hrv is not None:
            hrv_values.append(hrv)
    if len(hrv_values) < MIN_HISTORY_FOR_STATS:
        return None, None
    return float(np.mean(hrv_values)), float(np.std(hrv_values) + 1e-6)


# ---------------------------------------------------------------------------
# Anomaly detector
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """
    Detects abnormal training load patterns from PerformanceLog history
    and optional wearable data.

    Rule-based detection runs on every call — fast, interpretable,
    and requires no minimum history. Statistical detection activates
    after MIN_HISTORY_FOR_STATS days of history.

    Usage:
        detector = AnomalyDetector()
        result   = detector.detect(
            log_history      = runner_logs,
            wearable_history = runner_wearables,
            current_week     = 8,
        )
        if result.anomaly_detected:
            handle_anomaly(result)
    """

    # The class default is the product's detector, for an instance built
    # without __init__
    load_ratio_rules_act: bool = True

    def __init__(self, load_ratio_rules_act: bool = True) -> None:
        """
        Args:
            load_ratio_rules_act: False in a study run
                (tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT): the load-ratio
                check (LOAD_RATIO_ANOMALY_TYPES) is not run, its log fallback
                included. True, the default, is the product's detector,
                unchanged.
        """
        if not isinstance(load_ratio_rules_act, bool):
            raise TypeError(f"load_ratio_rules_act must be True or False, not {load_ratio_rules_act!r}")
        self.load_ratio_rules_act = load_ratio_rules_act

    def detect(
        self,
        log_history:       List[PerformanceLog],
        current_week:      int,
        current_day:       int                   = 1,
        wearable_history:  Optional[List]        = None,
        profile_baseline_mi: Optional[float]     = None,
    ) -> AnomalyResult:
        """
        Run all anomaly detection checks on the current training state.

        Checks run in a fixed order of CHECK, not of severity, and the
        first anomaly found is returned, or a clear result if there is none.
        The order: ACWR (which returns critical ACWR_DANGER or alert
        ACWR_WARNING), adherence crash (critical), load spike (alert),
        recovery deficit (alert), RPE inflation (warning), volume collapse
        (warning), HRV depression (warning). So an ACWR_WARNING alert is
        returned before a critical ADHERENCE_CRASH is evaluated, and the
        crash is masked. TFN's gate acts only on a critical result
        (requires_rest), so in that case it does not act and the scorer
        selects the week as usual. The result is not always the
        highest-severity anomaly present.
        Reordering would change TFN's selections; that is an architecture
        repair, not done here. With load_ratio_rules_act False (a study run)
        the ACWR check is not run, so nothing masks the adherence
        crash, which is then the first check.

        Args:
            log_history:         Full PerformanceLog history for this runner,
                                 up to and including yesterday. Chronological.
            current_week:        Current week number (1–20).
            current_day:         Current day of week (1–7).
            wearable_history:    Optional list of WearableData objects,
                                 one per day, chronological. Used for HRV
                                 trend and recovery deficit checks.
            profile_baseline_mi: Runner's weekly_mileage_baseline_mi from
                                 their profile. Used when log history is
                                 too short to compute personal baseline.

        Returns:
            AnomalyResult. Check anomaly_detected before using.
        """
        if not log_history:
            return AnomalyResult(anomaly_detected=False)

        wearable_history = wearable_history or []

        # -- Checks in a fixed order of CHECK, not of severity; first match
        # wins (see the docstring above) ------
        # The load-ratio check, dormant in a study run (LOAD_RATIO_ANOMALY_TYPES):
        # not called, so neither its device read nor its log fallback runs
        if self.load_ratio_rules_act:
            result = self._check_acwr_danger(log_history, wearable_history)
            if result.anomaly_detected:
                return result

        result = self._check_adherence_crash(log_history)
        if result.anomaly_detected:
            return result

        result = self._check_load_spike(
            log_history, current_week, profile_baseline_mi
        )
        if result.anomaly_detected:
            return result

        result = self._check_recovery_deficit(wearable_history)
        if result.anomaly_detected:
            return result

        result = self._check_rpe_inflation(log_history)
        if result.anomaly_detected:
            return result

        result = self._check_volume_collapse(
            log_history, current_week, profile_baseline_mi
        )
        if result.anomaly_detected:
            return result

        result = self._check_hrv_depression(wearable_history)
        if result.anomaly_detected:
            return result

        return AnomalyResult(anomaly_detected=False)

    # -----------------------------------------------------------------------
    # Individual detectors
    # -----------------------------------------------------------------------

    def _check_acwr_danger(
        self,
        log_history:      List[PerformanceLog],
        wearable_history: List,
    ) -> AnomalyResult:
        """
        ACWR danger zone detection.
        Uses wearable ACWR when available; computes from logs otherwise.
        """
        # Prefer device-reported ACWR
        acwr = None
        for w in reversed(wearable_history):
            if (hasattr(w, "cumulative_load")
                    and w.cumulative_load is not None
                    and w.cumulative_load.acwr is not None):
                acwr = w.cumulative_load.acwr
                break

        # Fallback: compute from log volumes
        if acwr is None:
            weekly = _weekly_volumes(log_history, n_weeks=8)
            if len(weekly) >= 5:
                sorted_weeks = sorted(weekly.keys())
                acute_weeks  = sorted_weeks[-1:]
                chronic_weeks = sorted_weeks[-4:-1]
                if acute_weeks and chronic_weeks:
                    acute   = np.mean([weekly[w] for w in acute_weeks])
                    chronic = np.mean([weekly[w] for w in chronic_weeks])
                    if chronic > 0:
                        acwr = float(acute / chronic)

        if acwr is None:
            return AnomalyResult(anomaly_detected=False)

        if acwr >= ACWR_DANGER_THRESHOLD:
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="ACWR_DANGER",
                severity="critical",
                confidence=min(1.0, (acwr - ACWR_DANGER_THRESHOLD) * 2 + 0.7),
                # Shown to 3 dp, the precision of the device ACWR this
                # compares (wearable_data rounds it to 3 dp); a value not on
                # that grid is still compared unrounded, which the text
                # says
                message=(
                    f"Acute:chronic workload ratio is {acwr:.3f} (shown to "
                    f"3 dp; tested unrounded) — at or above the danger "
                    f"threshold of {ACWR_DANGER_THRESHOLD}."
                ),
                recommended_action="rest",
                features={"acwr": round(acwr, 3)},
            )

        if acwr >= ACWR_WARNING_THRESHOLD:
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="ACWR_WARNING",
                severity="alert",
                confidence=min(1.0, (acwr - ACWR_WARNING_THRESHOLD) * 3 + 0.5),
                message=(
                    f"Acute:chronic workload ratio is {acwr:.3f} (shown to "
                    f"3 dp; tested unrounded) — at or above "
                    f"{ACWR_WARNING_THRESHOLD} and below the danger threshold "
                    f"of {ACWR_DANGER_THRESHOLD}."
                ),
                recommended_action="reduce",
                features={"acwr": round(acwr, 3)},
            )

        return AnomalyResult(anomaly_detected=False)

    def _check_adherence_crash(
        self,
        log_history: List[PerformanceLog],
    ) -> AnomalyResult:
        """Multi-day consecutive low adherence detection."""
        recent = adherence_crash_window(log_history)
        if recent is None:
            return AnomalyResult(anomaly_detected=False)
        if all(s < ADHERENCE_CRASH_THRESHOLD for s in recent):
            avg = float(np.mean(recent))
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="ADHERENCE_CRASH",
                severity="critical",
                confidence=min(1.0, 1.0 - avg / ADHERENCE_CRASH_THRESHOLD),
                message=(
                    f"Very low adherence on each of the last "
                    f"{ADHERENCE_CRASH_DAYS} logged non-rest sessions "
                    f"(avg {avg:.2f})."
                ),
                recommended_action="rest",
                features={
                    "consecutive_low_days": ADHERENCE_CRASH_DAYS,
                    "avg_adherence":        round(avg, 4),
                    "threshold":            ADHERENCE_CRASH_THRESHOLD,
                },
            )

        return AnomalyResult(anomaly_detected=False)

    def _check_load_spike(
        self,
        log_history:         List[PerformanceLog],
        current_week:        int,
        profile_baseline_mi: Optional[float],
    ) -> AnomalyResult:
        """Single-week volume spike above personal baseline."""
        weekly   = _weekly_volumes(log_history, n_weeks=8)
        log_baseline = _personal_volume_baseline(log_history, current_week - 1)
        baseline = log_baseline if log_baseline is not None else profile_baseline_mi
        if baseline is None or baseline <= 0:
            return AnomalyResult(anomaly_detected=False)

        # Check most recently completed week
        target_week = current_week - 1
        if target_week not in weekly:
            return AnomalyResult(anomaly_detected=False)

        recent_vol = weekly[target_week]
        ratio      = recent_vol / baseline

        if LOAD_SPIKE_OPERATOR(ratio, LOAD_SPIKE_FACTOR):
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="LOAD_SPIKE",
                severity="alert",
                confidence=min(1.0, (ratio - LOAD_SPIKE_FACTOR) * 2 + 0.6),
                message=(
                    f"Last week's volume ({recent_vol:.1f} mi) was "
                    f"{ratio:.0%} of your personal baseline — a significant "
                    f"spike. Reduce intensity this week to allow adaptation."
                ),
                recommended_action="reduce",
                features={
                    "last_week_volume": round(recent_vol, 2),
                    "baseline_volume":  round(baseline, 2),
                    "ratio":            round(ratio, 3),
                },
            )

        return AnomalyResult(anomaly_detected=False)

    def _check_recovery_deficit(
        self,
        wearable_history: List,
    ) -> AnomalyResult:
        """Sustained low device readiness score."""
        if not wearable_history:
            return AnomalyResult(anomaly_detected=False)

        recent_readiness = []
        for w in wearable_history[-RECOVERY_DEFICIT_DAYS:]:
            rs = w.primary_readiness() if hasattr(w, "primary_readiness") else None
            if rs is not None:
                recent_readiness.append(rs)

        if len(recent_readiness) < RECOVERY_DEFICIT_DAYS:
            return AnomalyResult(anomaly_detected=False)

        if all(r < RECOVERY_DEFICIT_THRESHOLD for r in recent_readiness):
            avg = float(np.mean(recent_readiness))
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="RECOVERY_DEFICIT",
                severity="alert",
                confidence=min(1.0, 1.0 - avg / RECOVERY_DEFICIT_THRESHOLD),
                message=(
                    f"Device readiness has been below {RECOVERY_DEFICIT_THRESHOLD:.0%} "
                    f"for {RECOVERY_DEFICIT_DAYS} consecutive days "
                    f"(avg {avg:.2f})."
                ),
                recommended_action="reduce",
                features={
                    "consecutive_low_days": RECOVERY_DEFICIT_DAYS,
                    "avg_readiness":        round(avg, 4),
                    "threshold":            RECOVERY_DEFICIT_THRESHOLD,
                },
            )

        return AnomalyResult(anomaly_detected=False)

    def _check_rpe_inflation(
        self,
        log_history: List[PerformanceLog],
    ) -> AnomalyResult:
        """Sustained actual RPE exceeding prescribed RPE."""
        deltas = _rolling_rpe_delta(log_history, n_days=RPE_INFLATION_DAYS + 2)
        if len(deltas) < RPE_INFLATION_DAYS:
            return AnomalyResult(anomaly_detected=False)

        recent = deltas[-RPE_INFLATION_DAYS:]
        if all(d >= RPE_INFLATION_MARGIN for d in recent):
            avg_delta = float(np.mean(recent))
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="RPE_INFLATION",
                severity="warning",
                confidence=min(1.0, avg_delta / (RPE_INFLATION_MARGIN * 2)),
                message=(
                    f"Reported effort has exceeded prescribed RPE by "
                    f"{avg_delta:.1f} points on average over the last "
                    f"{RPE_INFLATION_DAYS} sessions. Training may be "
                    f"harder than intended — monitor for overreaching."
                ),
                recommended_action="reduce",
                features={
                    "avg_rpe_delta": round(avg_delta, 2),
                    "threshold":     RPE_INFLATION_MARGIN,
                    "days":          RPE_INFLATION_DAYS,
                },
            )

        return AnomalyResult(anomaly_detected=False)

    def _check_volume_collapse(
        self,
        log_history:         List[PerformanceLog],
        current_week:        int,
        profile_baseline_mi: Optional[float],
    ) -> AnomalyResult:
        """Multi-week volume collapse well below baseline."""
        weekly = _weekly_volumes(log_history, n_weeks=8)
        if len(weekly) < VOLUME_COLLAPSE_WEEKS:
            return AnomalyResult(anomaly_detected=False)

        sorted_weeks = sorted(weekly.keys())
        recent_weeks = sorted_weeks[-VOLUME_COLLAPSE_WEEKS:]
        recent_vols  = [weekly[w] for w in recent_weeks]

        # Prefer profile baseline over log-computed baseline when
        # log history is short — avoids the case where the collapse
        # period itself defines the baseline.
        log_baseline = _personal_volume_baseline(log_history, recent_weeks[0])
        if (profile_baseline_mi is not None
                and profile_baseline_mi > 0
                and len(weekly) <= 4):
            baseline = profile_baseline_mi
        else:
            baseline = log_baseline or profile_baseline_mi
        if baseline is None or baseline <= 0:
            return AnomalyResult(anomaly_detected=False)

        if all(v < baseline * VOLUME_COLLAPSE_FACTOR for v in recent_vols):
            avg = float(np.mean(recent_vols))
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="VOLUME_COLLAPSE",
                severity="warning",
                confidence=min(1.0, 1.0 - avg / (baseline * VOLUME_COLLAPSE_FACTOR)),
                message=(
                    f"Training volume has been below "
                    f"{VOLUME_COLLAPSE_FACTOR:.0%} of your baseline "
                    f"for {VOLUME_COLLAPSE_WEEKS} consecutive weeks "
                    f"(avg {avg:.1f} mi vs baseline {baseline:.1f} mi). "
                    f"Check for unreported injury or lifestyle disruption."
                ),
                recommended_action="proceed",
                features={
                    "avg_recent_volume": round(avg, 2),
                    "baseline_volume":   round(baseline, 2),
                    "ratio":             round(avg / baseline, 3),
                },
            )

        return AnomalyResult(anomaly_detected=False)

    def _check_hrv_depression(
        self,
        wearable_history: List,
    ) -> AnomalyResult:
        """HRV significantly below personal baseline (statistical)."""
        hrv_mean, hrv_std = _personal_hrv_stats(wearable_history)
        if hrv_mean is None or hrv_std is None:
            return AnomalyResult(anomaly_detected=False)

        # Get most recent HRV
        current_hrv = None
        for w in reversed(wearable_history):
            hrv = w.primary_hrv() if hasattr(w, "primary_hrv") else None
            if hrv is not None:
                current_hrv = hrv
                break

        if current_hrv is None:
            return AnomalyResult(anomaly_detected=False)

        z_score = (hrv_mean - current_hrv) / hrv_std  # positive = depressed

        if z_score >= HRV_DEPRESSION_STD:
            return AnomalyResult(
                anomaly_detected=True,
                anomaly_type="HRV_DEPRESSION",
                severity="warning",
                confidence=min(1.0, z_score / (HRV_DEPRESSION_STD * 2)),
                message=(
                    f"Current HRV ({current_hrv:.1f} ms) is "
                    f"{z_score:.1f} standard deviations below your "
                    f"personal mean ({hrv_mean:.1f} ms). Consider a "
                    f"lighter session today."
                ),
                recommended_action="reduce",
                features={
                    "current_hrv_ms": round(current_hrv, 2),
                    "personal_mean":  round(hrv_mean, 2),
                    "personal_std":   round(float(hrv_std), 2),
                    "z_score":        round(z_score, 3),
                },
            )

        return AnomalyResult(anomaly_detected=False)