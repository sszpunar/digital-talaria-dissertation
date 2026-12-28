"""
performance_predictor.py
------------------------
Digital Talaria – Performance Predictor (the outcome map)

NOT A TFN COMPONENT, despite its location. No
module in src/ imports it, and TFNRecommender never calls it, in any
configuration. It is the study's state-to-outcome map, exercised by
tests/test_outcome_map.py and tests/tfn/test_tfn.py. It sits under
src/models/tfn/ for history only; it is not counted among TFN's components, and no flag governs it.

Produces forward-looking performance estimates from a runner's
accumulated training history, Banister physiological state, and
optional wearable data. Three prediction targets:

    1. race_time_prediction   — Estimated marathon finish time (minutes):
                                the Riegel baseline moved by the
                                state-to-outcome map:
                                fitness and fatigue both on VDOT, through
                                one scale, in the cited gain ratio.

    2. injury_risk_trajectory — Probability of injury in each of the
                                next N weeks, based on ACWR trend,
                                Banister fatigue, and recent adherence.

    3. overtraining_risk      — Current overtraining syndrome risk score
                                [0, 1] based on Meeusen et al. (2013)
                                markers: sustained fatigue, HRV depression,
                                RPE inflation, and performance decline.

Design principles:
    - No ML training required — all predictions use validated
      sports science formulas with wearable augmentation.
    - Fully interpretable — every prediction has an explanation dict
      showing which inputs drove the estimate.
    - Graceful degradation — each predictor returns sensible defaults
      when inputs are missing or history is insufficient.
    - Integrated with BanisterState and WearableData.

Output:
    PerformancePrediction dataclass containing all three predictions
    plus confidence scores and explanation dicts.

References:
    Riegel (1981)              — race time prediction formula
    Banister et al. (1975)     — impulse-response model
    Gabbett (2016)             — ACWR and injury risk
    Meeusen et al. (2013)      — overtraining syndrome consensus
    Saw et al. (2016)          — HRV as monitoring tool
    Noakes (2003)              — Lore of Running (training load)
    Foster et al. (2001)       — session RPE and performance
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.data_gen import daniels
from src.data_gen.performance_log import PerformanceLog, MARATHON_PHASE_SCHEDULE
from src.data_gen.training_load import executed_load
from src.models.tfn.banister_encoder import K_FATIGUE, K_FITNESS, TAU_FATIGUE, TAU_FITNESS


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Riegel exponent for marathon (endurance events)
RIEGEL_EXPONENT = 1.06

# Reference race distances (miles)
DIST_5K_MI          = 3.107
DIST_HALF_MI        = 13.109
DIST_MARATHON_MI    = 26.219

# Injury risk model weights
INJURY_ACWR_WEIGHT      = 0.40
INJURY_FATIGUE_WEIGHT   = 0.30
INJURY_ADHERENCE_WEIGHT = 0.20
INJURY_HISTORY_WEIGHT   = 0.10

# ACWR danger zone thresholds
ACWR_SAFE    = 0.80
ACWR_WARNING = 1.30
ACWR_DANGER  = 1.50

# Overtraining marker weights (Meeusen et al. 2013)
OTR_FATIGUE_WEIGHT   = 0.35
OTR_HRV_WEIGHT       = 0.25
OTR_RPE_WEIGHT       = 0.20
OTR_ADHERENCE_WEIGHT = 0.20

# HRV reference for normalization (ms, recreational runner population mean)
HRV_REFERENCE_MS = 55.0

# Minimum history for meaningful predictions
MIN_WEEKS_FOR_RACE_PRED    = 4
MIN_WEEKS_FOR_INJURY_PRED  = 3
MIN_WEEKS_FOR_OTR_PRED     = 2

# Number of forward weeks for injury trajectory
INJURY_FORECAST_WEEKS = 4


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RaceTimePrediction:
    """Estimated marathon finish time and confidence."""
    predicted_minutes:  Optional[float]    # None if insufficient history
    confidence:         float              # 0–1
    method:             str               # "riegel" | "banister" | "hybrid"
    explanation:        Dict[str, Any]    = field(default_factory=dict)

    @property
    def predicted_hms(self) -> Optional[str]:
        """Return prediction as H:MM:SS string, or None."""
        if self.predicted_minutes is None:
            return None
        h  = int(self.predicted_minutes // 60)
        m  = int(self.predicted_minutes % 60)
        s  = int((self.predicted_minutes * 60) % 60)
        return f"{h}:{m:02d}:{s:02d}"


@dataclass
class InjuryRiskTrajectory:
    """Injury risk probability for each of the next N weeks."""
    weekly_risks:   List[float]           # [risk_wk1, risk_wk2, ...]
    peak_risk:      float                 # max across forecast window
    peak_week:      int                   # week offset (1-indexed)
    overall_risk:   float                 # mean risk across window
    confidence:     float                 # 0–1
    explanation:    Dict[str, Any]        = field(default_factory=dict)

    @property
    def is_high_risk(self) -> bool:
        return self.peak_risk > 0.60

    @property
    def is_elevated_risk(self) -> bool:
        return self.peak_risk > 0.40


@dataclass
class OvertrainingRisk:
    """Current overtraining syndrome risk score and markers."""
    risk_score:    float                 # 0–1
    severity:      str                   # "low" | "moderate" | "high" | "critical"
    markers:       Dict[str, float]      = field(default_factory=dict)
    explanation:   str                   = ""
    confidence:    float                 = 0.0

    @property
    def requires_intervention(self) -> bool:
        return self.severity in ("high", "critical")


@dataclass
class PerformancePrediction:
    """Full performance prediction output for a runner at a given week."""
    runner_id:         str
    current_week:      int
    race_time:         RaceTimePrediction
    injury_trajectory: InjuryRiskTrajectory
    overtraining:      OvertrainingRisk

    def summary(self) -> str:
        lines = [
            f"Performance Prediction — {self.runner_id}  Week {self.current_week}",
            f"  Race time  : {self.race_time.predicted_hms or 'insufficient history'}  "
            f"(confidence={self.race_time.confidence:.2f})",
            f"  Injury risk: peak={self.injury_trajectory.peak_risk:.2f}  "
            f"week={self.injury_trajectory.peak_week}  "
            f"({'HIGH' if self.injury_trajectory.is_high_risk else 'normal'})",
            f"  Overtraining: score={self.overtraining.risk_score:.2f}  "
            f"severity={self.overtraining.severity}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _weekly_volumes(
    log_history: List[PerformanceLog],
) -> Dict[int, float]:
    """Return dict of week_number → actual weekly volume (miles)."""
    volumes: Dict[int, float] = {}
    for e in log_history:
        if e.prescribed_activity_type == "rest":
            continue
        w = e.week_number
        volumes[w] = volumes.get(w, 0.0) + e.actual_distance_mi
    return volumes


def _rolling_adherence(
    log_history: List[PerformanceLog],
    n_days: int = 14,
) -> List[float]:
    """Return adherence scores for the last n active days."""
    active = sorted(
        [e for e in log_history if e.prescribed_activity_type != "rest"],
        key=lambda e: (e.week_number, e.day_number),
    )
    return [e.adherence_score for e in active[-n_days:]]


def _rolling_rpe_delta(
    log_history: List[PerformanceLog],
    n_days: int = 14,
) -> List[float]:
    """Return (actual_rpe - prescribed_rpe) for last n active days."""
    active = sorted(
        [e for e in log_history if e.prescribed_activity_type != "rest"],
        key=lambda e: (e.week_number, e.day_number),
    )
    return [
        float(e.actual_rpe_reported - e.prescribed_rpe_target)
        for e in active[-n_days:]
    ]


def _riegel_prediction(
    known_distance_mi: float,
    known_time_min:    float,
    target_distance_mi: float,
) -> float:
    """
    Riegel (1981) race time prediction.
    t2 = t1 × (d2 / d1) ^ RIEGEL_EXPONENT
    """
    if known_distance_mi <= 0 or known_time_min <= 0:
        return 0.0
    ratio = target_distance_mi / known_distance_mi
    return known_time_min * (ratio ** RIEGEL_EXPONENT)


def _compute_acwr(
    log_history:      List[PerformanceLog],
    wearable_history: Optional[List],
) -> Optional[float]:
    """Compute ACWR from wearable (preferred) or log volumes."""
    # Prefer device-reported ACWR
    if wearable_history:
        for w in reversed(wearable_history):
            if (hasattr(w, "cumulative_load")
                    and w.cumulative_load is not None
                    and w.cumulative_load.acwr is not None):
                return float(w.cumulative_load.acwr)

    # Fallback: compute from log volumes
    weekly = _weekly_volumes(log_history)
    if len(weekly) < 5:
        return None
    sorted_weeks  = sorted(weekly.keys())
    acute_weeks   = sorted_weeks[-1:]
    chronic_weeks = sorted_weeks[-4:-1]
    if not acute_weeks or not chronic_weeks:
        return None
    acute   = float(np.mean([weekly[w] for w in acute_weeks]))
    chronic = float(np.mean([weekly[w] for w in chronic_weeks]))
    return float(acute / chronic) if chronic > 0 else None


# ---------------------------------------------------------------------------
# The state-to-outcome map
#
#   fitness(t)  Banister sum of executed session load, time constant tau_f
#   fatigue(t)  Banister sum of executed session load, time constant tau_g
#   T = race_time_from_vdot(42.195, vdot_from_race(42.195, R)
#         + (K_FITNESS (fitness - fitness_ref) - K_FATIGUE (fatigue - fatigue_ref)) / D)
#
# R is the Riegel baseline. Both states move VDOT through ONE scale D, in the
# encoder's cited gain ratio K_FITNESS : K_FATIGUE (Morton et al. 1990), so
# the impulse response k_f e^(-t/tau_f) - k_g e^(-t/tau_g) keeps its zero
# crossing. D is derived, not set: the fitness channel's p1-to-p99
# span at week 20, at the cohort's median baseline VDOT, maps to
# 20.42 minutes. The fatigue channel's scale follows from the ratio and is
# not derived on its own. Nothing is clamped.
#
# The states are Banister sums, s <- s e^(-1/tau) + load, as the encoder
# computes them, not normalized EWMAs. The break-even and peak lags below
# hold for the sums; a normalized EWMA weights an impulse by
# 1 - e^(-1/tau), which moves the zero crossing to the peak-lag formula.
#
# The endpoint is VDOT-conditional: one D for the cohort, so a
# given state change buys more minutes for a slower runner, through the
# Daniels curve, for both channels alike. It is reported stratified by
# baseline VDOT.
# ---------------------------------------------------------------------------

MARATHON_KM = 42.195

# Predicted-time difference across the full observed volume range.
C4_LEVER_MIN = 20.42

# "Full range" is the p1-to-p99 span of the state at week 20.
STATE_SPAN_PERCENTILES: Tuple[float, float] = (1.0, 99.0)

# The state value that maps to no change: the cohort median at week 20.
STATE_REFERENCE_PERCENTILE = 50.0

# The pair varies along the manifold at a ratio of 3, with the
# encoder's (45, 15) as the reference cell. (50, 13), the pooled priors'
# means, is added.
TAU_PAIR_CELLS: Tuple[Tuple[float, float], ...] = (
    (30.0, 10.0), (TAU_FITNESS, TAU_FATIGUE), (60.0, 20.0), (50.0, 13.0),
)
REFERENCE_TAU_PAIR: Tuple[float, float] = (TAU_FITNESS, TAU_FATIGUE)

# A pair whose break-even lag does not exist, or exceeds the block,
# has no taper and is not a candidate.
BLOCK_DAYS = 7.0 * len(MARATHON_PHASE_SCHEDULE)


def daily_load_series(log_history: List[PerformanceLog]) -> np.ndarray:
    """
    Executed session load per calendar day, day 0 (week 1 day 1) to the last
    logged day. Days with no entry carry zero; entries sharing a day sum.
    """
    if not log_history:
        return np.zeros(0)
    days = [7 * (e.week_number - 1) + (e.day_number - 1) for e in log_history]
    series = np.zeros(max(days) + 1)
    for day, e in zip(days, log_history):
        series[day] += executed_load(e.prescribed_activity_type, e.actual_distance_mi,
                                     e.actual_rpe_reported, e.actual_duration_min)
    return series


def banister_weights(n_days: int, tau_days: float) -> np.ndarray:
    """
    Weights w with banister_final(x, tau) == w @ x for a series of n_days:
    the encoder's recursion s = s e^(-1/tau) + x from s = 0, so the last day
    weighs 1 and a day k days earlier weighs e^(-k/tau).
    """
    if not tau_days > 0.0:
        raise ValueError(f"tau_days {tau_days} is not positive")
    age = np.arange(n_days - 1, -1, -1, dtype=float)
    return np.exp(-age / tau_days)


def banister_final(daily_load: np.ndarray, tau_days: float) -> float:
    """The Banister sum of daily_load after its last day, at time constant tau_days."""
    return float(banister_weights(len(daily_load), tau_days) @ daily_load)


def break_even_lag(tau_f: float, tau_g: float,
                   k_f: float = K_FITNESS, k_g: float = K_FATIGUE) -> Optional[float]:
    """
    t_n = (tau_f tau_g / (tau_f - tau_g)) ln(k_g / k_f), signed: the lag at
    which a unit impulse's response k_f e^(-t/tau_f) - k_g e^(-t/tau_g)
    crosses zero. Negative means no crossing at a positive lag. None where
    tau_f == tau_g, where the formula is undefined.
    """
    if tau_f == tau_g:
        return None
    return tau_f * tau_g / (tau_f - tau_g) * math.log(k_g / k_f)


def peak_lag(tau_f: float, tau_g: float,
             k_f: float = K_FITNESS, k_g: float = K_FATIGUE) -> Optional[float]:
    """
    t_g = (tau_f tau_g / (tau_f - tau_g)) ln(k_g tau_f / (k_f tau_g)), signed:
    the lag at which the impulse response peaks. None where tau_f == tau_g.
    """
    if tau_f == tau_g:
        return None
    return tau_f * tau_g / (tau_f - tau_g) * math.log(k_g * tau_f / (k_f * tau_g))


def is_candidate(tau_f: float, tau_g: float) -> bool:
    """The break-even lag exists, is positive, and falls inside the block."""
    t_n = break_even_lag(tau_f, tau_g)
    return t_n is not None and 0.0 < t_n <= BLOCK_DAYS


@dataclass(frozen=True)
class StateCalibration:
    """
    One state's realized distribution at week 20: its time constant, its
    reference (median) and its span, at the percentiles named in
    STATE_SPAN_PERCENTILES.
    """
    tau_days:  float
    reference: float
    span_lo:   float
    span_hi:   float


@dataclass(frozen=True)
class OutcomeCalibration:
    """
    The map's one derived scale, D in AU per VDOT point, the two states'
    references, the gains, and the reference VDOT D was solved at (the
    evaluation cohort's median baseline VDOT). Each channel's divisor is
    D over its gain, so their ratio is the gains' ratio by construction.
    """
    fitness:        StateCalibration
    fatigue:        StateCalibration
    scale:          float
    reference_vdot: float
    k_fitness:      float = K_FITNESS
    k_fatigue:      float = K_FATIGUE
    lever_min:      float = C4_LEVER_MIN

    @property
    def fitness_divisor(self) -> float:
        """AU of fitness per VDOT point."""
        return self.scale / self.k_fitness

    @property
    def fatigue_divisor(self) -> float:
        """AU of fatigue per VDOT point lost."""
        return self.scale / self.k_fatigue


def state_vdot_shift(fitness_state: float, fatigue_state: float,
                     calibration: OutcomeCalibration) -> Tuple[float, float]:
    """(fitness term, fatigue term) in VDOT points; their sum moves baseline VDOT."""
    cal = calibration
    return ((fitness_state - cal.fitness.reference) / cal.fitness_divisor,
            -(fatigue_state - cal.fatigue.reference) / cal.fatigue_divisor)


def predicted_marathon_time(
    baseline_min:  float,
    fitness_state: float,
    fatigue_state: float,
    calibration:   OutcomeCalibration,
) -> float:
    """
    Predicted marathon minutes: one call to the Daniels race-time inversion
    at baseline VDOT plus both state terms. At both references it returns
    baseline_min.
    """
    fit, fat = state_vdot_shift(fitness_state, fatigue_state, calibration)
    vdot = daniels.vdot_from_race(MARATHON_KM, baseline_min) + fit + fat
    return daniels.race_time_from_vdot(MARATHON_KM, vdot)


def _span(states: np.ndarray) -> Tuple[float, float, float]:
    """(p_lo, p_hi, reference) of states, by the declared percentiles."""
    lo, hi = np.percentile(states, STATE_SPAN_PERCENTILES)
    return float(lo), float(hi), float(np.percentile(states, STATE_REFERENCE_PERCENTILE))


def derive_outcome_calibration(
    fitness_states: np.ndarray,
    fatigue_states: np.ndarray,
    baseline_vdots: np.ndarray,
    tau_f:          float,
    tau_g:          float,
    lever_min:      float = C4_LEVER_MIN,
) -> OutcomeCalibration:
    """
    The one scale D for which the fitness channel's p1-to-p99 span
    moves the predicted time of a runner at the median baseline VDOT by
    lever_min, with fatigue at its reference:

        time(v + k_f (p1 - ref) / D) - time(v + k_f (p99 - ref) / D) = lever_min

    solved by bisection on 1 / D. The fatigue channel takes D / k_g; it is
    not derived. Raises for a pair that is not a candidate (is_candidate),
    or where the fitness span is zero.
    """
    if not is_candidate(tau_f, tau_g):
        raise ValueError(f"({tau_f}, {tau_g}) is not a candidate: break-even lag "
                         f"{break_even_lag(tau_f, tau_g)}")
    f_lo, f_hi, f_ref = _span(np.asarray(fitness_states, dtype=float))
    g_lo, g_hi, g_ref = _span(np.asarray(fatigue_states, dtype=float))
    if not f_hi > f_lo:
        raise ValueError(f"fitness span is zero at tau_f {tau_f} (p1 {f_lo}, p99 {f_hi})")
    vref = float(np.median(baseline_vdots))

    def moved(k: float) -> float:
        return (daniels.race_time_from_vdot(MARATHON_KM, vref + K_FITNESS * (f_lo - f_ref) * k)
                - daniels.race_time_from_vdot(MARATHON_KM, vref + K_FITNESS * (f_hi - f_ref) * k))

    k_lo, k_hi = 0.0, 1.0 / (K_FITNESS * (f_hi - f_lo))
    while moved(k_hi) < lever_min:
        k_lo, k_hi = k_hi, 2.0 * k_hi
    for _ in range(200):
        mid = 0.5 * (k_lo + k_hi)
        if moved(mid) < lever_min:
            k_lo = mid
        else:
            k_hi = mid
    return OutcomeCalibration(
        fitness=StateCalibration(tau_f, f_ref, f_lo, f_hi),
        fatigue=StateCalibration(tau_g, g_ref, g_lo, g_hi),
        scale=2.0 / (k_lo + k_hi),
        reference_vdot=vref,
        lever_min=lever_min,
    )

# ---------------------------------------------------------------------------
# Performance predictor
# ---------------------------------------------------------------------------

class PerformancePredictor:
    """
    Forward-looking performance predictor for TFN.

    Produces race time estimates, injury risk trajectories, and
    overtraining risk scores from training history and physiological
    state. All predictions use validated sports science formulas —
    no ML training is required.

    Usage:
        predictor = PerformancePredictor()
        prediction = predictor.predict(
            profile          = runner_profile,
            log_history      = runner_logs,
            current_week     = 12,
            banister_state   = encoder.compute_state(runner_logs, as_of_day=7 * (12 - 1)),   # week 12, day 1
            wearable_history = runner_wearables,
        )
        print(prediction.summary())

    Race time uses the state-to-outcome map only when constructed with an
    OutcomeCalibration (PerformancePredictor(calibration=...)); without one
    the race-time method is "riegel" and the explanation says the channel is
    off.
    """

    def __init__(self, calibration: Optional[OutcomeCalibration] = None) -> None:
        self.calibration = calibration

    def predict(
        self,
        profile,
        log_history:       List[PerformanceLog],
        current_week:      int,
        banister_state     = None,
        wearable_history:  Optional[List] = None,
    ) -> PerformancePrediction:
        """
        Generate a full PerformancePrediction for the runner.

        Args:
            profile:          RunnerProfile instance.
            log_history:      Full PerformanceLog history (chronological).
            current_week:     Current week number (1–20).
            banister_state:   BanisterState from BanisterEncoder. If None,
                              fitness/fatigue signals are unavailable.
            wearable_history: Optional list of WearableData objects,
                              one per day, chronological.

        Returns:
            PerformancePrediction with all three prediction components.
        """
        wearable_history = wearable_history or []

        race_time  = self._predict_race_time(profile, log_history)
        injury_traj = self._predict_injury_trajectory(
            profile, log_history, current_week, banister_state, wearable_history
        )
        overtraining = self._predict_overtraining_risk(
            log_history, banister_state, wearable_history
        )

        return PerformancePrediction(
            runner_id         = profile.runner_id,
            current_week      = current_week,
            race_time         = race_time,
            injury_trajectory = injury_traj,
            overtraining      = overtraining,
        )

    # -----------------------------------------------------------------------
    # Race time prediction
    # -----------------------------------------------------------------------

    def _predict_race_time(
        self,
        profile,
        log_history:   List[PerformanceLog],
    ) -> RaceTimePrediction:
        """
        Estimate marathon finish time from the runner's baseline and the
        state-to-outcome map.

        Baseline. The Riegel estimate from the best available prior race
        time:
            1. prior_half_marathon_time_min  — most accurate Riegel anchor
            2. prior_marathon_time_min       — used directly, no extrapolation
            3. prior_10k_time_min            — moderate extrapolation
            4. prior_5k_time_min             — longest extrapolation
            5. None available                — return None prediction

        The map, from week MIN_WEEKS_FOR_RACE_PRED on and only with an
        OutcomeCalibration: predicted_marathon_time(), one call to the
        Daniels race-time inversion on baseline VDOT plus the fitness and
        fatigue terms, both in VDOT. Both states are Banister sums of
        executed session load computed here from log_history at the
        calibration's time constants; banister_state is not read. Without a
        calibration the map is off, and the method says so.

        Goal proximity check:
            goal_marathon_time_min is used to sanity-check the baseline.
            If it is within 10% of the stated goal, confidence receives a
            small boost. Divergence over 20% is flagged in the explanation.
        """
        weekly          = _weekly_volumes(log_history)
        n_weeks_history = len(weekly)

        # -- Anchor chain: select best available prior race time -------------
        _ANCHORS: List[Tuple[Optional[float], float, str, float]] = [
            # (time_min, source_dist_mi, label, base_confidence_weight)
            (profile.prior_half_marathon_time_min, DIST_HALF_MI,    "prior_half_min",     1.00),
            (profile.prior_marathon_time_min,      DIST_MARATHON_MI, "prior_marathon_min", 0.90),
            (profile.prior_10k_time_min,           6.214,            "prior_10k_min",      0.70),
            (profile.prior_5k_time_min,            3.107,            "prior_5k_min",       0.50),
        ]

        riegel_estimate    = 0.0
        anchor_label       = ""
        anchor_value       = 0.0
        anchor_conf_weight = 0.0

        for time_min, dist_mi, label, conf_weight in _ANCHORS:  # noqa: E501
            if time_min is not None and time_min > 0:
                if dist_mi == DIST_MARATHON_MI:
                    # Prior marathon time used directly — no extrapolation
                    riegel_estimate = float(time_min)
                else:
                    riegel_estimate = _riegel_prediction(
                        known_distance_mi  = dist_mi,
                        known_time_min     = float(time_min),
                        target_distance_mi = DIST_MARATHON_MI,
                    )
                anchor_label       = label
                anchor_value       = float(time_min)
                anchor_conf_weight = conf_weight
                break

        if riegel_estimate <= 0:
            return RaceTimePrediction(
                predicted_minutes = None,
                confidence        = 0.0,
                method            = "none",
                explanation       = {"reason": "no_prior_race_time_available"},
            )

        # -- Goal proximity check --------------------------------------------
        goal_min              = profile.goal_marathon_time_min
        goal_divergence       = abs(riegel_estimate - goal_min) / max(goal_min, 1.0)
        goal_confidence_boost = 0.0
        goal_flag             = None

        if goal_divergence <= 0.10:
            goal_confidence_boost = 0.05
        elif goal_divergence > 0.20:
            goal_flag = (
                f"Riegel estimate {riegel_estimate:.1f} min diverges "
                f"{goal_divergence:.0%} from goal {goal_min:.1f} min"
            )

        explanation: Dict[str, Any] = {
            anchor_label:       anchor_value,
            "riegel_estimate":  round(riegel_estimate, 1),
            "goal_min":         goal_min,
            "goal_divergence":  round(goal_divergence, 3),
            "n_weeks_history":  n_weeks_history,
        }
        if goal_flag:
            explanation["goal_flag"] = goal_flag

        # -- Early return: insufficient history for the state map ------------
        if n_weeks_history < MIN_WEEKS_FOR_RACE_PRED:
            return RaceTimePrediction(
                predicted_minutes = round(riegel_estimate, 1),
                confidence        = round(
                    min(0.60, 0.30 * anchor_conf_weight + goal_confidence_boost), 3),
                method            = "riegel",
                explanation       = explanation,
            )

        confidence = round(min(
            0.85,
            0.30 * anchor_conf_weight
            + n_weeks_history * 0.025
            + goal_confidence_boost,
        ), 3)

        # -- The state-to-outcome map ----------------------------------------
        if self.calibration is None:
            explanation["state_channel"] = "off: no OutcomeCalibration supplied"
            return RaceTimePrediction(
                predicted_minutes = round(riegel_estimate, 1),
                confidence        = confidence,
                method            = "riegel",
                explanation       = explanation,
            )

        cal     = self.calibration
        daily   = daily_load_series(log_history)
        fitness = banister_final(daily, cal.fitness.tau_days)
        fatigue = banister_final(daily, cal.fatigue.tau_days)
        exact   = predicted_marathon_time(riegel_estimate, fitness, fatigue, cal)
        fit_vdot, fat_vdot = state_vdot_shift(fitness, fatigue, cal)
        explanation.update({
            "fitness_state":    fitness,
            "fatigue_state":    fatigue,
            "fitness_vdot":     fit_vdot,
            "fatigue_vdot":     fat_vdot,
            "exact_minutes":    exact,
            "tau_pair_days":    (cal.fitness.tau_days, cal.fatigue.tau_days),
        })
        return RaceTimePrediction(
            predicted_minutes = round(exact, 1),
            confidence        = confidence,
            method            = "daniels_state",
            explanation       = explanation,
        )

    # -----------------------------------------------------------------------
    # Injury risk trajectory
    # -----------------------------------------------------------------------

    def _predict_injury_trajectory(
        self,
        profile,
        log_history:       List[PerformanceLog],
        current_week:      int,
        banister_state     = None,
        wearable_history:  Optional[List] = None,
    ) -> InjuryRiskTrajectory:
        """
        Estimate injury probability for each of the next INJURY_FORECAST_WEEKS.

        Combines ACWR, Banister fatigue, recent adherence, and injury history
        into a weekly risk score that compounds slightly over the forecast
        window (higher risk weeks make subsequent weeks riskier).
        """
        weekly  = _weekly_volumes(log_history)
        n_weeks = len(weekly)

        if n_weeks < MIN_WEEKS_FOR_INJURY_PRED:
            flat_risk = 0.15
            return InjuryRiskTrajectory(
                weekly_risks = [flat_risk] * INJURY_FORECAST_WEEKS,
                peak_risk    = flat_risk,
                peak_week    = 1,
                overall_risk = flat_risk,
                confidence   = 0.10,
                explanation  = {"reason": "insufficient_history"},
            )

        # -- Component signals -----------------------------------------------
        acwr = _compute_acwr(log_history, wearable_history)
        adherence_scores = _rolling_adherence(log_history, n_days=14)

        # ACWR signal [0, 1]
        acwr_risk = 0.20   # default moderate
        if acwr is not None:
            if acwr < ACWR_SAFE:
                acwr_risk = 0.05
            elif acwr < ACWR_WARNING:
                acwr_risk = 0.10 + (acwr - ACWR_SAFE) / (ACWR_WARNING - ACWR_SAFE) * 0.20
            elif acwr < ACWR_DANGER:
                acwr_risk = 0.30 + (acwr - ACWR_WARNING) / (ACWR_DANGER - ACWR_WARNING) * 0.30
            else:
                acwr_risk = min(0.80, 0.60 + (acwr - ACWR_DANGER) * 0.20)

        # Banister fatigue signal. No scale is set for it on the Foster
        # load, so the term holds its no-state value
        # whatever banister_state is, and the explanation says so.
        fatigue_risk = 0.20

        # Adherence signal — low adherence = runner struggling
        adherence_risk = 0.20
        if adherence_scores:
            avg_adherence = float(np.mean(adherence_scores))
            adherence_risk = float(np.clip(1.0 - avg_adherence, 0.0, 1.0)) * 0.50

        # Previous-injury flag.
        #
        # Reads the binary `prior_injury_12mo`, which is drawn from the
        # tolerance latent and calibrated to the published odds ratio, and
        # which every architecture receives on equal terms.
        history_risk = 0.25 if profile.prior_injury_12mo else 0.10

        # -- Base risk score for week 0 (current) ----------------------------
        base_risk = float(np.clip(
            INJURY_ACWR_WEIGHT      * acwr_risk
            + INJURY_FATIGUE_WEIGHT   * fatigue_risk
            + INJURY_ADHERENCE_WEIGHT * adherence_risk
            + INJURY_HISTORY_WEIGHT   * history_risk,
            0.0, 1.0,
        ))

        # -- Forward trajectory (compounds slightly each week) ---------------
        weekly_risks = []
        current_risk = base_risk
        for wk in range(INJURY_FORECAST_WEEKS):
            # Phase modifier: peak phase has elevated risk
            phase_mod = 1.0
            forecast_week = current_week + wk
            forecast_phase = MARATHON_PHASE_SCHEDULE.get(forecast_week)
            if forecast_phase == "peak":
                phase_mod = 1.15
            elif forecast_phase == "build":
                phase_mod = 1.05

            week_risk = float(np.clip(current_risk * phase_mod, 0.0, 1.0))
            weekly_risks.append(round(week_risk, 4))
            # Slight compounding: high risk weeks accumulate fatigue
            current_risk = float(np.clip(current_risk * 1.03, 0.0, 0.95))

        peak_risk = max(weekly_risks)
        peak_week = weekly_risks.index(peak_risk) + 1
        confidence = min(0.75, 0.20 + n_weeks * 0.04)

        return InjuryRiskTrajectory(
            weekly_risks = weekly_risks,
            peak_risk    = round(peak_risk, 4),
            peak_week    = peak_week,
            overall_risk = round(float(np.mean(weekly_risks)), 4),
            confidence   = round(confidence, 3),
            explanation  = {
                "acwr_risk":       round(acwr_risk, 4),
                "fatigue_risk":    round(fatigue_risk, 4),
                "fatigue_risk_source": "held at 0.20: no Banister scale on the "
                                       "Foster load",
                "adherence_risk":  round(adherence_risk, 4),
                "history_risk":    round(history_risk, 4),
                "base_risk":       round(base_risk, 4),
                "acwr_value":      round(acwr, 3) if acwr else None,
            },
        )

    # -----------------------------------------------------------------------
    # Overtraining risk
    # -----------------------------------------------------------------------

    def _predict_overtraining_risk(
        self,
        log_history:      List[PerformanceLog],
        banister_state    = None,
        wearable_history: Optional[List] = None,
    ) -> OvertrainingRisk:
        """
        Estimate overtraining syndrome risk using Meeusen et al. (2013)
        marker consensus: sustained fatigue, HRV depression, RPE inflation,
        and performance/adherence decline.
        """
        weekly  = _weekly_volumes(log_history)
        n_weeks = len(weekly)

        if n_weeks < MIN_WEEKS_FOR_OTR_PRED:
            return OvertrainingRisk(
                risk_score  = 0.10,
                severity    = "low",
                markers     = {},
                explanation = "Insufficient training history for overtraining assessment.",
                confidence  = 0.05,
            )

        markers: Dict[str, float] = {}

        # -- Marker 1: Banister sustained fatigue ---------------------------
        fatigue_marker = 0.0
        if banister_state is not None:
            # Fatigue exceeding fitness signals overreaching
            ffr = banister_state.fatigue_to_fitness_ratio
            if ffr > 1.5:
                fatigue_marker = min(1.0, (ffr - 1.5) / 1.0)
            # The ratio above is unitless.

        markers["banister_fatigue"] = round(fatigue_marker, 4)

        # -- Marker 2: HRV depression ---------------------------------------
        hrv_marker = 0.0
        hrv_values = []
        if wearable_history:
            for w in wearable_history:
                hrv = w.primary_hrv() if hasattr(w, "primary_hrv") else None
                if hrv is not None:
                    hrv_values.append(hrv)
        if len(hrv_values) >= 7:
            hrv_mean = float(np.mean(hrv_values[:-3]))
            hrv_recent = float(np.mean(hrv_values[-3:]))
            hrv_drop = (hrv_mean - hrv_recent) / (hrv_mean + 1e-6)
            hrv_marker = float(np.clip(hrv_drop * 3.0, 0.0, 1.0))
        markers["hrv_depression"] = round(hrv_marker, 4)

        # -- Marker 3: RPE inflation ----------------------------------------
        rpe_deltas  = _rolling_rpe_delta(log_history, n_days=14)
        rpe_marker  = 0.0
        if rpe_deltas:
            avg_delta  = float(np.mean(rpe_deltas))
            rpe_marker = float(np.clip(avg_delta / 3.0, 0.0, 1.0))
        markers["rpe_inflation"] = round(rpe_marker, 4)

        # -- Marker 4: Adherence decline ------------------------------------
        adherence_scores = _rolling_adherence(log_history, n_days=14)
        adherence_marker = 0.0
        if len(adherence_scores) >= 7:
            early_adh  = float(np.mean(adherence_scores[:7]))
            recent_adh = float(np.mean(adherence_scores[-7:]))
            decline    = early_adh - recent_adh
            adherence_marker = float(np.clip(decline * 3.0, 0.0, 1.0))
        markers["adherence_decline"] = round(adherence_marker, 4)

        # -- Composite risk score -------------------------------------------
        risk_score = float(np.clip(
            OTR_FATIGUE_WEIGHT   * fatigue_marker
            + OTR_HRV_WEIGHT       * hrv_marker
            + OTR_RPE_WEIGHT       * rpe_marker
            + OTR_ADHERENCE_WEIGHT * adherence_marker,
            0.0, 1.0,
        ))

        # -- Severity classification ----------------------------------------
        if risk_score < 0.20:
            severity = "low"
        elif risk_score < 0.45:
            severity = "moderate"
        elif risk_score < 0.70:
            severity = "high"
        else:
            severity = "critical"

        # -- Explanation text ------------------------------------------------
        dominant = max(markers, key=lambda k: markers[k])
        dominant_labels = {
            "banister_fatigue":  "sustained physiological fatigue",
            "hrv_depression":    "HRV depression below personal baseline",
            "rpe_inflation":     "reported effort exceeding prescribed intensity",
            "adherence_decline": "declining session completion rate",
        }
        explanation = (
            f"Overtraining risk {severity.upper()} (score={risk_score:.2f}). "
            f"Primary driver: {dominant_labels.get(dominant, dominant)} "
            f"({markers[dominant]:.2f})."
        )

        confidence = min(0.80, 0.15 + n_weeks * 0.03 + len(hrv_values) * 0.01)

        return OvertrainingRisk(
            risk_score  = round(risk_score, 4),
            severity    = severity,
            markers     = markers,
            explanation = explanation,
            confidence  = round(confidence, 3),
        )