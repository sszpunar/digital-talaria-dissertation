"""
banister_encoder.py
-------------------
Digital Talaria – Talaria Fusion Network (TFN)
Component 1: Physiological State Encoder

Implements a simplified Banister impulse-response model (Banister et al.,
1975) as a differentiable physiological state encoder. Computes three
latent physiological quantities from a runner's PerformanceLog history:

    fitness(t)     — accumulated training adaptation (slow-building,
                     slow-decaying; τ_f = 45 days)
    fatigue(t)     — accumulated training stress (fast-building,
                     fast-decaying; τ_g = 15 days)
    readiness(t)   — net performance capacity: fitness - fatigue,
                     reflecting the runner's current ability to absorb
                     and benefit from additional training load

These three quantities are the physiological context that none of the five
baseline models have access to. The Transformer and SASRec encode what a
runner prescribed and completed. The Banister encoder encodes where a runner
is physiologically as a result of that history — a fundamentally different
and complementary signal.

Motivation from five-model results:
    Logistic Regression achieved the highest overall adherence (0.7229)
    but the lowest constraint compliance rate, indicating it selects plans
    without physiological context and relies on the constraint layer to
    correct overreaching. The Banister encoder gives TFN the physiological
    awareness that allows it to avoid overreaching architecturally rather
    than correcting it post-hoc.

    The Custom Transformer underperformed on HS and taper phases — both
    contexts where accumulated fatigue dominates plan-completion ability.
    Explicit fatigue state as an input feature directly addresses this gap.

Banister model (Banister et al., 1975):
    TRIMP(t) = actual_rpe_reported × actual_duration_min
               (Foster et al. 2001 session-RPE load, AU; one definition,
               src/data_gen/training_load.py.)
    fitness(t)  = fitness(t-1)  × decay_f + TRIMP(t)
    fatigue(t)  = fatigue(t-1)  × decay_g + TRIMP(t)
    readiness(t)= k_f × fitness(t) - k_g × fatigue(t)

    Where:
        decay_f = e^(-1/τ_f)  τ_f = 45 days  (fitness time constant)
        decay_g = e^(-1/τ_g)  τ_g = 15 days  (fatigue time constant)
        k_f     = 1.0  (fitness gain coefficient; Morton et al., 1990)
        k_g     = 2.0  (fatigue gain coefficient; Morton et al., 1990)

    Each value's source is given at its constant below. The time constants
    are not taken from any one source. One parameter set
    serves every runner, which is a declared homogeneity assumption,
    stated at TAU_FITNESS with the between-subject
    spread it sets aside.

Readiness duplicates the other two columns: readiness is
    k_f x fitness - k_g x fatigue computed from the
    unrounded fitness and fatigue and then rounded to 6 dp, as they are.
    In the emitted BanisterState it is therefore a deterministic linear
    function of the fitness and fatigue columns of the same vector, exact
    up to that rounding.
    The scorer receives three numbers of which two are independent. The
    column is KEPT: removing it changes TFN's 49-dimensional runner context.

TRIMP computation:
    TRIMP is computed from the actual (not prescribed) log values, because
    fatigue accumulates from work actually performed, not work prescribed.
    Rest days contribute zero TRIMP, which is physiologically correct —
    rest days allow fatigue to decay without adding fitness stimulus. So
    do runs with no actual distance, and cross-training or strength
    sessions with no actual duration. An
    executed cross-training or strength session carries session-RPE load
    on its actual duration (training_load.executed_load).

Output:
    BanisterState dataclass with three fields:
        fitness    — float, non-negative
        fatigue    — float, non-negative
        readiness  — float, can be negative (high fatigue > fitness)

    All three values are available as a float32 numpy array via
    BanisterState.to_array() for concatenation with downstream TFN
    component inputs.

Integration with TFN:
    The Banister encoder is called once per runner per week, before plan
    selection. Its output (3 floats) is concatenated with the graph
    encoder's output to form the full runner context vector that feeds
    into the cross-attention scorer.

    At week 1, day 1 (empty history), all three values are 0.0 —
    the runner begins in a neutral physiological state.

References:
    Banister et al. (1975)     — original impulse-response model (the model
                                 form only; no parameter value is from it)
    Morton et al. (1990)       — Banister model validation; the k pair
    Hellard et al. (2006)      — individual Banister parameter estimation
    Calvert et al. (1976)      — performance modeling extension
    Esteve-Lanao et al. (2007) — periodization and training load
    Kraemer & Ratamess (2004)  — progressive overload principles
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from src.data_gen.performance_log import PerformanceLog
from src.data_gen.training_load import executed_load

# ---------------------------------------------------------------------------
# Banister model constants
# ---------------------------------------------------------------------------

# The time constants, in days, attributed per constant.
#
# The pair is near the pooled central tendency of published Banister fits,
# whose pooled priors are tau_f ~ N(50, 38) truncated to (5, 60) and
# tau_g ~ N(13, 12) truncated to (3, 60). Neither 45 nor 15 appears
# in Morton et al. 1990 (tau_f 50 and 40, tau_g 11 and 11), Hellard et al.
# 2006 (38 and 19) or any primary source reached, so the pair is a choice, not
# a citation. What the literature identifies is the impulse-response shape,
# and this pair's shape is inside it: break-even lag t_n 15.6 d and peak lag
# t_g 40.3 d, against Hellard et al.'s measured t_n 19 d (7-35) and t_g 43 d
# (25-61).
#
# Homogeneity, a declared assumption: one pair for every runner.
# Published between-subject SDs are 16 d for tau_f and 11 d for tau_g, on
# point estimates spanning 13-65 d and 5-38 d. A fixed pair holds physiology
# constant across arms, which a comparison of planners needs, and forecloses
# any claim that depends on individualized response.
TAU_FITNESS  = 45.0

TAU_FATIGUE  = 15.0

# Pre-computed daily decay factors
DECAY_FITNESS = math.exp(-1.0 / TAU_FITNESS)   # ≈ 0.9780
DECAY_FATIGUE = math.exp(-1.0 / TAU_FATIGUE)   # ≈ 0.9355

# Gain coefficients: Morton et al. 1990, whose subject RHM has k_1 = 1.0 and
# k_2 = 2.0. The pooled prior on k_g / k_f is N(4.137, 6) truncated
# at 1, so 2.0 understates the fatigue weight rather than inflating it.
K_FITNESS = 1.0
K_FATIGUE = 2.0

# The session load is Foster's session-RPE load, RPE x minutes, defined
# once in src/data_gen/training_load.py. RPE x minutes is the whole load: no
# RPE or duration normalizers are applied.


# ---------------------------------------------------------------------------
# Banister state dataclass
# ---------------------------------------------------------------------------

@dataclass
class BanisterState:
    """
    Physiological state output from the Banister encoder.

    Represents the runner's current fitness, fatigue, and readiness at a
    given point in their training history. All three values are derived
    from the runner's actual training log entries via the Banister
    impulse-response model.

    Attributes:
        fitness:   Accumulated training adaptation. Non-negative float.
                   Higher values indicate greater aerobic capacity
                   built up over recent training.
        fatigue:   Accumulated training stress. Non-negative float.
                   Higher values indicate greater residual fatigue from
                   recent high-load sessions.
        readiness: Net performance capacity. Float — can be negative when
                   fatigue significantly exceeds fitness. Reflects the
                   runner's current ability to absorb additional training
                   load without overreaching.
    """
    fitness:   float
    fatigue:   float
    readiness: float

    def to_array(self) -> np.ndarray:
        """
        Return the three Banister state values as a float32 numpy array
        of shape (3,) for concatenation with downstream TFN inputs.

        Unclipped. The [-10, 10] clip was set on the old load scale and was
        exceeded in 100% of week-20 cells on the Foster load, so no clip is
        applied. The scorer standardizes
        its inputs.

        Returns:
            float32 ndarray of shape (3,): [fitness, fatigue, readiness]
        """
        return np.array([self.fitness, self.fatigue, self.readiness], dtype=np.float32)

    @property
    def is_overreaching(self) -> bool:
        """
        Return True if the runner's readiness is negative, indicating
        that accumulated fatigue exceeds fitness adaptation.

        A negative readiness value suggests the runner is at risk of
        overreaching and may benefit from reduced training load.
        """
        return self.readiness < 0.0

    @property
    def fatigue_to_fitness_ratio(self) -> float:
        """
        Return the ratio of fatigue to fitness (TSB proxy).

        Values > 1.0 indicate the runner is in a fatigued state.
        Values < 1.0 indicate the runner is fresh relative to fitness.
        Returns 0.0 if fitness is zero (no training history).
        """
        if self.fitness == 0.0:
            return 0.0
        return self.fatigue / self.fitness


# ---------------------------------------------------------------------------
# TRIMP computation
# ---------------------------------------------------------------------------

def _elapsed_day(log: PerformanceLog) -> int:
    """
    Zero-based day index on the training calendar.

    Week 1 day 1 is day 0, matching simulated_timestamp() in
    performance_log.py. Used to decay the Banister states by elapsed
    time rather than by observation count.
    """
    return 7 * (log.week_number - 1) + (log.day_number - 1)


def _compute_trimp(log: PerformanceLog) -> float:
    """
    The session load of a single performance log entry: Foster et al.
    (2001) session-RPE load, actual RPE x actual duration in minutes, in
    arbitrary units, through the one definition in
    src/data_gen/training_load.py. Rest days contribute zero, as do runs
    with no actual distance and cross-training or strength sessions with
    no actual duration; an executed cross-training or strength session
    carries load on its actual duration.

    Args:
        log: PerformanceLog entry. Uses actual (not prescribed) values
             because fatigue accumulates from work performed.

    Returns:
        TRIMP value as a non-negative float. Returns 0.0 for rest days,
        runs with zero actual distance, and cross-training or strength
        sessions with zero actual duration.
    """
    return float(executed_load(
        log.prescribed_activity_type, log.actual_distance_mi,
        log.actual_rpe_reported, log.actual_duration_min,
    ))


# ---------------------------------------------------------------------------
# Banister encoder
# ---------------------------------------------------------------------------

class BanisterEncoder:
    """
    Physiological state encoder for the Talaria Fusion Network.

    Computes fitness, fatigue, and readiness state from a runner's
    PerformanceLog history using the Banister impulse-response model.
    Serves as TFN Component 1 — providing physiological context that
    no baseline model has access to.

    The encoder is stateless — it computes state from scratch on each
    call using the full log history. This is appropriate for TFN's
    training and inference loop where history grows incrementally.

    Fixed Banister parameters (literature values) are used rather than
    learned parameters, making the encoder fully interpretable and
    requiring no training data of its own. This is a deliberate design
    choice: the physiological prior from sports science literature is more
    reliable than what could be learned from 840 synthetic training entries.

    Usage:
        encoder = BanisterEncoder()

        # Compute state from full history
        state = encoder.compute_state(log_history)
        print(state.fitness, state.fatigue, state.readiness)

        # Get as array for downstream use
        state_array = state.to_array()  # shape (3,)

        # Compute rolling states for training data construction
        states = encoder.compute_rolling_states(log_history)
    """

    def __init__(self) -> None:
        self._decay_f: float = DECAY_FITNESS
        self._decay_g: float = DECAY_FATIGUE
        self._k_f:     float = K_FITNESS
        self._k_g:     float = K_FATIGUE

    def compute_state(
        self,
        log_history: List[PerformanceLog],
        as_of_day:   Optional[int] = None,
    ) -> BanisterState:
        """
        Compute the Banister physiological state from a runner's full
        log history. Every entry's load is the log's own executed load.

        READS THE LOG AND NOTHING ELSE. No device value enters the state:
        no wearable TRIMP is substituted for a logged session and no device
        readiness is blended in. The device TRIMP is generated from the profile and
        the week, not from any logged session, so substituting it would write a
        session onto a day the runner may not have run; the device readiness is
        drawn around a per-type mean, so blending it would carry the generator's
        hidden profile_type into readiness. There is no wearable parameter, so a caller
        that passes a device record fails instead of being silently ignored.

        Args:
            log_history: List of PerformanceLog entries in chronological
                         order (week 1 day 1 → most recent). May be empty.
            as_of_day:   The planning day the state is read at, as a 0-based
                         day index on the training calendar
                         (parity_features.day_index(week, day)). The state is
                         decayed from the last entry's day to it before
                         rounding, so days with no entry at the end of the
                         window count as days without training, as days
                         inside the window already do.
                         Every TFN caller passes it. None, or a day not after
                         the last entry's (a caller that passes entries dated
                         on or after the read day), reads the state at the
                         last entry's day.

        Returns:
            BanisterState with fitness, fatigue, and readiness values.
            Returns zero state if log_history is empty.
        """
        if not log_history:
            return BanisterState(fitness=0.0, fatigue=0.0, readiness=0.0)

        fitness = 0.0
        fatigue = 0.0

        sorted_history = sorted(
            log_history, key=lambda e: (e.week_number, e.day_number)
        )

        prev_day: Optional[int] = None
        for log in sorted_history:
            trimp = _compute_trimp(log)
            # Decay by elapsed days, not by observation count. The time
            # constants are daily, so a gap in the log must decay the
            # state by the length of the gap. Entries sharing a day give
            # a gap of 0 and so no decay, which is correct: both TRIMPs
            # land on the same day.
            day  = _elapsed_day(log)
            gap  = 0 if prev_day is None else day - prev_day
            fitness = fitness * (self._decay_f ** gap) + trimp
            fatigue = fatigue * (self._decay_g ** gap) + trimp
            prev_day = day

        # Decay on to the planning day, not only to the
        # last entry. With no gap at the end of the window (as_of_day the
        # last entry's day, or earlier) nothing runs and the state is
        # unchanged bit for bit.
        if as_of_day is not None and as_of_day > prev_day:
            tail    = as_of_day - prev_day
            fitness = fitness * (self._decay_f ** tail)
            fatigue = fatigue * (self._decay_g ** tail)

        readiness_banister = self._k_f * fitness - self._k_g * fatigue

        return BanisterState(
            fitness=round(fitness,          6),
            fatigue=round(fatigue,          6),
            readiness=round(readiness_banister, 6),
        )

    def compute_rolling_states(
        self,
        log_history: List[PerformanceLog],
    ) -> List[BanisterState]:
        """
        Compute Banister state at every point in the log history.

        Used during training data construction — each log entry gets the
        physiological state computed from all prior entries, not the full
        history. This mirrors the causal structure of the model: at
        training time for entry i, the model has access to history[0:i]
        but not history[i:].

        Args:
            log_history: List of PerformanceLog entries in chronological
                         order.

        Returns:
            List of BanisterState objects, one per log entry. The i-th
            state is computed from log_history[0:i] (excluding entry i).
            The first entry always has zero state (no prior history).
        """
        sorted_history = sorted(
            log_history, key=lambda e: (e.week_number, e.day_number)
        )

        states:  List[BanisterState] = []
        fitness: float               = 0.0
        fatigue: float               = 0.0

        prev_day: Optional[int] = None
        for log in sorted_history:
            # State before this entry is processed. Reported at the
            # previous entry's day.
            readiness = self._k_f * fitness - self._k_g * fatigue
            states.append(BanisterState(
                fitness=round(fitness,    6),
                fatigue=round(fatigue,    6),
                readiness=round(readiness, 6),
            ))
            # Update state with this entry's TRIMP, decaying by the
            # elapsed days since the previous entry rather than by one
            # step per observation.
            day      = _elapsed_day(log)
            gap      = 0 if prev_day is None else day - prev_day
            trimp    = _compute_trimp(log)
            fitness  = fitness * (self._decay_f ** gap) + trimp
            fatigue  = fatigue * (self._decay_g ** gap) + trimp
            prev_day = day

        return states

    def compute_weekly_states(
        self,
        log_history: List[PerformanceLog],
        week_number: int,
    ) -> BanisterState:
        """
        Compute the Banister state at the start of a given week.

        Returns the physiological state after all entries prior to
        week_number have been processed. Reads the log only
        (compute_state).

        Args:
            log_history: Full log history for this runner.
            week_number: The current week (1–20). State is computed
                         from entries in weeks < week_number.

        Returns:
            BanisterState reflecting accumulated fitness and fatigue
            entering the given week.
        """
        prior_history = [
            log for log in log_history
            if log.week_number < week_number
        ]
        return self.compute_state(prior_history)

    def describe(self, state: BanisterState) -> str:
        """
        Return a human-readable description of a BanisterState.

        Useful for logging, debugging, and dissertation figure annotations.

        Args:
            state: BanisterState to describe.

        Returns:
            Formatted string summarizing physiological state.
        """
        status = "OVERREACHING" if state.is_overreaching else "fresh"
        ratio  = state.fatigue_to_fitness_ratio
        return (
            f"fitness={state.fitness:.4f}  "
            f"fatigue={state.fatigue:.4f}  "
            f"readiness={state.readiness:.4f}  "
            f"fatigue/fitness={ratio:.3f}  "
            f"status={status}"
        )