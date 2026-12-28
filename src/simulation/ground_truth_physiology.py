"""
Ground-truth runner physiology.

The simulated runner owns their physiological state; no architecture is
given it. This module is the simulator's instance. It is deliberately
**not** ``src/models/tfn/banister_encoder.py``, which is TFN's *estimator*:
the two may one day share an implementation but must never share state or
parameters.

What it provides
----------------
* ``draw_runner_physiology`` draws one runner's physiological parameters,
  including the two responsiveness traits (``fatigue_sensitivity``,
  ``intensity_tolerance``).
* ``PhysiologyTracker`` holds one runner's state incrementally. Sessions are
  added in date order and the state can be read at any time at or after the
  last session, in O(1) each: every kernel is an exponential, so the state is
  a handful of accumulators decayed by elapsed time. A gap in the log decays
  the state by the length of the gap; an empty entry changes nothing.
* ``compute_state`` is the convenience form over a whole log.
* ``observe_performance`` adds the runner's own observation noise.
* ``steady_state_optimum_au_per_day`` is Busso's fixed per-runner optimum.

Units
-----
* Time: days, fractional allowed (the strength cost has hour-scale horizons).
* Aerobic dose: Foster et al. (2001) session-RPE load, AU (RPE x minutes),
  the definition in ``src/data_gen/training_load.py``; linear in minutes.
* Fitness and metabolic fatigue: mL/kg/min of VO2max (relative).
* Economy: fractional change in the oxygen cost of running at a given speed.
* Mechanical load: mile-equivalents, superlinear in session distance.
* The fatigue term: dimensionless (see ``PhysiologicalState.fatigue_term``).

What the response function reads
------------------------------------------
Three quantities: ``fatigue_term`` (metabolic fatigue relative to baseline
plus the neuromuscular penalty), ``economy_factor`` and
``hazard_multiplier``. ``performance`` goes to the outcome map only.

Chosen-and-declared constants (named, commented CHOSEN, each with a sweep)
-------------------------------------------------------------------------
1. ``STRENGTH_ECONOMY_COST_TAU_H``, ``STRENGTH_NEUROMUSCULAR_TAU_H`` -- the
   strength cost's decay shape on its two horizons.
2. ``STRENGTH_HABITUATION_FLOOR``, ``STRENGTH_HABITUATION_SCALE_SESSIONS`` --
   the habituation curve's shape.
3. ``STRENGTH_HABITUATION_DECAY_D`` -- the habituation count's decay.
4. ``DIMINISHING_RETURNS_EXPONENT`` -- the shape of diminishing returns in
   baseline relative fitness.
5. ``CENTRAL_OPTIMUM_AU_PER_DAY`` -- fixes the central value of Busso's k3 in
   AU (300, swept 150-600). Not eliminable.
6. ``HIGH_CHANNEL_TIME_SCALE`` -- the high-intensity channel's time scale
   (pending sourcing).
7. ``STRENGTH_SATURATION_SESSIONS``, ``STRENGTH_FREQUENCY_WINDOW_D`` -- the
   strength credit's saturation shape and trailing window.
8. ``STRENGTH_HAZARD_WINDOW_D`` -- the hazard reduction as a step.
9. ``MECHANICAL_BEND_MI``, ``MECHANICAL_EXCESS_PER_MI2`` -- where the
   mechanical-load curve bends and how steeply.
10. ``HERITAGE_GAIN_FLOOR_ML`` -- the truncation that excludes
    near-permanent non-responders.
11. ``INTENSITY_TOLERANCE_FITNESS_SHARE`` -- how intensity tolerance splits
    between the high channel's fitness and fatigue conversion.
12. ``NEUROMUSCULAR_FATIGUE_WEIGHT`` -- the neuromuscular penalty's weight
    in the composite fatigue term.
13. ``MECHANICAL_LOAD_ON_STRESS`` is OFF: the stress
    path below is DORMANT and the distance form is live.
    ``MECHANICAL_CYCLES_SPEED_EXPONENT`` (cycles per mile against speed, in
    neither source). The unit normalization is DERIVED-AND-FROZEN, not
    chosen (``MECHANICAL_UNIT_NORMALIZATION_BY_BETA``);
    ``MECHANICAL_REFERENCE_SPEED_MPS`` is reported from it.

Constants with NO SOURCE that are not on that list are marked ``NO SOURCE``
where defined and reported as open items, never given an attribution.
"""

from __future__ import annotations

import functools
import hashlib
import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr, ndtri   # the HERITAGE draw by inverse CDF; scipy is pinned (requirements.txt)

from src.data_gen.training_load import is_high_intensity
from src.data_gen.daniels import FULL_TRAINING_YEARS   # the history term's saturation point

# ===========================================================================
# Aerobic stores: Calvert's difference-of-exponentials fitness, single-
# exponential fatigue with Busso's load-dependent gain.
# ===========================================================================

# Fitness rise time constant, days. Calvert, Banister, Savage & Bach (1976),
# IEEE Trans SMC SMC-6(2):94-102 (tau = 50 d and
# 5 d). Held fixed for every runner: a spread is declared for
# tau_fitness and tau_fatigue only. Not checked at the Calvert PDF.
TAU_RISE_D = 5.0

# tau_fitness per-runner draw, days. Center: midpoint of "about
# 35-50 d" (the point within the band is a choice). SD 15.
# Truncation 13-65 d: Hellard et al. (2006) J Sports Sci 24(5):509-520, nine
# elite swimmers. Swimming- and cycling-derived, not
# a running prior; the only running fits are Morton et al. (1990), n = 2.
TAU_FITNESS_MEAN_D = 42.5
TAU_FITNESS_SD_D = 15.0
TAU_FITNESS_RANGE_D = (13.0, 65.0)

# tau_fatigue per-runner draw, days. Center: midpoint of "about
# 10-19 d". SD 11. Range 5-38 d: Hellard et al. (2006).
TAU_FATIGUE_MEAN_D = 14.5
TAU_FATIGUE_SD_D = 11.0
TAU_FATIGUE_RANGE_D = (5.0, 38.0)

# Declared truncation: any pair with tau_fatigue > tau_fitness is
# resampled as a pair. Every published fit has tau_fitness > tau_fatigue.
# Rejects about 5.7% of independent draws.

# --- Busso's load-dependent fatigue gain: steady-state form ------
# Busso T (2003) MSSE 35(7):1188-1195, Eq. 5, read at primary:
#     k2(i) = k3 * sum_{j=1..i} w_j exp(-(i - j) / tau3)
# The sum includes the session itself, so an isolated session's fatigue is
# quadratic in its own dose. Six previously untrained men, cycle ergometer;
# training unit = intensity-weighted 5-min bouts only. The optimum is the
# steady state of his Eqs 4-5, w* = k1 S1 / (2 k3 S2 S3): fixed per runner.

# tau3, days. Busso (2003) Table 2: 2.3 +/- 1.0 d (n = 6). Swept at +/- 1 SD.
FATIGUE_GAIN_TAU_D = 3.3
FATIGUE_GAIN_TAU_D_SWEEP = (2.3, 3.3, 4.3)

# Between-runner CV of k3: Busso (2003) Table 2, k3 = 0.000035 +/- 0.000010
# (n = 6), CV about 29% (corrected from Hellard's 98%, which was
# fitted to the linear model's k2). Lognormal is a choice of family.
FATIGUE_GAIN_CV = 0.20
# FATIGUE_GAIN_CV now governs the PRODUCT k3 * S2, not the factor k3,
# so it is load-bearing and takes a sweep. DERIVED,
# not chosen: the sampling SE of a CV at n = 6 is about CV / sqrt(2(n-1))
# = 0.29 / 3.162 = 0.092, so this is +/- 1 SE on Busso's own n = 6.
FATIGUE_GAIN_CV_SWEEP = (0.11, 0.20, 0.29)

# CHOSEN, swept. k3's central value in AU: solved so that the
# central runner at the reference relative baseline has w* = this.
CENTRAL_OPTIMUM_AU_PER_DAY = 300.0
CENTRAL_OPTIMUM_AU_PER_DAY_SWEEP = (300.0, 350.0, 400.0)   # the selectable set

# --- Two aerobic dose channels -----------------------------------------------
# The zone cut is declared once, in training_load.py (is_high_intensity).
# CHOSEN, pending sourcing. The high channel's rise, fitness and
# fatigue time constants are the runner's drawn constants times this.
# Kontro et al. (2026) state that no published data support system-specific
# values.
HIGH_CHANNEL_TIME_SCALE = 0.33
HIGH_CHANNEL_TIME_SCALE_SWEEP = (0.22, 0.33, 0.495)

# ===========================================================================
# Responsiveness: diminishing returns in baseline relative fitness
# ===========================================================================

# Gain per unit dose shrinks as baseline relative fitness rises. Direction:
# Wenger & Bell (1986), "as the levels of initial fitness improve, the
# changes in aerobic power decreases regardless of the intensity, frequency
# or duration of exercise". Read on the runner's BASELINE
# mL/kg/min, which is fixed for the block, so the per-runner fitness gain
#     k1 = r * (V_REF / V_baseline)^p
# is a constant and Busso's optimum does not move (a version reading CURRENT
# fitness moved the optimum the wrong way). CHOSEN shape exponent p.
#
# DIMINISHING_RETURNS_EXPONENT = 0 removes the (V_REF / V) factor from k1:
# with p = 0, k1 = r and w* no longer reads baseline VO2max. A value of 1.0
# places w* lower for fitter runners (the inverted cross-sectional sign). The
# constant and the machinery are kept: per-runner heterogeneity in w* survives
# through the drawn responsiveness r. The sweep brackets the adopted value.
DIMINISHING_RETURNS_EXPONENT = 0.0
DIMINISHING_RETURNS_EXPONENT_SWEEP = (-0.5, 0.0, 0.5)

# Per-runner responsiveness r is drawn from HERITAGE, cited as a LOWER ANCHOR
# for twenty weeks of modest training and never as a limit: mean 384 mL, SD
# 202 mL, range roughly 0-1000 mL, 720 compliant subjects (Bouchard &
# Rankinen 2001). r is solved so that this runner, at the
# reference relative baseline, realizes their drawn HERITAGE gain on the
# reference protocol below by the end of week 20.
HERITAGE_GAIN_MEAN_ML = 384.0
HERITAGE_GAIN_SD_ML = 202.0
HERITAGE_GAIN_MAX_ML = 1000.0

# CHOSEN. Lower truncation of the HERITAGE draw. Excludes near-permanent
# non-responders, which contradict Montero & Lundby (2017): non-response
# was abolished in every remaining individual by raising dose.
HERITAGE_GAIN_FLOOR_ML = 100.0
HERITAGE_GAIN_FLOOR_ML_SWEEP = (50.0, 100.0, 150.0)

# HERITAGE_GAIN_MEAN_ML is SOURCED for previously inactive adults (HERITAGE) and CHOSEN for this cohort: no primary
# source reachable separates attainable from realized gain in a trained or mixed population, so the magnitude is
# relabeled and swept. HERITAGE_GAIN_SCALE is k, a scale on the existing draw: heritage_i = k x TN(384, 202,
# [100, 1000]), so the bounds scale with k, the same deviates are accepted at every k, and no draw is added or
# removed. calibrate_responsiveness follows the scaled mean in k3, so w* and the monotone Rs are invariant across k
# and capacity - 1 on a fixed plan scales by k. At k = 1 every state is bit-identical to the unscaled draw (x * 1.0).
# k is threaded as C is: PhysiologyCohort -> SimulatedPhysiology.for_profile -> draw_runner_physiology, its default
# this constant read at construction.
# The floor in force is k x HERITAGE_GAIN_FLOOR_ML (25 mL at k = 0.25), so the floor's meaning is relative, and
# HERITAGE_GAIN_FLOOR_ML_SWEEP (50, 100, 150) is in mL at k = 1 only; a joint draw of k and the floor sweeps
# k x floor.
HERITAGE_GAIN_SCALE = 1.0
# The sweep is on the NOMINAL mean, k = M / HERITAGE_GAIN_MEAN_ML, drawn uniformly between the endpoints.
# The drawn gain's REALIZED mean is not the nominal one: the truncation lifts it. Measured on 3,000 generated
# profiles at PHYSIOLOGY_SEED:
# nominal 96 mL, realized 103.65 mL; nominal 192 mL, realized 207.29 mL; nominal 384 mL, realized 414.58 mL
# (realized / nominal 1.0796 at every point).
HERITAGE_GAIN_MEAN_ML_SWEEP = (96.0, 192.0, 384.0)


def heritage_gain_scale_of(mean_ml: float) -> float:
    """k for a nominal swept mean, M / HERITAGE_GAIN_MEAN_ML. Exact at the three grid points."""
    return float(mean_ml) / HERITAGE_GAIN_MEAN_ML


def _heritage_gain_scale(heritage_gain_scale: Optional[float]) -> float:
    """The scale in force: the argument, or HERITAGE_GAIN_SCALE read at the call."""
    k = HERITAGE_GAIN_SCALE if heritage_gain_scale is None else heritage_gain_scale
    if not (math.isfinite(k) and k > 0.0):
        raise ValueError(f"the fitness gain's scale k must be finite and positive, not {k!r}")
    return float(k)

# NO SOURCE: the HERITAGE cohort's mean baseline VO2max, relative, and its
# mean body mass (published, not read on this project; placeholders). The
# first is the diminishing-returns reference V_REF; the second converts the
# HERITAGE gain from mL/min to mL/kg/min.
HERITAGE_REFERENCE_BASELINE_ML_KG_MIN = 32.0
HERITAGE_REFERENCE_MASS_KG = 75.0

# Capacity floor. The study path and the product path CLAMP capacity at
# max(0, ...). The strict mode, PhysiologyTracker(params,
# strict_capacity_floor=True), RAISES on capacity below zero instead, and cohort
# generation then aborts while any runner reaches the floor. The floor binds on
# the PAIR (parameters, dose), not on the parameters alone; the central runner
# floors at a high enough dose. The raised message names the runner's own
# optimum and the dose ratio.
# The study path does not abort: an abort would select on each arm's
# prescriptions. The clamp's cost is accepted: a clamped runner has a zeroed
# gradient and is silently removed from the dose-response while staying in the
# denominator, with performance 0.0. That cost is made visible by counting
# floored runners per arm and per member.
STRICT_CAPACITY_FLOOR = False

# NO SOURCE for the AU conversion. The HERITAGE protocol as commonly
# described (3 sessions/week for 20 weeks, 55% VO2max for 30 min rising to
# 75% for 50 min by week 14, then held) has not been read at primary here,
# and its translation to session-RPE (55% -> RPE 3, 75% -> RPE 5) is a
# reading with no source.
HERITAGE_PROTOCOL_WEEKS = 20
HERITAGE_PROTOCOL_DAYS_IN_WEEK = (0.0, 2.0, 4.0)
HERITAGE_PROTOCOL_RAMP_WEEKS = 14
HERITAGE_PROTOCOL_MINUTES = (30.0, 50.0)
HERITAGE_PROTOCOL_RPE = (3.0, 5.0)

# ===========================================================================
# Responsiveness traits
# ===========================================================================

# NO SOURCE for either distribution. Dimensionless, lognormal, mean 1.
# fatigue_sensitivity scales how much the fatigue term degrades execution
# (read by simulate_adherence). intensity_tolerance scales the high
# channel's conversion to fitness relative to fatigue (below).
FATIGUE_SENSITIVITY_CV = 0.3
INTENSITY_TOLERANCE_CV = 0.3

# CHOSEN. A runner of tolerance T converts high-channel load to fitness at
# T^s and to fatigue at T^-(1-s), so the ratio of the two conversion rates
# for their hard work scales by T and the split between the two is s. The
# fatigue-effective load is also what enters Busso's recent-load sum. A tolerant runner
# turns hard work into adaptation; an intolerant one mostly accumulates
# fatigue from it. The low channel is unaffected.
INTENSITY_TOLERANCE_FITNESS_SHARE = 1.0
INTENSITY_TOLERANCE_FITNESS_SHARE_SWEEP = (0.0, 0.5, 1.0)

# ===========================================================================
# Observation noise on performance
# ===========================================================================

# Per-runner CV, uniform over Hopkins, Schabort & Hawley (2001) Sports Med
# 31(3):211-234: 0.9-2.0% for constant-power tests of 1 min to 3 h
# (abstract; no running-time-trial figure located). Uniform is a choice.
PERFORMANCE_NOISE_CV_RANGE = (0.009, 0.020)

# ===========================================================================
# Mechanical load: superlinear in session distance
# ===========================================================================

# LIVE: the distance form, used with MECHANICAL_LOAD_ON_STRESS = False (the
# default).
# CHOSEN, swept. Linear up to the bend, then a quadratic excess:
#     mech(d) = d + c * max(0, d - bend)^2
# Bend at 13 mi: a statement of coaching practice, not a citation.
# Mechanical load feeds injury hazard (wiring deferred), not the aerobic
# stores; cross-training and strength contribute none.
MECHANICAL_BEND_MI = 13.0
MECHANICAL_EXCESS_PER_MI2 = 0.15
MECHANICAL_BEND_MI_SWEEP = (10.0, 13.0, 16.0)
MECHANICAL_EXCESS_PER_MI2_SWEEP = (0.05, 0.15, 0.30)

# --- Superlinearity on per-cycle stress, not distance ----------------------
# DORMANT: named flag, defaults off (the superlinearity in force is in
# DISTANCE), off-state asserted in
# tests/test_ground_truth_physiology.py. Every run still carries its speed.
MECHANICAL_LOAD_ON_STRESS = False
#
# Distance enters linearly (cycle count) and the superlinearity is on
# per-cycle stress:
#     mech(d, v) = d * c(v) * vgrf(v)^n / (c(v_ref) * vgrf(v_ref)^n)
# This is a TWO-SOURCE CHAIN PLUS RETAINED CHOICES, not a sourced exponent on
# load:
#   * vgrf(v): peak vertical ground reaction force, linear 2.0 -> 2.9 BW over
#     1.5 -> 6.0 m/s, clamped outside that range (Nilsson & Thorstensson
#     1989, Acta Physiol Scand 136(2):217-227).
#   * n = 6.6: the damage exponent on BONE STRESS (Edwards et al. 2009, MSSE
#     41(12):2177-2184). Applying it to vGRF takes bone stress as
#     proportional to vGRF -- an assumption of the chain, not a source.
#   * c(v) = v^-beta: cycles per mile falling as stride lengthens. In
#     NEITHER source. CHOSEN: beta = 0.42 places the assumed
#     0.85-0.95 reduction from 9:00 to 7:00/mi at its midpoint (0.90);
#     0.20 and 0.65 are its two ends; 0.0 is no adjustment.
#   * N: DERIVED-AND-FROZEN unit normalization, NOT CHOSEN AND NOT SWEPT.
#     With f(v) = v^-beta * vgrf(v)^n
#     unnormalized (v in m/s), mech(d, v) = d * f(v) / N, and N is set so
#     that total mile-equivalents equal total executed miles over the
#     reference cohort, mileage-weighted:
#         N = sum_i(d_i * f(v_i)) / sum_i(d_i)
#     Provenance: reference cohort 500 runners, profile indices
#     1,000,000-1,000,499 (the harness profiles and policy,
#     tools/sufficiency_test.py); executed runs only (running type, status
#     full or partial), executed distance, prescribed-zone speed at profile
#     VDOT; 43,011 sessions, 254,256.34 mi. Derived by
#     tools/derive_1c_norm.py.
#     N depends on beta, so each beta sweep point carries its own frozen N,
#     and stress_per_mile refuses a beta without one. A change of reference
#     cohort, harness policy, zone paces or beta requires re-deriving N and
#     saying so. If mechanical load is ever made to read a REALIZED speed
#     rather than the zone speed, N becomes circular and must be re-derived.
#   * v_ref: DERIVED, REPORTED, NOT READ BY THE COMPUTATION. It is the speed
#     in the clamped-vGRF range at which f(v_ref) = N, i.e. where one mile is
#     one mile-equivalent. At the primary beta = 0.42 the frozen N is
#     120.60730511343844 and v_ref is 2.4387452018313915 m/s (11:00/mi).
#     Each beta sweep point has its own
#     derived root, in MECHANICAL_REFERENCE_SPEED_MPS_BY_BETA.
#     PROVENANCE: the reference cohort is 500 runners at profile
#     indices 1,000,000-1,000,499, built by tools/sufficiency_test._profile
#     and played by its simulate_runner under the HARNESS POLICY (one
#     hash-picked activity type per week from the active pool, applied to
#     every active day). N and v_ref depend on that policy's zone mix, not
#     only on the cohort. RE-DERIVE N (tools/derive_1c_norm.py) on any change
#     to the reference cohort, the harness policy, the zone paces
#     (training_load.session_pace_min_per_mile), the vGRF line, n or beta.
#   * Non-monotone below the clamp (only when the stress path is on): below
#     1.5 m/s vGRF is constant while v^-beta keeps rising, so a slower mile
#     would cost MORE per mile. A second root of f = N lies there (0.60 m/s
#     at beta = 0.42). No profile in the reference cohort or the study range
#     can be prescribed a run that slow; a test asserts it, so a cohort that
#     enters the region fails loudly.
MECHANICAL_VGRF_SPEEDS_MPS = (1.5, 6.0)
MECHANICAL_VGRF_BW = (2.0, 2.9)
MECHANICAL_STRESS_EXPONENT = 6.6
MECHANICAL_CYCLES_SPEED_EXPONENT = 0.42
MECHANICAL_CYCLES_SPEED_EXPONENT_SWEEP = (0.0, 0.20, 0.42, 0.65)
MECHANICAL_UNIT_NORMALIZATION_BY_BETA = {      # DERIVED, frozen; see above
    0.0: 175.80147465163898,
    0.20: 146.82678304076381,
    0.42: 120.60730511343844,
    0.65: 98.34248651488525,
}
MECHANICAL_REFERENCE_SPEED_MPS_BY_BETA = {     # DERIVED roots of f(v) = N; reported only
    0.0: 2.4427110280947906,
    0.20: 2.43987170204377,
    0.42: 2.4387452018313915,
    0.65: 2.4415873267136474,
}
# DERIVED at the primary beta (0.42), N = 120.60730511343844; reported only.
MECHANICAL_REFERENCE_SPEED_MPS = MECHANICAL_REFERENCE_SPEED_MPS_BY_BETA[0.42]

# ===========================================================================
# Strength: economy channel
# ===========================================================================

# Chronic economy improvement, fraction of O2 cost, drawn per runner and
# clamped to this band after speed scaling. Blagrove, Howatson & Hayes,
# Sports Med 2018;48(5):1117-1149: 2-8% against running-only controls.
STRENGTH_ECONOMY_GAIN_RANGE = (0.02, 0.08)

# CHOSEN. Weekly frequency is the mean over a trailing window; credit rises
# linearly to full at the saturation frequency and is flat beyond (evidence
# spans 1-4 sessions/week with duration not a moderator, Llanos-Lagos et al.
# 2024 x2). Four weeks makes credit accrue with sustained frequency (the
# intent) and is blind to cumulative weeks beyond the window.
STRENGTH_SATURATION_SESSIONS = 2.0
STRENGTH_FREQUENCY_WINDOW_D = 28.0
STRENGTH_FREQUENCY_WINDOW_D_SWEEP = (7.0, 14.0, 28.0)

# Speed scaling: high-load's economy benefit increases with running speed
# (p = 0.027; Llanos-Lagos et al. 2024, economy paper). Direction
# and p only. Pivot 12 km/h is a quoted plyometric cut, used as a
# reference point. NO SOURCE for the slope.
STRENGTH_SPEED_REFERENCE_KMH = 12.0
STRENGTH_SPEED_SLOPE_PER_KMH = 0.05

# Acute economy cost, short horizon. Palmer & Sleivert, J Sci Med Sport
# 2001;4(4):447-459, n = 9: +2.6% at 1 h, +1.6% at 8 h, NS at 24 h. CHOSEN
# shape: exponential through the two published means.
_PALMER_1H, _PALMER_8H = 0.026, 0.016
STRENGTH_ECONOMY_COST_TAU_H = 7.0 / math.log(_PALMER_1H / _PALMER_8H)    # CHOSEN, ~14.4 h
STRENGTH_ECONOMY_COST_AMPLITUDE = _PALMER_1H * math.exp(1.0 / STRENGTH_ECONOMY_COST_TAU_H)

# Acute neuromuscular cost, long horizon: peak torque impaired from
# immediately through 48 h (p = 0.003; de Carvalho e Silva et al., Sports Med
# Open 2022;8:105). Its effect sizes are unusable, so
# amplitude 1.0 in relative units: NO SOURCE for any magnitude. CHOSEN
# shape: exponential, 24 h.
STRENGTH_NEUROMUSCULAR_AMPLITUDE = 1.0
STRENGTH_NEUROMUSCULAR_TAU_H = 24.0

# CHOSEN. Weight of the neuromuscular penalty in the composite fatigue term:
# an unhabituated session, immediately after, counts as this fraction of
# baseline VO2max lost to fatigue. Set at the order of Palmer's acute
# economy cost; NO SOURCE for the equivalence itself.
NEUROMUSCULAR_FATIGUE_WEIGHT = 0.02
NEUROMUSCULAR_FATIGUE_WEIGHT_SWEEP = (0.01, 0.02, 0.05)

# Habituation. Direction: Yu et al., Front Physiol 2026;17:1815013
# (repeated-bout protection on damage markers; transfer to running is an
# inference); protection is smallest at 2-3 week inter-bout intervals, so it
# washes out. Effective count = sum over prior sessions of
# exp(-elapsed / decay). CHOSEN shape and decay:
#     h(n_eff) = floor + (1 - floor) * exp(-n_eff / scale),  h(0) = 1.
STRENGTH_HABITUATION_FLOOR = 0.3
STRENGTH_HABITUATION_SCALE_SESSIONS = 2.0
STRENGTH_HABITUATION_DECAY_D = 7.0
STRENGTH_HABITUATION_DECAY_D_SWEEP = (3.5, 7.0, 14.0)

# Injury hazard multiplier while strength training. Lauersen, Bertelsen &
# Andersen, BJSM 2014;48:871-877: all injuries RR 0.315 (95% CI 0.207-0.480).
# No dose-response analysis exists. CHOSEN application: a step, on whenever
# a strength session falls in this trailing window.
STRENGTH_HAZARD_RR = 0.315
STRENGTH_HAZARD_WINDOW_D = 7.0

# Strength's aerobic fraction f of running's dose per session-RPE unit.
# Each executed strength session carries f x goal RPE x executed minutes on the low channel. Default 0: a
# strength session carries no aerobic dose. The declared sweep values, CHOSEN before any run, are 0.3 and 0.6: side
# runs only, never a family member (both worlds at C = 350). Set only through the settings override
# (src/simulation/settings_override.py) and read when a PhysiologyCohort or a
# SimulatedPhysiology is constructed (runner_physiology), as HERITAGE_GAIN_SCALE and VOLUME_ECONOMY_HISTORY_RATIO are.
STRENGTH_AEROBIC_FRACTION = 0.0
STRENGTH_AEROBIC_FRACTION_SWEEP = (0.0, 0.3, 0.6)    # the default and the two side-run values

# ===========================================================================
# Cross-training
# ===========================================================================

# Bushman et al., MSSE 1997;29(5):694-699: full substitution for about four
# weeks preserves performance. Beyond this the ground truth is extrapolating.
CROSS_TRAINING_WARRANT_D = 28.0

# Trailing window for the running-volume and mechanical-load sums, days.
RUNNING_WINDOW_D = 7.0

# ===========================================================================
# Running volume: economy channel
# ===========================================================================

# CHOSEN, swept. No external anchor: a literature search found
# no qualifying study, and the bar is structural -- volume is not separable
# from survivorship, since every published estimate is conditioned on
# non-injury while this population includes the dropouts. The ceiling is
# justified on MEASUREMENT RESOLUTION, not on an envelope: the smallest
# worthwhile change and the typical measurement error in running economy are
# the same figure, about 2.4%, and over the cohort's measured median K change
# of 28.5 km/week this range maps to a block economy change of
# 0 to 5.70%, central 2.85%. The program has NO sourced total-change
# envelope.
VOLUME_ECONOMY_SLOPE = 0.0010              # fractional economy per (km/week)
# The grid's rule: five even points from 0 to a top of 2.375 x 0.024 / the smaller measured span, rounded up at the
# fourth significant digit. The spans on the frozen generator are 6.065465186807096 km/week (turnover, the smaller)
# and 7.979300598900579 (monotone); the top before rounding is 0.009397465527290448. The main slope, 0.0010, is not a
# grid point. The sweep is unwired: read by no src/ code and run in no arm.
VOLUME_ECONOMY_SLOPE_SWEEP = (0.0, 0.0023495, 0.004699, 0.0070485, 0.009398)

# The training-history term: the slope a runner meets is VOLUME_ECONOMY_SLOPE x m(h), with
#     m(h) = 1 + (rho - 1) x (1 - min(h, F) / F),   F = daniels.FULL_TRAINING_YEARS,
# h the profile's training_age_years as stored, read at intake and fixed at tracker construction (fork() carries it);
# it reads no plan and consumes no draw. rho is the slope at zero training age over the slope at full training
# status: CHOSEN (the size is unsourced; the direction, beginners gain more per added km, is sourced: Moore 2016).
# Runners at F or more years keep the slope at every rho, and the cohort mean is not held. Symmetric, like the
# channel: a beginner also loses more per km below baseline. At rho = 1, m is 1.0 exactly and every state is as it
# is without the term, bit for bit. A tracker with no training age gets m = 1.0 (compute_state,
# compute_trajectory). rho is threaded as C is: PhysiologyCohort -> SimulatedPhysiology.for_profile ->
# PhysiologyTracker, its default this constant read at construction.
# The grid: five even points from 1 to the top at which the floor runner's (h = 0.5) extra block economy change, at
# the slope grid's center on the turnover span, is 2.375 x the 2.4% smallest worthwhile change, the top rounded up
# at the fourth significant digit (the slope's own convention). The main runs use the center. Declared:
# per limb and per direction the effect is unknown unless traced; the cohort's total economy response rises with rho.
# The sweep is unwired.
# Joint (slope, rho) points where an economy factor <= 0 is reachable on the cap's plan, fully executed, are
# published as removed: six of 25. Executed running can exceed the cap (overruns, adherence_model.run_day); the nine
# further points under that larger bound are kept, and PhysiologyTracker.state_at raises
# EconomyFactorNotPositiveError the moment an economy factor <= 0 is reached. A sweep point at which it occurs, for
# any runner in any arm or driver, is infeasible at run time for every plan-maker, with no estimand value read from
# it.
VOLUME_ECONOMY_HISTORY_RATIO = 2.1115
VOLUME_ECONOMY_HISTORY_RATIO_SWEEP = (1.0, 1.55575, 2.1115, 2.66725, 3.223)


def volume_economy_history_multiplier(training_age_years: Optional[float],
                                      ratio: Optional[float] = None) -> float:
    """
    m(h) = 1 + (rho - 1) x (1 - min(h, F) / F), F = FULL_TRAINING_YEARS. ``ratio`` is rho, default
    VOLUME_ECONOMY_HISTORY_RATIO read at the call. 1.0 with no training age, and 1.0 exactly at rho = 1 or h >= F.
    """
    rho = VOLUME_ECONOMY_HISTORY_RATIO if ratio is None else ratio
    if not (math.isfinite(rho) and rho > 0.0):
        raise ValueError(f"the history ratio rho must be finite and positive, not {rho!r}")
    if training_age_years is None:
        return 1.0
    g = 1.0 - min(max(float(training_age_years), 0.0), FULL_TRAINING_YEARS) / FULL_TRAINING_YEARS
    return 1.0 + (float(rho) - 1.0) * g


class EconomyFactorNotPositiveError(RuntimeError):
    """
    Raised by ``PhysiologyTracker.state_at`` the moment an
    economy factor <= 0 is reached, in place of returning it: a factor <= 0 means a runner would need zero or
    negative effort to run (``performance = capacity / economy_factor``). It is reachable only at sweep points
    beyond the main settings (the economy slope's upper grid points, under over-execution). A
    sweep point at which it occurs, for any runner in any arm or driver, is reported as infeasible at run
    time for every plan-maker, with no estimand value read from it. The only handlers in src/
    that reach it are the replicate matrix's (replicate_matrix.py, around arm.prepare() and arm.simulate()):
    they record the training or run as FAILED with its traceback, write no run output, and do not retry it (a
    retry is for a transient OSError only).
    """

# K, the running volume the slope reads, km/week. A DECLARED CONVENTION,
# alternatives enumerated, the choice grounded on no verdict:
#   PRIMARY "trailing_28d": REALIZED running distance dated in
#     [t - STRENGTH_FREQUENCY_WINDOW_D, t), x 7 / STRENGTH_FREQUENCY_WINDOW_D:
#     the sessions a morning read at t has seen, so 28 run days, as the fill
#     counts 28 days before the block. The same for "trailing_7d".
#     The strength economy channel's own window for crediting a slow economy
#     adaptation; no new constant; a 7-day window would make a slow adaptation
#     track weekly fluctuation (a timescale error, not a calibration choice).
#   SENSITIVITY, reported beside it and never chosen between:
#     "trailing_7d", the same over RUNNING_WINDOW_D; "block_to_date", all
#     running distance since the block start, x 7 / max(t, 1 day).
#     (With a reference volume its span is floored at
#     STRENGTH_FREQUENCY_WINDOW_D; see the pre-block fill note below.)
#   NOT AN OPTION: Tanda's 8-week window (Tanda is withdrawn as a calibration
#     target; its window would import the withdrawn anchor's convention).
# Running only: cross-training and strength carry no running distance.
# The gain reads the CHANGE, VOLUME_ECONOMY_SLOPE * (K - K_baseline), with
# K_baseline the profile's baseline weekly volume; applied once to the
# window's net change; multiplicative on economy_factor.
# Symmetric (a fall below baseline worsens economy) and UNCLAMPED, both
# declared: the program has no sourced total-change envelope to clamp to.
# (The gain reads K_eff, the slow fade, VOLUME_ECONOMY_FADE_CONVENTION below.
# It is still unclamped, and K_eff below the baseline still worsens economy,
# but a fall in K reaches it only at the runner's tau_fitness_d. The symmetric
# form is the declared variant.)
# Every convention counts the
# sessions the tracker has seen and, before the block start, the runner's own
# baseline volume. The part of a convention's span that lies before day 0 is
# filled at K_baseline's daily rate, so K = K_baseline and the gain is 0.0 at
# the block start: a runner no longer begins the block with an economy
# penalty for not yet having trained. The span is the window for the two
# trailing conventions. For block_to_date, when a reference volume exists,
# it is max(t, STRENGTH_FREQUENCY_WINDOW_D), floored at the primary window.
# Before day 28 block_to_date then reads as trailing_28d does under this fill:
# equal algebraically, since nothing dated at or after day 0 is pruned from the
# trailing window before day 28, and in floating point up to summation
# order. From day 28 the span is t, the fill is 0.0 and the value is the
# plain block mean. Without a
# reference volume its span is max(t, 1 day).
# No fill without a reference volume. Identical in both
# worlds: this channel is outside the dose-response component the world
# switches.
# The STRENGTH channel is not filled, and its empty start is not a defect:
# it credits a gain from the strength sessions in its
# window, so a runner with none yet has no gain, which is coherent. Do not
# "fix" it by analogy with the volume fill.
VOLUME_ECONOMY_K_CONVENTION = "trailing_28d"
VOLUME_ECONOMY_K_CONVENTIONS = ("trailing_28d", "trailing_7d", "block_to_date")

# The slow fade. The asymmetric form is the primary one.
# The economy term reads K_eff (PhysiologyTracker.economy_k), not K: "K_eff
# rises with K at once and falls toward the current K with the runner's own `tau_fitness_d`". On the daily grid of
# morning reads n = 0, 1, 2, ... (runner_physiology.day_index), K_eff(0) = K(0) and
#     K_eff(n) = K(n) + max(0, K_eff(n - 1) - K(n)) x exp(-1 / tau_fitness_d).
# A read at t off the grid,
# or after the day's own sessions, is K(t) + max(0, K_eff(floor t) - K(t)) x exp(-(t - floor t) / tau_fitness_d).
# K_eff is a function of the executed running the tracker holds and of the read day, never of which reads were made
# or of any plan. B (K_baseline), the window and its fill, the slope and its sweep are unchanged.
# THE TIMESCALE, A DECLARED CONVENTION, with its alternatives, the choice
# grounded on no verdict:
#   "tau_fitness_d" (CHOSEN): the runner's own fitness time constant (mean 42.5 d, range 13-65; its prior is
#     swimming- and cycling-derived, not a running prior, as its comment above says, declared). No new constant.
#   "trailing_window": the K window's own timescale, no fade, so K_eff = K. The
#     symmetric form, now the DECLARED VARIANT; like the slope's sweep, no study run reads it.
#   NOT BUILT, and refused here: a lag on the rise too (not chosen: the open question is only the fall).
# Adverse implications, declared: a down-week or a missed stretch costs economy only
# slowly, so an arm whose plans under-dose for weeks pays later than under the
# symmetric form; an arm that tapers deeper pays less
# in economy than under it.
VOLUME_ECONOMY_FADE_CONVENTION = "tau_fitness_d"
VOLUME_ECONOMY_FADE_CONVENTIONS = ("tau_fitness_d", "trailing_window")
KM_PER_MILE = 1.609344

STREAM_NAME = "talaria:ground-truth-physiology"


# ===========================================================================
# Inputs
# ===========================================================================

class SessionKind(str, Enum):
    """What kind of executed session an entry is."""

    RUN = "run"
    CROSS_TRAIN = "cross_train"
    STRENGTH = "strength"


@dataclass(frozen=True)
class ExecutedSession:
    """
    One executed session.

    ``day`` is elapsed days since the block start and may be fractional.
    ``low_load`` and ``high_load`` are the aerobic dose on each channel, AU.
    ``distance_mi`` is the running distance and is nonzero only for runs.
    ``speed_mps`` is the run's speed: required, positive, for every run (the
    mechanical load reads it), and absent for every non-run.
    Rest is not an entry: a rest day is the absence of one.
    """

    day: float
    kind: SessionKind
    low_load: float = 0.0
    high_load: float = 0.0
    distance_mi: float = 0.0
    speed_mps: Optional[float] = None   # required for a run, absent otherwise

    def __post_init__(self) -> None:
        if self.low_load < 0.0 or self.high_load < 0.0 or self.distance_mi < 0.0:
            raise ValueError("loads and distance must be non-negative")
        if self.kind is SessionKind.RUN:
            if self.speed_mps is None or not self.speed_mps > 0.0:
                raise ValueError("a run must carry a positive speed")
        elif self.speed_mps is not None:
            raise ValueError("a speed is a property of a run only")
        # A strength session's low load is f x goal RPE x executed minutes, 0 at f's
        # default.
        if self.kind is SessionKind.STRENGTH and (self.high_load or self.distance_mi):
            raise ValueError("a strength session carries no high-channel dose and no running distance")
        if self.kind is SessionKind.CROSS_TRAIN and self.distance_mi:
            raise ValueError("cross-training carries no running-specific mechanical exposure")

    @classmethod
    def run(cls, day: float, load: float, goal_rpe: float, distance_mi: float,
            speed_mps: float) -> "ExecutedSession":
        """A run whose whole load sits on the channel its goal RPE assigns."""
        high = is_high_intensity(goal_rpe)
        return cls(day, SessionKind.RUN, 0.0 if high else load, load if high else 0.0,
                   distance_mi, speed_mps)

    @classmethod
    def cross_train(cls, day: float, load: float, goal_rpe: float = 3.0) -> "ExecutedSession":
        """Cross-training: aerobic dose at parity, nothing else."""
        high = is_high_intensity(goal_rpe)
        return cls(day, SessionKind.CROSS_TRAIN, 0.0 if high else load, load if high else 0.0)

    @classmethod
    def strength(cls, day: float) -> "ExecutedSession":
        """One high-load strength session (plyometric is not a separate action)."""
        return cls(day, SessionKind.STRENGTH)

    @property
    def mechanical_load(self) -> float:
        """Running-specific mechanical load, mile-equivalents; zero for non-runs."""
        if self.kind is not SessionKind.RUN:
            return 0.0
        return mechanical_load(self.distance_mi, self.speed_mps)


@dataclass(frozen=True)
class RunnerPhysiology:
    """One runner's drawn physiological parameters."""

    tau_fitness_d: float
    tau_fatigue_d: float
    heritage_gain_ml: float
    responsiveness: float               # r, (mL/kg/min) per AU at V_REF
    fatigue_gain_k3: float              # (mL/kg/min) per AU^2
    fatigue_sensitivity: float
    intensity_tolerance: float
    strength_economy_gain: float
    noise_cv: float
    baseline_vo2max_ml_kg_min: float
    tau_rise_d: float = TAU_RISE_D
    fatigue_gain_tau_d: float = FATIGUE_GAIN_TAU_D

    def __post_init__(self) -> None:
        if not self.tau_fitness_d > self.tau_rise_d > 0.0:
            raise ValueError("need tau_fitness > tau_rise > 0 for a delayed fitness rise")
        if not self.tau_fitness_d >= self.tau_fatigue_d > 0.0:
            raise ValueError("need tau_fitness >= tau_fatigue > 0 (declared truncation)")
        if min(self.responsiveness, self.fatigue_gain_k3) < 0.0:
            raise ValueError("gains must be non-negative")
        if min(self.fatigue_sensitivity, self.intensity_tolerance) <= 0.0:
            raise ValueError("responsiveness traits must be positive")
        if self.baseline_vo2max_ml_kg_min <= 0.0 or self.fatigue_gain_tau_d <= 0.0:
            raise ValueError("baseline VO2max and tau3 must be positive")

    @property
    def fitness_gain_k1(self) -> float:
        """Per-AU fitness amplitude.

        DIMINISHING_RETURNS_EXPONENT = 0.0
        makes the (V_REF / V) factor identically 1, so this property
        returns ``responsiveness`` exactly and w* reads no baseline VO2max:
        there are no diminishing returns on baseline at the adopted value.

        The constant and the factor are KEPT, not deleted, so the exponent
        remains sweepable. The invariance and the machinery are both
        asserted in tests/test_ground_truth_physiology.py.
        """
        return self.responsiveness * (HERITAGE_REFERENCE_BASELINE_ML_KG_MIN
                                      / self.baseline_vo2max_ml_kg_min) ** DIMINISHING_RETURNS_EXPONENT


@dataclass(frozen=True)
class PhysiologicalState:
    """
    A runner's true state at ``t_day``.

    The response function reads ``fatigue_term``, ``economy_factor``
    and ``hazard_multiplier``. ``performance`` goes to the outcome map, never
    to the behavior model. Readiness is retired as a field.
    """

    t_day: float
    fitness_low: float                  # mL/kg/min
    fitness_high: float                 # mL/kg/min
    fatigue_low: float                  # mL/kg/min, metabolic
    fatigue_high: float                 # mL/kg/min, metabolic
    neuromuscular_cost: float           # relative units
    fatigue_term: float                 # dimensionless composite (read by the response function)
    economy_gain: float
    economy_acute_cost: float
    economy_factor: float               # read by the response function
    habituation_count: float
    strength_frequency_per_week: float
    hazard_multiplier: float            # read by the response function
    running_mi_7d: float
    mechanical_load_7d: float
    performance: float                  # outcome map only
    cross_training_beyond_warrant: bool
    running_km_per_week: float = 0.0    # K under VOLUME_ECONOMY_K_CONVENTION
    volume_economy_gain: float = 0.0    # VOLUME_ECONOMY_SLOPE * (K - K_baseline); K_eff - K_baseline (economy_k)

    @property
    def fitness(self) -> float:
        """Fitness gain since block start, both channels, mL/kg/min."""
        return self.fitness_low + self.fitness_high

    @property
    def fatigue_metabolic(self) -> float:
        """Metabolic fatigue, both channels, mL/kg/min."""
        return self.fatigue_low + self.fatigue_high


# ===========================================================================
# Kernels and per-session terms
# ===========================================================================

def fitness_kernel(dt_d: np.ndarray, tau_fitness_d: float, tau_rise_d: float) -> np.ndarray:
    """Calvert's impulse response: exp(-t/tau_f) - exp(-t/tau_rise), zero at t = 0."""
    dt = np.asarray(dt_d, dtype=float)
    pos = np.maximum(dt, 0.0)
    return np.where(dt >= 0.0, np.exp(-pos / tau_fitness_d) - np.exp(-pos / tau_rise_d), 0.0)


def mechanical_load(distance_mi: float, speed_mps: Optional[float] = None) -> float:
    """
    Mechanical load of a run, mile-equivalents. With MECHANICAL_LOAD_ON_STRESS
    off (the default, the live form): linear, then a quadratic excess in
    distance, and the speed is ignored. With it on (the dormant
    path): the stress form, which needs a speed.
    """
    if MECHANICAL_LOAD_ON_STRESS:
        if speed_mps is None:
            raise ValueError("the stress-based mechanical load needs the run's speed")
        return stress_mechanical_load(distance_mi, speed_mps)
    excess = max(0.0, distance_mi - MECHANICAL_BEND_MI)
    return distance_mi + MECHANICAL_EXCESS_PER_MI2 * excess * excess


def peak_vgrf_bw(speed_mps: float) -> float:
    """Peak vertical GRF, body weights: Nilsson & Thorstensson's range, clamped."""
    (v0, v1), (f0, f1) = MECHANICAL_VGRF_SPEEDS_MPS, MECHANICAL_VGRF_BW
    v = min(max(speed_mps, v0), v1)
    return f0 + (f1 - f0) * (v - v0) / (v1 - v0)


def unnormalized_stress_per_mile(speed_mps: float) -> float:
    """f(v) = v^-beta * vgrf(v)^n, before the unit normalization (v in m/s)."""
    return (speed_mps ** -MECHANICAL_CYCLES_SPEED_EXPONENT
            * peak_vgrf_bw(speed_mps) ** MECHANICAL_STRESS_EXPONENT)


def stress_per_mile(speed_mps: float) -> float:
    """Mile-equivalents per mile at a speed: f(v) / N, N the frozen normalization for beta."""
    beta = MECHANICAL_CYCLES_SPEED_EXPONENT
    if beta not in MECHANICAL_UNIT_NORMALIZATION_BY_BETA:
        raise KeyError(f"no frozen mechanical normalization for beta = {beta!r}: "
                       "re-derive N (tools/derive_1c_norm.py) before using it")
    return unnormalized_stress_per_mile(speed_mps) / MECHANICAL_UNIT_NORMALIZATION_BY_BETA[beta]


def stress_mechanical_load(distance_mi: float, speed_mps: float) -> float:
    """The stress form, DORMANT: linear in distance, superlinear in per-cycle stress."""
    if speed_mps <= 0.0:
        raise ValueError("speed must be positive")
    return distance_mi * stress_per_mile(speed_mps)


def strength_habituation(effective_count: float) -> float:
    """Multiplier on a strength session's acute cost after an effective prior count."""
    floor = STRENGTH_HABITUATION_FLOOR
    return floor + (1.0 - floor) * math.exp(-effective_count / STRENGTH_HABITUATION_SCALE_SESSIONS)


def strength_economy_credit(params: RunnerPhysiology, speed_kmh: float) -> float:
    """
    Full-saturation economy credit at a running speed: the runner's drawn
    magnitude, speed-scaled, clamped to Blagrove's 2-8%.
    """
    lo, hi = STRENGTH_ECONOMY_GAIN_RANGE
    scale = 1.0 + STRENGTH_SPEED_SLOPE_PER_KMH * (speed_kmh - STRENGTH_SPEED_REFERENCE_KMH)
    return min(hi, max(lo, params.strength_economy_gain * scale))


def tolerance_factors(params: RunnerPhysiology) -> Tuple[float, float]:
    """(fitness, fatigue) conversion multipliers on the high channel's load."""
    s = INTENSITY_TOLERANCE_FITNESS_SHARE
    t = params.intensity_tolerance
    return t ** s, t ** -(1.0 - s)


# ===========================================================================
# Busso's steady-state optimum
# ===========================================================================

def lag_sums(tau_fitness_d: float, tau_rise_d: float, tau_fatigue_d: float,
             tau3_d: float) -> Tuple[float, float, float]:
    """
    Steady-state sums for a load repeated once a day, read just before the
    next session: lags 1, 2, ... for the stores (Busso Eq. 4) and lags
    0, 1, ... for the fatigue gain (Busso Eq. 5).
    """
    s1 = 1.0 / math.expm1(1.0 / tau_fitness_d) - 1.0 / math.expm1(1.0 / tau_rise_d)
    s2 = 1.0 / math.expm1(1.0 / tau_fatigue_d)
    s3 = 1.0 / (1.0 - math.exp(-1.0 / tau3_d))
    return s1, s2, s3


def steady_state_optimum_au_per_day(params: RunnerPhysiology) -> float:
    """
    Busso's daily optimum for a constant low-channel load: fixed per runner.

    With load w repeated daily, steady-state fitness is k1*S1*w, the fatigue
    gain is k3*S3*w and the fatigue is k3*S3*w * S2*w, so fitness minus
    fatigue is k1*S1*w - k3*S2*S3*w^2, maximal at w* = k1*S1 / (2*k3*S2*S3).
    """
    if params.fatigue_gain_k3 == 0.0:
        return math.inf
    s1, s2, s3 = lag_sums(params.tau_fitness_d, params.tau_rise_d,
                          params.tau_fatigue_d, params.fatigue_gain_tau_d)
    return params.fitness_gain_k1 * s1 / (2.0 * params.fatigue_gain_k3 * s2 * s3)


# ===========================================================================
# Per-runner draw
# ===========================================================================

def _truncated_normal(rng: np.random.Generator, mean: float, sd: float,
                      bounds: Tuple[float, float]) -> float:
    lo, hi = bounds
    while True:
        x = float(rng.normal(mean, sd))
        if lo <= x <= hi:
            return x


def _truncated_normal_inverse_cdf(rng: np.random.Generator, mean: float, sd: float,
                                  bounds: Tuple[float, float]) -> float:
    """
    The same truncated normal as
    ``_truncated_normal``, drawn by inverse CDF. It consumes exactly ONE uniform from the stream, whatever the
    bounds, so changing a bound changes the draw's value and nothing else on the stream. ``_truncated_normal`` is a
    rejection sampler: its draw count depends on the bounds, so a swept floor shifted every later draw of the
    runners it re-drew (97 of 3,000 at floor 50, 126 at floor 150).

        u = rng.random();  x = mean + sd * ndtri(ndtr(a) + u * (ndtr(b) - ndtr(a))),
        a = (lo - mean) / sd,  b = (hi - mean) / sd.

    The result is clipped to [lo, hi]: the inverse CDF can land a few ulp outside at u at either end, and the draw's
    contract is that it lies in the bounds. The clip moves a value by rounding error only.
    """
    lo, hi = bounds
    a = (lo - mean) / sd
    b = (hi - mean) / sd
    fa = float(ndtr(a))
    fb = float(ndtr(b))
    u = float(rng.random())
    x = mean + sd * float(ndtri(fa + u * (fb - fa)))
    return min(max(x, lo), hi)


def _lognormal_mean_cv(rng: np.random.Generator, mean: float, cv: float) -> float:
    sigma2 = math.log1p(cv * cv)
    return float(rng.lognormal(math.log(mean) - 0.5 * sigma2, math.sqrt(sigma2)))


def heritage_reference_protocol() -> List[ExecutedSession]:
    """The reference protocol on which a runner's HERITAGE gain is realized."""
    sessions: List[ExecutedSession] = []
    m0, m1 = HERITAGE_PROTOCOL_MINUTES
    r0, r1 = HERITAGE_PROTOCOL_RPE
    for week in range(HERITAGE_PROTOCOL_WEEKS):
        frac = min(week / float(HERITAGE_PROTOCOL_RAMP_WEEKS - 1), 1.0)
        minutes, rpe = m0 + frac * (m1 - m0), r0 + frac * (r1 - r0)
        for offset in HERITAGE_PROTOCOL_DAYS_IN_WEEK:
            sessions.append(ExecutedSession.cross_train(7.0 * week + offset, rpe * minutes, rpe))
    return sessions


def calibrate_responsiveness(heritage_gain_ml: float, tau_fitness_d: float,
                             tau_rise_d: float = TAU_RISE_D) -> float:
    """
    The responsiveness r at which a runner with these time constants, at the
    reference relative baseline, realizes ``heritage_gain_ml`` (converted to
    mL/kg/min) on the reference protocol by the end of week 20. Fitness is
    linear in dose, so this is closed-form.
    """
    protocol = heritage_reference_protocol()
    end = 7.0 * HERITAGE_PROTOCOL_WEEKS
    days = np.array([s.day for s in protocol])
    loads = np.array([s.low_load for s in protocol])
    dose = float(np.sum(loads * fitness_kernel(end - days, tau_fitness_d, tau_rise_d)))
    return (heritage_gain_ml / HERITAGE_REFERENCE_MASS_KG) / dose


def central_fatigue_gain_k3(central_optimum_au_per_day: float = CENTRAL_OPTIMUM_AU_PER_DAY,
                            tau3_d: float = FATIGUE_GAIN_TAU_D,
                            tau_fatigue_d: float = TAU_FATIGUE_MEAN_D,
                            heritage_gain_scale: Optional[float] = None) -> float:
    """
    The central k3: solved so that a runner at every declared center, at the
    reference relative baseline (so k1 = r), has w* at the central optimum.

    ``tau_fatigue_d`` is the runner's
    own fatigue time constant, so that k3 * S2 carries the sourced dispersion
    and nothing else; tau_fatigue keeps governing the TIMING of fatigue decay
    through the kernel but no longer the amplitude. The default, the mean,
    keeps the central runner where it was. Only the tau_fatigue argument is
    per-runner: S1 stays at TAU_FITNESS_MEAN_D, since per-runner S1 already
    enters w* directly and is not part of the amplitude.

    The central r follows the swept mean,
    HERITAGE_GAIN_MEAN_ML x k, so w* and Rs are invariant across k. At k = 1 it is the mean itself (x 1.0).
    """
    k = _heritage_gain_scale(heritage_gain_scale)
    r = calibrate_responsiveness(HERITAGE_GAIN_MEAN_ML * k, TAU_FITNESS_MEAN_D)
    s1, s2, s3 = lag_sums(TAU_FITNESS_MEAN_D, TAU_RISE_D, tau_fatigue_d, tau3_d)
    return r * s1 / (2.0 * central_optimum_au_per_day * s2 * s3)


def physiology_rng(runner_key: str, seed: int) -> np.random.Generator:
    """
    A generator on the physiology's own hash stream, so drawing physiology
    shifts no behavioral or wearable draw and vice versa.
    """
    digest = hashlib.sha256(f"{STREAM_NAME}|{seed}|{runner_key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def draw_runner_physiology(
    rng: np.random.Generator,
    baseline_vo2max_ml_kg_min: float,
    central_optimum_au_per_day: float = CENTRAL_OPTIMUM_AU_PER_DAY,
    tau3_d: float = FATIGUE_GAIN_TAU_D,
    heritage_gain_scale: Optional[float] = None,
) -> RunnerPhysiology:
    """
    Draw one runner's physiological parameters. Time constants are drawn
    independently (no correlated pairs: Hellard's 0.99 is within-fit
    collinearity) and the pair is resampled on tau_fatigue > tau_fitness.

    ``baseline_vo2max_ml_kg_min`` is the runner's relative VO2max before the
    block; a profile quantity, not a physiology draw.

    ``heritage_gain_scale`` is k: the
    HERITAGE draw is scaled by k after it is accepted, so the bounds scale with it and no draw is added or removed;
    k3 follows. Default HERITAGE_GAIN_SCALE, read at the call.
    """
    k = _heritage_gain_scale(heritage_gain_scale)
    while True:
        tau_f = _truncated_normal(rng, TAU_FITNESS_MEAN_D, TAU_FITNESS_SD_D, TAU_FITNESS_RANGE_D)
        tau_g = _truncated_normal(rng, TAU_FATIGUE_MEAN_D, TAU_FATIGUE_SD_D, TAU_FATIGUE_RANGE_D)
        if tau_g <= tau_f:
            break
    heritage = k * _truncated_normal_inverse_cdf(rng, HERITAGE_GAIN_MEAN_ML, HERITAGE_GAIN_SD_ML,
                                                 (HERITAGE_GAIN_FLOOR_ML, HERITAGE_GAIN_MAX_ML))
    k3 = central_fatigue_gain_k3(central_optimum_au_per_day, tau3_d,
                                 tau_fatigue_d=tau_g, heritage_gain_scale=k) * \
        _lognormal_mean_cv(rng, 1.0, FATIGUE_GAIN_CV)
    return RunnerPhysiology(
        tau_fitness_d=tau_f,
        tau_fatigue_d=tau_g,
        heritage_gain_ml=heritage,
        responsiveness=calibrate_responsiveness(heritage, tau_f),
        fatigue_gain_k3=k3,
        fatigue_sensitivity=_lognormal_mean_cv(rng, 1.0, FATIGUE_SENSITIVITY_CV),
        intensity_tolerance=_lognormal_mean_cv(rng, 1.0, INTENSITY_TOLERANCE_CV),
        strength_economy_gain=float(rng.uniform(*STRENGTH_ECONOMY_GAIN_RANGE)),
        noise_cv=float(rng.uniform(*PERFORMANCE_NOISE_CV_RANGE)),
        baseline_vo2max_ml_kg_min=float(baseline_vo2max_ml_kg_min),
        fatigue_gain_tau_d=tau3_d,
    )


def central_physiology(
    baseline_vo2max_ml_kg_min: float = HERITAGE_REFERENCE_BASELINE_ML_KG_MIN,
    heritage_gain_scale: Optional[float] = None,
) -> RunnerPhysiology:
    """The population-central runner: every parameter at its declared center.

    The HERITAGE center is the swept mean, HERITAGE_GAIN_MEAN_ML x k,
    and its k3 follows it.
    """
    k = _heritage_gain_scale(heritage_gain_scale)
    lo, hi = STRENGTH_ECONOMY_GAIN_RANGE
    nlo, nhi = PERFORMANCE_NOISE_CV_RANGE
    return RunnerPhysiology(
        tau_fitness_d=TAU_FITNESS_MEAN_D,
        tau_fatigue_d=TAU_FATIGUE_MEAN_D,
        heritage_gain_ml=HERITAGE_GAIN_MEAN_ML * k,
        responsiveness=calibrate_responsiveness(HERITAGE_GAIN_MEAN_ML * k, TAU_FITNESS_MEAN_D),
        fatigue_gain_k3=central_fatigue_gain_k3(heritage_gain_scale=k),
        fatigue_sensitivity=1.0,
        intensity_tolerance=1.0,
        strength_economy_gain=0.5 * (lo + hi),
        noise_cv=0.5 * (nlo + nhi),
        baseline_vo2max_ml_kg_min=float(baseline_vo2max_ml_kg_min),
    )


# ===========================================================================
# State: the incremental tracker
# ===========================================================================

class PhysiologyTracker:
    """
    One runner's ground-truth state, updated incrementally.

    Every store is a sum of exponentials, so the tracker keeps one
    accumulator per exponential, valid at ``t_last``, and decays them by
    the elapsed time when a session is added or the state is read. Windowed
    sums (strength frequency, hazard step, trailing mileage) are kept as
    deques of dated entries. Sessions must be added in non-decreasing date
    order; the state may be read at any time at or after the last session.
    """

    def __init__(self, params: RunnerPhysiology,
                 strict_capacity_floor: Optional[bool] = None,
                 baseline_weekly_km: Optional[float] = None,
                 world: "DoseResponseWorld | str" = "turnover",
                 training_age_years: Optional[float] = None,
                 volume_economy_history_ratio: Optional[float] = None) -> None:
        self.params = params
        # The history term's multiplier m(h), fixed here from the
        # runner's stored training age and rho (default VOLUME_ECONOMY_HISTORY_RATIO, read now), so a later change to
        # the constant leaves this tracker's states unchanged; fork() copies it. 1.0 with no training age.
        self.training_age_years = training_age_years
        self.volume_economy_slope_multiplier = volume_economy_history_multiplier(
            training_age_years, volume_economy_history_ratio)
        # The dose-response world, fixed at construction. The default is
        # the turnover world, as built; Rs exists in the monotone world only.
        self.world = DoseResponseWorld(world)
        self._gain_saturation: Optional[float] = (
            monotone_gain_saturation(params) if self.world is DoseResponseWorld.MONOTONE else None)
        # VOLUME_ECONOMY_SLOPE's reference volume, km/week (the profile's
        # baseline). None: no reference was supplied and the volume channel is
        # OFF for this tracker, visibly -- has_volume_reference is False and
        # every state carries volume_economy_gain 0.0. The product and study
        # paths (SimulatedPhysiology.for_profile) always supply it.
        if baseline_weekly_km is not None and not baseline_weekly_km >= 0.0:
            raise ValueError("baseline weekly volume must be non-negative")
        self.baseline_weekly_km = baseline_weekly_km
        # None reads the module flag at construction (study default: OFF, the
        # clamp).
        self._strict_capacity_floor = (STRICT_CAPACITY_FLOOR if strict_capacity_floor is None
                                       else bool(strict_capacity_floor))
        scale = HIGH_CHANNEL_TIME_SCALE
        # Time constants in days, in a fixed order matching self._acc.
        self._taus = np.array([
            params.tau_fitness_d, params.tau_rise_d,                   # fitness, low
            scale * params.tau_fitness_d, scale * params.tau_rise_d,   # fitness, high
            params.tau_fatigue_d, scale * params.tau_fatigue_d,        # fatigue, low/high
            params.fatigue_gain_tau_d,                                 # Busso recent load
            STRENGTH_ECONOMY_COST_TAU_H / 24.0,                        # acute economy cost
            STRENGTH_NEUROMUSCULAR_TAU_H / 24.0,                       # neuromuscular cost
            STRENGTH_HABITUATION_DECAY_D,                              # habituation count
        ])
        self._acc = np.zeros(self._taus.size)
        self._t_last = -math.inf
        self._fit_mult, self._fat_mult = tolerance_factors(params)
        self._strength_days: Deque[float] = deque()
        self._runs: Deque[Tuple[float, float, float]] = deque()   # (day, miles, mechanical)
        # (day, AU) of every aerobic session in the trailing RUNNING_WINDOW_D;
        # read ONLY by the capacity-floor message, never by the state.
        self._doses: Deque[Tuple[float, float]] = deque()
        # (day, km) of every run in the longest K window; and the block total.
        self._run_km: Deque[Tuple[float, float]] = deque()
        self._run_km_total = 0.0
        # The slow fade: K_eff on the daily grid, held at grid day _fade_day. None until first
        # needed, then K(0). Advanced in add() before the session enters, so each grid value is a morning read.
        self._fade_day = 0
        self._fade_keff: Optional[float] = None
        self._first_cross_since_run: Optional[float] = None
        self._last_run_day = -math.inf
        # Fatigue-effective loads, per channel, of aerobic sessions at exactly
        # t_last: sessions at one time count in each other's fatigue gain, so
        # the state does not depend on the order same-time entries are added.
        self._same_time_low = 0.0
        self._same_time_high = 0.0

    @property
    def last_day(self) -> float:
        """Date of the most recent session added (-inf if none)."""
        return self._t_last

    @property
    def gain_saturation(self) -> Optional[float]:
        """Rs, AU, in the monotone world; None in the turnover world. Simulator use only."""
        return self._gain_saturation

    @property
    def has_volume_reference(self) -> bool:
        """Whether the volume-to-economy channel has a baseline to read change from."""
        return self.baseline_weekly_km is not None

    def running_km_per_week(self, t_day: float, convention: Optional[str] = None) -> float:
        """
        K at ``t_day``, km/week, under a declared convention (default: the primary),
        plus the pre-block fill, the part of the
        convention's span before day 0 at the runner's baseline rate (see the
        comment above VOLUME_ECONOMY_K_CONVENTION). Past the span the value is
        the unfilled one, bit for bit.

        With a reference volume, block_to_date's span is
        floored at the primary window, so before day 28 it reads as
        trailing_28d does, and from day 28 it is unchanged.

        A trailing convention counts the sessions dated at or after t - span,
        so a morning read holds span run days, as the fill counts before the
        block. This is K itself; the economy term reads economy_k (the slow
        fade).
        """
        c = VOLUME_ECONOMY_K_CONVENTION if convention is None else convention
        if c == "block_to_date":
            floor = STRENGTH_FREQUENCY_WINDOW_D if self.baseline_weekly_km is not None else 1.0
            span = max(t_day, floor)
            k = self._run_km_total * 7.0 / span
        else:
            if c == "trailing_28d":
                span = STRENGTH_FREQUENCY_WINDOW_D
            elif c == "trailing_7d":
                span = RUNNING_WINDOW_D
            else:
                raise ValueError(f"unknown K convention {c!r}; declared: {VOLUME_ECONOMY_K_CONVENTIONS}")
            # Trailing windows count sessions with d >= t - span (28 run days at a morning read).
            # A morning read at t holds the sessions dated t - span .. t - 1, span days, as the fill counts
            # span days before the block; a runner who runs exactly K_baseline every day reads K_baseline on
            # every day. _prune drops entries at or before t_last - span, so a read at t > t_last finds every
            # entry it counts; a read at t = t_last (after the day's sessions) holds (t - 28, t] under the
            # primary span, 28 days as well, and [t - 7, t] under trailing_7d.
            k = sum(km for d, km in self._run_km if d >= t_day - span) * 7.0 / span
        fill = self.pre_block_fill(t_day, span)
        return k + fill if fill else k

    def pre_block_fill(self, t_day: float, span: float) -> float:
        """
        K's pre-block part, km/week: K_baseline x the share of the span
        (t - span, t] that lies before day 0. 0.0 with no
        reference volume, or once the span lies inside the block. At t = 0 it is
        K_baseline exactly, since (span - 0) / span is 1.0 exactly.
        """
        if self.baseline_weekly_km is None or t_day >= span:
            return 0.0
        return self.baseline_weekly_km * ((span - t_day) / span)

    def _fade_from(self, n_done: int, keff: float, upto: int) -> float:
        """
        K_eff on the grid at day ``upto``, from K_eff at grid day ``n_done``
        (the comment above VOLUME_ECONOMY_FADE_CONVENTION).
        Every grid day n it steps through is a morning read: the tracker then
        holds only sessions dated before n. Read-only.
        """
        decay = math.exp(-1.0 / self.params.tau_fitness_d)
        for n in range(n_done + 1, upto + 1):
            k = self.running_km_per_week(float(n))
            keff = k + max(0.0, keff - k) * decay
        return keff

    def economy_k(self, t_day: float) -> float:
        """
        The K the volume-to-economy term reads, km/week (the slow fade).
        Under VOLUME_ECONOMY_FADE_CONVENTION "tau_fitness_d", K_eff: it rises
        with K at once and falls toward the current K with this runner's
        tau_fitness_d. Under "trailing_window", K itself (the symmetric
        variant). K without a reference volume, and before day 0. Read-only;
        it consumes no draw and reads no plan.
        """
        c = VOLUME_ECONOMY_FADE_CONVENTION
        if c not in VOLUME_ECONOMY_FADE_CONVENTIONS:
            raise ValueError(f"unknown fade convention {c!r}; declared: {VOLUME_ECONOMY_FADE_CONVENTIONS}")
        k = self.running_km_per_week(t_day)
        if c == "trailing_window" or self.baseline_weekly_km is None or t_day < 0.0:
            return k
        n = int(math.floor(t_day))
        if n < self._fade_day:
            raise ValueError(f"cannot read the fade at day {t_day} before its grid day {self._fade_day}")
        start = self._fade_keff if self._fade_keff is not None else self.running_km_per_week(0.0)
        keff = self._fade_from(self._fade_day, start, n)
        frac = t_day - n
        if frac == 0.0:
            return max(k, keff)          # on the grid: K_eff itself, or K if the day's own sessions raised it
        return k + max(0.0, keff - k) * math.exp(-frac / self.params.tau_fitness_d)

    def _decayed(self, t_day: float) -> np.ndarray:
        if self._t_last == -math.inf:
            return self._acc.copy()
        return self._acc * np.exp(-(t_day - self._t_last) / self._taus)

    def _prune(self, t_day: float) -> None:
        # Safe only at t_last: every later read is at or after it.
        horizon = max(STRENGTH_FREQUENCY_WINDOW_D, STRENGTH_HAZARD_WINDOW_D)
        while self._strength_days and self._strength_days[0] <= t_day - horizon:
            self._strength_days.popleft()
        while self._runs and self._runs[0][0] <= t_day - RUNNING_WINDOW_D:
            self._runs.popleft()
        while self._doses and self._doses[0][0] <= t_day - RUNNING_WINDOW_D:
            self._doses.popleft()
        k_horizon = max(STRENGTH_FREQUENCY_WINDOW_D, RUNNING_WINDOW_D)
        while self._run_km and self._run_km[0][0] <= t_day - k_horizon:
            self._run_km.popleft()

    def add(self, session: ExecutedSession) -> None:
        """Add one executed session. Dates must not go backwards."""
        if session.day < self._t_last:
            raise ValueError(f"session at day {session.day} precedes the last at {self._t_last}")
        if session.kind is not SessionKind.STRENGTH and not (
                session.low_load or session.high_load or session.distance_mi):
            return                      # an empty entry changes nothing, not even the clock
        # The slow fade: advance K_eff's grid to this session's day before the session
        # enters and before the prune, so every grid value is a morning read on the entries it counts.
        if self.baseline_weekly_km is not None and session.day >= 0.0:
            if self._fade_keff is None:
                self._fade_keff = self.running_km_per_week(0.0)
            n = int(math.floor(session.day))
            if n > self._fade_day:
                self._fade_keff = self._fade_from(self._fade_day, self._fade_keff, n)
                self._fade_day = n
        acc = self._decayed(session.day)
        if session.day > self._t_last:
            self._same_time_low = self._same_time_high = 0.0
        self._t_last = session.day
        self._prune(session.day)
        k1 = self.params.fitness_gain_k1
        if session.kind is SessionKind.STRENGTH:
            h = strength_habituation(acc[9])
            acc[7] += STRENGTH_ECONOMY_COST_AMPLITUDE * h
            acc[8] += STRENGTH_NEUROMUSCULAR_AMPLITUDE * h
            acc[9] += 1.0
            self._strength_days.append(session.day)
        # And a strength session's low load (f), through the arithmetic below; none
        # at f = 0, so the strength branch alone runs.
        if session.kind is not SessionKind.STRENGTH or session.low_load:
            fit_high = self._fit_mult * session.high_load
            fat_high = self._fat_mult * session.high_load
            acc[0] += k1 * session.low_load
            acc[1] += k1 * session.low_load
            acc[2] += k1 * fit_high
            acc[3] += k1 * fit_high
            k3 = self.params.fatigue_gain_k3
            effective = session.low_load + fat_high
            if self.world is DoseResponseWorld.MONOTONE:
                # The gain saturates. Earlier same-time sessions
                # take the rise in it, so the order they are added in is immaterial.
                before = saturated_gain_load(acc[6], self._gain_saturation)
                acc[6] += effective
                after = saturated_gain_load(acc[6], self._gain_saturation)
                acc[4] += k3 * (after - before) * self._same_time_low + k3 * after * session.low_load
                acc[5] += k3 * (after - before) * self._same_time_high + k3 * after * fat_high
            else:
                # Earlier same-time sessions take this one into their gain ...
                acc[4] += k3 * effective * self._same_time_low
                acc[5] += k3 * effective * self._same_time_high
                # ... and this one's gain includes them and itself (Busso Eq. 5).
                acc[6] += effective
                k2 = k3 * acc[6]
                acc[4] += k2 * session.low_load
                acc[5] += k2 * fat_high
            self._same_time_low += session.low_load
            self._same_time_high += fat_high
            self._doses.append((session.day, session.low_load + session.high_load))
            if session.kind is SessionKind.RUN:
                self._runs.append((session.day, session.distance_mi, session.mechanical_load))
                km = session.distance_mi * KM_PER_MILE
                self._run_km.append((session.day, km))
                self._run_km_total += km
                self._last_run_day = session.day
                self._first_cross_since_run = None
            # Cross-training only; a strength session's low load is not cross-training.
            elif (session.kind is SessionKind.CROSS_TRAIN and self._first_cross_since_run is None
                  and session.day > self._last_run_day):
                self._first_cross_since_run = session.day
        self._acc = acc

    def state_at(self, t_day: float,
                 speed_kmh: float = STRENGTH_SPEED_REFERENCE_KMH) -> PhysiologicalState:
        """The true state at ``t_day`` (at or after the last session added)."""
        if t_day < self._t_last:
            raise ValueError(f"cannot read day {t_day} before the last session at {self._t_last}")
        p = self.params
        acc = self._decayed(t_day)
        fit_low, fit_high = acc[0] - acc[1], acc[2] - acc[3]
        fat_low, fat_high = acc[4], acc[5]
        economy_cost, neuromuscular, habituation = acc[7], acc[8], acc[9]

        # No pre-block fill here, by design. The strength channel credits a gain from the strength
        # sessions in its window, so its empty start is coherent; the volume fill is not its model.
        # The window counts the strength days a morning read at t has seen, [t - 28, t), 28 days, as K's window
        # does: weekly frequency is the mean over a trailing window, and four weeks makes credit accrue with
        # sustained frequency (the comment above STRENGTH_FREQUENCY_WINDOW_D). _prune drops
        # strength days at or before t_last - max(28, 7), so a read at t > t_last finds every day it counts.
        in_window = sum(1 for d in self._strength_days if d >= t_day - STRENGTH_FREQUENCY_WINDOW_D)
        per_week = in_window * 7.0 / STRENGTH_FREQUENCY_WINDOW_D
        saturation = min(per_week, STRENGTH_SATURATION_SESSIONS) / STRENGTH_SATURATION_SESSIONS
        economy_gain = strength_economy_credit(p, speed_kmh) * saturation if in_window else 0.0
        # Volume-to-economy: multiplicative on the strength
        # factor; inert, bit for bit, at VOLUME_ECONOMY_SLOPE = 0 or with no
        # reference volume (x 1.0 exactly).
        k_week = self.running_km_per_week(t_day)
        # The term reads K_eff, the slow fade; the state's
        # running_km_per_week stays K.
        # The slope a runner meets is VOLUME_ECONOMY_SLOPE x m(h), left to right, so at
        # m = 1.0 the product is the slope's, bit for bit.
        volume_gain = (VOLUME_ECONOMY_SLOPE * self.volume_economy_slope_multiplier
                       * (self.economy_k(t_day) - self.baseline_weekly_km)
                       if self.baseline_weekly_km is not None else 0.0)
        economy_factor = (1.0 - economy_gain + economy_cost) * (1.0 - volume_gain)
        # The run-time guard: at or below 0 the state is refused (EconomyFactorNotPositiveError).
        # At the main settings no runner reaches it.
        if economy_factor <= 0.0:
            raise EconomyFactorNotPositiveError(
                f"economy factor {economy_factor!r} <= 0 at day {t_day} (strength factor "
                f"{1.0 - economy_gain + economy_cost!r}; volume gain {volume_gain!r} = slope "
                f"{VOLUME_ECONOMY_SLOPE!r} x m(h) {self.volume_economy_slope_multiplier!r} x (K_eff "
                f"{self.economy_k(t_day) if self.baseline_weekly_km is not None else None!r} - baseline "
                f"{self.baseline_weekly_km!r} km/week)). The sweep point is infeasible for "
                f"every plan-maker and no estimand value is read from it.")
        in_hazard_window = any(d > t_day - STRENGTH_HAZARD_WINDOW_D for d in self._strength_days)

        runs = [r for r in self._runs if r[0] > t_day - RUNNING_WINDOW_D]
        fatigue = fat_low + fat_high
        v = p.baseline_vo2max_ml_kg_min
        raw_capacity = 1.0 + (fit_low + fit_high - fatigue) / v
        if self._strict_capacity_floor and raw_capacity < 0.0:
            # Raised explicitly, not with ``assert``, so -O cannot strip it.
            # The floor binds on the PAIR (parameters, dose), so the
            # message carries the runner's own optimum and the trailing dose.
            # Window: aerobic sessions dated in (t - RUNNING_WINDOW_D, t], / RUNNING_WINDOW_D.
            w_star = steady_state_optimum_au_per_day(p)
            dose = sum(a for d, a in self._doses if d > t_day - RUNNING_WINDOW_D) / RUNNING_WINDOW_D
            if self.world is DoseResponseWorld.MONOTONE:
                # No best load exists here, so w* is printed as a
                # scale. The turnover message's measured sentences are not true of this world.
                raise AssertionError(
                    f"STRICT_CAPACITY_FLOOR: capacity {raw_capacity!r} < 0 at day {t_day} in the "
                    f"monotone world (baseline {v} mL/kg/min; load scale w* {w_star:.1f} AU/day; "
                    f"trailing {RUNNING_WINDOW_D:g}-day mean dose {dose:.1f} AU/day; ratio "
                    f"{dose / w_star:.2f}x). The floor binds on the PAIR (parameters, dose).")
            raise AssertionError(
                f"STRICT_CAPACITY_FLOOR: capacity {raw_capacity!r} < 0 at day {t_day} "
                f"(baseline {v} mL/kg/min; runner optimum w* {w_star:.1f} AU/day; trailing "
                f"{RUNNING_WINDOW_D:g}-day mean dose {dose:.1f} AU/day; ratio {dose / w_star:.2f}x). "
                f"The floor binds on the PAIR (parameters, dose): no parameter set is immune. "
                f"It can bind in the transient, where fatigue rises at once and fitness is "
                f"delayed, under a constant dose of 2.0x the runner's own optimum; and a high "
                f"ratio is not sufficient, since some parameter sets do not floor under a "
                f"constant 5.0x dose.")
            # No threshold is stated as sufficient. The PRINTED ratio is a trailing mean that under-reads early in a
            # block and at start-of-day reads (the day's own session is not yet in the window), and under a constant
            # 2.0x dose the floor fires at printed ratios of 0.86 to 1.71; the dose itself is what was measured.
        capacity = max(0.0, raw_capacity)   # product path: the clamp, unchanged
        # The study path's treatment too.
        beyond = (self._first_cross_since_run is not None
                  and t_day - self._first_cross_since_run > CROSS_TRAINING_WARRANT_D)

        return PhysiologicalState(
            t_day=float(t_day),
            fitness_low=float(fit_low),
            fitness_high=float(fit_high),
            fatigue_low=float(fat_low),
            fatigue_high=float(fat_high),
            neuromuscular_cost=float(neuromuscular),
            fatigue_term=float(fatigue / v + NEUROMUSCULAR_FATIGUE_WEIGHT * neuromuscular),
            economy_gain=float(economy_gain),
            economy_acute_cost=float(economy_cost),
            economy_factor=float(economy_factor),
            habituation_count=float(habituation),
            strength_frequency_per_week=float(per_week),
            hazard_multiplier=STRENGTH_HAZARD_RR if in_hazard_window else 1.0,
            running_mi_7d=float(sum(r[1] for r in runs)),
            mechanical_load_7d=float(sum(r[2] for r in runs)),
            performance=float(capacity / economy_factor),
            cross_training_beyond_warrant=bool(beyond),
            running_km_per_week=float(k_week),
            volume_economy_gain=float(volume_gain),
        )


def compute_state(
    sessions: Iterable[ExecutedSession],
    params: RunnerPhysiology,
    t_day: float,
    speed_kmh: float = STRENGTH_SPEED_REFERENCE_KMH,
    world: "DoseResponseWorld | str" = "turnover",
) -> PhysiologicalState:
    """
    The runner's true state at ``t_day`` from every session dated at or
    before it. Order of ``sessions`` is irrelevant; only dates matter
    (same-day sessions keep their given order, which Busso's Eq. 5 sees).
    """
    tracker = PhysiologyTracker(params, world=world)
    for s in sorted((s for s in sessions if s.day <= t_day), key=lambda s: s.day):
        tracker.add(s)
    return tracker.state_at(t_day, speed_kmh)


def compute_trajectory(
    sessions: Sequence[ExecutedSession],
    params: RunnerPhysiology,
    times: Iterable[float],
    speed_kmh: float = STRENGTH_SPEED_REFERENCE_KMH,
    world: "DoseResponseWorld | str" = "turnover",
) -> List[PhysiologicalState]:
    """State at each of ``times`` (non-decreasing), in one incremental pass."""
    tracker = PhysiologyTracker(params, world=world)
    ordered = sorted(sessions, key=lambda s: s.day)
    i = 0
    out: List[PhysiologicalState] = []
    for t in times:
        while i < len(ordered) and ordered[i].day <= t:
            tracker.add(ordered[i])
            i += 1
        out.append(tracker.state_at(t, speed_kmh))
    return out


# ===========================================================================
# Observation
# ===========================================================================

def observe_performance(
    state: PhysiologicalState,
    params: RunnerPhysiology,
    rng: np.random.Generator,
) -> float:
    """Measured performance: the true value with this runner's multiplicative error."""
    return state.performance * (1.0 + params.noise_cv * float(rng.standard_normal()))


# ===========================================================================
# The dose-response world
# ===========================================================================
#
# Only the fatigue
# gain differs between the worlds. Every store, time constant, conversion,
# draw and seed is shared, and neither the switch nor Rs consumes a draw.
#
#   turnover  Busso's gain as built, k2 = k3 * R. Not computed as Rs = inf.
#   monotone  k2 = k3 * g(R), g(R) = R / (1 + R / Rs). Rs is the largest cap
#             of this shape under which no aerobic session added on any day,
#             in either channel, to any once-a-day history lowers long-run
#             net, less MONOTONE_MARGIN.
#
# The property is long-run net. It is not race day and not true performance.

class DoseResponseWorld(str, Enum):
    TURNOVER = "turnover"
    MONOTONE = "monotone"


# The grid is in units of Rs. The margin covers the grid's
# shortfall, and was checked on the domain below only.
MONOTONE_GRID = np.concatenate((np.linspace(0.0, 15.0, 2601), np.geomspace(15.0, 2e4, 300)[1:]))
MONOTONE_GRID.setflags(write=False)
MONOTONE_TOLERANCE = 1e-14
MONOTONE_MAX_ITERATIONS = 400
# The margin was checked by the grid's W against continuous optimization on the re-centered sweeps' domain:
#   - tau3 up to 4.3 (the tau3 sweep's top); over r in [1, 4] its largest shortfall is 5.127e-7
#     (tau3 3.3 at r ~ 3.857, 7.311e-7);
#   - r up to 6.7: the time-scale sweep's low point 0.22 gives every runner r in [4.765, 6.694]
#     (r is largest at TAU_FATIGUE_RANGE_D's lower bound 5.0);
#   - over r in [4, 6.7] the largest shortfall is 1.102e-6, at tau3 4.3 and r 6.4,
#     above 1e-6, so the margin is 1e-5 (the smallest power of ten above the largest shortfall found), which also
#     gives 0.
MONOTONE_MARGIN = 1e-5
MONOTONE_CHECKED_R = (1.0, 6.7)
# Not FATIGUE_GAIN_TAU_D_SWEEP: widening that sweep does not re-check the margin.
MONOTONE_CHECKED_TAU3_D = (1.3, 2.3, 3.3, 4.3)


@functools.lru_cache(maxsize=None)
def _value_iteration(d: float, grid_bytes: bytes, tolerance: float) -> Tuple[np.ndarray, int]:
    u = np.frombuffer(grid_bytes, dtype=float)
    slope = 1.0 / (1.0 + u) ** 2
    v = np.zeros(u.size)
    for count in range(1, MONOTONE_MAX_ITERATIONS):
        later = d * np.interp(d * u, u, v)
        new = np.array([((u[i:] - u[i]) * slope[i:] + later[i:]).max() for i in range(u.size)])
        change = float(np.abs(new - v).max())
        v = new
        if change < tolerance:
            v.setflags(write=False)
            return v, count
    raise RuntimeError(f"the monotone world's bound reached the iteration limit "
                       f"({MONOTONE_MAX_ITERATIONS}) at d = {d!r} without converging")


def monotone_value_function(d: float, grid: Optional[np.ndarray] = None,
                            tolerance: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """
    V on the grid, and the iterations it took. Cached on
    d, the grid and the tolerance. No randomness.
    """
    u = MONOTONE_GRID if grid is None else np.asarray(grid, dtype=float)
    tol = MONOTONE_TOLERANCE if tolerance is None else tolerance
    return _value_iteration(float(d), u.tobytes(), float(tol))


def monotone_bound(d: float, c: float) -> Tuple[float, float]:
    """(W, the u it is attained at): c = 1 gives W_low, c = r gives W_high."""
    u = MONOTONE_GRID
    v, _ = monotone_value_function(d)
    values = u / (1.0 + u) + c * (u / (1.0 + u) ** 2 + d * np.interp(d * u, u, v))
    at = int(np.argmax(values))
    return float(values[at]), float(u[at])


def monotone_gain_saturation(params: RunnerPhysiology) -> float:
    """
    Rs for this runner, AU, from the ground truth at the constants in force:
    (1 - margin) * min(low / W_low(d), hp / W_high(d, r)).

    Refuses a runner outside the domain the margin was checked on. Nothing an
    arm, a catalog or an observable reads is derived from it.
    """
    scale, tau3 = HIGH_CHANNEL_TIME_SCALE, params.fatigue_gain_tau_d
    s1, s2, _ = lag_sums(params.tau_fitness_d, params.tau_rise_d, params.tau_fatigue_d, tau3)
    s1h, s2h, _ = lag_sums(scale * params.tau_fitness_d, scale * params.tau_rise_d,
                           scale * params.tau_fatigue_d, tau3)
    r = s2 / s2h
    r_min, r_max = MONOTONE_CHECKED_R
    if tau3 not in MONOTONE_CHECKED_TAU3_D or not r_min <= r <= r_max:
        raise ValueError(
            f"the monotone world's margin is checked for r in [{r_min:g}, {r_max:g}] and tau3 in "
            f"{MONOTONE_CHECKED_TAU3_D} only; this runner has r = {r!r}, tau3 = {tau3!r}. Re-check "
            f"the margin there before the runner is simulated.")
    k1, k3 = params.fitness_gain_k1, params.fatigue_gain_k3
    if k3 == 0.0:
        return math.inf                 # no load-dependent fatigue, so nothing to bound
    d = math.exp(-1.0 / tau3)
    fit_mult, fat_mult = tolerance_factors(params)
    low = k1 * s1 / (k3 * s2)
    high = k1 * fit_mult * s1h / (k3 * fat_mult * s2h)
    return (1.0 - MONOTONE_MARGIN) * min(low / monotone_bound(d, 1.0)[0],
                                         high / monotone_bound(d, r)[0])


def saturated_gain_load(recent_load: float, rs: float) -> float:
    """g(R) = R / (1 + R / Rs); its limit, 0, at Rs = 0 (a runner with no fitness gain)."""
    return recent_load / (1.0 + recent_load / rs) if rs > 0.0 else 0.0
