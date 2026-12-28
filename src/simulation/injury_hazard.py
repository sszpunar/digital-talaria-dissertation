"""
Capacity-relative injury hazard.

## Why this module exists separately

The generative injury hazard lives here so that the model is in the repository
and sweeps are reproducible.

## The form

    h_i(t) = lambda_i * h0 * (w_it / C_i)^beta_a * (C_i / C_ref)^beta_c

where

* ``w_it``   is the week's *executed* load in miles,
* ``C_i``    is runner i's tissue capacity in miles,
* ``lambda_i`` is their susceptibility multiplier,
* ``h0``     is the per-week baseline hazard, calibrated.

Two terms rather than one because the two published anchors measure
different exposures and a single term cannot satisfy both. A purely
relative hazard reproduces Frandsen but has no volume dependence in
steady state, contradicting Abrahamson; a purely absolute one does the
reverse.

Both exponents are **identified from data, not chosen**:

* ``beta_a = 1.189`` [0.585, 1.799] -- Frandsen 2025, session distance
  more than 100% above the prior 30-day maximum, HRR 2.28 [1.50, 3.48].
* ``beta_c = 0.590`` -- Abrahamson 2024, weekly hazard sub-linear in
  absolute volume, power 0.59.

``beta_c`` is **positive**: at equal relative load, more absolute volume
means more hazard, sub-linearly. It is not a protective term. The net
exponent on capacity is ``beta_c - beta_a = -0.599``, so capacity is
protective on net while absolute volume still carries risk -- which is
the combination the two anchors jointly require.

Consistency checks, both reproduced by these values: at steady state
(``w = C``) a 9.58x volume gives 3.793 against 3.80 observed; doubling
``w/C`` at fixed ``C`` gives 2.280 against 2.28 observed.

## Capacity, and why it is not baseline mileage alone

With capacity set to baseline mileage and every runner walking the same
ramp shape, ``w/C`` is near-identical across runners, so *all*
between-runner hazard variation is ``lambda``. Predicting injury from
intake covariates then *is* predicting ``lambda`` from intake
covariates: the susceptibility-recoverability gate and the gate that
matches the published static-trait AUROC become the same measurement. No
calibration resolves that, because the two gates are not two constraints.
So capacity carries a physiological modifier:

    C_i = w_base_i * exp( s * ( g_f * L_fitness_i - g_b * L_body_i ) )

* ``w_base_i`` sets the **scale**. Capacity must be mileage-dimensioned
  and must rise with habitual volume, or high-mileage runners would show
  systematically higher ``w/C`` and the model would make experience a
  risk factor -- the opposite of the literature.
* The exponential is the part baseline mileage does *not* carry.
  Aerobic fitness raises tissue tolerance per mile through chronic
  adaptation; body mass raises per-stride loading at equal mileage.
  Mileage proxies the first and says nothing about the second.
* ``s`` is swept, not chosen.

Capacity loads on **latents**, not on observables. That is the correct
generative direction: tissue capacity is a real physiological property,
and the intake measurements are noisy views of the same underlying
factors. Defining capacity on the observables instead would make
measurement error causal. The consequence is that a controller reading
intake data sees capacity *imperfectly*, which is the realistic case and
the one the study needs.

## Susceptibility is not one latent

    lambda_i = exp( -sigma * ( rho * L_tolerance_i
                               + sqrt(1 - rho^2) * eps_i ) )

With ``rho = 1.0``, recovering the tolerance latent would recover
susceptibility exactly. Real susceptibility has an irreducible
component -- prior tissue damage, biomechanics, chance -- that no intake
form measures.

Because ``L_tolerance`` and ``eps`` are independent standard normals and
the weights are ``rho`` and ``sqrt(1 - rho^2)``, their combination has
unit variance for every ``rho``. So ``SD(log lambda) = sigma`` regardless,
and the dispersion stays anchored to its published interval while ``rho``
varies. This is the reason for that parameterization rather than a
simple additive noise term, which would inflate dispersion out of
its anchored interval as ``rho`` fell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

from src.data_gen import latent_population

# Relative-load exponent. Frandsen 2025. [0.585, 1.799]
BETA_A = 1.189

# Absolute-volume exponent. Abrahamson 2024. Positive and
# sub-linear: more absolute volume is more hazard, not less. Capacity is
# protective only on net, through beta_c - beta_a = -0.599.
BETA_C = 0.590

# Capacity loadings on the fitness and body latents, before scaling.
CAPACITY_LOAD_FITNESS = 0.45
CAPACITY_LOAD_BODY = 0.30

# Swept; 1.0 is the nominal cell.
CAPACITY_LOADING_SCALE = 1.0

# SD(log lambda) from the constitutional channel. Interval [0.60, 1.05].
LAMBDA_DISPERSION = 0.80

# Prior injury as a causal PARENT of susceptibility.
#
# A previous injury leaves real tissue damage, altered mechanics and
# deconditioning that raise future risk *over and above* whatever
# constitutional tolerance the runner started with. That is why prior injury
# predicts in reality rather than merely proxying a trait. An indicator-only
# specification, a fourth noisy readout of a latent already measured by three
# continuous indicators (strength, flexibility, joint mobility), carries
# incremental AUROC of only 0.0105-0.0262 where the gates jointly require
# 0.030, and its marginal odds ratio saturates at ~2.70 however hard the
# loading is driven.
#
# Draw order is latents -> prior_injury -> lambda. Because prior_injury is
# drawn before lambda it is independent of `eps` and of capacity and carries
# no information about the unobserved noise, so it is not the
# sufficient-statistic leak that a burn-in-derived variable would be.
#
# The flag here is the TRUE one, `latent_population.prior_injury_true`, and
# the intake form reads the misreported one. The odds-ratio
# target stays on the reported field, where the published ORs were measured,
# so delta rises to absorb the attenuation.
#
# Known limitation, stated rather than modeled: this is a binary shift.
# Real prior injury carries definitional variation and severity/recency
# heterogeneity. The correct model is a latent-severity channel, which would
# add a second free parameter bearing on the binding gate while biasing
# against the study's headline; one externally bounded parameter was judged
# better than two.
#
# Swept over the review-endorsed odds-ratio range 2.0-4.3. The headline is
# reported at the LOWEST delta that clears certification, never at a
# nominal, because delta is the only parameter whose effect runs toward the
# study's own conclusion.
LAMBDA_DELTA_PRIOR_INJURY = 0.0     # solved per cell; never hand-set

# Share of log-susceptibility variance carried by the tolerance latent.
# The remainder is idiosyncratic and unmeasurable from intake data.
LAMBDA_RHO = 0.75

# Per-week baseline hazard. Calibrated so that block incidence of the
# absorbing (race-preventing) event matches the target of 8.9%
# (Toresdahl 2020), not fitted to anything. See calibrate_h0().
H0_WEEKLY = 0.00090

# Reference capacity in miles, the cohort mean baseline mileage. Only sets
# where the (C / C_ref)^beta_c term equals one; it is not a free parameter.
C_REF_MI = 32.5

STREAM_NAME = "talaria:injury-hazard"


@dataclass(frozen=True)
class RunnerHazardParams:
    """The generative injury parameters for one runner."""

    lam: float
    capacity_mi: float

    def weekly_hazard(
        self,
        executed_mi: float,
        h0: float = H0_WEEKLY,
        beta_a: float = BETA_A,
        beta_c: float = BETA_C,
    ) -> float:
        """Probability of the absorbing event in one week at this load."""
        if executed_mi <= 0.0:
            return 0.0
        ratio = executed_mi / self.capacity_mi
        scale = self.capacity_mi / C_REF_MI
        h = self.lam * h0 * (ratio ** beta_a) * (scale ** beta_c)
        return min(max(h, 0.0), 1.0)


def _epsilon(index: int, seed: int) -> float:
    """
    The idiosyncratic component of log-susceptibility.

    Drawn from its own hash stream rather than from the population draw's
    uniforms, so adding it does not shift any observable already drawn.
    Changing rho therefore changes susceptibility and nothing else.
    """
    u = latent_population._uniforms(f"{STREAM_NAME}|lambda-eps|{seed}|{index}", 1)[0]
    return latent_population._normal(u)


def params_for(
    draw: latent_population.LatentDraw,
    index: int,
    seed: int = 0,
    dispersion: float = LAMBDA_DISPERSION,
    rho: float = LAMBDA_RHO,
    capacity_scale: float = CAPACITY_LOADING_SCALE,
    prior_injury: int = 0,
    delta: float = LAMBDA_DELTA_PRIOR_INJURY,
    capacity_baseline_mi: Optional[float] = None,
) -> RunnerHazardParams:
    """
    Susceptibility and capacity for one runner, from their latent draw.

    ``prior_injury`` must be the true flag
    (``latent_population.prior_injury_true``), drawn from the latents only
    and passed in, never derived here from ``lam`` or from any realized
    outcome, and never the flag on the intake form.

    Capacity scales on the error-free ``draw.true_baseline_mi``.
    ``capacity_baseline_mi`` overrides that for the arms that keep the
    observable, and for nothing else.
    """
    tol = draw.latents["tolerance"]
    eps = _epsilon(index, seed)
    signal = rho * tol + math.sqrt(max(1.0 - rho * rho, 0.0)) * eps
    lam = math.exp(-dispersion * signal + delta * float(prior_injury))

    modifier = math.exp(
        capacity_scale
        * (
            CAPACITY_LOAD_FITNESS * draw.latents["fitness"]
            - CAPACITY_LOAD_BODY * draw.latents["body"]
        )
    )
    if capacity_baseline_mi is None:
        capacity_baseline_mi = draw.true_baseline_mi
    capacity = capacity_baseline_mi * modifier

    return RunnerHazardParams(lam=lam, capacity_mi=capacity)


def block_incidence(
    cohort: list[RunnerHazardParams],
    weekly_loads: list[list[float]],
    h0: float = H0_WEEKLY,
    beta_a: float = BETA_A,
    beta_c: float = BETA_C,
) -> float:
    """
    Expected share of the cohort suffering the absorbing event in a block.

    Computed as 1 - prod(1 - h) per runner rather than by sampling, so the
    calibration target is hit without Monte Carlo noise.
    """
    total = 0.0
    for p, loads in zip(cohort, weekly_loads):
        survive = 1.0
        for w in loads:
            survive *= 1.0 - p.weekly_hazard(w, h0=h0, beta_a=beta_a, beta_c=beta_c)
        total += 1.0 - survive
    return total / float(len(cohort))


def calibrate_h0(
    cohort: list[RunnerHazardParams],
    weekly_loads: list[list[float]],
    target: float = 0.089,
    beta_a: float = BETA_A,
    beta_c: float = BETA_C,
    tol: float = 1e-5,
    max_iter: int = 60,
) -> float:
    """
    Bisect h0 so block incidence hits the target.

    The target is Toresdahl 2020's 8.9% *race-preventing* stratum, not the
    57.4% any-injury figure. The absorbing event in this study is the one
    that stops a runner reaching the start line, so the any-injury rate is
    the wrong anchor and would overstate incidence sixfold.
    """
    lo, hi = 1e-8, 1.0
    for _ in range(max_iter):
        mid = math.sqrt(lo * hi)
        got = block_incidence(cohort, weekly_loads, h0=mid,
                              beta_a=beta_a, beta_c=beta_c)
        if abs(got - target) < tol:
            return mid
        if got < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)
