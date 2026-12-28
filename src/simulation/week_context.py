"""
Exogenous week-to-week variation in executed training load.

Real training logs vary week to week for reasons that have nothing to do
with the quality of the plan: travel, weather, a head cold, a bad week at
work. The simulator had almost none of this. Measured on the stored
cohort, 87.3% of the variation in the weekly executed/prescribed ratio was
*between* runners, leaving a within-runner standard deviation of about
4.8% and a lag-1 autocorrelation of +0.03. Each simulated runner held a
characteristic compliance level and walked the same ramp as everyone else.

Three things depended on fixing that:

1. An acute-over-chronic hazard is inert without it. With every runner on
   the same ramp, acute and chronic load coincide at every step and the
   memory term carries no information.
2. A pre-block observation window is worthless without it. History that
   is a trait times a shared ramp says nothing a single baseline number
   does not.
3. It explains a weak load channel (load-only AUROC 0.54 to 0.60
   against a published weekly 0.67 to 0.68): executed load carried little
   week-specific information because there was little to carry.

**This is deliberately not adherence.** Behavioral adherence — how a
runner responds to a plan that does or does not suit them — lives in
`adherence_model` and is plan-sensitive. The study holds it perfect in one
primary arm and anchored in the other. Exogenous variation is independent
of plan quality, so it survives the perfect-adherence arm, which is the
point: that arm still needs week-to-week variation for the hazard's memory
term to mean anything.

## Calibration

From the FitRec running extract (70,070 workouts, 804 runners), first
20-week window per runner, swept by logging consistency:

| Minimum active weeks | Runners | >=1 zero week | Mean zeros | CV, active weeks |
|---|---|---|---|---|
| 8  | 379 | 93.4% | 6.08 | 0.492 |
| 15 | 170 | 85.3% | 2.72 | 0.484 |
| 18 |  72 | 65.3% | 1.04 | 0.455 |
| 20 |  25 |  0.0% | 0.00 | 0.419 |

The CV is flat across that sweep, including runners who logged every week,
so it is real training variation rather than intermittent logging. The
zero-week prevalence is not: falling from 93.4% to 0.0% as the threshold
tightens is the signature of app abandonment, so the raw figure is not a
usable target. The 18-active-week row is taken as the defensible
compromise, with the caveat that a runner who stopped running
and one who stopped logging are indistinguishable.

The observed CV includes the planned ramp, which has a CV of 0.187 in
`VOLUME_MULTIPLIERS`. Treating the two as independent, the exogenous
component is sqrt(0.45^2 - 0.187^2) = 0.41. Setting the exogenous CV to
the observed 0.45 would double-count the ramp.

Both parameters are swept, not set: they are declared assumptions under
the project's rule that anything producing separation must be swept.

## The cap at 1.0

An ordinary week's multiplier is capped at 1.0, an availability on
[0, 1]: exogenous variation can shorten a week, never lengthen it.
Disruption and the downward half of the draw are unaffected. The cap has
costs:

- Running more by choice is not modeled. Upward deviation by choice
  (overrun_tendency) is unbuilt, as rest-day defiance is.
- The draw below is built with unit mean; the returned multiplier does not
  have it. An ordinary week's mean is 2 x (1 - Phi(sigma / 2)),
  about 0.844 at EXOGENOUS_CV: about 15.6% less executed load before
  completion.
- The sourced CV is not realized: about 0.217 at EXOGENOUS_CV
  (SD about 0.18), against the 0.41 derived above.
- The 1.0 is definitional (the bound of an availability), not a
  calibrated constant, and is not swept.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

# Observed within-runner CV of weekly volume among active weeks, net of the
# planned ramp. Swept over [0.38, 0.45], from the 0.42 to 0.49 observed range.
EXOGENOUS_CV = 0.41

# Per-week probability of losing the week entirely. 0.052 gives a mean of
# 1.04 zero weeks per 20-week block and a prevalence of 65.6%, against
# observed 1.04 and 65.3%.
DISRUPTION_RATE = 0.052

# Namespace for this process's random stream. Separate from the adherence
# seed so the two do not share draws: once arms diverge, a shared stream
# desynchronizes and paired comparisons silently stop working.
STREAM_NAME = "talaria:week-context"

# Set by seeding.replicate_seed for the duration of a replicate, exactly as
# ADHERENCE_SEED and WEARABLE_SEED are. Holding it constant across arms
# within a replicate is what makes the exogenous world identical whichever
# architecture is planning, so arm differences are paired.
WEEK_CONTEXT_SEED = 0


@dataclass(frozen=True)
class WeekContext:
    """
    What the world does to a runner's week, independent of their plan.

    executed_load_multiplier: exogenous multiplier on executed load for
                  the week. 1.0 is an ordinary week; 0.0 is a week
                  lost entirely. Not prefs.available_days_per_week, which
                  is a plan-side count of days. At most 1.0 (the cap in
                  week_context).
    disrupted:    True when the week was lost. Reported rather than
                  inferred from the multiplier, so a near-zero ordinary
                  week is not miscounted as a disruption.
    """

    executed_load_multiplier: float
    disrupted:                bool

    @property
    def lost(self) -> bool:
        return self.disrupted or self.executed_load_multiplier <= 0.0


def _uniforms(runner_id: str, week_number: int, seed: int) -> tuple[float, float]:
    """
    Two independent uniforms on (0, 1) for this runner-week.

    Derived by hashing rather than by advancing a shared generator, so the
    draw for a runner-week is identical whichever arm is running and
    whatever order the simulation visits runners in. That is what makes
    the arms paired.
    """
    key = f"{STREAM_NAME}|{seed}|{runner_id}|{week_number}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    a, b = struct.unpack_from(">QQ", digest, 0)
    scale = float(1 << 64)
    # Nudge off the open interval's endpoints so the normal transform is finite.
    return ((a + 0.5) / scale, (b + 0.5) / scale)


def week_context(
    runner_id:       str,
    week_number:     int,
    seed:            int | None = None,
    cv:              float = EXOGENOUS_CV,
    disruption_rate: float = DISRUPTION_RATE,
) -> WeekContext:
    """
    The exogenous context for one runner-week.

    Deterministic in (runner_id, week_number, seed), so it is reproducible
    and identical across arms.
    """
    if seed is None:
        seed = WEEK_CONTEXT_SEED
    if cv < 0.0:
        raise ValueError(f"cv must be non-negative, got {cv}")
    if not 0.0 <= disruption_rate <= 1.0:
        raise ValueError(
            f"disruption_rate must be in [0, 1], got {disruption_rate}")

    u_disrupt, u_load = _uniforms(runner_id, week_number, seed)

    if u_disrupt < disruption_rate:
        return WeekContext(executed_load_multiplier=0.0, disrupted=True)

    if cv == 0.0:
        return WeekContext(executed_load_multiplier=1.0, disrupted=False)

    # Lognormal with unit mean and the requested coefficient of variation,
    # so the ramp is not shifted on average and only its dispersion grows.
    # (The cap below makes this false of the returned multiplier; see the
    # module docstring.)
    sigma = math.sqrt(math.log1p(cv * cv))
    z = _normal_quantile(u_load)
    multiplier = math.exp(sigma * z - 0.5 * sigma * sigma)
    # Capped at the plan. The draw itself is not altered by the cap.
    return WeekContext(executed_load_multiplier=min(multiplier, 1.0), disrupted=False)


# The week's capped multiplier m is the probability that a session of the week
# happens. One uniform per runner-week-day on the world's own stream and seed,
# so the set of disrupted sessions is the same in every arm and both worlds
# and cannot depend on the plan.
DAY_STREAM_NAME = "talaria:week-context-day"


def session_available_uniform(runner_id: str, week_number: int, day_number: int,
                              seed: int | None = None) -> float:
    """
    The world's uniform on (0, 1) for one runner-week-day. A session is
    disrupted when it is at or above the week's executed_load_multiplier
    (adherence_model.simulate_adherence, S0). Read at call time from
    WEEK_CONTEXT_SEED, which replicate_seed sets.
    """
    if seed is None:
        seed = WEEK_CONTEXT_SEED
    key = "|".join(str(p) for p in (DAY_STREAM_NAME, seed, "available", runner_id, week_number, day_number))
    return (int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") + 0.5) / float(1 << 64)


def _normal_quantile(u: float) -> float:
    """
    Standard normal inverse CDF, Acklam's rational approximation.

    Used rather than a library call so the draw depends only on the hash
    above and stays identical across platforms and numpy versions.
    """
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    p_low, p_high = 0.02425, 1.0 - 0.02425

    if u < p_low:
        q = math.sqrt(-2.0 * math.log(u))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if u > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - u))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    q = u - 0.5
    r = q * q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
