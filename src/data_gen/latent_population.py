"""
Continuous latent-factor population, replacing the six-box draw.

## Why

`_PROFILE_PARAMS` drew all fourteen numeric parameters from per-type
intervals, making each profile type an axis-aligned box in fourteen
dimensions. `RunnerProfile._validate()` then *enforced* disjoint BMI
ranges per type. The consequence, measured: after deleting the type label
and every unread free-text field, the type was still recoverable from the
observables at 0.9875 against a 0.1667 baseline, because the intersection
of fourteen intervals is nearly unique even where individual intervals
overlap. The leak was the sampling design, backed by
an assertion.

Deleting fields could not fix that. Five ordinary physiological variables
in conjunction carried 98.75% of the label.

## The construction

Four independent latent factors, each a standard normal. Every observable
is a linear function of the latents plus idiosyncratic noise, scaled onto
its population marginal. Dependence between observables emerges from
shared latents rather than being imposed as a covariance matrix.

This matters because no published covariance exists
between BMI, age, prior injury, experience and baseline volume in a
marathon population. A latent construction defends a handful of mechanism
statements, each arguable from physiology, instead of an unmeasured
13 x 13 matrix.

The latents are the axes the old types were crude bins of: PA was
high-fitness and good-recovery, OW was high-body-mass and low-fitness,
SD was very-low-recovery. Drawing them independently and continuously
turns disjoint boxes into overlapping regions, and admits combinations
the boxes forbade -- a heavier strong runner, a fit runner who sleeps
badly -- which is both more realistic and what removes the leak.

## The mechanism statements being defended

1. **Aerobic fitness** raises VO2 and lowers resting heart rate, and is
   built by training volume sustained over years. It also supports higher
   tolerable intensity and more training days.
2. **Body composition** raises BMI and resting heart rate and reduces
   relative VO2 and joint mobility.
3. **Recovery quality** (sleep duration and quality, low stress) is a
   lifestyle axis largely independent of fitness.
4. **Tissue tolerance** is partly visible through strength, flexibility
   and mobility, and otherwise latent.

## Scope: this module draws people, not hazards

Susceptibility and tissue capacity used to be computed here. They now
live in ``src.simulation.injury_hazard``, because they are properties of
the injury model rather than of the population.

## What this is not

It makes the population **non-degenerate, not realistic**. Only the first
claim is defensible.
The marginals are inherited from the ranges the box design spanned, which
were themselves authored rather than measured.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Dict, Tuple

# Latent axes. Independent standard normals.
LATENTS = ("fitness", "body", "recovery", "tolerance")

# Population marginals, inherited from the union of the box design's ranges.
# (low, high) spans roughly +/- 2.5 SD, so clipping is rare.
MARGINALS: Dict[str, Tuple[float, float]] = {
    "bmi":                          (16.5, 33.5),
    "resting_hr_bpm":               (44.0, 82.0),
    "vo2_proxy":                    (28.0, 65.0),
    "training_age_years":           (0.5, 12.0),
    "weekly_mileage_baseline_mi":   (10.0, 55.0),
    "sleep_hours_avg":              (3.5, 8.5),
    "sleep_quality_1to5":           (1.0, 5.0),
    "stress_level_1to5":            (1.0, 5.0),
    "biomech_strength_1to5":        (2.0, 5.0),
    "flexibility_1to5":             (2.0, 5.0),
    "joint_mobility_1to5":          (2.0, 5.0),
    "preferred_max_rpe":            (5.0, 10.0),
    "available_days_per_week":      (3.0, 7.0),
    "preferred_rest_days_per_week": (1.0, 3.0),
}

# Loadings of each observable on each latent. The remaining variance is
# idiosyncratic noise, so each row's loadings have a squared sum below 1.
# Signs are the mechanism statements in the module docstring.
LOADINGS: Dict[str, Dict[str, float]] = {
    "bmi":                          {"body": +0.80, "fitness": -0.25},
    "resting_hr_bpm":               {"fitness": -0.70, "body": +0.35},
    "vo2_proxy":                    {"fitness": +0.78, "body": -0.30},
    "training_age_years":           {"fitness": +0.62},
    "weekly_mileage_baseline_mi":   {"fitness": +0.72},
    "sleep_hours_avg":              {"recovery": +0.82},
    "sleep_quality_1to5":           {"recovery": +0.75},
    "stress_level_1to5":            {"recovery": -0.72},
    "biomech_strength_1to5":        {"tolerance": +0.45, "fitness": +0.45},
    "flexibility_1to5":             {"tolerance": +0.42, "body": -0.30},
    "joint_mobility_1to5":          {"tolerance": +0.42, "body": -0.35},
    "preferred_max_rpe":            {"fitness": +0.55},
    "available_days_per_week":      {"fitness": +0.40, "recovery": +0.30},
    "preferred_rest_days_per_week": {"fitness": -0.30, "recovery": -0.25},
}


# ---------------------------------------------------------------------------
# Measurement error
# ---------------------------------------------------------------------------
#
# The observables carried one noise term doing double duty: biological
# variation the latents do not capture, and instrument/recall error. Nothing
# distinguished them, and the loadings were set from mechanism statements
# rather than observed correlations (no such matrix exists for this
# population), so the generator was systematically *cleaner* than the
# studies its gates derive from.
#
# That is a commensurability problem, not a realism nicety. The ~0.565
# reduced-model target was decomposed from van Middelkoop and van Poppel,
# whose covariates were measured with ordinary questionnaire error, so the
# target is already attenuated and a cleaner generator is not comparable
# to it.
#
# Fractions taken from published reliability figures. Each is the share of
# that observable's OBSERVED variance attributable to measurement error:
# 1 - r for a reliability coefficient, 1 - r^2 for a validity correlation.
#
# Item errors alone degrade a pooling model only mildly: a median item
# reliability of 0.735 over three to four indicators per latent gives a
# composite of 0.79-0.92 by Spearman-Brown, because independent item errors
# cancel when a model pools them.
MEASUREMENT_ERROR_FRACTION: Dict[str, float] = {
    "bmi":                          0.075,
    "resting_hr_bpm":               0.19,
    "vo2_proxy":                    0.25,
    "training_age_years":           0.285,
    "weekly_mileage_baseline_mi":   0.12,
    "sleep_hours_avg":              0.78,
    "sleep_quality_1to5":           0.44,
    "stress_level_1to5":            0.615,
    "biomech_strength_1to5":        0.45,
    "flexibility_1to5":             0.05,
    "joint_mobility_1to5":          0.28,
    "preferred_max_rpe":            0.35,
    "available_days_per_week":      0.19,
    "preferred_rest_days_per_week": 0.19,
}

# Binary injury recall is near-perfect -- kappa 0.93 to >0.99, and 100%
# correct recall of whether injured over 12 months -- so the binary earns
# very little. A graded severity or site field would earn 0.25-0.40, which
# is why one is not used.
PRIOR_INJURY_ERROR_FRACTION = 0.06

# Probability of a misreport per unit of that fraction: this is how the
# fraction maps onto a binary. Used directly as the flip probability it gives
# phi 0.88 and an implied error-variance fraction near 0.23. Half of it follows
# the reliability convention, a flip rate of 0.03.
# LEGACY uses the fraction directly as the flip probability.
PRIOR_INJURY_FLIP_PER_FRACTION = 0.5
PRIOR_INJURY_FLIP_PER_FRACTION_LEGACY = 1.0

# Scales all fractions at once for the reported sensitivity axis. 1.0 is the
# frozen table; 0.0 is the old noiseless generator.
MEASUREMENT_ERROR_SCALE = 1.0

MEASUREMENT_STREAM = "talaria:measurement-error"


# ---------------------------------------------------------------------------
# profile_type as a derived read-out
# ---------------------------------------------------------------------------
#
# The six-way label is NOT deleted -- it is useful for reporting results by
# runner archetype in the dissertation's discussion -- but it is now
# computed *after* drawing, from the latents, and is never upstream of
# anything. It does not reach generation, validation, ids, volume caps, or
# any model's features.
#
# The rule is written down here before any cohort is drawn, because a
# classification chosen afterwards is a free parameter for carving results.
#
# It reproduces what the old archetypes were crude bins of: PA was
# high-fitness, UW low-body-mass, OW high-body-mass, HS and SD both
# low-recovery (split by whether stress or sleep is the worse indicator),
# NM none-extreme. A runner is labeled by their most extreme latent, and
# NM when nothing clears the threshold.
PROFILE_TYPE_THRESHOLD = 0.75     # in latent SDs


def derived_profile_type(draw_: "LatentDraw") -> str:
    """
    The archetype label, for reporting only.

    Never an input to generation or to a model. See the note above for why
    the rule is fixed in advance.
    """
    lat = draw_.latents
    candidates = (
        (abs(lat["fitness"]), "PA" if lat["fitness"] > 0 else "NM"),
        (abs(lat["body"]), "OW" if lat["body"] > 0 else "UW"),
        (abs(lat["recovery"]), None if lat["recovery"] > 0 else "RECOVERY"),
    )
    strength, label = max(candidates, key=lambda c: c[0])
    if strength < PROFILE_TYPE_THRESHOLD or label is None:
        return "NM"
    if label == "RECOVERY":
        # Split the low-recovery runners by which indicator is worse,
        # comparing each to its own scale midpoint.
        stress_excess = draw_.observables["stress_level_1to5"] - 3.0
        sleep_deficit = 6.0 - draw_.observables["sleep_hours_avg"]
        return "HS" if stress_excess >= sleep_deficit else "SD"
    return label


# ---------------------------------------------------------------------------
# Age and sex
# ---------------------------------------------------------------------------
#
# Both used to be drawn independently of every latent, so they carried
# EXACTLY ZERO information about injury. That was a realism defect with a
# direction: it removed two real sources of static-trait readability, so the
# generator afforded less than reality, biasing toward this study's own
# negative conclusion.
#
# The fix is small, and the write-up should say so. Sex is worth univariate
# AUROC ~0.531 and age ~0.560. Neither is a meaningful risk channel.
#
# ## Sex
#
# Sex is NOT a risk factor for running injury overall: Hollander 2021 (36
# studies, 35,689 participants) gives RR 0.99 [0.90, 1.10] per runner, with
# raw rates 20.4/100 in men against 20.8/100 in women. The effect reverses
# by tissue type -- bone stress injury female-skewed (RR ~1.92), Achilles
# tendinopathy male-skewed (1.86), both I^2 = 0.
#
# It predicts THIS outcome only because the absorbing stratum is enriched in
# bone stress injury: Toresdahl 2020's 52 overuse non-completions are 20
# bone stress, 11 tendon/fascia, 9 joint, 9 muscle, 3 other, so bone is 38%.
# The mixture gives net female RR 1.26.
#
# A single scalar loading cannot reproduce opposite-signed effects by tissue
# type. With one composite outcome only the net is identifiable, so that
# divergence collapses into one number -- declared, not hidden.
#
# ## Age
#
# The magnitude is stable at |ln HR| ~= 0.02/yr across sources; the SIGN is
# not settled. van Poppel reports HR 1.02/yr in one cohort and OR 0.98/yr
# (protective) in another, and does not model age for the marathon stratum
# at all. Positive is adopted because this study's absorbing stratum is
# bone- and tendon-heavy, and THE SIGN IS A DECLARED SENSITIVITY AXIS: the
# generator is run both ways and both are reported.
#
# ## Structure
#
# Mostly mediated through the latents, with a small residual direct term,
# decided on evidence. Sex's net any-RRI effect is null, so it acts through
# tissue capacity (bone geometry, BMD, energy availability) rather than
# directly. Age keeps an effect after adjustment for BMI, prior complaints
# and experience (NLstart2run), so it is not fully mediated -- but no study
# adjusts it for aerobic fitness, so at most half of its effect is direct.
#
# Loading age on fitness and tolerance is the larger realism gain in its own
# right: it makes the intake covariates correlate with age plausibly, which
# they currently do not at all.

AGE_RANGE = (20, 69)
AGE_SD_YEARS = 10.0          # NYC cohorts report 9.4 and 10.7

# Age's loadings on the latents, per SD of age. Negative on both: older
# runners are less aerobically fit and have lower tissue tolerance.
AGE_LOAD_FITNESS = -0.22
AGE_LOAD_TOLERANCE = -0.18

# Sex loadings, for female (+1) against male (0), in latent SDs. Female
# runners carry lower bone-stress tolerance and lower body mass.
SEX_LOAD_TOLERANCE = -0.16
SEX_LOAD_BODY = -0.20

# Direction of age's effect. +1 = older is higher risk (adopted); -1 is the
# declared sensitivity arm. Never tuned to a gate.
AGE_DIRECTION = 1.0

DEMOGRAPHIC_STREAM = "talaria:demographics"

STREAM_NAME = "talaria:latent-population"


@dataclass(frozen=True)
class LatentDraw:
    """One runner's demographics, latent factors, and the observables.

    `age_years` and `is_female` are part of the draw rather than being
    attached later, because they now SHIFT the latents: they were previously
    independent of everything and so carried exactly zero information about
    injury.

    `true_baseline_mi` is the habitual mileage before measurement error. It
    exists for tissue capacity alone: it is deliberately
    not in `observables`, and nothing that reaches an intake form, a profile
    or a model may read it. tests/test_gate_spec.py asserts that.
    """

    latents:      Dict[str, float]
    observables:  Dict[str, float]
    age_years:    int = 0
    is_female:    int = 0
    true_baseline_mi: float = 0.0


def _uniforms(key: str, n: int) -> list[float]:
    """n independent uniforms on (0,1), derived by hashing."""
    out: list[float] = []
    block = 0
    while len(out) < n:
        digest = hashlib.sha256(f"{key}|{block}".encode("utf-8")).digest()
        for off in range(0, 32, 8):
            if len(out) == n:
                break
            (v,) = struct.unpack_from(">Q", digest, off)
            out.append((v + 0.5) / float(1 << 64))
        block += 1
    return out


def _normal(u: float) -> float:
    """Standard normal inverse CDF, Acklam's rational approximation."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    if u < 0.02425:
        q = math.sqrt(-2.0 * math.log(u))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if u > 1.0 - 0.02425:
        q = math.sqrt(-2.0 * math.log(1.0 - u))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = u - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def draw(
    index: int,
    seed: int = 0,
    error_scale: float = MEASUREMENT_ERROR_SCALE,
) -> LatentDraw:
    """
    One runner. Deterministic in (index, seed), derived by hashing rather
    than by advancing a shared generator so a runner is identical however
    the cohort is assembled.
    """
    n_noise = len(MARGINALS)
    us = _uniforms(f"{STREAM_NAME}|{seed}|{index}", len(LATENTS) + n_noise)
    latents = {name: _normal(us[i]) for i, name in enumerate(LATENTS)}

    # Demographics, drawn from their own stream so adding them perturbs no
    # observable that was already drawn.
    dem = _uniforms(f"{DEMOGRAPHIC_STREAM}|{seed}|{index}", 2)
    lo_age, hi_age = AGE_RANGE
    age_years = int(lo_age + dem[0] * (hi_age - lo_age + 1 - 1e-9))
    is_female = 1 if dem[1] < 0.5 else 0

    # Age and sex SHIFT the latents rather than acting only on the hazard.
    #
    # Mediation is what the evidence supports: sex's net effect on any
    # running injury is null (Hollander 2021, RR 0.99), so it can only act
    # through tissue capacity; and age retains an effect after adjustment
    # for BMI, prior complaints and experience (NLstart2run) but has never
    # been adjusted for aerobic fitness, so at most half of it is direct.
    #
    # Shifting the latents is also the larger realism gain on its own terms:
    # it makes the intake covariates correlate with age and sex plausibly,
    # which they previously did not at all.
    age_sd = (age_years - (lo_age + hi_age) / 2.0) / AGE_SD_YEARS
    latents["fitness"]   += AGE_DIRECTION * AGE_LOAD_FITNESS   * age_sd
    latents["tolerance"] += AGE_DIRECTION * AGE_LOAD_TOLERANCE * age_sd
    latents["tolerance"] += SEX_LOAD_TOLERANCE * float(is_female)
    latents["body"]      += SEX_LOAD_BODY      * float(is_female)
    noise = [_normal(u) for u in us[len(LATENTS):]]
    err = [
        _normal(u) for u in
        _uniforms(f"{MEASUREMENT_STREAM}|{seed}|{index}", n_noise)
    ]

    observables: Dict[str, float] = {}
    true_baseline_mi = 0.0
    for j, (field, (lo, hi)) in enumerate(MARGINALS.items()):
        loads = LOADINGS[field]
        explained = sum(w * latents[k] for k, w in loads.items())
        resid_var = max(1.0 - sum(w * w for w in loads.values()), 0.0)
        z = explained + math.sqrt(resid_var) * noise[j]
        mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
        if field == "weekly_mileage_baseline_mi":
            # Taken here because the error step below overwrites `z`.
            true_baseline_mi = min(max(mid + half * (z / 2.5), lo), hi)

        # Measurement error: observed = sqrt(1-f)*true + sqrt(f)*error.
        # Preserves the marginal while attenuating the latent signal by
        # sqrt(1-f), the classical attenuation. Drawn from its own stream so
        # switching it on perturbs nothing else in the generator.
        f = MEASUREMENT_ERROR_FRACTION.get(field, 0.0) * error_scale
        f = min(max(f, 0.0), 0.99)
        if f > 0.0:
            z = math.sqrt(1.0 - f) * z + math.sqrt(f) * err[j]

        # The span is treated as +/- 2.5 SD, so z = 2.5 reaches the bound.
        value = mid + half * (z / 2.5)
        observables[field] = min(max(value, lo), hi)

    return LatentDraw(
        latents=latents,
        observables=observables,
        age_years=age_years,
        is_female=is_female,
        true_baseline_mi=true_baseline_mi,
    )


# ---------------------------------------------------------------------------
# Previous running injury
# ---------------------------------------------------------------------------
#
# Included because decomposing the two published running-injury risk models shows
# that *essentially all* of their static-trait discrimination is previous
# injury (van Poppel 2018 marathon stratum, AUC 0.68, prior injury alone
# ~0.65; van Middelkoop 2008, AUC 0.65, prior injury alone ~0.62 -- strip it
# and both fall to roughly 0.55-0.58). Omitting it would make this intake form
# weaker than any published one, biasing toward "susceptibility is
# unreadable from intake", which is this study's own null.
#
# It is also the only risk factor with strong systematic-review support
# (van der Worp 2015; Hulme 2017).
#
# ## The specification, and what it is forbidden to touch
#
#     prior_injury_12mo ~ Bernoulli( logit^-1( a + b * L_tolerance ) ),  b < 0
#
# Loading on **latents only**. Never on `lambda`, on its idiosyncratic
# component, on capacity, or on any realized hazard or outcome. That
# prohibition is the whole point: a prior-injury variable derived from a
# simulated burn-in block under the same hazard would inherit both `lambda`
# and capacity and so approach a sufficient statistic for susceptibility --
# which is exactly the R^2 0.72 leak signature. A real self-reported prior
# injury is a noisy, recall-biased binary, not a clean readout of a
# perfectly observed previous training block.
#
# Loading on the tolerance latent alone. Prior injury plausibly also tracks
# exposure through training volume, but a fitness loading would make it
# partly a capacity proxy; the single loading is the auditable choice and is
# recorded as a simplification rather than a claim.
#
# Drawn from its own hash stream, so adding it perturbs no observable that
# was already drawn -- the same discipline the susceptibility noise term
# follows.
#
# `b < 0` because higher tissue tolerance means lower susceptibility, so
# prior injury is more likely at low tolerance.
#
# ## Calibration
#
# `b` is a declared modeling choice, not a solved value; `a` is solved for one
# target, the prevalence, and nothing else. The odds ratio against the outcome
# is met in `src.evaluation.gate_sweep` through `delta`, not through `a` or
# `b`; this module knows nothing about the hazard.

PRIOR_INJURY_FIELD = "prior_injury_12mo"

# The target share REPORTING a running injury in the previous 12 months: the pooled share of the
# two marathon samples, 626 of 1,055 (van Poppel 2018) and 376 of 694 (van Middelkoop 2008), so 1,002 of
# 1,749. Written as the fraction so the pooling rule is visible.
PRIOR_INJURY_PREVALENCE_TARGET = 1002 / 1749

# The single source of truth for `b` and the target; `gate_sweep` imports
# them rather than redefining them.
#
# `b` is structural and fixed: prior injury is somewhat likelier in
# low-tolerance runners, modestly so on purpose. It is NOT swept -- leaving
# it free alongside `delta` would make the two unidentifiable against one
# odds-ratio target. It is reported as a sensitivity (-0.5 nominal, 0 and
# -1.0), disclosing that at b = 0 the generator also certifies; `a` is
# re-solved at each `b` reported.
PRIOR_INJURY_B = -0.5

# `a` is the root of `solve_prior_injury_a` in
# `src/data_gen/prior_injury_calibration.py`, rounded to 6 decimal places,
# and `tests/test_prior_injury_draw.py` pins it there. The solve:
#   - target: PRIOR_INJURY_PREVALENCE_TARGET, 1002/1749, the pooled share of
#     van Poppel 2018 (marathon group) and van Middelkoop 2008 (male marathon
#     runners), both self-reported over the previous 12 months;
#   - scale: OBSERVED. The anchors are self-reported, so they already carry
#     recall error; the quantity solved is the expected REPORTED flag, the
#     second element of `prior_injury_flags`;
#   - flip: the misreport the code applies, PRIOR_INJURY_ERROR_FRACTION *
#     PRIOR_INJURY_FLIP_PER_FRACTION * MEASUREMENT_ERROR_SCALE (0.03 as
#     frozen), read from those constants. One `a` serves every flip arm: the
#     flip reads only the stream's second uniform and the true flag only the
#     first, so the true flag is identical in every arm at any `a`;
#   - `b`: PRIOR_INJURY_B, fixed;
#   - population: the generator's, exactly. Tolerance is a standard normal
#     shifted by age and sex as `draw` shifts it, an equal-weight mixture over
#     integer ages in AGE_RANGE and the two sexes, integrated by 100-node
#     Gauss-Hermite quadrature and bisected. No runner is drawn and no seed is
#     read, so no cohort enters the constant.
PRIOR_INJURY_A = 0.292382

PRIOR_INJURY_STREAM = "talaria:prior-injury"


def prior_injury_flags(
    draw_: "LatentDraw",
    index: int,
    seed: int = 0,
    a: float = PRIOR_INJURY_A,
    b: float = PRIOR_INJURY_B,
    error_scale: float = MEASUREMENT_ERROR_SCALE,
    flip_per_fraction: float = PRIOR_INJURY_FLIP_PER_FRACTION,
) -> Tuple[int, int]:
    """
    ``(true, reported)``: the injury that happened and the one on the form.

    Deterministic in ``(index, seed)`` and drawn from a dedicated stream, so
    changing ``a`` or ``b`` moves only this field. The misreport reads that
    stream's second uniform, so a smaller flip rate misreports a subset of
    the same runners and never changes the true flag.
    """
    p = 1.0 / (1.0 + math.exp(-(a + b * draw_.latents["tolerance"])))
    us = _uniforms(f"{PRIOR_INJURY_STREAM}|{seed}|{index}", 2)
    true = 1 if us[0] < p else 0

    # Recall error, as a symmetric misreport. Binary injury recall is
    # near-perfect, so this flips very few records -- but noising the
    # continuous observables while leaving this one exact would be
    # selective de-noising in the direction that helps.
    flip = PRIOR_INJURY_ERROR_FRACTION * flip_per_fraction * error_scale
    if flip > 0.0 and us[1] < flip:
        return true, 1 - true
    return true, true


def prior_injury(
    draw_: "LatentDraw",
    index: int,
    seed: int = 0,
    a: float = PRIOR_INJURY_A,
    b: float = PRIOR_INJURY_B,
    error_scale: float = MEASUREMENT_ERROR_SCALE,
    flip_per_fraction: float = PRIOR_INJURY_FLIP_PER_FRACTION,
) -> int:
    """
    Whether this runner REPORTS a running injury in the previous 12 months.

    This is the intake field: what a form records and a model reads. The
    hazard reads `prior_injury_true`, because a runner who misremembers does
    not thereby acquire prior tissue damage.
    """
    return prior_injury_flags(draw_, index, seed, a, b, error_scale,
                              flip_per_fraction)[1]


def prior_injury_true(
    draw_: "LatentDraw",
    index: int,
    seed: int = 0,
    a: float = PRIOR_INJURY_A,
    b: float = PRIOR_INJURY_B,
) -> int:
    """
    Whether this runner actually had the injury, before recall error.

    The causal parent of the hazard, and for the hazard alone: nothing that
    reaches an intake form, a profile or a model may read it.
    """
    return prior_injury_flags(draw_, index, seed, a, b)[0]
