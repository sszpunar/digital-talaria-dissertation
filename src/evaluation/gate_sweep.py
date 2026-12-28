"""
Declared sweep for Gate A2 and Gate C.

Run:  python -m src.evaluation.gate_sweep

## What this is for

The acceptance bands and the swept grid are fixed *before* any cell is
measured. This script measures them and reports pass/fail per cell. It
exists in the repository, rather than in a throwaway analysis script, so
that its numbers can be regenerated.

**The bands are constants and are not arguments.** Changing them means
editing the constants below, which shows up in the diff. That is
deliberate.

## The three gates this touches

* **Gate A -- no concentration.** A leak is a route to the answer that
  does not exist in the world being modeled; its signature is
  *concentration*: a label or a single covariate that recovers the
  outcome on its own. So the test is not how well
  the full intake form predicts susceptibility -- in reality it predicts
  it somewhat -- but whether any one covariate, or any pair, carries most
  of that. Published static-trait models need the whole set; a single
  dominant proxy means the generator planted one.

* **Gate C -- static-trait discrimination.** Whole-block AUROC from
  intake covariates alone, against the 0.63--0.69 band. Measured on the
  block outcome, not weekly: comparing a weekly figure against a
  seasonal published one is a category error.

* **Block incidence.** Against the target of 8.9% -- Toresdahl 2020's
  *race-preventing* stratum. Not the 57.4% any-injury figure, which would
  overstate the absorbing event sixfold.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.data_gen import latent_population
from src.data_gen.plan_catalog import VOLUME_MULTIPLIERS
from src.data_gen.profile_generator import stored_intake
from src.simulation import injury_hazard, week_context

# ---------------------------------------------------------------------------
# Declared constants.
# ---------------------------------------------------------------------------

COHORT_SIZE = 3000           # ~216 events at 7.2%; also the experimental n
COHORT_SEED = 0

# The target is matched to the SOURCE'S WINDOW, not the block.
#
# Toresdahl 2020 enrolled runners "twelve weeks before the New York City
# Marathon" and surveyed them "every 2 weeks during the 12-week study
# period" plus once post-race. So 52/720 = 7.2% overuse non-completion is a
# **12-week** incidence, and it is the FINAL twelve weeks -- build, peak and
# taper -- not the first.
#
# Calibrating that figure across a 20-week block would
# under-state the per-week hazard. But extrapolating it to 20 weeks at
# constant hazard is also wrong, and the paper says so itself: "25 (48.1%)
# occurred during a 4-week period between 6 and 2 weeks prior to the race",
# so 33% of the window's exposure carried 48% of its events. A window
# enriched for the peak phase cannot be stretched at a constant rate; the
# closed form 1 - (1-0.072)^(20/12) = 11.5% is an UPPER BOUND.
#
# So `h0` is calibrated on the window the source actually observed -- the
# block's final 12 weeks -- and the 20-week total becomes a *reported
# output* rather than a target. That replaces an assumption with a
# measurement and leaves no free parameter.
INCIDENCE_TARGET = 0.072          # over CALIBRATION_WEEKS, not the block
INCIDENCE_BAND = (0.052, 0.092)

# The source-matched window: the final 12 weeks of the 20-week block.
CALIBRATION_WEEKS = tuple(range(9, 21))   # weeks 9-20 inclusive

# Gate C. The band allows for population breadth and window length.
AUROC_BAND = (0.63, 0.69)

# Gate C2, the leave-prior-injury-out sub-check. With
# `injury_history` removed from the feature set, the remaining covariates
# must land here. This is the check that actually tests the Toresdahl 2023
# null: stripping prior injury drops both published models to roughly
# 0.55-0.58, and Toresdahl 2023 (which collected no prior injury) had power
# to detect single-trait effects down to about 0.56 and found none. Additive
# to Gate C and strictly harder to pass -- it forbids the generator from
# loading realistic total discrimination onto BMI, sleep and flexibility.
AUROC_NO_PRIOR_BAND = (0.53, 0.60)

# External calibration targets for prior injury.
# Imported, not redefined: `latent_population` owns the target, as it owns `b` below.
PRIOR_INJURY_PREVALENCE = latent_population.PRIOR_INJURY_PREVALENCE_TARGET

# Imported, not redefined. `latent_population` owns these so the certified
# population and the generated one cannot drift apart.
PRIOR_INJURY_B = latent_population.PRIOR_INJURY_B

# The odds ratio is met through `delta`, the causal
# channel, and swept over the endorsed range. The headline is
# reported at the LOWEST value that clears certification, never a nominal,
# because this is the only parameter whose effect runs toward the study's
# own conclusion.
SWEEP_PRIOR_INJURY_OR = (2.0, 2.6, 3.0, 3.5, 4.3)
PRIOR_INJURY_OR = 3.0               # reporting default only

# The increment gate replaces a two-sided band on Gate C2. A 0.60 upper bound
# would be a subtraction standing in for a reported reduced model. The
# decomposition identifies the INCREMENT: roughly 0.085 (van Middelkoop, 0.65
# full against ~0.565 reduced) to 0.11 (van Poppel, 0.68 against ~0.57). The
# lower anchor is the threshold.
INCREMENT_MIN = 0.085

# Gate A: max single-covariate out-of-fold univariate
# AUROC for the realized absorbing outcome. Anchored on Wright 2015's
# pooled prior-stress-fracture OR 4.99 -- the only severe-outcome anchor
# available, and ours is a severe absorbing outcome. Derived from
# literature before the statistic was measured on this generator.
A2_MAX_SINGLE_AUROC = 0.682

# Reported ladder, for context rather than pass/fail.
A2_LADDER = (
    (0.587, "at or below Wen 1998, 32-week marathon training, OR 2.02"),
    (0.617, "at or below van Middelkoop 2008 marathon, OR 2.62"),
    (0.668, "at or below van Poppel marathon stratum, OR 4.30"),
    (0.682, "at or below Wright 2015 prior stress fracture, OR 4.99"),
)

# Not gates: retained as diagnostics at the as-studied n only.
DIAG_MAX_SINGLE_SHARE = 0.40
DIAG_MAX_PAIR_SHARE = 0.60

GATE_C_FOLDS = 5             # out-of-fold evaluation, matching the anchors
PLATEAU_N = 300_000          # Gate C is evaluated here

SWEEP_DISPERSION = (0.70, 0.80, 0.90)
SWEEP_RHO = (0.6, 0.75, 0.9)
SWEEP_CAPACITY_SCALE = (0.5, 1.0, 1.5)

# The intake form: what a controller may read at week zero. Prior injury
# last, so Gate C2 can drop it by slicing.
# Age and sex are in the form because the models read them, and because they
# shift the latents and so carry information: the gate must see them.
INTAKE_FEATURES: Tuple[str, ...] = (
    tuple(latent_population.MARGINALS.keys())
    + ("age_years", "is_female", latent_population.PRIOR_INJURY_FIELD)
)
FEATURES_NO_PRIOR: Tuple[str, ...] = (
    tuple(latent_population.MARGINALS.keys()) + ("age_years", "is_female")
)


@dataclass(frozen=True)
class GateSpec:
    """
    What a gate measurement assumes.

    ``causal_corrected``: the hazard reads the true prior-injury flag and
    capacity scales on error-free baseline mileage, so measurement error
    stays in the instrument. Off, both read the observable.

    ``stored_intake``: the gate scores the intake as a RunnerProfile stores
    it, and load follows the stored baseline mileage, because a gate exists
    to certify what the arms receive. Off, it scores the continuous draw.

    ``flip_per_fraction``: the recall-error mapping. It rides with
    ``causal_corrected`` in `ARMS`, and is a field of its own so its effect
    can be removed.
    """

    causal_corrected: bool
    stored_intake: bool
    flip_per_fraction: float


_FLIP = latent_population.PRIOR_INJURY_FLIP_PER_FRACTION
_FLIP_LEGACY = latent_population.PRIOR_INJURY_FLIP_PER_FRACTION_LEGACY

# The 2 x 2 of specifications. Only "both" is the certifying specification;
# the others exist so each correction can be removed by a reader.
ARMS: Dict[str, GateSpec] = {
    "as-coded":                 GateSpec(False, False, _FLIP_LEGACY),
    "causal-corrected":         GateSpec(True, False, _FLIP),
    "representation-specified": GateSpec(False, True, _FLIP_LEGACY),
    "both":                     GateSpec(True, True, _FLIP),
}
CERTIFYING_SPEC = ARMS["both"]


# ---------------------------------------------------------------------------
# Least squares and AUROC, written out rather than imported
# ---------------------------------------------------------------------------

def r_squared(x_rows, y) -> float:
    """R^2 of an OLS fit of y on x_rows, with an intercept.

    Columns are standardized first so the normal equations stay
    well-conditioned across features whose scales differ by two orders of
    magnitude (resting HR in bpm against sleep quality on a 1-5 scale).
    """
    x = np.asarray(x_rows, dtype=float)
    y = np.asarray(y, dtype=float)
    d = _design(x)
    beta, *_ = np.linalg.lstsq(d, y, rcond=None)
    resid = y - d @ beta
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float((resid ** 2).sum()) / sst if sst > 1e-18 else 0.0


def auroc(scores, labels) -> float:
    """AUROC by rank sum, with ties taking the mean rank."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return (ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)


def _design(x: "np.ndarray") -> "np.ndarray":
    """Design matrix with intercept, columns standardized."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return np.column_stack([np.ones(len(x)), (x - mu) / sd])


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------

@dataclass
class Cohort:
    """
    The cohort, with the cell-invariant work cached.

    Three quantities are recomputed identically for every sweep cell unless
    they are cached, and at n = 300,000 they are Python-level loops over
    hash streams that cost more than all the logistic fits combined:

    * `eps`, the idiosyncratic susceptibility component -- depends only on
      (index, seed);
    * `prior`, the prior-injury indicator -- depends only on the tolerance
      latent, `b` and the prevalence target, none of which vary by cell;
    * the continuous columns of the intake form.

    Caching them cut a plateau cell from roughly 25s to 11s, which is what
    made the full 27-cell x 5-OR grid affordable.
    """

    draws: List[latent_population.LatentDraw]
    loads: List[List[float]]          # executed miles per week, per runner

    # The seed this cohort was drawn at. Every seed-dependent draw below
    # must read THIS, not the module constant: `build_cohort` varied the
    # latents and the executed-load-multiplier stream by seed while `eps`, the
    # prior-injury draw and the diagnostic params stayed pinned to the
    # module default, so a multi-seed run shared its susceptibility
    # residual and its prior-injury assignment across every "replicate"
    # and would understate the between-seed spread.
    seed: int = COHORT_SEED

    _eps:   Optional["np.ndarray"] = None
    _prior: Dict[float, "np.ndarray"] = field(default_factory=dict)
    _prior_true: Optional["np.ndarray"] = None
    _cont:  Optional[List[List[float]]] = None
    _stored: Optional[List[List[float]]] = None
    _w:     Optional["np.ndarray"] = None
    _lat:   Optional[Dict[str, "np.ndarray"]] = None

    @property
    def size(self) -> int:
        return len(self.draws)

    @property
    def eps(self) -> "np.ndarray":
        if self._eps is None:
            self._eps = np.array([
                injury_hazard._epsilon(i, self.seed)
                for i in range(self.size)])
        return self._eps

    @property
    def latents(self) -> Dict[str, "np.ndarray"]:
        if self._lat is None:
            self._lat = {
                k: np.array([d.latents[k] for d in self.draws])
                for k in latent_population.LATENTS
            }
        return self._lat

    @property
    def w(self) -> "np.ndarray":
        if self._w is None:
            self._w = np.asarray(self.loads, dtype=float)
        return self._w

    @property
    def cont(self) -> List[List[float]]:
        """The intake form minus prior injury, including age and sex."""
        if self._cont is None:
            names = tuple(latent_population.MARGINALS.keys())
            self._cont = [
                [d.observables[f] for f in names]
                + [float(d.age_years), float(d.is_female)]
                for d in self.draws
            ]
        return self._cont

    @property
    def stored(self) -> List[List[float]]:
        """`cont` as a RunnerProfile stores it, in the same column order."""
        if self._stored is None:
            names = tuple(latent_population.MARGINALS.keys())
            rows = []
            for d in self.draws:
                held = stored_intake(d.observables)
                rows.append([float(held[f]) for f in names]
                            + [float(d.age_years), float(d.is_female)])
            self._stored = rows
        return self._stored

    def intake(self, spec: GateSpec) -> List[List[float]]:
        """The intake form minus prior injury, as this spec scores it."""
        return self.stored if spec.stored_intake else self.cont

    def reported_baseline_mi(self, spec: GateSpec) -> "np.ndarray":
        """Baseline mileage on the intake form, as this spec scores it."""
        names = tuple(latent_population.MARGINALS.keys())
        j = names.index("weekly_mileage_baseline_mi")
        return np.array([row[j] for row in self.intake(spec)], dtype=float)

    def capacity_baseline_mi(self, spec: GateSpec) -> "np.ndarray":
        """The mileage capacity scales on."""
        if spec.causal_corrected:
            return np.array([d.true_baseline_mi for d in self.draws])
        return self.reported_baseline_mi(spec)

    def load(self, spec: GateSpec) -> "np.ndarray":
        """
        Executed miles per week under this spec.

        Load is prescribed from the baseline a runner reports, so neither
        correction moves it off the reported value; the stored
        representation only rounds it.
        """
        if not spec.stored_intake:
            return self.w
        cont = self.reported_baseline_mi(ARMS["as-coded"])
        return self.w * (self.reported_baseline_mi(spec) / cont)[:, None]

    def features(self, a: float, b: float) -> List[List[float]]:
        """
        The intake form, with prior injury drawn at these coefficients.

        Delegates the continuous columns to `cont` rather than rebuilding
        them: FEATURES_NO_PRIOR ends in `age_years` and `is_female`, which are
        attributes of the draw and not keys of `observables`.
        """
        rows = [list(row) for row in self.cont]
        for i, (row, d) in enumerate(zip(rows, self.draws)):
            row.append(float(latent_population.prior_injury(
                d, i, seed=self.seed, a=a, b=b)))
        return rows


def build_cohort(size: int = COHORT_SIZE, seed: int = COHORT_SEED) -> Cohort:
    """
    Draw the cohort and its executed-load trajectories.

    Executed load is the prescribed open-loop ramp scaled by the exogenous
    executed-load multiplier of that runner-week (week_context's
    ``executed_load_multiplier``). The ramp is the real
    ``VOLUME_MULTIPLIERS`` rather than a stand-in, so the hazard the gates
    see is the hazard the simulations will see.

    Adherence is deliberately *not* applied here. Adherence responds to
    the plan, so including it would make the gate measurement depend on a
    controller, and these gates are properties of the generator.
    """
    draws = [latent_population.draw(i, seed=seed) for i in range(size)]
    loads: List[List[float]] = []
    for i, d in enumerate(draws):
        base = d.observables["weekly_mileage_baseline_mi"]
        runner_id = f"gate-{seed}-{i}"
        row = []
        for w, mult in enumerate(VOLUME_MULTIPLIERS, start=1):
            ctx = week_context.week_context(runner_id, w)
            row.append(base * mult * ctx.executed_load_multiplier)
        loads.append(row)
    return Cohort(draws=draws, loads=loads, seed=seed)


# ---------------------------------------------------------------------------
# Vectorized calibration
# ---------------------------------------------------------------------------

def _hazard_matrix(
    params: Sequence[injury_hazard.RunnerHazardParams],
    loads: Sequence[Sequence[float]],
) -> "np.ndarray":
    """
    The h0-free part of the hazard, as a runners-by-weeks array.

    ``h = h0 * lambda * (C/C_ref)^beta_c * (w/C)^beta_a``, so everything
    but ``h0`` can be computed once and reused across bisection steps.
    This exists purely for speed: ``injury_hazard`` stays scalar because it
    is the generative model the simulations call per runner-week, and the
    agreement between the two is asserted in the test suite rather than
    assumed.
    """
    lam = np.array([p.lam for p in params], dtype=float)
    cap = np.array([p.capacity_mi for p in params], dtype=float)
    w = np.asarray(loads, dtype=float)
    level = lam * (cap / injury_hazard.C_REF_MI) ** injury_hazard.BETA_C
    ratio = (w / cap[:, None]) ** injury_hazard.BETA_A
    return level[:, None] * ratio


def _incidence_from_matrix(
    matrix: "np.ndarray",
    h0: float,
    weeks: Optional[Tuple[int, ...]] = None,
) -> float:
    """
    Incidence at this h0, as 1 - prod(1 - h) averaged over runners.

    With `weeks`, restricted to those week numbers (1-indexed) so the figure
    is comparable to a source that observed only part of a block. Note this
    is incidence *within* the window among runners uninjured at its start
    only if the window starts at week 1; for a later window it is the
    probability of the event occurring during those weeks, which is the
    quantity Toresdahl measured (enrollment was injury-free at t=0, twelve
    weeks out).
    """
    h = np.clip(h0 * matrix, 0.0, 1.0)
    if weeks is not None:
        idx = [w - 1 for w in weeks]
        h = h[:, idx]
    return float((1.0 - np.prod(1.0 - h, axis=1)).mean())


def calibrate_h0_fast(
    matrix: "np.ndarray",
    target: float = INCIDENCE_TARGET,
    weeks: Optional[Tuple[int, ...]] = CALIBRATION_WEEKS,
    tol: float = 1e-5,
    max_iter: int = 45,
) -> float:
    """
    Bisect h0 in log space to the incidence target.

    Tolerance and iteration cap are set to the precision actually reported
    (four decimals on incidence), not to machine precision. This matters
    because `calibrate_delta` calls this once per outer step, so the inner
    loop runs a few hundred times per sweep cell over a 300,000 x 20 array;
    the earlier 1e-6/80 settings spent roughly 9s a cell to refine digits
    that are never printed. Verified to leave every reported figure of the
    certifying cell unchanged.

    `weeks` defaults to the Toresdahl-matched window, which is what the
    sweep calibrates against. It is a parameter rather than a constant read
    from inside the body because the scalar model in `injury_hazard`
    calibrates over the whole block: with the window hardwired here the two
    paths would solve different equations, so the test pinning them together
    could not pass. Pass `weeks=None`
    to calibrate over the full block and compare like with like.
    """
    lo, hi = 1e-10, 1.0
    mid = math.sqrt(lo * hi)
    for _ in range(max_iter):
        mid = math.sqrt(lo * hi)
        got = _incidence_from_matrix(matrix, mid, weeks=weeks)
        if abs(got - target) < tol:
            return mid
        if got < target:
            lo = mid
        else:
            hi = mid
    return mid


def _block_risks(matrix: "np.ndarray", h0: float) -> "np.ndarray":
    h = np.clip(h0 * matrix, 0.0, 1.0)
    return 1.0 - np.prod(1.0 - h, axis=1)


# ---------------------------------------------------------------------------
# Prior-injury calibration
# ---------------------------------------------------------------------------

def _prior_injury_or(
    prior: "np.ndarray",
    risks: "np.ndarray",
) -> float:
    """
    Odds ratio of the absorbing outcome given prior injury.

    Computed from expected block risks rather than from one Bernoulli draw
    of the outcome, so the calibration target is hit without Monte Carlo
    noise. The exposure is the realized binary, because that is what an
    intake form records.
    """
    one, zero = prior == 1, prior == 0
    if not one.any() or not zero.any():
        return float("nan")
    p1, p0 = float(risks[one].mean()), float(risks[zero].mean())
    if min(p1, p0) <= 0.0 or max(p1, p0) >= 1.0:
        return float("nan")
    return (p1 / (1.0 - p1)) / (p0 / (1.0 - p0))


def draw_prior_injury(
    cohort: Cohort,
    flip_per_fraction: float = latent_population.PRIOR_INJURY_FLIP_PER_FRACTION,
) -> "np.ndarray":
    """
    REPORTED prior injury, delegated to `latent_population.prior_injury`.

    This deliberately calls the same function `profile_generator` calls,
    This deliberately calls the same function `profile_generator` calls,
    rather than reimplementing the draw here. A second implementation can
    drift from the first, so that the certified population is not the
    population the experiments would simulate, which makes a certification
    worthless in a way that is invisible from the certification itself.
    Delegating is the only structural fix.

    Drawn from the latents alone and before any hazard exists, so it carries
    no information about the susceptibility noise term or about capacity --
    the property that makes it a legitimate causal parent rather than the
    sufficient statistic a burn-in-derived variable would be.
    """
    if flip_per_fraction not in cohort._prior:
        cohort._prior[flip_per_fraction] = np.array([
            latent_population.prior_injury(
                d, i, seed=cohort.seed, flip_per_fraction=flip_per_fraction)
            for i, d in enumerate(cohort.draws)
        ], dtype=int)
    return cohort._prior[flip_per_fraction]


def draw_true_prior_injury(cohort: Cohort) -> "np.ndarray":
    """
    The true flag, for the hazard only.

    Same delegation and same stream as `draw_prior_injury`, so the two
    arrays differ exactly where a runner misreported.
    """
    if cohort._prior_true is None:
        cohort._prior_true = np.array([
            latent_population.prior_injury_true(d, i, seed=cohort.seed)
            for i, d in enumerate(cohort.draws)
        ], dtype=int)
    return cohort._prior_true


def _hazard_base(
    cohort: Cohort,
    prior: "np.ndarray",
    dispersion: float,
    rho: float,
    cap_scale: float,
    spec: GateSpec = CERTIFYING_SPEC,
) -> "np.ndarray":
    """
    The hazard matrix at delta = 0, with h0 factored out.

    `delta` enters the hazard purely multiplicatively:

        h      = lambda * h0 * (w/C)^beta_a * (C/C_ref)^beta_c
        lambda = exp(-sigma*signal) * exp(delta*prior_injury)

    so `exp(delta*prior)` factors out of the whole matrix, and the
    expensive part can be computed once per cell rather than once per
    bisection step. That is what makes the delta search affordable at
    plateau n.

    `prior` is accepted but unused: it is the caller's handle on the
    factored-out term, kept in the signature so the two halves of the
    factorization stay visibly paired at the call site.

    Agreement with `injury_hazard`'s scalar model is asserted in the test
    suite rather than assumed.
    """
    lat = cohort.latents
    tol, fit, body = lat["tolerance"], lat["fitness"], lat["body"]
    base_mi = cohort.capacity_baseline_mi(spec)
    eps = cohort.eps

    signal = rho * tol + math.sqrt(max(1.0 - rho * rho, 0.0)) * eps
    lam0 = np.exp(-dispersion * signal)

    modifier = np.exp(cap_scale * (
        injury_hazard.CAPACITY_LOAD_FITNESS * fit
        - injury_hazard.CAPACITY_LOAD_BODY * body))
    capacity = base_mi * modifier

    level = lam0 * (capacity / injury_hazard.C_REF_MI) ** injury_hazard.BETA_C
    ratio = (cohort.load(spec) / capacity[:, None]) ** injury_hazard.BETA_A
    return level[:, None] * ratio


def _risks_at_delta(
    base: "np.ndarray",
    prior: "np.ndarray",
    delta: float,
) -> Tuple["np.ndarray", float]:
    """Block risks and the calibrated h0 at this delta."""
    matrix = base * np.exp(delta * prior)[:, None]
    h0 = calibrate_h0_fast(matrix, target=INCIDENCE_TARGET)
    return _block_risks(matrix, h0), h0


def calibrate_delta(
    base: "np.ndarray",
    prior: "np.ndarray",
    target_or: float,
    iters: int = 20,
    reported: Optional["np.ndarray"] = None,
) -> Tuple[float, "np.ndarray", float, float]:
    """
    Solve `delta` for the target odds ratio.

    `prior` is the flag the hazard reads. `reported` is the flag the odds
    ratio is measured on, and defaults to `prior`. They differ under the
    causal correction: the published ORs are estimated on self-report, so
    the target stays on the reported field while delta acts on the true one.

    Nested bisection: `delta` outer, `h0` inner, because changing `delta`
    changes incidence and `h0` must be re-fitted to the 7.2% target at every
    step or the odds ratio would be read off a mis-calibrated hazard.

    `delta` is solved to an externally endorsed target, never chosen, and
    never adjusted to obtain a Gate C pass.
    """
    read = prior if reported is None else reported
    lo, hi = 0.0, 4.0
    best = (0.0, None, 0.0, float("nan"))
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        risks, h0 = _risks_at_delta(base, prior, mid)
        got = _prior_injury_or(read, risks)
        best = (mid, risks, h0, got)
        if not math.isfinite(got):
            hi = mid
            continue
        if abs(got - target_or) < 1e-4:
            break
        if got < target_or:
            lo = mid
        else:
            hi = mid
    return best


# ---------------------------------------------------------------------------
# One sweep cell
# ---------------------------------------------------------------------------

@dataclass
class CellResult:
    dispersion:  float
    rho:         float
    cap_scale:   float
    h0:          float
    incidence:   float          # over CALIBRATION_WEEKS (the source's window)
    block_incidence: float      # over the full 20 weeks, a reported output
    peak_share:  float          # share of events in weeks 15-18, vs 48.1%
    auroc:       float          # achieved, out-of-fold: the Gate C criterion
    auroc_ceil:  float          # oracle static-trait, for context only
    auroc_no_prior: float       # Gate C2: the 14 covariates without prior injury
    prior_or:    float          # solved calibration target, achieved value
    prior_prev:  float
    delta:       float          # solved, never hand-set
    a2_auroc:    float          # max single-covariate OOF AUROC: Gate A
    a2_feature:  str
    a2_per:      Dict[str, float]  # Gate A's AUROC for every intake covariate
    lam_r2:      float           # diagnostics below; withdrawn as gates
    max_single:  float
    max_pair:    float
    top_single:  str
    top_pair:    Tuple[str, str]

    @property
    def single_share(self) -> float:
        return self.max_single / self.lam_r2 if self.lam_r2 > 1e-9 else 0.0

    @property
    def pair_share(self) -> float:
        return self.max_pair / self.lam_r2 if self.lam_r2 > 1e-9 else 0.0

    @property
    def passes_a2(self) -> bool:
        """An absolute bound on the same estimand as Gate C."""
        return self.a2_auroc <= A2_MAX_SINGLE_AUROC

    @property
    def passes_c(self) -> bool:
        return AUROC_BAND[0] <= self.auroc <= AUROC_BAND[1]

    @property
    def increment(self) -> float:
        """Incremental AUROC carried by prior injury alone."""
        return self.auroc - self.auroc_no_prior

    @property
    def passes_increment(self) -> bool:
        """Replaces Gate C2's two-sided band."""
        return self.increment >= INCREMENT_MIN

    @property
    def passes_incidence(self) -> bool:
        return INCIDENCE_BAND[0] <= self.incidence <= INCIDENCE_BAND[1]

    @property
    def in_c2_band(self) -> bool:
        """
        Diagnostic only -- Gate C2 is withdrawn and does not gate.

        The band is a two-sided one on the no-prior-injury AUROC. The
        increment gate is used instead, because the band's anchoring is a
        subtraction standing in for a reported reduced model. The agreement
        between the two is still reported, so the band survives as a
        diagnostic and is named here so it cannot be mistaken for a gate.
        """
        return (AUROC_NO_PRIOR_BAND[0]
                <= self.auroc_no_prior
                <= AUROC_NO_PRIOR_BAND[1])

    @property
    def passes(self) -> bool:
        return cell_clears(self.auroc, self.increment,
                           self.a2_auroc, self.incidence)


def cell_clears(auroc: float, increment: float, a2_auroc: float,
                incidence: float) -> bool:
    """
    The joint gate verdict, as four conditions.

    Single source of truth, so a driver reporting over seeds cannot
    disagree with `CellResult.passes`. Reimplementing a verdict is how
    certified and simulated figures diverge.

    Gate C2's band is deliberately absent. It is reported as a
    diagnostic and is not a gate.
    """
    return (a2_auroc <= A2_MAX_SINGLE_AUROC
            and AUROC_BAND[0] <= auroc <= AUROC_BAND[1]
            and increment >= INCREMENT_MIN
            and INCIDENCE_BAND[0] <= incidence <= INCIDENCE_BAND[1])


def _block_risk(
    params: injury_hazard.RunnerHazardParams,
    loads: Sequence[float],
    h0: float,
) -> float:
    """Probability this runner suffers the absorbing event in the block."""
    survive = 1.0
    for w in loads:
        survive *= 1.0 - params.weekly_hazard(w, h0=h0)
    return 1.0 - survive


def run_cell(
    cohort: Cohort,
    dispersion: float,
    rho: float,
    cap_scale: float,
    diagnostics: bool = True,
    prior_or_target: float = PRIOR_INJURY_OR,
    spec: GateSpec = CERTIFYING_SPEC,
) -> CellResult:
    """
    Measure one sweep cell against the declared criteria.

    Order matters: prior injury is
    drawn from the latents first, then `delta` is solved so its odds ratio
    hits the external target, and only then does the hazard exist. Prior
    injury is therefore a cause of susceptibility rather than a readout of
    it.

    ``diagnostics`` controls only the withdrawn share statistics, which cost
    91 regressions and are reported at the as-studied n alone.

    ``spec`` is the measurement specification. Two flags exist under it:
    ``cause`` multiplies the hazard and ``prior`` is what the form records,
    and every line below reads the one it means.
    """
    prior = draw_prior_injury(cohort, spec.flip_per_fraction)
    cause = draw_true_prior_injury(cohort) if spec.causal_corrected else prior
    base = _hazard_base(cohort, cause, dispersion, rho, cap_scale, spec)
    delta, risks, h0, prior_or = calibrate_delta(
        base, cause, prior_or_target, reported=prior)
    incidence = _incidence_from_matrix(
        base * np.exp(delta * cause)[:, None], h0, weeks=CALIBRATION_WEEKS)
    block_incidence = float(risks.mean())

    # Free validation check against the source's own hazard shape.
    # Toresdahl reports 48.1% of overuse events in the 4 weeks from 6 to 2
    # before the race -- weeks 15-18 of a 20-week block. Nothing is tuned to
    # this; it is reported and either agrees or does not.
    _m = base * np.exp(delta * cause)[:, None]
    _h = np.clip(h0 * _m, 0.0, 1.0)
    _surv = np.cumprod(1.0 - _h, axis=1)
    _prev = np.concatenate([np.ones((len(_h), 1)), _surv[:, :-1]], axis=1)
    _events = (_prev * _h).sum(axis=0)
    peak_share = float(_events[14:18].sum() / max(_events.sum(), 1e-12))

    labels = _realize(risks, cohort.seed)

    features = [row + [float(prior[i])]
                for i, row in enumerate(cohort.intake(spec))]

    gate_c = auroc(_achieved_static_score(features, labels), labels)
    gate_c_ceil = auroc(_oracle_static_score(features, risks), labels)

    no_prior = [row[:-1] for row in features]
    gate_c2 = auroc(_achieved_static_score(no_prior, labels), labels)

    a2_auroc, a2_feature, a2_per = _max_single_covariate_auroc(features, labels)

    # Diagnostics, not gates: how recoverable is the
    # constitutional part of susceptibility, and is that concentrated?
    params = [
        injury_hazard.params_for(
            d, i, seed=cohort.seed, dispersion=dispersion, rho=rho,
            capacity_scale=cap_scale, prior_injury=int(cause[i]), delta=delta,
        )
        for i, d in enumerate(cohort.draws)
    ]
    log_lam = [math.log(p.lam) for p in params]
    full_r2 = r_squared(features, log_lam)

    singles: Dict[str, float] = {}
    for j, name in enumerate(INTAKE_FEATURES):
        singles[name] = r_squared([[row[j]] for row in features], log_lam)
    top_single = max(singles, key=lambda k: singles[k])

    best_pair, best_pair_r2 = (INTAKE_FEATURES[0], INTAKE_FEATURES[1]), -1.0
    if diagnostics:
        for a, b in itertools.combinations(range(len(INTAKE_FEATURES)), 2):
            r2 = r_squared([[row[a], row[b]] for row in features], log_lam)
            if r2 > best_pair_r2:
                best_pair_r2 = r2
                best_pair = (INTAKE_FEATURES[a], INTAKE_FEATURES[b])

    return CellResult(
        dispersion=dispersion, rho=rho, cap_scale=cap_scale, h0=h0,
        incidence=incidence, block_incidence=block_incidence,
        peak_share=peak_share, auroc=gate_c, auroc_ceil=gate_c_ceil,
        auroc_no_prior=gate_c2, prior_or=prior_or,
        prior_prev=float(prior.mean()), delta=delta,
        a2_auroc=a2_auroc, a2_feature=a2_feature, a2_per=a2_per,
        lam_r2=full_r2,
        max_single=singles[top_single], max_pair=best_pair_r2,
        top_single=top_single, top_pair=best_pair,
    )


LABEL_STREAM = "talaria:gate-label"


def _realize(risks: Sequence[float], seed: int) -> List[int]:
    """
    Turn block risks into labels on a per-seed stream.

    Hash-derived so the label of runner i does not depend on the cohort
    size or on which cell is being measured. That property is what makes
    cells comparable and is deliberately kept.

    The key folds in `seed`, following the house
    `{STREAM}|{seed}|{index}` convention. Without the seed segment a
    multi-seed run would vary the cohort but reuse ONE outcome coin-flip
    stream, so a between-seed SD would measure the cohort draw alone and
    omit the realization entirely.
    """
    out = []
    for i, r in enumerate(risks):
        u = latent_population._uniforms(f"{LABEL_STREAM}|{seed}|{i}", 1)[0]
        out.append(1 if u < r else 0)
    return out


def _logistic_fit(d, labels, ridge: float = 1e-3, iters: int = 25):
    """Logistic regression by IRLS, with a small ridge for separation.

    The ridge is what published models get from their own shrinkage or
    penalization; without it a 14-covariate fit on ~210 training events
    occasionally separates and the coefficients run away.
    """
    y = np.asarray(labels, dtype=float)
    p = d.shape[1]
    beta = np.zeros(p)
    eye = ridge * np.eye(p)
    for _ in range(iters):
        eta = np.clip(d @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-6, None)
        z = eta + (y - mu) / w
        dw = d * w[:, None]
        new = np.linalg.solve(d.T @ dw + eye, dw.T @ z)
        shift = float(np.abs(new - beta).max())
        beta = new
        if shift < 1e-8:
            break
    return beta


def _oracle_static_score(features, risks):
    """The ceiling: a static-trait model fitted on the *true* log block risk.

    This is the discrimination the generator affords in principle. It is
    reported for context and is **not** the Gate C criterion, because
    published AUROCs are achieved figures rather than ceilings and the two
    are not comparable.
    """
    d = _design(np.asarray(features, dtype=float))
    y = np.log(np.maximum(np.asarray(risks, dtype=float), 1e-12))
    beta, *_ = np.linalg.lstsq(d, y, rcond=None)
    return d @ beta


def _achieved_static_score(features, labels, folds: int = GATE_C_FOLDS):
    """Out-of-fold predictions from a static-trait model fitted on labels.

    This is the Gate C criterion. It matches how the published anchors
    were produced -- a model fitted to observed binary outcomes and
    evaluated on held-out runners (van Poppel 2016/2018 used split-sample
    and bootstrap validation) -- so the comparison is like for like.

    Fitting on the true risk instead would measure a ceiling, which is
    always higher than any achieved figure and is not what 0.63 to 0.69
    denotes.
    """
    d = _design(np.asarray(features, dtype=float))
    y = np.asarray(labels, dtype=int)
    idx = np.arange(len(y))
    out = np.zeros(len(y))
    for f in range(folds):
        te = idx % folds == f
        tr = ~te
        if y[tr].sum() < 5:
            continue
        beta = _logistic_fit(d[tr], y[tr])
        out[te] = d[te] @ beta
    return out


def _max_single_covariate_auroc(features, labels, folds: int = GATE_C_FOLDS):
    """
    Gate A: the most predictive single covariate, out of fold.

    Each covariate is fitted alone, on labels, and scored on held-out
    runners -- the same estimand as Gate C, so the two gates are a joint
    ceiling and a per-covariate maximum on one measurement. That is what
    makes the published odds ratios usable as a bound: an absolute bound on
    lambda-R^2 would need the share of residual variance that is genuine
    susceptibility heterogeneity, which is unidentified.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    idx = np.arange(len(y))
    best, best_name = -1.0, ""
    per: Dict[str, float] = {}
    for j, name in enumerate(INTAKE_FEATURES):
        d = _design(x[:, [j]])
        out = np.zeros(len(y))
        for f in range(folds):
            te = idx % folds == f
            tr = ~te
            if y[tr].sum() < 5:
                continue
            beta = _logistic_fit(d[tr], y[tr])
            out[te] = d[te] @ beta
        a = auroc(out, y)
        # A covariate that is protective discriminates just as well; the
        # gate is about strength of association, not its direction.
        a = max(a, 1.0 - a)
        per[name] = a
        if a > best:
            best, best_name = a, name
    return best, best_name, per


def ladder_reading(value: float) -> str:
    """Where a measured max-single-covariate AUROC sits among the anchors."""
    for bound, text in A2_LADDER:
        if value <= bound:
            return text
    return "exceeds every published single-predictor anchor"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    The declared sweep.

    Gate C is evaluated at the plateau n. The main grid runs at the nominal
    prior-injury odds ratio; the odds-ratio sweep runs separately at the
    nominal cell, so the grid stays 27 cells rather than 81.
    """
    import sys
    plateau = "--as-studied" not in sys.argv
    n = PLATEAU_N if plateau else COHORT_SIZE

    cohort = build_cohort(n)
    print(f"Cohort {cohort.size} "
          f"({'plateau' if plateau else 'as-studied'}), "
          f"ramp = VOLUME_MULTIPLIERS, executed_load_multiplier = week_context")
    print(f"Thresholds: Gate C {AUROC_BAND}, "
          f"Gate C2 (no prior injury) {AUROC_NO_PRIOR_BAND}, "
          f"incidence {INCIDENCE_BAND}, Gate A <= {A2_MAX_SINGLE_AUROC}")
    print(f"Prior injury: prevalence {PRIOR_INJURY_PREVALENCE}, "
          f"OR {PRIOR_INJURY_OR} nominal\n")

    header = (f"{'disp':>5} {'rho':>5} {'cap':>5} {'incid':>7} "
              f"{'GateC':>7} {'C2':>6} {'GateA':>6} {'OR':>5} {'prev':>5} "
              f"{'A2':>3} {'C':>3} {'C2':>3} {'inc':>4} {'PASS':>5}")
    print(header)
    print("-" * len(header))

    results: List[CellResult] = []
    for disp, rho, cap in itertools.product(
            SWEEP_DISPERSION, SWEEP_RHO, SWEEP_CAPACITY_SCALE):
        r = run_cell(cohort, disp, rho, cap, diagnostics=not plateau)
        results.append(r)
        print(f"{r.dispersion:5.2f} {r.rho:5.2f} {r.cap_scale:5.2f} "
              f"{r.incidence:7.4f} {r.auroc:7.4f} {r.auroc_no_prior:6.3f} "
              f"{r.a2_auroc:6.3f} {r.prior_or:5.2f} {r.prior_prev:5.2f} "
              f"{'ok' if r.passes_a2 else 'NO':>3} "
              f"{'ok' if r.passes_c else 'NO':>3} "
              f"{'in' if r.in_c2_band else 'out':>3} "
              f"{'ok' if r.passes_incidence else 'NO':>4} "
              f"{'YES' if r.passes else '':>5}")
        sys.stdout.flush()

    passing = [r for r in results if r.passes]
    print(f"\n{len(passing)} of {len(results)} cells pass all criteria.")
    for r in passing:
        print(f"  dispersion={r.dispersion}, rho={r.rho}, "
              f"capacity_scale={r.cap_scale}: Gate C {r.auroc:.4f}, "
              f"C2 {r.auroc_no_prior:.4f}, Gate A {r.a2_auroc:.4f}")
    if not passing:
        print("  No cell passes. As declared, this means the")
        print("  generator is misspecified and is reported as such. The")
        print("  bands do not move.")

    if results:
        hi = max(results, key=lambda r: r.a2_auroc)
        print(f"\nGate A worst cell: {hi.a2_feature} at "
              f"{hi.a2_auroc:.4f} -- {ladder_reading(hi.a2_auroc)}")
        if hi.a2_auroc > A2_MAX_SINGLE_AUROC:
            print("  Declared response: recalibrate prior injury "
                  "DOWN. The gate is never raised.")


if __name__ == "__main__":
    main()
