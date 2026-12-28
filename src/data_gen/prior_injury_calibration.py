"""The solver for ``latent_population.PRIOR_INJURY_A``.

``a`` is chosen so that the EXPECTED REPORTED share of ``prior_injury_12mo`` over the generator's population equals
``latent_population.PRIOR_INJURY_PREVALENCE_TARGET``.

- Scale: observed. The quantity is the expected value of the second element of
  ``latent_population.prior_injury_flags`` (the reported flag), because the published figures are self-reported.
- Misreport: the symmetric flip the code applies, ``PRIOR_INJURY_ERROR_FRACTION * PRIOR_INJURY_FLIP_PER_FRACTION *
  MEASUREMENT_ERROR_SCALE``, read from the module at call time; reported share = flip + (1 - 2 flip) * true share.
- ``b``: ``PRIOR_INJURY_B``, fixed, not solved.
- Population: the tolerance latent as ``latent_population.draw`` builds it, a standard normal plus
  ``AGE_DIRECTION * AGE_LOAD_TOLERANCE * (age - mid) / AGE_SD_YEARS`` plus ``SEX_LOAD_TOLERANCE * female``, with each
  integer age in ``AGE_RANGE`` and each sex equally likely. That is an equal-weight mixture of unit-variance normals;
  the share is integrated per component by probabilists' Gauss-Hermite quadrature (100 nodes).
- Root: bisection on [-3, 3] until the bracket is narrower than 1e-13; the midpoint is returned, unrounded.
  The share is strictly increasing in ``a`` while the flip is below 0.5.

No runner is drawn and no seed is read, so no cohort enters the constant. This module imports only
``latent_population`` and numpy; it must not import ``gate_sweep`` or ``injury_hazard``,
and no generator module imports it.
"""
from __future__ import annotations

import math

import numpy as np

from src.data_gen import latent_population as lp

BRACKET = (-3.0, 3.0)
BRACKET_WIDTH = 1e-13
NODES = 100


def _flip() -> float:
    """The misreport probability ``prior_injury_flags`` applies, from the module's constants at call time."""
    flip = lp.PRIOR_INJURY_ERROR_FRACTION * lp.PRIOR_INJURY_FLIP_PER_FRACTION * lp.MEASUREMENT_ERROR_SCALE
    return min(max(flip, 0.0), 1.0)


def _components() -> np.ndarray:
    """The means of the tolerance mixture's equal-weight components, one per (integer age, sex)."""
    lo, hi = lp.AGE_RANGE
    mid = (lo + hi) / 2.0
    mus = []
    for age in range(lo, hi + 1):
        age_sd = (age - mid) / lp.AGE_SD_YEARS
        for female in (0, 1):
            mus.append(lp.AGE_DIRECTION * lp.AGE_LOAD_TOLERANCE * age_sd + lp.SEX_LOAD_TOLERANCE * female)
    return np.asarray(mus, dtype=float)


def _expected_true_share(a: float, nodes: int = NODES) -> float:
    """E[logistic(a + b * tolerance)] over the population: the expected share whose true flag is 1."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2.0 * math.pi)
    z = a + lp.PRIOR_INJURY_B * (_components()[:, None] + x[None, :])
    share = float(np.mean((1.0 / (1.0 + np.exp(-z))) @ w))
    if not math.isfinite(share):
        raise ArithmeticError(f"quadrature at {nodes} nodes gave {share!r}")
    return share


def _expected_reported_share(a: float, nodes: int = NODES) -> float:
    """The expected share whose REPORTED flag is 1: the true share after the symmetric misreport."""
    flip = _flip()
    return flip + (1.0 - 2.0 * flip) * _expected_true_share(a, nodes)


def solve_prior_injury_a(target: float = lp.PRIOR_INJURY_PREVALENCE_TARGET, nodes: int = NODES) -> float:
    """The unrounded ``a`` at which the expected reported share equals ``target``, by bisection."""
    if not _flip() < 0.5:
        raise ValueError(f"flip {_flip()!r}: the reported share is not increasing in a")
    lo, hi = BRACKET
    if not _expected_reported_share(lo, nodes) < target < _expected_reported_share(hi, nodes):
        raise ValueError(f"target {target!r} is not bracketed by a in {BRACKET}")
    while hi - lo >= BRACKET_WIDTH:
        mid = 0.5 * (lo + hi)
        if _expected_reported_share(mid, nodes) < target:
            lo = mid
        else:
            hi = mid
    root = 0.5 * (lo + hi)
    if not math.isfinite(root):
        raise ArithmeticError(f"bisection gave {root!r}")
    return root
