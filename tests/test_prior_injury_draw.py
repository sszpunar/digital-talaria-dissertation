"""``PRIOR_INJURY_A`` is pinned to its saved solver.

The target is ``latent_population.PRIOR_INJURY_PREVALENCE_TARGET = 1002 / 1749``. The solver is
``src.data_gen.prior_injury_calibration.solve_prior_injury_a``: the expected REPORTED share of
``prior_injury_12mo`` over the generator's population, by Gauss-Hermite quadrature, bisected for ``a`` with ``b``
fixed and the misreport rate read from the module's constants. No runner is drawn.
T1  the pin: the constant equals the solver's root rounded to 6 decimal places.
T2  the expected reported share at the pinned constant is within 2e-7 of the target.
T3  the solver reads the constants, not copies: each of six constants moves the root; AGE_DIRECTION = -1 does not
    (the age grid is symmetric about its midpoint).
T4  quadrature equals generator (slow): on ``latent_population.draw(i, seed=0)``, i < 300,000, the mean of each
    runner's true-flag probability at the pinned constant, and the tolerance latent's mean and variance, agree
    with the quadrature's within 4 standard errors computed from the sample.
T5  50, 100 and 200 nodes give roots that agree to 1e-12, and each is finite.
T6  the solve draws nothing: with ``draw`` and ``_uniforms`` made to raise, it still returns.

The calibration module is imported inside each test.
"""
from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from src.data_gen import latent_population as lp

N_DRAWS = 300_000


def cal():
    """The calibration module, imported at call time."""
    return importlib.import_module("src.data_gen.prior_injury_calibration")


# ------------------------------------------------------------------------------------------------------ T1

def test_constant_is_the_solvers_root_to_6dp():
    assert lp.PRIOR_INJURY_A == round(cal().solve_prior_injury_a(), 6)


# ------------------------------------------------------------------------------------------------------ T2

def test_reported_share_at_the_constant_hits_the_target():
    share = cal()._expected_reported_share(lp.PRIOR_INJURY_A)
    assert abs(share - lp.PRIOR_INJURY_PREVALENCE_TARGET) <= 2e-7, share


# ------------------------------------------------------------------------------------------------------ T3

MOVES = {
    "PRIOR_INJURY_FLIP_PER_FRACTION": 1.0,
    "PRIOR_INJURY_ERROR_FRACTION": 0.10,
    "MEASUREMENT_ERROR_SCALE": 0.5,
    "PRIOR_INJURY_B": -1.0,
    "AGE_LOAD_TOLERANCE": -0.30,
    "SEX_LOAD_TOLERANCE": -0.30,
}


@pytest.mark.parametrize("name", sorted(MOVES))
def test_each_constant_moves_the_root(monkeypatch, name):
    base = cal().solve_prior_injury_a()
    assert getattr(lp, name) != MOVES[name]
    monkeypatch.setattr(lp, name, MOVES[name])
    moved = cal().solve_prior_injury_a()
    assert abs(moved - base) > 1e-6, (name, base, moved)


def test_age_direction_does_not_move_the_root(monkeypatch):
    base = cal().solve_prior_injury_a()
    assert lp.AGE_DIRECTION == 1.0
    monkeypatch.setattr(lp, "AGE_DIRECTION", -1.0)
    flipped = cal().solve_prior_injury_a()
    assert abs(flipped - base) < 1e-12, (base, flipped)


# ------------------------------------------------------------------------------------------------------ T4

@pytest.mark.slow
def test_quadrature_equals_the_generator():
    m = cal()
    tol = np.empty(N_DRAWS)
    for i in range(N_DRAWS):
        tol[i] = lp.draw(i, seed=0).latents["tolerance"]
    n = float(N_DRAWS)

    # The tolerance latent: mean and variance against the mixture's.
    mus = m._components()
    mix_mean, mix_var = float(mus.mean()), 1.0 + float(mus.var())
    s_mean, s_var = float(tol.mean()), float(tol.var())
    se_mean = math.sqrt(s_var / n)
    m4 = float(np.mean((tol - s_mean) ** 4))
    se_var = math.sqrt((m4 - s_var ** 2) / n)
    assert abs(s_mean - mix_mean) <= 4.0 * se_mean, (s_mean, mix_mean, se_mean)
    assert abs(s_var - mix_var) <= 4.0 * se_var, (s_var, mix_var, se_var)

    # Each runner's true-flag probability at the pinned constant, against the quadrature's true share.
    p = 1.0 / (1.0 + np.exp(-(lp.PRIOR_INJURY_A + lp.PRIOR_INJURY_B * tol)))
    se_p = math.sqrt(float(p.var()) / n)
    q = m._expected_true_share(lp.PRIOR_INJURY_A)
    assert abs(float(p.mean()) - q) <= 4.0 * se_p, (float(p.mean()), q, se_p)


# ------------------------------------------------------------------------------------------------------ T5

def test_node_counts_agree_and_the_root_is_finite():
    roots = {n: cal().solve_prior_injury_a(nodes=n) for n in (50, 100, 200)}
    assert all(math.isfinite(r) for r in roots.values()), roots
    assert max(roots.values()) - min(roots.values()) <= 1e-12, roots


# ------------------------------------------------------------------------------------------------------ T6

def test_the_solve_draws_nothing(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the solve drew from the generator")

    monkeypatch.setattr(lp, "draw", refuse)
    monkeypatch.setattr(lp, "_uniforms", refuse)
    assert math.isfinite(cal().solve_prior_injury_a())
