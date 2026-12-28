"""
Tests for the capacity-relative injury hazard.

The first two tests lock the consistency figures for the exponents ``beta_a`` and ``beta_c``, sign included,
so that an error fails loudly.
"""

from __future__ import annotations

import math

import pytest

from src.data_gen import latent_population
from src.simulation import injury_hazard


# ---------------------------------------------------------------------------
# Consistency anchors
# ---------------------------------------------------------------------------

def test_steady_state_volume_scaling_matches_abrahamson():
    """
    At steady state (w = C), a 9.58x volume gives 3.80x the hazard.

    Abrahamson 2024. This pins beta_c, and pins its sign:
    more absolute volume is *more* hazard, sub-linearly. A negative beta_c
    fails here by a factor of ~15.
    """
    ref = injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=injury_hazard.C_REF_MI)
    big = injury_hazard.RunnerHazardParams(
        lam=1.0, capacity_mi=injury_hazard.C_REF_MI * 9.58
    )
    ratio = (big.weekly_hazard(injury_hazard.C_REF_MI * 9.58, h0=1e-6)
             / ref.weekly_hazard(injury_hazard.C_REF_MI, h0=1e-6))
    assert ratio == pytest.approx(3.80, abs=0.02)


def test_relative_load_doubling_matches_frandsen():
    """
    Doubling w/C at fixed capacity gives 2.28x the hazard.

    Frandsen 2025. This pins beta_a independently of
    beta_c, because capacity is held constant.
    """
    ref = injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=injury_hazard.C_REF_MI)
    ratio = (ref.weekly_hazard(injury_hazard.C_REF_MI * 2, h0=1e-6)
             / ref.weekly_hazard(injury_hazard.C_REF_MI, h0=1e-6))
    assert ratio == pytest.approx(2.28, abs=0.01)


def test_capacity_is_protective_at_fixed_absolute_load():
    """
    At the same *absolute* weekly mileage, the bigger engine is safer.

    The two exponents act on different comparisons, and conflating them is
    easy enough that it is worth pinning both directions:

        log h = beta_a * log w + (beta_c - beta_a) * log C + const

    * at fixed absolute ``w``, the capacity slope is
      ``beta_c - beta_a = -0.599`` -- protective, tested here;
    * at fixed *ratio* ``w/C``, it is ``beta_c = +0.590`` -- harmful,
      which is what the Abrahamson steady-state test above asserts.

    Both are required.
    """
    small = injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=20.0)
    large = injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=50.0)
    assert large.weekly_hazard(30.0, h0=1e-4) < small.weekly_hazard(30.0, h0=1e-4)


def test_more_volume_is_more_hazard_at_fixed_ratio():
    """The other direction: at equal relative load, more volume is riskier."""
    small = injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=20.0)
    large = injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=50.0)
    # Each at 1.3x their own capacity.
    assert large.weekly_hazard(65.0, h0=1e-4) > small.weekly_hazard(26.0, h0=1e-4)


def test_exponent_within_published_interval():
    """beta_a must stay inside Frandsen's reported interval."""
    assert 0.585 <= injury_hazard.BETA_A <= 1.799
    assert injury_hazard.BETA_C > 0.0, "beta_c is positive"


# ---------------------------------------------------------------------------
# Susceptibility
# ---------------------------------------------------------------------------

def test_lambda_dispersion_is_invariant_to_rho():
    """
    SD(log lambda) equals the dispersion for every rho.

    This is why susceptibility is parameterized as
    ``rho * L_tol + sqrt(1 - rho^2) * eps`` rather than as additive noise:
    the combination has unit variance for every rho, so the dispersion
    stays anchored to the sourced interval while rho varies independently. An
    additive form would inflate dispersion out of that interval as rho
    fell, silently breaking the anchor.
    """
    draws = [latent_population.draw(i, seed=0) for i in range(4000)]
    for rho in (0.5, 0.75, 1.0):
        logs = [
            math.log(
                injury_hazard.params_for(d, i, seed=0, dispersion=0.80, rho=rho).lam
            )
            for i, d in enumerate(draws)
        ]
        mean = sum(logs) / len(logs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / len(logs))
        assert sd == pytest.approx(0.80, abs=0.04), f"rho={rho} gave SD {sd}"


def test_rho_one_recovers_tolerance_only():
    """At rho = 1, log lambda is exactly -dispersion * the tolerance latent."""
    d = latent_population.draw(7, seed=0)
    p = injury_hazard.params_for(d, 7, seed=0, dispersion=0.80, rho=1.0)
    assert math.log(p.lam) == pytest.approx(-0.80 * d.latents["tolerance"], abs=1e-12)


def test_epsilon_does_not_perturb_observables():
    """
    Changing rho changes susceptibility and nothing else.

    The idiosyncratic component is drawn from its own hash stream rather
    than from the population draw's uniforms, so adding it cannot shift an
    observable that was already drawn.
    """
    a = latent_population.draw(11, seed=0)
    injury_hazard.params_for(a, 11, seed=0, rho=0.3)
    b = latent_population.draw(11, seed=0)
    assert a.observables == b.observables
    assert a.latents == b.latents


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------

def test_capacity_loads_on_body_and_fitness():
    """
    Capacity is not baseline mileage alone.

    With capacity
    equal to baseline mileage, all between-runner hazard variation was
    lambda, so bounding susceptibility recoverability and matching
    published static-trait discrimination became the same measurement and
    moved in lockstep. A regression to mileage-only would restore that, so
    it is asserted rather than left to the sweep to notice.
    """
    draws = [latent_population.draw(i, seed=0) for i in range(500)]
    ratios = []
    for i, d in enumerate(draws):
        p = injury_hazard.params_for(d, i, seed=0, capacity_scale=1.0)
        ratios.append(p.capacity_mi / d.observables["weekly_mileage_baseline_mi"])
    assert max(ratios) - min(ratios) > 0.5, "capacity collapsed to baseline mileage"


def test_capacity_scale_zero_is_mileage_only():
    """At scale 0 the modifier vanishes, which is the degenerate case."""
    d = latent_population.draw(3, seed=0)
    p = injury_hazard.params_for(d, 3, seed=0, capacity_scale=0.0)
    assert p.capacity_mi == pytest.approx(d.true_baseline_mi, abs=1e-12)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def test_h0_calibrates_to_the_injury_target():
    """
    Bisection hits 8.9% block incidence.

    8.9% is Toresdahl 2020's race-preventing stratum, not the 57.4%
    any-injury figure. The absorbing event here is the one that stops a
    runner reaching the start line.
    """
    from src.data_gen.plan_catalog import VOLUME_MULTIPLIERS

    draws = [latent_population.draw(i, seed=0) for i in range(600)]
    params = [injury_hazard.params_for(d, i, seed=0) for i, d in enumerate(draws)]
    loads = [
        [d.observables["weekly_mileage_baseline_mi"] * m for m in VOLUME_MULTIPLIERS]
        for d in draws
    ]
    h0 = injury_hazard.calibrate_h0(params, loads, target=0.089)
    got = injury_hazard.block_incidence(params, loads, h0=h0)
    assert got == pytest.approx(0.089, abs=1e-4)
    assert 0.0 < h0 < 1.0


def test_zero_load_is_zero_hazard():
    """A lost week carries no training hazard."""
    p = injury_hazard.RunnerHazardParams(lam=2.0, capacity_mi=30.0)
    assert p.weekly_hazard(0.0) == 0.0


# ---------------------------------------------------------------------------
# The vectorized measurement path must agree with the generative model
# ---------------------------------------------------------------------------

def test_vectorized_calibration_agrees_with_scalar_model():
    """
    `gate_sweep`'s numpy path and `injury_hazard`'s scalar path agree.

    The sweep needs a vectorized hazard to calibrate `h0` at n = 300,000,
    but `injury_hazard` stays scalar because it is the generative model the
    simulations call per runner-week. Two implementations of one quantity
    is a standing hazard, so the agreement is asserted rather than assumed.
    """
    import numpy as np

    from src.data_gen.plan_catalog import VOLUME_MULTIPLIERS
    from src.evaluation import gate_sweep

    draws = [latent_population.draw(i, seed=0) for i in range(400)]
    params = [injury_hazard.params_for(d, i, seed=0) for i, d in enumerate(draws)]
    loads = [
        [d.observables["weekly_mileage_baseline_mi"] * m for m in VOLUME_MULTIPLIERS]
        for d in draws
    ]

    matrix = gate_sweep._hazard_matrix(params, loads)
    for h0 in (1e-4, 1e-3, 5e-3):
        fast = gate_sweep._incidence_from_matrix(matrix, h0)
        slow = injury_hazard.block_incidence(params, loads, h0=h0)
        assert fast == pytest.approx(slow, rel=1e-9), f"h0={h0}"

    # `weeks=None` is the like-for-like comparison. `calibrate_h0_fast`
    # defaults to the Toresdahl-matched window while the
    # scalar `calibrate_h0` calibrates over the whole block, so the two
    # solve different equations unless the window is lifted here. The
    # window itself is pinned separately, below.
    h0_fast = gate_sweep.calibrate_h0_fast(matrix, target=0.089, weeks=None)
    h0_slow = injury_hazard.calibrate_h0(params, loads, target=0.089)
    assert h0_fast == pytest.approx(h0_slow, rel=1e-3)


def test_windowed_calibration_is_in_force_by_default():
    """
    The default calibration window must stay the Toresdahl-matched one.

    `calibrate_h0_fast` takes `weeks` as a parameter so the scalar
    agreement test above can compare like with like. That parameter is
    also how the window could be silently dropped, so its default is
    pinned here in two ways: by identity against `CALIBRATION_WEEKS`, and
    by direction -- restricting the observation window to part of a block
    can only require a *larger* per-week hazard to produce the same
    cumulative incidence, so the windowed h0 must exceed the full-block
    one. The direction check is the one that survives someone editing the
    constant.
    """
    import numpy as np

    from src.data_gen.plan_catalog import VOLUME_MULTIPLIERS
    from src.evaluation import gate_sweep

    draws = [latent_population.draw(i, seed=0) for i in range(400)]
    params = [injury_hazard.params_for(d, i, seed=0) for i, d in enumerate(draws)]
    loads = [
        [d.observables["weekly_mileage_baseline_mi"] * m for m in VOLUME_MULTIPLIERS]
        for d in draws
    ]
    matrix = gate_sweep._hazard_matrix(params, loads)

    assert gate_sweep.CALIBRATION_WEEKS == tuple(range(9, 21))

    windowed = gate_sweep.calibrate_h0_fast(matrix, target=0.089)
    explicit = gate_sweep.calibrate_h0_fast(
        matrix, target=0.089, weeks=gate_sweep.CALIBRATION_WEEKS)
    full = gate_sweep.calibrate_h0_fast(matrix, target=0.089, weeks=None)

    assert windowed == pytest.approx(explicit, rel=1e-12), "default is not the window"
    assert windowed > full, (
        "windowed calibration should need a larger h0 than full-block; "
        f"got windowed={windowed:.6g} full={full:.6g}"
    )

    # And the windowed solution must actually hit the target on its window.
    got = gate_sweep._incidence_from_matrix(
        matrix, windowed, weeks=gate_sweep.CALIBRATION_WEEKS)
    assert got == pytest.approx(0.089, abs=1e-4)


def test_vectorized_path_handles_lost_weeks():
    """A zero-load week contributes no hazard on the vectorized path either."""
    from src.evaluation import gate_sweep

    params = [injury_hazard.RunnerHazardParams(lam=1.0, capacity_mi=30.0)]
    loads = [[30.0, 0.0, 30.0]]
    matrix = gate_sweep._hazard_matrix(params, loads)
    assert matrix[0, 1] == 0.0
    assert gate_sweep._incidence_from_matrix(matrix, 1e-3) == pytest.approx(
        injury_hazard.block_incidence(params, loads, h0=1e-3), rel=1e-9
    )


def test_hazard_base_agrees_with_scalar_model_at_delta():
    """
    `gate_sweep._hazard_base` times exp(delta*prior) equals the scalar model.

    The delta search factors `exp(delta*prior_injury)` out of the hazard
    matrix so the expensive part is computed once per cell rather than once
    per bisection step. That factoring is only valid because lambda enters
    multiplicatively, and it is the second place in this codebase where one
    quantity has two implementations -- so the equality is asserted.
    """
    import numpy as np

    from src.evaluation import gate_sweep

    cohort = gate_sweep.build_cohort(300)
    for arm, spec in gate_sweep.ARMS.items():
        prior = (gate_sweep.draw_true_prior_injury(cohort)
                 if spec.causal_corrected
                 else gate_sweep.draw_prior_injury(cohort, spec.flip_per_fraction))
        base = gate_sweep._hazard_base(cohort, prior, 0.80, 0.75, 1.0, spec)
        capacity_mi = cohort.capacity_baseline_mi(spec)

        for delta in (0.0, 0.5, 1.2):
            fast = base * np.exp(delta * prior)[:, None]
            params = [
                injury_hazard.params_for(
                    d, i, seed=gate_sweep.COHORT_SEED, dispersion=0.80, rho=0.75,
                    capacity_scale=1.0, prior_injury=int(prior[i]), delta=delta,
                    capacity_baseline_mi=float(capacity_mi[i]),
                )
                for i, d in enumerate(cohort.draws)
            ]
            slow = gate_sweep._hazard_matrix(params, cohort.load(spec))
            assert np.allclose(fast, slow, rtol=1e-9), f"{arm} delta={delta}"


def test_prior_injury_raises_susceptibility():
    """
    A positive delta makes prior injury a cause of higher hazard.

    Sign check, because the earlier specification had prior injury as a mere
    indicator of the tolerance latent and carried no causal effect at all.
    """
    d = latent_population.draw(5, seed=0)
    without = injury_hazard.params_for(d, 5, seed=0, prior_injury=0, delta=0.8)
    with_pi = injury_hazard.params_for(d, 5, seed=0, prior_injury=1, delta=0.8)
    assert with_pi.lam > without.lam
    assert with_pi.capacity_mi == pytest.approx(without.capacity_mi)


def test_prior_injury_is_independent_of_the_noise_term():
    """
    Prior injury is drawn from latents only, never from lambda or its noise.

    This is the property that makes it a legitimate causal parent rather
    than the sufficient statistic a burn-in-derived variable would be: it
    must carry no information about `eps` or about capacity. Asserted by
    construction -- the draw depends only on the tolerance latent and its
    own hash stream.
    """
    import numpy as np

    from src.evaluation import gate_sweep

    cohort = gate_sweep.build_cohort(1500)
    prior = gate_sweep.draw_prior_injury(cohort)
    eps = np.array([injury_hazard._epsilon(i, 0) for i in range(cohort.size)])
    # Correlation with the unobserved noise should be indistinguishable
    # from zero; 1500 draws gives a standard error near 0.026.
    assert abs(float(np.corrcoef(prior, eps)[0, 1])) < 0.08
