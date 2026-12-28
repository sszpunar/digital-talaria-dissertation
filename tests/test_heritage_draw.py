"""
The HERITAGE gain is drawn by inverse
CDF, one uniform from the runner's physiology stream whatever the floor.

A rejection sampler's draw count
depends on the floor, so a swept floor would re-draw unrelated traits for some runners.

Thresholds: the distribution test passes when the Kolmogorov-Smirnov
statistic of N = 200,000 fixed-seed draws against scipy.stats.truncnorm is below KS_CRIT = 1.95 / sqrt(N) (about
0.0044, the 0.001 level), and the sample mean is within 4 standard errors of the truncated normal's mean. A passing
test is not a proof of the distribution; a plant that changes it must fail.

Every test that can fail on a plant has its plant below it, run as a test: the checked property is evaluated with a
planted helper and must raise AssertionError.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import stats

from src.simulation import ground_truth_physiology as gt

SEED = 20261202
N_RUNNERS = 3000
FLOORS = (50.0, 100.0, 150.0)
N_DIST = 200_000
KS_CRIT = 1.95 / math.sqrt(N_DIST)
MEAN_SE = 4.0
MEAN, SD, LO, HI = gt.HERITAGE_GAIN_MEAN_ML, gt.HERITAGE_GAIN_SD_ML, gt.HERITAGE_GAIN_FLOOR_ML, gt.HERITAGE_GAIN_MAX_ML
# The three fields a floor may move: the draw itself and the two that follow it (responsiveness is calibrated to it;
# k3 is the central k3 times a lognormal that does not read it, so in fact it is equal too: asserted apart below).
MAY_MOVE = ("heritage_gain_ml", "responsiveness", "fatigue_gain_k3")


_REAL = gt._truncated_normal_inverse_cdf   # the plants wrap this, so a monkeypatched plant cannot call itself


# --- planted helpers (the plants) --------------------------------------------------------------------------------

def _rejection(rng, mean, sd, bounds):
    """Plant: the rejection sampler restored (a variable draw count)."""
    return gt._truncated_normal(rng, mean, sd, bounds)


def _two_uniforms(rng, mean, sd, bounds):
    """Plant: the inverse CDF, but consuming two uniforms."""
    rng.random()
    return _REAL(rng, mean, sd, bounds)


def _swapped_bounds(rng, mean, sd, bounds):
    """Plant: the bounds swapped."""
    lo, hi = bounds
    return _REAL(rng, mean, sd, (hi, lo))


def _floor_ignored(rng, mean, sd, bounds):
    """Plant: the floor ignored (truncated above only)."""
    lo, hi = bounds
    return _REAL(rng, mean, sd, (-math.inf, hi))


# --- the properties ----------------------------------------------------------------------------------------------

def _runners(floor, n=N_RUNNERS, k=None):
    """n runners drawn with the floor set, each from its own physiology stream; returns (physiologies, stream states)."""
    old = gt.HERITAGE_GAIN_FLOOR_ML
    gt.HERITAGE_GAIN_FLOOR_ML = floor
    try:
        out = []
        for i in range(n):
            rng = gt.physiology_rng(f"r{i}", SEED)
            ph = gt.draw_runner_physiology(rng, 50.0, heritage_gain_scale=k)
            out.append((ph, rng.bit_generator.state))
        return out
    finally:
        gt.HERITAGE_GAIN_FLOOR_ML = old


def check_one_uniform():
    """The helper consumes exactly one uniform, whatever the bounds (a constant two is floor-invariant, so only this catches it)."""
    for bounds in ((50.0, 1000.0), (100.0, 1000.0), (150.0, 1000.0)):
        for seed in range(20):
            rng, ref = np.random.default_rng(seed), np.random.default_rng(seed)
            gt._truncated_normal_inverse_cdf(rng, MEAN, SD, bounds)
            ref.random()
            assert rng.bit_generator.state == ref.bit_generator.state, f"bounds {bounds}, seed {seed}: not exactly one uniform"
    return True


def check_one_factor(n=N_RUNNERS):
    """One uniform; and across floors 50, 100, 150 every field but the draw and what follows it is equal, and so is the stream's state."""
    check_one_uniform()
    base = _runners(FLOORS[1], n)
    for floor in (FLOORS[0], FLOORS[2]):
        other = _runners(floor, n)
        for i, ((a, sa), (b, sb)) in enumerate(zip(base, other)):
            assert sa == sb, f"runner {i}, floor {floor}: the stream's state differs after the draw"
            da, db = dataclasses.asdict(a), dataclasses.asdict(b)
            for f in da:
                if f in MAY_MOVE:
                    continue
                assert repr(da[f]) == repr(db[f]), f"runner {i}, floor {floor}: {f} differs"
    return True


def _draws(n=N_DIST, seed=SEED, bounds=(LO, HI)):
    rng = np.random.default_rng(seed)
    return np.array([gt._truncated_normal_inverse_cdf(rng, MEAN, SD, bounds) for _ in range(n)])


def check_distribution(draw_fn=None):
    """The draw matches scipy.stats.truncnorm (KS and mean) and lies in [LO, HI]."""
    fn = draw_fn or gt._truncated_normal_inverse_cdf
    rng = np.random.default_rng(SEED)
    x = np.array([fn(rng, MEAN, SD, (LO, HI)) for _ in range(N_DIST)])
    assert x.min() >= LO and x.max() <= HI, f"a draw lies outside [{LO}, {HI}]: min {x.min()}, max {x.max()}"
    tn = stats.truncnorm((LO - MEAN) / SD, (HI - MEAN) / SD, loc=MEAN, scale=SD)
    ks = stats.kstest(x, tn.cdf).statistic
    assert ks < KS_CRIT, f"KS {ks:.5f} >= {KS_CRIT:.5f}"
    se = tn.std() / math.sqrt(N_DIST)
    assert abs(x.mean() - tn.mean()) < MEAN_SE * se, f"mean {x.mean():.3f} vs {tn.mean():.3f} (SE {se:.3f})"
    return True


def check_k(ks=(0.25, 0.5, 1.5), n=300):
    """The draw at k equals k times the draw at 1, to 1e-12 relative, for the same stream."""
    for i in range(n):
        for k in ks:
            r1, rk = gt.physiology_rng(f"k{i}", SEED), gt.physiology_rng(f"k{i}", SEED)
            a = gt.draw_runner_physiology(r1, 50.0, heritage_gain_scale=1.0).heritage_gain_ml
            b = gt.draw_runner_physiology(rk, 50.0, heritage_gain_scale=k).heritage_gain_ml
            assert abs(b - k * a) <= 1e-12 * max(1.0, abs(k * a)), f"runner {i}, k {k}: {b} vs {k * a}"
    return True


def check_k_plant(n=20, k=0.5):
    """Plant: k applied to the mean before the draw (SD and bounds unscaled), then compared as the property compares."""
    for i in range(n):
        r1, rk = gt.physiology_rng(f"k{i}", SEED), gt.physiology_rng(f"k{i}", SEED)
        a = gt._truncated_normal_inverse_cdf(r1, MEAN, SD, (LO, HI))
        b = gt._truncated_normal_inverse_cdf(rk, MEAN * k, SD, (LO, HI))
        assert abs(b - k * a) <= 1e-12 * max(1.0, abs(k * a)), f"runner {i}: k before the draw is not k times the draw"
    return True


# --- tests --------------------------------------------------------------------------------------------------------

def test_one_consumed_uniform():
    assert check_one_uniform()


def test_one_factor_over_3000_runners_across_floors():
    assert check_one_factor()
    # k3's central part does not read the drawn gain, so it is equal too
    a, b = _runners(FLOORS[0], 200), _runners(FLOORS[2], 200)
    assert all(x[0].fatigue_gain_k3 == y[0].fatigue_gain_k3 for x, y in zip(a, b))
    # and the floor does move the draw (the dimension is not inert)
    assert any(x[0].heritage_gain_ml != y[0].heritage_gain_ml for x, y in zip(a, b))


@pytest.mark.parametrize("plant", [_rejection, _two_uniforms], ids=["rejection_sampler", "two_uniforms"])
def test_one_factor_fails_on_its_plants(plant, monkeypatch):
    monkeypatch.setattr(gt, "_truncated_normal_inverse_cdf", plant)
    with pytest.raises(AssertionError):
        check_one_factor(n=400)


def test_the_draw_matches_the_truncated_normal():
    assert check_distribution()


@pytest.mark.parametrize("plant", [_swapped_bounds, _floor_ignored], ids=["bounds_swapped", "floor_ignored"])
def test_distribution_fails_on_its_plants(plant):
    with pytest.raises((AssertionError, ValueError)):
        check_distribution(plant)


def test_the_draw_is_k_times_the_draw_at_one():
    assert check_k()


def test_k_fails_when_applied_before_the_draw():
    with pytest.raises(AssertionError):
        check_k_plant()


def test_the_floors_sweep_tuple_is_unchanged():
    assert gt.HERITAGE_GAIN_FLOOR_ML_SWEEP == (50.0, 100.0, 150.0)
    assert gt.HERITAGE_GAIN_FLOOR_ML in gt.HERITAGE_GAIN_FLOOR_ML_SWEEP


def test_the_tuple_test_fails_on_a_changed_tuple(monkeypatch):
    monkeypatch.setattr(gt, "HERITAGE_GAIN_FLOOR_ML_SWEEP", (50.0, 100.0))
    with pytest.raises(AssertionError):
        test_the_floors_sweep_tuple_is_unchanged()


def test_heritage_constants_are_unchanged():
    assert (gt.HERITAGE_GAIN_MEAN_ML, gt.HERITAGE_GAIN_SD_ML, gt.HERITAGE_GAIN_FLOOR_ML, gt.HERITAGE_GAIN_MAX_ML) == (
        384.0, 202.0, 100.0, 1000.0)


# The draw tested through its call site. check_distribution above draws the helper directly, so this test draws
# heritage_gain_ml through draw_runner_physiology at k = 1, one runner per stream as runner_physiology.py draws each
# runner, against scipy.stats.truncnorm with the declared constants: the same N, KS_CRIT and MEAN_SE as
# check_distribution, and every draw in [floor, maximum].

FILED = {"mean": 384.0, "sd": 202.0, "floor": 100.0, "max": 1000.0}


def check_distribution_through_the_call_site(n=N_DIST):
    """heritage_gain_ml from draw_runner_physiology at k = 1 matches truncnorm(filed constants) and lies in bounds."""
    lo, hi, mean, sd = FILED["floor"], FILED["max"], FILED["mean"], FILED["sd"]
    x = np.array([gt.draw_runner_physiology(gt.physiology_rng(f"d{i}", SEED), 50.0,
                                            heritage_gain_scale=1.0).heritage_gain_ml for i in range(n)])
    assert x.min() >= lo and x.max() <= hi, f"a draw lies outside [{lo}, {hi}]: min {x.min()}, max {x.max()}"
    tn = stats.truncnorm((lo - mean) / sd, (hi - mean) / sd, loc=mean, scale=sd)
    ks = stats.kstest(x, tn.cdf).statistic
    crit = 1.95 / math.sqrt(n)
    assert ks < crit, f"KS {ks:.5f} >= {crit:.5f}"
    se = tn.std() / math.sqrt(n)
    assert abs(x.mean() - tn.mean()) < MEAN_SE * se, f"mean {x.mean():.3f} vs {tn.mean():.3f} (SE {se:.3f})"
    return True


def test_the_draw_through_its_call_site_matches_the_filed_truncated_normal():
    assert (gt.HERITAGE_GAIN_MEAN_ML, gt.HERITAGE_GAIN_SD_ML, gt.HERITAGE_GAIN_FLOOR_ML, gt.HERITAGE_GAIN_MAX_ML) == (
        FILED["mean"], FILED["sd"], FILED["floor"], FILED["max"])
    assert N_DIST == 200_000 and KS_CRIT == 1.95 / math.sqrt(N_DIST) and MEAN_SE == 4.0
    assert check_distribution_through_the_call_site()
