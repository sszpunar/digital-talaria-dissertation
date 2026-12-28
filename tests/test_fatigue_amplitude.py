"""
The fatigue amplitude
k3 * S2 is drawn at the sourced CV, k3 being solved at the runner's own
tau_fatigue; and the capacity-floor message names the (parameters, dose) pair.
"""

from __future__ import annotations

import math
import platform

import numpy as np
import pytest

from src.simulation import ground_truth_physiology as g
from src.simulation import runner_physiology as rp
from src.simulation.ground_truth_physiology import ExecutedSession as S

BASE_VO2 = 45.0
EASY = 4
RUN_MPS = 2.5
# Reference central_fatigue_gain_k3() value.
CENTRAL_K3_PRE_G16_HEX = "0x1.3316b3845fd6ap-19"
# The last bit of this transcendental computation does not travel across platforms
# (a one-ulp difference is recorded on Linux). Bit-identity is therefore asserted only on the platform the
# reference was taken on (Windows-10-10.0.26200 AMD64, CPython 3.11.4, numpy 2.4.4) and skipped elsewhere;
# within K3_ULP_TOLERANCE ulp is asserted everywhere.
REFERENCE_PLATFORM = ("Windows", "AMD64", "3.11")   # platform.system(), .machine(), python major.minor
K3_ULP_TOLERANCE = 2


def _on_reference_platform() -> bool:
    here = (platform.system(), platform.machine(), ".".join(platform.python_version_tuple()[:2]))
    return here == REFERENCE_PLATFORM


def _s2(tau_fatigue_d: float) -> float:
    return g.lag_sums(g.TAU_FITNESS_MEAN_D, g.TAU_RISE_D, tau_fatigue_d, g.FATIGUE_GAIN_TAU_D)[1]


# --- part 1 -------------------------------------------------------------------------

def test_central_k3_within_ulp_tolerance_of_before_the_repair():
    ref = float.fromhex(CENTRAL_K3_PRE_G16_HEX)
    # The identity holds at tau3 2.3 and k 1, where the reference hex was taken, so k3 is read there; the central
    # runner's own k3 is the solve at the default.
    k3 = g.central_fatigue_gain_k3(g.CENTRAL_OPTIMUM_AU_PER_DAY, 2.3, heritage_gain_scale=1.0)
    assert abs(k3 - ref) <= K3_ULP_TOLERANCE * math.ulp(ref), f"{k3.hex()} vs {CENTRAL_K3_PRE_G16_HEX}"
    assert g.central_physiology().fatigue_gain_k3 == g.central_fatigue_gain_k3()
    assert g.steady_state_optimum_au_per_day(g.central_physiology()) == pytest.approx(
        g.CENTRAL_OPTIMUM_AU_PER_DAY, rel=1e-14)


@pytest.mark.skipif(not _on_reference_platform(),
                    reason=f"bit-identity is asserted only on the reference platform {REFERENCE_PLATFORM}; "
                           f"the ulp-tolerance test runs everywhere")
def test_central_k3_is_bit_identical_to_before_the_repair():
    # The identity at tau3 2.3 and k 1, where the reference hex was taken.
    assert g.central_fatigue_gain_k3(g.CENTRAL_OPTIMUM_AU_PER_DAY, 2.3,
                                     heritage_gain_scale=1.0).hex() == CENTRAL_K3_PRE_G16_HEX
    assert g.central_physiology().fatigue_gain_k3.hex() == g.central_fatigue_gain_k3().hex()


def test_solved_amplitude_is_flat_in_tau_fatigue():
    lo, hi = g.TAU_FATIGUE_RANGE_D
    amp = [g.central_fatigue_gain_k3(300.0, g.FATIGUE_GAIN_TAU_D, tau_fatigue_d=x) * _s2(x)
           for x in np.linspace(lo, hi, 12)]
    assert max(amp) == pytest.approx(min(amp), rel=1e-12)


def test_drawn_amplitude_carries_nothing_but_the_lognormal(monkeypatch):
    # With the lognormal switched off (CV 0 draws exactly 1.0), every drawn
    # runner's k3 * S2(own tau_fatigue) is the central amplitude, and w* no
    # longer depends on tau_fatigue at all.
    monkeypatch.setattr(g, "FATIGUE_GAIN_CV", 0.0)
    rng = np.random.default_rng(7)
    draws = [g.draw_runner_physiology(rng, BASE_VO2) for _ in range(200)]
    central = g.central_fatigue_gain_k3() * _s2(g.TAU_FATIGUE_MEAN_D)
    # The central runner's gain is k x the mean (calibrate_responsiveness follows the scaled mean).
    r_c = g.calibrate_responsiveness(g.HERITAGE_GAIN_SCALE * g.HERITAGE_GAIN_MEAN_ML, g.TAU_FITNESS_MEAN_D)
    s1_c = g.lag_sums(g.TAU_FITNESS_MEAN_D, g.TAU_RISE_D, g.TAU_FATIGUE_MEAN_D, g.FATIGUE_GAIN_TAU_D)[0]
    assert len({round(p.tau_fatigue_d, 9) for p in draws}) == 200
    for p in draws:
        s1, s2, _ = g.lag_sums(p.tau_fitness_d, p.tau_rise_d, p.tau_fatigue_d, p.fatigue_gain_tau_d)
        assert p.fatigue_gain_k3 * s2 == pytest.approx(central, rel=1e-12)
        expected = g.CENTRAL_OPTIMUM_AU_PER_DAY * (p.fitness_gain_k1 / r_c) * (s1 / s1_c)
        assert g.steady_state_optimum_au_per_day(p) == pytest.approx(expected, rel=1e-12)


def test_amplitude_dispersion_is_the_sourced_cv():
    # An implementation check, degenerate by construction.
    rng = np.random.default_rng(11)
    draws = [g.draw_runner_physiology(rng, BASE_VO2) for _ in range(3000)]
    amp = np.array([p.fatigue_gain_k3 * g.lag_sums(p.tau_fitness_d, p.tau_rise_d, p.tau_fatigue_d,
                                                   p.fatigue_gain_tau_d)[1] for p in draws])
    sigma = math.sqrt(math.log1p(g.FATIGUE_GAIN_CV ** 2))
    assert np.log(amp).std() == pytest.approx(sigma, rel=0.05)


def test_fatigue_gain_cv_sweep_is_registered_around_the_value():
    # centered on the kept value at the original spacing
    assert g.FATIGUE_GAIN_CV_SWEEP == (0.11, 0.20, 0.29)
    assert g.FATIGUE_GAIN_CV_SWEEP[1] == g.FATIGUE_GAIN_CV   # centered
    assert g.FATIGUE_GAIN_CV in g.FATIGUE_GAIN_CV_SWEEP


# --- part 2: every firing path carries the pair ---------------------------------

def _overdose() -> list:
    return [S.run(float(d), 20000.0, EASY, 5.0, RUN_MPS) for d in range(30)]


def _fire_compute_state(p):
    g.compute_state(_overdose(), p, 30.0)


def _fire_compute_trajectory(p):
    g.compute_trajectory(_overdose(), p, [10.0, 20.0, 30.0])


def _fire_tracker(p):
    t = g.PhysiologyTracker(p)
    for s in _overdose():
        t.add(s)
    t.state_at(30.0)


def _fire_simulated_reading(p):
    sim = rp.SimulatedPhysiology(p, 50.0)
    for d in range(1, 8):
        sim.record(1, d, "easy_run", EASY, 5.0, 5000.0, "full")
    for d in range(1, 8):
        sim.record(2, d, "easy_run", EASY, 5.0, 5000.0, "full")
    sim.reading(3, 1, "easy_run")


@pytest.mark.parametrize("fire", [_fire_compute_state, _fire_compute_trajectory, _fire_tracker,
                                  _fire_simulated_reading])
def test_every_firing_names_the_pair(fire, monkeypatch):
    monkeypatch.setattr(g, "STRICT_CAPACITY_FLOOR", True)   # the strict mode; the study default is the clamp
    p = g.central_physiology(BASE_VO2)
    with pytest.raises(AssertionError) as info:
        fire(p)
    msg = str(info.value)
    assert msg.startswith("STRICT_CAPACITY_FLOOR")
    assert "out of range" not in msg
    w_star = g.steady_state_optimum_au_per_day(p)
    assert f"runner optimum w* {w_star:.1f} AU/day" in msg
    assert f"trailing {g.RUNNING_WINDOW_D:g}-day mean dose" in msg
    assert "ratio " in msg and "PAIR (parameters, dose)" in msg


def test_message_dose_and_ratio_are_the_trailing_window(monkeypatch):
    monkeypatch.setattr(g, "STRICT_CAPACITY_FLOOR", True)   # the strict mode; the study default is the clamp
    p = g.central_physiology(BASE_VO2)
    with pytest.raises(AssertionError) as info:
        _fire_compute_state(p)
    # sessions on days 24..29 lie in (30 - 7, 30]: six of 20000 AU, over 7 days
    dose = 6 * 20000.0 / g.RUNNING_WINDOW_D
    w_star = g.steady_state_optimum_au_per_day(p)
    assert f"mean dose {dose:.1f} AU/day; ratio {dose / w_star:.2f}x" in str(info.value)
