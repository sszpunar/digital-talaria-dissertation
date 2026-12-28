"""economy_k's off-grid branch, pinned.

A read at a
fractional day returns `k + max(0.0, keff - k) * math.exp(-frac / tau_fitness_d)`, and no caller reads off-grid, so the
branch is pinned by a test. The test fails if the branch returns the grid value.
"""
from __future__ import annotations

import dataclasses
import math

import pytest

from src.simulation import ground_truth_physiology as gt

B = 50.0


@pytest.fixture(scope="module")
def tracker():
    p = gt.draw_runner_physiology(gt.physiology_rng("offgrid-runner", 42), 45.0)
    p = dataclasses.replace(p, tau_fitness_d=gt.TAU_FITNESS_MEAN_D)
    tr = gt.PhysiologyTracker(p, baseline_weekly_km=B)
    for d in range(119):                                     # 17 weeks at 1.25 x B, then nothing
        tr.add(gt.ExecutedSession.run(float(d), 300.0, 4, 1.25 * B / 7.0 / gt.KM_PER_MILE, 3.0))
    return tr


@pytest.mark.parametrize("n", [120, 125, 133, 139])
@pytest.mark.parametrize("frac", [0.25, 0.5, 0.9])
def test_an_off_grid_read_decays_the_grid_excess_by_its_fraction(tracker, n, frac):
    tau = tracker.params.tau_fitness_d
    grid = tracker.economy_k(float(n))
    t = n + frac
    k = tracker.running_km_per_week(t)
    want = k + max(0.0, grid - k) * math.exp(-frac / tau)
    got = tracker.economy_k(t)
    assert grid > k, "no excess over K at this read: the branch's decay would not bite"
    assert got == pytest.approx(want, rel=1e-12, abs=0.0)
    assert k < got < grid                                    # strictly between: neither K nor the grid value
