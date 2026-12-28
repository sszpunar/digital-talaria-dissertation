"""
The settings sweep driver (src/simulation/settings_sweep.py).
Each property has a plant that breaks it.

D1  The draws: M = 48 per world, reproducible from the seed, inside the declared endpoints, one per stratum in every
    dimension (a Latin hypercube), and another seed gives other draws.
D2  Removed points are never run and are logged: a draw at a published removed grid point, and a draw another
    removal test removes.
D3  The whole-point rule: a cell that raises the economy guard voids its draw for every plan-maker; no value is read
    from it. A cell that fails otherwise is reported failed, also with no value read.
D4  The quantity: Delta = P-bar_F - P-bar_A and alpha = P-bar_F / P-bar_A from estimand.race_day_pace, paired; F and A
    held fixed (only they run); the drift table re-derived at each draw under the draw's overrides.
D5  The reading rule's output fields: the range (minimum, maximum) named a screening range and not a 95% interval,
    the end most favorable to a positive result (the maximum), the reading rule and the screening note.
D6  Partial rank correlations: equal to an independent computation; 1 for a value monotone in one dimension alone;
    undefined, with the reason, when there are no more values than dimensions.
D7  Refusals: C drawn beside member-level pairs; a dimension with no numeric endpoints;
    not M draws; a pair of another world; unpaired runners.
D8  A fresh process per cell: the draw's settings reach the child; the guard in the child is a void, another error a
    failure.

The cell runner takes the seed pair (one process per draw, member, arm and seed
pair, the estimand's five by default), and P-bar is the mean over the pairs and the runners; C drawn is refused;
a pair or a category is a stratified index into its declared tuple; the
driver's default removal is the published points and the bound (D9, below). The declared draws are
tests/test_settings_draws.py's.
D9  The default removal: bound (a) at the draw's own (slope, rho), bound (c) where the overrun size is (1.0, 1.0);
    a removed draw is never run and is logged; equal to an independent computation over the declared population.
D10 An index dimension draws each declared setting exactly M / K times and refuses a value outside its tuple.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.evaluation import estimand
from src.simulation import adherence_model as am
from src.simulation import settings_override as so
from src.simulation import settings_sweep as sw

DIMS = [sw.Dimension.declared(n) for n in ("SKIP_RATE", "VOLUME_ECONOMY_SLOPE", "VOLUME_ECONOMY_HISTORY_RATIO")]
SEED = 12345                      # a stand-in, not a declared seed
PAIRS = [sw.HeldPair("C300-turnover", "xgb-fixed", "TFN"), sw.HeldPair("C350-turnover", "logreg-interaction", "xgb")]
TARGET = "tests.settings_sweep_target:rows_from_settings"


@pytest.fixture(scope="module")
def small_cohort(test_cohort):
    """A drift cohort small enough for a test; every activity type the table holds is prescribed in it."""
    cohort = test_cohort[:40]
    assert set(so.derive_drift_reference_table(cohort)) == set(am.RPE_DRIFT_REFERENCE_MIN)
    return cohort


class Fake:
    """An in-process cell runner: rows from the settings it is handed, and a record of every call."""

    def __init__(self, void_at=None, fail_at=None):
        self.calls, self.void_at, self.fail_at = [], void_at, fail_at

    def run(self, settings, member, arm, seed_pair=None):
        o = dict(settings.overrides)
        self.calls.append((dict(o), settings.central_optimum_au_per_day, member, arm, settings.drift_reference_min,
                           seed_pair))
        if self.void_at is not None and o.get("SKIP_RATE") == self.void_at[0] and arm == self.void_at[1]:
            return sw.CellOutcome(void=True, error="EconomyFactorNotPositiveError (fake)")
        if self.fail_at is not None and o.get("SKIP_RATE") == self.fail_at[0] and arm == self.fail_at[1]:
            return sw.CellOutcome(failed=True, error="RuntimeError (fake)")
        perf = 1.0 - 5.0 * o["SKIP_RATE"] - 0.01 * o["VOLUME_ECONOMY_HISTORY_RATIO"] + (0.02 if arm == "TFN" else 0.0)
        return sw.CellOutcome(rows=[(f"r{i}", perf + 0.001 * i, 45.0 + i) for i in range(5)])


def _sweep(draws, runner, cohort, **kw):
    """The driver with the published grid points as its only removal test unless one is given (D9 tests the
    default), so D2 to D8 test their own properties on the stand-in draws."""
    kw.setdefault("removal_tests", (sw.removed_at_published_point,))
    return sw.run_world_sweep("turnover", draws, PAIRS, runner, drift_cohort=cohort, **kw)


N_PAIRS = len(estimand.SEED_PAIRS)                  # every cell at each of the five seed pairs
M = 48                                              # draws per world


# ---------------------------------------------------------------------------------------------------- D1
def test_the_draws_are_a_reproducible_latin_hypercube_inside_the_endpoints():
    a, b = sw.draw_world(DIMS, SEED), sw.draw_world(DIMS, SEED)
    assert a == b and len(a) == sw.M_PER_WORLD == M
    assert sw.draw_world(DIMS, SEED + 1) != a
    for d in DIMS:
        xs = [p[d.name] for p in a]
        assert all(d.low <= x <= d.high for x in xs)
        strata = sorted(int(math.floor((x - d.low) / (d.high - d.low) * M)) for x in xs)
        assert strata == list(range(M)), d.name
    assert [list(p) for p in a] == [[d.name for d in DIMS]] * M
    assert (DIMS[0].low, DIMS[0].high) == (0.0, 0.02)
    assert (DIMS[1].low, DIMS[1].high) == (0.0, 0.009398)
    assert (DIMS[2].low, DIMS[2].high) == (1.0, 3.223)
    assert sw.Dimension.declared("C") == sw.Dimension("C", 300.0, 400.0)
    assert sw.Dimension.declared("HERITAGE_GAIN_SCALE") == sw.Dimension("HERITAGE_GAIN_SCALE", 0.25, 1.0)
    assert sw.Dimension.declared("RPE_DRIFT_PER_HOUR") == sw.Dimension("RPE_DRIFT_PER_HOUR", 0.25, 2.6)


# ---------------------------------------------------------------------------------------------------- D2
def test_removed_points_are_never_run_and_are_logged(small_cohort):
    draws = sw.draw_world(DIMS, SEED)
    draws[3] = {**draws[3], "VOLUME_ECONOMY_SLOPE": 0.009398, "VOLUME_ECONOMY_HISTORY_RATIO": 3.223}
    high_skip = lambda d: "planted test: skip above 0.018" if d["SKIP_RATE"] > 0.018 else None
    fake = Fake()
    rep = _sweep(draws, fake, small_cohort, removal_tests=(sw.removed_at_published_point, high_skip))
    removed = {3} | {i for i, d in enumerate(draws) if d["SKIP_RATE"] > 0.018}
    assert set(rep["removed"]) == removed and len(removed) >= 2
    ran = {round(c[0]["SKIP_RATE"], 15) for c in fake.calls}
    for i in removed:
        assert round(draws[i]["SKIP_RATE"], 15) not in ran
        assert rep["draws"][i]["status"] == "removed" and rep["draws"][i]["reason"]
        assert rep["draws"][i]["delta"] == {}
    assert "removed before any sweep" in rep["draws"][3]["reason"]
    assert len(fake.calls) == 4 * N_PAIRS * (M - len(removed))
    assert sw.removed_at_published_point({"VOLUME_ECONOMY_SLOPE": 0.009398, "VOLUME_ECONOMY_HISTORY_RATIO": 1.0}) \
        is None


# ---------------------------------------------------------------------------------------------------- D3
def test_the_economy_guard_voids_the_whole_point(small_cohort):
    draws = sw.draw_world(DIMS, SEED)
    rep = _sweep(draws, Fake(void_at=(draws[5]["SKIP_RATE"], "xgb-fixed")), small_cohort)
    assert rep["void"] == [5]
    d5 = rep["draws"][5]
    assert d5["status"] == "void" and d5["delta"] == {} and d5["alpha"] == {}
    assert "every plan-maker" in d5["reason"] and "no value read" in d5["reason"]
    for m in rep["members"].values():
        assert m["n_values"] == M - 1
    rep = _sweep(draws, Fake(fail_at=(draws[7]["SKIP_RATE"], "xgb")), small_cohort)
    assert rep["failed"] == [7] and rep["void"] == [] and rep["draws"][7]["delta"] == {}


# ---------------------------------------------------------------------------------------------------- D4
def test_delta_and_alpha_from_the_held_pair(small_cohort):
    draws = sw.draw_world(DIMS, SEED)
    fake = Fake()
    rep = _sweep(draws, fake, small_cohort)
    assert {c[3] for c in fake.calls} == {"xgb-fixed", "TFN", "logreg-interaction", "xgb"}
    for p in PAIRS:                                             # each (member, arm) at each of the five pairs
        for arm in (p.fixed, p.adaptive):
            got = [c[5] for c in fake.calls if c[2] == p.member and c[3] == arm]
            assert sorted(got) == sorted(estimand.SEED_PAIRS * M)
    assert {(c[2], c[3]) for c in fake.calls} == {(p.member, a) for p in PAIRS for a in (p.fixed, p.adaptive)}
    assert {c[1] for c in fake.calls if c[2] == "C350-turnover"} == {350.0}
    for i, d in enumerate(draws):
        rows = {arm: Fake().run(so.Settings.of(overrides=d), "C300-turnover", arm).rows for arm in ("xgb-fixed", "TFN")}
        pf = np.mean([estimand.race_day_pace(p, v) for _, p, v in rows["xgb-fixed"]])
        pa = np.mean([estimand.race_day_pace(p, v) for _, p, v in rows["TFN"]])
        assert rep["draws"][i]["delta"]["C300-turnover"] == pytest.approx(pf - pa, rel=0, abs=1e-12)
        assert rep["draws"][i]["alpha"]["C300-turnover"] == pytest.approx(pf / pa, rel=1e-15)
        assert rep["draws"][i]["delta"]["C300-turnover"] > 0          # the stand-in A is the faster
    one = next(c for c in fake.calls if c[0]["SKIP_RATE"] == draws[0]["SKIP_RATE"])
    assert dict(one[4]) == so.derive_drift_reference_table(small_cohort, dict(one[0]))


def test_the_drift_table_is_re_derived_at_each_draw(small_cohort):
    """The one constant that moves the table drawn: every cell of every draw carries the table derived under its
    own draw, not another draw's and not the frozen one."""
    dims = [sw.Dimension.declared("NON_RUNNING_SESSION_MIN")] + DIMS
    draws = sw.draw_world(dims, SEED)
    fake = Fake()
    rep = _sweep(draws, fake, small_cohort)
    assert rep["removed"] == [] and len(fake.calls) == 4 * N_PAIRS * M
    for overrides, _, _, _, table, _ in fake.calls:
        t = dict(table)
        assert t["cross_train"] == t["strength_train"] == round(overrides["NON_RUNNING_SESSION_MIN"], 1)
        assert t == so.derive_drift_reference_table(small_cohort, overrides)
    assert len({dict(c[4])["cross_train"] for c in fake.calls}) == M


# ---------------------------------------------------------------------------------------------------- D5
def test_the_reading_rules_output_fields(small_cohort):
    draws = sw.draw_world(DIMS, SEED)
    rep = _sweep(draws, Fake(), small_cohort, seed=SEED, dimensions=DIMS)
    m = rep["members"]["C300-turnover"]
    deltas = [d["delta"]["C300-turnover"] for d in rep["draws"]]
    alphas = [d["alpha"]["C300-turnover"] for d in rep["draws"]]
    assert m["delta_range"] == [min(deltas), max(deltas)] and m["alpha_range"] == [min(alphas), max(alphas)]
    assert m["favourable_end"] == {"delta": max(deltas), "alpha": max(alphas)}
    assert (m["fixed"], m["adaptive"], m["n_values"]) == ("xgb-fixed", "TFN", M)
    assert "not a 95% interval" in rep["range_kind"] and "screening" in rep["range_kind"]
    assert "slope 0" in rep["reading_rule"] and "most favourable to a positive result" in rep["reading_rule"]
    assert "never against a midpoint" in rep["reading_rule"]
    assert "not Sobol'" in rep["screening_note"]
    assert rep["seed"] == SEED and rep["m"] == M and rep["dimensions"][0] == ["SKIP_RATE", 0.0, 0.02]
    assert rep["seed_pairs"] == [list(sp) for sp in estimand.SEED_PAIRS]
    assert set(m["partial_rank_correlations_delta"]) == {d.name for d in DIMS}


# ---------------------------------------------------------------------------------------------------- D6
def _prcc_independent(X, y):
    from scipy.stats import rankdata
    R = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    ry = rankdata(y)
    out = []
    for j in range(R.shape[1]):
        Z = np.column_stack([np.ones(len(y)), np.delete(R, j, axis=1)])
        rx = R[:, j] - Z @ np.linalg.pinv(Z) @ R[:, j]
        r2 = ry - Z @ np.linalg.pinv(Z) @ ry
        out.append(float(np.corrcoef(rx, r2)[0, 1]))
    return out


def test_partial_rank_correlations():
    draws = sw.draw_world(DIMS, SEED)
    names = [d.name for d in DIMS]
    X = np.array([[d[n] for n in names] for d in draws])
    rng = np.random.default_rng(7)
    y = X[:, 0] ** 3 + 0.0 * X[:, 1]
    prcc, why = sw.partial_rank_correlations(draws, list(y), names)
    assert why is None and prcc["SKIP_RATE"] == pytest.approx(1.0, abs=1e-12)
    y = rng.normal(size=M) + 3.0 * X[:, 2]
    prcc, _ = sw.partial_rank_correlations(draws, list(y), names)
    assert [prcc[n] for n in names] == pytest.approx(_prcc_independent(X, y), abs=1e-12)
    prcc, why = sw.partial_rank_correlations(draws[:3], [1.0, 2.0, 3.0], names)
    assert prcc == {n: None for n in names} and why.startswith("undefined: 3 values against 3 dimensions")


# ---------------------------------------------------------------------------------------------------- D7
def test_refusals_where_the_sweep_is_silent(small_cohort):
    draws = sw.draw_world(DIMS + [sw.Dimension.declared("C")], SEED)
    with pytest.raises(so.SpecificationGap, match="C is not drawn"):
        _sweep(draws, Fake(), small_cohort)
    # a pair or a category is a stratified index into its declared tuple
    assert sw.Dimension.declared("OVERRUN_SIZE") == sw.IndexDimension("OVERRUN_SIZE", ((0.1, 0.5), (1.0, 1.0)))
    assert sw.Dimension.declared("VOLUME_ECONOMY_FADE_CONVENTION") == sw.IndexDimension(
        "VOLUME_ECONOMY_FADE_CONVENTION", ("tau_fitness_d", "trailing_window"))
    good = sw.draw_world(DIMS, SEED)
    with pytest.raises(ValueError, match=f"M = {M}"):
        _sweep(good[:M - 1], Fake(), small_cohort)
    with pytest.raises(ValueError, match="world"):
        sw.run_world_sweep("monotone", good, PAIRS, Fake(), drift_cohort=small_cohort)
    with pytest.raises(ValueError, match="paired"):
        sw.delta_alpha([("r0", 1.0, 45.0)], [("r1", 1.0, 45.0)])
    with pytest.raises(ValueError, match="paired"):
        sw.delta_alpha_pairs({(42, 42): [("r0", 1.0, 45.0)]}, {(1042, 43): [("r0", 1.0, 45.0)]})
    with pytest.raises(ValueError, match="same runners"):
        sw.delta_alpha_pairs({(42, 42): [("r0", 1.0, 45.0)], (1042, 43): [("r1", 1.0, 45.0)]},
                             {(42, 42): [("r0", 1.0, 45.0)], (1042, 43): [("r1", 1.0, 45.0)]})


# ---------------------------------------------------------------------------------------------------- D8
def test_each_cell_runs_in_a_fresh_process_under_the_draws_settings(small_cohort):
    table = so.derive_drift_reference_table(small_cohort)
    s = dataclasses.replace(so.Settings.of(overrides={"SKIP_RATE": 0.02}),
                            drift_reference_min=tuple(sorted({**table, "easy_run": 120.0}.items())))
    o = sw.FreshProcessCellRunner(TARGET, payload={"faster": "TFN"}).run(s, "C300-turnover", "TFN")
    assert not (o.void or o.failed), o.error
    assert o.rows == [(f"r{i}", 1.0 - 0.2 - 0.01, 40.0 + i + 12.0) for i in range(3)]
    # the cell's seed pair reaches the target as payload["seed_pair"]; the target's signature is unchanged
    o = sw.FreshProcessCellRunner(TARGET, payload={"faster": "TFN", "echo_seed_pair": True}).run(
        s, "C300-turnover", "TFN", (1042, 43))
    assert not (o.void or o.failed), o.error
    assert o.rows[0][0] == "seed_pair=1042,43"
    with pytest.raises(ValueError, match="seed_pair"):
        sw.FreshProcessCellRunner(TARGET, payload={"seed_pair": [1, 2]}).run(s, "C300-turnover", "TFN", (42, 42))
    assert am.SKIP_RATE == 0.005 and so.active() is None              # the parent is untouched
    o = sw.FreshProcessCellRunner(TARGET, payload={"raise": "economy", "arm": "TFN"}).run(s, "C300-turnover", "TFN")
    assert o.void and not o.failed and o.rows is None and "EconomyFactorNotPositiveError" in o.error
    o = sw.FreshProcessCellRunner(TARGET, payload={"raise": "other", "arm": "TFN"}).run(s, "C300-turnover", "TFN")
    assert o.failed and not o.void and o.rows is None and "another error" in o.error


# ---------------------------------------------------------------------------------------------------- D9
def _independent_reach(slope, rho, size, profiles):
    """the infeasibility formula, written out again: bound (c) at (1.0, 1.0), else (a)."""
    from src.data_gen import plan_catalog as pc
    from src.simulation import ground_truth_physiology as gt
    x = am.OVERRUN_MAX_MULTIPLE if tuple(size) == (1.0, 1.0) else 1.0
    gains = [slope * gt.volume_economy_history_multiplier(p.training_age_years, rho)
             * (x * pc.max_weekly_volume(p.weekly_mileage_baseline_mi) - p.weekly_mileage_baseline_mi) * gt.KM_PER_MILE
             for p in profiles]
    return sum(g >= 1.0 for g in gains)


@pytest.fixture(scope="module")
def bound_population():
    return sw.bound_profiles()


def test_default_removal_is_the_bound_at_the_draws_own_point(small_cohort, bound_population):
    dims = DIMS + [sw.Dimension.declared("OVERRUN_SIZE")]
    draws = sw.draw_world(dims, SEED)
    fake = Fake()
    rep = sw.run_world_sweep("turnover", draws, PAIRS, fake, drift_cohort=small_cohort,
                             seed_pairs=((42, 42),))
    want = {i for i, d in enumerate(draws)
            if _independent_reach(d[sw.SLOPE], d[sw.RHO], d["OVERRUN_SIZE"], bound_population) > 0}
    assert set(rep["removed"]) == want and 0 < len(want) < M
    ran = {c[0][sw.SLOPE] for c in fake.calls}
    for i in want:
        assert draws[i][sw.SLOPE] not in ran and "can reach an economy factor <= 0" in rep["draws"][i]["reason"]
        assert ("bound (c)" in rep["draws"][i]["reason"]) == (draws[i]["OVERRUN_SIZE"] == (1.0, 1.0))
    assert len(fake.calls) == 4 * (M - len(want))                  # dropped, not replaced
    # the bound at a grid point equals the published region (bound (a); bound (c) at (1.0, 1.0))
    assert sw.bound_reach(0.007134, 2.66725, (0.1, 0.5), bound_population)[1] == 8
    assert sw.bound_reach(0.007134, 3.223, (0.1, 0.5), bound_population)[1] == 22
    assert sw.bound_reach(0.009512, 1.55575, (0.1, 0.5), bound_population)[1] == 0
    assert sw.bound_reach(0.004756, 1.0, (1.0, 1.0), bound_population)[1] == 229
    assert sw.bound_reach(0.002378, 2.1115, (1.0, 1.0), bound_population)[1] == 0
    assert sw.removed_by_bound({sw.SLOPE: 0.001, sw.RHO: 3.223}, bound_population) is None   # the main slope


# ---------------------------------------------------------------------------------------------------- D10
def test_an_index_dimension_is_stratified_and_refuses_another_value(small_cohort):
    d = sw.IndexDimension.declared("OVERRUN_SIZE")
    draws = sw.draw_world([d] + DIMS, SEED)
    assert sorted(x["OVERRUN_SIZE"] for x in draws) == [(0.1, 0.5)] * (M // 2) + [(1.0, 1.0)] * (M // 2)
    u = sw.unit_hypercube(4, M, SEED)
    assert [x["OVERRUN_SIZE"] for x in draws] == [d.options[int(math.floor(v * 2))] for v in u[:, 0]]
    f = sw.IndexDimension.declared("VOLUME_ECONOMY_FADE_CONVENTION")
    assert sorted(x[f.name] for x in sw.draw_world([f], SEED)) == ["tau_fitness_d"] * (M // 2) + ["trailing_window"] * (M // 2)
    bad = [dict(x) for x in draws]
    bad[0]["OVERRUN_SIZE"] = (0.2, 0.6)
    with pytest.raises(ValueError, match="as an index into its declared tuple"):
        _sweep(bad, Fake(), small_cohort)
