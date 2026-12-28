"""
The settings sweep's filed draws (src/simulation/settings_sweep.py).

F1  The dimension list and its order: the 13 dimensions, C not among them, the heritage-gain floor among
    them, no further *_SWEEP constant; two index dimensions.
F2  The filed draws are the method's output at the filed seed, exactly (unit coordinates and values), and inside the
    declared endpoints and tuples, one per stratum; each declared setting of an index dimension M / 2 times
    (24 at M = 48).
F3  The filed removal log is the bound test, recomputed over the filed population: the same draws, the same reasons.
F4  The code reads only the filed values: the filed interface draws nothing (the generators refuse if called), hands
    the cells exactly the filed draws that are not removed, at the five seed pairs and the members' own C, and takes
    no draw, seed or seed pair from its caller; the same M draws in each world; the partial rank
    correlations defined, n against d = 13, when more draws run than there are dimensions.
F5  The subsample: the filed seed's draw from 2,952 study evaluation ids, the filed method; refusals.
F6  The seeds: distinct, and none is another filed seed (nor the earlier draw seed, nor the tuning seed).

The declared side runs:
K1  The K convention is set through the override mechanism and is not a dimension: in the registry, not in the draws;
    its three declared conventions, the primary first.
K2  run_k_convention_side_runs hands the cells each member's F and A, at the member's own C, at the five seed pairs,
    under each of the three conventions and nothing else; Delta and alpha per convention and member; it takes no
    convention, seed or seed pair.
K3  A convention whose cells reach the economy guard is voided whole, for every plan-maker, and the other
    conventions still run.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluation import estimand
from src.simulation import settings_override as so
from src.simulation import settings_sweep as sw

FILED_ORDER = ("FATIGUE_EXECUTION_GAIN", "NON_RUNNING_SESSION_MIN", "SKIP_RATE", "MAKEUP_RATE", "OVERRUN_RATE",
               "OVERRUN_SIZE", "VOLUME_ECONOMY_SLOPE", "TAPER_BADWEEK_FACTOR", "VOLUME_ECONOMY_FADE_CONVENTION",
               "HERITAGE_GAIN_SCALE", "VOLUME_ECONOMY_HISTORY_RATIO", "RPE_DRIFT_PER_HOUR", "HERITAGE_GAIN_FLOOR_ML")
FILED_DRAW_SEED, FILED_SUBSAMPLE_SEED = 2794368538, 722861977
FILED_REMOVED_INDICES = [4, 11, 13, 15, 19, 20, 22, 23, 25, 26, 27, 28, 29, 32, 33, 34, 35, 40, 42, 44, 47]
M = 48
EARLIER_DRAW_SEED = 2159572880                                     # an earlier draw seed, not used


# ---------------------------------------------------------------------------------------------------- F1
def test_the_dimension_list_and_its_order():
    assert sw.DIMENSION_ORDER == FILED_ORDER and len(FILED_ORDER) == 13
    assert sw.C_DIMENSION not in sw.DIMENSION_ORDER
    assert "HERITAGE_GAIN_FLOOR_ML" in sw.DIMENSION_ORDER
    assert set(sw.DIMENSION_ORDER) <= set(so.REGISTRY)
    # the registry's sweep constants, in its order, and nothing else
    # f is in the registry, set only by its declared side runs, and is not a sweep dimension
    sweep_tests = [n for n, c in so.REGISTRY.items() if "not a sweep dimension" not in c.named_by]
    assert tuple(sweep_tests) == sw.DIMENSION_ORDER
    dims = sw.declared_dimensions()
    assert [d.name for d in dims] == list(FILED_ORDER)
    assert [d.name for d in dims if isinstance(d, sw.IndexDimension)] == ["OVERRUN_SIZE",
                                                                          "VOLUME_ECONOMY_FADE_CONVENTION"]


# ---------------------------------------------------------------------------------------------------- F2
def test_the_filed_draws_are_the_methods_output_at_the_filed_seed():
    assert (sw.DRAW_SEED, sw.SUBSAMPLE_SEED) == (FILED_DRAW_SEED, FILED_SUBSAMPLE_SEED)
    dims = sw.declared_dimensions()
    assert sw.M_PER_WORLD == M and len(sw.FILED_DRAWS) == M
    u = sw.unit_hypercube(len(dims), M, sw.DRAW_SEED)
    assert np.array_equal(u, np.array(sw.FILED_UNIT_DRAWS)) and u.shape == (M, 13)
    again = sw.latin_hypercube(dims, M, sw.DRAW_SEED)
    assert [tuple(r[n] for n in FILED_ORDER) for r in again] == list(sw.FILED_DRAWS)
    for j, d in enumerate(dims):
        col = [row[j] for row in sw.FILED_DRAWS]
        strata = sorted(int(math.floor(x * M)) for x in u[:, j])
        assert strata == list(range(M)), d.name                             # one per stratum
        if isinstance(d, sw.Dimension):
            assert all(d.low <= x <= d.high for x in col), d.name
            assert col == [d.value(float(x)) for x in u[:, j]]
        else:
            assert sorted(col, key=repr) == sorted(list(d.options) * (M // 2), key=repr), d.name   # M / 2 each


# ---------------------------------------------------------------------------------------------------- F3
def test_the_filed_removal_log_is_the_bound_test_recomputed():
    profiles = sw.bound_profiles()
    assert len(profiles) == 3000 and profiles[0].runner_id == "r00000"
    got = {}
    for i, row in enumerate(sw.FILED_DRAWS):
        draw = dict(zip(FILED_ORDER, row))
        reason = "; ".join(r for r in (sw.removed_at_published_point(draw), sw.removed_by_bound(draw, profiles)) if r)
        if reason:
            got[i] = reason
    assert got == sw.FILED_REMOVED
    assert sorted(sw.FILED_REMOVED) == FILED_REMOVED_INDICES
    for i, reason in sw.FILED_REMOVED.items():
        size = dict(zip(FILED_ORDER, sw.FILED_DRAWS[i]))["OVERRUN_SIZE"]
        assert ("bound (c)" in reason) == (tuple(size) == (1.0, 1.0))


# ---------------------------------------------------------------------------------------------------- F4
class Recorder:
    def __init__(self):
        self.calls = []

    def run(self, settings, member, arm, seed_pair):
        self.calls.append((dict(settings.overrides), settings.central_optimum_au_per_day, member, arm, seed_pair))
        return sw.CellOutcome(rows=[(f"r{i}", 0.98 if arm == "A" else 0.97, 45.0) for i in range(3)])


def test_the_filed_interface_reads_only_the_filed_values(monkeypatch, test_cohort):
    def refuse(*a, **k):
        raise AssertionError("the filed interface drew a value")
    monkeypatch.setattr(sw, "unit_hypercube", refuse)
    monkeypatch.setattr(sw, "latin_hypercube", refuse)
    monkeypatch.setattr(sw, "bound_profiles", refuse)
    fd = sw.filed_draws("turnover")
    assert fd == sw.filed_draws("monotone")                                  # the same M in each world
    assert [f.index for f in fd] == list(range(M))
    assert [f.removed is not None for f in fd] == [i in FILED_REMOVED_INDICES for i in range(M)]
    assert [tuple(v for _, v in f.overrides) for f in fd] == list(sw.FILED_DRAWS)
    pairs = [sw.HeldPair("C300-turnover", "F", "A"), sw.HeldPair("C400-turnover", "F", "A")]
    rec = Recorder()
    rep = sw.run_filed_world_sweep("turnover", pairs, rec, drift_cohort=test_cohort[:40])
    runs = [f for f in fd if f.removed is None]
    assert rep["removed"] == FILED_REMOVED_INDICES and rep["seed"] == FILED_DRAW_SEED
    assert [d["index"] for d in rep["draws"] if d["status"] == "run"] == [f.index for f in runs]
    assert len(rec.calls) == len(runs) * 2 * 2 * len(estimand.SEED_PAIRS)
    for f in runs:
        cells = [c for c in rec.calls if c[0] == {n: so._check_value(n, v) for n, v in f.overrides}]
        assert len(cells) == 2 * 2 * 5
        assert sorted(c[4] for c in cells) == sorted(estimand.SEED_PAIRS * 4)
        assert {(c[2], c[1]) for c in cells} == {("C300-turnover", 300.0), ("C400-turnover", 400.0)}
    for f in fd:
        if f.removed is not None:
            assert not [c for c in rec.calls if c[0][sw.SLOPE] == dict(f.overrides)[sw.SLOPE]]
    m = rep["members"]["C300-turnover"]
    # 27 of 48 run, more than d = 13, so the partial rank correlations are defined
    assert m["n_values"] == len(runs) == M - len(FILED_REMOVED_INDICES) > 13
    assert m["partial_rank_correlations_undefined"] is None
    assert set(m["partial_rank_correlations_delta"]) == set(FILED_ORDER)
    import inspect
    params = set(inspect.signature(sw.run_filed_world_sweep).parameters)
    assert params == {"world", "pairs", "runner", "drift_cohort"}            # no draw, seed or seed pair is taken


# ---------------------------------------------------------------------------------------------------- F5
def _study_ids(n=2952, start=0):
    return [f"r{i:05d}" for i in range(start, start + n)]


def test_the_subsample_is_the_filed_seeds_draw():
    ids = _study_ids()
    sub = sw.subsample_ids(list(reversed(ids)))
    want = tuple(sorted(sorted(ids)[int(i)] for i in np.random.default_rng(FILED_SUBSAMPLE_SEED).choice(
        2952, size=300, replace=False)))
    assert sub == want and len(set(sub)) == 300 and sub == sw.subsample_ids(ids)
    with pytest.raises(ValueError, match="2952"):
        sw.subsample_ids(ids[:-1])
    with pytest.raises(ValueError, match="distinct"):
        sw.subsample_ids(ids[:-1] + ids[:1])
    with pytest.raises(ValueError, match="range"):
        sw.subsample_ids(ids[:-1] + ["r2000000"])


# ---------------------------------------------------------------------------------------------------- F6
def test_the_seeds_are_their_own():
    from src.simulation import reference_rungs as RR
    from src.simulation.type_blind_simulation import TUNING_SEEDS
    mine = {sw.DRAW_SEED, sw.SUBSAMPLE_SEED}
    assert len(mine) == 2 and all(0 <= s < 2 ** 32 for s in mine)
    from src.tuning.tuning_spec import TUNING_SEED
    others = ({s for p in estimand.SEED_PAIRS for s in p} | {9312, RR.SUBSAMPLE_SEED} | set(RR.OPEN_LOOP_SEEDS)
              | set(RR.CLOSED_LOOP_SEEDS) | set(TUNING_SEEDS) | {EARLIER_DRAW_SEED, TUNING_SEED})
    assert not mine & others


# ---------------------------------------------------------------------------------------------------- K1 to K3
def test_the_k_convention_is_set_by_the_mechanism_and_never_drawn():
    assert sw.K_CONVENTION in so.REGISTRY and so.REGISTRY[sw.K_CONVENTION].kind == "category"
    assert sw.K_CONVENTION not in sw.DIMENSION_ORDER
    assert all(sw.K_CONVENTION not in dict(f.overrides) for f in sw.filed_draws("turnover"))
    assert sw.k_conventions() == ("trailing_28d", "trailing_7d", "block_to_date")
    assert so.default(sw.K_CONVENTION) == "trailing_28d"


class VoidAt(Recorder):
    def __init__(self, convention):
        super().__init__()
        self.convention = convention

    def run(self, settings, member, arm, seed_pair):
        o = super().run(settings, member, arm, seed_pair)
        if dict(settings.overrides)[sw.K_CONVENTION] == self.convention:
            return sw.CellOutcome(void=True, error="EconomyFactorNotPositiveError (planted)")
        return o


def test_the_side_runs_are_the_three_conventions_on_the_held_pairs(test_cohort):
    pairs = [sw.HeldPair("C300-monotone", "F", "A"), sw.HeldPair("C350-monotone", "F", "A")]
    rec = Recorder()
    rep = sw.run_k_convention_side_runs("monotone", pairs, rec, drift_cohort=test_cohort[:40])
    assert len(rec.calls) == 3 * 2 * 2 * len(estimand.SEED_PAIRS)
    for conv in sw.k_conventions():
        cells = [c for c in rec.calls if c[0] == {sw.K_CONVENTION: conv}]
        assert len(cells) == 2 * 2 * 5
        assert sorted(c[4] for c in cells) == sorted(estimand.SEED_PAIRS * 4)
        assert {(c[2], c[1], c[3]) for c in cells} == {(m, cc, a) for m, cc in (("C300-monotone", 300.0),
                                                                               ("C350-monotone", 350.0))
                                                     for a in ("F", "A")}
    assert all(set(c[0]) == {sw.K_CONVENTION} for c in rec.calls)          # nothing else is set
    assert [c["convention"] for c in rep["conventions"]] == list(sw.k_conventions())
    assert [c["primary"] for c in rep["conventions"]] == [True, False, False]
    want = estimand.race_day_pace(0.97, 45.0) - estimand.race_day_pace(0.98, 45.0)
    for c in rep["conventions"]:
        assert c["status"] == "run" and set(c["delta"]) == {"C300-monotone", "C350-monotone"}
        assert all(math.isclose(d, want, rel_tol=0, abs_tol=1e-12) for d in c["delta"].values())
    with pytest.raises(ValueError, match="not of the turnover world"):
        sw.run_k_convention_side_runs("turnover", pairs, rec, drift_cohort=test_cohort[:40])
    import inspect
    assert set(inspect.signature(sw.run_k_convention_side_runs).parameters) == {"world", "pairs", "runner",
                                                                                 "drift_cohort"}


def test_a_convention_at_the_economy_guard_is_voided_whole(test_cohort):
    pairs = [sw.HeldPair("C300-turnover", "F", "A")]
    rep = sw.run_k_convention_side_runs("turnover", pairs, VoidAt("trailing_7d"), drift_cohort=test_cohort[:40])
    st = {c["convention"]: c for c in rep["conventions"]}
    assert st["trailing_7d"]["status"] == "void" and st["trailing_7d"]["delta"] == {}
    assert "infeasible at run time" in st["trailing_7d"]["reason"]
    assert st["trailing_28d"]["status"] == st["block_to_date"]["status"] == "run"
