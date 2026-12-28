"""
The economy slope's training-history term, m(h) = 1 + (rho - 1) x (1 - min(h, F)/F), F = FULL_TRAINING_YEARS.

The tests:
  T1   rho = 1: every morning state and the race-day state are byte-identical to the pinned digests (pinned:
       a rounded digest on every platform, the raw digest on the reference platform)
  T2   rho != 1: runners with h >= F are byte-identical, and every runner with h < F moves
  T3   gain(rho) / gain(1) = m(h) at race day, to 1e-12
  T3'  symmetric: below baseline, a runner with h < F loses more at rho > 1
  T5   at VOLUME_ECONOMY_SLOPE = 0, states are identical for every rho
  T7   m is a function of training_age_years alone, equal to the formula
  T8   the sweep tuple: its five values; 1.0 and the default are grid points; unwired but for the sweep
       mechanism, its one src/ reader
  T9   m is fixed at construction, and fork() carries it
  T10  no draw is consumed: RunnerPhysiology is identical across rho
  T11  every pipeline passes training age: each driver, each training-log generator, the pretraining, the leak
       harness and the replicate matrix give m = m(h)
Limits: the runners are the declared test cohort's first N_RUNNERS; the plan is PLAN's fixed 20 weeks.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import math
import platform
import re
from pathlib import Path

import pytest

from src.data_gen import daniels
from src.data_gen import latent_population as lp
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

ROOT = Path(__file__).resolve().parents[1]
TURNOVER = gt.DoseResponseWorld.TURNOVER
MONOTONE = gt.DoseResponseWorld.MONOTONE
WORLDS = (TURNOVER, MONOTONE)
F = daniels.FULL_TRAINING_YEARS
N_RUNNERS = 40
STATE_SIG = 10
REFERENCE_PLATFORM = ("Windows", "AMD64", "3.11")     # tests/test_makeup_load.py's
# The pins: computed by this file's own functions on the reference platform.
PIN_RAW = {"turnover": "489b48cfd332c1c60815822f4273a58c08e343bd8842518b11b72e136956c868", "monotone": "4696bc5838bf52e940bba94ea7c0d1e64c005d9d7cb7ef535737c1be6719990c"}
PIN_ROUNDED = {"turnover": "ada682ba72cf181c9b6edca272d52c4c745f0912f6c20870dac8b0cdf8b745ef", "monotone": "d4795c9d224584ba80fc0ee4b13795a9d0af1a1559c2c31698ce92e9a01fcc79"}
# The grid, derived by a rule fixed in advance.
GRID = (1.0, 1.55575, 2.1115, 2.66725, 3.223)


def cohort(n: int = N_RUNNERS):
    """The declared test cohort's first n runners, built as tests/test_c_reaches_the_draw.py builds them."""
    from src.data_gen import profile_generator as pg
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(1_100_000, 1_100_000 + n)]


def plan(week: int, day: int, base_mi: float, scale: float):
    """A fixed plan: five runs a week at base/5 x a ramp from 0.6 to 1.6 (x scale), strength on day 3, cross-training
    on day 6, rest on day 7. (activity, goal RPE, miles, minutes, status)."""
    ramp = 0.6 + (week - 1) / 19.0
    if day == 7:
        return "rest", 1.0, 0.0, 0.0, "full"
    if day == 3:
        return "strength_train", 6.0, 0.0, 40.0, "full"
    if day == 6:
        return "cross_train", 4.0, 0.0, 45.0, "full"
    miles = base_mi / 5.0 * ramp * scale
    kind = "long_run" if day == 5 else "easy_run"
    return kind, 4.0, miles, miles * 9.5, "full"


def play(phys, base_mi: float, scale: float = 1.0):
    """Every morning state of 20 weeks, then the race-day state. The states, as tuples."""
    out = []
    for week in range(1, 21):
        for day in range(1, 8):
            kind, rpe, mi, minutes, status = plan(week, day, base_mi, scale)
            out.append(dataclasses.astuple(phys.state(week, day, kind if kind != "rest" else None)))
            phys.record(week, day, kind, rpe, mi, minutes, status)
    out.append(dataclasses.astuple(phys.race_day_state()))
    return out


def _rounded(x):
    if isinstance(x, float):
        return float(f"{x:.{STATE_SIG - 1}e}") if math.isfinite(x) else x
    if isinstance(x, tuple):
        return tuple(_rounded(v) for v in x)
    return x


def states_digest(profiles, world, **for_profile_kwargs):
    """(raw, rounded) sha256 of every runner's states on the plan, for_profile called with for_profile_kwargs."""
    rows = []
    for p in profiles:
        phys = rp.SimulatedPhysiology.for_profile(p, world=world, **for_profile_kwargs)
        rows.append((p.runner_id, play(phys, p.weekly_mileage_baseline_mi)))
    raw = hashlib.sha256(repr(rows).encode()).hexdigest()
    rnd = hashlib.sha256(repr([(r, [_rounded(s) for s in ss]) for r, ss in rows]).encode()).hexdigest()
    return raw, rnd


def _on_reference_platform() -> bool:
    here = (platform.system(), platform.machine(), ".".join(platform.python_version_tuple()[:2]))
    return here == REFERENCE_PLATFORM


def m_formula(h, rho):
    return 1.0 + (rho - 1.0) * (1.0 - min(max(h, 0.0), F) / F)


@pytest.fixture(scope="module")
def runners():
    ps = cohort()
    assert any(p.training_age_years < F for p in ps) and any(p.training_age_years >= F for p in ps)
    return ps


def states_of(p, world=TURNOVER, scale=1.0, **kw):
    return play(rp.SimulatedPhysiology.for_profile(p, world=world, **kw), p.weekly_mileage_baseline_mi, scale)


# ---------------------------------------------------------------- T1
@pytest.mark.parametrize("world", WORLDS, ids=lambda w: w.value)
def test_at_rho_1_every_state_is_byte_identical_to_the_tree_before_the_build(runners, world):
    raw, rnd = states_digest(runners, world, volume_economy_history_ratio=1.0)
    assert rnd == PIN_ROUNDED[world.value]
    if _on_reference_platform():
        assert raw == PIN_RAW[world.value]


@pytest.mark.parametrize("world", WORLDS, ids=lambda w: w.value)
def test_at_rho_1_and_k_1_given_explicitly_the_states_are_the_pinned_ones(runners, world):
    raw, rnd = states_digest(runners, world, volume_economy_history_ratio=1.0, heritage_gain_scale=1.0)
    assert rnd == PIN_ROUNDED[world.value]
    if _on_reference_platform():
        assert raw == PIN_RAW[world.value]


# ---------------------------------------------------------------- T2
@pytest.mark.parametrize("rho", (gt.VOLUME_ECONOMY_HISTORY_RATIO, GRID[-1]))
@pytest.mark.parametrize("world", WORLDS, ids=lambda w: w.value)
def test_only_runners_under_f_years_move(runners, rho, world):
    assert rho != 1.0
    moved_young = moved_old = n_young = 0
    for p in runners:
        a = states_of(p, world, volume_economy_history_ratio=1.0)
        b = states_of(p, world, volume_economy_history_ratio=rho)
        if p.training_age_years >= F:
            moved_old += a != b
        else:
            n_young += 1
            moved_young += a != b
    assert moved_old == 0
    assert n_young > 0 and moved_young == n_young


# ---------------------------------------------------------------- T3
@pytest.mark.parametrize("rho", GRID[1:])
def test_the_race_day_gain_scales_by_m(runners, rho):
    for p in runners:
        g1 = rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=1.0)
        gr = rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=rho)
        play(g1, p.weekly_mileage_baseline_mi, 1.5)
        play(gr, p.weekly_mileage_baseline_mi, 1.5)
        a, b = g1.race_day_state().volume_economy_gain, gr.race_day_state().volume_economy_gain
        assert a != 0.0
        assert b / a == pytest.approx(m_formula(p.training_age_years, rho), rel=1e-12, abs=0.0)


def test_below_baseline_a_runner_under_f_loses_more_at_rho_above_1(runners):
    rho = GRID[-1]
    young = [p for p in runners if p.training_age_years < F]
    worse = 0
    for p in young:
        g1 = rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=1.0)
        gr = rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=rho)
        play(g1, p.weekly_mileage_baseline_mi, 0.5)
        play(gr, p.weekly_mileage_baseline_mi, 0.5)
        a, b = g1.race_day_state().volume_economy_gain, gr.race_day_state().volume_economy_gain
        assert a < 0.0
        worse += b < a
    assert worse == len(young) > 0


# ---------------------------------------------------------------- T5
def test_at_slope_0_the_term_is_inert_at_every_rho(runners, monkeypatch):
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_SLOPE", 0.0)
    for p in runners[:12]:
        ref = repr(states_of(p, volume_economy_history_ratio=1.0, scale=1.4))
        for rho in GRID[1:]:
            assert repr(states_of(p, volume_economy_history_ratio=rho, scale=1.4)) == ref


# ---------------------------------------------------------------- T7
@pytest.mark.parametrize("h", (0.0, 0.5, 1.0, 2.5, 4.9, 5.0, 5.1, 12.0))
@pytest.mark.parametrize("rho", GRID)
def test_m_is_the_formula(h, rho):
    assert gt.volume_economy_history_multiplier(h, rho) == pytest.approx(m_formula(h, rho), rel=1e-15, abs=0.0)
    if h >= F or rho == 1.0:
        assert gt.volume_economy_history_multiplier(h, rho) == 1.0


def test_m_reads_training_age_alone(runners):
    rho = GRID[-1]
    for p in runners[:10]:
        m = rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=rho)._tracker.volume_economy_slope_multiplier
        assert m == gt.volume_economy_history_multiplier(p.training_age_years, rho)
        prefs = dataclasses.replace(p.preferences, experience_level="advanced"
                                    if p.preferences.experience_level != "advanced" else "novice")
        other = dataclasses.replace(p, preferences=prefs, vo2_proxy=p.vo2_proxy + 5.0)
        assert rp.SimulatedPhysiology.for_profile(other, volume_economy_history_ratio=rho)._tracker \
            .volume_economy_slope_multiplier == m
        older = dataclasses.replace(p, training_age_years=0.5)
        assert rp.SimulatedPhysiology.for_profile(older, volume_economy_history_ratio=rho)._tracker \
            .volume_economy_slope_multiplier == m_formula(0.5, rho)


def test_a_tracker_with_no_training_age_has_m_1():
    p = gt.central_physiology()
    for rho in GRID:
        assert gt.PhysiologyTracker(p, baseline_weekly_km=40.0, volume_economy_history_ratio=rho) \
            .volume_economy_slope_multiplier == 1.0
    assert gt.volume_economy_history_multiplier(None, GRID[-1]) == 1.0


@pytest.mark.parametrize("bad", (0.0, -1.0, math.nan, math.inf))
def test_a_ratio_that_is_not_finite_and_positive_is_refused(bad):
    with pytest.raises(ValueError, match="finite and positive"):
        gt.volume_economy_history_multiplier(2.0, bad)


# ---------------------------------------------------------------- T8
def test_the_sweep_tuple():
    sweep = gt.VOLUME_ECONOMY_HISTORY_RATIO_SWEEP
    assert sweep == GRID and len(sweep) == 5 and sweep[0] == 1.0
    assert gt.VOLUME_ECONOMY_HISTORY_RATIO in sweep and gt.VOLUME_ECONOMY_HISTORY_RATIO == sweep[2]
    steps = [b - a for a, b in zip(sweep, sweep[1:])]
    assert max(steps) - min(steps) < 1e-9
    # the rule's own check: the floor runner's multiple at the top is at least 2.375 on the span the grid read
    span = 6.065465186807096   # the turnover span the grid was derived on, at full precision
    g = 1.0 - lp.MARGINALS["training_age_years"][0] / F
    assert gt.VOLUME_ECONOMY_SLOPE_SWEEP[2] * span * (sweep[-1] - 1.0) * g / 0.024 >= 2.375


def test_the_sweep_is_unwired():
    readers = []
    for f in (ROOT / "src").rglob("*.py"):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if "VOLUME_ECONOMY_HISTORY_RATIO_SWEEP" in line and not line.lstrip().startswith("#") \
                    and not line.startswith("VOLUME_ECONOMY_HISTORY_RATIO_SWEEP = "):
                readers.append((f.relative_to(ROOT).as_posix(), line.strip()))
    assert readers == [("src/simulation/settings_override.py",
                        'Constant("VOLUME_ECONOMY_HISTORY_RATIO", _GT, "VOLUME_ECONOMY_HISTORY_RATIO_SWEEP", "float",')]
    from src.simulation import settings_override as so
    sweep = gt.VOLUME_ECONOMY_HISTORY_RATIO_SWEEP
    assert so.endpoints("VOLUME_ECONOMY_HISTORY_RATIO") == (min(sweep), max(sweep)) == (1.0, 3.223)


# ---------------------------------------------------------------- T9
def test_m_is_fixed_at_construction_and_fork_carries_it(runners, monkeypatch):
    p = next(x for x in runners if x.training_age_years < F)
    phys = rp.SimulatedPhysiology.for_profile(p)          # the default rho, read now
    m = phys._tracker.volume_economy_slope_multiplier
    assert m == gt.volume_economy_history_multiplier(p.training_age_years, gt.VOLUME_ECONOMY_HISTORY_RATIO) != 1.0
    ref = play(rp.SimulatedPhysiology.for_profile(p), p.weekly_mileage_baseline_mi, 1.3)
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_HISTORY_RATIO", GRID[-1])
    assert play(phys, p.weekly_mileage_baseline_mi, 1.3) == ref
    fresh = rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=gt.VOLUME_ECONOMY_HISTORY_RATIO)
    assert fresh._tracker.volume_economy_slope_multiplier != m
    assert phys.fork()._tracker.volume_economy_slope_multiplier == m
    cohort_ = rp.PhysiologyCohort()
    assert cohort_.volume_economy_history_ratio == GRID[-1]


# ---------------------------------------------------------------- T10
def test_no_draw_is_consumed(runners):
    for p in runners:
        params = {rho: rp.SimulatedPhysiology.for_profile(p, volume_economy_history_ratio=rho).params for rho in GRID}
        assert len({repr(v) for v in params.values()}) == 1
        assert params[1.0] == rp.SimulatedPhysiology.for_profile(p).params


# ---------------------------------------------------------------- T11
def _ms_seen(module, mp, n):
    """Record each runner's m and stored training age at its first executed day; stop after n runners."""
    from tests.test_c_reaches_the_draw import Stop
    seen = {}
    real = module.run_day

    def day(*, runner_physiology, profile, **kw):
        seen.setdefault(profile.runner_id, (runner_physiology._tracker.volume_economy_slope_multiplier,
                                            profile.training_age_years))
        if len(seen) >= n:
            raise Stop
        return real(runner_physiology=runner_physiology, profile=profile, **kw)

    mp.setattr(module, "run_day", day)
    return seen


@pytest.fixture(scope="module")
def two_runners():
    """Two runners of the test cohort, one under F years and one at or over it."""
    ps = cohort()
    return [next(p for p in ps if p.training_age_years < F), next(p for p in ps if p.training_age_years >= F)]


def _assert_m_of_h(seen, ps):
    assert set(seen) == {p.runner_id for p in ps}
    for p in ps:
        m, h = seen[p.runner_id]
        assert h == p.training_age_years
        assert m == gt.volume_economy_history_multiplier(h, gt.VOLUME_ECONOMY_HISTORY_RATIO)
    assert any(seen[p.runner_id][0] != 1.0 for p in ps)


@pytest.mark.parametrize("name", __import__("tests.test_c_reaches_the_draw", fromlist=["DRIVERS"]).DRIVERS)
def test_every_driver_passes_training_age(name, two_runners, tmp_path, monkeypatch):
    from tests import test_c_reaches_the_draw as C
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        mp.delenv("TALARIA_ACTION_AUDIT", raising=False)
        module, sim = C.prepared(name, None, two_runners, mp)
        seen = _ms_seen(module, mp, len(two_runners))
        with pytest.raises(C.Stop):
            C.simulate(name, sim, two_runners)
    _assert_m_of_h(seen, two_runners)


@pytest.mark.parametrize("name", __import__("tests.test_c_reaches_the_draw", fromlist=["GENERATORS"]).GENERATORS)
def test_every_training_log_generator_passes_training_age(name, two_runners, tmp_path, monkeypatch):
    from tests import test_c_reaches_the_draw as C
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        module, gen = C.generator(name, None, mp, tmp_path / "logs")
        seen = _ms_seen(module, mp, len(two_runners))
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(C.Stop):
            gen(list(two_runners))
    _assert_m_of_h(seen, two_runners)


def test_the_leak_harness_and_the_matrix_build_their_cohort_with_training_age(two_runners, tmp_path, monkeypatch):
    """The leak harness's gen_logs and the replicate matrix build PhysiologyCohort, whose of() passes the profile's
    training age: checked on the cohort each builds."""
    from tests import leak_harness as LH
    cohorts = []
    real = rp.PhysiologyCohort.__init__

    def keep(self, *a, **k):
        real(self, *a, **k)
        cohorts.append(self)

    monkeypatch.setattr(rp.PhysiologyCohort, "__init__", keep)
    with contextlib.redirect_stdout(io.StringIO()):
        LH.gen_logs(list(two_runners), str(tmp_path), world=TURNOVER)
    assert cohorts
    c = cohorts[-1]
    seen = {p.runner_id: (c.of(p)._tracker.volume_economy_slope_multiplier, p.training_age_years) for p in two_runners}
    _assert_m_of_h(seen, two_runners)
    src = (ROOT / "src/simulation/replicate_matrix.py").read_text(encoding="utf-8")
    assert "SimulatedPhysiology(" not in src and "PhysiologyTracker(" not in src
