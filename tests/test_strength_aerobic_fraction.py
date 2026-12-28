"""
f, the strength sessions' aerobic fraction, set through the settings-override mechanism. Each property below
has a plant that breaks it.

  - f changes strength sessions only, by f x goal RPE x executed minutes, on the low channel.
  - The log and pretrain manifests carry world, C and f, and refuse a store from another. The world and C limbs are
    tested in tests/test_c_reaches_the_draw.py; this file is the f limb.
  - f is threaded through `PhysiologyCohort`, `SimulatedPhysiology` and `PhysiologyTracker` into every pipeline.
  - f in {0.3, 0.6}, default 0: each executed strength session carries f x goal RPE x executed minutes on the low
    channel. A side analysis only, never a family member; both worlds at C = 350.

  - f's default is 0 everywhere a holder takes it, and its declared values are 0.3 and 0.6; it is set only
    through the override mechanism and is not one of its drawn dimensions.
  - In both worlds, under f installed through the mechanism: a strength session's dose reaches the tracker as
    f x goal RPE x executed minutes on the low channel, its high load and distance 0; every other activity's session
    is unchanged; and the state it gives equals, field for field, the state of the same history at f = 0 with that
    load added on the low channel at the same time (a zero-distance easy run of that load), so it goes through the
    low channel's existing arithmetic and nothing else. A history with no strength session is unchanged by f.
  - The manifests carry f: a training-log generator's and the pretraining's manifest record f under f and nothing
    at the default (as k and rho); a store made under one f is refused under another, both ways
    (require_training_logs; a generator regenerates; the pretraining's verdict differs).
  - f installed through the mechanism reaches the physiology of every driver, every training-log
    generator, the oracle's own fork and the leak harness, and is 0 there with nothing installed.
    replicate_matrix's cells take the settings in a fresh process.
The f = 0 bit-identical check is tests/test_f_zero_identity.py.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json

import pytest

from src.simulation import ground_truth_physiology as gt
from src.simulation import run_world
from src.simulation import runner_physiology as rp
from src.simulation import settings_override as so

F = "STRENGTH_AEROBIC_FRACTION"
SIDE_RUN_VALUES = (0.3, 0.6)
WORLDS = ("turnover", "monotone")
STRENGTH_RPE = 6.0   # strength's goal RPE (training_load's catalog)


@pytest.fixture(scope="module")
def table(test_cohort):
    return so.derive_drift_reference_table(test_cohort[:200])


def _settings(f, table, world="turnover"):
    s = so.Settings.of(world=world, overrides={F: f})
    return dataclasses.replace(s, drift_reference_min=tuple(sorted(table.items())))


# ---------------------------------------------------------------------------------------------------- the default and values
def test_the_default_is_zero_everywhere_and_the_declared_values_are_the_two_side_run_values(test_cohort):
    assert gt.STRENGTH_AEROBIC_FRACTION == 0.0
    assert so.default(F) == 0.0
    assert tuple(v for v in gt.STRENGTH_AEROBIC_FRACTION_SWEEP if v != 0.0) == SIDE_RUN_VALUES
    assert so.REGISTRY[F].kind == "float" and so.REGISTRY[F].module == gt.__name__
    p = test_cohort[0]
    assert rp.PhysiologyCohort().strength_aerobic_fraction == 0.0
    assert rp.PhysiologyCohort().of(p).strength_aerobic_fraction == 0.0
    assert rp.SimulatedPhysiology.for_profile(p).strength_aerobic_fraction == 0.0
    params = gt.draw_runner_physiology(gt.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED), p.vo2_proxy)
    assert rp.SimulatedPhysiology(params, 45.0, 40.0, runner_id=p.runner_id).strength_aerobic_fraction == 0.0


def test_f_is_set_through_the_mechanism_and_is_not_a_drawn_dimension(test_cohort, table):
    from src.simulation import settings_sweep as sw
    assert F not in sw.DIMENSION_ORDER
    assert all(F not in dict(fd.overrides) for w in WORLDS for fd in sw.filed_draws(w))
    with so.applied(_settings(0.3, table)):
        assert gt.STRENGTH_AEROBIC_FRACTION == 0.3
        assert rp.PhysiologyCohort().of(test_cohort[0]).strength_aerobic_fraction == 0.3
    assert gt.STRENGTH_AEROBIC_FRACTION == 0.0
    assert rp.PhysiologyCohort().strength_aerobic_fraction == 0.0


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_a_value_that_is_not_finite_and_non_negative_is_refused(bad, test_cohort):
    with pytest.raises(ValueError):
        rp.PhysiologyCohort(strength_aerobic_fraction=bad)


# ---------------------------------------------------------------------------------------------------- the dose
def _captured(monkeypatch):
    """Every session record() hands to the tracker."""
    seen = []
    real = gt.PhysiologyTracker.add

    def add(self, session):
        seen.append(session)
        return real(self, session)

    monkeypatch.setattr(gt.PhysiologyTracker, "add", add)
    return seen


DAYS = [  # (week, day, activity, goal RPE, distance mi, minutes)
    (1, 1, "easy_run", 4.0, 5.0, 50.0),
    (1, 2, "tempo_run", 8.0, 6.0, 45.0),
    (1, 3, "strength_train", STRENGTH_RPE, 0.0, 40.0),
    (1, 4, "cross_train", 3.0, 0.0, 60.0),
    (1, 5, "long_run", 5.0, 12.0, 110.0),
    (1, 6, "strength_train", STRENGTH_RPE, 0.0, 35.0),
    (2, 1, "interval", 9.0, 5.0, 40.0),
    (2, 3, "strength_train", STRENGTH_RPE, 0.0, 45.0),
]


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("f", SIDE_RUN_VALUES)
def test_only_a_strength_session_moves_and_by_f_x_goal_rpe_x_minutes_on_the_low_channel(
        world, f, test_cohort, table, monkeypatch):
    p = test_cohort[1]
    seen = _captured(monkeypatch)
    ph0 = rp.PhysiologyCohort(world=world).of(p)
    for d in DAYS:
        ph0.record(*d, "full")
    at_zero = list(seen)
    seen.clear()
    with so.applied(_settings(f, table, world)):
        ph = rp.PhysiologyCohort(world=world).of(p)
        for d in DAYS:
            ph.record(*d, "full")
    at_f = list(seen)
    assert len(at_zero) == len(at_f) == len(DAYS)
    for (w, day, activity, rpe, mi, minutes), s0, s in zip(DAYS, at_zero, at_f):
        if activity == "strength_train":
            assert s0.low_load == 0.0 and s0.kind is gt.SessionKind.STRENGTH
            assert s.kind is gt.SessionKind.STRENGTH
            assert s.low_load == f * (rpe * minutes)   # Foster's dose first, as record() takes it
            assert s.high_load == 0.0 and s.distance_mi == 0.0 and s.speed_mps is None
            assert dataclasses.replace(s, low_load=0.0) == s0
        else:
            assert s == s0, f"f reached a {activity} session"


def _history(ph, with_strength=True):
    for d in DAYS:
        if with_strength or d[2] != "strength_train":
            ph.record(*d, "full")


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("f", SIDE_RUN_VALUES)
def test_the_state_is_the_low_channels_arithmetic_on_that_load_and_nothing_else(world, f, test_cohort, table):
    """The state under f equals, field for field, the state of the same history at f = 0 with each strength
    session's f x goal RPE x minutes added at its time as a zero-distance easy run (goal RPE below the high channel's
    threshold): a pure low-channel load. The history holds no cross-training after the first run, so the run's
    bookkeeping (distance 0) reaches no other field."""
    p = test_cohort[2]
    with so.applied(_settings(f, table, world)):
        ph = rp.PhysiologyCohort(world=world).of(p)
        _history(ph)
    ref = rp.PhysiologyCohort(world=world).of(p)
    for (w, day, activity, rpe, mi, minutes) in DAYS:
        ref.record(w, day, activity, rpe, mi, minutes, "full")
        if activity == "strength_train":
            t = rp.day_index(w, day)
            ref._tracker.add(gt.ExecutedSession.run(t, f * (rpe * minutes), 4.0, 0.0, 3.0))
    zero = rp.PhysiologyCohort(world=world).of(p)
    _history(zero)
    for week, day in ((2, 4), (3, 1), (6, 2)):
        a = dataclasses.asdict(ph.state(week, day, "easy_run"))
        b = dataclasses.asdict(ref.state(week, day, "easy_run"))
        z = dataclasses.asdict(zero.state(week, day, "easy_run"))
        assert a == b, sorted(k for k in a if a[k] != b[k])
        assert a["fitness_low"] > z["fitness_low"] and a["fatigue_low"] > z["fatigue_low"]
        assert a["fitness_high"] == z["fitness_high"] and a["fatigue_high"] >= 0.0


@pytest.mark.parametrize("world", WORLDS)
def test_a_history_with_no_strength_session_is_unchanged_by_f(world, test_cohort, table):
    p = test_cohort[3]
    with so.applied(_settings(0.6, table, world)):
        ph = rp.PhysiologyCohort(world=world).of(p)
        _history(ph, with_strength=False)
    zero = rp.PhysiologyCohort(world=world).of(p)
    _history(zero, with_strength=False)
    for week, day in ((2, 4), (6, 2)):
        a, z = ph.state(week, day, "easy_run"), zero.state(week, day, "easy_run")
        assert dataclasses.asdict(a) == dataclasses.asdict(z)


def test_a_strength_session_is_refused_a_high_load_or_a_distance():
    with pytest.raises(ValueError):
        gt.ExecutedSession(0.0, gt.SessionKind.STRENGTH, high_load=10.0)
    with pytest.raises(ValueError):
        gt.ExecutedSession(0.0, gt.SessionKind.STRENGTH, distance_mi=1.0)
    s = gt.ExecutedSession(0.0, gt.SessionKind.STRENGTH, low_load=10.0)   # a low load is accepted
    assert s.low_load == 10.0


# ---------------------------------------------------------------------------------------------------- the manifests
@pytest.fixture
def provenance(monkeypatch):
    """The profiles' store hash, resolved, so that only the fields under test can refuse a store
    (tests/test_c_reaches_the_draw.py's fixture)."""
    from src.data_gen import log_provenance
    monkeypatch.setattr(log_provenance, "profiles_sha256", lambda training: "the test cohort")


@pytest.fixture
def cleared(monkeypatch):
    from src.data_gen.log_store import LogStore
    calls, real = [], LogStore.clear_all
    monkeypatch.setattr(LogStore, "clear_all", lambda self: (calls.append(self.log_dir), real(self))[1])
    return calls


def test_the_manifest_fields_carry_f_under_f_and_nothing_at_the_default(table):
    assert so.MANIFEST_KEY not in run_world.manifest_fields("turnover")
    for f in SIDE_RUN_VALUES:
        with so.applied(_settings(f, table)):
            assert run_world.manifest_fields("turnover")[so.MANIFEST_KEY][F] == f


def _store(tmp_path, name, settings=None):
    from src.data_gen import log_provenance
    d = tmp_path / name
    d.mkdir()
    if settings is None:
        log_provenance.write_manifest(str(d), dict(run_world.manifest_fields("turnover")))
    else:
        with so.applied(settings):
            log_provenance.write_manifest(str(d), dict(run_world.manifest_fields("turnover")))
    return str(d)


def test_a_shared_store_made_under_another_f_is_refused_both_ways(tmp_path, table):
    s3, s6 = _settings(0.3, table), _settings(0.6, table)
    store3, store6, store0 = _store(tmp_path, "f03", s3), _store(tmp_path, "f06", s6), _store(tmp_path, "f0")
    with so.applied(s3):
        run_world.require_training_logs(store3, "turnover")
        for other in (store6, store0):
            with pytest.raises(ValueError, match="overrides"):
                run_world.require_training_logs(other, "turnover")
    run_world.require_training_logs(store0, "turnover")
    for other in (store3, store6):
        with pytest.raises(ValueError, match="overrides"):
            run_world.require_training_logs(other, "turnover")


@pytest.mark.parametrize("name", ["logreg", "TFN"])
def test_a_generators_store_made_under_another_f_is_regenerated(name, test_cohort, tmp_path, monkeypatch,
                                                                   provenance, cleared, table):
    import importlib
    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen import log_provenance
    mod_name, const, cls_name = {"logreg": ("src.simulation.logreg_simulation", "TRAINING_DIR", "LogRegSimulation"),
                                 "TFN": ("src.simulation.tfn_simulation", "TRAINING_LOG_DIR", "TFNSimulation")}[name]
    module = importlib.import_module(mod_name)
    monkeypatch.setattr(module, const, str(tmp_path))
    runners = list(test_cohort[:2])

    def made(f):
        gen = object.__new__(getattr(module, cls_name))
        gen.constraint, gen.seed, gen._seed, gen.world = ConstraintLayer(), 42, 42, gt.DoseResponseWorld.TURNOVER
        before = len(cleared)
        with contextlib.redirect_stdout(io.StringIO()):
            if f is None:
                gen._generate_training_logs(runners)
            else:
                with so.applied(_settings(f, table)):
                    gen._generate_training_logs(runners)
        return len(cleared) - before, json.loads((tmp_path / log_provenance.MANIFEST_NAME).read_text("utf-8"))

    count, manifest = made(0.3)
    assert count == 1 and manifest[so.MANIFEST_KEY][F] == 0.3
    assert made(0.3)[0] == 0, "the same f's store was not reused"
    count, manifest = made(None)
    assert count == 1 and so.MANIFEST_KEY not in manifest, "a store made under f = 0.3 was reused at the default"
    assert made(None)[0] == 0
    count, manifest = made(0.6)
    assert count == 1 and manifest[so.MANIFEST_KEY][F] == 0.6, "a store at the default was reused under f = 0.6"


def test_the_pretrain_manifest_carries_f_and_refuses_artifacts_made_under_another(test_cohort, tmp_path,
                                                                                    monkeypatch, provenance, table):
    from src.training import two_tower_pretrain as ttp
    monkeypatch.setattr(ttp, "build_training_split", lambda profiles: (list(profiles), []))
    paths = [str(tmp_path / n) for n in ("runner.weights.h5", "plan.weights.h5", "normalisation.json")]
    for const, path in zip(("RUNNER_WEIGHTS", "PLAN_WEIGHTS", "NORMALIZATION_PATH"), paths):
        monkeypatch.setattr(ttp, const, path)
        with open(path, "wb") as fh:
            fh.write(b"artifact")
    runners = list(test_cohort[:2])
    with so.applied(_settings(0.3, table)):
        mine = ttp.expected_pretrain_manifest(runners, 42, gt.DoseResponseWorld.TURNOVER, run_world.DEFAULT_C)
        assert mine[so.MANIFEST_KEY][F] == 0.3
        ttp.write_pretrain_manifest(mine)
        assert ttp.pretrain_artifacts_verdict(mine, *paths)[0] == "match"
    zero = ttp.expected_pretrain_manifest(runners, 42, gt.DoseResponseWorld.TURNOVER, run_world.DEFAULT_C)
    assert so.MANIFEST_KEY not in zero
    assert ttp.pretrain_artifacts_verdict(zero, *paths)[0] == "manifest_differs"
    with so.applied(_settings(0.6, table)):
        theirs = ttp.expected_pretrain_manifest(runners, 42, gt.DoseResponseWorld.TURNOVER, run_world.DEFAULT_C)
        assert ttp.pretrain_artifacts_verdict(theirs, *paths)[0] == "manifest_differs"




# ---------------------------------------------------------------------------------------------------- the reach
# f's threading: f, installed through the mechanism, reaches the physiology every pipeline plays its
# runners on (each driver, each training-log generator, the oracle's own fork, the leak harness), read at the
# holder's construction; and 0 there with nothing installed. The harness of tests/test_c_reaches_the_draw.py
# builds and stops each pipeline, as it does for C; what is read here is the holder's f, not its draw.
def _run_world_tests():
    from tests import test_c_reaches_the_draw as RUN_WORLD_TESTS
    return RUN_WORLD_TESTS


def _first_fs(module, mp, n):
    RUN_WORLD_TESTS, seen, real = _run_world_tests(), {}, module.run_day

    def day(*, runner_physiology, profile, **kw):
        seen.setdefault(profile.runner_id, runner_physiology.strength_aerobic_fraction)
        if len(seen) >= n:
            raise RUN_WORLD_TESTS.Stop
        return real(runner_physiology=runner_physiology, profile=profile, **kw)

    mp.setattr(module, "run_day", day)
    return seen


@pytest.fixture(scope="module")
def two(test_cohort):
    return list(test_cohort[:2])


@pytest.mark.parametrize("name", ["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed",
                                  "logreg-interaction", "TFN", "TFN-no-physio", "TFN-no-fitness",
                                  "TFN-no-constraint", "heuristic", "oracle"])
def test_f_reaches_every_drivers_physiology(name, two, table, tmp_path, monkeypatch):
    RUN_WORLD_TESTS = _run_world_tests()
    assert set(RUN_WORLD_TESTS.DRIVERS) >= {name}
    for f in (None, 0.6):
        with monkeypatch.context() as mp, (so.applied(_settings(f, table)) if f else contextlib.nullcontext()):
            mp.chdir(tmp_path)
            mp.delenv("TALARIA_ACTION_AUDIT", raising=False)
            module, sim = RUN_WORLD_TESTS.prepared(name, None, two, mp)
            seen = _first_fs(module, mp, len(two))
            with pytest.raises(RUN_WORLD_TESTS.Stop):
                RUN_WORLD_TESTS.simulate(name, sim, two)
            assert seen == {p.runner_id: (f or 0.0) for p in two}


@pytest.mark.parametrize("name", ["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed",
                                  "logreg-interaction", "TFN", "TFN-no-physio", "TFN-no-fitness",
                                  "TFN-no-constraint"])
def test_f_reaches_every_training_log_generators_physiology(name, two, table, tmp_path, monkeypatch):
    RUN_WORLD_TESTS = _run_world_tests()
    assert set(RUN_WORLD_TESTS.GENERATORS) >= {name}
    for f in (None, 0.6):
        with monkeypatch.context() as mp, (so.applied(_settings(f, table)) if f else contextlib.nullcontext()):
            module, generate = RUN_WORLD_TESTS.generator(name, None, mp, tmp_path / f"train-{f}")
            seen = _first_fs(module, mp, len(two))
            with pytest.raises(RUN_WORLD_TESTS.Stop), contextlib.redirect_stdout(io.StringIO()):
                generate(list(two))
            assert seen == {p.runner_id: (f or 0.0) for p in two}


def test_the_oracles_own_fork_plays_at_its_f(two, table, tmp_path, monkeypatch):
    RUN_WORLD_TESTS = _run_world_tests()
    for f in (None, 0.6):
        with monkeypatch.context() as mp, (so.applied(_settings(f, table)) if f else contextlib.nullcontext()):
            mp.chdir(tmp_path)
            module, sim = RUN_WORLD_TESTS.prepared("oracle", None, two[:1], mp, stubbed=False)
            forked, real = {}, module.run_day

            def day(*, runner_physiology, profile, **kw):
                cohort = getattr(sim, "_physiology", None)
                if cohort is not None and runner_physiology is not cohort._by_runner.get(profile.runner_id):
                    forked.setdefault(profile.runner_id, runner_physiology.strength_aerobic_fraction)
                    raise RUN_WORLD_TESTS.Stop
                return real(runner_physiology=runner_physiology, profile=profile, **kw)

            mp.setattr(module, "run_day", day)
            with pytest.raises(RUN_WORLD_TESTS.Stop):
                RUN_WORLD_TESTS.simulate("oracle", sim, two[:1])
            assert forked == {two[0].runner_id: (f or 0.0)}


def test_the_leak_harness_takes_f(two, table, tmp_path, monkeypatch):
    from src.simulation import logreg_simulation
    from tests import leak_harness as LH
    RUN_WORLD_TESTS = _run_world_tests()
    for f in (None, 0.6):
        with monkeypatch.context() as mp, (so.applied(_settings(f, table)) if f else contextlib.nullcontext()):
            seen = _first_fs(logreg_simulation, mp, len(two))
            with pytest.raises(RUN_WORLD_TESTS.Stop):
                LH.gen_logs(list(two), str(tmp_path / f"logs-{f}"))
            assert seen == {p.runner_id: (f or 0.0) for p in two}
            cohort = LH.replay_physiology(two, {p.runner_id: [] for p in two})
            assert {cohort.of(p).strength_aerobic_fraction for p in two} == {f or 0.0}


# ---------------------------------------------------------------------------------------------------- AT-2's dose
def test_acceptances_dose_probe_reads_f_through_record(table):
    """The acceptance script's AT-2 dose hands each day to SimulatedPhysiology.record unbound, on a
    stand-in with no f of its own (src/evaluation/acceptance.py, _DoseProbe; the dose is read from
    SimulatedPhysiology.record, never copied). A strength day carries none at f = 0, as the script states, and the f
    in force under f (as a holder constructed then would)."""
    from src.evaluation import acceptance
    assert acceptance._record_dose(45.0, 1, 2, "strength_train", 6, 0.0, 40.0) == 0.0
    with so.applied(_settings(0.3, table)):
        assert acceptance._record_dose(45.0, 1, 2, "strength_train", 6, 0.0, 40.0) == 0.3 * (6 * 40.0)
        assert acceptance._record_dose(45.0, 1, 2, "easy_run", 3, 5.0, 44.0) == 3 * 44.0
    assert acceptance._record_dose(45.0, 1, 2, "strength_train", 6, 0.0, 40.0) == 0.0
