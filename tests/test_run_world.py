"""
The world a driver is given reaches the generator.

Checked here: the world at the drivers, and the world and C that a store's manifest names.

No trained arm selects anything. Every driver runs its own simulate() with a
hash stub for selection and nothing evaluated; the oracle, a reference, also
keeps its own selection in one test, for its fork. Runners are the declared
test cohort's. No outcome figure is asserted or kept.
"""

import contextlib
import copy
import dataclasses
import functools
import importlib
import io
import json
import os
import runpy
import sys
import types
import zlib

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

from src.simulation import ground_truth_physiology as gt
from src.simulation import run_world
from src.simulation import runner_physiology as rp
from tests import leak_harness as LH
from tests.property_check_harness import CALENDAR_DATE, fixed_calendar     # the fixed calendar


@pytest.fixture(scope="module", autouse=True)
def _held_calendar():
    """Every wearable record and check-in this
    module builds, when its caller passes no date, carries CALENDAR_DATE, not the day the process runs.
    The two worlds' driven and generated runs, made minutes apart and cached, are compared in
    assert_paired, whose "wearable" cell carries the record's date."""
    with fixed_calendar():
        yield


def test_the_calendar_is_held_in_this_module(runners):   # fails without _held_calendar
    with LH.moved_clock(1):
        assert LH.calendar_seen(runners[0]) == (CALENDAR_DATE, (CALENDAR_DATE.isoformat(),) * 3)


TURNOVER = gt.DoseResponseWorld.TURNOVER
MONOTONE = gt.DoseResponseWorld.MONOTONE
WORLDS = (TURNOVER, MONOTONE)
OTHER = {TURNOVER: MONOTONE, MONOTONE: TURNOVER}
SEED = 42
worlds = pytest.mark.parametrize("world", WORLDS, ids=lambda w: w.value)

# name: (module in src.simulation, class, the store's attribute)
DRIVERS = {
    "logreg":            ("logreg_simulation", "LogRegSimulation", "store"),
    "xgb":               ("xgb_simulation", "XGBSimulation", "store"),
    "sasrec":            ("sasrec_simulation", "SASRecSimulation", "store"),
    "transformer":       ("transformer_simulation", "TransformerSimulation", "store"),
    "two_tower":         ("two_tower_simulation", "TwoTowerSimulation", "store"),
    "xgb-fixed":         ("xgb_fixed_simulation", "XGBFixedSimulation", "store"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation", "store"),
    "TFN":               ("tfn_simulation", "TFNConfigSimulation", "store"),
    "TFN-no-physio":     ("tfn_no_physio_simulation", "TFNNoPhysioSimulation", "_store"),
    "TFN-no-fitness":    ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation", "_store"),
    "TFN-no-constraint": ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation", "_store"),
    "heuristic":         ("oracle_simulation", "HeuristicSimulation", "store"),
    "oracle":            ("oracle_simulation", "OracleSimulation", "store"),
}
drivers = pytest.mark.parametrize("name", DRIVERS)

# name: (module, the training-log directory's name in it, class or None for a module function)
GENERATORS = {
    "logreg":            ("src.simulation.logreg_simulation", "TRAINING_DIR", "LogRegSimulation"),
    "xgb":               ("src.simulation.xgb_simulation", "TRAINING_DIR", "XGBSimulation"),
    "sasrec":            ("src.simulation.sasrec_simulation", "TRAINING_DIR", "SASRecSimulation"),
    "transformer":       ("src.simulation.transformer_simulation", "TRAINING_DIR", "TransformerSimulation"),
    "two_tower":         ("src.training.two_tower_pretrain", "TRAINING_DIR", None),
    "xgb-fixed":         ("src.simulation.xgb_fixed_simulation", "TRAINING_DIR", "XGBFixedSimulation"),
    "logreg-interaction": ("src.simulation.logreg_interaction_simulation", "TRAINING_DIR",
                           "LogRegInteractionSimulation"),
    "TFN":               ("src.simulation.tfn_simulation", "TRAINING_LOG_DIR", "TFNSimulation"),
    "TFN-no-physio":     ("src.simulation.tfn_no_physio_simulation", "TRAINING_LOG_DIR", "TFNNoPhysioSimulation"),
    "TFN-no-fitness":    ("src.simulation.tfn_no_fitness_simulation", "TRAINING_LOG_DIR", "TFNNoFitnessSimulation"),
    "TFN-no-constraint": ("src.simulation.tfn_no_constraint_simulation", "TRAINING_LOG_DIR",
                          "TFNNoConstraintSimulation"),
}
generators = pytest.mark.parametrize("name", GENERATORS)

REUSE = ("TFN", "TFN-no-physio", "TFN-no-fitness", "TFN-no-constraint")


class Stop(Exception):
    """Raised by a stub once it has seen what the test needs."""


@pytest.fixture(scope="module")
def runners():
    from src.data_gen import profile_generator as pg
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(1_100_000, 1_100_002)]           # the declared test cohort's first two


def stub_select(*args, **kwargs):
    profile = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def stub_reference(p, week, phase, candidates, pool, wearable):
    return stub_select(p, pool), None


def construct(name, **world):
    """The driver, built by its own constructor."""
    module = importlib.import_module(f"src.simulation.{DRIVERS[name][0]}")
    cls = getattr(module, DRIVERS[name][1])
    if name == "TFN":
        from src.models.tfn.tfn_recommender import TFNConfig
        return module, cls(TFNConfig.tfn(), **world)
    return module, cls(**world)


def prepared(name, world, runners, mp, stubbed=True):
    """A constructed driver as prepare() leaves it, with selection stubbed and the evaluation removed."""
    module, sim = construct(name, world=world)
    rec = types.SimpleNamespace(select_plan=stub_select, uq_wrapper=None, _uq_wrapper=None, config=None)
    sim.recommender = sim._recommender = rec
    if stubbed and name in ("heuristic", "oracle"):
        sim._select_plan = stub_reference
    if name == "two_tower":
        sim._select_plan = stub_select
    sim._simulation = list(runners)
    sim._split = ([], list(runners))
    if hasattr(sim, "_evaluate_and_export"):
        sim._evaluate_and_export = lambda *a, **k: {}
    else:
        sim.evaluator = types.SimpleNamespace(evaluate=lambda **k: {}, export_spss_csv=lambda **k: None)
        for writer in ("_write_by_type_csv", "_write_by_phase_csv", "_write_full_report"):
            mp.setattr(module, writer, lambda *a, **k: None)
    return module, sim


def simulate(name, sim, runners):
    with contextlib.redirect_stdout(io.StringIO()):
        if name == "TFN":
            return sim.simulate(list(runners), [], seed=SEED)
        return sim.simulate(seed=SEED)


def watch(module, mp):
    """Record what each executed day and each runner-week was given."""
    from src.simulation import adherence_model

    seen = types.SimpleNamespace(worlds=[], trackers=[], readings={}, params={}, wearable={}, context={}, seeds=[],
                                 catalog={})
    real_day, real_context = module.run_day, adherence_model.week_context
    # The day's skip is S1's draw on the execution stream, _execution_uniform("skip", runner, week, day), with the
    # runner's propensity ("skip_propensity"). Both are taken on each day reaching S1, a set S0 fixes without reading
    # the world. Each is captured with its key and value. S2's amounts draws are not in this stream: "under_share" is
    # drawn only when under-reach fires, which reads the fatigue the world changes.
    real_catalog, draw = module.build_plan_catalog, adherence_model._execution_uniform

    def day(*, runner_physiology, profile, activity_type, week_number, day_number, **kw):
        key = (profile.runner_id, week_number, day_number)
        seen.worlds.append(runner_physiology.world)
        seen.trackers.append(runner_physiology._tracker.world)
        seen.readings[key] = runner_physiology.reading(week_number, day_number, activity_type)
        seen.params[profile.runner_id] = runner_physiology.params
        seen.wearable[key] = kw["wearable"]
        with mp.context() as inner:

            def stream(*parts):
                value = draw(*parts)
                if parts[0] in ("skip", "skip_propensity"):
                    seen.seeds.append((key, parts, value))
                return value

            inner.setattr(adherence_model, "_execution_uniform", stream)
            return real_day(runner_physiology=runner_physiology, profile=profile, activity_type=activity_type,
                            week_number=week_number, day_number=day_number, **kw)

    def context(runner_id, week_number, *a, **k):
        out = real_context(runner_id, week_number, *a, **k)
        seen.context[(runner_id, week_number)] = out
        return out

    def catalog(week, phase, profile, *a, **k):
        out = real_catalog(week, phase, profile, *a, **k)
        seen.catalog[(profile.runner_id, week)] = copy.deepcopy(out)      # before the driver stamps it
        return out

    mp.setattr(module, "run_day", day)
    mp.setattr(module, "build_plan_catalog", catalog)
    mp.setattr(adherence_model, "week_context", context)
    return seen


def replayed(logs, runners, world):
    """The readings an independent replay of these logs gives in this world."""
    from src.simulation import adherence_model   # the dose minutes, below
    out = {}
    for p in runners:
        phys = rp.SimulatedPhysiology.for_profile(p, world=world)
        for e in sorted(logs[p.runner_id], key=lambda e: (e.week_number, e.day_number)):
            r = out[(p.runner_id, e.week_number, e.day_number)] = phys.reading(
                e.week_number, e.day_number, e.prescribed_activity_type)
            # An executed run logs its watch time
            # and records its dose minutes (adherence_model.executed_duration_min at the reading), so the replay
            # records the dose minutes, as run_day does.
            minutes = e.actual_duration_min
            if (e.prescribed_activity_type in rp.RUN_ACTIVITIES and e.actual_distance_mi > 0.0
                    and e.adherence_status in rp.EXECUTED_STATUSES):
                minutes = adherence_model.executed_duration_min(p, e.prescribed_activity_type, e.actual_distance_mi, r)
            phys.record(e.week_number, e.day_number, e.prescribed_activity_type, e.prescribed_rpe_target,
                        e.actual_distance_mi, minutes, e.adherence_status)
    return out


@pytest.fixture(scope="module")
def driven(runners, tmp_path_factory):
    """driven(name, world): that driver's own simulate() in that world, run once."""
    @functools.lru_cache(maxsize=None)
    def run(name, world):
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(tmp_path_factory.mktemp("drive"))
            mp.delenv("TALARIA_ACTION_AUDIT", raising=False)
            module, sim = prepared(name, world, runners, mp)
            seen = watch(module, mp)
            simulate(name, sim, runners)
            store = getattr(sim, DRIVERS[name][2])
            seen.logs = store.load_all_runners()
            seen.label = run_world.store_world(store.log_dir)
        return seen
    return run


def generator(name, world, mp, log_dir):
    """The pipeline's own training-log generator in world, writing into log_dir."""
    from src.constraints.constraint_layer import ConstraintLayer

    mod_name, const, cls_name = GENERATORS[name]
    module = importlib.import_module(mod_name)
    mp.setattr(module, const, str(log_dir))
    if cls_name is None:
        return module, lambda training: module._generate_training_logs(training, world)
    gen = object.__new__(getattr(module, cls_name))
    gen.constraint, gen.seed, gen._seed, gen.world = ConstraintLayer(), SEED, SEED, world
    return module, gen._generate_training_logs


@pytest.fixture(scope="module")
def generated(runners, tmp_path_factory):
    """generated(name, world): that pipeline's training logs in that world, made once."""
    @functools.lru_cache(maxsize=None)
    def run(name, world):
        from src.data_gen.log_store import LogStore
        with pytest.MonkeyPatch.context() as mp:
            log_dir = tmp_path_factory.mktemp("train")
            module, generate = generator(name, world, mp, log_dir)
            seen = watch(module, mp)
            with contextlib.redirect_stdout(io.StringIO()):
                generate(list(runners))
            seen.logs = LogStore(log_dir=str(log_dir)).load_all_runners()
        return seen
    return run


# ---------------------------------------------------------------- the parameter
@drivers
def test_every_driver_takes_the_world_and_defaults_to_turnover(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert construct(name)[1].world is TURNOVER
    assert construct(name, world="monotone")[1].world is MONOTONE
    with pytest.raises(ValueError):
        construct(name, world="descending")


def test_the_tfn_orchestrator_and_the_pretraining_take_the_world(tmp_path, monkeypatch):
    from src.simulation.tfn_simulation import TFNSimulation
    from src.training.two_tower_pretrain import TwoTowerPretrain

    monkeypatch.chdir(tmp_path)
    for cls in (TFNSimulation, TwoTowerPretrain):
        assert cls().world is TURNOVER
        assert cls(world="monotone").world is MONOTONE
        with pytest.raises(ValueError):
            cls(world="descending")


# ---------------------------------------------------------------- it reaches the generator
@drivers
@worlds
def test_the_world_a_driver_is_given_reaches_the_generator(name, world, driven, runners):
    seen = driven(name, world)
    assert len(seen.worlds) == len(runners) * 20 * 7
    assert set(seen.worlds) == {world} and set(seen.trackers) == {world}


@drivers
@worlds
def test_evaluation_logs_are_generated_in_their_world(name, world, driven, runners):
    seen = driven(name, world)
    assert seen.label == world.value
    assert replayed(seen.logs, runners, world) == seen.readings
    # the control: the same logs replayed in the other world do not give what the runners read
    assert replayed(seen.logs, runners, OTHER[world]) != seen.readings


@generators
@worlds
def test_training_logs_are_generated_in_their_world(name, world, generated, runners):
    seen = generated(name, world)
    assert len(seen.worlds) == len(runners) * 20 * 7
    assert set(seen.worlds) == {world} and set(seen.trackers) == {world}
    assert replayed(seen.logs, runners, world) == seen.readings
    assert replayed(seen.logs, runners, OTHER[world]) != seen.readings


@worlds
def test_the_oracles_own_fork_plays_in_its_world(world, runners, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module, sim = prepared("oracle", world, runners[:1], monkeypatch, stubbed=False)
    seen = watch(module, monkeypatch)
    simulate("oracle", sim, runners[:1])
    assert len(seen.worlds) > 20 * 7, "no counterfactual was played"
    assert set(seen.worlds) == {world} and set(seen.trackers) == {world}


@worlds
def test_the_leak_harness_takes_the_world(world, runners, tmp_path, monkeypatch):
    from src.simulation import logreg_simulation
    from tests import leak_harness as LH

    seen = watch(logreg_simulation, monkeypatch)
    logs = LH.gen_logs(list(runners), str(tmp_path / "logs"), world=world)
    assert set(seen.trackers) == {world}
    cohort = LH.replay_physiology(runners, logs, world=world)
    assert {cohort.of(p)._tracker.world for p in runners} == {world}


# ---------------------------------------------------------------- pairing
def exogenous(seen):
    return {
        "physiology draws": seen.params,
        "disruption": {k: v.disrupted for k, v in seen.context.items()},
        "weekly multiplier": {k: v.executed_load_multiplier for k, v in seen.context.items()},
        "wearable": seen.wearable,
        "adherence stream": seen.seeds,
        "catalog": seen.catalog,
    }


def assert_paired(built, mono):
    built, mono = exogenous(built), exogenous(mono)
    for what in built:
        assert built[what], f"nothing captured for {what}"
        assert built[what] == mono[what], f"{what} differs between the worlds"


@drivers
def test_the_worlds_are_paired_in_every_driver(name, driven):
    assert_paired(driven(name, TURNOVER), driven(name, MONOTONE))


@generators
def test_the_worlds_are_paired_in_every_training_log_generator(name, generated):
    assert_paired(generated(name, TURNOVER), generated(name, MONOTONE))


# ---------------------------------------------------------------- world and C
@pytest.fixture
def provenance(monkeypatch):
    """The profiles' store hash, resolved, so that only the fields under test can refuse a store."""
    from src.data_gen import log_provenance
    monkeypatch.setattr(log_provenance, "profiles_sha256", lambda training: "the test cohort")


@pytest.fixture
def cleared(monkeypatch):
    from src.data_gen.log_store import LogStore
    calls, real = [], LogStore.clear_all
    monkeypatch.setattr(LogStore, "clear_all", lambda self: (calls.append(self.log_dir), real(self))[1])
    return calls


@generators
def test_check_5_a_log_store_of_another_world_or_c_is_refused(name, runners, tmp_path, monkeypatch, provenance,
                                                              cleared):
    from src.data_gen import log_provenance

    path = tmp_path / log_provenance.MANIFEST_NAME

    def made(world):
        before = len(cleared)
        with contextlib.redirect_stdout(io.StringIO()):
            generator(name, world, monkeypatch, tmp_path)[1](list(runners))
        return len(cleared) - before, json.loads(path.read_text(encoding="utf-8"))

    count, manifest = made(TURNOVER)
    assert count == 1
    assert (manifest["world"], manifest["central_optimum_au_per_day"]) == \
        ("turnover", gt.CENTRAL_OPTIMUM_AU_PER_DAY)
    assert made(TURNOVER)[0] == 0, "the same world's store was not reused"

    count, manifest = made(MONOTONE)
    assert count == 1 and manifest["world"] == "monotone", "a turnover store was reused in the monotone world"
    assert made(MONOTONE)[0] == 0
    assert made(TURNOVER)[0] == 1, "a monotone store was reused in the turnover world"

    manifest = json.loads(path.read_text(encoding="utf-8"))
    for field, value in (("central_optimum_au_per_day", 350.0), ("world", None)):
        stale = dict(manifest, **{field: value})
        if value is None:
            del stale[field]                    # a store written without the field
        path.write_text(json.dumps(stale), encoding="utf-8")
        assert made(TURNOVER)[0] == 1, f"a store with another or no {field} was reused"


def test_check_5_the_c_a_manifest_names_is_the_c_that_reached_the_draw(runners):
    C = run_world.manifest_fields(MONOTONE)["central_optimum_au_per_day"]
    for p in runners:
        drawn = gt.draw_runner_physiology(gt.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED), p.vo2_proxy,
                                          central_optimum_au_per_day=C)
        assert rp.PhysiologyCohort(world=MONOTONE).of(p).params == drawn
        # the control: another C draws another runner
        other = gt.draw_runner_physiology(gt.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED), p.vo2_proxy,
                                          central_optimum_au_per_day=350.0)
        assert dataclasses.asdict(other) != dataclasses.asdict(drawn)


@worlds
def test_check_5_pretrain_artifacts_of_another_world_or_c_are_refused(world, runners, tmp_path, monkeypatch,
                                                                      provenance):
    from src.training import two_tower_pretrain as ttp

    monkeypatch.setattr(ttp, "build_training_split", lambda profiles: (list(profiles), []))
    paths = [str(tmp_path / n) for n in ("runner.weights.h5", "plan.weights.h5", "normalisation.json")]
    for const, path in zip(("RUNNER_WEIGHTS", "PLAN_WEIGHTS", "NORMALIZATION_PATH"), paths):
        monkeypatch.setattr(ttp, const, path)
        with open(path, "wb") as f:
            f.write(b"artifact")

    mine = ttp.expected_pretrain_manifest(list(runners), SEED, world)
    assert (mine["world"], mine["central_optimum_au_per_day"]) == (world.value, gt.CENTRAL_OPTIMUM_AU_PER_DAY)
    ttp.write_pretrain_manifest(mine)
    assert ttp.pretrain_artifacts_verdict(mine, *paths)[0] == "match"

    theirs = ttp.expected_pretrain_manifest(list(runners), SEED, OTHER[world])
    assert ttp.pretrain_artifacts_verdict(theirs, *paths)[0] == "manifest_differs"
    another_c = dict(mine, central_optimum_au_per_day=350.0)
    assert ttp.pretrain_artifacts_verdict(another_c, *paths)[0] == "manifest_differs"


@worlds
def test_the_pretraining_hands_its_world_to_its_manifest_and_generator(world, runners, tmp_path, monkeypatch):
    from src.training import two_tower_pretrain as ttp

    seen = {}

    def expected(profiles, seed, given, c):
        seen["manifest"], seen["manifest C"] = given, c
        return {}

    def generate(training, given, c):
        seen["generator"], seen["generator C"] = given, c
        raise Stop

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ttp, "load_profiles", lambda *a, **k: list(runners))
    monkeypatch.setattr(ttp, "build_training_split", lambda profiles: (list(profiles), []))
    monkeypatch.setattr(ttp, "expected_pretrain_manifest", expected)
    monkeypatch.setattr(ttp, "remove_pretrain_manifest", lambda: None)
    monkeypatch.setattr(ttp, "_write_split_log", lambda *a, **k: None)
    monkeypatch.setattr(ttp, "_generate_training_logs", generate)
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        ttp.TwoTowerPretrain(world=world).run()
    assert seen == {"manifest": world, "generator": world,
                    "manifest C": run_world.DEFAULT_C, "generator C": run_world.DEFAULT_C}


@worlds
def test_two_tower_checks_and_retrains_its_artifacts_in_its_world(world, runners, tmp_path, monkeypatch):
    from src.simulation import two_tower_simulation as tts

    seen = {}

    def expected(profiles, seed, given, c):
        seen["manifest"], seen["manifest C"] = given, c
        return {}

    def pretrain(seed, world, central_optimum_au_per_day):
        seen["retraining"], seen["retraining C"] = world, central_optimum_au_per_day
        raise Stop

    monkeypatch.chdir(tmp_path)
    sim = tts.TwoTowerSimulation(world=world)
    monkeypatch.setattr(tts.two_tower_pretrain, "expected_pretrain_manifest", expected)
    monkeypatch.setattr(tts.two_tower_pretrain, "pretrain_artifacts_verdict",
                        lambda *a, **k: ("manifest_differs", "a test"))
    monkeypatch.setattr(tts.two_tower_pretrain, "TwoTowerPretrain", pretrain)
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        sim._load_pretrained_weights(list(runners))
    assert seen == {"manifest": world, "retraining": world,
                    "manifest C": run_world.DEFAULT_C, "retraining C": run_world.DEFAULT_C}


@worlds
def test_tfn_refuses_to_train_on_another_worlds_shared_logs(world, runners, tmp_path, monkeypatch):
    from src.data_gen import log_provenance
    from src.simulation import tfn_simulation

    monkeypatch.chdir(tmp_path)
    shared = str(tmp_path / "shared")
    monkeypatch.setattr(tfn_simulation, "TRAINING_LOG_DIR", shared)
    trained = []
    _, sim = construct("TFN", world=world)
    sim.recommender = types.SimpleNamespace(train=lambda **k: trained.append(k))

    log_provenance.write_manifest(shared, run_world.manifest_fields(OTHER[world]))
    with pytest.raises(ValueError, match="nothing trained"):
        sim.train(list(runners), list(runners))
    assert not trained
    log_provenance.write_manifest(shared, run_world.manifest_fields(world))
    sim.train(list(runners), list(runners))
    assert len(trained) == 1

    # no manifest says turnover, as every store without the field was
    log_provenance.remove_manifest(shared)
    if world is MONOTONE:
        with pytest.raises(ValueError, match="nothing trained"):
            sim.train(list(runners), list(runners))
    else:
        sim.train(list(runners), list(runners))


@worlds
def test_the_tfn_orchestrator_hands_each_configuration_its_world(world, runners, tmp_path, monkeypatch):
    from src.simulation import tfn_simulation as m

    given = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m.TFNSimulation, "prepare", lambda self: (list(runners), list(runners), []))
    monkeypatch.setattr(m, "TFNConfigSimulation", lambda config, seed, world, central_optimum_au_per_day: (
        given.append(world), types.SimpleNamespace(run=lambda **k: {}))[1])
    with contextlib.redirect_stdout(io.StringIO()):
        m.TFNSimulation(world=world).run()
    assert given and set(given) == {world}


# ---------------------------------------------------------------- the evaluation store's label
def test_a_turnover_store_carries_no_label_and_drops_a_stale_one(tmp_path):
    store = str(tmp_path)
    run_world.label_store(store, MONOTONE)
    assert os.listdir(store) == [run_world.LABEL_NAME] and run_world.store_world(store) == "monotone"
    run_world.label_store(store, TURNOVER)
    assert os.listdir(store) == [] and run_world.store_world(store) == "turnover"


@pytest.mark.parametrize("name", REUSE)
@worlds
def test_re_evaluation_refuses_another_worlds_store(name, world, runners, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module, sim = construct(name, world=world)
    evaluated = []
    monkeypatch.setattr(module, "reevaluation_requested", lambda *a, **k: True)
    sim._evaluate_and_export = lambda *a, **k: evaluated.append(a)
    sim._prepare_data = lambda: (list(runners), [], list(runners))
    args = (list(runners), [], list(runners)) if name == "TFN" else ()
    log_dir = getattr(sim, DRIVERS[name][2]).log_dir

    run_world.label_store(log_dir, OTHER[world])
    with pytest.raises(ValueError, match="nothing evaluated"):
        sim.run(*args, reevaluate_existing_logs=True)
    assert not evaluated
    run_world.label_store(log_dir, world)
    sim.run(*args, reevaluate_existing_logs=True)
    assert len(evaluated) == 1


# ---------------------------------------------------------------- the replicate matrix
def matrix_configs():
    from src.simulation.replicate_matrix import CONFIGS
    return CONFIGS + ["TFN-no-physio"]          # in MODULES, outside CONFIGS


@pytest.mark.parametrize("config", matrix_configs())
def test_the_matrix_builds_every_configuration_in_its_world(config, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    from src.training import two_tower_pretrain

    given = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M, "CONFIGS", matrix_configs())

    class Pretrain:
        def __init__(self, seed, world, central_optimum_au_per_day):
            given.append(world)

        def run(self):
            pass

    class Orchestrator:
        def __init__(self, seed, world, central_optimum_au_per_day):
            given.append(world)

        def prepare(self):
            return [], [], []

    class Driver:
        def __init__(self, *args, world, **kw):
            given.append(world)
            raise Stop

    if config in M.TFN_LABELS or config in M.TFN_REPLICATES:
        from src.simulation import tfn_simulation
        monkeypatch.setattr(tfn_simulation, "TRAINING_LOG_DIR", str(tmp_path / "shared"))
        monkeypatch.setattr(tfn_simulation, "TFNSimulation", Orchestrator)
        monkeypatch.setattr(tfn_simulation, "TFNConfigSimulation", Driver)
        expected = 2
    else:
        mod_name, cls_name = M.MODULES[config]
        module = importlib.import_module(f"src.simulation.{mod_name}")
        monkeypatch.setattr(module, cls_name, Driver)
        for const in ("TRAINING_DIR", "TRAINING_LOG_DIR"):
            if hasattr(module, const):
                monkeypatch.setattr(module, const, str(tmp_path / "training"))
        expected = 1
        if config == "two_tower":
            monkeypatch.setattr(two_tower_pretrain, "TRAINING_DIR", str(tmp_path / "pretrain"))
            monkeypatch.setattr(two_tower_pretrain, "TwoTowerPretrain", Pretrain)
            expected = 2

    if config in M.TYPE_BLIND_CONFIGS + M.RUNG_CONFIGS:   # type_blind's (and a rung's floor) schedule
        from src.evaluation import estimand as E
        from src.simulation import type_blind as TB
        from src.simulation import type_blind_simulation as tbs
        member, sched = E.member_of("monotone", run_world.DEFAULT_C), TB.Schedule.start()
        # type_blind-ll runs its own arm's schedule, from its own directory and variable; a rung's floor is
        # type_blind's.
        arm = config if config in M.TYPE_BLIND_CONFIGS else "type_blind"
        where = tmp_path / ("schedules" if arm == "type_blind" else "schedules_ll")
        from tests.test_study_wiring import rung_provenance, tb_provenance
        tbs.write_schedule(str(where / f"{member}.json"),
                           {"schema": tbs.SCHEDULE_SCHEMA, "schema_version": tbs.SCHEDULE_SCHEMA_VERSION,
                            "arm": arm, "member": member, "objective": tbs.ARMS[arm]["objective"],
                            "schedule": sched.as_lists(), "schedule_sha256": sched.sha256,
                            **tb_provenance(member)})   # with its provenance
        monkeypatch.setenv(M.TYPE_BLIND_SCHEDULE_ENVS[arm][0], str(where))

    if config in M.RUNG_CONFIGS:   # a rung reads its member's rung-2 record, and the floor
        from src.simulation import reference_rungs as RR
        from src.simulation import reference_rungs_simulation as rrs
        t0 = next(t for t in RR.TYPES if t != RR.REST)
        rrs.write_schedule(str(tmp_path / "rungs" / f"{member}.json"), rrs.schedule_record(
            RR.RungSchedule.of(member, {"R0": [t0] * RR.WEEKS}), rung=RR.OPEN, floor_schedule_sha256=sched.sha256,
            **rung_provenance(member)))   # with its provenance
        monkeypatch.setenv(M.RUNG_SCHEDULES_ENV, str(tmp_path / "rungs"))
        monkeypatch.setattr(rrs, "realized_driver", lambda rung, schedule, world, *, central_optimum_au_per_day:
                            Driver(world=world, central_optimum_au_per_day=central_optimum_au_per_day))

    with pytest.raises(Stop):
        M._Arm(config, SEED, "monotone").prepare()
    assert given == [MONOTONE] * expected


@worlds
def test_a_matrix_run_is_labeled_by_its_world(world, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    os.makedirs("evaluation")
    for name in M.EVAL_FILES:
        with open(os.path.join("evaluation", name), "wb") as f:
            f.write(b"test")
    monkeypatch.setattr(M, "_check_inputs", lambda arm: {"sim_ids": ["r"]})
    monkeypatch.setattr(M, "_check_outputs", lambda arm, ids: ({}, {"r.json": b"[]"}))
    arm = types.SimpleNamespace(config="xgb", t=SEED, world=world, eval_dir="evaluation", uq=False,
                                central_optimum_au_per_day=run_world.DEFAULT_C)
    meta = M._write_run(arm, SEED, {"training": {}, "code_sha256": "test"}, {})

    assert meta["world"] == world.value
    assert M._done("xgb", SEED, SEED, world) and not M._done("xgb", SEED, SEED, OTHER[world])
    with open(os.path.join(M._run_dir("xgb", SEED, SEED, world), "meta.json"), encoding="utf-8") as f:
        assert json.load(f)["world"] == world.value


def test_the_turnover_matrix_keeps_its_paths_and_names():
    from src.simulation import replicate_matrix as M
    assert M._run_dir("xgb", 42, 43) == os.path.join(M.RESULTS_DIR, "xgb", "t42", "r43")
    assert M._run_dir("xgb", 42, 43, MONOTONE) == os.path.join(M.RESULTS_DIR, "world-monotone", "xgb", "t42", "r43")
    assert M._name("xgb", TURNOVER) == "xgb" and M._name("xgb", MONOTONE) == "xgb@monotone"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@worlds
def test_the_matrix_command_line_gives_each_cell_its_world(world, tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    commands = []

    class Child:
        pid, returncode = 0, 2

        def __init__(self, cmd, **kw):
            commands.append(cmd)

        def poll(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(sys, "argv", ["replicate_matrix", "--configs", "heuristic", "--training-seeds", "42",
                                      "--world", world.value])
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    assert len(commands) == 1
    assert commands[0][commands[0].index("--world") + 1] == world.value
    with open(os.path.join("data", "replicates", "failures.jsonl"), encoding="utf-8") as f:
        assert json.loads(f.readline())["world"] == world.value


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@worlds
def test_a_cell_builds_its_arm_in_the_world_it_was_launched_with(world, tmp_path, monkeypatch):
    from src.simulation import oracle_simulation

    monkeypatch.chdir(tmp_path)
    given = []

    class Driver:
        def __init__(self, world, central_optimum_au_per_day):
            given.append(world)
            raise Stop

    monkeypatch.setattr(oracle_simulation, "HeuristicSimulation", Driver)
    monkeypatch.setattr(sys, "argv", ["replicate_matrix", "--cell", "heuristic", "42", "--replicate-list", "42",
                                      "--world", world.value])
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    assert given == [world]


def mark_done(M, config, r, world):
    os.makedirs(M._run_dir(config, SEED, r, world))
    with open(os.path.join(M._run_dir(config, SEED, r, world), "meta.json"), "w", encoding="utf-8") as f:
        f.write("{}")


@worlds
def test_a_cell_skips_only_the_runs_done_in_its_own_world(world, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    ran = []

    class Arm:
        def __init__(self, config, t, given, c):
            assert given is world

        def prepare(self):
            # the fingerprint kept on the driver, as _Arm.prepare keeps it (run_cell records it)
            self.sim = types.SimpleNamespace(_training_fingerprint=self.training_fingerprint())

        def training_fingerprint(self):
            return {}

        def clear(self):
            pass

        def simulate(self, r, fault=None):
            ran.append(r)

    monkeypatch.setattr(M, "_Arm", Arm)
    monkeypatch.setattr(M, "_code_sha256", lambda: "test")
    monkeypatch.setattr(M, "_write_run", lambda arm, r, cell, timing: {"counts": {"log_entries": 0, "spss_rows": 0}})
    mark_done(M, "xgb", 1, world)               # done in this world: skipped
    mark_done(M, "xgb", 2, OTHER[world])        # done only in the other: run
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.run_cell("xgb", SEED, [1, 2, 3], 0, 0, 3, world=world) == 0
    assert ran == [2, 3]


@worlds
def test_a_dead_cell_is_located_by_the_runs_of_its_own_world(world, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    launches = []

    def launch(config, t, replicates, done, total, tail, attempt=1, world=None, central_optimum_au_per_day=None):
        launches.append(list(replicates))
        return (3, [7]) if len(launches) == 1 else (0, [])

    monkeypatch.setattr(M, "_launch_cell", launch)
    mark_done(M, "xgb", 7, OTHER[world])        # the other world's run of the replicate that died here
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_matrix(["xgb"], [SEED], [7], world=world)
    with open(M.FAILURES_LOG, encoding="utf-8") as f:
        record = json.loads(f.readline())
    assert (record["kind"], record["world"], record["during"]) == ("cell", world.value, "r=7")
