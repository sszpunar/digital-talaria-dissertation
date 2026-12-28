"""
C reaches the draw from every pipeline. And the C limb of the store manifests, re-tested at a C other than the
default.

C is central_optimum_au_per_day: the central optimum each runner's k3 is solved for (gt.central_fatigue_gain_k3).
Two values of C give two draws, and the default, run_world.DEFAULT_C, gives the pinned draw: HEAD_DRAW is the
sha256 of the two runners' physiology as PhysiologyCohort().of(p) draws it. 350.0 is a value of the family
{300, 350, 400}, used here only as "a C other than the default".

The pipelines are those of tests/test_run_world.py (DRIVERS and GENERATORS): every construction of PhysiologyCohort
in src/ (12 driver modules, 13 driver classes; the pretraining) and the leak harness. The oracle's fork deep-copies
the runner its cohort drew (oracle_simulation.py, `.of(p).fork()`), so its C is the oracle's. The matrix builds
every arm by its constructor and hands it the C; that the constructor's C reaches the draw is the driver test's.

No trained arm selects anything: selection is a hash stub, and each driver is stopped at its first executed day of
each runner. No outcome figure is asserted or kept. The f limb of the manifest check is not here.

The pins: HEAD_DRAW hashes unrounded floats, whose last bits differ by platform, so it is asserted bit for bit on
REFERENCE_PLATFORM only, as tests/test_makeup_load.py:99-101 does. Every platform asserts HEAD_DRAW_ROUNDED: the
same draw with every float rounded to STATE_SIG = 10 significant digits.
"""

import contextlib
import dataclasses
import hashlib
import importlib
import io
import json
import math
import os
import platform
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

TURNOVER = gt.DoseResponseWorld.TURNOVER
MONOTONE = gt.DoseResponseWorld.MONOTONE
DEFAULT_C = run_world.DEFAULT_C
OTHER_C = 350.0
CS = (DEFAULT_C, OTHER_C)
SEED = 42
HEAD_DRAW = "d5e0737fd9644068f10edf826bc77f00d1a4b2098f00347bc3ec624a6be73cc0"
# HEAD_DRAW is asserted on REFERENCE_PLATFORM only; HEAD_DRAW_ROUNDED on every platform (see the docstring).
# REFERENCE_PLATFORM is tests/test_makeup_load.py's: platform.system(), .machine(), and the Python major.minor.
HEAD_DRAW_ROUNDED = "bee47543c5ad5709246c945dfd1bfedb0202a37ee44b0c32e697e44cc63b3acb"
STATE_SIG = 10
REFERENCE_PLATFORM = ("Windows", "AMD64", "3.11")

# name: (module in src.simulation, class, the store's attribute), as tests/test_run_world.py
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


def drawn(p, c=None):
    """The runner's physiology as gt.draw_runner_physiology draws it at C (None: with no C argument at all)."""
    rng = gt.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED)
    if c is None:
        return gt.draw_runner_physiology(rng, p.vo2_proxy)
    return gt.draw_runner_physiology(rng, p.vo2_proxy, central_optimum_au_per_day=c)


def digest(params_by_runner):
    blob = json.dumps({r: dataclasses.asdict(v) for r, v in params_by_runner.items()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _on_reference_platform() -> bool:
    """As tests/test_makeup_load.py's."""
    here = (platform.system(), platform.machine(), ".".join(platform.python_version_tuple()[:2]))
    return here == REFERENCE_PLATFORM


def digest_rounded(params_by_runner):
    """digest(), with every float rounded to STATE_SIG significant digits, whose rounding is
    float(f"{v:.9e}"), applied to each field of dataclasses.asdict."""
    blob = json.dumps({r: {k: float(f"{x:.{STATE_SIG - 1}e}") if isinstance(x, float) else x
                           for k, x in dataclasses.asdict(v).items()} for r, v in params_by_runner.items()},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def assert_head_draw(params_by_runner):
    """The pinned draw: rounded on every platform; bit for bit on the reference platform."""
    assert digest_rounded(params_by_runner) == HEAD_DRAW_ROUNDED
    if _on_reference_platform():
        assert digest(params_by_runner) == HEAD_DRAW


def assert_c_reached(seen, runners, c):
    """What a pipeline drew at C is the draw at C; at the default it is the pinned draw."""
    assert set(seen) == {p.runner_id for p in runners}
    assert seen == {p.runner_id: drawn(p, c) for p in runners}
    if c == DEFAULT_C:
        assert seen == {p.runner_id: drawn(p) for p in runners}       # the draw with no C argument
        if len(runners) == 2:
            assert_head_draw(seen)                                    # the pinned draw (the pin is over both)


def assert_two_cs_two_draws(by_c):
    """The same pipeline at two values of C drew two different cohorts, which differ in k3 only."""
    a, b = by_c[DEFAULT_C], by_c[OTHER_C]
    assert a.keys() == b.keys()
    for r in a:
        da, db = dataclasses.asdict(a[r]), dataclasses.asdict(b[r])
        assert {k for k in da if da[k] != db[k]} == {"fatigue_gain_k3"}


def stub_select(*args, **kwargs):
    profile = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def stub_reference(p, week, phase, candidates, pool, wearable):
    return stub_select(p, pool), None


def construct(name, **kw):
    """The driver, built by its own constructor."""
    module = importlib.import_module(f"src.simulation.{DRIVERS[name][0]}")
    cls = getattr(module, DRIVERS[name][1])
    if name == "TFN":
        from src.models.tfn.tfn_recommender import TFNConfig
        return module, cls(TFNConfig.tfn(), **kw)
    return module, cls(**kw)


def prepared(name, c, runners, mp, stubbed=True):
    """A driver built at C, as prepare() leaves it, with selection stubbed and the evaluation removed."""
    kw = {} if c is None else {"central_optimum_au_per_day": c}
    module, sim = construct(name, **kw)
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


def first_days(module, mp, n):
    """Record the physiology of each runner's first executed day; stop once n runners have been seen."""
    seen = {}
    real = module.run_day

    def day(*, runner_physiology, profile, **kw):
        seen.setdefault(profile.runner_id, runner_physiology.params)
        if len(seen) >= n:
            raise Stop
        return real(runner_physiology=runner_physiology, profile=profile, **kw)

    mp.setattr(module, "run_day", day)
    return seen


def generator(name, c, mp, log_dir):
    """The pipeline's own training-log generator at C (None: built with none), writing into log_dir."""
    from src.constraints.constraint_layer import ConstraintLayer

    mod_name, const, cls_name = GENERATORS[name]
    module = importlib.import_module(mod_name)
    mp.setattr(module, const, str(log_dir))
    if cls_name is None:
        if c is None:
            return module, lambda training: module._generate_training_logs(training, TURNOVER)
        return module, lambda training: module._generate_training_logs(training, TURNOVER, c)
    gen = object.__new__(getattr(module, cls_name))
    gen.constraint, gen.seed, gen._seed, gen.world = ConstraintLayer(), SEED, SEED, TURNOVER
    if c is not None:
        gen.central_optimum_au_per_day = c
    return module, gen._generate_training_logs


# ---------------------------------------------------------------- the parameter
def test_the_draw_takes_c_and_two_cs_draw_two_cohorts(runners):
    """The draw's own C: two values give runners differing in k3 alone; the default is the draw with no C."""
    by_c = {c: {p.runner_id: drawn(p, c) for p in runners} for c in CS}
    assert_two_cs_two_draws(by_c)
    assert by_c[DEFAULT_C] == {p.runner_id: drawn(p) for p in runners}
    assert_head_draw(by_c[DEFAULT_C])
    assert DEFAULT_C == gt.CENTRAL_OPTIMUM_AU_PER_DAY == 300.0


def test_the_cohort_and_for_profile_take_c(runners):
    for p in runners:
        assert rp.PhysiologyCohort().central_optimum_au_per_day == DEFAULT_C
        for c in CS:
            assert rp.PhysiologyCohort(central_optimum_au_per_day=c).of(p).params == drawn(p, c)
            assert rp.PhysiologyCohort(world=MONOTONE, central_optimum_au_per_day=c).of(p).params == drawn(p, c)
            assert rp.SimulatedPhysiology.for_profile(p, central_optimum_au_per_day=c).params == drawn(p, c)
        assert rp.PhysiologyCohort().of(p).params == rp.SimulatedPhysiology.for_profile(p).params == drawn(p)


@pytest.mark.parametrize("bad", (0.0, -300.0, math.nan, math.inf))
def test_a_c_that_is_not_finite_and_positive_is_refused(bad, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="finite and positive"):
        run_world.optimum(bad)
    with pytest.raises(ValueError, match="finite and positive"):
        construct("xgb", central_optimum_au_per_day=bad)


@drivers
def test_every_driver_takes_c_and_defaults_to_the_default(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert construct(name)[1].central_optimum_au_per_day == DEFAULT_C
    assert construct(name, central_optimum_au_per_day=OTHER_C)[1].central_optimum_au_per_day == OTHER_C
    assert run_world.optimum_of(construct(name)[1]) == DEFAULT_C


def test_the_tfn_orchestrator_the_pretraining_and_the_recommender_take_c(tmp_path, monkeypatch):
    from src.models.tfn.tfn_recommender import TFNRecommender
    from src.simulation.tfn_simulation import TFNSimulation
    from src.training.two_tower_pretrain import TwoTowerPretrain

    monkeypatch.chdir(tmp_path)
    for cls in (TFNSimulation, TwoTowerPretrain, TFNRecommender):
        assert cls().central_optimum_au_per_day == DEFAULT_C
        assert cls(central_optimum_au_per_day=OTHER_C).central_optimum_au_per_day == OTHER_C
        with pytest.raises(ValueError):
            cls(central_optimum_au_per_day=0.0)


# ---------------------------------------------------------------- check 10: it reaches the draw
@drivers
def test_check_10_c_reaches_the_draw_from_every_driver(name, runners, tmp_path, monkeypatch):
    by_c = {}
    for c in CS:
        with monkeypatch.context() as mp:
            mp.chdir(tmp_path)
            mp.delenv("TALARIA_ACTION_AUDIT", raising=False)
            module, sim = prepared(name, c, runners, mp)
            seen = first_days(module, mp, len(runners))
            with pytest.raises(Stop):
                simulate(name, sim, runners)
            assert_c_reached(seen, runners, c)
            # check 5 at the evaluation store: its label names the C (none at the default)
            assert run_world.store_optimum(getattr(sim, DRIVERS[name][2]).log_dir) == c
            by_c[c] = dict(seen)
    assert_two_cs_two_draws(by_c)


@drivers
def test_a_driver_built_without_c_draws_todays_draw(name, runners, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TALARIA_ACTION_AUDIT", raising=False)
    module, sim = prepared(name, None, runners, monkeypatch)
    seen = first_days(module, monkeypatch, len(runners))
    with pytest.raises(Stop):
        simulate(name, sim, runners)
    assert_head_draw(seen)


@generators
def test_check_10_c_reaches_the_draw_from_every_training_log_generator(name, runners, tmp_path, monkeypatch):
    by_c = {}
    for c in CS + (None,):
        with monkeypatch.context() as mp:
            module, generate = generator(name, c, mp, tmp_path / f"train-{c}")
            seen = first_days(module, mp, len(runners))
            with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
                generate(list(runners))
            assert_c_reached(seen, runners, DEFAULT_C if c is None else c)
            by_c[c] = dict(seen)
    assert_two_cs_two_draws(by_c)


@pytest.mark.parametrize("c", CS)
def test_check_10_the_oracles_own_fork_plays_at_its_c(c, runners, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module, sim = prepared("oracle", c, runners[:1], monkeypatch, stubbed=False)
    forked, real = {}, module.run_day

    def day(*, runner_physiology, profile, **kw):
        cohort = getattr(sim, "_physiology", None)
        if cohort is not None and runner_physiology is not cohort._by_runner.get(profile.runner_id):
            forked.setdefault(profile.runner_id, runner_physiology.params)
            raise Stop
        return real(runner_physiology=runner_physiology, profile=profile, **kw)

    monkeypatch.setattr(module, "run_day", day)
    with pytest.raises(Stop):
        simulate("oracle", sim, runners[:1])
    assert_c_reached(forked, runners[:1], c)


@pytest.mark.parametrize("c", CS)
def test_check_10_the_leak_harness_takes_c(c, runners, tmp_path, monkeypatch):
    from src.simulation import logreg_simulation
    from tests import leak_harness as LH

    seen = first_days(logreg_simulation, monkeypatch, len(runners))
    with pytest.raises(Stop):
        LH.gen_logs(list(runners), str(tmp_path / "logs"), central_optimum_au_per_day=c)
    assert_c_reached(seen, runners, c)
    cohort = LH.replay_physiology(runners, {p.runner_id: [] for p in runners}, central_optimum_au_per_day=c)
    assert_c_reached({p.runner_id: cohort.of(p).params for p in runners}, runners, c)
    cohort = LH.replay_physiology(runners, {p.runner_id: [] for p in runners}, seed=rp.PHYSIOLOGY_SEED,
                                  central_optimum_au_per_day=c)
    assert_c_reached({p.runner_id: cohort.of(p).params for p in runners}, runners, c)


def test_the_leak_harness_without_c_draws_todays_draw(runners, tmp_path, monkeypatch):
    from src.simulation import logreg_simulation
    from tests import leak_harness as LH

    seen = first_days(logreg_simulation, monkeypatch, len(runners))
    with pytest.raises(Stop):
        LH.gen_logs(list(runners), str(tmp_path / "logs"))
    assert_head_draw(seen)
    cohort = LH.replay_physiology(runners, {p.runner_id: [] for p in runners})
    assert_head_draw({p.runner_id: cohort.of(p).params for p in runners})


# ---------------------------------------------------------------- the TFN family's recommender records its C
@pytest.mark.parametrize("name", ("TFN", "TFN-no-fitness", "TFN-no-constraint"))
@pytest.mark.parametrize("c", CS)
def test_each_tfn_driver_builds_its_recommender_at_its_c(name, c, runners, tmp_path, monkeypatch):
    from src.models.tfn import tfn_recommender

    monkeypatch.chdir(tmp_path)
    module, sim = construct(name, central_optimum_au_per_day=c)
    if name != "TFN":
        monkeypatch.setattr(tfn_recommender.TFNRecommender, "train", lambda self, *a, **k: None)
        with contextlib.redirect_stdout(io.StringIO()):
            sim._train(list(runners), list(runners))
        rec = sim._recommender
    else:
        rec = sim.recommender
    assert rec.central_optimum_au_per_day == c


@pytest.mark.parametrize("c", CS)
def test_the_graph_block_records_the_c_its_recommender_was_built_at(c, runners, tmp_path, monkeypatch):
    from src.models.tfn import tfn_recommender as tr

    rec = tr.TFNRecommender(config=tr.TFNConfig.tfn(), random_seed=SEED, central_optimum_au_per_day=c)
    monkeypatch.setattr(rec.graph_encoder, "fit", lambda *a, **k: None)
    monkeypatch.setattr(tr, "profile_features_by_runner", lambda *a, **k: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        rec.train(list(runners), str(tmp_path / "empty"), graph_pool=list(runners))
    assert rec.graph_encoder.world == {"world": "turnover", "central_optimum_au_per_day": c}


# ---------------------------------------------------------------- check 5's C limb, at a C other than the default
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
def test_check_5_a_log_store_drawn_at_another_c_is_refused(name, runners, tmp_path, monkeypatch, provenance,
                                                           cleared):
    from src.data_gen import log_provenance

    path = tmp_path / log_provenance.MANIFEST_NAME

    def made(c):
        before = len(cleared)
        with contextlib.redirect_stdout(io.StringIO()):
            generator(name, c, monkeypatch, tmp_path)[1](list(runners))
        return len(cleared) - before, json.loads(path.read_text(encoding="utf-8"))

    count, manifest = made(OTHER_C)
    assert count == 1
    assert (manifest["world"], manifest["central_optimum_au_per_day"]) == ("turnover", OTHER_C)
    assert made(OTHER_C)[0] == 0, "the same C's store was not reused"
    count, manifest = made(DEFAULT_C)
    assert count == 1 and manifest["central_optimum_au_per_day"] == DEFAULT_C, "a store at another C was reused"
    assert made(DEFAULT_C)[0] == 0
    assert made(OTHER_C)[0] == 1, "a store at the default C was reused at another"


@pytest.mark.parametrize("c", CS)
def test_check_5_pretrain_artifacts_drawn_at_another_c_are_refused(c, runners, tmp_path, monkeypatch, provenance):
    from src.training import two_tower_pretrain as ttp

    monkeypatch.setattr(ttp, "build_training_split", lambda profiles: (list(profiles), []))
    paths = [str(tmp_path / n) for n in ("runner.weights.h5", "plan.weights.h5", "normalisation.json")]
    for const, path in zip(("RUNNER_WEIGHTS", "PLAN_WEIGHTS", "NORMALIZATION_PATH"), paths):
        monkeypatch.setattr(ttp, const, path)
        with open(path, "wb") as f:
            f.write(b"artifact")
    mine = ttp.expected_pretrain_manifest(list(runners), SEED, TURNOVER, c)
    assert mine["central_optimum_au_per_day"] == c
    ttp.write_pretrain_manifest(mine)
    assert ttp.pretrain_artifacts_verdict(mine, *paths)[0] == "match"
    other = OTHER_C if c == DEFAULT_C else DEFAULT_C
    theirs = ttp.expected_pretrain_manifest(list(runners), SEED, TURNOVER, other)
    assert ttp.pretrain_artifacts_verdict(theirs, *paths)[0] == "manifest_differs"


@pytest.mark.parametrize("c", CS)
def test_the_pretraining_hands_its_c_to_its_manifest_and_generator(c, runners, tmp_path, monkeypatch):
    from src.training import two_tower_pretrain as ttp

    seen = {}

    def expected(profiles, seed, world, given):
        seen["manifest"] = given
        return {}

    def generate(training, world, given):
        seen["generator"] = given
        raise Stop

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ttp, "load_profiles", lambda *a, **k: list(runners))
    monkeypatch.setattr(ttp, "build_training_split", lambda profiles: (list(profiles), []))
    monkeypatch.setattr(ttp, "expected_pretrain_manifest", expected)
    monkeypatch.setattr(ttp, "remove_pretrain_manifest", lambda: None)
    monkeypatch.setattr(ttp, "_write_split_log", lambda *a, **k: None)
    monkeypatch.setattr(ttp, "_generate_training_logs", generate)
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        ttp.TwoTowerPretrain(central_optimum_au_per_day=c).run()
    assert seen == {"manifest": c, "generator": c}


@pytest.mark.parametrize("c", CS)
def test_two_tower_checks_and_retrains_its_artifacts_at_its_c(c, runners, tmp_path, monkeypatch):
    from src.simulation import two_tower_simulation as tts

    seen = {}

    def expected(profiles, seed, world, given):
        seen["manifest"] = given
        return {}

    def pretrain(seed, world, central_optimum_au_per_day):
        seen["retraining"] = central_optimum_au_per_day
        raise Stop

    monkeypatch.chdir(tmp_path)
    sim = tts.TwoTowerSimulation(central_optimum_au_per_day=c)
    monkeypatch.setattr(tts.two_tower_pretrain, "expected_pretrain_manifest", expected)
    monkeypatch.setattr(tts.two_tower_pretrain, "pretrain_artifacts_verdict",
                        lambda *a, **k: ("manifest_differs", "a test"))
    monkeypatch.setattr(tts.two_tower_pretrain, "TwoTowerPretrain", pretrain)
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        sim._load_pretrained_weights(list(runners))
    assert seen == {"manifest": c, "retraining": c}


def test_tfn_refuses_to_train_on_shared_logs_drawn_at_another_c(runners, tmp_path, monkeypatch):
    from src.data_gen import log_provenance
    from src.simulation import tfn_simulation

    monkeypatch.chdir(tmp_path)
    shared = str(tmp_path / "shared")
    monkeypatch.setattr(tfn_simulation, "TRAINING_LOG_DIR", shared)
    trained = []
    _, sim = construct("TFN", central_optimum_au_per_day=OTHER_C)
    sim.recommender = types.SimpleNamespace(train=lambda **k: trained.append(k))
    log_provenance.write_manifest(shared, run_world.manifest_fields(TURNOVER, DEFAULT_C))
    with pytest.raises(ValueError, match="nothing trained"):
        sim.train(list(runners), list(runners))
    assert not trained
    log_provenance.write_manifest(shared, run_world.manifest_fields(TURNOVER, OTHER_C))
    sim.train(list(runners), list(runners))
    assert len(trained) == 1
    log_provenance.remove_manifest(shared)          # no manifest: the default C
    with pytest.raises(ValueError, match="nothing trained"):
        sim.train(list(runners), list(runners))


@pytest.mark.parametrize("c", CS)
def test_the_tfn_orchestrator_hands_each_configuration_its_c(c, runners, tmp_path, monkeypatch):
    from src.simulation import tfn_simulation as m

    given = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m.TFNSimulation, "prepare", lambda self: (list(runners), list(runners), []))
    monkeypatch.setattr(m, "TFNConfigSimulation", lambda config, seed, world, central_optimum_au_per_day: (
        given.append(central_optimum_au_per_day), types.SimpleNamespace(run=lambda **k: {}))[1])
    with contextlib.redirect_stdout(io.StringIO()):
        m.TFNSimulation(central_optimum_au_per_day=c).run()
    assert given and set(given) == {c}


def test_an_evaluation_store_label_names_a_c_other_than_the_default(tmp_path):
    store = str(tmp_path)
    run_world.label_store(store, TURNOVER, OTHER_C)
    assert os.listdir(store) == [run_world.LABEL_NAME]
    assert (run_world.store_world(store), run_world.store_optimum(store)) == ("turnover", OTHER_C)
    run_world.label_store(store, MONOTONE, OTHER_C)
    assert (run_world.store_world(store), run_world.store_optimum(store)) == ("monotone", OTHER_C)
    run_world.label_store(store, MONOTONE)
    assert (run_world.store_world(store), run_world.store_optimum(store)) == ("monotone", DEFAULT_C)
    run_world.label_store(store, TURNOVER)
    assert os.listdir(store) == []
    assert (run_world.store_world(store), run_world.store_optimum(store)) == ("turnover", DEFAULT_C)
    with pytest.raises(ValueError, match="nothing evaluated"):
        run_world.require_store(store, TURNOVER, OTHER_C)
    run_world.require_store(store, TURNOVER)


@pytest.mark.parametrize("name", REUSE)
def test_re_evaluation_refuses_a_store_drawn_at_another_c(name, runners, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module, sim = construct(name, central_optimum_au_per_day=OTHER_C)
    evaluated = []
    monkeypatch.setattr(module, "reevaluation_requested", lambda *a, **k: True)
    sim._evaluate_and_export = lambda *a, **k: evaluated.append(a)
    sim._prepare_data = lambda: (list(runners), [], list(runners))
    args = (list(runners), [], list(runners)) if name == "TFN" else ()
    log_dir = getattr(sim, DRIVERS[name][2]).log_dir

    run_world.label_store(log_dir, TURNOVER)
    with pytest.raises(ValueError, match="nothing evaluated"):
        sim.run(*args, reevaluate_existing_logs=True)
    assert not evaluated
    run_world.label_store(log_dir, TURNOVER, OTHER_C)
    sim.run(*args, reevaluate_existing_logs=True)
    assert len(evaluated) == 1


# ---------------------------------------------------------------- the replicate matrix
def matrix_configs():
    from src.simulation.replicate_matrix import CONFIGS
    return CONFIGS + ["TFN-no-physio"]          # in MODULES, outside CONFIGS


@pytest.mark.parametrize("config", matrix_configs())
def test_the_matrix_builds_every_configuration_at_its_c(config, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    from src.training import two_tower_pretrain

    given = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M, "CONFIGS", matrix_configs())

    class Pretrain:
        def __init__(self, seed, world, central_optimum_au_per_day):
            given.append(central_optimum_au_per_day)

        def run(self):
            pass

    class Orchestrator:
        def __init__(self, seed, world, central_optimum_au_per_day):
            given.append(central_optimum_au_per_day)

        def prepare(self):
            return [], [], []

    class Driver:
        def __init__(self, *args, central_optimum_au_per_day, **kw):
            given.append(central_optimum_au_per_day)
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
        member, sched = E.member_of("turnover", OTHER_C), TB.Schedule.start()
        # type_blind-ll runs its own arm's schedule, from its own directory and variable; a rung's
        # floor is type_blind's.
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
        M._Arm(config, SEED, "turnover", OTHER_C).prepare()
    assert given == [OTHER_C] * expected


@pytest.mark.parametrize("c", CS)
def test_a_matrix_run_records_its_c_and_another_cs_runs_are_kept_apart(c, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    os.makedirs("evaluation")
    for name in M.EVAL_FILES:
        with open(os.path.join("evaluation", name), "wb") as f:
            f.write(b"test")
    monkeypatch.setattr(M, "_check_inputs", lambda arm: {"sim_ids": ["r"]})
    monkeypatch.setattr(M, "_check_outputs", lambda arm, ids: ({}, {"r.json": b"[]"}))
    arm = types.SimpleNamespace(config="xgb", t=SEED, world=TURNOVER, eval_dir="evaluation", uq=False,
                                central_optimum_au_per_day=c)
    meta = M._write_run(arm, SEED, {"training": {}, "code_sha256": "test"}, {})
    other = OTHER_C if c == DEFAULT_C else DEFAULT_C
    assert meta["central_optimum_au_per_day"] == c
    assert M._done("xgb", SEED, SEED, TURNOVER, c) and not M._done("xgb", SEED, SEED, TURNOVER, other)
    with open(os.path.join(M._run_dir("xgb", SEED, SEED, TURNOVER, c), "meta.json"), encoding="utf-8") as f:
        assert json.load(f)["central_optimum_au_per_day"] == c


def test_the_default_c_keeps_the_matrix_paths_and_names():
    from src.simulation import replicate_matrix as M
    assert M._run_dir("xgb", 42, 43) == M._run_dir("xgb", 42, 43, TURNOVER, DEFAULT_C) == \
        os.path.join(M.RESULTS_DIR, "xgb", "t42", "r43")
    assert M._run_dir("xgb", 42, 43, TURNOVER, OTHER_C) == os.path.join(M.RESULTS_DIR, "C-350.0", "xgb", "t42", "r43")
    assert M._run_dir("xgb", 42, 43, MONOTONE, OTHER_C) == \
        os.path.join(M.RESULTS_DIR, "world-monotone", "C-350.0", "xgb", "t42", "r43")
    assert M._name("xgb", TURNOVER) == M._name("xgb", TURNOVER, DEFAULT_C) == "xgb"
    assert M._name("xgb", TURNOVER, OTHER_C) == "xgb@C350.0"
    assert M._name("xgb", MONOTONE, OTHER_C) == "xgb@monotone@C350.0"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_matrix_command_line_gives_each_cell_its_c(tmp_path, monkeypatch):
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
                                      "--central-optimum", "350"])
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    assert len(commands) == 1
    assert float(commands[0][commands[0].index("--central-optimum") + 1]) == OTHER_C
    with open(os.path.join("data", "replicates", "failures.jsonl"), encoding="utf-8") as f:
        assert json.loads(f.readline())["central_optimum_au_per_day"] == OTHER_C


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_cell_builds_its_arm_at_the_c_it_was_launched_with(tmp_path, monkeypatch):
    from src.simulation import oracle_simulation

    monkeypatch.chdir(tmp_path)
    given = []

    class Driver:
        def __init__(self, world, central_optimum_au_per_day):
            given.append(central_optimum_au_per_day)
            raise Stop

    monkeypatch.setattr(oracle_simulation, "HeuristicSimulation", Driver)
    monkeypatch.setattr(sys, "argv", ["replicate_matrix", "--cell", "heuristic", "42", "--replicate-list", "42",
                                      "--central-optimum", "350"])
    out = io.StringIO()
    with pytest.raises(SystemExit), contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    assert given == [OTHER_C]
    # the cell's own name (its attempts file and its start line) carries its C (the plant at run_cell's name)
    assert f"[cell] heuristic@C{OTHER_C!r} t=42:" in out.getvalue()


def mark_done(M, config, r, c):
    os.makedirs(M._run_dir(config, SEED, r, TURNOVER, c))
    with open(os.path.join(M._run_dir(config, SEED, r, TURNOVER, c), "meta.json"), "w", encoding="utf-8") as f:
        f.write("{}")


@pytest.mark.parametrize("c", CS)
def test_a_cell_skips_only_the_runs_done_at_its_own_c(c, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    ran, built = [], []

    class Arm:
        def __init__(self, config, t, world, given):
            built.append(given)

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
    other = OTHER_C if c == DEFAULT_C else DEFAULT_C
    mark_done(M, "xgb", 1, c)               # done at this C: skipped
    mark_done(M, "xgb", 2, other)           # done only at the other: run
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.run_cell("xgb", SEED, [1, 2, 3], 0, 0, 3, central_optimum_au_per_day=c) == 0
    assert ran == [2, 3] and built == [c]


@pytest.mark.parametrize("c", CS)
def test_a_dead_cell_is_located_by_the_runs_of_its_own_c(c, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    launches = []

    def launch(config, t, replicates, done, total, tail, attempt=1, world=None, central_optimum_au_per_day=None):
        launches.append((list(replicates), central_optimum_au_per_day))
        return (3, [7]) if len(launches) == 1 else (0, [])

    monkeypatch.setattr(M, "_launch_cell", launch)
    other = OTHER_C if c == DEFAULT_C else DEFAULT_C
    mark_done(M, "xgb", 7, other)           # the other C's run of the replicate that died here
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_matrix(["xgb"], [SEED], [7], central_optimum_au_per_day=c)
    with open(M.FAILURES_LOG, encoding="utf-8") as f:
        record = json.loads(f.readline())
    assert (record["kind"], record["central_optimum_au_per_day"], record["during"]) == ("cell", c, "r=7")
    assert {g for _, g in launches} == {c}


# --- run_cell's name and its two failure records; _launch_cell's name; run_matrix's two done counts and its name.

class FailingArm:
    """A cell's arm whose training (stage "train") or first replicate (stage "run") raises."""
    stage = "train"

    def __init__(self, config, t, world, given):
        pass

    def prepare(self):
        if self.stage == "train":
            raise ValueError("planted training failure")
        # the fingerprint kept on the driver, as _Arm.prepare keeps it (run_cell records it)
        self.sim = types.SimpleNamespace(_training_fingerprint=self.training_fingerprint())

    def training_fingerprint(self):
        return {}

    def clear(self):
        pass

    def simulate(self, r, fault=None):
        raise ValueError("planted run failure")


@pytest.mark.parametrize("stage", ["train", "run"])
def test_a_cells_failure_records_and_progress_name_its_c(stage, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    monkeypatch.setattr(M, "_Arm", type("Arm", (FailingArm,), {"stage": stage}))
    monkeypatch.setattr(M, "_code_sha256", lambda: "test")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        M.run_cell("xgb", SEED, [1], 0, 0, 1, central_optimum_au_per_day=OTHER_C)
    with open(M.FAILURES_LOG, encoding="utf-8") as f:
        record = json.loads(f.readline())
    assert (record["kind"], record["central_optimum_au_per_day"]) == ("training" if stage == "train" else "run", OTHER_C)
    with open(M.PROGRESS_LOG, encoding="utf-8") as f:
        assert f"  {M._name('xgb', TURNOVER, OTHER_C)} t={SEED}" in f.read()


@pytest.mark.parametrize("c", CS)
def test_a_launched_cell_logs_under_the_name_of_its_c(c, tmp_path, monkeypatch):
    import subprocess
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)

    class Child:
        pid, returncode = 0, 0

        def __init__(self, cmd, **kw):
            pass

        def poll(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Child)
    tail = types.SimpleNamespace(echo=lambda: None)
    M._launch_cell("xgb", SEED, [1], 0, 1, tail, central_optimum_au_per_day=c)
    assert os.listdir(M.CELLS_DIR) == [f"{M._name('xgb', TURNOVER, c)}_t{SEED}.log"]
    with open(M.LOCK_PATH, encoding="utf-8") as f:
        assert json.load(f)["cell"] == [M._name("xgb", TURNOVER, c), SEED]


def test_the_matrix_counts_and_names_only_its_own_cs_runs(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M

    monkeypatch.chdir(tmp_path)
    launches = []

    def launch(config, t, replicates, done, total, tail, attempt=1, world=None, central_optimum_au_per_day=None):
        launches.append(list(replicates))
        return 0, []

    monkeypatch.setattr(M, "_launch_cell", launch)
    mark_done(M, "xgb", 1, OTHER_C)         # done at this C
    mark_done(M, "xgb", 2, DEFAULT_C)       # done only at the default: still to run here
    mark_done(M, "xgb", 3, OTHER_C)         # done at this C
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_matrix(["xgb"], [SEED], [1, 2, 3], central_optimum_au_per_day=OTHER_C)
    with open(M.PROGRESS_LOG, encoding="utf-8") as f:
        progress = f.read()
    assert launches == [[2]]
    assert "3 runs; 2 done before, 1 to run" in progress                        # the first count
    assert f"cell {M._name('xgb', TURNOVER, OTHER_C)} t={SEED} finished; matrix 2/3 done" in progress
    assert "matrix end: 2/3 runs done" in progress                              # the count after the launch
