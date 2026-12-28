"""
Turnover at f = 0: states and logs bit-identical to the pinned ones, per pipeline, on a toy cohort, at f's
default.

What is digested, in the turnover world, with nothing installed (settings_override.active() is None):
  states      every PhysiologicalState field of random histories (runs, cross-training and strength sessions) read
              through PhysiologyTracker, SimulatedPhysiology (record, including "strength_train") and compute_state,
              at C 300, 350 and 400, on a toy set of runners;
  generators  each pipeline's own training-log generator on the toy cohort (TOY_GENERATOR_RUNNERS runners of the
              declared test cohort), with the leak harness's gen_logs beside them;
  drivers     each pipeline's own week loop on TOY_DRIVER_RUNNERS runners x WEEKS weeks, selection a hash stub (the 2V
              pattern; heuristic and oracle keep their own selection, and the oracle plays its fork).
The pipelines are 11 training-log generators and 13 drivers.

The pins (the rule tests/test_makeup_load.py and tests/test_c_reaches_the_draw.py set): each set is
digested twice, from the unrounded floats (asserted bit for bit on REFERENCE_PLATFORM only, since their last bits
differ by platform) and with every float rounded to STATE_SIG significant digits (asserted on every platform). Each
pin was taken in two separate processes and the two agreed byte for byte.

The toy cohort carries executed strength sessions (asserted, so a change to what a strength session does cannot pass
this file vacuously). No outcome figure is asserted or kept: digests and counts only.

The generator and driver tests are marked slow (23 s to 157 s together on the reference machine, by its load);
the full suite runs them.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import io
import os
import platform
import shutil
import zlib

import pytest

REFERENCE_PLATFORM = ("Windows", "AMD64", "3.11")
STATE_SIG = 10
WORLD = "turnover"
TOY_STATE_RUNNERS = 30             # 10 at each of C 300, 350 and 400
TOY_GENERATOR_RUNNERS = 3
TOY_DRIVER_RUNNERS = 2
WEEKS = range(1, 21)
TOY_COHORT_START = 1_100_000       # the declared test cohort (tests/conftest.py, TEST_COHORT_START)

# name: (module in src.simulation, driver class, training-log generator class or None)
PIPELINES = {
    "logreg": ("logreg_simulation", "LogRegSimulation", "LogRegSimulation"),
    "xgb": ("xgb_simulation", "XGBSimulation", "XGBSimulation"),
    "sasrec": ("sasrec_simulation", "SASRecSimulation", "SASRecSimulation"),
    "transformer": ("transformer_simulation", "TransformerSimulation", "TransformerSimulation"),
    "two_tower": ("two_tower_simulation", "TwoTowerSimulation", None),
    "TFN": ("tfn_simulation", "TFNConfigSimulation", "TFNSimulation"),
    "TFN-no-physio": ("tfn_no_physio_simulation", "TFNNoPhysioSimulation", "TFNNoPhysioSimulation"),
    "TFN-no-fitness": ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation", "TFNNoFitnessSimulation"),
    "TFN-no-constraint": ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation", "TFNNoConstraintSimulation"),
    "xgb-fixed": ("xgb_fixed_simulation", "XGBFixedSimulation", "XGBFixedSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation",
                           "LogRegInteractionSimulation"),
    "heuristic": ("oracle_simulation", "HeuristicSimulation", None),
    "oracle": ("oracle_simulation", "OracleSimulation", None),
}
GENERATOR_NAMES = tuple(n for n, (_, _, g) in PIPELINES.items() if g or n == "two_tower") + ("leak_harness",)

# (raw, rounded)
PINS = {
    "drivers/TFN": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/TFN-no-constraint": {"raw": "59bfae8021dcc5d7095f3a5cd64dc6a85fbcfee11ad2f51b43dec192ecfcbac3",
        "rounded": "11f06caa295882facf1f0e1f0fef0d5de3417ab1549bc743e354d7ee1fbff4fa", "entries": 280, "strength_executed": 11},
    "drivers/TFN-no-fitness": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/TFN-no-physio": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/heuristic": {"raw": "6aa032ba0b060a1d45ac0371dcd67813047e5abb4f3500adc3be691808847e13",
        "rounded": "905922f23589c5a637eb1d2593a10b4315a1ac783dff2b46e0b8d9a14de2af37", "entries": 280, "strength_executed": 11},
    "drivers/logreg": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/logreg-interaction": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/oracle": {"raw": "fbf61dbbc81414559a83e95639011a424b5357ce5ef54691ac18b506e624b7e6",
        "rounded": "ef787e3b83434479db91630da1a30bde39cd3f97aa4c16c7b31335225cf43720", "entries": 280, "strength_executed": 11},
    "drivers/sasrec": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/transformer": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/two_tower": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/xgb": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "drivers/xgb-fixed": {"raw": "79ada78012809c64ce25f9fbb9b10e2ea4053e41684e6f82d4f07a94eba73456",
        "rounded": "3e9dc13aa403b953d6c955e7982e0e6abd914508a6d6d1bfc70dbecd3d5cb4ec", "entries": 280, "strength_executed": 11},
    "generators/TFN": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/TFN-no-constraint": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/TFN-no-fitness": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/TFN-no-physio": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/leak_harness": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/logreg": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/logreg-interaction": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/sasrec": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/transformer": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/two_tower": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/xgb": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "generators/xgb-fixed": {"raw": "17d07c069b4eae2fcd978d2a67a3987e0421090311d8548e3818ecc7098b9636",
        "rounded": "c015d5e21027c47d60d145ff3ebc6bb5dac1b6e7b53d8bf3f66c2c70733b705b", "entries": 420, "strength_executed": 10},
    "states": {"raw": "fa153c39cb12c8e61d82c841b28942d1109de237e500f55d2f68279546f42f5f",
        "rounded": "7b9386ac2ebd1d4af4ab10a031779e6f8966c2ca50b8a3817b2940bcbab6a01c", "states": 4290, "strength_executed": 1654},
}


# ---------------------------------------------------------------------------------------------------- canonical form
def _canon(v, rounded: bool):
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return repr(v)
    if isinstance(v, float):
        return repr(float(f"{v:.{STATE_SIG}g}")) if rounded else v.hex()
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_canon(x, rounded) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(f"{_canon(k, rounded)}:{_canon(x, rounded)}" for k, x in sorted(v.items())) + "}"
    if hasattr(v, "value") and hasattr(type(v), "__members__"):      # an Enum
        return repr(v.value)
    if hasattr(v, "item"):                                              # a numpy scalar
        return _canon(v.item(), rounded)
    return repr(v)


def log_digests(logs: dict) -> dict:
    """A log set's two digests (every field of every entry but log_id, a fresh id per generation), its entry
    count, and its executed strength sessions."""
    out = {}
    for rounded in (False, True):
        h = hashlib.sha256()
        for rid in sorted(logs):
            h.update(rid.encode())
            for e in logs[rid]:
                h.update(_canon({k: v for k, v in vars(e).items() if k != "log_id"}, rounded).encode())
        out["rounded" if rounded else "raw"] = h.hexdigest()
    entries = [e for es in logs.values() for e in es]
    out["entries"] = len(entries)
    out["strength_executed"] = sum(1 for e in entries if e.prescribed_activity_type == "strength_train"
                                   and e.adherence_status in ("full", "partial"))
    return out


# ---------------------------------------------------------------------------------------------------- states
def state_digests() -> dict:
    import numpy as np
    from src.simulation import ground_truth_physiology as gt
    from src.simulation.runner_physiology import SimulatedPhysiology

    hs = {False: hashlib.sha256(), True: hashlib.sha256()}
    n = strength = 0

    def put(state) -> None:
        nonlocal n
        for f in dataclasses.fields(state):
            v = getattr(state, f.name)
            for rounded, h in hs.items():
                h.update(_canon(v, rounded).encode())
        n += 1

    for i, C in enumerate((300.0, 350.0, 400.0) * (TOY_STATE_RUNNERS // 3)):
        rng = np.random.default_rng([726, i])
        params = gt.draw_runner_physiology(rng, float(rng.uniform(30, 60)), central_optimum_au_per_day=C)
        tracker = gt.PhysiologyTracker(params, strict_capacity_floor=False, baseline_weekly_km=40.0, world=WORLD)
        wrapped = SimulatedPhysiology(params, 45.0, 40.0, world=WORLD)
        sessions = []
        for day in range(140):
            put(tracker.state_at(float(day)))
            for _ in range(int(rng.choice([0, 1, 1, 1, 2]))):
                dose, rpe = float(rng.uniform(0, 900)), float(rng.integers(2, 10))
                kind = int(rng.integers(0, 5))
                if kind == 0:
                    s = gt.ExecutedSession.strength(float(day))
                elif kind == 1:
                    s = gt.ExecutedSession.cross_train(float(day), dose, rpe)
                else:
                    s = gt.ExecutedSession.run(float(day), dose, rpe, dose / 90.0, 3.1)
                tracker.add(s)
                sessions.append(s)
                activity = "cross_train" if kind < 3 else "strength_train"
                strength += activity == "strength_train"
                wrapped.record(day // 7 + 1, day % 7 + 1, activity, rpe, 0.0, dose / rpe, "full")
        put(tracker.state_at(140.0))
        put(wrapped.state(21, 1))
        put(gt.compute_state(sessions, params, 140.0, world=WORLD))
    return {"raw": hs[False].hexdigest(), "rounded": hs[True].hexdigest(), "states": n,
            "strength_executed": strength}


# ---------------------------------------------------------------------------------------------------- pipelines
def _profiles(n: int) -> list:
    from src.data_gen import profile_generator as pg
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(TOY_COHORT_START, TOY_COHORT_START + n)]


def _stub_select(*args, **kwargs) -> dict:
    profile = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def _made(cls, **attrs):
    obj = object.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def generator_digests(name: str) -> dict:
    """One pipeline's training-log generator on the toy cohort, in the current directory (the caller's temporary
    one)."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen.log_store import LogStore
    from src.simulation import run_world
    from src.training import two_tower_pretrain

    training = _profiles(TOY_GENERATOR_RUNNERS)
    if name == "leak_harness":
        from tests import leak_harness as LH
        os.makedirs("leak_logs")
        return log_digests(LH.gen_logs(training, "leak_logs", world=WORLD))
    mod_name, _, generator = PIPELINES[name]
    module = importlib.import_module(f"src.simulation.{mod_name}")
    layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
    if name == "two_tower":
        two_tower_pretrain._generate_training_logs(training, WORLD)
        where = two_tower_pretrain.TRAINING_DIR
    else:
        gen = _made(getattr(module, generator), constraint=layer, _constraint=layer, seed=42, _seed=42,
                    world=run_world.World(WORLD))
        gen._generate_training_logs(training)
        where = getattr(module, "TRAINING_DIR", None) or getattr(module, "TRAINING_LOG_DIR")
    out = log_digests(LogStore(log_dir=where).load_all_runners())
    shutil.rmtree(where, ignore_errors=True)
    return out


def driver_digests(name: str) -> dict:
    """One pipeline's week loop on the toy cohort, selection a hash stub."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen.log_store import LogStore
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.simulation import run_world
    from src.simulation.runner_physiology import PhysiologyCohort
    from src.simulation.seeding import replicate_seed

    mod_name, driver, _ = PIPELINES[name]
    module = importlib.import_module(f"src.simulation.{mod_name}")
    layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
    runners = _profiles(TOY_DRIVER_RUNNERS)
    store = LogStore(log_dir=os.path.join("fp_logs", name))
    rec = type("Stub", (), {"select_plan": staticmethod(_stub_select), "config": None})()
    sim = _made(getattr(module, driver), constraint=layer, _constraint=layer, store=store, _store=store,
                recommender=rec, _recommender=rec, label=name, config=None, world=run_world.World(WORLD),
                _physiology=PhysiologyCohort(world=WORLD),
                _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                _prev_adherence={p.runner_id: 1.0 for p in runners},
                _last_distance={p.runner_id: 0.0 for p in runners},
                _rec_adherence={p.runner_id: 1.0 for p in runners},
                _injury_flags={p.runner_id: False for p in runners},
                _log_history={p.runner_id: [] for p in runners})
    if name == "two_tower":
        sim._select_plan = _stub_select
    with replicate_seed(42), store.buffered():
        for week in WEEKS:
            if name == "TFN-no-fitness":
                sim._run_week(runners, [module._zero_fitness_features(p) for p in runners], week,
                              MARATHON_PHASE_SCHEDULE[week])
            else:
                sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
    return log_digests(store.load_all_runners())


def all_digests(base: str) -> dict:
    """Every set, as the pins were taken: states, then each generator, then each driver, in a fresh temporary
    directory under base (deleted after)."""
    import tempfile
    back = os.getcwd()
    tmp = tempfile.mkdtemp(prefix="t164c1_", dir=base)
    os.chdir(tmp)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = {"states": state_digests(),
                   "generators": {n: generator_digests(n) for n in GENERATOR_NAMES},
                   "drivers": {n: driver_digests(n) for n in PIPELINES}}
    finally:
        os.chdir(back)
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# ---------------------------------------------------------------------------------------------------- the tests
def _on_reference_platform() -> bool:
    return (platform.system(), platform.machine(), ".".join(platform.python_version_tuple()[:2])) \
        == REFERENCE_PLATFORM


def _assert_pin(got: dict, key: str) -> None:
    want = PINS[key]
    assert got["rounded"] == want["rounded"], f"{key}: the rounded digest moved"
    if _on_reference_platform():
        assert got["raw"] == want["raw"], f"{key}: the raw digest moved (reference platform)"
    for k in ("entries", "states", "strength_executed"):
        if k in want:
            assert got[k] == want[k], f"{key}: {k} {got[k]} != {want[k]}"


@pytest.fixture(autouse=True)
def _nothing_installed():
    from src.simulation import settings_override as so
    assert so.active() is None, "check 1 is taken with no override installed"
    yield
    assert so.active() is None


def test_check_1_states_at_f_zero_are_the_pre_edit_states():
    got = state_digests()
    assert got["strength_executed"] > 0
    _assert_pin(got, "states")


@pytest.mark.slow
@pytest.mark.parametrize("name", GENERATOR_NAMES)
def test_check_1_each_training_log_generator_at_f_zero_is_the_pre_edit_one(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        got = generator_digests(name)
    assert got["entries"] > 0
    _assert_pin(got, f"generators/{name}")


@pytest.mark.slow
@pytest.mark.parametrize("name", list(PIPELINES))
def test_check_1_each_driver_at_f_zero_is_the_pre_edit_one(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        got = driver_digests(name)
    assert got["entries"] > 0
    _assert_pin(got, f"drivers/{name}")


def test_check_1_the_toy_cohort_executes_strength_sessions():
    """Not vacuous: the pinned logs hold executed strength sessions, the only sessions f can reach."""
    assert PINS["states"]["strength_executed"] > 0
    assert sum(PINS[f"generators/{n}"]["strength_executed"] for n in GENERATOR_NAMES) > 0
    assert sum(PINS[f"drivers/{n}"]["strength_executed"] for n in PIPELINES) > 0
