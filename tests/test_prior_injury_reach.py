"""The per-arm reach check for ``PRIOR_INJURY_A``.

The hazard reads ``prior_injury_true`` (``src/data_gen/latent_population.py``), and simulated runners cannot be
injured. So the reported flag reaches arms only as a profile field. The check must also show that changing
``PRIOR_INJURY_A`` moves no other draw.

What is tested, at the live ``a`` and at ``a - 1.0`` and ``a + 1.0``, from the same seeds:

1. ``test_changing_prior_injury_a_moves_no_other_draw``: on a fixed cohort, every latent draw, every profile field
   except ``prior_injury_12mo``, and every physiology parameter in both worlds are identical. Control: the true
   flag and the reported flag each differ for at least one runner, so the change reached the draw it should.
2. ``test_the_flag_reaches_no_logged_field``, per pipeline and per world: the pipeline's own training-log generator
   and its own week loop (selection stubbed by a hash of runner and week)
   write identical logs, for runners whose reported flag differs in each direction and two whose flag does not.
   Control: those runners' profiles differ in ``prior_injury_12mo``. So the flag reaches an arm as the profile field
   and through nothing the generator logs: with selection held fixed, no logged field reads it.
3. ``test_no_generator_or_driver_loads_the_hazard``: ``src.simulation.injury_hazard`` and ``src.evaluation.gate_sweep``,
   the only readers of ``prior_injury_true`` in ``src/``, are not loaded by the profile generator or by any
   pipeline's generator or driver module, in a fresh interpreter.

How ``a`` is changed. It is bound as a default argument of ``prior_injury_flags``, ``prior_injury`` and
``prior_injury_true`` (``latent_population.py:546``, ``:577``, ``:597``), and the profile generator passes none
(``profile_generator.py:1075-1076``), so setting the module constant alone would change nothing. The test replaces
the three defaults by monkeypatch, sets the constant as well, and asserts that the change took. No code is changed.
"""
from __future__ import annotations

import contextlib
import dataclasses
import importlib
import io
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from src.data_gen import latent_population as lp
from src.data_gen import profile_generator as pg

ROOT = Path(__file__).resolve().parents[1]
LIVE = lp.PRIOR_INJURY_A
CHANGED = (LIVE - 1.0, LIVE + 1.0)
INDICES = range(1_100_000, 1_100_120)
WORLDS = ("turnover", "monotone")
FLAG = lp.PRIOR_INJURY_FIELD

# Each pipeline's module, its week-loop class and its training-log generator class.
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


# ---------------------------------------------------------------------------------------------- changing a

def set_a(monkeypatch: pytest.MonkeyPatch, a: float) -> None:
    """Make every call that takes the default ``a`` use this value; assert it took."""
    for fn in (lp.prior_injury_flags, lp.prior_injury, lp.prior_injury_true):
        names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        defaults = list(fn.__defaults__)
        defaults[names.index("a") - (len(names) - len(defaults))] = a
        monkeypatch.setattr(fn, "__defaults__", tuple(defaults))
    monkeypatch.setattr(lp, "PRIOR_INJURY_A", a)
    d = lp.draw(INDICES[0], seed=pg.GENERATION_SEED)
    assert lp.prior_injury_flags(d, INDICES[0]) == lp.prior_injury_flags(d, INDICES[0], a=a)


def profile(index: int):
    return pg._generate_profile(index=index, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                rng=pg._runner_rng(index), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)


def draws(index: int) -> dict:
    """Everything drawn for one runner: the latent draw, the profile, both flags and the physiology per world."""
    from src.simulation.runner_physiology import SimulatedPhysiology
    lat = lp.draw(index, seed=pg.GENERATION_SEED)
    p = profile(index)
    out = {"latent": dataclasses.asdict(lat), "profile": dataclasses.asdict(p),
           "flags": lp.prior_injury_flags(lat, index, seed=pg.GENERATION_SEED)}
    for w in WORLDS:
        out[f"physiology {w}"] = dataclasses.asdict(SimulatedPhysiology.for_profile(p, world=w).params)
    return out


def differences(a: dict, b: dict, path: str = "") -> list[str]:
    """Every leaf at which two nested structures differ, by path."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: key on one side only" for k in set(a) ^ set(b)]
        for k in sorted(set(a) & set(b), key=str):
            out += differences(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} -> {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += differences(x, y, f"{path}[{i}]")
        return out
    same = (repr(a) == repr(b)) if isinstance(a, float) or isinstance(b, float) else (a == b)
    return [] if same else [f"{path}: {a!r} -> {b!r}"]


# ---------------------------------------------------------------------------------------------- the logs

def made(cls, **attrs):
    obj = object.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def stub_select(*args, **kwargs) -> dict:
    """Selection held fixed: a hash of runner and week, read from no profile field."""
    p = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{p.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def as_rows(logs: dict) -> dict:
    return {rid: [{k: v for k, v in vars(e).items() if k != "log_id"} for e in es] for rid, es in sorted(logs.items())}


def pipeline_logs(name: str, world: str, runners: list) -> dict:
    """The pipeline's own training logs and its own 20-week loop's logs, for these runners, in this world.

    Writes only under the current directory (every pipeline's log directory is relative).
    """
    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen.log_store import LogStore
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.simulation import run_world
    from src.simulation.runner_physiology import PhysiologyCohort
    from src.simulation.seeding import replicate_seed
    from src.training import two_tower_pretrain

    mod_name, driver, generator = PIPELINES[name]
    module = importlib.import_module(f"src.simulation.{mod_name}")
    layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        if generator or name == "two_tower":
            if name == "two_tower":
                two_tower_pretrain._generate_training_logs(runners, world)
                where = two_tower_pretrain.TRAINING_DIR
            else:
                gen = made(getattr(module, generator), constraint=layer, _constraint=layer, seed=42, _seed=42,
                           world=run_world.World(world))
                gen._generate_training_logs(runners)
                where = getattr(module, "TRAINING_DIR", None) or getattr(module, "TRAINING_LOG_DIR")
            out["training logs"] = as_rows(LogStore(log_dir=where).load_all_runners())
            shutil.rmtree(where, ignore_errors=True)
        where = os.path.join("injury_logs", name, world)
        store = LogStore(log_dir=where)
        rec = type("Stub", (), {"select_plan": staticmethod(stub_select), "config": None})()
        sim = made(getattr(module, driver), constraint=layer, _constraint=layer, store=store, _store=store,
                   recommender=rec, _recommender=rec, label=name, config=None, world=run_world.World(world),
                   _physiology=PhysiologyCohort(world=world),
                   _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                   _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                   _prev_adherence={p.runner_id: 1.0 for p in runners},
                   _last_distance={p.runner_id: 0.0 for p in runners},
                   _rec_adherence={p.runner_id: 1.0 for p in runners},   # the recommender's carry
                   _injury_flags={p.runner_id: False for p in runners},
                   _log_history={p.runner_id: [] for p in runners})
        if name == "two_tower":
            sim._select_plan = stub_select
        with replicate_seed(42), store.buffered():
            for week in range(1, 21):
                if name == "TFN-no-fitness":
                    sim._run_week(runners, [module._zero_fitness_features(p) for p in runners], week,
                                  MARATHON_PHASE_SCHEDULE[week])
                else:
                    sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
        out["week-loop logs"] = as_rows(store.load_all_runners())
        shutil.rmtree(where, ignore_errors=True)
    return out


def flag_of(index: int, a: float) -> int:
    return lp.prior_injury_flags(lp.draw(index, seed=pg.GENERATION_SEED), index, seed=pg.GENERATION_SEED, a=a)[1]


def chosen_runners() -> list[int]:
    """Up to three runners whose reported flag moves at each changed a, and two whose flag moves at neither."""
    up = [i for i in INDICES if flag_of(i, CHANGED[1]) != flag_of(i, LIVE)][:3]
    down = [i for i in INDICES if flag_of(i, CHANGED[0]) != flag_of(i, LIVE)][:3]
    still = [i for i in INDICES if i not in up + down
             and flag_of(i, CHANGED[0]) == flag_of(i, LIVE) == flag_of(i, CHANGED[1])][:2]
    assert up and down and len(still) == 2, (up, down, still)
    return sorted(set(up + down + still))


# ---------------------------------------------------------------------------------------------- the tests

@pytest.mark.parametrize("a", CHANGED, ids=lambda a: f"a={a:+.6f}")
def test_changing_prior_injury_a_moves_no_other_draw(monkeypatch, a):
    live = {i: draws(i) for i in INDICES}
    set_a(monkeypatch, a)
    moved = {i: differences(live[i], draws(i)) for i in INDICES}
    allowed = (f"/profile/{FLAG}:", "/flags[0]:", "/flags[1]:")
    other = [f"{i}{d}" for i, ds in moved.items() for d in ds if not d.startswith(allowed)]
    assert not other, f"changing PRIOR_INJURY_A moved another draw: {other[:10]}"
    true_moved = sum(any(d.startswith("/flags[0]:") for d in ds) for ds in moved.values())
    reported_moved = sum(any(d.startswith(f"/profile/{FLAG}:") for d in ds) for ds in moved.values())
    assert true_moved > 0 and reported_moved > 0, "control: the change did not reach the flags"


@pytest.mark.slow
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("name", list(PIPELINES))
def test_the_flag_reaches_no_logged_field(monkeypatch, tmp_path, name, world):
    monkeypatch.chdir(tmp_path)
    idx = chosen_runners()
    live_profiles = [profile(i) for i in idx]
    ref = pipeline_logs(name, world, live_profiles)
    assert ref["week-loop logs"] and all(ref["week-loop logs"].values()), "control: the loop wrote no logs"
    for a in CHANGED:
        with monkeypatch.context() as m:
            set_a(m, a)
            changed_profiles = [profile(i) for i in idx]
            flag_moved = [p.runner_id for p, q in zip(live_profiles, changed_profiles)
                          if getattr(p, FLAG) != getattr(q, FLAG)]
            assert flag_moved, f"control: at a={a} no chosen runner's {FLAG} moved"
            got = pipeline_logs(name, world, changed_profiles)
        diff = differences(ref, got)
        assert not diff, f"{name}, {world}, a={a}: a logged field moved with {FLAG}: {diff[:10]}"


def test_no_generator_or_driver_loads_the_hazard():
    modules = sorted({f"src.simulation.{m}" for m, _, _ in PIPELINES.values()}
                     | {"src.data_gen.profile_generator", "src.simulation.run_world",
                        "src.simulation.runner_physiology", "src.training.two_tower_pretrain"})
    code = ("import importlib, sys\n"
            f"for m in {modules!r}: importlib.import_module(m)\n"
            "print(sorted(k for k in sys.modules if k in ('src.simulation.injury_hazard', 'src.evaluation.gate_sweep')))\n"
            "print('loaded', len([k for k in sys.modules if k.startswith('src.')]))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = r.stdout.strip().splitlines()
    assert lines[-2] == "[]", f"the hazard is loaded by a generator or driver module: {lines[-2]}"
    assert int(lines[-1].split()[1]) > len(modules), "control: the modules were not imported"
