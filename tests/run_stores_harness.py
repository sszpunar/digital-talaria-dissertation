"""
run_stores_harness.py
--------------------------
The shared set-up of the run stores' tests.

- S, the study store: the study cohort (indices 0 to 2,999) as profile_generator.build_profiles builds it at the
  study's seeds, saved to data/profiles/ under a temporary working directory, where every driver's load_profiles()
  default reads it. No profile store of the repository is read.
- C, a stand-in member: 3,000 runners at indices 5,000,000 to 5,002,999 under seed 7,000,000,001, written by
  profile_generator.generate_confirmatory_member through the test-only override (TEST_ONLY_OVERRIDE), its range
  registered as evaluation-only (evaluation_ranges.stand_in_range). The declared confirmatory range is never generated
  or read. n is 3,000 because RunStores.confirmatory refuses any other.
- The generator's code readers (_tracked_changes, _untracked_code) report a clean tree for the stand-in's
  generation, as tests/test_confirmatory_generation.py's clean_tree does; the member-run code check is
  replaced by one reporting no difference, except in the tests of that check, which build their own repository.

run_stores and evaluation_ranges are imported when used.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import types
import zlib

from src.data_gen import profile_generator as pg

STAND_IN_FIRST_INDEX = 5_000_000
STAND_IN_SIZE = 3_000
STAND_IN_SEED = 7_000_000_001
MEMBER = "C300-turnover"          # the drivers' default world and C (run_world.DEFAULT, DEFAULT_C)

# arm label: (module in src.simulation, class), as tests/test_race_day_file.py's DRIVERS, one per driver class
# and prepare path (13 classes; type_blind's driver; TFN's labels share TFNConfigSimulation)
DRIVERS = {
    "logreg":             ("logreg_simulation", "LogRegSimulation"),
    "xgb":                ("xgb_simulation", "XGBSimulation"),
    "sasrec":             ("sasrec_simulation", "SASRecSimulation"),
    "transformer":        ("transformer_simulation", "TransformerSimulation"),
    "two_tower":          ("two_tower_simulation", "TwoTowerSimulation"),
    "xgb-fixed":          ("xgb_fixed_simulation", "XGBFixedSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
    "TFN":                ("tfn_simulation", "TFNConfigSimulation"),
    "TFN-no-physio":      ("tfn_no_physio_simulation", "TFNNoPhysioSimulation"),
    "TFN-no-fitness":     ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation"),
    "TFN-no-constraint":  ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
    "heuristic":          ("oracle_simulation", "HeuristicSimulation"),
    "oracle":             ("oracle_simulation", "OracleSimulation"),
    "type_blind":         ("type_blind_simulation", "TypeBlindSimulation"),
}
REFERENCES = ("heuristic", "oracle")
TFN_VARIANTS = ("TFN-no-physio", "TFN-no-fitness", "TFN-no-constraint")


def build_study_store(directory: str) -> list:
    """S under directory/data/profiles/ (the loader's default path relative to directory)."""
    profiles = pg.build_profiles(pg.COHORT_SIZE)
    os.makedirs(os.path.join(directory, "data", "profiles"), exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        pg.save_profiles(profiles, os.path.join(directory, "data", "profiles", "profiles.json"),
                         os.path.join(directory, "data", "profiles", "profiles.csv"))
    return profiles


def build_stand_in(directory: str, mp, member: str = MEMBER) -> dict:
    """C, the stand-in member, written into directory (the generator's code readers report a clean tree while it
    is generated, and only then; `mp` is kept for the callers' signature)."""
    import pytest
    with pytest.MonkeyPatch.context() as local, contextlib.redirect_stdout(io.StringIO()):
        local.setattr(pg, "_tracked_changes", lambda root=None: [])
        local.setattr(pg, "_untracked_code", lambda root=None: [])
        return pg.generate_confirmatory_member(directory, member, first_index=STAND_IN_FIRST_INDEX,
                                               size=STAND_IN_SIZE, seed=STAND_IN_SEED,
                                               test_only_override=pg.TEST_ONLY_OVERRIDE)


@contextlib.contextmanager
def stand_in_registered():
    from src.data_gen import evaluation_ranges as ER
    with ER.stand_in_range(STAND_IN_FIRST_INDEX, STAND_IN_SIZE, test_only_override=pg.TEST_ONLY_OVERRIDE):
        yield


def confirmatory_stores(store_dir: str, member: str = MEMBER, **kw):
    from src.simulation import run_stores
    from src.evaluation import estimand as E
    world, c = E.member_world_and_c(member)
    return run_stores.RunStores.confirmatory(member, store_dir, world=world, central_optimum_au_per_day=c,
                                             test_only_override=pg.TEST_ONLY_OVERRIDE, **kw)


_REAL: dict = {}


def real_src_differs_from_commit():
    """run_stores.src_differs_from_commit as defined, even while world_of's stub is in place."""
    from src.simulation import run_stores
    return _REAL.get("src_differs_from_commit", run_stores.src_differs_from_commit)


@contextlib.contextmanager
def world_of(root):
    """Inside root: S, C's store at root/member, the stand-in range registered, the member-run code check reporting no difference.
    Yields a namespace (root, study, member, member_dir, cache)."""
    import pytest
    mp = pytest.MonkeyPatch()
    cwd = os.getcwd()
    try:
        os.chdir(root)
        study = build_study_store(str(root))
        build_stand_in(os.path.join(str(root), "member"), mp)
        from src.simulation import run_stores
        _REAL.setdefault("src_differs_from_commit", run_stores.src_differs_from_commit)
        mp.setattr(run_stores, "src_differs_from_commit", lambda commit, root=None: [])
        with stand_in_registered():
            from src.data_gen.profile_loader import load_profiles
            member = load_profiles(os.path.join(str(root), "member", "profiles.json"))
            yield types.SimpleNamespace(root=root, study=study, member=member, cache={},
                                        member_dir=os.path.join(str(root), "member"))
    finally:
        os.chdir(cwd)
        mp.undo()


def stub_select(*args, **kwargs):
    profile = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def stub_reference(p, week, phase, candidates, pool, wearable):
    return stub_select(p, pool), None


def construct(name: str, seed: int = 42, **kw):
    """The driver by its own constructor (as tests/test_race_day_file.py's build, without the stubs)."""
    mod_name, cls_name = DRIVERS[name]
    module = importlib.import_module(f"src.simulation.{mod_name}")
    cls = getattr(module, cls_name)
    if cls_name == "TFNConfigSimulation":
        from src.models.tfn.tfn_recommender import ALL_CONFIGS
        sim = cls(next(c for c in ALL_CONFIGS if c.label == name), seed=seed, label=name, **kw)
    elif name in REFERENCES:
        sim = cls(**kw)
    elif name == "type_blind":
        sim = cls(module.ScheduleRecord.start(MEMBER, name), **kw)
    else:
        sim = cls(seed=seed, **kw)
    return module, sim


def recommender_of(sim):
    rec = getattr(sim, "recommender", None)
    return rec if rec is not None else getattr(sim, "_recommender", None)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def ids(profiles) -> list:
    return [p.runner_id for p in profiles]


def fake_metrics(week: int, phase: str):
    return types.SimpleNamespace(week_number=week, training_phase=phase, avg_adherence_score=0.0,
                                 full_compliance_rate=0.0)
