"""
The study run's matrix configurations.

Part (a): the matrix runs `type_blind` per
member from that member's searched schedule, read by `read_schedule` with its hash recorded in the cell's meta; and
runs the side variant (`tuning="shared_split"`) as its own configuration, under the same training seeds and in both
worlds, in its own directories, excluded from the governing fixed maximum. Each with a
test: the configuration is in `CONFIGS`, its cells run, and a cell given another member's schedule (type_blind) or the
governing tuning (the side variant) is refused.

The cells here are the matrix's own (`run_cell`, `_Arm`), cut to N simulated runners after training, on
the declared test cohort (tests/conftest.py, indices 1,100,000 up), never the study cohort, at stand-in seeds
(T, R). `run_stores.RECORD_STUDY_STORE_BLOCKS` is off in these tests, because on
a study run it reads the study store's identity, which the test cohort is not; the matrix's FROZEN set is the test
cohort's own.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import types

import pytest

from src.evaluation import estimand as E
from src.simulation import run_world

N = 3
T, R = 900401, 900402          # stand-ins (refused if declared: test_the_stand_in_seeds_are_not_filed)
WORLD = "turnover"
C = run_world.DEFAULT_C
HEAD_CONFIGS = ["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed", "logreg-interaction",
                "TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B",
                "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate", "heuristic", "oracle"]
VARIANT = "logreg-interaction-shared"


def _sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture
def matrix(test_cohort, tmp_path, monkeypatch):
    """A working directory holding the test cohort as data/profiles, the matrix's FROZEN its own, _check_inputs
    checking the full split then counting the N run, and _Arm.prepare cutting the simulated runners to N after
    training. Yields (M, captured arms)."""
    from src.data_gen import profile_generator as pg
    from src.evaluation import evaluator
    from src.simulation import replicate_matrix as M
    from src.simulation import run_stores
    from src.simulation.training_split import build_training_split
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    monkeypatch.setattr(run_stores, "RECORD_STUDY_STORE_BLOCKS", False)
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join("data", "profiles"))
    with contextlib.redirect_stdout(io.StringIO()):
        pg.save_profiles(list(test_cohort), os.path.join("data", "profiles", "profiles.json"),
                         os.path.join("data", "profiles", "profiles.csv"))
    training, simulation = build_training_split(list(test_cohort))
    full_ids = [p.runner_id for p in simulation]
    frozen = {n: _sha(os.path.join("data", "profiles", n)) for n in ("profiles.json", "profiles.csv")}
    frozen["split"] = hashlib.sha256(json.dumps([[p.runner_id for p in training], full_ids]).encode()).hexdigest()
    monkeypatch.setattr(M, "FROZEN", frozen)
    real_check = M._check_inputs

    def check(arm):
        out = real_check(types.SimpleNamespace(simulation_ids=full_ids, sim=getattr(arm, "sim", None),
                                               stores=getattr(arm, "stores", None)))
        out["sim_ids"] = list(arm.simulation_ids)
        return out
    monkeypatch.setattr(M, "_check_inputs", check)
    arms = []
    real_prepare = M._Arm.prepare

    def prepare(self):
        real_prepare(self)
        sim = self.sim
        sim._simulation = sim._simulation[:N]
        self.simulation_ids = self.simulation_ids[:N]
        arms.append(self)
    monkeypatch.setattr(M._Arm, "prepare", prepare)
    os.makedirs(M.CELLS_DIR, exist_ok=True)
    yield M, arms


def _schedule_file(directory, member, arm="type_blind", objective="race_day_pace", tamper=False):
    from src.simulation import type_blind as TB
    from src.simulation import type_blind_simulation as tbs
    sched = TB.Schedule.start()
    from tests.test_study_wiring import tb_provenance
    rec = {"schema": tbs.SCHEDULE_SCHEMA, "schema_version": tbs.SCHEDULE_SCHEMA_VERSION, "arm": arm,
           "member": member, "objective": objective, "schedule": sched.as_lists(), "schedule_sha256": sched.sha256,
           **tb_provenance(member)}   # with its provenance
    path = os.path.join(directory, f"{member}.json")
    tbs.write_schedule(path, rec)
    if tamper:
        doc = json.loads(open(path, encoding="utf-8").read())
        doc["schedule"][0] = list(reversed(doc["schedule"][0]))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
    return path


def test_the_stand_in_seeds_are_not_filed():
    from tools import probe_reference_rungs as PR
    PR.check_stand_in_seeds([T, R])


# --- (a) the configurations are in CONFIGS -------------------------------------------------------------------------

def test_type_blind_and_the_side_variant_are_matrix_configurations_after_the_twenty():
    from src.simulation import replicate_matrix as M
    assert M.CONFIGS[:20] == HEAD_CONFIGS                       # no existing index moves
    assert "type_blind" in M.CONFIGS and VARIANT in M.CONFIGS
    assert len(M.CONFIGS) == len(set(M.CONFIGS))
    assert M.MODULES["type_blind"] == ("type_blind_simulation", "TypeBlindSimulation")
    assert M.MODULES[VARIANT] == ("logreg_interaction_simulation", "LogRegInteractionSharedSimulation")
    assert M.SIDE_VARIANTS == {VARIANT: "logreg-interaction"}


# --- (a) type_blind -----------------------------------------------------------------------------------------------

def test_a_type_blind_cell_runs_from_its_members_schedule_and_records_its_hashes(matrix, tmp_path, monkeypatch):
    M, arms = matrix
    member = E.member_of(WORLD, C)
    sched_dir = str(tmp_path / "schedules")
    path = _schedule_file(sched_dir, member)
    monkeypatch.setenv(M.TYPE_BLIND_SCHEDULES_ENV, sched_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = M.run_cell("type_blind", T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C)
    assert rc == 0, open(M.FAILURES_LOG, encoding="utf-8").read() if os.path.exists(M.FAILURES_LOG) else rc
    meta = json.load(open(os.path.join(M._run_dir("type_blind", T, R, WORLD, C), "meta.json"), encoding="utf-8"))
    from src.simulation import type_blind_simulation as tbs
    assert meta["training"]["schedule"] == {"member": member, "file": f"{member}.json", "file_sha256": _sha(path),
                                            "schedule_sha256": tbs.read_schedule(path).schedule.sha256}
    assert meta["counts"]["log_runners"] == N
    assert arms[0].sim.schedule_record == tbs.read_schedule(path)


def test_a_type_blind_cell_is_refused_without_its_members_own_schedule(matrix, tmp_path, monkeypatch):
    M, _ = matrix
    member = E.member_of(WORLD, C)
    other = next(m for m in E.MEMBERS if m != member)
    d = tmp_path / "s"

    def refused(match, world=WORLD, c=C, kind=ValueError):
        with pytest.raises(kind, match=match):
            M._Arm("type_blind", T, world, c).prepare()
        assert not os.path.exists(os.path.join("data", "type_blind")), "built before the refusal"

    refused("no schedule directory")                                    # no directory set
    monkeypatch.setenv(M.TYPE_BLIND_SCHEDULES_ENV, str(d))
    refused("no searched type_blind schedule")                          # no file
    src = _schedule_file(str(d / "o"), other)                           # another member's record, in this one's file
    os.makedirs(d, exist_ok=True)
    os.replace(src, d / f"{member}.json")
    refused("the search is per member", kind=M.ScheduleRefused)        # the matrix's own check, not the driver's
    _schedule_file(str(d), member, arm="type_blind-ll", objective="session_adherence")
    refused("type_blind-ll's schedule")                                 # the like-for-like: descriptive only
    _schedule_file(str(d), member, tamper=True)
    refused("does not match its recorded hash")
    _schedule_file(str(d), member)
    refused("none of the six members", c=C + 1.0)                       # no member at this (world, C)


# --- (a) the side variant ------------------------------------------------------------------------------------------

def test_the_side_variant_cell_runs_shared_split_in_its_own_directories(matrix):
    M, arms = matrix
    with contextlib.redirect_stdout(io.StringIO()):
        rc = M.run_cell(VARIANT, T, [R], 0, 0, 1, world=WORLD, central_optimum_au_per_day=C)
    assert rc == 0, open(M.FAILURES_LOG, encoding="utf-8").read() if os.path.exists(M.FAILURES_LOG) else rc
    arm = arms[0]
    assert arm.sim.recommender.tuning_mode == "shared_split" and arm.sim.RACE_DAY_ARM == VARIANT
    assert os.path.isfile(os.path.join(M._run_dir(VARIANT, T, R, WORLD, C), "meta.json"))
    root = os.path.join("data", "logreg_interaction_shared")
    assert arm.training_dir == os.path.join(root, "training_logs") and os.listdir(arm.training_dir)
    assert arm.log_dir == os.path.join(root, "logs") and arm.eval_dir == os.path.join(root, "evaluation")
    assert not os.path.exists(os.path.join("data", "logreg_interaction")), "wrote into the governing arm's directories"
    meta = json.load(open(os.path.join(M._run_dir(VARIANT, T, R, WORLD, C), "meta.json"), encoding="utf-8"))
    assert meta["training"]["model_sha256"] == arm.training_fingerprint()["model_sha256"]


def test_the_side_variant_is_refused_the_governing_tuning(matrix, monkeypatch):
    M, _ = matrix
    from src.simulation import logreg_interaction_simulation as lis
    with pytest.raises(ValueError, match="governing fit"):
        lis.LogRegInteractionSharedSimulation(seed=T, tuning="loro")
    monkeypatch.setitem(M.MODULES, VARIANT, ("logreg_interaction_simulation", "LogRegInteractionSimulation"))
    with pytest.raises(ValueError, match="is the side variant"):
        M._Arm(VARIANT, T, WORLD, C).prepare()
    assert not os.path.exists(os.path.join("data", "logreg_interaction_shared", "training_logs")) or not os.listdir(
        os.path.join("data", "logreg_interaction_shared", "training_logs"))


def test_the_side_variant_runs_in_both_worlds_under_the_same_training_seeds():
    from src.simulation import replicate_matrix as M
    for world in ("turnover", "monotone"):
        assert M._run_dir(VARIANT, 42, 42, world) != M._run_dir("logreg-interaction", 42, 42, world)
        assert M._name(VARIANT, world) != M._name("logreg-interaction", world)
    assert M.replicates_for(1042) == [43]           # the same seed pairs as every configuration


def test_the_side_variant_is_kept_out_of_the_fixed_maximum_by_the_class_lists():
    """Excluded from the governing fixed maximum; reported as its own value and in the governing fit's place.
    The class lists are data; this reads the estimand's handling of the label."""
    lists = E.ClassLists(fixed=("logreg-interaction", "xgb-fixed", VARIANT), adaptive=("TFN",), excluded=(VARIANT,),
                         substitutes=(("logreg-interaction", VARIANT),))
    assert VARIANT not in lists.candidates("fixed")
    assert lists.with_substitute("logreg-interaction", VARIANT).candidates("fixed") == (VARIANT, "xgb-fixed")


def test_the_side_variant_in_a_tuned_run_needs_its_members_selection(matrix, tmp_path, monkeypatch):
    """The side variant's C in a tuned run is wired
    (tests/test_side_variant_c.py); a tuned run without the
    member's selection is refused by the harness, before anything is built, as every arm's cell is."""
    M, _ = matrix
    from src.tuning import tuning_harness
    monkeypatch.setenv(tuning_harness.SELECTION_ENV, str(tmp_path / "selection"))
    with pytest.raises(tuning_harness.TuningRefused, match="no tuning selection"):
        M._Arm(VARIANT, T, WORLD, C).prepare()
    assert not os.path.exists(os.path.join("data", "logreg_interaction_shared")), "built before the refusal"
