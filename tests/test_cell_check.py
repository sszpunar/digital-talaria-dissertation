"""
The study-run cell sanity check (src/simulation/cell_check.py).

Each check fails on a constructed cell with the fault and passes on a clean one: a non-finite value, an out-of-range
value, a manifest mismatch. A run that fails the check is treated by the matrix as a failed run (recorded, no
results, its race-day and panel files removed) and is re-run under the existing retry rule (a run without results is
run again when the matrix starts again). The plants (the check skipped; a range loosened; a failed cell kept) each
make one of these tests fail. With every check passing, a run's results are byte for byte those written without the
check.

The clean cell is a real heuristic run (nothing trains) of 3 runners of S, the study cohort built at the study's
seeds under a temporary directory (tests/run_stores_harness.py).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import types

import pytest

from src.evaluation import estimand as E
from tests import run_stores_harness as H

N = 3
T, R = 42, 42
TRAINING = {"model_sha256": None, "training_logs_sha256": None}   # a reference's, as _Arm.training_fingerprint gives


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with H.world_of(tmp_path_factory.mktemp("cell_check")) as w:
        yield w


class FakeArm:
    """The matrix's _Arm for "heuristic" at (t, world, C), its weeks cut to N runners of S's simulated half; its
    prepare, clear and simulate are the driver's own, its lists as _Arm._train keeps them. `fault`, if set, is
    called on the arm after each simulate (the constructed fault)."""

    fault = None

    def __init__(self, config="heuristic", t=T, world="turnover", central_optimum_au_per_day=300.0, stores=None):
        from src.simulation import run_world
        self.config, self.t = config, t
        self.world = run_world.World(world)
        self.central_optimum_au_per_day = float(central_optimum_au_per_day)
        self.stores, self.member = stores, None

    def prepare(self):
        import importlib
        from src.simulation import replicate_matrix as M
        name, cls = M.MODULES[self.config]
        m = importlib.import_module(f"src.simulation.{name}")
        self.sim = getattr(m, cls)(world=self.world, central_optimum_au_per_day=self.central_optimum_au_per_day)
        with H.quiet():
            self.sim.prepare()
        self.sim._simulation = self.sim._simulation[:N]
        self.sim._training_fingerprint = self.training_fingerprint()   # as _Arm.prepare keeps it
        self.store = getattr(self.sim, "store", None) or self.sim._store
        self.log_dir = self.store.log_dir
        self.eval_dir = getattr(self.sim, "eval_dir", None) or os.path.dirname(m.SPSS_PATH)
        self.simulation_ids = [p.runner_id for p in self.sim._simulation]
        self.training_dir, self.model, self.model_sha256, self.uq = None, None, None, False

    def training_fingerprint(self):
        return dict(TRAINING)

    def clear(self):
        from src.simulation import replicate_matrix as M
        self.store.clear_all()
        for name in M.EVAL_FILES:
            path = os.path.join(self.eval_dir, name)
            if os.path.exists(path):
                os.remove(path)

    def simulate(self, r, fault=None):
        with H.quiet():
            self.sim.simulate(seed=r)
        if FakeArm.fault is not None:
            FakeArm.fault(self)


def _inputs_stub(M, study_sim_ids):
    """The real _check_inputs (FROZEN, the split, the blocks), against S's full simulated half; its runners then
    the N the fake arm ran, so _check_outputs counts them."""
    real = M._check_inputs

    def check(arm):
        out = real(types.SimpleNamespace(simulation_ids=study_sim_ids, sim=getattr(arm, "sim", None),
                                         stores=getattr(arm, "stores", None)))
        out["sim_ids"] = list(arm.simulation_ids)
        return out
    return check


@pytest.fixture
def cell_env(world, tmp_path, monkeypatch):
    """A working directory holding a copy of S, the matrix's FROZEN set to S's, _check_inputs as _inputs_stub, and
    _Arm the fake. Yields the matrix module."""
    from src.evaluation import evaluator
    from src.simulation import replicate_matrix as M
    from src.simulation import training_split
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", None)
    here = tmp_path / "cell"
    os.makedirs(here / "data" / "profiles")
    for f in ("profiles.json", "profiles.csv"):
        shutil.copyfile(world.root / "data" / "profiles" / f, here / "data" / "profiles" / f)
    monkeypatch.chdir(here)
    training, simulation = training_split.build_training_split(world.study)
    frozen = {n: hashlib.sha256((here / "data" / "profiles" / n).read_bytes()).hexdigest()
              for n in ("profiles.json", "profiles.csv")}
    frozen["split"] = hashlib.sha256(json.dumps([H.ids(training), H.ids(simulation)]).encode()).hexdigest()
    monkeypatch.setattr(M, "FROZEN", frozen)
    monkeypatch.setattr(M, "_check_inputs", _inputs_stub(M, H.ids(simulation)))
    monkeypatch.setattr(M, "_Arm", FakeArm)
    monkeypatch.setattr(FakeArm, "fault", None)
    os.makedirs(M.CELLS_DIR, exist_ok=True)
    yield M


def _arm_after_run():
    arm = FakeArm()
    arm.prepare()
    arm.clear()
    arm.simulate(R)
    return arm


def _results(M, arm, check):
    cell = {"training": arm.training_fingerprint(), "code_sha256": "fixed"}
    return M._write_run(arm, R, cell, {"started": "fixed"}, **({} if check is None else {"check": check})), cell


def _rewrite_race_day(path, edit_rows):
    """Edit a race-day file's rows, then its manifest's file_sha256 to the new bytes, so only the planted value is
    wrong (the reader's own hash check passes)."""
    doc = json.loads(open(path, "rb").read().decode("utf-8"))
    edit_rows(doc["runners"])
    data = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    open(path, "wb").write(data)
    mpath = E.manifest_path(path)
    manifest = json.loads(mpath.read_bytes().decode("utf-8"))
    manifest["file_sha256"] = hashlib.sha256(data).hexdigest()
    mpath.write_bytes((json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))


# ---------------------------------------------------------------------------------------------------------------
# A clean cell passes, and its results are those written without the check
# ---------------------------------------------------------------------------------------------------------------

def _tree(root):
    out = {}
    for d, _, files in os.walk(root):
        for name in files:
            path = os.path.join(d, name)
            out[os.path.relpath(path, root).replace("\\", "/")] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return out


def test_a_clean_cell_passes_and_its_results_are_byte_for_byte_those_without_the_check(cell_env):
    from src.simulation import cell_check
    M = cell_env
    arm = _arm_after_run()
    meta_without, _ = _results(M, arm, None)
    run_dir = M._run_dir(arm.config, arm.t, R, arm.world, arm.central_optimum_au_per_day)
    without = _tree(run_dir)
    meta_with, _ = _results(M, arm, cell_check.check_run)        # raises CellCheckFailed if any check fails
    assert _tree(run_dir) == without and meta_with == meta_without
    assert {"training_store", "simulation_store"} <= set(meta_with)   # the study meta carries both blocks


# ---------------------------------------------------------------------------------------------------------------
# Each check fails on a constructed cell with the fault
# ---------------------------------------------------------------------------------------------------------------

def _fault_raises(M, fault, match):
    """Whether a run with the fault (applied after its 20 weeks, before its results) is refused with `match`."""
    from src.simulation import cell_check
    arm = _arm_after_run()
    fault(arm)
    try:
        _results(M, arm, cell_check.check_run)
    except cell_check.CellCheckFailed as exc:
        assert match in str(exc), str(exc)
        return True
    return False


def test_a_non_finite_value_in_meta_json_fails(cell_env, monkeypatch):
    M = cell_env
    real_write = M._write_run

    def write(arm, r, cell, timing, check=None):
        # a NaN in meta.json's seeds record, a field no other check reads: the replicate's training draw, t +
        # the offset, here made NaN
        monkeypatch.setattr(M, "TFN_REPLICATES", dict(M.TFN_REPLICATES, heuristic="x"))
        monkeypatch.setattr(M, "TFN_REPLICATE_DRAW_OFFSET", float("nan"))
        return real_write(arm, r, cell, timing, check=check)
    monkeypatch.setattr(M, "_write_run", write)
    assert _fault_raises(M, lambda arm: None, "non-finite")


def test_a_non_finite_value_in_the_race_day_file_fails(cell_env):
    def fault(arm):
        _rewrite_race_day(arm.sim.race_day_file, lambda rows: rows[0].__setitem__(1, float("nan")))
    assert _fault_raises(cell_env, fault, "cell check failed")


def test_a_minimum_start_of_day_performance_above_race_day_fails(cell_env):
    def fault(arm):
        _rewrite_race_day(arm.sim.race_day_file, lambda rows: rows[1].__setitem__(3, rows[1][1] + 0.25))
    assert _fault_raises(cell_env, fault, "above race-day performance")


def test_a_vdot0_one_part_in_ten_million_off_the_profiles_fails(cell_env):
    # the size of a bit-29 flip in a float64
    def fault(arm):
        _rewrite_race_day(arm.sim.race_day_file, lambda rows: rows[2].__setitem__(4, rows[2][4] * (1 + 1.2e-7)))
    assert _fault_raises(cell_env, fault, "vdot0")


def test_a_race_day_manifest_that_does_not_match_its_file_fails(cell_env):
    def fault(arm):
        mpath = E.manifest_path(arm.sim.race_day_file)
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
        manifest["runners"] = manifest["runners"] + 1
        mpath.write_bytes((json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    assert _fault_raises(cell_env, fault, "manifest")


def test_a_results_file_that_does_not_match_meta_json_fails(cell_env):
    from src.simulation import cell_check
    M = cell_env
    arm = _arm_after_run()
    meta, cell = _results(M, arm, None)
    run_dir = M._run_dir(arm.config, arm.t, R, arm.world, arm.central_optimum_au_per_day)
    assert cell_check.check_results(arm, R, meta, run_dir, cell) == []
    with open(os.path.join(run_dir, "spss_export.csv"), "ab") as f:
        f.write(b"\n")
    problems = cell_check.check_results(arm, R, meta, run_dir, cell)
    assert any("spss_export.csv's sha256 is not meta.json's" in p for p in problems), problems


def test_a_nameable_run_without_its_race_day_file_fails(cell_env):
    def fault(arm):
        arm.sim.race_day_file = None
    assert _fault_raises(cell_env, fault, "wrote no race-day file")


def test_the_identity_blocks_in_the_manifest_must_be_the_runs(cell_env):
    def fault(arm):
        mpath = E.manifest_path(arm.sim.panel_file)
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
        manifest["training_store"] = dict(manifest["training_store"], split_sha256="0" * 64)
        mpath.write_bytes((json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    assert _fault_raises(cell_env, fault, "training_store is not the run's")


# ---------------------------------------------------------------------------------------------------------------
# The matrix: a failing cell is a failed run, and is re-run under the existing retry rule
# ---------------------------------------------------------------------------------------------------------------

def _vdot_fault(arm):
    _rewrite_race_day(arm.sim.race_day_file, lambda rows: rows[0].__setitem__(4, rows[0][4] * (1 + 1.2e-7)))


def _run_cell_with_fault(M, monkeypatch, fault):
    """run_cell once with the fault, then once without (the matrix started again). Returns what each left."""
    from src.simulation import race_day_record
    monkeypatch.setattr(FakeArm, "fault", staticmethod(fault))
    rc1 = M.run_cell("heuristic", T, [R], 0, 0, 1)
    name = E.runner_file_name("heuristic", H.MEMBER, "study", (T, R))
    race = os.path.join(race_day_record.RACE_DAY_DIR, name)
    first = {"rc": rc1, "done": M._done("heuristic", T, R), "race_day": os.path.exists(race),
             "manifest": os.path.exists(E.manifest_path(race)),
             "failures": [json.loads(line) for line in open(M.FAILURES_LOG, encoding="utf-8")]
             if os.path.exists(M.FAILURES_LOG) else []}
    monkeypatch.setattr(FakeArm, "fault", None)
    rc2 = M.run_cell("heuristic", T, [R], 0, 0, 1)
    second = {"rc": rc2, "done": M._done("heuristic", T, R), "race_day": os.path.exists(race),
              "manifest": os.path.exists(E.manifest_path(race))}
    return first, second


def _treated_as_failed_and_rerun(first, second) -> bool:
    runs = [f for f in first["failures"] if f.get("kind") == "run"]
    return (not first["done"] and not first["race_day"] and not first["manifest"]
            and len(runs) == 1 and "cell check failed" in runs[0]["error"] and runs[0]["transient"] is False
            and runs[0]["will_retry"] is False
            and second["done"] and second["race_day"] and second["manifest"])


def test_a_cell_failing_the_check_is_a_failed_run_its_files_removed_and_the_matrix_re_runs_it(cell_env, monkeypatch):
    first, second = _run_cell_with_fault(cell_env, monkeypatch, _vdot_fault)
    assert first["rc"] == 0 and second["rc"] == 0
    assert _treated_as_failed_and_rerun(first, second), (first, second)


def test_any_failed_run_leaves_no_race_day_file(cell_env, monkeypatch):
    # a run failing after its 20 weeks for another reason (its output counts) is treated the same
    M = cell_env
    monkeypatch.setattr(M, "_check_outputs", lambda arm, ids: (_ for _ in ()).throw(RuntimeError("planted")))
    monkeypatch.setattr(FakeArm, "fault", None)
    M.run_cell("heuristic", T, [R], 0, 0, 1)
    name = E.runner_file_name("heuristic", H.MEMBER, "study", (T, R))
    assert not os.path.exists(os.path.join("data", "race_day", name))
    assert not M._done("heuristic", T, R)


# ---------------------------------------------------------------------------------------------------------------
# The plants: each makes one of the tests above fail
# ---------------------------------------------------------------------------------------------------------------

def test_plant_the_check_skipped(cell_env, monkeypatch):
    from src.simulation import cell_check
    monkeypatch.setattr(cell_check, "check_run", lambda *a, **k: None)
    first, second = _run_cell_with_fault(cell_env, monkeypatch, _vdot_fault)
    assert first["done"] and not _treated_as_failed_and_rerun(first, second)   # the faulty run is kept as done


def test_plant_a_range_loosened(cell_env, monkeypatch):
    from src.simulation import cell_check
    monkeypatch.setattr(cell_check, "MIN_START_OVER_RACE_DAY_TOLERANCE", float("inf"))

    def fault(arm):
        _rewrite_race_day(arm.sim.race_day_file, lambda rows: rows[1].__setitem__(3, rows[1][1] + 0.25))
    assert not _fault_raises(cell_env, fault, "above race-day performance")    # the out-of-range value passes


def test_plant_a_failed_cell_kept(cell_env, monkeypatch):
    from src.simulation import cell_check
    monkeypatch.setattr(cell_check, "discard_race_day_files", lambda arm: [])
    first, second = _run_cell_with_fault(cell_env, monkeypatch, _vdot_fault)
    assert first["race_day"] and not _treated_as_failed_and_rerun(first, second)   # its file is left for the estimand
