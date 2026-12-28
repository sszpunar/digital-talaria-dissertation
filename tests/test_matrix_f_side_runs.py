"""
The replicate_matrix limb for f.

The requirements:
- The switch, C and f are threaded through `PhysiologyCohort`, `SimulatedPhysiology` and `PhysiologyTracker` into
  every pipeline, the training-log generators, the oracle's fork, the leak harness and `replicate_matrix`.
- The log and pretrain manifests carry world, C and f, and refuse a store from another.
- f is in {0.3, 0.6}, default 0; a side analysis only, never a family member; both worlds at C = 350, 4 matrices.
- The side runs are full matrices; f = 0 stays recorded by absence in manifests; no extra f = 0 comparator (the
  main matrix runs at f = 0).

So: a full matrix under f installs the settings (TALARIA_SETTINGS, as settings_sweep_cell does) in every one of
its cells, so f reaches each cell's physiology; each run's manifest records f (meta.json, and the log and pretrain
manifests through run_world.manifest_fields, as built); a store made under one f is never taken for another's (the
runs' directories and names, and the race-day and panel files the estimand reads by canonical name, are kept apart by
f); and a main-matrix cell (f = 0) installs nothing, whatever its environment holds, and writes where it always did.

No arm is trained and nothing is simulated here: the arm is a stub that records what it sees.
"""

import contextlib
import dataclasses
import io
import json
import os
import runpy
import sys
import types   # the stand-in arm's driver

import pytest

from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation import race_day_record
from src.simulation import run_world
from src.simulation import settings_override as so

SEED = 42
C350 = 350.0
F = "STRENGTH_AEROBIC_FRACTION"


def settings_for(world: str, c: float, f: float, **extra) -> so.Settings:
    """Settings under f with a drift table of the module's own types (the table's values are not under test here;
    the parent derives the real one, f_matrix_settings)."""
    s = so.Settings.of(world, c, {F: f, **extra})
    return dataclasses.replace(s, drift_reference_min=tuple(sorted(am.RPE_DRIFT_REFERENCE_MIN.items())))


@pytest.fixture(autouse=True)
def _clean_process(monkeypatch):
    """Nothing installed before or after each test; no settings in the environment unless a test puts them there."""
    so.uninstall()
    monkeypatch.delenv(so.ENV_NAME, raising=False)
    yield
    so.uninstall()


class Seen:
    """What the stub arm saw when it was built and trained."""

    def __init__(self):
        self.f_at_build = self.active_at_build = self.f_at_prepare = None
        self.ran = []


def stub_arm(M, seen: Seen, monkeypatch):
    class Arm:
        def __init__(self, config, t, world, c, stores=None):
            self.config, self.t, self.world, self.central_optimum_au_per_day = config, t, world, c
            seen.f_at_build, seen.active_at_build = gt.STRENGTH_AEROBIC_FRACTION, so.active()

        def prepare(self):
            seen.f_at_prepare = gt.STRENGTH_AEROBIC_FRACTION
            # the fingerprint kept on the driver, as _Arm.prepare keeps it (run_cell records it)
            self.sim = types.SimpleNamespace(_training_fingerprint=self.training_fingerprint())

        def training_fingerprint(self):
            return {}

        def clear(self):
            pass

        def simulate(self, r, fault=None):
            seen.ran.append(r)
            race_day_record.write(None, self.config, [], r, training_seed=self.t)

    monkeypatch.setattr(M, "_Arm", Arm)
    monkeypatch.setattr(M, "_code_sha256", lambda: "test")
    monkeypatch.setattr(M, "training_rows_by_shape", lambda arm: None)
    return Arm


def record_writes(monkeypatch):
    """The race-day writer replaced by a recorder of the directory each call names (None: the writer's default)."""
    calls = []

    def write(driver, arm, profiles, replicate_seed, *, training_seed, directory=None, stores=None):
        calls.append(directory)
    monkeypatch.setattr(race_day_record, "write", write)
    return calls


def fake_write_run(M, monkeypatch, metas):
    def write_run(arm, r, cell, timing, check=None):
        meta = {"f_dir": M._run_dir(arm.config, arm.t, r, arm.world, arm.central_optimum_au_per_day,
                                    None, getattr(arm, "f", None)),
                **so.manifest_overrides(), "counts": {"log_entries": 0, "spss_rows": 0}}
        metas.append(meta)
        return meta
    monkeypatch.setattr(M, "_write_run", write_run)


# ---------------------------------------------------------------------------------------------------------------------
# f's values and scope
# ---------------------------------------------------------------------------------------------------------------------

def test_the_f_matrix_takes_the_two_values_only():
    from src.simulation import replicate_matrix as M
    assert M.f_matrix_values() == (0.3, 0.6)
    for f in (0.3, 0.6):
        assert M.check_f_matrix(f, "turnover", C350) == f
        assert M.check_f_matrix(f, "monotone", C350) == f
    for bad in (0.0, 0.45, 1.0, -0.3):
        with pytest.raises(M.FMatrixRefused):
            M.check_f_matrix(bad, "turnover", C350)


@pytest.mark.parametrize("c", [300.0, 400.0])
def test_the_f_matrix_is_refused_at_any_c_but_350(c):
    from src.simulation import replicate_matrix as M
    with pytest.raises(M.FMatrixRefused):
        M.check_f_matrix(0.3, "turnover", c)


def test_the_f_matrix_is_refused_on_a_confirmatory_member():
    from src.simulation import replicate_matrix as M
    with pytest.raises(M.FMatrixRefused):
        M.check_f_matrix(0.3, "turnover", C350, member="C350-turnover")


def test_the_f_matrix_settings_set_f_and_nothing_else_with_the_drift_table(monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.setattr(so.Settings, "with_drift_table",
                        lambda self, profiles=None: dataclasses.replace(
                            self, drift_reference_min=tuple(sorted(am.RPE_DRIFT_REFERENCE_MIN.items()))))
    s = M.f_matrix_settings("monotone", C350, 0.6)
    assert (s.world, s.central_optimum_au_per_day, s.overrides) == ("monotone", C350, ((F, 0.6),))
    assert s.drift_reference_min is not None


# ---------------------------------------------------------------------------------------------------------------------
# Directories and names: a store made under one f is never taken for another's
# ---------------------------------------------------------------------------------------------------------------------

def test_an_f_runs_directory_and_name_carry_f_and_the_main_matrixs_do_not():
    from src.simulation import replicate_matrix as M
    main = M._run_dir("xgb", 42, 42, "turnover", C350)
    assert main == os.path.join(M.RESULTS_DIR, "C-350.0", "xgb", "t42", "r42")
    assert M._run_dir("xgb", 42, 42, "turnover", C350, None, None) == main
    assert M._run_dir("xgb", 42, 42, "turnover", C350, None, 0.3) == os.path.join(
        M.RESULTS_DIR, "C-350.0", "f-0.3", "xgb", "t42", "r42")
    assert M._run_dir("xgb", 42, 42, "monotone", C350, None, 0.6) == os.path.join(
        M.RESULTS_DIR, "world-monotone", "C-350.0", "f-0.6", "xgb", "t42", "r42")
    assert M._name("xgb", "turnover", C350) == "xgb@C350.0"
    assert M._name("xgb", "turnover", C350, None, 0.3) == "xgb@C350.0@f0.3"


def mark_done(M, f):
    d = M._run_dir("xgb", SEED, SEED, "turnover", C350, None, f)
    os.makedirs(d)
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")


@pytest.mark.parametrize("done_under, run_under", [(None, 0.3), (0.3, None), (0.3, 0.6), (0.6, 0.3)])
def test_a_run_done_under_one_f_is_not_done_under_another(done_under, run_under, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    mark_done(M, done_under)
    assert M._done("xgb", SEED, SEED, "turnover", C350, None, done_under)
    assert not M._done("xgb", SEED, SEED, "turnover", C350, None, run_under)


# ---------------------------------------------------------------------------------------------------------------------
# The cell: f reaches it; it never leaks into a main-matrix cell
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("world, f", [("turnover", 0.3), ("turnover", 0.6), ("monotone", 0.3), ("monotone", 0.6)])
def test_f_reaches_the_cell_from_its_environment(world, f, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    seen, metas = Seen(), []
    stub_arm(M, seen, monkeypatch)
    fake_write_run(M, monkeypatch, metas)
    calls = record_writes(monkeypatch)
    monkeypatch.setenv(so.ENV_NAME, settings_for(world, C350, f).to_json())
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.run_cell("xgb", SEED, [SEED], 0, 0, 1, world=world, central_optimum_au_per_day=C350, f=f) == 0
    assert seen.f_at_build == f and seen.f_at_prepare == f
    assert seen.active_at_build is not None and dict(seen.active_at_build.overrides) == {F: f}
    assert seen.ran == [SEED]
    assert metas[0][so.MANIFEST_KEY][F] == f   # meta.json records f
    assert metas[0]["f_dir"] == M._run_dir("xgb", SEED, SEED, world, C350, None, f)
    assert calls == [os.path.join(race_day_record.RACE_DAY_DIR, f"f-{f!r}")]   # the race-day files apart


def test_a_main_matrix_cell_installs_nothing_whatever_its_environment_holds(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    seen, metas = Seen(), []
    stub_arm(M, seen, monkeypatch)
    fake_write_run(M, monkeypatch, metas)
    calls = record_writes(monkeypatch)
    monkeypatch.setenv(so.ENV_NAME, settings_for("turnover", C350, 0.3).to_json())   # a stray f in the environment
    with contextlib.redirect_stdout(io.StringIO()):
        assert M.run_cell("xgb", SEED, [SEED], 0, 0, 1, world="turnover", central_optimum_au_per_day=C350) == 0
    assert seen.f_at_build == 0.0 and seen.f_at_prepare == 0.0 and seen.active_at_build is None
    assert so.MANIFEST_KEY not in metas[0]   # f = 0 recorded by absence
    assert metas[0]["f_dir"] == M._run_dir("xgb", SEED, SEED, "turnover", C350)
    assert calls == [None]   # the writer's own directory, as before


@pytest.mark.parametrize("env", [
    None,                                                                   # nothing installed
    ("turnover", C350, 0.6, {}),                                            # another f
    ("monotone", C350, 0.3, {}),                                            # another world
    ("turnover", 300.0, 0.3, {}),                                           # another C
    ("turnover", C350, 0.3, {"SKIP_RATE": 0.1}),                            # another override beside f
])
def test_an_f_cell_is_refused_unless_its_environment_is_its_own_f(env, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    seen, metas = Seen(), []
    stub_arm(M, seen, monkeypatch)
    fake_write_run(M, monkeypatch, metas)
    if env is not None:
        w, c, f, extra = env
        monkeypatch.setenv(so.ENV_NAME, settings_for(w, c, f, **extra).to_json())
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert M.run_cell("xgb", SEED, [SEED], 0, 0, 1, world="turnover", central_optimum_au_per_day=C350,
                          f=0.3) == 2
    assert seen.ran == [] and metas == [] and so.active() is None
    with open(M.FAILURES_LOG, encoding="utf-8") as fh:
        record = json.loads(fh.readline())
    assert record["kind"] == "training" and record["strength_aerobic_fraction"] == 0.3 and not record["will_retry"]


def test_the_race_day_writer_is_restored_after_an_f_cell(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    seen, metas = Seen(), []
    stub_arm(M, seen, monkeypatch)
    fake_write_run(M, monkeypatch, metas)
    record_writes(monkeypatch)
    before = race_day_record.write
    monkeypatch.setenv(so.ENV_NAME, settings_for("turnover", C350, 0.3).to_json())
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_cell("xgb", SEED, [SEED], 0, 0, 1, world="turnover", central_optimum_au_per_day=C350, f=0.3)
    assert race_day_record.write is before


# ---------------------------------------------------------------------------------------------------------------------
# meta.json, as _write_run writes it
# ---------------------------------------------------------------------------------------------------------------------

def _write_one(M, tmp_path, monkeypatch, f):
    import types
    os.makedirs(tmp_path)   # a subdirectory of the test's tmp_path, one per write
    monkeypatch.chdir(tmp_path)
    os.makedirs("evaluation")
    for name in M.EVAL_FILES:
        with open(os.path.join("evaluation", name), "wb") as fh:
            fh.write(b"test")
    monkeypatch.setattr(M, "_check_inputs", lambda arm: {"sim_ids": ["r"]})
    monkeypatch.setattr(M, "_check_outputs", lambda arm, ids: ({}, {"r.json": b"[]"}))
    arm = types.SimpleNamespace(config="xgb", t=SEED, world=run_world.World("turnover"), eval_dir="evaluation",
                                uq=False, central_optimum_au_per_day=C350, f=f)
    return M._write_run(arm, SEED, {"training": {}, "code_sha256": "test"}, {})


def test_meta_records_f_under_f_and_nothing_at_the_default(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    with so.applied(settings_for("turnover", C350, 0.3)):
        meta = _write_one(M, tmp_path / "f", monkeypatch, 0.3)
    assert meta[so.MANIFEST_KEY][F] == 0.3
    assert os.path.isfile(os.path.join(M._run_dir("xgb", SEED, SEED, "turnover", C350, None, 0.3), "meta.json"))
    meta0 = _write_one(M, tmp_path / "main", monkeypatch, None)
    assert so.MANIFEST_KEY not in meta0
    assert os.path.isfile(os.path.join(M._run_dir("xgb", SEED, SEED, "turnover", C350), "meta.json"))


def test_meta_refuses_an_f_the_process_does_not_hold(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    with pytest.raises(M.FMatrixRefused):
        _write_one(M, tmp_path / "a", monkeypatch, 0.3)                 # f named, nothing installed
    with so.applied(settings_for("turnover", C350, 0.3)):
        with pytest.raises(M.FMatrixRefused):
            _write_one(M, tmp_path / "b", monkeypatch, None)            # f installed, a main-matrix run


# ---------------------------------------------------------------------------------------------------------------------
# The command line: each cell of an f matrix is launched with f and its settings; a main-matrix cell as before
# ---------------------------------------------------------------------------------------------------------------------

def _launch(monkeypatch, tmp_path, argv):
    import subprocess
    monkeypatch.chdir(tmp_path)
    launched = []

    class Child:
        pid, returncode = 0, 2

        def __init__(self, cmd, **kw):
            launched.append((cmd, kw))

        def poll(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(so.Settings, "with_drift_table",
                        lambda self, profiles=None: dataclasses.replace(
                            self, drift_reference_min=tuple(sorted(am.RPE_DRIFT_REFERENCE_MIN.items()))))
    monkeypatch.setattr(sys, "argv", ["replicate_matrix"] + argv)
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    return launched


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_the_command_line_launches_each_f_cell_with_f_and_its_settings(world, tmp_path, monkeypatch):
    launched = _launch(monkeypatch, tmp_path, ["--configs", "heuristic", "--training-seeds", "42", "--world", world,
                                               "--central-optimum", "350", "--strength-aerobic-fraction", "0.6"])
    assert len(launched) == 1
    cmd, kw = launched[0]
    assert cmd[cmd.index("--strength-aerobic-fraction") + 1] == "0.6"
    s = so.Settings.from_json(kw["env"][so.ENV_NAME])
    assert (s.world, s.central_optimum_au_per_day, s.overrides) == (world, C350, ((F, 0.6),))
    assert s.drift_reference_min is not None
    assert so.active() is None   # the parent installs nothing


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_command_line_launches_a_main_matrix_cell_as_before(tmp_path, monkeypatch):
    launched = _launch(monkeypatch, tmp_path, ["--configs", "heuristic", "--training-seeds", "42", "--world",
                                               "turnover", "--central-optimum", "350"])
    cmd, kw = launched[0]
    assert "--strength-aerobic-fraction" not in cmd and "env" not in kw


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("argv", [
    ["--central-optimum", "300", "--strength-aerobic-fraction", "0.3"],
    ["--central-optimum", "350", "--strength-aerobic-fraction", "0.45"],
    ["--central-optimum", "350", "--strength-aerobic-fraction", "0"],
])
def test_the_command_line_refuses_an_f_matrix_outside_the_declared_values(argv, tmp_path, monkeypatch):
    import subprocess
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("no cell may be launched"))
    monkeypatch.setattr(sys, "argv", ["replicate_matrix", "--configs", "heuristic", "--training-seeds", "42",
                                      "--world", "turnover"] + argv)
    with pytest.raises((SystemExit, ValueError)), contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
