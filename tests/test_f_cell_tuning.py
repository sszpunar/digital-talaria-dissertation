"""
A tuned f cell at training seed 42 is not held to its member's f = 0 trial.

check_cell and the side check compare a seed-42 cell with the chosen trial's own training. The trials were trained
at f = 0; an f cell trains at the same setting on logs generated under f, so its model differs. These tests run the
real run_cell and the real _Arm.prepare; only the training itself is a stand-in, whose model and rows are not the
trial's.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import types

import pytest

from src.simulation import replicate_matrix as M
from src.simulation import settings_override as so
from src.tuning import tuning_harness as PB
from tests.test_matrix_f_side_runs import C350, fake_write_run, record_writes, settings_for

SIDE = PB.SIDE_CONFIG
CASES = ["xgb", "TFN", "logreg", SIDE]
REAL_ARM = M._Arm


class TunedArm(REAL_ARM):
    """The real _Arm but for its training: a tuned record whose trial's model and rows are not this cell's."""

    def _train(self):
        self.tuned = {"arm": PB.SIDE_ARM if self.config == SIDE else self.config, "config": self.config,
                    "member": "C350-turnover", "mode": "tuned", "draw": 3, "deployed_model_sha256": "the trial's"}
        if self.config == SIDE:
            self.tuned["side"] = {"chosen_by": "the side score", "training_rows_sha256": "the trial's rows"}
        self.sim = types.SimpleNamespace()

    def training_fingerprint(self):
        return {"model_sha256": "the cell's", "training_logs_sha256": "the cell's logs"}

    def clear(self):
        pass

    def simulate(self, r, fault=None):
        self.ran = r


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    so.uninstall()
    monkeypatch.chdir(tmp_path)
    os.makedirs(M.CELLS_DIR)
    metas = []
    monkeypatch.setattr(M, "_Arm", TunedArm)
    monkeypatch.setattr(M, "_code_sha256", lambda: "test")
    monkeypatch.setattr(M, "training_rows_by_shape", lambda arm: None)
    monkeypatch.setattr(M, "_own_training_rows_sha256", lambda arm: "the cell's rows")
    monkeypatch.setattr(M.cell_check, "begin_attempt", lambda arm: None)
    fake_write_run(M, monkeypatch, metas)
    record_writes(monkeypatch)
    yield metas
    so.uninstall()


def _run(config: str, f, monkeypatch) -> int:
    if f is not None:
        monkeypatch.setenv(so.ENV_NAME, settings_for("turnover", C350, f).to_json())
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return M.run_cell(config, 42, [42], 0, 0, 1, world="turnover", central_optimum_au_per_day=C350, f=f)


def _errors() -> list:
    if not os.path.exists(M.FAILURES_LOG):
        return []
    with open(M.FAILURES_LOG, encoding="utf-8") as fh:
        return [json.loads(line)["error"] for line in fh]


@pytest.mark.parametrize("f", [0.3, 0.6])
@pytest.mark.parametrize("config", CASES)
def test_a_tuned_f_cell_at_seed_42_is_not_held_to_its_f0_trial(config, f, matrix, monkeypatch):
    checks = PB.check_cell, PB.check_side_cell
    assert _run(config, f, monkeypatch) == 0, _errors()
    assert _errors() == [] and len(matrix) == 1
    assert (PB.check_cell, PB.check_side_cell) == checks   # put back after prepare


@pytest.mark.parametrize("config", CASES)
def test_a_main_matrix_cell_is_still_refused_unless_it_is_its_trials(config, matrix, monkeypatch):
    assert _run(config, None, monkeypatch) == 2
    assert matrix == [] and "TuningRefused" in _errors()[0]


def test_only_an_f_cell_reaches_the_new_function(matrix, monkeypatch):
    calls = []
    monkeypatch.setattr(M, "_no_trial_to_match", lambda arm: calls.append(arm.f))
    _run("xgb", None, monkeypatch)
    assert calls == []
    _run("xgb", 0.3, monkeypatch)
    assert calls == [0.3]


def test_the_checks_are_put_back_when_training_fails(matrix, monkeypatch):
    checks = PB.check_cell, PB.check_side_cell

    def fail(self):
        raise ValueError("training failed")
    monkeypatch.setattr(TunedArm, "_train", fail)
    assert _run("xgb", 0.3, monkeypatch) == 2
    assert "training failed" in _errors()[0]
    assert (PB.check_cell, PB.check_side_cell) == checks
