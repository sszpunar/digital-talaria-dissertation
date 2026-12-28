"""
The five declared seed pairs replace the replicate matrix's 5 x 30 design: (training seed, replicate seed) =
(42, 42), (1042, 43), (2042, 44), (3042, 45), (4042, 46).

No arm is trained or run: the cells are stubbed, as tests/test_c_reaches_the_draw.py stubs them.
"""

import contextlib
import io
import os
import runpy
import sys

import pytest

from src.evaluation import estimand as E
from src.simulation import replicate_matrix as M

PAIRS = ((42, 42), (1042, 43), (2042, 44), (3042, 45), (4042, 46))


def test_the_design_is_e3s_five_pairs():
    assert M.SEED_PAIRS == PAIRS == E.SEED_PAIRS
    assert M.TRAINING_SEEDS == [42, 1042, 2042, 3042, 4042]
    assert not hasattr(M, "REPLICATE_SEEDS")                 # the 30 replicate seeds are gone
    assert [M.replicates_for(t) for t in M.TRAINING_SEEDS] == [[42], [43], [44], [45], [46]]
    with pytest.raises(ValueError):
        M.replicates_for(7)


def launched(monkeypatch):
    seen = []

    def launch(config, t, replicates, done, total, tail, attempt=1, world=None, central_optimum_au_per_day=None):
        seen.append((config, t, list(replicates)))
        return 0, []

    monkeypatch.setattr(M, "_launch_cell", launch)
    return seen


def test_the_matrix_runs_exactly_the_five_pairs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = launched(monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()):
        M.run_matrix(["xgb", "heuristic"], M.TRAINING_SEEDS)
    assert seen == [(c, t, [r]) for c in ("xgb", "heuristic") for t, r in PAIRS]
    with open(M.PROGRESS_LOG, encoding="utf-8") as f:
        assert "2 configurations x 5 seed pairs = 10 runs" in f.read()


def test_a_training_seed_outside_the_replicate_seeds_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launched(monkeypatch)
    with pytest.raises(ValueError), contextlib.redirect_stdout(io.StringIO()):
        M.run_matrix(["xgb"], [42, 7])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_command_line_runs_exactly_the_five_pairs(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    commands = []

    class Child:
        pid, returncode = 0, 0

        def __init__(self, cmd, **kw):
            commands.append(cmd)

        def poll(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(sys, "argv", ["replicate_matrix", "--configs", "oracle"])
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    cells = [(c[c.index("--cell") + 1], int(c[c.index("--cell") + 2]),
              c[c.index("--replicate-list") + 1]) for c in commands]
    assert cells == [("oracle", t, str(r)) for t, r in PAIRS]
    # --training-seeds still selects among the pairs: the dry run is one pair
    commands.clear()
    monkeypatch.setattr(sys, "argv", ["replicate_matrix", "--configs", "oracle", "--training-seeds", "2042"])
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module("src.simulation.replicate_matrix", run_name="__main__")
    assert [(c[c.index("--cell") + 2], c[c.index("--replicate-list") + 1]) for c in commands] == [("2042", "44")]
