"""A parallel matrix cell writes the matrix's records into the matrix root, as a serial cell does.

In a parallel cell's process, replicate_matrix._enter_cell_workdir makes the matrix's record paths the root's and then
enters the cell's own working directory. A disclosure log (DISCLOSE_LOG) left relative would make a cell whose
training rows miss a week shape fail writing it (FileNotFoundError). These tests put a cell in that state in-process
(each global restored after).
"""

from __future__ import annotations

import json
import os

import pytest

from src.simulation import race_day_record
from src.simulation import replicate_matrix as M

REBASED = ("RESULTS_DIR", "PROGRESS_LOG", "FAILURES_LOG", "CELLS_DIR", "LOCK_PATH", "CELL_WORK_DIR", "DISCLOSE_LOG",
           "_CODE_ROOT")
COUNT = {"config": "logreg", "world": "turnover", "central_optimum_au_per_day": 300.0, "member": "C300-turnover",
         "training_seed": 42,
         "disclose": [{"phase": "base", "types": ["cross_train", "long_run"], "none_in": ["48", "39"]}]}


def _record_paths() -> dict:
    """Every module-level string of the matrix that names a path under its records directory, by name."""
    base = M.RESULTS_DIR
    return {k: v for k, v in vars(M).items()
            if isinstance(v, str) and not k.startswith("__") and (v == base or v.startswith(base + os.sep))}


@pytest.fixture
def parallel_cell(tmp_path, monkeypatch):
    """The matrix root (tmp_path/root, with its data/replicates) and a parallel cell's process state in its own
    working directory under the root's cell_work, as main() makes it for --cell with --workdir."""
    root = tmp_path / "root"
    (root / "data" / "replicates").mkdir(parents=True)
    workdir = root / "data" / "replicates" / "cell_work" / "logreg_t42"
    workdir.mkdir(parents=True)
    monkeypatch.chdir(root)
    for name in REBASED:
        monkeypatch.setattr(M, name, getattr(M, name))
    monkeypatch.setattr(race_day_record, "RACE_DAY_DIR", race_day_record.RACE_DAY_DIR)
    monkeypatch.setitem(race_day_record.write.__kwdefaults__, "directory",
                        race_day_record.write.__kwdefaults__["directory"])
    before = _record_paths()
    M._enter_cell_workdir(str(workdir), str(root))
    return root, workdir, before


def test_every_record_path_of_the_matrix_is_the_roots_in_a_parallel_cell(parallel_cell):
    root, workdir, before = parallel_cell
    assert "DISCLOSE_LOG" in before and "PROGRESS_LOG" in before
    left = {k: getattr(M, k) for k in before
            if not os.path.normcase(os.path.abspath(getattr(M, k))).startswith(os.path.normcase(str(root)) + os.sep)
            or os.path.normcase(os.path.abspath(getattr(M, k))).startswith(os.path.normcase(str(workdir)))}
    assert left == {}, f"record paths left in the cell's working directory: {left}"


def test_a_parallel_cell_whose_training_rows_miss_a_shape_discloses_it_in_the_matrix_root(parallel_cell):
    root, workdir, _ = parallel_cell
    M._disclose_rows(COUNT, [7], None)
    path = root / "data" / "replicates" / "training_rows_disclose.jsonl"
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [(d["config"], d["training_seed"], d["evaluation_pairs"], d["disclose"]) for d in lines] == \
        [("logreg", 42, [[42, 7]], COUNT["disclose"])]
    assert not (workdir / "data" / "replicates").exists()
    assert "DISCLOSE: logreg" in (root / "data" / "replicates" / "progress.log").read_text(encoding="utf-8")
