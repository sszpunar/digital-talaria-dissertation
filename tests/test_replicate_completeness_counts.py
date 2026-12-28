"""tests/test_replicate_completeness_counts.py: the replicate matrix's run-completeness check counts what a correct
run produces on the split the run is checked against.

replicate_matrix._check_outputs compares a run's log entries and SPSS rows with expected totals. The cohort is 3,000
runners less a 48-runner training split, 2,952 evaluation runners, and the check multiplies per-runner counts by the
split's evaluation runners.

WHAT IS ASSERTED, on a synthetic store written to tmp_path (no simulation runs):
  1. a complete run of the realized size (2,952 runners, 140 entries each, 20 SPSS rows each) is accepted;
  2. the same run one SPSS row short is rejected, naming the expected 59,040;
  3. a small complete run is accepted (the totals follow the split, not a constant);
  4. a run one log entry short is rejected, naming the expected total;
  5. a split listing a runner the store does not hold is rejected (a stale split fails closed);
  6. an empty split is rejected (no runner, no run).
Tests 1-4 fail on fixed totals; 5-6 pin the fail-closed behavior.
"""
import csv
import json
import os
from types import SimpleNamespace

import pytest

from src.data_gen.profile_generator import COHORT_SIZE, PROFILE_TYPES
from src.simulation import replicate_matrix as M
from src.simulation.training_split import TRAINING_RUNNERS_PER_TYPE

N_EVAL = COHORT_SIZE - TRAINING_RUNNERS_PER_TYPE * len(PROFILE_TYPES)   # 2,952
PER_RUNNER_ENTRIES = M.SIMULATION_WEEKS * M.DAYS_PER_WEEK               # 140


def _ids(n):
    return [f"r{i:05d}" for i in range(n)]


def _write_logs(log_dir, ids, short_runner=None):
    os.makedirs(log_dir, exist_ok=True)
    for rid in ids:
        n = PER_RUNNER_ENTRIES - (1 if rid == short_runner else 0)
        with open(os.path.join(log_dir, f"{rid}.json"), "w", encoding="utf-8") as f:
            json.dump([{"log_id": f"{rid}-{k}"} for k in range(n)], f)


def _write_eval(eval_dir, ids, drop_rows=0):
    os.makedirs(eval_dir, exist_ok=True)
    rows = [{"runner_id": rid, "week": w} for rid in ids for w in range(1, M.SIMULATION_WEEKS + 1)]
    rows = rows[:len(rows) - drop_rows]
    with open(os.path.join(eval_dir, "spss_export.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["runner_id", "week"])
        w.writeheader()
        w.writerows(rows)
    for name in M.EVAL_FILES:
        if name != "spss_export.csv":
            open(os.path.join(eval_dir, name), "w", encoding="utf-8").close()


@pytest.fixture(scope="module")
def realized(tmp_path_factory):
    """One store of the realized size, with a complete evaluation and a one-row-short one."""
    root = tmp_path_factory.mktemp("realized")
    ids = _ids(N_EVAL)
    _write_logs(str(root / "logs"), ids)
    _write_eval(str(root / "eval_full"), ids)
    _write_eval(str(root / "eval_short"), ids, drop_rows=1)
    return root, ids


def test_realized_split_size():
    assert N_EVAL == 2952


def test_01_accepts_complete_run_of_realized_size(realized):
    root, ids = realized
    arm = SimpleNamespace(log_dir=str(root / "logs"), eval_dir=str(root / "eval_full"))
    counts, logs = M._check_outputs(arm, ids)
    assert counts["log_entries"] == N_EVAL * PER_RUNNER_ENTRIES == 413_280
    assert counts["spss_rows"] == N_EVAL * M.SIMULATION_WEEKS == 59_040
    assert counts["log_runners"] == counts["spss_runners"] == N_EVAL
    assert len(logs) == N_EVAL


def test_02_rejects_one_spss_row_short(realized):
    root, ids = realized
    arm = SimpleNamespace(log_dir=str(root / "logs"), eval_dir=str(root / "eval_short"))
    with pytest.raises(RuntimeError, match=r"^59039 SPSS rows, expected 59040$"):
        M._check_outputs(arm, ids)


def test_03_accepts_small_complete_run(tmp_path):
    ids = _ids(5)
    _write_logs(str(tmp_path / "logs"), ids)
    _write_eval(str(tmp_path / "eval"), ids)
    counts, _ = M._check_outputs(SimpleNamespace(log_dir=str(tmp_path / "logs"), eval_dir=str(tmp_path / "eval")), ids)
    assert counts["log_entries"] == 5 * PER_RUNNER_ENTRIES and counts["spss_rows"] == 5 * M.SIMULATION_WEEKS


def test_04_rejects_one_log_entry_short(tmp_path):
    ids = _ids(5)
    _write_logs(str(tmp_path / "logs"), ids, short_runner=ids[2])
    _write_eval(str(tmp_path / "eval"), ids)
    arm = SimpleNamespace(log_dir=str(tmp_path / "logs"), eval_dir=str(tmp_path / "eval"))
    with pytest.raises(RuntimeError, match=r"^699 log entries, expected 700; 1 runners without 140 entries$"):
        M._check_outputs(arm, ids)


def test_05_rejects_split_naming_a_runner_the_store_lacks(tmp_path):
    ids = _ids(5)
    _write_logs(str(tmp_path / "logs"), ids)
    _write_eval(str(tmp_path / "eval"), ids)
    arm = SimpleNamespace(log_dir=str(tmp_path / "logs"), eval_dir=str(tmp_path / "eval"))
    with pytest.raises(RuntimeError, match="not the 6 evaluation runners'"):
        M._check_outputs(arm, ids + ["r99999"])


def test_06_rejects_empty_split(tmp_path):
    _write_logs(str(tmp_path / "logs"), [])
    _write_eval(str(tmp_path / "eval"), [])
    arm = SimpleNamespace(log_dir=str(tmp_path / "logs"), eval_dir=str(tmp_path / "eval"))
    with pytest.raises(RuntimeError):
        M._check_outputs(arm, [])
