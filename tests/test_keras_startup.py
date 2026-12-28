"""
A TensorFlow arm's cell gives the same selections, logs and trained model however its process is started.

Two settings move a TensorFlow arm's trained model on this machine: oneDNN's state (TF_ENABLE_ONEDNN_OPTS, read once
when TensorFlow loads) and TensorFlow's intra-op thread count (TF_NUM_INTRAOP_THREADS). src/models/keras_startup.py
sets both at declared values before TensorFlow loads and refuses a process in which TensorFlow loaded otherwise.
Declared: oneDNN on; the intra-op count TensorFlow's own default (the variable not set).

Each case launches fresh processes through tests/keras_startup_harness.py, in each of the launch modes:
  matrix    replicate_matrix first, then the arm through _Arm (the matrix's cell process)
  direct    the arm's simulation module first (its own CLI)
  model     the arm's Keras model module first
  tf_first  tensorflow first
The three modes in which study code runs before TensorFlow loads are launched from an environment that holds the
other values (TF_ENABLE_ONEDNN_OPTS=0, TF_NUM_INTRAOP_THREADS=1), as a shell or an earlier import could leave it; the
start-up must override both. tf_first is launched with neither set: a process that has loaded TensorFlow before any
study code runs can be checked but not corrected, and test_a_process_that_loaded_tensorflow_otherwise_is_refused
covers it.

  - test_every_launch_mode_meets_the_declared_start_up (per arm): each mode reaches the cell's start of training with
    oneDNN on and no intra-op override, and nothing refused.
  - test_a_process_that_loaded_tensorflow_otherwise_is_refused: TensorFlow loaded with oneDNN off, or with an
    intra-op count set, and the cell is refused before any model is built.
  - test_a_cell_gives_the_same_outputs_in_every_launch_mode (slow, per arm): one cell (monotone, C 350,
    t 3042, r 45), cut to 4 simulated runners, in each mode: every file the cell writes (the
    daily logs, so every selection; the training logs; the saved model; the evaluation; the race-day and panel files
    and manifests) and the matrix's training fingerprint are equal across the four.
  - The plants (--plant: keras_startup's configure and require made no-ops in the launched process, so the setting is
    removed) must fail the first and third checks: test_plant_*.
Digests only: no value of any selection, state, reading or outcome is read.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tests" / "keras_startup_harness.py"
ARMS = ("sasrec", "transformer", "two_tower")
MODES = ("matrix", "direct", "model", "tf_first")
OTHER = {"TF_ENABLE_ONEDNN_OPTS": "0", "TF_NUM_INTRAOP_THREADS": "1"}   # what the start-up must override
WORKERS = 3   # at most three worker processes at a time (this machine's rule)


def _env(mode: str, extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in ("TF_ENABLE_ONEDNN_OPTS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TALARIA_ACTION_AUDIT")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    if mode != "tf_first":
        env.update(OTHER)
    env.update(extra or {})
    return env


def _launch(kind: str, mode: str, config: str, run_root: Path, plant: bool = False,
            extra: dict | None = None) -> dict:
    run_root.mkdir(parents=True, exist_ok=True)
    out = run_root / "out.json"
    cmd = [sys.executable, "-B", str(HARNESS), kind, mode, config, "out.json"] + (["--plant"] if plant else [])
    p = subprocess.run(cmd, cwd=run_root, env=_env(mode, extra), capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0 and out.exists(), (mode, config, p.returncode, p.stderr[-3000:])
    return json.loads(out.read_text(encoding="utf-8"))


def _states(config: str, tmp_path: Path, plant: bool = False) -> dict:
    with ThreadPoolExecutor(WORKERS) as pool:
        runs = {m: pool.submit(_launch, "state", m, config, tmp_path / f"state_{m}", plant) for m in MODES}
        return {m: f.result() for m, f in runs.items()}


def _state_failures(states: dict) -> list:
    return [f"{m}: refused ({s['error']})" if s["error"] else
            f"{m}: oneDNN {s['onednn']}, TF_NUM_INTRAOP_THREADS {s['intra_op_env']!r}"
            for m, s in states.items()
            if s["error"] or s["onednn"] is not True or s["intra_op_env"] is not None]


@pytest.mark.parametrize("config", ARMS)
def test_every_launch_mode_meets_the_declared_start_up(config, tmp_path):
    failures = _state_failures(_states(config, tmp_path))
    assert not failures, failures


def test_plant_without_the_start_up_a_launch_mode_misses_the_declared_state(tmp_path):
    assert _state_failures(_states("sasrec", tmp_path, plant=True))


@pytest.mark.parametrize("config", ARMS)
@pytest.mark.parametrize("loaded_with", [{"TF_ENABLE_ONEDNN_OPTS": "0"}, {"TF_NUM_INTRAOP_THREADS": "1"}],
                         ids=["onednn_off", "intra_op_1"])
def test_a_process_that_loaded_tensorflow_otherwise_is_refused(config, loaded_with, tmp_path):
    s = _launch("state", "tf_first", config, tmp_path, extra=loaded_with)
    assert s["error"] and s["error"].startswith("RuntimeError") and "keras_startup" in s["error"], s


# ------------------------------------------------------------------------------------------- the cell, slow

@pytest.fixture(scope="module")
def study_root(tmp_path_factory):
    """S, the study cohort, built once (tests/run_stores_harness.build_study_store)."""
    from tests.run_stores_harness import build_study_store
    root = tmp_path_factory.mktemp("S")
    build_study_store(str(root))
    return root


def _cells(config: str, study_root: Path, tmp_path: Path, modes=MODES, plant: bool = False) -> dict:
    import shutil

    def one(mode):
        run = tmp_path / f"cell_{mode}"
        (run / "data" / "profiles").mkdir(parents=True)
        for f in ("profiles.json", "profiles.csv"):
            shutil.copyfile(study_root / "data" / "profiles" / f, run / "data" / "profiles" / f)
        return _launch("cell", mode, config, run, plant)

    with ThreadPoolExecutor(WORKERS) as pool:
        runs = {m: pool.submit(one, m) for m in modes}
        return {m: f.result() for m, f in runs.items()}


def _cell_differences(cells: dict) -> list:
    ref_mode, ref = next(iter(cells.items()))
    diffs = []
    for m, c in cells.items():
        if c["fingerprint"] != ref["fingerprint"]:
            diffs.append(f"{m} against {ref_mode}: the training fingerprint")
        moved = sorted(p for p in set(c["files"]) | set(ref["files"]) if c["files"].get(p) != ref["files"].get(p))
        if moved:
            diffs.append(f"{m} against {ref_mode}: {len(moved)} files, e.g. {moved[:4]}")
    return diffs


@pytest.mark.slow
@pytest.mark.parametrize("config", ARMS)
def test_a_cell_gives_the_same_outputs_in_every_launch_mode(config, study_root, tmp_path):
    cells = _cells(config, study_root, tmp_path)
    assert all(c["onednn"] is True for c in cells.values()), {m: c["onednn"] for m, c in cells.items()}
    assert len(next(iter(cells.values()))["files"]) > 50
    diffs = _cell_differences(cells)
    assert not diffs, diffs


@pytest.mark.slow
def test_plant_without_the_start_up_a_cell_differs_between_launch_modes(study_root, tmp_path):
    cells = _cells("sasrec", study_root, tmp_path, modes=("matrix", "tf_first"), plant=True)
    assert _cell_differences(cells)
