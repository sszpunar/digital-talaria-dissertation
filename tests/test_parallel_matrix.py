"""
The study run's parallel driver, replicate_matrix.run_matrix(..., processes=N).

A small stand-in matrix (tests/matrix_stand_in.py): 6 configurations x 2 seed pairs = 12 cells, one run each.
Two sequence arms (sasrec, transformer: 4 cells, more than the cap of 2), every configuration at two training seeds
(two cells sharing a configuration's directories), and two TFN labels (sharing tfn_simulation.TRAINING_LOG_DIR). The
stand-in arm writes where a real arm writes and records a collision when two cells use one directory at once.

Each matrix is a real matrix process (python -m src.simulation.replicate_matrix) in a directory of its own holding a
copy of src/ (so meta.json's code_sha256 is real) and a stand-in data/profiles. Serial (no --processes) twice and
parallel (--processes 8) twice, each in its own fresh processes, must give the same bytes in every file of the
run directories and data/race_day/, timing.json excepted (it holds the process id and times, which differ between
any two runs; its keys are compared).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from tests import matrix_stand_in as SI

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIGS = ["logreg", "sasrec", "TFN", "transformer", "xgb", "TFN-noB"]
SEEDS = ["42", "1042"]
SEQUENCE = ("sasrec", "transformer")
N_CELLS = len(CONFIGS) * len(SEEDS)
SLEEP_S = "1.0"
EXCLUDED_TOP = ("progress.log", "failures.jsonl", "matrix.lock", "cells", "cell_work")


def _make_root(path: str) -> str:
    os.makedirs(path)
    shutil.copytree(os.path.join(REPO_ROOT, "src"), os.path.join(path, "src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    profiles = os.path.join(path, "data", "profiles")
    os.makedirs(profiles)
    for name in ("profiles.json", "profiles.csv"):
        with open(os.path.join(profiles, name), "wb") as f:
            f.write(f"stand-in {name}\n".encode("utf-8"))
    return path


def _env(events: str, fault: str = "") -> dict:
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONDONTWRITEBYTECODE="1",
               REPLICATE_MATRIX_STAND_IN="tests.matrix_stand_in")
    env[SI.EVENTS_ENV] = events
    env[SI.SLEEP_ENV] = SLEEP_S
    env.pop("REPLICATE_MATRIX_FAULT", None)
    if fault:
        env["REPLICATE_MATRIX_FAULT"] = fault
    return env


def _cmd(processes, configs=CONFIGS, seeds=SEEDS) -> list:
    return ([sys.executable, "-B", "-m", "src.simulation.replicate_matrix", "--configs", *configs,
             "--training-seeds", *seeds] + ([] if processes is None else ["--processes", str(processes)]))


def _start(root: str, processes, fault: str = "", configs=CONFIGS, seeds=SEEDS, **kw) -> subprocess.Popen:
    out = open(os.path.join(root, f"matrix_{time.time_ns()}.out"), "w", encoding="utf-8")
    return subprocess.Popen(_cmd(processes, configs, seeds), cwd=root, env=_env(os.path.join(root, "events.jsonl"), fault),
                            stdout=out, stderr=subprocess.STDOUT, **kw)


def _run(root: str, processes, fault: str = "", configs=CONFIGS, seeds=SEEDS) -> int:
    proc = _start(root, processes, fault, configs, seeds)
    return proc.wait(timeout=900)


def _tree(root: str) -> dict:
    """sha256 of every file under data/replicates (the matrix's own records excepted) and data/race_day, by path;
    timing.json files by their sorted keys."""
    out = {}
    for top in ("replicates", "race_day"):
        base = os.path.join(root, "data", top)
        for d, dirs, files in os.walk(base):
            rel_d = os.path.relpath(d, base).replace("\\", "/")
            if top == "replicates" and rel_d == ".":
                dirs[:] = [x for x in dirs if x not in EXCLUDED_TOP]
                files = [x for x in files if x not in EXCLUDED_TOP]
            for name in files:
                path = os.path.join(d, name)
                key = f"{top}/{os.path.relpath(path, base)}".replace("\\", "/")
                data = open(path, "rb").read()
                if name == "timing.json":
                    out[key] = "keys:" + ",".join(sorted(json.loads(data)))
                else:
                    out[key] = hashlib.sha256(data).hexdigest()
    return out


def _cells_of(events) -> dict:
    """(config, t) -> list of (pid, cwd, start, end) for every cell process the events record."""
    starts = {e["pid"]: e for e in events if e["kind"] == "start"}
    ends = {e["pid"]: e["time"] for e in events if e["kind"] == "end"}
    out = {}
    for pid, e in starts.items():
        argv = e["argv"]
        i = argv.index("--cell")
        out.setdefault((argv[i + 1], int(argv[i + 2])), []).append((pid, e["cwd"], e["time"], ends.get(pid)))
    return out


def _max_overlap(intervals) -> int:
    points = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals], key=lambda p: (p[0], p[1]))
    best = now = 0
    for _, step in points:
        now += step
        best = max(best, now)
    return best


def _failures(root: str) -> list:
    path = os.path.join(root, "data", "replicates", "failures.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        os.killpg(proc.pid, 9)
    proc.wait(timeout=60)


def _meta_count(root: str) -> int:
    n = 0
    for d, _, files in os.walk(os.path.join(root, "data", "replicates")):
        n += "meta.json" in files and not d.endswith(".tmp")
    return n


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two serial and two parallel matrices of the same 12 cells, each in its own directory and processes."""
    base = tmp_path_factory.mktemp("t7ie")
    roots = {}
    for label, processes in (("serial_a", None), ("serial_b", None), ("parallel_a", 8), ("parallel_b", 8)):
        root = _make_root(str(base / label))
        rc = _run(root, processes)
        roots[label] = (root, rc)
    return roots


# ---------------------------------------------------------------------------------------------------------------
# Byte identity (two processes each)
# ---------------------------------------------------------------------------------------------------------------

def test_serial_and_parallel_give_byte_identical_run_directories(runs):
    trees = {label: _tree(root) for label, (root, _) in runs.items()}
    for label, (root, rc) in runs.items():
        assert rc == 0, f"{label}: the matrix exited {rc}"
        assert _failures(root) == [], f"{label}: {_failures(root)}"
    ref = trees["serial_a"]
    assert sum(k.endswith("/meta.json") for k in ref) == N_CELLS
    assert sum(k.startswith("race_day/") for k in ref) == N_CELLS
    for label, tree in trees.items():
        assert tree == ref, f"{label} differs from serial_a: " + str(sorted(
            k for k in set(tree) | set(ref) if tree.get(k) != ref.get(k))[:10])


# ---------------------------------------------------------------------------------------------------------------
# The cap and the process count
# ---------------------------------------------------------------------------------------------------------------

def test_never_more_than_8_cells_or_2_sequence_cells_at_once(runs):
    for label in ("parallel_a", "parallel_b"):
        root, _ = runs[label]
        cells = _cells_of(SI.read_events(os.path.join(root, "events.jsonl")))
        everything = [(s, e) for procs in cells.values() for _, _, s, e in procs]
        sequence = [(s, e) for (config, _), procs in cells.items() if config in SEQUENCE for _, _, s, e in procs]
        assert all(e is not None for _, e in everything), f"{label}: a cell process recorded no end"
        assert _max_overlap(everything) <= 8, label
        assert _max_overlap(sequence) <= 2, label
        # and the matrix did run cells together, and reached the cap
        assert _max_overlap(everything) >= 3, f"{label}: the cells did not run together"
        assert _max_overlap(sequence) == 2, f"{label}: the sequence cells never ran two at once"


def test_every_cell_runs_exactly_once(runs):
    want = {(c, int(t)) for c in CONFIGS for t in SEEDS}
    for label, (root, _) in runs.items():
        cells = _cells_of(SI.read_events(os.path.join(root, "events.jsonl")))
        assert set(cells) == want, f"{label}: cells {sorted(set(cells) ^ want)}"
        assert all(len(p) == 1 for p in cells.values()), f"{label}: {[(k, len(p)) for k, p in cells.items()]}"


def test_no_two_cells_share_a_working_directory(runs):
    for label in ("parallel_a", "parallel_b"):
        root, _ = runs[label]
        events = SI.read_events(os.path.join(root, "events.jsonl"))
        assert not [e for e in events if e["kind"] == "collision"], label
        cells = _cells_of(events)
        cwds = [cwd for procs in cells.values() for _, cwd, _, _ in procs]
        assert len(set(cwds)) == len(cwds) == N_CELLS, f"{label}: {sorted(cwds)}"
        assert os.path.normcase(os.path.abspath(root)) not in cwds, label
        # each cell's working directory is gone once the cell has finished
        work = os.path.join(root, "data", "replicates", "cell_work")
        assert not os.path.isdir(work) or not os.listdir(work), f"{label}: {os.listdir(work)}"


def test_the_serial_matrix_runs_one_cell_at_a_time_in_its_own_directory(runs):
    """The serial mode stays as it is: one cell process at a time, in the matrix's working directory."""
    for label in ("serial_a", "serial_b"):
        root, _ = runs[label]
        cells = _cells_of(SI.read_events(os.path.join(root, "events.jsonl")))
        assert _max_overlap([(s, e) for procs in cells.values() for _, _, s, e in procs]) == 1, label
        assert {cwd for procs in cells.values() for _, cwd, _, _ in procs} == {os.path.normcase(os.path.abspath(root))}


# ---------------------------------------------------------------------------------------------------------------
# The plan, and the refusal
# ---------------------------------------------------------------------------------------------------------------

def test_the_plan_puts_the_sequence_cells_first_in_serial_order():
    from src.simulation import replicate_matrix as M
    cells = [(c, t) for c in CONFIGS for t in (42, 1042)]
    plan = M._plan_cells(cells)
    assert plan == [c for c in cells if c[0] in SEQUENCE] + [c for c in cells if c[0] not in SEQUENCE]


@pytest.mark.parametrize("processes", [0, 9])
def test_more_than_8_processes_or_none_is_refused_before_anything_runs(processes, tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        M.run_matrix(["logreg"], [42], processes=processes)
    assert not os.path.exists(os.path.join(tmp_path, "data"))


# ---------------------------------------------------------------------------------------------------------------
# A cell's failure, as the serial driver handles it; and the resume rule
# ---------------------------------------------------------------------------------------------------------------

def _failure_keys(root: str) -> list:
    return sorted((r["kind"], r["config"], r["t"], r.get("exit_code"), r.get("during"))
                  for r in _failures(root))


def test_a_dead_cell_is_handled_as_the_serial_driver_handles_it(tmp_path):
    configs, fault = ["logreg", "sasrec"], "exit:sasrec:1042:43"
    roots = {}
    for label, processes in (("serial", None), ("parallel", 8)):
        root = _make_root(str(tmp_path / label))
        assert _run(root, processes, fault, configs) == 1, label
        roots[label] = root
    assert _failure_keys(roots["serial"]) == _failure_keys(roots["parallel"]) == [
        ("cell", "sasrec", 1042, 3, "r=43")]
    assert _tree(roots["serial"]) == _tree(roots["parallel"])
    assert sum(k.endswith("/meta.json") for k in _tree(roots["parallel"])) == 3
    # started again without the fault, each finishes the dead cell's run, and nothing else runs again
    for label, processes in (("serial", None), ("parallel", 8)):
        os.remove(os.path.join(roots[label], "events.jsonl"))
        assert _run(roots[label], processes, "", configs) == 0, label
        cells = _cells_of(SI.read_events(os.path.join(roots[label], "events.jsonl")))
        assert sorted(cells) == [("sasrec", 1042)], f"{label}: {sorted(cells)}"
    assert _tree(roots["serial"]) == _tree(roots["parallel"])
    assert sum(k.endswith("/meta.json") for k in _tree(roots["parallel"])) == 4


def test_resume_after_a_killed_parallel_run_finishes_correctly(runs, tmp_path):
    root = _make_root(str(tmp_path / "killed"))
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = _start(root, 8, **kw)
    t0 = time.time()
    while _meta_count(root) < 3 and proc.poll() is None and time.time() - t0 < 300:
        time.sleep(0.1)
    assert proc.poll() is None, "the matrix finished before it could be killed"
    done_before = _meta_count(root)
    assert 3 <= done_before < N_CELLS
    _kill_tree(proc)
    with open(os.path.join(root, "data", "replicates", "matrix.lock"), encoding="utf-8") as f:
        lock = json.load(f)
    assert lock.get("cell_pids"), f"the lock records no cell processes: {lock}"
    finished = {k for k in _tree(root) if k.endswith("/meta.json")}
    os.remove(os.path.join(root, "events.jsonl"))
    assert _run(root, 8) == 0
    assert _tree(root) == _tree(runs["serial_a"][0])
    cells = _cells_of(SI.read_events(os.path.join(root, "events.jsonl")))
    rerun = {f"replicates/{c}/t{t}/r{dict(((42, 42), (1042, 43)))[t]}/meta.json" for c, t in cells}
    assert not (rerun & finished), f"cells with results were run again: {sorted(rerun & finished)}"
    assert len(cells) == N_CELLS - len(finished)
    assert all(len(p) == 1 for p in cells.values())
    leftovers = [d for d, _, _ in os.walk(os.path.join(root, "data", "replicates")) if d.endswith(".tmp")]
    assert leftovers == []
