"""
The stand-in matrix cell for tests/test_parallel_matrix.py.

A cell process of the matrix (python -m src.simulation.replicate_matrix --cell ...) installs this module when
REPLICATE_MATRIX_STAND_IN names it (replicate_matrix._install_stand_in). install(M) replaces the arm with StandInArm,
which writes where a real arm writes and collides where a real arm collides, but trains
and simulates nothing:

  - its log store data/<config>/logs, its evaluation directory data/<config>/evaluation and its training directory
    data/<config>/training_logs, except that every TFN label shares data/tfn/training_logs
    (tfn_simulation.TRAINING_LOG_DIR); all relative to the working directory, as the real modules' paths are;
  - each directory it uses is claimed by a marker (data/_owners/<dir>.pid). A marker held by another live process
    is a collision: two cells in one working directory using one directory at once. The cell records it and raises,
    so the run fails and has no results;
  - its training writes one file seeded by (config, t), waits, and hashes the directory (as
    _Arm.training_fingerprint does); its run clears the store and writes N runners' logs and the evaluation files,
    seeded by (config, t, r), waits, and writes a race-day file to race_day_record.write's own default directory
    (where a real driver's goes). Every byte depends on (config, t, r) and on nothing else, so the results are the
    same in any process and any order unless two cells collide.

The real _write_run writes the results (meta.json with the real _code_sha256, the files, logs.tar.gz); _check_inputs
is replaced by one that hashes data/profiles in the working directory (so a cell whose working directory lacks the
matrix's profiles fails), and cell_check.check_run by one that requires the run's race-day file.

Every cell appends to the file STAND_IN_EVENTS names (absolute) one JSON line when it starts and one when it ends:
config, t, pid, working directory and time.time(). STAND_IN_SLEEP (seconds, default 1.5) is each wait.
"""

from __future__ import annotations

import atexit
import csv
import hashlib
import io
import json
import os
import sys
import time
import types
from typing import List

EVENTS_ENV = "STAND_IN_EVENTS"
SLEEP_ENV = "STAND_IN_SLEEP"
N_RUNNERS = 3
RUNNER_IDS = [f"R{i}" for i in range(N_RUNNERS)]


def _sleep() -> None:
    time.sleep(float(os.environ.get(SLEEP_ENV, "1.5")))


def _event(kind: str, **fields) -> None:
    path = os.environ.get(EVENTS_ENV)
    if not path:
        return
    line = (json.dumps({"kind": kind, "pid": os.getpid(), "cwd": os.path.normcase(os.getcwd()),
                        "time": time.time(), **fields}, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def _digest(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def _training_group(config: str, tfn_labels) -> str:
    return "tfn" if config in tfn_labels else config


class StandInArm:
    """The matrix's _Arm, standing in: the same attributes run_cell, _write_run and cell_check read."""

    M = None   # the matrix module install() was given

    def __init__(self, config, t, world="turnover", central_optimum_au_per_day=None, stores=None):
        from src.simulation import run_world
        M = StandInArm.M
        self.config, self.t = config, t
        self.world = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(
            run_world.DEFAULT_C if central_optimum_au_per_day is None else central_optimum_au_per_day)
        self.stores, self.member = stores, None
        group = _training_group(config, set(M.TFN_LABELS) | set(M.TFN_REPLICATES))
        self.training_dir = os.path.join("data", group, "training_logs")
        self._log_dir = os.path.join("data", config, "logs")
        self.eval_dir = os.path.join("data", config, "evaluation")
        self.simulation_ids = list(RUNNER_IDS)
        self.model, self.model_sha256, self.uq = None, _digest("model", config, t), False
        self.sim = types.SimpleNamespace(race_day_file=None, panel_file=None)

    @property
    def log_dir(self) -> str:
        return self._log_dir

    def _claim(self, directory: str) -> None:
        owners = os.path.join("data", "_owners")
        os.makedirs(owners, exist_ok=True)
        marker = os.path.join(owners, directory.replace(os.sep, "_").replace("/", "_") + ".pid")
        if os.path.exists(marker):
            with open(marker, encoding="utf-8") as f:
                held = int(f.read().strip() or 0)
            if held and held != os.getpid() and StandInArm.M._pid_alive(held):
                _event("collision", config=self.config, t=self.t, directory=directory, held_by=held)
                raise RuntimeError(f"collision: {directory} is in use by process {held}")
        with open(marker, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))

    def prepare(self) -> None:
        for d in (self.training_dir, self._log_dir, self.eval_dir):
            self._claim(d)
        os.makedirs(self.training_dir, exist_ok=True)
        for name in os.listdir(self.training_dir):
            os.remove(os.path.join(self.training_dir, name))
        with open(os.path.join(self.training_dir, "rows.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"config": self.config, "t": self.t, "rows": _digest("rows", self.config, self.t)}, f)
        _sleep()
        # The fingerprint is kept on the driver, as _Arm.prepare keeps it; run_cell records it as meta.json's
        # "training"
        self.sim._training_fingerprint = self.training_fingerprint()

    def training_fingerprint(self) -> dict:
        return {"model_sha256": self.model_sha256,
                "training_logs_sha256": StandInArm.M._dir_sha256(self.training_dir)}

    def clear(self) -> None:
        os.makedirs(self._log_dir, exist_ok=True)
        for name in os.listdir(self._log_dir):
            os.remove(os.path.join(self._log_dir, name))
        for name in StandInArm.M.EVAL_FILES:
            path = os.path.join(self.eval_dir, name)
            if os.path.exists(path):
                os.remove(path)

    def simulate(self, r: int, fault=None) -> None:
        M = StandInArm.M
        for i, runner in enumerate(RUNNER_IDS):
            entries = [{"log_id": f"{self.config}-{self.t}-{r}-{runner}-{k}",
                        "value": _digest("log", self.config, self.t, r, runner, k)[:12]}
                       for k in range(M.SIMULATION_WEEKS * M.DAYS_PER_WEEK)]
            with open(os.path.join(self._log_dir, f"{runner}.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(entries, f)
            if i == 0:
                if fault == "exit":
                    os._exit(3)
                _sleep()
        os.makedirs(self.eval_dir, exist_ok=True)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["runner_id", "week", "value"])
        for runner in RUNNER_IDS:
            for week in range(1, M.SIMULATION_WEEKS + 1):
                writer.writerow([runner, week, _digest("spss", self.config, self.t, r, runner, week)[:8]])
        with open(os.path.join(self.eval_dir, "spss_export.csv"), "w", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
        for name in M.EVAL_FILES[1:]:
            with open(os.path.join(self.eval_dir, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(_digest(name, self.config, self.t, r) + "\n")
        from src.simulation import race_day_record
        directory = race_day_record.write.__kwdefaults__["directory"]
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"standin_{self.config}_t{self.t}_r{r}.json")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"config": self.config, "t": self.t, "r": r,
                       "rows": _digest("race_day", self.config, self.t, r)}, f)
        self.sim.race_day_file = path


def _check_inputs(arm) -> dict:
    M = StandInArm.M
    cohort = {name: M._file_sha256(os.path.join(M.PROFILES_DIR, name)) for name in ("profiles.json", "profiles.csv")}
    return {"cohort": cohort,
            "split": {"sha256": _digest("split"), "training_runners": 0, "evaluation_runners": N_RUNNERS,
                      "evaluation_ids_sha256": _digest("ids", *RUNNER_IDS)},
            "sim_ids": list(arm.simulation_ids)}


def _check_run(arm, r, meta, directory, cell) -> None:
    path = getattr(arm.sim, "race_day_file", None)
    if not path or not os.path.isfile(path):
        raise RuntimeError(f"the stand-in run {arm.config} t={arm.t} r={r} wrote no race-day file")


def install(M) -> None:
    """Called in a cell process, with the matrix module that runs the cell (__main__ there)."""
    StandInArm.M = M
    M._Arm = StandInArm
    M._check_inputs = _check_inputs
    M.training_rows_by_shape = lambda arm: None
    M.cell_check.check_run = _check_run
    _event("start", argv=list(sys.argv[1:]))
    atexit.register(lambda: _event("end"))


def read_events(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
