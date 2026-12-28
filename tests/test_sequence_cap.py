"""
The cap on the sequence arms in the run plan: at most 2 processes run a sasrec or
transformer cell at any moment (the two together), the other slots taking lighter arms' cells; scheduling only.

S0  (control) The replicate matrix runs one cell process at a time (replicate_matrix.run_matrix), so it never runs
    more than one sequence-arm cell at once: a stand-in Popen counts the cell processes alive.
S1  The sweep dispatcher (settings_sweep._run_cells) on 8 processes, a stand-in matrix of many sequence cells:
    never more than 2 sequence-arm cells at once, more than 2 cells at once (lighter cells fill the other slots),
    every cell run exactly once.
S2  (control) The sweep's stop rule under the cap: the first void or failed cell in planned order is the one the
    sequential driver stops at, when a lighter cell started early comes back void before an earlier sequence cell
    has started.
S3  The tuning trial dispatcher (tuning_harness.run_trials) on 8 workers, a stand-in matrix of many sequence trials: never
    more than 2 sequence-arm trials at once, more than 2 at once, every trial started exactly once, exit codes in job
    order.
S4  (control; each cell its own fresh process) A sweep cell's outputs are byte-identical with and without the
    cap, through FreshProcessCellRunner on a short stand-in run.
S5  (control; each trial its own spawned process) A tuning trial's outputs are byte-identical with and without
    the cap, and in the capped run no more than 2 sequence-arm trials ran at once (their own recorded times).
"""
from __future__ import annotations

import importlib
import json
import os
import threading
import time

import pytest

from src.evaluation import estimand
from src.simulation import sequence_cap as cap
from src.simulation import settings_sweep as sw
from src.tuning import tuning_harness as H

STAND_IN = "tests.sequence_cap_stand_in"
SEQ = ("sasrec", "transformer")


def _stand_in():
    return importlib.import_module(STAND_IN)


def _many_sequence_cells():
    """40 planned cells, 25 of them a sequence arm's: blocks of sequence cells with lighter cells between and after."""
    sps = [tuple(p) for p in estimand.SEED_PAIRS]
    cells = []
    for member, (fixed, adaptive) in zip(("C300-turnover", "C350-turnover", "C400-turnover", "C350-monotone"),
                                         (("xgb-fixed", "sasrec"), ("logreg", "transformer"),
                                          ("transformer", "sasrec"), ("heuristic", "transformer"))):
        for arm in (fixed, adaptive):
            for sp in sps:
                cells.append((None, member, arm, sp))
    return cells


class Counted:
    """An in-process cell runner with a process count: records every call, the peak number of cells running and the
    peak number of sequence-arm cells running. Sequence cells take longer, as they do."""

    def __init__(self, processes, void=(), fail=(), unit=0.003):
        self.processes = processes
        self.void, self.fail, self.unit = set(void), set(fail), unit
        self.lock = threading.Lock()
        self.calls, self.active, self.active_seq, self.peak, self.peak_seq = [], 0, 0, 0, 0

    def run(self, settings, member, arm, seed_pair):
        heavy = arm in SEQ
        with self.lock:
            self.calls.append((member, arm, tuple(seed_pair)))
            self.active += 1
            self.active_seq += heavy
            self.peak = max(self.peak, self.active)
            self.peak_seq = max(self.peak_seq, self.active_seq)
        time.sleep(self.unit * (4 if heavy else 1))
        with self.lock:
            self.active -= 1
            self.active_seq -= heavy
        key = (member, arm, tuple(seed_pair))
        if key in self.void:
            return sw.CellOutcome(void=True, error="stand-in void")
        if key in self.fail:
            return sw.CellOutcome(failed=True, error="stand-in failure")
        return sw.CellOutcome(rows=[("r0", 1.0, 45.0)])


# ---------------------------------------------------------------------------------------------------- S0
def test_the_replicate_matrix_runs_one_cell_process_at_a_time(tmp_path, monkeypatch):
    from src.simulation import replicate_matrix as M
    alive, peak, started = [0], [0], []

    class FakePopen:
        _pid = 40000

        def __init__(self, cmd, **kw):
            FakePopen._pid += 1
            self.pid, self.returncode, self._polls = FakePopen._pid, None, 0
            started.append(cmd[cmd.index("--cell") + 1])
            alive[0] += 1
            peak[0] = max(peak[0], alive[0])

        def poll(self):
            self._polls += 1
            if self._polls >= 2 and self.returncode is None:
                self.returncode = 0
                alive[0] -= 1
            return self.returncode

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    configs = ["sasrec", "transformer", "sasrec", "xgb", "transformer"]
    M.run_matrix(configs, [42])
    assert started == configs                                      # every cell launched, in order
    assert peak[0] == 1                                            # one cell process at a time, so <= the cap


# ---------------------------------------------------------------------------------------------------- S1
def test_the_sweep_runs_at_most_two_sequence_cells_at_once():
    cells = _many_sequence_cells()
    assert sum(1 for c in cells if c[2] in SEQ) == 25
    runner = Counted(8)
    out = sw._run_cells(runner, cells, 8)
    assert runner.peak_seq <= cap.SEQUENCE_CAP == 2                 # the cap
    assert runner.peak > cap.SEQUENCE_CAP                           # lighter cells take the other slots
    assert sorted(out) == list(range(len(cells)))                   # every cell's outcome, by planned position
    assert sorted(runner.calls) == sorted((m, a, s) for _, m, a, s in cells)   # each cell run exactly once
    assert len(runner.calls) == len(set(runner.calls)) == len(cells)


# ---------------------------------------------------------------------------------------------------- S2
def test_the_sweeps_stop_rule_reads_the_sequential_drivers_cell_under_the_cap():
    cells = _many_sequence_cells()
    keys = [(m, a, s) for _, m, a, s in cells]
    # planned 0-4 xgb-fixed, 5-9 sasrec, 10-14 logreg, 15-19 transformer, ...: a failure at sasrec's fourth cell
    # (8) and a void at logreg's second (11), which starts while sasrec's cells wait for the cap and so comes back
    # first
    fail, void = {keys[8]}, {keys[11]}
    firsts = {}
    for n in (1, 8):
        runner = Counted(n, void=void, fail=fail, unit=0.01)
        out = sw._run_cells(runner, cells, n)
        firsts[n] = min(k for k, o in out.items() if o.void or o.failed)
        assert out[firsts[n]].failed                                 # failed, as the sequential driver reads it
        assert set(range(firsts[n] + 1)) <= set(out)                 # every cell before it ran
        if n == 1:
            assert sorted(out) == list(range(9))                     # the sequential driver stops there
        else:
            assert runner.peak_seq <= 2
    assert firsts[1] == firsts[8] == 8


# ---------------------------------------------------------------------------------------------------- S3
def test_tuning_runs_at_most_two_sequence_trials_at_once(monkeypatch):
    state = {"active": 0, "seq": 0, "peak": 0, "peak_seq": 0, "started": []}

    class FakeProcess:
        def __init__(self, target, args):
            self.job, self.exitcode = args[0], None
            self.ticks = 4 if self.job["arm"] in SEQ else 1

        def start(self):
            state["started"].append((self.job["arm"], self.job["draw"]))
            state["active"] += 1
            state["seq"] += self.job["arm"] in SEQ
            state["peak"] = max(state["peak"], state["active"])
            state["peak_seq"] = max(state["peak_seq"], state["seq"])

        def join(self, timeout=None):
            self.ticks -= 1
            if self.ticks <= 0 and self.exitcode is None:
                self.exitcode = 3 if self.job["draw"] == 5 else 0
                state["active"] -= 1
                state["seq"] -= self.job["arm"] in SEQ

    class FakeContext:
        Process = FakeProcess

    monkeypatch.setattr(H.multiprocessing, "get_context", lambda m: FakeContext())
    arms = ["sasrec"] * 6 + ["xgb", "logreg"] + ["transformer"] * 6 + ["two_tower", "TFN", "xgb-fixed"] + ["sasrec"] * 4
    jobs = [{"arm": a, "draw": d} for d, a in enumerate(arms, start=1)]
    codes = H.run_trials(jobs, workers=8)
    assert state["peak_seq"] <= cap.SEQUENCE_CAP == 2                # the cap
    assert state["peak"] > cap.SEQUENCE_CAP                          # lighter trials take the other slots
    assert sorted(state["started"]) == sorted((j["arm"], j["draw"]) for j in jobs)   # each started exactly once
    assert len(state["started"]) == len(jobs)
    assert codes == [3 if j["draw"] == 5 else 0 for j in jobs]       # exit codes in job order


# ---------------------------------------------------------------------------------------------------- S4
class Recording(sw.FreshProcessCellRunner):
    """FreshProcessCellRunner, keeping each cell's rows as JSON bytes."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.bytes_by_cell, self.lock = {}, threading.Lock()

    def run(self, settings, member, arm, seed_pair=None):
        o = super().run(settings, member, arm, seed_pair)
        with self.lock:
            self.bytes_by_cell[(member, arm, tuple(seed_pair))] = json.dumps(
                {"rows": o.rows, "void": o.void, "failed": o.failed, "error": o.error}).encode("utf-8")
        return o


def test_a_sweep_cells_outputs_are_byte_identical_with_and_without_the_cap(test_cohort, monkeypatch):
    pairs = [sw.HeldPair("C300-turnover", "xgb-fixed", "sasrec"), sw.HeldPair("C400-turnover", "transformer", "TFN")]
    seed_pairs = ((42, 42), (1042, 43), (2042, 44))
    runs = {}
    for label, c in (("capped", 2), ("uncapped", 6)):
        monkeypatch.setattr(cap, "SEQUENCE_CAP", c)
        runner = Recording(f"{STAND_IN}:rows_by_seed", payload={"hold_s": 0.3}, processes=6)
        rec = sw.DrawRecord(index=0, values={"SKIP_RATE": 0.02})
        sw._run_point(rec, "turnover", {"SKIP_RATE": 0.02}, pairs, runner, test_cohort[:40], seed_pairs)
        assert rec.status == "run", rec.reason
        runs[label] = (runner.bytes_by_cell, rec.delta, rec.alpha)
    assert len(runs["capped"][0]) == 12
    assert runs["capped"][0] == runs["uncapped"][0]                    # every cell's bytes
    assert runs["capped"][1:] == runs["uncapped"][1:]                  # and the point's Delta and alpha


# ---------------------------------------------------------------------------------------------------- S5
def test_a_tuning_trials_outputs_are_byte_identical_with_and_without_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "_trial_child", _stand_in().trial_child)
    arms = ["sasrec", "transformer", "xgb", "sasrec", "transformer", "logreg"]
    outs = {}
    for label, c in (("capped", 2), ("uncapped", 6)):
        monkeypatch.setattr(cap, "SEQUENCE_CAP", c)
        root = tmp_path / label
        jobs = [{"arm": a, "member": "C350-turnover", "draw": d, "seed": 42, "hold_s": 1.0,
                 "out_dir": str(root / a / f"d{d}")} for d, a in enumerate(arms, start=1)]
        assert H.run_trials(jobs, workers=6) == [0] * len(jobs)
        outs[label] = {(j["arm"], j["draw"]): open(os.path.join(j["out_dir"], "out.bin"), "rb").read() for j in jobs}
        times = []
        for j in jobs:
            pid, t0, t1 = open(os.path.join(j["out_dir"], "times.txt"), encoding="utf-8").read().split()
            times.append((j["arm"] in SEQ, float(t0), float(t1)))
        seq_overlap = max(sum(1 for h, a, b in times if h and a <= t < b) for h, t, _ in times if h)
        if label == "capped":
            assert seq_overlap <= 2                                     # the cap, by the trials' own times
    assert outs["capped"] == outs["uncapped"]                           # every trial's bytes
