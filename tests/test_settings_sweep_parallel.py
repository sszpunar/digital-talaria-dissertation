"""
The sweep's parallelism (src/simulation/settings_sweep.py).

P1  A draw's cells run together, on at most the runner's process count: more than one cell at once when the runner
    has more than one process, never more than it has, and every cell of a draw ends before any cell of the next draw
    starts.
P2  The process count is bounded by the matrix's (MATRIX_PROCESSES, 8): a runner offering 0, more than 8, or a
    non-integer is refused before any cell runs; FreshProcessCellRunner refuses more than 8 and defaults to 8.
P3  The result does not depend on the process count: the sweep and the side runs give the same report at
    1, 3 and 8 processes, with a void draw and a failed draw among them, when the cells finish out of their planned
    order.
P4  The whole-point rule is kept: once a cell of a draw is void (or failed), no cell of that draw not yet started is
    started, every cell started finishes, the draw is reported as the sequential driver reports it, and the next
    draw runs.
P5  The fresh-process rule is kept: through the driver at 3 processes, each cell runs in its own fresh process
    (distinct process ids, none the parent's), with the draw's settings installed in each, and more than one at once.
P6  The interface keeps its signatures.
P7  A shared working directory is refused when a draw's cells run together (FreshProcessCellRunner's workdir with
    more than one process): cells started at once would write into the same directory.
"""
from __future__ import annotations

import inspect
import os
import threading
import time

import pytest

from src.evaluation import estimand
from src.simulation import settings_override as so
from src.simulation import settings_sweep as sw

TARGET = "tests.settings_sweep_target:rows_from_settings"


class Timed:
    """An in-process cell runner with a process count: each cell sleeps a little (longer for earlier seed pairs, so
    cells finish out of their planned order) and records its start and end, its draw (the slope it was handed) and
    its key. Deterministic outcomes: a void or a failure at the cells named."""

    def __init__(self, processes, void=(), fail=(), unit=0.004):
        self.processes = processes
        self.void, self.fail, self.unit = set(void), set(fail), unit
        self.lock = threading.Lock()
        self.events = []                      # (start, end, slope or convention, member, arm, seed pair)
        self.active = 0
        self.peak = 0

    def run(self, settings, member, arm, seed_pair):
        o = dict(settings.overrides)
        point = o.get(sw.SLOPE, o.get(sw.K_CONVENTION))
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        t0 = time.perf_counter()
        rank = [tuple(sp) for sp in estimand.SEED_PAIRS].index(tuple(seed_pair))
        time.sleep(self.unit * (len(estimand.SEED_PAIRS) - rank))
        t1 = time.perf_counter()
        with self.lock:
            self.active -= 1
            self.events.append((t0, t1, point, member, arm, tuple(seed_pair)))
        key = (point, member, arm, tuple(seed_pair))
        if key in self.void:
            return sw.CellOutcome(void=True, error="EconomyFactorNotPositiveError (stand-in)")
        if key in self.fail:
            return sw.CellOutcome(failed=True, error="RuntimeError (stand-in)")
        perf = 0.97 + (0.01 if arm == "A" else 0.0) + 0.1 * float(o.get(sw.SLOPE, 0.0))
        return sw.CellOutcome(rows=[(f"r{i}", perf + 0.001 * i, 45.0 + i) for i in range(3)])


PAIRS = [sw.HeldPair("C300-turnover", "F", "A"), sw.HeldPair("C400-turnover", "F", "A")]


def _runs(fd):
    return [f for f in fd if f.removed is None]


def _slope(f):
    return dict(f.overrides)[sw.SLOPE]


def _by_point(events):
    out = {}
    for e in events:
        out.setdefault(e[2], []).append(e)
    return out


# ---------------------------------------------------------------------------------------------------- P1
def test_a_draws_cells_run_together_on_at_most_the_process_count(test_cohort):
    runner = Timed(3)
    sw.run_filed_world_sweep("turnover", PAIRS, runner, drift_cohort=test_cohort[:40])
    runs = _runs(sw.filed_draws("turnover"))
    assert len(runner.events) == len(runs) * 2 * 2 * len(estimand.SEED_PAIRS)
    assert runner.peak == 3                                       # more than one at once, never more than 3
    by = _by_point(runner.events)
    order = [_slope(f) for f in runs]
    for a, b in zip(order, order[1:]):
        assert max(e[1] for e in by[a]) <= min(e[0] for e in by[b])   # draw a's cells all end before b's start


# ---------------------------------------------------------------------------------------------------- P2
def test_the_process_count_is_bounded_by_the_matrixs(test_cohort):
    assert sw.MATRIX_PROCESSES == 8
    for bad in (0, 9, 2.5, True, "3"):
        runner = Timed(bad)
        with pytest.raises(ValueError, match="MATRIX_PROCESSES|1 to 8"):
            sw.run_filed_world_sweep("turnover", PAIRS, runner, drift_cohort=test_cohort[:40])
        assert runner.events == []                                 # refused before any cell runs
    with pytest.raises(ValueError, match="1 to 8"):
        sw.FreshProcessCellRunner(TARGET, processes=9)
    with pytest.raises(ValueError, match="1 to 8"):
        sw.FreshProcessCellRunner(TARGET, processes=0)
    assert sw.FreshProcessCellRunner(TARGET).processes == sw.MATRIX_PROCESSES
    assert sw.cell_processes(object()) == 1                       # a runner with no count runs one cell at a time


# ---------------------------------------------------------------------------------------------------- P3
def test_the_result_does_not_depend_on_the_process_count(test_cohort):
    runs = _runs(sw.filed_draws("turnover"))
    sp = [tuple(p) for p in estimand.SEED_PAIRS]
    # draw runs[1]: a failure at the first planned cell and a void at the second, which finishes first when they run
    # together (planned order decides: failed, as the sequential driver reads it); draw runs[3]: a void late in the
    # planned order
    void = {(_slope(runs[1]), "C300-turnover", "F", sp[1]), (_slope(runs[3]), "C400-turnover", "A", sp[2])}
    fail = {(_slope(runs[1]), "C300-turnover", "F", sp[0])}
    reports, peaks = {}, {}
    for n in (1, 3, 8):
        runner = Timed(n, void=void, fail=fail)
        reports[n] = sw.run_filed_world_sweep("turnover", PAIRS, runner, drift_cohort=test_cohort[:40])
        peaks[n] = runner.peak
    assert reports[1] == reports[3] == reports[8]
    assert peaks[1] == 1 and peaks[3] == 3 and peaks[8] > 3
    st = {d["index"]: d for d in reports[1]["draws"]}
    assert st[runs[1].index]["status"] == "failed" and st[runs[3].index]["status"] == "void"
    assert reports[1]["failed"] == [runs[1].index] and reports[1]["void"] == [runs[3].index]
    # the side runs, the same
    side = {}
    for n in (1, 3):
        runner = Timed(n, void={("trailing_7d", "C300-turnover", "A", sp[3])})
        side[n] = sw.run_k_convention_side_runs("turnover", PAIRS, runner, drift_cohort=test_cohort[:40])
        assert runner.peak == n
    assert side[1] == side[3]
    assert [c["status"] for c in side[1]["conventions"]] == ["run", "void", "run"]


# ---------------------------------------------------------------------------------------------------- P4
def test_the_whole_point_rule_is_kept(test_cohort):
    runs = _runs(sw.filed_draws("turnover"))
    sp = [tuple(p) for p in estimand.SEED_PAIRS]
    target = runs[0]
    void = {(_slope(target), "C300-turnover", "F", sp[1])}          # the draw's second planned cell
    runner = Timed(3, void=void, unit=0.02)
    rep = sw.run_filed_world_sweep("turnover", PAIRS, runner, drift_cohort=test_cohort[:40])
    assert runner.peak == 3
    by = _by_point(runner.events)
    cells = by[_slope(target)]
    planned = [(m, a, s) for m in ("C300-turnover", "C400-turnover") for a in ("F", "A") for s in sp]
    started = [(e[3], e[4], e[5]) for e in sorted(cells, key=lambda e: e[0])]
    assert sorted(started, key=planned.index) == planned[:len(started)]      # a prefix of the planned order
    assert 2 <= len(started) <= 2 + 3 and len(started) < len(planned)       # none started after the void came in
    d = next(x for x in rep["draws"] if x["index"] == target.index)
    assert d["status"] == "void" and d["delta"] == {} and "every plan-maker" in d["reason"]
    assert "('C300-turnover', 'F', (1042, 43))" in d["reason"]
    nxt = by[_slope(runs[1])]
    assert max(e[1] for e in cells) <= min(e[0] for e in nxt)               # started cells finish first
    assert len(nxt) == 2 * 2 * len(sp)                                       # and the next draw runs whole
    assert [x["status"] for x in rep["draws"] if x["index"] != target.index and x["status"] != "removed"] == \
        ["run"] * (len(runs) - 1)


# ---------------------------------------------------------------------------------------------------- P5
def test_each_cell_is_its_own_fresh_process_through_the_driver(tmp_path, test_cohort):
    rec = sw.DrawRecord(index=0, values={"SKIP_RATE": 0.02})
    runner = sw.FreshProcessCellRunner(TARGET, payload={"pid_dir": str(tmp_path), "hold_s": 1.0}, processes=3)
    sw._run_point(rec, "turnover", {"SKIP_RATE": 0.02}, [sw.HeldPair("C300-turnover", "F", "A")], runner,
                  test_cohort[:40], ((42, 42), (1042, 43), (2042, 44)))
    assert rec.status == "run", rec.reason
    files = sorted(os.listdir(tmp_path))
    assert len(files) == 6
    seen = []
    for name in files:
        pid, skip, t0, t1 = (tmp_path / name).read_text(encoding="utf-8").split()
        assert float(skip) == 0.02                                 # the draw's settings installed in the child
        seen.append((int(pid), float(t0), float(t1)))
    pids = {p for p, _, _ in seen}
    assert len(pids) == 6 and os.getpid() not in pids             # one fresh process per cell
    overlap = max(sum(1 for _, a, b in seen if a <= t < b) for _, t, _ in seen)
    assert 1 < overlap <= 3                                        # together, on at most 3


# ---------------------------------------------------------------------------------------------------- P7
def test_a_shared_working_directory_is_refused_when_cells_run_together(tmp_path):
    for n in (2, 3, sw.MATRIX_PROCESSES):
        with pytest.raises(ValueError, match="shared working directory"):
            sw.FreshProcessCellRunner(TARGET, workdir=str(tmp_path), processes=n)
    with pytest.raises(ValueError, match="shared working directory"):
        sw.FreshProcessCellRunner(TARGET, workdir=str(tmp_path))      # the default, MATRIX_PROCESSES
    assert sw.FreshProcessCellRunner(TARGET, workdir=str(tmp_path), processes=1).workdir == str(tmp_path)
    assert sw.FreshProcessCellRunner(TARGET, processes=3).workdir is None   # each cell its own temporary directory


# ---------------------------------------------------------------------------------------------------- P6
def test_the_interface_wired_keeps_its_signatures():
    sig = {f: list(inspect.signature(getattr(sw, f)).parameters) for f in
           ("filed_draws", "subsample_ids", "run_filed_world_sweep", "run_k_convention_side_runs")}
    assert sig == {"filed_draws": ["world"], "subsample_ids": ["evaluation_ids"],
                   "run_filed_world_sweep": ["world", "pairs", "runner", "drift_cohort"],
                   "run_k_convention_side_runs": ["world", "pairs", "runner", "drift_cohort"]}
    assert list(inspect.signature(sw.FreshProcessCellRunner.run).parameters) == ["self", "settings", "member", "arm",
                                                                                 "seed_pair"]
    assert so.active() is None
