"""
settings_sweep.py
-----------------
Digital Talaria - the settings sweep driver. Its settings are installed by the one override mechanism,
src/simulation/settings_override.py.

What it does:
  - M = 48 draws per world by Latin hypercube, uniform between each dimension's declared endpoints (draw_world,
    latin_hypercube: McKay's form, one point per stratum of width 1/M in each dimension, the stratum order a random
    permutation and the place in the stratum uniform);
  - at each draw the drift table is re-derived under the draw's overrides, and every
    cell runs in a fresh process with the draw installed (FreshProcessCellRunner);
  - the arms are F and A as selected at the member level, held fixed (HeldPair): nothing here selects;
  - per draw and member, Delta = P-bar_F - P-bar_A (s/mi) and alpha = P-bar_F / P-bar_A, each
    P-bar the mean over the cell's runners of the race-day pace estimand.race_day_pace gives, at the filed floor;
  - reported as the range across the draws, a screening sensitivity range, not a 95% interval, with the end most
    favorable to a positive result named (the maximum: Delta > 0 and alpha > 1 mean the adaptive best is faster),
    the reading rule, and partial rank correlations;
  - the whole-point rule: a draw at which any cell, training or run, raises
    EconomyFactorNotPositiveError is reported infeasible at run time for every plan-maker, and no value is read
    from it;
  - the removal log: a draw a removal test removes is never run, and is logged with its reason. A draw exactly at a
    published removed grid point is removed.

The draws:
  - 13 dimensions, in DIMENSION_ORDER; C is not drawn, each draw runs at each member's own C; the overrun size's pair
    and the fade convention are drawn as a stratified index into their declared tuples (IndexDimension);
  - a draw is removed by bound (a) at its own (slope, rho), bound (c) where its overrun size is (1.0, 1.0), dropped and
    logged, not replaced (removed_by_bound);
  - the draw seed and the subsample's seed were drawn once by secrets.randbelow(2**32) and are filed here
    with the draws and the removal log (DRAW_SEED, SUBSAMPLE_SEED, FILED_UNIT_DRAWS, FILED_DRAWS, FILED_REMOVED);
    the same draws serve each world;
  - each cell runs all five declared seed pairs, one fresh process per (draw, member, arm, seed pair), F and A only;
    P-bar is the mean over the pairs and the runners;
  - f is not a drawn dimension, and is disclosed as not varied;
    a partial rank correlation that is undefined is reported "undefined" with n and d.
What is not specified raises SpecificationGap or is an argument.

The interface the matrix's wiring reads is filed_draws(world), subsample_ids(evaluation_ids) and
run_filed_world_sweep(world, pairs, runner): the filed values and nothing else (tests/test_settings_draws.py).
The declared side runs run_k_convention_side_runs(world, pairs, runner) hold each member's F and A, at
the three declared K conventions (VOLUME_ECONOMY_K_CONVENTION, set through the same mechanism and never drawn), with the
same cells and the five seed pairs (tests/test_settings_draws.py, K1 to K3).
The side runs for f (STRENGTH_AEROBIC_FRACTION) are full matrices (replicate_matrix).

The driver runs a draw's cells together, on at most MATRIX_PROCESSES
(8, the matrix's count) at once, each still in its own fresh process (_run_cells; cell_processes reads the runner's
`processes`, FreshProcessCellRunner's default 8); a draw's cells all finish before the next draw's start, no cell is
started once one of its draw's cells is void or failed, and the result is the sequential driver's
(tests/test_settings_sweep_parallel.py, P1 to P6).

A cell runs in a fresh process, src/simulation/settings_sweep_cell.py, which FreshProcessCellRunner starts. That
module imports its target by name at run time, so log_provenance.source_closure cannot follow it and reads its closure
as None; this module imports nothing dynamically, so its own closure, and that of whatever imports it, is resolvable.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from src.simulation import settings_override as so
from src.simulation.settings_override import Settings, SpecificationGap

M_PER_WORLD = 48
C_DIMENSION = "C"                                  # the central optimum: a construction parameter, not an override
SLOPE, RHO = "VOLUME_ECONOMY_SLOPE", "VOLUME_ECONOMY_HISTORY_RATIO"

# The removed grid points of bound (a), on the grid re-derived on the frozen generator.
REMOVED_GRID_POINTS: Tuple[Tuple[float, float], ...] = (
    (0.0070485, 2.66725), (0.0070485, 3.223), (0.009398, 2.1115), (0.009398, 2.66725), (0.009398, 3.223))

# The 13 dimensions. C is not drawn. Two are stratified indices into a declared tuple.
DIMENSION_ORDER: Tuple[str, ...] = (
    "FATIGUE_EXECUTION_GAIN", "NON_RUNNING_SESSION_MIN", "SKIP_RATE", "MAKEUP_RATE", "OVERRUN_RATE", "OVERRUN_SIZE",
    "VOLUME_ECONOMY_SLOPE", "TAPER_BADWEEK_FACTOR", "VOLUME_ECONOMY_FADE_CONVENTION", "HERITAGE_GAIN_SCALE",
    "VOLUME_ECONOMY_HISTORY_RATIO", "RPE_DRIFT_PER_HOUR", "HERITAGE_GAIN_FLOOR_ML")
OVERRUN_SIZE = "OVERRUN_SIZE"
INDEX_KINDS = ("pair", "category")
SUBSAMPLE_SIZE = 300
STUDY_EVALUATION_SIZE = 2952                        # the study cohort's evaluation runners
BOUND_COHORT_SIZE = 3000                            # the filed region's population: build_profiles

RANGE_KIND = "a screening sensitivity range across the draws (minimum, maximum), not a 95% interval"
SCREENING_NOTE = ("M = 48 supports screening, not Sobol' indices: a variance-based design needs N(k+2) runs, "
                  "several hundred here")
READING_RULE = ("No negative claim is read off slope 0. Any claim stated from the range is stated against its end "
                "most favourable to a positive result, never against a midpoint: the maximum of Delta and of alpha "
                "(Delta > 0 and alpha > 1 mean the adaptive best is faster).")
PRCC_UNDEFINED = "undefined: {n} values against {d} dimensions (a partial rank correlation needs more values than " \
                 "dimensions; reported so, with n and d)"

CELL_TIMEOUT_S: Optional[float] = None

# The sweep's cells run on at most the matrix's process count: 8 processes, the machine's 8 physical cores.
MATRIX_PROCESSES = 8


# ---------------------------------------------------------------------------
# Dimensions and draws
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Dimension:
    """A drawn dimension: a name the mechanism sets (or C) and its declared endpoints."""
    name: str
    low: float
    high: float

    def __post_init__(self) -> None:
        if self.name != C_DIMENSION and self.name not in so.REGISTRY:
            raise KeyError(f"{self.name!r} is neither C nor a constant the mechanism sets")
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high):
            raise ValueError(f"{self.name}: endpoints must be finite with low < high, not ({self.low}, {self.high})")

    @classmethod
    def declared(cls, name: str) -> "Union[Dimension, IndexDimension]":
        """The dimension between its declared sweep's endpoints. C's are CENTRAL_OPTIMUM_AU_PER_DAY_SWEEP's. A
        pair or a category is a stratified index into its declared tuple: an IndexDimension."""
        if name == C_DIMENSION:
            from src.simulation import ground_truth_physiology as gt
            values = [float(v) for v in gt.CENTRAL_OPTIMUM_AU_PER_DAY_SWEEP]
            return cls(name, min(values), max(values))
        if name in so.REGISTRY and so.REGISTRY[name].kind in INDEX_KINDS:
            return IndexDimension.declared(name)
        low, high = so.endpoints(name)
        return cls(name, low, high)

    def value(self, u: float) -> float:
        """The point at unit coordinate u: low + (high - low) x u."""
        return float(self.low + (self.high - self.low) * u)


@dataclass(frozen=True)
class IndexDimension:
    """A drawn dimension whose declared values are a tuple, not two numeric endpoints (the overrun size's pairs, the
    fade convention): drawn as a stratified index into the tuple, tuple[floor(u x K)]."""
    name: str
    options: Tuple[object, ...]

    def __post_init__(self) -> None:
        if self.name not in so.REGISTRY or so.REGISTRY[self.name].kind not in INDEX_KINDS:
            raise KeyError(f"{self.name!r} is not a pair or category constant the mechanism sets")
        if len(self.options) < 2 or len(set(self.options)) != len(self.options):
            raise ValueError(f"{self.name}: at least two distinct declared settings, not {self.options!r}")

    @classmethod
    def declared(cls, name: str) -> "IndexDimension":
        c = so.REGISTRY[name]
        options = tuple(tuple(float(x) for x in v) if c.kind == "pair" else str(v)
                        for v in getattr(so._module(c.module), c.sweep))
        return cls(name, options)

    def index(self, u: float) -> int:
        """floor(u x K), clipped to K - 1 (u < 1 always; the clip is a guard)."""
        return min(int(math.floor(u * len(self.options))), len(self.options) - 1)

    def value(self, u: float):
        return self.options[self.index(u)]


AnyDimension = Union[Dimension, IndexDimension]


def unit_hypercube(d: int, m: int, seed: int) -> np.ndarray:
    """McKay's Latin hypercube on the unit cube, m points by d dimensions: in dimension j, rng.permutation(m) then
    rng.random(m) from numpy's default_rng(seed), coordinate (perm[i] + r[i]) / m. Reproducible from (d, m, seed)."""
    if m < 1:
        raise ValueError("m must be at least 1")
    rng = np.random.default_rng(seed)
    u = np.empty((m, d))
    for j in range(d):
        perm = rng.permutation(m)
        u[:, j] = (perm + rng.random(m)) / m
    return u


def latin_hypercube(dimensions: Sequence[AnyDimension], m: int, seed: int) -> List[Dict[str, object]]:
    """m points, McKay's Latin hypercube over the dimensions (unit_hypercube, the dimensions in the order given): a
    uniform dimension's point at low + (high - low) x u, an index dimension's at tuple[floor(u x K)].
    Reproducible from (dimensions, m, seed)."""
    names = [d.name for d in dimensions]
    if len(set(names)) != len(names):
        raise ValueError(f"a dimension is named twice: {names}")
    u = unit_hypercube(len(dimensions), m, seed)
    return [{d.name: d.value(float(u[i, j])) for j, d in enumerate(dimensions)} for i in range(m)]


def draw_world(dimensions: Sequence[AnyDimension], seed: int) -> List[Dict[str, object]]:
    """A world's M_PER_WORLD draws."""
    return latin_hypercube(dimensions, M_PER_WORLD, seed)


def declared_dimensions() -> List[AnyDimension]:
    """The 13 dimensions in DIMENSION_ORDER, each with its declared endpoints or tuple."""
    return [Dimension.declared(n) for n in DIMENSION_ORDER]


def numeric(name: str, value) -> float:
    """A drawn value as a number, for ranks: a uniform dimension's value; an index dimension's index."""
    if name != C_DIMENSION and name in so.REGISTRY and so.REGISTRY[name].kind in INDEX_KINDS:
        return float(IndexDimension.declared(name).options.index(_normal(name, value)))
    return float(value)


def _normal(name: str, value):
    """A drawn value in the mechanism's own form (a pair a tuple of floats, a category a str, else a float)."""
    if name == C_DIMENSION:
        return float(value)
    return so._check_value(name, value)


# ---------------------------------------------------------------------------
# The removal test
# ---------------------------------------------------------------------------

def bound_profiles() -> list:
    """The filed region's population: profile_generator.build_profiles(3000). Profiles only; nothing is simulated."""
    from src.data_gen import profile_generator as pg
    return pg.build_profiles(BOUND_COHORT_SIZE)


def bound_reach(slope: float, rho: float, overrun_size, profiles: Sequence) -> Tuple[str, int, float]:
    """(bound, runners whose economy factor <= 0 is reachable, the largest volume gain) at (slope, rho): bound (a), the
    cap as prescribed fully executed, or bound (c) where the overrun size is (1.0, 1.0), OVERRUN_MAX_MULTIPLE x the cap. Runner i's largest gain is
    s x m(h_i, rho) x (K_i - B_i) x KM_PER_MILE; reachable once it is >= 1."""
    from src.data_gen import plan_catalog as pc
    from src.simulation import adherence_model as am
    from src.simulation import ground_truth_physiology as gt
    size = tuple(float(x) for x in overrun_size)
    bound, multiple = ("c", float(am.OVERRUN_MAX_MULTIPLE)) if size == (1.0, 1.0) else ("a", 1.0)
    gains = [float(slope) * gt.volume_economy_history_multiplier(p.training_age_years, float(rho))
             * (multiple * pc.max_weekly_volume(p.weekly_mileage_baseline_mi) - p.weekly_mileage_baseline_mi)
             * gt.KM_PER_MILE for p in profiles]
    return bound, sum(g >= 1.0 for g in gains), (max(gains) if gains else 0.0)


def removed_by_bound(draw: Mapping[str, object], profiles: Optional[Sequence] = None) -> Optional[str]:
    """A draw is removed when bound (a) at its own (slope, rho), bound (c) where its overrun size is
    (1.0, 1.0), lets any runner of the population reach an economy factor <= 0. The reason, or None."""
    from src.simulation import adherence_model as am
    from src.simulation import ground_truth_physiology as gt
    slope = float(draw.get(SLOPE, gt.VOLUME_ECONOMY_SLOPE))
    rho = float(draw.get(RHO, gt.VOLUME_ECONOMY_HISTORY_RATIO))
    size = draw.get(OVERRUN_SIZE, am.OVERRUN_SIZE)
    bound, n, largest = bound_reach(slope, rho, size, bound_profiles() if profiles is None else profiles)
    if n == 0:
        return None
    return (f"bound ({bound}) at (slope, rho) = ({slope!r}, {rho!r}), overrun size {tuple(size)!r}: {n} runner(s) "
            f"can reach an economy factor <= 0, the largest volume gain {largest:.6f}")


def removed_at_published_point(draw: Mapping[str, float]) -> Optional[str]:
    """The published removal: a draw whose (slope, rho) is a removed grid point exactly. How a draw between grid
    points is tested is not specified; a caller passes that test beside this one."""
    if SLOPE in draw and RHO in draw and (float(draw[SLOPE]), float(draw[RHO])) in REMOVED_GRID_POINTS:
        return (f"(slope, rho) = ({draw[SLOPE]}, {draw[RHO]}) is a grid point removed before any sweep "
                "(bound (a))")
    return None


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HeldPair:
    """F and A as selected for one member: held fixed across the draws."""
    member: str
    fixed: str
    adaptive: str


@dataclass
class CellOutcome:
    """One arm's cell at one draw: per-runner rows (runner_id, race-day performance, VDOT0), or why there are none."""
    rows: Optional[List[Tuple[str, float, float]]] = None
    void: bool = False            # EconomyFactorNotPositiveError, in training or in the run
    failed: bool = False          # any other error: no value read, the draw reported as failed
    error: str = ""


SeedPair = Tuple[int, int]


class CellRunner(Protocol):
    def run(self, settings: Settings, member: str, arm: str, seed_pair: SeedPair) -> CellOutcome: ...


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _check_processes(n) -> int:
    """n if it is an integer from 1 to MATRIX_PROCESSES, else ValueError."""
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MATRIX_PROCESSES:
        raise ValueError(f"a sweep's cells run on 1 to {MATRIX_PROCESSES} processes at once (MATRIX_PROCESSES, the "
                         f"matrix's count), not {n!r}")
    return n


def cell_processes(runner: object) -> int:
    """How many of a draw's cells the driver runs at once with this runner: its `processes`, or 1
    if it has none; refused unless 1 to MATRIX_PROCESSES."""
    return _check_processes(getattr(runner, "processes", 1))


def _run_cells(runner: "CellRunner", cells: Sequence[Tuple[Settings, str, str, SeedPair]], processes: int
               ) -> Dict[int, "CellOutcome"]:
    """One draw's cells, together: started in their planned order (but see the sequence cap below), at most
    `processes` at once, each by runner.run (FreshProcessCellRunner: its own fresh process). Once a cell comes
    back void or failed, no cell planned after it is started (the stop rule below); every cell started finishes before this returns, so a
    draw's cells never overlap the next draw's. Returns each finished cell's outcome by its planned position.
    processes == 1 is the sequential driver.

    At most sequence_cap.SEQUENCE_CAP of the running cells are a sasrec or transformer cell
    (src/simulation/sequence_cap.py); while that many run, the next lighter cell in planned order takes the free
    slot (sequence_cap.first_startable), so cells may start out of planned order. The stop rule is kept in what it
    reads: once a cell at planned position j comes back void or failed, no cell planned after the lowest such j is
    started, and every cell planned before it is still started, so the first void or failed cell in planned order
    is the one the sequential driver stops at, whatever the process count or the cap (tests/test_sequence_cap.py,
    S1 and S2). With no sequence cell, or the cap never reached, cells start in planned order."""
    import queue
    import threading

    from src.simulation import sequence_cap
    outcomes: Dict[int, CellOutcome] = {}
    if processes == 1:
        for k, c in enumerate(cells):
            outcomes[k] = runner.run(*c)
            if outcomes[k].void or outcomes[k].failed:
                break
        return outcomes
    done: "queue.Queue" = queue.Queue()

    def work(k: int, cell: Tuple[Settings, str, str, SeedPair]) -> None:
        try:
            done.put((k, runner.run(*cell), None))
        except BaseException as exc:                                  # re-raised in the driver's thread
            done.put((k, None, exc))

    def arm_of(k: int) -> str:
        return cells[k][2]

    unstarted = list(range(len(cells)))       # planned positions not yet started, in planned order
    running, sequence_running, error = 0, 0, None
    stop_at: Optional[int] = None             # the lowest planned position that came back void or failed
    while True:
        while error is None and running < processes:
            k = sequence_cap.first_startable(unstarted, arm_of, sequence_running, before=stop_at)
            if k is None:
                break
            unstarted.remove(k)
            threading.Thread(target=work, args=(k, cells[k]), daemon=True).start()
            running += 1
            sequence_running += sequence_cap.is_sequence_arm(arm_of(k))
        if running == 0:
            break
        k, o, exc = done.get()
        running -= 1
        sequence_running -= sequence_cap.is_sequence_arm(arm_of(k))
        if exc is not None:
            error = error or exc
            continue
        outcomes[k] = o
        if o.void or o.failed:
            stop_at = k if stop_at is None else min(stop_at, k)
    if error is not None:
        raise error
    return outcomes


class FreshProcessCellRunner:
    """Runs each cell in a fresh process with the draw's settings installed from the environment (the first
    pretrain in a process differs). target is "module:function"; the function is called as
    function(settings, member, arm, payload) in the child, after the settings are installed, and returns the rows.
    One process per (draw, member, arm, seed pair): the cell's seed pair reaches the target as
    payload["seed_pair"], [training seed, replicate seed], so the target's signature is unchanged.

    processes: how many of a draw's cells the driver may run at once, each still in its own fresh
    process; 1 to MATRIX_PROCESSES, MATRIX_PROCESSES by default (cell_processes). A shared working directory
    (workdir) is refused with processes above 1: cells started together would write into the same directory (the
    matrix's cell target writes its sweep stores into its working directory); without workdir each cell runs in its
    own temporary directory."""

    def __init__(self, target: str, payload: Optional[dict] = None, workdir: Optional[str] = None,
                 python: Optional[str] = None, timeout: Optional[float] = CELL_TIMEOUT_S,
                 processes: int = MATRIX_PROCESSES) -> None:
        if ":" not in target:
            raise ValueError("target must be 'module:function'")
        self.target, self.payload, self.workdir = target, dict(payload or {}), workdir
        self.python, self.timeout = python or sys.executable, timeout
        self.processes = _check_processes(processes)
        if workdir is not None and self.processes > 1:
            raise ValueError("a shared working directory (workdir) is refused when a draw's cells run together "
                             f"(processes {self.processes}): cells started at once would write into the same "
                             "directory; give processes=1, or no workdir (each cell its own temporary directory)")

    def run(self, settings: Settings, member: str, arm: str, seed_pair: Optional[SeedPair] = None) -> CellOutcome:
        payload = dict(self.payload)
        if seed_pair is not None:
            if "seed_pair" in payload:
                raise ValueError("the payload may not carry its own seed_pair: the driver sets it per cell")
            payload["seed_pair"] = [int(seed_pair[0]), int(seed_pair[1])]
        with tempfile.TemporaryDirectory(prefix="sweep_cell_") as tmp:
            request, result = os.path.join(tmp, "request.json"), os.path.join(tmp, "result.json")
            with open(request, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"target": self.target, "member": member, "arm": arm, "payload": payload}, f)
            env = dict(os.environ)
            env.update(so.to_environment(settings))
            env["PYTHONPATH"] = _repo_root() + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run([self.python, "-X", "utf8", "-B", "-m", "src.simulation.settings_sweep_cell",
                                   request, result], cwd=self.workdir or tmp, env=env, capture_output=True,
                                  text=True, timeout=self.timeout)
            if not os.path.exists(result):
                return CellOutcome(failed=True, error=f"exit {proc.returncode}: {proc.stderr[-4000:]}")
            with open(result, encoding="utf-8") as f:
                r = json.load(f)
        rows = None if r.get("rows") is None else [(str(a), float(b), float(c)) for a, b, c in r["rows"]]
        return CellOutcome(rows=rows, void=bool(r.get("void")), failed=bool(r.get("failed")), error=r.get("error", ""))


# ---------------------------------------------------------------------------
# The quantity, the range and the partial rank correlations
# ---------------------------------------------------------------------------

def class_mean_pace(rows: Sequence[Tuple[str, float, float]]) -> float:
    """P-bar over the cell's runners: the mean of estimand.race_day_pace(performance, VDOT0) at the filed floor."""
    from src.evaluation import estimand
    if not rows:
        raise ValueError("no runners")
    return float(np.mean([estimand.race_day_pace(perf, vdot0) for _, perf, vdot0 in rows]))


def delta_alpha(fixed_rows: Sequence[Tuple[str, float, float]], adaptive_rows: Sequence[Tuple[str, float, float]]
                ) -> Tuple[float, float]:
    """(Delta, alpha) = (P-bar_F - P-bar_A, P-bar_F / P-bar_A) over the same runners (paired; refused otherwise)."""
    ids_f, ids_a = sorted(r[0] for r in fixed_rows), sorted(r[0] for r in adaptive_rows)
    if ids_f != ids_a or len(set(ids_f)) != len(ids_f):
        raise ValueError("F's and A's cells must hold the same runners, each once (paired)")
    pf, pa = class_mean_pace(fixed_rows), class_mean_pace(adaptive_rows)
    return pf - pa, pf / pa


def delta_alpha_pairs(fixed: Mapping[SeedPair, Sequence[Tuple[str, float, float]]],
                      adaptive: Mapping[SeedPair, Sequence[Tuple[str, float, float]]]) -> Tuple[float, float]:
    """(Delta, alpha) over the seed pairs (P-bar is the mean over the runners and the seed
    pairs of race-day pace): paired, the same seed pairs for F and A and, at each, the same runners, each once."""
    if set(fixed) != set(adaptive) or not fixed:
        raise ValueError("F's and A's cells must run the same seed pairs (paired)")
    f_rows: List[Tuple[str, float, float]] = []
    a_rows: List[Tuple[str, float, float]] = []
    first: Optional[List[str]] = None
    for sp in sorted(fixed):
        ids_f, ids_a = sorted(r[0] for r in fixed[sp]), sorted(r[0] for r in adaptive[sp])
        if ids_f != ids_a or len(set(ids_f)) != len(ids_f):
            raise ValueError(f"at seed pair {sp}, F's and A's cells must hold the same runners, each once (paired)")
        if first is not None and ids_f != first:
            raise ValueError("every seed pair's cells must hold the same runners (the one subsample)")
        first = ids_f
        f_rows += [(f"{sp}:{r[0]}", r[1], r[2]) for r in fixed[sp]]
        a_rows += [(f"{sp}:{r[0]}", r[1], r[2]) for r in adaptive[sp]]
    pf, pa = class_mean_pace(f_rows), class_mean_pace(a_rows)
    return pf - pa, pf / pa


def _ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x, method="average")


def partial_rank_correlations(draws: Sequence[Mapping[str, float]], values: Sequence[float],
                              names: Sequence[str]) -> Tuple[Dict[str, Optional[float]], Optional[str]]:
    """Each dimension's partial rank correlation with the values: ranks (ties averaged), then the correlation of the
    residuals of x_j's ranks and of the values' ranks, each regressed (least squares, with an intercept) on the
    other dimensions' ranks. Undefined, every one None with the reason, unless there are more values than
    dimensions."""
    n, d = len(values), len(names)
    if n <= d:
        return {k: None for k in names}, PRCC_UNDEFINED.format(n=n, d=d)
    R = np.column_stack([_ranks(np.array([numeric(k, dr[k]) for dr in draws])) for k in names])
    ry = _ranks(np.array(values, dtype=float))
    out: Dict[str, Optional[float]] = {}
    for j, k in enumerate(names):
        others = np.column_stack([np.ones(n)] + [R[:, i] for i in range(d) if i != j])
        bx, *_ = np.linalg.lstsq(others, R[:, j], rcond=None)
        by, *_ = np.linalg.lstsq(others, ry, rcond=None)
        ex, ey = R[:, j] - others @ bx, ry - others @ by
        den = math.sqrt(float(ex @ ex) * float(ey @ ey))
        out[k] = None if den == 0.0 else float(ex @ ey) / den
    return out, None


# ---------------------------------------------------------------------------
# One world's sweep
# ---------------------------------------------------------------------------

@dataclass
class DrawRecord:
    index: int
    values: Dict[str, object]
    status: str = "pending"        # "removed", "void", "failed" or "run"
    reason: str = ""
    delta: Dict[str, float] = field(default_factory=dict)
    alpha: Dict[str, float] = field(default_factory=dict)


def _bound_test(profiles_holder: list) -> Callable[[Mapping[str, object]], Optional[str]]:
    """removed_by_bound over the filed population, built once, at the first draw that reaches it."""
    def test(draw: Mapping[str, object]) -> Optional[str]:
        if not profiles_holder:
            profiles_holder.append(bound_profiles())
        return removed_by_bound(draw, profiles_holder[0])
    return test


def run_world_sweep(world: str, draws: Sequence[Mapping[str, object]], pairs: Sequence[HeldPair],
                    runner: CellRunner, *, base: Optional[Mapping[str, so.Value]] = None,
                    removal_tests: Optional[Sequence[Callable[[Mapping[str, object]], Optional[str]]]] = None,
                    drift_cohort: Optional[list] = None, seed: Optional[int] = None,
                    dimensions: Optional[Sequence[AnyDimension]] = None,
                    seed_pairs: Optional[Sequence[SeedPair]] = None) -> dict:
    """One world's sweep: each draw removed (never run, logged), or run cell by cell (F and A per member, at each
    seed pair, each in the runner's process) under the draw's settings with the drift table re-derived, voided whole
    on the economy guard, or read into Delta and alpha. Returns the report (report_world).

    removal_tests default to the published grid points and the bound (removed_by_bound); seed_pairs to
    the five declared pairs. C is not drawn."""
    from src.evaluation import estimand
    world = so.Settings(world=world).world
    if len(draws) != M_PER_WORLD:
        raise ValueError(f"a world's sweep has M = {M_PER_WORLD} draws, not {len(draws)}")
    names = list(draws[0].keys())
    if any(list(dr.keys()) != names for dr in draws):
        raise ValueError("every draw must name the same dimensions, in the same order")
    if C_DIMENSION in names:
        raise SpecificationGap("C is not drawn: each draw runs at each member's own C")
    for n in names:
        if so.REGISTRY[n].kind in INDEX_KINDS:
            options = IndexDimension.declared(n).options
            bad = [dr[n] for dr in draws if _normal(n, dr[n]) not in options]
            if bad:
                raise ValueError(f"{n} is drawn as an index into its declared tuple {options}, "
                                 f"not {bad[0]!r}")
    for p in pairs:
        if estimand.member_world_and_c(p.member)[0] != world:
            raise ValueError(f"member {p.member} is not of the {world} world")
    seed_pairs = tuple(tuple(int(x) for x in sp) for sp in (estimand.SEED_PAIRS if seed_pairs is None else seed_pairs))
    if not seed_pairs or len(set(seed_pairs)) != len(seed_pairs):
        raise ValueError(f"the seed pairs must be distinct and at least one, not {seed_pairs}")
    if removal_tests is None:
        removal_tests = (removed_at_published_point, _bound_test([]))
    base = dict(base or {})
    if set(base) & set(names):
        raise ValueError(f"a constant is both fixed and drawn: {sorted(set(base) & set(names))}")
    cell_processes(runner)                       # refused before any cell runs
    records: List[DrawRecord] = []
    for i, draw in enumerate(draws):
        rec = DrawRecord(index=i, values={k: _normal(k, v) for k, v in draw.items()})
        records.append(rec)
        reasons = [r for r in (t(draw) for t in removal_tests) if r]
        if reasons:
            rec.status, rec.reason = "removed", "; ".join(reasons)
            continue
        _run_point(rec, world, {**base, **rec.values}, pairs, runner, drift_cohort, seed_pairs)
    return report_world(world, records, pairs, names, seed=seed, dimensions=dimensions, seed_pairs=seed_pairs)


def _run_point(rec: "DrawRecord", world: str, overrides: Mapping[str, so.Value], pairs: Sequence[HeldPair],
               runner: CellRunner, drift_cohort: Optional[list], seed_pairs: Sequence[SeedPair]) -> None:
    """One point's cells (F and A per member, at each seed pair, each in the runner's process) under `overrides` with
    the drift table re-derived; the point voided whole on the economy guard or failed on any failed cell,
    else Delta and alpha per member into `rec`.

    The point's cells are handed to _run_cells together, in the order the sequential driver runs
    them (member, arm, seed pair), on cell_processes(runner) at once; the point's status is read from the first void
    or failed cell in that order, which is the cell the sequential driver stops at, so the result does not depend
    on the process count."""
    from src.evaluation import estimand
    processes = cell_processes(runner)
    settings = Settings.of(world, overrides=overrides).with_drift_table(drift_cohort)
    planned: List[Tuple[str, str, SeedPair]] = []
    cells: List[Tuple[Settings, str, str, SeedPair]] = []
    for p in pairs:
        member_settings = replace(settings, central_optimum_au_per_day=estimand.member_world_and_c(p.member)[1])
        for arm in (p.fixed, p.adaptive):
            for sp in seed_pairs:
                planned.append((p.member, arm, sp))
                cells.append((member_settings, p.member, arm, sp))
    by_position = _run_cells(runner, cells, processes)
    outcomes: Dict[Tuple[str, str, SeedPair], CellOutcome] = {planned[k]: o for k, o in by_position.items()}
    first = next((k for k in sorted(by_position) if by_position[k].void or by_position[k].failed), None)
    if first is not None and by_position[first].void:
        rec.status = "void"
        rec.reason = (f"EconomyFactorNotPositiveError at {planned[first]}: infeasible at run time for every "
                      f"plan-maker; no value read\n{by_position[first].error}")
        return
    if first is not None:
        rec.status = "failed"
        rec.reason = f"the cell {planned[first]} failed; no value read\n{by_position[first].error}"
        return
    rec.status = "run"
    for p in pairs:
        rec.delta[p.member], rec.alpha[p.member] = delta_alpha_pairs(
            {sp: outcomes[(p.member, p.fixed, sp)].rows for sp in seed_pairs},
            {sp: outcomes[(p.member, p.adaptive, sp)].rows for sp in seed_pairs})


def _describe(d: AnyDimension) -> list:
    return [d.name, d.low, d.high] if isinstance(d, Dimension) else [d.name, [list(o) if isinstance(o, tuple) else o
                                                                              for o in d.options]]


def report_world(world: str, records: Sequence[DrawRecord], pairs: Sequence[HeldPair], names: Sequence[str], *,
                 seed: Optional[int] = None, dimensions: Optional[Sequence[AnyDimension]] = None,
                 seed_pairs: Optional[Sequence[SeedPair]] = None) -> dict:
    """The world's report: every draw with its status, and per member the range of Delta and of alpha across the
    draws that ran, the end most favorable to a positive result, and the partial rank correlations."""
    run = [r for r in records if r.status == "run"]
    members = {}
    for p in pairs:
        deltas = [r.delta[p.member] for r in run]
        alphas = [r.alpha[p.member] for r in run]
        prcc, why = partial_rank_correlations([r.values for r in run], deltas, list(names))
        members[p.member] = {
            "fixed": p.fixed, "adaptive": p.adaptive, "n_values": len(deltas),
            "delta_range": [min(deltas), max(deltas)] if deltas else None,
            "alpha_range": [min(alphas), max(alphas)] if alphas else None,
            "favourable_end": {"delta": max(deltas), "alpha": max(alphas)} if deltas else None,
            "partial_rank_correlations_delta": prcc,
            "partial_rank_correlations_undefined": why,
        }
    return {
        "world": world, "m": len(records), "seed": seed, "dimension_names": list(names),
        "dimensions": None if dimensions is None else [_describe(d) for d in dimensions],
        "seed_pairs": None if seed_pairs is None else [list(sp) for sp in seed_pairs],
        "draws": [{"index": r.index, "values": {k: list(v) if isinstance(v, tuple) else v for k, v in r.values.items()},
                   "status": r.status, "reason": r.reason,
                   "delta": r.delta, "alpha": r.alpha} for r in records],
        "removed": [r.index for r in records if r.status == "removed"],
        "void": [r.index for r in records if r.status == "void"],
        "failed": [r.index for r in records if r.status == "failed"],
        "members": members,
        "range_kind": RANGE_KIND, "screening_note": SCREENING_NOTE, "reading_rule": READING_RULE,
    }


# ---------------------------------------------------------------------------
# The filed draws and the interface the matrix's wiring reads
# ---------------------------------------------------------------------------
# Drawn once, the method stated before the draw. Nothing below is drawn again: the code reads these values only.
DRAW_SEED: Optional[int] = 2794368538                # the hypercube's seed
SUBSAMPLE_SEED: Optional[int] = 722861977            # the 300-runner subsample's seed
# The 48 points on the unit cube, one row per draw, DIMENSION_ORDER's columns (unit_hypercube(13, 48, DRAW_SEED)).
FILED_UNIT_DRAWS: Tuple[Tuple[float, ...], ...] = (
    (0.7650249146877045, 0.11254021436375099, 0.9522624158316918, 0.8357953649347379, 0.8405205616889302, 0.28656609865445504, 0.322369413021757, 0.44310890868688263, 0.9876893306437194, 0.8516273956680601, 0.43134599814257407, 0.8329343890665365, 0.04636906840619531),
    (0.14672529792324707, 0.6983013401555597, 0.7863290351668474, 0.92964133047368, 0.9118263609123859, 0.09323863370027652, 0.4342465878666422, 0.0972871341832846, 0.3725387857633367, 0.014153369168302968, 0.8188740407046687, 0.6336148745396372, 0.25522884589782896),
    (0.16821240863151476, 0.924111936265749, 0.5799882935950789, 0.058223758620863576, 0.7711305622606662, 0.12025983222303567, 0.7160142458383089, 0.9834074316597334, 0.1545964175120423, 0.8951155476141525, 0.5499680297445996, 0.24783075291166165, 0.723025285523225),
    (0.7414988416051113, 0.4996682435062114, 0.06833438020701582, 0.9113586184159708, 0.3734680787252997, 0.7991750313386543, 0.12124213658184559, 0.2347608978977468, 0.14317396275622277, 0.24681079315967844, 0.056931291931576346, 0.15114153822528806, 0.09493641576012224),
    (0.9413201574053383, 0.47708912040077855, 0.6834321366151349, 0.203779576719622, 0.4111819019633238, 0.9123404003750815, 0.7669184166960566, 0.6246664914602005, 0.17281571935457898, 0.8220580625706901, 0.000750196070293363, 0.9709560976082753, 0.9548939751429906),
    (0.838651512924363, 0.8392735583075549, 0.7352203251261535, 0.8739821319469026, 0.6808675956687785, 0.04199122391245968, 0.8233451745237037, 0.48952348020940223, 0.5793095075997278, 0.9541106961425495, 0.2096233500834788, 0.9919169672491925, 0.06467069695816888),
    (0.6311743426280015, 0.08163727050529511, 0.5321922860779192, 0.722674552368574, 0.47914536912925115, 0.32749780556200736, 0.49546628573957013, 0.22270736369180769, 0.5156194233567326, 0.06017349618992249, 0.32249924120872475, 0.8986323109984484, 0.5889741294074773),
    (0.6719734000787855, 0.5944187238262427, 0.49617520975563684, 0.10555629395736581, 0.2710512818030586, 0.2961007191774951, 0.6946155039194065, 0.1119273985027482, 0.2764090613756002, 0.14370249299867457, 0.15573164575507883, 0.38756515895432025, 0.4429776181727105),
    (0.5508185819356252, 0.42996190505719745, 0.7238587399927571, 0.27896034668911535, 0.6558831054252044, 0.1575659318131039, 0.2367766469561389, 0.9749333558867211, 0.018298026667703516, 0.3938152780674726, 0.23417124099901732, 0.2731106064890566, 0.1672062151791653),
    (0.8149414353780898, 0.4008264315987519, 0.8102346317402443, 0.3472437678310905, 0.004294946115061528, 0.7760619635501408, 0.12902427812213021, 0.9278301926340341, 0.9609194527579913, 0.5693047067355242, 0.17168495533903727, 0.795318261082404, 0.18785445524400413),
    (0.1290330187014773, 0.04637692578394089, 0.5172323565376821, 0.4178121057549827, 0.49063641152794113, 0.4206361876143501, 0.5992482951337074, 0.5982508160726467, 0.48016856895398186, 0.9065259560734313, 0.48564842418138815, 0.7517268483770255, 0.35530749150516794),
    (0.24651467761383125, 0.222316665695691, 0.3927195005975017, 0.40680475868955046, 0.12806816843160948, 0.8640077616265526, 0.6656688517297321, 0.7627057554249749, 0.8948452038824888, 0.11754344132927504, 0.6206302617548962, 0.8525144759297197, 0.028035678858388775),
    (0.05773319345143771, 0.9054130032418803, 0.32350007819480703, 0.9612219965931778, 0.8064157614787759, 0.7689299280823874, 0.21600888478169974, 0.5282177208476279, 0.7431814998760484, 0.6839856981540856, 0.5645697374259718, 0.19669652107555222, 0.5415279314704485),
    (0.5734025908436283, 0.9778474322513012, 0.920427216413071, 0.22113882220673717, 0.6363356369265446, 0.13926051396972, 0.9860233482033499, 0.5675444028691684, 0.03704648344684947, 0.5263980898412984, 0.8715078111786502, 0.14465600214847563, 0.613000616441422),
    (0.9102350653705464, 0.9864308961675015, 0.352670175991938, 0.505790812916674, 0.7093594419447388, 0.06582821422619661, 0.6420768992459486, 0.8333542500921957, 0.9564350027741382, 0.437108868836177, 0.1346212942121829, 0.21512334801837127, 0.7740059982394634),
    (0.8733162869384065, 0.890968081080608, 0.39828403318982675, 0.49392263228352623, 0.43335396356696204, 0.5834379737302756, 0.3443819726334865, 0.1813969694199321, 0.24763455862094388, 0.34481041516477023, 0.7441796799273779, 0.31194073958283364, 0.22192055482692405),
    (0.5005111063849851, 0.12713164060056234, 0.618941657544782, 0.9885524752185296, 0.7639589278253686, 0.04142707654144842, 0.27301162328441436, 0.3196817015543501, 0.7595536139732973, 0.6223102104940829, 0.7853725634585506, 0.7216883666793522, 0.37982269154895393),
    (0.4483897048211865, 0.316881877076678, 0.35874471916556255, 0.6095722444504155, 0.6161403797259427, 0.2156571569165294, 0.07573750072204964, 0.6836649633828076, 0.32250315021083453, 0.9714896404365195, 0.029948529791705914, 0.9259953469170129, 0.41445067127298324),
    (0.9755203954992692, 0.5253435193423451, 0.017458588131324036, 0.5698293527425604, 0.7462203405801583, 0.7400203649145612, 0.2588302426445216, 0.13450517550620317, 0.26323892679137845, 0.20904036350571706, 0.38332598703296483, 0.07544380363062646, 0.6807220625782991),
    (0.3275838832391029, 0.10147969287049825, 0.5612562469056463, 0.825514537769186, 0.9795697582595883, 0.8370204387154933, 0.7935504083591086, 0.25427456564265144, 0.8539902434608422, 0.17954568404950322, 0.8032965615834935, 0.039210931981558006, 0.9284868671748853),
    (0.39301281903494384, 0.7959133154052282, 0.8797690552462819, 0.46377649178476804, 0.5627031249459955, 0.47694013437063804, 0.9228928870744659, 0.3482691350327214, 0.701687820641383, 0.4733072911621112, 0.8961649588381229, 0.9527955655771687, 0.32327570499083),
    (0.7220392825435921, 0.0066395311852333536, 0.847778191365055, 0.16436256755997702, 0.20201091711568997, 0.006817827704300876, 0.16718576395427884, 0.5532513571650632, 0.4466378913773612, 0.9984376550065375, 0.6460495433136753, 0.16696948683331592, 0.310580590706881),
    (0.42692343355662526, 0.20376080367048474, 0.14220200781664402, 0.6754321906817706, 0.07613627489549239, 0.5255779929652669, 0.8664062670414155, 0.04730964358895012, 0.2107103978315077, 0.5148574309291497, 0.9630560258600879, 0.061696462943346686, 0.10811073946877599),
    (0.6231579968117463, 0.6799342047770396, 0.7691368681482033, 0.1781655137878342, 0.15436778592800887, 0.6213582268073854, 0.476466377050007, 0.14798254258748927, 0.047915706246728064, 0.8627559400714682, 0.5023755858952603, 0.5634211926456816, 0.16013664666598404),
    (0.8853914924289673, 0.29404205136502287, 0.11586344012172677, 0.7894167462110073, 0.3936766827261042, 0.39883071002649356, 0.8405382457094649, 0.025440586493888362, 0.6156665052282632, 0.936791646320866, 0.19864816510592762, 0.6773117548396268, 0.8477163659206256),
    (0.5869649507296336, 0.24057026360945025, 0.22012857757340784, 0.7436404958005065, 0.9663951807546405, 0.9465041334573662, 0.363642183122786, 0.2785634692385099, 0.5451012659107493, 0.26244215428394807, 0.6279240796922579, 0.5080600369456812, 0.3336127818720657),
    (0.5243029308148188, 0.4384948248799574, 0.1993655023908516, 0.26297726943943306, 0.8615398969325655, 0.5558432550755471, 0.8755031085862889, 0.8989797190872474, 0.6838361345356793, 0.7610429949647716, 0.9200314690653987, 0.6607589134402408, 0.7522674687959511),
    (0.9202922886881795, 0.5823982209174169, 0.24212241954836267, 0.23773001582953177, 0.21631777216256376, 0.9707280479110713, 0.9665465228631444, 0.7053232941460185, 0.35155981584891455, 0.7935608045082673, 0.41075014694772344, 0.8836717804040822, 0.23953517684689338),
    (0.8074130716358074, 0.6513953172656642, 0.2913278894060506, 0.13367977771449746, 0.5128275992937007, 0.20781366023037184, 0.7832218769278909, 0.8892565292419164, 0.8149371346703492, 0.366652820694237, 0.8766201244881126, 0.35088568052097063, 0.8060277230462388),
    (0.4709528359624417, 0.8318836558424345, 0.8632017081807458, 0.5548114637637719, 0.8811580165725337, 0.9373927282332479, 0.5347843879096369, 0.4630867346954349, 0.10107736743452667, 0.4919409249265851, 0.8374462779980641, 0.12475716818145911, 0.5112487888573468),
    (0.3108309745264957, 0.9466989176400177, 0.8276067351850275, 0.3222616523413297, 0.3364441776084954, 0.24583716014790946, 0.9481426199925543, 0.9458702108041251, 0.9018292876761064, 0.190568279881937, 0.29025024525618487, 0.3150343327840393, 0.9786989541243324),
    (0.36808470436810997, 0.545210131156446, 0.9044613247052161, 0.29573498558340344, 0.02523980473849295, 0.6726139862128222, 0.06217470161679297, 0.0813476596608253, 0.8047830651113369, 0.3972604416522992, 0.4396909656974462, 0.5428300847997186, 0.7339570275031657),
    (0.25086197539299204, 0.2876647649567013, 0.17711632990571916, 0.01277292618430576, 0.5334035670514355, 0.7161138098936329, 0.5011839440016839, 0.8615162351816905, 0.5217709250158487, 0.2789385010160285, 0.7655436371642134, 0.43904679019896037, 0.5735134596600459),
    (0.11455489060195319, 0.5130832327150673, 0.14883389790690107, 0.5984994276413623, 0.11548514347708687, 0.39185870437553794, 0.7410958528825656, 0.38146290030870106, 0.6344080387127767, 0.7298421105606866, 0.6902612199265693, 0.0987526433431974, 0.897656340041704),
    (0.0017947853776650753, 0.17730615521594847, 0.30544299136404895, 0.039650929579002334, 0.17427490846895843, 0.6974206320746988, 0.40038473062891633, 0.782927488130661, 0.11340360458292602, 0.0629450370655645, 0.5290985287598117, 0.7362218958018825, 0.8850959683822354),
    (0.6584359691843743, 0.7802080867443323, 0.039896260784759635, 0.7666593381749413, 0.3321040295157873, 0.9929267998321505, 0.5737777739339253, 0.42354775308881293, 0.41262263632223095, 0.44329689152701235, 0.9981420090333578, 0.6952729408100436, 0.47057783551091514),
    (0.03035120731121037, 0.38506561984015364, 0.9591267385285006, 0.5313496384511024, 0.9541691346537403, 0.45222768950554787, 0.902285317140981, 0.6582322035933051, 0.647464135191137, 0.7131396485236485, 0.10350869703478309, 0.4674276531144184, 0.6256163325195901),
    (0.6991336292120228, 0.6043738624050649, 0.05902113781423065, 0.691733455725248, 0.2504310895542364, 0.17629764039271803, 0.09844508724899592, 0.7186256163741168, 0.4290445684642097, 0.602194677652183, 0.6799665542136074, 0.3674179967248791, 0.6597364447301178),
    (0.2875705228083885, 0.7452390389207629, 0.4491448911995028, 0.634682501871103, 0.058105182781650895, 0.4911043840656763, 0.20472203069504888, 0.35935869731456865, 0.29246045600808707, 0.08572271943088348, 0.31081155801973764, 0.40240465189721525, 0.8612847611997044),
    (0.19469834535756977, 0.7514347604905183, 0.10063212071609184, 0.06496240643889525, 0.45046054866594304, 0.6592826446503163, 0.38126965975872285, 0.6356123492304712, 0.5966072511589168, 0.6365060129622895, 0.10926798423443897, 0.5880595842218229, 0.418562182240868),
    (0.0788105061436696, 0.6331302566581481, 0.6653052605294515, 0.6519329222200213, 0.5570262854282414, 0.8217045239684478, 0.5609081548158746, 0.19852727398281755, 0.7167033655086853, 0.55016469471932, 0.5875861048004262, 0.2565073700102538, 0.01551796332151631),
    (0.49340465135058964, 0.7174212209520054, 0.6453675089870267, 0.37517666132609157, 0.5967793176195281, 0.2589519416049601, 0.1638706933568929, 0.8003191650338212, 0.9235066223617037, 0.787148525713933, 0.36183265706604556, 0.015044502955067348, 0.8262284996465721),
    (0.3365621043945288, 0.027026408180875566, 0.42684363529282193, 0.4415164144031391, 0.9328647709532277, 0.6259581973816156, 0.6184392439880531, 0.0052543645494046555, 0.20668224435541896, 0.6523806766666855, 0.9434922563313489, 0.5271692861379144, 0.9994481756234762),
    (0.41315231290906484, 0.3426389009024839, 0.979933079972303, 0.09184819257368985, 0.7056254929755846, 0.363166252705742, 0.01880940364495726, 0.7295557958086376, 0.06302423594302102, 0.031208539995842888, 0.7251722174498342, 0.43581661708233727, 0.547567783408742),
    (0.7783449015494464, 0.3637709776821058, 0.254014458423805, 0.3552968314158325, 0.0887296140949105, 0.504973010278224, 0.6742967263160683, 0.8159941817159018, 0.38957386973493074, 0.30388770026547257, 0.46791470620428544, 0.7884798198447202, 0.27216195410618343),
    (0.09615410709360865, 0.15162692051905655, 0.5887697077903775, 0.9467116706205725, 0.23368896260551095, 0.878981449871922, 0.021077058093707652, 0.4135363664012574, 0.4661375140648001, 0.32925939597603465, 0.2502957760790821, 0.6178659528873539, 0.6954289818995584),
    (0.20933576548894048, 0.2569171558623497, 0.6876816790439215, 0.8103799541157115, 0.3104322410153089, 0.3372517657286887, 0.30319925803017317, 0.3029837567900251, 0.7865195879945824, 0.6928541314873247, 0.3426387008507093, 0.48495233221459766, 0.13750637880051686),
    (0.9989918601817261, 0.8630986319344537, 0.46651279751695274, 0.8910909403773507, 0.8172772601276841, 0.5827634888060829, 0.4485485141799955, 0.5060495535107598, 0.8542677462222793, 0.1595394718466315, 0.0742012904181095, 0.8632785772766455, 0.49984622106921006),
)
# The same points on the declared endpoints and tuples (latin_hypercube(declared_dimensions(), 48, DRAW_SEED)).
FILED_DRAWS: Tuple[Tuple[object, ...], ...] = (
    (0.8237686860157784, 33.37620643091253, 0.019045248316633838, 0.41789768246736897, 0.08405205616889302, (0.1, 0.5), 0.0030296277435784722, 0.44310890868688263, 'trailing_window', 0.8887205467510451, 1.9588821538709422, 2.207395814306361, 54.63690684061953),
    (0.3600439734424353, 50.94904020466679, 0.015726580703336948, 0.46482066523684, 0.0911826360912386, (0.1, 0.5), 0.004081049432770704, 0.0972871341832846, 'tau_fitness_d', 0.26061502687622723, 2.820356992486478, 1.7389949551681474, 75.5228845897829),
    (0.37615930647363605, 57.72335808797247, 0.011599765871901577, 0.029111879310431788, 0.07711305622606662, (0.1, 0.5), 0.006729101882388427, 0.9834074316597334, 'tau_fitness_d', 0.9213366607106144, 2.2225789301222445, 0.8324022693424049, 122.3025285523225),
    (0.8061241312038334, 44.990047305186344, 0.0013666876041403164, 0.4556793092079854, 0.03734680787252997, (1.0, 1.0), 0.0011394335995961848, 0.2347608978977468, 'tau_fitness_d', 0.4351080948697588, 1.1265582619638943, 0.6051826148294269, 59.49364157601222),
    (0.9559901180540037, 44.31267361202336, 0.0136686427323027, 0.101889788359811, 0.04111819019633239, (1.0, 1.0), 0.007207499280109541, 0.6246664914602005, 'tau_fitness_d', 0.8665435469280176, 1.0016676858642621, 2.531746829379447, 145.48939751429907),
    (0.8789886346932723, 55.178206749226646, 0.014704406502523071, 0.4369910659734513, 0.06808675956687786, (0.1, 0.5), 0.007737797950173767, 0.48952348020940223, 'trailing_window', 0.9655830221069122, 1.4659927072355734, 2.5810048730356026, 56.46706969581689),
    (0.7233807569710011, 32.44911811515885, 0.010643845721558385, 0.361337276184287, 0.04791453691292512, (0.1, 0.5), 0.00465639215338048, 0.22270736369180769, 'trailing_window', 0.2951301221424419, 1.716915813206995, 2.361785930846354, 108.89741294074773),
    (0.7539800500590891, 47.83256171478728, 0.009923504195112736, 0.052778146978682904, 0.02710512818030586, (0.1, 0.5), 0.006527996505834583, 0.1119273985027482, 'tau_fitness_d', 0.3577768697490059, 1.3461914485135402, 1.1607781235426526, 94.29776181727104),
    (0.6631139364517189, 42.89885715171592, 0.014477174799855141, 0.13948017334455767, 0.06558831054252044, (0.1, 0.5), 0.0022252269280937935, 0.9749333558867211, 'tau_fitness_d', 0.5453614585506044, 1.5205626687408156, 0.891809925249283, 66.72062151791653),
    (0.8612060765335674, 42.02479294796256, 0.01620469263480489, 0.17362188391554526, 0.00042949461150615283, (1.0, 1.0), 0.0012125701657917797, 0.9278301926340341, 'trailing_window', 0.6769785300516432, 1.3816556557186799, 2.1189979135436494, 68.78544552440042),
    (0.34677476402610796, 31.39130777351823, 0.01034464713075364, 0.20890605287749134, 0.049063641152794116, (0.1, 0.5), 0.005631735477666582, 0.5982508160726467, 'tau_fitness_d', 0.9298944670550735, 2.0795964469552257, 2.01655809368601, 85.5307491505168),
    (0.43488600821037343, 36.66949997087073, 0.007854390011950034, 0.20340237934477523, 0.01280681684316095, (1.0, 1.0), 0.006255955868556023, 0.7627057554249749, 'trailing_window', 0.33815758099695625, 2.3796610718811344, 2.2534090184348416, 52.80356788583888),
    (0.2932998950885783, 57.162390097256406, 0.006470001563896141, 0.4806109982965889, 0.08064157614787759, (1.0, 1.0), 0.002030051499178414, 0.5282177208476279, 'trailing_window', 0.7629892736155642, 2.2550385262979353, 0.7122368245275477, 104.15279314704486),
    (0.6800519431327212, 59.33542296753903, 0.01840854432826142, 0.11056941110336858, 0.06363356369265447, (0.1, 0.5), 0.009266647426415083, 0.5675444028691684, 'tau_fitness_d', 0.6447985673809739, 2.937361864250139, 0.5899416050489177, 111.3000616441422),
    (0.9326762990279098, 59.592926885025044, 0.00705340351983876, 0.252895406458337, 0.07093594419447388, (0.1, 0.5), 0.006034238699113425, 0.8333542500921957, 'trailing_window', 0.5778316516271327, 1.2992631370336825, 0.7555398678431725, 127.40059982394634),
    (0.9049872152038049, 56.72904243241824, 0.007965680663796534, 0.24696131614176312, 0.043335396356696206, (1.0, 1.0), 0.003236501778809506, 0.1813969694199321, 'tau_fitness_d', 0.5086078113735777, 2.654311428478561, 0.9830607380196591, 72.19205548269241),
    (0.6253833297887388, 33.81394921801687, 0.01237883315089564, 0.4942762376092648, 0.07639589278253686, (0.1, 0.5), 0.0025657632356269264, 0.3196817015543501, 'trailing_window', 0.7167326578705622, 2.7458832085683578, 1.9459676616964778, 87.98226915489539),
    (0.58629227861589, 39.50645631230034, 0.007174894383311251, 0.30478612222520773, 0.06161403797259427, (0.1, 0.5), 0.0007117810317858225, 0.6836649633828076, 'tau_fitness_d', 0.9786172303273897, 1.0665755817269622, 2.4260890652549802, 91.44506712729833),
    (0.9816402966244518, 45.760305580270355, 0.0003491717626264807, 0.2849146763712802, 0.07462203405801583, (1.0, 1.0), 0.002432486620373214, 0.13450517550620317, 'tau_fitness_d', 0.4067802726292878, 1.8521336691742807, 0.42729293853197214, 118.07220625782992),
    (0.4956879124293272, 33.044390786114946, 0.011225124938112927, 0.412757268884593, 0.09795697582595883, (1.0, 1.0), 0.007457786737758903, 0.25427456564265144, 'trailing_window', 0.3846592630371274, 2.7857282564001062, 0.3421456901566613, 142.84868671748853),
    (0.5447596142762079, 53.877399462156845, 0.017595381104925638, 0.23188824589238402, 0.05627031249459955, (0.1, 0.5), 0.00867334735272583, 0.3482691350327214, 'trailing_window', 0.6049804683715834, 2.992174703497147, 2.4890695791063466, 82.32757049908301),
    (0.791529461907694, 30.199185935557, 0.0169555638273011, 0.08218128377998851, 0.020201091711569, (0.1, 0.5), 0.0015712118096423125, 0.5532513571650632, 'tau_fitness_d', 0.9988282412549031, 2.4361681347863, 0.6423782940582925, 81.0580590706881),
    (0.570192575167469, 36.112824110114545, 0.0028440401563328806, 0.3377160953408853, 0.007613627489549239, (1.0, 1.0), 0.008142486097655223, 0.04730964358895012, 'tau_fitness_d', 0.6361430731968623, 3.140873545486975, 0.39498668791686475, 60.8110739468776),
    (0.7173684976088097, 50.398026143311185, 0.015382737362964066, 0.0890827568939171, 0.015436778592800888, (1.0, 1.0), 0.004477831011515966, 0.14798254258748927, 'tau_fitness_d', 0.8970669550536011, 2.1167809274451637, 1.5740398027173517, 66.0136646665984),
    (0.9140436193217255, 38.82126154095069, 0.0023172688024345354, 0.39470837310550366, 0.03936766827261042, (0.1, 0.5), 0.007899378433177551, 0.025440586493888362, 'trailing_window', 0.9525937347406495, 1.4415948710304771, 1.841682623873123, 134.77163659206258),
    (0.6902237130472252, 37.21710790828351, 0.004402571551468157, 0.37182024790025325, 0.09663951807546406, (1.0, 1.0), 0.003417509236987943, 0.2785634692385099, 'trailing_window', 0.44683161571296104, 2.395875229155889, 1.443941086822351, 83.36127818720658),
    (0.6432271981111142, 43.15484474639872, 0.0039873100478170324, 0.13148863471971653, 0.08615398969325655, (1.0, 1.0), 0.008227978214493944, 0.8989797190872474, 'trailing_window', 0.8207822462235786, 3.045229955732381, 1.802783446584566, 125.22674687959511),
    (0.9402192165161346, 47.471946627522506, 0.004842448390967253, 0.11886500791476588, 0.02163177721625638, (1.0, 1.0), 0.00908360422186783, 0.7053232941460185, 'tau_fitness_d', 0.8451706033812004, 1.9130975766647893, 2.3266286839495933, 73.95351768468933),
    (0.8555598037268556, 49.541859517969925, 0.005826557788121012, 0.06683988885724873, 0.05128275992937007, (0.1, 0.5), 0.007360719199368319, 0.8892565292419164, 'trailing_window', 0.5249896155206777, 2.948726536737074, 1.074581349224281, 130.6027723046239),
    (0.6032146269718313, 54.95650967527304, 0.017264034163614918, 0.27740573188188594, 0.08811580165725337, (1.0, 1.0), 0.005025903677574768, 0.4630867346954349, 'tau_fitness_d', 0.6189556936949387, 2.8616430759896962, 0.5431793452264289, 101.12487888573469),
    (0.4831232308948718, 58.40096752920053, 0.01655213470370055, 0.16113082617066485, 0.03364441776084954, (0.1, 0.5), 0.008910644342690026, 0.9458702108041251, 'trailing_window', 0.3929262099114528, 1.645226295204499, 0.9903306820424924, 147.86989541243324),
    (0.5260635282760825, 46.35630393469338, 0.018089226494104323, 0.14786749279170172, 0.002523980473849295, (1.0, 1.0), 0.0005843178457946203, 0.0813476596608253, 'trailing_window', 0.5479453312392244, 1.9774330167454228, 1.5256506992793388, 123.39570275031657),
    (0.438146481544744, 38.62994294870104, 0.0035423265981143833, 0.00638646309215288, 0.05334035670514356, (1.0, 1.0), 0.004710126705727825, 0.8615162351816905, 'trailing_window', 0.4592038757620214, 2.7018035054160463, 1.2817599569675568, 107.35134596600459),
    (0.3359161679514649, 45.39249698145202, 0.0029766779581380217, 0.29924971382068116, 0.011548514347708688, (0.1, 0.5), 0.006964818825390352, 0.38146290030870106, 'trailing_window', 0.797381582920515, 2.5344506918967635, 0.4820687118565139, 139.7656340041704),
    (0.2513460890332488, 35.319184656478456, 0.006108859827280979, 0.019825464789501167, 0.017427490846895845, (1.0, 1.0), 0.0037628156984505557, 0.782927488130661, 'tau_fitness_d', 0.2972087777991734, 2.1761860294330613, 1.980121455134424, 138.50959683822353),
    (0.7438269768882807, 53.40624260232997, 0.0007979252156951927, 0.3833296690874706, 0.03321040295157873, (1.0, 1.0), 0.005392363519431029, 0.42354775308881293, 'tau_fitness_d', 0.5824726686452593, 3.2188696860811543, 1.8838914109036027, 97.05778355109152),
    (0.2727634054834078, 41.55196859520461, 0.01918253477057001, 0.2656748192255512, 0.09541691346537404, (0.1, 0.5), 0.00847967741049094, 0.6582322035933051, 'trailing_window', 0.7848547363927364, 1.2300998335083229, 1.3484549848188834, 112.56163325195902),
    (0.7743502219090171, 48.13121587215194, 0.001180422756284613, 0.345866727862624, 0.025043108955423637, (0.1, 0.5), 0.0009251869299660637, 0.7186256163741168, 'tau_fitness_d', 0.7016460082391373, 2.5115656500168493, 1.1134322923034659, 115.97364447301179),
    (0.4656778921062914, 52.35717116762289, 0.008982897823990057, 0.3173412509355515, 0.00581051827816509, (0.1, 0.5), 0.0019239776444720694, 0.35935869731456865, 'tau_fitness_d', 0.3142920395731626, 1.6909340934778767, 1.1956509319584558, 136.12847611997046),
    (0.3960237590181773, 52.54304281471555, 0.002012642414321837, 0.03248120321944763, 0.045046054866594305, (1.0, 1.0), 0.0035831722624124775, 0.6356123492304712, 'trailing_window', 0.727379509721717, 1.2429027289531578, 1.631940022921284, 91.8562182240868),
    (0.3091078796077522, 48.99390769974444, 0.013306105210589031, 0.32596646111001065, 0.055702628542824144, (1.0, 1.0), 0.00527141483895959, 0.19852727398281755, 'trailing_window', 0.66262352103949, 2.3062039109713472, 0.8527923195240965, 51.55179633215163),
    (0.6200534885129423, 51.522636628560164, 0.012907350179740533, 0.18758833066304578, 0.05967793176195281, (0.1, 0.5), 0.0015400567761680794, 0.8003191650338212, 'trailing_window', 0.8403613942854498, 1.8043539966578193, 0.28535458194440827, 132.6228499646572),
    (0.5024215782958966, 30.810792245426267, 0.008536872705856438, 0.22075820720156955, 0.09328647709532278, (1.0, 1.0), 0.005812092014999722, 0.0052543645494046555, 'tau_fitness_d', 0.7392855075000142, 3.0973832858245887, 1.4888478224240989, 149.94481756234762),
    (0.5598642346817986, 40.279167027074514, 0.01959866159944606, 0.04592409628684493, 0.07056254929755847, (0.1, 0.5), 0.00017677077545530834, 0.7295557958086376, 'tau_fitness_d', 0.2734064049968822, 2.6120578393909812, 1.2741690501434926, 104.7567783408742),
    (0.8337586761620848, 40.91312933046318, 0.0050802891684761, 0.17764841570791626, 0.008872961409491049, (1.0, 1.0), 0.00633704063391841, 0.8159941817159018, 'tau_fitness_d', 0.47791577519910444, 2.0401743918921262, 2.1029275766350923, 77.21619541061834),
    (0.3221155803202065, 34.5488076155717, 0.01177539415580755, 0.47335583531028624, 0.023368896260551095, (1.0, 1.0), 0.00019808219196466452, 0.4135363664012574, 'tau_fitness_d', 0.496944546982026, 1.5564075102237995, 1.7019849892852816, 119.54289818995584),
    (0.4070018241167054, 37.70751467587049, 0.01375363358087843, 0.40518997705785575, 0.031043224101530893, (0.1, 0.5), 0.0028494666269675674, 0.3029837567900251, 'trailing_window', 0.7696405986154935, 1.7616858319911266, 1.3896379807043044, 63.750637880051684),
    (0.9992438951362946, 55.89295895803361, 0.009330255950339055, 0.44554547018867535, 0.08172772601276841, (1.0, 1.0), 0.004215458936263597, 0.5060495535107598, 'trailing_window', 0.3696546038849736, 1.1649494685994575, 2.278704656600117, 99.98462210692101),
)
# The removal log: draw index -> its reason (removed_by_bound over bound_profiles()). Dropped, not replaced.
FILED_REMOVED: Dict[int, str] = {
    4: 'bound (c) at (slope, rho) = (0.007207499280109541, 1.0016676858642621), overrun size (1.0, 1.0): 1960 runner(s) can reach an economy factor <= 0, the largest volume gain 1.566956',
    11: 'bound (c) at (slope, rho) = (0.006255955868556023, 2.3796610718811344), overrun size (1.0, 1.0): 1734 runner(s) can reach an economy factor <= 0, the largest volume gain 2.872792',
    13: 'bound (a) at (slope, rho) = (0.009266647426415083, 2.937361864250139), overrun size (0.1, 0.5): 82 runner(s) can reach an economy factor <= 0, the largest volume gain 1.729587',
    15: 'bound (c) at (slope, rho) = (0.003236501778809506, 2.654311428478561), overrun size (1.0, 1.0): 73 runner(s) can reach an economy factor <= 0, the largest volume gain 1.646783',
    19: 'bound (c) at (slope, rho) = (0.007457786737758903, 2.7857282564001062), overrun size (1.0, 1.0): 2335 runner(s) can reach an economy factor <= 0, the largest volume gain 3.971657',
    20: 'bound (a) at (slope, rho) = (0.00867334735272583, 2.992174703497147), overrun size (0.1, 0.5): 57 runner(s) can reach an economy factor <= 0, the largest volume gain 1.647472',
    22: 'bound (c) at (slope, rho) = (0.008142486097655223, 3.140873545486975), overrun size (1.0, 1.0): 2533 runner(s) can reach an economy factor <= 0, the largest volume gain 4.858596',
    23: 'bound (c) at (slope, rho) = (0.004477831011515966, 2.1167809274451637), overrun size (1.0, 1.0): 205 runner(s) can reach an economy factor <= 0, the largest volume gain 1.843651',
    25: 'bound (c) at (slope, rho) = (0.003417509236987943, 2.395875229155889), overrun size (1.0, 1.0): 59 runner(s) can reach an economy factor <= 0, the largest volume gain 1.579360',
    26: 'bound (c) at (slope, rho) = (0.008227978214493944, 3.045229955732381), overrun size (1.0, 1.0): 2553 runner(s) can reach an economy factor <= 0, the largest volume gain 4.767472',
    27: 'bound (c) at (slope, rho) = (0.00908360422186783, 1.9130975766647893), overrun size (1.0, 1.0): 2636 runner(s) can reach an economy factor <= 0, the largest volume gain 3.405807',
    28: 'bound (a) at (slope, rho) = (0.007360719199368319, 2.948726536737074), overrun size (0.1, 0.5): 15 runner(s) can reach an economy factor <= 0, the largest volume gain 1.378888',
    29: 'bound (c) at (slope, rho) = (0.005025903677574768, 2.8616430759896962), overrun size (1.0, 1.0): 895 runner(s) can reach an economy factor <= 0, the largest volume gain 2.745466',
    32: 'bound (c) at (slope, rho) = (0.004710126705727825, 2.7018035054160463), overrun size (1.0, 1.0): 522 runner(s) can reach an economy factor <= 0, the largest volume gain 2.436989',
    33: 'bound (a) at (slope, rho) = (0.006964818825390352, 2.5344506918967635), overrun size (0.1, 0.5): 3 runner(s) can reach an economy factor <= 0, the largest volume gain 1.131009',
    34: 'bound (c) at (slope, rho) = (0.0037628156984505557, 2.1761860294330613), overrun size (1.0, 1.0): 84 runner(s) can reach an economy factor <= 0, the largest volume gain 1.589632',
    35: 'bound (c) at (slope, rho) = (0.005392363519431029, 3.2188696860811543), overrun size (1.0, 1.0): 1210 runner(s) can reach an economy factor <= 0, the largest volume gain 3.293571',
    40: 'bound (c) at (slope, rho) = (0.00527141483895959, 2.3062039109713472), overrun size (1.0, 1.0): 997 runner(s) can reach an economy factor <= 0, the largest volume gain 2.350743',
    42: 'bound (c) at (slope, rho) = (0.005812092014999722, 3.0973832858245887), overrun size (1.0, 1.0): 1502 runner(s) can reach an economy factor <= 0, the largest volume gain 3.422403',
    44: 'bound (c) at (slope, rho) = (0.00633704063391841, 2.0401743918921262), overrun size (1.0, 1.0): 1736 runner(s) can reach an economy factor <= 0, the largest volume gain 2.521459',
    47: 'bound (c) at (slope, rho) = (0.004215458936263597, 1.1649494685994575), overrun size (1.0, 1.0): 1 runner(s) can reach an economy factor <= 0, the largest volume gain 1.010918',
}


@dataclass(frozen=True)
class FiledDraw:
    """One filed draw: its index, the settings it runs under (DIMENSION_ORDER's 13 constants), its unit coordinates,
    and its removal reason, or None if it runs."""
    index: int
    overrides: Tuple[Tuple[str, object], ...]
    unit: Tuple[float, ...]
    removed: Optional[str]

    def as_dict(self) -> Dict[str, object]:
        return dict(self.overrides)


def _require_filed() -> None:
    if DRAW_SEED is None or SUBSAMPLE_SEED is None or len(FILED_DRAWS) != M_PER_WORLD:
        raise SpecificationGap("the sweep's draws are not filed in this tree")


def filed_draws(world: str) -> Tuple[FiledDraw, ...]:
    """The world's M_PER_WORLD filed draws, in order, each with its removal reason or None. The same draws
    serve each world (one draw seed). Reads the filed constants only."""
    so.Settings(world=world)                                     # refuses an unknown world
    _require_filed()
    return tuple(FiledDraw(index=i, overrides=tuple(zip(DIMENSION_ORDER, FILED_DRAWS[i])),
                           unit=tuple(FILED_UNIT_DRAWS[i]), removed=FILED_REMOVED.get(i))
                 for i in range(M_PER_WORLD))


def subsample_ids(evaluation_ids: Sequence[str]) -> Tuple[str, ...]:
    """The 300 runners from the study cohort's 2,952 evaluation runner ids, in any order: the ids
    sorted, positions default_rng(SUBSAMPLE_SEED).choice(2952, size=300, replace=False), the chosen ids sorted.
    Refuses anything but 2,952 distinct study-range ids."""
    from src.data_gen import profile_generator as pg
    from src.simulation.race_day_record import COHORT_INDEX_RANGES
    _require_filed()
    ids = list(evaluation_ids)
    if len(ids) != STUDY_EVALUATION_SIZE or len(set(ids)) != len(ids):
        raise ValueError(f"the subsample is drawn from the {STUDY_EVALUATION_SIZE} distinct study evaluation runners, "
                         f"got {len(ids)} ids, {len(set(ids))} distinct")
    lo, hi = COHORT_INDEX_RANGES["study"]
    outside = [r for r in ids if pg.runner_index(r) is None or not lo <= pg.runner_index(r) <= hi]
    if outside:
        raise ValueError(f"{len(outside)} id(s) outside the study cohort's range {lo} to {hi}, e.g. {outside[:3]}")
    ordered = sorted(ids)
    positions = np.random.default_rng(SUBSAMPLE_SEED).choice(STUDY_EVALUATION_SIZE, size=SUBSAMPLE_SIZE,
                                                            replace=False)
    return tuple(sorted(ordered[int(i)] for i in positions))


def _filed_removal(draw: Mapping[str, object]) -> Optional[str]:
    """The filed removal log's reason for this draw, found by its values among the filed draws."""
    key = tuple(_normal(n, draw[n]) for n in DIMENSION_ORDER)
    matches = [i for i, row in enumerate(FILED_DRAWS) if tuple(_normal(n, v) for n, v in zip(DIMENSION_ORDER, row))
               == key]
    if len(matches) != 1:
        raise ValueError("not one of the filed draws")
    return FILED_REMOVED.get(matches[0])


def run_filed_world_sweep(world: str, pairs: Sequence[HeldPair], runner: CellRunner, *,
                          drift_cohort: Optional[list] = None) -> dict:
    """The world's sweep on the filed draws, the filed removal log, the five seed pairs and F and A held fixed:
    the one entry point a study run uses. Takes no draw, seed or seed pair."""
    from src.evaluation import estimand
    draws = [fd.as_dict() for fd in filed_draws(world)]
    return run_world_sweep(world, draws, pairs, runner, removal_tests=(_filed_removal,), drift_cohort=drift_cohort,
                           seed=DRAW_SEED, dimensions=declared_dimensions(), seed_pairs=estimand.SEED_PAIRS)


# ---------------------------------------------------------------------------
# The declared side runs for the K convention
# ---------------------------------------------------------------------------

K_CONVENTION = "VOLUME_ECONOMY_K_CONVENTION"


def k_conventions() -> Tuple[str, ...]:
    """The declared K conventions in their declared order, the primary first (ground_truth_physiology's
    VOLUME_ECONOMY_K_CONVENTIONS, read now)."""
    options = tuple(IndexDimension.declared(K_CONVENTION).options)
    if options[0] != so.default(K_CONVENTION) or len(options) != 3:
        raise SpecificationGap(f"the declared conventions {options} are not the primary and its two alternatives")
    return options


def run_k_convention_side_runs(world: str, pairs: Sequence[HeldPair], runner: CellRunner, *,
                               drift_cohort: Optional[list] = None) -> dict:
    """The two declared alternative weekly-running rules (the `block_to_date` and
    `trailing_7d` conventions) run as declared side runs: each member's F and A held fixed
    (`pairs`, as for the sweep), at each of the three declared conventions, the primary included so each alternative
    has its comparator from the same cells; every other setting at its default; the five seed pairs; the cells as
    the sweep's (the 300-runner subsample is the runner's, as for the sweep: subsample_ids). A convention at which a
    runner reaches the economy guard is voided whole. Reported per convention and member: Delta and alpha.
    Not in the headline. Takes no convention, seed or seed pair."""
    from src.evaluation import estimand
    world = so.Settings(world=world).world
    for p in pairs:
        if estimand.member_world_and_c(p.member)[0] != world:
            raise ValueError(f"member {p.member} is not of the {world} world")
    seed_pairs = tuple(tuple(int(x) for x in sp) for sp in estimand.SEED_PAIRS)
    cell_processes(runner)                       # refused before any cell runs
    records = []
    for i, conv in enumerate(k_conventions()):
        rec = DrawRecord(index=i, values={K_CONVENTION: conv})
        _run_point(rec, world, {K_CONVENTION: conv}, pairs, runner, drift_cohort, seed_pairs)
        records.append(rec)
    return {
        "world": world, "kind": "the K-convention side runs; not in the headline",
        "seed_pairs": [list(sp) for sp in seed_pairs],
        "conventions": [{"convention": r.values[K_CONVENTION], "primary": r.index == 0, "status": r.status,
                         "reason": r.reason, "delta": dict(r.delta), "alpha": dict(r.alpha)} for r in records],
        "pairs": [{"member": p.member, "fixed": p.fixed, "adaptive": p.adaptive} for p in pairs],
    }


# ---------------------------------------------------------------------------
# The values of f
# ---------------------------------------------------------------------------

F_CONSTANT = "STRENGTH_AEROBIC_FRACTION"


def f_side_run_values() -> Tuple[float, ...]:
    """The declared values of f in their declared order, the default (0) left out: ground_truth_physiology's
    STRENGTH_AEROBIC_FRACTION_SWEEP less the default, read now (0.3 and 0.6)."""
    default = so.default(F_CONSTANT)
    values = tuple(float(v) for v in getattr(so._module(so.REGISTRY[F_CONSTANT].module), so.REGISTRY[F_CONSTANT].sweep)
                   if float(v) != float(default))
    if float(default) != 0.0 or len(values) != 2:
        raise SpecificationGap(f"f's default {default!r} and side-run values {values} are not the declared ones (default 0; "
                               f"two values, 0.3 and 0.6)")
    return values
