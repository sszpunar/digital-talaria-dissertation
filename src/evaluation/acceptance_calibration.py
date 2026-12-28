"""
The calibration entry. It measures the acceptance limbs on the CALIBRATION COHORT, the probe range's indices
1,200,000 to 1,202,999 (tools/probe_reference_rungs.py:60), for generator calibration before the freeze.

What it reuses, unchanged
-------------------------
acceptance.py's own measuring functions: the units as acceptance._member_units builds them (catalog weeks and
SimulatedPhysiology.for_profile at the member's C and world, the physiology seed in force), the limb values
(_at2_share_value, _at2b_value, _executions, _at3_value, _at4_value), the slope override (_at_slope), the verdicts
(LimbResult.of) and the counting rule (MemberResult.counts, passes_in_full). acceptance.py and its registered
entry, run_single_remeasurement, are not changed and are not called.

A second route to a cohort, declared: acceptance.py's measuring functions refuse a generated runner id unless handed
its private entry token, so that the single re-measurement was the one route. The generator is calibrated by
iteration before the freeze; this module is that route, and it is restricted, by its own check, to the calibration
range. It reads acceptance.py's value functions directly and never uses the token.

What it differs in from acceptance.measure_member: it reads two slopes, the study's (0.001) and 0; acceptance.py's
third slope (0.002) is not read. AT-3 is read at the study's slope, as there. The counting rule reads only these two
slopes, so each member's counts and passes_in_full are acceptance.py's own.

The guard, each clause tested in tests/test_acceptance_calibration.py with a plant:
  (1) check_calibration_ids refuses any runner outside the calibration range: study, confirmatory, practice or other;
  (2) check_modules refuses a process holding any src module outside ALLOWED_MODULES (acceptance.py's own import
      closure and this module) or any learning library: no src/models module, plan-maker, arm driver, reference
      rung or estimand;
  (3) quarantined runs the measurement in a temporary working directory, removed after, with the data directory's
      listing hashed before and after, and refuses if they differ;
  (4) check_table refuses any kept key outside the limb table's;
  (5) check_source refuses a source that names the estimand's functions or computes a pace, P-bar, delta or arm value.

usage: python -X utf8 -B -m src.evaluation.acceptance_calibration --out <table.json> [--runners 3000]
       [--member C,world | --screen C] [--data-dir data]
The table goes to --out; the times, machine details and code hashes to <out>.times.json beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.data_gen import plan_catalog
from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, SIMULATION_WEEKS
from src.evaluation import acceptance as A
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

CAL_FIRST, CAL_LAST = 1_200_000, 1_202_999        # the probe range (tools/probe_reference_rungs.py:60)
CAL_RUNNERS = CAL_LAST - CAL_FIRST + 1            # 3,000
SCREEN_RUNNERS = 600                              # the one-C screen
CAL_SLOPES: Tuple[float, ...] = (A.STUDY_SLOPE, A.ZERO_SLOPE)

# (2) acceptance.py's import closure (measured in a fresh process) and this module.
ALLOWED_MODULES: Tuple[str, ...] = (
    "src", "src.data_gen", "src.data_gen.daniels", "src.data_gen.evaluation_ranges", "src.data_gen.latent_population",
    "src.data_gen.performance_log", "src.data_gen.plan_catalog", "src.data_gen.profile_generator",
    "src.data_gen.training_load", "src.data_gen.wearable_data", "src.evaluation", "src.evaluation.acceptance",
    "src.evaluation.acceptance_calibration", "src.simulation", "src.simulation.adherence_model",
    "src.simulation.ground_truth_physiology", "src.simulation.harness_action_space", "src.simulation.race_day",
    "src.simulation.runner_physiology", "src.simulation.settings_override", "src.simulation.week_context")
FORBIDDEN_LIBRARIES: Tuple[str, ...] = ("tensorflow", "keras", "xgboost", "sklearn", "torch")

# (4) the only keys a kept table may hold.
_TABLE_KEYS = frozenset({
    "member", "c", "world", "runners", "slopes", "at_study_slope", "counts", "passes_in_full", "reading",
    "AT-2 share", "AT-2b", "AT-3", "AT-4", "defined", "passes", "value",
    "share_above", "above", "runner_weeks", "low_tail_below", "high_tail_above", "runners_at_floor",
    "raised", "lowered", "tied", "share_raised", "read_t", "disclosed", "t", "after_session", "label",
    "t=126", "t=133", "t=139 before", "t=139 after", "race_day", "t=141", "0.001", "0.0"})

# (5) names the module's source may not hold.
_FORBIDDEN_SOURCE = (r"\brace_day_pace\b", r"\barm_means\b", r"\bpercentile_interval\b", r"\bbootstrap_\w*\(",
                     r"\bp_bar\s*=", r"\bdelta\s*=", r"\bimport\s+estimand\b", r"\bestimand\s+import\b")


# ---------------------------------------------------------------------------
# (1) The calibration range
# ---------------------------------------------------------------------------

def check_calibration_ids(profiles: Sequence[Any]) -> None:
    """Refuse any runner whose id is not a generated id in the calibration range."""
    outside = [getattr(p, "runner_id", p) for p in profiles
               if pg.runner_index(str(getattr(p, "runner_id", ""))) is None
               or not CAL_FIRST <= pg.runner_index(p.runner_id) <= CAL_LAST]
    if outside:
        raise ValueError(f"refused: the calibration entry reads the calibration range {CAL_FIRST} to {CAL_LAST} "
                         f"only (no study, confirmatory or practice runner), not {outside[:5]}")


def calibration_profiles(n: int = CAL_RUNNERS) -> List[Any]:
    """The first n calibration runners, generated as profile_generator.build_profiles generates every runner."""
    if not 1 <= n <= CAL_RUNNERS:
        raise ValueError(f"n = {n}: the calibration cohort holds 1 to {CAL_RUNNERS} runners")
    out = [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
           for i in range(CAL_FIRST, CAL_FIRST + n)]
    check_calibration_ids(out)
    return out


# ---------------------------------------------------------------------------
# (2) Imports
# ---------------------------------------------------------------------------

def check_modules() -> None:
    """Refuse a process that holds a src module outside ALLOWED_MODULES or a learning library."""
    bad = sorted(m for m in sys.modules
                 if (m == "src" or m.startswith("src.")) and m not in ALLOWED_MODULES)
    bad += sorted(m for m in sys.modules if m.split(".")[0] in FORBIDDEN_LIBRARIES)
    if bad:
        raise RuntimeError(f"refused: the calibration process holds modules outside its allowlist: {bad}")


# ---------------------------------------------------------------------------
# (3) Nothing written under data/
# ---------------------------------------------------------------------------

def data_listing(d: str) -> str:
    """sha256 over every file's relative path and content hash under d (empty if d does not exist)."""
    h = hashlib.sha256()
    for base, dirs, files in os.walk(d):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            with open(p, "rb") as fh:
                h.update(f"{os.path.relpath(p, d)}\0{hashlib.sha256(fh.read()).hexdigest()}\n".encode())
    return h.hexdigest()


def quarantined(fn: Callable[[], Any], data_dir: str) -> Any:
    """fn() in a temporary working directory, removed after; refused if the data directory's listing moved."""
    before = data_listing(data_dir)
    work = tempfile.mkdtemp(prefix="calibration_")
    here = os.getcwd()
    os.chdir(work)
    try:
        out = fn()
    finally:
        os.chdir(here)
        shutil.rmtree(work, ignore_errors=True)
    if data_listing(data_dir) != before:
        raise RuntimeError(f"refused: the data directory {data_dir} changed during the calibration run")
    return out


# ---------------------------------------------------------------------------
# The measurement (acceptance.py's functions)
# ---------------------------------------------------------------------------

def member_units(profiles: Sequence[Any], c: float, world: str) -> List[A.RunnerUnit]:
    """As acceptance._member_units builds them (tested equal), for calibration runners only."""
    check_calibration_ids(profiles)
    units = []
    for p in profiles:
        weeks = tuple(tuple(plan_catalog.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p))
                      for w in range(1, SIMULATION_WEEKS + 1))
        units.append(A.RunnerUnit(
            key=p.runner_id, profile=p, weeks=weeks,
            new_physiology=lambda p=p: rp.SimulatedPhysiology.for_profile(
                p, world=world, central_optimum_au_per_day=float(c))))
    return units


def measure_member(profiles: Sequence[Any], c: float, world: str) -> A.MemberResult:
    """Every live limb at one member on calibration runners, at the study's slope and at slope 0, as
    acceptance.measure_member computes them (tested equal at those slopes). by_slope holds the two slopes read."""
    check_calibration_ids(profiles)
    w = gt.DoseResponseWorld(world)
    if float(c) not in A.SELECTABLE_C:
        raise ValueError(f"C = {c} is not selectable: {A.SELECTABLE_C}")
    if gt.VOLUME_ECONOMY_SLOPE != A.STUDY_SLOPE:
        raise ValueError(f"the generator's slope is {gt.VOLUME_ECONOMY_SLOPE!r}, not the study's {A.STUDY_SLOPE!r}")
    units = member_units(profiles, c, w.value)
    by_slope: Dict[float, Mapping[str, A.LimbResult]] = {}
    at3: Optional[A.LimbResult] = None
    for slope in CAL_SLOPES:
        with A._at_slope(c, w.value, slope):
            ex = A._executions(units)
            at: Dict[str, A.LimbResult] = {"AT-4": A.LimbResult.of("AT-4", A._at4_value(ex))}
            if w is gt.DoseResponseWorld.TURNOVER:
                at["AT-2 share"] = A.LimbResult.of("AT-2 share", A._at2_share_value(units))
                at["AT-2b"] = A.LimbResult.of("AT-2b", A._at2b_value(units))
            else:
                for name in A.W_STAR_LIMBS:
                    at[name] = A.LimbResult.undefined(name)
            if slope == A.STUDY_SLOPE:
                at3 = A.LimbResult.of("AT-3", A._at3_value(ex))
            del ex
        by_slope[slope] = MappingProxyType({n: at[n] for n in A.SLOPE_LIMBS})
    limbs = {**by_slope[A.STUDY_SLOPE], "AT-3": at3}
    return A.MemberResult(c=float(c), world=w.value, n_runners=len(units),
                          limbs=MappingProxyType({n: limbs[n] for n in A.LIMBS}),
                          by_slope=MappingProxyType(by_slope))


def members(screen_c: Optional[float] = None) -> List[Tuple[float, str]]:
    """The six members in (C, world) order, or the screen's two (one C, both worlds)."""
    if screen_c is not None and float(screen_c) not in A.SELECTABLE_C:
        raise ValueError(f"screen C = {screen_c} is not selectable: {A.SELECTABLE_C}")
    cs = A.SELECTABLE_C if screen_c is None else (float(screen_c),)
    return [(c, w) for c in cs for w in A.WORLDS]


# ---------------------------------------------------------------------------
# (4) The kept table
# ---------------------------------------------------------------------------

def _limb(r: A.LimbResult) -> Dict[str, Any]:
    v = dict(r.value)
    if r.limb == "AT-3":
        v = {"runners_at_floor": v["runners_at_floor"], "runners": v["runners"]}   # no per-runner key is kept
    return {"defined": r.defined, "passes": r.passes, "value": v}


def member_table(m: A.MemberResult) -> Dict[str, Any]:
    """The limb table of one member: each slope limb at each slope read, AT-3 at the study's slope, the
    counts and passes_in_full."""
    t = {"member": f"C{int(m.c)}-{m.world}", "c": m.c, "world": m.world, "runners": m.n_runners,
         "reading": "calibration: slopes 0.001 and 0.0; AT-3 at 0.001",
         "slopes": {str(s): {n: _limb(r) for n, r in m.by_slope[s].items()} for s in CAL_SLOPES},
         "at_study_slope": {"AT-3": _limb(m.limbs["AT-3"])},
         "counts": {n: m.counts(n) for n in A.LIMBS if m.limbs[n].defined},
         "passes_in_full": m.passes_in_full}
    check_table(t)
    return t


def check_table(doc: Any, where: str = "table") -> None:
    """Refuse any key outside the limb table's, at any depth."""
    if isinstance(doc, Mapping):
        for k, v in doc.items():
            if k not in _TABLE_KEYS:
                raise ValueError(f"refused: {where} holds the key {k!r}, outside the limb table's keys")
            check_table(v, f"{where}[{k!r}]")
    elif isinstance(doc, (list, tuple)):
        for i, v in enumerate(doc):
            check_table(v, f"{where}[{i}]")
    elif not isinstance(doc, (str, int, float, bool, type(None))):
        raise ValueError(f"refused: {where} holds a {type(doc).__name__}")


# ---------------------------------------------------------------------------
# (5) The source
# ---------------------------------------------------------------------------

def check_source(text: str) -> None:
    """Refuse a source naming the estimand's functions or computing a pace, P-bar, delta or arm value. Lines
    inside this function's own pattern table are skipped."""
    lines = [ln for ln in text.splitlines() if "_FORBIDDEN_SOURCE" not in ln and not ln.lstrip().startswith(
        ('r"\\b', "r'\\b"))]
    body = "\n".join(lines)
    hits = [pat for pat in _FORBIDDEN_SOURCE if re.search(pat, body)]
    if hits:
        raise ValueError(f"refused: the calibration source matches {hits}")


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

def _code_hashes() -> Dict[str, str]:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = {}
    for f in ("src/evaluation/acceptance.py", "src/evaluation/acceptance_calibration.py",
              "src/simulation/ground_truth_physiology.py", "src/simulation/runner_physiology.py",
              "src/data_gen/plan_catalog.py", "src/simulation/adherence_model.py"):
        with open(os.path.join(root, f), "rb") as fh:
            out[f] = hashlib.sha256(fh.read()).hexdigest()
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runners", type=int, default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--member", default=None, help="C,world")
    g.add_argument("--screen", type=float, default=None, help="one C, both worlds, 600 runners by default")
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "data"))
    a = ap.parse_args(argv)
    check_source(open(__file__, encoding="utf-8").read())
    out = os.path.abspath(a.out)
    if os.path.commonpath([out, os.path.abspath(a.data_dir)]) == os.path.abspath(a.data_dir):
        raise SystemExit("refused: the table may not be written under the data directory")
    if a.member is not None:
        c, world = a.member.split(",")
        todo = [(float(c), gt.DoseResponseWorld(world).value)]
    else:
        todo = members(a.screen)
    n = a.runners if a.runners is not None else (SCREEN_RUNNERS if a.screen is not None else CAL_RUNNERS)
    wall0, cpu0 = time.perf_counter(), time.process_time()

    def run() -> List[Dict[str, Any]]:
        profiles = calibration_profiles(n)
        return [member_table(measure_member(profiles, c, w)) for c, w in todo]

    tables = quarantined(run, a.data_dir)
    check_modules()
    doc: Any = tables[0] if len(tables) == 1 else tables
    check_table(doc)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    times = {"wall_s": round(time.perf_counter() - wall0, 3), "cpu_s": round(time.process_time() - cpu0, 3),
             "machine": {"python": platform.python_version(), "platform": platform.platform(), "pid": os.getpid(),
                         "runners": n, "members": [f"C{int(c)}-{w}" for c, w in todo]},
             "code_sha256": _code_hashes()}
    with open(os.path.splitext(out)[0] + ".times.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(times, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
