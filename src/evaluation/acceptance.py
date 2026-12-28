"""
The acceptance script: the acceptance test on the generator.

What it computes
----------------
The limbs AT-2 share, AT-2b, AT-3 and AT-4 (AT-1 and AT-2's ratio limb are not used, AT-1b is excluded from the
rule), per family member (C x world), on the generator alone: it reads the generator and the catalog through their own
functions and reads no arm, no plan-maker's selection and no estimand. It prints, logs and writes nothing: every value
is returned to the caller.

The readings:
- w*: gt.steady_state_optimum_au_per_day of the runner's drawn parameters.
- The dose: what the physiology receives, runs and cross-training, strength none. It is READ from
  SimulatedPhysiology.record, never copied: prescribed_dose hands the day to record() and takes the aerobic load of
  the session record() builds.
- AT-2 share: on the catalog's prescription, per runner-week the week's daily doses summed over 7 days, strictly above
  own w*; pass below 50%.
- AT-2b: per runner-week, every distinct non-rest (activity, RPE target) of the week's catalog is one action (rest is
  not counted), stamped as the harness stamps a pick (harness_action_space.stamp_day, its own class only), a stamped
  run at the pick's pace (executed_duration_min at economy 1). Low tail: share strictly below w* at the lightest
  action; high tail: strictly above at the heaviest; both >= 50%.
  The actions are the admissible pool: strength is never in it, a pick whose stamped week's mean dose is 0 is
  excluded, and a runner-week whose admissible pool is then empty is refused.
- AT-3 and AT-4: the catalog FULLY executed (no adherence model, no constraint layer, through
  SimulatedPhysiology.record), each run at executed_duration_min at the morning's reading, each other session at its
  prescribed minutes. AT-3: runners whose performance is at the capacity floor (0) on any morning t = 0..140, before
  that morning's session, at the prescribed dose; pass = 0. AT-4: the same execution with every recorded duration x
  1.1; raised = performance strictly higher at t = 119 before day 119's session; ties stay in the denominator; pass
  >= 50%. The other read days and race day are simulated directly and disclosed beside it; they select nothing. Race
  day is t = 140.0 (race_day.RACE_DAY), the morning after the block, read through SimulatedPhysiology.state as every
  other read day is. The generator's race-speed read, SimulatedPhysiology.race_day_state, is NOT called, and race_day
  is not imported: tests/test_race_day.py pins race_day_record.py as race_day_state's one caller under src/ and
  runner_physiology.py as race_day's one importer. tests/test_acceptance_measures.py holds the read day equal to
  race_day.race_day().
- The monotone world: AT-2 share and AT-2b have no counterpart and are marked undefined, not dropped; AT-3 and AT-4
  apply unchanged.
- The selection rule over {300, 350, 400}, joint across the two worlds: the smallest C at which both worlds pass in
  full, each on its own defined limbs; otherwise FAIL, C carried at all three. No limb is re-thresholded, struck or
  redefined.
- The slopes: AT-2 share, AT-2b and AT-4 are read at VOLUME_ECONOMY_SLOPE 0, 0.001 and 0.002 (0.001 the study's slope,
  the generator's frozen constant), every member, each limb reported at each slope; AT-3 at the study's slope only.
  A limb that passes at 0.001 or 0.002 and fails at 0 is recorded SLOPE-DEPENDENT. The rule reads each limb's verdict
  at the study's slope, and a pass there that fails at slope 0 does not count toward choosing C: MemberResult.counts.
  The slope reaches the run only through the override mechanism (settings_override.applied, the override
  VOLUME_ECONOMY_SLOPE with its drift table re-derived by Settings.with_drift_table), around that slope's executions,
  and is restored after.

The entry point
---------------
run_single_remeasurement is the one route to a cohort. Behind it, the cohort assembly (_member_units,
_measure_matrix) refuses unless handed the module's private entry token, and every measuring function refuses a runner
keyed by a generated id (profile_generator.runner_index), so a cohort runner cannot be measured by any other route.

The frozen measurement
----------------------
run_single_remeasurement opens to exactly one cohort, the registered one: the study cohort, profile indices 0 to 2999,
built by profile_generator.build_profiles at the study cohort's seeds. It refuses, in this order: an authorization
record not in the form of AUTHORIZATION_FIELDS; a generator with no code marker (CODE_MARKER, written at the freeze
only, never by this module), a marker that does not name every file of FROZEN_FILES or whose named hashes are not the
bytes on disk, or a record naming another marker; a process holding any src module outside FROZEN_MODULES (no
src/models module, plan-maker, arm driver or estimand) or a learning library; seeds other than the study cohort's; and
any cohort but the registered one (the calibration range, the confirmatory and practice ranges, a constructed runner, a
subset, a superset, another order). It returns the matrix, the selection rule's result on it (reported, not gating) and
the marker's sha256, and writes nothing; limb_table builds the one file the runner,
src/evaluation/acceptance_frozen.py, writes.

The prescription reading
------------------------
PRESCRIPTION_READING is "catalog": "prescribed" in AT-2 share and AT-2b is the raw catalog,
plan_catalog.build_plan_catalog. The corrected-prescription reading is not built; the cohort path refuses any reading
but "catalog".
"""

from __future__ import annotations

import contextlib
import hashlib                  # the code marker's check
import json                     # the code marker is read, never written, here
import re                       # the marker's sha256 form
import sys                      # the process's modules (FROZEN_MODULES)
from dataclasses import dataclass, field
from pathlib import Path        # the code marker's path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.data_gen import plan_catalog
from src.data_gen import profile_generator as pg
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, SIMULATION_WEEKS
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp
from src.simulation import settings_override as so          # the override mechanism (read, not changed)
from src.simulation.harness_action_space import stamp_day

# The selectable set and the two worlds.
SELECTABLE_C: Tuple[float, ...] = (300.0, 350.0, 400.0)
WORLDS: Tuple[str, ...] = tuple(w.value for w in gt.DoseResponseWorld)

LIMBS: Tuple[str, ...] = ("AT-2 share", "AT-2b", "AT-3", "AT-4")
W_STAR_LIMBS: Tuple[str, ...] = ("AT-2 share", "AT-2b")     # no monotone counterpart

# The thresholds. Each limb's verdict reads only these.
AT2_SHARE_PASS_BELOW = 0.50     # share of runner-weeks above own w*: pass < 50%
AT2B_PASS_AT_LEAST = 0.50       # both tails: pass >= 50%
AT3_PASS_COUNT = 0              # runners at the capacity floor on any day: pass = 0
AT4_PASS_AT_LEAST = 0.50        # share raised by +10% dose: pass >= 50%

AT4_DOSE_SCALE = 1.1            # "+10% dose", on the recorded duration

# The actions never in AT-2b's pool.
AT2B_EXCLUDED_ACTIVITIES = frozenset({"strength_train"})
AT4_GOVERNING_READ = 119.0      # t = 119, week 18 day 1, before that day's session
AT4_RACE_DAY_READ = rp.day_index(SIMULATION_WEEKS + 1, 1)   # 140.0, the morning after the block (race_day.RACE_DAY)
# The disclosed read days, simulated directly ("direct"): (label, t, read after that day's session).
AT4_DISCLOSED_READS: Tuple[Tuple[str, float, bool], ...] = (
    ("t=126", 126.0, False), ("t=133", 133.0, False), ("t=139 before", 139.0, False),
    ("t=139 after", 139.0, True), ("race_day", AT4_RACE_DAY_READ, False), ("t=141", 141.0, False))
AT3_MORNINGS: Tuple[float, ...] = tuple(float(t) for t in range(0, 7 * SIMULATION_WEEKS + 1))

# The slopes: the limbs the slope rule names are read at each slope; AT-3 at the study's only.
SLOPE_CONSTANT = "VOLUME_ECONOMY_SLOPE"                   # settings_override.REGISTRY's entry
SLOPES: Tuple[float, ...] = (0.0, 0.001, 0.002)
STUDY_SLOPE = 0.001                                       # the generator's frozen slope (refused if it is not)
ZERO_SLOPE = 0.0
SLOPE_LIMBS: Tuple[str, ...] = ("AT-2 share", "AT-2b", "AT-4")

# The prescription reading.
PRESCRIPTION_READINGS: Tuple[str, ...] = ("catalog", "corrected")
PRESCRIPTION_READING: Optional[str] = "catalog"

# The form of the authorization record. A record in the form is a mapping with exactly AUTHORIZATION_FIELDS: the form's
# name, the measurement and the cohort as below, and the sha256 of the code marker the measurement is authorized on.
AUTHORIZATION_FORM: Optional[str] = "the acceptance test on the frozen generator"
AUTHORIZATION_FIELDS: Tuple[str, ...] = ("form", "measurement", "cohort", "code_marker_sha256")
AUTHORIZATION_MEASUREMENT = (
    "once, on the frozen generator: the six-member matrix (C in {300, 350, 400} x both worlds), AT-2 share, AT-2b and "
    "AT-4 at slopes 0, 0.001 and 0.002 and AT-3 at 0.001, under the counting rule and the selection rule read "
    "jointly over both worlds; reported, not gating")
REPORTED_NOT_GATING = "reported, not gating"

# The registered cohort: the study cohort, profile indices 0 to 2999, built by profile_generator.build_profiles at the
# study cohort's seeds.
REGISTERED_COHORT = "the study cohort, profile indices 0 to 2999"
REGISTERED_FIRST_INDEX = 0
REGISTERED_SIZE = 3000                                     # profile_generator.COHORT_SIZE
REGISTERED_GENERATION_SEED = 20261027                      # profile_generator.STUDY_GENERATION_SEED
REGISTERED_PHYSIOLOGY_SEED = 20261104                      # runner_physiology.PHYSIOLOGY_SEED, the study's
CALIBRATION_RANGE: Tuple[int, int] = (1_200_000, 1_202_999)   # the calibration cohort (named in refusals)

# The code marker: written at the freeze only, never by this module. A JSON object:
#     {"marker": "code-marker", "files": {"<repo-relative path>": "<sha256 of its bytes>", ...}, ...}
# naming at least every file of FROZEN_FILES; every file it names must hash to its named sha256 on disk.
REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_MARKER = REPO_ROOT / "data" / "study_inputs" / "code_marker.json"
CODE_MARKER_KIND = "code-marker"

# The entry's import closure, measured in a fresh process, and its runner: the only src modules the
# measuring process may hold. tests/test_acceptance_frozen.py holds it equal to the measured closure.
FROZEN_MODULES: Tuple[str, ...] = (
    "src", "src.data_gen", "src.data_gen.daniels", "src.data_gen.evaluation_ranges", "src.data_gen.latent_population",
    "src.data_gen.performance_log", "src.data_gen.plan_catalog", "src.data_gen.profile_generator",
    "src.data_gen.training_load", "src.data_gen.wearable_data", "src.evaluation", "src.evaluation.acceptance",
    "src.evaluation.acceptance_frozen", "src.simulation", "src.simulation.adherence_model",
    "src.simulation.ground_truth_physiology", "src.simulation.harness_action_space", "src.simulation.race_day",
    "src.simulation.runner_physiology", "src.simulation.settings_override", "src.simulation.week_context")
# Their files ("src" is a namespace package and has none): the generator, the catalog, the cohort's generation and
# this measurement's code. The code marker names each.
FROZEN_FILES: Tuple[str, ...] = tuple(
    m.replace(".", "/") + ("/__init__.py" if m in ("src.data_gen", "src.evaluation", "src.simulation") else ".py")
    for m in FROZEN_MODULES if m != "src")
FORBIDDEN_LIBRARIES: Tuple[str, ...] = ("tensorflow", "keras", "xgboost", "sklearn", "torch")

_ENTRY = object()               # the entry point's private token
_ECONOMY_ONE = rp.PhysiologyReading(fatigue_term=0.0, economy_factor=1.0, hazard_multiplier=1.0,
                                    fatigue_sensitivity=1.0)


class RemeasurementRefused(RuntimeError):
    """The single re-measurement, or a cohort runner, was reached by a route that has not been authorized."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunnerUnit:
    """
    One runner of one member: ``profile`` (what runner_vdot and executed_duration_min read), the catalog's
    weeks 1..20 (seven day dicts each), and ``new_physiology``, a fresh SimulatedPhysiology at the member's
    (C, world) on every call. ``key`` names the runner.
    """

    key: str
    profile: Any
    weeks: Tuple[Tuple[Mapping[str, Any], ...], ...]
    new_physiology: Callable[[], rp.SimulatedPhysiology]


def _require_entry(token: object) -> None:
    if token is not _ENTRY:
        raise RemeasurementRefused(
            "the cohort path is reached only through run_single_remeasurement")


def _refuse_drawn(units: Sequence[RunnerUnit], token: object) -> None:
    if token is _ENTRY:
        return
    for u in units:
        for key in (u.key, getattr(u.profile, "runner_id", None)):
            if isinstance(key, str) and pg.runner_index(key) is not None:
                raise RemeasurementRefused(
                    f"runner {key!r} is a generated cohort runner: measured only through run_single_remeasurement")


def _days(u: RunnerUnit) -> List[Mapping[str, Any]]:
    """The unit's days in time order, checked to be weeks 1..20 of seven days each."""
    if len(u.weeks) != SIMULATION_WEEKS:
        raise ValueError(f"{u.key}: {len(u.weeks)} weeks, not {SIMULATION_WEEKS}")
    out = []
    for w, week in enumerate(u.weeks, start=1):
        if sorted(d["day_number"] for d in week) != list(range(1, 8)) or any(d["week_number"] != w for d in week):
            raise ValueError(f"{u.key}: week {w} is not days 1..7 of week {w}")
        out.extend(sorted(week, key=lambda d: d["day_number"]))
    return out


# ---------------------------------------------------------------------------
# The dose, read from the physiology
# ---------------------------------------------------------------------------

class _DoseProbe:
    """What SimulatedPhysiology.record touches, with its tracker replaced by a catch for the one session."""

    _speed_kmh = rp.SimulatedPhysiology._speed_kmh

    def __init__(self, vdot: float) -> None:
        self._vdot = vdot
        self.executed_doses: list = []
        self._tracker = self
        self.session: Optional[gt.ExecutedSession] = None

    def add(self, session: gt.ExecutedSession) -> None:
        self.session = session


def _record_dose(vdot: float, week: int, day_number: int, activity: str, rpe: float, miles: float,
                 minutes: float) -> float:
    probe = _DoseProbe(vdot)
    rp.SimulatedPhysiology.record(probe, week, day_number, activity, rpe, miles, minutes, "full")
    s = probe.session
    return 0.0 if s is None else float(s.low_load + s.high_load)


def prescribed_dose(phys: rp.SimulatedPhysiology, profile: Any, day: Mapping[str, Any]) -> float:
    """The aerobic dose the physiology would receive from this prescribed day, executed as prescribed: goal RPE x
    the prescribed minutes, through SimulatedPhysiology.record's own routing (strength and rest carry none)."""
    return _record_dose(phys._vdot, int(day["week_number"]), int(day["day_number"]),
                        day["prescribed_activity_type"], day["prescribed_rpe_target"],
                        float(day["prescribed_distance_mi"]), float(day["prescribed_duration_min"]))


def _stamped_dose(phys: rp.SimulatedPhysiology, profile: Any, day: Mapping[str, Any],
                  pick: Mapping[str, Any]) -> float:
    """The dose of a catalog day under a week's pick: stamp_day's day, a stamped run at the pick's pace."""
    s = stamp_day(dict(day), dict(pick))
    a = s["prescribed_activity_type"]
    minutes = float(s["prescribed_duration_min"])
    if a in rp.RUN_ACTIVITIES:
        minutes = am.executed_duration_min(profile, a, float(s["prescribed_distance_mi"]), _ECONOMY_ONE)
    return prescribed_dose(phys, profile, {**s, "prescribed_duration_min": minutes})


# ---------------------------------------------------------------------------
# Limb results
# ---------------------------------------------------------------------------

def _verdict(limb: str, value: Mapping[str, Any]) -> bool:
    if limb == "AT-2 share":
        return value["share_above"] < AT2_SHARE_PASS_BELOW
    if limb == "AT-2b":
        return value["low_tail_below"] >= AT2B_PASS_AT_LEAST and value["high_tail_above"] >= AT2B_PASS_AT_LEAST
    if limb == "AT-3":
        return value["runners_at_floor"] == AT3_PASS_COUNT
    if limb == "AT-4":
        return value["share_raised"] >= AT4_PASS_AT_LEAST
    raise ValueError(f"no live limb {limb!r}")


@dataclass(frozen=True)
class LimbResult:
    """One limb at one member: its value, and its verdict under its threshold; or undefined (no value)."""

    limb: str
    defined: bool
    passes: Optional[bool]
    value: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, limb: str, value: Mapping[str, Any]) -> "LimbResult":
        return cls(limb, True, _verdict(limb, value), MappingProxyType(dict(value)))

    @classmethod
    def undefined(cls, limb: str) -> "LimbResult":
        return cls(limb, False, None, MappingProxyType({}))


@dataclass(frozen=True)
class MemberResult:
    """The acceptance matrix's row for one member (C, world): every live limb at the study's slope (``limbs``), and
    the slope limbs at each of SLOPES (``by_slope``; the study slope's entries are ``limbs``' own)."""

    c: float
    world: str
    n_runners: int
    limbs: Mapping[str, LimbResult]
    by_slope: Mapping[float, Mapping[str, LimbResult]]

    def slope_dependent(self, limb: str) -> bool:
        """A limb that passes at the central or upper slope and fails at slope 0 is
        recorded SLOPE-DEPENDENT. Never true of AT-3 (not in the rule) or of an undefined limb."""
        if limb not in SLOPE_LIMBS or not self.limbs[limb].defined:
            return False
        at = {s: self.by_slope[s][limb].passes for s in SLOPES}
        return at[ZERO_SLOPE] is False and any(at[s] is True for s in SLOPES if s > ZERO_SLOPE)

    def counts(self, limb: str) -> bool:
        """Whether the limb counts toward the choice of C: it passes at the study's slope and, for a slope limb, it
        does not fail at slope 0."""
        r = self.limbs[limb]
        if r.passes is not True:
            return False
        if limb in SLOPE_LIMBS and self.by_slope[ZERO_SLOPE][limb].passes is not True:
            return False
        return True

    @property
    def passes_in_full(self) -> bool:
        """Every limb defined in its world counts."""
        return all(self.counts(n) for n, r in self.limbs.items() if r.defined)


# ---------------------------------------------------------------------------
# AT-2 share and AT-2b: the prescription
# ---------------------------------------------------------------------------

def _w_star(phys: rp.SimulatedPhysiology) -> float:
    return gt.steady_state_optimum_au_per_day(phys.params)


def _at2_share_value(units: Sequence[RunnerUnit]) -> Dict[str, Any]:
    above = total = 0
    for u in units:
        phys = u.new_physiology()
        ws = _w_star(phys)
        days = _days(u)
        for w in range(SIMULATION_WEEKS):
            mean = sum(prescribed_dose(phys, u.profile, d) for d in days[7 * w:7 * w + 7]) / 7.0
            above += mean > ws
            total += 1
    return {"share_above": above / total, "runner_weeks": total, "above": above}


def _at2b_value(units: Sequence[RunnerUnit]) -> Dict[str, Any]:
    below_light = above_heavy = total = 0
    for u in units:
        phys = u.new_physiology()
        ws = _w_star(phys)
        days = _days(u)
        for w in range(SIMULATION_WEEKS):
            week = days[7 * w:7 * w + 7]
            actions: Dict[Tuple[str, Any], Mapping[str, Any]] = {}
            for d in week:
                if d["prescribed_activity_type"] != "rest":            # rest is not counted
                    actions.setdefault((d["prescribed_activity_type"], d["prescribed_rpe_target"]), d)
            if not actions:
                raise ValueError(f"{u.key}: week {w + 1} has no non-rest action")
            means = [sum(_stamped_dose(phys, u.profile, d, pick) for d in week) / 7.0 for pick in actions.values()]
            # The admissible pool: picks whose stamped week's mean dose is above 0, and strength never in it.
            admissible = [m for (activity, _), m in zip(actions, means)
                          if activity not in AT2B_EXCLUDED_ACTIVITIES and m > 0.0]
            if not admissible:
                raise ValueError(f"{u.key}: week {w + 1}'s admissible pool is empty (no pick but strength, which is "
                                 "never in it, or every other pick's stamped week has zero dose): refused")
            below_light += min(admissible) < ws
            above_heavy += max(admissible) > ws
            total += 1
    return {"low_tail_below": below_light / total, "high_tail_above": above_heavy / total, "runner_weeks": total}


def at2_share(units: Sequence[RunnerUnit], *, _token: object = None) -> LimbResult:
    """AT-2's share limb on the given runners (turnover world)."""
    _refuse_drawn(units, _token)
    return LimbResult.of("AT-2 share", _at2_share_value(units))


def at2b(units: Sequence[RunnerUnit], *, _token: object = None) -> LimbResult:
    """AT-2b's two tails on the given runners (turnover world)."""
    _refuse_drawn(units, _token)
    return LimbResult.of("AT-2b", _at2b_value(units))


# ---------------------------------------------------------------------------
# AT-3 and AT-4: full execution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Execution:
    first_floor_day: Optional[float]
    reads: Mapping[str, float]          # label -> performance


def _execute(u: RunnerUnit, scale: float) -> _Execution:
    """The unit's catalog fully executed at dose x scale; the floor on every morning, and AT-4's reads."""
    phys = u.new_physiology()
    first_floor: Optional[float] = None
    reads: Dict[str, float] = {}
    before = {t: lab for lab, t, after in AT4_DISCLOSED_READS if not after}
    after = {t: lab for lab, t, aft in AT4_DISCLOSED_READS if aft}

    def morning(week: int, day_number: int) -> None:
        nonlocal first_floor
        t = rp.day_index(week, day_number)
        p = float(phys.state(week, day_number).performance)
        if first_floor is None and p <= 0.0:
            first_floor = t
        if t == AT4_GOVERNING_READ:
            reads["governing"] = p
        if t in before:
            reads[before[t]] = p

    for d in _days(u):
        week, dn, a = int(d["week_number"]), int(d["day_number"]), d["prescribed_activity_type"]
        morning(week, dn)
        if a != "rest":
            miles = float(d["prescribed_distance_mi"])
            if a in rp.RUN_ACTIVITIES:
                s = phys.state(week, dn, a)
                reading = rp.PhysiologyReading(s.fatigue_term, s.economy_factor, s.hazard_multiplier,
                                               phys.params.fatigue_sensitivity)
                minutes = am.executed_duration_min(u.profile, a, miles, reading)
            else:
                minutes = round(float(d["prescribed_duration_min"]), 1)
            phys.record(week, dn, a, d["prescribed_rpe_target"], miles, minutes * scale, "full")
        t = rp.day_index(week, dn)
        if t in after:
            reads[after[t]] = float(phys.state(week, dn).performance)
    morning(SIMULATION_WEEKS + 1, 1)                                 # t = 140: race day
    reads["t=141"] = float(phys.state(SIMULATION_WEEKS + 1, 2).performance)
    return _Execution(first_floor, MappingProxyType(reads))


def _executions(units: Sequence[RunnerUnit]) -> List[Tuple[RunnerUnit, _Execution, _Execution]]:
    return [(u, _execute(u, 1.0), _execute(u, AT4_DOSE_SCALE)) for u in units]


def _at3_value(ex) -> Dict[str, Any]:
    floored = {u.key: e.first_floor_day for u, e, _ in ex if e.first_floor_day is not None}
    return {"runners_at_floor": len(floored), "first_floor_day": floored, "runners": len(ex)}


def _counts(ex, label: str) -> Dict[str, int]:
    hi = [up.reads[label] for _, _, up in ex]
    lo = [base.reads[label] for _, base, _ in ex]
    return {"raised": sum(h > l for h, l in zip(hi, lo)), "lowered": sum(h < l for h, l in zip(hi, lo)),
            "tied": sum(h == l for h, l in zip(hi, lo))}


def _at4_value(ex) -> Dict[str, Any]:
    n = len(ex)
    gov = _counts(ex, "governing")
    disclosed = {}
    for lab, t, aft in AT4_DISCLOSED_READS:
        disclosed[lab] = {"t": t, "after_session": aft, "label": "direct", **_counts(ex, lab)}
    return {**gov, "share_raised": gov["raised"] / n, "runners": n, "read_t": AT4_GOVERNING_READ,
            "disclosed": disclosed}


def at3(units: Sequence[RunnerUnit], *, _token: object = None) -> LimbResult:
    """AT-3 on the given runners, under full execution."""
    _refuse_drawn(units, _token)
    return LimbResult.of("AT-3", _at3_value([(u, _execute(u, 1.0), None) for u in units]))


def at4(units: Sequence[RunnerUnit], *, _token: object = None) -> LimbResult:
    """AT-4 on the given runners, under full execution."""
    _refuse_drawn(units, _token)
    return LimbResult.of("AT-4", _at4_value(_executions(units)))


# ---------------------------------------------------------------------------
# Members, the matrix and the selection rule
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _at_slope(c: float, world: str, slope: float):
    """The slope in force for the block, through the override mechanism: Settings at the member's world and C
    with the override SLOPE_CONSTANT = slope and its drift table re-derived under it (Settings.with_drift_table, the
    declared drift cohort), installed by settings_override.applied and restored after, exception or not."""
    settings = so.Settings(world=world, central_optimum_au_per_day=float(c),
                           overrides=((SLOPE_CONSTANT, float(slope)),)).with_drift_table()
    with so.applied(settings):
        if gt.VOLUME_ECONOMY_SLOPE != slope:
            raise RuntimeError(f"the override did not reach the generator: {gt.VOLUME_ECONOMY_SLOPE!r} != {slope!r}")
        yield settings


def measure_member(units: Sequence[RunnerUnit], c: float, world: str, *, _token: object = None) -> MemberResult:
    """Every live limb at one member (C, world); the w*-referenced limbs undefined in the monotone world. The slope
    limbs at each of SLOPES, each slope's executions run with that slope installed; AT-3 from the study
    slope's executions."""
    _refuse_drawn(units, _token)
    w = gt.DoseResponseWorld(world)
    if float(c) not in SELECTABLE_C:
        raise ValueError(f"C = {c} is not selectable: {SELECTABLE_C}")
    if gt.VOLUME_ECONOMY_SLOPE != STUDY_SLOPE:
        raise ValueError(f"the generator's slope is {gt.VOLUME_ECONOMY_SLOPE!r}, not the study's {STUDY_SLOPE!r}"
                         ": refused")
    for u in units:
        if u.new_physiology().world is not w:
            raise ValueError(f"{u.key}: its physiology is not in the {w.value} world")
    by_slope: Dict[float, Mapping[str, LimbResult]] = {}
    at3: Optional[LimbResult] = None
    for slope in SLOPES:
        with _at_slope(c, w.value, slope):
            ex = _executions(units)
            at: Dict[str, LimbResult] = {"AT-4": LimbResult.of("AT-4", _at4_value(ex))}
            if w is gt.DoseResponseWorld.TURNOVER:
                at["AT-2 share"] = LimbResult.of("AT-2 share", _at2_share_value(units))
                at["AT-2b"] = LimbResult.of("AT-2b", _at2b_value(units))
            else:
                for name in W_STAR_LIMBS:
                    at[name] = LimbResult.undefined(name)
            if slope == STUDY_SLOPE:
                at3 = LimbResult.of("AT-3", _at3_value(ex))
        by_slope[slope] = MappingProxyType({n: at[n] for n in SLOPE_LIMBS})
    limbs: Dict[str, LimbResult] = {**by_slope[STUDY_SLOPE], "AT-3": at3}
    return MemberResult(c=float(c), world=w.value, n_runners=len(units),
                        limbs=MappingProxyType({n: limbs[n] for n in LIMBS}),
                        by_slope=MappingProxyType(by_slope))


@dataclass(frozen=True)
class Selection:
    """The selection rule's return: PASS at the smallest C, or FAIL with C carried at all three points."""

    verdict: str
    c: Optional[float]
    carried: Tuple[float, ...]


def _check_member(key: Tuple[float, str], m: MemberResult) -> None:
    if (m.c, m.world) != key:
        raise ValueError(f"member {key} is labeled {(m.c, m.world)}")
    if set(m.limbs) != set(LIMBS):
        raise ValueError(f"member {key}: limbs {sorted(m.limbs)}, not {list(LIMBS)}: no limb is dropped")
    for name, r in m.limbs.items():
        should_define = m.world == gt.DoseResponseWorld.TURNOVER.value or name not in W_STAR_LIMBS
        if r.defined != should_define:
            raise ValueError(f"member {key}: {name} defined={r.defined}; it should be {should_define}")
        if r.defined and r.passes is not _verdict(name, r.value):
            raise ValueError(f"member {key}: {name}'s verdict is not its value's under the threshold")
        if not r.defined and r.passes is not None:
            raise ValueError(f"member {key}: undefined {name} carries a verdict")
    # every slope, every slope limb, each verdict its value's; the study slope's entries are the member's own
    if set(m.by_slope) != set(SLOPES):
        raise ValueError(f"member {key}: slopes {sorted(m.by_slope)}, not {list(SLOPES)}")
    for slope in SLOPES:
        at = m.by_slope[slope]
        if set(at) != set(SLOPE_LIMBS):
            raise ValueError(f"member {key} at slope {slope}: limbs {sorted(at)}, not {list(SLOPE_LIMBS)}")
        for name, r in at.items():
            if r.defined != m.limbs[name].defined:
                raise ValueError(f"member {key}: {name} defined={r.defined} at slope {slope}, not as at the study's")
            if r.defined and r.passes is not _verdict(name, r.value):
                raise ValueError(f"member {key}: {name}'s verdict at slope {slope} is not its value's")
            if not r.defined and r.passes is not None:
                raise ValueError(f"member {key}: undefined {name} carries a verdict at slope {slope}")
            if slope == STUDY_SLOPE and r != m.limbs[name]:
                raise ValueError(f"member {key}: {name} at the study's slope is not the member's own limb")


def apply_selection_rule(matrix: Mapping[Tuple[float, str], MemberResult]) -> Selection:
    """The selection rule: the smallest selectable C at which the test passes in full, read jointly over both worlds;
    otherwise FAIL, and C is carried at {300, 350, 400}."""
    expected = {(c, w) for c in SELECTABLE_C for w in WORLDS}
    if set(matrix) != expected:
        raise ValueError(f"the matrix must hold every member {sorted(expected)}; it holds {sorted(matrix)}")
    for key in sorted(expected):
        _check_member(key, matrix[key])
    for c in SELECTABLE_C:
        if all(matrix[(c, w)].passes_in_full for w in WORLDS):
            return Selection("PASS", c, (c,))
    return Selection("FAIL", None, SELECTABLE_C)


# ---------------------------------------------------------------------------
# The cohort path, behind the entry point
# ---------------------------------------------------------------------------

def _member_units(profiles: Sequence[Any], c: float, world: str, *, _token: object = None) -> List[RunnerUnit]:
    """Each profile's runner at member (C, world): SimulatedPhysiology.for_profile and build_plan_catalog."""
    _require_entry(_token)
    units = []
    for p in profiles:
        weeks = tuple(tuple(plan_catalog.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p))
                      for w in range(1, SIMULATION_WEEKS + 1))
        units.append(RunnerUnit(
            key=p.runner_id, profile=p, weeks=weeks,
            new_physiology=lambda p=p: rp.SimulatedPhysiology.for_profile(
                p, world=world, central_optimum_au_per_day=float(c))))
    return units


def _measure_matrix(profiles: Sequence[Any], *, _token: object = None):
    """The per-member matrix over SELECTABLE_C x WORLDS, and the selection rule on it."""
    _require_entry(_token)
    if PRESCRIPTION_READING is None:
        raise RemeasurementRefused(
            "stopped: whether 'prescribed' (AT-2 share, AT-2b) is the catalog's or the load rules' corrected "
            "prescription is undecided")
    if PRESCRIPTION_READING != "catalog":
        raise RemeasurementRefused(f"the {PRESCRIPTION_READING!r} reading is not built")
    matrix = {(c, w): measure_member(_member_units(profiles, c, w, _token=_token), c, w, _token=_token)
              for c in SELECTABLE_C for w in WORLDS}
    return MappingProxyType(matrix), apply_selection_rule(matrix)


# ---------------------------------------------------------------------------
# The frozen measurement's guards
# ---------------------------------------------------------------------------

_SHA256 = re.compile(r"[0-9a-f]{64}")


def check_authorization(record: Any) -> None:
    """Refuse a record that is not an authorization in the required form (AUTHORIZATION_FIELDS, exactly)."""
    if AUTHORIZATION_FORM is None:
        raise RemeasurementRefused("no authorization form is set for the single re-measurement")
    if not isinstance(record, Mapping) or set(record) != set(AUTHORIZATION_FIELDS):
        raise RemeasurementRefused(f"the authorization is not in the required form: a mapping with exactly the fields "
                                   f"{list(AUTHORIZATION_FIELDS)}")
    for key, want in (("form", AUTHORIZATION_FORM), ("measurement", AUTHORIZATION_MEASUREMENT),
                      ("cohort", REGISTERED_COHORT)):
        if record[key] != want:
            raise RemeasurementRefused(f"the authorization's {key!r} is not the expected one: {record[key]!r}")
    if not isinstance(record["code_marker_sha256"], str) or not _SHA256.fullmatch(record["code_marker_sha256"]):
        raise RemeasurementRefused("the authorization names no code marker (a lower-case sha256)")


def check_code_marker(marker: Optional[Path] = None) -> str:
    """Refuse unless the code marker exists, is a code-marker record, names every file of FROZEN_FILES, and
    every file it names hashes to its named sha256 on disk. Returns the marker's own sha256. Reads; writes nothing."""
    path = CODE_MARKER if marker is None else Path(marker)
    if not path.is_file():
        raise RemeasurementRefused(f"no code marker at {path}: the generator is not frozen (the marker is written at "
                                   "the freeze only)")
    raw = path.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RemeasurementRefused(f"the code marker is not a JSON record: {exc}") from None
    if not isinstance(doc, dict) or doc.get("marker") != CODE_MARKER_KIND or not isinstance(doc.get("files"), dict):
        raise RemeasurementRefused(f"the code marker is not a {CODE_MARKER_KIND!r} record with a 'files' table")
    files: Dict[str, Any] = doc["files"]
    unnamed = [f for f in FROZEN_FILES if f not in files]
    if unnamed:
        raise RemeasurementRefused(f"the code marker does not name the frozen files {unnamed}")
    for rel, want in sorted(files.items()):
        target = (REPO_ROOT / rel).resolve()
        if Path(rel).is_absolute() or REPO_ROOT not in target.parents or not target.is_file():
            raise RemeasurementRefused(f"the code marker names {rel!r}, which is not a file of the repository")
        if not isinstance(want, str) or hashlib.sha256(target.read_bytes()).hexdigest() != want:
            raise RemeasurementRefused(f"{rel} is not the file the code marker names (its sha256 differs): the "
                                       "generator is not the frozen one")
    return hashlib.sha256(raw).hexdigest()


def check_entry_modules(modules: Optional[Mapping[str, Any]] = None) -> None:
    """Refuse a process holding any src module outside FROZEN_MODULES (a src/models module, a plan-maker, an arm
    driver, the estimand) or any learning library."""
    mods = sys.modules if modules is None else modules
    bad = sorted(m for m in mods if (m == "src" or m.startswith("src.")) and m not in FROZEN_MODULES)
    bad += sorted(m for m in mods if m.split(".")[0] in FORBIDDEN_LIBRARIES)
    if bad:
        raise RemeasurementRefused(f"the measuring process holds modules outside the frozen measurement's: {bad}")


def registered_cohort_profiles() -> List[Any]:
    """The registered cohort's profiles, built as profile_generator.build_profiles builds the study cohort; refused
    unless the cohort's generation seed and the physiology seed are the study cohort's."""
    if pg.GENERATION_SEED != REGISTERED_GENERATION_SEED or rp.PHYSIOLOGY_SEED != REGISTERED_PHYSIOLOGY_SEED:
        raise RemeasurementRefused(
            f"the seeds in force (generation {pg.GENERATION_SEED}, physiology {rp.PHYSIOLOGY_SEED}) are not the "
            f"study cohort's ({REGISTERED_GENERATION_SEED}, {REGISTERED_PHYSIOLOGY_SEED})")
    return pg.build_profiles(REGISTERED_SIZE)


def check_registered_cohort(profiles: Sequence[Any]) -> None:
    """Refuse any cohort but the registered one: exactly the runners r00000 to r02999, in index order."""
    ids = [getattr(p, "runner_id", None) for p in profiles]
    want = [f"r{i:05d}" for i in range(REGISTERED_FIRST_INDEX, REGISTERED_FIRST_INDEX + REGISTERED_SIZE)]
    if ids == want:
        return
    kinds = set()
    for i in ids:
        k = pg.runner_index(i) if isinstance(i, str) else None
        if k is None:
            kinds.add("a runner that is not generated")
        elif CALIBRATION_RANGE[0] <= k <= CALIBRATION_RANGE[1]:
            kinds.add("the calibration cohort")
        elif pg.in_confirmatory_range(k):
            kinds.add("the confirmatory cohort")
        elif pg.in_practice_range(k):
            kinds.add("the practice cohort")
        elif not REGISTERED_FIRST_INDEX <= k < REGISTERED_FIRST_INDEX + REGISTERED_SIZE:
            kinds.add("a runner outside the registered cohort")
    raise RemeasurementRefused(
        f"the frozen measurement reads {REGISTERED_COHORT} only, exactly and in order ({len(ids)} runners given"
        + (f"; it holds {sorted(kinds)}" if kinds else "; not the registered set or order") + ")")


@dataclass(frozen=True)
class FrozenMeasurement:
    """run_single_remeasurement's return: the matrix, the selection rule's result on it, and what it was measured on."""

    matrix: Mapping[Tuple[float, str], MemberResult]
    selection: Selection
    code_marker_sha256: str
    runners: int


def run_single_remeasurement(authorization: Any) -> FrozenMeasurement:
    """
    The measurement on the frozen generator: the one route to the registered cohort.
    It refuses unless ``authorization`` is in the required form (check_authorization), the code marker is present and
    true of the files on disk and is the one the record names (check_code_marker), the process holds no module
    outside FROZEN_MODULES (check_entry_modules), and the cohort is the registered one (registered_cohort_profiles,
    check_registered_cohort). Then it measures the six-member matrix through _measure_matrix and returns it with the
    selection rule's result, reported, not gating. It writes nothing.
    """
    check_authorization(authorization)
    marker_sha = check_code_marker()
    if authorization["code_marker_sha256"] != marker_sha:
        raise RemeasurementRefused("the authorization names another code marker than the one on disk")
    check_entry_modules()
    profiles = registered_cohort_profiles()
    check_registered_cohort(profiles)
    matrix, selection = _measure_matrix(profiles, _token=_ENTRY)
    return FrozenMeasurement(matrix, selection, marker_sha, len(profiles))


# ---------------------------------------------------------------------------
# The limb table: the one thing the frozen measurement keeps
# ---------------------------------------------------------------------------

_TABLE_KEYS = frozenset({
    "form", "measurement", "cohort", "runners", "code_marker_sha256", "reading", "members", "selection",
    "verdict", "c", "carried", "member", "world", "slopes", "at_study_slope", "counts", "slope_dependent",
    "passes_in_full", "AT-2 share", "AT-2b", "AT-3", "AT-4", "defined", "passes", "value",
    "share_above", "above", "runner_weeks", "low_tail_below", "high_tail_above", "runners_at_floor",
    "raised", "lowered", "tied", "share_raised", "read_t", "disclosed", "t", "after_session", "label",
    "t=126", "t=133", "t=139 before", "t=139 after", "race_day", "t=141"} | {str(s) for s in SLOPES})


def _limb_entry(r: LimbResult) -> Dict[str, Any]:
    v = dict(r.value)
    if r.limb == "AT-3":
        v = {"runners_at_floor": v["runners_at_floor"], "runners": v["runners"]}   # no per-runner key is kept
    if r.limb == "AT-4":
        v["disclosed"] = {lab: dict(d) for lab, d in v["disclosed"].items()}
    return {"defined": r.defined, "passes": r.passes, "value": v}


def limb_table(result: FrozenMeasurement) -> Dict[str, Any]:
    """The limb table: per member, each slope limb at each slope, AT-3 at the study's slope, the counts and the
    slope-dependent record, passes_in_full; and the selection rule's result, reported, not gating.
    Checked by check_table."""
    members = []
    for c in SELECTABLE_C:
        for w in WORLDS:
            m = result.matrix[(c, w)]
            members.append({
                "member": f"C{int(c)}-{w}", "c": m.c, "world": m.world, "runners": m.n_runners,
                "slopes": {str(s): {n: _limb_entry(r) for n, r in m.by_slope[s].items()} for s in SLOPES},
                "at_study_slope": {"AT-3": _limb_entry(m.limbs["AT-3"])},
                "counts": {n: m.counts(n) for n in LIMBS if m.limbs[n].defined},
                "slope_dependent": {n: m.slope_dependent(n) for n in SLOPE_LIMBS if m.limbs[n].defined},
                "passes_in_full": m.passes_in_full})
    s = result.selection
    table = {"form": AUTHORIZATION_FORM, "measurement": AUTHORIZATION_MEASUREMENT, "cohort": REGISTERED_COHORT,
             "runners": result.runners, "code_marker_sha256": result.code_marker_sha256,
             "reading": REPORTED_NOT_GATING, "members": members,
             "selection": {"verdict": s.verdict, "c": s.c, "carried": list(s.carried)}}
    check_table(table)
    return table


def check_table(doc: Any, where: str = "table") -> None:
    """Refuse any key outside the limb table's, at any depth, and any value but a JSON scalar, list or mapping."""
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
