"""
settings_override.py
--------------------
Digital Talaria - the one parameter-override mechanism

What it is: one place that says which generator settings a run is made under. A run's settings are

  - its world and its C. Every holder already takes both as construction parameters, so Settings.world and
    Settings.central_optimum_au_per_day carry them and a caller passes them
    to the holders it builds, as the replicate matrix does with --world and --central-optimum;
  - its overrides: a named generator constant set for the whole process before anything is built. Every constant in
    REGISTRY is read from its module when it is used, or (k and rho) when PhysiologyCohort is constructed, so setting
    the module's attribute reaches every reader in the process. No physiology file is changed.

At the defaults nothing is set: Settings() has no overrides, applied(Settings()) changes no module attribute, and
run_world.manifest_fields adds nothing.

The settings-sweep dimensions are settings_sweep.DIMENSION_ORDER (13 entries). REGISTRY also holds two entries that
are not drawn as dimensions and run only as declared side runs: VOLUME_ECONOMY_K_CONVENTION and
STRENGTH_AEROBIC_FRACTION (ground_truth_physiology's, default 0, read at the physiology holders' construction).

The drift table: with any override set, RPE_DRIFT_REFERENCE_MIN is re-derived by its rule
under those overrides (derive_drift_reference_table) and carried in the settings (with_drift_table); applied()
refuses overrides that do not carry it, so no run is made under an override with a stale table.

Manifests: manifest_overrides() is what a log or pretrain manifest records of the
overrides in force, and nothing at the defaults. run_world.manifest_fields adds it, so a cached store made under other
overrides no longer matches and is regenerated, and run_world.require_training_logs refuses a shared store recorded
under other overrides, as it refuses another world or C.

A fresh process (each sweep cell runs in one): to_environment() and install_from_environment() carry the settings in
ENV_NAME. A process that finds ENV_NAME unset installs nothing.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple, Union

ENV_NAME = "TALARIA_SETTINGS"
MANIFEST_KEY = "settings_overrides"
DRIFT_TABLE = "RPE_DRIFT_REFERENCE_MIN"
DRIFT_TABLE_MODULE = "src.simulation.adherence_model"

# The declared test cohort the drift table is derived on:
# tests/conftest.py's TEST_COHORT_START and TEST_COHORT_SIZE, built as conftest builds it.
DRIFT_COHORT_START = 1_100_000
DRIFT_COHORT_SIZE = 3_000
DRIFT_WEEKS = range(1, 21)

_AM = "src.simulation.adherence_model"
_GT = "src.simulation.ground_truth_physiology"
_PC = "src.data_gen.plan_catalog"

Value = Union[float, Tuple[float, float], str]


class SpecificationGap(RuntimeError):
    """A use the specification does not define."""


@dataclass(frozen=True)
class Constant:
    """A generator constant the mechanism can set: the module attribute, its declared sweep, and its kind."""
    name: str        # the attribute set, in module
    module: str      # the dotted module that defines and reads it
    sweep: str       # the declared sweep's attribute in the same module
    kind: str        # "float", "pair" (a (low, high) range) or "category"
    named_by: str    # a provenance label


REGISTRY: Dict[str, Constant] = {c.name: c for c in (
    Constant("FATIGUE_EXECUTION_GAIN", _AM, "FATIGUE_EXECUTION_GAIN_SWEEP", "float", "the fatigue-execution sweep"),
    Constant("NON_RUNNING_SESSION_MIN", _PC, "NON_RUNNING_SESSION_MIN_SWEEP", "float", "the non-running-session sweep"),
    Constant("SKIP_RATE", _AM, "SKIP_RATE_SWEEP", "float", "the settings sweep, first dimension"),
    Constant("MAKEUP_RATE", _AM, "MAKEUP_RATE_SWEEP", "float", "the settings sweep, second dimension"),
    Constant("OVERRUN_RATE", _AM, "OVERRUN_RATE_SWEEP", "float", "the settings sweep, third dimension"),
    Constant("OVERRUN_SIZE", _AM, "OVERRUN_SIZE_SWEEP", "pair", "the settings sweep, third dimension"),
    Constant("VOLUME_ECONOMY_SLOPE", _GT, "VOLUME_ECONOMY_SLOPE_SWEEP", "float", "the settings sweep, fourth dimension"),
    Constant("TAPER_BADWEEK_FACTOR", _AM, "TAPER_BADWEEK_FACTOR_SWEEP", "float", "the settings sweep, fifth dimension"),
    Constant("VOLUME_ECONOMY_FADE_CONVENTION", _GT, "VOLUME_ECONOMY_FADE_CONVENTIONS", "category",
             "the settings sweep, sixth dimension"),
    Constant("HERITAGE_GAIN_SCALE", _GT, "HERITAGE_GAIN_MEAN_ML_SWEEP", "float",
             "the settings sweep, seventh dimension (k = the swept mean / HERITAGE_GAIN_MEAN_ML)"),
    Constant("VOLUME_ECONOMY_HISTORY_RATIO", _GT, "VOLUME_ECONOMY_HISTORY_RATIO_SWEEP", "float",
             "the settings sweep, eighth dimension"),
    Constant("RPE_DRIFT_PER_HOUR", _AM, "RPE_DRIFT_PER_HOUR_SWEEP", "float", "the settings sweep, the pace-drift entry"),
    Constant("HERITAGE_GAIN_FLOOR_ML", _GT, "HERITAGE_GAIN_FLOOR_ML_SWEEP", "float", "the settings sweep (conditional)"),
    # The K convention, set only by declared side runs
    # (settings_sweep.run_k_convention_side_runs), never drawn as a dimension (settings_sweep.DIMENSION_ORDER).
    # Read at call time
    # (ground_truth_physiology, running_km_per_week: "c = VOLUME_ECONOMY_K_CONVENTION if convention is None else ...").
    Constant("VOLUME_ECONOMY_K_CONVENTION", _GT, "VOLUME_ECONOMY_K_CONVENTIONS", "category",
             "the K-convention side runs; not a sweep dimension"),
    # The strength aerobic fraction, set only by its declared side runs
    # (settings_sweep.run_f_side_runs), never drawn as a dimension. Read when a PhysiologyCohort or a
    # SimulatedPhysiology is constructed (runner_physiology._strength_aerobic_fraction), as k and rho are.
    Constant("STRENGTH_AEROBIC_FRACTION", _GT, "STRENGTH_AEROBIC_FRACTION_SWEEP", "float",
             "the strength-fraction side runs; not a sweep dimension"),
)}


def _module(name: str):
    """The module a constant lives in. The imports are static, so log_provenance.source_closure follows them (it
    refuses a dynamic import, and every closure through run_world.py would read None), and inside the function,
    because run_world.py imports this module."""
    from src.data_gen import plan_catalog
    from src.simulation import adherence_model, ground_truth_physiology
    return {plan_catalog.__name__: plan_catalog, adherence_model.__name__: adherence_model,
            ground_truth_physiology.__name__: ground_truth_physiology}[name]


def default(name: str) -> Value:
    """The constant's value in its module as the code defines it (read now; nothing may be installed)."""
    if _ACTIVE is not None and name in dict(_ACTIVE.overrides):
        raise RuntimeError(f"{name} is overridden in this process; its default is the value before install")
    return getattr(_module(REGISTRY[name].module), name)


def endpoints(name: str) -> Tuple[float, float]:
    """The declared sweep's endpoints (its smallest and largest value), for a numeric constant. k's are the swept
    means over HERITAGE_GAIN_MEAN_ML (gt.heritage_gain_scale_of). A pair or a category has none."""
    c = REGISTRY[name]
    if c.kind != "float":
        raise SpecificationGap(f"{name} is a {c.kind}: uniform sampling between its declared values is not "
                               "defined")
    m = _module(c.module)
    values = [float(v) for v in getattr(m, c.sweep)]
    if name == "HERITAGE_GAIN_SCALE":
        values = [m.heritage_gain_scale_of(v) for v in values]
    return min(values), max(values)


def _check_value(name: str, value) -> Value:
    if name not in REGISTRY:
        raise KeyError(f"{name!r} is not a constant the mechanism sets: one of {sorted(REGISTRY)}")
    c = REGISTRY[name]
    if c.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number, not {value!r}")
        return float(value)
    if c.kind == "pair":
        lo, hi = (float(v) for v in value)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError(f"{name} must be a finite (low, high) with low <= high, not {value!r}")
        return (lo, hi)
    allowed = tuple(getattr(_module(c.module), c.sweep))
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
    return str(value)


@dataclass(frozen=True)
class Settings:
    """A run's generator settings: world, C, the overrides, and the drift table re-derived under them."""
    world: str = "turnover"
    central_optimum_au_per_day: float = 300.0
    overrides: Tuple[Tuple[str, Value], ...] = ()
    drift_reference_min: Optional[Tuple[Tuple[str, float], ...]] = None

    def __post_init__(self) -> None:
        from src.simulation import ground_truth_physiology as gt
        object.__setattr__(self, "world", gt.DoseResponseWorld(self.world).value)
        c = float(self.central_optimum_au_per_day)
        if not math.isfinite(c) or c <= 0.0:
            raise ValueError(f"central_optimum_au_per_day must be finite and positive, not {c!r}")
        object.__setattr__(self, "central_optimum_au_per_day", c)
        names = [n for n, _ in self.overrides]
        if len(set(names)) != len(names):
            raise ValueError(f"an override is named twice: {names}")
        object.__setattr__(self, "overrides",
                           tuple(sorted((n, _check_value(n, v)) for n, v in self.overrides)))
        if self.drift_reference_min is not None:
            object.__setattr__(self, "drift_reference_min",
                               tuple(sorted((str(a), float(v)) for a, v in self.drift_reference_min)))

    @classmethod
    def of(cls, world: str = "turnover", central_optimum_au_per_day: Optional[float] = None,
           overrides: Optional[Mapping[str, Value]] = None) -> "Settings":
        from src.simulation import ground_truth_physiology as gt
        c = float(gt.CENTRAL_OPTIMUM_AU_PER_DAY) if central_optimum_au_per_day is None else central_optimum_au_per_day
        return cls(world=world, central_optimum_au_per_day=c, overrides=tuple((overrides or {}).items()))

    def with_drift_table(self, profiles: Optional[list] = None) -> "Settings":
        """These settings with the drift table re-derived under their overrides."""
        table = derive_drift_reference_table(declared_drift_cohort() if profiles is None else profiles,
                                             dict(self.overrides))
        return replace(self, drift_reference_min=tuple(sorted(table.items())))

    def to_json(self) -> str:
        return json.dumps({"world": self.world, "central_optimum_au_per_day": self.central_optimum_au_per_day,
                           "overrides": [[n, list(v) if isinstance(v, tuple) else v] for n, v in self.overrides],
                           "drift_reference_min": (None if self.drift_reference_min is None
                                                   else [[a, v] for a, v in self.drift_reference_min])},
                          sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Settings":
        d = json.loads(text)
        table = d.get("drift_reference_min")
        return cls(world=d["world"], central_optimum_au_per_day=d["central_optimum_au_per_day"],
                   overrides=tuple((n, tuple(v) if isinstance(v, list) else v) for n, v in d["overrides"]),
                   drift_reference_min=None if table is None else tuple((a, v) for a, v in table))


# ---------------------------------------------------------------------------
# The drift table's rule
# ---------------------------------------------------------------------------

def declared_drift_cohort() -> list:
    """The declared test cohort, 3,000 profiles at indices 1,100,000 to 1,102,999, each built as
    tests/conftest.py's build_test_cohort builds it. Profile and week only are read from it."""
    from src.data_gen import profile_generator as pg
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in range(DRIFT_COHORT_START, DRIFT_COHORT_START + DRIFT_COHORT_SIZE)]


def derive_drift_reference_table(profiles: Iterable, overrides: Optional[Mapping[str, Value]] = None
                                 ) -> Dict[str, float]:
    """The drift table's rule (tests/test_rpe_drift_beyond_plan.py's _reference_table): the median
    prescribed_duration_min of each activity type over the plan catalog's own prescriptions, weeks 1 to 20, every
    non-rest day, rounded with round(x, 1), with the overrides in force while the catalog is built."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen import plan_catalog
    with _set(dict(overrides or {})):
        by: Dict[str, List[float]] = defaultdict(list)
        for p in profiles:
            for w in DRIFT_WEEKS:
                for day in plan_catalog.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p):
                    if day["prescribed_activity_type"] != "rest":
                        by[day["prescribed_activity_type"]].append(float(day["prescribed_duration_min"]))
    return {a: round(statistics.median(v), 1) for a, v in by.items()}


# ---------------------------------------------------------------------------
# Installing settings in a process
# ---------------------------------------------------------------------------

_ACTIVE: Optional[Settings] = None
_SAVED: List[Tuple[object, str, object]] = []


@contextlib.contextmanager
def _set(values: Mapping[str, Value]) -> Iterator[None]:
    """Set module attributes for the block and restore them after it, exception or not."""
    saved = []
    try:
        for name, value in values.items():
            c = REGISTRY[name]
            m = _module(c.module)
            saved.append((m, name, getattr(m, name)))
            setattr(m, name, _check_value(name, value))
        yield
    finally:
        for m, name, old in reversed(saved):
            setattr(m, name, old)


def active() -> Optional[Settings]:
    """The settings installed in this process, or None."""
    return _ACTIVE


def install(settings: Settings) -> None:
    """Install settings for the rest of the process (or until uninstall). World and C are not set here: they are
    the holders' construction parameters, read from settings by whoever builds them. Refuses a second install,
    and overrides that carry no re-derived drift table."""
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError("settings are already installed in this process: uninstall them first")
    if settings.overrides and settings.drift_reference_min is None:
        raise SpecificationGap("overrides without the drift table re-derived under them: "
                               "use Settings.with_drift_table")
    if settings.overrides:
        am = _module(DRIFT_TABLE_MODULE)
        current = getattr(am, DRIFT_TABLE)
        table = dict(settings.drift_reference_min)
        if set(table) != set(current):
            raise ValueError(f"the drift table's types {sorted(table)} are not the module's {sorted(current)}")
    for name, value in settings.overrides:
        m = _module(REGISTRY[name].module)
        _SAVED.append((m, name, getattr(m, name)))
        setattr(m, name, value)
    if settings.overrides:
        am = _module(DRIFT_TABLE_MODULE)
        _SAVED.append((am, DRIFT_TABLE, getattr(am, DRIFT_TABLE)))
        setattr(am, DRIFT_TABLE, dict(settings.drift_reference_min))
    _ACTIVE = settings


def uninstall() -> None:
    """Restore every attribute install set, in reverse order."""
    global _ACTIVE
    while _SAVED:
        m, name, old = _SAVED.pop()
        setattr(m, name, old)
    _ACTIVE = None


@contextlib.contextmanager
def applied(settings: Settings) -> Iterator[Settings]:
    """install(settings) for the block; everything restored after it, exception or not."""
    install(settings)
    try:
        yield settings
    finally:
        uninstall()


def manifest_overrides() -> Dict[str, object]:
    """What a log or pretrain manifest records of the overrides in force: {} when none is (the defaults), else
    {MANIFEST_KEY: {name: value, ..., RPE_DRIFT_REFERENCE_MIN: the table}} in JSON's own types, so a manifest read
    back compares equal."""
    if _ACTIVE is None or not _ACTIVE.overrides:
        return {}
    record: Dict[str, object] = {n: list(v) if isinstance(v, tuple) else v for n, v in _ACTIVE.overrides}
    record[DRIFT_TABLE] = {a: v for a, v in _ACTIVE.drift_reference_min}
    return {MANIFEST_KEY: record}


def to_environment(settings: Settings) -> Dict[str, str]:
    """The environment entry that carries settings into a fresh process."""
    return {ENV_NAME: settings.to_json()}


def install_from_environment(environ: Optional[Mapping[str, str]] = None) -> Optional[Settings]:
    """Install the settings ENV_NAME carries, if it is set; None, and nothing installed, if it is not."""
    text = (os.environ if environ is None else environ).get(ENV_NAME)
    if not text:
        return None
    settings = Settings.from_json(text)
    install(settings)
    return settings
