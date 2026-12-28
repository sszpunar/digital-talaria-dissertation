"""
The training split's coverage of the catalog's week shapes.

The 48 training runners are drawn by the declared procedure (`src/simulation/training_split.py`) from a
seed chosen by an acceptance rule committed before the draw:

  - D is every week shape the catalog produces: DOMAIN_FROZEN, 55 shapes;
  - the drawn support of a set of runners is the shapes their training weeks take under the
    behavior pick (`harness_action_space.behavior_pick`) and the stamp (`stamp_day`), weeks 1-20;
  - a seed meets the rule if every shape of D appears in at least one runner-week of the drawn
    support of the 48, and of the 48 less `validation_runners` (the margin);
  - the sequence is the drawn seed, the drawn seed + 1, ...; the first seed meeting the rule is
    accepted.

The rule reads only intake fields, the catalog, the stamp, the split and validation_runners: no arm,
no physiology, no estimand, no outcome. The walk over the sequence imports rule_misses from here, so the walk
and these tests apply one implementation.

Tests:
  (i)   the declared split meets the rule;
  (ii)  the domain is exactly DOMAIN_FROZEN's 55 shapes, as domain() enumerates them;
  (iii) the 48 hold a runner at a ceiling of 5 and one at 6, each with 6 or 7 days (a consequence of the rule);
  (iv)  the split's size and procedure are unchanged apart from the seed;
  (v)   SPLIT_SEED is the first seed meeting the rule in the sequence from the drawn seed.

The rule also has a level condition: for every discrete intake field any learned arm's extractor reads, every level
the study cohort holds has at least one runner in the 48 and in the 48 less validation_runners. Added:
  (vi)  the declared split meets the level condition;
  (vii) the field list is complete against the learned arms' extractors: the discrete fields they read, measured
        here, are DISCRETE_FIELDS exactly;
and (v) reads the rule with both conditions and the drawn seed.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import itertools
from contextlib import contextmanager
from functools import lru_cache
from typing import FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import HIGH_IMPACT_ACTIVITIES, build_plan_catalog
from src.data_gen.profile_generator import AGE_DIVISIONS, RunnerProfile, build_profiles
from src.data_gen.validation_runners import validation_runners
from src.simulation import training_split
from src.simulation.harness_action_space import behavior_pick, stamp_day

Shape = Tuple[str, FrozenSet[str]]

WEEKS = range(1, 21)
REP_WEEK = {"base": 1, "build": 7, "peak": 13, "taper": 18}            # the representative weeks
REST_SLOT_SETS = [list(c) for r in range(1, 5) for c in itertools.combinations([1, 3, 5, 7], r)]

# The seed drawn once from `secrets`. The sequence starts here.
DRAWN_SEED: Optional[int] = 4738125279081480665
# An earlier draw and the seed it accepted, not used: that seed fails the level condition.
DRAWN_SPLIT_SEED = 827705855360735781
ACCEPTED_SPLIT_SEED = 827705855360735784

# The declared procedure at SPLIT_SEED 42: the training ids in the order
# build_training_split returns them, "|"-joined, sha256.
SEED_42_TRAINING_IDS_SHA256 = "a6a02afdd543ae29e25684f1baf1fa8be3db4c6b67ae93a6fa0435dd6a2afc8e"
SEED_42_EVALUATION_IDS_SHA256 = "8cf6560dd4adb9d16ef9586e3c3f0ffdcce5a6d9e8cd413a9e19f0f7df2c84f8"

# 36 shapes, the domain the drawn seed was accepted on.
DOMAIN_36 = frozenset((ph, frozenset(s)) for ph, s in (
    ("base", ("cross_train", "easy_run")),
    ("base", ("cross_train", "easy_run", "long_run")),
    ("base", ("cross_train", "easy_run", "strength_train")),
    ("base", ("cross_train", "long_run")),
    ("base", ("cross_train", "long_run", "strength_train")),
    ("base", ("easy_run",)),
    ("base", ("easy_run", "long_run", "strength_train")),
    ("base", ("easy_run", "strength_train")),
    ("base", ("long_run",)),
    ("base", ("long_run", "strength_train")),
    ("build", ("easy_run",)),
    ("build", ("easy_run", "fartlek", "long_run", "strength_train", "tempo_run")),
    ("build", ("easy_run", "long_run", "strength_train")),
    ("build", ("easy_run", "strength_train")),
    ("build", ("fartlek",)),
    ("build", ("fartlek", "strength_train")),
    ("build", ("long_run",)),
    ("build", ("long_run", "strength_train")),
    ("build", ("strength_train", "tempo_run")),
    ("build", ("tempo_run",)),
    ("peak", ("easy_run",)),
    ("peak", ("easy_run", "interval", "long_run", "strength_train", "tempo_run")),
    ("peak", ("easy_run", "long_run", "strength_train")),
    ("peak", ("easy_run", "long_run", "strength_train", "tempo_run")),
    ("peak", ("easy_run", "strength_train")),
    ("peak", ("interval",)),
    ("peak", ("interval", "strength_train")),
    ("peak", ("long_run",)),
    ("peak", ("long_run", "strength_train")),
    ("peak", ("strength_train", "tempo_run")),
    ("peak", ("tempo_run",)),
    ("taper", ("cross_train", "easy_run")),
    ("taper", ("cross_train", "easy_run", "recovery_run")),
    ("taper", ("cross_train", "recovery_run")),
    ("taper", ("easy_run",)),
    ("taper", ("recovery_run",)),
))

# Every week shape the catalog produces: domain() below from the study cohort's first
# profile. 29 of DOMAIN_36's shapes are among them; 7 are no longer produced and 26 are new.
# DOMAIN_36 stays as the domain the drawn seed was accepted on.
DOMAIN_FROZEN = frozenset((ph, frozenset(s)) for ph, s in (
    ("base", ('cross_train', 'easy_run')),
    ("base", ('cross_train', 'easy_run', 'long_run', 'progression_run', 'recovery_run')),
    ("base", ('cross_train', 'easy_run', 'long_run', 'recovery_run')),
    ("base", ('cross_train', 'easy_run', 'strength_train')),
    ("base", ('cross_train', 'long_run')),
    ("base", ('cross_train', 'long_run', 'strength_train')),
    ("base", ('cross_train', 'progression_run', 'strength_train')),
    ("base", ('cross_train', 'recovery_run')),
    ("base", ('cross_train', 'recovery_run', 'strength_train')),
    ("base", ('easy_run',)),
    ("base", ('easy_run', 'long_run', 'progression_run', 'recovery_run', 'strength_train')),
    ("base", ('easy_run', 'strength_train')),
    ("base", ('long_run',)),
    ("base", ('long_run', 'strength_train')),
    ("base", ('progression_run',)),
    ("base", ('progression_run', 'strength_train')),
    ("base", ('recovery_run',)),
    ("base", ('recovery_run', 'strength_train')),
    ("build", ('easy_run',)),
    ("build", ('easy_run', 'fartlek', 'long_run', 'recovery_run', 'strength_train', 'tempo_run')),
    ("build", ('easy_run', 'long_run', 'progression_run', 'recovery_run', 'strength_train')),
    ("build", ('easy_run', 'strength_train')),
    ("build", ('fartlek',)),
    ("build", ('fartlek', 'strength_train')),
    ("build", ('long_run',)),
    ("build", ('long_run', 'strength_train')),
    ("build", ('progression_run',)),
    ("build", ('progression_run', 'strength_train')),
    ("build", ('recovery_run',)),
    ("build", ('recovery_run', 'strength_train')),
    ("build", ('strength_train', 'tempo_run')),
    ("build", ('tempo_run',)),
    ("peak", ('easy_run',)),
    ("peak", ('easy_run', 'interval', 'long_run', 'recovery_run', 'strength_train', 'tempo_run')),
    ("peak", ('easy_run', 'long_run', 'progression_run', 'recovery_run', 'strength_train')),
    ("peak", ('easy_run', 'long_run', 'recovery_run', 'strength_train', 'tempo_run')),
    ("peak", ('easy_run', 'strength_train')),
    ("peak", ('interval',)),
    ("peak", ('interval', 'strength_train')),
    ("peak", ('long_run',)),
    ("peak", ('long_run', 'strength_train')),
    ("peak", ('progression_run',)),
    ("peak", ('progression_run', 'strength_train')),
    ("peak", ('recovery_run',)),
    ("peak", ('recovery_run', 'strength_train')),
    ("peak", ('strength_train', 'tempo_run')),
    ("peak", ('tempo_run',)),
    ("taper", ('cross_train', 'easy_run')),
    ("taper", ('cross_train', 'easy_run', 'progression_run', 'recovery_run')),
    ("taper", ('cross_train', 'easy_run', 'recovery_run')),
    ("taper", ('cross_train', 'progression_run')),
    ("taper", ('cross_train', 'recovery_run')),
    ("taper", ('easy_run',)),
    ("taper", ('progression_run',)),
    ("taper", ('recovery_run',)),
))

# The 4 shapes outside the declared (seed 42) split's support.
OUTSIDE_AT_SEED_42 = frozenset({
    ("base", frozenset({"cross_train", "easy_run"})),
    ("base", frozenset({"cross_train", "long_run"})),
    ("build", frozenset({"easy_run", "long_run", "strength_train"})),
    ("peak", frozenset({"easy_run", "long_run", "strength_train"})),
})


# --------------------------------------------------------------------------- the rule's parts

def kind(phase: str, days: List[dict]) -> Shape:
    """A week's shape: the phase and the set of non-rest types in the stamped week."""
    return phase, frozenset(d["prescribed_activity_type"] for d in days if d["prescribed_activity_type"] != "rest")


def _distinct(cands: List[dict]) -> dict:
    seen: dict = {}
    for c in cands:
        if c["prescribed_activity_type"] != "rest":
            seen.setdefault((c["prescribed_activity_type"], c["prescribed_rpe_target"]), c)
    return seen


def domain(base: RunnerProfile) -> Set[Shape]:
    """The enumeration: one profile copied, the four catalog-read preference fields set over
    their validated ranges, every distinct action stamped at each phase's representative week."""
    out: Set[Shape] = set()
    for low, rpe, avail in itertools.product((False, True), range(5, 11), range(3, 8)):
        for slots in REST_SLOT_SETS:
            p = copy.deepcopy(base)
            q = p.preferences
            q.prefers_low_impact = low
            q.excluded_activity_types = sorted(HIGH_IMPACT_ACTIVITIES) if low else []
            q.preferred_max_rpe = rpe
            q.available_days_per_week = avail
            q.preferred_rest_day_slots = slots
            for ph, w in REP_WEEK.items():
                cands = build_plan_catalog(w, ph, p)
                for sel in _distinct(cands).values():
                    out.add(kind(ph, [stamp_day(c, sel) for c in cands]))
    return out


def drawn_support(runners: Iterable[RunnerProfile]) -> collections.Counter:
    """The drawn support: runner-weeks per shape under the behavior pick, weeks 1-20."""
    count: collections.Counter = collections.Counter()
    for p in runners:
        for w in WEEKS:
            ph = MARATHON_PHASE_SCHEDULE[w]
            cands = build_plan_catalog(w, ph, p)
            count[kind(ph, [stamp_day(c, behavior_pick(cands, p.runner_id, w)) for c in cands])] += 1
    return count


MARGIN = 1   # runner-weeks per shape


# The rule's domain is DOMAIN_FROZEN.
def rule_misses(training: List[RunnerProfile],
                dom: Iterable[Shape] = DOMAIN_FROZEN) -> Tuple[Set[Shape], Set[Shape]]:
    """The acceptance rule: the domain shapes held by fewer than MARGIN runner-weeks of the drawn support of
    (the 48, the 48 less validation_runners). The rule is met when both are empty."""
    held = validation_runners(p.runner_id for p in training)
    s48 = drawn_support(training)
    s39 = drawn_support(p for p in training if p.runner_id not in held)
    return ({k for k in dom if s48[k] < MARGIN}, {k for k in dom if s39[k] < MARGIN})


@lru_cache(maxsize=1)
def _profiles() -> Tuple[RunnerProfile, ...]:
    return tuple(build_profiles())


@contextmanager
def split_seed(seed: int) -> Iterator[None]:
    """The declared procedure with SPLIT_SEED set to seed, restored after."""
    filed = training_split.SPLIT_SEED
    training_split.SPLIT_SEED = seed
    try:
        yield
    finally:
        training_split.SPLIT_SEED = filed


def split_at(seed: int) -> Tuple[List[RunnerProfile], List[RunnerProfile]]:
    with split_seed(seed):
        return training_split.build_training_split(list(_profiles()))


def _fmt(shapes: Iterable[Shape]) -> str:
    return "; ".join(f"{ph} {{{', '.join(sorted(s))}}}" for ph, s in sorted(shapes, key=lambda k: (k[0], sorted(k[1]))))


# --------------------------------------------------------------------------- the widened rule

Path_ = Tuple[str, str]   # (sub-object: "" for the profile, "preferences", "macro_ratio"; field name)

# The discrete intake fields any learned arm's extractor reads, in dataclass order.
DISCRETE_FIELDS: Tuple[Path_, ...] = (
    ("", "gender"), ("", "sleep_quality_1to5"), ("", "stress_level_1to5"), ("", "biomech_strength_1to5"),
    ("", "flexibility_1to5"), ("", "joint_mobility_1to5"), ("", "prior_injury_12mo"),
    ("preferences", "excluded_activity_types"), ("preferences", "preferred_max_rpe"),
    ("preferences", "prefers_low_impact"), ("preferences", "available_days_per_week"),
    ("preferences", "experience_level"),
)

# The convention, by declared domain: an int that is a bounded scale, count or flag is discrete; an
# int that records a measured quantity in a unit is continuous, as a float is; bool, str and a list are discrete.
DISCRETE_INT = frozenset({"sleep_quality_1to5", "stress_level_1to5", "biomech_strength_1to5", "flexibility_1to5",
                          "joint_mobility_1to5", "preferred_max_rpe", "available_days_per_week",
                          "preferred_rest_days_per_week", "preferred_long_run_day", "prior_injury_12mo"})
MEASURED_INT = frozenset({"age", "height_in", "resting_hr_bpm", "hydration_oz_per_day", "carb_pct", "protein_pct",
                          "fat_pct", "est_hr_max_bpm"})


def field_value(p: RunnerProfile, path: Path_):
    v = getattr(getattr(p, path[0]) if path[0] else p, path[1])
    return tuple(v) if isinstance(v, list) else v


@lru_cache(maxsize=1)
def study_levels() -> Tuple[Tuple[Path_, FrozenSet], ...]:
    """Lev(f) for every f in DISCRETE_FIELDS: the values f takes over the study cohort (build_profiles())."""
    return tuple((f, frozenset(field_value(p, f) for p in _profiles())) for f in DISCRETE_FIELDS)


def level_misses(training: List[RunnerProfile]) -> Tuple[Set[Tuple[str, object]], Set[Tuple[str, object]]]:
    """The level condition: the (field, level) pairs of the study cohort no runner of (the 48, the 48 less
    validation_runners) holds. The condition holds when both are empty."""
    held = validation_runners(p.runner_id for p in training)
    fit = [p for p in training if p.runner_id not in held]
    out = []
    for runners in (training, fit):
        miss = set()
        for f, levels in study_levels():
            have = {field_value(p, f) for p in runners}
            miss |= {(".".join(x for x in f if x), v) for v in levels - have}
        out.append(miss)
    return out[0], out[1]


def widened_rule_misses(training: List[RunnerProfile]) -> dict:
    """The widened rule: the level condition, then the shape condition only where it holds (the walk's
    order). Empty values throughout mean the rule is met."""
    lv48, lv39 = level_misses(training)
    if lv48 or lv39:
        return {"levels_48": lv48, "levels_39": lv39}
    sh48, sh39 = rule_misses(training)
    return {"levels_48": lv48, "levels_39": lv39, "shapes_48": sh48, "shapes_39": sh39}


def meets_widened_rule(misses: dict) -> bool:
    return "shapes_48" in misses and not any(misses.values())


def _fmt_levels(miss: Iterable[Tuple[str, object]]) -> str:
    return "; ".join(f"{f} {v!r}" for f, v in sorted(miss, key=lambda x: (x[0], str(x[1]))))


# Field reach, over the learned arms'
# extractors only: two profiles equal but for one field go through each extractor; the field is read if any output
# element differs on any of the declared test cohort's first 24 runners.
_ORDINAL_1TO5 = ("sleep_quality_1to5", "stress_level_1to5", "biomech_strength_1to5", "flexibility_1to5",
                 "joint_mobility_1to5")


def _learned_extractors() -> dict:
    from src.models.logreg import logreg_recommender as lr
    from src.models.tfn import graph_encoder as ge
    from src.models.transformer import sequence_encoder as se
    from src.models.two_tower import runner_tower as rt
    from src.models.xgb import xgb_recommender as xr
    import numpy as np

    def tt(p):
        return np.concatenate([np.asarray(rt.extract_continuous_features(p), float).ravel(),
                               np.asarray(rt.extract_categorical_indices(p), float).ravel()])
    return {"logreg, logreg-interaction": lr._runner_features, "xgb, xgb-fixed": xr._runner_features,
            "sasrec, transformer": se._runner_feature_vector, "two_tower": tt,
            "TFN family": ge._extract_node_features}


def _vocab() -> dict:
    from src.data_gen import profile_generator as pg
    return {"gender": ["M", "F"], "profile_type": ["PA", "UW", "OW", "HS", "SD", "NM"],
            "terrain_preference": list(pg._TERRAIN_ALL), "device_use": list(pg._DEVICE_ALL),
            "wearable_source": ["garmin_connect", "oura_ring", None],
            "experience_level": ["novice", "intermediate", "advanced"],
            "preferred_workout_time": ["morning", "midday", "evening"],
            "age_division": ["20-29", "30-39", "40-49", "50-59", "60-69"],
            "est_hr_max_method": ["Tanaka", "Fox"]}


def _bump(v, name: str, vocab: dict):
    """The perturbation rule."""
    if name in vocab:
        vs = vocab[name]
        return vs[(vs.index(v) + 1) % len(vs)] if v in vs else vs[0]
    if v is None:
        return 30.0
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1 if name not in _ORDINAL_1TO5 or v < 5 else v - 1
    if isinstance(v, float):
        return v * 1.07 + 0.5
    if isinstance(v, str):
        return v + "_x"
    if isinstance(v, list):
        if name == "excluded_activity_types":
            return list(v) + ["fartlek"] if "fartlek" not in v else [a for a in v if a != "fartlek"]
        if name == "preferred_rest_day_slots":
            return [d for d in v if d != v[0]] if v else [1]
        return list(v) + ["_x"]
    raise TypeError(f"no perturbation for {name}={v!r}")


def _paths() -> List[Tuple[Path_, str]]:
    import dataclasses
    from src.data_gen import profile_generator as pg
    out = []
    for f in dataclasses.fields(pg.RunnerProfile):
        if f.name == "preferences":
            out += [(("preferences", g.name), str(g.type)) for g in dataclasses.fields(pg.RunnerPreferences)]
        elif f.name == "macro_ratio":
            out += [(("macro_ratio", g.name), str(g.type)) for g in dataclasses.fields(pg.MacroRatio)]
        else:
            out.append((("", f.name), str(f.type)))
    return out


def is_discrete(path: Path_, type_name: str) -> bool:
    """The declared-domain convention. An unclassified field raises, so a new field is classified before it can be read."""
    if path[1] in DISCRETE_INT:
        return True
    if path[1] in MEASURED_INT:
        return False
    if type_name in ("bool", "str", "List[str]", "List[int]", "Optional[str]"):
        return True
    if type_name in ("float", "Optional[float]"):
        return False
    raise ValueError(f"field {path} of type {type_name} is not classified by convention (b)")


def discrete_fields_read() -> Tuple[Path_, ...]:
    """The discrete fields any learned arm's extractor reads, measured, in dataclass order."""
    import numpy as np
    from src.data_gen import profile_generator as pg
    runners = [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                    rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
               for i in range(1_100_000, 1_100_024)]
    ext, vocab = _learned_extractors(), _vocab()

    def digest(x):
        return np.asarray(x, dtype=np.float64).round(9).tobytes()

    base = {k: [digest(fn(p)) for p in runners] for k, fn in ext.items()}
    read = []
    for path, type_name in _paths():
        hit = False
        for k, fn in ext.items():
            for i, p in enumerate(runners):
                q = copy.deepcopy(p)
                o = getattr(q, path[0]) if path[0] else q
                object.__setattr__(o, path[1], _bump(getattr(o, path[1]), path[1], vocab))
                try:
                    out = digest(fn(q))
                except Exception as e:   # a perturbation an extractor refuses is reported
                    out = f"ERR {type(e).__name__}"
                if out != base[k][i]:
                    hit = True
                    break
            if hit:
                break
        if hit and is_discrete(path, type_name):
            read.append(path)
    return tuple(read)


# --------------------------------------------------------------------------- the tests

def test_i_the_filed_split_meets_the_acceptance_rule():
    training, _ = training_split.build_training_split(list(_profiles()))
    miss48, miss39 = rule_misses(training)
    assert not miss48 and not miss39, (
        f"SPLIT_SEED {training_split.SPLIT_SEED}: domain shapes under {MARGIN} runner-week(s) of the drawn "
        f"support; of the 48: {len(miss48)} [{_fmt(miss48)}]; of the 48 less validation_runners: "
        f"{len(miss39)} [{_fmt(miss39)}]")


def test_ii_the_domain_is_the_catalogs_week_shapes_on_the_frozen_tree():
    # Two of OUTSIDE_AT_SEED_42's four shapes are among the seven DOMAIN_36 shapes the catalog no longer produces.
    training, _ = training_split.build_training_split(list(_profiles()))
    dom = domain(training[0])                       # the first training profile
    assert len(dom) == 55
    assert dom == DOMAIN_FROZEN
    # the enumeration does not depend on which profile is copied (the catalog reads four fields only)
    assert domain(_profiles()[0]) == dom
    # every drawn support lies inside the domain, so covering D is covering every shape the catalog makes
    assert set(drawn_support(training)) <= dom


def test_iii_the_48_hold_a_runner_at_ceiling_5_and_at_6_with_6_or_7_days():
    training, _ = training_split.build_training_split(list(_profiles()))
    cells = collections.Counter((p.preferences.preferred_max_rpe, p.preferences.available_days_per_week)
                                for p in training)
    at5 = sum(n for (rpe, days), n in cells.items() if rpe == 5 and days in (6, 7))
    at6 = sum(n for (rpe, days), n in cells.items() if rpe == 6 and days in (6, 7))
    assert at5 >= 1 and at6 >= 1, (
        f"SPLIT_SEED {training_split.SPLIT_SEED}: training runners at ceiling 5 with 6-7 days {at5}, at ceiling 6 "
        f"with 6-7 days {at6}; (max_rpe, days) counts {dict(sorted(cells.items()))}")


def test_iv_size_and_procedure_unchanged_apart_from_the_seed():
    profiles = list(_profiles())
    assert training_split.TRAINING_RUNNERS_PER_TYPE == 8
    training, simulation = training_split.build_training_split(profiles)
    assert len(training) == 48 and len(simulation) == len(profiles) - 48
    assert {p.runner_id for p in training}.isdisjoint(p.runner_id for p in simulation)
    assert sorted(p.runner_id for p in training + simulation) == sorted(p.runner_id for p in profiles)
    by_type = collections.defaultdict(list)
    for p in training:
        by_type[p.profile_type].append(p)
    assert len(by_type) == 6
    for ptype, runners in by_type.items():
        assert len(runners) == 8, ptype
        assert collections.Counter(p.gender for p in runners) == {"F": 4, "M": 4}, ptype
        assert len({(p.age_division, p.gender) for p in runners}) == 8, ptype
        assert {p.age_division for p in runners} == set(AGE_DIVISIONS), ptype
    # the procedure: at the declared seed 42 it returns the split, id for id and in order
    tr42, ev42 = split_at(42)
    assert hashlib.sha256("|".join(p.runner_id for p in tr42).encode()).hexdigest() == SEED_42_TRAINING_IDS_SHA256
    assert hashlib.sha256("|".join(p.runner_id for p in ev42).encode()).hexdigest() == SEED_42_EVALUATION_IDS_SHA256


def test_v_split_seed_is_the_first_seed_meeting_the_rule_from_the_drawn_seed():
    assert DRAWN_SEED is not None, "no seed has been drawn"
    seed = training_split.SPLIT_SEED
    assert seed >= DRAWN_SEED, f"SPLIT_SEED {seed} precedes the drawn seed {DRAWN_SEED}"
    for s in range(DRAWN_SEED, seed):
        assert not meets_widened_rule(widened_rule_misses(split_at(s)[0])), (
            f"seed {s} (drawn + {s - DRAWN_SEED}) meets the widened rule before SPLIT_SEED {seed}")
    assert meets_widened_rule(widened_rule_misses(split_at(seed)[0])), f"SPLIT_SEED {seed} does not meet the rule"


def test_vi_the_filed_split_holds_every_discrete_level_a_learned_arm_reads():
    training, _ = training_split.build_training_split(list(_profiles()))
    miss48, miss39 = level_misses(training)
    assert not miss48 and not miss39, (
        f"SPLIT_SEED {training_split.SPLIT_SEED}: study-cohort levels no training runner holds; of the 48: "
        f"{len(miss48)} [{_fmt_levels(miss48)}]; of the 48 less validation_runners: {len(miss39)} "
        f"[{_fmt_levels(miss39)}]")


def test_vii_the_field_list_is_complete_against_the_learned_arms_extractors():
    measured = discrete_fields_read()
    assert measured == DISCRETE_FIELDS, (
        f"read but not listed: {sorted(set(measured) - set(DISCRETE_FIELDS))}; "
        f"listed but not read: {sorted(set(DISCRETE_FIELDS) - set(measured))}")
