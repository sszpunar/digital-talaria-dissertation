"""two_tower reads the baseline runner contract and nothing more.

The property, for every profile field (every RunnerProfile field, and every RunnerPreferences and MacroRatio
sub-field, enumerated from the dataclasses so none is left out): two_tower's runner extractor
(extract_continuous_features with extract_categorical_indices) reads the field if and only if logreg's
(_runner_features) does. "Reads" is a property check, not a symbol search: two profiles identical but for the field
give different outputs, for at least one of the runners.
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from src.data_gen import profile_generator as pg
from src.models.logreg import logreg_recommender as lr
from src.models.two_tower import runner_tower as rt

N_RUNNERS = 8
ORDINAL_1TO5 = ("sleep_quality_1to5", "stress_level_1to5", "biomech_strength_1to5", "flexibility_1to5",
                "joint_mobility_1to5")
VOCAB = {"gender": ["M", "F"], "profile_type": ["PA", "UW", "OW", "HS", "SD", "NM"],
         "terrain_preference": ["road", "trail", "mixed"], "device_use": ["watch", "hr_strap", "none"],
         "wearable_source": ["garmin_connect", "oura_ring", None],
         "experience_level": ["novice", "intermediate", "advanced"],
         "preferred_workout_time": ["morning", "midday", "evening"],
         "age_division": ["20-29", "30-39", "40-49", "50-59", "60-69"],
         "est_hr_max_method": ["Tanaka", "Fox"]}


def _paths() -> list[tuple[str, str]]:
    out = []
    for f in dataclasses.fields(pg.RunnerProfile):
        if f.name == "preferences":
            out += [("preferences", g.name) for g in dataclasses.fields(pg.RunnerPreferences)]
        elif f.name == "macro_ratio":
            out += [("macro_ratio", g.name) for g in dataclasses.fields(pg.MacroRatio)]
        else:
            out.append(("", f.name))
    return out


def _bump(v, field: str):
    if field in VOCAB:
        vocab = VOCAB[field]
        return vocab[(vocab.index(v) + 1) % len(vocab)] if v in vocab else vocab[0]
    if v is None:
        return 30.0
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1 if field not in ORDINAL_1TO5 or v < 5 else v - 1
    if isinstance(v, float):
        return v * 1.07 + 0.5
    if isinstance(v, str):
        return v + "_x"
    if isinstance(v, list):
        if field == "excluded_activity_types":
            return list(v) + ["fartlek"] if "fartlek" not in v else [a for a in v if a != "fartlek"]
        if field == "preferred_rest_day_slots":
            return [d for d in v if d != v[0]] if v else [1]
        return list(v) + ["_x"]
    raise TypeError(f"no perturbation for {field}={v!r}")


def _perturbed(p, path):
    q = copy.deepcopy(p)
    o = getattr(q, path[0]) if path[0] else q
    old = getattr(o, path[1])
    new = _bump(old, path[1])
    assert new != old, f"the perturbation of {path} is a no-op"
    object.__setattr__(o, path[1], new)
    return q


def _two_tower(p) -> bytes:
    cont = np.asarray(rt.extract_continuous_features(p), np.float64).ravel()
    cats = np.asarray(rt.extract_categorical_indices(p), np.float64).ravel()
    return np.concatenate([cont, cats]).round(9).tobytes()


def _logreg(p) -> bytes:
    return np.asarray(lr._runner_features(p), np.float64).round(9).tobytes()


def _reads(fn, profiles, path) -> bool:
    for p in profiles:
        try:
            if fn(_perturbed(p, path)) != fn(p):
                return True
        except (ValueError, KeyError, IndexError, TypeError):   # an extractor that refuses the value reads it
            return True
    return False


@pytest.fixture(scope="module")
def runners(test_cohort):
    return list(test_cohort[:N_RUNNERS])


def test_the_field_enumeration_covers_the_profile(runners):
    names = {".".join(x for x in p if x) for p in _paths()}
    assert {"height_in", "terrain_preference", "macro_ratio.carb_pct", "preferences.experience_level",
            "prior_injury_12mo", "wearable_source"} <= names
    assert len(names) == len(_paths()) >= 40


def test_two_tower_reads_a_profile_field_if_and_only_if_logreg_does(runners):
    only_two_tower, only_logreg = [], []
    for path in _paths():
        name = ".".join(x for x in path if x)
        tt, lg = _reads(_two_tower, runners, path), _reads(_logreg, runners, path)
        if tt and not lg:
            only_two_tower.append(name)
        if lg and not tt:
            only_logreg.append(name)
    assert not only_two_tower and not only_logreg, (
        f"two_tower reads {len(only_two_tower)} field(s) logreg does not: {sorted(only_two_tower)}; "
        f"logreg reads {len(only_logreg)} field(s) two_tower does not: {sorted(only_logreg)}")
