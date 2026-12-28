"""Every learned arm reads the profile fields TFN
reads.

The property ("reads" is a property check, not a
symbol search: two profiles identical but for one field give different outputs for at least one runner), over every
RunnerProfile field and every RunnerPreferences and MacroRatio sub-field:

- TFN's runner read is its graph encoder's node features (`graph_encoder._extract_node_features`), which the scorer's
  runner context also reads (`tfn_recommender.profile_features_by_runner`);
- each baseline's runner read: logreg's `_runner_features` (logreg-interaction reads it, by import), xgb's
  `_runner_features` (xgb-fixed reads it, by import), two_tower's runner tower (continuous and categorical), and the
  shared sequence encoder's `_runner_feature_vector` (sasrec and transformer).

Equalized by addition: every field TFN reads, each baseline reads. TFN-no-fitness's declared zeroing
(`tfn_no_fitness_simulation.FITNESS_FIELDS_TO_ZERO`) is its own, declared exception, pinned here.

The other direction holds too: TFN's runner read includes the twelve fields the baselines' shared contract reads,
encoded as the baselines encode them (`graph_encoder._extract_node_features`, indices 12 to 23), so a learned arm
reads a field if and only if TFN does.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.models.logreg import logreg_recommender as lr
from src.models.tfn import graph_encoder as ge
from src.models.xgb import xgb_recommender as xr
from src.models.two_tower import runner_tower as rt
from src.models.transformer import sequence_encoder as se
from src.simulation import tfn_no_fitness_simulation as nofit

from tests.test_two_tower_reads_logreg_fields import N_RUNNERS, _paths, _reads


def _tfn(p) -> bytes:
    return np.asarray(ge._extract_node_features(p), np.float64).round(9).tobytes()


def _logreg(p) -> bytes:
    return np.asarray(lr._runner_features(p), np.float64).round(9).tobytes()


def _xgb(p) -> bytes:
    return np.asarray(xr._runner_features(p), np.float64).round(9).tobytes()


def _two_tower(p) -> bytes:
    cont = np.asarray(rt.extract_continuous_features(p), np.float64).ravel()
    cats = np.asarray(rt.extract_categorical_indices(p), np.float64).ravel()
    return np.concatenate([cont, cats]).round(9).tobytes()


def _sequence(p) -> bytes:
    return np.asarray(se._runner_feature_vector(p), np.float64).round(9).tobytes()


BASELINES = {
    "logreg (and logreg-interaction)": _logreg,
    "xgb (and xgb-fixed)": _xgb,
    "two_tower": _two_tower,
    "sasrec and transformer (sequence_encoder)": _sequence,
}

# The twelve fields of the baselines' shared contract that TFN must also read.
BASELINE_ONLY = frozenset({
    "age", "resting_hr_bpm", "sleep_hours_avg", "biomech_strength_1to5", "flexibility_1to5", "joint_mobility_1to5",
    "gender", "prior_5k_time_min", "prior_10k_time_min", "prior_half_marathon_time_min", "prior_marathon_time_min",
    "goal_marathon_time_min",
})


@pytest.fixture(scope="module")
def runners(test_cohort):
    return list(test_cohort[:N_RUNNERS])


@pytest.fixture(scope="module")
def read_sets(runners):
    out = {"TFN": set()}
    out.update({name: set() for name in BASELINES})
    for path in _paths():
        name = ".".join(x for x in path if x)
        if _reads(_tfn, runners, path):
            out["TFN"].add(name)
        for arm, fn in BASELINES.items():
            if _reads(fn, runners, path):
                out[arm].add(name)
    return out


def test_tfn_reads_training_age_years(read_sets):
    assert "training_age_years" in read_sets["TFN"]


def test_every_baseline_reads_every_field_tfn_reads(read_sets):
    missing = {arm: sorted(read_sets["TFN"] - s) for arm, s in read_sets.items() if arm != "TFN"}
    assert not any(missing.values()), f"fields TFN reads and a baseline does not: {missing}"


def test_the_baselines_read_one_contract(read_sets):
    sets = [frozenset(read_sets[arm]) for arm in BASELINES]
    assert len(set(sets)) == 1, {arm: sorted(read_sets[arm]) for arm in BASELINES}


def test_tfn_reads_the_twelve_fields_only_the_baselines_read_previously(read_sets):
    assert BASELINE_ONLY <= read_sets["TFN"], sorted(BASELINE_ONLY - read_sets["TFN"])


def test_tfn_no_fitness_zeroes_training_age_years_as_declared():
    assert nofit.FITNESS_FIELDS_TO_ZERO == ("vo2_proxy", "weekly_mileage_baseline_mi", "training_age_years")


def test_every_learned_arm_reads_a_field_if_and_only_if_tfn_does(read_sets):
    for arm in BASELINES:
        assert read_sets[arm] == read_sets["TFN"], (
            arm, "baseline only", sorted(read_sets[arm] - read_sets["TFN"]),
            "TFN only", sorted(read_sets["TFN"] - read_sets[arm]))
