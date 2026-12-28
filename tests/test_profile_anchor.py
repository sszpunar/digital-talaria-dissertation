"""
The shared Daniels inversion, the race anchor every runner has, its noise,
and provenance written at generation time.
"""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from src.data_gen import daniels
from src.data_gen import profile_generator as pg

SAMPLE = 200


@pytest.fixture(scope="module")
def sample_profiles():
    return pg.build_profiles(SAMPLE)


def test_generator_reexports_the_shared_definitions() -> None:
    """One copy of the curve and the calibration: the generator's names are the module's."""
    assert pg._daniels_vdot is daniels.vdot_from_race
    assert pg._daniels_time is daniels.race_time_from_vdot
    assert pg._vdot_coefficient is daniels.vdot_coefficient
    assert pg.VDOT_COEFFICIENT_TRAINED == daniels.VDOT_COEFFICIENT_TRAINED


@pytest.mark.parametrize("velocity", [120.0, 180.0, 250.0, 330.0, 400.0])
def test_oxygen_cost_inverse_round_trips(velocity: float) -> None:
    cost = daniels.oxygen_cost(velocity)
    assert daniels.velocity_at_oxygen_cost(cost) == pytest.approx(velocity, rel=1e-12)


def test_oxygen_cost_inverse_rejects_costs_below_the_intercept() -> None:
    with pytest.raises(ValueError):
        daniels.velocity_at_oxygen_cost(-5.0)


@pytest.mark.parametrize("distance_km", [5.0, 10.0, 21.1, 42.2])
@pytest.mark.parametrize("vdot", [25.0, 40.0, 55.0, 70.0])
def test_race_time_inverse_agrees_with_the_cost_inverse(distance_km: float, vdot: float) -> None:
    """The race-time inversion and the pace inversion describe one curve."""
    time_min = daniels.race_time_from_vdot(distance_km, vdot)
    assert daniels.vdot_from_race(distance_km, time_min) == pytest.approx(vdot, rel=1e-9)
    pace = daniels.velocity_at_oxygen_cost(vdot * daniels.fraction_sustained(time_min))
    assert pace == pytest.approx(distance_km * 1000.0 / time_min, rel=1e-9)


def test_every_runner_has_a_race_anchor(sample_profiles) -> None:
    assert all(p.prior_5k_time_min is not None for p in sample_profiles)


def test_anchor_is_the_calibrated_inversion_times_the_factor(sample_profiles) -> None:
    for p in sample_profiles:
        expected = round(
            daniels.predicted_race_time(5.0, p.vo2_proxy, p.preferences.experience_level,
                                        p.training_age_years)
            * pg._non_vo2_performance_factor(p.runner_id), 1)
        assert p.prior_5k_time_min == expected


def test_anchor_carries_runner_specific_noise(sample_profiles) -> None:
    """At the status-quo magnitude the anchor is not a function of the inversion alone."""
    factors = {pg._non_vo2_performance_factor(p.runner_id) for p in sample_profiles}
    assert len(factors) == len(sample_profiles)
    assert all(f != 1.0 for f in factors)


def test_zero_magnitude_is_the_deterministic_control() -> None:
    profiles = pg.build_profiles(50, non_vo2_sd=0.0)
    for p in profiles:
        assert pg._non_vo2_performance_factor(p.runner_id, 0.0) == 1.0
        assert p.prior_5k_time_min == round(daniels.predicted_race_time(
            5.0, p.vo2_proxy, p.preferences.experience_level, p.training_age_years), 1)


def test_noise_magnitude_rejects_negative_values() -> None:
    with pytest.raises(ValueError):
        pg.build_profiles(5, non_vo2_sd=-0.01)


def test_sweep_range_is_declared_and_includes_the_control() -> None:
    sweep = pg.NON_VO2_PERFORMANCE_SD_SWEEP
    assert sweep[0] == 0.0 and list(sweep) == sorted(sweep)


def test_sweep_keeps_each_runners_draw() -> None:
    """Across the sweep only the scale changes: log factor / sd is the same z."""
    for runner_id in ("r00000", "r00001", "r00137"):
        zs = {round(math.log(pg._non_vo2_performance_factor(runner_id, sd)) / sd, 12)
              for sd in pg.NON_VO2_PERFORMANCE_SD_SWEEP if sd > 0}
        assert len(zs) == 1


def test_longer_race_coverage_is_unchanged_by_the_anchor(sample_profiles) -> None:
    """The raced-5K draw still gates the 10K, so some runners have a 5K anchor and no 10K."""
    assert any(p.prior_10k_time_min is None for p in sample_profiles)
    assert any(p.prior_10k_time_min is not None for p in sample_profiles)


def test_generate_cohort_writes_provenance_and_refuses_to_overwrite(tmp_path) -> None:
    record = pg.generate_cohort(str(tmp_path), size=30)
    for name in ("profiles.json", "profiles.csv"):
        data = (tmp_path / name).read_bytes()
        assert b"\r\n" not in data
        assert record["outputs_sha256"][name] == hashlib.sha256(data).hexdigest()
    on_disk = json.loads((tmp_path / pg.PROVENANCE_FILENAME).read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(record))
    assert on_disk["generation_seed"] == pg.GENERATION_SEED
    assert on_disk["cohort_size"] == 30
    assert set(on_disk["source_sha256"]) == set(pg.GENERATION_SOURCES)
    with pytest.raises(FileExistsError):
        pg.generate_cohort(str(tmp_path), size=30)


def test_generation_twice_in_process_is_identical(tmp_path) -> None:
    a = pg.generate_cohort(str(tmp_path / "a"), size=40)
    b = pg.generate_cohort(str(tmp_path / "b"), size=40)
    assert a == b
