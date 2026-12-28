"""
test_strength_channel_inert.py
------------------------------
The strength channel is wired on, and these tests assert the on-state.
strength_train replaces the day-6 recovery_run in base, build and peak, and
taper carries none by design.

The wiring is asserted here so that silently un-wiring it, moving the strength
day, or letting it into taper turns the suite red. The module's own
import-time slot check in plan_catalog.py guards only the template position,
not what the catalog emits or what executes.
"""

import types

import pytest

from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, VALID_ACTIVITY_TYPES
from src.data_gen.plan_catalog import build_plan_catalog


def test_catalog_offers_strength_exactly_as_specified(test_cohort):
    """The catalog offers strength_train in base, build and
    peak and NOT in taper, and the constraint layer still never introduces it.
    """
    offered = set()
    per_phase = {}
    for p in test_cohort:
        for week in range(1, 21):
            phase = MARATHON_PHASE_SCHEDULE[week]
            acts = [c["prescribed_activity_type"]
                    for c in build_plan_catalog(week, phase, p)]
            offered |= set(acts)
            per_phase.setdefault(phase, set()).add(
                acts.count("strength_train"))
    assert "strength_train" in offered, sorted(offered)
    # Strength is wired by REPLACING the day-6 recovery_run, so a week
    # carries AT MOST one -- never two. It can carry none: the catalog
    # reads preferences.excluded_activity_types and available_days_per_week,
    # so a runner can have the strength day dropped.
    for phase in ("base", "build", "peak"):
        assert per_phase[phase] <= {0, 1}, (phase, sorted(per_phase[phase]))
    # ... and taper carries none, by design.
    assert per_phase["taper"] == {0}, sorted(per_phase["taper"])
    # Non-vacuity: at least one runner-week really does carry it, or the
    # at-most-one assertion above would pass on a cohort with none.
    assert any(1 in per_phase[p] for p in ("base", "build", "peak")), per_phase

    cl = ConstraintLayer()
    emitted = set()
    for week, phase in MARATHON_PHASE_SCHEDULE.items():
        for activity in sorted(VALID_ACTIVITY_TYPES - {"strength_train"}):
            for injured in (False, True):
                report = cl.validate(ProposedPlan(
                    runner_id="r0", week_number=week, day_number=2, training_phase=phase,
                    proposed_activity_type=activity, proposed_distance_mi=5.0,
                    proposed_duration_min=45.0, proposed_rpe_target=5,
                    proposed_weekly_volume_mi=25.0, previous_week_actual_volume_mi=24.0,
                    previous_week_prescribed_volume_mi=25.0, adherence_score_last_week=0.9,
                    is_injured=injured))
                emitted.add(report.corrected_activity_type)
    # The layer never INTRODUCES strength.
    assert "strength_train" not in emitted, sorted(emitted)
    print(f"[strength live] catalog offers "
          f"{sorted(offered)}; one strength session per base/build/peak week, "
          f"none in taper; constraint layer emits {sorted(emitted)}")


def test_generator_executes_strength_sessions(test_cohort, tmp_path, monkeypatch):
    """A production generator run, spied. Strength sessions DO
    execute, the tracker records them, and economy_factor is therefore no
    longer 1.0 everywhere.
    """
    from src.simulation import ground_truth_physiology as gt
    from src.simulation import runner_physiology as rp
    from src.simulation import logreg_simulation as ls
    from src.simulation.training_split import build_training_split

    strength_calls, economy, strength_days = [], [], []
    real_strength = gt.ExecutedSession.strength.__func__
    real_reading = rp.SimulatedPhysiology.reading
    real_record = rp.SimulatedPhysiology.record

    def strength(cls, day):
        strength_calls.append(day)
        return real_strength(cls, day)

    def reading(self, *a, **k):
        r = real_reading(self, *a, **k)
        economy.append(r.economy_factor)
        return r

    def record(self, *a, **k):
        real_record(self, *a, **k)
        strength_days.append(len(self._tracker._strength_days))

    monkeypatch.setattr(gt.ExecutedSession, "strength", classmethod(strength))
    monkeypatch.setattr(rp.SimulatedPhysiology, "reading", reading)
    monkeypatch.setattr(rp.SimulatedPhysiology, "record", record)
    monkeypatch.setattr(ls, "TRAINING_DIR", str(tmp_path / "training_logs"))

    training, _ = build_training_split(test_cohort)
    ls.LogRegSimulation._generate_training_logs(types.SimpleNamespace(constraint=ConstraintLayer()), training)

    assert economy and strength_days, "the spies saw no physiology reading or record"
    assert strength_calls, "no strength session executed; the wiring is gone"
    assert max(strength_days) > 0
    # economy_factor is 1.0 outside the strength window and not inside it, so
    # it must take more than one value. Asserted as a set size rather than a
    # direction: the gain pushes below 1.0 and the acute cost above it, and
    # which dominates is a per-runner, per-day matter this test does not rule.
    assert len(set(economy)) > 1, sorted(set(economy))[:5]
    print(f"[strength live] {len(training)} runners x 20 "
          f"weeks: {len(economy)} readings, {len(set(economy))} distinct "
          f"economy_factor values; {len(strength_calls)} strength sessions")
