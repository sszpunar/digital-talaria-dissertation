"""
test_simulation_checkin_harness.py
----------------------------------
The HARNESS is flagged, not the rules.

build_simulation_checkin supplies no symptom data, so no contraindication
rule whose trigger is a symptom field can fire in any simulation run. The
rules themselves are correct and tested elsewhere in tests/tfn/test_tfn.py.
This asserts the harness's off-state:
  - SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS is False, and the harness refuses
    to run with it True, because no symptom model exists;
  - on harness check-ins across profiles, weeks and days, with and without
    a wearable record, every symptom field is False;
  - so every rule whose trigger_field is a symptom field is unreachable.
    Those rules are counted from the registry, not listed by hand.
Do not make the rules reachable by adding symptoms to the simulator.
"""

import pytest

from src.data_gen.wearable_data import WearableSimulator
from src.models.tfn import contraindication_engine as ce

PHYSIOLOGICAL = ("acwr_value", "consecutive_poor_recovery", "banister_readiness")
NOT_INPUTS = ("runner_id", "checkin_date", "not_applicable")


def _symptom_fields():
    import dataclasses
    names = [f.name for f in dataclasses.fields(ce.DailyCheckin)]
    return [n for n in names if n not in PHYSIOLOGICAL + NOT_INPUTS]


def test_harness_supplies_no_symptoms(test_cohort, monkeypatch):
    assert ce.SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS is False
    symptoms = _symptom_fields()
    assert len(symptoms) == 16

    n = 0
    for p in test_cohort[:12]:
        for week in (1, 4, 5, 12, 20):
            for day in (1, 4, 7):
                for wearable in (None, WearableSimulator.generate(p, week_number=week, day_number=day)):
                    c = ce.build_simulation_checkin(p, week_number=week, day_number=day, wearable=wearable)
                    assert all(getattr(c, s) is False for s in symptoms), (p.runner_id, week, day)
                    n += 1

    symptom_rules = [r.rule_id for r in ce.CONTRAINDICATION_RULES if r.trigger_field in symptoms]
    other_rules = sorted(r.rule_id for r in ce.CONTRAINDICATION_RULES if r.trigger_field not in symptoms)
    assert len(ce.CONTRAINDICATION_RULES) == 18 and len(symptom_rules) == 16
    assert other_rules == ["OVERREACH_01", "OVERREACH_02"]

    monkeypatch.setattr(ce, "SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS", True)
    with pytest.raises(NotImplementedError, match="No symptom model exists"):
        ce.build_simulation_checkin(test_cohort[0], week_number=5, day_number=1)
    monkeypatch.setattr(ce, "SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS", False)
    print(f"{n} harness check-ins: all 16 symptom fields False; {len(symptom_rules)} of "
          f"{len(ce.CONTRAINDICATION_RULES)} rules read only a symptom field and cannot fire; "
          f"the flag is off and cannot be turned on")


def test_harness_supplies_no_recovery_history(test_cohort, monkeypatch):
    """The harness supplies no recovery HISTORY, so OVERREACH_02 -- which
    needs CONSECUTIVE_POOR_RECOVERY_THRESHOLD consecutive poor days -- cannot fire in simulation, and
    the check-in declares its input not applicable. The single-day proxy it replaced read the device
    readiness, which the simulated device draws around a per-profile_type mean. Asserted on real
    harness check-ins: with and without a device record, at every readiness the device gives, the field
    is None and declared not applicable, and the flag cannot be turned on."""
    assert ce.SIMULATION_CHECKIN_SUPPLIES_RECOVERY_HISTORY is False
    assert ce.ContraindicationEngine.CONSECUTIVE_POOR_RECOVERY_THRESHOLD == 5
    n = 0
    for p in test_cohort[:12]:
        for week in (1, 4, 9, 20):
            for wearable in (None, WearableSimulator.generate(p, week_number=week, day_number=1)):
                c = ce.build_simulation_checkin(p, week_number=week, day_number=1, wearable=wearable)
                assert c.consecutive_poor_recovery is None and "consecutive_poor_recovery" in c.not_applicable
                n += 1
    assert [r.rule_id for r in ce.CONTRAINDICATION_RULES if r.trigger_field == "consecutive_poor_recovery"] \
        == ["OVERREACH_02"]
    monkeypatch.setattr(ce, "SIMULATION_CHECKIN_SUPPLIES_RECOVERY_HISTORY", True)
    with pytest.raises(NotImplementedError, match="No recovery-history model exists"):
        ce.build_simulation_checkin(test_cohort[0], week_number=5, day_number=1)
    print(f"{n} harness check-ins: consecutive_poor_recovery None and not applicable; "
          f"OVERREACH_02 cannot fire in simulation; the flag is off and cannot be turned on")
