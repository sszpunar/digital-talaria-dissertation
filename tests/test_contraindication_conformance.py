"""
Bench conformance harness for the ContraindicationEngine's 18 rules.

Each rule is driven directly, on a DailyCheckin built here, by its own trigger field with
every other rule input at a clear value: it must fire, with the severity and action below,
and it must stay silent when its field is at its clear value or absent.

Nothing here calls or alters build_simulation_checkin, the SIMULATION_CHECKIN_* flags or any
generator: it does not make a rule reachable by adding data to the simulator. The simulated
runner's check-in is unchanged, and the 16 symptom rules and OVERREACH_02 still cannot fire
in any arm run. The harness flag says the rules CANNOT fire there; this file says they WOULD
fire if given their inputs. Those are different claims.

The expected table is written out here rather than read from the registry, so a change to
the registry fails this file instead of silently re-defining what it checks.
"""

import math

import pytest

from src.models.tfn import contraindication_engine as ce
from src.models.tfn.contraindication_engine import ContraindicationEngine, DailyCheckin

# (rule_id, trigger_field, firing value, clear value, severity, action), in registry order
EXPECTED_RULES = [
    ("CARDIAC_01",   "chest_pain_reported",       True, False, "absolute", "referral"),
    ("CARDIAC_02",   "syncope_reported",          True, False, "absolute", "referral"),
    ("CARDIAC_03",   "palpitations_reported",     True, False, "absolute", "referral"),
    ("CARDIAC_04",   "unusual_breathlessness",    True, False, "absolute", "referral"),
    ("ILLNESS_01",   "fever_reported",            True, False, "absolute", "rest"),
    ("ILLNESS_02",   "vomiting_reported",         True, False, "absolute", "rest"),
    ("ILLNESS_03",   "diarrhea_reported",         True, False, "absolute", "rest"),
    ("ILLNESS_04",   "systemic_illness",          True, False, "absolute", "rest"),
    ("INJURY_01",    "unable_to_bear_weight",     True, False, "absolute", "referral"),
    ("INJURY_02",    "joint_locking_reported",    True, False, "absolute", "referral"),
    ("INJURY_03",    "significant_swelling",      True, False, "absolute", "referral"),
    ("INJURY_04",    "acute_sharp_pain",          True, False, "absolute", "rest"),
    ("MEDICAL_01",   "recent_procedure",          True, False, "absolute", "referral"),
    ("MEDICAL_02",   "pregnancy_declared",        True, False, "absolute", "referral"),
    ("MEDICAL_03",   "new_medication",            True, False, "caution",  "caution_rest"),
    ("MEDICAL_04",   "medical_clearance_pending", True, False, "absolute", "referral"),
    ("OVERREACH_01", "acwr_value",                1.6,  1.0,   "absolute", "rest"),
    ("OVERREACH_02", "consecutive_poor_recovery", 5,    0,     "caution",  "caution_rest"),
]
SYMPTOM_FIELDS = [row[1] for row in EXPECTED_RULES if row[2] is True]
RULE_IDS = [row[0] for row in EXPECTED_RULES]

# Every rule input at its clear value
CLEAR = {row[1]: row[3] for row in EXPECTED_RULES}


def _checkin(**overrides) -> DailyCheckin:
    return DailyCheckin(runner_id="bench-01", checkin_date="2009-01-01", **{**CLEAR, **overrides})


@pytest.fixture
def engine() -> ContraindicationEngine:
    return ContraindicationEngine()   # no audit directory: nothing is written


def test_registry_composition_pinned():
    rules = ce.CONTRAINDICATION_RULES
    assert len(rules) == 18 and len(SYMPTOM_FIELDS) == 16
    assert [(r.rule_id, r.trigger_field, r.severity, r.action) for r in rules] == \
        [(i, f, s, a) for i, f, _, _, s, a in EXPECTED_RULES]
    assert sum(r.trigger_field in SYMPTOM_FIELDS for r in rules) == 16
    assert ce.RULE_INPUT_FIELDS == tuple(row[1] for row in EXPECTED_RULES)
    assert ce.UNKNOWN_INPUT_RULE not in rules
    assert "UNKNOWN_INPUT" not in [r.rule_id for r in rules]


def test_all_clear_checkin_is_cleared(engine):
    r = engine.evaluate(_checkin())
    assert r.cleared and not r.triggered and r.rule_id == "none" and r.action == "proceed"


@pytest.mark.parametrize("rule_id, field, fire, clear, severity, action", EXPECTED_RULES, ids=RULE_IDS)
def test_rule_fires_on_own_trigger(engine, rule_id, field, fire, clear, severity, action):
    r = engine.evaluate(_checkin(**{field: fire}))
    assert not r.cleared and r.triggered
    assert (r.rule_id, r.severity, r.action) == (rule_id, severity, action)
    assert r.record is not None
    assert (r.record.rule_id, r.record.triggered_by) == (rule_id, field)


@pytest.mark.parametrize("rule_id, field, fire, clear, severity, action", EXPECTED_RULES, ids=RULE_IDS)
def test_rule_silent_at_clear_value(engine, rule_id, field, fire, clear, severity, action):
    r = engine.evaluate(_checkin(**{field: clear}))
    assert r.cleared and not r.triggered and r.rule_id == "none"


@pytest.mark.parametrize("rule_id, field, fire, clear, severity, action", EXPECTED_RULES, ids=RULE_IDS)
def test_rule_silent_when_field_absent(engine, rule_id, field, fire, clear, severity, action):
    # Absent is not clear: the fail-safe withholds clearance, naming the field, and the
    # rule itself does not fire. Declared not applicable, the absent field clears.
    missing = engine.evaluate(_checkin(**{field: None}))
    assert missing.rule_id == "UNKNOWN_INPUT" and missing.rule_id != rule_id
    assert not missing.cleared and missing.record.triggered_by == field
    exempt = engine.evaluate(_checkin(**{field: None, "not_applicable": (field,)}))
    assert exempt.cleared and exempt.rule_id == "none"


# OVERREACH_01's boundary: the engine matches AnomalyDetector's ACWR_DANGER and performance_predictor with
# `>=`, so it FIRES at exactly 1.5 and is silent one ulp below.
@pytest.mark.parametrize("rule_id, field, silent, fires", [
    ("OVERREACH_01", "acwr_value", math.nextafter(1.5, -math.inf), 1.5),
    ("OVERREACH_02", "consecutive_poor_recovery", 4, 5),
], ids=["OVERREACH_01", "OVERREACH_02"])
def test_threshold_boundary(engine, rule_id, field, silent, fires):
    assert engine.evaluate(_checkin(**{field: silent})).rule_id == "none"
    assert engine.evaluate(_checkin(**{field: fires})).rule_id == rule_id
