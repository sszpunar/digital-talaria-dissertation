"""
Precedence of the ContraindicationEngine when a caution rule and an absolute rule both apply.

The contract: absolute rules take precedence over caution rules. _evaluate_rules tests every absolute rule before
either caution rule; CONTRAINDICATION_RULES is not reordered (test_registry_composition_pinned pins it).
In registry order alone, a check-in carrying a new medication (MEDICAL_03, caution) and an ACWR above 1.5
(OVERREACH_01, absolute) would return the caution rule, and the audit record would name MEDICAL_03, so the ACWR
trigger would leave no trace.

Every (caution, absolute) pair is driven directly on a DailyCheckin built here, every other rule input clear. The
expected tables are written out rather than read from the registry, so a change to the registry's severities fails
this file instead of silently re-defining what it checks. UNKNOWN_INPUT is the fail-safe, caution and outside the
registry: it applies only when no rule fires, so it is not part of the precedence and is not paired here.

Nothing here calls or alters build_simulation_checkin, the SIMULATION_CHECKIN_* flags or any generator.
"""

import pytest

from src.models.tfn import contraindication_engine as ce
from src.models.tfn.contraindication_engine import ContraindicationEngine, DailyCheckin

# (rule_id, trigger_field, firing value, clear value, action)
ABSOLUTE = [
    ("CARDIAC_01",   "chest_pain_reported",       True, False, "referral"),
    ("CARDIAC_02",   "syncope_reported",          True, False, "referral"),
    ("CARDIAC_03",   "palpitations_reported",     True, False, "referral"),
    ("CARDIAC_04",   "unusual_breathlessness",    True, False, "referral"),
    ("ILLNESS_01",   "fever_reported",            True, False, "rest"),
    ("ILLNESS_02",   "vomiting_reported",         True, False, "rest"),
    ("ILLNESS_03",   "diarrhea_reported",         True, False, "rest"),
    ("ILLNESS_04",   "systemic_illness",          True, False, "rest"),
    ("INJURY_01",    "unable_to_bear_weight",     True, False, "referral"),
    ("INJURY_02",    "joint_locking_reported",    True, False, "referral"),
    ("INJURY_03",    "significant_swelling",      True, False, "referral"),
    ("INJURY_04",    "acute_sharp_pain",          True, False, "rest"),
    ("MEDICAL_01",   "recent_procedure",          True, False, "referral"),
    ("MEDICAL_02",   "pregnancy_declared",        True, False, "referral"),
    ("MEDICAL_04",   "medical_clearance_pending", True, False, "referral"),
    ("OVERREACH_01", "acwr_value",                1.6,  1.0,   "rest"),
]
CAUTION = [
    ("MEDICAL_03",   "new_medication",            True, False, "caution_rest"),
    ("OVERREACH_02", "consecutive_poor_recovery", 5,    0,     "caution_rest"),
]
CLEAR = {row[1]: row[3] for row in ABSOLUTE + CAUTION}

PAIRS = [(c, a) for c in CAUTION for a in ABSOLUTE]
PAIR_IDS = [f"{c[0]}+{a[0]}" for c, a in PAIRS]

# The measured inversion and the case registry-order evaluation would have inverted
NAMED = [(c, a) for c, a in PAIRS if (c[0], a[0]) in {("MEDICAL_03", "OVERREACH_01"), ("MEDICAL_03", "MEDICAL_04")}]
NAMED_IDS = [f"{c[0]}+{a[0]}" for c, a in NAMED]


def _checkin(**overrides) -> DailyCheckin:
    return DailyCheckin(runner_id="bench-01", checkin_date="2009-01-01", **{**CLEAR, **overrides})


def test_composition_pinned():
    rules = ce.CONTRAINDICATION_RULES
    assert sorted(r.rule_id for r in rules if r.severity == "absolute") == sorted(row[0] for row in ABSOLUTE)
    assert sorted(r.rule_id for r in rules if r.severity == "caution") == sorted(row[0] for row in CAUTION)
    assert len(rules) == len(ABSOLUTE) + len(CAUTION) == 18
    assert ce.UNKNOWN_INPUT_RULE.severity == "caution" and ce.UNKNOWN_INPUT_RULE not in rules
    assert len(NAMED) == 2


@pytest.mark.parametrize("caution, absolute", PAIRS, ids=PAIR_IDS)
def test_absolute_beats_caution(caution, absolute):
    c_id, c_field, c_fire, _, _ = caution
    a_id, a_field, a_fire, _, a_action = absolute
    r = ContraindicationEngine().evaluate(_checkin(**{c_field: c_fire, a_field: a_fire}))
    assert not r.cleared and r.triggered
    assert (r.rule_id, r.severity, r.action) == (a_id, "absolute", a_action)
    assert r.record is not None
    assert (r.record.rule_id, r.record.severity, r.record.triggered_by) == (a_id, "absolute", a_field)


@pytest.mark.parametrize("caution, absolute", NAMED, ids=NAMED_IDS)
def test_audit_log_names_the_absolute_rule(tmp_path, caution, absolute):
    c_id, c_field, c_fire, _, _ = caution
    a_id, a_field, a_fire, _, a_action = absolute
    engine = ContraindicationEngine(audit_log_dir=str(tmp_path))
    engine.evaluate(_checkin(**{c_field: c_fire, a_field: a_fire}))
    log = engine.load_audit_log("bench-01")
    assert [(x.rule_id, x.action, x.triggered_by) for x in log] == [(a_id, a_action, a_field)]
