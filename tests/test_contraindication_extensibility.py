"""
A rule added to the ContraindicationEngine's registry fires, with the precedence its severity gives it, without any
change to ContraindicationEngine._evaluate_rules.

Precedence is derived at evaluation time: every absolute rule before any caution rule, registry order within a
severity (a stable sort by severity), first match wins. A rule fires when its trigger_field is True, unless it
supplies eval_fn(checkin, engine). A rule
appended to CONTRAINDICATION_RULES must fire.

Each test appends temporary rules by replacing the module's CONTRAINDICATION_RULES with the registry plus the new
rules (monkeypatch restores it). The registry itself, RULE_INPUT_FIELDS and the fail-safe are not touched. The
appended rules read banister_readiness, which no registered rule reads, or reuse new_medication with the default
predicate.
"""

import dataclasses

import pytest

from src.models.tfn import contraindication_engine as ce
from src.models.tfn.contraindication_engine import ContraindicationEngine, ContraindicationRule, DailyCheckin

# Every registered rule input at its clear value
CLEAR = {r.trigger_field: (1.0 if r.trigger_field == "acwr_value" else
                           0 if r.trigger_field == "consecutive_poor_recovery" else False)
         for r in ce.CONTRAINDICATION_RULES}

NEW_ABSOLUTE = ContraindicationRule(
    rule_id="TEST_ABSOLUTE", category="TEST", severity="absolute", action="rest",
    trigger_field="banister_readiness", message="test absolute", referral_text="",
    eval_fn=lambda c, engine: c.banister_readiness is not None
    and c.banister_readiness < engine.BANISTER_READINESS_FLOOR,
)
NEW_CAUTION = ContraindicationRule(
    rule_id="TEST_CAUTION", category="TEST", severity="caution", action="caution_rest",
    trigger_field="banister_readiness", message="test caution", referral_text="",
    eval_fn=lambda c, engine: c.banister_readiness is not None and c.banister_readiness < -4.0,
)
NEW_DEFAULT = ContraindicationRule(   # no eval_fn: fires when new_medication is True
    rule_id="TEST_DEFAULT", category="TEST", severity="absolute", action="rest",
    trigger_field="new_medication", message="test default predicate", referral_text="",
)


def _checkin(**overrides) -> DailyCheckin:
    return DailyCheckin(runner_id="bench-01", checkin_date="2009-01-01", **{**CLEAR, **overrides})


@pytest.fixture
def append(monkeypatch):
    def _append(*rules):
        monkeypatch.setattr(ce, "CONTRAINDICATION_RULES", list(ce.CONTRAINDICATION_RULES) + list(rules))
        return ContraindicationEngine()
    return _append


def test_default_predicate_composition():
    assert "eval_fn" in [f.name for f in dataclasses.fields(ContraindicationRule)]
    assert [r.rule_id for r in ce.CONTRAINDICATION_RULES if r.eval_fn is not None] == ["OVERREACH_01", "OVERREACH_02"]


def test_appended_absolute_fires_on_its_trigger(append):
    r = append(NEW_ABSOLUTE).evaluate(_checkin(banister_readiness=-9.0))
    assert (r.rule_id, r.severity, r.action) == ("TEST_ABSOLUTE", "absolute", "rest") and not r.cleared
    assert (r.record.rule_id, r.record.triggered_by) == ("TEST_ABSOLUTE", "banister_readiness")


def test_appended_absolute_silent_when_clear(append):
    r = append(NEW_ABSOLUTE).evaluate(_checkin(banister_readiness=0.0))
    assert r.cleared and r.rule_id == "none"


def test_appended_absolute_beats_caution_rules_listed_before_it(append):
    r = append(NEW_ABSOLUTE).evaluate(_checkin(banister_readiness=-9.0, new_medication=True,
                                               consecutive_poor_recovery=5))
    assert (r.rule_id, r.record.triggered_by) == ("TEST_ABSOLUTE", "banister_readiness")


def test_appended_absolute_yields_to_absolute_listed_before_it(append):
    r = append(NEW_ABSOLUTE).evaluate(_checkin(banister_readiness=-9.0, acwr_value=1.6))
    assert (r.rule_id, r.record.triggered_by) == ("OVERREACH_01", "acwr_value")


def test_appended_caution_fires_on_its_trigger(append):
    r = append(NEW_CAUTION).evaluate(_checkin(banister_readiness=-5.0))
    assert (r.rule_id, r.severity, r.action) == ("TEST_CAUTION", "caution", "caution_rest")
    assert r.record.triggered_by == "banister_readiness"


def test_appended_caution_yields_to_absolute(append):
    r = append(NEW_CAUTION).evaluate(_checkin(banister_readiness=-5.0, acwr_value=1.6))
    assert r.rule_id == "OVERREACH_01"


def test_appended_caution_yields_to_caution_listed_before_it(append):
    r = append(NEW_CAUTION).evaluate(_checkin(banister_readiness=-5.0, new_medication=True))
    assert (r.rule_id, r.record.triggered_by) == ("MEDICAL_03", "new_medication")


def test_appended_rule_with_default_predicate(append):
    engine = append(NEW_DEFAULT)
    r = engine.evaluate(_checkin(new_medication=True))
    assert (r.rule_id, r.severity, r.record.triggered_by) == ("TEST_DEFAULT", "absolute", "new_medication")
    assert engine.evaluate(_checkin(new_medication=False)).cleared
