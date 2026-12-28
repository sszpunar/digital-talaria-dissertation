"""
ContraindicationEngine._find is dormant, and this file asserts the off-state.

_evaluate_rules returns the rule object itself, so no path in src/ calls _find. It is
kept, not deleted. As a dormant component it carries a named flag, FIND_ON_EVALUATION_PATH, which defaults
off. The flag gates nothing; it declares the state, and the tests below are what make the declaration true:
evaluate() never calls _find on any rule's trigger or on the fail-safe, and no call to an attribute named _find
exists anywhere in src/.
"""

import ast
import pathlib

import pytest

from src.models.tfn import contraindication_engine as ce
from src.models.tfn.contraindication_engine import ContraindicationEngine, DailyCheckin

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"

CLEAR = {r.trigger_field: (1.0 if r.trigger_field == "acwr_value" else
                           0 if r.trigger_field == "consecutive_poor_recovery" else False)
         for r in ce.CONTRAINDICATION_RULES}
FIRE = {r.trigger_field: (1.6 if r.trigger_field == "acwr_value" else
                          5 if r.trigger_field == "consecutive_poor_recovery" else True)
        for r in ce.CONTRAINDICATION_RULES}


def find_calls(paths) -> int:
    """Calls to an attribute named _find in the given Python files (the definition is not a call)."""
    n = 0
    for p in paths:
        for node in ast.walk(ast.parse(pathlib.Path(p).read_bytes())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_find":
                n += 1
    return n


def _checkin(**overrides) -> DailyCheckin:
    return DailyCheckin(runner_id="bench-01", checkin_date="2009-01-01", **{**CLEAR, **overrides})


def test_flag_is_off():
    assert ce.FIND_ON_EVALUATION_PATH is False


def test_evaluate_never_calls_find(monkeypatch):
    calls = []
    real = ce.ContraindicationEngine._find

    def counted(self, rule_id):
        calls.append(rule_id)
        return real(self, rule_id)
    monkeypatch.setattr(ce.ContraindicationEngine, "_find", counted)
    engine = ContraindicationEngine()
    results = [engine.evaluate(_checkin())]
    results += [engine.evaluate(_checkin(**{r.trigger_field: FIRE[r.trigger_field]})) for r in ce.CONTRAINDICATION_RULES]
    results.append(engine.evaluate(_checkin(acwr_value=None)))
    assert [r.rule_id for r in results] == (["none"] + [r.rule_id for r in ce.CONTRAINDICATION_RULES]
                                            + ["UNKNOWN_INPUT"])
    assert calls == []


def test_no_find_call_in_src():
    assert find_calls(sorted(SRC.rglob("*.py"))) == 0
