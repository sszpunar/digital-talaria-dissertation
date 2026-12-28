"""Every runner-keyed trait label in adherence_model.py gives a distinct draw.

A runner-keyed trait is a call _execution_uniform("<label>", runner_id), the label and the runner id alone. Three
properties:
  (1) each label is read at exactly one call site in the module (a trait that reuses another's label fails here);
  (2) the draws of any two labels differ, over 2,000 runner ids (an alias inside the key function fails here, such
      as the key function aliasing "overrun_tendency" to "skip_propensity");
  (3) each trait function reads its own labels and no other.
The set of labels is read from the module's source, so a new trait is covered as soon as it is written; the expected
set is asserted beside it, so a removed trait is seen.

No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import ast
import inspect
import itertools
from collections import Counter

from src.simulation import adherence_model as am

EXPECTED = {"obligation_rate", "rounder", "unit", "skip_propensity", "makeup_tendency", "overrun_tendency",
            "bad_week_propensity"}
FUNCTIONS = {am.execution_traits: {"obligation_rate", "rounder", "unit"},
             am.skip_propensity: {"skip_propensity"},
             am.makeup_tendency: {"makeup_tendency"},
             am.overrun_tendency: {"overrun_tendency"},
             am.bad_week_propensity: {"bad_week_propensity"}}
IDS = [f"trait{i}" for i in range(2_000)]


def _sites():
    """(label, enclosing function) of every _execution_uniform(<str>, <name>) call with exactly two arguments."""
    tree = ast.parse(inspect.getsource(am))
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_execution_uniform"
                    and len(node.args) == 2 and not node.keywords
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                    and isinstance(node.args[1], ast.Name)):
                out.append((node.args[0].value, fn.name))
    return out


def test_1_each_runner_keyed_label_is_read_at_one_site():
    sites = _sites()
    counts = Counter(label for label, _ in sites)
    assert set(counts) == EXPECTED, set(counts) ^ EXPECTED
    assert all(n == 1 for n in counts.values()), {k: v for k, v in counts.items() if v != 1}


def test_2_the_draws_of_any_two_labels_differ():
    draws = {label: [am._execution_uniform(label, r) for r in IDS] for label, _ in _sites()}
    assert len(draws) == len(EXPECTED)
    for a, b in itertools.combinations(sorted(draws), 2):
        same = sum(abs(x - y) < 1e-9 for x, y in zip(draws[a], draws[b]))
        assert same < 5, (a, b, same)          # independent uniforms: about 2,000 x 2e-9 coincidences expected


def test_3_each_trait_function_reads_its_own_labels(monkeypatch):
    real = am._execution_uniform
    for fn, want in FUNCTIONS.items():
        seen = []

        def record(*parts):
            seen.append(parts)
            return real(*parts)

        monkeypatch.setattr(am, "_execution_uniform", record)
        for r in IDS[:200]:
            fn(r)
        monkeypatch.setattr(am, "_execution_uniform", real)
        assert {p[0] for p in seen} == want, (fn.__name__, {p[0] for p in seen})
        assert all(len(p) == 2 and p[1] in IDS for p in seen), fn.__name__
    assert set().union(*FUNCTIONS.values()) == EXPECTED
