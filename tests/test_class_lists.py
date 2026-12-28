"""The declared class lists (data).

- The heuristic is a reference outside `ClassLists`: in no class list, named only
  among the configurations outside them (with the oracle and the two reference rungs).
- `ClassLists` accepts the lists (universal inside fixed, never adaptive).
- `type_blind-ll` is a study configuration, excluded and the substitute for type_blind.
- Every study configuration is named once: in the class lists or outside them.
"""

from __future__ import annotations

import json
import os

from src.evaluation import estimand as E

LISTS = os.path.join("data", "study_inputs", "class_lists.json")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _lists():
    with open(os.path.join(ROOT, LISTS), encoding="utf-8") as f:
        return json.load(f)


def _class_lists(d) -> E.ClassLists:
    return E.ClassLists(fixed=tuple(d["fixed"]), adaptive=tuple(d["adaptive"]), universal=tuple(d["universal"]),
                        talaria=tuple(d["talaria"]), excluded=tuple(d["excluded"]),
                        substitutes=tuple(tuple(p) for p in d["substitutes"]))


def test_the_heuristic_is_in_no_class_list():
    d = _lists()
    cls = _class_lists(d)
    assert "heuristic" not in cls.all_arms()
    for key in ("fixed", "adaptive", "universal", "talaria", "excluded"):
        assert "heuristic" not in d[key], key
    assert all("heuristic" not in pair for pair in d["substitutes"])
    assert "heuristic" in d["outside_class_lists"]


def test_class_lists_accepts_the_lists():
    cls = _class_lists(_lists())
    assert cls.candidates("universal") == ("type_blind",) and "type_blind" in cls.candidates("fixed")
    assert cls.with_substitute("type_blind", "type_blind-ll").candidates("fixed")[0] == "type_blind-ll"


def test_every_study_configuration_is_named_once():
    from src.simulation import replicate_matrix as M
    d = _lists()
    inside, outside = set(_class_lists(d).all_arms()), set(d["outside_class_lists"])
    assert not inside & outside
    assert inside | outside == set(M.CONFIGS)
    assert "type_blind-ll" in M.CONFIGS and "type_blind-ll" in d["excluded"]
