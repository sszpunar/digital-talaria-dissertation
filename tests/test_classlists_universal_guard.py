"""ClassLists refuses a universal realization listed in the adaptive class. The universal realizations are fixed
policies (the fixed class is their superset), so none can be adaptive. `type_blind` listed in fixed and universal
together stays accepted."""

import pytest

from src.evaluation import estimand as E


def test_a_universal_arm_in_the_adaptive_class_is_refused():
    with pytest.raises(E.RecordRefused, match="universal"):
        E.ClassLists(fixed=("logreg",), adaptive=("TFN", "type_blind"), universal=("type_blind",))


def test_a_universal_arm_only_in_the_adaptive_class_is_refused_even_with_fixed_members():
    with pytest.raises(E.RecordRefused, match="universal"):
        E.ClassLists(fixed=("logreg", "xgb-fixed"), adaptive=("heuristic",), universal=("heuristic",))


def test_the_records_lists_stay_accepted():
    # type_blind in fixed and universal, the like-for-like as its substitute
    cls = E.ClassLists(fixed=("type_blind", "logreg", "logreg-interaction", "xgb-fixed"),
                       adaptive=("TFN", "xgb", "two_tower", "sasrec", "transformer"),
                       universal=("type_blind",), talaria=("TFN",),
                       excluded=("type_blind-ll", "TFN-noG"),
                       substitutes=(("type_blind", "type_blind-ll"), ("TFN", "TFN-noG")))
    assert cls.candidates("universal") == ("type_blind",)
    assert "type_blind" in cls.candidates("fixed")
