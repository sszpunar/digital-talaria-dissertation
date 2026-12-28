"""ClassLists refuses a universal realization that is not also in the fixed class. The governing fixed class is the
superset of the universal realizations ("superset maximum"), so `universal_split` = P_U - P_F always has U inside F.
The other half (a universal arm in the adaptive class is refused) is tested in
`tests/test_classlists_universal_guard.py`."""

import pytest

from src.evaluation import estimand as E


def test_a_universal_arm_outside_the_fixed_class_is_refused():
    with pytest.raises(E.RecordRefused, match="universal"):
        E.ClassLists(fixed=("logreg",), adaptive=("TFN",), universal=("type_blind",))


def test_one_universal_arm_outside_fixed_is_refused_beside_one_inside():
    with pytest.raises(E.RecordRefused, match="universal"):
        E.ClassLists(fixed=("type_blind", "logreg"), adaptive=("TFN",), universal=("type_blind", "other_blind"))


def test_the_records_assignment_is_accepted_and_no_universal_list_is_accepted():
    cls = E.ClassLists(fixed=("type_blind", "logreg"), adaptive=("TFN",), universal=("type_blind",))
    assert cls.candidates("universal") == ("type_blind",)
    assert E.ClassLists(fixed=("logreg",), adaptive=("TFN",)).universal == ()
