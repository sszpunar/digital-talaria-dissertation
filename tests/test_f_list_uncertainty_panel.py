"""The f matrices' configuration list, and the uncertainty panel's arms.

The f matrices run all 25 configurations (`replicate_matrix.CONFIGS`): the command line under
--strength-aerobic-fraction, with no --configs, launches one cell for each configuration, each once (the order is the
driver's: the parallel plan puts the sequence arms first). No cell runs (the child process is a stand-in that
exits at once), so nothing is trained or simulated.

The panel's arms are study configurations, TFN and TFN-noB (TFN-noB in TFN-no-physio's place: the matrix's comment
says TFN-no-physio is TFN-noB's specification), and each keeps the gate whose record the panel reads.
"""
from __future__ import annotations

import pytest

from src.evaluation import panels as P
from src.models.tfn.tfn_recommender import ALL_CONFIGS
from src.simulation import replicate_matrix as M
from tests.test_matrix_f_side_runs import _launch


# ---------------------------------------------------------------------------
# The panel's arms
# ---------------------------------------------------------------------------

def test_every_p6_arm_is_a_study_configuration():
    assert set(P.P6_ARMS) <= set(M.CONFIGS), sorted(set(P.P6_ARMS) - set(M.CONFIGS))


def test_arms_are_tfn_and_tfn_nob():
    assert P.P6_ARMS == ("TFN", "TFN-noB")


def test_every_p6_arm_keeps_the_gate_p6_reads():
    by_label = {c.label: c for c in ALL_CONFIGS}
    for arm in P.P6_ARMS:
        assert arm in by_label, arm
        assert by_label[arm].use_safety is True, arm


# ---------------------------------------------------------------------------
# The f matrices' configuration list
# ---------------------------------------------------------------------------

def test_the_f_matrix_list_is_configs_all_25():
    assert len(M.CONFIGS) == 25 and len(set(M.CONFIGS)) == 25


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("world", ["turnover", "monotone"])
@pytest.mark.parametrize("f", ["0.3", "0.6"])
def test_an_f_matrix_launches_every_configuration(world, f, tmp_path, monkeypatch):
    launched = _launch(monkeypatch, tmp_path, ["--training-seeds", "42", "--world", world, "--central-optimum", "350",
                                               "--strength-aerobic-fraction", f])
    configs = [cmd[cmd.index("--cell") + 1] for cmd, _ in launched]
    assert sorted(configs) == sorted(M.CONFIGS) and len(configs) == len(M.CONFIGS) == 25
    for cmd, _ in launched:
        assert cmd[cmd.index("--strength-aerobic-fraction") + 1] == f
