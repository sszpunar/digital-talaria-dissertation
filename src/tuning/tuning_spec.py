"""
tuning_spec.py
-----------
Equal tuning's constants, and the method that drew them.

  - the arms tuned (ARMS), each in one family (ARM_FAMILY);
  - eight settings per family, the same for every arm in the family and every member. Draw 1 is the arm's current
    default (DEFAULTS). Draws 2 to 8 come from numpy.random.default_rng([TUNING_SEED, family]), TUNING_SEED = 9311, in
    the order and ranges RANGES states, drawn once before any trial (FILED_DRAWS);
  - per member (world x C), once, at training seed 42 (TRIAL_SEED; MEMBERS).

FILED_DRAWS is a literal. It was produced by draw_family() in two separate processes whose outputs agreed byte for
byte. The harness reads settings only from FILED_DRAWS and DEFAULTS (settings()); draw_family() is the method that
drew them, kept so a test can show the literal is what the method gives, and is never called by the harness.

The logarithms and exponentials are math.log and math.exp (Python's float functions). The alternative, numpy's
np.log and np.exp, gave the same bytes for every value, so the choice moves nothing.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

TUNING_SEED = 9311
TRIAL_SEED = 42                      # every trial, every arm, every member, at training seed 42
N_SETTINGS = 8                       # draw 1 (the default) and draws 2 to 8

TREES, LOGISTIC, NEURAL = 0, 1, 2
FAMILY_NAMES = {TREES: "trees", LOGISTIC: "logistic", NEURAL: "neural"}

# Every learned plan-maker that governs or is a class member. "TFN" is TFN's scorer; every TFN-derived
# configuration that trains the scorer trains at TFN's selected setting (tuning_harness.TFN_ROWS).
ARMS: Tuple[str, ...] = ("logreg", "logreg-interaction", "xgb", "xgb-fixed",
                         "two_tower", "sasrec", "transformer", "TFN")
ARM_FAMILY: Dict[str, int] = {
    "xgb": TREES, "xgb-fixed": TREES,
    "logreg": LOGISTIC, "logreg-interaction": LOGISTIC,
    "two_tower": NEURAL, "sasrec": NEURAL, "transformer": NEURAL, "TFN": NEURAL,
}
TENSORFLOW_ARMS: Tuple[str, ...] = ("sasrec", "transformer", "two_tower")   # the Keras arms

# The ranges: per family, each parameter in the order it is drawn within a draw.
RANGES: Dict[int, Tuple[Tuple[str, str, Tuple[Any, ...]], ...]] = {
    TREES: (
        ("max_depth", "integers", (3, 9)),
        ("learning_rate", "log_uniform", (0.01, 0.2)),
        ("n_estimators", "integers_times_50", (2, 17)),
        ("min_child_weight", "integers", (1, 11)),
    ),
    LOGISTIC: (
        ("C", "log_uniform", (0.001, 100.0)),
    ),
    NEURAL: (
        ("dropout", "uniform", (0.0, 0.3)),
        ("width_multiplier", "choice_index", (0.5, 1.0, 2.0)),
    ),
}

# Draw 1: each arm's current default. A test checks every
# value against the arm's own constants.
DEFAULTS: Dict[str, Dict[str, Any]] = {
    "xgb": {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 400, "min_child_weight": 3},
    "xgb-fixed": {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 400, "min_child_weight": 3},
    "logreg": {"C": 1.0},
    "logreg-interaction": {"C": 1.0},
    "two_tower": {"dropout": 0.2, "width_multiplier": 1.0},
    "sasrec": {"dropout": 0.1, "width_multiplier": 1.0},
    "transformer": {"dropout": 0.1, "width_multiplier": 1.0},
    "TFN": {"dropout": 0.1, "width_multiplier": 1.0},
}


def draw_family(family: int) -> List[Dict[str, Any]]:
    """The method that drew draws 2 to 8 of one family, from default_rng([TUNING_SEED, family]). Not called
    by the harness, which reads FILED_DRAWS."""
    rng = np.random.default_rng([TUNING_SEED, family])
    out: List[Dict[str, Any]] = []
    for _ in range(N_SETTINGS - 1):
        s: Dict[str, Any] = {}
        for name, kind, args in RANGES[family]:
            if kind == "integers":
                s[name] = int(rng.integers(args[0], args[1]))
            elif kind == "integers_times_50":
                s[name] = 50 * int(rng.integers(args[0], args[1]))
            elif kind == "log_uniform":
                s[name] = float(math.exp(float(rng.uniform(math.log(args[0]), math.log(args[1])))))
            elif kind == "uniform":
                s[name] = float(rng.uniform(args[0], args[1]))
            elif kind == "choice_index":
                s[name] = float(args[int(rng.integers(0, len(args)))])
            else:
                raise ValueError(f"unknown draw kind {kind!r}")
        out.append(s)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# draw_family(0), (1), (2), run in two separate processes with byte-identical output; the values below are those
# outputs, written as float.hex so the bytes are the drawn doubles.
# ---------------------------------------------------------------------------------------------------------------------
FILED_DRAWS: Dict[int, Tuple[Mapping[str, Any], ...]] = {
    TREES: (
        {"max_depth": 6, "learning_rate": float.fromhex("0x1.873e8748fc959p-3"), "n_estimators": 800, "min_child_weight": 10},   # draw 2: max_depth=6, learning_rate=0.19103723231780625, n_estimators=800, min_child_weight=10
        {"max_depth": 7, "learning_rate": float.fromhex("0x1.da6a6c47c384cp-4"), "n_estimators": 350, "min_child_weight": 10},   # draw 3: max_depth=7, learning_rate=0.11582414910319122, n_estimators=350, min_child_weight=10
        {"max_depth": 4, "learning_rate": float.fromhex("0x1.f0fb53b31f81ap-5"), "n_estimators": 750, "min_child_weight": 2},   # draw 4: max_depth=4, learning_rate=0.06066671702954825, n_estimators=750, min_child_weight=2
        {"max_depth": 5, "learning_rate": float.fromhex("0x1.5ff828b79f79ep-6"), "n_estimators": 600, "min_child_weight": 3},   # draw 5: max_depth=5, learning_rate=0.021482505572286585, n_estimators=600, min_child_weight=3
        {"max_depth": 4, "learning_rate": float.fromhex("0x1.7b831af25481ap-3"), "n_estimators": 300, "min_child_weight": 3},   # draw 6: max_depth=4, learning_rate=0.1853086571887282, n_estimators=300, min_child_weight=3
        {"max_depth": 3, "learning_rate": float.fromhex("0x1.2792cc902c6f3p-6"), "n_estimators": 550, "min_child_weight": 1},   # draw 7: max_depth=3, learning_rate=0.018040370720604448, n_estimators=550, min_child_weight=1
        {"max_depth": 3, "learning_rate": float.fromhex("0x1.19ac5cb4a3b32p-5"), "n_estimators": 800, "min_child_weight": 2},   # draw 8: max_depth=3, learning_rate=0.03438394648138966, n_estimators=800, min_child_weight=2
    ),
    LOGISTIC: (
        {"C": float.fromhex("0x1.e6381a64cbcf3p+5")},   # draw 2: C=60.777394092054145
        {"C": float.fromhex("0x1.496c9d301c0edp+6")},   # draw 3: C=82.35606837435962
        {"C": float.fromhex("0x1.889aa65ce8489p+2")},   # draw 4: C=6.13443907807335
        {"C": float.fromhex("0x1.94a1652cd23f8p-1")},   # draw 5: C=0.7902938477719763
        {"C": float.fromhex("0x1.6285ce9a55744p+3")},   # draw 6: C=11.078833867486203
        {"C": float.fromhex("0x1.3cedf2a747608p-7")},   # draw 7: C=0.009671920283433458
        {"C": float.fromhex("0x1.3a363f75957f8p+1")},   # draw 8: C=2.4547805141582977
    ),
    NEURAL: (
        {"dropout": float.fromhex("0x1.6baa09ce270e7p-4"), "width_multiplier": float.fromhex("0x1.0000000000000p-1")},   # draw 2: dropout=0.08878520803631638, width_multiplier=0.5
        {"dropout": float.fromhex("0x1.d9989f2c30aeep-4"), "width_multiplier": float.fromhex("0x1.0000000000000p+0")},   # draw 3: dropout=0.11562406708530279, width_multiplier=1.0
        {"dropout": float.fromhex("0x1.0d2fe0111358dp-5"), "width_multiplier": float.fromhex("0x1.0000000000000p+0")},   # draw 4: dropout=0.03285974276569013, width_multiplier=1.0
        {"dropout": float.fromhex("0x1.9fccce83c9fa9p-6"), "width_multiplier": float.fromhex("0x1.0000000000000p-1")},   # draw 5: dropout=0.025378419565782604, width_multiplier=0.5
        {"dropout": float.fromhex("0x1.586f507101680p-5"), "width_multiplier": float.fromhex("0x1.0000000000000p+1")},   # draw 6: dropout=0.042045266258395664, width_multiplier=2.0
        {"dropout": float.fromhex("0x1.aeba42b4d5835p-3"), "width_multiplier": float.fromhex("0x1.0000000000000p-1")},   # draw 7: dropout=0.21031620134698562, width_multiplier=0.5
        {"dropout": float.fromhex("0x1.c95c4144cc5e7p-3"), "width_multiplier": float.fromhex("0x1.0000000000000p+1")},   # draw 8: dropout=0.22332049361425207, width_multiplier=2.0
    ),
}


def settings(arm: str) -> List[Dict[str, Any]]:
    """The arm's eight settings, draw 1 first: DEFAULTS[arm], then FILED_DRAWS[family]. Reads only the constants."""
    if arm not in ARM_FAMILY:
        raise ValueError(f"the arms tuned are {ARMS}; not {arm!r}")
    filed = FILED_DRAWS.get(ARM_FAMILY[arm])
    if filed is None or len(filed) != N_SETTINGS - 1:
        raise RuntimeError(f"the draws for family {ARM_FAMILY[arm]} are missing")
    return [dict(DEFAULTS[arm])] + [dict(s) for s in filed]


def setting(arm: str, draw: int) -> Dict[str, Any]:
    """Draw `draw` (1 to 8) of the arm's settings."""
    if not 1 <= int(draw) <= N_SETTINGS:
        raise ValueError(f"draw {draw} is not 1 to {N_SETTINGS}")
    return settings(arm)[int(draw) - 1]
