"""
tfn_recommender.py
------------------
Digital Talaria – Talaria Fusion Network (TFN)
Seven-Component Assembler — Single Unified Pipeline

Assembles all TFN components into a unified recommender with ablation flag
support. The ablation study is leave-one-out: the complete architecture, one
configuration per separable component with that component removed (each
reported as a paired delta against the complete architecture), and the
Banister-only model as a floor reference:

    TFN                : Complete architecture (all seven components)
    TFN-noB            : - Banister physiological state encoder
    TFN-noG            : - Graph attention encoder
    TFN-noUq           : - MC Dropout uncertainty quantification
    TFN-noMh           : - Multi-head cross-attention (single-head scorer)
    TFN-noS            : - Clinical safety gate
    TFN-noA            : - The scorer's attention gate (held at α = 1)
    TFN-B              : Banister readiness heuristic only (floor reference)
                         -- not a learned model: a rule on one scalar, the
                         Banister readiness r of the log history. r > 0 picks
                         the first maximum-RPE candidate, r < 0 the first
                         minimum-RPE candidate, and r == 0 the first non-rest
                         candidate whatever its RPE. r is exactly 0 on an empty
                         history, so every run's week 1 is the third branch
                         (select_plan, use_scorer=False).

The cross-attention scorer (C) has no leave-one-out configuration:
use_scorer=False also disables everything that feeds or wraps the scorer,
so it does not isolate that component. TFN-noA removes what makes the
scorer cross-attention, its gate α = sigmoid(Q · K / √d), and keeps the
rest of the network. There is no TFN-noW: it removed the wearable from the
rest of the network. There is no TFN-noW: it would remove the wearable from the
scorer's runner context, which ablates an input, not a mechanism.

THE WEARABLE CHANNELS ARE CLOSED. The Banister encoder reads the log only, not
the device record: a readiness score from the device would be a channel to the
generator's hidden type (the simulated device draws readiness around a
per-profile_type mean), and a device TRIMP is a value generated from the profile
and the week, not from any logged session. So use_wearable switches nothing and
the "W" component does not exist; the flag is kept, inert and outside every
label. tests/test_value_property_leak.py asserts that no device field
outside the safety gate's view reaches any model input.

The simulated runner still receives the full wearable in every
configuration (its adherence reads the device HRV and readiness), and the
simulations still hand it to select_plan. TFN's safety gate reads ONE block
of it, cumulative_load, through gate_device_record(): the device ACWR, which
the generator draws independently of profile_type and of the log. It is the
gate's one live device input (OVERREACH_01; the anomaly detector's ACWR
check prefers it). It is NOT a log quantity either. Without any device record the check-in
lacks ACWR and the engine's fail-safe would leave every check-in from week
5 uncleared, routing every such week to the lowest-RPE active candidate
(the gate cannot prescribe rest: select_plan).

In a study run (STUDY_LOAD_RATIO_RULES_ACT) the gate's view
keeps no device block, so the device ACWR is closed, and in the same step the
three load-ratio rules are dormant: OVERREACH_01, and the anomaly detector's
ACWR_DANGER and ACWR_WARNING with its log fallback. They are dormant in the study, because the only load-ratio input they can read is fabricated; the product's gate is unchanged.

Multi-task scoring is not a component of any configuration. Its injury and
overtraining heads had no labels (the simulator produces no injury, and the
overtraining proxy is a rule on the adherence label itself), so they were
never trained and nothing read them. Every scorer trains on the adherence
score alone. multitask_scorer.MultitaskCrossAttentionScorer and
multihead_scorer.MultiheadMultitaskScorer remain, unused, for an environment
that supplies those labels.

The scorer's runner context is 58-dimensional (RUNNER_CONTEXT_DIM). Its last 9
are the parity features (src/data_gen/parity_features.py) at the row's read
day, in every configuration and under no flag. The first 49 are the
Banister state (3, unclipped), the graph embedding (32; trained end to end
in src/models/tfn/graph_encoder.py) and the runner's 14
profile features (PROFILE_FEATURE_DIM). These are the graph encoder's 11
continuous node features, min-max-normalized with the graph pool's
statistics exactly as the graph encoder normalizes them, then experience
level (3) one-hot in place of the one code the graph encoder uses.
profile_type is deliberately absent: it is the generative latent, and
feeding it to the scorer is leakage. Do not restore it.
The wearable's type-correlated channel is closed: no TFN
component reads the device record's recovery, sleep or training-load blocks.
The profile features have no flag of
their own: they are present whenever the scorer is, in every configuration
with a scorer. The scorer z-scores every context dimension and plan feature
with its own training rows' statistics (cross_attention_scorer). Neither
its training contexts nor its selection contexts read any device record.

References:
    Banister et al. (1975)     — physiological state encoder
    Velickovic et al. (2018)   — graph attention networks
    Vaswani et al. (2017)      — attention mechanism
    Gal & Ghahramani (2016)    — MC Dropout
    Gabbett (2016)             — injury risk and workload
    Caruana (1997)             — multi-task learning
"""

from __future__ import annotations

import dataclasses
import json
import os
import numpy as np
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Tuple

from src.data_gen.training_load import is_running
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import require_profiles
from src.data_gen.performance_log import PerformanceLog, proposed_plan
from src.data_gen.log_store import LogStore
from src.data_gen.wearable_data import WearableData, simulated_date
from src.data_gen.validation_runners import validation_runners
from src.models.tfn.banister_encoder import BanisterEncoder
from src.models.tfn.graph_encoder import (
    GraphEncoder, GRAPH_OUT_DIM, GRAPH_IN_DIM, _build_feature_matrix,
    EXPERIENCE_VOCAB, GRAPH_FILE, response_rows,
)
from src.simulation import run_world   # the world graph.npz records
from src.models.tfn.cross_attention_scorer import (
    CrossAttentionScorer,
    _one_hot,
    _plan_features,
    RUNNER_CONTEXT_DIM,
)
from src.models.tfn.multihead_scorer import MultiheadCrossAttentionScorer
from src.models.tfn.uncertainty import MCDropoutWrapper, UncertaintyResult
from src.models.tfn.anomaly_detector import AnomalyDetector, AnomalyResult
from src.models.tfn import anomaly_detector as _anomaly_detector   # NON_CRITICAL_RESULTS_ACT, read at the call
# GRAPH_HIDDEN and the scorer's DROPOUT_RATE are read at the call, where
# the tuning hook sets them (src/tuning/tuning_harness.py)
from src.models.tfn import graph_encoder as _graph_encoder
from src.models.tfn import cross_attention_scorer as _cross_attention_scorer
# The tuning hook: the harness records TFN's setting here when it applies it in a trial's or a study-run cell's own
# process, for TFN and every TFN-derived configuration. None otherwise.
TUNING_SETTING = None
from src.models.tfn.contraindication_engine import ContraindicationEngine, build_simulation_checkin


# ---------------------------------------------------------------------------
# Ablation configuration
# ---------------------------------------------------------------------------

# Component codes in flag order, used to build each configuration's label
COMPONENT_CODES: Tuple[Tuple[str, str], ...] = (
    ("use_banister",    "B"),
    ("use_graph",       "G"),
    ("use_scorer",      "C"),
    ("use_attention",   "A"),
    ("use_uncertainty", "Uq"),
    ("use_multihead",   "Mh"),
    ("use_safety",      "S"),
)


@dataclass
class TFNConfig:
    """
    Ablation configuration for the Talaria Fusion Network.

    Leave-one-out convention:
        TFN:       all flags True  (complete)
        TFN-noX:   TFN with component X's flag False
        TFN-B:     use_banister=True, all others False  (floor reference)
                   -- a rule on one scalar, not a learned model: Banister
                   readiness r > 0 picks the first maximum-RPE candidate,
                   r < 0 the first minimum-RPE candidate, r == 0 (every
                   run's week 1) the first non-rest candidate.
    """
    use_banister:    bool = True
    use_graph:       bool = True
    use_scorer:      bool = True
    use_attention:   bool = True
    use_uncertainty: bool = True
    # INERT: the encoder reads no device record,
    # so this flag switches nothing. There is no TFN-noW and no W in
    # COMPONENT_CODES; the flag is in
    # no label, so TFNConfig(use_wearable=False) is labeled TFN.
    use_wearable:    bool = True
    use_multihead:   bool = True
    use_safety:      bool = True

    @classmethod
    def tfn_b(cls) -> "TFNConfig":
        return cls(use_banister=True, use_graph=False, use_scorer=False,
                   use_attention=False, use_uncertainty=False, use_wearable=False,
                   use_multihead=False, use_safety=False)

    @classmethod
    def tfn(cls) -> "TFNConfig":
        return cls(use_banister=True, use_graph=True, use_scorer=True,
                   use_attention=True, use_uncertainty=True, use_wearable=True,
                   use_multihead=True, use_safety=True)

    @classmethod
    def tfn_no_banister(cls) -> "TFNConfig":
        return cls(use_banister=False)

    @classmethod
    def tfn_no_graph(cls) -> "TFNConfig":
        return cls(use_graph=False)

    @classmethod
    def tfn_no_uncertainty(cls) -> "TFNConfig":
        return cls(use_uncertainty=False)

    @classmethod
    def tfn_no_multihead(cls) -> "TFNConfig":
        return cls(use_multihead=False)

    @classmethod
    def tfn_no_safety(cls) -> "TFNConfig":
        return cls(use_safety=False)

    @classmethod
    def tfn_no_attention(cls) -> "TFNConfig":
        return cls(use_attention=False)

    @property
    def label(self) -> str:
        """
        Label for this flag combination, unique across all combinations of
        the COMPONENT_CODES flags. use_wearable is not one of them (inert), so it does not enter the label.
        Names the data and model directories.

            TFN             all flags True
            TFN-B           tfn_b()
            TFN-no<codes>   otherwise: the codes of the False flags in
                            COMPONENT_CODES order, e.g. TFN-noMh, TFN-noUqS
        """
        disabled = "".join(
            code for flag, code in COMPONENT_CODES if not getattr(self, flag)
        )
        if not disabled:
            return "TFN"
        if self == TFNConfig.tfn_b():
            return "TFN-B"
        return f"TFN-no{disabled}"


# Leave-one-out set: the complete architecture, one configuration per
# separable component with that component removed, and the floor reference
ALL_CONFIGS: List[TFNConfig] = [
    TFNConfig.tfn(),
    TFNConfig.tfn_no_banister(),
    TFNConfig.tfn_no_graph(),
    TFNConfig.tfn_no_uncertainty(),
    TFNConfig.tfn_no_multihead(),
    TFNConfig.tfn_no_safety(),
    TFNConfig.tfn_no_attention(),
    TFNConfig.tfn_b(),
]

ALL_LABELS: List[str] = [c.label for c in ALL_CONFIGS]


# The column of _extract_node_features that is a category code:
# experience level (10). The scorer gets it one-hot instead.
PROFILE_CODE_COLUMNS = (10,)
PROFILE_FEATURE_DIM  = (GRAPH_IN_DIM - len(PROFILE_CODE_COLUMNS)
                        + len(EXPERIENCE_VOCAB))   # 26

# Guard the one dimension that cannot be derived where it is defined.
#
# `cross_attention_scorer` hardcodes RUNNER_CONTEXT_DIM because deriving it
# there would import this module, which imports it. So the check lives here,
# at import time: a change to GRAPH_IN_DIM that is not reflected in the
# scorer fails immediately with an explanatory message instead of surfacing
# as an opaque matmul size error inside an attention head.
_DERIVED_CONTEXT_DIM = 3 + GRAPH_OUT_DIM + PROFILE_FEATURE_DIM + pf.N_PARITY_FEATURES
assert RUNNER_CONTEXT_DIM == _DERIVED_CONTEXT_DIM, (
    f"RUNNER_CONTEXT_DIM is {RUNNER_CONTEXT_DIM} but the runner context is "
    f"Banister(3) + graph({GRAPH_OUT_DIM}) + profile({PROFILE_FEATURE_DIM}) "
    f"+ parity({pf.N_PARITY_FEATURES}) "
    f"= {_DERIVED_CONTEXT_DIM}. Update RUNNER_CONTEXT_DIM in "
    f"cross_attention_scorer.py."
)


def profile_features_by_runner(
    profiles: List[RunnerProfile],
    pool:     Optional[List[RunnerProfile]] = None,
) -> Dict[str, np.ndarray]:
    """
    Each runner's PROFILE_FEATURE_DIM (26) profile features for the scorer's
    runner context, by runner_id:

    - the 23 continuous features (gender's code is one of them, read as the
      baselines read it) of _extract_node_features, min-max-
      normalized with the pool's per-feature minimum and maximum, value
      for value as GraphEncoder.fit(profiles, pool) normalizes them;
    - then experience level (3) one-hot, in place of the code
      (PROFILE_CODE_COLUMNS) the graph encoder uses.

    pool defaults to profiles, as in GraphEncoder.fit.
    """
    X, index = _build_feature_matrix(
        profiles, reference=list(profiles) if pool is None else list(pool)
    )
    continuous = np.delete(np.arange(GRAPH_IN_DIM), PROFILE_CODE_COLUMNS)
    by_id      = {p.runner_id: p for p in profiles}
    return {
        runner_id: np.concatenate([
            X[i, continuous],
            _one_hot(by_id[runner_id].preferences.experience_level, list(EXPERIENCE_VOCAB)),
        ]).astype(np.float32)
        for runner_id, i in index.items()
    }


# the held-out runners a trained scorer's recommender saves beside scorer.npz, for load()
HELD_OUT_FILE = "held_out_runners.json"


def pool_without(
    profiles:   List[RunnerProfile],
    graph_pool: Optional[List[RunnerProfile]],
    held_out:   FrozenSet[str],
) -> Optional[List[RunnerProfile]]:
    """
    The pool the graph encoder and profile_features_by_runner are fitted on
    graph_pool (default profiles) without the held-out
    runners, who are then attached to it, as evaluation runners are. With
    no held-out runner (a configuration with no scorer, TFN-B) graph_pool
    is returned as given.
    """
    if not held_out:
        return graph_pool
    pool = [p for p in (profiles if graph_pool is None else graph_pool) if p.runner_id not in held_out]
    if not pool:
        raise ValueError("every graph pool runner is held out")
    return pool


def require_log_runners_are_pool(
    log_runners: Iterable[str],
    graph_pool:  List[RunnerProfile],
) -> None:
    """
    With the graph block, the runners whose logs
    train the scorer are exactly graph_pool's runners. GraphEncoder's
    response table (R, and each pool runner's leave-one-out table) is built
    from the pool runners' rows, and the scorer's rows are every log
    runner's, so the two are the same rows only when the sets are equal.
    Every study driver makes them equal.

    Raises:
        ValueError: if a log runner is not in graph_pool, or a graph_pool
            runner has no log.
    """
    logs = set(log_runners)
    pool = {p.runner_id for p in graph_pool}
    if logs != pool:
        raise ValueError(
            "with the graph block, the log runners must be graph_pool's runners: "
            f"logs outside the pool {sorted(logs - pool)[:5]}, pool runners without logs {sorted(pool - logs)[:5]}")


# The one block of the device record TFN's safety gate reads. cumulative_load carries the device ACWR, which
# WearableSimulator draws after a fixed number of draws from a seed keyed on
# runner, week and day, so it does not depend on profile_type. The
# recovery and sleep blocks are drawn around per-profile_type means, and
# the training-load block is generated from the profile and the week, not the
# log: the gate reads neither.
GATE_DEVICE_BLOCKS: Tuple[str, ...] = ("cumulative_load",)


# THE STUDY CONFIGURATION OF TFN'S SAFETY GATE. In a study run:
#   - the device load signal is closed at its single access point: the gate's
#     view of the device record keeps GATE_DEVICE_BLOCKS_STUDY, no block, so the
#     device ACWR reaches no reader (gate_device_record);
#   - in the same step, the three load-ratio rules are dormant: the engine's
#     OVERREACH_01 (contraindication_engine.LOAD_RATIO_RULE_IDS) and the
#     detector's ACWR_DANGER and ACWR_WARNING, with its log fallback
#     (anomaly_detector.LOAD_RATIO_ANOMALY_TYPES).
# Both together: closing the device alone would leave every check-in from week
# 5 uncleared for lacking an ACWR, and flagging fewer rules would hand the
# detector's log fallback the read. The rules are dormant in the study, because the only load-ratio input they can read is fabricated; the product's gate is unchanged:
# TFNRecommender() and its train() and load() build the gate as before
# (load_ratio_rules_act=True, the default). Every study driver constructs TFN
# with load_ratio_rules_act=STUDY_LOAD_RATIO_RULES_ACT, read at construction:
# tfn_simulation.TFNConfigSimulation, tfn_no_constraint_simulation's and
# tfn_no_fitness_simulation's _train, and tfn_no_physio_simulation's
# TFNNoPhysioSimulation (TFNNoPhysioRecommender). Off (False) is the study's
# configuration; on would give a study run the product's gate. TFN's selections
# change with it. Asserted in
# tests/test_tfn_load_ratio_dormant.py.
STUDY_LOAD_RATIO_RULES_ACT: bool = False
GATE_DEVICE_BLOCKS_STUDY: Tuple[str, ...] = ()


# THE GATE'S DEVICE HISTORY: a dormancy flag.
# RECOVERY_DEFICIT needs RECOVERY_DEFICIT_DAYS readiness readings and HRV_DEPRESSION
# MIN_HISTORY_FOR_STATS HRV values, both read from the detector's wearable_history.
# Neither can fire at this gate, for TWO INDEPENDENT CAUSES, either sufficient alone:
#   (i)  The history is ONE record. Each simulation hands select_plan the week's
#        single device record, and the gate passes it on as [device].
#        THIS FLAG DOCUMENTS (i), and only (i).
#   (ii) That record is gate_device_record's view: the recovery and sleep blocks
#        are None (GATE_DEVICE_BLOCKS), so it carries no
#        readiness and no HRV. (ii) is a closed leak, not a dormancy -- those
#        blocks are drawn around per-profile_type means -- and it is
#        documented by GATE_DEVICE_BLOCKS, not by this flag.
# So this flag alone cannot wake either check. The checks are working, tested
# code and are not disabled here. Off (False) is the current behavior; on
# raises, because no multi-record device history exists in the simulation, and
# supplying one is not a route this study may take.
GATE_SUPPLIES_DEVICE_HISTORY: bool = False


def gate_wearable_history(device: Optional[WearableData]) -> Optional[List[WearableData]]:
    """The detector's wearable_history at TFN's safety gate: the week's one record, or None.
    See GATE_SUPPLIES_DEVICE_HISTORY."""
    if GATE_SUPPLIES_DEVICE_HISTORY:
        raise NotImplementedError(
            "GATE_SUPPLIES_DEVICE_HISTORY is on, and no simulation supplies a multi-record device "
            "history: the gate hands the detector one record (cause (i)). Turning this on would not "
            "wake RECOVERY_DEFICIT or HRV_DEPRESSION anyway: GATE_DEVICE_BLOCKS strips the recovery "
            "and sleep blocks they read (cause (ii))."
        )
    return [device] if device is not None else None


def gate_device_record(wearable: Optional[WearableData],
                       load_ratio_rules_act: bool = True) -> Optional[WearableData]:
    """
    The device record as TFN's safety gate reads it: the same record with
    every sub-schema outside GATE_DEVICE_BLOCKS set to None. None stays None.
    With load_ratio_rules_act False (a study run, STUDY_LOAD_RATIO_RULES_ACT,
    the blocks kept are GATE_DEVICE_BLOCKS_STUDY, none: the device
    ACWR is closed here, at its single access point.
    """
    if wearable is None:
        return None
    blocks = GATE_DEVICE_BLOCKS if load_ratio_rules_act else GATE_DEVICE_BLOCKS_STUDY
    return dataclasses.replace(
        wearable,
        **{f: None for f in ("recovery", "sleep", "training_load", "cumulative_load")
           if f not in blocks},
    )


def build_safety_gate(load_ratio_rules_act: bool = True) -> Tuple[ContraindicationEngine, AnomalyDetector]:
    """The gate's engine and detector, as both TFN gate sites' train() and
    TFNRecommender.load() build them: no audit directory, so records are
    returned, not written; the load-ratio rules acting (True, the product's
    gate) or dormant (False, the study's; STUDY_LOAD_RATIO_RULES_ACT)."""
    return (ContraindicationEngine(load_ratio_rules_act=load_ratio_rules_act),
            AnomalyDetector(load_ratio_rules_act=load_ratio_rules_act))


def gate_routes(anomaly: AnomalyResult) -> bool:
    """Whether the detector's result routes the week at a TFN gate site: on
    requires_rest (critical severity) alone. An alert or a warning routes
    nothing (anomaly_detector.NON_CRITICAL_RESULTS_ACT), and the flag
    raises when on, because no action for one is wired."""
    if _anomaly_detector.NON_CRITICAL_RESULTS_ACT:
        raise NotImplementedError(
            "NON_CRITICAL_RESULTS_ACT is on, and no action for an alert or a warning is wired at TFN's gate: "
            "it routes on requires_rest alone. Promoting a non-critical result to act is "
            "(promotion and re-thresholding are one decision)."
        )
    return anomaly.requires_rest


def record_gate(recommender, runner_id: str, week: int, rule: Optional[str]) -> None:
    """Safety-check downgrades: at each gate site, the rule that routed this
    runner's week to the easiest session (the engine's rule_id, or the detector's anomaly_type), or None when the
    gate let the week through. Kept on the recommender as `gate_log[(runner_id, week)]`; read after week 20 by
    race_day_record.write, and by nothing in selection."""
    recommender.__dict__.setdefault("gate_log", {})[(str(runner_id), int(week))] = rule


class PickUncertainty(NamedTuple):
    """The MC-dropout result select_plan already computed for
    the candidate it picked, and the pick's (activity, RPE target)."""
    mean_score: float
    std_score: float
    activity: str
    rpe: int


def record_uncertainty(recommender, runner_id: str, week: int, result: Optional[UncertaintyResult],
                       pick: Optional[dict]) -> None:
    """A write-only record of the MC-dropout (mean, spread)
    select_plan already computed for this runner-week's pick, kept on the recommender as
    `uq_log[(runner_id, week)]`, as `record_gate` keeps `gate_log`. None when nothing was scored (the gate routed the
    week, or no candidate was scored). Kept only where the wrapper acts (use_uncertainty with a wrapper): every
    TFNRecommender so configured, that is TFN, TFN-noB, TFN-noG, TFN-noMh, TFN-noS, TFN-noA and TFN-replicate, and the
    TFN-no-fitness and TFN-no-constraint drivers, which build one; not TFN-noUq, TFN-B, or TFN-no-physio (its own
    recommender class, outside the matrix). It makes no predict call and draws nothing: it stores the
    result of the one call that scored the pick. Read after week 20 by race_day_record.write, and by nothing in
    selection, training or calibration. It touches TFN's code path (select_plan).

    The record never raises where selection does not (as record_gate's caller): it copies what the result
    and the pick carry, a field either lacks as None, and converts nothing. A malformed entry is refused when the
    file is written (descriptive_measures), not here."""
    if not (getattr(getattr(recommender, "config", None), "use_uncertainty", False)
            and getattr(recommender, "uq_wrapper", None) is not None):
        return
    entry = None
    if result is not None and pick is not None:
        entry = PickUncertainty(mean_score=getattr(result, "mean_score", None),
                                std_score=getattr(result, "std_score", None),
                                activity=pick.get("prescribed_activity_type"),
                                rpe=pick.get("prescribed_rpe_target"))
    recommender.__dict__.setdefault("uq_log", {})[(str(runner_id), int(week))] = entry


# ---------------------------------------------------------------------------
# TFN Recommender
# ---------------------------------------------------------------------------

class TFNRecommender:
    """
    Talaria Fusion Network recommender.

    select_plan() interface matches all five baseline recommenders.
    """

    MODEL_DIR = os.path.join("data", "tfn", "model")

    # The class default is the product's gate, for an instance built without
    # __init__
    load_ratio_rules_act: bool = True
    # True only while train() builds the scorer's rows (_build_runner_context)
    _graph_rows: bool = False

    def __init__(
        self,
        config:      Optional[TFNConfig] = None,
        random_seed: int                 = 42,
        load_ratio_rules_act: bool       = True,
        world: run_world.WorldArg        = run_world.DEFAULT,
        central_optimum_au_per_day: float = run_world.DEFAULT_C,
    ) -> None:
        """load_ratio_rules_act: False in a study run, as every study driver
        passes it (STUDY_LOAD_RATIO_RULES_ACT): the gate reads no
        device block and its three load-ratio rules are dormant. True, the
        default, is the product's gate, unchanged.

        world: the dose-response world the recommender is trained in.
        The graph block's graph.npz records it, with C, and load() refuses
        another. Every study driver passes its own.

        central_optimum_au_per_day: the C the driver's draw used. graph.npz records it, and load() refuses another."""
        if not isinstance(load_ratio_rules_act, bool):
            raise TypeError(f"load_ratio_rules_act must be True or False, not {load_ratio_rules_act!r}")
        self.config      = config if config is not None else TFNConfig.tfn()
        self.random_seed = random_seed
        self.load_ratio_rules_act = load_ratio_rules_act
        self.world       = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        self._trained    = False
        self.held_out_runners: FrozenSet[str] = frozenset()   # set by train() and load()

        self.banister_encoder = BanisterEncoder()
        # hidden_dim is read at the call (GraphEncoder's default is bound at its definition)
        self.graph_encoder    = GraphEncoder(random_seed=random_seed, hidden_dim=_graph_encoder.GRAPH_HIDDEN)

        # Scorer: multi-head or single-head, both trained on adherence alone,
        # with the attention gate or with it held at 1 (use_attention)
        if self.config.use_multihead:
            self.scorer: CrossAttentionScorer = MultiheadCrossAttentionScorer(
                random_seed=random_seed, use_attention=self.config.use_attention
            )
        else:
            self.scorer = CrossAttentionScorer(
                random_seed=random_seed, use_attention=self.config.use_attention
            )

        self.uq_wrapper:       Optional[MCDropoutWrapper] = None
        self.anomaly_detector: Optional[AnomalyDetector]  = None
        self.contraindication_engine: Optional[ContraindicationEngine] = None

        # The scorer's profile features, by runner_id (train() and load())
        self._profile_features: Dict[str, np.ndarray] = {}

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def label(self) -> str:
        return self.config.label

    def _build_runner_context(
        self,
        profile:     RunnerProfile,
        log_history: List[PerformanceLog],
        read_day:    Tuple[int, int],
    ) -> np.ndarray:
        """
        Build the 58-dimensional runner context vector.
        Banister state (3) + Graph embedding (32) + Profile features (14)
        + parity features (9) = RUNNER_CONTEXT_DIM (58).

        The parity features are parity_features.parity_vector(log_history,
        *read_day): a training row's week's read day, (week, 1), and a selection's pool_read_day(candidates),
        which is the same day. They are in every configuration, under no
        flag: an observable every architecture receives, not a TFN component.

        The Banister state is the encoder's fitness, fatigue and readiness,
        unclipped, as BanisterState.to_array() now is too; the scorer
        standardizes every dimension. It is computed from the log alone:
        no device record reaches the context. A
        runner train() or load() was not given raises, for the graph
        embedding and for the profile features. The embedding is the trained block's g
        (encode() refuses an untrained block). Without
        use_graph the embedding is zero, as it is, as a placeholder the
        scorer fills, while train() builds the scorer's rows, and
        without use_scorer (TFN-B) the profile block is: no scorer reads
        the context then, and train() and load() build no features.
        """
        if self.config.use_banister:
            state        = self.banister_encoder.compute_state(
                log_history, as_of_day=pf.day_index(*read_day))   # decayed to the read day
            banister_arr = np.array(
                [state.fitness, state.fatigue, state.readiness], dtype=np.float32
            )
        else:
            banister_arr = np.zeros(3, dtype=np.float32)

        if self.config.use_graph and not self._graph_rows:
            # A runner the graph was not fitted on raises.
            # encode() refuses an untrained block
            require_profiles([profile.runner_id], self.graph_encoder._runner_index,
                             "the graph train() or load() registered")
            graph_emb = self.graph_encoder.encode(profile.runner_id)
        else:
            # Zero without use_graph; while train() builds the scorer's rows, a placeholder the scorer
            # overwrites with g in every batch
            graph_emb = np.zeros(GRAPH_OUT_DIM, dtype=np.float32)

        if self.config.use_scorer:
            # a runner with no profile features raises
            require_profiles([profile.runner_id], self._profile_features,
                             "the profile features train() or load() built")
            profile_feat = self._profile_features[profile.runner_id]
        else:
            # Zero by configuration, as the graph block is without use_graph: no scorer reads the
            # context (TFN-B selects on Banister readiness) and train()/load() build no features.
            # The off-state is tested (tests/test_profile_fallbacks.py).
            profile_feat = np.zeros(PROFILE_FEATURE_DIM, dtype=np.float32)

        parity = pf.parity_vector(log_history, *read_day)
        return np.concatenate([banister_arr, graph_emb, profile_feat, parity]).astype(np.float32)

    # -- Registration after training -------------------------------------------------------------------------

    def _begin_attach(self, registered: List[RunnerProfile], fit_pool: Optional[List[RunnerProfile]]) -> None:
        """What train registers (the pool) and the reference the profile features are normalized with (fit_pool,
        or the registered runners when there is none, as profile_features_by_runner defaults)."""
        self._attach_reference = list(fit_pool) if fit_pool is not None else list(registered)
        self._attach_pool_ids = frozenset(p.runner_id for p in registered)
        self._attached_ids = set()

    def attach_ready(self) -> bool:
        """Whether train has run, so runners can be attached."""
        return getattr(self, "_attach_reference", None) is not None

    def is_registered(self, runner_id: str) -> bool:
        """Whether train registered the runner (a pool runner) or it was attached since."""
        return (runner_id in getattr(self, "_attach_pool_ids", frozenset())
                or runner_id in getattr(self, "_attached_ids", set()))

    def attach(self, profiles: List[RunnerProfile]) -> None:
        """
        Register the scored runners after training, against the stored pool statistics: the graph's features
        and edges (GraphEncoder.attach) and the profile features (the reference train normalized with).
        Add-only; refuses before train, a pool runner, a runner attached twice, and a repeat.
        """
        if not self.attach_ready():
            raise RuntimeError("attach before train")
        profiles = list(profiles)
        ids = [p.runner_id for p in profiles]
        if len(set(ids)) != len(ids):
            raise ValueError("attach repeats a runner")
        pool = sorted(set(ids) & self._attach_pool_ids)
        if pool:
            raise ValueError(f"refused: {len(pool)} pool runner(s) attached, first {pool[:3]}")
        twice = sorted(set(ids) & self._attached_ids)
        if twice:
            raise ValueError(f"refused: {len(twice)} runner(s) attached twice, first {twice[:3]}")
        if self.config.use_graph:
            self.graph_encoder.attach(profiles)
        if self.config.use_scorer:
            self._profile_features.update(profile_features_by_runner(profiles, self._attach_reference))
        self._attached_ids.update(ids)

    def train(
        self,
        profiles:          List[RunnerProfile],
        log_dir:           str,
        graph_pool:        Optional[List[RunnerProfile]] = None,
    ) -> None:
        """
        Train all enabled components from pre-simulation training logs.

        graph_pool is the cohort the graph encoder builds its graph over
        (the simulations pass the pre-training cohort); every other runner
        in profiles is attached to it. Without the graph block it defaults
        to profiles. With it, it is required and use_scorer must be on: the
        block is trained end to end through the scorer, its response table
        built from the pool runners' scorer rows.

        With a scorer, the held-out runners are
        validation_runners of the runners whose logs are in log_dir, the
        set every early-stopping arm holds out. The scorer early-stops on
        their rows, and nothing is fitted on them: the graph and the
        profile features' min-max are fitted on graph_pool without them
        (pool_without), and they are attached to it, as evaluation runners
        are. With no scorer (TFN-B) nothing is held out.

        Each training day's context is built from the log alone, as at
        selection: the encoder reads no device record.
        """
        n = 8
        # the graph block needs its pool, and trains only through the scorer
        if self.config.use_graph and graph_pool is None:
            raise ValueError("graph_pool is required with the graph block: the training runners")
        if self.config.use_graph and not self.config.use_scorer:
            raise ValueError("the graph block trains only through the scorer: "
                             "use_graph needs use_scorer")
        print(f"\n[{self.config.label}] Training pipeline starting...")
        print(
            f"  Components: "
            f"banister={self.config.use_banister}  "
            f"graph={self.config.use_graph}  "
            f"scorer={self.config.use_scorer}  "
            f"attention={self.config.use_attention}  "
            f"uq={self.config.use_uncertainty}  "
            f"wearable={self.config.use_wearable}  "
            f"multihead={self.config.use_multihead}  "
            f"safety={self.config.use_safety}"
        )

        # The shared held-out runners of the runners whose logs train the scorer; nothing
        # below is fitted on them. An empty log directory falls through to the RuntimeError below
        all_logs = {}
        self.held_out_runners = frozenset()
        if self.config.use_scorer:
            all_logs = LogStore(log_dir=log_dir).load_all_runners()
            self.held_out_runners = validation_runners(all_logs) if all_logs else frozenset()
        fit_pool = pool_without(profiles, graph_pool, self.held_out_runners)
        # train registers the pool only (graph_pool, and any log
        # runner outside it, whose rows the scorer reads: without the graph block graph_pool need not be the log
        # runners; profiles when there is no graph_pool); the scored runners are attached
        # after training (attach). profiles is still the lookup for the log runners.
        if graph_pool is None:
            registered = list(profiles)
        else:
            in_pool = {q.runner_id for q in graph_pool}
            registered = list(graph_pool) + [q for q in profiles
                                             if q.runner_id in all_logs and q.runner_id not in in_pool]
        self._begin_attach(registered, fit_pool)

        # 1 — Graph encoder
        if self.config.use_graph:
            print(f"  [1/{n}] Building the graph (trained with the scorer at step 3)...")
            self.graph_encoder.fit(registered, pool=fit_pool)
            self.graph_encoder.world = run_world.manifest_fields(run_world.world_of(self), run_world.optimum_of(self))
        else:
            print(f"  [1/{n}] Graph encoder disabled — skipping.")

        # 2 — Build scorer training data
        R_all = P_all = y_all = G_all = None
        if self.config.use_scorer:
            self._profile_features = profile_features_by_runner(registered, self._attach_reference)
            print(f"  [2/{n}] Building scorer training data from {log_dir}...")
            profile_map = {p.runner_id: p for p in profiles}
            R_rows, P_rows, y_rows, g_rows = [], [], [], []

            # A log runner with no profile raises; skipping it silently would drop
            # it from this arm's training rows
            require_profiles(all_logs, profile_map, "the profiles passed to TFNRecommender.train")
            if self.config.use_graph and all_logs:   # after the profile refusal
                require_log_runners_are_pool(all_logs, graph_pool)
            # With the graph block, columns 3-34 of these contexts are a placeholder
            # the scorer fills with g in every batch
            self._graph_rows = self.config.use_graph
            try:
                for runner_id, logs in all_logs.items():
                    logs = pf.observed(logs)   # the plan-makers' view, rows and inputs alike
                    p = profile_map[runner_id]   # required above: every log runner has a profile
                    for log in logs:
                        if log.prescribed_activity_type == "rest":
                            # Rest is in no arm's selection pool and scores 1.0 by construction
                            # (adherence_model.simulate_adherence), so it is not a training row; logreg's criterion; every
                            # configuration, TFN-no-fitness and TFN-no-constraint train here
                            continue
                        # The context select_plan builds for the row's week, from the
                        # entries before the week, read at (week, 1)
                        prior = [
                            l for l in logs
                            if l.week_number < log.week_number
                        ]
                        ctx = self._build_runner_context(p, prior, (log.week_number, 1))
                        # the plan proposed, not the corrected plan executed
                        plan_feat = _plan_features({**log.__dict__, **proposed_plan(log)})
                        R_rows.append(ctx)
                        P_rows.append(plan_feat)
                        y_rows.append(log.adherence_score)
                        g_rows.append(runner_id)
            finally:
                self._graph_rows = False

            if not R_rows:
                raise RuntimeError(
                    f"No training data found in {log_dir}. "
                    "Run pre-simulation first."
                )
            R_all = np.stack(R_rows).astype(np.float32)
            P_all = np.stack(P_rows).astype(np.float32)
            y_all = np.array(y_rows, dtype=np.float32)
            G_all = np.array(g_rows)
            print(f"  [2/{n}] Training data: {len(y_all)} entries.")
            if self.config.use_graph:
                # R from the pool runners' rows, the rows the scorer trains on
                self.graph_encoder.fit_responses({r: response_rows(l) for r, l in all_logs.items()})
        else:
            print(f"  [2/{n}] Scorer disabled — skipping training data build.")

        # 3 — Train scorer
        if self.config.use_scorer and R_all is not None:
            print(f"  [3/{n}] Training {self.scorer._label} scorer...")
            assert P_all is not None and y_all is not None
            self.scorer.train(R_all, P_all, y_all, groups=G_all,
                              held_out=self.held_out_runners,   # the shared held-out runners
                              graph=self.graph_encoder if self.config.use_graph else None)
        else:
            print(f"  [3/{n}] Scorer disabled — skipping.")

        # 4 — UQ wrapper
        if self.config.use_uncertainty and self.config.use_scorer:
            print(f"  [4/{n}] Fitting MC Dropout uncertainty wrapper...")
            # The training dropout is also the MC inference rate: the rate is read at the call.
            self.uq_wrapper = MCDropoutWrapper(
                self.scorer, n_passes=50, random_seed=self.random_seed,
                dropout_rate=_cross_attention_scorer.DROPOUT_RATE,
            )
        else:
            print(f"  [4/{n}] Uncertainty disabled — skipping.")

        # 5–6 — Stateless
        print(f"  [5/{n}] Wearable integration — none: no component reads the device record's "
              f"recovery, sleep or training load; use_wearable={self.config.use_wearable} is inert.")
        for step, name, flag in [
            (6, "Multi-head attention", self.config.use_multihead),
        ]:
            status = "active" if flag else "disabled"
            print(f"  [{step}/{n}] {name} — {status} (no separate training step).")

        # 7 — Multi-task scoring: not a component (see the module docstring)
        print(f"  [7/{n}] Multi-task scoring — none: no labels for its heads; the scorer trains on adherence alone.")

        # 8 — Safety gate: the ContraindicationEngine's absolute rules, then the AnomalyDetector.
        # The engine is given no audit directory, so its records are returned, not written
        if self.config.use_safety:
            print(f"  [8/{n}] Safety gate (ContraindicationEngine, AnomalyDetector) active — rule-based, no training; "
                  f"load-ratio rules {'acting' if self.load_ratio_rules_act else 'dormant (study)'}.")
            self.contraindication_engine, self.anomaly_detector = build_safety_gate(self.load_ratio_rules_act)
        else:
            print(f"  [8/{n}] Safety gate disabled — skipping.")
            self.contraindication_engine = None
            self.anomaly_detector = None

        self._trained = True
        print(f"\n[{self.config.label}] Training complete.")

    def select_plan(
        self,
        profile:        RunnerProfile,
        candidates:     List[dict],
        log_history:    List[PerformanceLog],
        prev_adherence: float,
        wearable:       Optional[WearableData] = None,
    ) -> dict:
        """
        Select the best candidate plan for this runner this week.

        Args:
            profile:        Runner profile.
            candidates:     Active (non-rest) candidate plan dicts.
            log_history:    Full prior PerformanceLog history (chronological).
            prev_adherence: Previous week's adherence score.
                ACCEPTED AND UNREAD. It is never
                referenced in this method's body, and perturbing it moves no
                model input. The parameter is kept rather than removed because
                removing it changes a public signature; it is documented
                here so no reader takes TFN to read previous adherence.
                TFN's only adherence route is the anomaly detector.
            wearable:       The week's WearableData. The simulations pass it in
                            every configuration. Only the safety gate reads
                            it, and only its cumulative_load block (the
                            device ACWR; in a study run no block),
                            through gate_device_record(); the
                            scorer's context reads no device record in any
                            configuration.

        Returns:
            Selected candidate plan dict.
        """
        if not self._trained:
            raise RuntimeError(
                "TFNRecommender must be trained before calling select_plan()."
            )

        # Build runner context (the log, the graph and the profile; no device record)
        read_day       = pf.pool_read_day(candidates)   # (week, 1); also the Banister reads' day
        runner_context = self._build_runner_context(profile, log_history, read_day)

        # Safety gate pre-filter (Component 8). The runner context above is
        # built first; then the ContraindicationEngine runs on day 1's
        # check-in and, if it clears, the AnomalyDetector on day 1.
        #
        # WHAT THE GATE DOES. Its only action is the `min` below: the member of
        # `candidates` with the lowest prescribed_rpe_target, returned without
        # consulting the scorer. It cannot prescribe rest and issues no
        # referral. It reads two fields, the engine's `cleared` and the
        # detector's `requires_rest` (critical severity), so the engine's
        # three actions (rest, referral, caution_rest) are one outcome here
        # and its `action` field is read nowhere. Nothing acts on a detector
        # alert or warning (gate_routes; NON_CRITICAL_RESULTS_ACT); under
        # detect()'s first-match order their one possible effect is to mask a
        # later critical check (ACWR_WARNING hides ADHERENCE_CRASH), which a
        # study run's dormant load-ratio check cannot do. In a study
        # run the gate reads no device block and the three load-ratio rules are
        # dormant (STUDY_LOAD_RATIO_RULES_ACT). The variable `rest` below means "route to
        # the lowest-RPE candidate", not a rest day.
        #
        # WHY NO REST CANDIDATE REACHES IT: three layers, and which arms each
        # reaches:
        #  1. The harness. Every arm's simulation strips rest from the weekly
        #     pool before selection, and its `else candidates` fallback cannot
        #     run. Reaches every arm. It is the only layer in front of this
        #     gate: the `min` has no rest filter and returns a rest candidate
        #     when handed one.
        #  2. The selector's scoring loop skips rest: here in the scorer loop
        #     (every use_scorer configuration) and the TFN-B loop, in
        #     TFNNoPhysioRecommender, and in LogRegRecommender. It does not
        #     reach XGB, SASRec, Transformer, two-tower, oracle or heuristic,
        #     which select rest when handed it. It runs after the gate, so it
        #     never filters what the gate returns.
        #  3. Training: rest rows are excluded from every learned arm's
        #     training data.
        # Layer 1 is flagged: HARNESS_OFFERS_REST_CANDIDATE, at each of the ten
        # harness sites (src/simulation/harness_action_space.py). Layers 2 and 3 are named there and not gated. A
        # rest action is an action-space item, not a gate repair.
        if self.config.use_safety and self.anomaly_detector is not None:
            week_num = candidates[0].get("week_number", 1) if candidates else 1
            rest     = False
            rule     = None   # the rule that routes the week, for record_gate
            device   = gate_device_record(wearable, self.load_ratio_rules_act)   # ACWR only; none in a study run
            if self.contraindication_engine is not None:
                checkin = build_simulation_checkin(
                    profile, week_number=week_num, day_number=1, wearable=device,
                    checkin_date=simulated_date(week_num, 1).isoformat(),   # not today's
                    banister_state=(
                        self.banister_encoder.compute_state(
                            log_history, as_of_day=pf.day_index(*read_day))
                        if self.config.use_banister else None
                    ),
                )
                cleared = self.contraindication_engine.evaluate(checkin)
                rest = not cleared.cleared
                if rest:
                    # ContraindicationResult's own default, "none", where the result carries no
                    # rule_id; the record never raises where the gate does not.
                    rule = getattr(cleared, "rule_id", None) or "none"
            if not rest:
                anomaly = self.anomaly_detector.detect(
                    log_history=log_history,
                    current_week=week_num,
                    current_day=1,
                    wearable_history=gate_wearable_history(device),
                    profile_baseline_mi=profile.weekly_mileage_baseline_mi,
                )
                rest = gate_routes(anomaly)   # requires_rest alone
                if rest:
                    # AnomalyResult's own default, "none", where the result carries no type; the record
                    # never raises where the gate does not.
                    rule = getattr(anomaly, "anomaly_type", None) or "none"
            record_gate(self, profile.runner_id, week_num, rule)   # read by nothing here
            if rest:
                # Nothing is scored on a routed week, so its uncertainty record is None
                record_uncertainty(self, profile.runner_id, week_num, None, None)
                # Return lowest-RPE candidate as a conservative selection.
                # a tie goes to the running candidate, so the gate's week stays the lowest-effort one.
                return min(
                    candidates,
                    key=lambda c: (c.get("prescribed_rpe_target", 10),
                                   not is_running(c["prescribed_activity_type"]))
                )

        # Scorer-based selection (Components 3–7)
        if self.config.use_scorer:
            best_score     = -float("inf")
            best_candidate = candidates[0]
            # Each distinct (activity, RPE) is scored once, at its
            # first occurrence. Duplicates carry identical plan features and the
            # week is stamped with the pick's activity and RPE alone, so a second
            # copy only gave the action another MC draw at the argmax.
            scored = set()
            best_uq        = None   # the pick's UncertaintyResult, already computed

            for candidate in candidates:
                if candidate.get("prescribed_activity_type") == "rest":
                    continue
                action = (candidate.get("prescribed_activity_type"),
                          candidate.get("prescribed_rpe_target"))
                if action in scored:
                    continue
                scored.add(action)
                plan_feat = _plan_features(candidate)

                # The one call's result is kept, for record_uncertainty; selection reads
                # its mean alone, and its spread acts on nothing here.
                if self.config.use_uncertainty and self.uq_wrapper is not None:
                    uq    = self.uq_wrapper.predict_with_uncertainty(
                        runner_context, plan_feat
                    )
                    score = uq.mean_score
                else:
                    uq    = None
                    score = self.scorer.score(runner_context, plan_feat)

                if score > best_score:
                    best_score     = score
                    best_candidate = candidate
                    best_uq        = uq

            # Write-only; after the pick is made, and read by nothing in selection
            record_uncertainty(self, profile.runner_id,
                               candidates[0].get("week_number", 1) if candidates else 1,
                               best_uq, best_candidate if best_uq is not None else None)
            return best_candidate

        # Banister readiness heuristic (use_scorer=False, e.g. TFN-B)
        # Pure physiological signal — no activity-type lookup.
        banister_state = self.banister_encoder.compute_state(
            log_history, as_of_day=pf.day_index(*read_day))
        readiness      = float(banister_state.readiness)

        best_score     = -float("inf")
        best_candidate = candidates[0]

        for candidate in candidates:
            if candidate.get("prescribed_activity_type") == "rest":
                continue
            rpe      = float(candidate.get("prescribed_rpe_target", 5))
            rpe_norm = rpe / 10.0
            rpe_fit  = (readiness * rpe_norm if readiness >= 0
                        else -readiness * (1.0 - rpe_norm))
            score    = max(0.0, readiness) + rpe_fit

            if score > best_score:
                best_score     = score
                best_candidate = candidate

        return best_candidate

    def save(self, model_dir: Optional[str] = None) -> None:
        if not self._trained:
            raise RuntimeError("Cannot save an untrained TFNRecommender.")
        save_dir = model_dir or os.path.join(self.MODEL_DIR, self.config.label)
        os.makedirs(save_dir, exist_ok=True)
        if self.config.use_graph:
            # The trained block, its pool and the world it was trained in
            self.graph_encoder.save(os.path.join(save_dir, GRAPH_FILE))
        if self.config.use_scorer and self.scorer.is_trained:
            self.scorer.save(os.path.join(save_dir, "scorer.npz"))
            # The held-out runners, which load() leaves out of the graph pool as train() did
            with open(os.path.join(save_dir, HELD_OUT_FILE), "w", encoding="utf-8") as f:
                json.dump(sorted(self.held_out_runners), f)

    def load(
        self,
        profiles:   List[RunnerProfile],
        model_dir:  Optional[str] = None,
        graph_pool: Optional[List[RunnerProfile]] = None,
    ) -> None:
        load_dir = model_dir or os.path.join(self.MODEL_DIR, self.config.label)
        # The graph block is read for a given pool, never refitted
        if self.config.use_graph and graph_pool is None:
            raise ValueError("graph_pool is required to load the graph block")
        # The held-out runners train() saved; the graph and the profile features are fitted
        # without them, as train() fitted them. A scorer saved without the list is refused
        self.held_out_runners = frozenset()
        if self.config.use_scorer:
            path = os.path.join(load_dir, HELD_OUT_FILE)
            if not os.path.exists(path):
                raise FileNotFoundError(f"No held-out runner list at '{path}': retrain.")
            with open(path, encoding="utf-8") as f:
                self.held_out_runners = frozenset(json.load(f))
        fit_pool = pool_without(profiles, graph_pool, self.held_out_runners)
        if self.config.use_graph:
            # Refused if missing, of another world or C, or of another pool
            self.graph_encoder.load(os.path.join(load_dir, GRAPH_FILE), profiles, pool=fit_pool,
                                    world=run_world.manifest_fields(run_world.world_of(self), run_world.optimum_of(self)))
        if self.config.use_scorer:
            self._profile_features = profile_features_by_runner(profiles, fit_pool)
            self.scorer.load(os.path.join(load_dir, "scorer.npz"))
        if self.config.use_uncertainty and self.scorer.is_trained:
            # The training dropout is also the MC inference rate: the rate is read at the call.
            self.uq_wrapper = MCDropoutWrapper(
                self.scorer, n_passes=50, random_seed=self.random_seed,
                dropout_rate=_cross_attention_scorer.DROPOUT_RATE,
            )
        if self.config.use_safety:
            self.contraindication_engine, self.anomaly_detector = build_safety_gate(self.load_ratio_rules_act)
        self._trained = True