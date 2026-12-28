"""
In-degree and kernel-share listing, an output of the study run: from the saved study model of each graph configuration,
read from `graph.npz`, for each family member. For each pool runner: its in-degree (how many of the evaluation runners
have it among their five neighbors) and its mean kernel share where it is a neighbor (exp(-d2 / sigma2) normalized over
the five, before attention), as `GraphEncoder.attachment()` computes them. It reads no outcome, and it is disclosed,
not gated.

`graph_listing` reads one saved graph.npz through `GraphEncoder.load` (the pool is the file's own `pool_ids`, in order;
the world and C are the member's, and load refuses a graph trained in another), then returns
`GraphEncoder.attachment(evaluation_runner_ids)`. `graph_listings` does so for each configuration's saved model. Which
configurations carry the graph block, which training seed's saved model is "the saved study model", and which runners
are the evaluation runners are the caller's, not chosen here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple, Union

import numpy as np

from src.evaluation import estimand as E
from src.models.tfn.graph_encoder import GraphEncoder

Listing = Dict[str, Tuple[int, float]]


def graph_listing(path: Union[str, Path], profiles: Sequence, *, member: str,
                  evaluation_runner_ids: Sequence[str]) -> Listing:
    """pool runner_id -> (in-degree over the evaluation runners, mean kernel share where it is a neighbor), from
    one saved graph.npz, for one family member. `profiles` must hold the pool runners and the evaluation runners.
    An evaluation runner that is a pool runner is refused: the pool is the graph's training runners."""
    world, c = E.member_world_and_c(member)
    with np.load(str(path), allow_pickle=False) as data:
        pool_ids = [str(r) for r in data["pool_ids"]]
    by_id = {p.runner_id: p for p in profiles}
    missing = [r for r in pool_ids if r not in by_id]
    if missing:
        raise E.RecordRefused(f"{Path(path).name}: {len(missing)} pool runners are not in the profiles given, "
                              f"e.g. {missing[:3]}")
    in_pool = sorted(set(evaluation_runner_ids) & set(pool_ids))
    if in_pool:
        raise E.RecordRefused(f"evaluation runners {in_pool[:3]} are pool runners of the saved graph")
    encoder = GraphEncoder()
    encoder.load(str(path), list(profiles), pool=[by_id[r] for r in pool_ids],
                 world={"world": world, "central_optimum_au_per_day": c})
    return encoder.attachment(list(evaluation_runner_ids))


def graph_listings(models: Mapping[str, Union[str, Path]], profiles: Sequence, *, member: str,
                   evaluation_runner_ids: Sequence[str]) -> Dict[str, Listing]:
    """`graph_listing` for each configuration's saved graph.npz, keyed by configuration."""
    return {config: graph_listing(path, profiles, member=member, evaluation_runner_ids=evaluation_runner_ids)
            for config, path in models.items()}
