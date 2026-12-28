"""
seeding.py
----------
Digital Talaria – Replicate Seeding

A replicate is one pass of a configuration's 20 simulated weeks. The
replicate seed reaches every source of randomness in those weeks:

    - the adherence simulator's per-day draws (adherence_model.ADHERENCE_SEED)
    - the exogenous week context (week_context.WEEK_CONTEXT_SEED)
    - the wearable simulator's per-day records (wearable_data.WEARABLE_SEED)
    - NumPy's global generator and Python's random
    - TensorFlow and Keras's global seed generator, when TensorFlow is
      loaded (tf.keras.utils.set_random_seed)

Generators a model holds, such as the TFN's MC Dropout masks, are reseeded
from the same seed by the simulation that runs the model.

The seed does not reach the cohort or the split: the profiles are read from
data/profiles, and build_training_split draws from its own SPLIT_SEED.

Usage:
    with replicate_seed(seed), store.buffered():
        ...  # the 20 weeks
"""

import random
import sys
from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np

from src.data_gen import wearable_data
from src.simulation import adherence_model, week_context


@contextmanager
def replicate_seed(seed: Optional[int]) -> Iterator[None]:
    """
    Seed the block's randomness from seed. The two simulator seeds are
    restored when the block exits. With seed None nothing is seeded or
    changed, so the block runs as it would without this.
    """
    if seed is None:
        yield
        return
    saved = (adherence_model.ADHERENCE_SEED, wearable_data.WEARABLE_SEED,
             week_context.WEEK_CONTEXT_SEED)
    adherence_model.ADHERENCE_SEED   = seed
    wearable_data.WEARABLE_SEED      = seed
    week_context.WEEK_CONTEXT_SEED   = seed
    random.seed(seed)
    np.random.seed(seed)
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        tf.keras.utils.set_random_seed(seed)
    try:
        yield
    finally:
        (adherence_model.ADHERENCE_SEED, wearable_data.WEARABLE_SEED,
         week_context.WEEK_CONTEXT_SEED) = saved
