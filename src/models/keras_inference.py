"""
keras_inference.py
------------------
Digital Talaria – Keras Baselines
Graph-Mode Inference

The SASRec, custom Transformer and Two-Tower baselines score one candidate
per call, at batch size 1. Called eagerly, a Keras model dispatches each of
its operations from Python one at a time, and at batch size 1 that dispatch
is nearly all of the cost of a call. graph_inference() wraps a trained
model's forward pass in a tf.function, traced once, so that each call runs
the whole model as a single graph. The calls keep their batch size of 1:
scoring several candidates in one call changes the results in the last
bits.

Bit-identity with the eager call:
    TensorFlow's graph optimizer (Grappler) rewrites a graph before running
    it, and its rewrites move about half of the scores by 1 to 3 ulp. With
    Grappler switched off, the graph runs the same kernels as the eager
    call and its outputs are bit-identical to the eager call's.

    The switch is process-wide, and TensorFlow reads it on every function
    call, not only when a function is traced: it has to stay off for as
    long as inference runs, and any training that follows in the same
    process runs without Grappler as well. graph_inference() therefore
    switches it off only once the model is trained or loaded. A simulation
    run never trains after that point.

    The oneDNN setting is left as each simulation has it. Identity was
    measured under that setting; changing it changes the results.
"""

from __future__ import annotations

from typing import Callable, Sequence

# The declared start-up, in one place (src/models/keras_startup.py), before TensorFlow loads
from src.models import keras_startup  # noqa: E402
keras_startup.configure()
import tensorflow as tf  # noqa: E402


def graph_inference(
    model:          tf.keras.Model,
    example_inputs: Sequence[tf.Tensor],
) -> Callable[..., tf.Tensor]:
    """
    Return a trained model's inference forward pass as a graph function.

    Switches Grappler off for the rest of the process (see the module
    docstring), so call it only after the model has been trained or its
    weights loaded.

    Args:
        model:          Built Keras model, called eagerly as
                        model(inputs, training=False) with inputs a tuple
                        of tensors.
        example_inputs: The input tensors of one call, in order. They fix
                        the input signature (any batch size; the same
                        trailing shapes and dtypes), so the function is
                        traced once.

    Returns:
        A function taking the input tensors as separate arguments and
        returning the model's output tensor, bit-identical to
        model(tuple(inputs), training=False).
    """
    tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
    signature = [
        tf.TensorSpec((None,) + tuple(x.shape[1:]), x.dtype)
        for x in example_inputs
    ]
    return tf.function(
        lambda *inputs: model(inputs, training=False),
        input_signature=signature,
    )
