"""
keras_startup.py
----------------
The TensorFlow arms' process start-up, in one place.

TensorFlow reads two settings that move a TensorFlow arm's trained model on this machine:
  - TF_ENABLE_ONEDNN_OPTS, oneDNN's state, read once when TensorFlow's library loads; after that a process cannot
    change it. With modules setting it in their own bodies, the state would depend on which module loaded
    TensorFlow first.
  - TF_NUM_INTRAOP_THREADS, the size of TensorFlow's intra-op pool, read when its runtime starts. Not shown by
    tf.config.threading, which reports 0 whether or not the variable is set.

Declared values:
  ONEDNN_OPTS = "1"         oneDNN on: TensorFlow's own default for this build on this machine, so the one state
                            study code can make hold in a process that loaded TensorFlow before any study code ran
  INTRA_OP_THREADS = None   the variable not set: TensorFlow's own default intra-op pool

configure()  before TensorFlow loads: set TF_ENABLE_ONEDNN_OPTS to ONEDNN_OPTS and remove TF_NUM_INTRAOP_THREADS.
             After TensorFlow has loaded it changes nothing (it cannot). Every module that imports TensorFlow calls it
             first.
require()    configure(), import TensorFlow, then refuse (RuntimeError) unless TensorFlow runs in the declared state:
             oneDNN on, no TF_NUM_INTRAOP_THREADS in the environment, and the API's intra-op count 0. A TensorFlow
             arm's cell calls it before anything is built (replicate_matrix._Arm._train); so does tests/conftest.py.
"""

from __future__ import annotations

import os
import sys

ONEDNN_ENV = "TF_ENABLE_ONEDNN_OPTS"
INTRA_OP_ENV = "TF_NUM_INTRAOP_THREADS"
ONEDNN_OPTS = "1"        # declared: oneDNN on
INTRA_OP_THREADS = None  # declared: not set (TensorFlow's own default)


def tensorflow_loaded() -> bool:
    """Whether TensorFlow has been imported in this process (after which its start-up settings are fixed)."""
    return "tensorflow" in sys.modules


def configure() -> None:
    """Put the declared start-up in the environment, if TensorFlow has not loaded yet; otherwise do nothing."""
    if tensorflow_loaded():
        return
    os.environ[ONEDNN_ENV] = ONEDNN_OPTS
    os.environ.pop(INTRA_OP_ENV, None)


def onednn_enabled() -> bool:
    """TensorFlow's own record of whether oneDNN's kernels are on in this process (loads TensorFlow)."""
    import tensorflow  # noqa: F401
    from tensorflow.python.util import _pywrap_util_port
    return bool(_pywrap_util_port.IsMklEnabled())


def require() -> None:
    """Load TensorFlow in the declared state, or refuse: a process TensorFlow loaded in otherwise cannot be put right."""
    configure()
    import tensorflow as tf
    problems = []
    if onednn_enabled() != (ONEDNN_OPTS == "1"):
        problems.append(f"oneDNN is {'on' if onednn_enabled() else 'off'}, declared "
                        f"{'on' if ONEDNN_OPTS == '1' else 'off'} ({ONEDNN_ENV}={ONEDNN_OPTS!r})")
    if os.environ.get(INTRA_OP_ENV) is not None:
        problems.append(f"{INTRA_OP_ENV}={os.environ[INTRA_OP_ENV]!r} was set when TensorFlow loaded; declared: not set")
    if tf.config.threading.get_intra_op_parallelism_threads() != 0:
        problems.append(f"the intra-op count was set to {tf.config.threading.get_intra_op_parallelism_threads()} "
                        f"through tf.config.threading; declared: TensorFlow's default")
    if problems:
        raise RuntimeError("keras_startup: TensorFlow is not in the declared start-up state: "
                           + "; ".join(problems) + ". It loaded before the study's start-up ran; start the process "
                           "again without loading TensorFlow first, or with the declared values.")
