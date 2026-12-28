"""
stop_cause.py
-------------
Every early-stopping arm trains under one shared procedure (Adam at learning rate 0.001, batches of 32 rows, at
most 100 epochs, patience 5 on the shared held-out runners, the best epoch's weights kept) and records what ended
its training: its own stopping rule ("patience") or the epoch limit ("max_epochs"), and the epoch whose weights it
kept.

The record reads the training loop's state after it ends. It takes no part in training and changes no weight.
"""

from typing import Dict

STOP_PATIENCE   = "patience"
STOP_MAX_EPOCHS = "max_epochs"


def stop_record(stopped_by_patience: bool, kept_epoch: int, epochs_run: int, max_epochs: int) -> Dict[str, object]:
    """What ended training, and which epoch's weights were kept (1-based; 0 means the initial weights)."""
    return {
        "stop_cause": STOP_PATIENCE if stopped_by_patience else STOP_MAX_EPOCHS,
        "kept_epoch": int(kept_epoch),
        "epochs_run": int(epochs_run),
        "max_epochs": int(max_epochs),
    }


def keras_stop_record(early_stopping, epochs_run: int, max_epochs: int) -> Dict[str, object]:
    """The record for a Keras fit with an EarlyStopping callback, read from the callback after fit returns.

    EarlyStopping sets stopped_epoch to the 0-based epoch at which patience ended training and leaves it 0
    otherwise (patience 5 cannot end training at epoch index 0); best_epoch is the 0-based epoch whose weights
    restore_best_weights restores at the end of training, whichever rule ended it.
    """
    return stop_record(early_stopping.stopped_epoch > 0, early_stopping.best_epoch + 1, epochs_run, max_epochs)


def format_stop_record(record: Dict[str, object]) -> str:
    """One line for the arm's training report."""
    return (f"stop cause {record['stop_cause']}  kept epoch {record['kept_epoch']}  "
            f"epochs run {record['epochs_run']} of max {record['max_epochs']}")
