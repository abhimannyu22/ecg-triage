"""Preprocessing shared by training, Python inference and (later) the browser demo.
Keep it simple: every line here must be re-written identically in JavaScript."""
import numpy as np


def normalize(signal, eps=1e-6):
    """Give each lead mean 0 and standard deviation 1, within its own recording.

    signal: array of shape (..., time, leads), e.g. (1000, 12) or (batch, 1000, 12).
    eps: a tiny number so we never divide by zero on a flat (disconnected) lead.
    """
    mean = signal.mean(axis=-2, keepdims=True)
    std = signal.std(axis=-2, keepdims=True)
    return ((signal - mean) / (std + eps)).astype(np.float32)