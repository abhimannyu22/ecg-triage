"""Preprocessing shared by training, Python inference and (later) the browser demo.
Keep it simple: every line here must be re-written identically in JavaScript."""
import numpy as np

FIXED_SCALE_MV = 0.224   # std of training ECGs (folds 1-8), in mV - measured in Step 21.1

def normalize(signal, eps=1e-6):
    """PER-LEAD: give each lead mean 0 and standard deviation 1, within its own recording.

    signal: array of shape (..., time, leads), e.g. (1000, 12) or (batch, 1000, 12).
    eps: a tiny number so we never divide by zero on a flat (disconnected) lead.
    """
    mean = signal.mean(axis=-2, keepdims=True)
    std = signal.std(axis=-2, keepdims=True)
    return ((signal - mean) / (std + eps)).astype(np.float32)


def normalize_fixed(signal):
    """FIXED: remove each lead's baseline offset, then divide everything by one constant.
    Keeps wave heights and the size differences between leads."""
    mean = signal.mean(axis=-2, keepdims=True)
    return ((signal - mean) / FIXED_SCALE_MV).astype(np.float32)


NORMALIZERS = {"per-lead": normalize, "fixed": normalize_fixed}