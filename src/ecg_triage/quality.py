"""Signal-quality checks, shared by Python inference and (later) the browser demo.
Keep it simple: every line here must be re-written identically in JavaScript."""
import numpy as np

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

SATURATION_MV = 10.0                                    # beyond this: broken recording or not an ECG
FLAT_MV = 0.01                                          # a lead quieter than this is "disconnected"
NOISE_LIMIT_MV = {"12-lead": 0.15, "lead-I": 0.075}     # chosen from the noise experiment (Step 19)


def noise_level(signal):
    """Estimate high-frequency noise, in mV, for each lead.

    signal: array of shape (..., time, leads), in millivolts.
    Returns shape (..., leads).

    How: take differences between neighbouring samples. On a clean ECG these are
    small except during QRS spikes; the median ignores those few spikes.
    0.6745 converts a median absolute deviation into a standard deviation, and
    dividing by sqrt(2) undoes the doubling of variance caused by differencing.
    """
    diffs = np.diff(signal, axis=-2)
    centre = np.median(diffs, axis=-2, keepdims=True)
    mad = np.median(np.abs(diffs - centre), axis=-2)
    return mad / 0.6745 / np.sqrt(2)


def check_quality(signal, mode="12-lead"):
    """Decide whether one ECG is good enough to interpret.

    signal: (1000, 12) array in mV.  mode: "12-lead" or "lead-I".
    Returns (result, signal_to_use):
      result: {"ok": bool, "reason": str, "noise_mv": float, "missing_leads": [names]}
      signal_to_use: the ECG to give the model (unused or disconnected leads set to 0).
    """
    signal = np.array(signal, dtype=np.float32)
    if mode == "lead-I":
        signal[:, 1:] = 0
        leads = [0]
    else:
        leads = list(range(12))

    result = {"ok": True, "reason": "", "noise_mv": 0.0, "missing_leads": []}
    used = signal[:, leads]

    # Check 1: saturated or not an ECG
    if np.abs(used).max() > SATURATION_MV:
        result["ok"] = False
        result["reason"] = f"Signal out of range (over {SATURATION_MV:.0f} mV): saturated or not an ECG."
        return result, signal

    # Check 2: flat leads
    flat = used.std(axis=0) < FLAT_MV
    if flat[0]:
        result["ok"] = False
        result["reason"] = "Lead I is flat: the electrode is probably disconnected."
        return result, signal
    for lead, is_flat in zip(leads, flat):
        if is_flat:                                     # treat as missing; the dropout model can cope
            signal[:, lead] = 0
            result["missing_leads"].append(LEAD_NAMES[lead])

    # Check 3: too noisy
    good = [lead for lead, is_flat in zip(leads, flat) if not is_flat]
    noise = float(np.median(noise_level(signal[:, good])))
    result["noise_mv"] = round(noise, 3)
    limit = NOISE_LIMIT_MV[mode]
    if noise > limit:
        result["ok"] = False
        result["reason"] = f"Too noisy: estimated noise {noise:.2f} mV is above the {limit} mV limit for {mode} mode."

    return result, signal