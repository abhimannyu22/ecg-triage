"""Unit tests for the preprocessing and signal-quality code shared with the browser.

Run: pytest
"""
import numpy as np

from ecg_triage.preprocess import FIXED_SCALE_MV, normalize_fixed
from ecg_triage.quality import NOISE_LIMIT_MV, check_quality, noise_level


def make_ecg(seed=0):
    """A fake but ECG-like signal: a 1 mV spike every second on every lead, plus a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(1000)
    beat = np.where(t % 100 < 3, 1.0, 0.0)
    return (beat[:, None] + 0.005 * rng.standard_normal((1000, 12))).astype(np.float32)


def test_normalize_fixed_keeps_shape_and_type():
    out = normalize_fixed(make_ecg())
    assert out.shape == (1000, 12)
    assert out.dtype == np.float32


def test_normalize_fixed_removes_offset_and_scales_by_constant():
    ecg = make_ecg() + 3.0                                    # a 3 mV baseline offset
    out = normalize_fixed(ecg)
    assert np.allclose(out.mean(axis=0), 0, atol=1e-4)        # offset gone (float32 rounding)
    expected = (ecg[:, 0] - ecg[:, 0].mean()) / FIXED_SCALE_MV
    assert np.allclose(out[:, 0], expected, atol=1e-4)        # same constant for every lead


def test_noise_level_measures_added_noise():
    rng = np.random.default_rng(1)
    clean = make_ecg()
    noisy = clean + 0.2 * rng.standard_normal(clean.shape).astype(np.float32)
    assert np.median(noise_level(clean)) < 0.02
    assert abs(np.median(noise_level(noisy)) - 0.2) < 0.02    # within 10% of the truth


def test_clean_ecg_is_read_in_both_modes():
    for mode in ["12-lead", "lead-I"]:
        result, _ = check_quality(make_ecg(), mode)
        assert result["ok"], result["reason"]


def test_noisy_ecg_is_refused_with_a_reason():
    rng = np.random.default_rng(2)
    noisy = make_ecg() + 0.3 * rng.standard_normal((1000, 12)).astype(np.float32)
    for mode in ["12-lead", "lead-I"]:
        result, _ = check_quality(noisy, mode)
        assert not result["ok"]
        assert result["reason"].startswith("Too noisy")
        assert result["noise_mv"] > NOISE_LIMIT_MV[mode]


def test_saturated_signal_is_refused():
    ecg = make_ecg()
    ecg[500, 3] = 12.0                                        # a 12 mV spike
    result, _ = check_quality(ecg, "12-lead")
    assert not result["ok"]
    assert "out of range" in result["reason"]


def test_flat_lead_I_is_refused_and_flat_other_lead_is_dropped():
    ecg = make_ecg()
    ecg[:, 0] = 0.0                                           # Lead I disconnected
    result, _ = check_quality(ecg, "12-lead")
    assert not result["ok"]

    ecg = make_ecg()
    ecg[:, 7] = 0.0                                           # V2 disconnected
    result, signal = check_quality(ecg, "12-lead")
    assert result["ok"]
    assert result["missing_leads"] == ["V2"]
    assert np.all(signal[:, 7] == 0)


def test_lead_I_mode_blanks_the_other_leads():
    _, signal = check_quality(make_ecg(), "lead-I")
    assert np.all(signal[:, 1:] == 0)
    assert np.any(signal[:, 0] != 0)
