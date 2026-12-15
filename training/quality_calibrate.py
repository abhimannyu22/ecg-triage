"""Does noise_level() measure noise correctly? Compare its estimate with the noise we add.

python -m training.quality_calibrate
"""
import numpy as np

from ecg_triage.quality import noise_level
from training.data import load_cache


def main():
    data = load_cache()
    X = data["X"][data["fold"] == 10]
    rng = np.random.default_rng(0)

    print("added noise | estimate, 12 leads (median / 90th pct) | estimate, Lead I (median / 90th pct)")
    for level in [0.0, 0.05, 0.10, 0.15, 0.20, 0.50, 1.00]:
        X_noisy = X + rng.normal(0, level, X.shape).astype(np.float32)
        est = noise_level(X_noisy)                 # (ECGs, 12)
        est_12 = np.median(est, axis=1)            # one number per ECG: median over leads
        est_I = est[:, 0]                          # Lead I only
        print(f"  {level:4.2f} mV   | {np.median(est_12):.3f} / {np.percentile(est_12, 90):.3f}"
              f"                     | {np.median(est_I):.3f} / {np.percentile(est_I, 90):.3f}")


if __name__ == "__main__":
    main()