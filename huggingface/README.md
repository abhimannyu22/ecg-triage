---
license: cc-by-4.0
library_name: onnx
tags:
  - ecg
  - electrocardiography
  - medical
  - time-series
  - onnx
  - int8
  - ptb-xl
metrics:
  - roc_auc
---

# ECG Triage

> **Research and educational use only.** Not a medical device. Not for clinical decisions. Not validated for diagnosis.

A 1D ResNet that reads a 10-second ECG and estimates the probability of five abnormality classes, in 12-lead mode or with Lead I only (simulating a single-lead handheld device). Int8-quantized ONNX, 1.36 MB.

- **Try it in your browser:** [abhimannyu22.github.io/ecg-triage](https://abhimannyu22.github.io/ecg-triage/)
- **Code, tests and the full model card:** [github.com/abhimannyu22/ecg-triage](https://github.com/abhimannyu22/ecg-triage)

## Files

| File | What it is | SHA-256 |
|---|---|---|
| `ecg_int8.onnx` | The deployed model (lead-dropout training, int8 static quantization) | `edad0840d24d74afb1a4442f282e8e6d2df1cad5f55f8312737318ccdde57247` |

## Results (PTB-XL test fold, 2,158 ECGs)

Macro AUROC over the five classes, bootstrap 95% confidence intervals.

| Input | Macro AUROC | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| 12 leads | 0.926 (0.919–0.933) | 0.945 | 0.928 | 0.935 | 0.922 | 0.901 |
| Lead I only | 0.836 (0.824–0.847) | 0.889 | 0.785 | 0.875 | 0.816 | 0.814 |

Subgroup results (sex, age), calibration, abstention, failure modes and limitations are in the [full model card](https://github.com/abhimannyu22/ecg-triage/blob/main/MODEL_CARD.md). In short: women and patients over 75 score lower, and "Lead I only" is simulated from hospital 12-lead recordings, not recorded on a real handheld device.

## Use

The easiest way is the Python package, which downloads this file automatically and runs the signal-quality check first:

```bash
pip install git+https://github.com/abhimannyu22/ecg-triage.git
```

```python
from ecg_triage.infer import ECGTriage, load_csv

model = ECGTriage()                                   # downloads and verifies ecg_int8.onnx once
result = model.predict(load_csv("my_ecg.csv"), mode="12-lead")   # or mode="lead-I"
print(result["probabilities"] if result["ok"] else result["reason"])
```

To call the ONNX file directly, prepare the input exactly as in training:

| | |
|---|---|
| Input name, shape | `ecg`, float32 `(1, 12, 1000)`: leads I, II, III, aVR, aVL, aVF, V1–V6; 10 s at 100 Hz |
| Preprocessing | in millivolts, subtract each lead's mean, then divide everything by 0.224 |
| Lead I only | set leads 2–12 to zero after preprocessing |
| Output name, shape | `probabilities`, float32 `(1, 5)`: NORM, MI, STTC, CD, HYP (independent sigmoids) |

The signal-quality check (refusing saturated, disconnected or noisy recordings) is not part of the ONNX file; it lives in `ecg_triage/quality.py`.

## Training data

[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (Wagner et al., *Scientific Data*, 2020), CC BY 4.0: 21,388 labelled 10-second 12-lead ECGs from one German institution. Folds 1–8 for training, 9 for model selection, 10 for testing.
