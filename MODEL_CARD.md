# Model card: ECG Triage

> **Research and educational use only.** Not a medical device. Not for clinical decisions. Not validated for diagnosis.

## Model details

| | |
|---|---|
| What it does | Reads a 10-second resting ECG and estimates the probability of five abnormality classes. A rule-based signal-quality check runs first and refuses to answer on recordings it judges unreadable. |
| Architecture | 1D ResNet: a convolutional stem and six residual blocks (32 to 256 channels), global average pooling, a linear head with a sigmoid per class. 1,257,925 parameters. |
| Input | 1000 samples × 12 leads (I, II, III, aVR, aVL, aVF, V1–V6), 100 Hz, millivolts. Each lead has its mean removed, then everything is divided by a fixed 0.224 mV (the standard deviation of the training ECGs), which keeps wave heights and the size differences between leads. |
| Output | Five independent probabilities (multi-label): NORM (normal), MI (myocardial infarction), STTC (ST/T change), CD (conduction disturbance), HYP (hypertrophy). |
| Modes | **12-lead**, or **Lead I only** (the other 11 leads set to zero), simulating a single-lead handheld device. One model serves both: it was trained with random lead dropout. |
| Deployed format | ONNX, int8 static quantization (per-channel), 1.36 MB. Runs in the browser (ONNX Runtime Web) and in Python (ONNX Runtime). |
| Author, version | abhimannyu22, v0.1.0, December 2026 |
| Code | [github.com/abhimannyu22/ecg-triage](https://github.com/abhimannyu22/ecg-triage) |

## Intended use

- Learning and demonstrating how ECG classifiers work, and what a single-lead device gives up compared with a 12-lead ECG.
- Research comparisons on PTB-XL-like data.
- A worked example of on-device inference, calibration, abstention and Python/browser parity.

## Out-of-scope use

- **Any clinical use:** diagnosis, triage of real patients, screening, monitoring, or decisions about care.
- **Rhythm problems.** Atrial fibrillation and other arrhythmias are not among the five classes, and the model is not designed to detect them.
- **Locating or grading** an infarct or any other finding.
- **Recordings unlike PTB-XL:** other sampling rates, other filtering, other ECG machines, wearables or real handheld devices. See *Limitations*.
- Children. PTB-XL is an adult hospital population (median age 61–63); no paediatric evaluation was done.

## Training data

[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (Wagner et al., *Scientific Data*, 2020), published on PhysioNet under CC BY 4.0: 21,799 10-second 12-lead ECGs from 18,869 patients, recorded at one German institution (Physikalisch-Technische Bundesanstalt) and labelled by cardiologists. We used the 100 Hz version and the five diagnostic superclasses; 411 ECGs with no diagnostic label were dropped, leaving 21,388.

The dataset's own stratified folds were used, which keep every patient in a single fold (no patient appears in both training and test):

| Split | ECGs | Female | Median age | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|---|
| Train (folds 1–8) | 17,084 | 48% | 61 | 44% | 26% | 25% | 23% | 12% |
| Validation (fold 9) | 2,146 | 48% | 62 | 45% | 25% | 25% | 23% | 12% |
| Test (fold 10) | 2,158 | 49% | 63 | 45% | 25% | 24% | 23% | 12% |

Folds 9 and 10 contain only ECGs whose labels were checked by a cardiologist. PTB-XL records ages over 89 as 300 for privacy; they are counted as 90 here. Ethnicity is not recorded.

## Training procedure

AdamW (learning rate 1e-3, weight decay 1e-2), batch size 64, binary cross-entropy, 30 epochs, seed 42, on a Colab T4 GPU. In each batch, one third of the ECGs kept all leads, one third only Lead I, and one third Lead I plus a random half of the others. The epoch with the best average of 12-lead and Lead-I validation AUROC was kept. Single training run.

## Performance

All numbers are on the **test fold (2,158 ECGs)**, which was not used for training or epoch selection. 95% confidence intervals come from 1,000 bootstrap resamples (500 for subgroups).

### Overall

| Model | Input | Macro AUROC (95% CI) | NORM | MI | STTC | CD | HYP | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| **Deployed (lead dropout)** | 12 leads | **0.926** (0.919–0.933) | 0.945 | 0.928 | 0.935 | 0.922 | 0.901 | 0.084 | 0.026 |
| **Deployed (lead dropout)** | Lead I only | **0.836** (0.824–0.847) | 0.889 | 0.785 | 0.875 | 0.816 | 0.814 | 0.124 | 0.051 |
| 12-lead specialist | 12 leads | 0.927 (0.920–0.933) | 0.950 | 0.924 | 0.936 | 0.916 | 0.908 | 0.084 | 0.039 |
| Lead-I specialist | Lead I | 0.836 (0.825–0.847) | 0.889 | 0.785 | 0.876 | 0.814 | 0.817 | 0.122 | 0.039 |
| 12-lead specialist | Lead I only (not trained for it) | 0.466 (0.454–0.479) | 0.536 | 0.507 | 0.421 | 0.553 | 0.312 | 0.289 | 0.278 |

- **One model matches both specialists:** paired bootstrap differences −0.001 (−0.004 to +0.003) on 12 leads and −0.000 (−0.004 to +0.004) on Lead I.
- **The cost of a single lead is 0.090 AUROC** (0.081 to 0.101), largest for MI (−0.14): Lead I views the lateral wall and misses most inferior and anterior infarcts.
- **Calibration:** expected calibration error 0.026 (12-lead) and 0.051 (Lead I); probabilities are within a few percentage points of observed frequencies on average.
- **int8 quantization** changed test AUROC by at most 0.0015. Latency: 3.4 ms p95 for one ECG on one core of a 10th-generation Intel Core i3 laptop (model only).

### By subgroup (deployed model)

| Subgroup | ECGs | 12 leads | Lead I only | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|---|
| All | 2,158 | 0.926 (0.919–0.933) | 0.836 (0.824–0.848) | 0.945 | 0.928 | 0.935 | 0.922 | 0.901 |
| Male | 1,110 | 0.934 (0.925–0.942) | 0.842 (0.827–0.857) | 0.952 | 0.942 | 0.951 | 0.922 | 0.903 |
| Female | 1,048 | 0.917 (0.906–0.928) | 0.829 (0.814–0.843) | 0.938 | 0.910 | 0.917 | 0.923 | 0.898 |
| Age under 40 | 284 | 0.919 (0.891–0.942) | 0.802 (0.734–0.864) | 0.849 | 0.971 | 0.936 | 0.876 | 0.961 |
| Age 40–59 | 639 | 0.919 (0.903–0.933) | 0.803 (0.773–0.830) | 0.920 | 0.934 | 0.947 | 0.896 | 0.896 |
| Age 60–74 | 706 | 0.924 (0.911–0.937) | 0.807 (0.787–0.829) | 0.940 | 0.908 | 0.939 | 0.928 | 0.903 |
| Age 75 and over | 529 | 0.899 (0.883–0.915) | 0.806 (0.785–0.826) | 0.944 | 0.883 | 0.881 | 0.928 | 0.857 |

Per-class columns are 12-lead.

- **Women score lower than men** (0.917 vs 0.934), mostly in MI (0.910 vs 0.942) and STTC (0.917 vs 0.951). The intervals barely overlap; this gap should be treated as real until a formal test shows otherwise.
- **Patients 75 and over score lowest** (0.899), with MI, STTC and HYP all weaker. A likely reason is that older patients more often carry several overlapping abnormalities.
- **Normal ECGs in patients under 40 are recognised less well** (NORM 0.849), on a small group (284 ECGs) with wide intervals.
- **Every age group scores below the overall figure in Lead-I mode** (about 0.80 each against 0.836 overall). Part of the pooled AUROC comes from telling older patients from younger ones, whose ECGs differ and who carry different labels, rather than from reading abnormalities within an age group. Within-group numbers are the more honest description of single-lead performance.

### Abstention

A rule-based check runs before the model: it refuses signals over 10 mV, a flat Lead I, and noise above 0.15 mV (12-lead) or 0.075 mV (Lead I), estimated from sample-to-sample differences. The limits were set where added noise cost more than about 0.03 AUROC; the Lead-I limit is stricter because a single lead has no other leads to average noise against.

| Test set | Mode | All ECGs | Accepted only | Coverage |
|---|---|---|---|---|
| Clean | 12 leads | 0.926 | 0.926 | 99.9% |
| Half with 0–0.5 mV added noise | 12 leads | 0.877 | 0.920 | 64.3% |
| Half with 0–0.5 mV added noise | Lead I | 0.754 | 0.827 | 57.8% |

## Known failure modes

From the 15 worst test predictions and the two refused recordings (`results/failure_gallery.md`, with a likely reason for each):

- **Old or hedged inferior infarcts are missed.** Several worst cases are reports of an old inferior MI or "inferior damage cannot be excluded" that the model reads as normal.
- **Left anterior fascicular block can be read as MI**, a known mimic: it changes the inferior leads in a way that resembles an old inferior infarct (record 10563, MI 0.96).
- **Some "errors" are label errors.** In several cases the cardiologist's own report contradicts the PTB-XL label (for example, a report of a normal ECG labelled STTC and HYP). Several labels come from unconfirmed reports.
- **Genuine very high voltages can be refused.** One real hypertrophy patient with waves of 11.4 mV is turned away by the 10 mV saturation limit, which cannot tell a tall heartbeat from an artefact spike.
- **Noise detection was tuned on random static only.** Baseline wander (slow drift) is largely ignored by the estimator, and muscle tremor and motion artefacts were not tested.

## Limitations and caveats

- **"Lead I only" is simulated.** It is Lead I taken from a 12-lead hospital recording. A real handheld device records Lead I between two fingers, with different electrodes, filtering and noise; performance on real single-lead devices is unknown and probably lower.
- **One institution, one era.** All data comes from a single German centre. Transfer to other populations, machines or recording settings has not been tested.
- **A design choice used the test set.** Fixed-scale normalization was adopted after comparing it with per-lead normalization on the test fold (`results/normalization_experiment.md`). The effect was large (HYP 0.835 to 0.901) and predicted in advance from the failure analysis, but strictly, the test fold is no longer untouched.
- **Single training run.** Reruns differ by about ±0.005 AUROC from GPU randomness; the reported model is the first run, not the best of several.
- **Subgroups are small,** especially under 40. Their intervals are wide.

## Ethical considerations

PTB-XL is de-identified and openly licensed (CC BY 4.0). The browser demo processes recordings locally; no ECG leaves the visitor's device. Probability outputs can look authoritative: the demo shows a research-use disclaimer on every screen and refuses to answer on unreadable signals rather than guessing.

## How to reproduce

```bash
pip install -e ".[train,dev]"
python -m training.data                              # cache PTB-XL (download it first)
python -m training.train --leads dropout --epochs 30
python -m training.report                            # overall table, CIs, calibration
python -m training.subgroups                         # this card's subgroup table
python -m training.abstention_eval
python -m training.failures
python -m training.export                            # ONNX, int8, latency
```

## Citation for the data

Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.
