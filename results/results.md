| Model | Input | Macro AUROC (95% CI) | NORM | MI | STTC | CD | HYP | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| 12-lead model | 12 leads | 0.927 (0.920 to 0.933) | 0.950 | 0.924 | 0.936 | 0.916 | 0.908 | 0.084 | 0.039 |
| 12-lead model | Lead I only | 0.466 (0.454 to 0.479) | 0.536 | 0.507 | 0.421 | 0.553 | 0.312 | 0.289 | 0.278 |
| Lead-I model | Lead I | 0.836 (0.825 to 0.847) | 0.889 | 0.785 | 0.876 | 0.814 | 0.817 | 0.122 | 0.039 |
| Dropout model | 12 leads | 0.926 (0.919 to 0.933) | 0.945 | 0.928 | 0.935 | 0.922 | 0.901 | 0.084 | 0.026 |
| Dropout model | Lead I only | 0.836 (0.824 to 0.847) | 0.889 | 0.785 | 0.875 | 0.816 | 0.814 | 0.124 | 0.051 |

| Comparison | Macro AUROC difference (95% CI) | Real difference? |
|---|---|---|
| Dropout vs 12-lead model (12 leads) | -0.001 (-0.004 to +0.003) | no - CI includes 0 |
| Dropout vs Lead-I model (Lead I) | -0.000 (-0.004 to +0.004) | no - CI includes 0 |
| 12 leads vs Lead I (dropout model) | +0.090 (+0.081 to +0.101) | yes |
