| Model | Input | Macro AUROC (95% CI) | NORM | MI | STTC | CD | HYP | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| 12-lead model | 12 leads | 0.911 (0.903 to 0.919) | 0.942 | 0.927 | 0.935 | 0.919 | 0.832 | 0.090 | 0.034 |
| 12-lead model | Lead I only | 0.596 (0.580 to 0.610) | 0.604 | 0.602 | 0.449 | 0.716 | 0.609 | 0.298 | 0.262 |
| Lead-I model | Lead I | 0.838 (0.827 to 0.848) | 0.889 | 0.790 | 0.878 | 0.825 | 0.805 | 0.124 | 0.050 |
| Dropout model | 12 leads | 0.910 (0.902 to 0.918) | 0.941 | 0.922 | 0.933 | 0.919 | 0.835 | 0.091 | 0.042 |
| Dropout model | Lead I only | 0.832 (0.820 to 0.843) | 0.887 | 0.774 | 0.880 | 0.819 | 0.799 | 0.122 | 0.033 |

| Comparison | Macro AUROC difference (95% CI) | Real difference? |
|---|---|---|
| Dropout vs 12-lead model (12 leads) | -0.001 (-0.005 to +0.003) | no - CI includes 0 |
| Dropout vs Lead-I model (Lead I) | -0.006 (-0.010 to -0.001) | yes |
| 12 leads vs Lead I (dropout model) | +0.079 (+0.070 to +0.088) | yes |
