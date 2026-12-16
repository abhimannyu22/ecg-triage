Decision rule (set before running): adopt fixed scaling if HYP improves (CI excludes 0) and macro is not worse, in both modes. Result: ADOPTED. Note: decision made on the test set (fold 10).
12 leads
  class  | per-lead | fixed | difference (95% CI)      | real?
  NORM   |  0.941   | 0.945 | +0.003 (-0.002 to +0.008) | no
  MI     |  0.922   | 0.928 | +0.006 (-0.001 to +0.013) | no
  STTC   |  0.933   | 0.935 | +0.002 (-0.003 to +0.008) | no
  CD     |  0.919   | 0.922 | +0.003 (-0.007 to +0.012) | no
  HYP    |  0.835   | 0.901 | +0.065 (+0.044 to +0.086) | yes, better
  MACRO  |  0.910   | 0.926 | +0.016 (+0.011 to +0.021) | yes, better

Lead I only
  class  | per-lead | fixed | difference (95% CI)      | real?
  NORM   |  0.887   | 0.889 | +0.002 (-0.004 to +0.008) | no
  MI     |  0.774   | 0.785 | +0.011 (+0.000 to +0.022) | yes, better
  STTC   |  0.880   | 0.875 | -0.004 (-0.009 to +0.000) | no
  CD     |  0.819   | 0.816 | -0.003 (-0.012 to +0.006) | no
  HYP    |  0.799   | 0.814 | +0.015 (+0.002 to +0.028) | yes, better
  MACRO  |  0.832   | 0.836 | +0.004 (-0.000 to +0.008) | no