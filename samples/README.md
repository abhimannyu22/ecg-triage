# Sample ECGs

These 12 recordings are taken from the PTB-XL test fold (fold 10), downsampled version (100 Hz),
values in millivolts, one column per lead (I, II, III, aVR, aVL, aVF, V1–V6).

Source: Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020).
PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.
Published on PhysioNet (https://physionet.org/content/ptb-xl/1.0.3/) under the
Creative Commons Attribution 4.0 International License (CC BY 4.0).
No changes were made to the signal values other than rounding to 0.001 mV and saving as CSV.

`manifest.json` lists each file with its PTB-XL labels, the original cardiologist report,
and the expected model output (used by the automated tests).