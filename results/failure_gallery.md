| # | ECG id | True | Predicted | Biggest error | Age / Sex | Cardiologist report | Notes | Why? (your analysis) |
|---|---|---|---|---|---|---|---|---|
| 01 | 1447 | MI, HYP | NORM 0.97 | missed MI (said 0.00) | 64 / F | sinus arytmi vÄnster el-axel litet intraventrikulÄrt retledningshinder | static noise |  |
| 02 | 7895 | MI | NORM 0.98 | missed MI (said 0.00) | 61 / M | sinusrhythmus lagetyp normal st.n. inferiorem infarkt |  |  |
| 03 | 1745 | HYP | NORM 0.98 | missed HYP (said 0.00) | 71 / F | sinusrhythmus lagetyp normal vorhofsueberlastung links moeglich normal |  |  |
| 04 | 11132 | STTC, HYP | NORM 0.67 | missed HYP (said 0.01) | 64 / M | premature atrial contraction(s), bigeminy. sinus rhythm. otherwise normal ecg. |  |  |
| 05 | 1268 | STTC | NORM 0.98 | missed STTC (said 0.01) | 35 / M | sinusrhythmus lagetyp normal unspezifisches abnormes t | static noise |  |
| 06 | 4167 | NORM, CD, HYP | NORM 0.96 | missed HYP (said 0.00) | 66 / F | sinusrhythmus lagetyp normal intraventr. leitungsstoerung avf vorhofsueberbelastung links moeglich t- veraenderungen neg iii p neg v1 ekg wahrscheinlich normal |  |  |
| 07 | 10766 | STTC, CD, HYP | NORM 0.69 | missed CD (said 0.02) | 79 / M | sinusrhythmus lagetyp normal unspezifischer intraventrikulÄrer block | baseline drift, static noise, burst noise |  |
| 08 | 13819 | MI | NORM 0.98 | missed MI (said 0.01) | 56 / M | sinusrhythmus qrs(t) abnormal inferiorer myokardschaden nicht auszuschliessen |  |  |
| 09 | 378 | CD | NORM 0.96 | missed CD (said 0.01) | 17 / F | sinus arrhythmie rechtstyp linksposteriorer hemiblock | static noise |  |
| 10 | 10563 | STTC, CD, HYP | MI 0.97, CD 0.84 | false MI (said 0.97) | 300 / F | sinus rhythm. abnormal left axis deviation. r-s transition zone in v leads displaced to the right. left anterior fascicular block. left ventricular hypertrophy. st & t abnormality, consider high lateral ischemia or left ventricular strain. |  |  |
| 11 | 3579 | MI | NORM 0.98 | missed MI (said 0.01) | 58 / F | sinusrhythmus qrs(t) abnormal inferiorer infarkt wahrscheinlich alt |  |  |
| 12 | 19017 | MI | NORM 0.94 | missed MI (said 0.01) | 63 / F | sinusrhythmus lagetyp normal qrs(t) abnormal inferiorer myokardschaden nicht auszuschliessen |  |  |
| 13 | 17648 | STTC | NORM 0.97 | missed STTC (said 0.01) | 58 / F | sinus rhythm. prolonged qt, this may be due to a drug effect or an electrolyte disturbance. |  |  |
| 14 | 2938 | STTC | NORM 0.98 | missed STTC (said 0.02) | 55 / F | sinusrhythmus lagetyp normal unspezifisches abnormes t |  |  |
| 15 | 19664 | CD, HYP | NORM 0.62 | missed HYP (said 0.01) | 85 / F | sinusrhythmus a-v block i lagetyp normal periphere niederspannung | baseline drift |  |
| S1 | 11124 | NORM | nothing above 0.5 | missed NORM (said 0.30) | 28 / M | sinus rhythm. normal ecg. | burst noise, over 10 mV (max 13.0 mV) |  |
| S2 | 17638 | CD, HYP | CD 0.60, HYP 0.79 | correct (all classes within 0.5) | 75 / M | sinus rhythm. possible left atrial enlargement. left axis deviation. left anterior fascicular block. voltages are high in limb leads suggesting lvh. deep but narrow q waves in i, avl may indicate septal hypertrophy. | baseline drift, over 10 mV (max 11.4 mV) |  |
