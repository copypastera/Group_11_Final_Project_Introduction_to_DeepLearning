# Cross-site uncertainty · Submitted results

All tables use test data. Training, model selection and cutoff selection use site A only. The unit of analysis is a spectrum. The study has no patient-level split.

## Site differences

![Site diagnostic and centroid distances](figures/shift.png)

The site classifier uses balanced subsamples from A-train and B–D. Its out-of-fold accuracy describes site differences. It is independent of resistance prediction.

## Classification and error detection

Values are means across runs. Classification AUROC includes sample SD where available. Error AUROC uses predictive entropy to rank incorrect classifications. FNR is the fraction of true R spectra classified as S at the 0.5 threshold.

| Method | Site | Runs | AUROC | AP | FNR | Error AUROC | AURC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic | A | 1 | 0.8284 | 0.6944 | 62.3% | 0.7715 | 0.0862 |
| Logistic | B | 1 | 0.7583 | 0.6014 | 86.2% | 0.7036 | 0.1414 |
| Logistic | C | 1 | 0.6771 | 0.4401 | 67.0% | 0.6582 | 0.1411 |
| Logistic | D | 1 | 0.6151 | 0.2683 | 85.4% | 0.6403 | 0.1553 |
| Single MLP | A | 3 | 0.8392 ± 0.0114 | 0.7083 | 57.2% | 0.7405 | 0.0835 |
| Single MLP | B | 3 | 0.7699 ± 0.0061 | 0.6242 | 83.9% | 0.7122 | 0.1307 |
| Single MLP | C | 3 | 0.7183 ± 0.0077 | 0.5244 | 61.5% | 0.6685 | 0.1194 |
| Single MLP | D | 3 | 0.6704 ± 0.0024 | 0.3642 | 83.1% | 0.6518 | 0.1361 |
| MC Dropout | A | 3 | 0.8351 ± 0.0197 | 0.7116 | 45.9% | 0.7195 | 0.0841 |
| MC Dropout | B | 3 | 0.7740 ± 0.0132 | 0.6428 | 71.3% | 0.6796 | 0.1242 |
| MC Dropout | C | 3 | 0.7148 ± 0.0014 | 0.5370 | 56.0% | 0.6928 | 0.1294 |
| MC Dropout | D | 3 | 0.6628 ± 0.0065 | 0.3501 | 76.5% | 0.6608 | 0.1370 |
| Deep ensemble | A | 3 | 0.8436 ± 0.0021 | 0.7161 | 57.2% | 0.7636 | 0.0819 |
| Deep ensemble | B | 3 | 0.7802 ± 0.0024 | 0.6383 | 82.2% | 0.7176 | 0.1276 |
| Deep ensemble | C | 3 | 0.7188 ± 0.0007 | 0.5533 | 60.5% | 0.6289 | 0.1183 |
| Deep ensemble | D | 3 | 0.6743 ± 0.0026 | 0.3703 | 86.0% | 0.6551 | 0.1326 |

![Classification by site](figures/performance.png)

![Ranking by score](figures/ranking.png)

## Transfer of the source cutoff

For each run, accept predictive entropy at or below the higher empirical 80th percentile on A validation. Coverage is the accepted fraction. Risk counts errors among accepted spectra. Accepted FNR uses only accepted spectra with true label R as its denominator.

![Source cutoff transfer](figures/transfer.png)

| Method | Site | Coverage | Risk | Accepted FNR |
|---|---|---:|---:|---:|
| Logistic | A | 83.2% | 13.7% | 60.6% |
| Logistic | B | 91.5% | 21.6% | 91.3% |
| Logistic | C | 73.0% | 15.6% | 77.7% |
| Logistic | D | 87.0% | 18.7% | 91.4% |
| Single MLP | A | 80.9% | 13.3% | 69.3% |
| Single MLP | B | 91.4% | 21.3% | 90.5% |
| Single MLP | C | 76.8% | 13.8% | 77.5% |
| Single MLP | D | 89.9% | 16.3% | 93.4% |
| MC Dropout | A | 81.4% | 12.8% | 47.3% |
| MC Dropout | B | 90.1% | 19.5% | 76.9% |
| MC Dropout | C | 78.4% | 15.6% | 59.5% |
| MC Dropout | D | 87.4% | 17.0% | 84.4% |
| Deep ensemble | A | 83.0% | 12.3% | 58.1% |
| Deep ensemble | B | 88.8% | 20.5% | 90.8% |
| Deep ensemble | C | 78.9% | 13.8% | 73.9% |
| Deep ensemble | D | 90.8% | 16.1% | 95.0% |

![Risk and coverage curves](figures/curves.png)

The curves sweep all coverage levels separately at each site. AURC averages the risk at every accepted count, including ties in expectation. Lower is better.

## Baseline sweep

These AUROCs come from the separate validation-selected baseline experiment. Its estimates can differ slightly from the main study.

| Model | A | B | C | D |
|---|---:|---:|---:|---:|
| CNN1D | 0.7138 | 0.5939 | 0.5915 | 0.5459 |
| MLP | 0.8391 | 0.7694 | 0.7184 | 0.6704 |
| Logistic | 0.8285 | 0.7583 | 0.6770 | 0.6151 |

## Ensemble size

Mean AUROC using the first *k* seeds of each ensemble run.

| Members | A | B | C | D |
|---:|---:|---:|---:|---:|
| 1 | 0.8423 | 0.7795 | 0.7186 | 0.6689 |
| 3 | 0.8428 | 0.7817 | 0.7196 | 0.6705 |
| 5 | 0.8436 | 0.7802 | 0.7188 | 0.6743 |

This retrospective course project does not establish clinical utility or a target-site risk guarantee.
