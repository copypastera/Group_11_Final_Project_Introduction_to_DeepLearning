# MC Dropout · Submitted results

Means across independent runs. Coverage and risk use the predictive entropy cutoff estimated from the 80th percentile of site A validation scores.

| Site | Runs | AUROC | AP | FNR | Error AUROC | AURC | Coverage | Risk | Accepted FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 0.8351 | 0.7116 | 45.9% | 0.7195 | 0.0841 | 81.4% | 12.8% | 47.3% |
| B | 3 | 0.7740 | 0.6428 | 71.3% | 0.6796 | 0.1242 | 90.1% | 19.5% | 76.9% |
| C | 3 | 0.7148 | 0.5370 | 56.0% | 0.6928 | 0.1294 | 78.4% | 15.6% | 59.5% |
| D | 3 | 0.6628 | 0.3501 | 76.5% | 0.6608 | 0.1370 | 87.4% | 17.0% | 84.4% |

![Risk by site](figures/risk_coverage.png)

## Error AUROC by uncertainty score

| Score | A | B | C | D |
|---|---:|---:|---:|---:|
| Predictive H | 0.7195 | 0.6796 | 0.6928 | 0.6608 |
| Expected H | 0.7094 | 0.6832 | 0.6909 | 0.6524 |
| Mutual info | 0.4625 | 0.5487 | 0.4599 | 0.5306 |
| Variance | 0.5713 | 0.6197 | 0.5450 | 0.5868 |

[Download means and sample standard deviations](summary.csv)
