# Deep ensemble · Submitted results

Means across independent runs. Coverage and risk use the predictive entropy cutoff estimated from the 80th percentile of site A validation scores.

| Site | Runs | AUROC | AP | FNR | Error AUROC | AURC | Coverage | Risk | Accepted FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 0.8436 | 0.7161 | 57.2% | 0.7636 | 0.0819 | 83.0% | 12.3% | 58.1% |
| B | 3 | 0.7802 | 0.6383 | 82.2% | 0.7176 | 0.1276 | 88.8% | 20.5% | 90.8% |
| C | 3 | 0.7188 | 0.5533 | 60.5% | 0.6289 | 0.1183 | 78.9% | 13.8% | 73.9% |
| D | 3 | 0.6743 | 0.3703 | 86.0% | 0.6551 | 0.1326 | 90.8% | 16.1% | 95.0% |

![Risk by site](figures/risk_coverage.png)

## Error AUROC by uncertainty score

| Score | A | B | C | D |
|---|---:|---:|---:|---:|
| Predictive H | 0.7636 | 0.7176 | 0.6289 | 0.6551 |
| Expected H | 0.7650 | 0.7181 | 0.6309 | 0.6534 |
| Mutual info | 0.6720 | 0.7179 | 0.6060 | 0.6275 |
| Variance | 0.7197 | 0.7197 | 0.6112 | 0.6475 |

## AUROC by ensemble size

| Members | A | B | C | D |
|---:|---:|---:|---:|
| 1 | 0.8423 | 0.7795 | 0.7186 | 0.6689 |
| 3 | 0.8428 | 0.7817 | 0.7196 | 0.6705 |
| 5 | 0.8436 | 0.7802 | 0.7188 | 0.6743 |

[Download means and sample standard deviations](summary.csv)
