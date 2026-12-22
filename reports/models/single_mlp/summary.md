# Single MLP · Submitted results

Means across independent runs. Coverage and risk use the predictive entropy cutoff estimated from the 80th percentile of site A validation scores.

| Site | Runs | AUROC | AP | FNR | Error AUROC | AURC | Coverage | Risk | Accepted FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 0.8392 | 0.7083 | 57.2% | 0.7405 | 0.0835 | 80.9% | 13.3% | 69.3% |
| B | 3 | 0.7699 | 0.6242 | 83.9% | 0.7122 | 0.1307 | 91.4% | 21.3% | 90.5% |
| C | 3 | 0.7183 | 0.5244 | 61.5% | 0.6685 | 0.1194 | 76.8% | 13.8% | 77.5% |
| D | 3 | 0.6704 | 0.3642 | 83.1% | 0.6518 | 0.1361 | 89.9% | 16.3% | 93.4% |

![Risk by site](figures/risk_coverage.png)


[Download means and sample standard deviations](summary.csv)
