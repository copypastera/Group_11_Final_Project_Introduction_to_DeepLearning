# Predictive uncertainty under cross-site distribution shifts

**Group 11 · Introduction to Deep Learning**

*Escherichia coli* · Ciprofloxacin · DRIAMS 2018 · 4,383 spectra from four sites

[Research report](reports/group-report.pdf) · [Slides](reports/slides.pptx) · [Results by site](reports/summary.md) · [Study protocol](docs/protocol.pdf) · [Reproduction guide](docs/reproduction.md)

Can a model tell when its predictions become unreliable at a new hospital? We trained on site A and evaluated on a held-out split of A and three external sites. The deep ensemble achieved the highest mean AUROC at all four sites. Yet its AUROC fell from **0.8436 on A to 0.6743 on D**. A cutoff calibrated for 80% coverage on A validation accepted **90.75%** of predictions on D. Among accepted spectra that were truly resistant, the ensemble classified **95.04%** as susceptible.

![Mean classification AUROC and false-negative rates by method and site](reports/figures/performance.png)

The figures and tables use the [original group results](results/reference/). The Python implementation can regenerate this report offline, audit saved predictions, or train from scratch. The historical numbers remain separate from new runs. This is a retrospective course study with no clinical deployment or target-site risk guarantee.

## Model pipelines

Each model has its own training schedule, inference code, saved probabilities and evaluation tables. The directory names match across the source code, reference results and generated runs.

| Model | Training | Inference | Submitted results | Report |
|---|---|---|---|---|
| Single MLP | [training.py](driams/pipelines/single_mlp/training.py) | [inference.py](driams/pipelines/single_mlp/inference.py) | [single_mlp](results/reference/models/single_mlp/) | [Summary](reports/models/single_mlp/summary.md) · [Analysis](reports/models/single_mlp/analysis.docx) |
| MC Dropout | [training.py](driams/pipelines/mc_dropout/training.py) | [inference.py](driams/pipelines/mc_dropout/inference.py) | [mc_dropout](results/reference/models/mc_dropout/) | [Summary](reports/models/mc_dropout/summary.md) · [Analysis](reports/models/mc_dropout/analysis.docx) |
| Deep Ensemble | [training.py](driams/pipelines/deep_ensemble/training.py) | [inference.py](driams/pipelines/deep_ensemble/inference.py) | [deep_ensemble](results/reference/models/deep_ensemble/) | [Summary](reports/models/deep_ensemble/summary.md) · [Analysis](reports/models/deep_ensemble/analysis.docx) |

[Shared training code](driams/training.py) implements the MLP, optimizer, validation loop, early stopping and checkpoint storage. [Baselines](driams/baselines.py) cover logistic regression and the exploratory MLP and CNN1D sweep. They run separately from the three uncertainty pipelines.

## Reproduce the report

Run from the repository root with **Python 3.11**. The project uses regular Python modules throughout.

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows and Linux, install the CPU build of PyTorch first. On macOS, skip the first line.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m driams report
python -m unittest discover -s tests -v
```

The report command reads the [submitted tables](results/reference/) included in Git. A clean checkout is sufficient. Open `runs/report-<timestamp>/summary.md` for the comparison and five figures. Each `models/<name>/` folder contains a separate Markdown report, CSV summary and risk–coverage plot. To rebuild one report, use `python -m driams report --model mc_dropout`.

## Reproduce the experiment

### 1. Choose a data source

- **Prepared course data** — place the six NPZ files, `manifest.csv` and `config.json` directly in `data/prepared/`. The original project workspace already has them. Use `python -m driams check --exact` to verify the eight file hashes.
- **Extracted DRIAMS** — follow the [data layout and source links](data/README.md). Run `python -m driams prepare --raw data/raw` once to generate a new `data/prepared/`. If the prepared folder already exists, use a different `--out` and pass it to `check` and `run` with `--data`.

The input files and sample-level predictions stay outside Git. A rebuild may have different CSV line endings or ZIP compression. The default check still requires the original row identities, labels, ordering, split membership and exact float32 spectrum fingerprints.

### 2. Train and evaluate

```bash
python -m driams check
python -m driams run --out runs/full
```

The full run includes site diagnostics, the baseline sweep, the three uncertainty pipelines and a comparison. Choose a **new** output directory or omit `--out` to use a timestamp. The default is four CPU threads. Use `--threads 1` to reduce parallelism.

To train only one model, choose one of these commands. Each skips the other models, the exploratory baselines and the site classifier.

```bash
python -m driams run --model single_mlp
python -m driams run --model mc_dropout
python -m driams run --model deep_ensemble
```

For an integration check, add `--quick` to use one epoch, one run, three MC passes and two ensemble members. Only the full profile follows the study schedule.

```text
runs/full/
├── run.json                  # Configuration, environment and source/data hashes
├── models/
│   ├── single_mlp/           # Deterministic probabilities
│   ├── mc_dropout/           # Stochastic dropout passes
│   └── deep_ensemble/        # Member probabilities and ablation.csv
├── baselines/                # Logistic reference and validation-selected sweep
├── diagnostics/              # Cohort counts, site confusion and centroid distances
├── figures/                  # Cross-model comparison
├── summary.md
├── summary.csv
└── delta_vs_reference.csv
```

| Inside each `models/<name>/` folder | Contents |
|---|---|
| `checkpoints/`, `training_runs.csv`, `training_history.csv` | Selected weights, seed, best epoch, validation NLL and training history |
| `draws/`, `timing.csv` | Validation and test probabilities for this model, plus inference durations |
| `metrics.csv`, `predictions.csv`, `curves.csv` | Per-run metrics, sample-level predictions and predictive entropy risk–coverage points |
| `summary.md`, `summary.csv`, `figures/` | Model-specific tables, means, standard deviations and risk–coverage plot |
| `delta_vs_reference.csv` | New means minus submitted means for the same method, site and uncertainty score |

To recompute metrics from saved probabilities, use `python -m driams replay runs/full`. Add `--model deep_ensemble` to evaluate just the ensemble. Replay also reads the previous combined `draws/` format. It does not fit a model.

### 3. Verify reproducibility

The original executions used different PyTorch and scikit-learn versions on CPU and GPUs. The Python pipeline fixes the protocol and provides one CPU environment. Compare means and run variability using `delta_vs_reference.csv`. Exact retraining equality across environments is unverified.

When the original local result folders are available, run `python -m driams audit`. It aligns archived probabilities with the prepared labels, recalculates the cutoffs from validation A, and checks **112 main rows and 36 ablation rows**, with **23 numeric fields per row** and an absolute tolerance of `1e-9`. These checks passed on the supplied files. They validate evaluation logic independently of training. See [provenance and verification boundaries](results/reference/README.md).

## Study design

| Split | Purpose | S | R | Total |
|---|---|---:|---:|---:|
| A train | Model fitting and RMS scale | 695 | 247 | 942 |
| A validation | Model selection and uncertainty cutoffs | 149 | 53 | 202 |
| A test | Held-out source reference | 149 | 53 | 202 |
| B test | External evaluation | 154 | 58 | 212 |
| C test | External evaluation | 698 | 188 | 886 |
| D test | External evaluation | 1,568 | 371 | 1,939 |

Each sample has 6,000 binned intensities. The binary task keeps explicit susceptible (S = 0) and resistant (R = 1) labels. Site A uses two stratified splits with seed 42. The scale is a single global RMS estimated on A-train. Target labels enter descriptive diagnostics and retrospective scoring only.

![Site classifier confusion matrix and distances between mean spectra](reports/figures/shift.png)

A five-fold classifier identified the collection site with **92.67%** accuracy on balanced samples of 58 spectra per site and class. The distance plot uses 30 equal-size subsamples. These diagnostics show that site information is present in the inputs. They do not identify its cause.

### Models and selection

| Method | Protocol |
|---|---|
| Logistic regression | Select L2 regularization from five C values by minimum validation negative log likelihood (NLL) among converged fits |
| Baseline MLP and 1D CNN | Compare two regularization settings by mean A-validation NLL over seeds 42, 43 and 44 |
| Single MLP | One deterministic prediction per trained network, seeds 42, 43 and 44 |
| MC Dropout | Same seeds, 50 stochastic passes per network with only dropout active |
| Deep ensemble | Average sigmoid probabilities across five members per run, seeds 42–46, 52–56 and 62–66. Compare the first 1, 3 and 5 members |

The main MLP uses widths 6,000 → 128 → 64 → 1, ReLU, dropout 0.50, unweighted binary cross-entropy with logits, AdamW, learning rate 0.001, weight decay 0.001 and batch size 64. Training saves the lowest validation NLL across at most 100 epochs. Early stopping uses patience 12 and minimum improvement 0.0001. The study fixes this MLP configuration separately from the exploratory baseline sweep.

### Which methods generalize?

Mean classification AUROC across independent runs, with a single fit for logistic regression.

| Method | A | B | C | D |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8284 | 0.7583 | 0.6771 | 0.6151 |
| Single MLP | 0.8392 | 0.7699 | 0.7183 | 0.6704 |
| MC Dropout | 0.8351 | 0.7740 | 0.7148 | 0.6628 |
| Deep ensemble | **0.8436** | **0.7802** | **0.7188** | **0.6743** |

The separate exploratory baseline achieved 0.7138 on A and 0.5459 on D with the 1D CNN. The [full tables](reports/summary.md) include average precision, false-negative rate (FNR), error detection and ablations. Small differences in three-run means do not establish statistical superiority.

### Can uncertainty flag errors?

We label a classification error as positive for error AUROC. The prediction threshold is 0.5. Predictive entropy measures uncertainty in the mean probability. Expected entropy averages the individual entropies. Their difference gives mutual information. Variance measures dispersion of the probabilities.

![Error AUROC for four uncertainty scores](reports/figures/ranking.png)

On D, predictive entropy ranked errors better than mutual information for MC Dropout (0.661 vs 0.531) and deep ensembles (0.655 vs 0.628). The ordering varies by site. For example, ensemble variance scored 0.720 on B, slightly above predictive entropy at 0.718.

### Does the validation cutoff transfer?

The shared `cov80` rule accepts uncertainty scores at or below the higher empirical 80th percentile on A validation. Each run and score gets its own cutoff, fixed across test sites. The Python pipeline also reports `risk10_*`, the largest validation coverage with empirical risk at most 10%. The cross-method figures use `cov80` throughout.

![Coverage, selective risk and false-negative rate among accepted resistant spectra](reports/figures/transfer.png)

On D, the ensemble's error rate among accepted predictions was **16.12%**. The **95.04%** accepted FNR uses a smaller denominator, the truly resistant spectra in that accepted set. Reporting both reveals errors that an overall average can hide.

![Mean risk–coverage curves for all four sites](reports/figures/curves.png)

Risk is the error rate among accepted predictions. Each curve accepts spectra in order of increasing predictive entropy. Ties contribute their expected error. AURC averages risk across all nonempty accepted counts. Each metric is computed within a run before averaging across runs.

**Limitations.** The split is spectrum-level. Patient-level independence cannot be confirmed. Site A validation is reused for checkpoint selection and cutoff estimation. The external sites were explored during EDA. The study covers one year and one species–antibiotic pair.

## Repository map

| Path | Responsibility |
|---|---|
| [driams/__main__.py](driams/__main__.py) · [config.py](driams/config.py) | CLI, run metadata and fixed protocol |
| [prepare.py](driams/prepare.py) · [data.py](driams/data.py) · [eda.py](driams/eda.py) | Raw table import, validation, splitting, scaling and diagnostics |
| [pipelines/](driams/pipelines/) · [runner.py](driams/pipelines/runner.py) | Independent training and inference with a separate output directory per model |
| [training.py](driams/training.py) · [baselines.py](driams/baselines.py) | Shared neural training loop and exploratory baseline selection |
| [artifacts.py](driams/artifacts.py) | Validate model-specific tables before comparing them |
| [metrics.py](driams/metrics.py) · [evaluate.py](driams/evaluate.py) | Uncertainty, threshold selection, scoring and replay |
| [audit.py](driams/audit.py) · [report.py](driams/report.py) · [figures.py](driams/figures.py) | Submitted probability checks and report generation |
| [tests/](tests/) · [results/reference/](results/reference/) | Data-independent checks and frozen aggregate tables |
| [reports/](reports/) · [docs/](docs/) | Original [editable report](reports/group-report.docx), [model reports](reports/models/), presentation, study protocol and guides |

The original notebooks and course handoff are retained locally under `archive/`. Historical model artifacts are in `runs/original/`. Neither directory is needed to render the report or train from prepared data.
