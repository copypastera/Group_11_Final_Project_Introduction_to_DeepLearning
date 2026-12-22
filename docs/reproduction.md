# Reproduction guide

To review the submitted work, open the [research report](../reports/group-report.pdf), [slides](../reports/slides.pptx) or [results by site](../reports/summary.md). The table below lists the inputs needed to reproduce each part of the study.

| Goal | Command | Required inputs |
|---|---|---|
| Rebuild all model reports and the comparison | `report` | [Aggregate tables](../results/reference/) included in Git |
| Verify the original dataset | `check --exact` | Eight original files in `data/prepared/` |
| Verify the submitted metrics | `audit` | Prepared data and [archived probabilities](../results/reference/README.md#local-probability-audit) |
| Train and evaluate on CPU | `run` | Verified prepared data |
| Recalculate metrics from a Python run | `replay` | A completed run with its metadata, saved probabilities and diagnostic tables |

## Set up Python 3.11

Run these commands from the repository root in Windows PowerShell. They use the virtual environment directly, so you can skip shell activation. For Linux and macOS, see the [setup instructions](../README.md#reproduce-the-report).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Rebuild the submitted results

```powershell
.\.venv\Scripts\python.exe -m driams report
```

The command prints the path to a new `summary.md` under `runs/`. The same directory contains `summary.csv`, five comparison figures and three model reports under `models/`. A clean checkout includes all the input tables. This step leaves the original PDF and slides unchanged.

### Work with one model

Use the same identifier with `report`, `run` or `replay`. Each command creates a fresh output folder. The program prints the path to the report when it finishes.

| Identifier | Output inside a run | Study schedule |
|---|---|---|
| `single_mlp` | `models/single_mlp/` | 3 seeds, 1 deterministic pass each |
| `mc_dropout` | `models/mc_dropout/` | 3 seeds, 50 stochastic passes per seed |
| `deep_ensemble` | `models/deep_ensemble/` | 3 independent groups of 5 networks |

```powershell
# Read only the submitted MC Dropout tables
.\.venv\Scripts\python.exe -m driams report --model mc_dropout

# Train only MC Dropout from prepared data
.\.venv\Scripts\python.exe -m driams run --model mc_dropout --out runs/dropout-study

# Recompute its metrics from the saved draws
.\.venv\Scripts\python.exe -m driams replay runs/dropout-study
```

When replaying a single-model run, the CLI reads the model name from `run.json`. For a full run, adding `--model` selects the corresponding model directory. Pass the run root to `replay` so it can find the configuration.

## Verify the original data and predictions

The [data guide](../data/README.md) describes the course export and how to build the splits from DRIAMS. The prepared data and original predictions are stored outside Git.

```powershell
.\.venv\Scripts\python.exe -m driams check --exact
.\.venv\Scripts\python.exe -m driams audit
```

Use `check --exact` for the original export. For a rebuild, use `check` to verify the split assignments, labels, row order and spectrum fingerprints independently of file compression. The audit recalculates validation cutoffs and test metrics from saved probabilities without training or inference.

## Train and compare a new run

```powershell
.\.venv\Scripts\python.exe -m driams run --out runs/full
.\.venv\Scripts\python.exe -m driams replay runs/full
```

Choose a new output directory each time or omit `--out` for a timestamped folder. Use `run --quick` only to check the pipeline with one epoch.

Read `delta_vs_reference.csv` as the new mean minus the submitted mean for each method, site and uncertainty score. The original runs used different hardware and software versions. The input checks, evaluation audit and report rebuild have been verified. Exact agreement after retraining remains unverified.

## Present the findings

1. [Site differences](../reports/figures/shift.png) show why the external evaluation matters. The 92.67% accuracy measures how well a classifier identifies the collection site.
2. [AUROC and false-negative rate](../reports/figures/performance.png) distinguish ranking performance from errors at the 0.5 classification threshold.
3. [Error detection](../reports/figures/ranking.png) compares predictive entropy with expected entropy, mutual information and variance.
4. [Cutoff transfer](../reports/figures/transfer.png) and [risk–coverage curves](../reports/figures/curves.png) show the limits of a cutoff chosen on site A. On site D, the ensemble misclassified 16.12% of all accepted spectra. Among accepted spectra that were truly resistant, it missed 95.04%.
