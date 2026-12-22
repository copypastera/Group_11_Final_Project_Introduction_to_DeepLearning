# Data inputs

The [reference tables](../results/reference/) are sufficient for `python -m driams report`. The pipeline reads prepared data from `data/prepared/` by default. Git excludes the raw tables, split files, manifest and row-level outputs.

## Use the course export

Place these eight original files in one directory. Keep the compressed arrays intact for the byte-level check.

```text
data/prepared/
├── config.json
├── manifest.csv
├── train.npz
├── val.npz
├── test_A.npz
├── test_B.npz
├── test_C.npz
└── test_D.npz
```

Run `python -m driams check --exact` from the repository root. If the export lives elsewhere, use `python -m driams check --data "path/to/export" --exact` and the same `--data` option with `run`.

## Build from the extracted source

The original EDA cites [DRIAMS on Dryad](https://doi.org/10.5061/dryad.bzkh1899q) and the [Kaggle distribution](https://www.kaggle.com/datasets/drscarlat/driams/data). Obtain the cleaned 2018 metadata and existing 6,000-bin spectra for A, B, C and D from a permitted source. This repository does not distribute those files or require cloud credentials.

Point `--raw` at the parent of the four site folders. The loader accepts `DRIAMS-A` or `DRIAMS_A` and the equivalent names for B–D. Each site follows this layout.

```text
data/raw/
├── DRIAMS-A/
│   ├── id/2018/2018_clean.csv
│   └── binned_6000/2018/<code>.txt
├── DRIAMS-B/
├── DRIAMS-C/
└── DRIAMS-D/
```

Both CSV and TXT files may be gzip-compressed with the additional `.gz` suffix. Spectrum files have two whitespace-separated columns and an optional header. The expected axis is a zero-based index, a one-based index or left edges starting at 2000 in steps of 3.

```bash
python -m driams prepare --raw data/raw --out data/rebuilt
python -m driams check --data data/rebuilt
python -m driams run --data data/rebuilt
```

Use an unused output path. A failed import leaves its diagnostics available for review. Check `issues.csv` for missing and invalid spectra. `prepare` requires the original cohort at the final validation step. An alternative DRIAMS release with different rows cannot silently become the benchmark.

## Data contract

- Keep *Escherichia coli* spectra with explicit ciprofloxacin S or R labels in 2018. Drop conflicting labels for a site and code, then collapse repeated metadata keys.
- Reject invalid grids, nonfinite values, negative intensities and empty spectra. Hash the float32 intensity bytes. Drop entire groups spanning sites or labels. Keep one vector for same-site, same-label repeats.
- Sort by site and code. Reproduce the two stratified draws on A using seed 42. B, C and D remain external test sets.
- NPZ keys are `X` (float32, N × 6000), `y` (int64, 0 or 1) and `row_id` (int64). The manifest maps row IDs to site, year, code, label, split, fingerprint and axis format.
- [checksums.json](checksums.json) records the eight original file digests plus a digest of ordered row identities, split assignments, labels and feature fingerprints. The regular check recomputes every spectrum fingerprint and verifies the row order against the manifest. `--exact` additionally requires byte-identical files.

The full raw distribution was absent from the course workspace. The original prepared export passed the exact check. Raw parsing and filtering were tested using artificial fixtures.
