"""Build the study splits from the extracted DRIAMS binned tables."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SITES, TASK
from .data import load_data, split_ids


def read_spectrum(path):
    bins = np.arange(TASK["n_bins"])
    frame = pd.read_csv(path, sep=r"\s+", header=None, comment="#", dtype=str)
    if len(frame) == len(bins) + 1 and pd.to_numeric(frame.iloc[0], errors="coerce").isna().all():
        frame = frame.iloc[1:]
    if frame.shape != (len(bins), 2):
        raise ValueError(f"Unexpected spectrum dimensions {frame.shape}")
    axis, values = frame.apply(pd.to_numeric).to_numpy(dtype=np.float64).T
    x = values.astype(np.float32)
    if not np.isfinite(x).all() or (values < 0).any() or not x.any():
        raise ValueError("Invalid intensities")
    x[x == 0] = 0.0
    if np.array_equal(axis, bins):
        return x, "zero_based_index"
    if np.array_equal(axis, bins + 1):
        return x, "one_based_index"
    if np.allclose(axis, 2000 + 3 * bins, rtol=0, atol=0.01):
        return x, "mz_left_edge"
    raise ValueError("Unexpected bin grid")


def find_table(folder, filename):
    for suffix in ("", ".gz"):
        path = folder / (filename + suffix)
        if path.is_file():
            return path
    return None


def site_labels(folder):
    year = TASK["year"]
    path = find_table(folder / "id" / year, f"{year}_clean.csv")
    if not path:
        raise FileNotFoundError(f"Missing {year}_clean.csv[.gz] for {folder.name}")
    df = pd.read_csv(path, dtype=str, low_memory=False, na_values=["-"])
    df.columns = df.columns.str.strip().str.casefold()
    target = df.species.str.strip().str.casefold() == TASK["species"].casefold()
    df = df.loc[target, ["code", TASK["antibiotic"].casefold()]].copy()
    df.columns = ["code", "label"]
    df["code"] = df.code.str.strip()
    df["y"] = df.label.str.strip().str.upper().map(TASK["labels"])
    df = df.dropna(subset=["code", "y"])
    df = df[df.code.ne("") & df.groupby("code").y.transform("nunique").eq(1)]
    return df.drop_duplicates("code").sort_values("code")


def prepare(raw: Path, out: Path):
    if not raw.is_dir():
        raise FileNotFoundError(f"Expected extracted DRIAMS in {raw}")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory instead of {out}")
    records, vectors, issues = [], [], []
    for site in SITES:
        folder = raw / f"DRIAMS-{site}"
        if not folder.is_dir():
            folder = raw / f"DRIAMS_{site}"
        spectra = folder / "binned_6000" / TASK["year"]
        if not spectra.is_dir():
            raise FileNotFoundError(spectra)
        labels = site_labels(folder)
        for row in labels.itertuples(index=False):
            if Path(row.code).name != row.code or "/" in row.code or "\\" in row.code:
                raise ValueError("Expected a spectrum ID without directory components")
            path = find_table(spectra, row.code + ".txt")
            if path is None:
                issues.append((site, row.code, "missing"))
                continue
            try:
                x, axis = read_spectrum(path)
            except (OSError, ValueError) as error:
                issues.append((site, row.code, str(error)))
                continue
            records.append((site, TASK["year"], row.code, int(row.y),
                            hashlib.sha256(x.tobytes()).hexdigest(), axis))
            vectors.append(x)
        print(f"Read site {site}, {len(vectors):,} valid spectra so far", flush=True)

    info = pd.DataFrame(records, columns=["site", "year", "code", "y", "fingerprint", "axis_format"])
    groups = info.groupby("fingerprint")
    keep = (groups.site.transform("nunique").eq(1) & groups.y.transform("nunique").eq(1)
            & ~info.fingerprint.duplicated())
    info = info[keep].reset_index(drop=True)
    info.insert(0, "row_id", info.index)
    out.mkdir(parents=True)
    pd.DataFrame(issues, columns=["site", "code", "reason"]).to_csv(out / "issues.csv", index=False)
    if info.empty:
        raise ValueError(f"No valid spectra. Check {out / 'issues.csv'}")
    x = np.stack(vectors)[keep.to_numpy()]
    splits = split_ids(info)
    for name, ids in splits.items():
        info.loc[ids, "split"] = name
        np.savez_compressed(out / f"{name}.npz", X=x[ids], y=info.loc[ids, "y"].to_numpy(np.int64),
                            row_id=ids.astype(np.int64))
    info.to_csv(out / "manifest.csv", index=False, lineterminator="\n")
    config = dict(TASK, n_final=len(info), split_counts={k: len(v) for k, v in splits.items()},
                  n_duplicates_excluded=int((~keep).sum()), source_split=[0.7, 0.15, 0.15])
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    load_data(out)
