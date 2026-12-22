"""Verify the original bytes or verify a rebuild by its row identities and values."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import COUNTS, ROOT, SITES, TASK


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    row_id: np.ndarray


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_ids(info):
    """Use the same two stratified draws and row order as the submitted study."""
    ids = info.index[info.site == "A"].to_numpy()

    def partition(rows, size):
        return train_test_split(rows, test_size=size, stratify=info.loc[rows, "y"],
                                random_state=TASK["seed"])

    train, holdout = partition(ids, 0.30)
    val, test = partition(holdout, 0.50)
    result = {"train": np.sort(train), "val": np.sort(val), "test_A": np.sort(test)}
    for site in SITES[1:]:
        result[f"test_{site}"] = info.index[info.site == site].to_numpy()
    return result


def cohort_digest(info):
    # Ignore platform-specific CSV line endings and the on-disk compression format.
    keys = ["row_id", "site", "year", "code", "y", "split", "fingerprint"]
    h = hashlib.sha256()
    for row in info[keys].itertuples(index=False, name=None):
        h.update(json.dumps(list(map(str, row)), separators=(",", ":")).encode() + b"\n")
    return h.hexdigest()


def validate_split(split, rows, name):
    x, y, ids = split.X, split.y, split.row_id
    if x.dtype != np.float32 or x.shape != (len(rows), TASK["n_bins"]):
        raise ValueError(f"{name}: expected float32 matrix with {TASK['n_bins']} bins")
    if y.dtype != np.int64 or ids.dtype != np.int64 or not np.array_equal(ids, rows.row_id):
        raise ValueError(f"{name}: invalid types or inconsistent row order")
    if not np.array_equal(y, rows.y) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{name}: inconsistent labels")
    if not np.isfinite(x).all() or (x < 0).any() or not x.any(axis=1).all():
        raise ValueError(f"{name}: non-finite, negative or empty spectrum")
    for vector, expected in zip(x, rows.fingerprint, strict=True):
        if hashlib.sha256(vector.tobytes()).hexdigest() != expected:
            raise ValueError(f"{name}: fingerprint mismatch")


def load_data(folder: Path, *, exact=False):
    reference = json.loads((ROOT / "data/checksums.json").read_text())
    missing = [name for name in reference["files"] if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {folder}: {', '.join(missing)}. See data/README.md")
    hashes = {f: sha256(folder / f) for f in reference["files"]}
    changed = [f for f, h in hashes.items() if h != reference["files"][f]]
    if exact and changed:
        raise ValueError(f"SHA-256 differs for {changed}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if any(config.get(k) != v for k, v in TASK.items()) or config["split_counts"] != COUNTS:
        raise ValueError("Configuration differs from the fixed 2018 study")
    info = pd.read_csv(folder / "manifest.csv", dtype={"code": str})
    if not info.row_id.equals(info.index.to_series()) or not info.fingerprint.is_unique:
        raise ValueError("Duplicate spectra or inconsistent row IDs")
    if cohort_digest(info) != reference["cohort_sha256"]:
        raise ValueError("Cohort, split assignments or labels differ from the report")
    splits = {}
    for name, ids in split_ids(info).items():
        rows = info.loc[ids]
        if len(ids) != COUNTS[name] or not rows.split.eq(name).all():
            raise ValueError(f"{name}: split cannot be reproduced from the manifest")
        with np.load(folder / f"{name}.npz", allow_pickle=False) as arrays:
            split = Split(arrays["X"], arrays["y"], arrays["row_id"])
        validate_split(split, rows, name)
        splits[name] = split
    match = "exact file hashes" if not changed else f"identical cohort and arrays, packaging differs in {changed}"
    print(f"Verified {len(info):,} spectra ({match})", flush=True)
    return splits, hashes


def scale_splits(splits):
    rms = float(np.sqrt(np.mean(np.square(splits["train"].X, dtype=np.float64))))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("Invalid training RMS")
    scaled = {name: Split(np.ascontiguousarray(s.X / np.float32(rms)), s.y, s.row_id)
              for name, s in splits.items()}
    return scaled, rms
