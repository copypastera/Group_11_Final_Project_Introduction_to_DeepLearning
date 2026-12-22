"""Fixed study design. The quick profile is for integration testing only."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data" / "prepared"
REFERENCE = ROOT / "results" / "reference"
MODELS = ("single_mlp", "mc_dropout", "deep_ensemble")
SITES = ("A", "B", "C", "D")
COUNTS = {"train": 942, "val": 202, "test_A": 202, "test_B": 212, "test_C": 886, "test_D": 1939}
TASK = {
    "species": "Escherichia coli", "antibiotic": "Ciprofloxacin", "year": "2018",
    "source_site": "A", "target_sites": list(SITES[1:]), "labels": {"S": 0, "R": 1},
    "n_bins": 6000, "split_unit": "spectrum", "seed": 42,
}
REGULARIZATION = {"light": (0.2, 1e-4), "strong": (0.5, 1e-3)}
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


@dataclass(frozen=True)
class Protocol:
    seeds: tuple[int, ...] = (42, 43, 44)
    ensemble_bases: tuple[int, ...] = (42, 52, 62)
    members: int = 5
    passes: int = 50
    epochs: int = 100
    batch_size: int = 64
    single_eval_batch_size: int = 256
    patience: int = 12
    min_delta: float = 1e-4
    learning_rate: float = 1e-3


QUICK = Protocol(seeds=(42,), ensemble_bases=(42,), members=2, passes=3, epochs=1)
