"""Command line entry point. Training is only invoked by the run command."""

import argparse
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .config import C_GRID, MODELS, PREPARED, QUICK, REFERENCE, REGULARIZATION, ROOT, Protocol


def arguments():
    parser = argparse.ArgumentParser(prog="python -m driams", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="build splits from extracted DRIAMS")
    prepare.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    prepare.add_argument("--out", type=Path, default=PREPARED)
    check = commands.add_parser("check", help="validate configuration, cohort and split arrays")
    check.add_argument("--exact", action="store_true", help="require identical file hashes too")
    audit = commands.add_parser("audit", help="audit locally archived predictions without training")
    audit.add_argument("--original", type=Path, default=ROOT / "runs/original")
    run = commands.add_parser("run", help="train and evaluate from the prepared splits")
    run.add_argument("--quick", action="store_true", help="one-epoch integration test only")
    run.add_argument("--threads", type=int, default=4)
    for command in [check, audit, run]:
        command.add_argument("--data", type=Path, default=PREPARED)
    report = commands.add_parser("report", help="render the submitted results without training")
    replay = commands.add_parser("replay", help="recompute metrics from a Python run's saved draws")
    replay.add_argument("run", type=Path)
    for command in [report, run, replay]:
        command.add_argument("--model", choices=MODELS, help="process one model only, skipping the baseline sweep")
        command.add_argument("--out", type=Path, help="new folder, defaults to runs/<command>-<timestamp>")
    return parser.parse_args()


def train(args, out, splits, hashes):
    import torch
    from threadpoolctl import threadpool_limits

    from .data import scale_splits, sha256
    from .eda import describe
    from .evaluate import evaluate_run
    from .pipelines.runner import run_study

    cfg = QUICK if args.quick else Protocol()
    if args.threads < 1:
        raise ValueError("Use at least one CPU thread")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.model is None:
            (out / "diagnostics").mkdir()
            describe(splits, out / "diagnostics")
        data, rms = scale_splits(splits)
        packages = ["torch", "numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "joblib", "threadpoolctl"]
        metadata = dict(profile="quick" if args.quick else "full", model=args.model, protocol=asdict(cfg),
                        training_rms=rms, regularization=REGULARIZATION, logistic_grid=C_GRID,
                        python=platform.python_version(), platform=platform.platform(), threads=args.threads,
                        packages={p: version(p) for p in packages}, dataset_sha256=hashes,
                        source_sha256={p.relative_to(ROOT).as_posix(): sha256(p)
                                       for p in sorted((ROOT / "driams").rglob("*.py"))})
        (out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        run_study(data, rms, cfg, out, args.model)
        evaluate_run(out, out)


def main():
    args = arguments()
    if args.command == "prepare":
        from .prepare import prepare
        prepare(args.raw, args.out)
        return
    if args.command in ("check", "run", "audit"):
        from .data import load_data
        splits, hashes = load_data(args.data, exact=getattr(args, "exact", False))
        if args.command == "check":
            return
        if args.command == "audit":
            from .audit import audit
            audit(args.original, splits)
            return

    from .report import render

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    out = args.out or ROOT / "runs" / f"{args.command}-{timestamp}"
    out.mkdir(exist_ok=False, parents=True)
    print(f"Output: {out.resolve()}", flush=True)
    if args.command == "report":
        report_path = render(REFERENCE, out, "Submitted results", model=args.model)
    elif args.command == "run":
        train(args, out, splits, hashes)
        report_path = render(out, out, "Quick test" if args.quick else "CPU reproduction", model=args.model)
    elif args.command == "replay":
        from .evaluate import evaluate_run
        profile = json.loads((args.run / "run.json").read_text())["profile"]
        model = evaluate_run(args.run, out, args.model)
        report_path = render(out, out, f"Replay ({profile})", diagnostics=args.run, model=model)
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
