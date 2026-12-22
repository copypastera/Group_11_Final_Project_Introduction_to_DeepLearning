"""Produce the same tables and figures for historical submissions or a fresh run."""

import numpy as np
import pandas as pd

from .artifacts import comparison_table, model_table
from .config import MODELS, REFERENCE, SITES
from .figures import NAMES, SCORES, make_heatmaps, make_model_curves, make_shift, make_transfer

FIELDS = ["auroc", "ap", "fnr", "error_auroc", "aurc", "coverage", "risk", "accepted_fnr"]
GROUPS = ["method", "site", "score"]


def summarize(rows, methods=NAMES):
    if rows.duplicated(GROUPS + ["run"]).any():
        raise ValueError("Duplicate method, site, score, run")
    expected = {(name, site) for name in methods for site in SITES}
    if set(zip(rows.method, rows.site)) != expected:
        raise ValueError("Missing method or site")
    if (rows[["tn", "fp", "fn", "tp"]].sum(axis=1) != rows.n).any():
        raise ValueError("Confusion matrix does not match test count")
    if not np.allclose(rows.coverage, rows.accepted_n / rows.n):
        raise ValueError("Inconsistent coverage")
    if (rows.groupby(["method", "run", "score"]).tau.nunique() != 1).any():
        raise ValueError("A cutoff changed between sites")
    grouped = rows.groupby(GROUPS)[FIELDS]
    return grouped.mean(), grouped.std(), grouped.size()


def markdown(means, std, counts, baselines, ablation, label):
    main = means.xs("predictive_entropy", level="score")
    lines = [
        f"# Cross-site uncertainty · {label}", "",
        "All tables use test data. Training, model selection and cutoff selection use site A only. "
        "The unit of analysis is a spectrum. The study has no patient-level split.", "",
        "## Site differences", "", "![Site diagnostic and centroid distances](figures/shift.png)", "",
        "The site classifier uses balanced subsamples from A-train and B–D. "
        "Its out-of-fold accuracy describes site differences. It is independent of resistance prediction.", "",
        "## Classification and error detection", "",
        "Values are means across runs. Classification AUROC includes sample SD where available. "
        "Error AUROC uses predictive entropy to rank incorrect classifications. "
        "FNR is the fraction of true R spectra classified as S at the 0.5 threshold.", "",
        "| Method | Site | Runs | AUROC | AP | FNR | Error AUROC | AURC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in NAMES.items():
        for site in SITES:
            row = main.loc[key, site]
            index = (key, site, "predictive_entropy")
            n = counts.loc[index]
            sd = f" ± {std.loc[index, 'auroc']:.4f}" if n > 1 else ""
            lines.append(f"| {name} | {site} | {n} | {row.auroc:.4f}{sd} | {row.ap:.4f} | "
                         f"{row.fnr:.1%} | {row.error_auroc:.4f} | {row.aurc:.4f} |")
    lines += [
        "", "![Classification by site](figures/performance.png)", "",
        "![Ranking by score](figures/ranking.png)", "",
        "## Transfer of the source cutoff", "",
        "For each run, accept predictive entropy at or below the higher empirical 80th percentile on "
        "A validation. Coverage is the accepted fraction. Risk counts errors among accepted spectra. "
        "Accepted FNR uses only accepted spectra with true label R as its denominator.", "",
        "![Source cutoff transfer](figures/transfer.png)", "",
        "| Method | Site | Coverage | Risk | Accepted FNR |", "|---|---|---:|---:|---:|",
    ]
    for key, name in NAMES.items():
        for site in SITES:
            r = main.loc[key, site]
            lines.append(f"| {name} | {site} | {r.coverage:.1%} | {r.risk:.1%} | {r.accepted_fnr:.1%} |")
    lines += [
        "", "![Risk and coverage curves](figures/curves.png)", "",
        "The curves sweep all coverage levels separately at each site. "
        "AURC averages the risk at every accepted count, including ties in expectation. Lower is better.", "",
        "## Baseline sweep", "",
        "These AUROCs come from the separate validation-selected baseline experiment. "
        "Its estimates can differ slightly from the main study.", "",
        "| Model | A | B | C | D |", "|---|---:|---:|---:|---:|",
    ]
    for model, values in baselines.pivot(index="method", columns="site", values="auroc").iterrows():
        name = NAMES.get(model, model.removeprefix("baseline_"))
        lines.append(f"| {name} | " + " | ".join(f"{values[s]:.4f}" for s in SITES) + " |")
    lines += ["", "## Ensemble size", "", "Mean AUROC using the first *k* seeds of each ensemble run.", "",
              "| Members | A | B | C | D |", "|---:|---:|---:|---:|---:|"]
    for size, values in ablation.groupby(["members", "site"]).auroc.mean().unstack().iterrows():
        lines.append(f"| {size} | " + " | ".join(f"{values[s]:.4f}" for s in SITES) + " |")
    lines += ["", "This retrospective course project does not establish clinical utility or a target-site risk guarantee."]
    return "\n".join(lines) + "\n"


def save_summary(rows, out, methods, reference=None):
    means, std, counts = summarize(rows, methods)
    means.join(std, rsuffix="_sd").join(counts.rename("runs")).to_csv(out / "summary.csv")
    if reference is not None:
        ref, _, _ = summarize(reference, methods)
        means.subtract(ref).to_csv(out / "delta_vs_reference.csv")
    return means, std, counts


def render_model(source, out, label, name):
    folder = out / "models" / name
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = model_table(source, name, "metrics.csv")
    ref = model_table(REFERENCE, name, "metrics.csv") if source != REFERENCE else None
    means, _, counts = save_summary(rows, folder, [name], ref)
    make_model_curves(name, model_table(source, name, "curves.csv"), figures)
    lines = [
        f"# {NAMES[name]} · {label}", "",
        "Means across independent runs. Coverage and risk use the predictive entropy cutoff "
        "estimated from the 80th percentile of site A validation scores.", "",
        "| Site | Runs | AUROC | AP | FNR | Error AUROC | AURC | Coverage | Risk | Accepted FNR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for site in SITES:
        key = (name, site, "predictive_entropy")
        row = means.loc[key]
        lines.append(f"| {site} | {counts.loc[key]} | {row.auroc:.4f} | {row.ap:.4f} | {row.fnr:.1%} | "
                     f"{row.error_auroc:.4f} | {row.aurc:.4f} | {row.coverage:.1%} | {row.risk:.1%} | "
                     f"{row.accepted_fnr:.1%} |")
    lines += ["", "![Risk by site](figures/risk_coverage.png)", ""]
    if rows.score.nunique() > 1:
        lines += ["## Error AUROC by uncertainty score", "",
                  "| Score | A | B | C | D |", "|---|---:|---:|---:|---:|"]
        for score, title in SCORES.items():
            values = [means.loc[(name, site, score), "error_auroc"] for site in SITES]
            lines.append(f"| {title} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    if name == "deep_ensemble":
        ablation = model_table(source, name, "ablation.csv")
        lines += ["", "## AUROC by ensemble size", "",
                  "| Members | A | B | C | D |", "|---:|---:|---:|---:|"]
        for size, values in ablation.groupby(["members", "site"]).auroc.mean().unstack().iterrows():
            lines.append(f"| {size} | " + " | ".join(f"{values[s]:.4f}" for s in SITES) + " |")
    lines += ["", "[Download means and sample standard deviations](summary.csv)"]
    path = folder / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def render(source, out, label, diagnostics=None, model=None):
    if model is not None:
        return render_model(source, out, label, model)
    for name in MODELS:
        render_model(source, out, label, name)
    rows = comparison_table(source, "metrics.csv")
    ref = comparison_table(REFERENCE, "metrics.csv") if source != REFERENCE else None
    means, std, counts = save_summary(rows, out, NAMES, ref)
    main = means.xs("predictive_entropy", level="score")
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    diagnostic_root = diagnostics or source
    # Original Python runs kept their diagnostic tables at the run root.
    if (diagnostic_root / "diagnostics").is_dir():
        diagnostic_root = diagnostic_root / "diagnostics"
    make_shift(diagnostic_root, folder)
    make_heatmaps(means, main, folder)
    make_transfer(main, comparison_table(source, "curves.csv"), folder)
    report = markdown(means, std, counts, pd.read_csv(source / "baselines/sweep.csv"),
                      model_table(source, "deep_ensemble", "ablation.csv"), label)
    path = out / "summary.md"
    path.write_text(report, encoding="utf-8", newline="\n")
    return path
