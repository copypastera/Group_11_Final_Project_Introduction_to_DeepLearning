"""Produce the same tables and figures for historical submissions or a fresh run."""

import numpy as np
import pandas as pd

from .config import REFERENCE, SITES
from .figures import NAMES, make_heatmaps, make_shift, make_transfer

FIELDS = ["auroc", "ap", "fnr", "error_auroc", "aurc", "coverage", "risk", "accepted_fnr"]
GROUPS = ["method", "site", "score"]


def summarize(rows):
    if rows.duplicated(GROUPS + ["run"]).any():
        raise ValueError("Duplicate method, site, score, run")
    if set(rows.method) != set(NAMES) or set(rows.site) != set(SITES):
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


def render(source, out, label, diagnostics=None):
    rows = pd.read_csv(source / "metrics.csv")
    means, std, counts = summarize(rows)
    main = means.xs("predictive_entropy", level="score")
    means.join(std, rsuffix="_sd").join(counts.rename("runs")).to_csv(out / "summary.csv")
    if source != REFERENCE:
        ref, _, _ = summarize(pd.read_csv(REFERENCE / "metrics.csv"))
        delta = means.subtract(ref)
        delta.to_csv(out / "delta_vs_reference.csv")
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    make_shift(diagnostics or source, folder)
    make_heatmaps(means, main, folder)
    make_transfer(main, pd.read_csv(source / "curves.csv"), folder)
    report = markdown(means, std, counts, pd.read_csv(source / "baselines.csv"),
                      pd.read_csv(source / "ablation.csv"), label)
    (out / "summary.md").write_text(report, encoding="utf-8", newline="\n")
