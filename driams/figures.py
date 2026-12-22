"""Figures built exclusively from aggregate tables. No display server required."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .config import SITES

INK, MUTED, TEAL, ORANGE = "#142c43", "#52677b", "#036d71", "#b44720"
NAMES = {"logistic_regression": "Logistic", "single_mlp": "Single MLP",
         "mc_dropout": "MC Dropout", "deep_ensemble": "Deep ensemble"}
COLORS = ["#788796", "#284c9f", "#c35319", "#007872"]
SCORES = {"predictive_entropy": "Predictive H", "expected_entropy": "Expected H",
          "mutual_information": "Mutual info", "predictive_variance": "Variance"}
SITELABELS = ["A · source", "B", "C", "D"]


def canvas(title, note, height):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.035, 1 - .25 / height, title, fontsize=18, color=INK, weight="bold", va="top")
    fig.text(.035, 1 - .66 / height, note, fontsize=11, color=MUTED, va="top")
    return fig


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=165, facecolor="white")
    plt.close(fig)


def heatmap(ax, frame, title, low, high, color=TEAL, fmt=".3f", columns=SITELABELS):
    cmap = LinearSegmentedColormap.from_list("shade", ["#f3f7fa", color])
    data = frame.to_numpy()
    ax.imshow(data, vmin=low, vmax=high, cmap=cmap, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        text_color = "white" if v > low + .59 * (high - low) else INK
        ax.text(j, i, format(v, fmt), ha="center", va="center", color=text_color,
                weight="bold", fontsize=11)
    ax.set_xticks(range(data.shape[1]), columns)
    ax.set_yticks(range(data.shape[0]), frame.index)
    ax.set_xticks(np.arange(.5, data.shape[1] - 1), minor=True)
    ax.set_yticks(np.arange(.5, data.shape[0] - 1), minor=True)
    ax.tick_params(which="both", length=0, pad=8, labelcolor=INK)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_title(title, loc="left", color=INK, pad=12, fontsize=12, weight="bold")
    ax.spines[:].set_visible(False)


def make_heatmaps(means, main, folder):
    fig = canvas("How well do predictions transfer?",
                 "A is the held-out source. B, C and D are external sites. Each cell is a run mean.", 4.5)
    fig.subplots_adjust(left=.14, right=.975, bottom=.14, top=.67, wspace=.48)
    for ax, metric, label, lo, hi, color, fmt in [
        (fig.add_subplot(121), "auroc", "Classification AUROC  ↑", .55, .86, TEAL, ".3f"),
        (fig.add_subplot(122), "fnr", "False-negative rate  ↓", .40, .90, ORANGE, ".1%"),
    ]:
        frame = main[metric].unstack().loc[list(NAMES), list(SITES)].rename(index=NAMES)
        heatmap(ax, frame, label, lo, hi, color, fmt)
    save(fig, folder, "performance")

    fig = canvas("Which scores rank errors higher?",
                 "Error AUROC compares incorrect and correct predictions. Random ranking scores 0.50.", 4.5)
    fig.subplots_adjust(left=.14, right=.975, bottom=.14, top=.67, wspace=.48)
    for i, key in enumerate(("mc_dropout", "deep_ensemble")):
        frame = means.loc[key].error_auroc.unstack("site").loc[list(SCORES), list(SITES)]
        heatmap(fig.add_subplot(1, 2, i + 1), frame.rename(index=SCORES), NAMES[key], .45, .79)
    save(fig, folder, "ranking")


def style_axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=MUTED, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe4ea", linewidth=.8)


def legend(fig):
    handles = [Line2D([0], [0], color=c, lw=2.6, label=n) for c, n in zip(COLORS, NAMES.values())]
    fig.legend(handles=handles, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(.5, .02), fontsize=10.5, labelcolor=INK)


def make_transfer(main, curves, folder):
    fig = canvas("What happens when the same cutoff travels?",
                 "Each run fixes its predictive entropy cutoff at the 80th percentile of site A validation scores.", 5.2)
    fig.subplots_adjust(left=.065, right=.975, bottom=.23, top=.69, wspace=.31)
    for j, (column, title) in enumerate([("coverage", "Coverage"), ("risk", "Error among accepted"),
                                          ("accepted_fnr", "FNR among accepted R")]):
        ax = fig.add_subplot(1, 3, j + 1)
        style_axis(ax)
        for i, key in enumerate(NAMES):
            values = main.loc[key, column].reindex(SITES)
            ax.bar(np.arange(4) + (i - 1.5) * .19, values, width=.168, color=COLORS[i])
        if j == 0:
            ax.axhline(.80, ls="--", lw=1.3, color=INK)
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=14, fontsize=12)
        ax.set_ylim(0, max(.3, main.risk.max() * 1.1) if j == 1 else 1.02)
        ax.set_xticks(range(4), SITES)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend(fig)
    save(fig, folder, "transfer")

    fig = canvas("Risk across the full range of coverage",
                 "Accept predictions from lowest to highest predictive entropy. Lower curves indicate fewer errors.", 6.8)
    fig.subplots_adjust(left=.075, right=.978, bottom=.16, top=.78, hspace=.53, wspace=.19)
    for i, site in enumerate(SITES):
        ax = fig.add_subplot(2, 2, i + 1)
        style_axis(ax)
        for method, color in zip(NAMES, COLORS):
            mask = (curves.method == method) & (curves.site == site)
            line = curves[mask].groupby("coverage").risk.mean()
            ax.plot(line.index, line, color=color, linewidth=1.9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(.30, curves.groupby(["site", "method", "coverage"]).risk.mean().max() * 1.02))
        ax.set_title(f"Site {site}", color=INK, fontsize=12, loc="left", weight="bold")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=0))
        if i % 2 == 0:
            ax.set_ylabel("Error rate", color=MUTED)
    legend(fig)
    save(fig, folder, "curves")


def make_model_curves(method, curves, folder):
    fig = canvas(f"{NAMES[method]} · Risk and coverage by site",
                 "Each line averages error rates across runs at the same accepted fraction.", 5.0)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=.08, right=.96, top=.74, bottom=.17)
    style_axis(ax)
    for site, color in zip(SITES, COLORS):
        line = curves[curves.site == site].groupby("coverage").risk.mean()
        ax.plot(line.index, line, linewidth=2, color=color, label=f"Site {site}")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Accepted fraction", color=MUTED)
    ax.set_ylabel("Error rate", color=MUTED)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, ncol=4, loc="upper right", labelcolor=INK)
    save(fig, folder, "risk_coverage")


def make_shift(source, folder):
    matrix = pd.read_csv(source / "site_confusion.csv", index_col=0)
    accuracy = np.trace(matrix) / matrix.to_numpy().sum()
    if (source / "distances_summary.csv").exists():
        dist = pd.read_csv(source / "distances_summary.csv")
    else:
        dist = pd.read_csv(source / "distances.csv").groupby("comparison").distance.agg(
            mean="mean", p05=lambda x: x.quantile(.05), p95=lambda x: x.quantile(.95)).reset_index()
    fig = canvas("How distinct are the four sites?",
                 "Balanced site and class counts. The diagnostic uses A-train and the external sites for description only.", 5.3)
    fig.subplots_adjust(left=.065, right=.97, bottom=.18, top=.71, wspace=.49)
    ax = fig.add_subplot(121)
    heatmap(ax, matrix, f"Site prediction  ·  {accuracy:.2%} accuracy", 0, matrix.max().max(),
            fmt="d", columns=SITES)
    ax.set_xlabel("Predicted site", color=MUTED, labelpad=10)
    ax.set_ylabel("True site", color=MUTED)
    ax = fig.add_subplot(122)
    style_axis(ax)
    cross = dist.comparison.str.startswith("A vs")
    dist = dist.assign(cross=cross).sort_values(["cross", "comparison"]).reset_index(drop=True)
    colors = np.where(dist.cross, ORANGE, TEAL)
    ax.hlines(dist.index, dist.p05, dist.p95, color=colors, lw=2.2)
    ax.scatter(dist["mean"], dist.index, color=colors, s=34)
    ax.set_yticks(dist.index, dist.comparison)
    ax.invert_yaxis()
    ax.set_title("Centroid distances  ·  30 subsamples", loc="left", color=INK, weight="bold", pad=12, fontsize=12)
    ax.set_xlabel("Euclidean distance (mean and 5th–95th percentiles)", color=MUTED, labelpad=10)
    save(fig, folder, "shift")
