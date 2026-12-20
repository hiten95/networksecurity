"""Produce a headless evaluation graphic for each tracked training run."""

import csv
import re
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

GREEN = "#00785e"
INK = "#143934"


def _label(name):
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", name.replace("_", " "))


def _bars(fig, bounds, title, items, *, percent=False):
    ax = fig.add_axes(bounds, facecolor="none")
    values = [value for _, value in items]
    span = 1 if percent else max(max(map(abs, values)), 0.01)
    ax.barh(range(len(items)), values, height=0.54, color=[GREEN] + ["#79bbab"] * (len(items) - 1))
    ax.set_yticks(range(len(items)), [_label(name) for name, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(min(0, min(values)), span * 1.27)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=8, labelcolor=INK)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", pad=12, color=INK, weight="bold")
    for i, value in enumerate(values):
        ax.text(
            max(0, value) + span * 0.02,
            i,
            format(value, ".2%" if percent else ".2f"),
            va="center",
            color=INK,
        )


def render_performance(report: dict, directory: Path) -> Path:
    """Render the actual winner, fold results and holdout metrics without retraining."""
    with (directory / "importance.csv").open(encoding="utf-8") as stream:
        features = [
            (row["feature"], float(row["mean_drop"]) * 100) for row in csv.DictReader(stream)
        ]
    models = [(name, result["cv_f1"]) for name, result in report["models"].items()]
    fig = Figure(figsize=(14, 8), facecolor="#f5f9f7")
    FigureCanvasAgg(fig)
    fig.text(
        0.05,
        0.91,
        "PhishGuard   /   " + _label(report["winner"]),
        size=23,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.855,
        f"{report['train_rows']:,} training records     /     "
        f"{report['test_rows']:,} holdout records",
        size=12,
        color=GREEN,
    )
    metrics = [
        ("Accuracy", report["accuracy"]),
        ("Macro F1", report["test"]["f1_score"]),
        ("Macro precision", report["test"]["precision_score"]),
        ("Macro recall", report["test"]["recall_score"]),
    ]
    for i, (label, value) in enumerate(metrics):
        x = 0.05 + i * 0.24
        fig.text(x, 0.78, label, color=INK, size=12)
        fig.text(x, 0.71, f"{value:.2%}", size=24, color=GREEN, weight="bold")
    _bars(
        fig,
        [0.21, 0.39, 0.31, 0.21],
        f"{report['folds']}-fold macro F1",
        sorted(models, key=lambda x: -x[1]),
        percent=True,
    )
    _bars(
        fig,
        [0.21, 0.07, 0.31, 0.21],
        "Permutation importance  /  F1 drop (points)",
        sorted(features, key=lambda x: -x[1])[:5],
    )
    ax = fig.add_axes([0.63, 0.19, 0.31, 0.40])
    ax.imshow([[1, 0], [0, 1]], cmap=ListedColormap(["#fbe3cd", GREEN]))
    correct = 0
    for i, row in enumerate(report["confusion_matrix"]):
        for j, value in enumerate(row):
            if i == j:
                correct += value
            ax.text(
                j,
                i,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=20,
                weight="bold",
                color="white" if i == j else INK,
            )
    labels = [{-1: "Phishing", 1: "Legitimate"}[label] for label in report["labels"]]
    ax.spines[:].set_visible(False)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title("Holdout confusion matrix", pad=14, color=INK, weight="bold")
    fig.text(
        0.785,
        0.065,
        f"{correct:,} correct   /   {report['test_rows'] - correct:,} incorrect",
        ha="center",
        color=GREEN,
        weight="bold",
    )
    path = directory / "performance.png"
    fig.savefig(path, dpi=130)
    return path
