"""All plotting code. Uses the non-interactive 'Agg' backend so it works anywhere
(Terminal, VS Code, Antigravity) and saves PNG files into outputs/figures/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme(style="whitegrid")
BLUE, TEAL, ORANGE = "#3b6fb6", "#2a9d8f", "#e76f51"


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ regression
def plot_predicted_vs_actual(y_true, y_pred, path: Path, r2: float | None = None,
                             title: str = "Predicted vs actual house prices (test set)") -> Path:
    """The Mini Project 2 chart: points on the diagonal = perfect predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_true, y_pred, alpha=0.6, color=BLUE, edgecolor="white", linewidth=0.4)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color=ORANGE, linewidth=2, label="perfect prediction")
    ax.set_xlabel("Actual SalePrice ($)")
    ax.set_ylabel("Predicted SalePrice ($)")
    ax.set_title(title + (f"\nR\u00b2 = {r2:.3f}" if r2 is not None else ""))
    ax.legend()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
    return _save(fig, path)


def plot_residuals(y_true, y_pred, path: Path) -> Path:
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(y_pred, resid, alpha=0.6, color=TEAL)
    axes[0].axhline(0, color=ORANGE, linestyle="--")
    axes[0].set_xlabel("Predicted price ($)")
    axes[0].set_ylabel("Residual (actual - predicted)")
    axes[0].set_title("Residuals vs predicted")
    sns.histplot(resid, bins=30, kde=True, color=BLUE, ax=axes[1])
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_title("Residual distribution")
    return _save(fig, path)


def plot_model_comparison(names, values, path: Path, ylabel: str, title: str,
                          ylim: tuple[float, float] | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, values, color=[BLUE, TEAL, ORANGE, "#8a5fbf", "#e9c46a"][: len(names)])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, path)


def plot_feature_importance(series: pd.Series, path: Path, title: str, xlabel: str) -> Path:
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(s.index, s.values, color=TEAL)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return _save(fig, path)


# ------------------------------------------------------------------ classification
def plot_confusion_matrix(cm, path: Path, title: str = "Confusion matrix",
                          labels=("died (0)", "survived (1)")) -> Path:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels,
                annot_kws={"fontsize": 16}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return _save(fig, path)


def plot_depth_tuning(depths, train_acc, test_acc, cv_acc, best_depth: int, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(depths, train_acc, "o-", color=ORANGE, label="train accuracy")
    ax.plot(depths, test_acc, "s-", color=BLUE, label="test accuracy")
    ax.plot(depths, cv_acc, "^--", color=TEAL, label="5-fold CV accuracy")
    ax.axvline(best_depth, color="grey", linestyle=":", label=f"chosen max_depth = {best_depth}")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Accuracy")
    ax.set_title("Decision Tree: tuning max_depth (gap = overfitting)")
    ax.set_xticks(list(depths))
    ax.legend()
    return _save(fig, path)


def plot_tree_figure(model, feature_names, path: Path) -> Path:
    from sklearn.tree import plot_tree

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(model, feature_names=list(feature_names), class_names=["died", "survived"],
              filled=True, rounded=True, fontsize=8, max_depth=3, ax=ax)
    ax.set_title(f"Decision tree, max_depth={model.get_params()['max_depth']} (top 3 levels shown)")
    return _save(fig, path)
