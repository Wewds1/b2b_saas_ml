from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .constants import FIGURES_DIR, TARGET_COLUMN


def _style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.8)
    ax.tick_params(colors="black")
    for spine in ax.spines.values():
        spine.set_color("black")


def save_target_balance_figure(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Plot the class balance so the dataset story is visible at a glance."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = path or (FIGURES_DIR / "target_balance.png")
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4), dpi=160)
    counts.plot(kind="bar", ax=ax, color=["#111111", "#666666"])
    ax.set_title("Churn label balance", color="black")
    ax.set_xlabel("Label", color="black")
    ax.set_ylabel("Rows", color="black")
    ax.set_xticklabels(["Stayed", "Churned"], rotation=0)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    return output_path


def save_auc_comparison_figure(results: dict, path: Path | None = None) -> Path:
    """Plot the imputation comparison from the experiment notebook."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = path or (FIGURES_DIR / "imputation_auc_comparison.png")
    labels = []
    mcar_values = []
    mnar_values = []
    for strategy in ["simple", "knn", "iterative"]:
        labels.append(strategy.title())
        mcar_values.append(results["mcar"][strategy]["test_auc"])
        mnar_values.append(results["mnar"][strategy]["test_auc"])

    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    ax.bar([idx - 0.18 for idx in x], mcar_values, width=0.36, color="#111111", label="MCAR")
    ax.bar([idx + 0.18 for idx in x], mnar_values, width=0.36, color="#777777", label="MNAR")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Test AUC", color="black")
    ax.set_title("Imputation strategy comparison", color="black")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    return output_path


def save_missingness_heatmap(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Plot a compact heatmap of missing values for the teaching notebook."""

    output_path = path or (FIGURES_DIR / "missingness_heatmap.png")
    subset = df.select_dtypes(include=["number"]).head(250).isna().astype(int)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.imshow(subset.T, aspect="auto", interpolation="nearest", cmap="Greys")
    ax.set_xlabel("Row sample", color="black")
    ax.set_ylabel("Numeric fields", color="black")
    ax.set_title("Missingness map for numeric columns", color="black")
    ax.set_xticks([])
    ax.set_yticks([])
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    return output_path

