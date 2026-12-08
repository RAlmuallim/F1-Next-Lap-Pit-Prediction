"""Evaluation metrics, plots, and report persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from f1_pit_prediction.utils.config import resolve_path


def evaluate_on_test(
    name: str,
    pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    alert_threshold: float,
    groups: pd.Series,
) -> dict[str, float | str]:
    proba = _predict_proba(pipe, X_test)
    pred = (proba >= 0.5).astype(int)
    alert = (proba >= alert_threshold).astype(int)
    false_alerts = int(((alert == 1) & (y_test == 0)).sum())
    return {
        "model": name,
        "test_average_precision": float(average_precision_score(y_test, proba))
        if y_test.nunique() > 1 else float("nan"),
        "test_roc_auc": float(roc_auc_score(y_test, proba)) if y_test.nunique() > 1 else float("nan"),
        "test_precision": float(precision_score(y_test, pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, pred, zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "alert_threshold": alert_threshold,
        "test_alert_precision": float(precision_score(y_test, alert, zero_division=0)),
        "test_alert_recall": float(recall_score(y_test, alert, zero_division=0)),
        "test_false_alerts_per_race": false_alerts / groups.nunique(),
    }


def _predict_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    if hasattr(pipe, "decision_function"):
        scores = pipe.decision_function(X)
        # Map to (0, 1) via logistic for ranking metrics
        return 1 / (1 + np.exp(-scores))
    return pipe.predict(X).astype(float)


def plot_comparison(
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
    fitted_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_dir: str | Path,
) -> None:
    out = resolve_path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")

    # CV ROC-AUC comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    order = cv_results.sort_values("cv_roc_auc_mean")
    ax.barh(
        order["model"],
        order["cv_roc_auc_mean"],
        xerr=order["cv_roc_auc_std"],
        color="#E10600",
        alpha=0.85,
    )
    ax.set_xlabel("ROC-AUC (Group K-Fold CV)")
    ax.set_title("Cross-validation model comparison")
    fig.tight_layout()
    fig.savefig(out / "cv_roc_auc.png", dpi=150)
    plt.close(fig)

    # Test metrics heatmap
    metric_cols = [
        c
        for c in test_results.columns
        if c.startswith("test_") and c != "test_false_alerts_per_race"
    ]
    heat = test_results.set_index("model")[metric_cols]
    heat.columns = [c.replace("test_", "") for c in heat.columns]
    fig, ax = plt.subplots(figsize=(10, 4 + 0.35 * len(heat)))
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="Reds", ax=ax)
    ax.set_title("Held-out test metrics")
    fig.tight_layout()
    fig.savefig(out / "test_metrics_heatmap.png", dpi=150)
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, pipe in fitted_models.items():
        proba = _predict_proba(pipe, X_test)
        if y_test.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on race-held-out test set")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrix for the model selected by training-race CV
    if not cv_results.empty and y_test.nunique() > 1:
        best = cv_results.iloc[0]["model"]
        pipe = fitted_models[best]
        pred = (_predict_proba(pipe, X_test) >= 0.5).astype(int)
        pretty_name = str(best).replace("_", " ").title()

        # Use a wider figure and smaller title font to avoid overlap/truncation.
        fig, ax = plt.subplots(figsize=(8, 6))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            pred,
            ax=ax,
            cmap="Reds",
            colorbar=True,
            values_format="d",
            text_kw={"fontsize": 16},
        )
        ax.set_title(
            f"Confusion Matrix (Best Model: {pretty_name})",
            fontsize=16,
            pad=12,
        )
        ax.set_xlabel("Predicted label", fontsize=13)
        ax.set_ylabel("True label", fontsize=13)
        ax.tick_params(axis="both", labelsize=12)
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix_best.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def save_report(
    experiment: dict[str, Any],
    config: dict[str, Any],
) -> Path:
    report_dir = resolve_path(config["outputs"]["report_dir"])
    models_dir = resolve_path(config["outputs"]["models_dir"])
    figures_dir = config["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cv_results: pd.DataFrame = experiment["cv_results"]
    test_results: pd.DataFrame = experiment["test_results"]

    cv_results.to_csv(report_dir / "cv_results.csv", index=False)
    test_results.to_csv(report_dir / "test_results.csv", index=False)

    plot_comparison(
        cv_results,
        test_results,
        experiment["fitted_models"],
        experiment["X_test"],
        experiment["y_test"],
        figures_dir,
    )

    best_name = str(cv_results.iloc[0]["model"])
    best_pipe = experiment["fitted_models"][best_name]
    joblib.dump(best_pipe, models_dir / "best_model.joblib")
    for name, pipe in experiment["fitted_models"].items():
        joblib.dump(pipe, models_dir / f"{name}.joblib")

    # Classification report for best model
    y_test = experiment["y_test"]
    proba = _predict_proba(best_pipe, experiment["X_test"])
    pred = (proba >= 0.5).astype(int)
    cls_report = classification_report(y_test, pred, digits=4)

    summary = {
        "split_info": experiment["split_info"],
        "best_model_by_cv_average_precision": best_name,
        "cv_leaderboard": cv_results.to_dict(orient="records"),
        "test_leaderboard": test_results.to_dict(orient="records"),
        "features": experiment["feature_lists"],
    }
    with (report_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_path = report_dir / "report.md"
    md_path.write_text(
        _markdown_report(summary, cls_report, cv_results, test_results),
        encoding="utf-8",
    )
    return md_path


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Minimal markdown table without requiring the tabulate package."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _markdown_report(
    summary: dict[str, Any],
    cls_report: str,
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
) -> str:
    split = summary["split_info"]
    lines = [
        "# F1 Pit Prediction — Model Comparison Report",
        "",
        "## Split",
        f"- Train rows: {split['n_train']} ({split['train_races']} races)",
        f"- Test rows: {split['n_test']} ({split['test_races']} races)",
        f"- Positive rate train: {split['positive_rate_train']:.3%}",
        f"- Positive rate test: {split['positive_rate_test']:.3%}",
        "",
        f"**Selected model (CV average precision):** `{summary['best_model_by_cv_average_precision']}`",
        "",
        "## Cross-validation leaderboard",
        "",
        _df_to_markdown(cv_results),
        "",
        "## Held-out test leaderboard",
        "",
        _df_to_markdown(test_results),
        "",
        "## Classification report (best model @ 0.5 threshold)",
        "",
        "```",
        cls_report,
        "```",
        "",
        "## Figures",
        "",
        "- `outputs/figures/cv_roc_auc.png`",
        "- `outputs/figures/test_metrics_heatmap.png`",
        "- `outputs/figures/roc_curves.png`",
        "- `outputs/figures/confusion_matrix_best.png`",
        "",
    ]
    return "\n".join(lines)
