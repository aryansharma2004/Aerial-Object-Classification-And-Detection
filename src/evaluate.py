"""Evaluate trained classifiers, generate confusion matrices, and compare models."""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import CLASS_NAMES, CLASSIFICATION_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR, ensure_output_dirs
from src.data_loader import load_classification_datasets
from src.models import BackbonePreprocess


def _collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on a tf.data.Dataset and return (y_true, y_pred_binary)."""
    y_true_list: List[np.ndarray] = []
    y_prob_list: List[np.ndarray] = []

    for batch_x, batch_y in dataset:
        probs = model.predict(batch_x, verbose=0).ravel()
        y_true_list.append(batch_y.numpy().ravel().astype(int))
        y_prob_list.append(probs)

    y_true = np.concatenate(y_true_list)
    y_prob = np.concatenate(y_prob_list)
    y_pred = (y_prob >= 0.5).astype(int)
    return y_true, y_pred


def plot_confusion_matrix(cm: np.ndarray, model_name: str, save_path: Path) -> None:
    """Plot and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in CLASS_NAMES],
        yticklabels=[c.capitalize() for c in CLASS_NAMES],
        ax=ax,
    )
    ax.set_title(f"{model_name} - Confusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, save_path: Path) -> None:
    """Plot bar chart comparing Accuracy and F1-Score across models."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(df))
    width = 0.35

    bars1 = ax.bar(x - width / 2, df["test_accuracy"], width, label="Test Accuracy", color="#2E86AB")
    bars2 = ax.bar(x + width / 2, df["test_f1"], width, label="Test F1-Score", color="#F18F01")

    ax.set_title("Model Comparison on Test Set", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model_name"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_all_models(dataset_dir: Path = CLASSIFICATION_DIR) -> pd.DataFrame:
    """Evaluate every trained .keras model in models/, compare, and select the best."""
    ensure_output_dirs()
    _, valid_ds, test_ds, _ = load_classification_datasets(dataset_dir, augment_train=False)

    model_paths = sorted(
        p for p in MODELS_DIR.glob("*.keras") if p.name != "best_classifier.keras"
    )
    if not model_paths:
        raise FileNotFoundError(
            f"No trained .keras models found in '{MODELS_DIR}'. Run src/train_classifier.py first."
        )

    rows: List[Dict] = []
    report_sections: List[str] = ["# Aerial Object Classification — Model Comparison Report\n"]

    for model_path in model_paths:
        model_name = model_path.stem
        print(f"\nEvaluating {model_name}...")
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={"BackbonePreprocess": BackbonePreprocess},
        )

        y_val_true, y_val_pred = _collect_predictions(model, valid_ds)
        val_acc = float(accuracy_score(y_val_true, y_val_pred))

        y_true, y_pred = _collect_predictions(model, test_ds)
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        cm = confusion_matrix(y_true, y_pred)
        cls_rep = classification_report(
            y_true, y_pred, target_names=[c.capitalize() for c in CLASS_NAMES], digits=4
        )

        plot_confusion_matrix(cm, model_name, PLOTS_DIR / f"{model_name}_confusion_matrix.png")

        # Load training time if available
        history_path = REPORTS_DIR / f"{model_name}_history.json"
        train_time_sec = None
        if history_path.is_file():
            meta = json.loads(history_path.read_text(encoding="utf-8"))
            train_time_sec = meta.get("training_time_sec")

        gen_gap = abs(val_acc - acc)
        rows.append(
            {
                "model_name": model_name,
                "val_accuracy": round(val_acc, 4),
                "test_accuracy": round(acc, 4),
                "test_precision": round(prec, 4),
                "test_recall": round(rec, 4),
                "test_f1": round(f1, 4),
                "val_test_gap": round(gen_gap, 4),
                "training_time_sec": train_time_sec if train_time_sec is not None else "N/A",
            }
        )

        report_sections.append(f"## {model_name}\n")
        report_sections.append(f"```\n{cls_rep}\n```\n")

    df = pd.DataFrame(rows).sort_values(by=["test_f1", "test_accuracy"], ascending=False).reset_index(drop=True)
    df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(df, PLOTS_DIR / "model_comparison.png")

    best_model_name = df.iloc[0]["model_name"]
    best_src = MODELS_DIR / f"{best_model_name}.keras"
    best_dst = MODELS_DIR / "best_classifier.keras"
    shutil.copy2(best_src, best_dst)

    headers = list(df.columns)
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    summary_md = [
        "# Aerial Object Classification — Model Comparison Report\n",
        f"**Selected Best Model for Deployment:** `{best_model_name}` "
        f"(Test Accuracy: `{df.iloc[0]['test_accuracy']:.4f}`, Test F1: `{df.iloc[0]['test_f1']:.4f}`)\n",
        "## Summary Table\n",
        "\n".join(md_lines),
        "\n",
        *report_sections[1:],
    ]
    report_path = REPORTS_DIR / "model_comparison_report.md"
    report_path.write_text("\n".join(summary_md), encoding="utf-8")

    print("\n=== Model Comparison Summary ===")
    print(df.to_string(index=False))
    print(f"\nBest model '{best_model_name}' copied to: {best_dst}")
    print(f"Full report saved to: {report_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and compare trained classification models.")
    parser.add_argument("--dataset-dir", type=Path, default=CLASSIFICATION_DIR)
    args = parser.parse_args()
    evaluate_all_models(args.dataset_dir)
