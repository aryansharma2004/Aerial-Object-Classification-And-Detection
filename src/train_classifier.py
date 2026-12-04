"""Train Custom CNN and Transfer Learning models with callbacks and metric tracking."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import tensorflow as tf

from src.config import (
    CLASSIFICATION_DIR,
    DEFAULT_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LR,
    LEARNING_RATE,
    MODELS_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    SUPPORTED_BACKBONES,
    ensure_output_dirs,
)
from src.data_loader import load_classification_datasets
from src.models import build_custom_cnn, build_transfer_model, compile_binary_classifier


def _build_callbacks(checkpoint_path: Path) -> List[tf.keras.callbacks.Callback]:
    """Create EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau callbacks."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def _append_f1_to_history(history_dict: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Compute F1-score per epoch from precision and recall."""
    for prefix in ("", "val_"):
        p_key = f"{prefix}precision"
        r_key = f"{prefix}recall"
        if p_key in history_dict and r_key in history_dict:
            f1_vals = []
            for p, r in zip(history_dict[p_key], history_dict[r_key]):
                f1_vals.append(2 * p * r / (p + r + 1e-8))
            history_dict[f"{prefix}f1_score"] = f1_vals
    return history_dict


def plot_training_curves(history: Dict[str, List[float]], model_name: str, save_path: Path) -> None:
    """Plot accuracy and loss curves for training and validation."""
    epochs = range(1, len(history.get("accuracy", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history.get("accuracy", []), label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, history.get("val_accuracy", []), label="Val Accuracy", marker="o", markersize=3)
    axes[0].set_title(f"{model_name} - Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history.get("loss", []), label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, history.get("val_loss", []), label="Val Loss", marker="o", markersize=3)
    axes[1].set_title(f"{model_name} - Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _merge_histories(h1: Dict[str, List[float]], h2: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Concatenate two Keras history dictionaries across training stages."""
    merged: Dict[str, List[float]] = {}
    for key in set(h1.keys()) | set(h2.keys()):
        merged[key] = list(h1.get(key, [])) + list(h2.get(key, []))
    return merged


def train_single_model(
    model_key: str,
    train_ds: tf.data.Dataset,
    valid_ds: tf.data.Dataset,
    class_weights: Dict[int, float],
    epochs: int,
    fine_tune_epochs: int,
) -> Dict[str, float]:
    """Train either CustomCNN or a Transfer Learning backbone and save artifacts."""
    ensure_output_dirs()
    checkpoint_path = MODELS_DIR / f"{model_key}.keras"
    callbacks = _build_callbacks(checkpoint_path)

    start_time = time.perf_counter()

    if model_key == "CustomCNN":
        model = build_custom_cnn(learning_rate=LEARNING_RATE)
        history_obj = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
        history = {k: [float(v) for v in vals] for k, vals in history_obj.history.items()}
    else:
        model, base_model = build_transfer_model(
            backbone_name=model_key, learning_rate=LEARNING_RATE, trainable_base=False
        )
        print(f"\n[{model_key}] Stage 1: Training classification head ({epochs} epochs)...")
        h1_obj = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
        h1 = {k: [float(v) for v in vals] for k, vals in h1_obj.history.items()}

        if fine_tune_epochs > 0:
            print(f"\n[{model_key}] Stage 2: Fine-tuning top 30 layers ({fine_tune_epochs} epochs)...")
            base_model.trainable = True
            for layer in base_model.layers[:-30]:
                layer.trainable = False
            compile_binary_classifier(model, learning_rate=FINE_TUNE_LR)
            h2_obj = model.fit(
                train_ds,
                validation_data=valid_ds,
                epochs=fine_tune_epochs,
                class_weight=class_weights,
                callbacks=_build_callbacks(checkpoint_path),
                verbose=1,
            )
            h2 = {k: [float(v) for v in vals] for k, vals in h2_obj.history.items()}
            history = _merge_histories(h1, h2)
        else:
            history = h1

    training_time_sec = round(time.perf_counter() - start_time, 2)
    history = _append_f1_to_history(history)

    # Save history & training metadata
    meta = {
        "model_name": model_key,
        "training_time_sec": training_time_sec,
        "epochs_ran": len(history.get("loss", [])),
        "history": history,
    }
    (REPORTS_DIR / f"{model_key}_history.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    plot_training_curves(history, model_key, PLOTS_DIR / f"{model_key}_curves.png")

    print(f"[{model_key}] Finished in {training_time_sec:.2f}s. Best weights saved to {checkpoint_path}")
    return {"model_name": model_key, "training_time_sec": training_time_sec}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classification models (CustomCNN + Transfer Learning).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["CustomCNN", "MobileNetV2", "EfficientNetB0"],
        choices=["CustomCNN", *SUPPORTED_BACKBONES],
        help="Models to train.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--fine-tune-epochs", type=int, default=FINE_TUNE_EPOCHS)
    parser.add_argument("--dataset-dir", type=Path, default=CLASSIFICATION_DIR)
    args = parser.parse_args()

    train_ds, valid_ds, _, class_weights = load_classification_datasets(args.dataset_dir)
    print(f"Class weights: {class_weights}")

    for model_key in args.models:
        train_single_model(
            model_key=model_key,
            train_ds=train_ds,
            valid_ds=valid_ds,
            class_weights=class_weights,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs,
        )


if __name__ == "__main__":
    main()
