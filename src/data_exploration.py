"""Dataset inspection, class distribution analysis, and sample visualization."""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import (
    CLASS_NAMES,
    CLASSIFICATION_DIR,
    DETECTION_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    ensure_output_dirs,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_split_dir(base_dir: Path, candidates: Tuple[str, ...]) -> Path:
    """Return the first existing split directory (case-insensitive fallback)."""
    for name in candidates:
        candidate = base_dir / name
        if candidate.is_dir():
            return candidate
    if base_dir.is_dir():
        lower_map = {p.name.lower(): p for p in base_dir.iterdir() if p.is_dir()}
        for name in candidates:
            if name.lower() in lower_map:
                return lower_map[name.lower()]
    return base_dir / candidates[0]


def count_classification_images(dataset_dir: Path) -> Dict[str, Dict[str, int]]:
    """Count images per split and class in classification_dataset."""
    splits = {
        "train": ("train", "TRAIN"),
        "valid": ("valid", "val", "VALID", "VAL"),
        "test": ("test", "TEST"),
    }
    counts: Dict[str, Dict[str, int]] = {}
    for split_key, candidates in splits.items():
        split_dir = _find_split_dir(dataset_dir, candidates)
        counts[split_key] = {}
        for cls_name in CLASS_NAMES:
            cls_dir = _find_split_dir(split_dir, (cls_name, cls_name.capitalize(), cls_name.upper()))
            if cls_dir.is_dir():
                files = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
                counts[split_key][cls_name] = len(files)
            else:
                counts[split_key][cls_name] = 0
    return counts


def inspect_detection_dataset(dataset_dir: Path) -> Dict[str, Dict[str, int]]:
    """Count images and YOLO label files per split in object_detection_Dataset."""
    splits = {
        "train": ("train", "TRAIN"),
        "valid": ("valid", "val", "VALID", "VAL"),
        "test": ("test", "TEST"),
    }
    summary: Dict[str, Dict[str, int]] = {}
    for split_key, candidates in splits.items():
        split_dir = _find_split_dir(dataset_dir, candidates)
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        n_images = (
            len([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
            if img_dir.is_dir()
            else 0
        )
        n_labels = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.is_dir() else 0
        summary[split_key] = {"images": n_images, "labels": n_labels}
    return summary


def plot_class_distribution(counts: Dict[str, Dict[str, int]], save_path: Path) -> None:
    """Plot grouped bar chart of Bird vs Drone counts across splits."""
    splits = list(counts.keys())
    bird_counts = [counts[s].get("bird", 0) for s in splits]
    drone_counts = [counts[s].get("drone", 0) for s in splits]

    x = np.arange(len(splits))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, bird_counts, width, label="Bird", color="#2E86AB")
    bars2 = ax.bar(x + width / 2, drone_counts, width, label="Drone", color="#F18F01")

    ax.set_title("Classification Dataset Distribution (Bird vs Drone)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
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


def plot_sample_images(dataset_dir: Path, save_path: Path, samples_per_class: int = 4) -> None:
    """Save a grid of sample Bird and Drone images from the training set."""
    train_dir = _find_split_dir(dataset_dir, ("train", "TRAIN"))
    fig, axes = plt.subplots(len(CLASS_NAMES), samples_per_class, figsize=(3.2 * samples_per_class, 6.5))

    for row_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = _find_split_dir(train_dir, (cls_name, cls_name.capitalize(), cls_name.upper()))
        img_paths: List[Path] = []
        if cls_dir.is_dir():
            img_paths = sorted(
                [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            )[:samples_per_class]

        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(img_paths):
                with Image.open(img_paths[col_idx]) as img:
                    ax.imshow(img.convert("RGB"))
                    ax.set_title(f"{cls_name.capitalize()} ({img.size[0]}x{img.size[1]})", fontsize=10)
            else:
                ax.set_title(f"{cls_name.capitalize()} (N/A)", fontsize=10)

    fig.suptitle("Sample Training Images: Bird vs Drone", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_eda(classification_dir: Path = CLASSIFICATION_DIR, detection_dir: Path = DETECTION_DIR) -> None:
    """Run full EDA and save summary + plots."""
    ensure_output_dirs()
    lines: List[str] = ["# Dataset Exploratory Data Analysis\n"]

    if classification_dir.is_dir():
        counts = count_classification_images(classification_dir)
        lines.append("## 1. Classification Dataset (`classification_dataset`)\n")
        lines.append("| Split | Bird | Drone | Total | Bird % | Drone % |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for split, cls_map in counts.items():
            b = cls_map.get("bird", 0)
            d = cls_map.get("drone", 0)
            total = b + d
            b_pct = (b / total * 100) if total else 0.0
            d_pct = (d / total * 100) if total else 0.0
            lines.append(f"| {split.upper()} | {b} | {d} | {total} | {b_pct:.1f}% | {d_pct:.1f}% |")

        train_b = counts["train"].get("bird", 0)
        train_d = counts["train"].get("drone", 0)
        if train_b and train_d:
            ratio = max(train_b, train_d) / min(train_b, train_d)
            lines.append(
                f"\n- **Class Imbalance Ratio (Train):** {ratio:.2f}:1 "
                "(mild imbalance — handled via `class_weight` during training).\n"
            )

        plot_class_distribution(counts, PLOTS_DIR / "class_distribution.png")
        plot_sample_images(classification_dir, PLOTS_DIR / "sample_images.png")
    else:
        lines.append(f"> Warning: `{classification_dir}` not found.\n")

    if detection_dir.is_dir():
        det_summary = inspect_detection_dataset(detection_dir)
        lines.append("## 2. Object Detection Dataset (`object_detection_Dataset`)\n")
        lines.append("| Split | Images | YOLO Label `.txt` Files |")
        lines.append("| :--- | ---: | ---: |")
        for split, stats in det_summary.items():
            lines.append(f"| {split.upper()} | {stats['images']} | {stats['labels']} |")
    else:
        lines.append(f"> Warning: `{detection_dir}` not found.\n")

    report_path = REPORTS_DIR / "eda_summary.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nEDA report saved to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect classification and detection datasets.")
    parser.add_argument("--classification-dir", type=Path, default=CLASSIFICATION_DIR)
    parser.add_argument("--detection-dir", type=Path, default=DETECTION_DIR)
    args = parser.parse_args()
    run_eda(args.classification_dir, args.detection_dir)
