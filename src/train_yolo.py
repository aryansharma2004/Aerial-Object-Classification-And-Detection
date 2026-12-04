"""Train, validate, and run inference with YOLOv8 for Bird & Drone object detection."""

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from src.config import CONFIGS_DIR, DETECTION_DIR, MODELS_DIR, REPORTS_DIR, ensure_output_dirs
from src.data_exploration import _find_split_dir


def prepare_yolo_yaml(dataset_dir: Path, output_yaml: Path) -> Path:
    """Create a resolved data.yaml pointing to actual train/valid/test image folders."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Detection dataset not found at '{dataset_dir}'. "
            "Please place 'object_detection_Dataset' in the project root."
        )

    train_dir = _find_split_dir(dataset_dir, ("train", "TRAIN"))
    valid_dir = _find_split_dir(dataset_dir, ("valid", "val", "VALID", "VAL"))
    test_dir = _find_split_dir(dataset_dir, ("test", "TEST"))

    yaml_data = {
        "path": str(dataset_dir.resolve()),
        "train": f"{train_dir.name}/images",
        "val": f"{valid_dir.name}/images",
        "nc": 2,
        "names": {0: "bird", 1: "drone"},
    }
    if (test_dir / "images").is_dir():
        yaml_data["test"] = f"{test_dir.name}/images"

    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    return output_yaml


def train_and_evaluate_yolo(
    dataset_dir: Path = DETECTION_DIR,
    base_weights: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
) -> Path:
    """Train YOLOv8, validate, export best weights, and run sample test inference."""
    ensure_output_dirs()
    resolved_yaml = prepare_yolo_yaml(dataset_dir, CONFIGS_DIR / "data_resolved.yaml")

    print(f"Starting YOLOv8 training with {base_weights} using {resolved_yaml}...")
    model = YOLO(base_weights)
    results = model.train(
        data=str(resolved_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(REPORTS_DIR / "yolo_runs"),
        name="aerial_yolov8",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    target_pt = MODELS_DIR / "best_yolov8.pt"
    if best_pt.is_file():
        shutil.copy2(best_pt, target_pt)
        print(f"Best YOLOv8 weights copied to: {target_pt}")
    else:
        raise FileNotFoundError(f"Expected trained weights at {best_pt}, but file was not found.")

    best_model = YOLO(str(target_pt))
    print("\nRunning validation on best YOLOv8 model...")
    best_model.val(data=str(resolved_yaml), imgsz=imgsz)

    test_images_dir = _find_split_dir(dataset_dir, ("test", "TEST")) / "images"
    if test_images_dir.is_dir():
        sample_images = sorted(test_images_dir.iterdir())[:12]
        if sample_images:
            pred_dir = REPORTS_DIR / "yolo_predictions"
            best_model.predict(
                source=[str(p) for p in sample_images],
                conf=0.25,
                save=True,
                project=str(REPORTS_DIR),
                name="yolo_predictions",
                exist_ok=True,
            )
            print(f"Sample test predictions saved to: {pred_dir}")

    return target_pt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for Bird/Drone object detection.")
    parser.add_argument("--dataset-dir", type=Path, default=DETECTION_DIR)
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    train_and_evaluate_yolo(
        dataset_dir=args.dataset_dir,
        base_weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
