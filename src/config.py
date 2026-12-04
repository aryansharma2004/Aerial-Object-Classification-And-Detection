"""Central configuration for paths, hyperparameters, and class labels."""

from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
CLASSIFICATION_DIR = ROOT_DIR / "classification_dataset"
DETECTION_DIR = ROOT_DIR / "object_detection_Dataset"

# Output directories
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
CONFIGS_DIR = ROOT_DIR / "configs"

# Classification settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["bird", "drone"]  # Alphabetical order matching folder names
NUM_CLASSES = len(CLASS_NAMES)
SEED = 42

# Training defaults
DEFAULT_EPOCHS = 25
FINE_TUNE_EPOCHS = 10
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
EARLY_STOPPING_PATIENCE = 5

# Supported transfer learning backbones
SUPPORTED_BACKBONES = ("ResNet50", "MobileNetV2", "EfficientNetB0")


def ensure_output_dirs() -> None:
    """Create models, reports, and plots directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
