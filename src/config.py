from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Data
DATA_RAW = ROOT / "data" / "raw"
DATA_SPLITS = ROOT / "data" / "splits"
DATA_CLEAN = ROOT / "data" / "clean"

# Outputs
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Images
IMG_SIZE = 64
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

# Hold-out
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Training
BATCH_SIZE = 32