import json
from pathlib import Path

import numpy as np

from src import config
from src.data.preprocess import load_gray, preprocess_image


def get_class_names(splits_dir=None):
    splits_dir = Path(splits_dir or config.DATA_SPLITS)
    return sorted(p.name for p in (splits_dir / "train").iterdir() if p.is_dir())


def load_split(split, class_names=None, splits_dir=None):
    splits_dir = Path(splits_dir or config.DATA_SPLITS)
    class_names = class_names or get_class_names(splits_dir)
    index = {c: i for i, c in enumerate(class_names)}
    X, y = [], []
    for c in class_names:
        for p in sorted((splits_dir / split / c).iterdir()):
            if p.suffix.lower() in config.IMG_EXTS:
                X.append(preprocess_image(load_gray(p)))
                y.append(index[c])
    if not X:
        raise ValueError(f"No images found in {splits_dir / split}")
    return np.stack(X), np.array(y, dtype="int64"), class_names


def save_label_map(class_names, path=None):
    path = Path(path or config.MODELS_DIR / "label_map.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(i): c for i, c in enumerate(class_names)}, f, indent=2, ensure_ascii=False)