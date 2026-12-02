import csv
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

from src import config


def list_images(dir=config.DATA_CLEAN):
    dir = Path(dir)
    if not dir.exists():
        raise FileNotFoundError(f"{dir} not found.")
    paths, labels = [], []
    for class_dir in sorted(p for p in dir.iterdir() if p.is_dir()):
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() in config.IMG_EXTS:
                paths.append(img)
                labels.append(class_dir.name)
    if not paths:
        raise ValueError(f"No images found under {dir}.")
    return paths, labels


def stratified_split(paths, labels, seed=config.SEED):
    hold = config.VAL_RATIO + config.TEST_RATIO
    p_tr, p_tmp, y_tr, y_tmp = train_test_split(
        paths, labels, test_size=hold, stratify=labels, random_state=seed)
    p_va, p_te, y_va, y_te = train_test_split(
        p_tmp, y_tmp, test_size=config.TEST_RATIO / hold,
        stratify=y_tmp, random_state=seed)
    return {"train": (p_tr, y_tr), "val": (p_va, y_va), "test": (p_te, y_te)}


def materialize_split(splits, out_dir=config.DATA_SPLITS,
                      manifest_path=config.METRICS_DIR / "split_manifest.csv"):
    out_dir = Path(out_dir)
    rows = []
    for split_name, (paths, labels) in splits.items():
        for p, label in zip(paths, labels):
            dest = out_dir / split_name / label / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            rows.append((split_name, label, p.name))

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class", "filename"])
        writer.writerows(rows)
    return rows