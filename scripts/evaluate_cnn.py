import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import keras

from src import config
from src.data.preprocess import load_gray, preprocess_image


def load_test(splits_dir, class_names):
    X, y, second_source = [], [], []
    for i, c in enumerate(class_names):
        for p in sorted((splits_dir / "test" / c).iterdir()):
            if p.suffix.lower() not in config.IMG_EXTS:
                continue
            raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            # proxy for the source: the added images are not 32x32
            second_source.append(raw.shape[:2] != (config.IMG_SIZE, config.IMG_SIZE))
            X.append(preprocess_image(load_gray(p)))
            y.append(i)
    return np.stack(X), np.array(y), np.array(second_source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="e.g. cnn_baseline")
    ap.add_argument("--splits", type=Path, default=config.DATA_SPLITS)
    ap.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--metrics-dir", type=Path, default=config.METRICS_DIR)
    ap.add_argument("--fig-dir", type=Path, default=config.FIGURES_DIR)
    ap.add_argument("--force", action="store_true", help="re-run even if results already exist")
    args = ap.parse_args()

    out_json = args.metrics_dir / f"test_{args.name}.json"
    if out_json.exists() and not args.force:
        sys.exit(f"Test results for '{args.name}' already exist ({out_json}).\n"
                 "The test set should be used once. Do not re-run it to tune the model.\n"
                 "Use --force only to regenerate the report (e.g. after a crash).")

    with open(args.models_dir / "label_map.json", encoding="utf-8") as f:
        lm = json.load(f)
    class_names = [lm[str(i)] for i in range(len(lm))]
    on_disk = sorted(p.name for p in (args.splits / "test").iterdir() if p.is_dir())
    if on_disk != sorted(class_names):
        sys.exit("Class folders in the test split do not match models/label_map.json.")

    print("Loading test set...")
    X, y, second = load_test(args.splits, class_names)
    print(f"{len(X)} test images ({int(second.sum())} from the second source)")

    model = keras.models.load_model(args.models_dir / f"{args.name}.keras")
    pred = model.predict(X, batch_size=256, verbose=0).argmax(axis=1)
    correct = pred == y
    n = len(class_names)

    acc = float(correct.mean())
    macro_f1 = float(f1_score(y, pred, average="macro"))
    weighted_f1 = float(f1_score(y, pred, average="weighted"))
    report = classification_report(y, pred, labels=list(range(n)), target_names=class_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(n)))

    print(f"\n=== {args.name}: TEST results ===")
    print(f"Accuracy {acc:.4f} | macro-F1 {macro_f1:.4f} | weighted-F1 {weighted_f1:.4f}")

    per_class = {c: report[c] for c in class_names}
    worst = sorted((v["recall"], c, v["support"]) for c, v in per_class.items())[:8]
    print("Lowest-recall classes: " + ", ".join(f"{c} ({r:.2f}, n={int(s)})" for r, c, s in worst))

    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:10], off.shape))[0]
    print("Most common mistakes (true -> predicted: count):")
    for t, p in top:
        if off[t, p] > 0:
            print(f"  {class_names[t]} -> {class_names[p]}: {off[t, p]}")

    # accuracy by image source
    by_source = {"original_32x32": {"n": int((~second).sum()), "accuracy": float(correct[~second].mean())}}
    if second.any():
        by_source["second_source"] = {"n": int(second.sum()), "accuracy": float(correct[second].mean())}
    print("\nAccuracy by image source (all test images):")
    for k, v in by_source.items():
        print(f"  {k:>15}: {v['accuracy']:.4f}  (n={v['n']})")

    # inside classes that contain BOTH sources: does the source change the accuracy?
    mixed = [i for i in range(n) if second[y == i].any() and (~second[y == i]).any()]
    within = {}
    if mixed:
        m = np.isin(y, mixed)
        within = {"classes": [class_names[i] for i in mixed],
                  "original_32x32": {"n": int((m & ~second).sum()), "accuracy": float(correct[m & ~second].mean())},
                  "second_source": {"n": int((m & second).sum()), "accuracy": float(correct[m & second].mean())}}
        print(f"\nInside the {len(mixed)} classes that contain both sources:")
        print(f"  original 32x32: {within['original_32x32']['accuracy']:.4f} (n={within['original_32x32']['n']})")
        print(f"  second source : {within['second_source']['accuracy']:.4f} (n={within['second_source']['n']})")

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"name": args.name, "test_accuracy": acc, "test_macro_f1": macro_f1,
                   "test_weighted_f1": weighted_f1, "n_test": int(len(X)),
                   "by_source": by_source, "within_mixed_classes": within,
                   "per_class": per_class}, f, indent=2)
    with open(args.metrics_dir / f"test_{args.name}_per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for c in class_names:
            v = per_class[c]
            w.writerow([c, f"{v['precision']:.4f}", f"{v['recall']:.4f}", f"{v['f1-score']:.4f}", int(v["support"])])

    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (row-normalized) - {args.name} - test set")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"confusion_{args.name}.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved: {out_json}")
    print(f"Saved: {args.fig_dir / f'confusion_{args.name}.png'}")


if __name__ == "__main__":
    main()