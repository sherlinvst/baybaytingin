import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
import keras

from src import config
from src.data.loader import load_split, save_label_map
from src.models.cnn_model import build_cnn


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["loss"], label="train")
    ax[0].plot(history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["accuracy"], label="train")
    ax[1].plot(history["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--conv-dropout", type=float, default=0.25)
    ap.add_argument("--dense-dropout", type=float, default=0.5)
    ap.add_argument("--name", default="cnn_baybayin")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--splits", type=Path, default=config.DATA_SPLITS)
    ap.add_argument("--out-dir", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--fig-dir", type=Path, default=config.FIGURES_DIR)
    ap.add_argument("--metrics-dir", type=Path, default=config.METRICS_DIR)
    args = ap.parse_args()

    keras.utils.set_random_seed(args.seed)
    for d in (args.out_dir, args.fig_dir, args.metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading train and validation sets...")
    X_tr, y_tr, class_names = load_split("train", splits_dir=args.splits)
    X_va, y_va, _ = load_split("val", class_names, splits_dir=args.splits)
    print(f"train {X_tr.shape} | val {X_va.shape} | {len(class_names)} classes")
    save_label_map(class_names, args.out_dir / "label_map.json")

    class_weight = None
    if not args.no_class_weights:
        w = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_tr)
        class_weight = {i: float(v) for i, v in enumerate(w)}
        print(f"Class weights: min {w.min():.2f} / max {w.max():.2f}")

    model = build_cnn(len(class_names), augment=not args.no_augment,
                      conv_dropout=args.conv_dropout, dense_dropout=args.dense_dropout)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_path = args.out_dir / f"{args.name}.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]

    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=args.epochs,
                     batch_size=args.batch_size, class_weight=class_weight,
                     callbacks=callbacks, verbose=2)

    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    plot_history(history, args.fig_dir / f"{args.name}_training_curves.png")

    pred = model.predict(X_va, verbose=0).argmax(axis=1)
    val_acc = float((pred == y_va).mean())
    macro_f1 = float(f1_score(y_va, pred, average="macro"))
    print(f"\nValidation accuracy: {val_acc:.4f} | macro-F1: {macro_f1:.4f}")
    report = classification_report(y_va, pred, target_names=class_names, output_dict=True, zero_division=0)

    with open(args.metrics_dir / f"{args.name}_val_metrics.json", "w") as f:
        json.dump({"val_accuracy": val_acc, "val_macro_f1": macro_f1,
                   "epochs_run": len(history["loss"]),
                   "augmentation": not args.no_augment,
                   "class_weights": not args.no_class_weights,
                   "conv_dropout": args.conv_dropout, "dense_dropout": args.dense_dropout,
                   "seed": args.seed, "lr": args.lr,
                   "history": history, "per_class": report}, f, indent=2)

    worst = sorted(((v["recall"], c) for c, v in report.items() if c in class_names))[:5]
    print("Lowest-recall classes (validation):", ", ".join(f"{c} ({r:.2f})" for r, c in worst))
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()