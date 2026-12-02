import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.data.preprocess import load_gray, preprocess_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=config.DATA_CLEAN)
    ap.add_argument("--out", type=Path, default=config.ROOT / "data" / "clean_nd")
    ap.add_argument("--threshold", type=int, default=10)
    ap.add_argument("--preview", type=Path, default=config.FIGURES_DIR / "near_dedupe_examples.png")
    ap.add_argument("--report", type=Path, default=config.METRICS_DIR / "near_dedupe_report.csv")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            sys.exit(f"{args.out} already has files. Re-run with --force to overwrite.")
        shutil.rmtree(args.out)

    classes = sorted(p for p in args.src.iterdir() if p.is_dir())
    if not classes:
        sys.exit(f"No class folders found in {args.src}")

    removed_pairs, rows = [], []
    for ci, cdir in enumerate(classes, 1):
        paths = sorted(p for p in cdir.iterdir() if p.suffix.lower() in config.IMG_EXTS)
        X = np.stack([preprocess_image(load_gray(p)).ravel() for p in paths]).astype("float32")
        sq = (X ** 2).sum(1)
        d2 = sq[:, None] + sq[None, :] - 2 * X @ X.T          # pixel difference

        kept = []

        # filter
        for i in range(len(paths)):
            if kept:
                dk = d2[i, kept]
                j = int(dk.argmin())
                if dk[j] <= args.threshold + 0.5:
                    removed_pairs.append((cdir.name, paths[i], paths[kept[j]]))
                    continue
            kept.append(i)

        for i in kept:
            dest = args.out / cdir.name / paths[i].name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(paths[i], dest)
        rows.append((cdir.name, len(paths), len(kept)))
        print(f"  [{ci}/{len(classes)}] {cdir.name}: {len(paths)} -> {len(kept)}", flush=True)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "before", "after"])
        w.writerows(rows)

    before, after = sum(r[1] for r in rows), sum(r[2] for r in rows)
    print(f"\nThreshold: <= {args.threshold} differing pixels")
    print(f"Images before: {before} | after: {after} | removed: {before - after} "
          f"({(before - after) / before:.1%})")
    top = sorted(rows, key=lambda r: -(r[1] - r[2]) / r[1])[:8]
    print("Classes losing the most:", ", ".join(f"{c} ({b}->{a})" for c, b, a in top))
    print(f"Smallest class after: min {min(r[2] for r in rows)}")

    if removed_pairs:
        random.Random(config.SEED).shuffle(removed_pairs)
        sample = removed_pairs[:12]
        fig, axes = plt.subplots(2, len(sample), figsize=(len(sample) * 1.3, 3.2), squeeze=False)
        for k, (cls, rem, keep) in enumerate(sample):
            for r, p in enumerate((rem, keep)):
                axes[r][k].imshow(preprocess_image(load_gray(p))[..., 0], cmap="gray")
                axes[r][k].axis("off")
            axes[0][k].set_title(cls, fontsize=7)
        axes[0][0].text(-0.1, 0.5, "removed", rotation=90, va="center", ha="right",
                        transform=axes[0][0].transAxes, fontsize=8)
        axes[1][0].text(-0.1, 0.5, "kept twin", rotation=90, va="center", ha="right",
                        transform=axes[1][0].transAxes, fontsize=8)
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(args.preview, dpi=150)
        print(f"Preview of removed images vs. kept twins: {args.preview}")
    print(f"Per-class report: {args.report}")
    print(f"Clean dataset written to {args.out}")


if __name__ == "__main__":
    main()