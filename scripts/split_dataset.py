import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.split import list_images, materialize_split, stratified_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=config.DATA_CLEAN)
    ap.add_argument("--out", type=Path, default=config.DATA_SPLITS)
    ap.add_argument("--manifest", type=Path, default=config.METRICS_DIR / "split_manifest.csv")
    ap.add_argument("--force", action="store_true", help="overwrite existing split")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            sys.exit(f"{args.out} already has files. Re-run with --force to overwrite.")
        shutil.rmtree(args.out)

    paths, labels = list_images(args.data)
    print(f"Found {len(paths)} images in {len(set(labels))} classes.")

    splits = stratified_split(paths, labels)
    materialize_split(splits, args.out, args.manifest)

    print(f"\nSeed: {config.SEED} | ratios: "
          f"{config.TRAIN_RATIO}/{config.VAL_RATIO}/{config.TEST_RATIO}")
    for name, (p, y) in splits.items():
        per_class = Counter(y)
        print(f"{name:>5}: {len(p):>6} images "
              f"(per class min/max: {min(per_class.values())}/{max(per_class.values())})")
    print(f"\nSplit written to {args.out}")
    print(f"Manifest written to {args.manifest}")


if __name__ == "__main__":
    main()