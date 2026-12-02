import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from src import config


def pixel_hash(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return hashlib.md5(str(img.shape).encode() + img.tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=config.DATA_RAW)
    ap.add_argument("--out", type=Path, default=config.DATA_CLEAN)
    ap.add_argument("--report", type=Path, default=config.METRICS_DIR / "dedupe_report.csv")
    ap.add_argument("--force", action="store_true", help="overwrite existing output folder")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            sys.exit(f"{args.out} already has files. Re-run with --force to overwrite.")
        shutil.rmtree(args.out)

    files = [p for p in sorted(args.raw.rglob("*"))
             if p.is_file() and p.suffix.lower() in config.IMG_EXTS]
    if not files:
        sys.exit(f"No images found in {args.raw}.")

    raw_counts = Counter(p.parent.name for p in files)
    by_hash = defaultdict(list)          # hash
    unreadable = []

    for n, p in enumerate(files):
        if n % 5000 == 0:
            print(f"  scanned {n}/{len(files)} files...", flush=True)
        h = pixel_hash(p)
        if h is None:
            unreadable.append(p)
        else:
            by_hash[h].append((p.parent.name, p)) # add key (hash) && value (img)

    kept, conflicts = [], []
    for items in by_hash.values():
        if len({c for c, _ in items}) > 1:
            conflicts.append(items)      # same image && different labels -> drop both
        else:
            kept.append(items[0])        # keep 1st copy

    for cls, p in kept:
        dest = args.out / cls / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)

    kept_counts = Counter(c for c, _ in kept)
    conflict_files = sum(len(g) for g in conflicts)
    readable = len(files) - len(unreadable)
    same_class_dupes = readable - len(kept) - conflict_files

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "raw_count", "unique_count"])
        for c in sorted(raw_counts):
            w.writerow([c, raw_counts[c], kept_counts.get(c, 0)])

    print("\n=== Dedupe summary ===")
    print(f"Files scanned              : {len(files)}")
    print(f"Unreadable files           : {len(unreadable)}")
    print(f"Unique images kept         : {len(kept)}")
    print(f"Same-class duplicates removed : {same_class_dupes}")
    print(f"Cross-class conflict groups: {len(conflicts)} ({conflict_files} files removed)")
    for g in conflicts[:5]:
        print("  e.g.", [f"{c}/{p.name}" for c, p in g[:3]])

    counts = [kept_counts.get(c, 0) for c in raw_counts]
    print(f"\nUnique per class: min {min(counts)} / max {max(counts)} / mean {sum(counts)/len(counts):.0f}")
    lowest = sorted(((kept_counts.get(c, 0), c) for c in raw_counts))[:5]
    print("Lowest classes:", ", ".join(f"{c} ({n})" for n, c in lowest))
    if min(counts) < 50:
        print("WARNING: some classes have fewer than 50 unique images. "
              "Consider stronger augmentation or collecting more samples for them.")
    print(f"\nClean dataset written to {args.out}")
    print(f"Per-class report written to {args.report}")


if __name__ == "__main__":
    main()