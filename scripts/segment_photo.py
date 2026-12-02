"""Run the segmentation on photos and save pictures so you can check it by eye.

Usage (from repo root):
    python scripts/segment_photo.py data/real_photos/dev/photo1.jpg
    python scripts/segment_photo.py data/real_photos/dev          # every .jpg/.jpeg/.png in the folder

For each photo it prints the glyph count per line/word and saves, in reports/figures/:
    seg_<name>.png    the photo with numbered boxes (colour = word, red = too wide, thick = split)
    crops_<name>.png  the 32x32 crops exactly as the CNN will receive them, in reading order
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src import config
from src.inference.segment import draw_debug, segment


def crops_sheet(seg, scale=4, gap=10):
    """Contact sheet: one row per line, extra space between words."""
    rows = []
    for li in sorted({g.line for g in seg.glyphs}):
        tiles, last_word = [], None
        for g in [g for g in seg.glyphs if g.line == li]:
            if last_word is not None and g.word != last_word:
                tiles.append(np.full((32 * scale, gap * 3), 128, np.uint8))
            tile = cv2.resize((g.x[..., 0] * 255).astype(np.uint8), (32 * scale, 32 * scale),
                              interpolation=cv2.INTER_NEAREST)
            tiles.append(cv2.copyMakeBorder(tile, 0, 0, 0, gap, cv2.BORDER_CONSTANT, value=60))
            last_word = g.word
        rows.append(np.hstack(tiles))
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, gap, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=60) for r in rows]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=config.FIGURES_DIR)
    args = ap.parse_args()

    files = []
    for p in args.paths:
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f.name}: could not read"); continue
        seg = segment(img)
        if not seg.glyphs:
            print(f"{f.name}: no glyphs found"); continue
        layout = []
        for li in sorted({g.line for g in seg.glyphs}):
            words = {}
            for g in seg.glyphs:
                if g.line == li:
                    words[g.word] = words.get(g.word, 0) + 1
            layout.append("+".join(str(v) for v in words.values()))
        print(f"{f.name}: {len(seg.glyphs)} glyphs | lines: {' / '.join(layout)} | "
              f"split {sum(g.split for g in seg.glyphs)} | still too wide {sum(g.wide for g in seg.glyphs)}")
        draw_debug(seg, args.out_dir / f"seg_{f.stem}.png")
        cv2.imwrite(str(args.out_dir / f"crops_{f.stem}.png"), crops_sheet(seg))


if __name__ == "__main__":
    main()