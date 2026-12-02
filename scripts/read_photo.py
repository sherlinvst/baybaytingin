"""Read Baybayin from photos: segment -> CNN -> text.

Usage (from repo root):
    python scripts/read_photo.py data/real_photos/dev
    python scripts/read_photo.py photo.jpg --model cnn_augmented --ambiguous i_u

Prints the text, then every glyph's top guesses, and saves reports/figures/read_<name>.png
(the photo with each box labelled by the CNN's top guess).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from src import config
from src.inference.gate import MESSAGES
from src.inference.predict import Recognizer, read_image
from src.inference.segment import draw_debug
from src.inference.transliterate import AMBIGUOUS_CHOICES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--model", default="cnn_augmented")
    ap.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--ambiguous", default="i_u", choices=AMBIGUOUS_CHOICES)
    ap.add_argument("--out-dir", type=Path, default=config.FIGURES_DIR)
    ap.add_argument("--cnn-only", action="store_true", help="ignore the measured marks and use the CNN's answer alone")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
    rec = Recognizer(args.model, args.models_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f.name}: could not read\n"); continue
        r = read_image(img, rec, args.ambiguous, use_marks=not args.cnn_only)
        print(f"=== {f.name}: {len(r.glyphs)} glyphs ===")
        if not r.glyphs:
            print(f"no writing accepted ({r.rejected}): {MESSAGES.get(r.rejected, '')}\n"); continue
        print(r.text)
        for i, g in enumerate(r.glyphs):
            flag = "  <-- low confidence" if i in r.low_confidence else ""
            note = "  (marks changed the CNN's answer)" if g["from_marks"] else ""
            print(f"  {i:>2}: {g['label']:<8} CNN: " + ", ".join(f"{lb} {p:.2f}" for lb, p in g["top"]) + note + flag)
        draw_debug(r.seg, args.out_dir / f"read_{f.stem}.png", labels=[g["label"] for g in r.glyphs])
        print()


if __name__ == "__main__":
    main()
