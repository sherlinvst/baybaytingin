"""Score the whole pipeline (segmentation + CNN) on photos whose text you know.

labels file = CSV with a header:   photo,text
    photo01.jpg,dito ang tawidan
    photo02.jpg,sampung manga dalidi
Words separated by spaces, normal Tagalog spelling (e/i, o/u and d/r are fine).

Usage (from repo root):
    python scripts/score_photos.py --photos data/real_photos/dev --labels data/real_photos/labels_dev.csv
    python scripts/score_photos.py --photos data/real_photos/test --labels data/real_photos/labels_test.csv

Reports glyph accuracy (top-1 and top-3), word accuracy, bare-consonant accuracy, the most common
mistakes, and saves a picture of the wrongly read glyphs.
The folder named 'test' can only be scored once (use --force to override).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src import config
from src.inference.marks import resolve_label
from src.inference.predict import Recognizer
from src.inference.scoring import align, counts, describe
from src.inference.segment import segment
from src.inference.transliterate import AMBIGUOUS_CHOICES, word_to_labels, word_text


def error_sheet(tiles, path, scale=4):
    cells = []
    for crop, true, pred, photo in tiles:
        img = cv2.resize((crop[..., 0] * 255).astype(np.uint8), (32 * scale, 32 * scale), interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        banner = np.full((34, img.shape[1], 3), 40, np.uint8)
        cv2.putText(banner, f"{true}->{pred}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(banner, photo[-14:], (3, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (160, 160, 160), 1)
        cells.append(np.vstack([img, banner]))
    per_row = 8
    rows = []
    for i in range(0, len(cells), per_row):
        row = cells[i:i + per_row]
        row += [np.zeros_like(cells[0])] * (per_row - len(row))
        rows.append(np.hstack(row))
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--model", default="cnn_augmented")
    ap.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--ambiguous", default="i_u", choices=AMBIGUOUS_CHOICES)
    ap.add_argument("--out-dir", type=Path, default=config.FIGURES_DIR)
    ap.add_argument("--metrics-dir", type=Path, default=config.METRICS_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tag = args.photos.name
    model_tag = args.model.replace(",", "+")           # "a,b" = ensemble of two models
    out_json = args.metrics_dir / f"photo_scores_{tag}_{model_tag}.json"
    if tag == "test" and out_json.exists() and not args.force:
        sys.exit(f"The final photo test set was already scored for '{args.model}' ({out_json}).\n"
                 "Do not re-run it to tune the pipeline. Use --force only to regenerate the report.")

    rows = list(csv.DictReader(open(args.labels, encoding="utf-8")))
    rec = Recognizer(args.model, args.models_dir)

    n = ok = ok_cnn = top3 = 0
    words_n = words_ok = words_ok_cnn = 0
    conf, tiles, seg_bad, per_photo = Counter(), [], [], []
    fixed, broke = 0, []
    e2e_g = {"ok": 0, "sub": 0, "del": 0, "ins": 0}      # end to end, every photo, glyph level
    e2e_g_cnn = {"ok": 0, "sub": 0, "del": 0, "ins": 0}   # CNN only, every photo, glyph level
    e2e_photos = 0

    for r in rows:
        img = cv2.imread(str(args.photos / r["photo"]))
        if img is None:
            print(f"{r['photo']}: could not read"); continue
        words = r["text"].lower().split()
        truth = [word_to_labels(w) for w in words]
        seg = segment(img)
        groups = []
        for li in sorted({g.line for g in seg.glyphs}):
            for wi in sorted({g.word for g in seg.glyphs if g.line == li}):
                groups.append([i for i, g in enumerate(seg.glyphs) if g.line == li and g.word == wi])
        if seg.glyphs:
            P = rec.probs(seg.glyphs)
            cnn = [rec.labels[int(np.argmax(p))] for p in P]
            hyb = [resolve_label(rec.labels, p, g.marks)[0] for p, g in zip(P, seg.glyphs)]
            top3_sets = [[rec.labels[j] for j in np.argsort(-p)[:3]] for p in P]
        else:
            cnn, hyb, top3_sets = [], [], []

        read_words = [[hyb[i] for i in idx] for idx in groups]
        g_ops = align([l for w in truth for l in w], [l for w in read_words for l in w])
        gc = counts(g_ops)
        for k in gc:
            e2e_g[k] += gc[k]

        read_cnn_words = [[cnn[i] for i in idx] for idx in groups]
        gc_cnn = counts(align([l for w in truth for l in w],
                              [l for w in read_cnn_words for l in w]))
        for k in gc_cnn:
            e2e_g_cnn[k] += gc_cnn[k]
        e2e_photos += 1

        if [len(g) for g in groups] != [len(t) for t in truth]:
            want, got = sum(len(t) for t in truth), len(seg.glyphs)
            kind = ("words grouped wrongly" if got == want
                    else f"{got - want} extra glyph(s)" if got > want else f"{want - got} glyph(s) missing")
            seg_bad.append({"photo": r["photo"], "kind": kind, "expected": [len(t) for t in truth], "found": [len(g) for g in groups]})
            print(f"{r['photo']}: SEGMENTATION MISMATCH ({kind}): expected glyphs per word {[len(t) for t in truth]} "
                  f"but found {[len(g) for g in groups]} | by alignment: {gc['ok']} right, {gc['sub']} wrong, "
                  f"{gc['del']} missing, {gc['ins']} extra | {describe(g_ops)}")
            continue
        pred_words, a_n, a_ok = [], 0, 0
        for idx, tw in zip(groups, truth):
            pred_words.append(word_text([hyb[i] for i in idx], args.ambiguous))
            words_n += 1; words_ok += [hyb[i] for i in idx] == tw; words_ok_cnn += [cnn[i] for i in idx] == tw
            for i, t in zip(idx, tw):
                p = hyb[i]
                n += 1; a_n += 1; ok += p == t; a_ok += p == t; ok_cnn += cnn[i] == t
                fixed += (cnn[i] != t and p == t)
                if cnn[i] == t and p != t:
                    broke.append((r['photo'], t, p))
                top3 += t in top3_sets[i]
                if p != t:
                    conf[(t, p)] += 1
                    tiles.append((seg.glyphs[i].x, t, p, r["photo"]))
        per_photo.append({"photo": r["photo"], "glyphs": a_n, "correct": a_ok})
        print(f"{r['photo']}: {a_ok}/{a_n} glyphs | read: {' '.join(pred_words)} | expected: {r['text']}")

    if not n:
        sys.exit("Nothing was scored.")
    print(f"\n=== {args.model} on {tag} photos ===")
    print(f"Photos with correct segmentation: {len(per_photo)}/{len(rows)}")
    eg = sum(e2e_g.values()) - e2e_g["ins"]
    eg_cnn = sum(e2e_g_cnn.values()) - e2e_g_cnn["ins"]
    print(f"--- END TO END, all {e2e_photos} photos (wrong glyph counts as errors) ---")
    print(f"Glyph accuracy, CNN only      : "
          f"{1 - (e2e_g_cnn['sub'] + e2e_g_cnn['del'] + e2e_g_cnn['ins']) / max(eg_cnn, 1):.1%}  "
          f"({eg_cnn} expected glyphs: {e2e_g_cnn['ok']} right, {e2e_g_cnn['sub']} wrong, "
          f"{e2e_g_cnn['del']} missing, {e2e_g_cnn['ins']} extra)")
    print(f"Glyph accuracy : {1 - (e2e_g['sub'] + e2e_g['del'] + e2e_g['ins']) / max(eg, 1):.1%}  "
          f"({eg} expected glyphs: {e2e_g['ok']} right, {e2e_g['sub']} wrong, {e2e_g['del']} missing, {e2e_g['ins']} extra)")
    if seg_bad:
        print("Segmentation problems: " + "; ".join(f"{Path(b['photo']).stem[:12]}: {b['kind']}" for b in seg_bad))
    print(f"--- Only the {len(per_photo)} photos with correct segmentation ---")
    print(f"Glyph accuracy, CNN only        : {ok_cnn}/{n} = {ok_cnn / n:.1%}   (true class within CNN top 3: {top3 / n:.1%})")
    print(f"Glyph accuracy, CNN + marks     : {ok}/{n} = {ok / n:.1%}")
    print(f"Word accuracy, CNN only         : {words_ok_cnn}/{words_n} = {words_ok_cnn / words_n:.1%}  (every glyph class right)")
    print(f"Word accuracy, CNN + marks      : {words_ok}/{words_n} = {words_ok / words_n:.1%}")
    print(f"Marks fixed {fixed} glyphs the CNN got wrong and broke {len(broke)} it got right" + (":" if broke else "."))
    for ph, t, p in broke:
        print(f"    {ph}: {t} -> {p}")
    print("Most common mistakes of the full pipeline (true -> predicted):")
    for (t, p), c in conf.most_common(12):
        print(f"  {t:>7} -> {p:<8} x{c}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    if tiles:
        error_sheet(tiles, args.out_dir / f"photo_errors_{tag}_{model_tag}.png")
        print(f"Wrongly read glyphs saved to {args.out_dir / f'photo_errors_{tag}_{model_tag}.png'}")
    with open(out_json, "w") as f:
        json.dump({"model": args.model, "photos": tag, "glyphs": n, "glyph_accuracy": ok / n, "glyph_accuracy_cnn_only": ok_cnn / n,
                   "marks_fixed": fixed, "marks_broke": [{"photo": a, "true": b, "pred": c} for a, b, c in broke],
                   "top3_accuracy": top3 / n, "words": words_n, "word_accuracy": words_ok / words_n,
                   "word_accuracy_cnn_only": words_ok_cnn / words_n,
                   "segmentation_mismatches": seg_bad, "per_photo": per_photo,
                   "end_to_end": {"photos": e2e_photos, "glyphs": e2e_g,
                                  "glyphs_cnn": e2e_g_cnn,
                                  "glyph_accuracy_cnn_only": 1 - (e2e_g_cnn["sub"] + e2e_g_cnn["del"] + e2e_g_cnn["ins"]) / max(eg_cnn, 1),
                                  "glyph_accuracy": 1 - (e2e_g["sub"] + e2e_g["del"] + e2e_g["ins"]) / max(eg, 1)},
                   "mistakes": [{"true": t, "pred": p, "count": c} for (t, p), c in conf.most_common()]}, f, indent=2)


if __name__ == "__main__":
    main()