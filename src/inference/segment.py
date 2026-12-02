from dataclasses import dataclass, field

import cv2
import numpy as np

from src.data.preprocess import preprocess_image

MAX_SIDE = 1600         


JUNK_MIN_PEN = 2.5      
JUNK_MIN_ASPECT = 0.20   
JUNK_MAX_FILL = 0.65     


@dataclass
class Glyph:
    bbox: tuple                     
    x: np.ndarray = None             
    n_marks: int = 0                
    marks: list = field(default_factory=list)   
    wide: bool = False               
    split: bool = False             
    line: int = 0
    word: int = 0


@dataclass
class Segmentation:
    image: np.ndarray                
    binary: np.ndarray              
    glyphs: list = field(default_factory=list) 
    ref_size: float = 0.0
    pen_width: float = 0.0           
    stats: dict = field(default_factory=dict)   

def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


def shrink(bgr, max_side=MAX_SIDE):
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def _binary_and_contrast(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    k = _odd(max(gray.shape) * 0.04)                       
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(background, (_odd(k), _odd(k)), 0)
    norm = np.clip(gray.astype(np.float32) / np.maximum(background, 1) * 255, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ko = _odd(max(3, max(gray.shape) * 0.0025))            
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    ink = bw > 0
    contrast = 1.0 - float(norm[ink].mean()) / max(float(norm[~ink].mean()), 1.0) if ink.any() and (~ink).any() else 0.0
    return bw, contrast


def photo_to_binary(bgr):
    return _binary_and_contrast(bgr)[0]


def _rect_distance(px, py, box):
    x0, y0, x1, y1 = box
    return float(np.hypot(max(x0 - px, 0, px - x1), max(y0 - py, 0, py - y1)))


def _overlap_frac(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / max(small, 1)


def _mark_features(labels, mark, base_box, ref, pen):
    x0, y0, x1, y1 = mark["box"]
    mask = (labels[y0:y1, x0:x1] == mark["id"]).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = max(cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))), 1.0) if cnts else 1.0
    perimeter = cv2.arcLength(max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                                  key=cv2.contourArea), True) if cnts else 1.0
    circularity = min(4 * np.pi * mark["area"] / max(perimeter, 1.0) ** 2, 1.0)      # round dot ~1, cross ~0.2-0.8
    bx0, by0, bx1, by1 = base_box
    cx, cy = mark["c"]
    return {"area": int(mark["area"]), "size": mark["size"] / ref, "len_pen": mark["size"] / pen,
            "circularity": float(circularity), "extent": float(mark["area"] / max((x1 - x0) * (y1 - y0), 1)),
            "solidity": min(mark["area"] / hull_area, 1.0),
            "dy": (cy - by0) / max(by1 - by0, 1), "dx": (cx - bx0) / max(bx1 - bx0, 1)}


def _split_wide(mask, med_w, ratio):
    W = mask.shape[1]
    n = int(round(W / med_w))
    if n < 2:
        return [(0, W)]
    proj = mask.sum(axis=0).astype(float)
    nonzero = proj[proj > 0]
    cuts = []
    for k in range(1, n):
        centre = k * W / n
        lo, hi = int(max(centre - 0.3 * med_w, 1)), int(min(centre + 0.3 * med_w, W - 1))
        if hi <= lo:
            return [(0, W)]
        seg = proj[lo:hi]
        j = int(np.argmin(seg + 0.002 * np.abs(np.arange(lo, hi) - centre)))
        if seg[j] > ratio * nonzero.mean():                # no real valley -> do not split
            return [(0, W)]
        cuts.append(lo + j)
    edges = [0] + cuts + [W]
    return list(zip(edges[:-1], edges[1:]))


def _make_glyph(mask_full, x0, y0, n_marks, split=False, marks=None):
    ys, xs = np.where(mask_full)
    gx0, gx1, gy0, gy1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = np.where(mask_full[gy0:gy1, gx0:gx1], 0, 255).astype(np.uint8)    # dark ink on white
    pad = int(0.12 * max(crop.shape))
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    g = Glyph(bbox=(int(gx0), int(gy0), int(gx1), int(gy1)), n_marks=n_marks, split=split, marks=marks or [])
    g.x = preprocess_image(crop)                            # identical to training preprocessing
    return g


def segment(bgr, mark_area_ratio=0.30, attach_ratio=0.6, merge_overlap=0.20,
            word_gap_ratio=0.38, wide_ratio=1.7, valley_ratio=0.6):
    img = shrink(bgr)
    bw, contrast = _binary_and_contrast(img)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    min_area = 0.00008 * bw.size
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:                                 # specks
            continue
        comps.append({"id": i, "box": (int(x), int(y), int(x + w), int(y + h)), "area": int(area),
                      "size": int(max(w, h)), "c": (float(cents[i][0]), float(cents[i][1]))})
    base_stats = {"contrast": float(contrast), "ink": float((bw > 0).mean()), "n_comps": len(comps)}
    if not comps:
        return Segmentation(img, bw, stats=base_stats)
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    pen = float(2 * np.percentile(dt[dt > 0], 90)) if (dt > 0).any() else 1.0

    sizes = sorted(c["size"] for c in comps)
    ref = float(np.median(sizes[-max(1, int(0.6 * len(sizes))):]))     # typical glyph size
    big = [c for c in comps if c["size"] >= 0.5 * ref]
    area_ref = float(np.median([c["area"] for c in big]))
    is_mark = lambda c: c["area"] < mark_area_ratio * area_ref and c["size"] < 0.6 * ref
    bases = [c for c in comps if not is_mark(c)]
    marks = [c for c in comps if is_mark(c)]
    if not bases:
        return Segmentation(img, bw, [], ref, stats=base_stats)
    for b in bases:
        b["members"], b["n_marks"], b["marks"] = [b["id"]], 0, []

    for m in marks:                                         # attach each mark to the nearest base
        d = [_rect_distance(m["c"][0], m["c"][1], b["box"]) for b in bases]
        j = int(np.argmin(d))
        if d[j] <= attach_ratio * ref:
            bases[j]["members"].append(m["id"])
            bases[j]["n_marks"] += 1
            bases[j]["marks"].append(m)

    # merge bases that are pieces of one glyph (strongly overlapping boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(bases)):
            for j in range(i + 1, len(bases)):
                if _overlap_frac(bases[i]["box"], bases[j]["box"]) >= merge_overlap:
                    a, b = bases[i], bases[j]
                    a["members"] += b["members"]; a["n_marks"] += b["n_marks"]; a["marks"] += b["marks"]; a["area"] += b["area"]
                    a["box"] = (min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                                max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3]))
                    del bases[j]
                    changed = True
                    break
            if changed:
                break

    # drop shapes that cannot be handwriting: edge slivers, thin strips, solid dark blocks
    kept = []
    for b in bases:
        w, h = b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]
        thin = min(w, h) < JUNK_MIN_PEN * pen or min(w, h) / max(w, h) < JUNK_MIN_ASPECT
        solid = b["area"] / max(w * h, 1) > JUNK_MAX_FILL
        if not (thin or solid):
            kept.append(b)
    n_dropped = len(bases) - len(kept)
    bases = kept
    if not bases:
        return Segmentation(img, bw, [], ref, pen, dict(base_stats, n_dropped=n_dropped))

    masks = []
    for b in bases:
        m = np.isin(labels, b["members"])
        ys, xs = np.where(m)
        masks.append((m, xs.min(), xs.max() + 1, b["n_marks"],
                      [_mark_features(labels, mk, b["box"], ref, pen) for mk in b["marks"]]))
    med_w = float(np.median([x1 - x0 for _, x0, x1, _, _ in masks]))

    glyphs = []
    for m, x0, x1, nm, mk in masks:
        if (x1 - x0) > wide_ratio * med_w:                  # probably two touching glyphs
            parts = _split_wide(m[:, x0:x1], med_w, valley_ratio)
            if len(parts) > 1:
                for a, bnd in parts:
                    part = np.zeros_like(m)
                    part[:, x0 + a:x0 + bnd] = m[:, x0 + a:x0 + bnd]
                    if part.any():
                        glyphs.append(_make_glyph(part, x0, 0, 0, split=True))
                continue
        g = _make_glyph(m, x0, 0, nm, marks=mk)
        g.wide = (x1 - x0) > wide_ratio * med_w
        glyphs.append(g)

    med_h = float(np.median([g.bbox[3] - g.bbox[1] for g in glyphs]))
    cy = lambda g: (g.bbox[1] + g.bbox[3]) / 2
    cx = lambda g: (g.bbox[0] + g.bbox[2]) / 2
    glyphs.sort(key=cy)                                     # lines: new line on a big vertical jump
    lines, cur = [], [glyphs[0]]
    for g in glyphs[1:]:
        if cy(g) - np.mean([cy(k) for k in cur]) > 0.75 * med_h:
            lines.append(cur); cur = [g]
        else:
            cur.append(g)
    lines.append(cur)

    med_w = float(np.median([g.bbox[2] - g.bbox[0] for g in glyphs]))
    ordered = []
    for li, line in enumerate(lines):                       # words: split at large horizontal gaps
        line.sort(key=cx)
        wi = 0
        for k, g in enumerate(line):
            if k > 0 and g.bbox[0] - line[k - 1].bbox[2] > word_gap_ratio * med_w:
                wi += 1
            g.line, g.word = li, wi
            ordered.append(g)
    sizes = np.array([max(g.bbox[2] - g.bbox[0], g.bbox[3] - g.bbox[1]) for g in ordered], dtype=float)
    stats_out = dict(base_stats, n_glyphs=len(ordered), n_dropped=n_dropped, ref_rel=float(ref / max(img.shape[:2])),
                     size_cv=float(sizes.std() / sizes.mean()) if len(sizes) >= 4 else None)
    return Segmentation(img, bw, ordered, ref, pen, stats_out)


def render_debug(seg, labels=None):
    """The photo with numbered boxes (BGR array). Colour = word; red = still too wide; thick = split."""
    vis = seg.image.copy()
    colors = [(0, 160, 0), (200, 0, 0), (0, 120, 255), (160, 0, 160)]
    for i, g in enumerate(seg.glyphs):
        c = (0, 0, 255) if g.wide else colors[g.word % len(colors)]
        x0, y0, x1, y1 = g.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), c, 2 if not g.split else 4)
        text = f"{i}" if labels is None else f"{labels[i]}"
        cv2.putText(vis, text, (x0, max(y0 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
    return vis


def draw_debug(seg, path, labels=None):
    cv2.imwrite(str(path), render_debug(seg, labels))