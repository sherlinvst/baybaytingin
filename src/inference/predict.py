import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config
from src.inference.gate import assess_confidence, assess_structure
from src.inference.marks import resolve_label
from src.inference.segment import segment
from src.inference.transliterate import text_from_layout


class RecognizerBase:
    labels = []

    def probs(self, glyphs):
        raise NotImplementedError

    def top_k(self, glyphs, k=3):
        return [[(self.labels[i], float(p[i])) for i in np.argsort(-p)[:k]] for p in self.probs(glyphs)]

    def read(self, glyphs, use_marks=True, k=3):
        out = []
        for g, p in zip(glyphs, self.probs(glyphs)):
            top = [(self.labels[i], float(p[i])) for i in np.argsort(-p)[:k]]
            if use_marks:
                label, conf, changed = resolve_label(self.labels, p, g.marks)
            else:
                label, conf, changed = top[0][0], top[0][1], False
            out.append({"label": label, "prob": conf, "top": top, "from_marks": changed})
        return out


class Recognizer(RecognizerBase):
    def __init__(self, name="cnn_augmented", models_dir=config.MODELS_DIR):
        import keras
        models_dir = Path(models_dir)
        self.names = [n.strip() for n in name.split(",")]
        self.models = [keras.models.load_model(models_dir / f"{n}.keras") for n in self.names]
        with open(models_dir / "label_map.json", encoding="utf-8") as f:
            lm = json.load(f)
        self.labels = [lm[str(i)] for i in range(len(lm))]

    def probs(self, glyphs):
        X = np.stack([g.x for g in glyphs]).astype("float32")
        return np.mean([m.predict(X, batch_size=64, verbose=0) for m in self.models], axis=0)


@dataclass
class Reading:
    text: str = ""
    layout: list = field(default_factory=list)   
    glyphs: list = field(default_factory=list)   
    seg: object = None
    low_confidence: list = field(default_factory=list)   
    rejected: str = ""                           
    stats: dict = field(default_factory=dict)    


def read_image(bgr, recognizer, ambiguous="i_u", k=3, low_conf=0.8, use_marks=True, gate=True):
    seg = segment(bgr)
    if gate:
        ok, reason = assess_structure(seg)
        if not ok:
            return Reading(seg=seg, rejected=reason, stats=seg.stats)
    if not seg.glyphs:
        return Reading(seg=seg, rejected="no_glyphs", stats=seg.stats)
    glyphs = recognizer.read(seg.glyphs, use_marks=use_marks, k=k)
    if gate:
        ok, reason = assess_confidence(glyphs)
        if not ok:
            return Reading(seg=seg, rejected=reason, stats=seg.stats)
    layout = []                                   # [[ [glyph idx, ...] per word ] per line]
    for li in sorted({g.line for g in seg.glyphs}):
        words = {}
        for i, g in enumerate(seg.glyphs):
            if g.line == li:
                words.setdefault(g.word, []).append(i)
        layout.append([words[w] for w in sorted(words)])
    label_layout = [[[glyphs[i]["label"] for i in word] for word in line] for line in layout]
    return Reading(text=text_from_layout(label_layout, ambiguous), layout=layout, glyphs=glyphs, seg=seg,
                   low_confidence=[i for i, g in enumerate(glyphs) if g["prob"] < low_conf], stats=seg.stats)


def apply_overrides(reading, overrides, ambiguous="i_u"):
    labels = [overrides.get(i, g["label"]) for i, g in enumerate(reading.glyphs)]
    layout = [[[labels[i] for i in word] for word in line] for line in reading.layout]
    return text_from_layout(layout, ambiguous)
