import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import config
from src.inference.predict import RecognizerBase

N_CONV = 6


def conv3x3_same(x, kernel):
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = sliding_window_view(xp, (3, 3), axis=(1, 2))             
    return np.tensordot(windows, kernel, axes=([4, 5, 3], [0, 1, 2]))


def maxpool2(x):
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def forward(w, x):
    x = x.astype(np.float32)
    eps = float(w["eps"])
    for i in range(N_CONV):
        x = conv3x3_same(x, w[f"conv{i}"])
        x = (x - w[f"bn{i}_mean"]) / np.sqrt(w[f"bn{i}_var"] + eps) * w[f"bn{i}_gamma"] + w[f"bn{i}_beta"]
        x = np.maximum(x, 0)
        if i % 2 == 1:
            x = maxpool2(x)
    x = x.reshape(len(x), -1)
    x = np.maximum(x @ w["d0_kernel"] + w["d0_bias"], 0)
    logits = x @ w["d1_kernel"] + w["d1_bias"]
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


class NumpyRecognizer(RecognizerBase):
    def __init__(self, name="cnn_augmented_v2", models_dir=config.MODELS_DIR):
        models_dir = Path(models_dir)
        with np.load(models_dir / f"{name}.npz") as z:
            self.w = {k: z[k] for k in z.files}
        with open(models_dir / "label_map.json", encoding="utf-8") as f:
            lm = json.load(f)
        self.labels = [lm[str(i)] for i in range(len(lm))]
        if self.w["d1_bias"].shape[0] != len(self.labels):
            raise ValueError("label_map.json does not match the exported model")
        if "input_size" in self.w and int(self.w["input_size"]) != config.IMG_SIZE:
            n = int(self.w["input_size"])
            raise ValueError(f"The model was trained on {n}x{n} images but src/config.py has IMG_SIZE={config.IMG_SIZE}. "
                             "Set IMG_SIZE to the same value the model was trained with.")
        self.name = name

    def probs(self, glyphs):
        return forward(self.w, np.stack([g.x for g in glyphs]))