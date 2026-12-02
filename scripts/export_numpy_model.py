import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import config
from src.inference.numpy_cnn import N_CONV, forward


def export(model_path, out_path):
    import keras
    from keras import layers as L

    model = keras.models.load_model(model_path)
    convs = [l for l in model.layers if isinstance(l, L.Conv2D)]
    bns = [l for l in model.layers if isinstance(l, L.BatchNormalization)]
    denses = [l for l in model.layers if isinstance(l, L.Dense)]
    assert (len(convs), len(bns), len(denses)) == (N_CONV, N_CONV, 2), "unexpected architecture"
    size = int(model.input_shape[1])               
    w = {"eps": np.float32(bns[0].epsilon), "input_size": np.int32(size)}
    for i, (c, b) in enumerate(zip(convs, bns)):
        w[f"conv{i}"] = c.get_weights()[0].astype(np.float32)                
        gamma, beta, mean, var = [a.astype(np.float32) for a in b.get_weights()]
        w.update({f"bn{i}_gamma": gamma, f"bn{i}_beta": beta, f"bn{i}_mean": mean, f"bn{i}_var": var})
    for i, d in enumerate(denses):
        kernel, bias = d.get_weights()
        w[f"d{i}_kernel"], w[f"d{i}_bias"] = kernel.astype(np.float32), bias.astype(np.float32)
    np.savez_compressed(out_path, **w)

    x = (np.random.default_rng(0).random((64, size, size, 1)) > 0.85).astype(np.float32)   
    diff = float(np.abs(forward(w, x) - model.predict(x, verbose=0)).max())
    return diff, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cnn_augmented_v2")
    ap.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    args = ap.parse_args()
    out = args.models_dir / f"{args.name}.npz"
    diff, size = export(args.models_dir / f"{args.name}.keras", out)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB); the model takes {size}x{size} images")
    if size != config.IMG_SIZE:
        print(f"WARNING: src/config.py has IMG_SIZE={config.IMG_SIZE}, but this model was trained on {size}x{size}. "
              "The server uses src/config.py, so set IMG_SIZE to match the model.")
    print(f"Largest difference from the Keras model on 64 test images: {diff:.2e}")
    if diff > 1e-4:
        sys.exit("The NumPy network does NOT match Keras - do not use this file.")
    print("OK: the NumPy network matches the Keras model.")


if __name__ == "__main__":
    main()