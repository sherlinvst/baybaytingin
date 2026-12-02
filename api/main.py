import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src import config
from src.inference.gate import MESSAGES
from src.inference.numpy_cnn import NumpyRecognizer
from src.inference.predict import read_image

MODEL_NAME = os.environ.get("MODEL_NAME", "cnn_augmented_v2")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", config.MODELS_DIR))
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
GATE = os.environ.get("DISABLE_GATE") != "1"    
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app):
    app.state.recognizer = NumpyRecognizer(MODEL_NAME, MODELS_DIR)     
    yield


app = FastAPI(title="BaybayTingin API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST", "OPTIONS"],
                   allow_headers=["*"], allow_credentials=False)


def png_data_url(tile01):
    ok, buf = cv2.imencode(".png", (tile01[..., 0] * 255).astype(np.uint8))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


@app.api_route("/api/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok"}


@app.get("/api/info")
def info():
    rec = app.state.recognizer
    return {"model": MODEL_NAME, "labels": rec.labels}


@app.post("/api/read")
async def read(file: UploadFile = File(...), use_marks: bool = Form(True)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The photo is too large (limit 8 MB).")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "That file could not be read as an image.")

    reading = read_image(image, app.state.recognizer, use_marks=use_marks, gate=GATE)
    h, w = reading.seg.image.shape[:2]
    glyphs = []
    for i, g in enumerate(reading.seg.glyphs if reading.glyphs else []):
        r = reading.glyphs[i]
        glyphs.append({
            "index": i, "bbox": list(g.bbox), "line": g.line, "word": g.word,
            "label": r["label"], "prob": round(r["prob"], 4),
            "top": [[lb, round(p, 4)] for lb, p in r["top"]],
            "from_marks": bool(r["from_marks"]), "crop": png_data_url(g.x),
        })
    return {"model": MODEL_NAME, "image": {"width": w, "height": h}, "glyphs": glyphs,
            "layout": reading.layout, "text": reading.text,
            "rejected": reading.rejected or None, "message": MESSAGES.get(reading.rejected) if reading.rejected else None,
            "stats": {k: (None if v is None else round(float(v), 3)) for k, v in reading.stats.items()}}
