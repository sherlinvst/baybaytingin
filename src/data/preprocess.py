import cv2
import numpy as np

from src import config


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if img.ndim == 3 and img.shape[2] == 4:  # transparent -> white
        alpha = img[:, :, 3:4] / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def binarize(gray):
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127: 
        bw = 255 - bw
    return bw


def pad_to_square(img, pad_value=0):
    h, w = img.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                              cv2.BORDER_CONSTANT, value=pad_value)


def preprocess_image(gray, size=config.IMG_SIZE):
    bw = pad_to_square(binarize(gray))
    bw = cv2.resize(bw, (size, size), interpolation=cv2.INTER_AREA)
    bw = np.where(bw >= 128, 255, 0).astype("uint8")   
    return (bw.astype("float32") / 255.0)[..., np.newaxis]