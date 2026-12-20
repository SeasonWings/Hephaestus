"""Small CPU vision models and the crops shared with the offline trainer."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.special import expit, softmax

from .projection import COL

MODEL = Path(__file__).parent / "models"
# Densely sample the two bevels and the center of a key, regardless of its width.
CAP_TIMES = np.array(
    [-55, -34, -22, -14, -10, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 10, 14, 22, 30, 40, 55]
)
BORDER = np.array([-12, -7, -4, -2, -1, 0, 1, 2, 3, 5, 7, 10])
INTERIOR = np.linspace(0.01, 0.99, 16, dtype="f")
AIR_TIMES = np.array(
    [-18, -9, -6, -3, 0, 3, 5, 7, 10, 13, 16, 20, 24, 28, 32, 36, 41, 47, 53, 60, 69, 79, 94, 115]
)
AIR_X = np.linspace(-0.56, 1.56, 32, dtype="f")
# UC, DC and the two long families are invariant under reflection.
MIRROR_AIR = (0, 1, 3, 2, 4, 6, 5, 7, 8)


def _sample(strip, xs, ys):
    width = strip.shape[1]
    sampled = strip[ys.clip(0, len(strip) - 1)[:, :, None], xs.clip(0, width - 1)[:, None, :]]
    sampled *= ((xs >= 0) & (xs < width))[:, None, :, None]
    return sampled


def cap_crop(strip, y, x, w, scale):
    width = (w * COL)[:, None]
    xs = (x * COL)[:, None] + np.concatenate(
        (
            np.broadcast_to(BORDER, (len(x), len(BORDER))),
            np.floor(width * INTERIOR).astype(int),
            width - 1 - BORDER[::-1],
        ),
        axis=1,
    )
    ys = y[:, None] + np.rint(CAP_TIMES * scale).astype(int)
    return _sample(strip, xs, ys)


def air_crop(strip, high, y, x, w, scale):
    xs = np.rint((x[:, None] + w[:, None] * AIR_X) * COL - 0.5).astype(int)
    ys = y[:, None] + np.rint(AIR_TIMES * scale).astype(int)
    lo = _sample(strip, xs, ys)
    hi = _sample(high, xs, ys)

    def chroma(image):
        b, g, r = np.moveaxis(image.astype(np.int16), 3, 0)
        return np.maximum(0, g - np.maximum(b, r)), np.maximum(0, np.minimum(b, r) - g)

    color = np.stack((*chroma(lo), *chroma(hi), hi.max(3)), axis=-1).astype(np.uint8)
    return np.concatenate((lo, color), axis=-1)


@lru_cache(maxsize=5)
def _session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(MODEL / (name + ".onnx")), sess_options=options, providers=["CPUExecutionProvider"]
    )


def predict(name, images):
    """Average mirrored evidence. Multiple ground types may share the same visible key."""
    session = _session(name)

    def forward(batch):
        data = np.ascontiguousarray(batch.transpose(0, 3, 1, 2), dtype="f") / 255
        return session.run(None, {"image": data})[0]

    logits = []
    for start in range(0, len(images), 256):
        batch = images[start : start + 256]
        reverse = forward(batch[:, :, ::-1])
        if name == "arrows":
            reverse = reverse[:, MIRROR_AIR]
        logits.append((forward(batch) + reverse) * 0.5)
    scores = np.concatenate(logits)
    return expit(scores) if name == "caps" else softmax(scores, axis=1)
