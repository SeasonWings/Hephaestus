"""Multi-frame measurements on the calibrated 720p camera, before strip averaging."""

from typing import NamedTuple

import cv2
import numpy as np

from .crush import faces, translucent_faces
from .projection import Field

# A 4-by-3 sensor sample has its center at (129.5, 120) in the camera ROI.
# Green is positive, magenta negative. Do not retain the source video frames.
ROWS, COLUMNS = 192, 256
LANES = np.arange(0.5, 15.501, 0.25, dtype="f")
LEVELS = np.arange(1.0, 11.01, 0.25, dtype="f")
# Perspective calibrated on moving bars at different heights. The offsets refer
# to the center of the pink face, which is slightly ahead of the judged cap.
LIFT = 51.45
DEPTH = 0.0126
LIP = 0.019

# Only the seconds with evidence outside the 16 lanes need a wider review image.
PREVIEW_HZ = 200
PREVIEW_WIDTH = 48 * 6


class Views(NamedTuple):
    field: Field
    times: np.ndarray
    signal: np.ndarray
    boxes: np.ndarray
    digits: np.ndarray | None = None
    wide: dict[int, np.ndarray] | None = None

    def save(self, path):
        with path.open("wb") as handle:
            extra = {} if self.digits is None else {"digits": self.digits}
            if self.wide:
                extra.update({f"wide_{start}": image for start, image in self.wide.items()})
            np.savez_compressed(handle, t=self.times, im=self.signal, raw=self.boxes, **extra)

    @classmethod
    def load(cls, path, field):
        with np.load(path, allow_pickle=False) as data:
            times, signal, boxes = data["t"], data["im"], data["raw"]
            digits = data.get("digits")
            wide = {}
            for key in data.files:
                if key.startswith("wide_"):
                    pair = data[key]
                    if (
                        not key[5:].isdecimal()
                        or pair.ndim != 4
                        or pair.shape[0] != 2
                        or not 0 < pair.shape[1] <= 90 * PREVIEW_HZ
                        or pair.shape[2:] != (PREVIEW_WIDTH, 3)
                        or pair.dtype != np.uint8
                    ):
                        raise ValueError("越界俯视图缓存无效，请重新分析原视频。")
                    wide[int(key[5:])] = pair
        if (
            times.ndim != 1
            or not len(times)
            or signal.shape != (len(times), ROWS, COLUMNS)
            or signal.dtype != np.int8
            or boxes.ndim != 2
            or boxes.shape[1] != 6
            or not np.isfinite(times).all()
            or not np.isfinite(boxes).all()
            or (np.diff(times) <= 0).any()
            or (digits is not None and (digits.shape != (len(times), 11, 32) or digits.dtype != np.uint8))
        ):
            raise ValueError("空中轨迹缓存无效，请重新分析原视频。")
        return cls(field, times, signal, boxes, digits, wide or None)


def _boxes(image):
    """Centroids and extents of visible pink horizontal lips, in camera pixels."""
    b, g, r = cv2.split(image[118:690:2, 166:1114:2])
    pink = cv2.min(b, r)
    mask = ((pink > 155) & (cv2.subtract(pink, g) > 64)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 6), np.uint8))
    _, _, boxes, centers = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, area = boxes[1:].T
    ok = (w >= 6) & (h <= 14) & (area >= 1.55 * w) & (area >= w * h * 0.52)
    return np.column_stack(
        (x[ok] * 2 + 165, y[ok] * 2 + 117, w[ok] * 2, h[ok] * 2, centers[1:][ok, 1] * 2 + 118)
    )


def _signal(image):
    small = cv2.resize(image[119:695, 128:1152], (COLUMNS, ROWS), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(small)
    green = cv2.subtract(g, cv2.max(b, r))
    pink = cv2.min(b, r)
    magenta = cv2.min(cv2.subtract(pink, g), cv2.subtract(pink, 75))
    green = cv2.min(green, cv2.subtract(g, 36))
    green = cv2.threshold(green, 14, 124, cv2.THRESH_TOZERO)[1]
    magenta = cv2.threshold(magenta, 12, 124, cv2.THRESH_TOZERO)[1]
    return cv2.subtract(green, magenta, dtype=cv2.CV_16S).clip(-127, 127).astype("i1")


class CameraSamples:
    """Collect at most about 30 separate views per second during ordinary decoding."""

    def __init__(self, field, duration, *, collect_crush=False, shoulders=None):
        self.field = field
        self.collect_crush = collect_crush
        self.shoulders = shoulders
        self.times = []
        self.boxes = []
        self.crush_faces = []
        self.stack_faces = []
        self.translucent_faces = []
        self.signal = np.empty((int(np.ceil(duration * 34)) + 2, ROWS, COLUMNS), np.int8)
        self.digits = np.empty((len(self.signal), 11, 32), np.uint8)

    def add(self, t, image):
        if self.times and t - self.times[-1] < 0.0295:
            return
        if len(self.times) >= len(self.signal):
            return
        if self.shoulders is not None:
            self.shoulders.add(t, image)
        self.signal[len(self.times)] = _signal(image)
        self.digits[len(self.times)] = cv2.cvtColor(image[8:19, 841:873], cv2.COLOR_BGR2GRAY)
        self.times.append(t)
        if self.collect_crush:
            before = len(self.crush_faces) + len(self.stack_faces)
            self.crush_faces.extend(faces(t, image, self.stack_faces))
            if len(self.crush_faces) + len(self.stack_faces) > before:
                self.translucent_faces.extend(translucent_faces(t, image))
        boxes = _boxes(image)
        if len(boxes):
            self.boxes.append(np.column_stack((np.full(len(boxes), t), boxes)))

    def finish(self):
        if not self.times:
            return None
        boxes = np.vstack(self.boxes) if self.boxes else np.empty((0, 6))
        return Views(
            self.field,
            np.array(self.times),
            self.signal[: len(self.times)],
            boxes,
            self.digits[: len(self.times)],
        )


def project(views, T, X, Z, step=16):
    """Project a set of (time, center lane, displayed height) triples into earlier frames."""
    g, times = views.field, views.times
    T, X, Z = (np.array(a, dtype="f").reshape(-1, 1) for a in (T, X, Z))
    i = np.searchsorted(times, T - 0.004) - np.arange(1, step + 1)
    available = i >= 0
    i = i.clip(0, len(times) - 1)
    q = (T - times[i]) / g.seconds
    Z = Z - 1
    v = g.base / g.slope
    D = g.judge_y + v
    p = np.maximum(0.70, 1 + q - DEPTH * Z + LIP)
    y = (D - LIFT * Z) / p - v
    pitch = g.slope * D / p
    x = g.cx + 1.0 + pitch * (X - 8)
    ok = available & (y > 123) & (y < 679) & (q > 0) & (q < 2.42)
    return i, x, y, pitch, ok


def sample(views, idx, x, y):
    px = np.rint((x - 129.5) / 4).astype(int)
    py = np.rint((y - 120) / 3).astype(int)
    return views.signal[idx, py.clip(0, ROWS - 1), px.clip(0, COLUMNS - 1)] * (
        (px >= 0) & (px < COLUMNS) & (py >= 0) & (py < ROWS)
    )


def stem_features(views, T, X):
    # compute angular consensus on the half lane at each potential attachment
    lag = np.array([-0.033, -0.015, -0.004, 0.005, 0.015, 0.032, 0.052, 0.079, 0.103, 0.14])
    goal = T[:, None] + lag[None, :]
    ii, x, y, p, ok = project(
        views,
        np.repeat(goal.ravel(), len(LEVELS)),
        np.repeat(X, len(lag) * len(LEVELS)),
        np.tile(LEVELS, goal.size),
    )
    val = sample(
        views, ii[:, :, None], x[:, :, None] + p[:, :, None] * np.array([-0.09, 0, 0.09]), y[:, :, None]
    )
    val = np.minimum(1.0, np.maximum(0, val.max(2)) / 100.0)
    gscore = (val * ok).sum(1) / np.maximum(3, ok.sum(1))
    return gscore.reshape(len(T), len(lag), len(LEVELS)).astype("f")


def volume(views, times):
    # Multi-view consistency for a grid of lateral positions and heights.
    g, tms, im = views[:3]
    times = np.asarray(times, dtype="f")
    ii = np.searchsorted(tms, times[:, None] - 0.004) - np.arange(1, 17)
    available = ii >= 0
    ii = ii.clip(0, len(tms) - 1)
    q = (times[:, None] - tms[ii]) / g.seconds
    delta = LEVELS - 1.0
    v = g.base / g.slope
    D = g.judge_y + v
    # The luminous rail and the face of an action bar sit on different
    # surfaces. Use the rail calibration here, not the pink lip's center.
    den = 1 + 0.996 * q[:, :, None] - 0.014 * delta + 0.016
    den = np.maximum(0.78, den)
    pitch = (g.slope * D / den).astype("f")
    yy = (D - 49.16 * delta) / den - v
    xx = g.cx + 0.5 + pitch[:, :, :, None] * (LANES - 8)
    py = np.rint((yy - 120) / 3).astype(np.int32)
    px = np.rint((xx - 129.5) / 4).astype(np.int32)
    good = (available & (q >= 0) & (q < 2.35))[:, :, None] & (py >= 0) & (py < ROWS)
    color = im[ii[:, :, None, None], py.clip(0, ROWS - 1)[:, :, :, None], px.clip(0, COLUMNS - 1)]
    val = np.maximum(0, color).astype("f")
    value = np.minimum(1.0, val / 100.0)
    scale = np.maximum(3.0, good.sum(1))
    return ((value * good[:, :, :, None]).sum(1) / scale[:, :, None]).astype("f")
