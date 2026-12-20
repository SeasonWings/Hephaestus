"""2D width and centerline measurements for the quantized ribbon fitter."""

from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.special import expit

from . import air, contours, ribbon, vision
from .air import Action
from .paths import _center
from .projection import COL, HZ

RATE = HZ // 4
GRID = (np.arange(128) + 0.5) / 8


def infer(strip, *, air=False):
    """Fuse two lateral orientations. Adjacent chunks share context at both edges."""
    model = vision._session("profile_sky" if air else "profile_ground")
    image = ribbon.features(strip).transpose(1, 0, 2)
    output = np.empty((len(image), 128, 9), "u1")

    def run(data):
        return model.run(None, {"strip": np.ascontiguousarray(data)})[0][0].transpose(1, 2, 0)

    for a in range(0, len(image), 768):
        start, stop = max(0, a - 80), min(len(image), a + 848)
        patch = image[start:stop]
        data = np.pad(patch, ((0, -len(patch) % 16), (0, 0), (0, 0)), mode="edge")
        x = data[None].transpose(0, 3, 1, 2).astype("f") / 128
        direct = run(x)
        mirror = run(x[:, :, :, ::-1])[:, ::-1]
        mirror[:, :, 7:] *= -1
        view = output[a : a + 768]
        y = ((direct + mirror) * 0.5)[a - start : a - start + len(view)]
        # Center, area, boundary, start, end, step; then width, offset, tangent.
        view[:, :, :6] = np.rint(255 * expit(y[:, :, :6]))
        view[:, :, 6] = np.clip(y[:, :, 6] * 30 + 57, 0, 255).round()
        view[:, :, 7] = np.clip(y[:, :, 7] * 96 + 128, 0, 255).round()
        view[:, :, 8] = np.clip(y[:, :, 8] * 80 + 128, 0, 255).round()
    return output


def _observe(net, old):
    a, b = old[0], old[-1]
    if b.time - a.time < 0.06 or any(p.lane < 0 or p.lane + p.width > 16 for p in old):
        return
    first = max(0, int(np.ceil((a.time + 0.008) * RATE - 0.375)))
    end = min(len(net), int(np.ceil((b.time - 0.008) * RATE - 0.375)))
    if end - first < 6:
        return
    t = (np.arange(first, end) + 0.375) / RATE
    prev, base = contours.project(old, t)
    data = net[first:end]
    signal = data[:, :, 0].astype("f") / 255
    widths = data[:, :, 6].astype("f") / 15
    direction = (data[:, :, 8].astype("f") - 128) / 70
    tangent = np.arctan(np.gradient(prev, t) / 25)
    score = (
        signal
        - 0.24 * abs(GRID - prev[:, None]).clip(0, 4)
        - 0.025 * abs(widths - base[:, None]).clip(0, 5)
        - 0.038 * abs(direction - tangent[:, None])
    )
    peaks = np.argmax(score, axis=1)
    ix = np.arange(len(t))
    strength = signal[ix, peaks]
    cols = (peaks[:, None] + np.arange(-1, 2)).clip(0, 127)
    weight = signal[ix[:, None], cols] ** 3
    weight /= np.maximum(weight.sum(1)[:, None], 1e-8)
    location = GRID[cols] + (data[ix[:, None], cols, 7].astype("f") - 128) / 320
    x = np.sum(location * weight, axis=1)
    w = np.sum(widths[ix[:, None], cols] * weight, axis=1)
    good = (strength > 0.43) & (abs(x - prev) < 2.25) & (w > 0.56)
    if good.mean() < 0.58 or good.sum() < 5:
        return
    return t, prev, base, x, w, good, strength


def _segment(net, old, air):
    a, b = old[0], old[-1]
    data = _observe(net, old)
    if data is None:
        return old
    t, px, pw, x, w, good, score = data
    span = np.r_[a.time, t[good], b.time]
    centers = np.interp(t, span, np.r_[_center(a), x[good], _center(b)])
    centers = gaussian_filter1d(centers, 0.41)
    widths = np.interp(t, span, np.r_[a.width, w[good], b.width])
    linear, nominal = contours.project([a, b], t)
    if len(old) == 2 and np.max(abs(x - px)[good]) > 0.55:
        return old
    if b.time - a.time > 1.6 and np.quantile(abs(centers - px), 0.92) > 1.0:
        return old
    # A single brighter band may be the union of multiple ribbons. Keep
    # exact constant widths and avoid replacing a full-width straight edge.
    if air:
        width = nominal
    elif len(old) == 2 and np.max(abs(w - nominal)[good]) > 1.3:
        return old
    elif np.ptp(pw) == 0 or (a.width == b.width and np.quantile(abs(widths - a.width), 0.69) < 0.7):
        width = nominal
    elif (
        np.max(pw) > 6.5 or b.time - a.time > 1.05 or np.ptp(pw) > 4 or np.median(abs(w - pw)[good]) < 0.32
    ):
        width = pw
    elif np.quantile(abs(widths - nominal), 0.78) < 0.44 and np.quantile(abs(pw - nominal), 0.65) < 0.6:
        width = nominal
    else:
        smooth = median_filter(widths, min(7, max(3, len(t) // 8)), mode="nearest")
        width = gaussian_filter1d(smooth, 0.84)
        width = np.where(abs(np.rint(width) - width) < 0.22, np.rint(width), width)
    width = np.minimum(width, 2 * np.minimum(centers, 16 - centers)).clip(1, 16)
    if np.quantile(abs(centers - linear), 0.90) < 0.086:
        centers = linear
    if np.max(abs(centers - linear)) < 0.005 and np.max(abs(width - nominal)) < 0.05:
        proposed = [a, b]
    else:
        proposed = [a, *contours.fit(a, b, t, centers, width), b]

    # Render both sets of integer control points onto the exact same time
    # rows. For the airborne plane only the luminous center is reliable.
    def residual(knots):
        cx, cw = contours.project(knots, t)
        delta = abs(cx - x)
        if not air:
            delta += 0.42 * abs(w - cw)
        return float(np.average(delta[good].clip(max=1.75), weights=score[good]))

    before, after = residual(old), residual(proposed)
    extra = len(proposed) - len(old)
    if after + extra * 0.008 / len(t) > 0.93 * before or before - after < 0.012 or after > 0.32:
        return old
    return proposed


def _solid(strip, p):
    """A clipped center highlight can be featureless on a stacked straight."""
    if len(p.points) < 2:
        return False
    a, b = p.head, p.points[-1]
    if (
        a.stream
        or a.exterior
        or a.width < 3
        or (a.lane, a.width) != (b.lane, b.width)
        or not 0.08 < b.time - a.time < 2.5
        or any(q.kind != "control" for q in p.points[:-1])
    ):
        return False
    if all(q.width > 0.7 * a.width and abs(_center(q) - _center(a)) < 0.75 for q in p.points):
        return False
    i, j = round(a.time * HZ), round(b.time * HZ)
    if i < 0 or j >= len(strip):
        return False
    im = strip[i + 6 : j - 5 : 2, a.lane * COL + 5 : (a.lane + a.width) * COL - 5]
    blue, green, red = np.moveaxis(im.astype("i2"), 2, 0)
    filled = ((blue > 125) & (blue >= red - 16)).mean(1)
    flat = np.ptp((green + 0.15 * blue)[:, 9:-9], axis=1)
    return np.mean(filled > 0.90) > 0.91 and np.median(blue) > 208 and np.mean(flat < 75) > 0.80


def ground(net, paths, strip, scale):
    for p in paths:
        if not p.kind.endswith("slide") or p.no_line or p.head.timeline or p.head.straight_fan:
            continue
        if p.head.recovered_controls is not None:
            continue
        if _solid(strip, p):
            p.points = p.points[-1:]
            continue
        nodes = [p.head, *p.points]
        indices = [i for i, m in enumerate(nodes) if m.kind != "control"]
        result = []
        for i, j in pairwise(indices):
            segment = _segment(net, nodes[i : j + 1], False)
            result.extend(contours.correct(strip, segment, scale=scale)[1:])
        p.points = result


def airborne(net, paths, high, scale):
    for path in paths:
        if not path.air_path or path.air_height != 80 or any(q.height != 80 for q in path.air_path):
            continue
        anchor = path.points[-1] if path.points else path.head
        if anchor.air != "S" or anchor.air_curve or anchor.height_edits or anchor.timeline:
            continue
        nodes = [anchor, *path.air_path]
        indices = [0, *(i for i, q in enumerate(nodes[1:-1], 1) if not q.control), len(nodes) - 1]
        result = []
        for i, j in pairwise(indices):
            old = nodes[i : j + 1]
            new = contours.correct(high, _segment(net, old, True), sky=True, scale=scale)
            if new is old:
                result.extend(old[1:])
            else:
                result.extend(Action(m.time, m.lane, m.width, True) for m in new[1:-1])
                result.append(old[-1])
        path.air_path = result


def air_signal(high, net):
    """Preserve real green strokes while suppressing animated background clutter."""
    heat = np.zeros(high.shape[:2], "u1")
    for i in range(0, len(net), 1200):
        part = net[i : i + 1200, :, 0]
        band = cv2.resize(part, (high.shape[1], 4 * len(part)), interpolation=cv2.INTER_LINEAR)
        start = i * 4
        raw = air._ink(high[start : start + len(band)])
        heat[start : start + len(band)] = np.maximum(0.6 * raw, 70 * (band.astype("f") / 255) ** 1.2)
    return heat
