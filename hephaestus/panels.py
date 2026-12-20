"""Symmetric colored lines on the two side walls of the field."""

import av
import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

from .decoration import LEVEL_SCALE, RATE, ROWS, TOP, Trace, _color, _uncovered
from .media import picture


def _runs(mask, gap):
    connected = cv2.morphologyEx(mask[None].astype("u1"), cv2.MORPH_CLOSE, np.ones((1, gap), "u1"))[0]
    return np.flatnonzero(np.diff(np.r_[0, connected, 0])).reshape(-1, 2)


def _panels(plane):
    """A dark rung has two light bevels. Use the less occluded of the two side views."""
    levels = np.arange(3, 12)
    rows = TOP - (levels - 1) * LEVEL_SCALE
    contrast, accent = [], []
    for offset in (0, ROWS):
        c = plane[offset + rows, :, :3].astype("f")
        left = plane[offset + rows - 1, :, :3].astype("f")
        right = plane[offset + rows + 1, :, :3].astype("f")
        grad = (0.5 * left + 0.5 * right - c).mean(2)
        value = c.mean(2)
        dark = (grad > 8) & (np.ptp(c, axis=2) < 24) & (value >= 26) & (value < 136)
        contrast.append(uniform_filter1d(dark.astype("f"), 38, axis=1))
        b, g, r = np.moveaxis(plane[offset + rows - LEVEL_SCALE // 2, :, :3].astype("i2"), 2, 0)
        accent.append(uniform_filter1d((r - np.maximum(b, g) > 41).astype("f"), 19, axis=1))
    wall = np.maximum(*contrast)
    red = np.maximum(*accent)
    # The character panel can hide several upper levels. Only extend a grid
    # where the interleaved half-levels have independent color support.
    for a, b in _runs((wall > 0.55).sum(0) >= 3, 72):
        if b - a < RATE or np.max((red[:, a:b] > 0.6).sum(0)) < 3:
            continue
        stop = min(plane.shape[1], b + 72)
        for i, level in enumerate(levels):
            for l, r in _runs(wall[i, a:stop] > 0.52, 95):
                if r - l >= 80:
                    yield (a + l) / RATE, (a + r) / RATE, int(level), int(level), "D"
            for l, r in _runs(red[i, a:stop] > 0.51, 22):
                if r - l >= 70:
                    yield (a + l) / RATE, (a + r) / RATE, level + 0.5, level + 0.5, "1"


def _vanishing_lines(plane):
    """Intersect regular-height red strokes at a jointly measured floor time."""
    responses = []
    for offset in (0, ROWS):
        b, g, r = np.moveaxis(plane[offset : offset + ROWS, ::3, :3].astype("i2"), 2, 0)
        red = r - np.maximum(b, g)
        responses.append((red - 0.5 * np.median(red, axis=1, keepdims=True)).astype("f"))
    signal = np.maximum(*responses)
    for a, b in _runs(signal[:TOP].max(0) > 62, 18):
        if b - a < 120 or a < 65:
            continue
        raw = signal[:TOP, a:b]
        if np.quantile((raw > 48).sum(0), 0.7) < 7 or raw[:60].max() < 70 or raw[154:].max() < 60:
            continue
        times = np.arange(a, b, 5)
        heights = np.arange(4, 19)
        rows = TOP - LEVEL_SCALE * heights[:, None] * (b - times) / (b - a)
        visible = (rows >= 10) & (rows <= 128)
        ix = rows.round().astype(int).clip(4, ROWS - 5)
        color = signal[ix, times]
        edge = color - 0.35 * (signal[ix - 4, times] + signal[ix + 4, times])
        fit = np.minimum(1, color.clip(0) / 85) * np.clip((edge + 4) / 28, 0, 1)
        evidence = (fit * visible).sum(1) / np.maximum(min((b - a) / 30, 22), visible.sum(1))
        selected = heights[evidence > 0.75]
        if len(selected) >= 3 and np.all(np.diff(selected) == 1):
            for h in selected:
                yield max(0, a - 1) / 100, (b - 1) / 100, int(h) + 1, 1, "1"


def enhance(plane, traces):
    bands = [*_panels(plane), *_vanishing_lines(plane)]
    if not bands:
        return traces
    keep = []
    for line in traces:
        t, x, h = line.points[0]
        u = line.points[-1][0]
        if x in (1, 31) and all(p[1] == x for p in line.points):
            # Replace only covered fragments of the same color, on the same wall.
            middle = (t + u) * 0.5
            if any(
                color == line.color
                and a - 0.06 < middle < b + 0.06
                and min(low, high) - 0.45 <= 1 + h / 20 <= max(low, high) + 0.45
                for a, b, low, high, color in bands
            ):
                continue
        keep.append(line)
    for a, b, low, high, color in bands:
        for x in (1, 31):
            keep.append(
                Trace(color, [(float(a), x, round(20 * (low - 1))), (float(b), x, round(20 * (high - 1)))])
            )
    return sorted(keep, key=lambda q: q.points[0][0])


def _rise_speed(field, t, stamps, ims, ys, centers):
    """Check a rapid group of rising gray lines against raw image contrast."""
    y = ys[None, None, :] + field.base / field.slope
    depth = field.judge_y + field.base / field.slope
    rates = np.arange(18, 410, 3, dtype="f")
    den = 1 + (t - stamps[None, :, None]) / field.seconds
    z = (depth - y * den) / (49.3 + y * (1 / (rates[:, None, None] * field.seconds) - 0.0077))
    pitch = (y * field.slope * depth / np.maximum(40, depth - 49.3 * z))[..., None]
    x = field.cx + pitch * (centers - 8)
    rows = ys[None, None, :, None]
    ok = (x >= 9) & (x < 1271) & ~((x < 389) & (rows < 339)) & ~((x < 183) & (rows > 415))
    ok &= (z[..., None] > 1.2) & (z[..., None] < 10)

    def sample(dx):
        col = np.rint(x + pitch * dx).astype("i4").clip(0, 1279)
        return ims[np.arange(len(ims))[None, :, None, None], np.arange(len(ys))[None, None, :, None], col]

    crest = (sample(0) + np.maximum(sample(-0.07), sample(0.07))) * 0.5
    contrast = np.abs(crest - 0.5 * (sample(-0.24) + sample(0.24))).clip(0, 68)
    quality = np.sum(contrast * ok, (1, 2, 3)) / np.maximum(50, ok.sum((1, 2, 3)))
    i = quality.argmax()
    if quality[i] >= 37 and quality[i] > np.median(quality) * 1.28:
        return float(quality[i]), float(rates[i]), t


def _speed(file, source, field, t, centers):
    stamps, ims = [], []
    ys = np.arange(140, 629, 20)
    with av.open(str(file)) as stream:
        stream.streams.video[0].cctx.thread_count = 2
        stream.seek(round((source.origin + max(0, t - 0.48)) * av.time_base))
        for frame in stream.decode(video=0):
            stamp = frame.time - source.origin
            if stamp > t + 0.16:
                break
            if stamp > t - 0.42 and (not stamps or stamp - stamps[-1] > 0.025):
                stamps.append(stamp)
                ims.append(picture(frame)[ys].astype("f").mean(2))
    if len(stamps) >= 6:
        frames = np.stack(ims)
        times = np.array(stamps)
        candidates = (
            _rise_speed(field, t + delta / RATE, times, frames, ys, centers) for delta in (-2, -1, 0, 1)
        )
        return max((q for q in candidates if q is not None), default=None)


def floor_lines(file, source, field, strip, traces):
    """Recover groups of narrow center stripes, even on a dark track."""
    cols = np.arange(8, 256, 16)
    data = strip[::2]
    mid = (data[:, cols].astype("i2") + data[:, cols - 1]) * 0.5
    edge = np.maximum(data[:, cols - 4], data[:, cols + 3])
    high = mid.max(2)
    saturation = np.ptp(mid, axis=2)
    sharp = high - edge.max(2)
    dark = (high >= 24) & (high < 91) & (saturation < 10) & (sharp > 20)
    vivid = ((saturation > 51) & (high > 90) & (sharp > 49)) | (
        (mid.min(2) > 112) & (saturation < 32) & (sharp > 62)
    )
    extra = []
    for signal, minimum in ((vivid, 3), (dark, 6)):
        stable = uniform_filter1d(signal.astype("f"), 17, axis=0) > 0.70
        parts = _runs(stable.sum(1) >= minimum, 10)
        for start, stop in parts:
            if stop - start < 40:
                continue
            for i in range(16):
                for a, b in _runs(stable[start:stop, i], 10):
                    if b - a < 40:
                        continue
                    t, u = (start + a) / RATE, (start + b) / RATE
                    value = np.median(mid[start + a : start + b, i], axis=0).astype("u1")
                    hsv = cv2.cvtColor(value[None, None, :], cv2.COLOR_BGR2HSV)[0, 0]
                    color = "D" if signal is dark else _color(*map(int, hsv))
                    if color in ("6", "7", "8", "9", "0", "B"):
                        continue
                    extra.append(Trace(color, [(float(t), 2 * i + 1, 0), (float(u), 2 * i + 1, 0)]))
            if signal is dark and 0.16 < (stop - start) / RATE < 1.3:
                xs = np.flatnonzero(stable[max(start, stop - 22) : stop].mean(0) > 0.70) + 0.5
                if len(xs) < 8:
                    continue
                when = float(stop / RATE)
                result = _speed(file, source, field, when, xs)
                if result is not None:
                    _, speed, when = result
                    for x in xs:
                        # Above the horizon the continuation is no longer observable.
                        extra.append(
                            Trace("D", [(when, round(2 * x), 0), (when + 15 / speed, round(2 * x), 300)])
                        )
    # Subtract already recovered floor coverage before appending new strokes.
    level = [tr for tr in extra if tr.points[-1][2] == 0]
    return [*_uncovered(traces, level), *(tr for tr in extra if tr.points[-1][2] != 0)]
