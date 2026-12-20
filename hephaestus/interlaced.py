"""Disentangle colored ALD strands intertwined with a wide AIR chord."""

from collections import defaultdict

import av
import cv2
import numpy as np
from scipy.ndimage import median_filter

from . import media
from .decoration import PALETTE, Trace
from .projection import COL, HZ


def _color(v):
    if np.ptp(v) < 32:
        return "C"
    if min(v[1:]) > v.max() * 0.82 and v[0] < 0.32 * v.max():
        return "3"
    letters = "0123456789AB"
    values = np.array([list(bytes.fromhex(PALETTE[c][1:]))[::-1] for c in letters], "f")
    values -= values.min(1)[:, None]
    values /= values.max(1)[:, None]
    sample = (v - v.min()) / np.ptp(v)
    return letters[np.argmin(((sample - values) ** 2).sum(1))]


def _rays(image, start, end, roots, slope):
    u = np.linspace(0.025, 0.974, 641)
    rows = np.rint((start + (end - start) * u) * HZ).astype(int)
    x = np.rint((roots + slope * u[:, None] + 16) * COL - 0.5).astype(int)
    if x.min() < 4 or x.max() >= image.shape[1] - 4 or rows[0] < 0 or rows[-1] >= len(image):
        return
    values = image[rows[:, None], x].astype("f")
    mid = values.max(2)
    left = image[rows[:, None], x - 4].max(2).astype("f")
    right = image[rows[:, None], x + 4].max(2).astype("f")
    edge = mid - (left + right) / 2
    score = np.median(edge[(u > 0.6) & (u < 0.91)], axis=0)
    # The shoulder traces appear between the thicker luminous green
    # rails. Their slopes differ slightly even when they start together.
    if np.min(score) < 32 or np.mean(score) < 65:
        return
    tones = np.median(values[(u > 0.54) & (u < 0.87)], 0)
    colors = [_color(v) for v in tones]
    if len(set(colors)) < 3 or np.median(mid[u < 0.15]) > 95:
        return
    visible = (np.median(edge, axis=1) > 40) & (np.median(mid, axis=1) > 123)
    pos = np.flatnonzero((u > 0.15) & (u < 0.70) & visible)
    if not len(pos):
        return
    return float(score.mean()), float(u[pos[0]]), colors


def _depth(file, source, field, t0, t1, x0):
    times = t0 + np.arange(round((t1 - t0) * 100)) / 100
    z = np.arange(0, 11.801, 0.1, dtype="f")
    scores = np.zeros((len(times), len(z)), "f")
    norm = np.zeros_like(scores)
    horizon = field.base / field.slope
    D = field.judge_y + horizon
    with av.open(str(file)) as cap:
        cap.streams.video[0].cctx.thread_count = 3
        cap.seek(round((source.origin + max(0, t0 - 0.48)) * av.time_base))
        for frame in cap.decode(video=0):
            tm = frame.time - source.origin
            if tm > t1:
                break
            if tm < t0 - 0.48:
                continue
            begin, end = np.searchsorted(times, [tm + 0.003, tm + 0.44])
            if begin == end:
                continue
            u = ((times[begin:end] - tm) / field.seconds).astype("f")[:, None]
            den = 1 + u - 0.0077 * z
            pitch = field.slope * D / den
            y = (D - 49.3 * z) / den - horizon
            px = field.cx + pitch[:, :, None] * (x0 - 8)
            valid = (px > 8) & (px < 1272) & (y[:, :, None] > 129) & (y[:, :, None] < 663)
            valid &= ~((px < 315) & (y[:, :, None] < 340))
            yy = np.broadcast_to(y[:, :, None], px.shape).reshape(len(y), -1)
            im = media.picture(frame)

            def at(x, frame_image=im, rows=yy):
                p = cv2.remap(frame_image, x.reshape(len(x), -1), rows, cv2.INTER_LINEAR)
                return p.max(2).reshape(x.shape).astype("f")

            val = at(px)
            contrast = val - 0.5 * (at(px + 0.27 * pitch[:, :, None]) + at(px - 0.27 * pitch[:, :, None]))
            s = np.clip((val - 55) / 115, 0, 1) * np.clip((contrast - 8) / 95, 0, 1)
            scores[begin:end] += (s * valid).sum(-1)
            norm[begin:end] += valid.sum(-1)
    return times, z, scores / np.maximum(12, norm)


def _profile(file, source, field, t, cols):
    # At a fixed lane, perspective determines the height of the observed
    # crest. Vote jointly across all colors to reject unrelated flashes.
    stop = min(t + 6.0, source.duration)
    if stop - t < 0.6:
        return []
    ts, z, score = _depth(file, source, field, t, stop, np.asarray(cols, "f"))
    visible = score.max(1) > 0.245
    strong = np.flatnonzero((ts > t + 0.20) & visible)
    if len(strong) < 20:
        return []
    last = next((j for j in strong if not visible[j + 1 : j + 10].any()), strong[-1])
    ok = (ts > t + 0.018) & (ts <= ts[last]) & visible
    times = ts[ok]
    levels = z[score[ok].argmax(1)]
    if len(times) < 8 or times[0] - t > 0.18 or np.median(levels) > 2.5:
        return []
    levels[levels < 0.18] = 0
    levels = median_filter(levels, 5, mode="nearest")
    points = np.c_[(times - t) * 4, levels].astype("f")
    knots = cv2.approxPolyDP(points, 0.08, False).reshape(-1, 2)
    return [(t + float(u) / 4, round(float(height) * 20)) for u, height in knots]


def parallel(file, source, field, image, origin, markers):
    groups = defaultdict(list)
    for m in markers:
        if m.air != "S" or len(m.air_curve) != 3:
            continue
        _, first, last = m.air_curve
        if (
            first[3] == last[3] == 80
            and first[2] == last[2] == 1
            and last[4]
            and first[1] < 8
            and last[1] > 16
            and last[0] > 0.50
        ):
            groups[m.time, last[0], last[1] - first[1]].append(first[1])
    for (t, duration, distance), lanes in groups.items():
        if len(lanes) < 3 or not np.all(np.diff(sorted(lanes)) == 1):
            continue
        left = np.arange(min(lanes), max(lanes) + 2)
        options = []
        for d in range(distance - 3, distance + 3):
            if d <= 0:
                continue
            rising = _rays(image, t, t + duration, left, d)
            falling = _rays(image, t, t + duration, 16 - left, -d)
            if not rising or not falling or abs(rising[1] - falling[1]) > 0.045:
                continue
            options.append((rising[0] + falling[0], d, rising, falling))
        if not options:
            continue
        _, d, first, second = max(options, key=lambda q: q[0])
        shift = round(0.5 * (first[1] + second[1]) * d)
        if not 0 < shift < d:
            continue
        start = t + origin
        end = start + duration
        corner = start + duration * shift / d
        follow = _profile(file, source, field, end, np.r_[left + d, 16 - left - d])
        for sign, colors in [(1, first[2]), (-1, second[2])]:
            for x, hue in zip(left, colors):
                a = int(x if sign > 0 else 16 - x)
                b = a + sign * shift
                c = a + sign * d
                yield Trace("D", [(start, 2 * a, 80), (corner, 2 * b, 80)])
                yield Trace(
                    hue, [(corner, 2 * b, 80), (end, 2 * c, 80), *((u, 2 * c, z) for u, z in follow)]
                )


def _reflection(trace, markers, field):
    """Check that a green side-plane detection is an actual 3D feature.

    At identical screen coordinates, two possible lateral planes imply
    a fixed ratio of camera depths. A rising strip can be a horizontal
    green rail leaving the playfield.
    """
    if trace.color not in ("4", "5") or trace.points[-1][0] - trace.points[0][0] < 0.48:
        return False
    t, x, h = np.asarray(trace.points).T
    if np.ptp(x) or x[0] not in (1, 31):
        return False
    span = np.linspace(t[0], t[-1], 45)
    observed = np.interp(span, t, h) * 0.05
    horizon = (field.judge_y + field.base / field.slope) / 49.3
    for m in markers:
        if (
            m.air != "S"
            or not m.exterior
            or not m.air_curve
            or m.time > t[0] + 0.17
            or m.time + m.air_curve[-1][0] < t[-1] - 0.16
        ):
            continue
        initial = m.air_height if m.air_height is not None else 80
        knots = np.array([(0, m.lane, m.width, initial, False), *m.air_curve])
        centers = knots[:, 1] + knots[:, 2] / 2
        if np.ptp(centers) < 0.8:
            continue
        projected = np.interp(span - m.time, knots[:, 0], centers)
        heights = np.interp(span - m.time, knots[:, 0], knots[:, 3]) / 20
        if np.any((x[0] / 2 - 8) * (projected - 8) <= 0):
            continue
        alternate = horizon - (horizon - heights) * (x[0] / 2 - 8) / (projected - 8)
        if np.mean(abs(alternate - observed) < 0.42) > 0.76:
            return True
    return False


def merge(traces, extra, markers, field):
    periods = [(q.points[0][0], q.points[-1][0]) for q in extra]
    kept = []
    for tr in traces:
        start = tr.points[0][0]
        if _reflection(tr, markers, field):
            continue
        if (
            all(point[1] == tr.points[0][1] for point in tr.points)
            and tr.points[0][1] in (1, 31)
            and any(a <= start < b for a, b in periods)
        ):
            continue
        kept.append(tr)
    return tuple(kept + extra)
