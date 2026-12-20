"""Recover narrow color accents that move in lockstep over a larger key."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .decoration import Trace
from .panels import _runs
from .projection import COL, HZ


def _red_chords(high, markers):
    groups = defaultdict(set)
    for m in markers:
        if m.air and not m.exterior:
            groups[round(m.time * HZ)].add(2 * m.lane + m.width)
    for row, group in groups.items():
        if len(group) < 2:
            continue
        hits = []
        for center in sorted(group):
            x = center * COL // 2
            if not 7 <= x < 250:
                continue
            sample = high[row : row + HZ, x - 7 : x + 7]
            if len(sample) < 70:
                continue
            b, g, r = np.moveaxis(sample.astype("i2"), 2, 0)
            red = r - np.maximum(g, b)
            signal = red[:, 5:9].max(1)
            edge = np.maximum(red[:, :2].mean(1), red[:, -2:].mean(1))
            lit = (signal >= 45) & (signal - edge >= 42)
            for i, j in _runs(lit, 10):
                if i <= 20 and j - i >= 53 and lit[i:j].mean() >= 0.86:
                    t, u = row / HZ, float((j + row) / HZ)
                    hits.append(Trace("1", [(t, center, 0), (t + 0.004, center, 80), (u, center, 80)]))
        if len(hits) >= 2:
            yield from hits


def _ridge(signal):
    center = signal[:, 5:-5]
    delta = center - np.maximum(signal[:, :-10], signal[:, 10:])
    return np.pad(np.minimum(center, delta).clip(0, 180), ((0, 0), (5, 5)))


def _groups(image, sky):
    for off in range(0, len(image), 32 * HZ):
        rows = np.arange(off, min(len(image), off + 32 * HZ), 4)
        if len(rows) < 24:
            continue
        b, g, r = np.moveaxis(image[rows].astype("i2"), 2, 0)
        yellow = np.minimum(np.minimum(g, r) - b, r - 70)
        gold = _ridge(yellow)
        col = gold.argmax(1)
        valid = gold[np.arange(len(col)), col] > 40
        if valid.sum() < 20:
            continue
        purple = _ridge(np.minimum(np.minimum(b, r) - g, np.minimum(b, r) - 48))
        red = _ridge(np.minimum(r - np.maximum(g, b), r - 70))
        # Use an offset shared by a whole interval. One source of glare
        # cannot justify a missing parallel trace.
        for first, last, palette in ((-1, 1, "A3B"), (1, 2, "3A1"), (-1, -2, "3A1")):
            steps = np.arange(16, 121, 8)
            i, j = np.nonzero(np.broadcast_to(valid[:, None], (len(col), len(steps))))
            lo = col[i] + steps[j] * first
            hi = col[i] + steps[j] * last
            active = (hi >= 4) & (lo >= 4) & (hi < 252) & (lo < 252)
            i, j, lo, hi = (v[active] for v in (i, j, lo, hi))
            partner = purple if first < 0 < last else red
            left = purple[i[:, None], lo[:, None] + np.arange(-3, 4)].max(1)
            right = partner[i[:, None], hi[:, None] + np.arange(-3, 4)].max(1)
            enough = (left > 22) & (right > 25)
            if not enough.any():
                continue
            mask = np.zeros((len(steps), len(col)), bool)
            mask[j[enough], i[enough]] = True
            for delta, hit in zip(steps, mask):
                if hit.sum() < 18:
                    continue
                for a, stop in _runs(hit, 10):
                    if stop - a < 24 or hit[a:stop].mean() < 0.8:
                        continue
                    now = np.flatnonzero(hit[a:stop]) + a
                    center = col[now]
                    weights = np.maximum(0, yellow[now[:, None], center[:, None] + np.arange(-3, 4)]) ** 1.7
                    cx = (
                        center + 0.5 + (weights * np.arange(-3, 4)).sum(1) / np.maximum(0.1, weights.sum(1))
                    )
                    x = median_filter(np.interp(np.arange(a, stop), now, cx) / COL, 5, mode="nearest")
                    if np.max(abs(np.diff(x))) > 0.9 or (np.ptp(x) < 0.75 and stop - a < 55):
                        continue
                    times = rows[a:stop] / HZ + (0.006 if sky else 0.001)
                    shifts = (-delta, 0, delta) if first < 0 < last else (0, delta * first, delta * last)
                    yield times, x, shifts, palette


def _missing(lines, t, x, h):
    seen = np.zeros(len(t), bool)
    for line in lines:
        if line.points[-1][0] < t[0] or line.points[0][0] > t[-1]:
            continue
        when, columns, height = np.array(line.points).T
        z = np.interp(t, when, height, left=-200, right=-200)
        seen |= (abs(h - z) < 4) & (abs(np.interp(t, when, columns) - x * 2) < 0.78)
    for a, b in _runs(~seen, 4):
        if b - a < 11:
            continue
        coords = np.column_stack([t[a:b] * 12, x[a:b]])
        keep = cv2.approxPolyDP(coords.astype("f"), 0.108, False).reshape(-1, 2)
        if len(keep) < 2:
            continue
        yield [(float(s) / 12, int(np.clip(round(2 * u), 1, 31)), h) for s, u in keep]


def recover(ground, high, markers, existing):
    lines = list(existing)
    lines.extend(_red_chords(high, markers))
    floor = []
    for image, air in ((ground, False), (high, True)):
        for t, x, offsets, colors in _groups(image, air):
            # A sharp ground trace also leaves a smaller, shifted copy
            # on the high projection. Never export both.
            if air and any(t[0] < b + 0.18 and t[-1] > a - 0.18 for a, b in floor):
                continue
            if not air:
                floor.append((t[0], t[-1]))
            for color, dx in zip(colors, offsets):
                for pts in _missing(lines, t, x + dx / COL, 80 if air else 0):
                    lines.append(Trace(color, pts))
    return lines
