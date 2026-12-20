"""Fit consecutive AIR-CRUSH actions along a straight trace."""

from dataclasses import dataclass

import cv2
import numpy as np

from .crush import Box
from .projection import COL, HZ


@dataclass(frozen=True)
class Run:
    time: float
    lane: int
    width: int
    end: float
    end_lane: int
    end_width: int
    steps: int  # Number of intervals. The first action is the head.
    height: int = 80
    end_height: int = 80
    timeline: int = 0

    def __post_init__(self):
        Box(self.time, self.lane, self.width, self.height, self.timeline)
        Box(self.end, self.end_lane, self.end_width, self.end_height, self.timeline)
        if not (self.time < self.end and isinstance(self.steps, int) and 3 <= self.steps <= 170):
            raise ValueError("AIR-CRUSH 连续动作的时长或数量无效。")

    def contains(self, box):
        if not self.time - 0.012 <= box.time <= self.end + 0.012:
            return False
        fraction = (box.time - self.time) / (self.end - self.time)
        start = self.lane + self.width * 0.5
        center = start + fraction * (self.end_lane + self.end_width * 0.5 - start)
        return abs(center - box.lane - box.width * 0.5) < 0.65

    def positions(self):
        for n in range(self.steps + 1):
            u = n / self.steps
            yield (
                self.time + u * (self.end - self.time),
                self.lane + u * (self.end_lane - self.lane),
                self.width + u * (self.end_width - self.width),
            )


def _lips(block, offset):
    b, g, r = cv2.split(block)
    mask = cv2.inRange(block, (85, 8, 41), (255, 153, 204))
    for a, c, delta in ((b, r, 30), (r, g, 11), (b, g, 53)):
        cv2.bitwise_and(mask, cv2.compare(cv2.subtract(a, c), delta, cv2.CMP_GT), dst=mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 9), "u1"))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 15), "u1"))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    for (x, y, w, h, area), (_, cy) in zip(stats[1:], centers[1:]):
        if (
            w < 19
            or not 3 <= h <= 14
            or w < 2 * h
            or area < 0.62 * w * h
            or y <= 3
            or y + h + 6 >= len(g)
        ):
            continue
        region = slice(x + 3, x + w - 3)
        if (
            g[y - 4 : y + 2, region].max(0).mean() < 70
            or g[y + h - 2 : y + h + 6, region].max(0).mean() < 70
        ):
            continue
        yield (cy + offset) / HZ, (x + w * 0.5) / COL, w / COL + 0.16


def _axis(high, t0, t1, x0, x1, strict):
    rows = np.arange(round(t0 * HZ) + 6, round(t1 * HZ) - 5)
    if not len(rows) or rows[-1] >= len(high):
        return False
    x = x0 + (x1 - x0) * (rows / HZ - t0) / (t1 - t0)
    ix = np.rint(COL * x - 0.5).astype(int)
    b, g, r = np.moveaxis(high[rows[:, None], ix[:, None] + np.arange(-7, 7)].astype("i2"), 2, 0)
    ink = np.minimum(b, r) - g
    center = ink[:, 5:9].mean(1)
    if not strict:
        return np.mean(center > 12) >= 0.56
    # A few bars spaced farther apart need an independently visible pink line.
    contrast = center - (ink[:, :2].mean(1) + ink[:, -2:].mean(1)) * 0.5
    return np.mean(center > 20) > 0.7 and np.mean(contrast > 18) > 0.6


def _fit(high, head, edges):
    t, x, w = edges.T
    start = head.time
    center = head.lane + head.width * 0.5
    best = 0
    run = None
    for j in range(len(t) - 1, 4, -1):
        dt = t[j] - start
        if dt < 0.19:
            break
        width = round(w[j])
        lane = round(x[j] - width / 2)
        if not 0 <= lane < lane + width <= 16:
            continue
        target = lane + width / 2
        phase = (t - start) / dt
        support = (
            (t <= t[j] + 0.005)
            & (abs(x - center - phase * (target - center)) < 0.35)
            & (abs(w - head.width - phase * (width - head.width)) < 0.6)
        )
        observed = t[support]
        gaps = np.diff(observed)
        clean = gaps[gaps > 0.01]
        if len(observed) < 5 or not len(clean):
            continue
        period = np.median(clean)
        if period > 0.153:
            continue
        n = round(dt / period)
        if not 6 <= n <= 170 or len(observed) < 0.5 * n:
            continue
        period = dt / n
        slots = np.rint((observed - start) / period)
        residual = abs(observed - start - period * slots)
        good = residual < 0.003
        matched = np.unique(slots[good])
        if len(matched) < max(5, 0.48 * n) or good.mean() < 0.7:
            continue
        # Reject a different sustained rate mistaken for every second action.
        jumps = np.diff(np.r_[0, matched])
        split = int(np.sum(jumps == 2))
        doubled = (
            split >= 5
            and len(jumps) >= split + 5
            and np.all(jumps[:split] == 2)
            and np.all(jumps[split:] == 1)
            and matched[-1] == n
        )
        if (
            not doubled
            and split >= 5
            and np.any(np.convolve(np.int32(jumps == 2), np.ones(5), mode="valid") == 5)
        ):
            continue
        score = len(matched) + good.mean() - 0.1 * np.median(residual) * 1000
        if score > best and _axis(high, start, t[j], center, target, False):
            best = score
            if doubled:
                # At a sustained doubling of the rate, the shared boundary
                # belongs to the second block. Never score the same face twice.
                seam = start + 2 * split * period
                index = int(np.argmin(abs(t - seam)))
                mid_width = round(w[index])
                mid_lane = round(x[index] - mid_width / 2)
                if not (0 <= mid_lane < mid_lane + mid_width <= 16):
                    continue
                run = (
                    Run(start, head.lane, head.width, seam - 2 * period, mid_lane, mid_width, split - 1),
                    Run(seam, mid_lane, mid_width, float(t[j]), lane, width, n - 2 * split),
                )
            else:
                run = (Run(start, head.lane, head.width, float(t[j]), lane, width, n),)
    if run:
        return run

    # A long stationary trace can have only a few visible actions.
    candidates = t[
        (abs(x - center) < min(1.3, head.width * 0.17))
        & (w >= head.width * 0.63)
        & (w <= head.width + 0.52)
    ]
    for end in candidates:
        period = end - start
        if not 0.065 < period <= 0.65:
            continue
        slots = np.rint((candidates - start) / period)
        on_grid = abs(candidates - start - slots * period) < 0.004
        occupied = set(slots[on_grid])
        n = 0
        while n + 1 in occupied:
            n += 1
        if n < 3:
            continue
        last = float(candidates[on_grid & (slots == n)][0])
        if _axis(high, start, last, center, center, True):
            return (Run(start, head.lane, head.width, last, head.lane, head.width, n),)


def detect(high, boxes):
    seeds = [b for b in boxes if b.height == 80]
    if not seeds:
        return boxes, ()
    # Process only windows close to a measured head. The margins keep the
    # bevel intact at the 2048-row boundaries.
    found = []
    for i in range(0, len(high), 2048):
        if not any(i / HZ - 5.6 <= b.time < (i + 2048) / HZ for b in seeds):
            continue
        left = max(0, i - 24)
        for row in _lips(high[left : i + 2072], left):
            if i <= row[0] * HZ < i + 2048:
                found.append(row)
    if len(found) < 3:
        return boxes, ()
    data = np.array(sorted(found))
    runs = []
    for head in seeds:
        if any(q.contains(head) for q in runs):
            continue
        i, j = np.searchsorted(data[:, 0], [head.time + 0.012, head.time + 5.6])
        if j - i < 3 or data[i, 0] - head.time > 0.65:
            continue
        fit = _fit(high, head, data[i:j])
        if fit:
            runs.extend(fit)
    remaining = tuple(b for b in boxes if not any(q.contains(b) for q in runs))
    return remaining, tuple(runs)


def trailing_rails(runs, markers):
    """A narrowing CRUSH fan may completely cover its supporting AIR-SLIDEs."""
    for r in runs:
        if r.steps < 15 or r.width <= r.end_width or r.end - r.time < 0.4:
            continue
        if not any(
            q is not r
            and q.steps == r.steps
            and abs(q.time - r.time) < 0.012
            and abs(q.end - r.end) < 0.012
            and q.lane != r.lane
            and q.width == r.width
            and q.end_width == r.end_width
            and q.lane + r.lane + r.width == 16
            and q.end_lane + r.end_lane + r.end_width == 16
            for q in runs
        ):
            continue
        parents = [
            m
            for m in markers
            if abs(m.time - r.time) < 0.012
            and (m.lane, m.width) == (r.lane, r.width)
            and m.air == "UC"
            and not m.air_curve
        ]
        if len(parents) == 1:
            m = parents[0]
            m.air, m.air_height, m.air_confidence = "S", 80, 0.60
            m.air_curve = ((r.end - m.time, r.end_lane, r.end_width, 80, True),)
