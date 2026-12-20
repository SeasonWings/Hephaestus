"""Recover paired ground lines and alternating overhead motion on a long gold HOLD."""

from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy.ndimage import median_filter

from . import ribbon, volume
from .edges import Marker
from .paths import fixed_groups
from .projection import COL, HZ


def _groups(ms, bs):
    caps = [
        b
        for b in bs
        if b.confidence > 0.85
        and b.lane * 2 + b.width == 16
        and abs(b.level - 5) < 0.12
        and b.width <= 6
        and not b.width % 2
    ]
    pairs = defaultdict(list)
    for row in fixed_groups(ms).values():
        if len(row) != 2:
            continue
        a, b = row
        if b.time - a.time > 2 and a.width >= 4 and b.width <= 4 and b.lane in (0, 16 - b.width):
            pairs[a.time, b.time].append(row)
    for (t, u), rows in pairs.items():
        if len(rows) != 2:
            continue
        rows.sort(key=lambda row: row[1].lane)
        if rows[0][1].lane or not rows[1][1].lane or rows[0][1].width != rows[1][1].width:
            continue
        tails = [
            m
            for m in ms
            if m.kind == "h_end"
            and m.width == 16
            and u < m.time < u + 2.1
            and not m.exterior
            and not m.timeline
            and not m.air
        ]
        if len(tails) != 1:
            continue
        bars = [b for b in caps if t + 1.45 < b.time < u - 0.15]
        if len(bars) != 1:
            continue
        if any(m for m in ms if t <= m.time < bars[0].time and m not in (rows[0][0], rows[1][0])):
            continue
        yield rows, bars[0], tails[0]


def _ridge(f, t, end):
    yi = round(t * HZ)
    data = f[yi : round(end * HZ)]
    score = ribbon._ridge_response(data)
    side = np.minimum(score[:, :128], score[:, :127:-1])
    side = side.astype("f")
    i = side.argmax(1)
    region = np.arange(128)
    true = np.where((abs(region - i[:, None]) <= 4) & (side > 13), side, 0)
    x = (true @ (region + 0.5)) / np.maximum(1, true.sum(1)) / COL
    return np.arange(len(x)) / HZ, x, side.max(1)


def _paint(f, t, bar, tail, step):
    u, x, strength = _ridge(f, t, tail.time)
    change = bar - t
    dt = tail.time - t
    rising = (u > 0.11) & (u < change * 0.24) & (strength > 12) & (x > 1)
    mid = (u > change * 0.32) & (u < change * 0.74) & (strength > 30)
    if rising.sum() < 40 or mid.sum() < 40:
        return
    edge = round(np.quantile(x[rising], 0.09))
    slope, zero = np.polyfit(u[mid], x[mid], 1)
    if slope < 0.21 or not 2 <= edge <= 6:
        return
    if (
        np.mean(abs(x[mid] - (u[mid] * slope + zero)) < 0.18) < 0.9
        or abs(zero + slope * change - 8) > 0.24
    ):
        return

    def snap(phase):
        return round(float(phase) / step) * step

    release = 2 * snap((edge - zero) / slope / 2)
    anchor = rising & (u < release)
    if not 0.18 < release < change * 0.42 or anchor.sum() < 28:
        return
    envelope = median_filter(x[anchor], 5)
    time = u[anchor]
    left = []
    for pos in range(7, edge - 1, -1):
        if pos > np.max(envelope) + 0.4:
            continue
        if pos == edge:
            hits = time[envelope < edge + 0.06]
            if len(hits) < 4:
                return
            at = snap(np.median(hits[:7]))
        else:
            near = abs(envelope - pos) < 0.44
            if near.sum() < 5:
                continue
            speed, offset = np.polyfit(envelope[near], time[near], 1)
            at = snap(speed * pos + offset)
        left.append((at, 0, 2 * pos))
    if len(left) < 2:
        return
    while left[0][2] < 14:
        at, _, size = left[0]
        left.insert(0, (snap(at * 0.42), 0, size + 2))
    reach = round((8 - edge) / 2) * 2
    left.extend([(release, 0, 2 * edge), (change, 8 - reach // 2, reach)])
    falling = (u > change) & (u < dt - 0.015) & (strength > 35)
    if falling.sum() < 30:
        return
    q = median_filter(x[falling], 5)
    ti = u[falling]
    px = reach / 2
    last = tail.width / 2
    line = np.minimum.accumulate(q)
    knots = [*np.arange(7, px, -1), *np.arange(px, last - 0.01, -0.5)]
    for pos in knots:
        if pos > max(q) + 0.25:
            continue
        if pos == last:
            ids = np.flatnonzero(q < last + 0.04)
            if not len(ids):
                continue
            at = snap(ti[ids[0]])
        else:
            at = snap(np.interp(pos, line[::-1], ti[::-1]))
        width = min(reach, round(pos * 2))
        if at < dt - 0.006 and at - left[-1][0] > 0.008:
            left.append((at, round(pos - width / 2), width))
    if any(t0 + 0.006 >= t1 for t0, t1 in pairwise([0, *[k[0] for k in left], dt])):
        return

    return tuple(left)


def _zigzag(v, t, u, step, width):
    # Score the four phases of a rapid alternating stroke against the
    # opposite arm through a family of sloped projection planes.
    n = round((u - t) / step)
    if n < 64 or n > 420:
        return
    ticks = np.arange(n + 1)
    stamps = ticks * step
    z = np.arange(3.0, 11.51, 0.25)
    ts, xx, zz = np.broadcast_arrays(
        t + stamps[:, None, None], np.array([7.5, 8.0, 8.5])[None, :, None], z[None, None, :]
    )
    response, _ = volume.line_values(v, ts, xx, zz)
    starts, rate = np.meshgrid(np.arange(7, 11.51, 0.1), np.arange(-2.0, -0.14, 0.05))
    heights = starts.ravel()[:, None] + rate.ravel()[:, None] * stamps
    sel = (ticks > 0.12 * n) & (ticks < 0.83 * n)
    valid = heights[:, sel].min(1) > 4.0
    heights = heights[valid]
    if not len(heights):
        return
    levels = np.clip(np.rint((heights - z[0]) * 4).astype(int), 0, len(z) - 1)
    hypotheses = []
    for phase in range(4):
        side = 2 * ((ticks + phase) % 4 >= 2)
        val = response[ticks, side, levels]
        opp = response[ticks, 2 - side, levels]
        score = (val[:, sel] - 0.5 * opp[:, sel]).mean(1)
        j = score.argmax()
        hypotheses.append((score[j], phase, j, val[j], opp[j]))
    best, phase, j, val, opp = max(hypotheses, key=lambda q: q[0])
    if best < 0.57 or np.mean(val[sel]) < 0.78 or np.mean(val[sel] - opp[sel]) < 0.23:
        return
    strong = np.flatnonzero((val > 0.4) & (val - response[ticks, 1, levels[j]] > 0.16))
    if len(strong) < 0.4 * n:
        return
    first, last = int(strong[0]), int(strong[-1])

    if not 7 <= first < n * 0.3 or not n * 0.7 < last < n - 3:
        return
    top = round(float(heights[j, first]))
    ztop = (top - 1) * 20
    line = []
    # The line is stationary while the full cap shrinks; take the
    # first visible turn as an upper bound on the end of contraction.
    for k in range(1, (16 - width) // 2 + 1):
        x = k / ((16 - width) // 2)
        dt = (0.7 * x**1.85) * first * step
        line.append((float(dt), k, 16 - 2 * k, ztop, True))
    line.append(((first - 1) * step, (16 - width) // 2, width, ztop, True))
    for i in range(first, last + 1):
        lane = 8 - (width + 2) // 2 + int((i + phase) % 4 >= 2)
        h = min(top, float(heights[j, i]))
        line.append((float(i * step), lane, width + 1, round((h - 1) * 20), True))
    line.append(
        (
            float((last + 1) * step),
            (16 - width) // 2,
            width,
            round((float(heights[j, last + 1]) - 1) * 20),
            True,
        )
    )
    line.append((float(u - t), (16 - width) // 2, width, 80, False))
    return ztop, tuple(line)


def recover(view, f, ms, bs, clock):
    for rows, b, end in _groups(ms, bs):
        tick = round(clock.tick(rows[0][0].time) / 60) * 60
        t = float(clock.recording_time(tick))
        u = float(clock.recording_time(round(clock.tick(b.time) / 60) * 60))
        step = 60 / clock.bpm / 8
        if max(abs(t - rows[0][0].time), abs(u - b.time)) > 0.006:
            continue
        # A full golden face and golden edges persisting outside the moving pair
        # distinguish a long HOLD from an overlapping group of ordinary SLIDEs.
        y = round(t * HZ)
        y1 = round(end.time * HZ)
        if y < 4 or y1 > len(f):
            continue
        bgr = f[y - 4 : y + 4].astype(float)
        cap = np.minimum(bgr[:, :, 1], bgr[:, :, 2]) - bgr[:, :, 0]
        if np.mean(cap.max(0) > 45) < 0.55:
            continue
        side = f[y + (y1 - y) // 4 : y1 - 15 : 8][:, [COL // 2, 16 * COL - COL // 2]].astype(float)
        if np.mean(side[:, :, 2] - side[:, :, 0] > 20) < 0.65:
            continue
        left = _paint(f, t, u, rows[0][1], step)
        if not left:
            continue
        sky = _zigzag(view, t, u, step, b.width)
        if not sky:
            continue
        level, points = sky
        right = tuple((dt, 16 - l - w, w) for dt, l, w in left)
        for (a, _), controls in zip(rows, [left, right], strict=True):
            a.time = t
            a.lane = 0
            a.width = 16
            a.kind = "exslide"
            a.recovered_controls = controls
        ms.append(Marker(t, 0, 16, "exhold", 0.76))
        ms.append(
            Marker(
                t,
                0,
                16,
                "ex",
                0.78,
                "S",
                0.85,
                air_height=level,
                stem_confidence=0.82,
                air_curve=points,
            )
        )
        ms.sort(key=lambda m: (m.time, m.lane))
