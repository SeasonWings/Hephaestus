"""Joint tracking of parallel, mirrored AIR rails through repeated intersections."""

from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from . import contours
from .paths import _center
from .projection import COL, HZ


def _tangent(track, start):
    t, x, scores = track
    if t[-1] - start < 1.0 or scores.mean() < 0.38 or np.ptp(x) < 0.7:
        return
    dt = t - start
    mid = (dt > 0.18) & (dt < 1.3) & (t < t[-1] - 0.16)
    if mid.sum() < 20:
        return
    fit = np.polyfit(dt[mid], x[mid], 1)
    ok = abs(x - np.polyval(fit, dt)) < 0.21
    if ok.mean() > 0.43:
        fit = np.polyfit(dt[ok], x[ok], 1)
        ok = abs(x - np.polyval(fit, dt)) < 0.25
        valid = np.flatnonzero(ok)
        gaps = np.flatnonzero(np.diff(t[valid]) > 0.065)
        if len(gaps):
            ok[valid[gaps[0]] + 1 :] = False
        if ok.sum() >= 90:
            return np.polyfit(dt[ok], x[ok], 1), float(t[ok][-1])


def _radius(plane, distance):
    # A stationary green strand on the optical axis can remain present
    # throughout a braid. Require parallel support at the measured spacing.
    _, green = contours.signal(plane, True)
    light = ((green - 14) / 41).clip(0, 1)
    lights = np.clip((light + 0.7 * (light - cv2.blur(light, (21, 1)))) * 1.3, 0, 1)
    mid = lights.shape[1] // 2
    lights[:, mid - 6 : mid + 6] *= 0.04
    dx = round(distance * COL)
    l, r = lights[:, :-dx], lights[:, dx:]
    joint = 0.5 * np.minimum(l, r) + 0.25 * (l + r)
    size = joint.shape[1] // 2
    score = (joint[:, :size][:, ::-1] + joint[:, -size:]) * 0.5
    lateral = (np.arange(size) + 0.5) / COL
    lit = score[:, lateral > 4.5].max(1) > 0.34
    if len(lit) < 125:
        return
    gaps = np.flatnonzero(np.convolve(lit, np.ones(112), mode="valid") < 5)
    stop = int(gaps[0] + 5) if len(gaps) else len(lit)
    if stop < 80:
        return
    filtered = gaussian_filter1d(score[:stop], 1.25, axis=1)
    history = np.empty_like(filtered)
    penalty = lateral * 0.065
    cost = np.zeros(size)
    for i, row in enumerate(filtered):
        left = np.minimum.accumulate(cost - penalty) + penalty
        right = np.minimum.accumulate((cost + penalty)[::-1])[::-1] - penalty
        cost = np.minimum(left, right) - row
        history[i] = cost
    last = cost.argmin()
    radius = np.empty(stop)
    for i in range(stop - 1, -1, -1):
        last = (history[i] + abs(penalty - penalty[last])).argmin()
        radius[i] = lateral[last]
    return radius, np.maximum(green[:, :mid][:, ::-1], green[:, mid:])


def _crossings(high, begin, distance, outer, delay):
    start = max(0, round((begin - delay) * HZ) - 24)
    result = _radius(high[start : start + 5 * HZ], distance)
    if result is None:
        return
    radius, signal = result
    amplitude = 8 - outer - 0.5 * distance
    if amplitude < 3.0 or abs(radius[0] - amplitude) > 1.0:
        return
    through = find_peaks(-radius, prominence=amplitude * 0.52, distance=42)[0]
    through = through[radius[through] < 1.7]
    if not len(through):
        return
    # Preserve travel direction across the optical axis, including short
    # stretches where the green line is obscured by an arrow.
    t = np.arange(len(radius))
    parity = np.searchsorted(through, t, side="right") % 2
    signed = np.where(parity, -radius, radius)
    if len(through) >= 3:
        period = round(np.median(np.diff(through)))
        if np.max(abs(np.diff(through) - period)) < period * 0.08:
            candidates = [signed]
            for shift in (-period, period):
                row = np.roll(-signed, shift)
                if shift > 0:
                    row[:shift] = np.nan
                else:
                    row[shift:] = np.nan
                candidates.append(row)
            signed = np.nanmedian(candidates, axis=0)
    signed = gaussian_filter1d(median_filter(signed, 5), 1.35)
    # A pair can reverse order again while its midpoint is stationary.
    # Detect the final convergence independently of the collective motion.
    ix = np.arange(signal.shape[1])
    side = abs((ix + 0.5) / COL - amplitude) < distance * 0.8
    end = len(radius)
    tail = signal[end:, side]
    gap = (
        np.flatnonzero(np.convolve(tail.max(1) >= 22, np.ones(19), mode="valid") == 0)
        if len(tail) >= 19
        else []
    )
    last = end + int(gap[0]) if len(gap) else end
    terminal = None
    if last - end > 42:
        xs = (ix[side] + 0.5) / COL
        near = tail[: last - end]
        coverage = np.max(near[:, abs(xs - amplitude) < 0.36], axis=1)
        close = coverage > 28
        if close.sum() > 4 and np.median(close.nonzero()[0]) > 8:
            terminal = (end + np.median(close.nonzero()[0]), last + 10)
    return (start / HZ + delay), signed, terminal


def _centers(high, t, expected, distance, pad, delay):
    """Refine each side independently, allowing an asymmetric return stroke."""
    raw = high[np.rint((t - delay) * HZ).astype(int)]
    b, g, r = cv2.split(raw.astype("f"))
    ridge = g - np.maximum(b, r)
    # Reward a pair of narrow parallel highlights above the local pedestal.
    contrast = np.maximum(0, ridge - cv2.blur(ridge, (17, 1)))
    pr = np.minimum(1, np.maximum(ridge - 12, 0) / 30) * np.minimum(1, contrast / 14)
    gap = round(distance * COL)
    support = np.sqrt(pr[:, gap:] * pr[:, :-gap])
    cols = (np.arange(support.shape[1]) + 0.5) / COL - pad + distance / 2
    penalty = np.abs(cols - expected[:, None])
    index = np.argmax(support - 0.085 * penalty, axis=1)
    window = (index[:, None] + np.arange(-5, 6)).clip(0, len(cols) - 1)
    weights = support[np.arange(len(t))[:, None], window]
    centers = np.sum(weights * cols[window], 1) / np.maximum(0.01, weights.sum(1))
    centers -= 0.011 + 0.0016 * (centers - 8)
    ok = (abs(centers - expected) < 3.25) & (weights.sum(1) >= 0.65)
    ok &= abs(centers - median_filter(centers, 5)) < 0.55
    if ok.mean() < 0.43:
        return expected
    x = np.interp(t, t[ok], centers[ok])
    return gaussian_filter1d(median_filter(x, 5, mode="nearest"), 1.45)


def _periodic(times, radius, sides, start):
    """Refit the same cubic speed profile on successive turns, using both sides."""
    crossings = find_peaks(-np.abs(radius), prominence=np.ptp(radius) * 0.2, distance=48)[0]
    if len(crossings) < 3:
        return
    period = np.median(np.diff(times[crossings]))
    if np.max(abs(np.diff(times[crossings]) - period)) > 0.08 * period:
        return
    t0 = times[start]
    count = len(crossings)
    knots = t0 + np.arange(count + 1) * period
    if knots[-1] > times[-1] + 0.015:
        return
    ends = {}
    for direction, y in sides.items():
        blocks = [y[(times >= t - 0.036) & (times <= t + 0.003)] for t in knots]
        if any(not len(part) for part in blocks):
            return
        ends[direction] = np.rint([np.median(part) for part in blocks])
    grid = np.linspace(0, 1, 512)

    def curve(params):
        t, duration, a, b, c = params
        tx = grid**3 + 3 * grid * (1 - grid) * (a * (1 - grid) + c * grid)
        x = grid**3 + 3 * grid * (1 - grid) * (b * (1 - grid) + grid)
        pos = np.clip((times - t) / duration, 0, count - 1e-6)
        index = pos.astype(int)
        fraction = np.interp(pos - index, tx, x)
        return {
            side: values[index] * (1 - fraction) + values[index + 1] * fraction
            for side, values in ends.items()
        }

    def residual(params):
        return np.concatenate([x - sides[side] for side, x in curve(params).items()])

    fit = least_squares(
        residual,
        [t0, period, 0.15, 0.6, 0.50],
        loss="cauchy",
        f_scale=0.13,
        bounds=(
            [t0 - 0.035, period - 0.022, 0.035, 0.3, 0.36],
            [t0 + 0.035, period + 0.022, 0.40, 1.0, 0.95],
        ),
    )
    if np.quantile(abs(fit.fun), 0.75) < 0.19:
        return curve(fit.x), max(0, int(np.searchsorted(times, fit.x[0])) - 1)


def connect(high, markers, pad, scale):
    pairs = []
    for a in markers:
        if _center(a) >= 8 or a.air not in ("H", "S") or a.height_edits:
            continue
        b = next(
            (
                q
                for q in markers
                if q.width == a.width
                and abs(a.time - q.time) < 0.007
                and q.air in ("H", "S")
                and not q.height_edits
                and _center(q) + _center(a) == 16
            ),
            None,
        )
        if b is None:
            continue
        rows = [contours.follow(high, m, scale=scale, pad=pad) for m in (a, b)]
        if any(q is None for q in rows):
            continue
        u, v = (_tangent(q, m.time) for q, m in zip(rows, (a, b)))
        if u is None or v is None or abs(u[0][0] + v[0][0]) > 0.5:
            continue
        slope = (u[0] + np.array([0, 16]) - v[0]) / 2
        if slope[0] > 0 or abs(slope[1] - _center(a)) > 1.0:
            continue
        # A neighboring ridge can briefly continue the old tangent after
        # the turn. Prefer the first departure when both sides approach it.
        end = min(u[1], v[1]) if abs(u[1] - v[1]) < 0.18 else max(u[1], v[1])
        pairs.append((a, b, slope, end))
    for first, second in combinations(pairs, 2):
        if abs(first[-1] - second[-1]) > 0.075:
            continue
        groups = sorted((first, second), key=lambda q: np.polyval(q[2], q[3] - q[0].time))
        begin = min(first[-1], second[-1])
        left, right = [round(np.polyval(slope, begin - a.time) * 2) / 2 for a, _, slope, _ in groups]
        distance = round(right - left)
        if not 1 <= distance <= 8 or abs(right - left - distance) > 0.1:
            continue
        result = _crossings(high, begin, distance, left, 0.0071 * scale)
        if result is None:
            continue
        origin, displacement, tail = result
        # Quantize the spacing only when both the approach and the
        # subsequent parallel arcs support the same physical width.
        width = min(groups[1][0].width, distance)
        when = origin + np.arange(len(displacement)) / HZ
        start = max(0, int(np.argmax(abs(displacement - displacement[0]) > 0.25)) - 2)
        sides = {
            direction: _centers(high, when, 8 - direction * displacement, distance, pad, 0.0071 * scale)
            for direction in (-1, 1)
        }
        regular = _periodic(when, displacement, sides, start)
        if regular:
            sides, start = regular
        for j, (a, b, slope, _) in enumerate(groups):
            offset = (j - 0.5) * distance
            for m, direction in ((a, 1), (b, -1)):
                x = sides[direction] + direction * offset
                lane = np.rint(x - width / 2).astype(int).clip(-16, 32 - width)
                moving = np.flatnonzero(np.diff(lane[start:])) + start + 1
                if not len(moving):
                    continue
                values = []
                prev = start
                for idx in (*moving, len(lane)):
                    if idx > prev:
                        end = idx
                        options = np.arange(prev, end)
                        errors = np.abs(x[options] - (lane[prev] + width / 2))
                        candidate = options[errors.argmin()]
                        dwell = options[errors < 0.16]
                        if len(dwell) >= 13:
                            values.append((when[dwell[0]], int(lane[prev])))
                            candidate = dwell[-1]
                        values.append((when[candidate], int(lane[prev])))
                    prev = idx
                if tail is not None:
                    mid, stop = tail
                    values = [(u, v) for u, v in values if u < when[-1] - 0.02]
                    axis = 8 - direction * np.sign(displacement[-1]) * (8 - left - distance / 2)
                    for ts, dx in ((2 * mid - stop, offset), (stop, -offset)):
                        pos = round(axis + direction * dx - width / 2)
                        values.append((origin + ts / HZ, int(np.clip(pos, -16, 32 - width))))
                first_center = round((8 + direction * (slope[1] - 8)) - width / 2)
                if m.width != width:
                    duration = abs(first_center + width * 0.5 - _center(m))
                    values.insert(0, (m.time + min(0.15, max(0.02, duration * 0.25)), first_center))
                path = []
                for time, pos in values:
                    dt = float(time - m.time)
                    if dt > (path[-1][0] if path else 0) + 0.003 and -16 <= pos <= 32 - width:
                        path.append((dt, pos, width, 80, True))
                if path:
                    m.air = "S"
                    m.air_height = 80
                    m.air_curve = tuple(path)
