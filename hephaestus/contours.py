"""Measure single-track silhouettes and project integer control candidates back onto them."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .paths import _center
from .projection import COL, HZ
from .ribbon import _controls


@dataclass
class Stroke:
    times: np.ndarray
    x: np.ndarray
    strength: np.ndarray
    width: np.ndarray
    left: np.ndarray
    right: np.ndarray


def signal(image, sky):
    b, g, r = cv2.split(image.astype("f"))
    if sky:
        raw = g - np.maximum(b, r)
        foreground = (raw - 10) / 52
        contrast = (raw - cv2.blur(raw, (21, 1))) / 30
    else:
        cyan = np.minimum(b, g) - r
        raw = g - 0.29 * r - 0.07 * b
        foreground = np.minimum((cyan - 54) / 75, (np.minimum(b, g) - 115) / 105)
        base = cv2.blur(raw, (7, 1))
        contrast = (raw - np.maximum(np.roll(base, 7, 1), np.roll(base, -7, 1))) / 29
    crest = np.clip(foreground, 0, 1) * (0.14 + 0.86 * np.clip(contrast, 0, 1))
    return crest, raw


def _walk(response, start, end, prior, weight):
    # Shortest path with an L1 movement penalty. Two scans replace an
    # all-pairs transition at every time slice.
    n = len(response)
    k = response.shape[1] // 2
    scores = response.reshape(n, k, 2).max(2)
    lanes = (np.arange(k, dtype="f") + 0.5) / 8
    speed = max(0.15, min(0.38, 0.12 + 0.6 * n / (n + abs(start - end) * 10)))
    ramp = lanes * speed
    if prior is not None:
        scores -= np.minimum(4.0, np.abs(lanes - prior[:, None])) * weight
    costs = np.abs(lanes - start) * 0.32
    history = np.empty_like(scores)
    for i in range(n):
        left = np.minimum.accumulate(costs - ramp) + ramp
        right = np.minimum.accumulate((costs + ramp)[::-1])[::-1] - ramp
        costs = np.minimum(left, right) - scores[i]
        history[i] = costs
    route = np.empty(n, "i4")
    target = end
    for i in range(n - 1, -1, -1):
        pick = int((history[i] + np.abs(lanes - target) * speed).argmin())
        route[i] = pick
        target = lanes[pick]
    centers = route * 2
    return centers + (response[np.arange(n), centers + 1] > response[np.arange(n), centers])


def _edges(image, center):
    # Find the boundary of the blue body, excluding the illuminated
    # centerline. A brighter overlapping note can cover one side.
    b, g, r = cv2.split(image.astype("i2"))
    body = ((b > 52) & ((b - r > 18) | ((b > 132) & (g > 64)))).astype("u1")
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((1, 5), "u1"))
    cells = np.arange(body.shape[1]) + 0.5
    side = cells < center[:, None] * COL
    left = np.where(side & (body == 0), cells + 0.5, 0).max(1) / COL
    right = np.where(~side & (body == 0), cells - 0.5, body.shape[1]).min(1) / COL
    return left, right


def measure(plane, a, b, *, sky=False, pad=0, scale=1.0, prior=None, avoid=None, weight=0.20):
    """Back-project the brightest crest to a calibrated time and column."""
    # The magenta face and the airborne rail are on different planes.
    delay = (0.0071 if sky else 0.0010) * scale
    stride = max(1, min(4, round((b.time - a.time) * HZ / 48)))
    start, end = _center(a), _center(b)
    t0 = max(0, round((a.time + 0.011 - delay) * HZ))
    t1 = min(len(plane), round((b.time - 0.011 - delay) * HZ))
    rows = np.arange(t0, t1, stride)
    if len(rows) < 6:
        return
    times = rows / HZ + delay
    image = plane[rows]
    response, raw = signal(image, sky)
    if avoid is not None:
        remove = np.interp(times, avoid.times, avoid.x)
        xs = (np.arange(image.shape[1]) + 0.5) / COL - pad
        response[abs(remove[:, None] - xs) < 0.48] *= 0.08
    guess = None
    if prior is not None:
        guess = np.interp(times, [m.time for m in prior], [_center(m) for m in prior]) + pad
    picked = _walk(response, start + pad, end + pad, guess, weight)
    ix = np.arange(len(rows))
    strength = response[ix, picked]
    # Subpixel centroid above the local pedestal rejects a neighboring strand.
    xs = (picked[:, None] + np.arange(-7, 8)).clip(0, raw.shape[1] - 1)
    values = raw[ix[:, None], xs]
    base = np.maximum(0, np.maximum(values[:, :2].mean(1), values[:, -2:].mean(1)))
    w = np.maximum(0, values - base[:, None]) ** 1.6
    middle = (xs * w).sum(1) / np.maximum(1e-6, w.sum(1))
    x = (np.where(w.sum(1) > 0, middle, picked) + 0.5) / COL
    if sky:
        left = right = width = np.zeros(len(rows))
    else:
        left, right = _edges(image, x)
        width = np.minimum(x - left, right - x) * 2
    x -= pad
    x -= (0.0016 * (x - 8) + 0.011) if sky else (-0.0013 * (x - 8) + 0.002)
    med = median_filter(x, 3, mode="nearest")
    ok = (strength > 0.22) & (np.abs(x - med) < 0.42)
    if ok.sum() < 4:
        return
    smooth = np.interp(times, np.r_[a.time, times[ok], b.time], np.r_[start, x[ok], end])
    smooth = gaussian_filter1d(smooth, 0.59, mode="nearest")
    return Stroke(times, smooth, strength, width, left - pad, right - pad)


def fit(a, b, times, x, width, *, extended=False):
    """Minimize the projection error over legal column and width combinations."""
    t = np.r_[a.time, times, b.time]
    x = np.r_[_center(a), x, _center(b)]
    width = np.r_[a.width, width, b.width].clip(1, 16)
    return _controls(t, x, width, np.ptp(width) < 0.01, extended=extended, optical=True)


def project(nodes, times):
    knots = [n.time for n in nodes]
    middle = np.interp(times, knots, [_center(m) for m in nodes])
    width = np.interp(times, knots, [m.width for m in nodes])
    return middle, width


def _relax(nodes, times, centers, weight):
    """Fit bend times between fixed caps. Each sample touches only two adjacent knots."""
    k = np.array([m.time for m in nodes], float)
    if not 2 < len(k) <= 36 or len(times) < 8 or np.min(np.diff(k)) < 0.002:
        return nodes
    x = np.array([_center(m) for m in nodes])
    dx = np.diff(x)
    original = k[1:-1].copy()
    # Bound motion to the local neighborhood, keeping the original ordering.
    low = np.maximum(k[:-2] + 0.0017, original - 0.042)
    high = np.minimum(k[2:] - 0.0017, original + 0.042)
    for _ in range(6):
        dt = np.diff(k)
        i = (np.searchsorted(k, times) - 1).clip(0, len(k) - 2)
        u = (times - k[i]) / dt[i]
        error = x[i] + dx[i] * u - centers
        slope = dx[i] / dt[i]
        a, b = slope * (u - 1), -slope * u
        # Robust Gauss-Newton with a weak prior on the initial timing.
        w = weight / np.maximum(1, abs(error) / 0.065)

        def total(values, indices=i):
            return np.bincount(indices, values, minlength=len(k) - 1)

        diag = total(w * a * a)[1:] + total(w * b * b)[:-1] + 8
        off = total(w * a * b)[1:-1]
        rhs = total(-w * error * a)[1:] + total(-w * error * b)[:-1] + 8 * (original - k[1:-1])
        step = np.linalg.solve(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1), rhs)
        if np.max(abs(step)) < 0.0001:
            break
        change = np.clip(k[1:-1] + step, low, high) - k[1:-1]
        k[1:-1] += np.clip(change, -0.45 * (dt[:-1] - 0.0017), 0.45 * (dt[1:] - 0.0017))
    bends = [replace(m, time=float(t)) for t, m in zip(k[1:-1], nodes[1:-1])]
    return [nodes[0], *bends, nodes[-1]]


def correct(plane, old, sky=False, scale=1.0):
    """Check the learned path against the subpixel crest of the original strip."""
    a, b = old[0], old[-1]
    if not 0.065 <= b.time - a.time <= 4 or (len(old) == 2 and a.width == b.width):
        return old
    if any(m.lane < 0 or m.lane + m.width > 16 for m in old):
        return old
    stroke = measure(plane, a, b, sky=sky, prior=old, scale=scale)
    if stroke is None:
        return old
    t, x = stroke.times, stroke.x
    prev, widths = project(old, t)
    delta = abs(x - prev)
    good = (stroke.strength > 0.29) & (delta < 0.82)
    if good.sum() < 7 or good.mean() < 0.69 or np.max(delta) > 2 or np.quantile(delta[good], 0.8) > 0.47:
        return old
    if len(old) == 2 and delta[good].mean() < 0.16:
        return old
    centers = np.interp(t, np.r_[a.time, t[good], b.time], np.r_[_center(a), x[good], _center(b)])
    wt = np.where(good, stroke.strength, 0.02)

    def score(nodes):
        cx, cw = project(nodes, t)
        error = np.minimum(abs(cx - x), 0.6) + 0.132 * abs(cw - widths)
        return np.average(error, weights=wt) + 0.021 * (len(nodes) - 2) / len(t)

    proposals = [_relax(old, t, x, wt)]
    # A high rail seen through a different depth can look like an extra
    # bend. Only refit its geometry when the observed strand stays nearby.
    if not sky or (np.quantile(delta[good], 0.9) < 0.24 and good.mean() > 0.8):
        fitted = [a, *fit(a, b, t, centers, widths), b]
        proposals.append(_relax(fitted, t, x, wt))
        linear, nominal = project([a, b], t)
        if np.max(abs(centers - linear)) < 0.22 and np.max(abs(widths - nominal)) < 0.28:
            proposals.append([a, b])
    best = min(proposals, key=score)
    before, after = score(old), score(best)
    return best if before - after >= 0.005 and after <= 0.93 * before else old


def follow(high, m, *, pad=0, scale=1.0, duration=9.0):
    """Track a green ridge until it disappears, including a short occluded section.

    Extrapolate the local tangent through a crossing. A green shaft far
    from this prediction belongs to another source even if it is brighter.
    """
    start = round(m.time * HZ)
    if start < 0 or start + 20 >= len(high):
        return None
    stride = 3
    frame = high[start : start + round(duration * HZ) : stride]
    times = (start + stride * np.arange(len(frame))) / HZ + 0.0071 * scale
    crest, raw = signal(frame, True)
    pos = (np.arange(frame.shape[1]) + 0.5) / COL - pad
    x = _center(m)
    velocity = 0.0
    last = m.time
    ts, xs, scores = [], [], []
    for j, t in enumerate(times):
        dt = t - last
        if dt < 1e-5:
            continue
        if dt > 0.085:
            break
        center = x + dt * velocity
        radius = min(3.2, 0.35 + dt * 23 + abs(velocity) * 0.012)
        left = max(0, round((center + pad - radius) * COL))
        right = min(len(pos), round((center + pad + radius) * COL))
        if right <= left:
            break
        candidates = crest[j, left:right]
        rank = np.minimum(1, candidates / 0.38) - 0.65 * abs(pos[left:right] - center) / radius
        choice = rank.argmax()
        if rank[choice] < 0.25:
            continue
        pixel = choice + left
        window = slice(max(0, pixel - 5), pixel + 6)
        weight = np.maximum(0, raw[j, window] - 14) ** 1.5
        if weight.sum() < 10:
            continue
        value = float(np.average(pos[window], weights=weight))
        value -= 0.0016 * (value - 8) + 0.011
        if len(ts) >= 4:
            past = max(-9, -len(ts))
            velocity = 0.35 * velocity + 0.65 * (value - xs[past]) / (t - ts[past])
        else:
            velocity = 0.4 * velocity + 0.6 * (value - x) / dt
        velocity = min(65, max(-65, velocity))
        ts.append(t)
        xs.append(value)
        scores.append(crest[j, pixel])
        last, x = t, value
    if len(ts) < 12 or len(ts) * stride < 0.6 * (last - m.time) * HZ:
        return None
    return np.array(ts), np.array(xs), np.array(scores)
