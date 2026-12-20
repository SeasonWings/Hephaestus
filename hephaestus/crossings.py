"""Simultaneous reflected AIR-SLIDEs below a shared central release."""

from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import contours, elevation, layers, steady, sweeps, volume
from .air import Action
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _groups(paths):
    groups = []
    items = [(p.points[-1] if p.points else p.head, p) for p in paths]
    for m, p in sorted(items, key=lambda a: a[0].time):
        if m.air != "S" or p.head.exterior or m.air_curve or p.head.timeline:
            continue
        if not groups or m.time - groups[-1][0][0].time > 0.009:
            groups.append([])
        groups[-1].append((m, p))
    for row in groups:
        if not 3 <= len(row) <= 8 or all(p.air_path for _, p in row):
            continue
        if any(not q.control for _, p in row for q in p.air_path):
            continue
        row.sort(key=lambda a: a[0].lane)
        if row[0][0].lane > 2 or len({_center(m) for m, _ in row}) != len(row):
            continue
        if all(
            _center(a) + _center(b) == 16 and a.width == b.width for (a, _), (b, _) in zip(row, row[::-1])
        ):
            yield row


def _terminal(views, high, markers, bars, t):
    # A visible cap can close a fast flurry directly. If hidden under a
    # second note, the preceding central stem gives a narrow search window.
    for q in bars:
        if 1.3 < q.time - t < 6 and _center(q) == 8 and q.confidence > 0.86 and abs(q.level - 5) < 0.25:
            return q.time, q.width, True
    for a, b in steady._green_center(high):
        if not 0.09 < a - t < 1.8 or b - t > 4:
            continue
        hit = min(markers, key=lambda m: abs(m.time - b))
        if abs(hit.time - b) > 0.054:
            continue
        # Scan both half-columns of the lip over several frames. Do not
        # assign an action solely because a vertical green line ends.
        t1 = hit.time + np.arange(-0.012, 0.013, 0.002)
        widths = np.arange(2, 9, 2)
        u, w = np.meshgrid(t1, widths)
        s = elevation.focus(views, u.ravel(), 8 - w.ravel() / 2, w.ravel(), np.full(u.size, 5.0))
        score = s.reshape(u.shape).max(1)
        j = int(score.argmax())
        if score[j] > 23 and score[j] > 1.3 * np.median(score):
            return hit.time, int(widths[j]), False


def _rise(views, raw, grid, centers, origin):
    # Locate the sharp change from bright verticals to thin diagonals.
    indices = np.rint((grid[:-1, None] + np.linspace(0, grid[1] - grid[0], 11)) * HZ).astype(int)
    peaks = np.median(raw.max(1)[indices.clip(0, len(raw) - 1)], axis=1)
    dips = np.flatnonzero((peaks[:-1] > 68) & (peaks[1:] < peaks[:-1] * 0.69))
    for i in dips + 1:
        if i < len(grid) * 0.21 or i > len(grid) - 12 or (len(grid) - 1 - i) % 2:
            continue
        z = np.arange(5, 11.5, 0.5)
        u = np.linspace(0.035, 0.96, 78)[None, :]
        t = np.broadcast_to(grid[0] + u * (grid[i] - grid[0]), (len(z), u.size))
        levels = z[:, None] + (5 - z[:, None]) * u
        rays = [
            volume.line_values(views, t + origin, np.full_like(t, x), levels)[0].mean(1) for x in centers
        ]
        score = np.mean(rays, axis=0)
        j = int(score.argmax())
        if z[j] >= 6.5 and score[j] > 0.64 and score[j] > score[0] + 0.21 and min(r[j] for r in rays) > 0.4:
            return i, round((z[j] - 1) * 20)


def _ends_at_center(raw, grid):
    side = raw[:, : int(7.25 * COL)].max(1)
    active = []
    rows = np.rint(grid * HZ).astype(int).clip(0, len(raw))
    for i, (a, b) in enumerate(pairwise(rows)):
        if b > a and (side[a:b] > 13).mean() > 0.19:
            active.append(i + 1)
    if active and active[-1] < len(grid) - 4:
        return active[-1]


def _compact(points):
    out = []
    for t, x in points:
        while len(out) >= 2:
            a, b = out[-2:]
            interp = a[1] + (x - a[1]) * (b[0] - a[0]) / (t - a[0])
            if abs(interp - b[1]) > 0.155:
                break
            out.pop()
        out.append((t, x))
    return np.array(out)


def _connect(light, times, centers, shift, raised):
    # Trace one mirror pair at a time. Weaken only its two visible crests,
    # allowing the following arms to reuse a common shaft.
    cols = np.arange(1, 15.01, 0.5) if raised else np.arange(0.5, 15.51, 0.5)
    radius = abs((np.arange(light.shape[1]) + 0.5) / COL - 8)
    visible = light.copy()
    seq = []
    quality = []
    for x in centers:
        edges = [
            sweeps._stroke_costs(visible, times + shift, cols, i) for i in range(1, min(len(times), 13))
        ]
        if raised:
            for costs in edges:
                costs[:-1, :, cols == 8] -= 0.52
        j, k = int(np.argmin(abs(cols - x))), int(np.argmin(abs(cols - 8)))
        score, chain = sweeps._connect(edges, j, k, 0.215 if raised else 0.32)
        quality.append(score)
        points = _compact([(times[0], x), *((times[u], cols[v]) for u, v in chain)])
        seq.append(points)
        base = abs(np.interp(np.arange(len(visible)) / HZ, points[:, 0] + shift, points[:, 1]) - 8)
        visible[(abs(base[:, None] - radius) < 0.32) & (radius > 0.4)] *= 0.08
    return np.mean(quality), seq


def _phase(light, paths):
    shifts = np.arange(-0.003, 0.0031, 0.00025)
    score = []
    for path in paths:
        r = np.arange(
            max(0, int(path[0, 0] * HZ) + 1),
            min(len(light), int(np.ceil(path[-1, 0] * HZ))),
        )
        centers = np.interp(r[None, :] / HZ - shifts[:, None], path[:, 0], path[:, 1])

        def at(x, rows=r):
            p = (x * COL - 0.5).clip(0, light.shape[1] - 1.001)
            i = p.astype(int)
            return light[rows, i] * (1 + i - p) + light[rows, i + 1] * (p - i)

        mid = at(centers)
        contrast = mid - 0.3 * (at(centers + 0.37) + at(centers - 0.37))
        moving = abs(np.gradient(centers[len(shifts) // 2])) > 0.035
        score.append(np.where(moving, contrast, 0).mean(1))
    values = np.mean(score, 0)
    return shifts[values.argmax()], values.max()


def _peaks(row):
    """Two distinct half-field crests and all their possible continuations."""
    smoothed = gaussian_filter1d(row, 1.03)
    q = find_peaks(smoothed, distance=5, prominence=2)[0]
    q = q[(q >= 11) & (q <= 127) & (smoothed[q] > 5)]
    if not len(q):
        q = np.array([11 + np.argmax(smoothed[11:128])])
    q = q[np.argsort(-smoothed[q])[:2]]
    if len(q) == 1 or smoothed[q[1]] < smoothed[q[0]] * 0.13:
        q = np.repeat(q[0], 2)
    x = (q + 0.5) / COL
    if smoothed[127] > 0.97 * max(1, smoothed[126]) and x[0] > 7.69:
        x[0] = 8.0
    opt = x[None, :] + (8 - x)[None, :] * np.array([[0, 0], [2, 0], [0, 2], [2, 2]])
    return np.unique(np.vstack([opt, opt[:, ::-1]]), axis=0)


def _joint(heat, initial, targets):
    # Optimize assignments jointly. Avoid passing from one arm to its
    # reflection at the first point of contact after the lift.
    states = [_peaks(row) for row in heat] + [np.array(targets)]
    v = np.zeros((1, 1))
    a = b = np.array([initial])
    back = []
    for i, q in enumerate(states):
        later = q[None, :, :] - b[:, None, :]
        prev = b[None, :, :] - a[:, None, :]
        diff = abs(later[None, :, :, :] - prev[:, :, None, :])
        acc = (np.minimum(diff, 0.5) ** 2 + 0.7 * diff).sum(3)
        dist = np.sum(later**2, axis=2)
        if i < 0.12 * len(heat):
            dist += 4 * np.maximum(0, q - 8.06).sum(1)
        full = v[:, :, None] + acc * 0.8
        back.append(full.argmin(0))
        v = full.min(0) + dist * 0.35
        a, b = b, q
    i, j = np.unravel_index(v.argmin(), v.shape)
    pts = []
    for k in range(len(back) - 1, -1, -1):
        pts.append(states[k][j])
        i, j = back[k][i, j], i
    return np.array(pts[::-1])


def _clean(t, values):
    # Robust second differences expose a false peak during an occlusion.
    # Interpolate just the outliers; keep every supported turning point.
    fit = values.copy()
    curvature = np.diff(np.eye(len(t)), 2, axis=0)
    for _ in range(11):
        weights = 1 / np.maximum(0.08, abs(fit - values))
        weights[[0, -1]] = 1000
        bend = np.maximum(0.07, abs(curvature @ fit)) ** (-0.75)
        fit = np.linalg.solve(
            np.diag(weights) + 1.9 * curvature.T @ (bend[:, None] * curvature),
            weights * values,
        )
    good = abs(fit - values) < 0.42
    good[[0, -1]] = True
    curve = np.interp(t, t[good], values[good])
    return np.where(abs(curve - values) < 0.22, values, curve)


def _lead_in(heat, shift, paths, period):
    # An irregular first beat can precede the quantized back-and-forth.
    start = paths[0][0, 0]
    stop = start + period
    if stop >= paths[0][-1, 0] - period or len(paths) != 2:
        return
    first = [p[0, 1] for p in paths]
    last = [np.interp(stop, p[:, 0], p[:, 1]) for p in paths]
    if (
        first[0] == first[1]
        or max(abs(np.array(last) - np.rint(last))) > 0.12
        or any(np.sum(p[:, 0] < stop - 0.001) < 2 for p in paths)
    ):
        return
    rows = np.arange(round((start + shift) * HZ) + 1, round((stop + shift) * HZ), 2)
    if len(rows) < 12 or len(rows) > 180 or rows[0] < 0 or rows[-1] >= len(heat):
        return
    times = rows / HZ - shift
    if times[0] <= start or times[-1] >= stop:
        return
    goals = [[u, v] for u in (last[0], 16 - last[0]) for v in (last[1], 16 - last[1])]
    points = _joint(heat[rows], first, goals)
    for i, p in enumerate(paths):
        t = np.r_[start, times, stop]
        clean = _clean(t, np.r_[first[i], points[:, i]])
        dense = np.linspace(start + 0.001, stop - 0.001, 200)
        positions = np.interp(dense, t, clean)
        a = Marker(start, round(first[i] - 1), 2, "control", 1)
        b = Marker(stop, round(points[-1, i] - 1), 2, "control", 1)
        seq = [a, *contours.fit(a, b, dense, positions, np.full(len(dense), 2.0)), b]
        seq = contours._relax(seq, dense, positions, np.ones(len(dense)))
        right = p[p[:, 0] > stop + 0.0001].copy()
        if abs(points[-1, i] - last[i]) > 0.1:
            right[:, 1] = 16 - right[:, 1]
        paths[i] = np.vstack(([(q.time, _center(q)) for q in seq], right))


def _widths(p, width):
    # A half-column center requires odd width. At a reversal that touches
    # both field boundaries, keep the two outside edges on the boundary.
    x = p[:, 1]
    w = np.full(len(x), width)
    odd = np.mod(x, 1) > 0
    w[odd] = width + 1
    for i in np.flatnonzero(odd):
        if i and (x[i] - 8) * (x[i - 1] - 8) < 0 and abs(x[i] - 8) >= 8 - w[i] / 2:
            edge = int(2 * min(x[i - 1], 16 - x[i - 1]))
            if w[i] < edge <= w[i] + 1:
                w[i - 1] = edge
    return np.minimum(w, 2 * np.minimum(x, 16 - x)).astype(int)


def _decode(image, origin, view, t, stop, centers, step, lifted):
    raw = sweeps._light(image)
    raw = np.maximum(0, (raw + raw[:, ::-1]) * 0.5 - 4)
    n = round((stop - t) / step)
    if not 10 <= n <= 180 or abs(t + n * step - stop) > 0.008:
        return
    grid = t - origin + np.arange(n + 1) * step
    top = raw.max(1, keepdims=True)
    light = np.maximum(0, raw - 0.25 * cv2.blur(raw, (23, 1)))
    light = np.minimum(1.08, light / np.maximum(16, top * 0.705 + 2))
    if lifted:
        rise = _rise(view, raw, grid, centers, origin)
        if not rise:
            return
        first, level = rise
        times = grid[first::2]
    else:
        level = 80
        last = _ends_at_center(raw, grid)
        if not last:
            return
        times = grid[: last + 1]
        light[:, 121:135] = np.minimum(light[:, 121:135], 0.49)
        light[:, :121] = np.clip(raw[:, :121] / 36, 0, 1.05)
        light[:, 135:] = np.clip(raw[:, 135:] / 36, 0, 1.05)
    if not 7 <= len(times) <= 60:
        return
    shift = 0
    for _ in range(2):
        score, curves = _connect(light, times, centers, shift, lifted)
        phase, contrast = _phase(raw, curves)
        if abs(phase - shift) < 0.0001:
            break
        shift = phase
    if score < 0.86 or contrast < 7 or any(len(p) < 4 or np.ptp(p[:, 1]) < 6 for p in curves):
        return
    if lifted:
        _lead_in(raw, shift, curves, step * 8)
    return level, curves, grid[-1]


def _actions(p, t, source, curve, level, end, width, bpm):
    anchor = p.points[-1] if p.points else p.head
    first = t + 0.625 / bpm
    points = []
    if level != 80:
        points.append(Action(first, source.lane, source.width, True, level))
    widths = _widths(curve, width)
    for (time, x), w in zip(curve, widths):
        if time <= t + 0.001 or time >= end - 0.001:
            continue
        if points and time <= points[-1].time:
            continue
        points.append(Action(float(time), round(x - w / 2), int(w), True))
    points.append(Action(float(end), 8 - width // 2, width, False))
    if anchor.time >= points[0].time:
        return
    return points


def recover(strip, high, views, paths, markers, bars, timing, sample):
    if sample is None or timing is None:
        return
    for group in _groups(paths):
        t = group[0][0].time
        terminal = _terminal(views, high, markers, bars, t)
        if not terminal:
            continue
        end, width, lifted = terminal
        if width != 2 or abs(timing._offset(t, False) - timing._offset(end, False)) > 0.0005:
            continue
        pairs = [(a, b) for a, b in zip(group[: len(group) // 2], group[::-1])]
        split = None
        if len(group) % 2:
            marker, path = group[len(pairs)]
            if len(pairs) != 1 or not path.points or not path.kind.endswith("slide"):
                continue
            split = layers.mirrored_turns(strip, path, timing.bpm)
            if not split:
                continue
            pairs.append(((marker, split[0]), (marker, split[1])))
        if not 2 <= len(pairs) <= 4:
            continue
        centers = [_center(pair[0][0]) for pair in pairs]
        if split:
            centers[1] = centers[0]
        image, origin = sample(t, end)
        result = _decode(image, origin, views, t, end, centers, 7.5 / timing.bpm, lifted)
        if not result:
            continue
        level, curves, finish = result
        # Use a common quantization origin for every crossing in this group.
        anchor = timing.recording_time(timing.stamp(group[0][0]))
        shift = origin + anchor - t
        # A lift lasts at least one C2S interval, even if both faces
        # fell within the same video frame.
        updates = []
        for pair, curve in zip(pairs, curves):
            curve[:, 0] += shift
            for side, (_, p) in enumerate(pair):
                if side:
                    curve[:, 1] = 16 - curve[:, 1]
                m = pairs[0][side][0] if split else pair[side][0]
                seq = _actions(p, anchor, m, curve, level, finish + shift, width, timing.bpm)
                if seq:
                    updates.append((p, seq))
        if len(updates) != len(pairs) * 2:
            continue
        if split:
            pos = next(j for j, p in enumerate(paths) if p is path)
            paths[pos : pos + 1] = split
        for p, seq in updates:
            p.air_height = 80
            p.air_path = seq
