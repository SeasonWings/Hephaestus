"""Short AIR-SLIDE sweeps with an approach faster than the regular tracker."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from . import chords, contours
from .air import Action
from .paths import _center
from .projection import COL, HZ


def _candidate(high, head, end, scale):
    x0, x1 = _center(head), _center(end)
    dt = end.time - head.time
    if not 0.064 < dt < 3.9 or abs(x1 - x0) > 2 + dt * 114:
        return
    if head.width == end.width and abs(x1 - x0) < 0.01:
        return
    stroke = contours.measure(high, head, end, sky=True, scale=scale)
    if stroke is None:
        return
    x = stroke.x
    t = stroke.times
    light = stroke.strength
    quality = np.mean(light > 0.24)
    if light.mean() < 0.44 or quality < 0.65:
        return
    separation = abs(np.diff(x))
    if np.max(separation) > 1.45 or np.sum(separation) > max(4, 2 * abs(x1 - x0)) + 3:
        return
    # bad attachment at a competing strand
    before = abs(x0 - np.polyfit(t[:5] - head.time, x[:5], 1)[1])
    after = abs(x1 - np.polyfit(t[-5:] - end.time, x[-5:], 1)[1])
    if max(before, after) > 1.7:
        return
    q = (
        light.mean()
        + 0.20 * quality
        - 0.13 * (before + after)
        - 0.077 * dt
        - 0.03 * abs(head.width - end.width)
    )
    if q < 0.42:
        return
    return q, stroke


def _monotone(a, b, s):
    x0, x1 = _center(a), _center(b)
    if abs(x0 - x1) < 4.4:
        return
    t, x, light = s.times, s.x, s.strength
    direction = 1 if x0 < x1 else -1
    span = direction * (x1 - x0)
    d = direction * (x - x0)
    if np.sum(np.maximum(-np.diff(d), 0)) > 0.65 or np.max(abs(d - span / 2)) > span / 2 + 0.33:
        return
    width = b.width if a.width > b.width else max(a.width, b.width)
    if width > 5:
        return
    w0 = round(min(width, x0 * 2, 2 * (16 - x0)))
    if x0 * 2 % 2 != w0 % 2:
        return
    target = np.arange((1 if w0 == width else (width - w0) / 2), span + 0.2)
    if abs(target[-1] - span) > 0.01:
        return
    w1 = np.minimum(width, np.minimum(x1, 16 - x1) * 2)
    if abs(w1 - b.width) > 0.02:
        return
    lo = a.time
    duration = b.time - lo
    good = light > 0.24
    if good.sum() < 13:
        return
    u = (t - lo) / duration
    if len(u) < len(target) * 1.30:
        return
    positions = np.r_[0, target]
    seed = np.interp(positions, np.maximum.accumulate(d), u)
    # Estimate the duration of the straight lead-in and lead-out instead
    # of silently dragging a held column towards the nearest control.
    if d[0] > 0.23:
        seed[0] = 0
    if d[-1] < span - 0.23:
        seed[-1] = 1
    locked = (d[0] > 0.23, d[-1] < span - 0.23)
    step = min(0.006, 0.12 / len(positions))

    def residual(time):
        err = (np.interp(u, time, positions) - d) * np.where(good, 1, 0.43)
        gaps = np.diff(time)
        slope = gaps / np.diff(positions)
        return np.r_[
            err,
            0.36 * np.diff(slope),
            time[0] * (100 if locked[0] else 0),
            (time[-1] - 1) * (100 if locked[1] else 0),
            np.minimum(gaps - step, 0) * 100,
            time[0] * 0.025,
            (1 - time[-1]) * 0.025,
        ]

    fit = least_squares(residual, seed, bounds=(0, 1), loss="soft_l1", f_scale=0.068, max_nfev=32)
    k = fit.x
    if np.min(np.diff(k)) <= 0:
        return
    if np.mean(abs(np.interp(u, k, positions) - d)) > 0.09:
        return
    times = lo + duration * k
    at = x0 + direction * positions
    path = []
    if w0 != a.width:
        path.append(Action(lo + 0.0025, round(x0 - w0 * 0.5), w0, True))
    for ti, xi in zip(times, at):
        if ti < lo + 0.004 or ti > b.time - 0.003:
            continue
        w = round(min(width, xi * 2, (16 - xi) * 2))
        path.append(Action(float(ti), round(xi - w * 0.5), w, True))
    return path + [b]


def _route(a, b, s):
    t, x = s.times, s.x
    lin, w = contours.project([a, b], t)
    if np.quantile(abs(x - lin), 0.82) < 0.15:
        return [b]
    chosen = _monotone(a, b, s)
    if chosen:
        return chosen
    wide = max(a.width, b.width)
    if min(a.lane, 16 - a.lane - a.width, b.lane, 16 - b.lane - b.width) == 0 and min(a.width, b.width) > 1:
        w = np.minimum(wide, 2 * np.minimum(x, 16 - x))
    ctrl = contours.fit(a, b, t, x, w)
    return [Action(m.time, m.lane, m.width, True) for m in ctrl] + [b]


def _measure(a, b, s, raw, shift):
    # Resample the thin green stroke on the plane of its center rather than
    # on the plane of the action lip. Avoid a shifted endpoint under the cap.
    j = np.arange(round((a.time - shift) * HZ) + 3, round((b.time - shift) * HZ) - 3)
    if j[0] < 0 or j[-1] >= len(raw):
        return s
    t = j / HZ + shift
    x = np.interp(t, np.r_[a.time, s.times, b.time], np.r_[_center(a), s.x, _center(b)])
    image = raw[j]
    b1, g, r = np.moveaxis(image.astype("f"), 2, 0)
    ink = g - np.maximum(b1, r)
    ix = np.rint(x * COL - 0.5).astype(int)
    q = (ix[:, None] + np.arange(-12, 13)).clip(0, raw.shape[1] - 1)
    val = ink[np.arange(len(ix))[:, None], q]
    weight = np.maximum(0, val - 9) ** 1.45
    xx = ((weight * q).sum(1) / weight.sum(1).clip(0.1) + 0.5) / COL
    lit = val.max(1)
    good = (abs(xx - x) < 0.57) & (lit > 19)
    if good.mean() < 0.72:
        return s
    x0 = np.interp(t, np.r_[a.time, t[good], b.time], np.r_[_center(a), xx[good], _center(b)])
    return replace(
        s,
        x=gaussian_filter1d(x0, 0.51),
        times=t,
        strength=np.where(good, np.clip((lit - 9) / 35, 0, 1), 0),
    )


def _align(s, old):
    mask = (old.strength > 0.4) & (abs(np.gradient(old.x, old.times)) > 16)
    if mask.sum() < 4:
        return s
    t = old.times[mask]
    x = old.x[mask]
    shifts = np.arange(-0.005, 0.0051, 0.00025)
    err = np.interp(t[None] - shifts[:, None], s.times, s.x) - x
    lag = shifts[np.argmin(np.median(abs(err), axis=1))]
    if np.min(np.median(abs(err), axis=1)) > 0.07:
        return s
    return replace(s, times=s.times + lag)


def restore(high, paths, actions, scale, sample=None, bpm=None):
    """Reacquire a fast sweep only from an unresolved, visible long AIR start."""
    heads = []
    for p in paths:
        m = p.points[-1] if p.points else p.head
        if (
            m.air == "S"
            and not p.air_path
            and not p.head.exterior
            and not m.air_curve
            and not m.height_edits
            and m.air_height in (None, 80)
        ):
            heads.append((p, m))
    if not heads:
        return
    candidates = []
    for b in actions:
        if not chords._available(paths, b):
            continue
        for p, a in heads:
            tested = _candidate(high, a, b, scale)
            if tested is not None:
                score, stroke = tested
                candidates.append((score, p, a, b, stroke))
    used = set()
    for _, p, a, b, stroke in sorted(candidates, key=lambda item: -item[0]):
        if id(b) in used or id(a) in used:
            continue
        used.update((id(a), id(b)))
        # The second projection uses the rail's true height. It is needed
        # only for short, fast turns which are blurred on the action plane.
        dt = b.time - a.time
        if sample is not None and dt < 1.2 and abs(_center(a) - _center(b)) >= 4:
            raw, origin = sample(a.time, b.time)
            measured = _measure(a, b, stroke, raw, origin)
            stroke = _align(measured, stroke)
            if bpm:
                beat = 30 / bpm
                fine = round(dt / beat) * beat
                if abs(fine - dt) < 0.0032:
                    b = replace(b, time=a.time + fine)
        valid = (stroke.times > a.time + 0.001) & (stroke.times < b.time - 0.001)
        if valid.sum() < 6:
            continue
        if not valid.all():
            stroke = replace(
                stroke, times=stroke.times[valid], x=stroke.x[valid], strength=stroke.strength[valid]
            )
        p.air_path = _route(a, b, stroke)
        p.air_height = 80


def _stroke_costs(light, t, x, steps):
    # Evaluate the full projected span for every pair of integer positions.
    # Each sub-beat can be much shorter than one movie frame.
    n = round((t[steps] - t[0]) * HZ) - 1
    samples = np.rint(np.linspace(0, n - 1, min(32, n))).astype(int)
    rows = np.ceil(t[:-steps] * HZ + 0.5).astype(int)[:, None] + samples
    rows = rows.clip(0, len(light) - 1)
    u = (rows / HZ - t[:-steps, None]) / (t[steps:] - t[:-steps])[:, None]
    pos = x[:, None] + (x - x[:, None]) * u[:, :, None, None]
    col = pos * COL - 0.5
    left = np.floor(col).astype(int).clip(0, light.shape[1] - 2)
    i = rows[:, :, None, None]
    return (light[i, left] * (left + 1 - col) + light[i, left + 1] * (col - left)).mean(1)


def _fold(light, t, start, end):
    columns = np.arange(17 - start.width) + start.width / 2
    edges = [_stroke_costs(light, t, columns, s) for s in range(1, 5)]
    return _connect(edges, start.lane, end.lane, 0.115)


def _connect(edges, first, last, penalty):
    """Shortest path with a small charge for each change of direction."""
    n, width = edges[0].shape[:2]
    score = np.full((n + 1, width), -1e4)
    score[0, first] = 0
    back = np.empty_like(score, dtype=int)
    for j in range(1, n + 1):
        # Allow several time cells between turns and penalize redundant knots.
        costs = np.vstack(
            [
                score[j - s, :, None] + s * evidence[j - s] - penalty
                for s, evidence in enumerate(edges[:j], 1)
            ]
        )
        back[j] = costs.argmax(0)
        score[j] = costs.max(0)
    j, x = n, last
    path = []
    while j:
        path.append((j, x))
        skip, x = divmod(int(back[j, x]), width)
        j -= 1 + skip
    return score[-1, last] / n + penalty, path[::-1]


def _light(image):
    blue, green, red = np.moveaxis(image.astype("f"), 2, 0)
    return green - np.maximum(blue, red)


def rapid(high, markers, bars, scale, sample, timing, *, align=False):
    """Decode sub-frame reversals on the calibrated green rail plane at import."""
    step = 3.75 / timing.bpm
    targets = [b for b in bars if abs(b.level - 5) < 0.2 and b.confidence > 0.9]
    phases = []
    for m in markers:
        if (
            m.air != "S"
            or m.air_curve
            or m.exterior
            or m.height_edits
            or m.air_height not in (None, 80)
            or m.lane < 0
            or m.lane + m.width > 16
        ):
            continue
        for b in targets:
            dt = b.time - m.time
            n = round(dt / step)
            if (
                b.width != m.width
                or not 0.26 < dt < 7
                or not 14 <= n <= 320
                or abs(n * step - dt) > 0.006
                or b.lane < 0
                or b.lane + b.width > 16
            ):
                continue
            first, last = (round((u - 0.0071 * scale) * HZ) for u in (m.time, b.time))
            band = _light(high[max(0, first) : last : 2])
            if len(band) < 49:
                continue
            peak = band.max(1)
            visible = np.minimum(peak[1:], peak[:-1]) > 4
            travel = abs(np.diff(band.argmax(1))).clip(0, 32)[visible]
            if visible.mean() < 0.5 or travel.mean() < 7.2 or (travel > 4).mean() < 0.64:
                continue
            raw, origin = sample(m.time, b.time)
            light = np.maximum(0, _light(raw) - 3)
            light /= np.maximum(12, light.max(1, keepdims=True))
            start = (m.time + b.time - n * step) / 2
            times = start + np.arange(n + 1) * step
            # A phase search compensates for the difference in optical
            # depth between the luminous center and the action bar.
            trials = [
                _fold(light, times - origin + shift, m, b) for shift in np.linspace(-0.0024, 0.0024, 13)
            ]
            score, path = max(trials, key=lambda q: q[0])
            delta = np.diff([m.lane, *(x for _, x in path)])
            if score < 0.63 or score - min(q[0] for q in trials) < 0.18:
                continue
            if (delta[1:] * delta[:-1] < 0).sum() < n * 0.45:
                continue
            m.air_height = 80
            m.air_curve = tuple((float(times[j] - m.time), int(x), m.width, 80, j != n) for j, x in path)
            # Dense, phase-locked reversals are particularly sensitive to
            # sub-tick timing error. Take a single global phase from the two
            # cap clocks, leaving the audio origin and all intervals intact.
            if (
                align
                and not timing.frame_shift
                and timing.snap_window
                and n >= 48
                and score > 0.78
                and abs(dt - n * step) < 0.001
                and min(m.confidence, b.confidence) > 0.9
            ):
                residual = start - timing.time(round(timing.tick(start) / 30) * 30)
                if abs(residual) < 0.001:
                    phases.append(residual)
            break
    if phases:
        offset = float(np.median(phases))
        timing.downbeat += offset
        timing.lag += offset
