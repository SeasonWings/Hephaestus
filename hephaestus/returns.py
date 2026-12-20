"""Trace AIR-SLIDE altitude over quiet arcs and confirmed action bars."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from . import contours, counter, elevation
from . import volume as evidence
from .air import Action
from .airview import LANES, LEVELS, project, sample, volume
from .edges import BASE_SECONDS, OVERLAP_ROWS, Marker
from .projection import COL, HZ


def _intervals(markers):
    layers = defaultdict(list)
    for m in markers:
        if (
            m.kind in ("tap", "ex", "s_end", "flick", "h_end")
            and not m.inferred_duration
            and not m.stream
        ):
            layers[m.time].append(m)
    times = sorted(layers)
    for i, t in enumerate(times):
        start = layers[t]
        keys = {(m.kind, m.lane, m.width) for m in start if m.kind in ("tap", "ex")}
        if not keys:
            continue
        if not (
            any(m.kind == "s_end" and m.air == "S" for m in start)
            or sum(m.air in ("UL", "UR", "S") for m in start) >= 2
        ):
            continue
        for u in times[i + 1 :]:
            if u - t > 0.75:
                break
            if u - t < 0.15:
                continue
            if any((m.kind, m.lane, m.width) in keys for m in layers[u]):
                yield t, u, start
                break


def _shapes(phase):
    # Try both straight and eased strokes. The crest need not be halfway along.
    slots = np.arange(0.28, 0.73, 0.07)[:, None]
    rise = np.clip(phase / slots, 0, 1)
    fall = np.clip((1 - phase) / (1 - slots), 0, 1)
    return np.concatenate(
        [
            rise * fall,
            (1 - (1 - rise) ** 2) * fall**2,
            (1 - (1 - rise) ** 2) * (1 - (1 - fall) ** 2),
            np.sqrt(rise) * fall**2,
        ]
    )


def _returns(views, t, u):
    phase = np.linspace(0.015, 0.975, 23)
    data = volume(views, [t - 0.04, *(t + (u - t) * phase), u + 0.02])
    before, after = data[0, 0], data[-1, 0]
    support = data[1:-1]
    end = support[-4:, 0, :].max(0)
    beg = support[:2, :5, :].max((0, 1))
    # Require attachments on the floor at BOTH times, and no green
    # continuation at these positions just before and after the interval.
    valid = (beg > 0.38) & (end > 0.50) & (before < 0.35) & (after < 0.35)
    ids = np.flatnonzero(valid[::2]) * 2
    if len(ids) < 2:
        return []
    profiles = _shapes(phase)
    dz = np.arange(8, 39, 2)
    dx = np.r_[-24:-7:4, 8:25:4]
    zs = np.rint(profiles[:, None, :] * dz[:, None]).astype(int)
    offsets = np.rint(profiles[:, None, :] * dx[:, None]).astype(int)
    moves = []
    k = np.arange(len(phase))
    for i in ids:
        lift = support[k, zs, i].mean(-1)
        laterals = i + offsets
        side = support[k, 0, laterals.clip(0, len(LANES) - 1)] * (
            (laterals >= 0) & (laterals < len(LANES))
        )
        side = side.mean(-1)
        vertical = lift.max() >= side.max()
        resp = lift if vertical else side
        if resp.max() < (0.54 if vertical else 0.33):
            continue
        # Average nearly tied heights to avoid picking a noisy extreme
        # when the viewing direction runs along the green stroke.
        if vertical:
            weights = np.exp(55 * (resp - resp.max()))
            peak = round(np.average(dz, weights=weights.sum(0)))
            curve = (weights.sum(1) @ profiles) / weights.sum()
            z = peak * curve * 5
            x = np.zeros_like(z)
        else:
            a, b = np.unravel_index(resp.argmax(), resp.shape)
            x = np.rint(profiles[a] * dx[b] / 4)
            z = np.zeros_like(x)
        score = float(resp.max() + 0.15 * (beg[i] + end[i]))
        moves.append((score, float(LANES[i]), phase, x, z))
    selected = []
    for item in sorted(moves, reverse=True, key=lambda a: a[0]):
        if all(abs(item[1] - other[1]) >= 1.25 for other in selected):
            selected.append(item)
    return selected


def recover(views, markers, bars):
    # Several orphaned caps in a repeated chord reveal a width even where
    # the TAP hides a whole lip. Never create an arc from a single peak.
    widths = defaultdict(Counter)
    for m in markers:
        if m.kind == "s_end" and m.air and not m.inferred_duration:
            widths[m.width % 2][m.width] += 1
    drop = set()
    extra = []
    for t, u, group in _intervals(markers):
        if any(t + 0.01 < b.time < u + 0.02 and b.confidence > 0.65 for b in bars):
            continue
        hits = _returns(views, t, u)
        if len(hits) < 2:
            continue
        root = [m for m in group if m.kind == "ex"]
        known = [m for m in group if m.kind == "s_end"]
        if not known and len(root) != 1:
            continue
        for _, cx, phase, x, z in hits:
            options = [m for m in group if m.lane + m.width * 0.5 == cx]
            key = next((m for m in options if m.kind in ("ex", "tap") and m.air == "S"), None)
            ends = [m for m in options if m.kind == "s_end"]
            if key:
                m = key
            else:
                if len(root) != 1:
                    continue
                sizes = widths[round(cx * 2) % 2]
                if not ends and (not sizes or max(sizes.values()) < 2):
                    continue
                w = ends[0].width if ends else sizes.most_common(1)[0][0]
                lane = round(cx - w * 0.5)
                if not 0 <= lane <= 16 - w:
                    continue
                m = Marker(
                    t + OVERLAP_ROWS / HZ, lane, w, "s_end", 0.70, "S", 0.8, inferred_duration=True
                )
                extra.append(m)
            drop.update(map(id, ends))
            m.air_height = 0
            m.stem_confidence = 0.90
            # All samples, including the return to the ground, are controls.
            turn = int(np.argmax(np.abs(x) + z))
            frames = sorted({3, 7, turn, 12, 15, 18})
            parts = [
                (
                    float(phase[i] * (u - m.time)),
                    int(np.clip(m.lane + x[i], 0, 16 - m.width)),
                    m.width,
                    round(z[i]),
                    True,
                )
                for i in frames
            ]
            parts.append((u - m.time, m.lane, m.width, 0, True))
            m.air_curve = tuple(parts)
    markers[:] = [a for a in markers if id(a) not in drop] + extra


def _lips(v, t, c):
    ts = t + np.arange(30, 441) / HZ
    ii, xc, y, p, ok = project(v, ts, np.full(len(ts), c), np.ones(len(ts)))
    x = np.arange(-6.0, 6.01, 0.25)
    samples = sample(v, ii[:, :, None], xc[:, :, None] + p[:, :, None] * x, y[:, :, None])
    h = (np.maximum(0, -samples) * ok[:, :, None]).sum(1) / np.maximum(ok.sum(1)[:, None], 1)
    best = []
    for wid in range(1, min(6, int(c), int(16 - c)) + 1):
        # the two ends of an overlapped lip are more informative than its saturated center
        j = np.argmin(abs(x - (wid - 0.5)))
        left, right = h[:, len(x) - 1 - j], h[:, j]
        lower = np.minimum(left, right)
        above = (h[:, len(x) - 1 - j - 2] + h[:, j + 2]) * 0.5 if j + 2 < len(x) else np.zeros(len(h))
        diff = lower - above
        after = lower - np.roll(lower, -6)
        q = lower + 0.65 * diff + 0.42 * after
        b = q.argmax()
        if q[b] < 65 or lower[b] < 43 or diff[b] < 20:
            continue
        best.append((float(q[b]), wid, float(ts[b]), float(lower[b]), float(diff[b])))
    return max(best, default=None)


def _profile(phase, peak):
    # Smooth acceleration into and out of the broad apex. Fit both x and
    # altitude with the same time law used to write the control points.
    before = np.minimum(1.0, phase / peak)
    after = np.maximum(0.0, (phase - peak) / (1 - peak))
    return 1 - (1 - before) ** 2.5, after**2.5


def _arch(v, t, u, c, w):
    # The descending stroke is frequently hidden by the landing and its EX.
    phases = np.linspace(0.05, 0.68, 20)
    grid = volume(v, t + phases * (u - t))
    start = (w % 2) * 0.5
    end = w * 0.5
    z = np.arange(2.0, 10.01, 0.5)
    x = np.arange(2, min(c, 16 - c) - 0.49, 0.25)
    slot = np.array([0.35, 0.42, 0.5, 0.58, 0.65])[:, None]
    rise, fall = _profile(phases, slot)
    xv = start + (x[:, None, None] - start) * rise + (end - x[:, None, None]) * fall
    zv = 1 + (z[:, None, None] - 1) * (rise - fall)
    coords = np.rint(4 * (zv - 1)).astype(int)

    def strength(sign):
        i = np.rint((c + sign * xv - 0.5) * 4).astype(int)
        return grid[np.arange(len(phases)), coords[:, None], i[None, :]]

    a, b = strength(-1), strength(1)
    avg = (a + b) * 0.5
    score = avg.mean(-1) - 0.24 * abs(slot.T - 0.5)
    ij = np.unravel_index(score.argmax(), score.shape)
    if score[ij] < 0.72 or min(a[ij].mean(), b[ij].mean()) < 0.68:
        return None
    return float(x[ij[1]]), float(z[ij[0]]), float(slot[ij[2], 0])


def _arc_points(t, u, c, side, w, profile):
    spread, top, k = profile
    points = []
    x0 = (w % 2) * 0.5
    for fraction in (0.16, 0.32, k, 0.74, 0.90, 1.0):
        up, down = _profile(fraction, k)
        height = round(20 * (top - 1) * (up - down))
        x = x0 + (spread - x0) * up + (w * 0.5 - spread) * down
        lane = max(0, min(16 - w, round(c + side * x - w * 0.5)))
        points.append(((u - t) * fraction, lane, w, height, fraction < 1.0))
    return tuple(points)


def landings(views, markers):
    """Resolve simultaneous landings when a bright key obscures the pink bar.

    Require mirrored strokes and two exposed edges. Limit the recovered
    tracks to the number of independently visible incoming SLIDE heads.
    """
    layers = defaultdict(list)
    for m in markers:
        if m.kind in ("slide", "exslide", "s_end", "s_step") and not m.stream and not m.inferred_duration:
            layers[m.time].append(m)
    idx = max((m.stream for m in markers), default=0)
    for (a, heads), (t, tails) in pairwise(sorted(layers.items())):
        if not 0.1 < t - a < 1.1 or len(heads) < 2 or len(heads) % 2 != 0 or len(tails) < 2:
            continue
        if not all(m.kind in ("slide", "exslide") for m in heads) or any(
            m.kind != "s_end" for m in tails
        ):
            continue
        if not any(m.air == "S" and m.air_height in (None, 0) for m in tails):
            continue
        xs = sorted(m.lane + m.width * 0.5 for m in heads)
        c = 0.5 * (xs[0] + xs[-1])
        if (
            c != round(c)
            or min(c, 16 - c) < 3
            or max(abs(m.lane + m.width * 0.5 - c) for m in tails) > 1.0
        ):
            continue
        if len(set(xs)) != len(xs) or any(abs(l + r - 2 * c) > 0.5 for l, r in zip(xs, xs[::-1])):
            continue
        lips = _lips(views, t, c)
        if lips is None:
            continue
        _, w, u, _, _ = lips
        if u > views.times[-1]:
            continue
        sizes = sorted({m.width for m in tails if m.width <= w}, reverse=True)
        if w not in sizes or len(sizes) < len(heads) // 2:
            continue
        profile = _arch(views, t, u, c, w)
        if profile is None or profile[0] <= w * 0.5 + 0.5:
            continue
        drop = set(map(id, tails))
        markers[:] = [m for m in markers if id(m) not in drop]
        for j, head in enumerate(sorted(heads, key=lambda m: m.lane)):
            idx += 1
            head.stream = idx
            side = -1 if j < len(heads) // 2 else 1
            width = sizes[min(j, len(heads) - 1 - j)]
            x = round(c + side * (width % 2) * 0.5 - width * 0.5)
            curve = _arc_points(t, u, c, side, width, profile)
            markers.append(
                Marker(
                    t,
                    x,
                    width,
                    "s_end",
                    0.71,
                    "S",
                    0.83,
                    stream=idx,
                    air_height=0,
                    stem_confidence=0.94,
                    air_curve=curve,
                )
            )


def _departures(high, start, stop, scale, rays):
    """Measure both sides of each opening stroke in the height-five plane."""
    t0 = start - 0.0071 * scale
    index = round(t0 * HZ)
    if index < 0:
        return
    src = high[index : round((t0 + 0.37 * (stop - start)) * HZ)]
    b, g, r = np.moveaxis(src.astype("f"), 2, 0)
    light = g - np.maximum(b, r)
    power = np.minimum(light, light[:, ::-1])[:, : 8 * COL]
    rows = []
    for i, row in enumerate(gaussian_filter1d(power, 0.9, axis=1)):
        peaks = find_peaks(row, height=22, prominence=12, distance=7)[0]
        if len(peaks) < rays:
            continue
        peaks = np.sort(peaks[np.argsort(-row[peaks])[:rays]])
        ix = (peaks[:, None] + np.arange(-5, 6)).clip(0, len(row) - 1)
        weight = (row[ix] - 14).clip(min=0) ** 1.5
        x = ((weight * ix).sum(1) / weight.sum(1) + 0.5) / COL
        rows.append([(index + i) / HZ - t0, *x])
    if len(rows) >= max(18, 0.68 * len(src)):
        return np.asarray(rows)


def _level_split(view, high, b, end):
    """Two mirrored departures from a shared, narrow cap followed by a quiet descent."""
    t, u = b.time, end.time
    dt = u - t
    if b.width % 2:
        return
    data = _departures(high, t, u, view.field.seconds / BASE_SECONDS, 1)
    if data is None:
        return
    segment = data[:, 0] / dt
    # Estimate how quickly the two arms reach the outside columns.
    edge = b.width // 2
    shapes = []
    for duration in (0.375, 0.5, 0.625, 0.75, 1.0):
        for step in range(1, (8 - edge) // 2 + 1):
            x = [8, 8 - step, edge + step, edge]
            times = duration * np.array([0, 0.25, 0.75, 1.0])
            err = np.median(np.abs(np.interp(segment, times, x) - data[:, 1]))
            shapes.append((err, duration, times, x))
    if not shapes:
        return
    err, finish, times, x = min(shapes, key=lambda q: q[0])
    if err > 0.13 or finish > 0.79:
        return
    phase = np.linspace(0.1, 0.997, 80)
    candidates = np.array(
        [(j, e) for j in np.arange(finish, 0.91, 0.03125) for e in (0.55, 0.75, 1.0, 1.4, 2.0, 2.6)]
    )
    start, exponent = candidates.T[:, :, None]
    z = 1 + 4 * np.maximum(0, 1 - (np.maximum(0, phase - start) / (1 - start)) ** 2) ** exponent
    pos = np.interp(phase, times, x)
    response = []
    for center in (pos, 16 - pos):
        val, _ = evidence.line_values(
            view, np.broadcast_to(t + dt * phase, z.shape), np.broadcast_to(center, z.shape), z
        )
        response.append(val)
    scores = np.mean(response, 0)
    j = np.mean(scores[:, 45:], 1).argmax()
    if any(r[j].mean() < 0.57 or r[j, -18:].mean() < 0.29 for r in response):
        return
    drop, power = candidates[j]
    arc = [
        Action(float(t + dt * q), center - edge, b.width, True, 80)
        for q, center in zip(times[1:], x[1:], strict=True)
    ]
    if drop > finish:
        arc.append(Action(float(t + dt * drop), 0, b.width, True, 80))
    for q in np.arange(1, 7) / 6:
        level = round(80 * (1 - q * q) ** power)
        arc.append(Action(float(t + dt * (drop + q * (1 - drop))), 0, b.width, True, level))
    return arc, [replace(m, lane=16 - m.lane - m.width) for m in arc]


def _lifted_group(views, high, start, stop, n):
    # The green crest on the flat strip drifts laterally as height changes.
    # Select the stationary columns and the common vertical profile together.
    phase = np.linspace(0.012, 0.99, 61)
    dt = stop - start
    cube = volume(views, start + dt * phase)
    side = int(np.searchsorted(LANES, 8.0, side="right"))
    energy = np.sqrt(cube[:, :, :side] * cube[:, :, ::-1][:, :, :side])
    score = energy[20:-6, 16:33].max(1).mean(0)
    centers = []
    for j in range(n // 2):
        x = LANES[:side]
        ids = np.flatnonzero((x > 16 * j / n) & (x < 16 * (j + 1) / n) & (np.rint(x) == x))
        ix = ids[np.argmax(score[ids])]
        if score[ix] < 0.43:
            return
        centers.append(ix)
    samples = energy[:, :, centers]
    if np.min(samples[20:55].max(1).mean(0)) < 0.45:
        return
    z = median_filter(LEVELS[samples.mean(2).argmax(1)], 3, mode="nearest")
    first = np.flatnonzero((phase > 0.30) & (LEVELS[samples.argmax(1)].min(1) >= 5.5))
    if not len(first) or np.max(z[28:48]) < 6 or z[-1] > 2.75:
        return
    onset = round(phase[first[0]] * 16)
    if not 5 <= onset <= 8:
        return
    # Keep the descending portion smooth while ending exactly at the down chord.
    grid = np.arange(onset, 17) / 16
    heights = np.rint((np.interp(grid, phase, z) - 1) * 20).astype(int)
    heights[-1] = 0
    pos = [int(LANES[i]) for i in centers]
    data = _departures(high, start, stop, views.field.seconds / BASE_SECONDS, n // 2)
    if data is None:
        return
    times = data[:, 0]
    turns = []
    for j, x in enumerate(pos, 1):
        motion = data[:, j]
        if motion[0] < x + 0.65 or np.ptp(motion) < 0.8 or (np.diff(motion) > 0.2).mean() > 0.09:
            return
        cross = np.flatnonzero(motion <= x + 0.03)
        if not len(cross):
            return
        turns.append(times[cross[0]])
    if np.ptp(turns) > 0.025:
        return
    bend = float(np.mean(turns))
    if bend >= dt * grid[0]:
        return
    curves = []
    for j, x in enumerate(pos, 1):
        motion = data[:, j]

        def when(target, obs=motion):
            return float(np.interp(target, np.minimum.accumulate(obs)[::-1], times[::-1]))

        if n == 2:
            # A single pair follows the outside edges down to one narrow post.
            if x != 1:
                return
            opening = [(when(i), i, i) for i in range(int(motion[0]), x, -1) if when(i) >= 0.004]
        else:
            if x not in (2, 6):
                return
            # Fit multiplicative contraction between the visible full
            # head and the four disjoint landing columns.
            pivot = (8 + x) // 2
            moment = when(pivot)
            half = min(pivot, round(8 * (2 / 8) ** (moment / bend)))
            opening = [(moment, pivot, half), (bend, x, 2)]
        if any(b - a < 0.003 for a, b in pairwise([0, *[o[0] for o in opening], dt * grid[0]])):
            return
        arc = [Action(start + u, c - h, 2 * h, True) for u, c, h in opening]
        arc.extend(
            Action(float(start + dt * u), x - 1, 2, True, int(h))
            for u, h in zip(grid, heights, strict=True)
        )
        curves.extend([arc, [replace(q, lane=16 - q.lane - q.width) for q in arc]])
    return curves


def split_landings(views, high, paths, markers, count):
    """Match a full-field release to a tiled down chord and independent airborne arms."""
    releases = defaultdict(list)
    down = defaultdict(list)
    for m in markers:
        if m.kind in ("tap", "ex") and m.air == "DC" and not m.exterior:
            down[m.time].append(m)
    for p in paths:
        if not p.kind.endswith("slide") or not p.points or p.air_path or p.head.exterior:
            continue
        b = p.points[-1]
        if b.width == 16 and not b.air_curve and b.air in ("S", ""):
            releases[b.time].append(p)
    for t, group in releases.items():
        if not any(p.points[-1].air == "S" and p.points[-1].air_height == 80 for p in group):
            continue
        for u, targets in sorted(down.items()):
            n = len(targets)
            if n not in (2, 4) or len(group) not in (n, n // 2) or not 0.27 < u - t < 1.4:
                continue
            if sorted((m.lane, m.width) for m in targets) != [
                (x, 16 // n) for x in range(0, 16, 16 // n)
            ]:
                continue
            if counter.layers(views.times, count, max(p.head.time for p in group), t) != n:
                continue
            curves = _lifted_group(views, high, t, u, n)
            if not curves:
                continue
            for i, curve in enumerate(curves):
                p = group[i % len(group)]
                if i >= len(group):
                    p = replace(p, stacked=True)
                    paths.append(p)
                p.air_height = 80
                p.air_path = curve
                p.inferred_rail = True
            break


def _edge_fit(v, m, landing, width, height, quiet):
    """Fit the width and altitude independently, holding the field edge fixed."""
    dt = landing.time - m.time
    if dt <= 0:
        return
    u = np.linspace(0.03, 0.992, 57)
    progress = np.array([1 - np.maximum(0, 1 - u / d) ** 2 for d in (0.28, 0.46, 0.65, 1.0)] + [u, u**2])
    widths = m.width + (width - m.width) * progress
    x = widths / 2 if m.lane == 0 else 16 - widths / 2
    peak = np.array([0.08, 0.25, 0.4, 0.52, 0.65, 0.75])[:, None]
    rise = np.minimum(1, u / peak)
    fall = np.maximum(0, (u - peak) / (1 - peak))
    ceiling = np.arange(max(5, height), max(5, height) + 3.1, 0.25)[:, None, None]
    arc = ceiling - (ceiling - 5) * (1 - rise) ** 1.7 - (ceiling - height) * fall**2
    profiles = np.vstack([arc.reshape(-1, len(u)), 5 + (height - 5) * u])
    centers, z = np.broadcast_arrays(x[:, None], profiles[None])
    t = np.broadcast_to(m.time + u * dt, centers.shape)
    response, _ = evidence.line_values(v, t, centers, z)
    scores = response.mean(2) - 0.02 * np.maximum(0, z.max(2) - 5)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    row = response[i, j]
    if scores[i, j] < 0.68 or row[-12:].mean() < 0.22 or np.mean(row > 0.38) < 0.74:
        return
    # Use integer widths at their measured crossings, then retain changes
    # in altitude after the horizontal motion has settled.
    points = []

    def knot(fraction, size, level, control=True):
        lane = 0 if not m.lane else 16 - size
        return Action(float(m.time + dt * fraction), lane, size, control, round(20 * (level - 1)))

    for size in range(m.width - 1, width, -1):
        phase = np.interp(size, widths[i, ::-1], u[::-1])
        points.append(knot(phase, size, np.interp(phase, u, profiles[j])))
    for phase, level, span in zip(u[::6], profiles[j, ::6], widths[i, ::6], strict=True):
        if span > width + 0.26 or phase > 0.95:
            continue
        p = knot(phase, width, level)
        if (not points or p.time > points[-1].time + 0.012) and (
            not points or points[-1].width != width or abs(points[-1].height - p.height) >= 3
        ):
            points.append(p)
    points.append(knot(1.0, width, height, quiet))
    return float(scores[i, j]), points


def edge_landings(views, high, paths, scale):
    """A side rail can descend onto a HOLD, with or without a pink action."""
    anchors = [p.head for p in paths if p.kind.endswith("hold") and not p.head.exterior]
    for p in paths:
        m = p.points[-1] if p.points else p.head
        if (
            p.air_path
            or p.head.exterior
            or m.air != "S"
            or m.air_height != 80
            or m.air_curve
            or m.stem_confidence < 0.80
            or m.inferred_duration
            or m.timeline
            or not (m.lane == 0 or m.lane + m.width == 16)
        ):
            continue
        near = [
            o
            for o in anchors
            if 0.19 < o.time - m.time < 1.46
            and (o.lane == m.lane == 0 or m.lane + m.width == o.lane + o.width == 16)
        ]
        if not near:
            continue
        trail = contours.follow(high, m, scale=scale, duration=1.58)
        if not trail:
            continue
        times, x, power = trail
        if times[-1] - m.time < 0.15 or power.mean() < 0.55 or np.ptp(x) > m.width / 2 + 1:
            continue
        for end in near:
            if not 0.027 < end.time - times[-1] < 0.21 or any(
                q.air_path
                and abs((q.points[-1] if q.points else q.head).time - m.time) < 0.009
                and abs(q.air_path[-1].time - end.time) < 0.016
                for q in paths
            ):
                continue
            boxes = views.boxes
            visible = boxes[(boxes[:, 0] > end.time - 0.5) & (boxes[:, 0] < end.time + 0.017)]
            bars = [
                q
                for q in elevation._seeds(views.field, visible)
                if abs(q[0] - end.time) < 0.012 and q[1:3] == (end.lane, end.width) and 2.5 <= q[3] <= 8
            ]
            if bars and end.width <= m.width:
                choices = [_edge_fit(views, m, end, end.width, float(bars[0][3]), False)]
            elif not bars and end.time - times[-1] > 0.065:
                choices = [
                    _edge_fit(views, m, end, width, 1.0, True)
                    for width in range(1, min(m.width, end.width, 6) + 1)
                ]
            else:
                continue
            fit = max((q for q in choices if q), key=lambda q: q[0], default=None)
            if fit:
                p.air_height = 80
                p.air_path = fit[1]
                p.inferred_rail = p.air_path[-1].control
                break


def _vertical_signal(view, t, end, centers):
    """Measure a common altitude only if every strand stops at the key."""
    u = np.linspace(0.02, 0.995, 51)
    times = np.r_[t + (end - t) * u, end + 0.038, end + 0.061, end + 0.086]
    cols = np.searchsorted(LANES, centers)
    data = volume(view, times)[:, :, cols]
    if np.any(data[-3:].max(1).mean(0) > 0.18):
        return
    support = data[:-3].max(1)
    if np.any(support.mean(0) < 0.43) or np.any((support > 0.14).mean(0) < 0.75):
        return
    return data[:-3]


def _vertical_profile(data, height):
    u = np.linspace(0.02, 0.995, len(data))
    # Estimate on the center of the stroke. Its flanks can be projected
    # from a very different height at a shallower depth.
    signal = data.mean(2)
    levels = LEVELS[signal.argmax(1)]
    start = 1 + height / 20
    if abs(np.median(levels[:4]) - start) > 0.65:
        return
    # A floor cap can occlude the last few frames of a descent.
    if np.median(levels[-2:]) < 2 and np.median(levels[-13:-8]) > 3:
        stop = 1.0
    elif np.ptp(levels[-5:]) < 0.75:
        stop = round(np.median(levels[-5:]) * 2) / 2
    else:
        return
    if abs(start - stop) < 2:
        return
    z = median_filter(levels, 3, mode="nearest")
    z = gaussian_filter1d(np.r_[start, z, stop], 1.1, mode="nearest")
    z[0], z[-1] = start, stop
    if np.max(abs(np.diff(z))) > 1.3 or np.sum(abs(np.diff(z))) > 2.5 * abs(start - stop):
        return
    # Check each arm against the common profile, including low-confidence
    # parents that share the release but have no reliable initial height.
    idx = np.rint((z[1:-1] - 1) * 4).astype(int)
    response = data[np.arange(len(idx)), idx]
    if np.any(response.mean(0) < 0.33):
        return
    points = np.column_stack((np.r_[0, u, 1] * 10, z)).astype("f")
    line = cv2.approxPolyDP(points, 0.15, False).reshape(-1, 2)
    return [(float(x) / 10, round((h - 1) * 20)) for x, h in line[1:]]


def vertical_landings(view, paths):
    """Follow unjudged climbs and dips over a second key of the same span."""
    targets = defaultdict(list)
    for p in paths:
        if p.kind in ("tap", "ex") and not p.head.timeline and not p.head.exterior:
            targets[p.head.lane, p.head.width].append(p.head.time)
    groups = defaultdict(list)
    for p in paths:
        m = p.points[-1] if p.points else p.head
        if m.air != "S" or m.air_curve or m.timeline or m.exterior or m.inferred_duration:
            continue
        stop = min((s for s in targets[m.lane, m.width] if 0.20 < s - m.time < 1.60), default=None)
        if stop is None:
            continue
        if p.air_path:
            q = p.air_path[-1]
            if (
                len(p.air_path) != 1
                or not q.control
                or abs(q.time - stop) > 0.055
                or (q.lane, q.width, q.height) != (m.lane, m.width, m.air_height)
            ):
                continue
        groups[m.time, stop].append((p, m))
    visible = []
    for (t, stop), group in groups.items():
        if all(p.air_path for p, _ in group):
            continue
        votes = [m.air_height for _, m in group if m.air_height is not None and m.stem_confidence > 0.75]
        centers = [m.lane + m.width / 2 for _, m in group]
        if len(set(votes)) != 1 or len(votes) * 2 <= len(group) or len(set(centers)) != len(group):
            continue
        data = _vertical_signal(view, t, stop, centers)
        if data is not None:
            levels = LEVELS[data.mean(2).argmax(1)]
            visible.append((t, stop - t, group, votes[0], data, levels))
    for t, dt, group, height, data, levels in visible:
        # The same shape may repeat on the opposite side. Require agreement
        # through the visible first three quarters before pooling a hidden end.
        visible_end = int(0.75 * len(levels))
        parts = [
            other
            for s, duration, _, h, other, z in visible
            if h == height
            and abs(s - t) < 8
            and abs(duration - dt) < 0.006
            and np.mean(abs(z[:visible_end] - levels[:visible_end])) < 0.26
        ]
        fit = _vertical_profile(np.concatenate(parts, axis=2), height)
        if not fit:
            continue
        for p, m in group:
            p.air_height = height
            p.air_path = [Action(t + dt * u, m.lane, m.width, True, h) for u, h in fit]
            p.inferred_rail = True


def _level_change(views, m, end):
    """Fit a flat start followed by a climb or descent into a measured bar."""
    start = 1 + m.air_height / 20
    dt = end.time - m.time
    phase = np.linspace(0.06, 0.968, 73)
    pivot = np.linspace(0.08, 0.91, 167)
    motion = np.maximum(0, (phase - pivot[:, None]) / (1 - pivot[:, None]))
    z = start + (end.level - start) * motion
    times = np.broadcast_to(m.time + dt * phase, z.shape)
    x = np.full(z.shape, m.lane + m.width / 2)
    response, seen = evidence.line_values(views, times, x, z)
    scores = response.mean(1)
    i = scores.argmax()
    turning = phase > pivot[i]
    # A flat streak disappearing under the cap alone does not establish
    # a descent. Require a sustained moving part with visible samples.
    if (
        scores[i] < 0.69
        or np.sum((seen[i] > 1) & turning) < 6
        or response[i, turning].mean() < 0.23
        or np.mean(response[i, ~turning] > 0.5) < 0.73
    ):
        return
    same, _ = evidence.line_values(views, times[i], x[i], np.full_like(phase, start))
    if (response[i, turning] - same[turning]).mean() < 0.15:
        return
    return float(scores[i]), float(m.time + dt * pivot[i])


def elevated_actions(views, paths, bars):
    """Connect an isolated high post to an unclaimed action at the same span."""
    used = [a for p in paths for a in p.air_path if not a.control]
    free = defaultdict(list)
    for b in bars:
        if b.confidence > 0.79 and not any(
            abs(a.time - b.time) < 0.025
            and (a.lane, a.width) == (b.lane, b.width)
            and abs(1 + a.height / 20 - b.level) < 0.32
            for a in used
        ):
            free[b.lane, b.width].append(b)
    choices = []
    for p in paths:
        m = p.points[-1] if p.points else p.head
        if (
            m.air != "S"
            or p.air_path
            or m.air_curve
            or m.air_height is None
            or m.stem_confidence < 0.75
            or m.timeline
            or m.exterior
            or m.inferred_duration
        ):
            continue
        for b in free[m.lane, m.width]:
            if not 0.18 < b.time - m.time < 3 or abs(1 + m.air_height / 20 - b.level) < 1.45:
                continue
            fit = _level_change(views, m, b)
            if fit:
                choices.append((fit, p, m, b))
    taken = set()
    for (_, pivot), p, m, b in sorted(choices, key=lambda row: row[0], reverse=True):
        if id(b) in taken or p.air_path:
            continue
        p.air_height = m.air_height
        p.air_path = [
            Action(pivot, m.lane, m.width, True, m.air_height),
            Action(b.time, b.lane, b.width, False, round((b.level - 1) * 20)),
        ]
        taken.add(id(b))
