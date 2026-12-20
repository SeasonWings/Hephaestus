"""Measure unjudged AIR-SLIDE arcs that leave and return to the ground."""

from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np

from .airview import LANES, project, sample, volume
from .edges import OVERLAP_ROWS, Marker
from .projection import HZ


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
