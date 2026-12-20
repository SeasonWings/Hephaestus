"""Trace otherwise unassigned AIR stems to visible landing rows in camera space."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ribbon, volume
from .air import Action
from .paths import _center


def _air_volume(view, ts):
    x = np.arange(0.5, 16.0, 0.5)
    z = np.arange(1.0, 9.01, 0.25)
    t, xx, zz = np.broadcast_arrays(ts[:, None, None], x[None, None, :], z[None, :, None])
    p, n = volume.line_values(view, t, xx, zz)
    return p * np.minimum(1.0, n / 4), x, z


def _arms(view, a, t1, targets):
    dur = t1 - a.time
    times = np.linspace(a.time, t1, round(dur * 54) + 1)
    score, x, z = _air_volume(view, times)
    dz = np.arange(-5, 6)
    dx = np.arange(-4, 5)
    ix = np.clip(np.arange(len(x))[:, None] - dx, 0, len(x) - 1)
    iz = np.clip(np.arange(len(z))[:, None] - dz, 0, len(z) - 1)
    cx = 0.017 * abs(dx) + 0.018 * dx**2
    cz = 0.009 * abs(dz) + 0.010 * dz**2
    X, Z = np.meshgrid(x, z)
    prior = 0.008 * abs(X - _center(a)) + 0.017 * abs(Z - 5)
    value = -10 * ((Z - 5) ** 2 + (X - _center(a)) ** 2)
    # Save one back pointer per column/height. The transition cost
    # is separable, so each step only compares short one-axis moves.
    traces = []
    for obs in score[1:]:
        vx = value[:, ix] - cx
        ix0 = ix[np.arange(len(x)), np.argmax(vx, axis=-1)]
        vz = vx.max(-1)[iz, :] - cz[None, :, None]
        iz0 = iz[np.arange(len(z))[:, None], np.argmax(vz, axis=1)]
        value = vz.max(1) + obs - prior
        traces.append((iz0, ix0[iz0, np.arange(len(x))]))
    for x1, h in targets:
        zi = round((h - 1) * 4)
        xi = round(x1 * 2 - 1)
        if not (0 <= zi < len(z) and 0 <= xi < len(x)):
            continue
        quality = float(value[zi, xi] / len(traces))
        coords = [(zi, xi)]
        for rr, cc in reversed(traces):
            zi, xi = rr[zi, xi], cc[zi, xi]
            coords.append((zi, xi))
        zz, xx = np.array(coords[::-1]).T
        obs = score[np.arange(len(times)), zz, xx]
        yield quality, obs, times, x[xx], z[zz]


def _groups(ps, ms):
    items = defaultdict(list)
    for p in ps:
        m = p.points[-1] if p.points else p.head
        if (
            p.air_path
            or m.air != "S"
            or m.air_curve
            or m.exterior
            or m.timeline
            or m.stream
            or m.inferred_duration
            or m.stem_confidence < 0.8
            or m.air_height != 80
        ):
            continue
        items[m.time].append((p, m))
    for t, unresolved in items.items():
        fresh = [
            m for m in ms if t + 0.09 < m.time < t + 1.9 and m.air in ("S", "H") and not m.exterior
        ]
        cutoff = min([m.time for m in fresh], default=t + 1.89)
        table = defaultdict(list)
        for m in ms:
            if m.exterior or m.timeline or not t + 0.25 < m.time < min(t + 1.35, cutoff + 0.005):
                continue
            if m.air.startswith("D") or m.kind in ("ex", "exslide", "h_end", "s_end"):
                table[m.time].append(m)
        for end, targets in sorted(table.items()):
            bits = set()
            for m in targets:
                bits.update(range(m.lane, m.lane + m.width))
            flags = any(m.air.startswith("D") for m in targets)
            if len(bits) < 6 and not flags:
                continue
            if len(unresolved) >= 3 and not (any(m.width == 16 for m in targets) or flags):
                continue
            yield t, unresolved, end, targets


def _curve(a, ts, x, z, bar, pinch):
    xs = gaussian_filter1d(x, 0.7, mode="nearest")
    zs = gaussian_filter1d(z, 1.05, mode="nearest")
    xs[[0, -1]] = x[[0, -1]]
    zs[[0, -1]] = z[[0, -1]]
    zs[abs(zs - 5) < 0.30] = 5
    goal = a.width
    if bar:
        xs[-1] = _center(bar)
        zs[-1] = bar.level
        goal = bar.width
    if pinch:
        # When the two broad stems merge into the same column, the
        # central stripe no longer constrains its height by parallax.
        zs[:] = 5
        goal = 2
    w = np.minimum(np.minimum(2 * xs, 2 * (16 - xs)), a.width)
    if goal != a.width:
        span = xs[-1] - xs[0]
        u = (xs - xs[0]) / span if span else (ts - ts[0]) / (ts[-1] - ts[0])
        w = np.minimum(
            np.minimum(2 * xs, 2 * (16 - xs)), a.width + (goal - a.width) * np.clip(u, 0, 1)
        )
    w[0] = a.width
    points = ribbon._controls(ts, xs, w, False, optical=True, height=zs)
    out = [
        Action(m.time, m.lane, m.width, True, round(20 * (np.interp(m.time, ts, zs) - 1)))
        for m in points
    ]
    width = max(1, round(w[-1]))
    out.append(
        Action(
            float(ts[-1]),
            min(16 - width, max(0, round(xs[-1] - width / 2))),
            width,
            bar is None,
            round(20 * (zs[-1] - 1)),
        )
    )
    return out


def recover(view, ps, ms, bars):
    proposals = defaultdict(list)
    for t, starts, end, targets in _groups(ps, ms):
        for p, a in starts:
            if a.width > 8:
                continue
            goals = {(_center(m), h) for m in targets if m.width >= min(4, a.width) for h in (1, 5)}
            if any(m.width == 16 for m in targets):
                goals = {(8.0, 1), (8.0, 5)}
            if {q.lane for q in targets} == {0, 4, 8, 12}:
                goals.update(((8.0, 1), (8.0, 5)))
            if not goals or len(goals) > 12:
                continue
            caps = [b for b in bars if abs(b.time - end) < 0.01 and b.confidence > 0.75]
            for quality, signal, ts, x, z in _arms(view, a, end, sorted(goals)):
                weakest = min(d.mean() for d in np.array_split(signal, 4))
                if quality < 0.67 or weakest < 0.4 or signal.mean() < 0.78:
                    continue
                if (
                    np.mean(signal[-6:]) < 0.29
                    or np.mean(signal[:4]) < 0.33
                    or abs(x[-1] - x[-2]) > 1.6
                ):
                    continue
                bar = next((b for b in caps if abs(_center(b) - x[-1]) < 0.3), None)
                if caps and not bar:
                    continue
                merit = (
                    quality
                    + 0.12 * weakest
                    + 0.1 * np.mean(signal[-6:])
                    - 0.026 * abs(x[-1] - x[-2])
                )
                proposals[id(p)].append((merit, p, a, ts, x, z, bar))
    chosen = [max(options, key=lambda item: item[0]) for options in proposals.values()]
    for _, p, a, ts, x, z, bar in chosen:
        pinch = bool(
            not bar
            and a.width == 8
            and x[-1] == 8
            and any(
                other.lane + a.lane == 8
                and other.width == 8
                and abs(other.time - a.time) < 0.15
                and other is not a
                and t[-1] == ts[-1]
                and xx[-1] == 8
                and not lip
                for _, _, other, t, xx, _, lip in chosen
            )
        )
        p.air_path = _curve(a, ts, x, z, bar, pinch)
        p.inferred_rail = bar is None
        p.air_height = 80


def _tap_rows(ms):
    starts = defaultdict(list)
    ends = defaultdict(list)
    for m in ms:
        if m.timeline or m.exterior or m.stream or m.air_curve or m.inferred_duration:
            continue
        if m.air == "S" and m.air_height == 80 and m.stem_confidence > 0.83:
            starts[m.time].append(m)
        elif m.kind == "tap" and not m.air:
            ends[m.time].append(m)
    for t, row in starts.items():
        if not 2 <= len(row) <= 6:
            continue
        for u, taps in ends.items():
            if not 0.155 < u - t < 0.8 or len(taps) != len(row):
                continue
            arms = sorted(row, key=_center)
            tips = sorted(taps, key=_center)
            offsets = {
                m.lane - q.lane for m, q in zip(arms, tips, strict=True) if m.width == q.width
            }
            if len(offsets) != 1 or any(
                m.width != q.width for m, q in zip(arms, tips, strict=True)
            ):
                continue
            if any(m.time > t + 0.012 and m.time < u - 0.018 and m.air in ("S", "H") for m in ms):
                continue
            yield arms, tips


def paired_taps(view, ps, ms):
    """Look for simultaneous quiet landings on a translated row of taps."""
    available = {id(p.points[-1] if p.points else p.head): p for p in ps if not p.air_path}
    for group, tails in _tap_rows(ms):
        if any(id(m) not in available for m in group):
            continue
        plans = []
        for m, end in zip(group, tails, strict=True):
            out = next(_arms(view, m, end.time, [(_center(end), 1)]))
            cost, ink, times, x, z = out
            if (
                cost < 0.65
                or ink.mean() < 0.76
                or z[-2] > 3
                or min(r.mean() for r in np.array_split(ink, 4)) < 0.34
                or abs(x[-2] - x[-1]) > 1
                or np.ptp(x) > abs(m.lane - end.lane) + 0.8
            ):
                break
            plans.append(_curve(m, times, x, z, None, False))
        if len(plans) != len(group):
            continue

        for m, plan in zip(group, plans, strict=True):
            p = available.pop(id(m))
            p.air_path = plan
            p.air_height = 80
            p.inferred_rail = True
