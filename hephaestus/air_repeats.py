"""Match repeated AIR arcs from their measured action rows and the camera signal."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

from . import volume
from .paths import _center


def alternating(ms, bars, clock):
    """Alternate launches from opposite edges, landing on reflected columns."""
    rows = defaultdict(dict)
    for b in bars:
        if b.confidence < 0.82 or abs(b.level - 5) > 0.13 or b.lane < 0 or b.lane + b.width > 16:
            continue
        x = min(b.lane, 16 - b.lane - b.width)
        if not 0.5 <= x <= b.width or 2 * x + b.width == 16:
            continue
        tick = round(clock.tick(b.time) / 60) * 60
        t = float(clock.recording_time(tick))
        if abs(b.time - t) < 0.008:
            group = rows[x, b.width]
            group[tick] = None if tick in group else b.lane
    for (x, width), seq in rows.items():
        if len(seq) < 3:
            continue
        for u, v in pairwise(sorted(seq)):
            step = v - u
            if (
                v + step not in seq
                or not 0.115 < clock.recording_time(v) - clock.recording_time(u) < 0.85
            ):
                continue
            current = []
            for tick in range(u, max(seq) + 1, step):
                lane = seq.get(tick)
                if lane is None or current and current[-1][2] == lane:
                    break
                edge = 0 if lane == x else 16 - width
                time = clock.recording_time(tick - step)
                keys = [
                    m
                    for m in ms
                    if abs(m.time - time) < 0.006
                    and m.kind in ("ex", "tap")
                    and m.air == "S"
                    and m.air_height == 80
                    and not m.air_curve
                    and not m.timeline
                    and not m.exterior
                    and not m.stream
                    and m.lane == edge
                    and m.width == width
                ]
                if len(keys) != 1:
                    break
                current.append((keys[0], float(clock.recording_time(tick)), lane))
            if len(current) >= 3:
                yield current
                break


def _runs(ms, bars, clock):
    """Low action bars advance a column at a time at a fixed interval."""
    lows = defaultdict(list)
    for b in bars:
        if b.confidence < 0.7 or not 2 <= b.level <= 4 or abs(round(b.level) - b.level) > 0.16:
            continue
        tick = round(clock.tick(b.time) / 60) * 60
        if abs(b.time - clock.recording_time(tick)) < 0.009:
            lows[tick].append(b)
    rows = sorted(lows)
    for a in ms:
        if (
            a.air != "S"
            or a.air_curve
            or a.air_height != 80
            or a.exterior
            or a.timeline
            or a.stream
        ):
            continue
        t = round(clock.tick(a.time) / 60) * 60
        if abs(a.time - clock.recording_time(t)) > 0.006:
            continue
        for u in rows:
            dt = u - t
            if u + dt not in lows or not 0.15 < clock.recording_time(u) - a.time < 0.65:
                continue
            if any(t < q < u for q in rows):
                continue
            for b in lows[u]:
                direction = b.lane - a.lane
                if abs(direction) != 1 or abs(b.width - a.width) > 1:
                    continue
                poses = []
                while True:
                    n = len(poses) + 1
                    lane = a.lane + direction * n
                    if not 0 <= lane <= 16 - a.width:
                        break
                    cand = [
                        q
                        for q in lows.get(t + n * dt, [])
                        if q.lane == lane
                        and abs(q.width - a.width) < 2
                        and abs(q.level - b.level) < 0.22
                    ]
                    if len(cand) != 1:
                        break
                    poses.append(
                        cand[0]._replace(
                            lane=lane, width=a.width, time=float(clock.recording_time(t + n * dt))
                        )
                    )
                if len(poses) >= 2:
                    yield a, poses


def _samples(view, a, bars, parts):
    phase = np.arange(parts + 1) / parts
    offsets = np.arange(-9, 10)
    low = max(-m.lane for m in [a, *bars[:-1]])
    top = min(16 - m.lane - m.width for m in [a, *bars[:-1]])
    offsets = offsets[(offsets >= low) & (offsets <= top)]
    layers = np.arange(2.0, 8.01, 0.1)
    resp = []
    for m, b in pairwise([a, *bars]):
        t = m.time + (b.time - m.time) * phase
        q, x, z = np.broadcast_arrays(
            t[None, :, None], (_center(m) + offsets)[None, None, :], layers[:, None, None]
        )
        raw, _ = volume.line_values(view, q, x, z)
        resp.append(raw)
    return phase, offsets, np.array(resp)


def _fit(v, a, bs, parts):
    # Evaluate one lateral stroke shared by the entire run. The initial
    # climb begins on the key, subsequent climbs start at the lower tip.
    phase, offsets, resp = _samples(v, a, bs, parts)
    forms = np.array(
        [
            (peak, i, j)
            for peak in np.arange(5.0, 8.01, 0.25)
            for i in (1, 1.5, 2, 3, 4, 5)
            for j in (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
        ]
    )
    peak, exp0, exp = forms.T[:, :, None]

    def z0(z, entry):
        return peak - (peak - z) * abs(1 - 2 * phase) ** entry

    z1 = z0(bs[0].level, exp)
    z2 = np.where(phase < 0.5, z0(5, exp0), z1)

    def index(z):
        return np.rint((z - 2) * 10).astype(int)

    score = (
        resp[0][index(z2), np.arange(parts + 1)] + resp[1:].mean(0)[index(z1), np.arange(parts + 1)]
    ) * 0.5
    n = len(forms)
    m = len(offsets)
    # Viterbi state is (height profile, column offset, lateral speed).
    # Penalize sudden changes of direction and reject off-field positions.
    d = np.arange(-3, 4)
    prev = np.arange(m)[:, None] - d
    illegal = (prev < 0) | (prev >= m)
    prev = np.clip(prev, 0, m - 1)
    cost = (
        0.028 * abs(d[:, None] - d[None, :])
        + 0.025 * np.maximum(0, abs(d[:, None] - d[None, :]) - 1) ** 2
    )
    prior = np.where(offsets == 0, 0.0, -1e3)[None, :, None] * np.ones((n, 1, len(d)))
    route = []
    for i in range(1, parts + 1):
        q = prior[:, prev, :] - cost
        route.append(q.argmax(-1))
        prior = q.max(-1) - 1000 * illegal - 0.01 * abs(d)
        if i != parts:
            prior += score[:, i, :, None]
    last = (bs[0].lane - a.lane) - offsets[0]
    final = prior[:, last].max(1)
    ix = int(np.argmax(final))
    vel = prior[ix, last].argmax()
    x = [offsets[last]]
    for step in route[::-1]:
        last, vel = prev[last, vel], step[ix, last, vel]
        x.append(offsets[last])
    return np.array(x[::-1]), z2[ix], z1[ix]


def _verify(view, a, bs, fitout):
    # Sample between knots at the same density for every proposed lattice.
    xx, z0, z1 = fitout
    result = []
    scores = []
    times = np.linspace(0, 1, len(xx))
    u = np.linspace(0.015, 0.985, 81)
    for j, (m, b) in enumerate(pairwise([a, *bs])):
        zs = z0 if j == 0 else z1
        coords = np.interp(u, times, xx)
        height = np.interp(u, times, zs)
        sample = m.time + u * (b.time - m.time)
        row, _ = volume.line_values(view, sample, _center(m) + coords, height)
        scores.append(row)
        for phase, dx, z in zip(times[1:], xx[1:], zs[1:], strict=True):
            result.append(
                (
                    float(m.time + (b.time - m.time) * phase - a.time),
                    int(m.lane + dx),
                    a.width,
                    round((z - 1) * 20),
                    bool(phase < 1),
                )
            )
    ok = min(q.mean() for q in scores)
    mean = np.mean(scores)
    return float(mean), float(ok), result


def recover(view, ms, bs, clock):
    for a, group in _runs(ms, bs, clock):
        best = None
        for n in [8, 12, 16]:
            result = _fit(view, a, group, n)
            mean, low, points = _verify(view, a, group, result)
            if not best or mean > best[0]:
                best = mean, low, points
        if best and best[0] > 0.53 and best[1] > 0.38:
            a.air_curve = tuple(best[2])
