"""Solve mirrored SLIDE staircases that converge under a pair of HOLDs."""

from collections import Counter
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from . import contours
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _candidates(ms, bpm):
    starts = [
        m
        for m in ms
        if m.kind == "slide"
        and not m.timeline
        and not m.stream
        and not m.exterior
        and not m.inferred_duration
    ]
    for i, a in enumerate(starts[:-3]):
        small, large, second = starts[i + 1 : i + 4]
        if not (
            a.width == large.width
            and small.width == second.width
            and a.width > small.width
            and a.lane + large.lane + a.width == 16
            and small.lane + second.lane + small.width == 16
        ):
            continue
        if a.lane or small.lane:
            continue
        dt = large.time - a.time
        delay = small.time - a.time
        if (
            not 0.15 < delay < 1.3
            or not 2.1 * delay < dt < 5 * delay
            or abs(second.time - large.time - delay) > 0.012
        ):
            continue
        step = 15 / bpm
        n = round(dt / step)
        gap = round(delay / step)
        if 14 <= n <= 52 and abs(step * n - dt) < 0.006 and abs(step * gap - delay) < 0.005:
            yield a, small, large, second, n, gap


def _bounds(row):
    return [
        (int(x), int(y - x)) for x, y in np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
    ]


def _lattice(f, t, step, n):
    y = np.rint((t + step * np.arange(n + 1)) * HZ).astype(int)
    rows = y[:, None] + np.arange(-5, 3)
    im = f[rows].astype("f").reshape(n + 1, len(rows[0]), 16, 16, 3)[:, :, :, 3:13].mean(3)
    b, g, r = np.moveaxis(im, 3, 0)
    return np.minimum(b - g, b - r).max(1)


def _pulses(rows, n, offset):
    # The same pair of stairs occurs reflected. Keep only blue lips
    # that agree on both sides, including lips hidden by another key.
    data = np.minimum(rows[: n + 1], rows[n : 2 * n + 1, ::-1])
    active = [(i, _bounds(data[i] > 85)) for i in range(offset + 1, n + 1)]
    taps = [(i, r) for i, r in active if r]
    if len(taps) < 11 or len(taps[-1][1]) != 2:
        return
    turn = None
    for j, (i, spans) in enumerate(taps[3:-3], 3):
        if len(spans) == 2 and all(len(r) == 1 for _, r in taps[j + 1 : -1]) and i > taps[j - 1][0] + 1:
            turn = j
            break
    if turn is None:
        return
    first, lead = [], []
    for i, r in taps[:turn]:
        if len(r) == 1 and len(first) >= 2:
            # Adjacent lips can merge. The advancing edge and the
            # previous lip widths must explain the whole joined span.
            x, w = r[0]
            dx = first[-1][1] - first[-2][1]
            if x != first[-1][1] + dx or w <= first[-1][2]:
                return
            size = first[-1][2]
            r = [(x, size), (x + size, w - size)]
        if len(r) != 2:
            return
        first.append((i, *r[0]))
        lead.append((i, *r[1]))
    if (
        len(first) < 3
        or len({w for _, _, w in first}) != 1
        or len(set(np.diff([x for _, x, _ in first]))) != 1
    ):
        return
    jump, [(x, w), (y, q)] = taps[turn]
    if not any(i > jump for i, _ in taps[turn + 1 : -1]):
        return
    lead.extend((i, *r[0]) for i, r in taps[turn + 1 : -1])
    end = taps[-1][1][0]
    return lead, first, (jump, x, w, y, q), end


def _at(t, x, w, kind="control"):
    return Marker(float(t), int(x), int(w), kind, 0.72 if kind != "control" else 0)


def _mirrored(m):
    return replace(m, lane=16 - m.lane - m.width)


def _arc(f, a, b):
    track = contours.measure(f, a, b)
    if track is None:
        return []
    return contours.fit(a, b, track.times, track.x, np.linspace(a.width, b.width, len(track.x)))


def _flats(f, pts, tick):
    # Look for the stationary stripe between two consecutive wide faces.
    out = []
    for a, b in pairwise(pts):
        out.append(a)
        x = max(a.lane, b.lane)
        w = min(a.lane + a.width, b.lane + b.width) - x
        if w <= 0:
            return
        if a.lane == b.lane and a.width == b.width:
            t0 = round((0.75 * a.time + 0.25 * b.time) * HZ)
            t1 = round((0.25 * a.time + 0.75 * b.time) * HZ)
            _, g, r = f[t0:t1].astype("f").mean(0).T
            v = g - 0.33 * r
            c = find_peaks(v, distance=8, prominence=27, height=172)[0]
            ids = (c + 0.5) / COL
            ids = ids[(ids > x + 1.1) & (ids < x + w - 1.1)]
            if len(ids):
                center = round(float(ids.max()) * 2) / 2
                if abs(center - (x + w / 2)) > 0.51:
                    if center < x + w / 2:
                        w = round(2 * (center - x))
                    else:
                        before = x
                        x = round(2 * center - x - w)
                        w += before - x
        if (a.lane, a.width) != (x, w):
            out.append(_at(a.time + tick, x, w))
        if (b.lane, b.width) != (x, w):
            out.append(_at(b.time - tick, x, w))
    return [*out, pts[-1]]


def _limbs(f, start, step, n, width, delay, offset, pattern):
    normal, early, jump, end = pattern
    tick = step / 24
    a = _at(start, 0, width, "slide")
    sub = _at(start + step * delay, 0, offset, "slide")
    primary = [_at(start + j * step, x, w, "s_step") for j, x, w in normal]
    upper = _at(start + step * n, *end, "s_end")
    minor = [_at(start + j * step, x, w, "s_step") for j, x, w in early]
    p, x, _, y, q = jump
    before = _at(start + p * step, y + q - offset, offset, "s_step")
    after = _at(before.time + tick, x, offset, "s_step")
    stop = _at(primary[-1].time, 0, offset, "s_end")
    active = _flats(f, primary, tick)
    if not active:
        return
    ground = [a, *_arc(f, a, primary[0]), *active, *_arc(f, primary[-1], upper), upper]
    flat = _flats(f, minor + [before], tick)
    if not flat:
        return
    finish = _at(next(t.time for t in primary if t.time > after.time), 0, offset)
    side = [
        sub,
        _at(minor[0].time - tick, 0, offset),
        *flat,
        after,
        *_arc(f, after, finish),
        finish,
        stop,
    ]
    return ground, side


def _waves(f, a, b, step):
    # Estimate reversals from the extrema of the paired blue envelope.
    origin = round(a.time * HZ) - 1
    m = round((b.time - a.time) * HZ)
    image = f[origin : origin + m, :, 0].astype("f")
    paired = (image[:, :128] + image[:, :127:-1]) * 0.5
    edge = np.where(paired > 63, np.arange(128) / 16, 8).min(1)
    ix = find_peaks(-edge, prominence=0.18, distance=max(7, round(step * HZ / 6)))[0]
    ix = ix[(ix > 0.045 * m) & (ix < 0.80 * m)]
    if len(ix) < 7:
        return
    n0 = round(np.median(np.diff(ix[:5])))
    n1 = round(np.median(np.diff(ix[-5:])))
    if abs(ix[0] - 2 * n0) > 2 or ix[-1] + n1 > m - 8:
        return
    pivot = round(ix[0] * 0.5)
    middle = round(ix[-1] + n1)
    radius = 8 - a.width / 2
    if min(edge[pivot], edge[middle]) < radius - 0.23:
        return
    dist = np.rint(radius + 0.47 - edge[ix]).astype(int)
    if min(dist) < 1 or max(dist) > radius:
        return
    times = np.rint(np.r_[pivot, ix, middle] * 12 / (step * HZ)) * step / 12
    signs = np.where(np.arange(len(ix)) % 2 == 0, 1, -1)
    pts = [_at(a.time + t, radius + s, a.width) for t, s in zip(times, [0, *(dist * signs), 0])]
    return [*pts, *_arc(f, pts[-1], b), b]


def _ending(f, t, dt, duration, head, width):
    seq = _lattice(f, t, dt, duration)
    cells = {}
    for i, row in enumerate(seq[1:-1], 1):
        bands = _bounds(np.minimum(row, row[::-1]) > 85)
        if not bands:
            continue
        if len(bands) > 2 or bands[0][1] < 2:
            return
        cells[i] = bands
    if len(cells) < 8:
        return
    normal = [(i, v[0]) for i, v in cells.items() if len(v) == 2]
    if len(normal) < 3:
        return
    middle = Counter(w for _, (_, w) in normal).most_common(1)[0][0]
    left = [
        _at(t + i * dt, qs[0][0], qs[0][1] if len(qs) == 2 else max(middle, qs[0][1] // 2), "s_step")
        for i, qs in cells.items()
    ]
    a, b, c, d = left[:4]
    move = _waves(f, head, a, dt)
    if a.width != width or not move or not c.lane == d.lane == 0 or c.width <= d.width:
        return
    end = _at(t + dt * duration, 8 - width // 2, width, "s_end")
    stop = _at(a.time + (b.time - a.time) * 0.625, b.lane + b.width - a.width, a.width)
    if stop.lane < 0 or stop.lane + stop.width > 16:
        return
    move2 = _arc(f, a, stop) + [stop, _at(b.time - 0.003, stop.lane, a.width)]
    cells1 = _flats(f, [b, c], dt / 24)
    # A pinch remains at the edge and widens again between two consecutive lips.
    ys = np.arange(round(c.time * HZ) + 6, round(d.time * HZ) - 5, 2)
    if len(ys) < 4:
        return
    pix = f[ys, :96].astype("f")
    crest = pix[:, :, 1] - 0.33 * pix[:, :, 2]
    center = (crest.argmax(1) + 0.5) / 16
    width = center * 2
    ts = ys / HZ + 0.001
    mask = (center < 3.5) & (crest.max(1) > 155)
    if mask.sum() < 6:
        return
    middle = contours.fit(c, d, ts[mask], center[mask], width[mask])
    cells2 = _flats(f, [*left[3:], end], dt / 24)
    if not cells1 or not cells2 or len(middle) < 2:
        return
    return [*move, *move2, *cells1, *middle, *cells2]


def _lift(high, start, end, heads):
    duration = end - start
    if not 0.21 < duration < 1:
        return
    # The four visible arms leave a shared row and return to the same positions.
    evidence = []
    for dt in np.linspace(0.013, duration / 2, 44):
        responses = []
        for time in [start + dt, end - dt]:
            y = round((time - 0.0071) * HZ)
            if y < 3 or y + 3 >= len(high):
                return
            b, g, r = high[y - 2 : y + 3].mean(0).T
            power = g - np.maximum(b, r)
            responses.append((power[:128] + power[:127:-1]) * 0.5)
        energy = np.maximum(*responses)
        spikes = find_peaks(energy, distance=16, height=45, prominence=16)[0]
        if len(spikes) == 2:
            evidence.append((dt, *((spikes + 0.5) / 16)))
    if len(evidence) < 33:
        return
    last = round((end - 0.0071) * HZ)
    b, g, r = np.moveaxis(high[last - 5 : last + 4].astype("f"), 2, 0)
    lip = np.minimum(b, r) - g
    if lip.max(0)[5 * COL : 11 * COL].mean() < 45:
        return
    times, outer, inner = np.array(evidence).T
    if np.min(inner - outer) < 1.45:
        return
    result = []
    for arm, x in zip(heads, [outer, inner], strict=True):
        t = np.r_[times, duration - times[-2::-1]]
        x = np.r_[x, x[-2::-1]]
        widths = np.minimum(2 * x, arm.width)
        head = _at(start, arm.lane, arm.width)
        post = _at(end, arm.lane, arm.width)
        knots = contours.fit(head, post, start + t, x, widths)
        controls = [(m.time - start, m.lane, m.width, 80, True) for m in knots]
        controls.append((duration, arm.lane, arm.width, 80, False))
        result.append(controls)
    return result


def _pair_chart(f, h, ms, group, clock):
    a, b, _, _, n, gap = group
    tick = round(clock.tick(a.time) / 30) * 30
    t = float(clock.recording_time(tick))
    step = 15 / clock.bpm
    if abs(t - a.time) > 0.004 or t < 0.03 or b.width % 2 or b.width > 6:
        return
    stop = t + step * (3 * n - gap)
    if stop + step * gap + 0.025 > min(len(f), len(h)) / HZ:
        return
    release = [
        m
        for m in ms
        if abs(m.time - stop) < 0.012
        and m.kind == "s_end"
        and m.air == "S"
        and m.lane * 2 + m.width == 16
        and m.width == b.width
    ]
    if not release:
        return
    transitions = [
        m for m in ms if abs(m.time - t - 2 * n * step) < 0.009 and m.kind == "slide" and m.lane == 0
    ]
    if len(transitions) != 1:
        return
    if any(
        m.stream or m.timeline or m.air_curve or m.exterior or m.height_edits
        for m in ms
        if t - 0.003 <= m.time <= stop + 0.006
    ):
        return
    signals = _lattice(f, t, step, 3 * n - gap)
    pattern = _pulses(signals, n, gap)
    if not pattern:
        return
    primary, early, jump, terminal = pattern
    if terminal != (0, transitions[0].width) or primary[-1][0] != n - gap:
        return
    if not early[-1][0] < jump[0] < primary[-1][0] or jump[1] + jump[2] >= jump[3]:
        return
    if jump[1] + b.width > 16 or jump[3] + jump[4] < b.width:
        return
    # Both long heads, both short staircases and the mirrored continuation
    # must be the only new owners in the interval.
    extra_heads = [m for m in ms if t - 0.004 <= m.time <= stop + 0.004 and m.kind.endswith("slide")]
    if len(extra_heads) != 5:
        return
    flights = _lift(
        h,
        stop,
        stop + step * gap,
        [_at(stop, 8 - b.width, b.width), _at(stop, 8 - b.width // 2, b.width)],
    )
    if not flights:
        return
    branches = []
    for j in (0, 1):
        canon = f[:, :: 1 - 2 * j]
        now = t + step * n * j
        pair = _limbs(canon, now, step, n, a.width, gap, b.width, pattern)
        if not pair:
            return
        main, aux = pair
        if j:
            main = [_mirrored(m) for m in main]
            aux = [_mirrored(m) for m in aux]
        orig = [
            m
            for m in ms
            if m.kind == "s_end"
            and abs(m.time - aux[-1].time) < 0.008
            and m.lane == aux[-1].lane
            and m.width == b.width
        ]
        if len(orig) != 1 or not orig[0].air:
            return
        aux[-1] = replace(orig[0], time=aux[-1].time)
        branches.extend([main, aux])
    joint = branches[2][-1]
    joint.kind = "s_step"
    extension = _ending(f, t + step * n * 2, step, n - gap, joint, b.width)
    if not extension:
        return
    nexthead = replace(_mirrored(joint), kind="slide")
    branches[2] += extension
    branches.append([nexthead, *[_mirrored(m) for m in extension]])
    first = next(m for m in extension if m.kind == "s_step")
    hold = sorted([m for m in ms if m.kind == "hold" and abs(m.time - first.time) < 0.006], key=_center)
    if [(m.lane, m.width) for m in hold] != [(8 - b.width, b.width), (8, b.width)]:
        return
    extras = []
    for j, m in enumerate(hold):
        finish = replace(m, time=stop, kind="h_end")
        extras.extend([replace(m, time=first.time), finish])
        tail = branches[(2, 4)[j]][-1]
        for head, path in zip((finish, tail), flights, strict=True):
            head.air = "S"
            head.air_confidence = 0.77
            head.air_height = 80
            head.air_curve = tuple((dt, 16 - x - w if j else x, w, z, act) for dt, x, w, z, act in path)
    # A central FLICK can split a double lip in both occurrences.
    flips = []
    for j in (0, 1):
        when = t + step * (j * n + jump[0])
        flips.extend((m, j) for m in ms if m.kind == "flick" and abs(m.time - when) < 0.009)
    if len(flips) == 1:
        m, j = flips[0]
        dt0 = t + step * ((1 - j) * n + jump[0])
        x = 16 - m.lane - m.width
        sample = f[round(dt0 * HZ) - 3 : round(dt0 * HZ) + 3, 16 * x : 16 * (x + m.width)]
        if np.mean(sample[:, :, 0] > 135) > 0.65:
            extras.append(replace(m, time=dt0, lane=x, confidence=0.7))
    serial = max(q.stream for q in ms)
    for row in branches:
        serial += 1
        head = row[0]
        head.recovered_controls = tuple(
            (m.time - head.time, m.lane, m.width) for m in row if m.kind == "control"
        )
        if any(p.time >= q.time for p, q in pairwise(row)) or any(
            not 0 <= m.lane < m.lane + m.width <= 16 for m in row
        ):
            return
        extras.extend(replace(m, stream=serial) for m in row if m.kind != "control")
    drop = [
        m
        for m in ms
        if m is a
        or (t + 0.01 < m.time < stop + 0.009 and m.kind in ("s_step", "s_end", "slide", "hold", "h_end"))
    ]
    return drop, extras


def recover(f, h, ms, clock):
    for group in list(_candidates(ms, clock.bpm)):
        result = _pair_chart(f, h, ms, group, clock)
        if not result:
            continue
        drop, add = result
        shadow = set(map(id, drop))
        ms[:] = [m for m in ms if id(m) not in shadow] + add
        ms.sort(key=lambda m: (m.time, m.lane))
