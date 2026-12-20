"""Separate successive AIR launches that share an action row on the same lane."""

from collections import defaultdict
from dataclasses import replace
from itertools import chain, pairwise

import numpy as np
from scipy.signal import find_peaks

from . import air_repeats, airscroll, contours, counter
from . import volume as evidence
from .air import Action
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _arc(a, b):
    # Enumerate a straight traverse with stationary ends, or a contraction
    # towards one edge of the cap before the flight crosses the field.
    u = np.arange(17) / 16
    first, last = _center(a), _center(b)
    direction = np.sign(last - first)
    span = abs(last - first)
    width = a.width
    shapes = []
    for slope in (0.5, 1, 1.5, 2):
        delta = np.clip((u - 0.5) * 16 * slope + span / 2, 0, span)
        if delta[0] != 0:
            continue
        shifts = first + direction * delta
        w = width - (2 * delta).astype(int) % 2
        shapes.append((shifts, w))
    j = np.minimum(u, 1 - u) * 16
    for reach in range(1, min(width, 5)):
        # Folding one side of the span moves the center by half a
        # column for each unit of width change.
        off = np.maximum(-j / 2, j / 2 - reach)
        dx = np.where(u < 0.5, off, span - off)
        dx[8] = span / 2
        w = np.clip(width + off * 2, 1, width + 1)
        w[8] = width + span % 2
        if np.any((w + 2 * dx) % 2 != width % 2):
            continue
        shapes.append((first + direction * dx, w))
    for centers, widths in shapes:
        left = centers - widths / 2
        if np.any(left < 0) or np.any(left + widths > 16) or np.any(widths < 1):
            continue
        yield centers, widths


def _measure(view, a, b):
    # Match each candidate on the original green camera sensor, including
    # the height-dependent parallax that a single overhead image hides.
    phase = np.linspace(0.025, 0.97, 61)
    u = np.arange(17) / 16
    shape = list(_arc(a, b))
    if not shape:
        return
    levels = np.arange(5.5, 9.26, 0.25)[:, None]
    line = np.maximum(0, 1 - (2 * u - 1) ** 2) ** 0.64
    base = np.where(u <= 0.5, 5.0, 1.0)
    height = base + (levels - base) * line
    xs = np.stack([np.interp(phase, u, p[0]) for p in shape])
    zs = np.stack([np.interp(phase, u, z) for z in height])
    x, z = np.broadcast_arrays(xs[:, None], zs[None])
    times = np.broadcast_to(a.time + (b.time - a.time) * phase, x.shape)
    response, _ = evidence.line_values(view, times, x, z)
    score = response.mean(2)
    i, j = np.unravel_index(score.argmax(), score.shape)
    edges = np.array([r.mean() for r in np.array_split(response[i, j], 4)])
    centers, widths = shape[i]
    points = [
        (
            (b.time - a.time) * float(t),
            round(c - w / 2),
            round(w),
            round((h - 1) * 20),
            bool(t < 1),
        )
        for t, c, w, h in zip(
            u[1:], centers[1:], widths[1:], height[j, 1:], strict=True
        )
    ]
    return float(score[i, j]), float(edges.min()), points


def _rows(bars, clock):
    groups = defaultdict(list)
    for b in bars:
        if (
            b.confidence < 0.55
            or b.level > 1.35
            or b.width < 2
            or b.lane < 0
            or b.lane + b.width > 16
        ):
            continue
        tick = round(clock.tick(b.time) / 60) * 60
        stamp = float(clock.recording_time(tick))
        if stamp >= 0 and abs(b.time - stamp) < 0.011:
            groups[tick].append(Marker(stamp, b.lane, b.width, "tap", 0.7))
    row = []
    for tick, group in sorted(groups.items()):
        group.sort(key=_center)
        if row:
            gap = tick - row[-1][0]
            if (
                gap < 150
                or gap > 1200
                or len(group) != len(row[-1][1])
                or len(row) > 1
                and gap != row[-1][0] - row[-2][0]
            ):
                if len(row) >= 2:
                    yield row
                row = []
        row.append((tick, group))
    if len(row) >= 2:
        yield row


def _match(view, markers, clock, rows):
    count = len(rows[0][1])
    if count not in (1, 2):
        return
    step = rows[1][0] - rows[0][0]
    start = clock.recording_time(rows[0][0] - step)
    first = sorted(
        [
            m
            for m in markers
            if abs(m.time - start) < 0.009
            and m.kind in ("ex", "tap")
            and m.air == "S"
            and m.air_height == 80
            and m.stem_confidence > 0.7
            and not m.air_curve
            and not m.exterior
            and not m.timeline
        ],
        key=_center,
    )
    if len(first) != count:
        return
    sequences = [first, *[r for _, r in rows]]
    if len({a.width for seq in sequences for a in seq}) != 1:
        return
    if any(a.lane + a.width > b.lane for seq in sequences for a, b in pairwise(seq)):
        return
    for seq in sequences[1:]:
        for m in seq:
            observed = airscroll.fast_direction(view, m, m.time - 0.4)
            if not observed or observed[0] != "UC" or observed[1] < 0.67:
                return
    plans = []
    for p, q in pairwise(sequences):
        for head, end in zip(p, q, strict=True):
            if _center(head) == _center(end):
                return
            fit = _measure(view, head, end)
            if not fit:
                return
            plans.append((head, fit))
    if (
        min(s[0] for _, s in plans) < 0.48
        or min(s[1] for _, s in plans) < 0.16
        or np.mean([s[0] for _, s in plans]) < 0.595
    ):
        return
    return sequences, plans


def _swing(view, a, b):
    # Fit horizontal and vertical motion independently. A constant width
    # leaves integer column centers available for a smooth opening.
    span = b.time - a.time
    dt = np.linspace(0.027, 0.97, 72)
    arrivals = np.linspace(0.45, 0.91, 24)
    powers = np.arange(1.5, 3.1, 0.25)
    starts = np.linspace(0.55, 0.89, 15)
    blend = 1 - np.maximum(0, 1 - dt / arrivals[:, None, None]) ** powers[None, :, None]
    motion = blend.reshape(-1, len(dt))
    seq = a.lane + (b.lane - a.lane) * motion
    z = 1 + 4 * np.minimum(1, (1 - dt) / (1 - starts[:, None]))
    front = dt < 0.56
    early = seq[:, front] + a.width / 2
    start, _ = evidence.line_values(
        view,
        np.broadcast_to(a.time + span * dt[front], early.shape),
        early,
        np.full_like(early, 5),
    )
    keep = np.argsort(-start.mean(1))[:6]
    x, z = np.broadcast_arrays(seq[keep, None] + a.width / 2, z[None])
    t = np.broadcast_to(a.time + span * dt, x.shape)
    response, _ = evidence.line_values(view, t, x, z)
    score = response.mean(2)
    i, j = np.unravel_index(score.argmax(), score.shape)
    if score[i, j] < 0.53 or response[i, j, :40].mean() < 0.65:
        return
    heights = z[i, j]
    i = int(keep[i])
    phase = min(starts[j], max(arrivals[i // len(powers)], 0.45))
    points = []
    for k in range(1, abs(b.lane - a.lane)):
        u = np.interp(k / abs(b.lane - a.lane), motion[i], dt)
        level = np.interp(u, dt, heights)
        points.append(
            (
                float(u * span),
                a.lane + k * (1 if b.lane > a.lane else -1),
                a.width,
                round(20 * (level - 1)),
                True,
            )
        )
    if phase * span > points[-1][0] + 0.004:
        points.append((float(phase * span), b.lane, b.width, 80, True))
    if (starts[j] - phase) * span > 0.005 and starts[j] * span > points[-1][0] + 0.004:
        points.append((float(starts[j] * span), b.lane, b.width, 80, True))
    points.append((span, b.lane, b.width, 0, False))
    return points


def _held(view, strip, ms, clock, rows):
    if len(rows) < 5 or len(rows) % 2 == 0 or any(len(q) != 1 for _, q in rows):
        return
    stamp = float(clock.recording_time(2 * rows[0][0] - rows[1][0]))
    heads = [
        m
        for m in ms
        if abs(m.time - stamp) < 0.009
        and m.kind == "h_end"
        and m.air == "S"
        and m.air_height == 80
        and not m.air_curve
        and not m.timeline
        and not m.exterior
    ]
    if len(heads) != 1:
        return
    head = heads[0]
    if head.lane not in (0, 16 - head.width) or head.width > 6:
        return
    release = head
    poses = []
    for i, (tick, group) in enumerate(rows):
        b = group[0]
        if b.width != head.width or release.lane + b.lane + b.width != 16:
            return
        if i % 2:
            lo, hi = poses[-1].time, b.time
            l = round((0.78 * lo + 0.22 * hi) * HZ)
            r = round((0.22 * lo + 0.78 * hi) * HZ)
            yellow = strip[l:r, b.lane * COL + 5 : (b.lane + b.width) * COL - 5].astype(
                "f"
            )
            if (
                not len(yellow)
                or np.mean(
                    np.minimum(yellow[:, :, 1], yellow[:, :, 2]) - yellow[:, :, 0] > 33
                )
                < 0.69
            ):
                return
            b.kind = "h_end"
            release = b
        else:
            b.kind = "hold"
        poses.append(b)
    old = [
        m
        for m in ms
        if any(
            abs(m.time - c.time) < 0.015 and (m.lane, m.width) == (c.lane, c.width)
            for c in poses
        )
    ]
    if any(
        m.kind not in ("s_end", "h_end", "hold")
        or m.air_curve
        or m.stream
        or m.timeline
        or m.exterior
        for m in old
    ):
        return
    fixes = []
    release = head
    for i, b in enumerate(poses[::2]):
        fit = _swing(view, release, b)
        if not fit:
            return
        path = fit
        if i * 2 + 1 < len(poses):
            c = poses[i * 2 + 1]
            path.append((c.time - release.time, c.lane, c.width, 0, False))
        fixes.append((release, path))
        if i * 2 + 1 < len(poses):
            release = c
    for m, curve in fixes:
        m.air = "S"
        m.air_confidence = 0.73
        m.air_height = 80
        m.stem_confidence = 0.74
        m.air_curve = tuple(curve)
    drop = set(map(id, old))
    ms[:] = [m for m in ms if id(m) not in drop] + poses[:-1]
    ms.sort(key=lambda m: (m.time, m.lane))
    return True


def _hops(view, ms, clock, rows):
    if len(rows) < 4 or any(len(q) != 1 for t, q in rows):
        return
    poses = [r[0] for _, r in rows]
    when = clock.recording_time(2 * rows[0][0] - rows[1][0])
    heads = [
        m
        for m in ms
        if abs(m.time - when) < 0.008
        and m.air == "S"
        and m.air_height == 80
        and not m.air_curve
        and not m.timeline
        and not m.exterior
    ]
    if len(heads) != 1:
        return
    root = heads[0]
    width = poses[0].width
    if (
        not width < root.width
        or width % 2 != root.width % 2
        or root.kind not in ("ex", "tap")
    ):
        return
    if any(
        b.width != width
        or abs(_center(b) - _center(a)) < 8
        or _center(a) + _center(b) != 16
        for a, b in pairwise([root, *poses])
    ):
        return
    if any(
        abs(m.time - q.time) < 0.02 and (m.lane, m.width) == (q.lane, q.width) and m.air
        for m in ms
        for q in poses[:-1]
    ):
        return
    power = np.linspace(0.42, 0.78, 10)
    level = np.linspace(4.6, 6.2, 9)
    heights, exp = np.meshgrid(level, power)
    phase = np.linspace(0.04, 0.967, 53)
    curves = 1 + (heights.reshape(-1, 1) - 1) * np.maximum(
        0, 1 - (2 * phase - 1) ** 2
    ) ** exp.reshape(-1, 1)
    curves = np.minimum(curves, 5)
    support = []
    for a, b in pairwise([root, *poses]):
        z = curves
        if a is root:
            z = np.where(phase < 0.5, 5, z)
        x = _center(a) + (_center(b) - _center(a)) * phase
        t = a.time + (b.time - a.time) * phase
        response, _ = evidence.line_values(
            view, np.broadcast_to(t, z.shape), np.broadcast_to(x, z.shape), z
        )
        support.append(response.mean(1))
    best = np.argmax(np.mean(support, 0))
    if min(q[best] for q in support) < 0.55:
        return
    steps = round(abs(_center(root) - _center(poses[0])))
    out = [
        (
            0.02 * (poses[0].time - root.time),
            round(_center(root) - width / 2),
            width,
            80,
            True,
        )
    ]
    for a, b in pairwise([root, *poses]):
        for i in range(1, steps + 1):
            u = i / steps
            center = _center(a) + (_center(b) - _center(a)) * u
            z = (
                5
                if u < 0.5 and a is root
                else float(np.interp(u, np.r_[0, phase, 1], np.r_[1, curves[best], 1]))
            )
            out.append(
                (
                    a.time + (b.time - a.time) * u - root.time,
                    round(center - width / 2),
                    width,
                    round(20 * (z - 1)),
                    i < steps,
                )
            )
    root.air_curve = tuple(out)
    return True


def _relays(ms, bars, clock):
    """Gather regularly repeated actions with a distinct nearby launch at every step."""
    grouped = defaultdict(dict)
    for b in bars:
        if (
            b.confidence < 0.75
            or abs(b.level - 5) > 0.15
            or b.lane < 0
            or b.lane + b.width > 16
        ):
            continue
        tick = round(clock.tick(b.time) / 60) * 60
        time = float(clock.recording_time(tick))
        if abs(time - b.time) < 0.009:
            grouped[b.lane, b.width][tick] = time
    keys = defaultdict(list)
    for m in ms:
        if (
            m.kind not in ("tap", "ex")
            or m.timeline
            or m.air_curve
            or m.exterior
            or m.stream
            or m.air not in ("S", "UC")
            or m.air_height not in (None, 80)
        ):
            continue
        tick = round(clock.tick(m.time) / 60) * 60
        if abs(clock.recording_time(tick) - m.time) < 0.006:
            keys[tick].append(m)
    for (lane, width), seq in grouped.items():
        if len(seq) < 3:
            continue
        for u, v in pairwise(sorted(seq)):
            step = v - u
            if (
                u + step + step not in seq
                or u - step in seq
                or not 0.115 < seq[v] - seq[u] < 0.44
            ):
                continue
            group = []
            for tick in range(u, max(seq) + 1, step):
                if tick not in seq:
                    break
                m = [
                    m
                    for m in keys[tick - step]
                    if m.width == width and 0 < abs(m.lane - lane) <= width
                ]
                if len(m) != 1:
                    break
                group.append((m[0], seq[tick], lane))
            if (
                len(group) < 3
                or sum(m.air == "S" and m.air_height == 80 for m, _, _ in group)
                < len(group) - 1
            ):
                continue
            yield group


def _turn(view, group):
    # Score the time at which the green line settles on the shared bar.
    # The recording can show either an immediate diagonal or an eased
    # turn. Search once over the complete pulse train.
    phase = np.linspace(0.02, 0.96, 64)
    shape = np.array(
        [
            (bend, power)
            for bend in (1 / 8, 0.25, 1 / 3, 0.5, 7 / 12, 2 / 3, 0.75, 1)
            for power in (1, 1.5, 2, 2.5, 3, 4)
        ]
    )
    bend, power = shape.T[:, :, None]
    scores = []
    for m, end, lane in group:
        offsets = np.linspace(0, 1, abs(lane - m.lane) + 1)
        times = bend * (1 - (1 - offsets) ** (1 / power))
        progress = np.stack([np.interp(phase, row, offsets) for row in times])
        x = _center(m) + (lane - m.lane) * progress
        t = np.broadcast_to(m.time + (end - m.time) * phase, x.shape)
        val, _ = evidence.line_values(view, t, x, np.full_like(x, 5))
        scores.append(val.mean(1))
    mean = np.mean(scores, 0)
    j = mean.argmax()
    if min(q[j] for q in scores) < 0.57:
        return
    return shape[j]


def _inward(view, ms, bars, clock):
    for group in chain(_relays(ms, bars, clock), air_repeats.alternating(ms, bars, clock)):
        turn = _turn(view, group)
        if turn is None:
            continue
        bend, power = turn
        for m, end, lane in group:
            dt = end - m.time
            line = []
            length = abs(lane - m.lane)
            if power != 1:
                for i in range(1, length):
                    u = bend * (1 - (1 - i / length) ** (1 / power))
                    line.append(
                        (
                            float(u * dt),
                            m.lane + (i if lane > m.lane else -i),
                            m.width,
                            80,
                            True,
                        )
                    )
            if bend < 1:
                line.append((float(dt * bend), lane, m.width, 80, True))
            line.append((dt, lane, m.width, 80, False))
            m.air = "S"
            m.air_height = 80
            m.air_curve = tuple(line)


def recover(view, strip, ms, bars, clock):
    _inward(view, ms, bars, clock)
    air_repeats.recover(view, ms, bars, clock)
    for rows in _rows(bars, clock):
        if _held(view, strip, ms, clock, rows) or _hops(view, ms, clock, rows):
            continue
        found = _match(view, ms, clock, rows)
        if not found:
            continue
        sequence, plans = found
        old = [
            m
            for seq in sequence[1:]
            for b in seq
            for m in ms
            if abs(m.time - b.time) < 0.015 and b.lane == m.lane and m.width == b.width
        ]
        if any(
            m.kind != "tap"
            or m.air not in ("", "UC", "S")
            or m.air_curve
            or m.exterior
            or m.timeline
            or m.stream
            for m in old
        ):
            continue
        for m, score in plans:
            m.air = "S"
            m.air_confidence = 0.72
            m.stem_confidence = 0.78
            m.air_height = 80
            m.air_curve = tuple(score[2])
        for m in sequence[-1]:
            m.air = "UC"
            m.air_confidence = 0.71
        drop = set(map(id, old))
        ms[:] = [m for m in ms if id(m) not in drop] + [
            m for seq in sequence[1:] for m in seq
        ]
        ms.sort(key=lambda m: (m.time, m.lane))


def _double(high, head, tail, delay):
    duration = tail.time - head.time
    rows = np.arange(
        round(HZ * (head.time + 0.016 - delay)),
        round(HZ * (tail.time - 0.016 - delay)),
        3,
    )
    if len(rows) < 20 or rows[0] < 0 or rows[-1] >= len(high):
        return
    sensor = high[rows, :: -1 if head.lane else 1].astype("f")
    b, g, r = np.moveaxis(sensor, 2, 0)
    green = g - np.maximum(b, r)
    points = []
    for row, signal in zip(rows, green, strict=True):
        peaks = find_peaks(signal, prominence=26, height=47, distance=8)[0]
        if len(peaks) != 2:
            continue
        centers = []
        for p in peaks:
            ix = np.arange(max(0, p - 4), min(256, p + 5))
            centers.append(
                (np.average(ix, weights=np.maximum(0, signal[ix] - 18)) + 0.5) / COL
            )
        points.append((row / HZ + delay - head.time, *centers))
    if len(points) < len(rows) * 0.65:
        return
    t, low, high = np.array(points).T
    if np.ptp(t) < duration * 0.67 or np.median(high - low) < 1.75:
        return
    # A genuine closed pair has two smooth complementary approaches
    # on *opposite* sides of the straight path.
    error = abs(low + np.interp(duration - t, t, high) - 16)
    ok = (error < 0.52) & (abs(high + np.interp(duration - t, t, low) - 16) < 0.52)
    if ok.mean() < 0.7:
        return
    t, low, high = t[ok], low[ok], high[ok]
    paths = []
    for x in [low, high]:
        if np.min(np.diff(x)) < -0.5:
            return
        if head.lane:
            x = 16 - x
        frames = contours.fit(head, tail, head.time + t, x, np.full_like(x, head.width))
        if len(frames) < 2:
            return
        paths.append(
            [Action(q.time, q.lane, q.width, True, 80) for q in frames] + [tail]
        )
    return paths


def paired(strip, high, view, paths, scale):
    """Restore two edge-to-edge arcs when the green rails separate, then merge."""
    matches = []
    for p in paths:
        if (
            p.kind not in ("slide", "exslide")
            or not p.points
            or not p.air_path
            or p.head.exterior
            or p.head.timeline
            or p.head.stream
            or p.stacked
            or p.head.recovered_controls is not None
            or p.inferred_parent
            or p.no_line
            or any(m.kind != "control" for m in p.points[:-1])
            or any(not q.control for q in p.air_path[:-1])
        ):
            continue
        a, b = p.head, p.points[-1]
        q = p.air_path[-1]
        if (
            b.air != "S"
            or b.air_curve
            or p.air_height != 80
            or q.height != 80
            or q.control
            or a.lane != b.lane
            or a.width != b.width
            or a.width != q.width
            or a.lane not in (0, 16 - a.width)
            or a.lane + q.lane + a.width != 16
            or not 2 <= a.width <= 6
        ):
            continue
        span = q.time - b.time
        if not 0.22 < span < 1.6 or abs(span - b.time + a.time) > 0.018:
            continue
        twin = _double(high, b, q, 0.0071 * scale)
        if twin:
            matches.append((p, twin))
    if len(matches) < 2:
        return
    hits = counter.sequence(view)
    if hits is None:
        return
    for p, curves in matches:
        a, b = p.head, p.points[-1]
        # Both spans sustain in pairs before the action.
        u, v = np.searchsorted(view.times, [a.time + 0.11, b.time - 0.035])
        pulse = np.diff(hits[u:v])
        if np.sum(abs(pulse - 2) < 0.10) < 2:
            continue
        t = np.linspace(0.1, 0.8, 41)
        y = np.rint(HZ * (a.time + (b.time - a.time) * t)).astype(int)
        if y[0] < 0 or y[-1] >= len(strip):
            continue
        ground = strip[y].astype("f")
        cyan = ground[:, :, 1] - 0.33 * ground[:, :, 2]
        centers = (a.lane + 0.5 * a.width) + np.column_stack(
            [0.5 * (1 - t), -0.5 * (1 - t)]
        )
        ac = (np.rint(centers * COL - 0.5)).astype(int)
        if min(np.mean(cyan[np.arange(len(y))[:, None], ac] > 170, 0)) < 0.8:
            continue
        for i, curve in enumerate(curves):
            start = Marker(a.time + 2 / HZ, a.lane + i, a.width - 1, "control", 0)
            if not i:
                p.points = [start, b]
                p.air_path = curve
                p.stacked = True
            else:
                paths.append(replace(p, points=[start, b], air_path=curve))
