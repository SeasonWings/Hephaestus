"""Resolve repeated ground gestures obscured by a second key or a shared SLIDE."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np

from . import airview, contours, counter, elevation, steps
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _jump_ticks(strip, chain, timing):
    # The flick hides the first few samples of the short lateral move.
    # Fit the remaining slope on the same time grid across the entire run.
    grid = np.array([5, 10, 15, 20, 30, 40, 60, 80])
    delay = grid / (timing.bpm * 8)
    rows = np.arange(3, round(min(0.044, delay.max()) * HZ))
    samples = []
    for a, b in pairwise(chain):
        if abs(a.lane - b.lane) < 2:
            continue
        y = round(a.time * HZ) + rows
        u = np.minimum(1, (rows / HZ + 0.001) / delay[:, None])
        x = _center(a) + (_center(b) - _center(a)) * u
        img = strip[y].astype("f")
        cyan = np.minimum(img[:, :, 0], img[:, :, 1]) - img[:, :, 2]
        col = np.rint(x[:, :, None] * COL - 0.5 + np.arange(-4, 5)).astype(int).clip(0, strip.shape[1] - 1)
        scores = cyan[np.arange(len(rows))[:, None], col].max(2)
        samples.append(scores.mean(1))
    med = np.median(samples, 0)
    if med.max() - np.median(med) < 6 or med.max() < 68:
        return
    return int(grid[med.argmax()])


def _jumps(strip, head, following):
    a = head
    chain = [head]
    hidden = []
    for row in following:
        if not 0.058 < row[0].time - a.time < 0.68:
            break
        caps = [m for m in row if m.kind in ("s_end", "s_step") and m.width == a.width]
        if len(caps) != 1:
            break
        b = caps[0]
        if len(chain) > 2 and b.lane != chain[-2].lane:
            break
        if len(chain) == 2 and abs(b.lane - a.lane) < 2:
            break
        y = np.rint((a.time + np.linspace(0.31, 0.86, 13) * (b.time - a.time)) * HZ).astype(int)
        pos = round(_center(b) * COL)
        patch = strip[y, pos - 3 : pos + 3].astype("i2")
        cyan = np.minimum(patch[:, :, 0], patch[:, :, 1]) - patch[:, :, 2]
        if np.mean(cyan.max(1) > 86) < 0.68:
            break
        flicks = [
            v for v in row if v.kind == "flick" and v.lane < b.lane + b.width and b.lane < v.lane + v.width
        ]
        if flicks:
            hidden.extend(
                v
                for v in row
                if v.kind == "slide"
                and v.confidence < 0.76
                and not v.air
                and any((v.lane, v.width) == (f.lane, f.width) for f in flicks)
            )
        chain.append(b)
        if b.air or not flicks:
            break
        a = b
    if len(chain) >= 6 and len(hidden) >= 2 and chain[-1].kind == "s_end":
        return chain, hidden


def flick_jumps(strip, markers, timing):
    groups = defaultdict(list)
    for m in markers:
        if (
            not (m.stream or m.exterior or m.timeline or m.inferred_duration)
            and m.lane >= 0
            and m.lane + m.width <= 16
        ):
            groups[round(m.time * 300)].append(m)
    rows = [
        v
        for _, v in sorted(groups.items())
        if any(m.kind.endswith("slide") or m.kind in ("s_step", "s_end") for m in v)
    ]
    serial = max((m.stream for m in markers), default=0)
    used = set()
    extra = []
    for i, row in enumerate(rows):
        for head in row:
            if id(head) in used or not head.kind.endswith("slide") or head.air:
                continue
            result = _jumps(strip, head, rows[i + 1 :])
            if result is None:
                continue
            chain, hidden = result
            if any(id(m) in used for m in chain):
                continue
            ticks = _jump_ticks(strip, chain, timing)
            if not ticks:
                continue
            controls = []
            for a, b in pairwise(chain):
                if a.lane == b.lane:
                    continue
                turn = timing.recording_time(timing.stamp(a) + ticks)
                if a.time < turn < b.time:
                    controls.append((float(turn - head.time), b.lane, b.width))
            if len(controls) < len(chain) - 2:
                continue
            serial += 1
            extra.append(replace(head, stream=serial, recovered_controls=tuple(controls)))
            extra.extend(replace(m, stream=serial, kind="s_step") for m in chain[1:-1])
            extra.append(replace(chain[-1], stream=serial))
            used.update(map(id, chain + hidden))
    if used:
        markers[:] = [m for m in markers if id(m) not in used] + extra
        markers.sort(key=lambda m: (m.time, m.lane))


def _mergers(markers):
    starts = [
        m
        for m in markers
        if m.kind.endswith("slide") and not (m.air or m.timeline or m.inferred_duration or m.exterior)
    ]
    for p in markers:
        if p.kind != "s_step" or p.air or p.stream or p.exterior or p.width < 4:
            continue
        src = []
        prev = p.time
        for m in reversed(starts):
            if p.time - m.time <= 0.12:
                continue
            if not src:
                dt = prev - m.time
            if (
                not 0.145 < dt < 1.56
                or abs(prev - dt - m.time) > 0.012
                or m.width >= p.width
                or src
                and m.width != src[-1].width
                or abs(_center(m) - _center(p)) < 1.95
            ):
                break
            if src and abs(_center(m) + _center(src[-1]) - 2 * _center(p)) > 0.45:
                break
            src.append(m)
            prev = m.time
            dt = (p.time - prev) / len(src)
        if 4 <= len(src) <= 16:
            yield src[::-1], p, dt


def _blue_end(strip, time):
    y = round(time * HZ)
    if y - 7 < 0 or y + 8 > len(strip):
        return
    part = strip[y - 7 : y + 8].astype("i2")
    blue = part[:, :, 0] - np.maximum(part[:, :, 1], part[:, :, 2])
    cols = blue.reshape(len(blue), 16, COL)[:, :, 2:-2].mean(2)
    row = np.maximum(0, cols - 64).sum(1).argmax()
    mask = np.flatnonzero(cols[row] > 63)
    if len(mask) and mask[-1] - mask[0] + 1 == len(mask):
        return Marker((y + int(row) - 6) / HZ, int(mask[0]), len(mask), "s_end", 0.72)


def _incoming(strip, heads, pivot, dt):
    # Earlier strands can cover the middle of the later entries. Align
    # their starts and fit one shared silhouette after reflecting each arm.
    n = round(dt * 0.84 * HZ)
    frames = []
    for m in heads:
        start = round(m.time * HZ)
        rows = strip[start : start + n]
        frames.append(rows if _center(m) < 8 else rows[:, ::-1])
    avg = np.median(np.stack(frames), axis=0).astype("u1")
    head = min(heads, key=_center)
    a = replace(head, time=0.0)
    b = replace(a, time=0.77 * dt, lane=round(_center(pivot) - a.width / 2))
    stroke = contours.measure(avg, a, b)
    if stroke is None or (stroke.strength > 0.3).mean() < 0.82:
        return
    if abs(stroke.x[0] - _center(a)) > 1.4 or abs(stroke.x[-1] - _center(b)) > 0.18:
        return
    if np.maximum(-np.diff(stroke.x), 0).sum() > 0.3:
        return
    width = np.full(len(stroke.times), a.width)
    bends = contours.fit(a, b, stroke.times, stroke.x, width)
    if not bends or bends[-1].lane != b.lane:
        return
    nodes = contours._relax([a, *bends, b], stroke.times, stroke.x, stroke.strength)
    return nodes[1:-1]


def staggered(strip, markers):
    """Successive entries meet on one scored joint and peel away in order."""
    serial = max((m.stream for m in markers), default=0)
    remove = set()
    extra = []
    for heads, pivot, period in _mergers(markers):
        if _center(pivot) != 8 or heads[0].width % 2 or id(pivot) in remove:
            continue
        ends = [_blue_end(strip, pivot.time + (i + 1) * period / 2) for i in range(len(heads))]
        if not all(ends) or any(b.width > a.width for a, b in pairwise(ends)):
            continue
        if not (all(m.lane == 0 for m in ends) or all(m.lane + m.width == 16 for m in ends)):
            continue
        if ends[0].width != pivot.width or ends[-1].width >= ends[0].width:
            continue
        matched = [
            q
            for q in markers
            if q.kind in ("s_step", "s_end")
            and not q.air
            and any(
                abs(q.time - m.time) < 0.008 and q.lane == m.lane and abs(q.width - m.width) <= 1
                for m in ends
            )
        ]
        if len({round(m.time * HZ) for m in matched}) < len(ends) * 0.6:
            continue
        bends = _incoming(strip, heads, pivot, period)
        if bends is None:
            continue
        streams = {m.stream for m in heads if m.stream}
        related = [m for m in markers if m.stream in streams]
        if any(m.air or m.time > pivot.time or m.time < heads[0].time for m in related):
            continue
        remove.update(map(id, [*heads, pivot, *matched, *related]))
        for m, last in zip(heads, ends):
            serial += 1
            turns = tuple(
                (
                    float(q.time),
                    q.lane if _center(m) < 8 else 16 - q.lane - q.width,
                    q.width,
                )
                for q in bends
            )
            extra.append(replace(m, stream=serial, recovered_controls=turns))
            extra.append(replace(pivot, stream=serial))
            extra.append(replace(last, stream=serial))
    if remove:
        markers[:] = [m for m in markers if id(m) not in remove] + extra
        markers.sort(key=lambda m: (m.time, m.lane))


def _half_rows(ms):
    heads = [
        m
        for m in ms
        if m.kind.endswith("slide")
        and not m.stream
        and not m.air
        and m.lane in (0, 16 - m.width)
        and 4 <= m.width <= 8
        and not m.timeline
        and not m.exterior
    ]
    slots = {}
    for a in heads:
        opp = 16 - a.lane - a.width
        anchors = [
            b
            for b in ms
            if b.kind == "s_end"
            and not b.stream
            and b.lane == opp
            and b.width == a.width
            and b.air in ("S", "H")
            and abs(b.time - a.time) < 0.008
        ]
        if not anchors:
            continue
        b = max(anchors, key=lambda q: q.confidence)
        ends = [
            q
            for q in ms
            if q.kind == "s_end"
            and q.lane == opp
            and q.width == a.width
            and q.air in ("S", "H")
            and 0.14 < q.time - a.time < 1.45
        ]
        if not ends:
            continue
        slots[a.time] = a, b, min(ends, key=lambda q: q.time)
    groups = []
    for t, s in sorted(slots.items()):
        if not groups or abs(t - groups[-1][-1][2].time) > 0.01 or s[0].lane != groups[-1][0][0].lane:
            groups.append([])
        groups[-1].append(s)
    return [g for g in groups if len(g) > 1]


def _gray_edge(f, t, b):
    # A FLICK shows a gray quarter at each end. Only measure the side
    # away from the simultaneous SLIDE, which can cover the other end.
    y = round(t * HZ)
    if y < 6 or y + 8 > len(f):
        return
    patch = f[y - 6 : y + 8]
    if b.lane == 0:
        patch = patch[:, ::-1]
    z = patch.reshape(len(patch), 16, COL, 3)[:, :, 2:-2].astype("i2")
    gray = ((z.min(3) > 62) & (z.max(3) < 170) & (np.ptp(z, 3) < 13)).mean(2).max(0)
    where = np.flatnonzero(gray > 0.7)
    if not len(where):
        return
    mask = np.split(where, np.where(np.diff(where) > 1)[0] + 1)[0]
    w = 4 * len(mask)
    if not 4 <= w <= 16:
        return
    x = int(mask[0])
    if x + w > 16 or x + w <= 16 - b.width:
        return
    return x if b.lane else 16 - x - w, w


def _down_arrow(v, t, m):
    # The rotating arrow can be anywhere between the air and floor planes.
    levels = np.arange(1.25, 4.5, 0.25)
    i, x, y, p, _ = airview.project(
        v, np.repeat(t, len(levels)), np.repeat(_center(m), len(levels)), levels
    )
    sig = airview.sample(
        v,
        i[:, :, None],
        x[:, :, None] + m.width * p[:, :, None] * np.linspace(-0.33, 0.33, 15),
        y[:, :, None],
    )
    return float((-sig[:, :9].mean((1, 2))).max())


def _sweep_template(f, times, clk, w, ticks):
    n = round(ticks / (clk.bpm * 8) * HZ)
    # Estimate one shape for repeated entries with the same width and
    # duration. Apply the inverse capture clock before averaging.
    samples = []
    for m in times:
        start = clk.stamp(m)
        rows = np.rint(
            [clk.recording_time(start + j * clk.bpm * 8 / HZ) * HZ for j in range(n + 1)]
        ).astype(int)
        if rows[0] < 0 or rows[-1] >= len(f):
            return
        img = f[rows]
        if m.lane:
            img = img[:, ::-1]
        samples.append(img)
    avg = np.median(np.stack(samples), axis=0).astype("u1")
    a = Marker(0.0, 0, w, "slide", 1.0)
    b = Marker(n / HZ, 16 - w, w, "s_end", 1.0)
    s = contours.measure(avg, a, b)
    if not s:
        return
    x = s.x
    if s.times[-1] >= b.time:
        return
    if np.mean(s.strength > 0.3) < 0.72 or abs(x[-1] - _center(b)) > 0.5 or abs(x[0] - _center(a)) > 2.6:
        return
    t = np.linspace(s.times[0], s.times[-1], n)
    z = np.interp(t, s.times, x)
    ctrl = contours.fit(a, b, t, z, np.full_like(z, w))
    seq = contours._relax([a, *ctrl, b], t, z, np.ones_like(z))
    return [(q.time, q.lane) for q in seq[1:-1]]


def _covered_sweeps(ms, f, v, bs, clk):
    spans = []
    for group in _half_rows(ms):
        seen = []
        level = []
        for a, b, c in group:
            e = next(
                (
                    z
                    for z in bs
                    if a.time + 0.08 < z.time < c.time - 0.08
                    and z.lane == b.lane
                    and z.width == b.width
                    and abs(z.level - 5) < 0.21
                ),
                None,
            )
            if e:
                seen.append(clk.stamp(c) - clk.stamp(e))
                level.append(b.air)
        if len(seen) < max(2, len(group) - 1) or np.ptp(seen) > 12:
            continue
        delay = round(np.median(seen) / 15) * 15
        pieces = []
        for a, b, c in group:
            tick = clk.stamp(c) - delay
            end = clk.recording_time(tick)
            loc = _gray_edge(f, end, b)
            if not a.time + 0.08 < end < c.time - 0.06 or not loc or _down_arrow(v, end, b) < 13:
                break
            pieces.append((a, b, c, tick, loc))
        if len(pieces) != len(group):
            continue
        q = group[-1][-1]
        close = next(
            (
                m
                for m in ms
                if q.time + 0.10 < m.time < q.time + 1.2
                and m.kind == "s_end"
                and m.lane == group[0][0].lane
                and m.width == q.width
                and m.air
                and not m.stream
            ),
            None,
        )
        if close is None:
            continue
        spans.append((pieces, close, all(q == "H" for q in level)))
    return spans


def _templates(f, ms, v, bs, clk):
    spans = _covered_sweeps(ms, f, v, bs, clk)
    starts = defaultdict(list)
    for pieces, q, _ in spans:
        for a, b, c, tick, loc in pieces:
            starts[(a.width, round((tick - clk.stamp(a)) / 15) * 15)].append(a)
        a = pieces[-1][2]
        starts[(a.width, round((clk.stamp(q) - clk.stamp(a)) / 15) * 15)].append(a)
    curves = {k: _sweep_template(f, g, clk, *k) for k, g in starts.items()}
    return spans, curves


def covered_sweeps(f, ms, v, bs, clk):
    """Recover coincident entries whose releases occur under a down arrow and FLICK."""
    spans, curves = _templates(f, ms, v, bs, clk)
    drop = set()
    new = []
    serial = max((m.stream for m in ms), default=0)

    def turns(a, ticks):
        return [
            (
                clk.recording_time(clk.stamp(a) + s * clk.bpm * 8),
                x if a.lane == 0 else 16 - a.width - x,
                a.width,
            )
            for s, x in curves.get((a.width, round(ticks / 15) * 15)) or ()
        ]

    for row, q, holds in spans:
        if any(not turns(a, tick - clk.stamp(a)) for a, b, c, tick, loc in row):
            continue
        if holds:
            # A camera skip can split a bar. Only propagate the family if
            # the other stems agree and the image supports a stationary rail.
            for a, b, c, tick, loc in row:
                if b.air != "S" or b.air_height != 80 or b.air_curve or b.stem_confidence < 0.9:
                    continue
                t = clk.recording_time(tick)
                if not any(abs(z.time - t) < 0.012 and z.lane == b.lane and z.width == b.width for z in bs):
                    times = t + np.arange(-0.012, 0.013, 0.001)
                    profile = elevation.focus(
                        v,
                        times,
                        np.full_like(times, b.lane),
                        np.full_like(times, b.width),
                        np.full_like(times, 5),
                    )
                    if profile.max() > 35 and profile[len(times) // 2] > 23:
                        b.air = "H"
                        b.air_confidence = 0.64
                        bs.append(elevation.ElevatedBar(t, b.lane, b.width, 5.0, 0.71))
                        bs.sort()
        for a, b, c, tick, loc in row:
            drop.update([id(a), id(c)])
            direct = turns(a, tick - clk.stamp(a))
            t = clk.recording_time(tick)
            for end0 in [
                replace(
                    c,
                    time=t,
                    air="DC",
                    air_confidence=0.70,
                    air_height=None,
                    stem_confidence=0.0,
                    confidence=0.70,
                ),
                c,
            ]:
                serial += 1
                ctrl = tuple((u - a.time, x, l) for u, x, l in direct)
                new.extend(
                    [
                        replace(a, stream=serial, recovered_controls=ctrl),
                        replace(end0, stream=serial),
                    ]
                )
            existing = False
            for p in ms:
                if abs(p.time - t) > 0.022:
                    continue
                if p.kind == "flick" and (p.lane, p.width) == loc:
                    existing = True
                if (
                    not p.stream
                    and not p.air
                    and (
                        (p.kind == "slide" and p.confidence < 0.75 and (p.lane, p.width) == loc)
                        or (
                            p.kind in ("tap", "ex")
                            and p.confidence < 0.68
                            and (p.lane, p.width) == (c.lane, c.width)
                        )
                    )
                ):
                    drop.add(id(p))
            if not existing:
                new.append(Marker(t, *loc, "flick", 0.72))
        a, b, _, tick, _ = row[0]
        c = row[-1][2]
        if tick - clk.stamp(a) > row[-1][3] - clk.stamp(row[-1][0]) + 15 and turns(
            c, clk.stamp(q) - clk.stamp(c)
        ):
            body = turns(a, tick - clk.stamp(a)) + turns(c, clk.stamp(q) - clk.stamp(c))
            serial += 1
            ctrl = tuple((u - a.time, x, l) for u, x, l in body)
            joint = replace(
                c,
                kind="s_step",
                air="",
                air_height=None,
                air_confidence=0.0,
                stem_confidence=0.0,
                stream=serial,
            )
            new.extend(
                [
                    replace(a, stream=serial, recovered_controls=ctrl),
                    joint,
                    replace(q, stream=serial),
                ]
            )
            drop.add(id(q))
    if new:
        ms[:] = [m for m in ms if id(m) not in drop] + new
        ms.sort(key=lambda m: (m.time, m.lane))


def wide_crossings(strip, markers, views, timing):
    """Disambiguate a full-width bloom over two smaller simultaneous heads."""
    groups = _slide_rows(markers)
    serial = max((m.stream for m in markers), default=0)
    count = None
    used = set()
    new = []
    for row, following in pairwise(groups):
        roots = [m for m in row if m.kind.endswith("slide")]
        ends = [m for m in following if m.kind == "s_end"]
        if len(ends) < 2 or any(m.stream for m in roots + ends):
            continue
        if len(roots) == 2 and len(ends) >= 3 and len(ends) % 2:
            half, full = sorted(roots, key=lambda m: m.width)
            if (
                full.width == 2 * half.width
                and _center(full) == 8
                and half.lane in (full.lane, full.lane + half.width)
            ):
                # Test the unobserved half against both the continuous
                # ridge and the number of active layers below.
                roots.append(replace(half, lane=16 - half.lane - half.width, confidence=0.61))
        if len(roots) != 3:
            continue
        a, w, b = sorted(roots, key=_center)
        if not (
            a.lane == w.lane
            and a.width == b.width
            and a.lane + a.width == b.lane
            and w.width == a.width + b.width
            and _center(w) == 8
        ):
            continue
        n = len(ends)
        end = ends[0].time
        if not 0.15 < end - a.time < 8:
            continue
        if count is None:
            count = counter.sequence(views)
            if count is None:
                return
        pulses = np.diff(count[(views.times >= a.time + 0.05) & (views.times < end - 0.018)])
        if np.sum(abs(pulses - n) < 0.12) < 3:
            continue
        ends.sort(key=_center)
        power = np.array([[steps.stroke(strip, head, tail) for tail in ends] for head in (a, w, b)])
        if n == 2 and min(power[0, 1], power[2, 0]) > 0.88 and power[1].max() < 0.42:
            heads = [b, a]
            pivot = None
        elif (
            n % 2
            and power[:, n // 2].min() > 0.84
            and np.max(np.delete(power, n // 2, axis=1)) < 0.78
            and all(_center(p) + _center(q) == 16 and p.width == q.width for p, q in zip(ends, ends[::-1]))
        ):
            # Several voices reach a single visible point; the outer
            # releases are on the far side of a sub-frame lateral jump.
            pivot = ends[n // 2]
            heads = [a] * (n // 2) + [w] + [b] * (n // 2)
        else:
            continue
        start = timing.stamp(a)
        tick = start + round((timing.tick(end) - start) / 30) * 30
        if abs(timing.recording_time(tick) - end) > 0.009:
            continue
        for head, tail in zip(heads, ends):
            serial += 1
            new.append(replace(head, stream=serial, straight_fan=True, recovered_controls=()))
            if pivot is not None:
                if pivot is not tail:
                    new.append(
                        Marker(
                            timing.recording_time(tick),
                            pivot.lane,
                            pivot.width,
                            "s_step",
                            0.67,
                            stream=serial,
                        )
                    )
                tail = replace(tail, time=timing.recording_time(tick + (0 if pivot is tail else 5)))
            new.append(replace(tail, stream=serial))
        used.update(map(id, roots + ends))
    if new:
        markers[:] = [m for m in markers if id(m) not in used] + new
        markers.sort(key=lambda m: (m.time, m.lane))


def _slide_rows(markers):
    groups = []
    for m in markers:
        if (
            m.timeline
            or m.exterior
            or m.inferred_duration
            or m.kind not in ("s_step", "s_end", "slide", "exslide")
        ):
            continue
        if not groups or m.time - groups[-1][0].time > 0.008:
            groups.append([])
        groups[-1].append(m)
    return groups


def _outside_ridge(f, a, k):
    # Select the outside ridge at a split. A third input can merge into the inside.
    rows = np.arange(round((a.time + 0.014) * HZ), round((k.time - 0.03) * HZ), 2)
    if rows[0] < 0 or rows[-1] >= len(f):
        return
    u = rows / HZ + 0.001
    img = f[rows].astype("f")
    img = (img + img[:, ::-1]) * 0.5
    crest, bg = contours.signal(img[:, :128], False)
    x = np.arange(128) / 16 + 1 / 32
    loc = (crest > 0.30).argmax(1)
    ix = (loc[:, None] + np.arange(-4, 11)).clip(0, 127)
    val = bg[np.arange(len(ix))[:, None], ix]
    base = np.maximum(0, np.max(val[:, [0, -1]], 1))
    w = np.maximum(0, val - base[:, None]) ** 1.6
    strong = (crest.max(1) > 0.30) & (w.sum(1) > 30)
    x0 = (w * x[ix]).sum(1) / np.maximum(0.001, w.sum(1))
    if strong.mean() < 0.73:
        return
    x0 = np.interp(u, u[strong], x0[strong])
    return u, x0


def _central_shape(f, a, left, piv, last):
    ridge = _outside_ridge(f, a, piv)
    if ridge is None:
        return
    t, x = ridge
    i = int(np.argmin(x))
    if t[i] >= left.time - 0.09 or abs(x[i] - piv.width / 2) > 0.14:
        return
    ctl = round(2 * np.interp(left.time, t, x)) / 2
    if ctl >= 8 or ctl <= 1 or (ctl - piv.width / 2) % 1:
        return
    prior = Marker(left.time, round(ctl - piv.width / 2), piv.width, "control", 0)
    target = np.interp(t, [left.time, piv.time], [ctl, 8])
    ok = t > left.time
    if np.median(abs(x[ok] - target[ok])) > 0.14:
        return
    keep = t < left.time - 0.003
    w = np.where(t <= t[i], np.minimum(2 * x, a.width), piv.width)
    bends = contours.fit(a, prior, t[keep], x[keep], w[keep])
    outer = contours._relax([a, *bends, prior], t[keep], x[keep], np.ones_like(x[keep]))[1:]
    s = contours.measure(f, piv, last)
    if s is None or s.strength.mean() < 0.6:
        return
    z = s.times
    if np.median(s.width) < 13:
        return
    c = (s.x > _center(last) + 0.46) & (s.x < 7.35)
    ix = c & (z > piv.time + 0.4 * (last.time - piv.time))
    if ix.sum() < 12:
        return
    rates = (s.x[ix] - _center(last)) / (last.time - z[ix])
    rate = np.median(rates)
    if rate <= 0 or np.median(abs(rates - rate)) > 0.11:
        return
    turn = last.time - (8 - _center(last)) / rate
    mid = (z > piv.time + 0.38) & (z < turn - 0.03)
    if mid.sum() < 28 or (abs(s.x[mid] - 8) < 0.3).mean() < 0.94:
        return
    # Recover expansion of the blue body, even when the cyan crest stays still.
    rays = np.arange(round((piv.time + 0.011) * HZ), round((piv.time + 0.22) * HZ))
    lum = f[rays, :, 0].astype("f")
    tied = (lum[:, :128] + lum[:, ::-1][:, :128]) / 2
    threshold = np.maximum(59, tied[:, 101:122].max(1) * 0.4)
    hot = tied > threshold[:, None]
    edge = 128 - hot.argmax(1)
    if np.median(edge[-24:]) < 106:
        return
    width = np.maximum.accumulate(np.clip(16 * edge / np.median(edge[-24:]), 2, 16))
    clock = rays / HZ + 0.001
    q = np.where(width > 15.81)[0][0]
    peak = Marker(float(clock[q]), 0, 16, "control", 0)
    inner = contours.fit(piv, peak, clock[:q], np.full(q, 8.0), width[:q])
    close = Marker(float(turn), 0, 16, "control", 0)
    return outer, [*inner, peak, close]


def central_merge(f, ms, v):
    """A symmetric split meets two more entries, then opens into a wide ribbon."""
    r = _slide_rows(ms)
    serial = max((m.stream for m in ms), default=0)
    extra = []
    gone = set()
    for left, inner, middle, end in zip(r, r[1:], r[2:], r[3:], strict=False):
        if list(map(len, [left, inner, middle, end])) != [1, 2, 1, 2]:
            continue
        src = left[0]
        piv = middle[0]
        b, c = inner
        y, z = end
        if (
            not all(m.kind.endswith("slide") for m in [src, b, c])
            or piv.kind != "s_step"
            or y.kind != z.kind
            or y.kind != "s_end"
        ):
            continue
        if any(m.stream or m.air for m in [src, piv, *inner, *end]):
            continue
        if (
            _center(src) != 8
            or _center(piv) != 8
            or _center(b) + _center(c) != 16
            or _center(y) + _center(z) != 16
        ):
            continue
        if piv.width != b.width or c.width != b.width or src.width != y.width or z.width != y.width:
            continue
        if min(b.time - src.time, piv.time - b.time, y.time - piv.time) < 0.52:
            continue
        if any(steps.stroke(f, m, piv) < 0.8 for m in (b, c)):
            continue
        vals = counter.sequence(v)
        if vals is None:
            continue
        if any(
            np.sum(abs(np.diff(vals[(v.times > a.time + 0.07) & (v.times < d.time - 0.018)]) - 2) < 0.15)
            < 3
            for a, d in [(src, b), (piv, y)]
        ):
            continue
        pair = _central_shape(f, src, b, piv, y)
        if not pair:
            continue
        approach, open0 = pair

        def flip(turns):
            return [replace(q, lane=16 - q.lane - q.width) for q in turns]

        # The two voices occupy one image through the wide section. Retain
        # a continuation per onset and flag the ownership for manual review.
        for a, pre, post, tail in [
            (src, approach, open0, y),
            (src, flip(approach), [], None),
            (b, [], open0, z),
            (c, [], [], None),
        ]:
            serial += 1
            ctrl = tuple((float(q.time - a.time), q.lane, q.width) for q in [*pre, *post])
            extra.append(
                replace(a, stream=serial, recovered_controls=ctrl, confidence=min(a.confidence, 0.7))
            )
            extra.append(replace(piv, kind="s_step" if tail else "s_end", stream=serial))
            if tail:
                extra.append(replace(tail, stream=serial))
        gone.update(map(id, [src, piv, *inner, *end]))
    if extra:
        ms[:] = sorted([m for m in ms if id(m) not in gone] + extra, key=lambda m: (m.time, m.lane))
