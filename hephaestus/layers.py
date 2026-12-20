"""Separate unison SLIDEs using counter cadence and the visible bridges between stems."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from . import contours, counter, folds, returns
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _bridges(signal, x0, x1, start, stop):
    # Fit a moving diagonal across the dark gap between two stationary stems.
    lo = max(0, round(start * HZ))
    hi = min(len(signal), round(stop * HZ))
    rows = signal[lo:hi]
    x = (x0 + x1) * 0.5
    width = x1 - x0
    band = rows[:, round(x * COL) - 2 : round(x * COL) + 2]
    middle = band.mean(1)
    peaks = find_peaks(middle, height=45, prominence=33, distance=27)[0]
    for center in peaks:
        a = center - 66
        b = center + 66
        if a < 0 or b > len(rows):
            continue
        cols = np.arange(round((x0 + width * 0.2) * COL), round((x1 - width * 0.2) * COL), 2)
        image = rows[a:b, cols]
        ids = abs(np.arange(a, b)[:, None] - center) < 55
        power = np.maximum(image - 35, 0) * ids
        support = power.max(0) > 18
        if support.mean() < 0.87:
            continue
        weights = power[:, support] ** 1.7
        xx = (cols[support] + 0.5) / COL
        yy = (np.arange(a, b)[:, None] * weights).sum(0) / weights.sum(0)
        slope, offset = np.polyfit(xx, yy, 1)
        if (
            np.max(abs(slope * xx + offset - yy)) > 2.1
            or abs(slope * width) < 22
            or abs(slope * width) > 132
        ):
            continue
        ts = (np.array([x0, x1]) * slope + offset + lo) / HZ + 0.001
        yield float(min(ts)), float(max(ts)), int(slope < 0)


def _switchbacks(f, group, n):
    left, right = sorted(group, key=lambda p: p.head.lane)
    start = left.head.time
    stop = left.points[-1].time
    mid = _center(left.points[-1])
    w = left.head.width
    x0, x1 = _center(left.head), _center(right.head)
    if not x0 < mid < x1 or abs(x1 + x0 - 2 * mid) > 0.15 or w != right.head.width or x1 - x0 <= w + 1.5:
        return
    if any(
        p.points[-1].air
        or p.air_path
        or p.points[-1].width < 8
        or any(q.kind != "control" for q in p.points[:-1])
        for p in group
    ):
        return
    if any(p.head.lane < 0 or p.head.lane + p.head.width > 16 for p in group):
        return
    first = round(start * HZ)
    last = round(stop * HZ)
    if first < 0 or last > len(f):
        return
    b, g, r = np.moveaxis(f[first:last].astype("i2"), 2, 0)
    cyan = np.minimum(g, b) - r
    routes = list(_bridges(cyan, x0, x1, 0, max(0, stop - start - 0.16)))
    if len(routes) != n - 2:
        return
    after = routes[-1][1] + start
    candidates = []
    for p in group:
        stroke = contours.measure(f, p.head, p.points[-1], prior=[p.head, *p.points], weight=0.30)
        if stroke is None:
            continue
        use = (
            (stroke.strength > 0.38)
            & (stroke.times > after)
            & (abs(stroke.x - mid) > 0.65)
            & (abs(stroke.x - mid) < (x1 - x0) * 0.45)
        )
        if use.sum() < 18:
            continue
        distance = abs(stroke.x[use] - mid)
        duration = (stop - stroke.times[use]) / distance * abs(_center(p.head) - mid)
        t = stop - np.median(duration)
        err = abs(duration - (stop - t))
        if np.median(err) > 0.094 or t < after - 0.03 or t > stop - 0.1:
            continue
        candidates.append((np.median(err), t))
    if not candidates:
        return
    when = float(min(candidates)[1])
    children = []
    for p in (left, right):
        p.points = [Marker(when, p.head.lane, w, "control", 0), p.points[-1]]
    for u, v, side in routes:
        a, b = (left, right) if side == 0 else (right, left)
        turn = [
            Marker(u + start, a.head.lane, w, "control", 0),
            Marker(v + start, b.head.lane, w, "control", 0),
        ]
        children.append(replace(a, points=[*turn, *b.points], stacked=True))
    return children


def _overlaid_cap(strip, group, times, count):
    """An outgoing head and an incoming tail can look like a second, wider tail."""
    cross, wide = sorted(group, key=lambda p: p.points[-1].width)
    a, b = cross.head, cross.points[-1]
    c, d = wide.head, wide.points[-1]
    if (
        not a.width == b.width == c.width == 8
        or d.width != 16
        or a.lane + c.lane != 8
        or b.lane != c.lane
        or d.confidence >= 0.75
        or b.confidence < 0.92
        or c.confidence >= a.confidence
        or wide.air_path
        or d.air
        or b.air
        or not 0.37 < d.time - c.time < 1.4
    ):
        return
    i, j = np.searchsorted(times, [c.time + 0.29, d.time - 0.025])
    jumps = np.diff(count[i:j])
    pulses = jumps[jumps > 0.55]
    if len(pulses) < 2 or np.any(abs(pulses - 1) > 0.08):
        return
    # Search for a second cyan ridge on the side opposite the
    # arriving centerline. If it persists, the two paths may actually be separate.
    y = np.rint(np.linspace(c.time + 0.013, min(c.time + 0.115, d.time), 40) * HZ).astype(int)
    f = strip[y].astype(float)
    if c.lane == 0:
        f = f[:, ::-1]
    blue, green, red = np.moveaxis(f, 2, 0)
    light = (green - 0.33 * red > 158) & (blue > 140)
    if (
        light[:, 6 * COL : 10 * COL].any(1).mean() > 0.57
        and light[:, 11 * COL : 14 * COL].any(1).mean() < 0.1
    ):
        return wide


def _resolve_edges(strip, notes, times, count):
    """Remove redundant connections between coincident rows of caps."""
    groups = defaultdict(list)
    for p in notes:
        if (
            not p.kind.endswith("slide")
            or not p.points
            or p.inferred_parent
            or p.no_line
            or p.head.exterior
            or p.head.stream
            or p.stacked
            or p.shared_steps
            or any(q.kind != "control" for q in p.points[:-1])
        ):
            continue
        a, b = p.head, p.points[-1]
        if 0.18 < b.time - a.time < 3:
            groups[a.time, b.time].append(p)
    remove = set()
    for (t, u), group in groups.items():
        if len(group) == 2 and all(p.kind == "exslide" for p in group):
            wide = _overlaid_cap(strip, group, times, count)
            if wide and any(
                q.kind.endswith("slide")
                and abs(q.head.time - u) < 0.006
                and q.head.width == 8
                and q.head.lane != wide.head.lane
                and not q.head.exterior
                for q in notes
            ):
                remove.add(id(wide))
        if len(group) > 3:
            corrected = folds.resolve(strip, group, times, count)
            if corrected:
                remove.update(map(id, group))
                notes.extend(corrected)
        if len(group) != 3:
            continue
        heads = Counter((p.head.lane, p.head.width) for p in group)
        ends = Counter((p.points[-1].lane, p.points[-1].width) for p in group)
        if len(heads) != 2 or len(ends) != 2:
            continue
        candidates = [
            p
            for p in group
            if heads[p.head.lane, p.head.width] == 2 and ends[p.points[-1].lane, p.points[-1].width] == 2
        ]
        if len(candidates) != 1:
            continue
        p = candidates[0]
        if p.air_path or p.points[-1].air:
            continue
        i, j = np.searchsorted(times, [t + 0.05, u + 0.065])
        steps = np.diff(count[max(0, i - 1) : j])
        pulses = steps[steps > 0.5]
        # Both caps and an interior pulse must agree. The two surviving
        # edges still account for every observed start and end exactly once.
        if len(pulses) >= 3 and np.all(abs(pulses - 2) < 0.1):
            remove.add(id(p))
    if remove:
        notes[:] = [p for p in notes if id(p) not in remove]


def _rising_stack(notes, views, count, timing):
    """Use the three successive sustain counts around a rising center stem."""
    times = views.times
    for p in list(notes):
        if (
            not p.inferred_rail
            or len(p.air_path) != 1
            or not p.kind.endswith("slide")
            or not p.points
            or p.stacked
            or p.head.exterior
            or p.head.timeline
            or p.head.stream
            or p.head.branch_confidence < 0.5
        ):
            continue
        a, b, q = p.head, p.points[-1], p.air_path[0]
        if (
            not q.control
            or q.height < 200
            or b.air_curve
            or b.air != "S"
            or _center(b) != 8
            or _center(q) != 8
            or min(b.time - a.time, q.time - b.time) < 1.1
        ):
            continue
        n = counter.layers(times, count, a.time, b.time)
        if n < 3:
            continue
        # Look for a clean cutoff across several depths. A high, bright
        # unison stem can stay visible later than a width-only estimate.
        lo, hi = np.searchsorted(times, [q.time - 0.19, q.time + 0.43])
        lit = (views.signal[lo:hi, 58:160, 126:130].max(2) > 25).mean(1)
        ends = np.flatnonzero(lit < 0.14)
        if (
            len(ends) < 2
            or ends[0] < 4
            or np.mean(lit[: ends[0]] > 0.81) < 0.88
            or ends[1] != ends[0] + 1
        ):
            continue
        cut = float(times[lo + ends[0]])
        if timing:
            end_tick = timing.stamp(b) + round((timing.tick(cut) - timing.stamp(b)) / 240) * 240
            beat = timing.recording_time(end_tick)
            if abs(beat - cut) < 0.026:
                cut = beat
        if cut <= b.time + 1:
            continue
        # A pair of adjacent HUD updates can represent the same chord.
        first, last = np.searchsorted(times, [b.time + 0.4, cut - 0.025])
        idx = np.flatnonzero(np.diff(count[first:last]) > 0.5) + first + 1
        if len(idx) < 5:
            continue
        impulses = np.split(idx, np.flatnonzero(np.diff(times[idx]) > 0.057) + 1)
        observed = [count[g[-1]] - count[g[0] - 1] for g in impulses]
        if len(observed) < 5 or np.mean(abs(np.asarray(observed) - n) < 0.15) < 0.8:
            continue
        following = [
            z
            for z in notes
            if z is not p
            and abs(z.head.time - a.time) < 0.008
            and z.points
            and z.points[-1].time > cut + 1.1
        ]
        if not following or any(a.time + 0.01 < z.head.time < cut + 1.05 for z in notes):
            continue
        after = counter.layers(
            times, count, cut + 0.03, min(cut + 2.8, min(z.points[-1].time for z in following))
        )
        if after != len(following) or not 2 <= n - after <= 12:
            continue
        if sum(z.head is a for z in notes) != 1:
            continue
        p.air_path = [replace(q, time=cut)]
        p.stacked = True
        notes.extend(replace(p, air_path=p.air_path.copy()) for _ in range(n - after - 1))


def _merged_hold(f, p, m, ts, count):
    a, b = p.head, p.points[-1]
    # Both approaching lines must remain individually visible for a
    # portion of the path, and both actions must count on every release.
    samples = np.linspace(a.time + 0.013, b.time - 0.013, 75)
    x, _ = contours.project([a, *p.points], samples)
    keep = abs(x - 8) > 0.48
    if keep.sum() < 9:
        return
    ix = np.rint(x[keep] * COL - 0.5).astype(int)
    iy = np.rint(samples[keep] * HZ).astype(int)
    for xx in (ix, 16 * COL - 1 - ix):
        blue, green, red = f[iy, xx].astype(float).T
        if np.mean((green - 0.33 * red > 155) & (blue > 145)) < 0.73:
            return
    if not all(
        np.interp(q.time + 0.133, ts, count) - np.interp(q.time + 0.012, ts, count) >= 1.85
        for q in p.air_path
    ):
        return
    controls = [replace(q, lane=16 - q.lane - q.width) for q in p.points[:-1]]
    return replace(p, head=m, points=[*controls, b], air_path=list(p.air_path), stacked=True)


def _shared_release(f, high, ps, markers, view, hits):
    """Check an apparently single centered tail for a second incoming path."""
    by_time = defaultdict(list)
    for p in ps:
        if p.kind.endswith("slide") and p.points:
            by_time[p.head.time, p.points[-1].time].append(p)
    for (start, stop), paths in by_time.items():
        if len(paths) != 1 or not 0.30 < stop - start < 1.7:
            continue
        p = paths[0]
        a, b = p.head, p.points[-1]
        if (
            p.stacked
            or p.inferred_parent
            or p.no_line
            or p.shared_steps
            or b.air not in ("H", "S")
            or _center(b) != 8
            or a.exterior
            or b.exterior
            or a.timeline
            or b.timeline
            or a.stream
            or b.stream
            or b.air_curve
            or any(q.kind != "control" for q in p.points[:-1])
        ):
            continue
        i, j = np.searchsorted(view.times, [start + 0.046, stop - 0.027])
        jumps = np.diff(hits[i:j])
        pulses = jumps[jumps > 0.7]
        if len(pulses) < 3 or not np.all(abs(pulses[:2] - 2) < 0.1):
            continue
        if b.air == "H" and len(p.air_path) >= 2 and (a.lane == 8 or a.lane + a.width == 8):
            # Unpaired SLIDE heads survive the first pass as taps. Transfer
            # that head instead of adding a second event at its position.
            taps = [
                q
                for q in ps
                if q.head.time == start
                and q.head.kind == a.kind
                and q.kind in ("tap", "ex")
                and not q.air_path
                and not q.head.air
                and q.head.width == a.width
                and q.head.lane + a.lane + a.width == 16
                and not q.head.stream
                and not q.head.exterior
                and not q.head.timeline
                and q.head.confidence > 0.55
            ]
            if len(taps) != 1:
                continue
            twin = _merged_hold(f, p, taps[0].head, view.times, hits)
            if twin:
                ps[ps.index(taps[0])] = twin
                p.stacked = True
        elif (
            b.air == "S"
            and b.air_height == 80
            and not p.air_path
            and a.width == 16
            and len(p.points) == 1
            and len(pulses) >= 4
            and np.all(abs(pulses - 2) < 0.1)
        ):
            # A second, coincident full-width SLIDE is invisible until the
            # two airborne branches diverge. Require the tiled down chord.
            rows = defaultdict(list)
            for m in markers:
                if (
                    0.22 < m.time - stop < 1.2
                    and m.kind in ("tap", "ex")
                    and m.air == "DC"
                    and not m.exterior
                    and not m.timeline
                ):
                    rows[m.time].append(m)
            for row in rows.values():
                if sorted((m.lane, m.width) for m in row) != [(0, 8), (8, 8)]:
                    continue
                arcs = returns._level_split(view, high, b, row[0])
                if arcs:
                    p.air_path, other = arcs
                    p.inferred_rail = True
                    p.stacked = True
                    ps.append(replace(p, air_path=other))
                    break


def restore(f, ps, views, markers=(), orphan=None, *, high=None, timing=None):
    if markers and orphan is not None:
        _coincident_steps(f, ps, markers, orphan)
    _unison(ps, views)
    times = views.times
    count = counter.sequence(views)
    if count is None:
        return
    short = defaultdict(list)
    for p in ps:
        if (
            p.kind.endswith("slide")
            and p.points
            and not p.no_line
            and not p.stacked
            and not p.inferred_parent
        ):
            short[id(p.head), id(p.points[-1])].append(p)
    for paths in short.values():
        if len(paths) != 1:
            continue
        first = paths[0]
        expanded = _short_forks(f, first, times, count)
        if expanded:
            first.points = expanded[0].points
            first.stacked = True
            ps.extend(expanded[1:])
    groups = defaultdict(list)
    for p in ps:
        if not p.points or not p.kind.endswith(("slide", "hold")) or p.inferred_parent:
            continue
        a, b = p.head, p.points[-1]
        if b.time - a.time < 0.37:
            continue
        groups[round(a.time * 300), round(b.time * 300), b.lane, b.width].append(p)
    for group in groups.values():
        a, b = group[0].head, group[0].points[-1]
        if len(group) == 2 and all(p.kind.endswith("slide") for p in group) and b.time - a.time > 1.4:
            n = counter.layers(times, count, a.time, b.time)
            if a.lane < 0 or a.lane + a.width > 16:
                continue
            if any(p.head.exterior or p.head.stream for p in group):
                continue
            if n == 4 and group[0].head is group[1].head:
                voices = list(_four_voices(f, group))
                if len(voices) == 4:
                    ps[:] = [p for p in ps if p is not group[0] and p is not group[1]]
                    ps.extend(voices)
                    continue
            if 2 < n <= 8:
                additions = _switchbacks(f, group, n)
                if additions:
                    ps.extend(additions)
    if high is not None:
        returns.split_landings(views, high, ps, markers, count)
        _shared_release(f, high, ps, markers, views, count)
    _resolve_edges(f, ps, times, count)
    _rising_stack(ps,views,count,timing)


def _unison(notes, views):
    # If two independent ground branches arrive in each position of a
    # stationary AIR chord, a regular double count can resolve both stems.
    candidates = defaultdict(list)
    for p in notes:
        if p.kind.endswith("slide") and p.points and not p.inferred_parent:
            tail = p.points[-1]
            if tail.kind == "s_end" and not tail.height_edits and not tail.air_curve and not tail.exterior:
                candidates[round(tail.time * HZ)].append(p)
    count = None
    for group in candidates.values():
        active = [p for p in group if p.air_path]
        if len(active) < 2 or len(group) != len(active) * 2:
            continue
        pairs = []
        for p in active:
            m = p.points[-1]
            if (
                m.air not in ("H", "S")
                or p.air_height != 80
                or any((a.lane, a.width, a.height) != (m.lane, m.width, 80) for a in p.air_path)
            ):
                break
            others = [
                q
                for q in group
                if not q.air_path
                and not q.points[-1].air
                and (q.points[-1].lane, q.points[-1].width) == (m.lane, m.width)
            ]
            if len(others) != 1:
                break
            pairs.append((p, others[0]))
        if len(pairs) != len(active) or len({id(q) for p, q in pairs}) != len(pairs):
            continue
        if count is None:
            count = counter.sequence(views)
            if count is None:
                return
        start = active[0].points[-1].time
        stop = min(start + 1.1, min(p.air_path[-1].time for p in active))
        if counter.layers(views.times, count, start, stop) != len(group):
            continue
        for p, q in pairs:
            q.points = [*q.points[:-1], p.points[-1]]
            q.air_path = list(p.air_path)
            q.stacked = True


def _oscillation(strip, head, tail):
    w = head.width
    if w * 4 != 16 or (head.lane, head.width) != (tail.lane, tail.width) or _center(head) != 8:
        return
    j = round(head.time * HZ)
    if j < 0 or round(tail.time * HZ) > len(strip):
        return
    image = strip[j : round(tail.time * HZ)]
    b, g, r = np.moveaxis(image.astype("f"), 2, 0)

    def mirrored(x):
        return 0.5 * (x[:, :128] + x[:, :127:-1])

    blue = mirrored(b)
    rows = mirrored(g)
    signal = blue[:, 115:126].mean(1) - blue[:, :36].mean(1)
    highs = find_peaks(signal, prominence=23)[0]
    lows = find_peaks(-signal, prominence=23)[0]
    # Consecutive peaks form a train of inward pulses. The inverse
    # uses the projected image, never the song's identity.
    if len(highs) < 14 or len(lows) < 10:
        return
    signals = np.split(highs, np.where(np.diff(highs) > 36)[0] + 1)
    pulses = max(signals, key=len)
    if (
        len(pulses) < 13
        or not 0.62 * len(image) < pulses[0] < 0.96 * len(image)
        or pulses[-1] < 0.89 * len(image)
    ):
        return
    bound = np.searchsorted(lows, pulses)
    if bound.max() >= len(lows) or not (np.diff(bound) == 1).all():
        return
    bottoms = lows[bound]
    if np.median(np.diff(pulses[:7])) < 1.75 * np.median(np.diff(pulses[-6:])):
        return
    begin = round(pulses[0] - np.median(np.diff(pulses[:3])) * 0.5)
    finish = bottoms[-1]
    if begin < 300 or finish >= len(image) - 6:
        return
    # Verify the earlier four diverging rails.
    samples = np.arange(round(begin * 0.44), round(begin * 0.96), 6)
    raw = rows[samples] - 0.2 * mirrored(r[samples])
    for distance in (2, 6):
        pos = np.rint((8 - distance * samples / begin) * COL - 0.5).astype(int)
        vals = raw[np.arange(len(samples))[:, None], pos[:, None] + np.arange(-3, 4)]
        if np.mean(vals.max(1) > 159) < 0.74:
            return
    # Interpolate the boundaries where the period changes by looking
    # at successive extrema on both sides.
    vertices = np.r_[begin, np.c_[pulses, bottoms].ravel()]
    amplitude = []
    inner = []
    for a, b1, c in zip(vertices[::2], pulses, bottoms):
        dur = (c - a) * 0.5
        band = blue[b1]
        profile = rows[b1] - 0.2 * mirrored(r[b1 : b1 + 1])[0]
        bright = np.argmax(profile[24:90]) + 24
        # The fastest reversals can be narrower than two time samples.
        x = (bright + 0.5) / COL
        depth = round(x - w * 0.5)
        if dur < 5 or depth < 1:
            depth = round(np.clip(6.5 - (band[:36].mean() / 13), 1, 4))
        border = band[110:126].mean()
        width = round(np.clip((border - 126) / 28, 0, 2)) + 1
        if not 1 <= depth <= 4:
            return
        amplitude.append(depth)
        inner.append(width)
    return vertices, np.array(amplitude), np.array(inner)


def _four_voices(strip, group):
    first = group[0]
    a, b = first.head, first.points[-1]
    if b.air or any(p.air_path or any(m.kind != "control" for m in p.points[:-1]) for p in group):
        return
    sample = _oscillation(strip, a, b)
    if sample is None:
        return
    t, amp, wide = sample
    rates = median_filter(np.diff(t[::2]), size=3, mode="nearest")
    cuts = np.r_[0, np.flatnonzero(np.diff(rates) < -2) + 1, len(rates)] * 2
    index = np.arange(len(t))
    matrix = np.stack(
        [np.ones(len(t)), *[np.clip(index - low, 0, high - low) for low, high in pairwise(cuts)]],
        axis=1,
    )
    q = np.linalg.lstsq(matrix, t.astype(float), rcond=None)[0]
    fitted = matrix @ q
    err = np.abs(t - fitted)
    if np.median(err) > 0.6 or q[1:].min() < 1.15:
        return
    # Lift and pinch are the result of a single alternating displacement.
    w = median_filter(wide, 3, mode="nearest")
    dx = np.zeros(len(t), int)
    dx[1::2] = median_filter(amp, 3, mode="nearest")
    extent = np.zeros(len(t), int)
    extent[1::2] = w
    if a.time + (fitted[-1] + 0.7) / HZ >= b.time:
        return
    for origin in [0, 4, 8, 12]:
        controls = []
        for ti, d, e in zip(fitted, dx, extent):
            if origin in (0, 12):
                x = origin + int(d) * (1 if origin == 0 else -1)
                wd = 4
            else:
                x = origin - int(e)
                wd = 4 + 2 * int(e)
            controls.append(Marker(a.time + float((ti + 0.7) / HZ), x, wd, "control", 0))
        yield replace(first, points=[*controls, b], stacked=True)


def _short_forks(f, p, ts, count):
    a = p.head
    b = p.points[-1]
    duration = b.time - a.time
    if a.width != 2 or a.width != b.width or a.lane != b.lane or not 0.072 < duration < 0.31:
        return
    if (
        a.stream
        or a.recovered_controls is not None
        or b.kind != "s_end"
        or any(m.kind != "control" for m in p.points[:-1])
    ):
        return
    if a.exterior or b.exterior or b.air_curve or b.height_edits or b.inferred_duration:
        return
    x = _center(a)
    dist = a.width * 2
    if x < dist or x + dist > 16:
        return
    j = round(a.time * HZ)
    if j < 0 or b.time * HZ > len(f):
        return
    img = f[j : round(b.time * HZ), round((x - dist) * COL) : round((x + dist) * COL)]
    if len(img) < 36:
        return
    blue, g, r = np.moveaxis(img.astype("f"), 2, 0)
    val = np.minimum(blue, g)
    z = np.clip(np.minimum((val - r - 8) / 55, (val - 52) / 64), 0, 1)
    half = z.shape[1] // 2
    u = z[:, half:]
    v = z[:, half - 1 :: -1]
    reach = (np.minimum(u, v) * (np.arange(half) + 0.5)[None, :]).max(1) / COL
    size = np.minimum(u.sum(1), v.sum(1)) / COL
    massive = np.flatnonzero((reach > dist * 0.85) & (size > dist * 0.76))
    radius = dist - a.width / 2
    if len(massive) >= 3:
        mode = 4
        if massive[-1] > len(z) * 0.53:
            return
    else:
        mode = 3
    cut = len(z) // 2
    first = reach[:cut]
    last = reach[cut:]
    if min(first.max(), last.max()) < dist * 0.76 or np.mean(reach > dist * 0.7) < 0.17:
        return
    du = round(0.006 * HZ)
    clusters = np.flatnonzero(reach > 0.72 * dist)
    firstgap = np.where(np.diff(clusters) > du)[0]
    if not len(firstgap):
        return
    # Vote from nearby rolling hit groups, independent of strip geometry.
    delta = np.diff(count)
    pts = ts[1:]
    valid = (
        (pts > a.time + 0.043) & (pts < a.time + min(0.150, duration + 0.027)) & (abs(delta - mode) < 0.39)
    )
    if not valid.any():
        return
    mask = np.arange(len(z)) > (cut - 2) if mode == 4 else np.arange(len(z)) < cut + 2
    clean = (size > 1.2) & (size < 2.55) & (reach > 1.5) & mask
    if clean.sum() < 8:
        return
    # Spatial median of the cyan body on either side.
    xx = (np.arange(half) + 0.5) / COL
    weights = np.minimum(u, v)
    center = (weights * xx).sum(1) / weights.sum(1).clip(0.0001)
    crest = np.maximum(reach - a.width / 2, 0)
    measure = np.where(size > 1.72, center, crest + 0.18)
    maximum = np.where(mask, measure, -np.inf)
    ttop = (
        round(float(np.median(np.flatnonzero((maximum > radius - 0.12) & clean))))
        if np.any((maximum > radius - 0.12) & clean)
        else int(maximum.argmax())
    )
    # Fit the measured round opening once in both directions.
    steps = np.r_[np.arange(radius), radius]
    u0 = np.flatnonzero(clean) + 0.65 - ttop
    y = measure[clean]
    halfperiod = (len(z) * 0.5 if mode == 3 else len(z) - cut) * 0.5

    def smooth(z):
        at = np.r_[0, z]
        gaps = np.diff(at)
        delta = np.interp(abs(u0), at, steps[::-1], right=0) - y
        return np.r_[delta, np.minimum(0, gaps - 0.75), np.diff(gaps) * 0.06, (z[-1] - halfperiod) * 0.45]

    initial = halfperiod * (np.linspace(1 / radius, 1, round(radius)) ** 0.59)
    sol = least_squares(smooth, initial, loss="soft_l1", f_scale=0.14, max_nfev=40).x
    if np.min(np.diff(np.r_[0, sol])) < 0.6:
        return
    wide = mode == 4
    box = np.flatnonzero((reach > dist * 0.72) & (~mask))
    if not len(box):
        return
    opacity1 = val[mask, :half].mean()
    opacity2 = val[mask, half:].mean()
    first_sign = -1 if opacity1 > opacity2 else 1
    result = []
    for order in range(mode):
        sign = (-1 if order < 2 else 1) if wide else (first_sign if order == 0 else order * 2 - 3)
        t = []

        def knot(row, lane, ls=t):
            if 0.35 < row < duration * HZ - 0.3:
                ls.append(Marker(float(a.time + row / HZ), int(lane), a.width, "control", 0))

        for s in (-1, 1):
            for x0, lag in zip(steps[:-1], sol[::-1]):
                knot(ttop + s * lag, a.lane + sign * x0)
        knot(ttop, a.lane + sign * radius)
        if wide:
            gap = np.clip((box[-1] - box[0]) * 0.40, 1.6, 6)
            x1 = order * a.width
            knot(box[0] - gap + 0.4, a.lane)
            knot(box[0] + 0.7, a.lane - radius + x1)
            knot(box[-1] + 0.7, a.lane - radius + x1)
            knot(box[-1] + gap + 0.9, a.lane)
        elif order:
            peak = int(np.where(~mask, reach, -1).argmax())
            knot(peak - 3, a.lane)
            knot(peak + 0.7, a.lane + sign * radius)
        t.sort(key=lambda m: m.time)
        if any(q.time - z.time < 0.001 for z, q in pairwise(t)):
            return
        result.append(replace(p, points=[*t, b], stacked=True))
    return result


def _width_wave(f, a, b):
    if a.lane != b.lane or a.width != b.width or a.width < 3:
        return
    n = round((b.time - a.time) * HZ)
    if not 32 <= n <= 390:
        return
    j = round(a.time * HZ)
    if j < 0 or j + n > len(f):
        return
    block = f[j : j + n, a.lane * COL : (a.lane + a.width) * COL].astype("f")
    if block.shape[1] < 40:
        return
    blue, _, r = np.moveaxis(block, 2, 0)
    glow = np.minimum(blue - r - 10, blue * 0.7)
    val = np.maximum(glow[:, 3:14].mean(1), glow[:, -14:-3].mean(1))
    phase = (np.arange(n) + 0.5) / n
    margin = 5
    best = None
    for i in range(2, min(14, n // 6) + 1):
        target = abs((phase * i) % 1 - 0.5) * 2
        profile = val[margin:-margin]
        xi = target[margin:-margin]
        if profile.std() < 8:
            break
        corr = np.corrcoef(profile, xi)[0, 1]
        if best is None or corr > best[0]:
            best = (corr, i, target)
    if best is None:
        return
    strength, count, x = best
    if strength < 0.79:
        return
    if np.mean(glow[margin:-margin, a.width * 8 - 3 : a.width * 8 + 4] > 35) < 0.7:
        return
    # Both edges must recede in phase, with no lateral motion of the centerline.
    samples = np.flatnonzero((x < 0.17) & (np.arange(n) > 4) & (np.arange(n) < n - 5))
    if len(samples) < 2:
        return
    run = np.median(glow[samples], 0)
    if run[2:10].mean() > 27 or run[-10:-2].mean() > 27:
        return
    l = int(np.argmax(run > 31))
    rr = int(np.argmax(run[::-1] > 31))
    if abs(l - rr) > 7:
        return
    diff = round((l + rr) / (2 * COL))
    if diff < 1 or 2 * diff >= a.width:
        return
    controls = []
    for k in range(1, count * 2):
        x0 = diff if k % 2 else 0
        controls.append(
            Marker(
                a.time + (b.time - a.time) * k / (2 * count), a.lane + x0, a.width - 2 * x0, "control", 0
            )
        )
    return controls


def _step_grid(ms, p, q):
    start = p.head
    end = p.points[-1]
    limit = max(end.time, q.points[-1].time)
    rows = defaultdict(list)
    for m in ms:
        if (
            not m.exterior
            and m.kind in ("s_step", "s_end")
            and start.time + 0.02 < m.time < limit + 0.009
            and not m.stream
        ):
            rows[round(m.time * HZ / 2)].append(m)
    cols = []
    common = 0
    separate = 0
    for row in rows.values():
        span = [
            (a, b)
            for a in row
            for b in row
            if a.lane + b.lane + a.width == 16 and a.width == b.width and a.lane <= b.lane
        ]
        if not span:
            continue
        left, right = max(span, key=lambda v: v[0].confidence + v[1].confidence)
        cols.append((left, right))
        if left is right:
            common += 1
        else:
            separate += 1
    if common < 3 or separate < 3:
        return
    if cols[-1][0].kind != "s_end" or cols[-1][1].kind != "s_end":
        return
    if abs(cols[-1][0].time - limit) > 0.012:
        return
    return cols


def _coincident_steps(f, ps, ms, orphan):
    groups = defaultdict(list)
    for p in ps:
        if (
            not p.kind.endswith("slide")
            or not p.points
            or p.inferred_parent
            or p.head.stream
            or p.no_line
            or p.air_path
        ):
            continue
        groups[round(p.head.time * 300)].append(p)
    for group in groups.values():
        if len(group) != 2:
            continue
        p, q = sorted(group, key=lambda p: p.head.lane)
        a, z = p.head, q.head
        if _center(a) >= 8 or _center(a) + _center(z) != 16 or a.width != z.width:
            continue
        if abs(p.points[-1].time - q.points[-1].time) > 0.16:
            continue
        rows = _step_grid(ms, p, q)
        if not rows or any(c.air for col in rows for c in col):
            continue
        if any(m.stream or m.exterior or m.height_edits for m in (a, z)):
            continue
        attached = {id(m) for row in rows for m in row}
        orphan[:] = [m for m in orphan if id(m) not in attached]
        for i, note in enumerate([p, q]):
            chain = [note.head] + [
                row[i] if row[i].kind == "s_step" or row is rows[-1] else replace(row[i], kind="s_step")
                for row in rows
            ]
            pts = []
            for g, h in pairwise(chain):
                pulses = _width_wave(f, g, h)
                if not pulses and g.lane == h.lane and g.width == h.width and g.width >= 3:

                    def flip(m):
                        return replace(m, lane=16 - m.lane - m.width)

                    other = _width_wave(f, flip(g), flip(h))
                    if other:
                        pulses = [flip(z) for z in other]
                if pulses:
                    pts.extend(pulses)
                elif abs(_center(g) - _center(h)) > 0.3:
                    s = contours.measure(f, g, h, prior=[g, h], weight=0.18)
                    if (
                        s is not None
                        and (s.strength > 0.22).mean() > 0.63
                        and abs(s.x[-1] - _center(h)) < 1.2
                    ):
                        cx, cw = contours.project([g, h], s.times)
                        if np.quantile(abs(s.x - cx), 0.75) > 0.23:
                            if g.width < h.width:
                                cw = np.minimum(h.width, g.width + abs(s.x - _center(g)))
                            pts.extend(contours.fit(g, h, s.times, s.x, cw))
                pts.append(h)
            note.points = pts
            note.shared_steps = True


def mirrored_turns(strip, path, bpm):
    """Resolve a repeated symmetric X pattern behind a single shared end."""
    a, b = path.head, path.points[-1]
    if (
        a.timeline
        or a.stream
        or a.exterior
        or a.recovered_controls is not None
        or path.no_line
        or a.width < 2 * b.width
        or _center(a) != 8
        or _center(b) != 8
        or any(m.kind != "control" for m in path.points[:-1])
    ):
        return
    for unit in (30, 15, 7.5):
        step = unit / bpm
        n = round((b.time - a.time) / step)
        if not 7 <= n <= 96 or abs(a.time + n * step - b.time) > 0.005:
            continue
        times = a.time + np.arange(1, n) * step
        rows = np.rint(times * HZ).astype(int)
        if rows[0] < 0 or rows[-1] >= len(strip):
            continue
        blue, green, red = np.moveaxis(strip[rows].astype("f"), 2, 0)
        signal = green - 0.5 * red - 0.06 * blue
        left = signal[:, : 8 * COL]
        right = signal[:, 8 * COL :][:, ::-1]
        strength = np.minimum(left, right)
        radius = (8 * COL - 0.5 - strength.argmax(1)) / COL
        distance = np.rint(radius * 2) * 0.5
        valid = (abs(radius - distance) <= 0.18) & (strength.max(1) > 160)
        valid &= (distance >= 0.75) & (distance * 2 % 2 == b.width % 2)
        valid &= strength[:, -4:].max(1) < 0.77 * strength.max(1)
        idx = np.flatnonzero(valid)
        if len(idx) < 5 or not np.all(np.diff(idx) == 1) or np.ptp(distance[idx]) > 0.3:
            continue
        middle = np.rint(HZ * (times[idx[:-1]] + step / 2)).astype(int)
        # Parallel waves have no central bridge between successive maxima.
        bridge = strip[middle, 8 * COL - 2 : 8 * COL + 2]
        if np.mean(bridge[:, :, 1].max(1) > 178) < 0.85:
            continue
        # Include the measured contraction from the wide shared head.
        curves = []
        for side in (-1, 1):
            turns = []
            if idx[0] > 0:
                turns.append(Marker(float(times[idx[0] - 1]), b.lane, b.width, "control", 0))
            for i in idx:
                lane = round(8 + side * distance[i] - b.width / 2)
                if not 0 <= lane <= 16 - b.width:
                    return
                turns.append(Marker(float(times[i]), lane, b.width, "control", 0))
                side = -side
            curves.append(replace(path, points=[*turns, b], stacked=True))
        return curves
