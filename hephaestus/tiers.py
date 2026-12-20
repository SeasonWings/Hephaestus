"""Measure airborne actions hidden behind neighboring holds or staggered stacks."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.signal import find_peaks

from . import volume as evidence
from .air import Action
from .edges import Marker
from .lettering import Scroll
from .paths import _center
from .projection import COL, HZ


def _release(view, time, lane, width, level):
    # At judgment the projection of a stem is independent of scroll speed.
    # Track each side separately until the green line disappears.
    f = view.field
    horizon = f.base / f.slope
    depth = f.judge_y + horizon
    denom = 1 - 0.0077 * level
    pitch = f.slope * depth / denom
    y = (depth - 49.3 * level) / denom - horizon
    row = round((y - 120) / 3)
    if not 5 <= row < view.signal.shape[1]:
        return
    first, last = np.searchsorted(view.times, [time - 0.002, time + 1.6])
    if last - first < 9:
        return
    column = f.cx + pitch * (lane + width / 2 - 8)
    x = round((column - 129.5) / 4)
    if not 1 <= x < view.signal.shape[2] - 1:
        return
    strength = view.signal[first:last, row - 5 : row + 1, x - 1 : x + 2].max((1, 2))
    present = strength > 36
    after = np.flatnonzero(np.convolve(present.astype(int), np.ones(3, dtype=int), "valid") == 0)
    if not len(after):
        return
    end = after[0]
    if end < 4 or np.mean(present[:end]) < 0.61:
        return
    return float((view.times[first + end - 1] + view.times[first + end]) / 2)


def _scale(view, doors):
    # Width and horizontal position identify the projected plane. Its
    # approach speed then follows from the depth of the magenta face.
    g = view.field
    horizon = g.base / g.slope
    depth = g.judge_y + horizon

    def speeds(t, x, w, z):
        boxes = view.boxes
        stamps, x0, _, width, _, y = boxes[(boxes[:, 0] >= t - 0.27) & (boxes[:, 0] < t - 0.009)].T
        pitch = g.slope * (y + horizon) / (1 - 51.35 * z / depth)
        pos = (x0 + 0.5 * width - g.cx - 1) / pitch + 8
        valid = (abs(pos - x - w / 2) < 0.28) & (abs(width / pitch - w) < 0.56)
        rate = g.seconds * ((depth - 51.35 * z) / (y + horizon) - 1.018 + 0.0123 * z) / (t - stamps)
        return rate[valid]

    votes = [speeds(*q) for q in doors]
    if min(map(len, votes)) < 2:
        return
    velocity = round(float(np.median(np.concatenate(votes))) * 8) / 8
    if not 1 < velocity < 5 or any(np.sum(abs(row - velocity) < 0.165) < 2 for row in votes):
        return
    return velocity


def _run(result, row, clock):
    """Fit a balanced staircase of heights from visible green stems and their pink tips."""
    view = result.views
    w = row[0].width
    count = 9 - w
    t0 = float(clock.recording_time(round(clock.tick(row[0].time) / 30) * 30))
    if t0 < 0 or abs(t0 - row[0].time) > 0.005:
        return
    step = 15 / clock.bpm
    doors = []
    for i in range(count):
        for x in (i, 16 - i - w):
            release = _release(view, t0, x, w, i)
            if not release:
                return
            ticks = round((release - t0) / step)
            end = t0 + step * ticks
            if not 1 <= ticks <= 24 or abs(end - release) > 0.03:
                return
            doors.append((end, x, w, i))
    dt = np.diff([q[0] for q in doors[::2]])
    if (
        np.ptp(dt) > 0.002
        or max(dt) >= 0
        or any(abs(a[0] - b[0]) > 0.005 for a, b in zip(doors[::2], doors[1::2], strict=True))
    ):
        return
    speed = _scale(view, doors)
    if speed is None:
        return
    ms = result.markers
    # Find the two HOLD starts from the red leading edges. Interior starts
    # can be hidden by already active bodies one column farther outside.
    starts = [
        m
        for m in ms
        if m.kind in ("hold", "exhold")
        and not m.timeline
        and not m.exterior
        and t0 - 4.5 < m.time < t0 - 0.1
        and m.width == w
        and (m.lane == 0 or m.lane + w == 16)
    ]
    if not starts:
        return
    begin = max(starts, key=lambda q: q.time).time
    if t0 - begin < 0.5:
        return
    layers = [m for m in ms if begin - 0.01 <= m.time < t0 - 0.03 and m.kind in ("hold", "exhold")]
    if any(
        m.timeline or m.stream or m.hold_stack or m.height_edits or m.air or m.recovered_controls
        for m in layers
    ):
        return
    caps = []
    previous = begin - 0.05
    f = result.strip
    for i in range(count):
        times = [
            m.time
            for m in layers
            if m.lane in (i, 16 - i - w) and m.width == w and m.time > previous + 0.033
        ]
        if times:
            time = min(times)
        else:
            candidates = np.arange(t0 - step * 4 * (count - i), previous + 0.04, -step * 4)
            if len(candidates) != 1:
                return
            time = float(candidates[0])
        if time < previous + 0.03:
            return
        y = round(time * HZ)
        if y < 4 or y + 3 > len(f):
            return
        band = f[y - 4 : y + 3].reshape(7, 16, COL, 3)[:, :, 3:13].mean(2)
        red = band[:, :, 2]
        hue = red - np.minimum(band[:, :, 1], band[:, :, 0])
        cells = [i + w - 1, 16 - i - w]
        if min(red[:, cells].max(0)) < 150 or min(hue[:, cells].max(0)) < 75:
            return
        previous = time
        for x in (i, 16 - i - w):
            kind = next(
                (q.kind for q in layers if abs(q.time - time) < 0.01 and q.lane == x and q.width == w),
                "hold",
            )
            caps.append(Marker(time, x, w, kind, 0.74))
    # Do not consume an independent strong head.
    if any(
        m.confidence > 0.8
        and not any(abs(m.time - q.time) < 0.01 and (m.lane, m.width) == (q.lane, w) for q in caps)
        for m in layers
    ):
        return
    group = len(result.scrolls) + 2
    fresh = []
    for (end, x, width, z), root in zip(doors, caps, strict=True):
        root.timeline = group
        key = Marker(
            t0, x, w, "h_end", 0.74, "S", 0.8, air_height=z * 20, stem_confidence=0.8, timeline=group
        )
        key.air_curve = ((end - t0, x, width, z * 20, False),)
        fresh.extend((root, key))
    # A taller central post may have started before the chord.
    center = [
        q
        for q in ms
        if q.kind in ("tap", "ex")
        and q.air == "S"
        and q.air_height == count * 20
        and 2 * q.lane + q.width == 16
        and begin < q.time < t0
        and not q.timeline
        and not q.air_curve
    ]
    for q in center:
        target = doors[-1][0] + float(dt[-1])
        at = _release(view, t0, q.lane, q.width, count)
        if at and abs(at - target) < 0.04 and target > t0:
            q.air_curve = ((target - q.time, q.lane, q.width, count * 20, False),)
            q.timeline = group
    # At the old scroll speed the same pink faces looked thinner and
    # higher. Do not let the action linker attach those duplicate tips.
    result.elevated_bars = tuple(
        b
        for b in result.elevated_bars
        if not (
            b.level > count + 1 and b.width < w and any(abs(b.time - end) < 0.012 for end, *_ in doors)
        )
    )
    result.scrolls += (Scroll(t0, t0, doors[0][0], 1, speed),)
    remove = set(map(id, [*layers, *row]))
    ms[:] = [m for m in ms if id(m) not in remove] + fresh
    ms.sort(key=lambda m: (m.time, m.lane))


def recover(result):
    groups = defaultdict(list)
    for m in result.markers:
        if (
            m.kind == "h_end"
            and m.air == "S"
            and 3 <= m.width <= 6
            and not m.air_curve
            and not m.hold_stack
            and not m.exterior
            and not m.timeline
        ):
            groups[m.time, m.width].append(m)
    for (t, w), row in groups.items():
        if any(
            q.air_curve or q.height_edits or q.timeline or q.stream or q.hold_stack or q.exterior
            for q in row
        ):
            continue
        if (
            len(row) < 6
            or not any(m.lane == 0 and m.air_height == 0 for m in row)
            or not any(m.lane == 16 - w and m.air_height == 0 for m in row)
        ):
            continue
        if any(q.start < t + 1.6 and t < q.resume for q in result.scrolls):
            continue
        _run(result, row, result.timing)


def _face(high, m, dt=0.395):
    # The pink top edge belongs to the action, even when its lower
    # part coincides with an arrow or the head of a new HOLD.
    i = round(m.time * HZ)
    l = m.lane * COL
    r = (m.lane + m.width) * COL
    data = high[i : i + round(dt * HZ), l + 5 : r - 5]
    if len(data) < 72:
        return
    b, g, red = np.moveaxis(data.astype("f"), 2, 0)
    strength = np.minimum(b, red) - g
    peaks = find_peaks(strength.mean(1), height=84, distance=16)[0]
    for p in peaks:
        if p >= 62 and np.mean(strength[p] > 25) > 0.73:
            return (i + int(p) + 2) / HZ


def _arched(view, m, stop):
    phase = np.linspace(0.06, 0.90, 49)
    height = np.arange(0, 5.25, 0.25)
    powers = np.array([0.45, 0.62, 0.86, 1.05])
    arc = np.maximum(0, 1 - (2 * phase - 1) ** 2) ** powers[:, None]
    levels = (5 + height[:, None, None] * arc[None]).reshape(-1, len(phase))
    times = np.broadcast_to(m.time + (stop - m.time) * phase, levels.shape)
    values, _ = evidence.line_values(view, times, np.full_like(levels, _center(m)), levels)
    scores = values.mean(1).reshape(len(height), -1)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    if i < 6 or scores[i, j] < 0.59 or scores[i, j] - scores[0, 0] < 0.23:
        return None, scores.max(1)
    return (height[i], powers[j]), scores.max(1)


def short_holds(markers, bars):
    """A very short stationary action can be nearer than the stem classifier's window."""
    pairs = []
    for m in markers:
        if (
            m.kind not in ("tap", "ex")
            or m.air not in ("S", "H")
            or m.air_height != 80
            or m.stem_confidence < 0.94
            or m.air_curve
            or m.stream
            or m.timeline
            or m.exterior
        ):
            continue
        actions = [
            b
            for b in bars
            if (b.lane, b.width) == (m.lane, m.width)
            and 0.012 < b.time - m.time < 0.048
            and abs(b.level - 5) < 0.07
            and b.confidence > 0.94
        ]
        if len(actions) == 1:
            pairs.append((m, actions[0].time - m.time))
    # Require independent starts with the same measured duration.
    # A lone pink lip may belong to a longer rail crossing the arrow.
    for m, duration in pairs:
        if any(
            0.08 < abs(m.time - q.time) < 2
            and abs(duration - dt) < 0.004
            and q.width == m.width
            for q, dt in pairs
        ):
            m.air = "H"
            m.air_curve = ((duration, m.lane, m.width, 80, False),)


def short_arcs(view, strip, high, markers, bars):
    """Find repeated vertical arcs ending on a bar, including overlapping action faces."""
    groups = defaultdict(list)
    recovered = []
    for m in markers:
        if (
            m.kind not in ("h_end", "s_end")
            or m.air not in ("S", "H")
            or m.air_height != 80
            or m.air_curve
            or m.exterior
            or m.timeline
            or m.inferred_duration
            or m.width < 3
        ):
            continue
        stop = _face(high, m)
        if not stop:
            continue
        if any(
            abs(b.time - stop) < 0.012
            and b.confidence > 0.95
            and b.level > 5.45
            and (b.lane, b.width) == (m.lane, m.width)
            for b in bars
        ):
            continue
        groups[m.width].append((m, stop))
    for items in groups.values():
        if len(items) < 4:
            continue
        direct = {}
        energy = {}
        for m, stop in items:
            fit, scores = _arched(view, m, stop)
            if fit and m.air == "S" and abs(_center(m) - 8) > 1:
                direct[id(m)] = fit
            energy[id(m)] = scores
        if len(direct) < 3:
            continue
        for m, stop in items:
            duration = stop - m.time
            nearby = [
                (a.time, direct[id(a)])
                for a, v in items
                if id(a) in direct
                and abs(a.time - m.time) < 5.1
                and min(abs(duration - (v - a.time) * k) for k in (1, 2)) < 0.012
            ]
            if len(nearby) < 3:
                continue
            estimates = np.asarray([v for _, v in nearby])
            amp, exp = np.median(estimates, axis=0)
            if np.mean(abs(estimates[:, 0] - amp) < 0.26) < 0.80:
                continue
            if id(m) not in direct:
                if _center(m) != 8 or energy[id(m)][round(amp * 4)] < 0.43:
                    continue
                if m.air != "S" and not any(abs(t - m.time) < 0.01 for t, _ in nearby):
                    continue
            points = []
            for j in range(1, 13):
                z = amp * max(0, 1 - (2 * j / 12 - 1) ** 2) ** exp
                points.append((j * duration / 12, m.lane, m.width, round(80 + 20 * z), j < 12))
            later = _face(high, replace(m, time=stop))
            if (
                later
                and abs(later - stop - duration) < 0.012
                and not any(
                    q.lane == m.lane
                    and q.width == m.width
                    and m.time + 0.012 < q.time < later - 0.013
                    and q is not m
                    and q.air in ("H", "S")
                    for q in markers
                )
            ):
                repeat = replace(m, time=stop)
                fit, scores = _arched(view, repeat, later)
                if fit or (scores[round(amp * 4)] > 0.37 and scores[round(amp * 4)] > scores[0] + 0.074):
                    for dt, x, width, height, control in list(points):
                        points.append(
                            (duration + dt * (later - stop) / duration, x, width, height, control)
                        )
            m.air = "S"
            m.air_curve = tuple(points)
            recovered.append(m)
    # When a wide action and a down arrow sit above the orange head,
    # restore the HOLD only over an unbroken warm surface and a known end.
    for m in recovered:
        t = m.time + m.air_curve[-1][0]
        ends = [
            q
            for q in recovered
            if 0.10 < q.time - t < 1.2 and q.kind == "h_end" and q.lane == m.lane and q.width == m.width
        ]
        if not ends:
            continue
        end = min(ends, key=lambda q: q.time)
        if any(
            q.kind in ("hold", "exhold", "h_end")
            and q.lane == m.lane
            and q.width == m.width
            and t - 0.034 < q.time < end.time - 0.013
            for q in markers
        ):
            continue
        lo = round((t + 0.023) * HZ)
        hi = round((end.time - 0.021) * HZ)
        data = strip[lo:hi, m.lane * COL + 8 : (m.lane + m.width) * COL - 8].astype("f")
        if len(data) < 24:
            continue
        red = data[:, :, 2]
        warm = np.minimum(red, data[:, :, 1]) - data[:, :, 0]
        if np.mean(warm > 18) > 0.42 and np.quantile(red, 0.12) > 72:
            neighbors = [q.time for q in markers if abs(q.time - t) < 0.008]
            stamp = min(neighbors, key=lambda x: abs(x - t)) if neighbors else t
            markers.append(Marker(stamp, m.lane, m.width, "hold", 0.71))
    if recovered:
        markers.sort(key=lambda m: (m.time, m.lane))


def _glint(view, m, height):
    # A steep texture on the arrow can light the same spot for a while.
    # Compare its local peak with both flanks of the activation in time.
    lag = np.array(
        [
            -0.03,
            -0.018,
            -0.01,
            -0.006,
            -0.003,
            0,
            0.003,
            0.006,
            0.009,
            0.012,
            0.018,
            0.024,
            0.04,
            0.065,
            0.095,
        ]
    )
    z = 1 + height / 20
    value, visible = evidence.line_values(
        view, m.time + lag, np.full_like(lag, _center(m)), np.full_like(lag, z)
    )
    if np.min(visible[3:7]) < 2:
        return np.zeros_like(value)
    return value


def floor_tips(views, markers, clock):
    # A covering EX can hide the last HOLD release of a rapid staircase.
    # Require a separate, brief green pulse at the exact position of the
    # orphaned stem; a nearby EX arrow alone is not enough.
    additions = []
    for m in markers:
        if (
            m.kind != "h_end"
            or m.air != "S"
            or m.air_curve
            or m.timeline
            or m.exterior
            or m.hold_stack
            or m.air_height not in (0, None)
            or m.air_confidence < 0.92
            or m.width > 3
        ):
            continue
        ex = next(
            (
                q
                for q in markers
                if q.kind == "ex"
                and abs(q.time - m.time) < 0.005
                and q.width >= m.width + 2
                and q.lane <= m.lane
                and m.lane + m.width <= q.lane + q.width
                and not q.exterior
                and not q.timeline
            ),
            None,
        )
        if ex is None:
            continue
        light = _glint(views, m, 0)
        if (
            light[3] > 0.1
            or max(light[5:7]) < 0.30
            or light[5:7].mean() < 0.17
            or light[10:].mean() > 0.32
        ):
            continue
        ticks = 3 if min(light[6:9]) > 0.43 and light[9] < 0.32 else 1
        m.air_height = 0
        m.air_curve = ((5 * ticks / (8 * clock.bpm), m.lane, m.width, 0, True),)
        heads = [
            o
            for o in markers
            if o.kind == "hold"
            and o.width == m.width
            and 0.015 < m.time - o.time < 0.08
            and abs(o.lane - m.lane) == m.width
            and ex.lane <= o.lane
            and o.lane + o.width <= ex.lane + ex.width
            and not o.timeline
            and not o.hold_stack
            and not o.exterior
        ]
        for a in heads:
            if any(
                q.kind == "h_end"
                and q.lane == a.lane
                and q.width == a.width
                and a.time < q.time < m.time + 0.30
                for q in markers
            ):
                continue
            ghost = replace(m, lane=a.lane, confidence=0.63, air_curve=())
            g = _glint(views, ghost, 0)
            if g[3] < 0.08 and max(g[5:7]) > 0.23 and g[5:7].mean() > 0.16 and g[10:].mean() < 0.32:
                ghost.air_curve = ((5 / (8 * clock.bpm), a.lane, a.width, 0, True),)
                additions.append(ghost)
    if additions:
        markers.extend(additions)
        markers.sort(key=lambda q: (q.time, q.lane))


def high_tips(view, paths, clock):
    # Repeated high chords may have only a tiny unjudged tip after
    # the arrow. Use one representable C2S interval if most of the same
    # height and cadence lose their green signal immediately.
    groups = defaultdict(list)
    for p in paths:
        m = p.head
        if (
            p.points
            or p.air_path
            or m.kind != "ex"
            or m.air != "S"
            or m.air_curve
            or m.exterior
            or m.timeline
            or m.air_height is None
            or m.air_height <= 100
            or m.stem_confidence < 0.93
        ):
            continue
        groups[m.air_height].append(p)
    for height, items in groups.items():
        if len(items) < 4:
            continue
        for p in items:
            nearby = [q for q in items if abs(q.head.time - p.head.time) < 0.52]
            chord = [q for q in nearby if abs(q.head.time - p.head.time) < 0.009]
            if len(chord) < 2 or len(nearby) < 4 or len({q.head.time for q in nearby}) < 2:
                continue
            lights = np.stack([_glint(view, q.head, height) for q in nearby])
            if np.mean((lights[:, 2:6].max(1) > 0.65) & (lights[:, 9:].mean(1) < 0.12)) < 0.6:
                continue
            m = p.head
            p.air_height = height
            p.air_path = [Action(m.time + 5 / (clock.bpm * 8), m.lane, m.width, True, height)]
            p.inferred_rail = True
