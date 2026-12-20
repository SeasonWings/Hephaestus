"""Estimate rapidly changing SLIDE widths from repeated, overlapping gold chords."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import airscroll
from .edges import Marker
from .paths import fixed_groups
from .projection import COL, HZ


def _candidates(ms, bs, c):
    fixed = fixed_groups(ms)
    groups = defaultdict(list)
    for m in ms:
        if (
            m.kind != "ex"
            or m.width != 16
            or m.lane
            or m.air != "S"
            or m.air_height not in (None, 80)
            or m.timeline
            or m.exterior
            or m.air_curve
        ):
            continue
        heads = [
            z
            for z in ms
            if z.kind.endswith("slide")
            and abs(z.time - m.time) < 0.033
            and z.stream in fixed
            and not z.exterior
            and not z.timeline
        ]
        if len(heads) != 1:
            continue
        chain = fixed[heads[0].stream]
        if len(chain) != 2 or chain[-1].air or chain[-1].timeline or chain[-1].exterior:
            continue
        start = round(c.tick(m.time) / 60) * 60
        t = float(c.recording_time(start))
        bars = [
            b
            for b in bs
            if b.confidence > 0.85
            and abs(b.level - 5) < 0.1
            and b.width <= 8
            and b.lane * 2 + b.width == 16
            and abs(b.time - chain[-1].time) < 0.034
        ]
        if len(bars) != 1:
            continue
        end = round(c.tick(bars[0].time) / 60) * 60
        u = float(c.recording_time(end))
        if abs(u - bars[0].time) > 0.006 or abs(m.time - t) > 0.004 or not 0.26 < u - t < 1.25:
            continue
        split = sorted(
            [
                q
                for q in ms
                if q.kind == "h_end"
                and not q.air
                and not q.hold_stack
                and not q.timeline
                and not q.exterior
                and abs(q.time - u) < 0.006
            ],
            key=lambda q: q.lane,
        )
        if (
            len(split) != 2
            or split[0].lane != 0
            or split[1].lane + split[1].width != 16
            or split[0].width != split[1].width
        ):
            continue
        if any(q for q in ms if q not in chain and t + 0.033 < q.time < u - 0.02):
            continue
        groups[end - start, bars[0].width].append((m, chain, split, t, u))
    return groups


def _color(strip, start, stop, phase):
    ids = np.rint((start + phase * (stop - start)) * HZ).astype(int)
    if ids[0] < 0 or ids[-1] >= len(strip):
        return
    # A warm HOLD under the SLIDE makes the uncovered width visible
    # on each row even when the stem hides the vertical centerline.
    rows = strip[ids].astype(float)
    gold = rows[:, :, 2] - rows[:, :, 0]
    half = 8 * COL
    return (gold[:, :half] + gold[:, half:][:, ::-1]) * 0.5


def _widths(times, gold, ticks):
    # Identify the pulse frequency without assuming that it is below
    # the recording's frame rate. Consecutive visible rows correspond to
    # different future song times.
    valid = (times > 0.27) & (times < 0.94)
    signal = gold[:, COL : 5 * COL].mean(1)
    val = signal - gaussian_filter1d(signal, 5)
    cycles = np.array([n for n in range(5, min(52, len(times) // 5)) if ticks % (2 * n) == 0])
    if not len(cycles):
        return
    energy = abs(np.exp(2j * np.pi * cycles[:, None] * times[valid]) @ val[valid])
    index = energy.argmax()
    if energy[index] < 4.2 * valid.sum() or energy[index] < 2.75 * np.median(energy):
        return
    # Use the second half, after the airborne arrow clears the strip.
    # The observed gold boundary is the inset near the blue lip.
    half = int(cycles[index])
    dr = -gaussian_filter1d(gold, 3, axis=1, order=1)
    ix = 10 + dr[:, 10:106].argmax(1)
    reg = ix[:, None] + np.arange(-4, 5)
    rho = np.maximum(dr[np.arange(len(times))[:, None], reg], 0)
    cx = ((reg + 0.5) * rho).sum(1) / np.maximum(rho.sum(1), 0.1) / COL
    strength = rho.max(1)
    phase = (1 - times - 0.62 / (len(times) - 1)) * half * 2
    valid = (phase >= 1) & (phase <= half)
    y = phase[valid]
    mat = np.maximum(0, 1 - abs(y[:, None] - np.arange(1, half + 1)))
    conf = np.maximum(strength[valid], 0.001) ** 0.4
    fit = np.linalg.lstsq(mat * conf[:, None], (cx[valid] - 0.42) * conf, rcond=None)[0]
    fit = np.rint(fit).astype(int)
    center = gold[:, COL : 2 * COL].mean(1)
    j = len(times) // 2
    d = round(len(times) / (half * 2))
    shoulder = (center[j - d] + center[j + d]) / 2
    if shoulder > 50 and center[j] < 0.44 * shoulder:
        fit[-1] = 0
    if min(fit) < 0 or max(fit) > 7 or np.mean(np.diff(fit)[:-1] * np.diff(fit)[1:] < 0) < 0.82:
        return
    if np.ptp(fit) < 3 or np.median(abs(np.diff(fit))) < 0.9:
        return
    return np.r_[fit, fit[-2::-1]]


def _controls(shape, duration):
    return tuple(
        (float(duration * j / (len(shape) + 1)), int(x), int(16 - 2 * x))
        for j, x in enumerate(shape, 1)
    )


def _correlates(actual, expected):
    if actual is None:
        return False
    a = np.diff(actual[:, 20:90].mean(1))
    b = np.diff(expected[:, 20:90].mean(1))
    return np.ptp(a) > 7 and np.ptp(b) > 7 and np.corrcoef(a, b)[0, 1] >= 0.78


def _restore_hidden(view, f, ms, clock, ticks, phase, gold, shape):
    # A repeated pulse may have an obscured head. Check the two end
    # caps, the full time profile and the up arrow before restoring it.
    for end in list(ms):
        if (
            end.kind != "h_end"
            or end.width != 16
            or end.air
            or end.timeline
            or end.hold_stack
            or end.exterior
        ):
            continue
        tails = [
            q
            for q in ms
            if q.kind == "s_end"
            and q.width == 16
            and not q.stream
            and not q.timeline
            and not q.air
            and not q.exterior
            and abs(q.time - end.time) < 0.005
        ]
        if len(tails) != 1:
            continue
        tick = round(clock.tick(end.time) / 60) * 60
        t = float(clock.recording_time(tick - ticks))
        u = float(clock.recording_time(tick))
        if t < 0 or abs(u - end.time) > 0.006 or any(t - 0.01 < m.time < u - 0.012 for m in ms):
            continue
        if not _correlates(_color(f, t, u, phase), gold):
            continue
        marker = Marker(t, 0, 16, "ex", 0.73, "UC", 0.75)
        up = airscroll.fast_direction(view, marker, t - 0.4)
        if not up or up[0] != "UC" or up[1] < 0.7:
            continue
        stack = max(q.hold_stack for q in ms) + 1
        serial = max(q.stream for q in ms) + 1
        end.hold_stack = stack
        end.time = u
        tail = tails[0]
        tail.stream = serial
        tail.time = u
        ctrl = _controls(shape, u - t)
        ms.extend(
            [
                marker,
                Marker(t, 0, 16, "exhold", 0.74, hold_stack=stack),
                Marker(t, 0, 16, "exslide", 0.74, stream=serial, recovered_controls=ctrl),
            ]
        )


def recover(view, strip, ms, bars, clock):
    for (ticks, width), items in _candidates(ms, bars, clock).items():
        if len(items) < 2 or not any(m.air_height == 80 for m, *_ in items):
            continue
        duration = np.median([u - t for _, _, _, t, u in items])
        phase = np.linspace(0, 1, round(duration * HZ) + 1)
        profiles = [_color(strip, t, u, phase) for _, _, _, t, u in items]
        if any(p is None for p in profiles):
            continue
        gold = np.mean(profiles, 0)
        if not all(_correlates(p, gold) for p in profiles):
            continue
        shape = _widths(phase, gold, ticks)
        if shape is None:
            continue
        for m, chain, split, t, u in items:
            # Absorb a duplicate ordinary EXSLIDE only at the same face.
            redundant = [
                q
                for q in ms
                if not q.exterior
                and abs(q.time - t) < 0.005
                and q.kind == "exslide"
                and q.width == 16
                and not q.air
                and not q.stream
                and not q.timeline
            ]
            invalid = {id(q) for q in [*split, *redundant]}
            ms[:] = [q for q in ms if id(q) not in invalid]
            dt = u - t
            head, tail = chain
            head.time = t
            head.kind = "exslide"
            head.lane = 0
            head.width = 16
            head.recovered_controls = _controls(shape, dt)
            tail.time = u
            tail.kind = "s_end"
            tail.lane = 0
            tail.width = 16
            m.time = t
            m.air_height = 80
            # Use the visible narrow core as a prior; the green center
            # does not uniquely determine the width before its action.
            line = []
            narrow = max(width, 16 - 2 * max(shape))
            for i in range(1, (16 - narrow) // 2 + 1):
                progress = i / ((16 - narrow) / 2)
                line.append((float(dt * 0.15 * progress**1.5), i, 16 - 2 * i, 80, True))
            m.air_curve = (*line, (float(dt), (16 - width) // 2, width, 80, False))
            index = max((q.hold_stack for q in ms), default=0) + 1
            ms.extend(
                [
                    Marker(t, 0, 16, "exhold", 0.74, hold_stack=index),
                    Marker(u, 0, 16, "h_end", 0.74, hold_stack=index),
                ]
            )
        _restore_hidden(view, strip, ms, clock, ticks, phase, gold, shape)
        ms.sort(key=lambda m: (m.time, m.lane))
