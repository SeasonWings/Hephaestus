"""Recover symmetric AIRSLIDE fans that gain one pair of rails at each rebound.

The frontmost EX pair and outer directional flicks are visible. A new inner
flick is accepted only if it has its own gray key face on both sides and
each following high-plane split has an additional, persistent green line.
"""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from . import volume
from .edges import Marker
from .projection import COL, HZ


def _fork(high, start, stop, count):
    """Locate the stationary columns near the crest in the elevated strip."""
    poses = []
    for u in np.linspace(0.35, 0.58, 13):
        y = round((start + u * (stop - start) - 0.0071) * HZ)
        b, g, r = high[y - 2 : y + 3].mean(0).T
        green = g - np.maximum(b, r)
        symmetry = (green[: 8 * COL] + green[: 8 * COL - 1 : -1]) * 0.5
        p = find_peaks(symmetry, height=39, prominence=22, distance=COL // 2)[0]
        if len(p) == count:
            poses.append((p[::-1] + 0.5) / COL)
    if len(poses) < 6:
        return
    mid = np.median(poses, 0)
    centers = np.rint(mid * 2) / 2
    if max(abs(centers - mid)) <= 0.21 and np.all(np.diff(centers) == -1):
        return centers


def _meeting(view, start, stop, peaks, width, beat):
    # Estimate the turn near the center by projecting each descending
    # bundle into the source frames, scoring every arm on both sides.
    half = (stop - start) / 2
    samples = np.linspace(0.01, half - 0.006, 29)
    options = []
    boundary = 8 - width / 2
    for head in (boundary, boundary - 1, boundary - 2):
        if head - peaks[0] < 1.2:
            continue
        for step in (1 / 12, 1 / 8, 1 / 6):
            for u in np.arange(0.375, 0.65, 0.03125):
                if step * 2 >= u or beat * u >= half:
                    continue
                times = [0, beat * step, 2 * beat * step, beat * u]
                z = np.interp(samples, times, [1, 3, 4, 5])
                x = np.interp(
                    samples, times, [head, peaks[0] + 2, peaks[0] + 1, peaks[0]]
                )
                options.append((head, times, z, x))
    if not options:
        return
    levels = np.array([q[2] for q in options])
    xs = np.array([q[3] for q in options])
    t = np.broadcast_to(stop - samples, xs.shape)
    scores = []
    for i in range(len(peaks)):
        for pos in (xs - i, 16 - (xs - i)):
            response, _ = volume.line_values(view, t, pos, levels)
            scores.append(response.mean(1))
    mean = np.mean(scores, 0)
    j = mean.argmax()
    # The final part at floor height is often hidden behind the EX pair.
    # Prefer adjacent tips in the absence of a clearly visible gap.
    joined = [i for i, opt in enumerate(options) if opt[0] == boundary]
    if joined and max(mean[joined]) > mean[j] - 0.11:
        j = joined[mean[joined].argmax()]
    if mean[j] >= 0.43 and min(a[j] for a in scores) >= 0.34:
        return options[j][:2]


def _flick(strip, stamp, outer):
    t = round(stamp * HZ)
    lane = outer.lane + outer.width
    roi = strip[t + 2 : round(outer.time * HZ), lane * COL : (lane + outer.width) * COL]
    if len(roi) < 5:
        return
    l = roi[:, :4].mean(1)
    r = roi[:, -4:].mean(1)
    value = np.minimum(l.mean(1), r.mean(1))
    neutral = np.maximum(np.ptp(l, axis=1), np.ptp(r, axis=1)) < 44
    ys = np.flatnonzero((value > 100) & neutral)
    if len(ys) < 4 or value[ys].max() < 128 or np.ptp(ys) > 10:
        return
    time = float((t + 2 + np.mean(ys) + 0.5) / HZ)
    return Marker(
        time,
        lane,
        outer.width,
        "flick",
        0.71,
        "S",
        0.76,
        air_height=80,
        stem_confidence=0.78,
    )


def _pairs(markers):
    rows = defaultdict(list)
    for m in markers:
        if not (m.timeline or m.exterior or m.stream or m.inferred_duration):
            rows[m.time].append(m)
    stamps = sorted(rows)
    chords = {}
    for t in stamps:
        if len(rows[t]) != 2:
            continue
        a, b = sorted(rows[t], key=lambda m: m.lane)
        if a.lane + a.width == b.lane == 8 and a.width == b.width:
            chords[t] = a, b
    for t, (a, b) in chords.items():
        if not (
            a.kind == b.kind == "ex"
            and a.air == b.air == "S"
            and a.air_height == b.air_height == 80
        ):
            continue
        if a.air_curve or b.air_curve:
            continue
        launch = []
        # Separate chord, occulted inner flicks and the outer directional
        # flicks in order. A previously detected inner note owns its slot.
        i = bisect_right(stamps, t)
        while i < len(stamps) and stamps[i] - t < 3:
            u = stamps[i]
            if u not in chords:
                break
            left, right = chords[u]
            if left.kind in ("hold", "exhold") and right.kind in ("hold", "exhold"):
                if len(launch) >= 2 and left.width == a.width:
                    yield a, b, launch, u
                break
            if (
                (left.air, right.air) != ("DL", "DR")
                or left.kind != "ex"
                or right.kind != "ex"
            ):
                break
            i += 1
            if (
                i >= len(stamps)
                or not 0.014 < stamps[i] - u < 0.056
                or len(rows[stamps[i]]) != 2
            ):
                break
            x, y = sorted(rows[stamps[i]], key=lambda m: m.lane)
            if not (
                x.kind == y.kind == "flick"
                and (x.air, y.air) == ("UL", "UR")
                and x.lane + x.width + y.lane == 16
                and x.width == y.width
                and x.lane + 2 * x.width == left.lane
            ):
                break
            launch.append((u, x, y))
            i += 1


def _fit(view, strip, high, clock, a, b, pairs, stop):
    times = []
    for t in (a.time, *(t for t, _, _ in pairs), stop):
        tick = round(clock.tick(t) / 120) * 120
        moment = float(clock.recording_time(tick))
        if abs(t - moment) > 0.004:
            return
        times.append(moment)
    starts = [(a, b)]
    for t, x, y in pairs:
        l = _flick(strip, t, x)
        r = _flick(strip[:, ::-1], t, replace(y, lane=16 - y.lane - y.width))
        if not l or not r or abs(l.time - r.time) > 0.004:
            return
        starts.append((l, replace(r, lane=16 - r.lane - r.width)))
    width = starts[1][0].width
    if width % 2 or any(l.width != width for l, _ in starts[1:]):
        return
    arms = [[] for _ in starts]
    for j, (start, end) in enumerate(pairwise(times)):
        if not 0.28 < end - start < 0.75:
            return
        peaks = _fork(high, start, end, j + 1)
        if peaks is None:
            return
        beat = 480 * (end - start) / (clock.tick(end) - clock.tick(start))
        bound = _meeting(view, start, end, peaks, width, beat)
        if not bound:
            return
        target, offsets = bound
        for i, center in enumerate(peaks):
            pose = width + round(center * 2) % 2

            def point(t, x, wd, z, arm=arms[i], origin=starts[i][0].time):
                arm.append(
                    (
                        float(t - origin),
                        round(x - wd / 2),
                        wd,
                        (z - 1) * 20,
                        True,
                    )
                )

            if j == i:
                # The newly visible arm starts at height five. Existing
                # arms are simultaneously rising from the previous turn.
                bend = start + (end - start) / (8 if i == 0 else 6)
                if i == 0:
                    y = round((bend - 0.0071) * HZ)
                    blue, green, red = high[y - 2 : y + 3].mean(0).T
                    x = (
                        np.argmax((green - np.maximum(blue, red))[: 8 * COL]) + 0.5
                    ) / COL
                    x = round(x * 2) / 2
                    point(bend, x, width + round(x * 2) % 2, 5)
                    point(start + (end - start) / 3, center, pose, 5)
                else:
                    point(bend, center + 0.5, width, 5)
                    point(start + offsets[-1], center, pose, 5)
            else:
                for d, x, z in zip(
                    offsets[1:],
                    [center + 2, center + 1, center],
                    [3, 4, 5],
                    strict=True,
                ):
                    point(start + d, x, pose, z)
            for d, x, z in zip(
                offsets[:0:-1], [center, center + 1, center + 2], [5, 4, 3], strict=True
            ):
                point(end - d, x, pose, z)
            point(end, target - i, width, 1)
    for curve in arms:
        if curve[0][0] < 0.003 or any(t[0] + 0.002 >= u[0] for t, u in pairwise(curve)):
            return
        if any(x < 0 or x + size > 16 for _, x, size, _, _ in curve):
            return
    # Commit both sides together. All points are quiet controls. The
    # end of the fan must not produce extra AIR action judgments.
    for (l, r), curve in zip(starts, arms, strict=True):
        l.air_curve = tuple(curve)
        r.air_curve = tuple(
            (dt + l.time - r.time, 16 - x - size, size, z, c)
            for dt, x, size, z, c in curve
        )
    return [m for pair in starts[1:] for m in pair]


def recover(view, strip, high, markers, clock):
    extra = []
    for group in _pairs(markers):
        added = _fit(view, strip, high, clock, *group)
        if added:
            extra.extend(added)
    if extra:
        markers.extend(extra)
        markers.sort(key=lambda m: (m.time, m.lane))
