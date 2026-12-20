"""Reconstruct a missing passage between two measured scroll runs."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from . import airscroll, contours, counter, drift, edges, stops
from .projection import HZ


def _composite(img, a, b, width):
    # One member can jump between constant columns while the other
    # turns smoothly. Locate repeated vertical ledges on either boundary.
    left, right = drift._bounds(img)
    right -= width
    delta = np.maximum(abs(np.diff(left)), abs(np.diff(right)))
    peaks = find_peaks(delta, height=0.85, distance=9)[0]
    phase = (np.arange(len(img)) + 0.5) / len(img)
    changes = phase[peaks]
    changes = changes[(changes > 0.13) & (changes < 0.87)]
    n = len(changes) + 1
    if not 3 <= n <= 7 or max(abs(changes - np.arange(1, n) / n)) > 0.035:
        return
    lanes = []
    free = []
    for j in range(n):
        rows = np.flatnonzero(
            (phase * n > j + 0.14) & (phase * n < j + 0.88) & (phase > 0.117) & (phase < 0.96)
        )
        if len(rows) < 5:
            return
        bands = np.stack([left[rows] - 0.09, right[rows] + 0.09])
        centers = np.median(bands, 1)
        errors = np.mean(np.minimum(0.54, abs(bands - np.rint(centers)[:, None])), 1)
        still = int(errors.argmin())
        if errors[still] > 0.225:
            return
        lane = round(centers[still])
        if not 0 <= lane <= 16 - width:
            return
        lanes.append(lane)
        other = bands[1 - still]
        free.extend(zip(phase[rows], other))
    if min(abs(np.diff(lanes))) < 1:
        return
    dt = b.time - a.time
    jump = min(2 / HZ, dt / n * 0.12)
    points = []
    for j, x in enumerate(lanes):
        if j:
            points.append((dt * j / n, x, width))
        else:
            points.append((jump, x, width))
        points.append((dt * (j + 1) / n - jump, x, width))
    time, x = np.array(free).T
    x = gaussian_filter1d(median_filter(x, 3), 1.2)
    bend = contours.fit(a, b, a.time + time * dt, x + width / 2, np.full_like(x, width))
    if len(bend) < 2:
        return
    return tuple(points), tuple((q.time - a.time, q.lane, q.width) for q in bend)


def _untangle(frame, observations, serial):
    # Resolve duplicate end faces using the observed head width.
    starts = [m for m in observations if m.kind == "slide"]
    tails = [m for m in observations if m.kind == "s_end"]
    if not starts and not tails:
        return True
    if not starts or not tails or any(m.air for m in starts):
        return False
    a = max(starts, key=lambda m: m.confidence)
    if a.confidence < 0.9 or any(m.time != a.time or m.lane != a.lane for m in starts):
        return False
    ends = [q for q in tails if q.width == a.width]
    if len(ends) != 1 or any(q.time != ends[0].time or q.air for q in tails):
        return False
    b = ends[0]
    if not 0.09 < b.time - a.time < 0.66:
        return False
    left = round(a.time * HZ)
    right = round(b.time * HZ)
    groups = _composite(frame[left:right], a, b, a.width)
    if not groups:
        return False
    observations[:] = [m for m in observations if m.kind not in ("slide", "s_end")]
    for i, controls in enumerate(groups, serial + 1):
        observations.extend([replace(a, stream=i, recovered_controls=controls), replace(b, stream=i)])
    return True


def _overlays(observations):
    chords = defaultdict(list)
    for m in observations:
        if m.kind == "ex" and not m.air:
            chords[m.time].append(m)
    drop = set()
    for group in chords.values():
        for m in group:
            # A covering highlight may contain a row of individual EX keys.
            row = [
                p
                for p in group
                if p.width < m.width
                and m.lane <= p.lane
                and p.lane + p.width <= m.lane + m.width
                and p.confidence > 0.92
            ]
            row.sort(key=lambda p: p.lane)
            if len(row) < 2 or row[0].lane != m.lane or row[-1].lane + row[-1].width != m.lane + m.width:
                continue
            if all(x.lane + x.width == y.lane for x, y in pairwise(row)):
                drop.add(id(m))
    observations[:] = [m for m in observations if id(m) not in drop]


def _tempo(clock, rows, notes):
    # Two independently measured runs and the keys between them must all
    # agree before inserting a local beat clock. The main BPM remains the
    # user's global tempo outside the observed interval.
    if clock.tempo:
        return
    gaps = np.array([row[1] - row[0] for row in rows])
    beats = round(float(np.mean(gaps)) * clock.bpm / 60)
    if beats < 1:
        return
    bpm = round(60 * beats / float(np.mean(gaps)))
    if not 10 <= bpm <= 1000 or not 0.004 < abs(bpm / clock.bpm - 1) < 0.12:
        return
    if np.max(abs(gaps - 60 * beats / bpm)) > 0.002:
        return
    start = rows[0][0]
    duration = rows[-1][-1] - start
    measure = round(duration * bpm / 60)
    if abs(duration - measure * 60 / bpm) > 0.003:
        return
    tick = round(clock.tick(start) / 30) * 30
    if tick <= 0 or abs(clock.recording_time(tick) - start) > 0.002:
        return
    times = np.unique([m.time for m in notes if m.confidence > 0.7 and not m.stream])
    if len(times) < 24:
        return

    def support(rate):
        quarters = (times - start) * rate / 15
        return np.mean(abs(quarters - np.rint(quarters)) * 15 / rate < 0.003)

    aligned = support(bpm)
    if aligned > 0.71 and aligned > support(clock.bpm) + 0.25:
        clock.tempo = ((tick, bpm), (tick + measure * 480, clock.bpm))


def _snap(clock, notes):
    # Exclude subtle chord rolls and rapid flicks. Limit correction to
    # explicit long-note ends beside the same metrical subdivision.
    for m in notes:
        if m.kind not in ("hold", "h_end", "exhold"):
            continue
        tick = round(clock.tick(m.time) / 120) * 120
        time = float(clock.recording_time(tick))
        if abs(m.time - time) > 0.0045:
            continue
        m.time = time


def _read_span(result, old, a, b, count):
    sample = stops._frames(result.file, result.source, result.field, max(0, a - 0.58), b + 0.32)
    if not sample:
        return
    t, frames = sample
    d = drift._travel(t, frames)
    if d is None:
        return
    # Use units of travelled distance to keep the appearance of each
    # key at the same scale as the original edge classifier's training data.
    plane = drift._expand(d, frames, d, 0, d[-1])
    lo, hi = np.interp([a + 0.013, b - 0.013], t, d)
    notes = [m for m in edges.detect(plane, result.field.seconds) if lo < m.time < hi]
    if len(notes) < max(12, count * 0.66) or len(notes) > count + 3:
        return
    # A thin red lip may straddle the two sampling rows. Require
    # independent support in the shifted view and no competing parent.
    half = 0.5 / HZ
    second = drift._expand(d + half, frames, d + half, 0, d[-1])
    for m in edges.detect(second, result.field.seconds):
        m.time -= half
        if m.kind != "tap" or m.air or m.confidence < 0.80 or not lo < m.time < hi:
            continue
        if not any(
            abs(q.time - m.time) < 0.012 and q.lane < m.lane + m.width and m.lane < q.lane + q.width
            for q in notes
        ):
            notes.append(m)
    if any(m.inferred_duration or m.kind in ("s_step", "exslide") or m.air_curve for m in notes):
        return
    _overlays(notes)
    serial = max(m.stream for m in result.markers)
    if not _untangle(plane, notes, serial) or len(notes) > count + 3:
        return
    view = result.views
    visible = (view.times >= t[0]) & (view.times <= t[-1])
    moved = view._replace(times=np.interp(view.times[visible], t, d), signal=view.signal[visible])
    for m in notes:
        if (
            m.kind in ("h_end", "tap", "ex", "s_end")
            and m.width >= 3
            and (not m.air or m.air_confidence < 0.8)
        ):
            direction = airscroll.fast_direction(moved, m, 0)
            if direction and direction[1] >= 0.75:
                m.air, m.air_confidence = direction
        if m.air in ("S", "H"):
            return
        start = m.time
        m.time = float(np.interp(start, d, t))
        if m.recovered_controls:
            m.recovered_controls = tuple(
                (float(np.interp(start + dt, d, t)) - m.time, x, w) for dt, x, w in m.recovered_controls
            )
    notes.sort(key=lambda m: (m.time, m.lane))
    if any(
        not any(
            abs(q.time - m.time) < 0.026
            and (q.lane, q.width, q.kind) == (m.lane, m.width, m.kind)
            and m.air in ("", q.air)
            for q in notes
        )
        for m in old
    ):
        return
    image = drift._expand(t, frames, d, a + 0.015, b - 0.015)
    profile = drift._profile(t, d, a, b, float(np.median(np.diff(d) / np.diff(t))))
    if not profile:
        return
    return notes, profile, image


def recover(result, auto=True):
    existing = result.markers
    windows = []
    for group, profile in enumerate(result.scrolls, 2):
        if not profile.travel or profile.slow <= 0:
            continue
        times = sorted({m.time for m in existing if m.stream and m.timeline == group})
        if len(times) >= 3:
            windows.append(times)
    if len(windows) < 2:
        return
    view = result.views
    hits = counter.sequence(view)
    if hits is None:
        return
    for x, y in pairwise(sorted(windows)):
        a, b = x[-1], y[0]
        if not 1.6 < b - a < 12:
            continue
        old = [m for m in existing if a + 0.012 < m.time < b - 0.012]
        if any(m.stream or m.air_curve or m.exterior or m.timeline or m.height_edits for m in old):
            continue
        q = np.interp([a + 0.06, b + 0.04], view.times, hits)
        n = round(float(q[1] - q[0]))
        if n < 2 * len(old) + 10:
            continue
        data = _read_span(result, old, a, b, n)
        if not data:
            continue
        notes, profile, image = data
        if auto:
            _tempo(result.timing, [x, y], notes)
        if result.timing.tempo:
            _snap(result.timing, notes)
        group = len(result.scrolls) + 2
        result.scrolls += (profile,)
        remove = set(map(id, old))
        existing[:] = [m for m in existing if id(m) not in remove] + [
            replace(m, timeline=group) for m in notes
        ]
        existing.sort(key=lambda m: (m.time, m.lane))
        lo = round((a + 0.015) * HZ)
        result.strip[lo : lo + len(image)] = image
