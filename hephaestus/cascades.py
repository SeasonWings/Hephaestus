"""Identify stacks of co-moving SLIDEs that release one voice per AIR cap."""

from collections import Counter
from dataclasses import replace
from itertools import pairwise

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import airscroll, counter, speed
from .crush import Box
from .edges import Marker
from .lettering import Scroll
from .projection import HZ


def _intervals(markers, views):
    count = None
    for i, (a, b) in enumerate(pairwise(markers)):
        if (
            not a.kind.endswith("slide")
            or a.air
            or a.timeline
            or a.exterior
            or a.inferred_duration
            or a.confidence < 0.69
            or not 3 <= a.width <= 12
            or not 0.4 < b.time - a.time < 3.3
        ):
            continue
        if a.stream and (
            a.stream != b.stream or b.kind != "s_end" or b.air or a.recovered_controls is None
        ):
            continue
        if i and a.time - markers[i - 1].time < 0.018:
            continue
        if count is None:
            count = counter.sequence(views)
            if count is None:
                return
        lo, hi = np.searchsorted(views.times, [a.time + 0.01, b.time - 0.015])
        pulses = np.diff(count[lo:hi])
        if len(pulses) < 8 or pulses.sum() < 38 or np.count_nonzero(pulses > 0.8) < 6:
            continue
        mid = len(pulses) // 2
        if pulses[: min(6, mid)].max() >= 7 and pulses[:mid].sum() > 1.3 * pulses[mid:].sum():
            yield a, b, float(pulses.sum())


def _speed_grid(times, raw, width, start, stop, field):
    # A green terminal lip is visible above a white saturated stack even
    # when no centerline is visible. Reproject it at candidate scroll rates.
    cells = raw.reshape(len(times), raw.shape[1], 16, 8, 3)[:, :, :, 1:7].mean(3, dtype="f")
    blue, g, r = np.moveaxis(cells, 3, 0)
    glow = np.clip(np.minimum(g - 85, g - np.maximum(blue, r) - 8) / 83, 0, 1)
    response = sliding_window_view(glow, width, axis=2).mean(-1)
    pos = np.arange(raw.shape[1])
    best = 0
    detected = None
    for rate in np.arange(1.0, 4.01, 0.125):
        dt = field.seconds * HZ / (180 * rate)
        y = np.rint(times[:, None] * HZ + pos[None, :] * dt).astype(int) - start
        good = (y >= 0) & (y < stop - start) & (pos >= 6)
        rows = y[good]
        norm = np.maximum(1, np.bincount(rows, minlength=stop - start))
        matrix = np.stack(
            [np.bincount(rows, weights=q, minlength=stop - start) / norm for q in response[good].T],
            axis=1,
        )
        smoothed = gaussian_filter1d(matrix, 0.70, axis=0)
        power = smoothed.max(1)
        hits = find_peaks(power, distance=11, height=0.28, prominence=0.13)[0]
        score = float(np.sum(power[hits] ** 2))
        if score > best:
            best = score
            tips = hits[power[hits] > 0.43]
            detected = float(rate), tips, smoothed[tips].argmax(1)
    return detected


def _releases(path, views, head, end, activity, clock):
    start, stop = round(head.time * HZ), round(end.time * HZ)
    sampled = speed._rectify(path, start, stop, views.field)
    if sampled is None:
        return
    times, _, raw = sampled
    grid = _speed_grid(times, raw, head.width, start, stop, views.field)
    if grid is None:
        return
    rate, rows, lanes = grid
    n = len(rows)
    if not 8 <= n <= 32 or rate < 1.25 or not 0.52 < 2 * activity / (n * (n + 1)) < 1.5:
        return
    order = np.arange(1, n + 1)
    period, base = np.polyfit(order, rows, 1)
    if not 13 < period < 95 or abs(base) > 6 or np.max(abs(rows - base - order * period)) > 1.8:
        return
    # Require a continuous ribbon of the measured width between successive
    # caps. A series of unrelated slanted AIRs must not create a long note.
    image = speed._integrate(times, raw, start, stop, views.field, rate)
    u = np.array([0.25, 0.5, 0.75])
    y = np.rint(base + period * (order[:, None] - 1 + u)).astype(int)
    if y.min() < 0 or y.max() >= len(image):
        return
    x = np.interp(order[:, None] - 1 + u, np.arange(n + 1), np.r_[head.lane, lanes])
    cols = np.rint((x[:, :, None] + head.width * np.array([0.22, 0.5, 0.78])) * 8 - 0.5).astype(int)
    samples = image[y[:, :, None], cols]
    if np.mean(np.minimum(samples[:, :, :, 0], samples[:, :, :, 1]) > 78) < 0.79:
        return
    # The colored center is a little before the geometric cap edge.
    origin = (start + base + 1.3) / HZ
    tick = round(clock.tick(origin) / 5) * 5
    step = round(period / HZ * clock.bpm * 8 / 5) * 5
    points = [float(clock.recording_time(tick + i * step)) for i in range(n + 1)]
    if abs(points[0] - head.time) > 0.009 or abs(points[-1] - origin - n * period / HZ) > 0.005:
        return
    if points[-1] > end.time + 0.006 or np.any(np.diff(points) <= 0):
        return
    local = views._replace(field=replace(views.field, seconds=views.field.seconds / rate))
    tails = []
    for t, x in zip(points[1:], lanes, strict=True):
        cap = Marker(t, int(x), head.width, "s_end", 0.72)
        direction = airscroll.fast_direction(local, cap, points[0])
        if direction:
            cap.air, cap.air_confidence = direction
        tails.append(cap)
    if sum(bool(m.air) for m in tails) >= 0.8 * n:
        return local.field, rate, points[0], tails


def _violet_rows(faces, field, tails):
    """Vote for a common width of aligned CRUSH faces, allowing changing heights."""
    if not len(faces):
        return
    samples = np.asarray(
        [row for row in faces if tails[0].time - 0.25 <= row[0] <= tails[-1].time + 0.008]
    )
    if not len(samples):
        return
    st, x, y, w, _ = samples.T
    levels = np.arange(11)[None, :]
    depth = field.judge_y + field.base / field.slope
    horizon = y[:, None] + field.base / field.slope
    plane = depth - 49.3 * levels
    pitch = field.slope * depth * (horizon + 4.3) / plane
    centers = (x[:, None] - field.cx) / pitch + 8
    widths = w[:, None] / pitch + 0.25
    when = st[:, None] + field.seconds * (plane / horizon - 1 + 0.0077 * levels)
    frames, index = np.unique(st, return_inverse=True)
    votes = []
    for m in tails:
        dx = centers - m.lane - m.width / 2
        dt = (when - m.time) / field.seconds
        shapes = {}
        for size in range(1 if m.width % 2 else 2, m.width + 1, 2):
            good = (abs(dt) < 0.055) & (abs(dx) < 0.3) & (abs(widths - size) < 0.45)
            weight = (
                np.exp(-0.5 * ((dx / 0.127) ** 2 + ((widths - size) / 0.196) ** 2 + (dt / 0.022) ** 2))
                * good
            )
            # Count each frame at most once when two faces overlap.
            by_frame = np.zeros((len(frames), weight.shape[1]))
            np.maximum.at(by_frame, index, weight)
            val = by_frame.sum(0)
            level = int(val.argmax())
            strength = float(val[level])
            if strength:
                shapes[size] = (strength, level, int(np.sum(by_frame[:, level] > 0.1)))
        votes.append(shapes)
    supported = Counter(size for row in votes for size, (s, _, n) in row.items() if n >= 2 and s > 1.1)
    if not supported:
        return
    width, matches = supported.most_common(1)[0]
    if matches < 0.65 * len(tails):
        return
    for m, row in zip(tails, votes, strict=True):
        score, z, n = row.get(width, (0, 0, 0))
        if n and score > 0.30:
            yield Box(m.time, m.lane + (m.width - width) // 2, width, z * 20, m.timeline)


def recover(path, views, markers, clock, scrolls, crushes, faces):
    """Replace the coarse path only when every intermediate point is accounted for."""
    serial = max((m.stream for m in markers), default=0)
    changes = list(scrolls)
    boxes = list(crushes)
    for a, b, activity in list(_intervals(markers, views)):
        if any(s.start < b.time and a.time < s.resume for s in changes):
            continue
        result = _releases(path, views, a, b, activity, clock)
        if not result:
            continue
        field, rate, begin, tails = result
        group = len(changes) + 2
        changes.append(Scroll(begin, begin, tails[-1].time, 1.0, rate))
        markers[:] = [m for m in markers if m is not a and not (a.stream and m is b)]
        for j, m in enumerate(tails):
            serial += 1
            m.timeline = group
            markers.append(
                replace(
                    a, time=begin, stream=serial, timeline=group, recovered_controls=(), confidence=0.64
                )
            )
            markers.extend(
                Marker(q.time, q.lane, q.width, "s_step", 0.72, stream=serial, timeline=group)
                for q in tails[:j]
            )
            markers.append(replace(m, stream=serial))
        for box in _violet_rows(faces, field, tails):
            if not any(
                abs(o.time - box.time) < 0.018 and (o.lane, o.width) == (box.lane, box.width)
                for o in boxes
            ):
                boxes.append(box)
    if len(changes) > len(scrolls):
        markers.sort(key=lambda m: (m.time, m.lane))
        boxes.sort(key=lambda b: (b.time, b.lane, b.height, b.width))
    return tuple(changes), tuple(boxes)
