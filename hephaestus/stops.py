"""Measure the travel of a chord that stops, retreats and returns to judgment."""

from itertools import pairwise

import av
import cv2
import numpy as np

from . import airscroll, media
from .crush_runs import Run
from .decoration import Trace
from .edges import Marker
from .lettering import Scroll
from .projection import HZ


def _intervals(markers, steps):
    if len(steps) < 12:
        return
    times, delta, match, normal = np.asarray(steps).T
    hop = np.rint(np.diff(times, prepend=times[0]) * HZ)
    stopped = times[(abs(delta + hop) < 1.4) & (match > 0.82) & (normal < 0.64)]
    if not len(stopped):
        return
    groups = []
    for m in markers:
        if not groups or m.time - groups[-1][0].time > 0.012:
            groups.append([])
        groups[-1].append(m)
    for before, after in pairwise(groups):
        a, b = before[-1].time, after[0].time
        if not 0.88 < b - a < 7 or any(m.exterior or m.timeline for m in after):
            continue
        if sum(m.width for m in after if m.kind in ("ex", "exslide", "exhold")) < 8:
            continue
        seen = stopped[(stopped > a + 0.05) & (stopped < b - 0.35)]
        if len(seen) >= 9 and np.ptp(seen) > 0.25:
            yield before, after


def _frames(path, source, g, a, b):
    # Work in the longitudinal coordinate of the calibrated ground camera.
    q = np.arange(round(2.8 * g.seconds * HZ)) / (g.seconds * HZ)
    grid = g.map(q, 128)
    instants = []
    frames = []
    with av.open(str(path)) as stream:
        stream.streams.video[0].cctx.thread_count = 2
        stream.seek(round((a + source.origin) * av.time_base), backward=True)
        for frame in stream.decode(video=0):
            t = frame.time - source.origin
            if t < a:
                continue
            if t >= b:
                break
            frames.append(cv2.remap(media.picture(frame), *grid, cv2.INTER_LINEAR))
            instants.append(t)
    if len(frames) >= 12:
        return np.array(instants), np.stack(frames)


def _profile(times, frames, stop):
    blue, green, red = np.moveaxis(frames.astype("f"), 3, 0)
    gold = np.minimum.reduce((green - blue - 27, red - blue - 27, green - 125, red - 123))
    score = np.clip(gold / 54, 0, 1).mean(2)
    peak = score.argmax(1)
    around = (peak[:, None] + np.arange(-4, 6)).clip(0, frames.shape[1] - 1)
    weight = score[np.arange(len(peak))[:, None], around]
    centers = ((around + 0.5) * weight).sum(1) / np.maximum(0.0001, weight.sum(1))
    valid = np.flatnonzero((score.max(1) > 0.16) & (centers > 1))
    if not len(valid):
        return
    ids = np.split(valid, np.flatnonzero(np.diff(times[valid]) > 0.20) + 1)[-1]
    if len(ids) < 12 or times[ids[-1]] < stop - 0.080:
        return
    t = times[ids]
    y = centers[ids]
    still = np.flatnonzero(abs(np.diff(y)) < 1.3)
    held = max(np.split(still, np.flatnonzero(np.diff(still) > 1) + 1), key=len)
    if len(held) < 7:
        return
    first, last = held[0], held[-1] + 1
    if t[last] - t[first] < 0.22 or last >= len(t) - 5:
        return
    depth = float(np.median(y[first : last + 1]))
    if depth < 10 or np.ptp(y[first : last + 1]) > 3 or y[last:].max() < depth + 60 or y[-1] >= depth:
        return
    # Remove stationary jitter, then reduce the measured return to a
    # polyline in time/depth. Preserve the sign of each change in velocity.
    y[first : last + 1] = depth
    travel = np.column_stack([t * HZ, 1.017 * y - 0.86])
    travel = np.vstack((travel, [stop * HZ, 0.0]))
    line = cv2.approxPolyDP(travel.astype("f"), 1.0, False)[:, 0].astype(float) / HZ
    line[-1] = stop, 0.0
    if len(line) < 4 or np.any(np.diff(line[:, 0]) <= 0):
        return
    # Infer contact from the last moving frames, never from the still pose.
    near = np.flatnonzero((stop - t < 0.15) & (stop - t > 0.005))
    if len(near) < 3:
        return
    velocity, intercept = np.polyfit((stop - t[near]) * HZ, y[near], 1)
    if not 0.35 < velocity < 5.5 or abs(intercept) > 10:
        return
    travel = tuple((float(stamp), float(distance)) for stamp, distance in line)
    profile = Scroll(travel[0][0], max(travel[0][0], float(t[first])), stop, 1.0, 0.0, travel)
    return profile, ids[first : last + 1], depth / HZ, float(velocity)


def _caps(frames, ids, depth):
    # Use the narrow dark seams on the gold face to recover superimposed
    # short EX notes. Do not subdivide using the number of arrows alone.
    y = round(depth * HZ)
    image = np.median(frames[ids, y - 4 : y + 3], axis=0)
    b, g, r = np.moveaxis(image, 2, 0)
    gold = (np.minimum(g, r) - b).max(0)
    if np.any(gold.reshape(16, 8)[:, 2:-2].mean(1) < 75):
        return []
    splits = [x for x in range(1, 16) if gold[x * 8 - 1 : x * 8 + 1].mean() < 52]
    return [(x, y - x) for x, y in pairwise([0, *splits, 16])]


def _stack(image, field, depth, velocity, stop, clock, group):
    """A single vertical CRUSH has translucent interiors and one connected head."""
    b, g, r = np.moveaxis(image.astype("i2"), 2, 0)
    violet = (b > 129) & (g < 159) & (r > 45) & (b - r > 37) & (r - g > 11) & (b - g > 64)
    cx = round(field.cx)
    band = violet[:, cx - 225 : cx + 225].mean(1)
    edges = np.flatnonzero(np.diff(np.r_[False, band > 0.30, False])).reshape(-1, 2)
    horizon = field.base / field.slope
    d = field.judge_y + horizon
    possible = []
    for i, j in edges:
        if i < 124 or j > 650 or not 5 <= j - i <= 36:
            continue
        y = np.average(np.arange(i, j), weights=band[i:j]) + 1
        for z in range(11):
            pitch = field.slope * d * (y + horizon + 4.3) / (d - 49.3 * z)
            measured = (
                field.seconds * ((d - 49.3 * z) / (y + horizon) - 1 + 0.0077 * z)
                - 0.0033
                - (z - 3) * 0.00021
            )
            if not -0.043 < measured - depth < 0.007:
                continue
            half = round(pitch * 8)
            if half < 60 or cx - half < 0 or cx + half > image.shape[1]:
                continue
            if violet[i:j, cx - half + 12 : cx + half - 12].mean() >= 0.49:
                possible.append((z, measured - depth, y))
    best = []
    for head in possible:
        seq = [head]
        for row in possible:
            z, dt, cy = seq[-1]
            if row[0] == z - 1 and row[2] - cy > 10 and 0.0004 < row[1] - dt < 0.009:
                seq.append(row)
        if len(seq) > len(best):
            best = seq
    if len(best) < 4 or abs(best[-1][1]) > 0.007:
        return
    steps = len(best) - 1
    tick = round(clock.tick(stop) / 5) * 5
    period = round(np.median(np.diff([q[1] for q in best])) / velocity * clock.bpm * 8 / 5) * 5
    if period < 5:
        return
    t0, t1 = [float(clock.recording_time(j)) for j in (tick - steps * period, tick)]
    if t0 < 0 or t0 >= t1:
        return
    return Run(t0, 0, 16, t1, 0, 16, steps, best[0][0] * 20, best[-1][0] * 20, group)


def _side_lines(view, index, before, stack):
    # Fit side guides on their own height plane. They extend beyond the
    # ordinary field so the rectified sixteen-column strip is insufficient.
    g = view.field
    h = g.base / g.slope
    z = stack.height / 20
    depth = g.judge_y + h
    rows = np.arange(72, 147)
    pitch = g.slope * depth * (120 + rows * 3 + h) / (depth - 49.3 * z)
    for m in before:
        if m.kind != "ex" or m.width > 4 or m.lane not in (0, 16 - m.width):
            continue
        center = 2 * m.lane + m.width
        x = g.cx + (center / 2 - 8) * pitch
        col = np.rint((x - 129.5) / 4).astype(int)
        ok = (col >= 2) & (col < 254)
        if ok.mean() < 0.66 or stack.time <= m.time + 0.015:
            continue
        strength = view.signal[index, rows[ok, None], col[ok, None] + np.arange(-2, 3)].max(1)
        if np.mean(strength > 29) > 0.76:
            yield Trace(
                "5",
                [
                    (m.time, center, 0),
                    (m.time + 0.003, center, stack.height),
                    (stack.time, center, stack.height),
                ],
                stack.timeline,
            )


def recover(result, motion):
    if result.views is None or not motion.steps:
        return
    markers = result.markers
    for before, after in list(_intervals(markers, motion.steps)):
        a, stop = before[-1].time, after[0].time
        if any(c.start < stop and a < c.resume for c in result.scrolls):
            continue
        data = _frames(result.file, result.source, result.field, a, stop)
        if not data:
            continue
        times, frames = data
        measurement = _profile(times, frames, stop)
        if not measurement:
            continue
        profile, ids, depth, velocity = measurement
        spans = _caps(frames, ids, depth)
        if len(spans) < 2 or any(
            (m.lane, m.width) not in spans for m in after if m.kind.startswith("ex")
        ):
            continue
        group = len(result.scrolls) + 2
        view = result.views
        photos = np.searchsorted(view.times, times[ids] - 0.004).clip(0, len(view.times) - 1)
        held = view._replace(times=np.full(len(photos), stop - depth), signal=view.signal[photos])
        result.scrolls += (profile,)
        for m in markers:
            if stop <= m.time < stop + 3.1 * result.field.seconds and not m.timeline:
                m.timeline = group
        for x, width in spans:
            if any(m.lane == x and m.width == width and m.kind in ("tap", "ex", "flick") for m in after):
                continue
            cap = Marker(stop, x, width, "ex", 0.65, timeline=group)
            direction = airscroll.fast_direction(held, cap, profile.start)
            if direction and direction[0].startswith("D"):
                cap.air, cap.air_confidence = direction
                markers.append(cap)
        markers.sort(key=lambda m: (m.time, m.lane))
        mid = len(ids) // 2
        frame = media.read_frame(result.file, float(times[ids[mid]]))
        stack = _stack(frame, result.field, depth, velocity, stop, result.timing, group)
        if not stack or any(abs(q.time - stop) < 0.08 for q in result.crushes):
            continue
        result.runs += (stack,)
        for line in _side_lines(view, photos[mid], before, stack):
            x = line.points[0][1]
            result.traces = tuple(
                q
                for q in result.traces
                if not (
                    q.color == line.color
                    and q.points[0][0] >= a - 0.02
                    and q.points[-1][0] <= stop + 0.08
                    and abs(q.points[0][1] - x) <= 1.5
                )
            ) + (line,)
