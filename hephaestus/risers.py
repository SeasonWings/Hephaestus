"""Fit colored rising traces from the optical flow of mirrored strands."""

import av
import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from .decoration import Trace
from .media import picture
from .projection import HZ


def _sources(ground, high, markers):
    rows = {}
    for m in markers:
        if not m.timeline and not m.exterior:
            rows.setdefault(round(m.time * HZ), []).append(m)
    for row, group in sorted(rows.items()):
        if row < 210 or row > len(ground) - 162:
            continue
        elevated = any(m.air and not m.air.startswith("D") for m in group)
        lower = len(group) >= 2 and any(m.kind.endswith("hold") or m.kind == "h_end" for m in group)
        for plane, up in ((ground, False), (high, True)):
            if not (up and elevated or not up and lower):
                continue
            image = np.median(plane[row + 4 : row + 28 : 2], axis=0).astype("u1")
            hue, sat, value = cv2.cvtColor(image[None], cv2.COLOR_BGR2HSV)[0].astype("f").T
            energy = sat / 255 * value
            sides = np.minimum(energy[:128], energy[128:][::-1])
            same = abs((hue[:128] - hue[128:][::-1] + 90) % 180 - 90) < 13
            peaks = {}
            for i in find_peaks(sides * same, prominence=29, height=55, distance=8)[0]:
                color = hue[i]
                if 41 <= color <= 58 or 76 < color < 175 or (not up and color < 32):
                    continue
                ix = np.arange(max(0, i - 7), min(128, i + 8))
                good = ix[(sides[ix] > 45) & (abs((color - hue[ix] + 90) % 180 - 90) < 10)]
                if not 2 <= len(good) <= 11:
                    continue
                center = (np.average(good, weights=sides[good]) + 0.5) / 16
                x = round((center if up else center + 0.14) * 2) / 2
                if not 1 <= x <= 7.5:
                    continue
                if not up:
                    other = np.median(plane[row + 92 : row + 158 : 6], axis=0).astype("u1")
                    h, s, v = cv2.cvtColor(other[None], cv2.COLOR_BGR2HSV)[0].astype("f").T
                    fixed = (abs((h - color + 90) % 180 - 90) < 14) & (s * v > 7800)
                    if fixed[max(0, i - 5) : i + 5].sum() > 3:
                        continue
                peaks[x] = int(color)
            if len(peaks) >= (2 if up else 1) and (not up or max(peaks) - min(peaks) >= 1):
                yield row / HZ, up, peaks


def _frames(file, source, groups):
    # Only sparse rows are needed for a perspective fit. Share frames
    # between successive gestures to avoid repeated keyframe seeking.
    ys = np.arange(132, 642, 24)
    with av.open(str(file)) as stream:
        stream.streams.video[0].cctx.thread_count = 2
        decoder = None
        buffer = []
        for t, up, peaks in groups:
            buffer = [(u, im) for u, im in buffer if u >= t - 0.33]
            if not buffer:
                stream.seek(round((source.origin + max(0, t - 0.4)) * av.time_base))
                decoder = stream.decode(video=0)
            if not buffer or buffer[-1][0] < t + 1.15:
                for frame in decoder:
                    stamp = frame.time - source.origin
                    if stamp >= t - 0.33 and (not buffer or stamp - buffer[-1][0] > 0.076):
                        buffer.append((stamp, cv2.cvtColor(picture(frame)[ys], cv2.COLOR_BGR2HSV)))
                        if stamp >= t + 1.15:
                            break
            if len(buffer) > 6:
                times, hsv = zip(*buffer)
                yield t, up, peaks, (np.array(times), np.stack(hsv), ys)


def _votes(field, clip, t, x, z, hue, rates, speeds):
    ts, hsv, rows = clip
    h, s, v = np.moveaxis(hsv.astype("f"), 3, 0)
    near = np.clip((17 - abs((h - hue + 90) % 180 - 90)) / 8, 0, 1)
    color = np.clip((v - 55) / 65, 0, 1) * np.clip((s - 55) / 100, 0, 1) * near
    floor = cv2.blur(color.reshape(-1, 1280), (31, 1)).reshape(color.shape)
    color = np.minimum(color, color - floor + 0.60)
    baseline = cv2.blur(color.reshape(-1, 1280), (31, 1)).reshape(color.shape)
    light = maximum_filter1d((color * np.clip((color - baseline) * 2, 0, 1)) ** 0.6, 3, axis=2)
    # Invert the perspective equation on each camera row for each
    # candidate rise speed, then test both lateral motions in that row.
    horizon = field.base / field.slope
    depth = field.judge_y + horizon
    offset = 1 + (t - ts[None, :, None]) / field.seconds - 0.0077 * z
    h0 = rows[None, None, :] + horizon
    dt = (depth - 49.3 * z - h0 * offset) / (
        49.3 * rates[:, None, None] + h0 * (1 / field.seconds - 0.0077 * rates[:, None, None])
    )
    depth_scale = field.slope * depth / (offset + dt * (1 / field.seconds - 0.0077 * rates[:, None, None]))
    good = (dt > 0.025) & (dt < 0.8) & (z + rates[:, None, None] * dt < 12)
    scores = []
    for dx in speeds:
        coord = field.cx + depth_scale * (x - 8 + dx * dt)
        area = 0
        support = 0
        for col in (coord, 2 * field.cx - coord):
            valid = (
                good
                & (col > 5)
                & (col < 1274)
                & ~((col < 310) & (rows < 336))
                & ~((col < 395) & (rows < 240))
                & ~((col < 180) & (rows > 430))
            )
            ix = np.rint(col).astype("i4").clip(0, 1279)
            val = light[np.arange(len(ts))[None, :, None], np.arange(len(rows))[None, None, :], ix]
            area = area + (val * valid).sum((1, 2))
            support = support + valid.sum((1, 2))
        scores.append(area / np.maximum(80, support))
    return np.stack(scores, axis=1)


def _measure(file, source, field, ground, high, markers, boxes):
    groups = list(_sources(ground, high, markers))
    if not groups:
        return
    speeds = np.arange(-5.5, 5.51, 0.25)
    rates = np.arange(3.0, 18.1, 0.5)
    for t, up, roots, clip in _frames(file, source, groups):
        z = 4 if up else 0
        start = t + 0.004 if up else t
        votes = []
        for x, hue in roots.items():
            # Red and amber branches may have a common first few pixels.
            for color in (hue, 21) if up and (hue < 9 or hue > 171) else (hue,):
                signal = _votes(field, clip, start, x, z, color, rates, speeds)
                if signal.max() > 0.65:
                    votes.append((x, color, signal))
        if len(votes) < (2 if up else 1):
            continue
        i = np.argmax(np.mean([v.max(1) for _, _, v in votes], axis=0))
        if min(v[i].max() for _, _, v in votes) < 0.80:
            continue
        chosen = [v[i].argmax() for _, _, v in votes]
        # Mirrored fans often have one measured speed magnitude, even when
        # two colors depart in opposite directions from the same root.
        if up and len(chosen) >= 2 and np.ptp(np.abs(speeds[chosen])) <= 0.5:
            common = np.mean([np.maximum(v, v[:, ::-1]) for _, _, v in votes], axis=0)
            j, ix = np.unravel_index(common.argmax(), common.shape)
            shared = [ix if v[j, ix] > v[j, -1 - ix] else len(speeds) - 1 - ix for _, _, v in votes]
            if min(v[j, sel] for (_, _, v), sel in zip(votes, shared)) > 0.77:
                i, chosen = j, shared
            if all(abs(speeds[ix]) <= 0.4 for ix in chosen):
                zero = np.argmin(abs(speeds))
                upright = np.mean([v[:, zero] for _, _, v in votes], axis=0)
                i = int(upright.argmax())
                chosen = [zero] * len(chosen)
        rate = rates[i]
        for (x, hue, strength), idx in zip(votes, chosen):
            speed = speeds[idx]
            tone = (
                "5"
                if hue >= 58 and hue <= 76
                else "4"
                if 32 <= hue <= 41
                else "2"
                if 10 <= hue < 32
                else "1"
            )
            if not up:
                if speed >= -0.25:
                    continue
                duration = (0.5 - x) / speed
                if not 0.25 < duration < 2.0 or not 9.5 < rate * duration < 16:
                    continue
                near = [m.time - t for m in markers if abs(m.time - t - duration) < 0.07]
                if near:
                    duration = min(near, key=lambda v: abs(v - duration))
                end_x = 0.5
                level = round(rate * duration)
            elif abs(speed) < 0.4:
                # The highest visible part may continue to a cluster of
                # independently detected CRUSH faces.
                level = round((field.judge_y - 120) / 49.3)
                duration = (level - z) / rate
                end_x = x
            else:
                distance = round((15 - z) / rate * speed * 2) * 0.5
                duration = distance / speed
                level = round(2 * (rate * duration + z)) / 2
                end_x = x + distance
            if not 0.5 <= end_x <= 15.5 or duration < 0.15:
                continue
            for direction in (-1, 1):
                col = round(16 + 2 * direction * (x - 8))
                last = round(16 + 2 * direction * (end_x - 8))
                points = [(float(t), col, 0)]
                if up:
                    points.append((float(start), col, 80))
                stop = float(start + duration)
                points.append((stop, last, round(level * 20)))
                if up and abs(speed) < 0.4:
                    tails = [b.time for b in boxes if stop + 0.05 < b.time < stop + 0.65 and b.height > 80]
                    if len(tails) >= 2:
                        points.append((float(np.median(tails)), last, round(level * 20)))
                yield Trace(tone, points)


def detect(file, source, field, ground, high, markers, boxes):
    lines = list(_measure(file, source, field, ground, high, markers, boxes))
    # A run of regular pulses supplies the missing end time when one of
    # the lines disappears behind a side panel. Preserve irregular gestures.
    groups = {}
    for j, line in enumerate(lines):
        if len(line.points) != 2:
            continue
        (a, x, _), (b, y, z) = line.points
        groups.setdefault((x, y), []).append((j, a, b - a, z))
    for events in groups.values():
        if len(events) < 4:
            continue
        times = np.array([e[1] for e in events])
        step = np.median(np.diff(times))
        if step < 0.1 or np.max(abs(np.diff(times) - step)) > 0.042:
            continue
        durations = np.array([e[2] for e in events])
        count = round(np.median(durations) / step)
        if count < 1 or np.mean(abs(durations - count * step) < 0.05) < 0.65:
            continue
        height = round(np.median([e[3] for e in events]))
        for i, (_, begin, duration, _) in enumerate(events):
            if abs(duration - count * step) < 0.04 or abs(duration - count * step) > step * 0.4:
                continue
            idx = events[i][0]
            first, last = lines[idx].points
            end = times[i + count] if i + count < len(times) else begin + count * step
            lines[idx] = Trace(lines[idx].color, [first, (float(end), last[1], height)])
    return lines


def _weave(field, t, duration, clip):
    """Joint search for two mirrored zigzags with a common rate of ascent."""
    stamps, frames, y = clip
    h, s, v = np.moveaxis(frames.astype("f"), 3, 0)
    val = np.clip((v - 50) / 45, 0, 1) * np.clip((s - 65) / 80, 0, 1)
    green, cyan = [np.clip((20 - abs(h - hue)) / 12, 0, 1) * val for hue in (61, 90)]
    ink = maximum_filter1d(np.maximum(green, cyan), size=4, axis=2)
    if ((ink.max(1) > 0.5).sum(1) > 64).mean() < 0.3:
        return
    radius = field.base / field.slope
    depth = field.judge_y + radius
    lift = np.arange(1.0, 18.1, 0.5)
    rate = lift[:, None, None] / duration
    den = 1 + (t - stamps[None, :, None]) / field.seconds - 0.0077 * 4
    alt = y[None, None, :] + radius
    dt = (depth - 49.3 * 4 - alt * den) / (49.3 * rate + alt * (1 / field.seconds - 0.0077 * rate))
    z = 4 + rate * dt
    divisor = den + dt / field.seconds - 0.0077 * (z - 4)
    pitch = field.slope * depth / np.maximum(0.08, divisor)
    visible = (dt > 0.018) & (dt < duration - 0.02) & (z < 12.5) & (divisor > 0.28)
    best = []

    def sample(data, col):
        x = np.rint(col).astype(int).clip(0, 1279)
        return data[np.arange(len(stamps))[None, :, None], np.arange(len(y))[None, None, :], x]

    for count in range(3, 45):
        u = abs((dt * count / duration - 1) % 2 - 1)
        scores = []
        for amplitude in np.arange(2, 7.51, 0.5):
            dist = pitch * (1 - 2 * u) * amplitude
            valid = visible & (abs(dist) < 630)
            support = (sample(ink, field.cx + dist) + sample(ink, field.cx - dist)) * 0.5
            quality = (support * valid).sum((1, 2)) / np.maximum(77, valid.sum((1, 2)))
            j = quality.argmax()
            scores.append((quality[j], count, amplitude, int(j)))
        best.append(max(scores))
    best.sort(reverse=True)
    quality, count, amplitude, j = best[0]
    if quality < 0.28 or quality < best[1][0] * 1.35:
        return
    dist = pitch * (1 - 2 * abs((dt * count / duration - 1) % 2 - 1)) * amplitude
    valid = visible[j] & (abs(dist[j]) < 630)
    positive = (sample(cyan - green, field.cx + dist) - sample(cyan - green, field.cx - dist))[j]
    return count, amplitude, lift[j], bool(np.sum(positive[valid]) > 0)


def weaves(path, source, field, markers, bars, lines):
    """A sustained center trace and an independently measured end bar anchor the fit."""
    for line in lines:
        (start, x, height), end = line.points[0], line.points[-1][0]
        if x != 16 or height != 80 or end - start < 0.9 or line.color != "3":
            continue
        peers = [m for m in markers if m.air and abs(m.time - start) < 0.012]
        arms = [m.lane + m.width / 2 for m in peers if m.lane + m.width / 2 < 8]
        targets = [
            a
            for a in bars
            if abs(a.time - end) < 0.075 and a.confidence > 0.8 and a.lane + a.width / 2 == 8
        ]
        if len(peers) < 3 or not arms or not targets:
            continue
        duration = min(targets, key=lambda a: abs(a.time - end)).time - start
        times, frames = [], []
        rows = np.arange(132, 642, 16)
        with av.open(str(path)) as clip:
            clip.streams.video[0].cctx.thread_count = 2
            clip.seek(round((source.origin + max(0, start - 0.22)) * av.time_base))
            for frame in clip.decode(video=0):
                stamp = frame.time - source.origin
                if stamp > end:
                    break
                if stamp < start - 0.2 or (times and stamp - times[-1] < 0.026):
                    continue
                times.append(stamp)
                frames.append(cv2.cvtColor(picture(frame)[rows], cv2.COLOR_BGR2HSV))
        if len(times) < 8:
            continue
        match = _weave(field, start, duration, (np.array(times), np.stack(frames), rows))
        if not match:
            continue
        count, amplitude, rise, right_cyan = match
        for sign in (-1, 1):
            first = round(2 * (8 + sign * (8 - min(arms))))
            pts = [(float(start), first, 0), (float(start + 0.004), first, 80)]
            for j in range(1, count + 1):
                center = round(16 + 2 * amplitude * sign * (-1) ** j)
                pts.append(
                    (float(start + duration * j / count), center, round(20 * (4 + rise * j / count)))
                )
            yield Trace("6" if (sign > 0) == right_cyan else "5", pts)
