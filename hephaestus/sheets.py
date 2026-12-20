"""Recover pairs that expand about one fixed edge or sweep across both rims."""

from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from . import contours, counter
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def lobes(ground, local, scale, pad):
    # Two expanding SLIDEs can share their head and tail. Both center lines
    # have to be visible on opposite sides of the terminal column.
    last = -1
    for a in local:
        if not a.kind.endswith("slide") or a.time < last - 0.01 or a.stream:
            continue
        for b in local:
            dt = b.time - a.time
            if b.stream or b.kind != "s_end" or not 0.21 < dt < 1.75 or b.width > 7:
                continue
            if (b.width != a.width or b.lane != a.lane) and a.width < 12:
                continue
            center = _center(b)
            radius = round((16 - b.width) / 2 * COL)
            mid = round((center + pad) * COL)
            rows = np.arange(round((a.time + 0.008) * HZ), round((b.time - 0.006) * HZ))
            if rows[0] < 0 or rows[-1] >= len(ground):
                continue
            img = ground[rows, mid - radius - 8 : mid + radius + 8]
            heat, _ = contours.signal(img, False)
            half = heat.shape[1] // 2
            both = np.minimum(heat[:, half:], heat[:, half - 1 :: -1])
            both[:, :6] = 0
            both = gaussian_filter1d(both, 1, axis=1)
            idx = both.argmax(1)
            good = both.max(1) > 0.53
            if good.mean() < 0.47:
                continue
            xs = (idx[:, None] + np.arange(-5, 6)).clip(0, half - 1)
            ink = both[np.arange(len(rows))[:, None], xs] ** 1.6
            d = ((ink * xs).sum(1) / ink.sum(1).clip(0.0001) + 0.5) / COL
            d0 = median_filter(d, 7, mode="nearest")
            good &= abs(d - d0) < 0.35
            if good.mean() < 0.47 or np.percentile(d[good], 85) < 1.8:
                continue
            t = rows / HZ + 0.001 * scale
            tt = t[good]
            delta = d[good]
            # Ignore false stationary peaks in the painted field.
            if np.max(abs(np.diff(delta))) > 1.2:
                continue
            mirrored = np.interp(a.time + b.time - tt, tt, delta)
            if np.median(abs(mirrored - delta)) > 0.12:
                continue
            r = gaussian_filter1d(np.interp(t, np.r_[a.time, tt, b.time], np.r_[0, delta, 0]), 1.5)
            extent = b.width + 2 * r
            if (
                center - np.max(r) - np.max(extent) / 2 > -0.35
                and center + np.max(r) + np.max(extent) / 2 < 16.35
            ):
                continue
            last = b.time
            for sign in [-1, 1]:
                controls = []
                first = a
                if a.width != b.width:
                    first = replace(b, time=a.time + 2 / HZ, kind="control", air="")
                    controls.append(first)
                controls.extend(contours.fit(first, b, t, center + sign * r, extent, extended=True))
                yield [a, b], controls
            break


def sweeps(ground, local, candidates, scale, pad):
    for a in local:
        if not a.kind.endswith("slide") or a.width > 6:
            continue
        if a.lane != 0 and a.lane + a.width != 16:
            continue
        # A compact recovery may have stopped at the cropped rim of an
        # extended tail. Never discard a chain with actual intermediate keys.
        old = [m for m in local if m is not a and m.stream == a.stream] if a.stream else []
        if a.stream and (not a.recovered_controls or len(old) != 1 or old[0].kind != "s_end"):
            continue
        start = _center(a)
        for lip in candidates:
            if old and (abs(lip.time - old[0].time) > 0.007 or old[0].air):
                continue
            dt = lip.time - a.time
            if lip.kind not in ("s_end", "flick") or not 0.16 < dt < 1.25:
                continue
            if abs(start - _center(lip)) < 10 or (start - 8) * (_center(lip) - 8) >= 0:
                continue
            guess = lip.lane if start < 8 else lip.lane + lip.width - a.width
            b = (
                replace(lip, lane=guess, width=a.width)
                if lip.kind == "s_end"
                else Marker(lip.time, guess, a.width, "s_end", 0.66)
            )
            s = contours.measure(ground, a, b, pad=pad, scale=scale)
            if s is None or np.ptp(s.x) < 8 or (s.strength > 0.31).mean() < 0.69:
                continue
            mirror = np.interp(a.time + b.time - s.times, s.times, s.x)
            mid = s.x + mirror - start - a.width / 2
            end = round(float(np.median(mid)))
            if abs(end - guess) > 0.5 or np.median(abs(mid - end)) > 0.17:
                continue
            if not (end < 0 or end + a.width > 16):
                continue
            b.lane = end
            dx = np.minimum(abs(s.x - start), abs(s.x - _center(b)))
            width = np.clip(a.width + 2 * dx, a.width, 16)
            if np.mean(abs(s.width - width) < 1.6) < 0.32:
                continue
            yield a, b, lip, contours.fit(a, b, s.times, s.x, width, extended=True)
            break


def _landing_columns(img, scale):
    # The white border trails each green action arrow's landing. Estimate
    # the time on every column, then join adjacent columns into a cap.
    ds = max(1, round(4 * scale))
    b, g, r = np.moveaxis(img[:, COL // 2 :: COL].astype("i2"), 2, 0)
    low = np.minimum(np.minimum(b, g), r)
    green = g - np.maximum(b, r)
    if len(low) <= ds:
        return []
    after = low[ds:]
    before = green[:-ds]
    step = np.minimum(before, (after - low[:-ds] - 24) * 0.58)
    score = np.minimum(step, after - 72)
    first = np.argmax(score, axis=0)
    cols = score.max(0) > 29
    entries = []
    for i in np.where(cols)[0]:
        t = first[i] + ds
        sub = low[max(0, t - 2) : t + 4, i]
        t = max(0, t - 2) + int(sub.argmax())
        entries.append((int(i), int(t)))
    return entries


def _staircase(img, scale, pad):
    entries = _landing_columns(img, scale)
    if len(entries) < pad + 16:
        return
    groups = []
    for i, j in entries:
        if (
            groups
            and i == groups[-1][-1][0] + 1
            and abs(j - np.median([q for _, q in groups[-1]])) < 4 * scale
        ):
            groups[-1].append((i, j))
        else:
            groups.append([(i, j)])
    if len(groups) < 9:
        return
    # Match the visible half of a symmetric staircase and infer a clipped
    # last cap only when the same staircase continues across the full strip.
    high = groups[0] if groups[0][0][1] < groups[-1][0][1] else groups[-1]
    direction = 1 if high is groups[0] else -1
    if direction < 0:
        groups = groups[::-1]
    span = img.shape[1] // COL
    widths = [len(g) for g in groups]
    sizes = []
    for width in widths:
        if sum(sizes) >= span // 2:
            break
        sizes.append(width)
    if sum(sizes) != span // 2 or len(set(sizes)) < 2:
        return
    widths = sizes + sizes[::-1]
    if len(groups) < len(widths) - 2:
        return
    positions = np.cumsum([0, *widths])
    if direction < 0:
        positions = span - positions
    lanes = np.minimum(positions[1:], positions[:-1])
    times = np.array([np.median([j for _, j in g]) for g in groups[: len(widths)]])
    times -= 2.55 * scale
    count = len(times)
    abscissa = np.arange(count)
    # The outermost columns enter the camera last and the camera
    # masks the avatar. Give them less weight than unobstructed columns.
    pitch, start = np.polyfit(abscissa, times, 1, w=np.sqrt(widths[:count]))
    if not 5 < pitch < 28 or np.max(abs(times - start - pitch * abscissa)) > 2.8:
        return
    if sum(abs(int(x) - g[0][0]) > 1 for x, g in zip(lanes, groups)) > 1:
        return
    return [(float(start + i * pitch), int(x) - pad, wd) for i, (x, wd) in enumerate(zip(lanes, widths))]


def cascade(ground, local, outer, scale, pad):
    # Search for a pair of border starts followed by many adjacent staggered lips.
    for a in local:
        if a.stream or a.lane != 0 or not a.kind.endswith("slide") or not 2 <= a.width <= 8 or 16 % a.width:
            continue
        right = next(
            (
                m
                for m in local
                if m.kind.endswith("slide")
                and not m.stream
                and m.lane + m.width == 16
                and m.width == a.width
                and abs(m.time - a.time) < 0.008
            ),
            None,
        )
        if right is None:
            continue
        near = [m for m in local + outer if m.kind == "s_end" and m.air and 0.19 < m.time - a.time < 1.72]
        if len(near) < 5:
            continue
        center = round(np.median([m.time for m in near]) * HZ)
        start = max(0, center - 118)
        end = min(len(ground), center + 125)
        caps = _staircase(ground[start:end], scale, pad)
        ncol = 16 // a.width
        if caps is None or len(caps) % ncol:
            continue
        # A compact triangular body meets all outgoing paths at one measured
        # point. Estimate its arrival and departure by fitting both edges.
        first = round(a.time * HZ)
        pitch = caps[1][0] - caps[0][0]
        peak = start + caps[0][0] - 1.65 * scale
        samples = np.arange(first + round(0.29 * (peak - first)), first + round(0.86 * (peak - first)))
        if len(samples) < 40 or samples[0] < 0:
            continue
        if samples[-1] >= len(ground):
            continue
        img = ground[samples, pad * COL : (pad + 16) * COL]
        b, g, r = np.moveaxis(img.astype("i2"), 2, 0)
        cyan = (b > 134) & (g > 125) & (np.minimum(b, g) - r > 33)
        slopes = [cyan.argmax(1) / COL, cyan[:, ::-1].argmax(1) / COL]
        k = int(np.argmax([np.ptp(x) for x in slopes]))
        mask = slopes[k]
        p, q = np.polyfit(samples - first, mask, 1)
        if p <= 0 or np.mean(abs(mask - p * (samples - first) - q) < 0.24) < 0.86:
            continue
        row = first - q / p
        if not first + 14 < row < samples[0] + 4 or row - first < 6 * scale:
            continue
        # When both the entire approach and the fold coincide with a
        # subdivision of the staircase, estimate its period over the longer span.
        parts = max(1, round((peak - first) / pitch))
        grid = (start + caps[0][0] - first) / parts
        if abs(grid - pitch) / pitch < 0.018:
            pitch = grid
            caps = [(caps[0][0] + i * pitch, x, wd) for i, (_, x, wd) in enumerate(caps)]
        snapped = first + round((row - first) / pitch) * pitch
        if abs(snapped - row) < 0.34 * pitch:
            row = snapped
        reach = round(float(p * (peak - first) + q))
        if not 11 <= reach <= 15:
            continue
        # Reject bodies without a fixed opposite edge.
        if np.median(slopes[1 - k]) > 0.28:
            continue
        apex = Marker(float(peak / HZ), reach if k == 0 else 0, 16 - reach, "control", 0)
        # The folded surface was observed to be continuous. Only use this
        # solution when each stem has complete, distinct ridge evidence.
        count = len(caps) // ncol
        stem = a.width
        early = np.arange(first + 6, round(first + 0.79 * (row - first)))
        if len(early) < 8 or early[0] < 0:
            continue
        b, g, r = np.moveaxis(ground[early].astype("f"), 2, 0)
        contrast = g - 0.27 * r
        ridge = contrast - cv2.blur(contrast, (21, 1))
        slots = np.arange(-pad, 16 + pad - stem + 1, stem)
        starts = []
        for z in range(ncol):
            # Bright ridges before the common fold identify the contributing
            # strands on the width grid, including tracks outside the field.
            dest = z * stem if caps[0][1] > 8 else 16 - (z + 1) * stem
            t = (early - first - 1.66 * scale) / (row - first - 2.6 * scale)
            xx = slots[:, None] * (1 - t) + dest * t + stem / 2
            ix = np.rint((xx + pad) * COL - 0.5).astype(int).clip(0, g.shape[1] - 1)
            brightness = g[np.arange(len(t)), ix].mean(1)
            gain = ridge[np.arange(len(t)), ix].mean(1)
            good = (brightness > 143) & (gain > 4)
            roots = slots[good]
            if not len(roots):
                break
            # A simultaneous cap may cover a stationary ridge. Prefer a
            # complete row of exterior rays when all are supported.
            outside = roots[(roots < 0) | (roots >= 16)]
            if len(outside) == count:
                roots = outside
            elif not len(outside):
                roots = sorted(roots, key=lambda x: -abs(x - dest))
            if count % len(roots) or len(roots) > count:
                break
            starts.extend([(int(x), dest) for x in np.repeat(roots, count // len(roots))])
        if len(starts) != len(caps):
            continue
        result = []
        for (x, dest), (j, lane, wd) in zip(starts, caps):
            head = right if x >= 8 else a
            endtime = float((start + j) / HZ)
            observed = next(
                (m for m in near if (m.lane, m.width) == (lane, wd) and abs(m.time - endtime) < 0.012),
                None,
            )
            arrow = (
                observed.air if observed else ("UL" if lane + wd / 2 < apex.lane + apex.width / 2 else "UR")
            )
            b = Marker(endtime, lane, wd, "s_end", 0.66, arrow, 0.65)
            controls = [Marker(float(row / HZ), dest, stem, "control", 0), apex]
            if head.lane != x:
                controls.insert(0, Marker(head.time + 1.66 * scale / HZ, x, stem, "control", 0))
            result.append(([head, b], controls))
        yield (
            result,
            [m for m in near if result[0][0][-1].time - 0.008 < m.time < result[-1][0][-1].time + 0.008],
        )


def _bilateral(ground, start, stop, scale):
    rows = np.arange(round(start * HZ), round(stop * HZ))
    t = rows / HZ + 0.001 * scale
    b, g, r = np.moveaxis(ground[rows].astype("f"), 2, 0)
    center = b.shape[1] // 2

    def bilateral(v):
        return np.minimum(v[:, center:], v[:, center - 1 :: -1])

    # The ridge may be very pale when many ribbons overlap.
    fg = np.minimum(b, g)
    raw = g - r * 0.20 - b * 0.03
    focus = cv2.blur(raw, (3, 1))
    broad = cv2.blur(raw, (13, 1))
    outside = np.maximum(np.roll(broad, 8, 1), np.roll(broad, -8, 1))
    heat = np.clip((focus - outside - 4) / 24, 0, 1) * np.clip((fg - 110) / 44, 0, 1)
    joint = bilateral(heat)
    joint = cv2.GaussianBlur(joint, (3, 3), 0.6)
    width = bilateral((b > 107) & (g > 77) & (b - r > 26))
    width = cv2.morphologyEx(width.astype("u1"), cv2.MORPH_CLOSE, np.ones((1, 12), "u1"))
    radius = np.minimum.accumulate(width[:, 6:], axis=1).sum(1) / COL + 6 / COL
    rad = np.minimum.accumulate(bilateral(g >= 204)[:, 9:], axis=1).sum(1) / COL + 9 / COL
    return t, joint, radius, rad


def _end_directions(h):
    # The brightest ridges at the far end reveal the number of separate
    # sheets even if all the stems are still coincident.
    rows = np.arange(len(h) - 30, len(h) - 5)
    if rows[0] < 0:
        return
    ix = [find_peaks(h[j], height=0.39, distance=7)[0] for j in rows]
    ix = [((p[(p > 8) & (p < 16.5 * COL)] + 0.5) / COL) for p in ix]
    count = max([1, 2], key=lambda n: sum(len(p) == n for p in ix))
    mask = np.array([len(p) == count for p in ix])
    if mask.sum() < len(rows) * 0.6:
        return
    t = rows[mask] - len(h)
    x = np.stack([p for p in ix if len(p) == count])
    if np.max(abs(np.diff(x, axis=0))) > 2.3:
        return
    vals = np.polyfit(t, x, 1)
    dest = vals[1] + vals[0] * 2
    endpoints = np.rint(dest).astype(int)
    if (endpoints <= 0).any() or (endpoints > 16).any():
        return
    return endpoints, vals


def _expansion(strength, edge, origin, reach, line, outer):
    # A smooth, nondecreasing envelope while the stems coincide. Refit
    # using the individual luminous center lines from the moment they split.
    n = len(strength)
    u = np.arange(n) / n
    if outer:
        edge = median_filter(edge, 17, mode="nearest")
        first = np.flatnonzero((edge > 6.8) & (u > 0.25))
        limit = int(first[0]) if len(first) else round(n * 0.69)
        rows = np.flatnonzero((edge > origin * 0.81) & (edge <= 8) & (u < 0.87) & (np.arange(n) <= limit))
        target = edge[rows] + np.clip(0.088 * (edge[rows] - origin), 0.005, 0.88)
        penalty = 0.11
    else:
        edge = median_filter(edge, 5, mode="nearest")
        rows = np.flatnonzero((u < 0.732) & (edge > origin * 0.8))
        target = edge[rows] + 0.04 + 0.008 * (edge[rows] - origin)
        penalty = 0.22
    if len(rows) < 0.27 * n:
        return None

    def curve(x, p):
        onset, exponent, rate = p
        return origin + (reach + 8 - origin) * np.maximum((x - onset) / (1 - onset), 0) ** exponent / (
            1 + rate * (1 - x)
        )

    def fit(extra, observations, weight):
        indices = np.r_[rows, extra]
        obs = np.r_[target, observations]
        weights = np.r_[np.ones(len(rows)), np.full(len(extra), weight)]

        def residual(p):
            return (curve(u[indices], p) - obs) * weights

        return least_squares(
            residual, [0.14, 1.2, 2], bounds=([-0.5, 0.45, 0], [0.6, 4, 20]), loss="soft_l1", f_scale=0.23
        ).x

    end = np.arange(n - 21, n - 6)
    model = fit(end, 8 + line[1] + line[0] * (end - n), 2)
    x = (np.arange(strength.shape[1]) + 0.5) / COL
    for _ in range(3 if outer else 2):
        expected = curve(u, model) - 8
        score = strength - penalty * abs(x[None] - expected[:, None])
        selection = score.argmax(1)
        good = np.flatnonzero(
            (expected > (0.3 if outer else 0.5)) & (score.max(1) > (0.25 if outer else 0.3))
        )
        if len(good) < 6:
            return None
        model = fit(good, 8 + x[selection[good]], 1.3 if outer else 2)
    radius = curve(u, model)
    if outer:
        visible = np.zeros(n)
        visible[good] = 1
        weight = gaussian_filter1d(visible, 1.9)
        val = np.interp(np.arange(n), np.r_[good, n], np.r_[8 + x[selection[good]], 8 + reach])
        radius = (1 - weight) * radius + weight * val
    return np.maximum.accumulate(radius).clip(origin, 8 + reach)


def diverging(ground, head, tail, scale, center):
    """Split a growing ribbon where its lateral extent exceeds sixteen lanes."""
    reach = tail.lane
    if head.time < 0 or round(tail.time * HZ) > len(ground):
        return []
    t, strength, edge, interior = _bilateral(ground, head.time, tail.time, scale)
    directions = _end_directions(strength)
    if directions is None:
        return []
    stops, lines = directions
    if abs(stops[-1] - reach) > 1 or (stops[:-1] >= reach).any():
        return []
    origin = head.width / 2
    radius = _expansion(strength, edge, origin, reach, lines[:, -1], True)
    if radius is None:
        return []
    profiles = {reach: radius}
    if center:
        profiles[0] = origin + (radius - origin) * (8 - origin) / (reach + 8 - origin)
    for index, stop in enumerate(stops[:-1]):
        inner = _expansion(strength, interior, origin, int(stop), lines[:, index], False)
        if inner is not None:
            profiles[int(stop)] = inner
    paths = []
    for distance, extent in profiles.items():
        for sign in [0] if distance == 0 else [-1, 1]:
            end = replace(tail, lane=distance * sign, time=tail.time - 0.00145 * scale)
            use = (t > head.time + 0.002) & (t < tail.time - 0.003) & (t < end.time)
            x = 8 + sign * np.maximum(0, extent - 8)
            widths = np.minimum(2 * extent, 16)
            controls = contours.fit(head, end, t[use], x[use], widths[use], extended=True)
            paths.append(([head, end], controls))
    return paths


def _flashes(image, frame, pad, measured, widths):
    # Difference at the display cadence removes stationary scenery and
    # leaves even very short horizontal excursions at a narrowing joint.
    values = np.mean(image[:, :, :2], axis=-1, dtype="f")
    delta = values - 0.5 * (np.roll(values, frame, axis=0) + np.roll(values, -frame, axis=0))
    span = (pad + 3) * COL
    sides = (delta[:, :span], delta[:, -span:][:, ::-1])
    for width in widths:
        match = np.flatnonzero(abs(measured - width) < 0.29)
        if not len(match):
            return
        row = int(np.median(match))
        first = max(frame + 6, row - 50)
        stop = min(row + 50, len(image) - frame - 6)
        peaks = []
        if stop > first and width <= 5:
            for side, diff in enumerate(sides):
                z = np.maximum(0, diff[first - 3 : stop + 3])
                z = z.reshape(len(z), -1, COL).mean(2)
                scores = cv2.dilate(z, np.ones((5, 1), "u1"))[3:-3]
                strength = np.minimum(scores, 22).mean(1)
                j = int(strength.argmax())
                if np.median(scores[j, -4:]) > 3.5 and strength[j] > 3.5 and (scores[j] > 3.0).sum() > 9:
                    peaks.append((strength[j], side, j + first))
        if peaks:
            _, side, row = max(peaks)
            yield row, width, side
        else:
            yield row, width, None


def layered_taper(ground, local, views, start, pad):
    """Resolve a coincident stack using repeated MISS increments and side strokes."""
    if views is None:
        return
    count = counter.sequence(views)
    if count is None:
        return
    for a in local:
        if not a.kind.endswith("slide") or a.width < 12 or _center(a) != 8 or a.stream:
            continue
        b = next((m for m in local if m.kind == "s_end" and m.time > a.time + 0.1), None)
        if (
            b is None
            or b.stream
            or b.air
            or _center(b) != 8
            or b.width > 6
            or not 0.6 < b.time - a.time < 4
        ):
            continue
        if any(a.time + 0.024 < m.time < b.time - 0.023 for m in local):
            continue
        n = counter.layers(views.times, count, start + a.time, start + b.time)
        if n < 3:
            continue
        image = ground[round(a.time * HZ) : round(b.time * HZ)]
        blue = image[:, pad * COL : (pad + 16) * COL, 0]
        mid = blue.shape[1] // 2

        def extent(mat):
            return (np.minimum.accumulate((mat > 126)[:, 4:], axis=1).sum(1) + 4) / COL

        left, right = extent(blue[:, mid - 1 :: -1]), extent(blue[:, mid:])
        width = median_filter((left + right) / 2, 9, mode="nearest")
        if np.median(abs(left - right)) > 0.12 or np.quantile(width, 0.83) < b.width / 2 + 1.25:
            continue
        corrected = width + np.clip(0.018 * width, 0.03, 0.12)
        frame = max(1, round(float(np.median(np.diff(views.times))) * HZ))
        expected = range(a.width // 2 - 1, b.width // 2 - 1, -1)
        joints = list(_flashes(image, frame, pad, corrected, expected))
        if len(joints) != len(expected) or not all(j[0] + 6 < k[0] for j, k in pairwise(joints)):
            continue
        if joints[0][0] < 6 or joints[-1][0] + 6 >= len(image):
            continue
        if {side for _, _, side in joints if side is not None} != {0, 1}:
            continue
        for index in range(n):
            controls = []
            for row, w, side in joints:
                t = a.time + row / HZ + 0.001
                joint = Marker(float(t), 8 - w, 2 * w, "control", 0)
                if index == side:
                    far = -pad if side == 0 else 16 + pad - 1
                    controls.extend(
                        [
                            replace(joint, time=t - 2 / HZ),
                            replace(joint, lane=far, width=1),
                            replace(joint, time=t + 2 / HZ),
                        ]
                    )
                else:
                    controls.append(joint)
            yield [a, b], controls


def rim_links(ground, local, outer, scale, pad):
    """Trace a short direct line into a covered cap on either side of the field."""
    markers = local + outer
    outside = set(map(id, outer))
    roots = [m for m in markers if m.kind.endswith("slide") and not m.stream and m.width < 8]
    tails = [m for m in markers if m.kind in ("s_end", "ex", "exhold") and not m.stream]
    choices = []
    for a in roots:
        for b in tails:
            if id(a) not in outside and id(b) not in outside:
                continue
            dt = b.time - a.time
            if not 0.048 < dt < 0.78 or a.width != b.width or abs(a.lane - b.lane) > 3 + 105 * dt:
                continue
            # A single straight hypothesis across the entire span prevents
            # switching to a brighter parallel slide at a crossing.
            time = np.linspace(a.time + 0.012, b.time - 0.012, 40)
            x = np.interp(time, [a.time, b.time], [_center(a), _center(b)])
            rows = np.rint((time - 0.001 * scale) * HZ).astype(int)
            if rows[0] < 0 or rows[-1] >= len(ground):
                continue
            image = ground[rows]
            heat, _ = contours.signal(image, False)
            cols = np.rint((x[:, None] + pad) * COL - 0.5 + np.arange(-4, 5)).astype(int)
            ix = np.arange(len(rows))[:, None], cols
            intensity = heat[ix].max(1)
            if np.mean(intensity > 0.12) < 0.90:
                continue
            blue, green, red = np.moveaxis(image[ix].astype("i2"), 2, 0)
            if np.mean((np.minimum(green, blue) - red).max(1) > 65) < 0.93:
                continue
            choices.append((float(np.median(intensity)) - 0.1 * dt, a, b))
    used = set()
    for _, a, b in sorted(choices, key=lambda e: -e[0]):
        slot = round(b.time * HZ), b.lane, b.width
        if id(a) in used or slot in used:
            continue
        used.update((id(a), slot))
        lip = next(
            (m for m in tails if m.kind == "s_end" and (round(m.time * HZ), m.lane, m.width) == slot),
            None,
        )
        terminal = lip or Marker(b.time, b.lane, b.width, "s_end", 0.72)
        yield a, terminal


def _crossing_score(res, start, end, r0, r1, n):
    space = np.arange(r1 + 1)
    lo = space[:, None, None]
    hi = space[None, :, None]
    # Cross the axis once between successive outer turning points.
    u = np.linspace(0.02, 0.98, 72)
    x = abs((1 - u) * lo - u * hi) * COL - 0.5
    x = x.reshape(-1, len(u)).astype("f")
    grid = np.linspace(start, end, n + 1)
    choices = []
    for i in range(n):
        rows = np.broadcast_to(grid[i] + u * (grid[i + 1] - grid[i]), x.shape).astype("f")
        s = cv2.remap(res, x, rows, cv2.INTER_LINEAR)
        val = s.mean(1).reshape(len(space), len(space))
        choices.append(val)
    # Grow symmetrically, alternating sides.
    best = np.full(len(space), -np.inf)
    best[r0] = 0
    history = []
    for q in choices:
        scores = q + best[:, None]
        scores[space[:, None] > space] = -np.inf

        scores[:, :r0] = -np.inf
        best = scores.max(0)
        history.append(scores.argmax(0))
    roots = [r1]
    for back in history[::-1]:
        roots.append(int(back[roots[-1]]))
    return best[r1] / n, roots[::-1]


def crossing_fans(ground, local, outer, pad):
    """Resolve millisecond zigzags from their full projected silhouette."""
    for first in local:
        if not first.kind.endswith("slide") or first.stream or first.width % 2 != 0 or _center(first) >= 8:
            continue
        second = next(
            (
                m
                for m in local
                if m.kind == first.kind
                and m.width == first.width
                and not m.stream
                and abs(m.time - first.time) < 0.005
                and _center(first) + _center(m) == 16
            ),
            None,
        )
        if second is None:
            continue
        for b in outer:
            if (
                b.kind != "s_end"
                or b.width <= first.width
                or b.lane < 16
                or not 0.08 < b.time - first.time < 0.35
            ):
                continue
            tip = next(
                (
                    m
                    for m in outer
                    if m.kind in ("s_step", "s_end")
                    and abs(m.time - b.time) < 0.006
                    and b.lane + b.width == m.lane
                    and m.width == first.width
                    and not m.air
                ),
                None,
            )
            if tip is None:
                continue
            begin = round(first.time * HZ)
            finish = round(b.time * HZ)
            if begin < 8 or finish + 10 > len(ground):
                continue
            image = ground[begin - 8 : finish + 10]
            ridge = np.minimum(image[:, :, 1], image[:, :, 0]).astype("f")
            val = (ridge - cv2.blur(ridge, (1, 7))) * 0.8 + ridge * 0.26
            mid = val.shape[1] // 2
            # Each side must show a blue or white bevel at the destination.
            lip = ground[finish - 3 : finish + 5]
            if any(
                lip[:, round((x + pad) * COL), 0].max() < 106
                for x in (_center(b), _center(tip), 16 - _center(b), 16 - _center(tip))
            ):
                continue
            energy = 0.5 * (val[:, mid:] + val[:, mid - 1 :: -1])
            r0 = round(8 - _center(first))
            r1 = round(_center(tip) - 8)
            scores = []
            # Evaluate all periods resolvable at this sampling rate. A
            # dynamic program finds the grid-aligned bends of both arms.
            for count in range(4, min(20, (finish - begin) // 5) + 1):
                best = None
                for t0 in (5.75, 6.25, 6.75, 7.25, 7.75):
                    for t1 in (6.5, 7.0, 7.5, 8.0):
                        stop = finish - begin + t1
                        strength, path = _crossing_score(energy, t0, stop, r0, r1, count)
                        if best is None or strength > best[0]:
                            best = (strength, path, t0, stop)
                scores.append(best)
            scores.sort(key=lambda q: -q[0])
            strength, path, t0, t1 = scores[0]
            if strength < 49 or strength < scores[1][0] * 1.18:
                continue
            if len(set(path)) < 3:
                continue
            times = (np.linspace(t0, t1, len(path)) + begin - 8 + 0.30) / HZ
            # The wider pair is a separate straight crossing. Require cyan
            # support on its whole outer approach, beyond the yellow holds.
            progress = np.linspace(0.5, 0.90, 24)
            x = _center(first) + progress * (_center(b) - _center(first))
            r = np.rint(t0 + progress * (t1 - t0)).astype(int)
            i = np.rint((x + pad) * COL - 0.5).astype(int)
            if (ridge[r, i] > 97).mean() < 0.6 or (ridge[r, ridge.shape[1] - 1 - i] > 97).mean() < 0.6:
                continue
            branches = []
            for sign, head in ((-1, first), (1, second)):
                head = replace(head, time=float(times[0]))
                wide = replace(b, time=float(times[-1]), lane=b.lane if sign < 0 else 16 - b.lane - b.width)
                controls = [
                    Marker(
                        float(t),
                        8 + sign * (-1) ** j * radius - head.width // 2,
                        head.width,
                        "control",
                        0,
                    )
                    for j, (t, radius) in enumerate(zip(times, path))
                ]
                tail = replace(controls[-1], kind="s_end", confidence=tip.confidence)
                branches.extend([([head, wide], []), ([head, tail], controls[1:-1])])
            consumed = [first, second, b, tip]
            consumed += [
                m
                for m in outer
                if m.kind in ("s_end", "s_step")
                and abs(m.time - b.time) < 0.006
                and (m.width, 16 - m.lane - m.width) in ((b.width, b.lane), (tip.width, tip.lane))
            ]
            yield branches, consumed
            break
