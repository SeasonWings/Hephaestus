"""Re-project layered SLIDEs through measured changes in lane travel."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from . import contours, counter, elevation, stops, volume
from .edges import Marker
from .lettering import Scroll
from .paths import fixed_groups
from .projection import HZ, WIDTH


def _travel(t, frames):
    # Match horizontal edges in both directions so disappearing caps
    # at the judgment line do not dominate the velocity estimate.
    if np.any(np.diff(t) <= 0):
        return
    sample = frames[:, :, 2:-2:3].astype("f")
    gradient = (sample[:, 4:] - sample[:, :-4]).clip(-130, 130)
    border = min(69, gradient.shape[1] // 4)

    def match(a, b):
        return cv2.matchTemplate(a, b[border:-border], cv2.TM_CCORR_NORMED)[:, 0]

    rates = []
    for i, (a, b) in enumerate(pairwise(gradient)):
        score = (match(a, b) + match(b, a)[::-1]) * 0.5
        j = int(score.argmax())
        if not 0 < j < len(score) - 1 or score[j] < 0.43:
            continue
        p, q, r = score[j - 1 : j + 2]
        offset = 0.5 * (r - p) / max(2 * q - p - r, 0.001)
        rate = (j - border + offset) / ((t[i + 1] - t[i]) * HZ)
        if 0.21 < rate < 2.2:
            rates.append((i, float(rate)))
    if len(rates) < len(t) * 0.56:
        return
    index, speed = np.array(rates).T
    speed = np.interp(np.arange(len(t) - 1), index, speed)
    if np.mean(abs(speed - 1) > 0.10) < 0.37:
        return
    return np.r_[0, np.cumsum(np.diff(t) * speed)]


def _expand(times, frames, distance, start, stop):
    rows = np.arange(round(start * HZ), round(stop * HZ))
    data = np.zeros((len(rows), frames.shape[2], 3), "f")
    weights = np.zeros(len(rows))
    position = np.interp(rows / HZ, times, distance)
    for base, frame in zip(distance, frames, strict=True):
        y = (position - base) * HZ
        ok = np.flatnonzero((y > 5) & (y < min(216, len(frame) - 1)))
        index = np.floor(y[ok]).astype(int)
        alpha = (y[ok] - index)[:, None, None]
        pixels = frame[index] * (1 - alpha) + frame[index + 1] * alpha
        weight = np.exp(-y[ok] / 90)
        data[ok] += pixels * weight[:, None, None]
        weights[ok] += weight
    return cv2.resize(
        np.rint(data / np.maximum(1e-5, weights[:, None, None])).astype("u1"), (WIDTH, len(rows))
    )


def _planes(image):
    b, g, r = np.moveaxis(image.reshape(len(image), 16, 16, 3)[:, :, 3:13].mean(2), 2, 0)
    return np.minimum(r - b, g - b), np.minimum(b - g, b - r), np.minimum(r - b, r - g)


def _rows(power, threshold):
    score = np.mean(np.maximum(0, power - 55), 1)
    return find_peaks(score, height=threshold, distance=22)[0]


def _spans(row):
    return [
        (int(x), int(y - x)) for x, y in np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
    ]


def _anchors(image, origin, a, b, bpm, rate):
    gold, blue, _ = _planes(image)
    yellow = [i for i in _rows(gold, 16) if abs(origin + i / HZ - a) < 0.16]
    if len(yellow) != 1:
        return
    start = yellow[0]
    if start < 2:
        return
    joints = [p for p in _rows(blue, 10) if p > start + 60 and origin + p / HZ < b + 0.18]
    if len(joints) != 4:
        return
    step = np.median(np.diff([start, *joints[:3]]))
    if not 0.23 * HZ < step < 1.12 * HZ:
        return
    # Stable families on the same beat, ending with a closer pair of caps.
    rhythm = np.arange(len(joints) + 1, dtype=float)
    rhythm[-1] = rhythm[-2] + round((joints[-1] - joints[-2]) / step * 4) / 4
    if not 0.25 <= rhythm[-1] - rhythm[-2] <= 1:
        return
    unit, base = np.polyfit(rhythm, [start, *joints], 1)
    if np.any(abs(base + rhythm * unit - [start, *joints]) > 4):
        return
    # Refine the spacing on the independently measured local beat when
    # that matches every seam. This does not move the global song clock.
    beats = round(unit * bpm / (60 * HZ))
    if beats >= 1:
        even = 60 * HZ * beats / round(60 * HZ * beats / unit)
        if abs(even - unit) < 0.44:
            unit = even
            base = float(np.mean([start, *joints] - rhythm * unit))
    times = origin + (base + rhythm * unit + 1 + 0.55 / rate) / HZ
    bands = []
    for p in joints:
        energy = blue[p - 3 : p + 4].max(0)
        strong = np.flatnonzero(energy > 77)
        if len(strong) < 2 or np.max(np.diff(strong)) > 3:
            return
        left, right = int(strong[0]), int(strong[-1]) + 1
        bands.append((left, right - left))
    width = bands[-1][1]
    if not 2 <= width <= 8 or width % 2 or bands[-2][1] != width:
        return
    if not all(width <= w < 2 * width for x, w in bands) or not any(w > width for x, w in bands):
        return
    spans = _spans(gold[start - 2 : start + 3].max(0) > 55)
    heads = []
    for x, w in spans:
        if w % width:
            return
        heads.extend(range(x, x + w, width))
    if len(heads) != 3:
        return
    body = np.nonzero(image[start + 14 : start + 26, :, 0] > 145)[1]
    if not len(body):
        return
    predicted = round(np.median(body) / 16 - width / 2)
    main = min(heads, key=lambda x: abs(x - predicted))
    return [
        (float(time), int(x), int(w)) for time, (x, w) in zip(times, [(main, width), *bands], strict=True)
    ], [x for x in heads if x != main]


def _bounds(img):
    b, _, r = cv2.split(img.astype("f"))
    blue = (b > 55) & (b - r > 24)
    columns = np.arange(WIDTH)
    left = np.where(blue, columns, WIDTH).min(1) / 16
    right = (np.where(blue, columns, -1).max(1) + 1) / 16
    return left, right


def _turns(img, a, b, w):
    left, right = _bounds(img)
    dt = b[0] - a[0]
    # Only the extrema of the paired band are separate. Each minimum
    # between two wide poses has to contain a real crossing.
    length = right - left
    peaks = find_peaks(length, prominence=1.2, distance=max(12, round(len(img) * 0.06)))[0]
    peaks = peaks[(peaks > 0.045 * len(img)) & (peaks < 0.955 * len(img))]
    n = len(peaks) + 1
    if n < 4 or np.max(abs(peaks / len(img) - np.arange(1, n) / n)) > 0.028:
        return
    gap = a[2] - w
    if gap <= 0 or gap != b[2] - w:
        return
    if np.any(abs(length[peaks] - (w + gap)) > 1.5):
        return
    mid = np.rint((np.arange(n) + 0.5) / n * len(img)).astype(int)
    if np.mean(abs(length[mid] - w) < 0.89) < 0.66:
        return
    spans = []
    for i, y in enumerate(peaks, 1):
        peak = round(right[y] + 0.12) - w
        x = peak - gap
        if abs(x - left[y]) > 1.1 or not 0 <= x < peak <= 16 - w:
            return
        spans.append((a[0] + i * dt / n, x, peak))
    if len(spans) % 2 == 0:
        return
    return [[(time, (x, y)[(i + 1 + j) % 2], w) for i, (time, x, y) in enumerate(spans)] for j in (0, 1)]


def _approach(img, a, b, w):
    left, right = _bounds(img)
    phase = (np.arange(len(img)) + 0.5) / len(img)
    # The two layers saturate to white near the head. Measure its full
    # connected face from the exterior, ignoring a green AIR behind it.
    pixels = np.arange(WIDTH)
    early = phase < 0.19
    white = (img[early, :, 0] > 103) & (img[early, :, 1] > 54)
    outer = np.where(white, pixels, 0).max(1)
    inner = np.where((~white) & (pixels < outer[:, None]), pixels, 0).max(1) + 1
    left[early], right[early] = inner / 16, (outer + 1) / 16
    use = (phase > 0.012) & (phase < 0.968) & (right - left > w - 0.2) & (right - left < w * 2 + 0.3)
    if use.mean() < 0.61:
        return
    ts = a[0] + (b[0] - a[0]) * phase[use]
    pts = []
    for x, x1 in [(left[use] - 0.13, b[1]), (right[use] - w + 0.07, b[1] + b[2] - w)]:
        x = gaussian_filter1d(median_filter(x, 5), 2.0)
        if abs(x[-1] - x1) > 0.58 or np.sum(abs(np.diff(x))) > abs(x1 - a[1]) + 2:
            return
        start = Marker(a[0], a[1], w, "control", 0)
        finish = Marker(b[0], x1, w, "control", 0)
        seq = contours.fit(start, finish, ts, x + w / 2, np.full_like(x, w))
        pts.append([(m.time, m.lane, w) for m in seq])
    return pts


def _steps(img, a, b, w):
    # Two staggered edges alternate every half period. On each jump one
    # edge is fixed while the other grows back to the full starting width.
    step = w // 2
    n = (a[1] - b[1]) // step
    if not 3 <= n <= 16 or n * step != a[1] - b[1]:
        return
    left, right = _bounds(img)
    x = a[1] - step * np.arange(n)
    rows = np.rint((np.arange(n) + 0.28) * len(img) / n).astype(int)
    late = np.rint((np.arange(n) + 0.78) * len(img) / n).astype(int)
    if (
        np.mean(
            abs(np.r_[left[rows] - x, right[rows] - x - w, left[late] - x + step, right[late] - x - w])
            < 0.38
        )
        < 0.82
    ):
        return
    dt = (b[0] - a[0]) / n
    if dt < 0.025:
        return
    arms = [[], []]
    jump = min(2 / HZ, dt * 0.12)
    for i, pos in enumerate(x):
        pos = int(pos)
        t = a[0] + (i + 0.5) * dt
        arms[0].extend([(t - jump, pos, w), (t, pos - step, w - step)])
        t = a[0] + (i + 1) * dt
        arms[1].append((t - jump, pos + step, w - step))
        if i < n - 1:
            arms[1].append((t, pos - step, w))
    return arms


def _lanes(img, origin, anchors):
    first, split, other, merge, tail = anchors
    w = first[2]
    mirror = first[1] < 8 - w / 2
    if mirror:
        img = img[:, ::-1]
        anchors = [(t, 16 - x - size, size) for t, x, size in anchors]
        first, split, other, merge, tail = anchors
    if not (first[1] == merge[1] and tail[1] == split[1] and other[1] + other[2] == merge[1] + w):
        return
    slices = []
    for a, b in pairwise(anchors):
        lo, hi = [round((p[0] - origin) * HZ) - 2 for p in [a, b]]
        if lo < 0 or hi > len(img) or hi - lo < 42:
            return
        slices.append(img[lo:hi])
    approach = _approach(slices[0], first, split, w)
    turns = _turns(slices[1], split, other, w)
    steps = _steps(slices[-1], merge, tail, w)
    if not approach or not turns or not steps:
        return
    left, right = _bounds(slices[2])
    x = np.linspace(other[1], merge[1], len(left))
    if np.mean((abs(left - x) < 0.50) & (abs(right - merge[1] - w) < 0.5)) < 0.70:
        return
    groups = []
    for i in (0, 1):
        caps = [(t, x + i * (size - w), w) for t, x, size in anchors]
        # The two trajectories merge exactly before the last staircase.
        # Break this tie by ordering the outgoing edges left to right.
        controls = approach[i] + turns[i] + steps[1 - i if mirror else i]
        if mirror:
            caps = [(t, 16 - x - size, size) for t, x, size in caps]
            controls = [(t, 16 - x - size, size) for t, x, size in controls]
        groups.append((caps, controls))
    return groups


def _air_attachments(view, t, d, anchors, extra):
    # The camera sees the note at its travelled depth. Interpolate the lane
    # and altitude on the chart clock, before mapping each sample to depth.
    start, _, w = anchors[0]
    take = (view.times >= t[0]) & (view.times <= t[-1])
    v = view._replace(times=np.interp(view.times[take], t, d), signal=view.signal[take])
    obs = view.boxes
    boxes = obs[(obs[:, 0] >= t[0]) & (obs[:, 0] <= t[-1])].copy()
    boxes[:, 0] = np.interp(boxes[:, 0], t, d)
    bars = elevation._seeds(view.field, boxes)
    stop = anchors[2][0]
    target = next(
        (
            q
            for q in bars
            if q[3] >= 3 and abs(q[0] - np.interp(stop, t, d)) < 0.009 and q[1] in (0, 16 - q[2])
        ),
        None,
    )
    if not target:
        return
    _, lane, width, z = target
    inner, outer = sorted(extra, key=lambda q: abs(q + w / 2 - 8))
    if not (outer == 0 and lane == 0 or outer + w == 16 and lane + width == 16):
        return
    result = []
    for root, end, levels, quiet in [
        (inner, stop, np.array([z]), False),
        (outer, anchors[1][0], np.arange(12, 31, 0.5), True),
    ]:
        phase = np.linspace(0.03, 0.975, 83)
        y = 5 + (levels[:, None] - 5) * phase
        center = root + w / 2
        lat = np.broadcast_to(center + (lane + width / 2 - center) * phase, y.shape)
        times = np.broadcast_to(np.interp(start + (end - start) * phase, t, d), y.shape)
        values, seen = volume.line_values(v, times, lat, y)
        ok = seen > 1
        strength = np.sum(values * ok, 1) / np.maximum(1, ok.sum(1))
        strength[ok.mean(1) < 0.3] = 0
        j = int(strength.argmax())
        if strength[j] < 0.70 or np.mean(values[j, ok[j]] > 0.28) < 0.80:
            return
        m = Marker(start, int(root), w, "ex", 0.70, "S", 0.71, air_height=80, stem_confidence=0.78)
        m.air_curve = ((end - start, int(lane), int(width), round(20 * (levels[j] - 1)), quiet),)
        result.append(m)
    return result


def _short_keys(img, origin, anchors):
    gold, _, red = _planes(img)
    t = anchors[2][0]
    stop = anchors[-2][0]
    countable = []
    for j in _rows(red, 6):
        at = origin + (j + 3) / HZ
        if not t - 0.018 <= at < stop + 0.018:
            continue
        row = red[max(0, j - 3) : j + 4].max(0)
        spans = _spans(row > 48)
        if len(spans) != 1:
            return
        x, w = spans[0]
        countable.append((float(at), x, w))
    if len(countable) < 3:
        return
    clock = np.linspace(t, stop, len(countable))
    if np.max(abs(clock - [q[0] for q in countable])) > 0.009:
        return
    notes = [
        Marker(float(time), x, w, "tap", 0.71) for time, (_, x, w) in zip(clock, countable, strict=True)
    ]
    # A flick is a short pale face with a cyan center and white rims.
    y = round((stop - origin) * HZ) - 2
    b, g, r = np.moveaxis(img[y - 2 : y + 3].mean(0).reshape(16, 16, 3)[:, 3:13].mean(1), 1, 0)
    for x, w in _spans((np.minimum(b, g) > 98) & (np.maximum(b, g) - r > 75)):
        if (
            x
            and x + w < 16
            and min(b[x - 1], b[x + w], g[x - 1], g[x + w]) > 80
            and max(abs(b[x - 1] - r[x - 1]), abs(b[x + w] - r[x + w])) < 48
        ):
            notes.append(Marker(stop, x - 1, w + 2, "flick", 0.67))
    y = round((anchors[-1][0] - origin) * HZ)
    for x, w in _spans(gold[y - 5 : y + 2].max(0) > 65):
        notes.append(Marker(anchors[-1][0], x, w, "ex", 0.70))
    return notes


def _copies(view, hits, anchors, n_extra):
    start = anchors[0][0]
    stop = anchors[-1][0]

    def pulse(low, high):
        i, j = np.searchsorted(view.times, [low, high])
        if i == 0 or j > len(hits):
            return 0
        return round(float(hits[j - 1] - hits[i - 1]))

    n = pulse(start + 0.014, start + 0.135) - n_extra
    if not 2 <= n <= 12 or n % 2 or pulse(stop - 0.019, stop + 0.067) != n:
        return
    if sum(n <= pulse(t - 0.016, t + 0.067) <= n + 1 for t, _, _ in anchors[1:-1]) < 2:
        return
    return n // 2


def _profile(t, d, start, stop, rate):
    rows = np.column_stack(((t - t[0]) * HZ, (d[-1] - d) * HZ))
    line = cv2.approxPolyDP(rows.astype("f"), 0.90, False).reshape(-1, 2)
    if len(line) == 2:
        line = np.vstack([line[0], rows[len(rows) // 2], line[-1]])
    travel = tuple((float(t[0] + float(x) / HZ), float(y / HZ)) for x, y in line)
    if not travel[0][0] <= start < stop < travel[-1][0]:
        return
    return Scroll(travel[0][0], start, travel[-1][0], 1, rate, travel)


def _resolve(view, hits, t, frames, start, stop, bpm):
    d = _travel(t, frames)
    if d is None:
        return
    origin = round(max(0, start - 0.17) * HZ) / HZ
    f = _expand(t, frames, d, origin, stop + 0.23)
    rate = float(np.median(np.diff(d) / np.diff(t)))
    detected = _anchors(f, origin, start, stop, bpm, rate)
    if not detected:
        return
    anchors, extra = detected
    count = _copies(view, hits, anchors, len(extra))
    if not count:
        return
    arms = _lanes(f, origin, anchors)
    if not arms:
        return
    airs = _air_attachments(view, t, d, anchors, extra)
    notes = _short_keys(f, origin, anchors)
    if not airs or not notes:
        return
    start, stop = anchors[0][0], anchors[-1][0]
    profile = _profile(t, d, start, stop, rate)
    if not profile:
        return
    return profile, arms, count, airs + notes, f, origin


def _windows(markers):
    groups = defaultdict(list)
    for ms in fixed_groups(markers).values():
        head, tail = ms[0], ms[-1]
        if (
            head.recovered_controls
            and len(head.recovered_controls) >= 8
            and not head.timeline
            and not tail.air
            and not head.exterior
            and 1.25 < tail.time - head.time < 4.2
        ):
            groups[tail.time].append(ms)
    for end, group in groups.items():
        if len(group) != 2 or abs(group[0][0].time - group[1][0].time) > 0.075:
            continue
        if abs(group[0][0].lane - group[1][0].lane) > 3:
            continue
        yield min(ms[0].time for ms in group), end, {ms[0].stream for ms in group}


def recover(result):
    """Resolve a paired sweep, repeated crossings and a staggered release."""
    view = result.views
    markers = result.markers
    windows = list(_windows(markers))
    if not windows:
        return
    hits = counter.sequence(view)
    if hits is None:
        return
    serial = max(m.stream for m in markers)
    for a, b, streams in windows:
        if any(s.start < b + 0.46 and a - 0.56 < s.resume for s in result.scrolls):
            continue
        raw = stops._frames(result.file, result.source, result.field, max(0, a - 0.56), b + 0.46)
        if not raw:
            continue
        measurement = _resolve(view, hits, *raw, a, b, result.timing.bpm)
        if not measurement:
            continue
        profile, arms, n, short, plate, origin = measurement
        caps = arms[0][0]
        start, stop = caps[0][0], caps[-1][0]
        lo, hi = round((start - 0.012) * HZ), round((stop + 0.014) * HZ)
        offset = round(origin * HZ)
        if lo < offset or hi > len(result.strip) or hi - offset > len(plate):
            continue
        # Existing independent judgments in this window must be explained.
        old = [m for m in markers if m.stream in streams or start - 0.02 <= m.time <= stop + 0.02]
        if any(
            m.timeline
            or m.exterior
            or m.air_curve
            or m.height_edits
            or (
                m.stream not in streams
                and not any(
                    abs(q.time - m.time) < 0.025
                    and (m.lane, m.width, m.kind) == (q.lane, q.width, q.kind)
                    and m.air in ("", q.air)
                    for q in short
                )
            )
            for m in old
        ):
            continue
        group = len(result.scrolls) + 2
        drop = set(map(id, old))
        fresh = [replace(q, timeline=group) for q in short]
        for caps, controls in arms:
            for _ in range(n):
                serial += 1
                head = Marker(
                    *caps[0],
                    "exslide",
                    0.70,
                    stream=serial,
                    timeline=group,
                    recovered_controls=tuple((t - start, x, w) for t, x, w in controls),
                )
                fresh.append(head)
                for t, x, w in caps[1:]:
                    fresh.append(
                        Marker(
                            t,
                            x,
                            w,
                            "s_end" if t == stop else "s_step",
                            0.70,
                            stream=serial,
                            timeline=group,
                        )
                    )
        markers[:] = [m for m in markers if id(m) not in drop] + fresh
        markers.sort(key=lambda m: (m.time, m.lane))
        result.scrolls += (profile,)
        result.strip[lo:hi] = plate[lo - offset : hi - offset]
