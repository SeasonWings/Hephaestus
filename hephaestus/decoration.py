"""Non-scoring ALD traces on the ground and along raised lateral planes."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import cv2
import numpy as np
import onnxruntime as ort
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from .projection import COL, HZ
from .vision import MODEL

RATE = HZ // 2
TOP, ROWS = 180, 196
LEVEL_SCALE = 16
PALETTE = {
    "0": "#fc55c1",
    "1": "#ff4f57",
    "2": "#ff9d39",
    "3": "#f6db29",
    "4": "#b3ef37",
    "5": "#25db67",
    "6": "#42f5dd",
    "7": "#3fbeff",
    "8": "#259ccc",
    "9": "#5273ff",
    "A": "#9943ea",
    "B": "#e34cf5",
    "C": "#e6e6e6",
    "D": "#87888e",
    "Y": "#fe96c4",
}


@dataclass(frozen=True)
class Trace:
    color: str
    # Source time, twice the center column, UGC high-precision height.
    points: list[tuple[float, int, int]]
    timeline: int = 0

    def __post_init__(self):
        if self.color not in PALETTE or len(self.points) < 2:
            raise ValueError("装饰线颜色或节点数量无效。")
        previous = -np.inf
        for t, x, z in self.points:
            if not (
                np.isfinite(t)
                and 0 <= t
                and t > previous
                and isinstance(x, int)
                and -31 <= x <= 63
                and isinstance(z, int)
                and 0 <= z < 36 * 36
            ):
                raise ValueError("装饰线的时间、位置或高度无效。")
            previous = t


class SidePlanes:
    """Accumulate two side views in 300 Hz time and 1/16-height coordinates.

    Motion of a raised line is coherent in its own plane. The background and
    notes passing through it have higher temporal variance. Keep only the
    rolling sums until all possible contributing camera frames have passed.
    """

    def __init__(self, field, duration):
        self.field = field
        self.maps = {}
        self.origin = 0
        self.last = -1
        self.width = int(np.ceil((duration + 0.1) * RATE))
        self.samples = np.zeros((2 * ROWS, self.width, 5), np.uint8)
        shape = (2 * ROWS, 1024 + round(field.seconds * RATE * 2.85))
        self.sum = np.zeros((*shape, 3), np.float32)
        self.square = np.zeros_like(self.sum)
        self.count = np.zeros(shape, np.uint8)

    def _map(self, phase):
        g = self.field
        z = (TOP - np.arange(ROWS, dtype="f"))[:, None] / LEVEL_SCALE
        dt = (np.arange(2, round(g.seconds * RATE * 2.85), dtype="f") + phase * 0.125) / RATE
        horizon = g.base / g.slope
        d = g.judge_y + horizon
        scale = 1 + dt / g.seconds - 0.0077 * z
        y = (d - 49.3 * z) / scale - horizon
        dx = g.slope * d / scale * 7.5
        y = np.vstack((y, y))
        x = np.vstack((-dx, dx)) + g.cx
        valid = (y >= 120) & (y < 658) & (x > 20) & (x < 1260) & ~((x < 395) & (y < 339))
        x[~valid] = -3
        return cv2.convertMaps(x, y, cv2.CV_16SC2), np.uint8(valid)

    def _flush(self):
        n = min(1024, self.width - self.origin)
        if n > 0:
            out = self.samples[:, self.origin : self.origin + n]
            counts = self.count[:, :n]
            norm = np.maximum(1, counts[:, :, None])
            mean = self.sum[:, :n] / norm
            variance = self.square[:, :n] / norm - mean * mean
            out[:, :, :3] = np.minimum(mean + 0.5, 255)
            out[:, :, 3] = np.sqrt(np.maximum(0, variance).mean(2))
            out[:, :, 4] = np.minimum(counts, 25) * 8
        for buffer in (self.count, self.sum, self.square):
            tail = buffer.shape[1] - 1024
            buffer[:, :tail] = buffer[:, 1024:]
            buffer[:, tail:] = 0
        self.origin += 1024

    def add(self, time, frame):
        if time < 0 or time - self.last < 0.0295:
            return
        self.last = time
        instant = time * RATE
        tick = round(instant)
        if tick >= self.width:
            return
        while tick >= self.origin + 1024:
            self._flush()
        phase = round((tick - instant) * 8)
        if phase not in self.maps:
            self.maps[phase] = self._map(phase)
        grid, valid = self.maps[phase]
        start = tick - self.origin + 2
        part = slice(start, start + valid.shape[1])
        image = cv2.remap(frame, *grid, cv2.INTER_LINEAR)
        cv2.accumulate(image, self.sum[:, part])
        cv2.accumulateSquare(image, self.square[:, part])
        self.count[:, part] += valid

    def finish(self):
        while self.origin < self.width:
            self._flush()
        return self.samples


def ground_plane(strip):
    n = len(strip) // 2 * 2
    return (
        ((strip[:n:2].astype(np.uint16) + strip[1:n:2]) // 2).astype(np.uint8).transpose(1, 0, 2).copy()
    )


def ground_features(image):
    value = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    along = cv2.absdiff(value, cv2.blur(value, (1, 11)))
    across = cv2.absdiff(value, cv2.blur(value, (9, 1)))
    return np.concatenate(
        (image, cv2.add(along, along)[:, :, None], cv2.add(across, across)[:, :, None]), 2
    )


@lru_cache(maxsize=2)
def _model(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(MODEL / ("trace_" + name + ".onnx")), options, providers=["CPUExecutionProvider"]
    )


def response(plane, side):
    # Convolution needs context across chunk boundaries. Padding only the
    # last chunk to a multiple of four keeps the pooling grid in phase.
    net = _model("side" if side else "ground")
    out = np.zeros(plane.shape[:2], np.uint8)
    count = 2 if side else 1
    for first in range(0, plane.shape[1], 1280):
        left = max(0, first - 32)
        right = min(first + 1312, plane.shape[1])
        patch = plane[:, left:right]
        if not side:
            patch = ground_features(patch)
        padded = np.pad(patch, ((0, 0), (0, -(right - left) % 4), (0, 0)), mode="edge")
        batch = padded.reshape(count, -1, padded.shape[1], 5).transpose(0, 3, 1, 2).astype("f") / 128
        scores = net.run(None, {"field": batch})[0].reshape(len(out), -1)
        end = min(first + 1280, plane.shape[1])
        out[:, first:end] = 255 * expit(scores[:, first - left : end - left])
    if side:
        out[plane[:, :, 4] < 16] = 0
        for i in (0, ROWS):
            out[i : i + 4] = 0
            out[i + TOP + 4 : i + ROWS] = 0
    else:
        out[:4] = out[-4:] = 0
    return out


def _ridges(probability, side):
    if side:
        # Fast altitude changes leave a tall run in one column. Using its
        # center of mass avoids splitting a sawtooth at every turn.
        soft = cv2.GaussianBlur(probability, (3, 3), 0.5)
        mask = soft.T > 95
        edges = np.diff(np.pad(mask.astype("i1"), ((0, 0), (1, 1))), axis=1)
        t, begin = np.nonzero(edges == 1)
        if not len(t):
            return
        _, end = np.nonzero(edges == -1)
        extent = end - begin
        y = np.flatnonzero(mask) % len(soft)
        values = soft[np.asarray(y), np.repeat(t, extent)]
        first = np.r_[0, np.cumsum(extent)[:-1]]
        center = np.add.reduceat(values * y, first) / np.add.reduceat(values.astype(float), first)
        strength = np.maximum.reduceat(values, first)
    else:
        soft = cv2.GaussianBlur(probability, (3, 3), 0.65)
        peaks = cv2.dilate(soft, np.ones((5, 1), np.uint8))
        t, y = np.nonzero(((soft >= 90) & (soft == peaks) & (soft > np.roll(soft, 1, 0))).T)
        if not len(t):
            return
        offset = np.arange(-2, 3)
        weights = soft[(y[:, None] + offset).clip(0, len(soft) - 1), t[:, None]].astype("f")
        center = y + (weights @ offset) / weights.sum(1)
        strength = soft[y, t]
        extent = np.ones_like(t)
    boundaries = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]
    for left, right in pairwise(boundaries):
        yield (
            int(t[left]),
            list(
                zip(
                    center[left:right].tolist(),
                    strength[left:right].tolist(),
                    extent[left:right].tolist(),
                )
            ),
        )


def _tracks(probability, side):
    # Match continuations using direction and the span of the line response.
    gap, speed = (5, 18) if side else (3, 4)
    active = []
    for now, observed in _ridges(probability, side):
        pending, candidates = [], []
        for track in active:
            last, pos, _, height = track[-1]
            dt = now - last
            if dt > gap:
                if len(track) >= 3:
                    yield track
                continue
            previous = track[-2] if len(track) > 1 else None
            velocity = (pos - previous[1]) / (last - previous[0]) if previous else 0
            expected = pos + (0.62 if side else 0.58) * min(speed, max(-speed, velocity))
            for j, (at, _, extent) in enumerate(observed):
                bound = 4 + 0.65 * (height + extent) + 1.6 * dt if side else 6 + 1.3 * dt
                if abs(at - pos) <= bound:
                    cost = abs(expected - at) + 0.22 * abs(pos - at) + (2 if side else 1.25) * (dt - 1)
                    candidates.append((cost, len(pending), j))
            pending.append(track)
        active = pending
        used = set()
        for _, i, j in sorted(candidates):
            if j not in used and active[i][-1][0] != now:
                active[i].append((now, *observed[j]))
                used.add(j)
        for j, sample in enumerate(observed):
            if j not in used:
                active.append([(now, *sample)])
    yield from active


def _color(hue, saturation, value):
    if saturation < 60:
        return "D" if value < 115 else "C"
    if hue < 9 or hue >= 171:
        return "1"
    return "23456879AB0"[
        np.searchsorted([25, 39, 55, 76, 94, 103, 111, 128, 141, 150], hue, side="right")
    ]


def _fit(times, values, side, color):
    smooth = gaussian_filter1d(values, 0.95, mode="nearest")
    smooth = np.minimum(TOP, smooth) if side else np.clip(smooth, 7.5, 247.5)
    line = np.column_stack([times, smooth]).astype("f")
    points = []
    for t, position in cv2.approxPolyDP(line, 1.1 if side else 2.0, False).reshape(-1, 2):
        if side:
            height = max(0, round((TOP - float(position)) * 20 / LEVEL_SCALE))
            if abs(height % 20 - 10) >= 8:
                height = round(height / 20) * 20
            center = 1 if side == -1 else 31
        else:
            height = 0
            center = round((float(position) + 0.5) * 2 / COL)
        points.append((float(t) / RATE, center, height))
    return Trace(color, points)


def decode(plane, likelihood, side):
    hsv = cv2.cvtColor(np.ascontiguousarray(plane[:, :, :3]), cv2.COLOR_BGR2HSV)
    for track in _tracks(likelihood, side):
        if len(track) < (20 if side else 4):
            continue
        t, y, probability, _ = np.array(track).T
        score = probability.mean()
        duration = t[-1] - t[0] + 1
        if score < 148 or len(t) < duration * 0.62:
            continue
        ix, iy = t.astype(int), y.round().astype(int)
        h, s, v = hsv[iy, ix].T
        hue = (np.median((h.astype(int) + 8) % 180) - 8 + 180) % 180
        color = _color(hue, np.median(s), np.median(v))
        if side:
            noise = np.median(plane[iy, ix, 3])
            if duration < 24 or score < 180 or noise > 36:
                continue
            if color == "4" and np.median(y) > TOP - 3.5 * LEVEL_SCALE and duration < 2 * RATE:
                continue
            if color in "45" and (noise > 19 or duration < 115):
                continue
            if color in "897" and (noise > 33 or duration < 48):
                continue
            if color == "D" and ((np.ptp(y) > 4.8 and duration < 70) or score < 197):
                continue
            if score < 205 and duration < 61:
                continue
            if np.median(y) > TOP - 1 and color not in "A0B" and duration < 120:
                continue
        else:
            if abs(np.median(y) - 127.5) > 116.5:
                continue
            if duration < 7 or score < 194 or (duration <= 19 and score < 214):
                continue
            if color in "45780" and duration < 29:
                continue
            if np.median(v) < 15:
                continue
        yield _fit(t, y, side, color)


# The chromatic codes are those of the UGC v9 AIR-CRUSH trace palette.
_HUES = {
    "0": 157,
    "1": 0,
    "2": 20,
    "3": 31,
    "4": 47,
    "5": 65,
    "6": 87,
    "7": 103,
    "8": 97,
    "9": 118,
    "A": 135,
    "B": 146,
    "Y": 160,
}


def _landings(floor):
    # A line descending into a fixed lane appears to approach the middle
    # of the field in the ground projection. Look for a stable anchor.
    for index, line in enumerate(floor):
        pts = line.points
        if line.color not in _HUES or pts[-1][0] - pts[0][0] < 0.65:
            continue
        for direction in (1, -1):
            path = pts[::direction]
            for j, (a, b) in enumerate(pairwise(path)):
                if abs(a[0] - path[0][0]) > 2.5:
                    break
                if a[1] != b[1] or abs(a[0] - b[0]) < 0.35 or not 3 <= abs(a[1] - 16) <= 14:
                    continue
                if j and abs(path[0][1] - 16) < abs(a[1] - 16) + 1:
                    continue
                yield index, line.color, a[1] / 2, a[0], -direction, j
                break


def _lift_bundles(floor, raised, sides, g):
    # Project candidate constant-lane rises into the side view. The perspective
    # scale ratio transforms both elevation and the observed time of each point.
    anchors = list(_landings(floor))
    if len(anchors) < 2:
        return
    hsv = cv2.cvtColor(np.ascontiguousarray(sides[:, :, :3]), cv2.COLOR_BGR2HSV)
    horizon = g.base / g.slope
    d = g.judge_y + horizon
    eta = 49.3 / d
    layers = np.arange(0.0, 9.2, 0.06)
    slopes = np.arange(0.04, 0.85, 0.002)[:, None]
    fits = []
    for index, color, x, at, direction, j in anchors:
        ratio = abs(x - 8) / 7.5
        height = layers * ratio + (1 - ratio) / eta
        visible = height < 10.8
        if visible.sum() < 42:
            continue
        rows = np.rint(TOP - LEVEL_SCALE * layers).astype(int) + (0 if x < 8 else ROWS)
        lead = g.seconds * np.clip(((1 - eta * height) * d / (124 + horizon) - 1) * 0.47, 0, 1.35)
        lag = (1 / ratio - 1) * (lead + g.seconds * (1 - 0.0077 / eta))
        time = at + direction * height * slopes + lag
        cols = np.rint(time * RATE).astype(int)
        h, s, v = np.moveaxis(hsv[rows[None, :], cols.clip(0, sides.shape[1] - 1)].astype("f"), -1, 0)
        delta = abs((h - _HUES[color] + 90) % 180 - 90)
        evidence = (
            np.clip((v - 72) / 65, 0, 1) * np.clip((s - 70) / 80, 0, 1) * np.clip((16 - delta) / 9, 0, 1)
        )
        evidence[(cols < 0) | (cols >= sides.shape[1])] = 0
        score = evidence[:, visible].mean(1)
        b = int(score.argmax())
        if score[b] > 0.72 and np.mean(score > 0.85 * score[b]) < 0.06:
            fits.append((index, color, x, at, direction, j, float(slopes[b, 0]), height, lag))
    drop = set()
    for index, color, x, at, direction, j, slope, height, lag in fits:
        partners = [
            f
            for f in fits
            if f[0] != index
            and f[4] == direction
            and abs(f[3] - at) < 0.07
            and abs(f[6] - slope) < 0.02
            and 0 < abs(f[2] - x) <= 1.5
        ]
        if not partners:
            continue
        # The same line must not survive as two unrelated side and floor traces.
        predicted = at + direction * height * slope + lag
        for i, trace in enumerate(raised):
            if trace.color != color or (trace.points[0][1] < 16) != (x < 8):
                continue
            ts, _, zs = np.array(trace.points).T
            t = np.linspace(ts[0], ts[-1], 16)
            expected = np.interp(t, predicted[::direction], layers[::direction], left=-4, right=-4)
            if (abs(expected - np.interp(t, ts, zs) / 20) < 0.55).mean() > 0.62:
                drop.add(i)
        length = min(10.0, (at if direction < 0 else sides.shape[1] / RATE - at) / slope)
        if length <= 0.4:
            continue
        far = (at + direction * length * slope, round(2 * x), round(20 * length))
        pts = floor[index].points
        pts = [far, *pts[j:]] if direction < 0 else [*pts[: len(pts) - j], far]
        floor[index] = Trace(color, pts)
    raised[:] = [tr for i, tr in enumerate(raised) if i not in drop]


def _accents(v, side):
    # Protect high-contrast colored lines even against animated bright side walls.
    b, g, r = np.moveaxis(v[:, :, :3].astype("i2"), 2, 0)
    strength = r - np.maximum(b, g)
    red = np.minimum(strength - 43, r - 92)
    dark = np.maximum(np.maximum(b, g), r)
    relief = np.minimum(np.roll(dark, 6, 0), np.roll(dark, -6, 0)) - dark
    neg = np.minimum(np.minimum(relief - 37, 102 - strength), 177 - dark)
    for key, val in [("1", red), ("D", neg)]:
        p = np.uint8(np.clip(val.astype("f") * 8, 0, 255))
        p[v[:, :, 4] < 16] = 0
        p[:5] = 0
        p[TOP + 3 :] = 0
        chains = []
        for track in _tracks(p, True):
            if len(track) < (68 if key == "1" else 14):
                continue
            t, y, s, w = np.array(track).T
            span = t[-1] - t[0] + 1
            if len(t) < span * 0.77 or np.median(w) > 10 or s.mean() < 197:
                continue
            iy = np.rint(y).astype(int)
            ix = t.astype(int)
            noise = np.median(v[iy, ix, 3])
            if noise > 36:
                continue
            mid = np.median(y)
            if key == "D":
                if np.ptp(y) < 15 or np.ptp(y) > 99 or span > 150 or np.median(relief[iy, ix]) < 62:
                    continue
            elif np.mean(abs(y - mid) < 1.55) > 0.72:
                good = abs(y - mid) < 1.55
                t = t[good]
                y = np.repeat(mid, len(t))
            origin = t.mean()
            m, c = np.polyfit(t - origin, y, 1)
            if np.percentile(abs(y - (m * (t - origin) + c)), 80) > 1.7:
                continue
            if key == "1" and (abs(m) > 0.24 or span < 95):
                continue
            if key == "D" and abs(m) < 0.15:
                continue
            if key == "1" and abs(m) > 0.01:
                # Once neighboring stripes get too close to resolve, check whether the
                # same supported straight line can be followed across their joined area.
                direction = int(np.sign(m))
                u = t[-1] if direction == 1 else t[0]
                ts = np.arange(1, 1850) * direction + u
                ys = np.rint((ts - origin) * m + c).astype(int)
                good = (ys <= TOP) & (ys >= 8) & (ts > 0) & (ts < v.shape[1])
                yy = ys[good]
                xx = ts[good].astype(int)
                check = (strength[yy, xx] > 46).astype("i1")
                if len(check) > 32:
                    gaps = np.flatnonzero(np.convolve(check, np.ones(21), mode="valid") < 10)
                    last = int(gaps[0]) if len(gaps) else len(check)
                    if last > 10:
                        t = np.sort(np.r_[t, xx[:last]])
            y = np.minimum(TOP, m * (t - origin) + c)
            if t[-1] - t[0] < 12:
                continue
            chains.append(_fit(t, y, side, key))
        if key == "D":
            for l in chains:
                a = l.points[0]
                q = l.points[-1]
                if (
                    sum(
                        1
                        for r in chains
                        if abs(r.points[0][0] - a[0]) < 0.85
                        and abs(r.points[0][2] - a[2]) < 9
                        and abs(r.points[-1][2] - q[2]) < 9
                    )
                    >= 3
                ):
                    yield l
        else:
            yield from chains


def _ground_accents(g):
    # At fixed half-lane positions, use contrast with the surrounding body to
    # recover saturated lines. Avoid white lane dividers and the cyan slide ridge.
    x = np.arange(8, 249, 8)
    pix = np.array(g, dtype="i2")
    b, f, r = pix.transpose(2, 0, 1)
    # HSV support at the center of each line
    for color, signal in [("A", np.minimum(b - f, r - f)), ("3", np.minimum(r - b, f - b))]:
        if color == "A":
            signal = np.minimum(signal, b - 87)
        else:
            signal = np.minimum(signal, r - 120)
        center = (signal[x] + signal[x - 1]) / 2.0
        prominence = center - np.maximum(signal[x - 5], signal[x + 4])
        lit = (center > 41) & (prominence > 47)
        cleaned = cv2.morphologyEx(lit.astype("uint8"), cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8))
        for i, z in enumerate(cleaned):
            for a, b1 in np.flatnonzero(np.diff(np.r_[0, z, 0])).reshape(-1, 2):
                if b1 - a < 97 or np.mean(lit[i, a:b1]) < 0.77:
                    continue
                value = color
                if color == "A":
                    hue = cv2.cvtColor(g[x[i] - 1 : x[i] + 1, a:b1], cv2.COLOR_BGR2HSV)[:, :, 0]
                    med = np.median(hue)
                    if med > 152:
                        continue
                    value = "A" if med < 142 else "B"
                yield Trace(value, [(float(a) / RATE, int(i + 1), 0), (float(b1) / RATE, int(i + 1), 0)])


def _uncovered(lines, extra):
    keep = list(lines)
    added = []
    for candidate in extra:
        start = candidate.points[0]
        end = candidate.points[-1]
        x = start[1]
        side = start[2] != 0 or end[2] != 0
        if side and candidate.color == "1" and end[0] - start[0] < 0.46:
            continue
        times = np.linspace(start[0], end[0], max(7, round((end[0] - start[0]) * 45)))
        heights = np.interp(times, [m[0] for m in candidate.points], [m[2] for m in candidate.points])
        close = np.zeros_like(times, dtype=bool)
        for r in keep:
            if r.points[-1][0] < start[0] or r.points[0][0] > end[0]:
                continue
            t, u, z = np.array(r.points).T
            if side and u[0] != x:
                continue
            if not side and (x < min(u) or x > max(u)):
                continue
            diff = abs(np.interp(times, t, z, left=-100, right=-100) - heights)
            close |= (diff <= 4.7) & (abs(np.interp(times, t, u) - x) < 0.4)
        gaps = np.flatnonzero(np.diff(np.r_[0, ~close, 0])).reshape(-1, 2)
        for a, b in gaps:
            if b - a < max(5, len(close) * 0.15) or times[b - 1] - times[a] < 0.085:
                continue
            z1 = round(float(heights[a]))
            z2 = round(float(heights[b - 1]))
            edge = Trace(candidate.color, [(float(times[a]), x, z1), (float(times[b - 1]), x, z2)])
            keep.append(edge)
            added.append(edge)
    return added


def _remove_borders(raised, sides):
    # Red stage trim stays in the same rows even through rests and fades.
    # A real stroke on top of that trim must stand out from its long-term
    # color. Keep sloped lines and brief recurring accents in other rows.
    if len(raised) < 10:
        return raised
    b, g, r = np.moveaxis(sides[:, ::10, :3].astype("i2"), 2, 0)
    excess = r - np.maximum(b, g)
    base = np.median(excess, axis=1)
    fixed = (base > 48) & (np.mean(abs(excess - base[:, None]) < 20, axis=1) > 0.81)
    if not fixed.any():
        return raised
    result = []
    for line in raised:
        start, x, _ = line.points[0]
        levels = [z for _, _, z in line.points]
        if line.color in "123" and x in (1, 31) and max(levels) - min(levels) < 32:
            y = (ROWS if x > 16 else 0) + round(TOP - np.median(levels) * LEVEL_SCALE / 20)
            if 0 <= y < len(base) and fixed[y]:
                a, b = round(start * RATE), round(line.points[-1][0] * RATE) + 1
                pixels = sides[y, a:b, :3].astype("i2")
                light = pixels[:, 2] - np.maximum(pixels[:, 0], pixels[:, 1])
                if len(light) and np.median(light) < base[y] + 25:
                    continue
        result.append(line)
    return result


def combine(floor, raised, sides, field):
    raised = _remove_borders(raised, sides)
    _lift_bundles(floor, raised, sides, field)
    lines = sorted(floor + raised, key=lambda line: line.points[0][0])
    # A few isolated responses to title fades, FLICK bevels or the end
    # screen are poor evidence for a note. Keep short lines in clusters.
    result = []
    stops = {}
    times = np.array([tr.points[0][0] for tr in lines])
    for i, tr in enumerate(lines):
        begin = tr.points[0]
        end = tr.points[-1]
        duration = end[0] - begin[0]
        if begin[0] < 0.5 and duration < 0.4:
            continue
        if duration < 0.18 and len(tr.points) == 2:
            neighbors = np.searchsorted(times, begin[0] + 0.36) - np.searchsorted(times, begin[0] - 0.36)
            if neighbors < 3:
                continue
        key = (tr.color, *begin[1:])
        prev = stops.get(key)
        if prev is not None and 0 < begin[0] - result[prev].points[-1][0] < 0.035:
            previous = result[prev]
            # Do not close rhythmic gaps between repeated short dashes.
            if previous.points[-1][0] - previous.points[0][0] > 0.4 and duration > 0.4:
                result[prev] = Trace(tr.color, previous.points + tr.points)
                stops.pop(key)
                stops[tr.color, *end[1:]] = prev
                continue
        stops[tr.color, *end[1:]] = len(result)
        result.append(tr)
    return result


def detect(strip, sides, field):
    ground = ground_plane(strip)
    floor = list(decode(ground, response(ground, False), 0))
    floor.extend(_uncovered(floor, _ground_accents(ground)))
    signals = response(sides, True)
    raised = []
    for i, side in enumerate((-1, 1)):
        part = slice(i * ROWS, (i + 1) * ROWS)
        raised.extend(decode(sides[part], signals[part], side))
        raised.extend(_uncovered(raised, _accents(sides[part], side)))
    return combine(floor, raised, sides, field)
