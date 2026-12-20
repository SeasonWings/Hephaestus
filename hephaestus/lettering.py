"""Measure isolated slow-scroll illustrations in the camera's travel coordinate.

A picture made from non-judged strokes can linger in view for seconds. Use
translation of the same picture across frames to locate the speed changes,
then recover both the strokes and any simultaneous raised AIR fan.
"""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise

import av
import cv2
import numpy as np

from . import counter, media, rails
from . import decoration as d
from .airview import sample
from .edges import detect
from .projection import HZ


@dataclass(frozen=True)
class Scroll:
    start: float
    change: float
    resume: float
    approach: float
    slow: float
    # Camera times and remaining ground travel to a common cap. Durations
    # are in seconds at normal speed, including reversals and still frames.
    travel: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        if self.travel:
            points = np.asarray(self.travel, dtype=float)
            if not (
                points.ndim == 2
                and points.shape[1] == 2
                and len(points) >= 3
                and np.isfinite(points).all()
                and np.all(np.diff(points[:, 0]) > 0)
                and 0 <= self.start <= self.change < self.resume
                and abs(points[0, 0] - self.start) < 1e-6
                and abs(points[-1, 0] - self.resume) < 1e-6
                and abs(points[-1, 1]) < 1e-6
            ):
                raise ValueError("局部滚速的观测时间或位移无效。")
            object.__setattr__(self, "travel", tuple((float(t), float(y)) for t, y in points))
            return
        # A measured speed-up can start abruptly, with no approach.
        # Keep the original field names for existing analysis.json projects.
        if (
            0 <= self.start == self.change < self.resume
            and self.approach == 1
            and 1 < self.slow
            and np.isfinite([self.resume, self.slow]).all()
        ):
            return
        if not (
            0 <= self.start < self.change < self.resume
            and np.isfinite(self.resume)
            and 0 < self.slow < self.approach <= 3
        ):
            raise ValueError("局部变速的区间或倍率无效。")

    def knots(self, timing=None):
        if self.travel:
            # Integrate to the measured depth even if a velocity change
            # falls between two integer ticks of the export grid.
            timeline = self.travel
            if timing is not None:
                rounded = []
                last = 0
                for t, y in timeline:
                    tick = max(last + 5, round(timing.tick(t) / 5) * 5)
                    rounded.append((tick, y))
                    last = tick
                return [
                    (timing.recording_time(a), (y - z) / (timing.time(b) - timing.time(a)))
                    for (a, y), (b, z) in pairwise(rounded)
                ] + [(timing.recording_time(last), 1.0)]
            return [(a, (y - z) / (b - a)) for (a, y), (b, z) in pairwise(timeline)] + [
                (self.resume, 1.0)
            ]
        if self.start == self.change:
            return [(self.change, self.slow), (self.resume, 1.0)]
        return [(self.start, self.approach), (self.change, self.slow), (self.resume, 1.0)]


def _windows(strip, markers):
    # A dense network of narrow colored strokes in a gap justifies re-decoding.
    for a, b in pairwise(sorted({m.time for m in markers})):
        if not 1.2 < b - a < 7:
            continue
        q = strip[round(a * HZ) : round(b * HZ) : 5]
        if not len(q):
            continue
        h, s, v = np.moveaxis(cv2.cvtColor(q, cv2.COLOR_BGR2HSV).astype("i2"), 2, 0)
        visible = (s > 71) & (v > 31)

        def strength(hue, h=h, visible=visible):
            mask = (abs((h - hue + 90) % 180 - 90) < 11) & visible
            return np.mean(np.sum(np.diff(mask.astype("i1"), axis=1) == 1, axis=1) > 9)

        score, hue = max((strength(c), c) for c in [0, 28, 62, 102, 138])
        if score > 0.31:
            yield a, b, hue


def _chroma(pic, hue):
    h, s, v = np.moveaxis(cv2.cvtColor(pic, cv2.COLOR_BGR2HSV).astype("f"), 2, 0)
    diff = abs((h - hue + 90) % 180 - 90)
    return np.clip((v - 50) / 80, 0, 1) * np.clip((s - 50) / 80, 0, 1) * np.clip((12 - diff) / 7, 0, 1)


def _distance_map(path, src, g, lo, hi, hue):
    rate = 2000
    grid = g.map(np.arange(970) / rate / g.seconds, 352)
    times = []
    maps = []
    scores = []
    pixels = []
    with av.open(str(path)) as clip:
        clip.streams.video[0].cctx.thread_count = 4
        clip.seek(round((src.origin + max(0, lo - 0.17)) * av.time_base))
        for frame in clip.decode(video=0):
            t = frame.time - src.origin
            if t < lo - 0.1 or (times and t - times[-1] < 0.0295):
                continue
            if t > hi + 0.05:
                break
            im = cv2.remap(media.picture(frame), *grid, cv2.INTER_LINEAR)
            h = _chroma(im, hue)
            h[:10] = 0
            h[915:] = 0
            sig = cv2.resize(h, (96, 970), interpolation=cv2.INTER_AREA)
            sig = np.maximum(0, sig - cv2.blur(sig, (9, 1)))
            times.append(t)
            scores.append(float((sig * sig).sum()))
            maps.append(sig)
            pixels.append(im)
    if not scores or max(scores) < 920:
        return
    anchor = int(np.argmax(scores))
    strength = []
    offsets = []
    for c, n in zip(maps, scores):
        corr = cv2.matchTemplate(np.pad(c, ((970, 970), (0, 0))), maps[anchor], cv2.TM_CCORR).ravel()
        i = corr.argmax()
        score = corr[i] / np.sqrt(scores[anchor] * max(n, 1.0))
        step = 970 - i
        if 0 < i < len(corr) - 1:
            l, p, r = corr[i - 1 : i + 2]
            step -= 0.5 * (l - r) / (l - 2 * p + r - 1e-5)
        strength.append(score)
        offsets.append(step / 2000)
    times = np.array(times)
    offsets = np.array(offsets)
    strength = np.array(strength)
    core = strength > 0.83
    if core.sum() < 21:
        return
    slope, zero = np.polyfit(times[core], offsets[core], 1)
    inner = (abs(offsets - times * slope - zero) < 0.008) & core
    if inner.sum() < 19:
        return
    slope, zero = np.polyfit(times[inner], offsets[inner], 1)
    if not 0.008 < slope < 0.4:
        return

    def boundary(before):
        good = strength > 0.35
        last = times[inner].min() if before else times[inner].max()
        take = (
            good & (times < last) & (times > last - 0.6)
            if before
            else good & (times > last) & (times < last + 0.6)
        )
        if take.sum() < 4:
            return
        x, y = np.polyfit(times[take], offsets[take], 1)
        if x <= slope + 0.1:
            return
        e = (zero - y) / (x - slope)
        if not (slope + 0.1 < x < 2.5 and abs(e - last) < 0.1):
            return
        return float(e), float(x)

    left, right = boundary(True), boundary(False)
    if not left or not right:
        return
    a, p = left
    b, q = right
    if q < 0.8 or q > 1.2 or b - a < 0.75:
        return
    # Integrate into the chart's distance coordinate, then invert to visual time.
    za = slope * a + zero
    zb = slope * b + zero
    dist = np.arange(round(za * 2000), round(zb * 2000) + 860)
    total = np.zeros((len(dist), 352, 3), "f")
    weight = np.zeros(len(dist), "f")
    for pos, im, good in zip(offsets, pixels, strength):
        if good < 0.54:
            continue
        rows = dist - round(pos * 2000)
        ok = (rows > 12) & (rows < 900)
        total[ok] += im[rows[ok]]
        weight[ok] += 1
    image = np.uint8(total / np.maximum(1, weight)[:, None, None])
    ticks = np.interp(dist / 2000, [za, zb, zb + 1], [a, b, b + 1])
    p = round(p, 1) if abs(p - round(p, 1)) < 0.025 else p
    if p <= slope:
        return
    return image, ticks, Scroll(max(0.0, a - 5.5), a, b, p, float(slope))


def _strokes(img, ticks, primary):
    h, s, v = np.moveaxis(cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype("f"), 2, 0)
    for hue, color in [(28, "3"), (0, "1"), (62, "5"), (138, "A"), (102, "7"), (None, "C")]:
        if hue is None:
            z = np.minimum(np.clip((v - 95) / 65, 0, 1), np.clip((70 - s) / 25, 0, 1))
        else:
            limit = 11 if hue != 62 else 7
            z = (
                np.clip((limit - abs((h - hue + 90) % 180 - 90)) / 5, 0, 1)
                * np.clip((v - 50) / 64, 0, 1)
                * np.clip((s - 56) / 65, 0, 1)
            )
        z[:, :6] = 0
        z[:, -6:] = 0
        raw = z.copy()
        if hue == primary:
            for i in range(1, 32):
                col = round(11 * i)
                on = (z[:, col - 1 : col + 1].mean(1) > 0.52) & (
                    np.maximum(z[:, col - 5], z[:, col + 4]) < 0.53
                )
                on = cv2.morphologyEx(on.astype("u1")[:, None], cv2.MORPH_OPEN, np.ones((17, 1), "u1"))
                on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((16, 1), "u1"))[:, 0]
                for a, b in np.flatnonzero(np.diff(np.r_[0, on, 0])).reshape(-1, 2):
                    while a > 2 and raw[a - 2, col - 1 : col + 1].max() > 0.36:
                        a -= 1
                    while b < len(z) - 2 and raw[b + 1, col - 1 : col + 1].max() > 0.36:
                        b += 1
                    if b - a < 20:
                        continue
                    z[a:b, col - 3 : col + 3] = 0
                    if ticks[b - 1] - ticks[a] < 0.004:
                        continue
                    yield d.Trace(color, [(float(ticks[a]), i, 0), (float(ticks[b - 1]), i, 0)])
        target = np.uint8(z.T * 255)
        for track in d._tracks(target, True):
            t, x, p, w = np.array(track).T
            if (
                len(t) < (80 if hue is None else 10)
                or p.mean() < 139
                or np.median(w) > 9
                or np.mean(p > 175) < 0.65
            ):
                continue
            fit = cv2.approxPolyDP(np.column_stack((t, x)).astype("f"), 2.35, False).reshape(-1, 2)
            if len(fit) < 2:
                continue
            if hue == primary:
                # Continue the stroke to its measured intersection with the next half-lane.
                for j in (0, -1):
                    last = fit[j]
                    prev = fit[1 if j == 0 else -2]
                    dy, dx = last - prev
                    if abs(dx) < 3 or abs(dy) < 4:
                        continue
                    gap = (
                        (np.ceil((last[1] + 0.5) / 11) if dx > 0 else np.floor((last[1] + 0.5) / 11)) * 11
                        - 0.5
                        - last[1]
                    )
                    if abs(gap) > 9:
                        continue
                    extra = gap * dy / dx
                    if abs(extra) > 130:
                        continue
                    row = np.linspace(last[0], last[0] + extra, 20).round().astype(int)
                    col = np.linspace(last[1], last[1] + gap, 20).round().astype(int)
                    if row.min() < 0 or row.max() >= len(ticks) or col.min() < 1 or col.max() >= 351:
                        continue
                    if np.mean(raw[row, col] > 0.25) > 0.8:
                        last[:] = [row[-1], col[-1]]
            pts = []
            for i, col in fit:
                value = float(ticks[int(i)])
                if pts and value - pts[-1][0] < 0.002:
                    continue
                pts.append((value, min(31, max(1, round((float(col) + 0.5) / 11))), 0))
            if len(pts) > 1:
                yield d.Trace(color, pts)


def _approach(path, src, g, change):
    # Re-read the approach at its measured scroll speed. In this coordinate
    # the width of a cap is the same as on a normal-speed track.
    speed = change.approach
    start = change.start
    n = round((change.change - start) * speed * HZ)
    grid = g.map(np.arange(285) / HZ / g.seconds, 256)
    total = np.zeros((n + 96, 256, 3), "f")
    count = np.zeros(n + 96, "f")
    with av.open(str(path)) as clip:
        clip.streams.video[0].cctx.thread_count = 4
        clip.seek(round((src.origin + max(0, start - 0.45 / speed)) * av.time_base))
        for frame in clip.decode(video=0):
            stamp = frame.time - src.origin
            if stamp >= change.change:
                break
            j = n + round((stamp - change.change) * speed * HZ)
            i = max(0, 7 + j)
            b = min(j + 253, n + 96)
            if b <= i:
                continue
            values = cv2.remap(media.picture(frame), *grid, cv2.INTER_LINEAR)
            total[i:b] += values[i - j : b - j]
            count[i:b] += 1
    observed = np.uint8(total / np.maximum(count[:, None, None], 1))
    caps = detect(observed, g.seconds)
    for cap in caps:
        cap.time = float(change.change + (cap.time - n / HZ) / speed)
    return caps


def _rail(v, change, root):
    t, end, p, r = change.change, change.resume, change.approach, change.slow
    g = v.field
    h = g.base / g.slope
    d = g.judge_y + h
    ix = np.where((v.times >= t - 0.41 / p) & (v.times <= end - 0.03))[0]
    dt = v.times[ix] - t
    to = np.where(dt < 0, dt * p, dt * r)
    u = np.linspace(0.03, 0.95, 41, dtype="f")
    Z1, XX = np.meshgrid(np.arange(5, 16.1, 0.5), np.arange(0.5, 16, 0.5))
    x = root + (XX.ravel()[:, None, None] - root) * u
    z = 4 + (Z1.ravel()[:, None, None] - 5) * u
    depth = (end - t) * u * r - to[None, :, None]
    den = 1 + depth / g.seconds - 0.0077 * z
    y = (d - 49.3 * z) / den - h
    pitch = g.slope * d / den
    x = g.cx + pitch * (x - 8)
    ok = (y < 649) & (y > 125) & (x > 138) & (x < 1140) & (depth > 0) & (depth < 0.41)
    val = sample(v, ix[:, None], x, y)
    mid = np.maximum(val.astype(float), 0)
    strength = np.minimum(1, mid / 75)
    # accept a high end only when independent portions are supported
    quality = (strength * ok).sum((1, 2)) / np.maximum(1, ok.sum((1, 2)))
    return quality.reshape(XX.shape)


def _air_fan(path, src, views, change, markers, group):
    caps = _approach(path, src, views.field, change)
    tips = [
        m
        for m in caps
        if m.air == "S"
        and m.kind in ("ex", "tap", "h_end")
        and m.confidence > 0.80
        and abs(m.time - change.change) < 0.045
    ]
    if len(tips) < 4 or len(tips) > 16 or np.ptp([t.time for t in tips]) > 0.014:
        return
    tips.sort(key=lambda m: m.lane)
    roots = [m.lane + 0.5 * m.width for m in tips]
    if len(set(roots)) != len(tips) or min(roots) >= 8 or max(roots) <= 8:
        return
    evidence = np.array([_rail(views, change, x) for x in roots])
    # Demand a common destination on each side and a common altitude.
    left = np.mean(evidence[np.array(roots) < 8], axis=0)
    right = np.mean(evidence[np.array(roots) > 8], axis=0)
    both = (left + right[::-1]) * 0.5
    ix, iz = np.unravel_index(np.argmax(both), both.shape)
    if both[ix, iz] < 0.47 or ix >= 13 or iz < 4:
        return
    # The central EX can hide another cap. Check both outgoing rays and
    # the count of simultaneous sustains before creating a second parent.
    split = False
    if 8 in roots and tips[roots.index(8)].kind == "ex":
        center = evidence[roots.index(8)]
        if (
            min(center[ix, iz], center[-ix - 1, iz]) > 0.48
            and counter.layers(
                views.times, counter.sequence(views), change.change, change.resume
            )
            == len(roots) + 1
        ):
            both = both * (len(roots) - 1) + center + center[::-1]
            iz = int(np.argmax(both[ix]))
            split = True
    level = 5 + iz / 2
    used = max((m.hold_stack for m in markers), default=0)
    extra = []
    for tip, x, weight in zip(tips, roots, evidence):
        lane = (
            ix
            if x < 8 or (x == 8 and weight[ix, iz] > weight[-ix - 1, iz])
            else 30 - ix
        )
        if weight[lane, iz] < 0.34:
            continue
        span = 1 + int(lane % 2)
        if tip.kind == "h_end":
            anchors = [
                a
                for a in caps
                if a.kind.endswith("hold")
                and a.time < tip.time - 0.08
                and (a.lane, a.width) == (tip.lane, tip.width)
                and a.confidence > 0.8
            ]
            if len(anchors) != 1:
                continue
            head = anchors[0]
            if any(
                m.kind.endswith("hold") and m.lane == head.lane and abs(m.time - head.time) < 0.05
                for m in markers
            ):
                continue
            used += 1
            head.hold_stack = tip.hold_stack = used
            head.timeline = group
            extra.append(head)
        tip.timeline = group
        tip.air_height = 80
        tip.air_curve = (
            (change.resume - tip.time, int((lane + 1 - span) // 2), span, round((level - 1) * 20), True),
        )
        extra.append(tip)
        if split and x == 8:
            used += 1
            extra.extend(rails.split_center(tip, used))
    if sum(bool(m.air_curve) for m in extra) >= 4:
        markers.extend(extra)
        markers.sort(key=lambda m: (m.time, m.lane))


def recover(path, source, strip, markers, views, traces):
    scrolls = []
    result = list(traces)
    if views is None:
        return tuple(result), ()
    for lo, hi, hue in list(_windows(strip, markers)):
        rectified = _distance_map(path, source, views.field, lo, hi, hue)
        if rectified is None:
            continue
        image, ticks, change = rectified
        lines = list(_strokes(image, ticks, hue))
        if len(lines) < 12 or max(Counter(q.color for q in lines).values()) < 9:
            continue
        group = len(scrolls) + 2
        scrolls.append(change)
        result = [
            q
            for q in result
            if q.timeline
            or q.points[0][0] < change.change - 0.08
            or q.points[-1][0] > change.resume + 0.5
            or any(z for t, x, z in q.points)
        ]
        result.extend(replace(q, timeline=group) for q in lines)
        _air_fan(path, source, views, change, markers, group)
    return tuple(result), tuple(scrolls)
