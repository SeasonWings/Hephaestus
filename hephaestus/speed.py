"""Local velocity estimation for otherwise unreadable rapid SLIDE crossings."""

from collections import defaultdict
from itertools import pairwise

import av
import cv2
import numpy as np
from scipy.signal import find_peaks

from .edges import Marker
from .media import picture
from .projection import HZ


def _inactive(ms, t, m):
    groups = defaultdict(list)
    for p in ms:
        if p.inferred_duration or p.stream:
            continue
        groups[round(p.time * HZ)].append(p)
    rows = sorted(groups)
    for y, y1 in pairwise(rows):
        if y1 - y < 270:
            continue
        heads = [p for p in groups[y] if "slide" in p.kind]
        if len(heads) < 2:
            continue
        a, b = np.interp([y, y1], t * HZ, m)
        if b - a < 30 or (b - a) * HZ / (y1 - y) < 46:
            continue
        yield y, y1, heads, b - a


def _rectify(path, a, b, g):
    grid = g.map(np.arange(0, 2.21, 1 / 180), 128)
    info = []
    with av.open(str(path)) as src:
        origin = (src.start_time or 0) / av.time_base
        start = max(0.0, (a - 16) / HZ)
        src.seek(round((origin + start) * av.time_base), backward=True)
        for frame in src.decode(video=0):
            at = frame.time - origin
            if at < start:
                continue
            if at > (b - 4) / HZ:
                break
            info.append((at, cv2.remap(picture(frame), *grid, cv2.INTER_LINEAR)))
    if len(info) < 8:
        return None
    t = np.array([q[0] for q in info])
    raw = np.stack([q[1] for q in info])
    col = raw.reshape(len(t), -1, 16, 8, 3)[:, :, :, 1:7].mean(3, dtype="f")
    blue, gg, r = col.transpose(3, 0, 1, 2)
    # strength of a visible blue bevel in perspective space
    bevel = np.clip(np.minimum((blue - r - 30) / 140, (blue - gg - 12) / 90), 0, 1) * np.clip(
        (blue - 86) / 68, 0, 1
    )
    return t, bevel, raw


def _velocity(t, bevel, a, b, g):
    best = None
    pos = np.arange(bevel.shape[1])
    for speed in np.arange(0.5, 3.51, 0.125):
        k = g.seconds * HZ / (180 * speed)
        y = np.rint(t[:, None] * HZ + pos[None, :] * k).astype(int) - a
        use = (y >= 0) & (y < b - a) & (pos >= 6)
        ids = y[use].ravel()
        matrix = bevel[use].mean(1)
        counts = np.bincount(ids, minlength=b - a)
        score = np.bincount(ids, weights=matrix, minlength=b - a) / np.maximum(1, counts)
        response = cv2.GaussianBlur(score[:, None], (1, 5), 0.7).ravel()
        peaks = find_peaks(response, height=0.09, distance=6)[0]
        result = sum(np.maximum(0, response[peaks] - 0.075) ** 1.6)
        if best is None or result > best[0]:
            best = (result, speed, peaks)
    return best


def _integrate(ts, raw, a, b, g, speed):
    rows = np.arange(a, b) / HZ
    data = np.zeros((len(rows), 128, 3), "f")
    norm = np.zeros(len(rows))
    for time, im in zip(ts, raw):
        q = (rows - time) / g.seconds * speed
        ix = np.where((q > 0.035) & (q < 2.2))[0]
        val = q[ix] * 180
        k0 = val.astype(int)
        data[ix] += im[k0] * (1 - val[:, None, None] % 1) + im[k0 + 1] * (val[:, None, None] % 1)
        norm[ix] += 1
    return np.rint(data / np.maximum(1, norm)[:, None, None]).astype("uint8")


def _crossings(path, ms, t, m, g):
    for a, b, heads, total in _inactive(ms, t, m):
        if b - a > 4 * HZ or any(p.stream and a <= p.time * HZ <= b for p in ms):
            continue
        data = _rectify(path, a, b, g)
        if data is None:
            continue
        ts, bevel, raw = data
        score, speed, peaks = _velocity(ts, bevel, a, b, g)
        if speed < 1.25 or len(peaks) < 12 or score < 1.0 or peaks[0] > 70:
            continue
        spacing = np.median(np.diff(peaks))
        if not 12 < spacing < 60:
            continue
        index = np.rint(peaks / spacing)
        for _ in range(3):
            spacing = peaks @ index / (index @ index)
            index = np.rint(peaks / spacing)
        length = int(index[-1])
        if (
            len(set(index)) < 0.82 * length
            or np.mean(abs(peaks - index * spacing) < 3) < 0.72
            or length < 10
        ):
            continue
        times = np.rint(np.arange(1, length + 1) * spacing).astype(int)
        if times[-1] + 4 >= b - a or times[0] < 5 or np.min(np.diff(times)) < 9:
            continue
        strip = _integrate(ts, raw, a, b, g, speed)
        cells = (
            strip[times[:, None] + np.arange(-4, 3)]
            .reshape(len(times), 7, 16, 8, 3)[:, :, :, 1:-1]
            .mean(3)
        )
        tone = cells[:, :, :, 0] - cells[:, :, :, 1]
        layout = np.median(tone.max(1), 0)
        live = layout > max(54, 0.48 * layout.max())
        ranges = np.flatnonzero(np.diff(np.r_[False, live, False])).reshape(-1, 2)
        if len(ranges) < 2 or not np.array_equal(live, live[::-1]):
            continue
        width = int(min(right - left for left, right in ranges))
        lanes = []
        for left, right in ranges:
            if right - left > 2 * width:
                lanes = []
                break
            lanes.append(int(left))
            if right - left > width:
                lanes.append(int(right - width))
        if len(lanes) != 4 or not 0.8 < len(lanes) * length / total < 1.18:
            continue
        widest = max(heads, key=lambda h: h.width)
        starts = sorted([widest.lane, 16 - widest.lane - widest.width])
        if starts[1] < starts[0] + widest.width:
            continue
        if any(
            not any(abs(p.lane - x) <= 1 and abs(p.width - widest.width) <= 1 for p in heads)
            for x in starts
        ):
            continue
        # The same four active spans can be four static lanes or two crossings.
        # Verify both lateral paths in each pair from the local projection.
        ev = []
        for y0, y1 in pairwise(times):
            y = np.arange(y0 + 3, y1 - 2)
            p = (y - y0) / (y1 - y0)
            for x0, x1 in zip(lanes[::2], lanes[1::2]):
                for phase in (p, 1 - p):
                    x = x0 + width * 0.5 + (x1 - x0) * phase
                    v = strip[y, (x * 8).astype(int)].astype(float)
                    ev.append(np.mean(v[:, :2].min(1) - v[:, 2]))
        if np.mean(np.array(ev) > 44) < 0.7:
            continue
        yield heads, starts, widest.width, a + times, lanes, width


def accelerated(ms, views, video, count):
    """Reproject only a short, otherwise empty passage when the counter
    continues to jump. Keep the local speed for detection only; UGC timing
    and scroll commands remain independent of this measurement.
    """
    if video is None:
        return
    idx = max((p.stream for p in ms), default=0)
    for heads, starts, w, ys, lanes, width in _crossings(video, ms, views.times, count, views.field):
        ids = {id(h) for h in heads}
        ms[:] = [m for m in ms if id(m) not in ids]
        for j in range(len(lanes)):
            idx += 1
            ms.append(Marker(heads[0].time, starts[j // 2], w, "slide", 0.74, stream=idx))
            for i, y in enumerate(ys):
                col = lanes[j ^ (i % 2)]
                kind = "s_end" if i == len(ys) - 1 else "s_step"
                ms.append(Marker(float(y / HZ), col, width, kind, 0.80, stream=idx))
    ms.sort(key=lambda m: (m.time, m.lane))
