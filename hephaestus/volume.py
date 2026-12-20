"""Multi-view AIR evidence in time, horizontal position and displayed height."""

import cv2
import numpy as np

from . import vision
from .edges import Marker
from .paths import _center
from .projection import COL, HZ

VHZ = 48
VOX_X = np.arange(0, 16, 0.5, dtype="f") + 0.25
VOX_Z = np.arange(0, 12, 0.5, dtype="f")


def _geometry(s, q, levels):
    horizon = s.base / s.slope
    d = s.judge_y + horizon
    # camera projection of the centers of green rails
    py = (d - 50.1 * levels) / np.maximum(0.74, 0.9888 * q + 1 - 0.01 * levels) - horizon + 0.15
    pitch = s.slope * d / np.maximum(0.74, 0.9943 * q + 1 - 0.00858 * levels)
    return py, pitch


def _project(view, tm):
    s = view.field
    times = view.times
    ii = np.searchsorted(times, tm[:, None] + 0.002) - np.arange(1, 17)
    valid = ii >= 0
    ii = ii.clip(0, len(times) - 1)
    q = ((tm[:, None] - times[ii]) / s.seconds).astype("f")
    py, pitch = _geometry(s, q[:, :, None], VOX_Z[None, None, :])
    px = s.cx + pitch[:, :, :, None] * (VOX_X - 8)
    ix = np.rint((px - 129.5) / 4).astype("i4")
    iy = np.rint((py - 120) / 3).astype("i4")
    good = (
        ((valid & (q > 0) & (q < 2.5))[:, :, None] & (iy >= 1) & (iy < 191))[:, :, :, None]
        & (ix >= 0)
        & (ix < 256)
    )
    raw = view.signal[ii[:, :, None, None], iy.clip(1, 190)[:, :, :, None], ix.clip(0, 255)]
    x = raw * good
    # A 0.5-column sample covers approximately two detector cells.
    # Horizontal max is helpful for thin green strands but never blend across heights.
    positive = np.maximum(0, x)
    magenta = np.maximum(0, -x)
    peak = positive.copy()
    np.maximum(peak[:, :, :, 1:], positive[:, :, :, :-1], out=peak[:, :, :, 1:])
    np.maximum(peak[:, :, :, :-1], positive[:, :, :, 1:], out=peak[:, :, :, :-1])
    early = (q < 0.72)[:, :, None, None] & good
    late = (q >= 0.72)[:, :, None, None] & good

    def sums(mat):
        return mat.sum(1, dtype="f")

    a = (sums(early)).clip(min=2)
    b = (sums(late)).clip(min=3)
    c = sums(good).clip(min=3)
    near = sums(positive * early) / a
    far = sums(positive * late) / b
    leading = sums(magenta * early) / a
    trailing = sums(magenta * late) / b
    both = sums(peak) / c
    return np.clip(np.stack([near, far, leading, trailing, both], -1) * 2, 0, 255).astype("u1")


def features(v):
    total = v.times[-1] + 0.1
    out = np.zeros((int(np.ceil(total * VHZ)), 24, 32, 5), dtype="u1")
    for lo in range(0, len(out), 64):
        cut = slice(lo, min(lo + 64, len(out)))
        times = np.arange(cut.start, cut.stop) / VHZ
        first = np.searchsorted(v.times, times[0] - 0.58)
        last = np.searchsorted(v.times, times[-1])
        if first >= last or not np.max(v.signal[first:last, ::3, ::2]) > 20:
            continue
        out[cut] = _project(v, times)
    return out


def estimate(view):
    """Return a time-by-height-by-column heatmap and local offsets."""
    session = vision._session("volume")
    data = features(view)
    result = np.zeros((*data.shape[:-1], 8), "u1")
    dt = 64
    cut = 16
    view = np.pad(data, ((cut, cut + dt), (0, 0), (0, 0), (0, 0)))
    for j in range(0, len(data), dt):
        slab = view[j : j + dt + cut * 2]
        if np.max(slab[8:-8, ..., [0, 1, 4]]) < 18:
            continue
        xx = slab.transpose(3, 0, 1, 2)[None].astype("f") / 190
        pred = session.run(None, {"layers": np.ascontiguousarray(xx)})[0]
        other = session.run(None, {"layers": np.ascontiguousarray(xx[..., ::-1])})[0][..., ::-1]
        other[:, 1] *= -1
        pred = (pred + other) * 0.5
        end = min(len(data), j + dt)
        p = pred[0, :, cut : cut + end - j].transpose(1, 2, 3, 0)
        p[:, :, :, 1:3] = p[:, :, :, 1:3] * 75 + 128
        p[:, :, :, 3] = p[:, :, :, 3] * 36 + 60
        for i in (0, 4, 5, 6, 7):
            p[:, :, :, i] = 255 / (1 + np.exp(-p[:, :, :, i].clip(-18, 18)))
        result[j:end] = np.rint(np.clip(p, 0, 255)).astype("u1")
    return result


def line_values(view, t, x, z):
    # Inverse projection with distinct pixel depths for the green line and the pink lip.
    shape = t.shape
    s = view.field
    times = view.times
    t = t.ravel()
    x = x.ravel()
    z = z.ravel() - 1
    ii = np.searchsorted(times, t[:, None] - 0.003) - np.arange(1, 15)
    valid = ii >= 0
    ii = ii.clip(0, len(times) - 1)
    q = ((t[:, None] - times[ii]) / s.seconds).astype("f")
    py, pitch = _geometry(s, q, z[:, None])
    px = s.cx + pitch * (x[:, None] - 8)
    ix = (px - 129.5) / 4
    iy = np.rint((py - 120) / 3).astype("i4")
    good = valid & (q > 0) & (q < 2.2) & (iy >= 1) & (iy < 191) & (ix >= 1) & (ix < 255)
    rows = iy.clip(0, 191)

    def val(off):
        return view.signal[ii, rows, np.rint(ix + off).astype("i4").clip(0, 255)].astype("f")

    raw = np.maximum(val(0), np.maximum(val(pitch * 0.024), val(-pitch * 0.024)))
    side = np.maximum(val(pitch * 0.121), val(-pitch * 0.121))
    score = (np.clip((raw - 9) / 52, 0, 1) * 0.7 + np.clip((raw - side - 7) / 33, 0, 1) * 0.3) * good
    den = good.sum(1)
    return (score.sum(1) / np.maximum(1, den)).reshape(shape), den.reshape(shape)


def line_score(view, T, X, Z, target, count=30):
    # target rows [t,x,z]
    f = np.linspace(0.05, 0.975, count, dtype="f")
    arr = np.array([T, X, Z], dtype="f")
    line = arr + (target[:, None, :] - arr) * f[None, :, None]
    s, den = line_values(view, *np.moveaxis(line, 2, 0))
    ok = den > 1
    num = np.sum(ok, 1)
    avg = np.sum(s * ok, axis=1) / np.maximum(1, num)
    return np.stack(
        [
            avg,
            np.sum((s > 0.36) & ok, axis=1) / np.maximum(1, num),
            np.median(s[:, : count // 3], axis=1),
            np.median(s[:, -(count // 4) :], axis=1),
            num / count,
        ],
        axis=1,
    )


def _peak(v, t, x, z=5, channel=4):
    j = round(t * VHZ)
    i = round((z - 1) * 2)
    a = round(x * 2)
    clip = v[max(0, j - 2) : j + 3, max(0, i - 1) : i + 2, max(0, a - 1) : a + 1, channel]
    return int(clip.max()) if clip.size else 0


def _vertical(v, t0, t1, x, z=5):
    i = round((z - 1) * 2)
    a = round(x * 2)
    body = v[round(t0 * VHZ) + 1 : round(t1 * VHZ), max(0, i - 1) : i + 2, max(0, a - 1) : a + 1, 0]
    if len(body) < 1:
        return 0
    return float((body.max((1, 2)) > 159).mean())


def _heads(v):
    # local maxima in time and horizontal position on standard plane
    t, x = np.where(
        (v[:, 8, :, 4] > 148) & (v[:, 8, :, 4] == cv2.dilate(v[:, 8, :, 4], np.ones((5, 3), "u1")))
    )
    previous = {}
    for i, j in zip(t, x):
        d = v[i, 8, j].astype(float)
        center = round(2 * (VOX_X[j] + (d[1] - 128) / 150)) / 2
        if center in previous and i - previous[center] < 4:
            continue
        previous[center] = i
        yield int(i) / VHZ, center, int(d[4])


def _caps(f, h, scale, centers):
    candidates = []
    for t, x in centers:
        for width in range(1, 17):
            left = x - width / 2
            if left < 0 or left + width > 16 or left % 1:
                continue
            for dt in range(-16, 17, 2):
                row = round(t * HZ) + dt
                if row - 6 < 0 or row + 6 >= len(f):
                    continue
                candidates.append((t, x, row, int(left), width))
    found = {}
    for i in range(0, len(candidates), 256):
        rows = candidates[i : i + 256]
        y, lane, w = np.array([q[2:] for q in rows]).T
        cp = vision.predict("caps", vision.cap_crop(f, y, lane, w, scale))
        ar = vision.predict("arrows", vision.air_crop(f, h, y, lane, w, scale))
        for spec, c, a in zip(rows, cp, ar):
            t, x, y, lane, width = spec
            hot = f[y - 2 : y + 4, lane * COL + 3 : (lane + width) * COL - 3].min(2).mean(1).max()
            if hot < 76 or a[-2:].sum() < 0.4:
                continue
            strength = float(max(c[0], c[1]))
            if strength < 0.12:
                continue
            score = 0.58 * strength + 0.32 * a[-2:].sum() - 0.005 * abs(y - t * HZ) + hot * 0.00056
            if (t, x) not in found or score > found[t, x][0]:
                family = "H" if a[-2] > a[-1] else "S"
                kind = "ex" if c[1] > c[0] else "tap"
                m = Marker(
                    float(y / HZ),
                    int(lane),
                    int(width),
                    kind,
                    round(strength, 4),
                    family,
                    round(float(a[-2:].max()), 4),
                )
                found[t, x] = (score, m)
    for score, marker in found.values():
        if score > 0.48:
            yield marker


def stems(heat, strip, high, markers, scale, actions):
    """Check model proposals against the original cap pixels before adding a parent."""
    missing = []
    for time, x, confidence in _heads(heat):
        if not 0 < x < 16 or _vertical(heat, time, time + 0.125, x) < 0.64:
            continue
        near = [m for m in markers if abs(m.time - time) < 0.040]
        if any(abs(_center(a) - x) < 0.48 and a.air in ("H", "S") for a in near):
            continue
        item = next(
            (
                a
                for a in near
                if abs(_center(a) - x) < 0.34
                and a.kind not in ("slide", "exslide", "hold", "exhold", "s_step")
            ),
            None,
        )
        if item is None:
            if confidence >= 210 or any(
                abs(_center(q) - x) < 0.08 and 0.12 < q.time - time < 1.0 for q in actions
            ):
                missing.append((time, x))
            continue
        if (
            item.air
            or item.kind not in ("s_end", "h_end", "tap", "ex")
            or confidence < 220
            or item.height_edits
        ):
            continue
        end = next(
            (
                q
                for q in actions
                if 0.09 < q.time - time < 2.7
                and not q.control
                and q.lane == item.lane
                and q.width == item.width
            ),
            None,
        )
        if end is None or _peak(heat, end.time, x, channel=5) < 170:
            continue
        if _vertical(heat, item.time, end.time, x) < 0.86:
            continue
        item.air = "S"
        item.air_confidence = 0.61
    extra = list(_caps(strip, high, scale, missing))
    if extra:
        markers.extend(extra)
        markers.sort(key=lambda m: (m.time, m.lane))


def supported(heat, head, end):
    """Check for a vertical body plus independent start and action responses."""
    x = _center(head)
    return (
        _peak(heat, head.time, x) > 205
        and _peak(heat, end.time, x, channel=5) > 205
        and _vertical(heat, head.time, end.time, x) > 0.82
    )
