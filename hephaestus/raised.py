"""Detect raised internal pink ribbons using multiple camera frames."""

from itertools import pairwise

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import media
from .decoration import Trace

cols = np.r_[1:15.1:0.5].astype("f")
PH = 100
levels = np.arange(0, 11.01, 0.125, dtype="f")


def fieldgrid(g, phase):
    z = levels[None, :, None]
    dt = np.arange(1, round(2.68 * PH * g.seconds), dtype="f")
    q = (dt[:, None, None] + phase / 6) / PH / g.seconds
    horizon = g.base / g.slope
    d = g.judge_y + horizon
    depth = 1 + q - 0.0077 * z
    y = ((d - 49.3 * z) / depth - horizon - 120) / 3
    x = (g.cx + g.slope * d / depth * (cols - 8) - 129.5) / 4
    y = np.broadcast_to(y, x.shape)
    valid = (x > 1) & (x < 255) & (y > 1) & (y < 178) & ~((x < 66) & (y < 73))
    return (
        *cv2.convertMaps(x.reshape(len(x), -1), y.reshape(len(y), -1), cv2.CV_16SC2),
        valid.reshape(len(x), -1),
    )


def volume(v, left, right, grid):
    out = np.zeros((round((right - left) * PH), len(levels) * len(cols)), "f")
    counts = np.zeros_like(out, "u1")
    for u, img in zip(v.times, v.signal):
        t0 = (u - left) * PH
        j = round(t0) + 1
        if j < -round(2.7 * PH * v.field.seconds) or j >= len(out):
            continue
        phase = round((round(t0) - t0) * 6)
        if phase not in grid:
            grid[phase] = fieldgrid(v.field, phase)
        x, y, mask = grid[phase]
        i1 = max(0, -j)
        i2 = min(len(x), len(out) - j)
        if i2 <= i1:
            continue
        pos = slice(i1 + j, i2 + j)
        s = slice(i1, i2)
        counts[pos] += mask[s]
        if img.min() > -14:
            continue
        neg = np.maximum(-img, 0).astype("u1")
        m = cv2.remap(neg, x[s], y[s], cv2.INTER_LINEAR)
        cv2.accumulate(m, out[pos], mask=mask[s].view("u1"))
    out /= counts.clip(min=4)
    np.rint(out, out=out)
    return out.astype("u1").reshape(len(out), len(levels), len(cols))


def reproject(v, t, x, z):
    g = v.field
    ts = v.times
    t = np.asarray(t)
    x = np.broadcast_to(x, len(t))
    z = np.asarray(z)
    ii = np.searchsorted(ts, t[:, None] - 0.002) - np.arange(1, 17)
    ok = ii >= 0
    ii = ii.clip(0, len(ts) - 1)
    q = (t[:, None] - ts[ii]) / g.seconds
    den = 1 + q - 0.0077 * z[:, None]
    v0 = g.base / g.slope
    d = g.judge_y + v0
    y = (d - 49.3 * z[:, None]) / den - v0
    pitch = g.slope * d / den
    base = g.cx + pitch * (x[:, None] - 8)
    ok &= (q < 2.6) & (q > 0) & (y > 120) & (y < 651)
    iy = ((y - 120) / 3).round().astype(int).clip(0, 191)
    dx = np.arange(-8, 9) * 0.075
    ix = ((base[:, :, None] + pitch[:, :, None] * dx - 129.5) / 4).round().astype(int)
    visible = ok[:, :, None] & (ix >= 0) & (ix < 256)
    value = -v.signal[ii[:, :, None], iy[:, :, None], ix.clip(0, 255)].astype("f")
    val = np.maximum(value, 0) * visible
    mean = val.sum(1) / visible.sum(1).clip(min=3)
    return mean


def stencil(view, t, x, z):
    g = view.field
    t = np.asarray(t)
    x = np.broadcast_to(x, len(t))
    z = np.asarray(z)
    ids = np.searchsorted(view.times, t[:, None] - 0.002) - np.arange(1, 17)
    valid = ids >= 0
    ids = ids.clip(0, len(view.times) - 1)
    horizon = g.base / g.slope
    d = g.judge_y + horizon
    q = (t[:, None] - view.times[ids]) / g.seconds
    scale = 1 + q - 0.0077 * z[:, None]
    y = ((d - 49.3 * z[:, None]) / scale - horizon - 120) / 3
    pitch = g.slope * d / scale
    ix = (g.cx + pitch * (x[:, None] - 8) - 129.5) / 4
    valid &= (q > 0) & (q < 2.6) & (ix > 1) & (ix < 254) & (y >= 1) & (y < 184)
    return ids[valid], np.rint(y[valid]).astype(int), np.rint(ix[valid]).astype(int)


def occupied(view, traces, lo, hi):
    mask = np.zeros_like(view.signal, dtype="u1")
    for line in traces:
        if line.timeline:
            continue
        a = np.array(line.points)
        t = np.arange(a[0, 0], a[-1, 0], 0.005)
        if not len(t):
            continue
        x = np.interp(t, a[:, 0], a[:, 1] / 2)
        z = np.interp(t, a[:, 0], a[:, 2] / 20)
        mask[stencil(view, t, x, z)] = 1
    return cv2.dilate(mask.reshape(-1, 256), np.ones((3, 7), "u1")).reshape(mask.shape)


def along(m):
    # Extract smooth, locally continuous depth profiles. Suppress
    # horizontally broad light from action and CRUSH faces.
    data = m.astype("f")
    best = data.max(1)
    pick = data.argmax(1)
    neighbors = (pick[:, None] + np.arange(-9, 10)).clip(0, data.shape[1] - 1)
    idx = np.arange(len(m))
    weight = np.maximum(0, data[idx[:, None], neighbors] - 18) ** 1.5
    height = (np.sum(weight * neighbors, 1) / np.maximum(1e-5, weight.sum(1))) / 8
    confident = best > 39
    ids = idx[confident]
    if not len(ids):
        return
    keys = np.split(ids, np.flatnonzero(np.diff(ids) > 9) + 1)
    for key in keys:
        if len(key) < 44:
            continue
        use = key
        t = np.arange(use[0], use[-1] + 1)
        z0 = np.interp(t, use, height[use])
        z = median_filter(z0, 9, mode="nearest")
        if np.median(abs(z0 - z)) > 0.14:
            continue
        jumps = np.flatnonzero(abs(np.diff(z)) > 0.9) + 1
        for piece in np.split(np.arange(len(t)), jumps):
            if len(piece) < 45:
                continue
            h = gaussian_filter1d(z[piece], 1.4)
            yield t[piece] / PH, h


def propose(v, raw, offset):
    for i, x in enumerate(cols):
        if abs(x - 8) < 1.45:
            continue
        for times, z in along(raw[:, :, i]):
            t = times + offset
            profile = reproject(v, t, x, z)
            core = profile[:, 7:10].mean(1)
            flank = np.maximum(profile[:, 1:4].mean(1), profile[:, 13:16].mean(1))
            good = (core > 42) & (core - flank > 23)
            if np.mean(good) < 0.58:
                continue
            if (core < 15).mean() > 0.17:
                continue
            strength = np.mean(core - flank)
            if strength < 33:
                continue
            score = strength * len(t) ** 0.63 * np.mean(good)
            # Wider overlapping planes are usually partial projections.
            yield score, float(x), t, z, good


def recover_part(v, existing, lo, hi, grid):
    first, last = np.searchsorted(v.times, [lo - 2.7 * v.field.seconds, hi])
    if last - first < 12:
        return []
    v = v._replace(times=v.times[first:last], signal=v.signal[first:last])
    image = volume(v, lo, hi, grid)
    options = sorted(propose(v, image, lo), key=lambda e: -e[0])
    if not options:
        return []
    mask0 = occupied(v, existing, lo, hi)
    current = np.zeros_like(mask0)
    out = []
    for _, x, t, z, _ in options:
        ids, y, col = stencil(v, t, x, z)
        mask = current[ids, y, col]
        if not len(mask) or np.mean(mask) > 0.29 or np.mean(mask0[ids, y, col]) > 0.62:
            continue
        chain = cv2.approxPolyDP(np.stack([10 * (t - t[0]), z], 1).astype("f"), 0.105, False).reshape(-1, 2)
        if len(chain) > len(t) / 6:
            continue
        points = [(float(t[0] + dt / 10), round(x * 2), max(0, round(h * 20))) for dt, h in chain]
        if len(points) < 2 or any(b[0] <= a[0] for a, b in pairwise(points)):
            continue
        out.append(Trace("0", points))
        for d in [-1, 0, 1]:
            current[
                ids[:, None],
                (y[:, None] + d).clip(0, 191),
                (col[:, None] + np.arange(-3, 4)).clip(0, 255),
            ] = 1
    return out


def recover(v, existing):
    # Only project intervals where magenta persists across successive frames.
    visible = (v.signal[:, 4:178:3, 6:249:3] < -36).sum((1, 2))
    active = cv2.blur((visible > 9).astype("f")[:, None], (1, 14))[:, 0]
    indices = np.flatnonzero(active > 0.68)
    if not len(indices):
        return []
    grid = {}
    result = []
    for part in np.split(indices, np.where(np.diff(indices) > 48)[0] + 1):
        if len(part) < 4:
            continue
        lo = max(0, round(v.times[part[0]] - 0.32, 2))
        hi = min(v.times[-1] + 0.1, round(v.times[part[-1]] + 0.76, 2))
        while lo + 0.35 < hi:
            stop = min(hi, lo + 22)
            result += recover_part(v, existing, lo, stop, grid)
            lo = stop
    return result


def _nearby_frames(path, src, times):
    last = -10
    with av.open(str(path)) as fp:
        fp.streams.video[0].cctx.thread_count = 2
        iterator = None
        for t in times:
            if t - last > 0.72:
                fp.seek(round(max(0, t + src.origin - 0.1) * av.time_base))
                iterator = fp.decode(video=0)
            for frame in iterator:
                time0 = frame.time - src.origin
                if time0 < t - 0.016:
                    continue
                yield time0, media.picture(frame)
                last = time0
                break


def _evidence(img, when, field, line):
    tm, x, z = np.array(line.points).T
    t = when + np.arange(0.04, 0.36, 0.015) * field.seconds / 0.19315
    t = t[(t >= tm[0]) & (t < tm[-1])]
    if not len(t):
        return
    z = np.interp(t, tm, z) / 20
    horizon = field.base / field.slope
    d = field.judge_y + horizon
    q = 1 + (t - when) / field.seconds - 0.0077 * z
    y = (d - 49.3 * z) / q - horizon
    pitch = field.slope * d / q
    x = field.cx + pitch * (np.interp(t, tm, x) / 2 - 8)
    valid = (x > 31) & (x < 1248) & (y >= 128) & (y < 650) & ((x > 391) | (y > 341))
    if valid.sum() < 3:
        return
    cols = (x[:, None] + pitch[:, None] * np.arange(-1, 1.04, 0.05)).round().astype(int)
    pixels = img[np.rint(y[valid]).astype(int)[:, None], cols[valid].clip(0, 1279)].astype("i2")
    return pixels


def verify(path, src, g, new):
    if not new:
        return
    cache = [[] for q in new]
    times = sorted(
        {float(u) for q in new for u in np.arange(q.points[0][0] - 0.05, q.points[-1][0] - 0.14, 0.19)}
    )
    selected = []
    for u in times:
        if not selected or u - selected[-1] > 0.10:
            selected.append(u)
    for u, img in _nearby_frames(path, src, selected):
        for i, line in enumerate(new):
            if line.points[0][0] < u + 0.35 and line.points[-1][0] > u + 0.06:
                pix = _evidence(img, u, g, line)
                if pix is not None:
                    cache[i].append(pix)
    for i, line in enumerate(new):
        if not cache[i]:
            continue
        p = np.vstack(cache[i])
        b, g1, r = np.moveaxis(p, 2, 0)
        index = (np.minimum(b, r) - g1)[:, 13:28].argmax(1) + 13
        q = p[np.arange(len(p)), index]
        peak = np.minimum(q[:, 0], q[:, 2]) - q[:, 1]
        pleft = p[np.arange(len(p)), index - 11]
        pright = p[np.arange(len(p)), index + 11]
        w0 = (
            (p[:, :, 0] > 81) & (p[:, :, 2] > 102) & (p[:, :, 1] < np.minimum(p[:, :, 0], p[:, :, 2]) - 38)
        ).sum(1)
        bg0 = np.maximum(pleft.mean(1), pright.mean(1))
        r0 = q[:, 2] - q[:, 0]
        # Check the actual recording color. Violet CRUSH faces, glowing
        # SLIDE edges and stationary background sprites can also vote in
        # the low-resolution magenta channel.
        if len(q) < 16 or np.median(peak) < 54 or np.median(q[:, 1]) > 108 or np.median(bg0) > 204:
            continue
        if np.median(w0) > 15 or np.median(r0) < -10 or np.median(peak) > 171:
            continue
        yield line
