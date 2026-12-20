"""Additional non-scoring traces verified against the calibrated recording."""

import cv2
import numpy as np

from .decoration import Trace
from .media import read_frame
from .projection import HZ


def _shaded(strip):
    # Before considering a near-camera trace, require sustained neutral
    # shading, an intact timeline, and a non-black field on either side.
    gray = strip[::20, 64:192:8].reshape(-1, 48).astype("f")
    mean = gray.mean(1)
    flat = (mean > 30) & (mean < 68) & (gray.std(1) < 3.8)
    for lo, hi in np.flatnonzero(np.diff(np.r_[0, flat, 0])).reshape(-1, 2):
        if hi - lo < 30 or lo < 65 or hi > len(mean) - 30:
            continue
        if abs(np.median(mean[lo:hi]) - np.median(mean[lo - 30 : lo])) < 15:
            continue
        yield lo * 20 / HZ, hi * 20 / HZ


def _rim(image, field):
    # At a constant high elevation the two bright rims of the foreground
    # wedge converge on the calibrated horizon. A simple fade has no rims.
    y = np.arange(128, 259, 4)
    angles = np.arange(0.55, 2.6, 0.01)
    x = field.cx + (y[:, None] + field.base / field.slope) * angles
    pixels = image[y[:, None], x.round().astype(int).clip(0, 1279)].astype("f")
    valid = x < 1260
    light = pixels.min(2)
    lum = (light * valid).sum(0) / valid.sum(0).clip(min=1)
    hot = (lum > 140) & (valid.sum(0) > 20)
    if not hot.any() or lum[hot].mean() - np.median(lum[:25]) < 58:
        return
    plateau = np.max(lum) - 6
    indices = np.flatnonzero(hot & (lum >= plateau))
    if not len(indices) or np.median(np.ptp(pixels[:, indices], axis=2)) > 17:
        return
    return float(np.median(angles[indices]))


def curtains(path, strip, field):
    for begin, end in _shaded(strip):
        samples = [_rim(read_frame(path, t), field) for t in np.linspace(begin, end, 5)[1:-1]]
        slopes = [s for s in samples if s is not None]
        if len(slopes) < 2 or np.ptp(slopes) > 0.2:
            continue
        # D3D11 calibration of the 7-unit dark texture. At the near plane
        # the apparent angular width varies inversely with distance.
        native = round(292 - 1.65 / np.median(slopes))
        if not 288 <= native <= 291:
            continue
        # Strip samples lag the observation by their look-ahead. The near
        # surface covers the frame just after passing the judgement line.
        lead = 1.68 * field.seconds
        yield Trace("D", [(float(begin - lead), 16, native), (float(end - lead), 16, native)])


def _evidence(v, coords):
    """Sample the projected line and its neighbors at multiple viewing distances."""
    a, x, z, b, u, h = coords.T
    phase = np.linspace(0.08, 0.92, 24)

    def mix(left, right):
        return (left[:, None] + (right - left)[:, None] * phase).reshape(-1, 1)

    t, center, lift = mix(a, b), mix(x, u), mix(z, h)
    g = v.field
    frames = np.searchsorted(v.times, t) - np.arange(1, 15)
    valid = frames >= 0
    frames = frames.clip(min=0)
    dt = (t - v.times[frames]) / g.seconds
    horizon = g.base / g.slope
    depth = g.judge_y + horizon
    den = (1 + dt - 0.0077 * lift).clip(min=0.44)
    yy = (depth - 49.3 * lift) / den - horizon
    xx = g.cx + g.slope * depth / den * (center - 8)
    px = np.rint((xx - 129.5) / 4).astype("i4")
    py = np.rint((yy - 120) / 3).astype("i4")
    valid &= (px >= 4) & (px < 252) & (py > 1) & (py < 191) & (dt > 0.01) & (dt < 2.55)
    px, py = px.clip(4, 251), py.clip(1, 190)

    def sample(dx):
        return (-v.signal[frames, py, px + dx]).clip(min=0).astype("f")

    def average(data):
        return ((data * valid).sum(1) / np.maximum(2, valid.sum(1))).reshape(len(coords), -1)

    mid = sample(0)
    crest = average(np.maximum(mid, 0.91 * np.maximum(sample(-1), sample(1))))
    border = average((sample(-3) + sample(3)) * 0.5)
    strength = np.clip((crest - 0.30 * border) / 46, 0, 1)
    return np.column_stack(
        (
            np.median(crest, 1),
            np.median(average(mid), 1),
            np.mean(crest > 18, 1),
            np.median(crest - border, 1),
            strength.mean(1),
        )
    )


def ties(views, markers, boxes, runs):
    """Connect measured airborne faces only where magenta ink persists between them."""
    if views is None or not boxes:
        return
    nodes = {(m.time, m.lane + 0.5 * m.width, 4.0) for m in markers if m.air and not m.air.startswith("D")}
    nodes.update((b.time, b.lane + 0.5 * b.width, b.height / 20) for b in boxes)
    pts = sorted(nodes)
    options = []
    for i, (a, x, z) in enumerate(pts):
        for j in range(i + 1, len(pts)):
            b, u, h = pts[j]
            if b - a < 0.068:
                continue
            if b - a > 1.4:
                break
            if abs(u - x) > 3 + (b - a) * 46 or abs(z - h) > 3 + (b - a) * 45:
                continue
            if any(run.time <= a + 0.02 and b <= run.end + 0.02 for run in runs):
                continue
            options.append((a, x, z, b, u, h))

    edges = []
    for i in range(0, len(options), 192):
        batch = options[i : i + 192]
        evidence = _evidence(views, np.asarray(batch))
        for (a, x, z, b, u, h), (light, center, ratio, contrast, strength) in zip(batch, evidence):
            if light < 34 or center < 19 or contrast < 18 or ratio < 0.76 or strength < 0.74:
                continue
            rank = strength + 0.002 * contrast + 0.002 * center - 0.032 * abs(z - h) - 0.18 * (b - a)
            edges.append((rank, (a, x, z), (b, u, h)))
    # Share the timeline at a turn. Prefer successive visible edges to
    # long chords that happen to pass through intermediate face centers.
    outgoing = {}
    incoming = set()
    for _, a, b in sorted(edges, reverse=True):
        if a in outgoing or b in incoming:
            continue
        outgoing[a] = b
        incoming.add(b)
    for first in sorted(outgoing.keys() - incoming):
        chain = [first]
        while chain[-1] in outgoing:
            chain.append(outgoing[chain[-1]])
        yield Trace("0", [(float(t), round(2 * x), round(20 * z)) for t, x, z in chain])


def axial(upper, markers, traces):
    """Long, stationary magenta/yellow ribbons at a common central attachment."""
    if len(upper) < HZ:
        return
    pixels = upper[:, 116:140].astype("i2")
    b, g, r = np.moveaxis(pixels, 2, 0)
    for color, signal in (("0", np.minimum(b, r) - g), ("3", np.minimum(g, r) - b)):
        mid = signal[:, 9:15].mean(1)
        edge = np.minimum(signal[:, :5].mean(1), signal[:, -5:].mean(1))
        lit = (mid > 25) & (mid - edge > 19)
        continuous = cv2.morphologyEx(lit[:, None].astype("u1"), cv2.MORPH_CLOSE, np.ones((60, 1), "u1"))
        for lo, hi in np.flatnonzero(np.diff(np.r_[0, continuous.ravel(), 0])).reshape(-1, 2):
            if hi - lo < HZ // 2 or np.mean(lit[lo:hi]) < 0.75:
                continue
            start, end = lo / HZ, hi / HZ
            caps = [
                m
                for m in markers
                if abs(m.time - start) < min(0.33, 0.13 * (end - start))
                and m.air
                and m.lane * 2 + m.width == 16
            ]
            if not caps:
                continue
            m = min(caps, key=lambda p: abs(p.time - start))
            if color == "3" and (m.air != "S" or np.median(mid[lo:hi]) < 68):
                continue
            if color == "0" and not m.air.startswith("D"):
                continue
            for trace in traces.copy():
                t, x, _ = trace.points[0]
                if (
                    x == 16
                    and trace.color == color
                    and abs(t - start) < 0.2
                    and all(p[1] == x for p in trace.points)
                ):
                    traces.remove(trace)
            traces.append(Trace(color, [(float(m.time), 16, 80), (float(end), 16, 80)]))
