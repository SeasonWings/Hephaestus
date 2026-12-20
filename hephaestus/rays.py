"""Lift short colored decorations anchored to an AIR-CRUSH row."""

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .decoration import Trace, _color
from .media import picture
from .projection import HZ


def _section(g, t, frames):
    # Rectify a vertical cross section. A ray from a floor cap to a raised
    # action remains sharp, even when a moving AIR arrow passes behind it.
    v = g.base / g.slope
    d = g.judge_y + v
    lanes = (np.arange(640, dtype="f") + 0.5) / 40 - 8
    z = 10 - (np.arange(400, dtype="f") + 0.5)[:, None] / 40
    total = np.zeros((400, 640, 3), "f")
    count = np.zeros((400, 640), "f")
    for s, im in frames:
        if s > t + 0.017:
            break
        den = 1 + (t - s) / g.seconds - 0.0077 * z
        y = (d - 49.3 * z) / den - v
        x = g.cx + g.slope * d * lanes / den
        y = np.broadcast_to(y, x.shape)
        vis = (y > 120) & (y < 658) & (x > 10) & (x < 1270) & ~((x < 392) & (y < 335))
        value = cv2.remap(im, x, np.ascontiguousarray(y), cv2.INTER_LINEAR)
        total += np.where(vis[:, :, None], value, 0)
        count += vis
    return np.uint8(total / np.maximum(1, count[:, :, None]))


def _stroke(im, a, b, z):
    u = np.linspace(0.12, 0.89, round(z * 8))
    x = (a + (b - a) * u) * 40
    y = 400 - z * u * 40
    xx = (x[:, None] + np.arange(-11, 12)).astype(int).clip(0, 639)
    raw = im[y.astype(int)[:, None], xx].astype("f")
    left, right = raw[:, :4].mean(1), raw[:, -4:].mean(1)
    center = raw[:, 7:16]
    diff = center - ((left + right) * 0.5)[:, None]
    merit = np.minimum(np.ptp(diff, axis=2), (center - np.maximum(left, right)[:, None]).max(2) * 1.4)
    ix = np.arange(len(u)), np.argmax(merit, axis=1)
    strength = np.clip((merit[ix] - 10) / 50, 0, 1)
    # Hue of the light added to the underlying surface.
    delta = np.clip(diff[ix], 0, 255).astype("u1")
    hue = cv2.cvtColor(delta[:, None], cv2.COLOR_BGR2HSV)[:, 0, 0]
    color = np.dot(np.exp(1j * hue * np.pi / 90), strength)
    return abs(color) / len(u), float(np.angle(color) * 90 / np.pi) % 180


def _extension(g, frames, t0, x0, z0, hue):
    # At each screen row, intersect a possible 3D line with the camera ray.
    # Require many independent rows and observations *after* the root passed.
    v = g.base / g.slope
    d = g.judge_y + v
    ys = np.arange(138, 645, 26)
    y = ys.astype("f") + v
    X, Z, T = np.meshgrid(
        np.arange(max(0.5, x0 - 5), min(15.5, x0 + 5) + 0.01, 0.5),
        # Above this depth the player clips a rapidly expanding surface at
        # the near plane. Only fit the portion still resolved by the camera.
        np.arange(z0 + 2, 12.6, 0.5),
        np.arange(0.01, 0.421, 0.01),
        indexing="ij",
    )
    X, Z, T = (a.reshape(-1, 1).astype("f") for a in (X, Z, T))
    dz = Z - z0
    slopes = (X - x0) / dz
    rates = T / dz / g.seconds - 0.0077
    planes = []
    for stamp, img in frames:
        if stamp < t0 + 0.025:
            continue
        h, s, b = cv2.split(cv2.cvtColor(img[ys], cv2.COLOR_BGR2HSV))
        delta = abs((h.astype("f") - hue + 90) % 180 - 90)
        energy = (
            np.clip((b.astype("f") - 70) / 120, 0, 1)
            * np.clip((s.astype("f") - 58) / 105, 0, 1)
            * np.clip((34 - delta) / 12, 0, 1)
        )
        planes.append((stamp, h, cv2.GaussianBlur(energy, (9, 1), 2)))
    if sum((e.max(axis=1) > 0.6).sum() for _, _, e in planes) < 38:
        return
    gains = np.zeros(len(X))
    observed = np.zeros(len(X), dtype=complex)
    for stamp, h, energy in planes:
        d0 = 1 + (t0 - stamp) / g.seconds - 0.0077 * z0
        rise = (d - 49.3 * z0 - y * d0) / (49.3 + y * rates)
        den = d0 + rates * rise
        x = g.cx + g.slope * d * (x0 - 8 + slopes * rise) / np.maximum(0.03, den)
        ok = (
            (rise < dz)
            & (rise >= 0.15)
            & (den > 0.06)
            & (x > 45)
            & (x < 1235)
            & ~((x < 392) & (ys < 335))
        )
        ix = np.arange(len(ys)), np.rint(x).astype(int).clip(0, 1279)
        e = energy[ix]
        gains += np.sum((e - 0.5) * ok, axis=1)
        observed += np.sum(np.exp(1j * h * np.pi / 90)[ix] * e * ok, axis=1)
    j = gains.argmax()
    if gains[j] >= 16:
        hue = float(np.angle(observed[j]) * 90 / np.pi) % 180
        return (t0 + float(T[j, 0]), round(float(X[j, 0]) * 2), round(float(Z[j, 0]) * 20)), _color(
            hue, 255, 255
        )


def _rays(g, t, frames, roots, boxes):
    im = _section(g, t, frames)
    for box in boxes:
        z = box.height / 20
        center = box.lane + box.width / 2
        # A single default pink stroke often connects the two centers.
        # Multi-color fans share an origin and fan out in half-lane steps.
        options = []
        for a in roots:
            if abs(a - center) > 7:
                continue
            row = []
            for ix in range(box.lane * 2 + 1, (box.lane + box.width) * 2):
                score, hue = _stroke(im, a, ix / 2, z)
                if score > 0.31:
                    row.append((score, hue, ix))
            if row:
                options.append((sum(q[0] for q in row), a, row))
        if not options:
            continue
        _, a, row = max(options)
        fan = len(row) >= 2 and max(q[0] for q in row) > 0.49
        rising = fan and len({_color(h, 255, 255) for _, h, _ in row}) >= 2
        for score, hue, ix in row:
            if not fan and not (score > 0.43 and 151 < hue < 170 and ix == center * 2):
                continue
            color = "Y" if 151 < hue < 170 else _color(hue, 255, 255)
            pts = [(t - 0.0035, round(2 * a), 0), (t, ix, box.height)]
            if rising:
                tip = _extension(g, frames, t, ix / 2, z, hue)
                if tip:
                    end, color = tip
                    pts.append(end)
            yield Trace(color, pts)


def detect(path, source, g, markers, boxes):
    # Decode only short windows with both a raised cap and a ground origin.
    groups = {}
    for box in boxes:
        if 60 <= box.height <= 180 and box.time > 0.004:
            groups.setdefault(box.time, []).append(box)
    if not groups:
        return
    with av.open(str(path)) as stream:
        stream.streams.video[0].cctx.thread_count = 4
        buffer = []
        decoder = None
        for t, row in sorted(groups.items()):
            roots = {m.lane + m.width / 2 for m in markers if abs(m.time - t) < 0.006}
            if not roots:
                continue
            # Several stacked rows can be just a few milliseconds apart.
            # Keep the shared exposure window instead of decoding each GOP again.
            buffer = [pair for pair in buffer if pair[0] >= t - 0.4]
            if decoder is None or not buffer:
                stream.seek(round((source.origin + max(0, t - 0.45)) * av.time_base))
                decoder = stream.decode(video=0)
            if not buffer or buffer[-1][0] <= t + 0.5:
                for frame in decoder:
                    stamp = frame.time - source.origin
                    if stamp >= t - 0.4 and (not buffer or stamp - buffer[-1][0] >= 0.0295):
                        buffer.append((stamp, picture(frame)))
                        if stamp > t + 0.5:
                            break
            frames = [pair for pair in buffer if pair[0] <= t + 0.5]
            if len(frames) >= 4:
                yield from _rays(g, t, frames, roots, row)


def _stripes(hi, m, end, g):
    cx = m.lane + m.width / 2
    if not 1.5 <= cx <= 14.5 or abs(cx - 8) < 1.5 or not 0.14 < end.time - m.time < 3:
        return
    rows = np.arange(round(m.time * HZ) + 10, min(len(hi), round(end.time * HZ) - 12), 3)
    if len(rows) < 10:
        return
    hsv = cv2.cvtColor(hi[rows], cv2.COLOR_BGR2HSV)
    # Estimate height at fixed lane using the homography of the elevated plane
    levels = np.arange(0, 8.1, 0.125)
    d = g.judge_y + g.base / g.slope
    K = (d - 49.3 * levels) / (0.75 * d - 8 * 1.7)
    spans = 8 + (cx - 8 + np.arange(-0.5, 0.51, 0.5)[:, None]) / K
    ix = (spans * 16).astype(int)
    if not np.any((ix[0] >= 0) & (ix[-1] < 256)):
        return
    H, S, V = (x.astype("f") for x in cv2.split(hsv))
    hues = np.array([[103, 137, 103], [22, 1, 22]], float)
    # chromatic evidence
    scores = []
    for colors in hues:
        accum = []
        for x, col in zip(ix, colors):
            dist = abs((H - col + 90) % 180 - 90)
            sat = (
                np.clip((S - 65) / 90, 0, 1)
                * np.clip((V - 52) / 75, 0, 1)
                * np.clip((17 - dist) / 10, 0, 1)
            )
            accum.append(cv2.dilate(sat, np.ones((1, 3), "u1"))[:, x.clip(0, 255)])
        sc = np.mean(accum, axis=0) * 0.5 + np.minimum.reduce(accum) * 0.5
        sc[:, (ix[0] < 0) | (ix[-1] >= 256)] = 0
        scores.append(sc)
    idx = int(np.argmax([np.mean(p.max(1)) for p in scores]))
    q = scores[idx]
    score = q.max(1)
    if score.mean() < 0.6 or np.mean(score > 0.44) < 0.8:
        return
    weights = q**5 + 0.00003
    z = weights @ levels / weights.sum(1)
    z = gaussian_filter1d(z, 2.1)
    prob = score > 0.46
    z = np.interp(rows, rows[prob], z[prob])
    kval = (d - 49.3 * z) / (0.75 * d - 8 * 1.7)
    t = rows / HZ + g.seconds * ((kval - 1) * 1.7 + 0.0077 * z)

    # The outside strokes have the same hue, with a contrasting core. Only
    # commit a height if the entire measured triple has support.
    valid = (t > m.time + 0.014) & (t < end.time - 0.013)
    if valid.sum() < 8:
        return
    line = np.column_stack(((t[valid] - m.time) * 12, z[valid])).astype("f")
    knots = cv2.approxPolyDP(line, 0.13, False).reshape(-1, 2)
    curve = []
    for time, level in knots:
        dt = float(time) / 12
        if curve and dt <= curve[-1][0] + 0.009:
            continue
        curve.append((dt, m.lane, m.width, round(float(level) * 20), True))
    curve.append((float(end.time - m.time), m.lane, m.width, 80, False))
    m.air_height = 80
    m.air_curve = tuple(curve)
    return "7A7" if idx == 0 else "212"


def raised(hi, markers, bars, field):
    """Resolve blue/violet and amber/red triples wrapped around a green rail."""
    for m in markers:
        if m.air != "S" or m.air_height not in (80, None) or m.air_curve:
            continue
        match = [
            b
            for b in bars
            if 0.14 < b.time - m.time < 3
            and b.lane == m.lane
            and b.width == m.width
            and b.confidence > 0.72
            and abs(b.level - 5) < 0.2
        ]
        if not match:
            continue
        colors = _stripes(hi, m, min(match, key=lambda q: q.time), field)
        if colors is None:
            continue
        for i, color in enumerate(colors):
            col = 2 * m.lane + m.width + i - 1
            points = [(m.time, col, 80)] + [(m.time + dt, col, z) for dt, _, _, z, _ in m.air_curve]
            yield Trace(color, points)
