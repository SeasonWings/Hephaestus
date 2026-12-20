"""Resolve redundant connections in left/right symmetric SLIDE groups."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import contours, counter
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _radial(image):
    mid = 8 * COL
    half = (image[:, mid:] + image[:, mid - 1 :: -1]) * 0.5
    return (half + half[::-1]) * 0.5


def _fold(frame, width):
    if len(frame) < 64:
        return
    score, raw = contours.signal(frame, False)
    crest = _radial(score)
    value = _radial(raw)
    phase = np.linspace(0.04, 0.94, 74)
    # Locate bright radial crossings, then refine their depth from both directions.
    radii = np.arange(8 - width / 2, 0, -width)
    span = np.arange(0.035, 0.548, 0.0015)
    ids = np.rint((len(frame) - 1) * span[:, None] * phase).astype(int)
    target = (np.arange(8 * COL) + 0.5) / COL
    trains = []
    for radius in radii:
        x = np.rint(radius * (1 - phase) * COL - 0.5).astype(int)
        response = crest[ids, x].mean(1)
        if response.max() < 0.57:
            break
        eta = span[response.argmax()]
        first = np.arange(len(frame)) < len(frame) * eta * 0.94
        progress = (np.flatnonzero(first) + 0.5) / len(frame)
        r = radius * (1 - progress / eta)
        weight = np.maximum(0, value[first] - 150) * (abs(target - r[:, None]) < 0.31)
        ok = (weight.sum(1) > 40) & (progress > 0.37 * eta)
        if ok.mean() < 0.27:
            break
        observed = (weight[ok] @ target) / weight[ok].sum(1)
        arrival = float(np.median(progress[ok] / np.maximum(0.02, 1 - observed / radius)))
        if not 0.03 < arrival < 0.508 or abs(eta - arrival) > 0.035:
            break
        trains.append([(0.5 if abs(arrival - 0.5) < 0.008 else arrival, 0)])
    if len(trains) == len(radii):
        return trains
    if len(radii) == 2:
        return _curved(frame, width, radii, target, crest, value)


def _curved(frame, width, radii, target, crest, value):
    # Broad curving outer beams and one inner arm can hide one another near the center.
    # Outer radius from silhouette, inner from the paired cyan centerline.
    blue, _, red = np.moveaxis(frame.astype("f"), 2, 0)
    band = _radial(np.minimum(blue, blue - red + 36))
    edge = np.where(band > 67, target, 0).max(1) - width / 2 + 0.1
    t0 = (np.arange(len(edge)) + 0.5) / len(edge)
    sample = (t0 > 0.07) & (t0 < 0.49)
    branch = np.maximum(0, median_filter(edge, 5))
    if np.ptp(branch[sample]) < 2 or np.max(branch[(t0 > 0.43) & (t0 < 0.5)]) >= 0.14:
        return
    # Fit a continuous inward-moving silhouette at integer crossings.
    times = t0[sample]
    z = branch[sample]
    if np.mean(abs(gaussian_filter1d(z, 1.5) - z)) > 0.17:
        return
    r0, r1 = radii
    r = np.arange(r0 - 1, 0.5, -1)
    curve = np.interp(r, np.minimum(r0, np.r_[np.maximum.accumulate(z[::-1]), r0]), np.r_[times[::-1], 0])
    # Near the gold start, use visible center ridges.
    for i, dist in enumerate(r):
        trace = value[:, round(dist * COL) - 1 : round(dist * COL) + 1].mean(1)
        pick = np.flatnonzero((abs(t0 - curve[i]) < 0.045) & (t0 < 0.4) & (t0 > 0.015))
        if len(pick) and max(trace[pick]) > 142 and dist != r0 - 1 and curve[i] < 0.19:
            curve[i] = t0[pick[trace[pick].argmax()]]
    settled = times[np.flatnonzero(z < 0.14)[0]]
    if np.any(np.diff(np.r_[0, curve, settled]) < 0.008):
        return
    outer = [*zip(curve, r, strict=True), (settled, 0)]
    # Find the inner arm's curvature independently.
    trial = np.arange(0.13, 0.40, 0.002)[:, None]
    z0 = r1 * np.maximum(0, 1 - t0[sample] / trial) ** 1.65
    xx = np.rint(z0 * COL - 0.5).astype(int)
    support = crest[sample][np.arange(len(times)), xx.clip(0)]
    valid = (z0 > 0.28) & (z0 < z[None] - 0.56)
    strength = np.sum(support * valid, 1) / np.maximum(1, valid.sum(1))
    score = strength + 0.4 * valid.mean(1)
    i = score.argmax()
    end = trial[i, 0]
    if strength[i] < 0.33 or valid[i].sum() < 4 or end > outer[-1][0] - 0.025:
        return
    inner = [(end * (1 - (r / r1) ** (1 / 1.65)), r) for r in range(int(r1) - 1, -1, -1)]
    return [outer, inner]


def _tiled(frame, heads, tails, t, u, width):
    paths = _fold(frame, width)
    if not paths or any(a[-1][0] <= b[-1][0] for a, b in pairwise(paths)):
        return
    # Preserve a visible V. On the central plateau, simultaneous beams
    # are visually indistinguishable. Release in arrival order per side.
    order = list(range(len(paths)))
    keep = int(paths[0][-1][0] == 0.5)
    order[keep:] = reversed(order[keep:])
    out = []
    for sign in (-1, 1):
        lanes = sorted(heads, reverse=sign > 0)
        for src, dst in enumerate(order):
            head = heads[lanes[src]]
            owner = tails[lanes[dst]]
            mid = list(paths[src])
            for time, r in reversed(paths[dst]):
                if time < 0.5:
                    mid.append((1 - time, r))
            controls = [
                Marker(t + (u - t) * float(a), round(8 + sign * r - width * 0.5), width, "control", 0)
                for a, r in mid
            ]
            out.append(replace(owner, head=head, kind=head.kind, points=controls + [owner.points[-1]]))
    return out


def _separate(group, heads, tails, width):
    # Curves that never fully coincide keep their order. A strong split
    # at the central head can hide one half of a mirrored inner curve.
    starts = sorted(x for x, m in heads.items() for _ in range(1 + int(m.branch_confidence > 0.85)))
    ends = sorted(tails)
    if any(x + y + width != 16 for seq in (starts, ends) for x, y in zip(seq, seq[::-1])):
        return
    if len(starts) > 2:
        if len(starts) != 4 or len(heads) != 3:
            return
        for p in tails.values():
            b = p.points[-1]
            if (
                b.air != "H"
                or not p.air_path
                or any((q.lane, q.width) != (b.lane, width) for q in p.air_path)
            ):
                return
    direct = {(p.head.lane, p.points[-1].lane): p for p in group if p.points[-1].width == width}
    out = []
    for x, y in zip(starts, ends, strict=True):
        p = direct.get((x, y))
        reflect = p is None
        if reflect:
            p = direct.get((16 - width - x, 16 - width - y))
        if p is None:
            return
        if len(starts) == 2 and (reflect or any(m.width != width for m in p.points)):
            return
        mid = [
            replace(m, width=width, lane=16 - width - m.lane if reflect else m.lane)
            for m in p.points[:-1]
        ]
        if any(m.lane < 0 or m.lane + width > 16 for m in mid):
            return
        owner = tails[y]
        out.append(replace(owner, head=heads[x], kind=heads[x].kind, points=mid + [owner.points[-1]]))
    return out


def resolve(strip, group, times, hits):
    t = group[0].head.time
    u = group[0].points[-1].time
    width = group[0].head.width
    if width % 2 or any(
        p.head.width != width
        or p.head.confidence < 0.45
        or p.head.timeline
        or p.head.recovered_controls is not None
        or p.points[-1].inferred_duration
        or p.head.inferred_duration
        for p in group
    ):
        return
    heads = {p.head.lane: p.head for p in group}
    if any(
        m.branch_confidence > 0.2 and (m.branch_confidence <= 0.85 or _center(m) != 8)
        for m in heads.values()
    ):
        return
    n = len(heads) + sum(m.branch_confidence > 0.85 for m in heads.values())
    if n < 2 or n % 2 or n >= len(group):
        return
    tails = {}
    for p in group:
        b = p.points[-1]
        if b.width == width and b.confidence > 0.36:
            tails.setdefault(b.lane, p)
    if len(tails) != n:
        return
    # A dim, shifted copy of a lip is expendable only when its AIR
    # attachment is already accounted for by the stronger candidate.
    for p in group:
        b = p.points[-1]
        q = min(tails.values(), key=lambda a: abs(_center(a.points[-1]) - _center(b)))
        good = q.points[-1]
        if abs(_center(b) - _center(good)) > 0.51 or abs(b.width - width) > 1:
            return
        if b.width != width and (b.confidence + 0.04 >= good.confidence or b.air_curve or b.height_edits):
            return
        if p.air_path:
            a = p.air_path[-1]
            if (
                not q.air_path
                or abs(q.air_path[-1].time - a.time) > 0.016
                or replace(a, time=q.air_path[-1].time) != q.air_path[-1]
            ):
                return
            if any(not c.control and c not in q.air_path for c in p.air_path[:-1]):
                return
    i, j = np.searchsorted(times, [t + 0.044, u + 0.055])
    pulses = np.diff(hits[max(0, i - 1) : j])
    if not np.any(pulses == n) and counter.layers(times, hits, t, u) != n:
        return
    if n >= 4 and sorted(heads) == sorted(tails) == list(range(0, 16, width)) and n * width == 16:
        return _tiled(strip[round(t * HZ) : round(u * HZ)], heads, tails, t, u, width)
    return _separate(group, heads, tails, width)
