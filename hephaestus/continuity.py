"""Repair long SLIDEs that have been split across unrelated caps."""

from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import contours
from .paths import PathNote, _center
from .profiles import RATE


def _follow(net, marker, reverse):
    step = -1 if reverse else 1
    start = round(marker.time * RATE - 0.375)
    index = start + step * np.arange(1, 16 * RATE)
    index = index[(index >= 0) & (index < len(net))]
    position, velocity, width = _center(marker), 0.0, marker.width
    last = marker.time
    seen, centers, widths, strength = [], [], [], []
    for i in index:
        t = (i + 0.375) / RATE
        dt = (t - last) * step
        if dt > 0.07:
            break
        est = position + velocity * dt
        radius = 0.50 + min(1.6, dt * (54 + 0.5 * abs(velocity)))
        a, b = max(0, int((est - radius) * 8)), min(128, int((est + radius) * 8 + 1))
        if a >= b:
            break
        row = net[i, a:b].astype("f")
        x = (np.arange(a, b) + 0.5) / 8 + (row[:, 7] - 128) / 320
        w = row[:, 6] / 15
        slope = ((255 - row[:, 8]) if reverse else row[:, 8]) - 128
        slope /= 70
        signal = row[:, 0] / 255
        score = (
            signal
            - 0.24 * abs(x - est) / radius
            - 0.045 * abs(w - width).clip(max=5)
            - 0.058 * abs(slope - np.arctan(velocity / 25))
        )
        j = score.argmax()
        if signal[j] < 0.35 or score[j] < 0.18:
            continue
        value = x[j]
        local = np.clip(np.tan(np.clip(slope[j], -1.43, 1.43)) * 25, -130, 130)
        if len(seen) > 3:
            k = max(-6, -len(seen))
            flow = (value - centers[k]) / abs(t - seen[k])
        else:
            flow = (value - position) / dt
        velocity = np.clip(0.32 * velocity + 0.34 * (flow + local), -150, 150)
        width = 0.44 * width + 0.56 * w[j]
        position, last = value, t
        seen.append(t)
        centers.append(value)
        widths.append(width)
        strength.append(signal[j])
    if len(seen) < 20 or abs(seen[-1] - seen[0]) < 0.17:
        return
    return tuple(np.asarray(row[::step]) for row in (seen, centers, widths, strength))


def _matches(markers, net):
    starts = [m for m in markers if m.kind.endswith("slide") and not m.stream and not m.timeline]
    ends = [m for m in markers if m.kind == "s_end" and not m.stream and not m.timeline]
    by = defaultdict(list)
    for reverse, seeds, targets in ((False, starts, ends), (True, ends, starts)):
        if not targets:
            continue
        times = np.array([p.time for p in targets])
        for m in seeds:
            stroke = _follow(net, m, reverse)
            if stroke is None:
                continue
            t, x, width, q = stroke
            if q.mean() < 0.79 or np.max(abs(np.diff(x))) > 1.65:
                continue
            pivot = t[0] if reverse else t[-1]
            ids = np.flatnonzero(abs(times - pivot) <= 0.11)
            if not len(ids):
                continue
            ix = slice(None, 5) if reverse else slice(-5, None)
            slope, base = np.polyfit(t[ix] - pivot, x[ix], 1)
            pos = base + slope * np.clip(times[ids] - pivot, -0.04, 0.04)
            error = (
                abs(np.array([_center(targets[j]) for j in ids]) - pos)
                + 0.25 * abs(np.array([targets[j].width for j in ids]) - np.median(width[ix]))
                + 8 * abs(times[ids] - pivot)
            )
            j = error.argmin()
            p = targets[ids[j]]
            a, b = (p, m) if reverse else (m, p)
            duration = b.time - a.time
            if error[j] > 1 or duration < 0.20 or a.inferred_duration or b.inferred_duration:
                continue
            coverage = len(t) / RATE / duration
            if coverage < 0.86 or abs(x[0] - _center(a)) + abs(x[-1] - _center(b)) > 2.15:
                continue
            by[id(a), id(b)].append((coverage - 0.06 * error[j], a, b, stroke, error[j]))
    for group in by.values():
        _, a, b, data, error = max(group, key=lambda item: item[0])
        both = len(group) == 2
        if both or (error <= 0.60 and data[-1].mean() >= 0.88 and b.time - a.time >= 0.3):
            yield a, b, data, both, error


def _repair(nodes, stroke):
    t, x, width, _ = stroke
    w = gaussian_filter1d(median_filter(width, 7, mode="nearest"), 1.5)
    w = np.clip(np.minimum(w, 2 * np.minimum(x, 16 - x)), 1, 16)
    w = np.where(abs(w - np.rint(w)) < 0.27, np.rint(w), w)
    points = []
    for a, b in pairwise(nodes):
        use = (t > a.time + 0.01) & (t < b.time - 0.01)
        if use.sum() >= 6:
            size, pos, times = w[use], x[use], t[use]
            straight, nominal = contours.project([a, b], times)
            if np.quantile(abs(size - nominal), 0.75) < 0.45:
                size = nominal
            if np.quantile(abs(pos - straight), 0.9) < 0.083:
                pos = straight
            if np.max(abs(size - nominal)) > 0.04 or np.max(abs(pos - straight)) > 0.05:
                points.extend(contours.fit(a, b, times, pos, size))
        points.append(b)
    return PathNote(nodes[0], nodes[0].kind, points)


def stitch(net, markers, paths, orphan):
    """Require unexplained foreground before replacing or adding a whole path."""
    slides = [p for p in paths if p.kind.endswith("slide")]
    present = {(id(p.head), id(p.points[-1])) for p in slides}
    steps = [m for m in markers if m.kind == "s_step" and not m.stream]
    options = []
    for a, b, stroke, both, error in _matches(markers, net):
        if (id(a), id(b)) in present:
            continue
        t, x, w, _ = stroke
        relevant = [
            m for m in steps if a.time < m.time < b.time and abs(_center(m) - np.interp(m.time, t, x)) < 1.2
        ]
        if len(relevant) > 1:
            continue
        proximity = np.full(len(t), 4.0)
        related = []
        for p in slides:
            tail = p.points[-1]
            if tail.time < t[0] - 0.012 or p.head.time > t[-1] + 0.012:
                continue
            keep = (t >= p.head.time - 0.012) & (t <= tail.time + 0.012)
            if not keep.any():
                continue
            cx, cw = contours.project([p.head, *p.points], t[keep])
            distance = (abs(cx - x[keep]) + 0.20 * abs(cw - w[keep])).clip(max=4)
            proximity[keep] = np.minimum(proximity[keep], distance)
            if p.head is a or tail is b:
                related.append((p, distance.mean(), keep.mean()))
        missing = np.mean(proximity > 0.64)
        if missing < (0.09 if both else 0.19):
            continue
        score = missing * (b.time - a.time) + 0.1 * len(t) / RATE / (b.time - a.time) - 0.08 * error
        if not both and score < 0.50:
            continue
        joints = [
            m
            for m in relevant
            if a.time + 0.005 < m.time < b.time - 0.005
            and abs(_center(m) - np.interp(m.time, t, x)) < 0.54
            and abs(m.width - np.interp(m.time, t, w)) < 1.2
        ]
        options.append((score + 0.25 * both, [a, *joints, b], stroke, both, missing, related))

    used = set()
    discarded = set()
    inserted = []
    for _, chain, stroke, both, missing, related in sorted(options, key=lambda p: -p[0]):
        a, b = chain[0], chain[-1]
        if (id(a) in used or id(b) in used) and not any(
            p.head is a and abs(p.points[-1].time - b.time) < 0.01 for p in inserted
        ):
            continue
        remove = []
        if not both and any(err < 0.44 and fraction > 0.64 for p, err, fraction in related):
            continue
        for p, err, fraction in related:
            tail = p.points[-1]
            if p.head.stream or p.head.air_curve or ((tail.air or tail.air_curve) and tail is not b):
                continue
            if p.head is a and a.branch_confidence > 0.4 and fraction > 0.84:
                continue
            if tail is b and fraction > 0.8 and p.head is not a:
                continue
            if any(n.kind == "s_step" and n not in chain for n in p.points):
                continue
            if err > 0.65 or fraction < 0.44:
                remove.append(p)
        if not remove and related and not both and missing < 0.6:
            continue
        discarded.update(map(id, remove))
        discarded.update(id(p) for p in paths if p.head is a and not p.points)
        inserted.append(_repair(chain, stroke))
        used.update(map(id, chain))
    if inserted:
        old = [p for p in paths if id(p) in discarded]
        paths[:] = [p for p in paths if id(p) not in discarded] + inserted
        paths.sort(key=lambda p: (p.head.time, p.head.lane))
        occupied = {id(m) for p in paths for m in (p.head, *p.points)}
        orphan[:] = [m for m in orphan if id(m) not in occupied]
        dropped = {id(m) for p in old for m in (p.head, *p.points)} - occupied
        orphan.extend(m for m in markers if id(m) in dropped)
