"""Refit visible SLIDE centerlines and widths without changing the judged step times."""

from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.special import expit

from . import counter, vision
from .decoration import ground_plane
from .edges import Marker
from .paths import _center, _routes
from .projection import COL, HZ


def features(strip):
    ground = ground_plane(strip)
    # Use complete four-row cells only. Avoid resizing a partial exposure
    # across the full song, which causes a time-dependent sub-frame drift.
    n = len(strip) // 4
    return cv2.resize(ground[:, : n * 2], (n, 128), interpolation=cv2.INTER_AREA)


def observe(strip):
    if len(strip) < 4:
        return np.empty((0, 128, 3), np.uint8)
    x = features(strip)
    model = vision._session("ribbon")
    out = np.zeros((x.shape[1], 128, 3), np.uint8)
    for i in range(0, len(out), 1024):
        a = max(0, i - 64)
        b = min(len(out), i + 1088)
        batch = x[:, a:b].transpose(2, 0, 1)[None].astype("f") / 128
        batch = np.pad(batch, ((0, 0), (0, 0), (0, 0), (0, -(b - a) % 8)), mode="edge")
        pred = model.run(None, {"track": batch})[0][0]
        z = pred.transpose(2, 1, 0)[i - a : min(i + 1024, len(out)) - a]
        o = out[i : i + len(z)]
        o[:, :, :2] = np.rint(255 * expit(z[:, :, :2]))
        o[:, :, 2] = np.rint(np.clip(z[:, :, 2] * 30 + 52.5, 0, 255))
    return out


def _interpolate(knots, t):
    times = [p.time for p in knots]
    return np.interp(t, times, [_center(p) for p in knots]), np.interp(t, times, [p.width for p in knots])


def _controls(t, x, w, constant, *, extended=False, optical=False, height=None):
    n = len(t)
    wi = np.rint(w).clip(1, 16)
    lane = np.rint(x - wi / 2)
    lane = lane.clip(-16, 32 - wi) if extended else lane.clip(0, 16 - wi)
    # Estimate the band and both edges. A center error is more conspicuous than a
    # slight change in width.
    centers = lane + 0.5 * wi
    ids = np.arange(1, n - 1)
    if n > 96:
        near = abs(x - centers) + 0.35 * abs(w - wi)
        extrema = (near[1:-1] <= near[:-2]) & (near[1:-1] < near[2:])
        change = (wi[1:-1] != wi[:-2]) | (centers[1:-1] != centers[:-2])
        ids = ids[extrema | change | (np.arange(1, n - 1) % 12 == 0)]
        if len(ids) > 280:
            ids = ids[:: int(np.ceil(len(ids) / 280))]
    ids = np.r_[0, ids, n - 1]
    # Pairwise error of all linear spans from prefix sums.
    ii, jj = np.triu_indices(len(ids), 1)
    u = ids[ii]
    v = ids[jj]

    def totalvalues(q):
        s = np.r_[0.0, np.cumsum(q)]
        return s[v + 1] - s[u]

    tx = t - t[0]
    st = totalvalues(tx)
    st2 = totalvalues(tx * tx)

    def cost(q, a):
        slope = (a[v] - a[u]) / (tx[v] - tx[u])
        c = a[u] - slope * tx[u]
        return (
            totalvalues(q * q)
            + slope**2 * st2
            + c**2 * (v - u + 1)
            + 2 * c * slope * st
            - 2 * slope * totalvalues(q * tx)
            - 2 * c * totalvalues(q)
        )

    costs = cost(x, centers) + 0.22 * cost(w, wi)
    if height is not None:
        costs += 0.22 * cost(height, height)
    penalty = (0.042 if constant else 0.085) if optical else (0.37 if constant else 0.56)
    costs += penalty
    costs[(t[v] - t[u]) < (0.004 if optical else 0.013)] = 1e6
    matrix = np.full((len(ids), len(ids)), 1e9)
    matrix[jj, ii] = costs
    path = np.zeros(len(ids), int)
    best = np.zeros(len(ids))
    for i in range(1, len(ids)):
        prev = matrix[i, :i] + best[:i]
        path[i] = prev.argmin()
        best[i] = prev[path[i]]
    keep = []
    i = path[-1]
    while i:
        k = ids[i]
        keep.append(Marker(float(t[k]), int(lane[k]), int(wi[k]), "control", 0.0))
        i = path[i]
    return keep[::-1]


def _fit(r, old):
    a, b = old[0], old[-1]
    duration = b.time - a.time
    if duration < 0.07:
        return old
    first = int(np.ceil((a.time + 0.01) * 150 - 0.375))
    stop = int(np.ceil((b.time - 0.01) * 150 - 0.375))
    if stop - first < 6 or first < 0 or stop > len(r):
        return old
    t = (np.arange(first, stop) + 0.375) / 150
    tx, tw = _interpolate(old, t)
    sample = r[first:stop]
    pos = (np.arange(128) + 0.5) / 8
    diff = abs(pos[None, :] - tx[:, None])
    signal = sample[:, :, 0].astype("f") / 255
    dist = np.minimum(5, diff)
    best = (signal - 0.23 * dist).argmax(1)
    rr = np.arange(len(t))
    qual = signal[rr, best]
    ok = (qual > 0.23) & (diff[rr, best] < 1.82)
    if np.mean(ok) < 0.50:
        return old
    ix = (best[:, None] + np.arange(-2, 3)).clip(0, 127)
    weight = signal[rr[:, None], ix] ** 2
    center = (weight * pos[ix]).sum(1) / np.maximum(1e-6, weight.sum(1))
    # Refine the span from both edges when visible. The regression head covers
    # the intervals where a separate ribbon overlaps this one.
    body = sample[:, :, 1] > 120
    left = 8 * center - np.where(~body & (pos < center[:, None]), np.arange(128) + 1, 0).max(1)
    right = np.where(~body & (pos > center[:, None]), np.arange(128), 128).min(1) - 8 * center
    wn = sample[rr, best, 2] / 15
    edge = (left + right) / 8
    reliable = (np.minimum(left, right) > 1.5) & (abs(left - right) < 5) & (abs(edge - wn) < 1.9)
    est = np.where(reliable, edge, wn)
    section = np.r_[a.time, t[ok], b.time]
    x = np.interp(t, section, np.r_[_center(a), center[ok], _center(b)])
    w = np.interp(t, section, np.r_[a.width, est[ok], b.width])
    # Under a broad lit surface or a crossing, the detected body can be
    # the union of several keys. Keep a consistent measured width in that case.
    steady = all(m.width == a.width for m in old)
    merged = np.median(edge[ok]) > a.width + 2 and np.mean(reliable[ok]) < 0.53
    constant = a.width == b.width and (
        np.mean(np.abs(w[ok] - a.width) < 0.77) > 0.63 or (steady and merged)
    )
    if constant:
        w[:] = a.width
    else:
        w = gaussian_filter1d(
            median_filter(w, size=min(11, len(t) // 3), mode="nearest"), 1.3, mode="nearest"
        )
        linear = a.width + (b.width - a.width) * (t - a.time) / duration
        if np.quantile(abs(w - linear), 0.8) < 0.49:
            w = linear
        else:
            w = np.where(abs(w - w.round()) < 0.17, w.round(), w)
        w = np.minimum(w, np.minimum(x, 16 - x) * 2).clip(1, 16)
    x = gaussian_filter1d(x, 0.58)
    x = x.clip(w / 2, 16 - w / 2)
    if np.max(abs(x - tx)) < 0.22 and np.max(abs(w - tw)) < 0.52:
        return old
    proposed = (
        [a]
        + _controls(
            np.r_[a.time, t, b.time],
            np.r_[_center(a), x, _center(b)],
            np.r_[a.width, w, b.width],
            constant,
        )
        + [b]
    )
    nx, nw = _interpolate(proposed, t)
    before = np.mean((abs(tx - x) + 0.5 * abs(w - tw)).clip(max=2))
    after = np.mean((abs(nx - x) + 0.5 * abs(nw - w)).clip(max=2))
    if after + 0.05 >= before or after > before * 0.82:
        return old
    return proposed


def straighten(strip, ps):
    """Require a whole family of measured parallel or converging ridges.
    The visible envelope of several narrow ribbons must not widen each one.
    """
    groups = defaultdict(list)
    for p in ps:
        if (
            p.kind.endswith("slide")
            and not p.no_line
            and not p.head.stream
            and all(a.kind == "control" for a in p.points[:-1])
        ):
            a = p.head
            b = p.points[-1]
            if a.width == b.width and 0.075 <= b.time - a.time < 1.5:
                groups[a.time, b.time, a.width].append(p)
    for (a, b, w), group in groups.items():
        if len(group) < 3:
            continue
        x = np.array([p.head.lane for p in group])
        y = np.array([p.points[-1].lane for p in group])
        if max(len(set(x)), len(set(y))) < 3:
            continue
        if min(len(set(x)), len(set(y)), len(set(y - x))) > 1:
            continue
        frac = np.linspace(0.08, 0.92, 37)
        t = np.rint((a + (b - a) * frac) * HZ).astype(int)
        left, green, red = cv2.split(strip[t.clip(0, len(strip) - 1)].astype("f"))
        ink = np.minimum(left, green) - red
        col = (x[:, None] + w / 2 + (y - x)[:, None] * frac) * 16
        ix = np.rint(col - 0.5).astype(int)
        mark = cv2.dilate(ink, np.ones((1, 11), "u1"))[np.arange(len(t)), ix]
        bright = mark > 69
        if bright.mean() < 0.72 or bright.mean(1).min() < 0.52:
            continue
        for p in group:
            p.points = p.points[-1:]


def refine(notes, field):
    for p in notes:
        if (
            not p.kind.endswith("slide")
            or p.no_line
            or p.head.straight_fan
            or p.head.recovered_controls is not None
        ):
            continue
        seg = [p.head]
        out = []
        for m in p.points:
            seg.append(m)
            if m.kind == "control":
                continue
            ch = _fit(field, seg)
            out += ch[1:]
            seg = [m]
        p.points = out


def _symmetric_tail(p, response, views, notes):
    # A long pair may be indistinguishable until its final loop. Require a
    # measurable split, a return to the same end, and a double HUD rhythm
    # during a passage without another note to explain the second hit.
    end = p.points[-1]
    last = end.time
    if end.kind != "s_end" or last - p.head.time < 1.2 or p.head.stream or p.no_line:
        return None
    if any(m.kind != "control" for m in p.points[:-1]):
        return None
    mid = _center(end)
    joins = [
        i
        for i, m in enumerate(p.points[:-1])
        if abs(_center(m) - mid) < 0.01 and 0.22 < last - m.time < 1.6
    ]
    if not joins:
        return None
    index = joins[-1]
    split = p.points[index]
    if any(
        abs(m.width - end.width) > 1 or not 0 <= 2 * mid - m.lane - m.width <= 16 - m.width
        for m in p.points[index:]
    ):
        return None
    samples = np.arange(split.time + 0.025, last - 0.018, 1 / 150)
    x, _ = _interpolate([split, *p.points[index + 1 :]], samples)
    distinct = abs(x - mid) > 0.72
    if distinct.sum() < 22 or max(abs(x - mid)) < 1.55:
        return None
    ref = np.rint(samples[distinct] * 150 - 0.375).astype(int)
    ridge = cv2.dilate(response[ref.clip(0, len(response) - 1), :, 0], np.ones((1, 7), np.uint8))
    for center in (x[distinct], 2 * mid - x[distinct]):
        col = (8 * center).astype(int).clip(0, 127)
        if (ridge[np.arange(len(col)), col] > 120).mean() < 0.80:
            return None
    lo = max(p.head.time + 0.17, split.time - 1.15)
    for other in notes:
        if other is p:
            continue
        stop = other.air_path[-1] if other.air_path else other.points[-1] if other.points else other.head
        if stop.time >= lo and other.head.time < last - 0.04:
            return None
    hits = counter.sequence(views)
    if hits is None:
        return None
    delta = np.diff(hits[(views.times >= lo) & (views.times < last - 0.045)])
    jumps = delta[delta > 0.3]
    if len(jumps) < 5 or np.mean(abs(jumps - 2) < 0.15) < 0.8:
        return None
    alternate = [replace(m, lane=int(2 * mid - m.lane - m.width)) for m in p.points[index + 1 : -1]]
    tail = replace(end, air="", air_confidence=0.0, air_height=None, air_curve=(), height_edits={})
    return replace(p, points=[*p.points[: index + 1], *alternate, tail], air_path=[], shared_steps=True)


def restore_loops(notes, response, views):
    additions = []
    for p in notes:
        if not p.kind.endswith("slide"):
            continue
        twin = _symmetric_tail(p, response, views, notes)
        if twin is not None:
            p.shared_steps = True
            additions.append(twin)
    if additions:
        notes.extend(additions)
        notes.sort(key=lambda p: (p.head.time, p.head.lane))


def _ridge_response(band):
    b, g, r = cv2.split(band.astype("f"))
    color = np.minimum(b, g) - r
    return (color - cv2.blur(color, (15, 1))).clip(0, 180)


def _expanding_pair(strip, p):
    """Fit two ribbons whose inner edges stay at the original cap.

    The projected center separation measures how much each ribbon widens,
    even when its outer edge has already left the sixteen playable lanes.
    """
    m = p.head
    end = p.points[-1]
    dur = end.time - m.time
    if (
        m.lane != end.lane
        or m.width != end.width
        or m.width > 10
        or not 0.22 < dur < 3.6
        or any(q.kind != "control" for q in p.points[:-1])
        or m.branch_confidence < 0.38
    ):
        return
    a, b = round(m.time * HZ), round(end.time * HZ)
    mid = round(_center(m) * COL)
    cells = strip[a + 6 : b - 6 : 3]
    if len(cells) < 30:
        return
    r = _ridge_response(cells)
    dx = np.arange(1, round((16 - m.width) * COL / 2) + 1)
    left, right = mid - dx, mid + dx - 1
    bright = cv2.dilate(r, np.ones((1, 3), "u1"))
    l = bright[:, left.clip(0, 255)]
    u = bright[:, right.clip(0, 255)]
    both = (left >= 0) & (right < 256)
    fit = np.minimum(l, u)
    near = np.maximum(np.where(left >= 0, l, 0), np.where(right < 256, u, 0))
    value = np.where(both, fit + 0.08 * near, near * 0.6)
    j = value.argmax(axis=1)
    y = np.arange(len(j))
    strength = value[y, j]
    idx = median_filter(j, size=7)
    z = np.abs(idx - j) < 6
    good = (strength > 13) & z
    if good.mean() < 0.64 or np.sum(good & both[j]) < 6:
        return
    pos = np.interp(y, y[good], idx[good])
    pos = gaussian_filter1d(pos, 1.5) + 0.5
    w = m.width + 2 * pos / COL
    n = len(y)
    if np.median(w) < m.width + 2 or np.median(w[: n // 5]) > np.median(w[n // 3 : n * 2 // 3]) - 0.9:
        return
    # Reject two narrow ribbons with unlit space between them.
    X = np.arange(256)
    pix = cells[:, :, 0].astype("f")
    interior = abs(X[None] - mid) < (w[:, None] - m.width * 0.5 - 0.3) * COL
    match = np.mean(pix[interior] > 57)
    if match < 0.81:
        return
    times = np.r_[m.time, (a + 6 + y * 3) / HZ, end.time]
    width = np.r_[m.width, w, end.width]
    left = _controls(times, m.lane + m.width - width / 2, width, False, extended=True)
    right = _controls(times, m.lane + width / 2, width, False, extended=True)
    if not (left and right):
        return
    p.points = [*left, end]
    p.shared_steps = True
    tail = replace(end, air="", air_confidence=0.0, air_curve=(), height_edits={})
    return replace(p, points=[*right, tail], air_path=[])


def expand_pairs(strip, notes):
    additions = []
    counts = defaultdict(int)
    for p in notes:
        if p.kind.endswith("slide"):
            counts[p.head.time, p.head.lane, p.head.width] += 1
    for p in notes:
        m = p.head
        if not p.kind.endswith("slide") or p.no_line or m.stream or counts[m.time, m.lane, m.width] != 1:
            continue
        twin = _expanding_pair(strip, p)
        if twin:
            additions.append(twin)
    if additions:
        notes.extend(additions)
        notes.sort(key=lambda p: (p.head.time, p.head.lane))


def _crossings(strip, m, stop):
    # Detect a regular two-strand weave in a gap. Count intersections with
    # the centerline, then require blue support along both complete ribbons.
    a = round(m.time * HZ)
    b = round(stop * HZ)
    if b - a < 117 or b - a > 3 * HZ:
        return
    raw = strip[a:b]
    b0, g0, r0 = np.moveaxis(raw.astype("f"), 2, 0)
    cyan = np.minimum(b0, g0) - r0
    joint = np.minimum(cyan[:, :128], cyan[:, -1:127:-1])
    if np.quantile(joint.max(1), 0.3) < 18:
        return
    z = joint.clip(0, 110)
    # Opposed pair always meets in the center at 1/2 of each period.
    energy = z[:, 114:].mean(1) - z[:, :103].mean(1)
    n = len(z)
    indices = np.arange(n)
    periods = np.arange(max(8, int(n / 32)), min(192, n // 6) + 1)
    waves = np.exp(2j * np.pi * np.outer(periods, indices / n)) @ energy
    i = np.argmax(abs(waves))
    freq = periods[i]
    period = n / freq
    power = abs(waves[i]) / (np.linalg.norm(energy) * np.sqrt(n) + 1e-8)
    phase = np.angle(-waves[i]) / (np.pi * 2) * period
    if power < 0.21 or abs(phase) > 3.0:
        return
    tt = (indices - phase) / period
    pos = abs(2 * (tt % 1) - 1)
    x = (128 - pos * (128 - 8 * m.width)).astype(int).clip(0, 127)
    valid = (tt > 1) & (tt < freq - 1)
    x1 = cv2.dilate(z, np.ones((1, 13), "u1"))[indices, x]
    score = np.mean(x1[valid] > 16)
    contrast = np.mean(x1[valid] - z[valid].mean(1))
    if score > 0.76 and contrast > 9:
        return (a + float(phase) + np.arange(1, int(freq)) * period) / HZ


def bridge_crossings(strip, notes):
    groups = defaultdict(list)
    for p in notes:
        if (
            p.kind.endswith("slide")
            and not p.no_line
            and p.points[-1].kind == "s_end"
            and not p.points[-1].air
        ):
            groups[p.points[-1].time].append(p)
    for time, group in groups.items():
        # Only the two distinct ridges continue through the weave. Other
        # co-located members of the same chord can terminate at its entrance.
        pair = list({(p.points[-1].lane, p.points[-1].width): p for p in group}.values())
        if len(pair) != 2:
            continue
        left, right = sorted(pair, key=lambda p: p.points[-1].lane)
        a, b = left.points[-1], right.points[-1]
        if a.width != b.width or a.lane == b.lane or a.lane + b.lane + a.width != 16:
            continue
        landing = next((q.head for q in notes if q.head.time > time + 0.02), None)
        if not landing or _center(landing) != 8:
            continue
        times = _crossings(strip, a, landing.time)
        if times is None:
            continue
        for index, p in enumerate((left, right)):
            for j, t in enumerate(times):
                lane = 0 if (j + index) % 2 else 16 - a.width
                p.points.append(Marker(float(t), lane, a.width, "control", 0.0))
            width = max(2, a.width - a.width % 2)
            p.points.append(Marker(landing.time, 8 - width // 2, width, "s_end", 0.68))
            p.shared_steps = True


def _shared_chords(strip, markers, views):
    """Lock a spread of simultaneous steps between a shared head and merged ends."""
    layers = defaultdict(list)
    for m in markers:
        if m.kind in ("slide", "exslide", "s_step", "s_end"):
            layers[m.time].append(m)
    times = sorted(layers)
    stream = max((m.stream for m in markers), default=0)
    for first, mid, last in zip(times, times[1:], times[2:]):
        origins, steps, tails = layers[first], layers[mid], layers[last]
        if not (len(origins) == 1 and len(steps) >= 3 and len(steps) % len(tails) == 0):
            continue
        head = origins[0]
        if (
            not head.kind.endswith("slide")
            or head.stream
            or not 0.25 < mid - first < 3
            or not 0.1 < last - mid < 3
        ):
            continue
        if any(m.kind != "s_step" or m.stream for m in steps) or any(
            m.kind != "s_end" or m.air or m.stream for m in tails
        ):
            continue
        hits = counter.sequence(views)
        if hits is None:
            return
        jumps = np.diff(hits[(views.times > first + 0.025) & (views.times < mid - 0.02)])
        if np.sum(abs(jumps - len(steps)) < 0.2) < 3:
            continue
        steps = sorted(steps, key=_center)
        ends = sorted(tails * (len(steps) // len(tails)), key=_center)
        incoming = list(_routes(strip, head, steps))
        outgoing = [q for a, b in zip(steps, ends) for q in _routes(strip, a, [b])]
        if len(incoming) != len(steps) or len(outgoing) != len(steps):
            continue
        if any(q.cost > 0.65 or q.support.mean() < 0.65 for q in incoming + outgoing):
            continue
        for i, (step, tail) in enumerate(zip(steps, ends)):
            stream += 1
            if i:
                markers.append(replace(head, stream=stream))
            else:
                head.stream = stream
            if tail.stream:
                markers.append(replace(tail, stream=stream))
            else:
                tail.stream = stream
            step.stream = stream


def fans(strip, markers, views):
    """Verify a blown-out common head from parallel slopes and concurrent judgements."""
    _shared_chords(strip, markers, views)
    groups = defaultdict(list)
    for m in markers:
        if m.kind == "s_end" and not m.stream and m.width == 1 and m.air == "S":
            groups[m.time].append(m)
    stream = max((m.stream for m in markers), default=0)
    for t, tails in groups.items():
        cols = sorted(m.lane for m in tails)
        if len(cols) < 4 or len(set(cols)) != len(cols) or cols != [15 - x for x in reversed(cols)]:
            continue
        stop = round(t * HZ)
        start = max(0, stop - 6 * HZ)
        if stop - start < 0.5 * HZ:
            continue
        values = strip[start:stop:2, ::4].min(2)
        lit = (values > 212).mean(1)
        edges = np.flatnonzero((lit > 0.52) & (np.roll(lit, 1) <= 0.52))
        for index in edges:
            if index < 18 or np.median(lit[index - 16 : index]) > 0.15:
                continue
            first = start + index * 2 + 8
            if stop - first < 0.45 * HZ:
                continue
            if any(
                first - 12 <= m.time * HZ < stop - 10 and m.kind in ("slide", "exslide", "s_step")
                for m in markers
            ):
                continue
            band = strip[first:stop:6]
            x = np.int32(128 + (np.array(cols) - 7.5) * COL * np.arange(len(band))[:, None] / len(band))
            signal = band[np.arange(len(band))[:, None], x]
            if ((signal[:, :, :2].min(2) > 148).mean(0) < 0.86).any():
                continue
            hits = counter.sequence(views)
            if hits is None:
                break
            steps = np.diff(hits[(views.times > first / HZ) & (views.times < t)])
            if np.sum(abs(steps - len(cols)) < 0.2) < 3:
                continue
            for m in tails:
                stream += 1
                m.stream = stream
                markers.append(
                    Marker(first / HZ, 0, 16, "exslide", 0.69, stream=stream, straight_fan=True)
                )
            break
