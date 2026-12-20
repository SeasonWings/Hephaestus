"""Reconnect stranded AIR-SLIDE heads through common endpoints and CRUSH rows."""

from dataclasses import replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from . import chords, contours, elevation
from .air import Action
from .paths import PathNote, _center
from .projection import COL, HZ


def _track(response, prior, first, last, stride):
    # A neighboring strand can stay brighter for most of a phrase. Limit
    # displacement between adjacent samples, including at a crossing.
    x = (np.arange(128, dtype="f") + 0.5) / 8
    light = response.reshape(len(response), len(x), 2)
    values = np.minimum(light.max(2), 0.52) - 0.018 * abs(x - prior[:, None])
    dt = np.minimum(np.arange(len(values)), np.arange(len(values))[::-1]) * stride / HZ
    values -= 2 * np.maximum(0, abs(x - prior[:, None]) - (1.65 + dt * 62)[:, None])
    radius = max(2, round(stride * 8 * 50 / HZ))
    move = 0.23 * abs(np.arange(-radius, radius + 1)) / 8
    prev = -2 * abs(x - first)
    buf = np.full(len(x) + 2 * radius, -1e6, dtype="f")
    neighbors = sliding_window_view(buf, len(move))
    for row in values:
        buf[radius:-radius] = prev
        row += (neighbors - move).max(1)
        prev = row
    path = np.empty(len(values), dtype="i4")
    path[-1] = np.argmax(prev - 2 * abs(x - last))
    for i in range(len(values) - 2, -1, -1):
        p = int(path[i + 1])
        lo, hi = max(0, p - radius), min(len(x), p + radius + 1)
        path[i] = lo + np.argmax(values[i, lo:hi] - move[lo - p + radius : hi - p + radius])
    return path * 2 + light[np.arange(len(values)), path].argmax(1)


def _trace(plane, a, b, scale):
    gap = b.time - a.time
    stride = max(1, min(4, round(gap * HZ / 64)))
    delay = 0.0071 * scale
    rows = np.arange(
        round((a.time + 0.012 - delay) * HZ),
        round((b.time - 0.011 - delay) * HZ),
        stride,
    )
    if len(rows) < 9 or rows[0] < 0 or rows[-1] >= len(plane):
        return
    t = rows / HZ + delay
    start, end = _center(a), _center(b)
    linear = start + (end - start) * (t - a.time) / gap
    blue, green, red = np.moveaxis(plane[rows].astype("f"), 2, 0)
    light = green - np.maximum(blue, red)
    if b.control:
        # A colored decoration can cover the green core up to a CRUSH face.
        light = np.maximum(
            light,
            np.maximum(0.88 * (red - green), 0.7 * (np.minimum(green, red) - blue)),
        )
    floor = np.maximum(np.roll(light, 7, axis=1), np.roll(light, -7, axis=1))
    response = np.clip((light - 9) / 52, 0, 1) * (0.25 + 0.75 * np.clip((light - floor) / 34, 0, 1))
    pix = _track(response, linear, start, end, stride)
    ix = np.arange(len(t))
    strength = response[ix, pix]
    good = strength > 0.22
    coverage = (strength > 0.3).mean()
    value = strength.mean()
    if good.sum() < 6 or coverage < 0.69 or value < 0.435:
        return
    if gap > 1.6 and (value < 0.6 or coverage < 0.75):
        return
    t = t[good]
    cols = (pix[good, None] + np.arange(-6, 7)).clip(0, light.shape[1] - 1)
    val = light[ix[good, None], cols]
    base = np.maximum(10, np.maximum(val[:, 0], val[:, -1]))
    mass = np.maximum(0, val - base[:, None]) ** 1.3
    cx = (mass * cols).sum(1) / np.maximum(1e-5, mass.sum(1))
    x = (np.where(mass.sum(1) > 0, cx, pix[good]) + 0.5) / COL
    x -= 0.0016 * (x - 8) + 0.011
    hole = max(np.diff(np.r_[a.time, t, b.time]))
    hop = max(abs(np.diff(x)))
    if hole > min(0.13, 0.26 * gap + 0.018) or hop > min(4, max(0.95, hole * 70)):
        return
    # Extrapolate up to the cap lip, not the closest visible point under it.
    j = min(6, max(3, round(0.036 / np.mean(np.diff(t)))))
    left = abs(np.polyfit(t[:j] - a.time, x[:j], 1)[1] - start)
    right = abs(np.polyfit(t[-j:] - b.time, x[-j:], 1)[1] - end)
    d0, d1 = abs(x[0] - start), abs(x[-1] - end)
    if max(d0, d1) > 2.37 or max(left, right) > 1.25 or left + right > 1.62:
        return
    if b.control and isinstance(a, Action) and a.control:
        # A thick purple face hides the first samples of a continuing turn.
        # Connect to the first stable green plateau, dropping the spurious
        # stationary tip at the center of the purple face.
        early = t - a.time < 0.03
        incoming = t - a.time
        core = (incoming > 0.054) & (incoming < 0.113)
        hue = (green - blue)[ix[good], pix[good]]
        if early.any() and core.sum() >= 3 and hue[early].max() < -25 and np.median(hue[core]) > 10:
            goal = float(np.median(x[core]))
            if abs(goal - start) < 0.17:
                x[early] = goal
            elif np.ptp(x[core]) < 0.32 and 0.8 < abs(goal - start) < 2.3:
                u = np.linspace(0.04, 0.98, 14)
                keep = incoming >= 0.054
                t = np.r_[a.time + 0.054 * u, t[keep]]
                x = np.r_[goal + (start - goal) * (1 - u) ** 2, x[keep]]
    score = (
        (coverage + value) / 2
        - 0.107 * (left + right)
        - 0.041 * (d0 + d1)
        - 0.33 * hole
        - 0.025 * abs(a.width - b.width)
    )
    if score > 0.33:
        return score, t, x


def _fit(a, b, t, x):
    x = gaussian_filter1d(x, 0.41, mode="nearest")
    if b.control:
        t = t - 0.0011
    linear, width = contours.project([a, b], t)
    if (
        not b.control
        and a.width == b.width + 2
        and abs(_center(a) - _center(b)) <= 2
        and np.quantile(abs(x - linear), 0.8) < 0.1
    ):
        return [Action(a.time + 0.003, a.lane + 1, b.width, True), b]
    if np.quantile(abs(x - linear), 0.9) < 0.135:
        return [b]
    if b.control and a.width > b.width:
        # Keep the clamped side fixed when the initial half-column bends
        # explain the full width transition.
        shift = 2 * abs(x - _center(a))
        mid = np.where((t - a.time < 0.32 * (b.time - a.time)) & (abs(shift - (a.width - b.width)) < 0.13))[
            0
        ]
        if len(mid):
            width = np.maximum(b.width, a.width - shift)
            width[mid[0] :] = b.width
    elif a.width >= b.width + 4 and b.time - a.time > 1.1:
        # A short dwell on the center of the field can contract a wide
        # ribbon without moving its crest. Check for motion on both sides.
        hold = np.flatnonzero(abs(x - 8) < 0.095)
        for run in np.split(hold, np.flatnonzero(np.diff(hold) > 1) + 1):
            if len(run) < 6:
                continue
            lo, hi = run[0], run[-1]
            if (
                0.03 < t[hi] - t[lo] < 0.22
                and lo > 3
                and hi < len(t) - 4
                and abs(x[lo - 4] - 8) > 0.42
                and abs(x[hi + 4] - 8) > 0.42
            ):
                width = np.interp(t, t[[lo, hi]], [a.width, b.width])
                break
    width = np.minimum(width, np.minimum(x, 16 - x) * 2)
    if b.control or b.time - a.time > 1.0:
        dense = np.linspace(t[0], t[-1], round((t[-1] - t[0]) * HZ * 1.65))
        x = np.interp(dense, t, x)
        width = np.interp(dense, t, width)
        t = dense
    seq = [a, *contours.fit(a, b, t, x, width), b]
    seq = contours._relax(seq, t, x, np.ones(len(t)))
    return [Action(q.time, q.lane, q.width, True) for q in seq[1:-1]] + [b]


def _parallel(high, origins, targets, scale):
    """One-to-one assignment on a whole row, before marking any endpoint used."""
    costs = np.zeros((len(origins), len(targets) + len(origins)))
    curves = {}
    for i, a in enumerate(origins):
        for j, b in enumerate(targets):
            dt = b.time - a.time
            if not 0.08 < dt < (1.25 if b.control else 3.8):
                continue
            if b.control and (abs(_center(b) - _center(a)) > 8 or abs(b.width - a.width) > 4):
                continue
            result = _trace(high, a, b, scale)
            if not result:
                continue
            value, t, x = result
            distance = abs(_center(a) - _center(b))
            costs[i, j] = 0.08 * dt + 0.009 * distance - value
            curves[i, j] = t, x
    for i, j in zip(*linear_sum_assignment(costs)):
        if (i, j) in curves:
            yield i, targets[j], _fit(origins[i], targets[j], *curves[i, j])


def _shared(high, group, rows, scale):
    # A group of separate stems can merge at height five in the same frame.
    if len(group) < 2 or any(p.air_path for p, _ in group):
        return False
    lanes = sorted({_center(m) for _, m in group})
    if len(lanes) < 2:
        return False
    start = min(m.time for _, m in group)
    for bar in rows:
        if bar.control or not 0.1 < bar.time - start < 0.94:
            continue
        if _center(bar) != (lanes[0] + lanes[-1]) / 2 or any(m.width != bar.width for _, m in group):
            continue
        bend = replace(bar, time=start + 0.003, control=True)
        proof = chords._support(high, bend, bar, scale)
        if not proof or proof[0] < 0.76 or min(proof[1:3]) < 0.53:
            continue
        if any((chords._support(high, m, bar, scale) or (0,))[0] > 0.45 for _, m in group):
            continue
        for p, m in group:
            p.air_path = [replace(bend, time=m.time + 0.003), bar]
            p.air_height = 80
        return True
    return False


def recover(high, paths, actions, elevated, boxes, scale):
    """Fill missing strands only. Never add an action at a CRUSH crossing."""
    heads = []
    for p in paths:
        m = p.points[-1] if p.points else p.head
        if (
            m.air != "S"
            or p.head.exterior
            or m.air_curve
            or m.height_edits
            or m.air_height not in (None, 80)
        ):
            continue
        if (
            p.air_path
            and p.air_height == 80
            and not p.air_path[-1].control
            and p.air_path[-1].time - m.time > 1.1
            and m.width >= p.air_path[-1].width + 4
            and all(q.control for q in p.air_path[:-1])
            and all(q.height == 80 for q in p.air_path)
        ):
            # Re-evaluate a strongly supported center dwell even when an
            # earlier pass supplied a single, linearly changing width.
            end = p.air_path[-1]
            result = _trace(high, m, end, scale)
            if result:
                _, t, x = result
                old = contours.project([m, *p.air_path], t)[0]
                new = _fit(m, end, t, x)
                center, width = contours.project([m, *new], t)
                if (
                    np.median(width) == end.width
                    and np.ptp(center) > 4
                    and np.mean(abs(center - x)) < 0.83 * np.mean(abs(old - x))
                ):
                    p.air_path = new
        heads.append((p, m))
    acts = [q for q in chords._observations(actions, elevated) if not q.control]
    caps = [Action(q.time, q.lane, q.width, True) for q in boxes if q.height == 80]
    groups = []
    for p, m in sorted(heads, key=lambda q: q[1].time):
        if not groups or m.time - groups[-1][0][1].time > 0.009:
            groups.append([])
        groups[-1].append((p, m))
    for group in groups:
        start = group[0][1].time
        available = [
            (p, m)
            for p, m in group
            if not p.air_path
            and m.confidence > 0.65
            and m.air_confidence > 0.93
            and not any(q.air_path and abs(_center(k) - _center(m)) < 0.5 for q, k in group)
        ]
        if not available:
            continue
        stops = [b for b in acts if 0.08 < b.time - start < 3.8]
        if _shared(high, available, stops, scale):
            continue
        near = [q for q in caps if 0.08 < q.time - start < 1.25]
        if near:
            first = min(b.time for b in near)
            stops.extend(q for q in near if q.time - first < 0.04)
        if not stops:
            continue
        parents, origins = zip(*available)
        landed = []
        for i, b, seq in _parallel(high, origins, stops, scale):
            m = origins[i]
            if any(
                m.time + 0.032 < a.time < b.time - 0.026 and (m.lane, m.width) == (a.lane, a.width)
                for _, a in heads
            ):
                continue
            if any(
                q.air_path
                and abs(_center(m) - _center(k)) < 0.6
                and abs(q.air_path[-1].time - b.time) < 0.022
                for q, k in group
            ):
                continue
            p = parents[i]
            p.air_path = seq
            p.air_height = 80
            if b.control:
                landed.append((p, b))
        if landed:
            period = np.median([b.time - start for _, b in landed])
            following = [q for q in caps if abs(q.time - (start + 2 * period)) < 0.018]
            if following:
                for i, _, seq in _parallel(high, [q for _, q in landed], following, scale):
                    landed[i][0].air_path.extend(seq)


def _fork(high, views, tails, bars, scale, bpm):
    """Verify both columns for each action, including a common release."""
    t = tails[0].time
    path = [[Action(t + 1.25 / bpm, m.lane, m.width, True)] for m in tails]
    step = None
    for i in range(1, 13):
        targets = (
            [b for b in bars if 0.12 < b.time - t < 1.4]
            if not step
            else [b for b in bars if abs(b.time - (t + step * i)) < 0.018]
        )
        found = [next((b for b in targets if b.lane == m.lane and b.width == m.width), None) for m in tails]
        if not all(found):
            if step and any(found):
                j = int(found[0] is None)
                b = found[j]
                link = _trace(high, path[1 - j][-1], b, scale)
                straight = chords._support(high, path[j][-1], b, scale)
                if not link or link[0] < 0.58 or not straight or straight[0] < 0.6:
                    break
                if b.control:
                    lip = elevation.focus(views, *[np.array([v]) for v in (b.time, b.lane, b.width, 5)])
                    if lip[0] < 52:
                        break
                path[j].append(replace(b, control=False))
                turn = _fit(path[1 - j][-1], b, *link[1:])
                path[1 - j].extend([*turn[:-1], replace(b, control=True)])
            break
        if any(b.control for b in found) or abs(found[0].time - found[1].time) > 0.015:
            break
        if any((chords._support(high, p[-1], b, scale) or (0,))[0] < 0.56 for p, b in zip(path, found)):
            break
        step = (np.mean([b.time for b in found]) - t) / i
        for p, b in zip(path, found):
            p.append(b)
    if step:
        return path


def under_caps(high, views, paths, orphan, bars, scale, bpm):
    # In one frame the blue tail may be embedded in its own head. Use
    # the original marker identities so deleting a cap still removes it.
    ends = [
        q
        for q in orphan
        if q.kind == "s_end"
        and q.air
        and not q.stream
        and (q.air_confidence > 0.82 or (q.air in ("S", "H") and q.stem_confidence > 0.93))
    ]
    if not ends:
        return
    fallback = {id(p.head): p for p in paths if p.head.kind.endswith("slide") and not p.points}
    heads = [p.head for p in fallback.values()] + [q for q in orphan if q.kind.endswith("slide")]
    used = set()
    for head in heads:
        if head.stream or head.exterior or head.confidence < 0.62:
            continue
        tails = sorted(
            (
                q
                for q in ends
                if id(q) not in used
                and q.time == head.time
                and q.lane >= head.lane
                and q.lane + q.width <= head.lane + head.width
            ),
            key=lambda q: q.lane,
        )
        if not tails:
            continue
        if tails[0].lane != head.lane or tails[-1].lane + tails[-1].width != head.lane + head.width:
            continue
        if (
            len(tails) > 2
            or len(tails) == 2
            and (tails[0].width != tails[1].width or tails[0].width * 2 > head.width)
        ):
            continue
        long = [q.air in ("H", "S") for q in tails]
        seq = None
        if any(long):
            if not all(long) or not bpm or len(tails) != 2 or min(q.stem_confidence for q in tails) < 0.72:
                continue
            seq = _fork(high, views, tails, bars, scale, bpm)
            if not seq:
                continue
        if id(head) in fallback:
            paths.remove(fallback[id(head)])
        used.add(id(head))
        for i, q in enumerate(tails):
            p = PathNote(head, head.kind, [q], same_frame=True)
            if seq:
                p.air_height = 0
                p.air_path = seq[i]
            paths.append(p)
            used.add(id(q))
    if used:
        orphan[:] = [q for q in orphan if id(q) not in used]
