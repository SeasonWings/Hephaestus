"""Resolve shared AIR action bars using independently observed incoming rails."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.signal import find_peaks
from scipy.special import softmax

from . import chords, contours
from .air import Action
from .paths import _center
from .projection import COL, HZ


def _anchor(p):
    return p.points[-1] if p.points else p.head


def _owned(paths):
    return [
        p
        for p in paths
        if not p.head.exterior
        and not p.inferred_parent
        and not _anchor(p).air_curve
        and not _anchor(p).height_edits
        and not _anchor(p).inferred_duration
        and p.air_height == 80
        and all(q.height == 80 for q in p.air_path)
    ]


def mirrored(high, first, seq, scale):
    a = _anchor(first)
    x0 = _center(a)
    if not seq:
        return
    b = seq[0]
    if not 0.11 < b.time - a.time < 5:
        return
    s = contours.measure(high, a, b, sky=True, scale=scale, weight=0.06, prior=[a, b])
    if s is None:
        return
    x = s.x
    t = s.times
    if x0 != 8 and _center(b) == 8:
        x = 8 + np.sign(x0 - 8) * abs(x - 8)
    if np.max(abs(np.diff(x))) > 2.9 or np.sum(abs(np.diff(x)) > 1.2) > 2:
        return
    rows = np.rint((t - 0.0071 * scale) * HZ).astype(int)
    image = high[rows.clip(0, len(high) - 1)]
    blue, g, r = np.moveaxis(image.astype("i2"), 2, 0)
    light = g - np.maximum(blue, r)
    l = (x[:, None] * COL - 0.5 + np.arange(-3, 4)).round().astype(int).clip(0, high.shape[1] - 1)
    y = np.arange(len(l))
    v0 = light[y[:, None], l].max(1)
    v1 = light[y[:, None], high.shape[1] - 1 - l].max(1)
    good = (v0 > 18) & (v1 > 18)
    separate = abs(x - 8) > 0.5
    if good.mean() < 0.68 or separate.sum() < 7 or good[separate].mean() < 0.77:
        return
    if abs(x[0] - x0) > 1.3 or abs(x[-1] - _center(b)) > 1.54:
        return
    return float(good.mean()), t, x


def flip(a):
    return replace(a, lane=16 - a.lane - a.width)


def pairs(high, paths, bars, scale):
    candidates = _owned(paths)
    used = set()
    for p in candidates:
        a = _anchor(p)
        if a.air != "S" or id(p) in used or not p.air_path:
            continue
        steps = [b for j, b in enumerate(p.air_path) if not b.control or j == len(p.air_path) - 1]
        b = steps[0]
        if not 0.120 < b.time - a.time < 5:
            continue
        if len(steps) > 1 and not all(_center(q) == 8 for q in steps):
            continue
        if _center(a) == _center(b) == 8 and len(p.air_path) < 3:
            continue
        if _center(b) != 8 and not any(
            abs(q.time - b.time) < 0.016 and abs(_center(q) + _center(b) - 16) < 0.09 and b.width == q.width
            for q in bars
        ):
            continue
        if _center(b) != 8 and any(
            abs(e.time - b.time) < 0.016 and abs(_center(e) + _center(b) - 16) < 0.12 and e.width == b.width
            for existing in paths
            for e in existing.air_path
        ):
            continue
        for second in candidates:
            if id(second) in used or second is p or second.air_path:
                continue
            d = _anchor(second)
            if abs(d.time - a.time) > 0.01 or _center(d) + _center(a) != 16 or d.width != a.width:
                continue
            if d.air != "S" and not (d.air == "" and (_center(a) == 8 or a.kind == d.kind == "s_end")):
                continue
            fit = mirrored(high, p, steps, scale)
            if fit is None:
                continue
            _, t, x = fit
            used.update([id(second), id(p)])
            if _center(a) == 8:
                radius = abs(x - 8)
                meet = find_peaks(-radius, height=-0.37, prominence=0.74, distance=7)[0]
                if len(meet) and a.width == b.width and _center(b) != 8:
                    sign = np.sign(_center(b) - 8) * (
                        1 - 2 * ((len(meet) - np.searchsorted(meet, np.arange(len(t)))) % 2)
                    )
                    cx = 8 + sign * radius
                    knots = contours.fit(a, b, t, cx, np.full_like(t, a.width))
                    p.air_path = [Action(m.time, m.lane, m.width, True) for m in knots] + [b]
                second.air_path = [flip(q) for q in p.air_path]
            else:
                if a.width == b.width:
                    knots = contours.fit(a, b, t, x, np.full_like(t, a.width))
                    chain = [Action(c.time, c.lane, c.width, True) for c in knots] + [b]
                    if len(steps) == 1:
                        p.air_path = chain
                    else:
                        p.air_path = chain + [q for q in p.air_path if q.time > b.time]
                second.air_path = [flip(q) for q in p.air_path]
            break


def converge(high, paths, scale):
    candidates = _owned(paths)
    for p in candidates:
        a = _anchor(p)
        if not p.air_path or a.air != "S":
            continue
        b = p.air_path[-1]
        if b.control or not 0.18 < b.time - a.time < 3.8:
            continue
        for q in candidates:
            m = _anchor(q)
            if (
                q is p
                or q.air_path
                or m.air != "S"
                or abs(m.time - a.time) > 0.009
                or m.width != a.width
                or a.width != b.width
            ):
                continue
            if abs(_center(a) - _center(m)) < 0.5:
                continue
            if any(
                o.air_path
                and abs(_anchor(o).time - m.time) < 0.01
                and abs(_center(_anchor(o)) - _center(m)) < 0.5
                for o in candidates
            ):
                continue
            s = contours.measure(high, m, b, sky=True, scale=scale, prior=[m, b], weight=0.10)
            if (
                s is None
                or s.strength.mean() < 0.56
                or np.max(abs(np.diff(s.x))) > 1.2
                or abs(s.x[0] - _center(m)) > 0.95
                or abs(s.x[-1] - _center(b)) > 0.85
            ):
                continue
            x0, _ = contours.project([a, *p.air_path], s.times)
            good = (abs(s.x - x0) > 0.55) & (s.strength > 0.35)
            if good.sum() < max(8, len(good) * 0.12):
                continue
            ctrl = contours.fit(m, b, s.times, s.x, np.full_like(s.x, b.width))
            q.air_path = [Action(c.time, c.lane, c.width, True) for c in ctrl] + [b]


def shared_grid(high, paths, boxes, scale):
    """Follow a chord of reflected rays to its violet releases."""
    taps = defaultdict(list)
    for p in paths:
        a = _anchor(p)
        if (
            a.air != "S"
            or a.air_curve
            or a.height_edits
            or a.exterior
            or p.air_height != 80
            or not p.points
        ):
            continue
        if any(q.height != 80 or not q.control for q in p.air_path):
            continue
        taps[(round(a.time * 300), a.width)].append(p)
    remove = set()
    for (j, wd), group in taps.items():
        if len(group) < 4 or 16 % wd or len({_anchor(p).lane for p in group}) != 16 // wd:
            continue
        n = 16 // wd
        u = j / 300
        space = sorted({_anchor(p).lane for p in group})
        if space != list(range(0, 16, wd)):
            continue
        for q in boxes:
            if abs(q.height - 80) > 6 or q.lane != 0 or q.width != wd or not 0.25 < q.time - u < 6.6:
                continue
            row = sorted(
                [
                    z
                    for z in boxes
                    if z.width == wd and abs(z.time - q.time) < 0.012 and abs(z.height - 80) < 6
                ],
                key=lambda m: m.lane,
            )
            if [z.lane for z in row] != space:
                continue
            x = np.array(space) + wd / 2
            radius = (16 - wd) / 2
            sign = np.sign(8 - x)
            t = np.linspace(0.04, 0.96, 110)
            ix = np.rint((u + (q.time - u) * t - 0.0071 * scale) * HZ).astype(int)
            if ix[0] < 0 or ix[-1] >= len(high):
                continue
            b, g, r = np.moveaxis(high[ix].astype("i2"), 2, 0)
            light = g - np.maximum(b, r)
            off = x - 8
            position = off + sign * t[:, None] * radius * 2
            motion = 8 + sign * (radius - abs(position - sign * radius))
            col = np.rint(motion * COL - 0.5).astype(int).clip(2, high.shape[1] - 3)
            core = np.max(light[np.arange(len(ix))[:, None, None], col[:, :, None] + np.arange(-2, 3)], 2)
            ok = (core > 22).mean(0)
            if ok.min() < 0.67 or ok.mean() < 0.83:
                continue
            # A common stride carries each shaft to the opposite side,
            # reflecting once when its center reaches the edge.
            for i, a in enumerate(x):
                same = [p for p in group if _center(_anchor(p)) == a]
                end = row[n - i - 1]
                p = max(same, key=lambda p: (p.head.lane == space[i], -abs(p.head.lane - space[i])))
                chain = []
                fraction = (radius + abs(a - 8)) / (radius * 2)
                if fraction < 0.999:
                    lane = 16 - wd if a < 8 else 0
                    chain.append(Action(float(u + fraction * (q.time - u)), lane, wd, True))
                chain.append(Action(end.time, end.lane, end.width, True))
                p.air_path = chain
                for other in same:
                    if other is not p and any(h is not other and h.head is other.head for h in group):
                        remove.add(id(other))
            break
    paths[:] = [p for p in paths if id(p) not in remove]


def contact(high, paths, boxes, scale):
    """A visible rail may follow several simultaneous CRUSH faces."""
    centers = [q for q in boxes if abs(q.height - 80) < 6]
    for p in paths:
        m = _anchor(p)
        if (
            m.air != "S"
            or m.air_curve
            or m.height_edits
            or m.air_height not in (None, 80)
            or p.air_path
            or m.exterior
        ):
            continue
        near = [b for b in centers if 0.08 < b.time - m.time < 3 and b.width == m.width]
        if not near:
            continue
        best = None
        for q in near:
            if q.time - m.time > 0.9:
                break
            if abs(q.lane - m.lane) > 8:
                continue
            dt = q.time - m.time
            chain = []
            scores = []
            a = m
            for i in range(1, 25):
                cand = []
                now = m.time + dt * i
                for b in near:
                    if abs(b.time - now) > 0.019:
                        continue
                    v = chords._support(high, a, b, scale)
                    if v is None or v[0] < 0.43 or v[4] < 0.48:
                        continue
                    cand.append((v[0] + 0.35 * v[5], b))
                if not cand:
                    break
                s0, a = max(cand, key=lambda q: q[0])
                chain.append(a)
                scores.append(s0)
                dt = (a.time - m.time) / i
            if len(chain) < 2 or np.mean(scores) < 0.90:
                continue
            if best is None or sum(scores) > best[0]:
                best = sum(scores), chain
        if best:
            bs = best[1]
            gap = np.median([(b.time - m.time) / i for i, b in enumerate(bs, 1)])
            p.air_path = [
                Action(float(m.time + gap * i), b.lane, b.width, True) for i, b in enumerate(bs, 1)
            ]
            p.air_height = 80


def crossing(paths, ms):
    """Connect an isolated X intersection to the opposing down arrow."""
    groups = defaultdict(list)
    for p in paths:
        a = _anchor(p)
        seq = p.air_path
        if a.air != "S" or a.air_curve or a.height_edits or a.exterior or p.air_height != 80:
            continue
        if len(seq) < 4 or any(not q.control or q.height != 80 or q.width != a.width for q in seq):
            continue
        if _center(seq[-1]) != _center(a):
            continue
        groups[round(a.time * 300), a.width].append(p)
    for g in groups.values():
        if len(g) != 2:
            continue
        a, d = [_anchor(p) for p in g]
        if _center(a) + _center(d) != 16 or abs(_center(a) - 8) < 2.5:
            continue
        links = []
        for p in g:
            last = p.air_path[-1]
            points = [(i, q) for i, q in enumerate(p.air_path) if _center(q) == 8]
            if len(points) != 1:
                break
            j, mid = points[0]
            if j == 0 or j >= len(p.air_path) - 1:
                break
            u, v = p.air_path[j - 1], p.air_path[j + 1]
            dl = abs(_center(u) - 8) / (mid.time - u.time)
            dr = abs(_center(v) - 8) / (v.time - mid.time)
            if min(dl, dr) < 7 or min(dl, dr) < 0.60 * max(dl, dr):
                break
            # A down arrow on the surface at the temporary loss of
            # high-plane support confirms the continuation to the floor.
            end = next(
                (
                    q
                    for q in ms
                    if q.lane == last.lane
                    and q.width == last.width
                    and q.air.startswith("D")
                    and 0.032 < q.time - last.time < 0.16
                ),
                None,
            )
            if end is None:
                break
            links.append((j, mid.time, Action(end.time, end.lane, end.width, True, 0)))
        if len(links) != 2 or abs(links[0][1] - links[1][1]) > 0.012:
            continue
        for p, (j, _, end) in zip(g, links):
            p.air_path = p.air_path[:j] + [flip(q) for q in p.air_path[j + 1 :] + [end]]


def _rows(times, eps=0.015):
    groups = []
    for q in sorted(times, key=lambda z: z.time):
        if not groups or q.time - groups[-1][0].time > eps:
            groups.append([])
        groups[-1].append(q)
    return groups


def _colliding(notes, bars):
    groups = defaultdict(list)
    for p in notes:
        a = _anchor(p)
        if (
            a.air != "S"
            or a.air_curve
            or a.height_edits
            or a.exterior
            or p.air_height != 80
            or any(v.height != 80 for v in p.air_path)
        ):
            continue
        groups[round(a.time * (HZ // 2)), a.width].append(p)
    clusters = _rows([q for q in bars if not q.control])
    for (j, wd), ps in groups.items():
        lanes = {_anchor(p).lane for p in ps}
        if len(lanes) < 3:
            continue
        u = j / (HZ // 2)
        for i, group in enumerate(clusters):
            if not 0.11 < group[0].time - u < 4.65:
                continue
            if {q.lane for q in group if q.width == wd} != lanes or len(group) != len(lanes):
                continue
            chain = [group]
            t = group[0].time
            for row in clusters[i + 1 :]:
                if row[0].time > t + min(4.2, (t - u) * 1.4) or len(row) > len(group):
                    break
                if any(q.width != wd for q in row):
                    break
                chain.append(row)
                t = row[0].time
                if len(row) == 1 or len(chain) > 12:
                    break
            yield ps, u, wd, chain
            break


def _focus(high, end, u, scale):
    t = end[0].time
    start = np.array([_center(q) for q in end])
    middle = (start.min() + start.max()) / 2
    if abs(middle * 2 - round(middle * 2)) > 0.01:
        return
    r = np.linspace(0.065, 0.91, max(42, min(180, round((t - u) * 92))))
    y = np.rint((u + r * (t - u) - 0.0071 * scale) * HZ).astype(int)
    if y[0] < 0 or y[-1] >= len(high):
        return
    b, g, red = np.moveaxis(high[y].astype("f"), 2, 0)
    heat = np.clip((g - np.maximum(b, red) - 10) / 41, 0, 1)
    apex = np.arange(0.18, 0.81, 0.005)[:, None]
    a = np.where(r <= apex, r / apex, (1 - r) / (1 - apex))
    cols = np.rint((start + a[:, :, None] * (middle - start)) * COL - 0.5).astype(int)
    v = heat[np.arange(len(y))[None, :, None], cols.clip(0, 255)]
    quality = v.mean((1, 2))
    i = int(np.argmax(quality))
    if quality[i] < 0.73 or v[i].mean(0).min() < 0.65 or quality[i] < np.median(quality) + 0.19:
        return
    return float(u + apex[i, 0] * (t - u)), middle


def _transition(high, start, end, scale):
    # Allow a narrow immediate step into a stationary end only when the
    # common vertical approach is independently supported.
    a = chords._support(high, start, end, scale)
    if a is None:
        return
    if a[0] > 0.62 and min(a[1:3]) > 0.37:
        return a[0], None
    if abs(_center(start) - _center(end)) <= 1.2 and end.time - start.time > 0.2:
        departure = replace(end, time=start.time + 0.003, control=True)
        z = chords._support(high, departure, end, scale)
        if z and min(z[0:3]) > 0.82:
            return 0.7 * z[0], departure


def _assign(high, ps, u, width, groups, scale):
    if len(groups) < 2:
        return
    nodes = groups[0]
    cross = _focus(high, nodes, u, scale)
    if not cross:
        return
    t, x = cross
    active = []
    paths = []
    for b in nodes:
        candidates = [p for p in ps if _anchor(p).lane == b.lane]
        p = max(candidates, key=lambda q: len(q.air_path))
        seq = []
        if abs(_center(b) - x) > 0.1:
            seq.append(Action(t, round(x - width / 2), width, True))
        seq.append(b)
        active.append((p, seq))
        paths.append((p, seq))
    for row in groups[1:]:
        cost = np.ones((len(active), len(row) + len(active)))
        moves = {}
        for i, (p, seq) in enumerate(active):
            a = seq[-1]
            for j, b in enumerate(row):
                fit = _transition(high, a, b, scale)
                if not fit:
                    continue
                q, move = fit
                previous = [
                    z
                    for z in p.air_path
                    if not z.control and abs(z.time - b.time) < 0.022 and z.lane == b.lane
                ]
                cost[i, j] = -q - 0.01 * bool(previous) - 0.015 * int(_center(a) < 8)
                moves[i, j] = move
        ii, jj = linear_sum_assignment(cost)
        pairs = {i: j for i, j in zip(ii, jj) if (i, j) in moves}
        if len(pairs) != len(row):
            return
        # A shared bar may have an incoming edge on both sides.
        for i, (p, seq) in enumerate(active):
            if i in pairs:
                continue
            possible = [j for j in range(len(row)) if (i, j) in moves and cost[i, j] < -0.74]
            if len(possible) == 1 and not any(
                active[u][1][-1].lane == seq[-1].lane and col == possible[0] for u, col in pairs.items()
            ):
                pairs[i] = possible[0]
        following = []
        for i, j in pairs.items():
            p, seq = active[i]
            if moves[i, j] is not None:
                seq.append(moves[i, j])
            seq.append(row[j])
            following.append((p, seq))
        active = following
    for p, seq in paths:
        p.air_path = seq


def braid(high, paths, bars, scale):
    """Resolve a simultaneous crossing followed by several chords of changing size."""
    for parents, start, width, groups in _colliding(paths, bars):
        _assign(high, parents, start, width, groups, scale)


def _ridges(light, t0, sign):
    # The two luminous ridges overlap at the outside of the loop.
    sig = light[:, 128:] if sign == 1 else light[:, 127::-1]
    sm = gaussian_filter1d(sig, 0.98, axis=1)
    pts = []
    for j, row in enumerate(sm):
        pos = find_peaks(row, height=22, prominence=12, distance=6)[0]
        pos = pos[(pos >= 7) & (pos < 121)]
        if not len(pos):
            continue
        top = pos[np.argsort(-row[pos])[:2]]
        indexes = (top[:, None] + np.arange(-5, 6)).clip(0, 127)
        val = np.maximum(0, row[indexes] - 11) ** 1.8
        x = ((indexes * val).sum(1) / val.sum(1) + 0.5) / 16
        if len(x) == 1:
            if x[0] < 6.1:
                continue
            x = np.repeat(x, 2)
        pts.append([t0 + j / HZ, *sorted(x)])
    z = np.array(pts)
    if len(z) < 0.62 * len(sm):
        return
    # find point where the two paths merge
    dt = z[:, 2] - z[:, 1]
    near = (dt < 0.2) & (z[:, 1] > 5.5)
    if not near.any() or np.max(dt) < 0.85:
        return
    mid = np.median(z[near, 0])
    t1 = t0 + len(light) / HZ
    good = (z[:, 0] > t0 + 0.024) & (z[:, 0] < t1 - 0.037) & (dt < 2.84)
    early = np.where(z[:, 0] < mid, z[:, 2], z[:, 1])
    late = np.where(z[:, 0] < mid, z[:, 1], z[:, 2])
    return z[:, 0][good], early[good], late[good]


def _arch(t, x, t0, t1, radius):
    u = (t - t0) / (t1 - t0)
    x0 = radius
    if len(x) < 16 or abs(np.quantile(x, 0.98) - radius) > 0.35:
        return
    lo, hi = np.quantile(u[x >= x.max() - 0.1], [0.08, 0.92])
    if not 0.06 < lo < hi < 0.94:
        return
    left = u <= lo
    arm = np.arange(1, x0)
    if left.sum() < 6:
        return
    opening = np.interp(arm, np.r_[0, np.maximum.accumulate(x[left]), x0], np.r_[0, u[left], lo])
    clean = median_filter(x, 13, mode="nearest")
    good = abs(clean - x) < 0.33
    x = x[good]
    u = u[good]
    right = u >= hi
    descending = right & (u < 0.895)
    idx = np.flatnonzero(descending)
    if len(idx) < 6:
        return
    closing = np.interp(
        arm, np.r_[0, np.maximum.accumulate(x[descending][::-1]), x0], np.r_[1, u[descending][::-1], hi]
    )
    peaks = np.r_[opening, lo, hi, closing[::-1]]
    coords = np.r_[0, arm, x0, x0, arm[::-1], 0]

    def model(q):
        return np.interp(u, np.r_[0, q, 1], coords)

    def loss(q):
        pred = model(q)
        gaps = np.diff(np.r_[0, q, 1])
        jac = np.diff(gaps)
        diff = (x - pred) * np.where(u > 0.895, 0.18, 1.0)
        return np.r_[diff, gaps.clip(max=0.006) * 220 - 1.32, 0.62 * jac, 0.06 * (q - peaks)]

    # Positive normalized durations prevent reordering under occlusion.
    def positions(z):
        return np.cumsum(0.004 + (1 - 0.004 * len(z)) * softmax(z))[:-1]

    seed = np.log(np.clip(np.diff(np.r_[0, peaks, 1]), 0.007, 1))
    fit = least_squares(
        lambda z: loss(positions(z)), seed, bounds=(-8, 0), loss="soft_l1", f_scale=0.032, max_nfev=40
    )
    times = positions(fit.x)
    if np.median(abs(model(times) - x)) > 0.095:
        return
    return np.column_stack((t0 + times * (t1 - t0), coords[1:-1]))


def _arch_groups(ps, acts):
    groups = _rows([q for q in acts if not q.control and q.height == 80])
    for i, row in enumerate(groups):
        if i < 3 or len(row) != 4:
            continue
        targets = sorted(row, key=_center)
        if any(_center(a) + _center(b) != 16 or a.width != b.width for a, b in zip(targets, targets[::-1])):
            continue
        stretch = groups[i - 3 : i]
        if not all(len(g) == 1 and _center(g[0]) == 8 and g[0].width == 2 for g in stretch):
            continue
        t1, t2, t3 = [g[0] for g in stretch]
        gap = (row[0].time - t1.time) / 3
        if (
            not 0.25 < gap < 3
            or max(abs(g[0].time - t1.time - gap * j) for j, g in enumerate(stretch)) > 0.024
        ):
            continue
        origins = []
        for j in range(4):
            r = [
                (q, _anchor(q))
                for q in ps
                if abs(_anchor(q).time - t1.time + (1 - j) * gap) < 0.024 and _anchor(q).air in ("S", "H")
            ]
            r.sort(key=lambda p: _center(p[1]))
            origins.append(r)
        if [len(rs) for rs in origins] != [2, 1, 1, 1]:
            continue
        arms = [m for pair in origins for _, m in pair]
        if any(m.exterior or m.air_curve or m.height_edits for m in arms):
            continue
        a, b, c, d, e = arms
        if (
            _center(a) + _center(b) != 16
            or a.width != b.width
            or any(_center(m) != 8 for m in (c, d, e))
            or min(c.stem_confidence, e.stem_confidence) < 0.81
            or d.stem_confidence > 0.4
            or e.width < 8
        ):
            continue
        yield origins, [t1, t2, t3], targets


def _curves(image, origin, centers):
    curves = [[], []]
    orientation = []
    for a, b in pairwise(centers):
        start = round((a.time - origin) * HZ)
        stop = round((b.time - origin) * HZ)
        if start < 0 or stop > len(image) or stop - start < 96:
            return
        blue, g, r = np.moveaxis(image[start:stop].astype("f"), 2, 0)
        signal = g - np.maximum(blue, r)
        left, right = [np.mean(band.max(1) > 25) for band in (signal[:, 6:102], signal[:, 154:250])]
        if max(left, right) < 0.75 or min(left, right) > 0.36:
            return
        sign = 1 if right > left else -1
        orientation.append(sign)
        if len(orientation) > 1 and sign == orientation[0]:
            return
        result = _ridges(signal, a.time, sign)
        if not result:
            return
        t, early, late = result
        for i, x in enumerate((early, late)):
            fitted = _arch(t, x, a.time, b.time, 8 - a.width // 2)
            if fitted is None:
                return
            curves[i].append(a)
            for u, x0 in fitted:
                curves[i].append(Action(float(u), round(a.lane + sign * x0), a.width, True))
    return curves, orientation[0]


def shared_arcs(high, paths, actions, scale, sample):
    """Pair two overlapping loops between three successive shared bars."""
    if not sample:
        return
    for starts, bars, ends in _arch_groups(paths, actions):
        # Real stems identify the active entries in the center. A plain
        # up arrow under a bar does not own the rail passing through it.
        t = np.array([row[0][1].time for row in starts])
        step = np.median(np.diff(t))
        times = t[0] + step * np.arange(5)
        if np.max(abs(times[:4] - t)) > 0.008 or max(abs(b.time - times[4]) for b in ends) > 0.01:
            continue
        arcs = [replace(b, time=float(u)) for b, u in zip(bars, times[1:4])]
        fan = [replace(q, time=float(times[4])) for q in ends]
        rays = [(m, arcs[0]) for _, m in starts[0]] + [(arcs[-1], q) for q in fan]
        if any((chords._support(high, a, b, scale) or (0,))[0] < 0.75 for a, b in rays):
            continue
        data = sample(arcs[0].time, arcs[-1].time)
        parsed = _curves(*data, arcs)
        if not parsed:
            continue
        curves, sign = parsed
        for j, (p, _) in enumerate(starts[0]):
            p.air_height = 80
            p.air_path = curves[j] + [arcs[2], fan[j + 1]]
        for i in (1, 2, 3):
            p = starts[i][0][0]
            p.air_height = 80
            if i == 1:
                p.air_path = arcs[1:] + [fan[-1 if sign > 0 else 0]]
            elif i == 2:
                p.air_path = []
            else:
                bend = replace(arcs[-1], control=True, time=arcs[-1].time + 0.003)
                p.air_path = [bend, fan[0 if sign > 0 else -1]]


def folding_arms(high, ps, boxes, scale):
    """Trace four separate rays to a shared, silent end over a central CRUSH."""
    chords = defaultdict(list)
    for p in ps:
        a = p.head
        if (
            p.points
            or p.air_path
            or a.air != "S"
            or a.air_height != 80
            or a.stem_confidence < 0.7
            or a.air_curve
            or a.width != 4
            or a.exterior
            or a.timeline
        ):
            continue
        chords[a.time].append(p)
    for t, group in chords.items():
        group.sort(key=lambda p: p.head.lane)
        if [p.head.lane for p in group] != [0, 4, 8, 12]:
            continue
        ends = [
            b
            for b in boxes
            if not b.timeline
            and 0.16 < b.time - t < 0.9
            and b.height == 80
            and b.lane == 6
            and b.width == 4
        ]
        if len(ends) != 1:
            continue
        b = ends[0]
        ts = np.linspace(t + 0.009, b.time - 0.017, 96)
        y = np.rint((ts - 0.0071 * scale) * HZ).astype(int)
        if y[0] < 0 or y[-1] >= len(high):
            continue
        blue, g, r = np.moveaxis(high[y].astype(float), 2, 0)
        light = g - np.maximum(blue, r)
        sym = gaussian_filter1d(np.minimum(light[:, :128], light[:, :127:-1]), 1, axis=1)
        pts = []
        for stamp, l in zip(ts, sym, strict=True):
            idx = find_peaks(l, height=13, prominence=10, distance=9)[0]
            if len(idx) != 2:
                continue
            ix = (idx[:, None] + np.arange(-4, 5)).clip(0, 127)
            weights = np.maximum(l[ix] - 8, 0)
            x = (weights * (ix + 0.5)).sum(1) / weights.sum(1) / COL
            pts.append([stamp, *x])
        if len(pts) < 65:
            continue
        series = np.array(pts)
        tt = series[:, 0]
        center = np.abs(tt - (t + b.time) / 2) < 0.12 * (b.time - t)
        if (
            center.sum() < 10
            or np.median(series[center, 1]) > 0.8
            or abs(np.median(series[center, 2]) - 2) > 0.3
        ):
            continue

        for j in (0, 1):
            x = series[:, j + 1]
            a = group[j].head
            width = np.minimum(4, 2 * x)
            line = contours.fit(a, b, tt, x, width)
            controls = [Action(m.time, m.lane, m.width, True, 80) for m in [*line, b]]
            for side in (j, 3 - j):
                p = group[side]
                p.air_path = (
                    controls
                    if side == j
                    else [replace(q, lane=16 - q.lane - q.width) for q in controls]
                )
                p.inferred_rail = True
                p.air_height = 80
