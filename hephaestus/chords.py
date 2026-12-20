"""Assign visible airborne branches to the ground paths that meet at a cap."""

from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.signal import find_peaks

from . import elevation, volume
from .air import Action
from .paths import _center
from .projection import COL, HZ


def _anchor(p):
    return p.points[-1] if p.points else p.head


def _span(m):
    return m.lane, m.width


def _fit(high, head, row, scale):
    stop = np.mean([a.time for a in row])
    start = head.time
    dt = stop - start
    n = min(240, max(24, round(dt * 100)))
    u = np.linspace(0.055, 0.96, n)
    t = start + dt * u - 0.0071 * scale
    if t[0] < 0 or t[-1] * HZ >= len(high) - 1:
        return
    b, g, r = np.moveaxis(high[np.rint(t * HZ).astype(int)].astype("f"), 2, 0)
    green = g - np.maximum(b, r)
    cyan = np.minimum(g, b) - r
    raw = np.maximum(green, cyan * 0.82)
    heat = np.minimum(1, np.maximum(0, (raw - 8) / 42))
    z = cv2.GaussianBlur(heat, (5, 1), 0.85)
    # Estimate the duration of the fixed stem before the outer lines split.
    origin = _center(head)
    target = np.array([_center(q) for q in row])
    lag = np.arange(0, 0.88, 0.005)
    frac = np.maximum(0, (u[None, :] - lag[:, None]) / (1 - lag[:, None]))
    x = origin + frac[:, :, None] * (target - origin)
    iy = np.arange(n)[None, :, None]
    ix = np.rint(x * COL - 0.5).astype(int)
    if ix.min() < 0 or ix.max() >= z.shape[1]:
        return
    body = z[iy, ix]
    flank = (z[iy, (ix + 6).clip(0, z.shape[1] - 1)] + z[iy, (ix - 6).clip(0, z.shape[1] - 1)]) * 0.5
    score = (body - 0.28 * flank).mean((1, 2))
    score -= lag * 0.025
    j = np.argmax(score)
    separate = frac[j] > 0.52
    if separate.sum() < 3:
        return
    return (
        float(score[j]),
        float(lag[j]),
        float(body[j].mean(0).min()),
        float(body[j, separate].mean(0).min()),
    )


def _edge_caps(high, row):
    """A release cropped against the rail border can lose the outer bevel."""
    if not all(a.control and a.width == row[0].width for a in row):
        return row
    t = row[0].time
    j = round(t * HZ)
    width = row[0].width
    if j < 8 or j + 4 >= len(high) or width > 4:
        return row
    if any(q.lane < width or q.lane + q.width > 16 - width for q in row):
        return row
    extra = []
    for lane in (0, 16 - width):
        x = lane * COL + 3
        b, g, r = np.moveaxis(high[j - 8 : j + 4, x : x + width * COL - 6].astype("i2"), 2, 0)
        purple = (b > 155) & (r > 88) & (r - g > 30) & (b - r > 21)
        if np.sum(purple.mean(1) > 0.70) < 3:
            return row
        extra.append(Action(t, lane, width, True))
    return [extra[0], *row, extra[1]]


def _candidates(high, paths, actions):
    rows = []
    for q in actions:
        if not rows or q.time - rows[-1][0].time > 0.012:
            rows.append([])
        rows[-1].append(q)
    groups = defaultdict(list)
    for p in paths:
        a = _anchor(p)
        if (
            a.exterior
            or a.air not in ("", "S")
            or a.height_edits
            or a.air_curve
            or a.air_height not in (None, 80)
            or p.air_height != 80
            or any(q.height != 80 for q in p.air_path)
            or a.inferred_duration
        ):
            continue
        if a.kind not in ("s_end", "h_end", "ex", "tap"):
            continue
        groups[round(a.time * HZ / 2), a.lane, a.width].append(p)
    for group in groups.values():
        if len(group) < 2 or not any(_anchor(q).air == "S" for q in group):
            continue
        head = _anchor(group[0])
        real = [p for p in group if not p.inferred_parent]
        n = max(len(real), sum(bool(p.air_path) for p in group))
        if n < 2:
            continue
        for available in rows:
            if not 0.18 < available[0].time - head.time < 6:
                continue
            row = _edge_caps(high, available) if n >= 4 and len(available) == n - 2 else available
            if len(row) != n:
                continue
            if abs(np.mean([_center(q) for q in row]) - _center(head)) > 1.5:
                continue
            if max(_center(z) for z in row) - min(_center(z) for z in row) < 1.7:
                continue
            if len({a.control for a in row}) != 1:
                continue
            yield group, real, head, row


def shared(high, paths, actions, scale):
    """Prefer existing simultaneous parents to duplicate inferred slides."""
    removed = set()
    used = set()
    for group, real, head, row in _candidates(high, paths, actions):
        if any(id(p) in used for p in group):
            continue
        if not real:
            continue
        fit = _fit(high, head, row, scale)
        if fit is None:
            continue
        score, delay, weak, after = fit
        if score < 0.52 or weak < 0.56 or after < 0.47:
            continue
        if any(any(not a.control and abs(a.time - row[0].time) > 0.022 for a in p.air_path) for p in group):
            continue
        if any(p.air_path and p.air_path[-1].time > row[0].time + 0.03 for p in group):
            continue
        ordered = real + [p for p in group if p.inferred_parent]
        selected = ordered[: len(row)]
        cost = np.empty((len(row), len(row)))
        for i, p in enumerate(selected):
            for j, a in enumerate(row):
                cost[i, j] = abs(_center(p.head) - _center(a)) + 0.05 * abs(p.head.width - a.width)
                if _span(a) == _span(head) and _anchor(p).air != "S":
                    cost[i, j] += 60
        ix, iy = linear_sum_assignment(cost)
        for i, j in zip(ix, iy):
            a = row[j]
            p = selected[i]
            m = _anchor(p)
            chain = []
            if delay > 0.017 and _span(m) != _span(a):
                chain = [Action(m.time + (a.time - m.time) * delay, m.lane, m.width, True)]
            p.air_path = chain + [a]
            p.air_height = 80
        removed.update(id(p) for p in ordered[len(row) :])
        used.update(id(p) for p in group)
    paths[:] = [p for p in paths if id(p) not in removed]


def _times(tt, v, span, rough, duration):
    def residual(knots):
        times = np.r_[0, knots]
        gap = np.diff(times)
        return np.r_[
            np.interp(tt, times, np.r_[0, span]) - v,
            np.minimum(0, np.diff(gap)) * 6,
            np.minimum(0, gap - 0.01) * 25,
            np.diff(gap) * 1.8,
        ]

    fit = least_squares(residual, rough, loss="soft_l1", f_scale=0.08, max_nfev=55)
    if (
        np.median(abs(residual(fit.x))) > 0.13
        or fit.x[0] < 0.01
        or fit.x[-1] >= duration + 0.005
        or (np.diff(fit.x) < 0.01).any()
    ):
        return
    return fit.x


def _turns(first, side, ends, high, scale):
    n = len(ends)
    t0 = first.time
    duration = min(q.time for q in ends) - t0
    if duration < 0.32 or duration > 3:
        return
    old = _center(first)
    xx = np.array([_center(q) for q in ends])
    if min(side * (xx - old)) < 0.9 or max(side * (xx - old)) > 10.1:
        return
    t = np.arange(0.012, duration - 0.018, 0.005)
    rows = np.rint((t0 + t - 0.0071 * scale) * HZ).astype(int)
    if rows[0] < 0 or rows[-1] >= len(high):
        return
    mat = high[rows]
    b, g, r = np.moveaxis(mat.astype("f"), 2, 0)
    raw = g - np.maximum(b, r)
    # Resolve only rows with distinct ridges. A cluster at the start
    # will be constrained by the common origin and the slopes later on.
    profiles = []
    done = []
    for i, image in enumerate(raw):
        ix = find_peaks(image, height=24, prominence=18, distance=7)[0]
        x = (ix + 0.5) / COL
        ok = (side * (x - old) > -0.26) & (side * (x - xx[-1]) < 0.29)
        ix = ix[ok][::side]
        if len(ix) != n:
            continue
        c = (ix[:, None] + np.arange(-5, 6)).clip(0, len(image) - 1)
        weight = np.maximum(image[c] - 12, 0)
        center = (np.sum(c * weight, 1) / np.maximum(np.sum(weight, 1), 0.1) + 0.5) / COL
        done.append(i)
        profiles.append(center)
    if len(done) < 0.33 * len(t):
        return
    tt = t[done]
    points = np.stack(profiles)
    if np.abs(np.median(points[-8:], axis=0) - xx).max() > 0.21:
        return
    branches = []
    for q, x0, obs in zip(ends, xx, points.T):
        drift = side * (x0 - old)
        dx = round(drift)
        v = side * (obs - old)
        if abs(dx - drift) > 0.05:
            return
        if q.time > t0 + duration + 0.02:
            tail = high[
                round((t0 + duration) * HZ) : round(q.time * HZ) : 7,
                round(x0 * COL) - 2 : round(x0 * COL) + 2,
            ]
            b, g, r = np.moveaxis(tail.astype("i2"), 2, 0)
            if np.mean((g - np.maximum(b, r)).max(1) > 22) < 0.68:
                return
        span = np.arange(1, dx + 1)
        rough = np.interp(span - 0.018, np.maximum.accumulate(v), tt)
        # Initialize the unresolved portion near the head.
        limit = next((i for i, x in enumerate(rough) if x > tt[0] + 0.02), len(rough) - 1)
        if limit > 0:
            rough[:limit] = np.arange(1, limit + 1) * rough[limit] / (limit + 1)
        fit = _times(tt, v, span, rough, duration)
        if fit is None:
            return
        branch = [
            Action(t0 + float(u), first.lane + side * int(d), q.width, True)
            for u, d in zip(fit, span)
            if t0 + u < q.time - 0.02
        ]
        branches.append([*branch, q])
    return branches


def nested(high, paths, actions, scale):
    """Recover a set of widening rails with independent release times."""
    groups = defaultdict(list)
    for p in paths:
        m = _anchor(p)
        if (
            p.kind.endswith("slide")
            and m.kind == "s_end"
            and not p.inferred_parent
            and p.air_height == 80
            and all(q.height == 80 for q in p.air_path)
        ):
            groups[round(m.time * HZ / 2), m.lane, m.width].append(p)
    for parents in groups.values():
        if len(parents) < 2:
            continue
        a = _anchor(parents[0])
        if (
            a.exterior
            or a.width > 6
            or not any(_anchor(p).air == "S" for p in parents)
            or any(
                _anchor(p).height_edits or _anchor(p).air_curve or _anchor(p).air not in ("S", "")
                for p in parents
            )
        ):
            continue
        for side in (-1, 1):
            if side * (_center(a) - 8) < 0:
                continue
            ends = sorted(
                [
                    q
                    for q in actions
                    if q.width == a.width
                    and 0.32 < q.time - a.time < 6
                    and side * (_center(q) - _center(a)) > 0.8
                ],
                key=lambda q: q.time,
            )
            if not ends or not ends[0].control:
                continue
            chosen = [ends[0]]
            for q in ends[1:]:
                if side * (_center(q) - _center(chosen[-1])) < 0.65 or q.time - chosen[-1].time < 0.11:
                    break
                chosen.append(q)
                if not q.control:
                    break
            if len(chosen) < len(parents) or len(chosen) > len(parents) + 1:
                continue
            tracks = _turns(a, side, chosen, high, scale)
            if not tracks or any(
                p.air_path and p.air_path[-1].time > chosen[-1].time + 0.03 for p in parents
            ):
                continue
            first = min(parents, key=lambda p: p.head.time)
            if len(tracks) > len(parents):
                extra = replace(first, inferred_parent=True)
                paths.append(extra)
                parents.append(extra)
            for p, ts in zip(parents, tracks):
                p.air_path = ts
                p.air_height = 80
            break


def _support(high, start, finish, scale):
    dt = finish.time - start.time
    n = max(8, min(155, round(dt * 110)))
    u = np.linspace(0.09, 0.91, n)
    y = start.time + dt * u - 0.0071 * scale
    ys = np.rint(y * HZ).astype(int)
    if ys[0] < 0 or ys[-1] >= len(high):
        return
    x = _center(start) + (_center(finish) - _center(start)) * u
    center = np.rint(x * COL - 0.5).astype(int)
    ix = (center[:, None] + np.arange(-10, 11)).clip(0, high.shape[1] - 1)
    im = high[ys[:, None], ix]
    b, g, r = np.moveaxis(im.astype("f"), 2, 0)
    green = g - np.maximum(b, r)
    aqua = np.minimum(g, b) - r
    violet = np.minimum(b, r) - g
    red = r - np.maximum(b, g)
    sig = np.stack([green, aqua, violet, red])
    mid = sig[:, :, 8:13].max(2)
    base = np.maximum(sig[:, :, :4].mean(2), sig[:, :, -4:].mean(2))
    signal = np.clip((mid - 11) / 32, 0, 1)
    contrast = np.clip((mid - base - 6) / 29, 0, 1)
    score = signal * (0.34 + 0.66 * contrast)
    values = score.mean(1)
    # Require terminal and initial support as well as a continuous body.
    j = int(np.argmax(values))
    lo = max(3, n // 5)
    return (
        values[j],
        score[j, :lo].mean(),
        score[j, -lo:].mean(),
        np.mean(score[j] > 0.38),
        signal[j].mean(),
        contrast[j].mean(),
    )


def _observations(sky, elevated):
    acts = list(sky)
    for m in elevated:
        if m.confidence < 0.8 or abs(m.level - 5) > 0.17:
            continue
        if not any(abs(q.time - m.time) < 0.018 and abs(_center(q) - _center(m)) < 0.55 for q in acts):
            acts.append(Action(float(m.time), int(m.lane), int(m.width)))
    return sorted(acts, key=lambda q: q.time)


def _available(paths, a):
    return not any(
        abs(m.time - a.time) < 0.02
        and abs(m.height - a.height) < 6
        and abs(_center(m) - _center(a)) < 0.4
        and abs(m.width - a.width) < 2
        for p in paths
        for m in p.air_path
    )


def _continue_paths(paths, high, observed, scale):
    pending = [q for q in observed if _available(paths, q)]
    groups = []
    for q in pending:
        if not groups or q.time - groups[-1][0].time > 0.016:
            groups.append([])
        groups[-1].append(q)
    owners = [
        p
        for p in paths
        if not p.head.exterior
        and not _anchor(p).air_curve
        and not _anchor(p).height_edits
        and _anchor(p).air in ("S", "H")
        and not p.inferred_parent
    ]
    for row in groups:
        time = row[0].time
        candidates = []
        for p in owners:
            a = _anchor(p)
            if p.air_path:
                m = p.air_path[-1]
                if m.control or m.height != 80:
                    continue
            else:
                if a.air_height not in (None, 80):
                    continue
                m = a
            if not 0.034 < time - m.time < 3.5:
                continue
            candidates.append((m, p))
        if not candidates:
            continue
        cost = np.ones((len(row), len(candidates) + len(row)))
        valid = {}
        for i, (m, p) in enumerate(candidates):
            for j, a in enumerate(row):
                dx = abs(_center(a) - _center(m))
                dt = a.time - m.time
                dw = abs(a.width - m.width)
                if _anchor(p).air == "H" and (dw or dx):
                    continue
                if dx > 3 + dt * 65:
                    continue
                val = _support(high, m, a, scale)
                if val is None:
                    continue
                light, old, end, vis, sig, contrast = val

                if min(old, end) < 0.39 or light < 0.60 or vis < 0.62 or contrast < 0.55:
                    continue
                score = (
                    light
                    + 0.17 * (old + end)
                    + 0.1 * (vis + sig)
                    - 0.011 * dx
                    - 0.042 * dw
                    - 0.085 * np.log1p(dt)
                )
                if a.control:
                    score -= 0.03
                if score < 0.79:
                    continue
                valid[j, i] = p
                cost[j, i] = 1 - score
        for j, i in zip(*linear_sum_assignment(cost)):
            if (j, i) not in valid:
                continue
            p = valid[j, i]
            target = row[j]
            p.air_path.append(target)
            if len(p.air_path) == 1:
                p.air_height = 80


def _rhythmic(paths, high, bars, scale):
    if len(bars) < 3:
        return
    times = np.array([q.time for q in bars])
    options = []
    for p in paths:
        m = _anchor(p)
        if (
            m.air != "S"
            or m.air_curve
            or m.height_edits
            or p.air_height != 80
            or p.head.exterior
            or p.inferred_parent
        ):
            continue
        if any(a.height != 80 for a in p.air_path):
            continue
        lo, hi = np.searchsorted(times, (m.time + 0.066, m.time + 1))
        for q in bars[lo:hi]:
            period = q.time - m.time
            if q.control:
                continue
            row = []
            scores = []
            active = m
            for n in range(1, 26):
                t = m.time + n * period
                i, j = np.searchsorted(times, (t - 0.016, t + 0.016))
                cand = []
                for a in bars[i:j]:
                    if abs(_center(active) - _center(a)) > 3 + 61 * period:
                        continue
                    val = _support(high, active, a, scale)
                    if val is None:
                        continue
                    light, old, end, vis, _, contrast = val
                    if light < 0.6 or min(old, end) < 0.25 or vis < 0.58 or contrast < 0.5:
                        continue
                    cand.append((light + 0.1 * (old + end), a))
                if not cand:
                    break
                v, cur = max(cand, key=lambda a: a[0])
                row.append(cur)
                scores.append(v)
                active = cur
                if cur.control:
                    break
                period = (cur.time - m.time) / n
            if len(row) < 3 or min(scores) < 0.7 or np.mean(scores) < 0.95:
                continue
            used = [q for q in p.air_path if not q.control]
            if len(used) >= len(row) or (used and used[-1].time > row[-1].time + 0.018):
                continue
            if any(
                not any(abs(a.time - z.time) < 0.02 and _span(a) == _span(z) for z in row) for a in used
            ):
                continue
            options.append((len(row) + np.mean(scores), p, row))
    seen = set()
    for _, p, row in sorted(options, reverse=True, key=lambda p: p[0]):
        if id(p) in seen or any(id(q) in seen for q in row):
            continue
        overlaps = []
        t0 = _anchor(p).time
        for other in paths:
            if other is p or not other.air_path:
                continue
            index = next(
                (
                    j
                    for j, a in enumerate(other.air_path)
                    if any(abs(a.time - q.time) < 0.018 and _span(a) == _span(q) for q in row)
                ),
                None,
            )
            if index is not None:
                overlaps.append((other, index))
        # A mistaken bridge may have continued past the next visible start.
        if any(
            _anchor(q).time > t0 - 0.015
            or q.air_path[-1].time > row[-1].time + 0.018
            or _anchor(q).height_edits
            or _anchor(q).air_curve
            or not any(a.time < t0 and not a.control for a in q.air_path[:i])
            for q, i in overlaps
        ):
            continue
        for q, i in overlaps:
            while i > 0 and q.air_path[i - 1].control:
                i -= 1
            q.air_path = q.air_path[:i]
        p.air_path = row
        seen.add(id(p))
        seen.update(map(id, row))


def continue_bars(high, paths, actions, elevated, scale):
    """Attach previously unclaimed bars with a visible, color-consistent stroke."""
    rows = _observations(actions, elevated)
    _rhythmic(paths, high, rows, scale)
    _continue_paths(paths, high, rows, scale)


def _paired_starts(paths):
    groups = defaultdict(list)
    for p in paths:
        m = _anchor(p)
        if m.air != "S" or m.air_curve or m.height_edits or p.air_path or p.head.exterior:
            continue
        groups[round(m.time * 150)].append(p)
    for group in groups.values():
        for p in group:
            a = _anchor(p)
            if _center(a) >= 7 or a.width > 8:
                continue
            right = next(
                (
                    q
                    for q in group
                    if _anchor(q).width == a.width
                    and _center(_anchor(q)) + _center(a) == 16
                    and _anchor(q).air_height == a.air_height
                ),
                None,
            )
            if right is not None:
                yield p, right


def _crossings(v, start, left, z0, seeds):
    options = {}
    for t, x, w, z in seeds:
        if not 0.35 < t - start < 7.5 or z < 6.3 or z > 11.2:
            continue
        # An extreme motion estimate from few frames may be off by a lane.
        for zz in range(max(6, round(z) - 1), min(11, round(z) + 1) + 1):
            center = abs(x + w / 2 - 8) + 8
            for c in np.arange(max(9.0, center - 0.5), min(15.51, center + 0.501), 0.5):
                for thickness in range(1, min(16, round((16 - c) * 2)) + 1):
                    if abs(thickness - w) > 1 or (int(c * 2) - thickness) % 2:
                        continue
                    key = (round(t, 2), c, zz, thickness)
                    if key not in options:
                        options[key] = t - 0.039 * (zz - z)
    if not options:
        return
    centers = np.array([q[1] for q in options])
    levels = np.array([q[2] for q in options])
    w = np.array([q[3] for q in options])
    trial = np.arange(-0.024, 0.025, 0.003)
    times = np.array(list(options.values()))[:, None] + trial
    t = times.ravel()
    e = np.repeat(centers, len(trial))
    z = np.repeat(levels, len(trial))
    width = np.repeat(w, len(trial))
    sa = elevation.focus(v, t, e - width / 2, width, z)
    sb = elevation.focus(v, t, 16 - e - width / 2, width, z)
    score = (sa + sb) * 0.5
    score = score.reshape(len(w), len(trial))
    burst = np.max(score, axis=1)
    ok = burst > 37
    if not ok.any():
        return
    ti = times[np.arange(len(times)), np.argmax(score, 1)]
    endpoints = np.column_stack([ti[ok], centers[ok], levels[ok]])
    wt = w[ok]
    la = volume.line_score(v, start, left, z0, endpoints, 48)
    ends = endpoints.copy()
    ends[:, 1] = 16 - ends[:, 1]
    lb = volume.line_score(v, start, 16 - left, z0, ends, 48)
    metric = (la[:, 0] + lb[:, 0]) * 0.35 + 0.0025 * burst[ok] + 0.15 * np.minimum(la[:, 1], lb[:, 1])
    for i in np.argsort(-metric)[:3]:
        yield endpoints[i], wt[i], burst[ok][i], la[i], lb[i], metric[i]


def elevated_crossings(view, paths):
    """Revisit high pink lips whose short visible approach defeated the bar detector."""
    pairs = list(_paired_starts(paths))
    if not pairs or not len(view.boxes):
        return
    seeds = elevation._seeds(view.field, view.boxes)
    for p, q in pairs:
        a = _anchor(p)
        z0 = 5 if a.air_height is None else 1 + a.air_height / 20
        for (t, x, z), width, peak, la, lb, _ in _crossings(view, a.time, _center(a), z0, seeds):
            # Require independent projected support on both arms, over
            # their whole span as well as the final approach to the bar.
            if min(la[0], lb[0]) < 0.77 or min(la[1], lb[1], la[4], lb[4]) < 0.77:
                continue
            if min(la[3], lb[3]) < 0.52 or peak < 45:
                continue
            sync = [note.head.time for note in paths if abs(note.head.time - t) < 0.009]
            t = float(min(sync, key=lambda u: abs(t - u)) if sync else t)
            for path, center in ((p, x), (q, 16 - x)):
                path.air_height = round((z0 - 1) * 20)
                path.air_path = [
                    Action(t, round(center - width / 2), int(width), False, round((z - 1) * 20))
                ]
            break
