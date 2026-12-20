"""Use residual green rails to resolve shared paths and unjudged terminations."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.optimize import least_squares, linear_sum_assignment

from . import counter
from . import volume as evidence
from .air import Action, _center
from .airpaths import propagate
from .airview import LANES, LEVELS, volume
from .projection import HZ


def _anchor(p):
    return p.points[-1] if p.points else p.head


def _green(high):
    b, g, r = cv2.split(high)
    return cv2.subtract(g, cv2.max(b, r))


def _control(t, x, w):
    x2 = min(31, max(1, round(x * 2)))
    if w % 2 != x2 % 2:
        w = max(1, w - 1)
    w = min(w, x2, 32 - x2)
    return Action(float(t), int((x2 - w) // 2), int(w), True)


def _rise(view, m):
    """Estimate an unjudged climb near the optical axis from the reciprocal projected width."""
    if abs(_center(m) - 8) > 0.1 or m.width > 6:
        return
    t = view.times
    first = np.searchsorted(t, m.time + 0.055)
    stop = np.searchsorted(t, m.time + 7.0)
    if stop - first < 17:
        return
    y = np.arange(65, 169, 12)
    values = view.signal[first:stop, y, 60:196] > 23
    center = np.mean(values[:, :, 66:70], axis=(1, 2))
    off = np.flatnonzero((center[1:] < 0.34) & (center[:-1] < 0.34))
    if not len(off) or off[0] < 14:
        return
    n = off[0]
    if center[:n].mean() < 0.84:
        return
    # Count the contiguous green area at each height as it approaches the camera.
    half1 = values[:n, :, 68:]
    half2 = values[:n, :, 67::-1]
    left = np.sum(np.logical_and.accumulate(half2, axis=2), axis=2)
    right = np.sum(np.logical_and.accumulate(half1, axis=2), axis=2)
    width = np.median((left + right) / (120 + 3 * y), axis=1)
    if min(width) <= 0 or np.ptp(width) < 1e-6:
        return
    dt = t[first : first + n] - m.time
    inv = 1 / width
    a, b = np.polyfit(dt, inv, 1)
    if a >= 0 or np.corrcoef(dt, inv)[0, 1] > -0.88:
        return
    tail = (t[first + n - 1] + t[first + n]) * 0.5
    ratio = (a * (tail - m.time) + b) / b
    if ratio > 0.46 or ratio < -0.18:
        return
    start = m.air_height or 80
    # The far part of a slender stem is only a few pixels wide. Use the
    # resolved near part to estimate the last height, after checking that
    # the whole approach is coherent.
    k = min(n, round(0.85 / np.median(np.diff(dt))))
    slope, intercept = np.polyfit(dt[-k:], inv[-k:], 1)
    if slope < 0 and intercept > 0:
        near = (slope * (tail - m.time) + intercept) / intercept
        if 0 < near < ratio:
            ratio = near
    end = round((14.68 * (1.0 - max(0, ratio)) + start / 20 * max(0, ratio)) * 20)
    # A lifted tail stays in view after its timestamp. Invert the calibrated
    # perspective at the judgment line instead of using its last visible PTS.
    field = view.field
    depth = field.judge_y + field.base / field.slope
    tail -= field.seconds * (49.3 / depth - 0.0077) * end / 20
    if tail > m.time:
        return start, [Action(float(tail), m.lane, m.width, True, end)]


def _sweep(high, m):
    """Follow a straight strand across a chord to the collective cutoff."""
    y = round(m.time * HZ)
    start = y + 10
    end = min(len(high), y + HZ * 6)
    if m.air_height not in (80, None) or end - start < 110:
        return
    sub = high[start:end]
    fg = _green(sub)
    n = np.flatnonzero(np.convolve((fg.max(1) > 17).astype("f"), np.ones(35), mode="valid") < 4)
    if not len(n) or n[0] < 115:
        return
    duration = int(n[0])
    finish = (start + duration + 3) / HZ
    dt = finish - m.time
    # Search for parallel straight lines, sampling each candidate through time.
    samples = np.linspace(0.055, 0.963, max(22, round(dt * 76)))
    x = np.arange(1, 32) / 2
    lanes = _center(m) + (x[:, None] - _center(m)) * samples
    tt = np.rint((duration + 13) * samples).astype(int) - 10
    xx = np.rint(lanes * 16 - 0.5).astype(int)
    z = cv2.dilate(fg, np.ones((3, 5), np.uint8))[tt.clip(0, len(fg) - 1), xx]
    confidence = np.minimum(1, z / 46).mean(1)
    hit = (z >= 18).mean(1)
    i = confidence.argmax()
    target = x[i]
    if confidence[i] < 0.69 or hit[i] < 0.87:
        return
    # A short span needs a visible cap. For longer spans require the
    # sustained support and joint cutoff checked above.
    col = round(16 * target)
    band = high[start + duration - 13 : start + duration + 21]
    b, g, r = np.moveaxis(band.astype(int), 2, 0)
    purple = (np.minimum(r, b) - g > 20) & (b > 76) & (r > 38)
    strength = purple[:, max(0, col - 7) : col + 7].mean(1)
    if not len(strength):
        return
    if max(strength) < 0.55 and duration < 350:
        return
    if max(strength) > 0.58:
        s = np.flatnonzero(strength > 0.52)
        if s[-1] - s[0] < 19:
            finish = (start + duration - 13 + np.median(s)) / HZ
    return _control(finish, target, m.width)


def _crossing(high, group):
    """Use complete strokes for simultaneous unjudged endpoints.

    A nearest-endpoint match can make both rails bounce at an intersection.
    Require that the one-to-one straight assignment explains every strand.
    """
    heads = [_anchor(p) for p in group]
    ends = [p.air_path[-1] for p in group]
    if not all(z.control for z in ends) or ends[0].time - heads[0].time < 0.22:
        return False
    x = np.array([_center(z) for z in heads])
    y = np.array([_center(z) for z in ends])
    if len(set(x)) != len(x) or len(set(y)) != len(y):
        return False
    fraction = np.linspace(0.05, 0.95, 96)
    rows = np.rint((heads[0].time + (ends[0].time - heads[0].time) * fraction) * HZ).astype(int)
    ink = _green(high[rows.clip(0, len(high) - 1)])
    lines = x[:, None, None] * (1 - fraction) + y[None, :, None] * fraction
    columns = np.rint(lines * 16 - 0.5).astype(int)
    support = cv2.dilate(ink, np.ones((1, 5), np.uint8))[np.arange(len(rows)), columns]
    strength = np.minimum(1, support / 46).mean(2)
    a, b = linear_sum_assignment(-strength)
    if np.min(strength[a, b]) < 0.75 or np.min((support[a, b] >= 18).mean(1)) < 0.86:
        return False
    if strength[a, b].mean() < strength.diagonal().mean() + 0.12:
        return False
    for index, end in zip(a, b):
        group[index].air_path = [ends[end]]
    return True


def _ordered(high, group):
    """Resolve a synchronous chord using visible green ridges through brief mergers."""
    group.sort(key=lambda p: (_center(_anchor(p)), _center(p.air_path[-1])))
    first = _anchor(group[0]).time
    end = group[0].air_path[-1].time
    if end - first < 0.28:
        return
    N = len(group)
    starts = np.array([_center(_anchor(p)) for p in group])
    stops = np.array([_center(p.air_path[-1]) for p in group])
    if np.min(np.diff(stops)) < 0:
        return
    t = np.arange(first + 0.035, end - 0.035, 0.01)
    greenrail = _green(high[np.rint(t * HZ).astype(int).clip(0, len(high) - 1)])
    threshold = greenrail > 18
    adjacent = np.diff(np.pad(threshold.astype("i1"), ((0, 0), (1, 1))), axis=1)
    ranges = np.full((len(t), N), np.nan)
    full = 0
    for i, row in enumerate(adjacent):
        l = np.flatnonzero(row > 0)
        r = np.flatnonzero(row < 0)
        valid = (r - l >= 2) & (r - l <= 25)
        mid = (l[valid] + r[valid]) / 32
        if not len(mid) or len(mid) > N:
            continue
        if len(mid) == N:
            ranges[i] = mid
            full += 1
        elif len(mid) == 1 and N == 2:
            ranges[i] = mid[0]
        elif N == 4 and len(mid) == 3 and abs(mid[1] - 8) < 0.5:
            ranges[i] = mid[[0, 1, 1, 2]]
        elif N == 4 and len(mid) == 2 and mid[0] < 5 and mid[1] > 11 and i < 0.25 * len(t):
            ranges[i] = mid[[0, 0, 1, 1]]
    if full < 0.33 * len(t) or np.mean(np.isfinite(ranges[:, 0])) < 0.66:
        return
    if np.mean(np.ptp(ranges, axis=1) > 1.0) < 0.25:
        return
    plans = []
    before = []
    after = []
    for j, p in enumerate(group):
        source = _anchor(p)
        tail = p.air_path[-1]
        ok = np.isfinite(ranges[:, j])
        pos = ranges[ok, j]
        times = t[ok]
        if len(pos) < 10:
            return
        reference = [source] + p.air_path
        past = np.interp(times, [z.time for z in reference], [_center(z) for z in reference])
        rolling = median_filter(pos, 3, mode="nearest")
        if (
            max(abs(np.diff(rolling))) > 1.9
            or abs(pos[0] - starts[j]) > 1.9
            or abs(pos[-1] - stops[j]) > 2.6
        ):
            return
        curve = np.column_stack(
            [np.r_[first, times, end] * 23, np.r_[starts[j], gaussian_filter1d(rolling, 0.85), stops[j]]]
        ).astype("f")
        simpler = cv2.approxPolyDP(curve, 0.175, False).reshape(-1, 2)
        path = []
        for nt, nx in simpler[1:-1]:
            nt = float(nt) / 23
            u = (nt - first) / (end - first)
            width = round(source.width + (tail.width - source.width) * u)
            if 0.01 < nt - first and nt < tail.time - 0.01 and (not path or nt - path[-1].time > 0.008):
                path.append(_control(nt, float(nx), width))
        path.append(tail)
        plans.append(path)
        revised = np.interp(
            times, [source.time] + [n.time for n in path], [starts[j]] + [_center(n) for n in path]
        )
        before.extend(np.minimum(2, abs(pos - past)))
        after.extend(np.minimum(2, abs(pos - revised)))
    if (
        np.mean(before) < 0.15
        or np.mean(after) + 0.06 >= np.mean(before)
        or np.mean(after) > 0.7 * np.mean(before)
    ):
        return
    for p, items in zip(group, plans):
        p.air_path = items


def _joint_track(views, heads):
    """Follow two synchronized arcs through the height volume.

    The separation of the rails disambiguates many competing heights.
    """
    freq = 56
    h1, h2 = sorted(heads, key=_center)
    off = round(4 * (_center(h2) - _center(h1)))
    if off <= 2 or off >= len(LANES) or h1.width != h2.width:
        return
    first = h1.time
    times = np.arange(first + 0.014, min(views.times[-1] - 0.001, first + 6), 1 / freq)
    if len(times) < 28:
        return
    valid = (LANES[: len(LANES) - off] >= h1.width / 2 - 0.25) & (LANES[off:] <= 16 - h2.width / 2 + 0.25)
    if valid.sum() < 2:
        return
    scores = []
    for block in np.array_split(times, 1 + len(times) // 64):
        field = volume(views, block)
        both = np.sqrt(field[:, :, :-off] * field[:, :, off:])
        scores.append(both[:, :, valid])
        if np.any(uniform_filter1d(scores[-1].max((1, 2)), 7) < 0.2):
            break
    pixels = np.concatenate(scores)
    x = LANES[:-off][valid]
    t = times[: len(pixels)]
    response = pixels.max((1, 2))
    missing = np.flatnonzero(uniform_filter1d(response, 6) < 0.23)
    if not len(missing):
        return
    n = missing[0]
    if n < freq * 1.1:
        return
    t = t[:n]
    pixels = pixels[:n]
    level = 1 + (h1.air_height if h1.air_height is not None else 80) / 20
    state = 1.25 * abs(x[None] - _center(h1)) + 0.4 * abs(LEVELS[:, None] - level)
    history = []
    X = x * 0.117
    Z = LEVELS[:, None] * 0.058
    for p in pixels:
        state = propagate(propagate(state, X, 1), Z, 0) - p
        history.append(state)
    i, j = np.unravel_index(state.argmin(), state.shape)
    pts = []
    for a in range(len(t) - 1, -1, -1):
        pts.append([t[a], x[j], LEVELS[i], pixels[a, i, j]])
        if a:
            q = history[a - 1] + abs(X - X[j]) + abs(Z - Z[i])
            i, j = np.unravel_index(q.argmin(), state.shape)
    ts, xs, zs, p = np.array(pts[::-1]).T
    if p.mean() < 0.46 or np.mean(p > 0.34) < 0.76 or abs(xs[0] - _center(h1)) > 1.0:
        return
    if np.ptp(zs) < 1.75:
        return
    # Do not extend into the residual glow of a floor landing.
    if zs[-1] < 2:
        valid = np.flatnonzero((ts > ts[-1] - 0.105) & (zs >= 2))
        if len(valid):
            n = min(len(ts), int(valid[-1]) + 2)
            ts, xs, zs = ts[:n], xs[:n], zs[:n]
    return ts, xs, zs


def _paired_rises(views, paths):
    groups = defaultdict(list)
    for p in paths:
        m = _anchor(p)
        if (
            m.air == "S"
            and m.air_height in (None, 80)
            and (not p.air_path or (len(p.air_path) == 1 and p.air_path[0].control))
        ):
            groups[m.time, m.width].append(p)
    for group in groups.values():
        if len(group) != 2:
            continue
        a, b = sorted(group, key=lambda p: _center(_anchor(p)))
        x1, x2 = _center(_anchor(a)), _center(_anchor(b))
        if x2 - x1 < 1 or bool(a.air_path) != bool(b.air_path):
            continue
        if a.air_path and abs(a.air_path[0].time - b.air_path[0].time) > 0.05:
            continue
        trajectory = _joint_track(views, [_anchor(a), _anchor(b)])
        if trajectory is None:
            continue
        times, centers, heights = trajectory
        if a.air_path and abs(times[-1] - a.air_path[0].time) > 0.11:
            continue
        points = np.column_stack((gaussian_filter1d(centers, 0.6), gaussian_filter1d(heights, 0.6)))
        # Keep bends in the height profile even when the lane is constant.
        keep = {len(points) - 1}
        spans = [(0, len(points) - 1)]
        while spans:
            i, j = spans.pop()
            if j - i < 2:
                continue
            v = (times[i + 1 : j] - times[i]) / (times[j] - times[i])
            line = points[i] + v[:, None] * (points[j] - points[i])
            gap = np.linalg.norm(points[i + 1 : j] - line, axis=1)
            k = int(gap.argmax())
            if gap[k] < 0.38:
                continue
            k += i + 1
            keep.add(k)
            spans.extend([(i, k), (k, j)])
        for p, shift in [(a, 0), (b, x2 - x1)]:
            curve = []
            for i in sorted(keep):
                pos = float(points[i, 0]) + shift
                level = float(points[i, 1])
                if i == len(points) - 1 and level < 2.05:
                    level = 1.0
                    if abs(_center(_anchor(p)) - pos) < 0.75:
                        pos = _center(_anchor(p))
                node = _control(times[i], pos, _anchor(p).width)
                node.height = round(20 * (level - 1))
                curve.append(node)
            p.air_height = 80
            p.air_path = curve
            p.inferred_rail = True


def _mirrored_curve(high, m):
    """Measure the two halves of a simultaneous, unjudged AIR flourish.

    The average gives a stable center under occlusion. Each half must also
    have its own green ridge all the way from the stem to a common cutoff.
    """
    y = round(m.time * HZ)
    pair = high[y : y + 3 * HZ]
    x = _center(m) * 16
    if len(pair) < 96 or not 5 < x < 124:
        return
    a, b = pair[:, :128], pair[:, -1:127:-1]
    blue, green, red = cv2.split(cv2.addWeighted(a, 0.5, b, 0.5, 0, dtype=cv2.CV_32F))
    ink = green - np.maximum(blue, red)
    contrast = green - (blue + red) * 0.5
    detail = contrast - cv2.blur(contrast, (17, 1))
    ink = cv2.blur(np.maximum(ink, detail + np.minimum(0, ink + 25)), (3, 5))
    trace = []
    missing = 0
    for i in range(6, len(ink), 3):
        lo, hi = max(0, round(x) - 7), min(128, round(x) + 8)
        row = ink[i, lo:hi]
        peak = row.max()
        if peak < 11:
            missing += 1
            if missing >= 4:
                break
            continue
        missing = 0
        weights = np.maximum(0, row - max(0, peak - 42)) ** 2
        x = float(np.dot(weights, np.arange(lo, hi) + 0.5) / weights.sum())
        trace.append((i, x / 16, peak))
    if len(trace) < 22 or missing < 4:
        return
    rows, centers, strength = np.array(trace).T
    if np.mean(strength > 36) < 0.65 or len(rows) * 3 < rows[-1] * 0.82:
        return
    centers = gaussian_filter1d(centers, 1)
    if abs(centers[0] - _center(m)) > 0.8 or np.quantile(abs(np.diff(centers)), 0.9) > 0.29:
        return
    ix = rows.astype(int), np.int32(centers * 16).clip(0, 127)
    if min(np.mean(_green(half)[ix] > 20) for half in (a, b)) < 0.6:
        return
    knots = cv2.approxPolyDP(np.column_stack((rows / 30, centers)).astype("f"), 0.134, False)
    return [_control(m.time + float(dt) / 20, float(x), m.width) for dt, x in knots.reshape(-1, 2)[1:]]


def refine(views, high, paths):
    groups = defaultdict(list)
    proposals = []
    for p in paths:
        m = _anchor(p)
        if m.air != "S" or m.air_curve:
            continue
        if p.air_path:
            if (
                p.air_height == 80
                and all(z.height == 80 and z.control for z in p.air_path[:-1])
                and p.air_path[-1].height == 80
            ):
                groups[round(m.time * HZ), round(p.air_path[-1].time * HZ)].append(p)
            continue
        rising = _rise(views, m)
        if rising:
            p.air_height, p.air_path = rising
            p.inferred_rail = True
        else:
            end = _sweep(high, m)
            if end is not None:
                proposals.append((p, end))
    for group in groups.values():
        if 2 <= len(group) <= 16 and _crossing(high, group):
            continue
        if 2 <= len(group) <= 4:
            _ordered(high, group)
    for p, end in proposals:
        # An overlapping earlier note can see the last one's trail. If there
        # is no independent end, keep only the later confident approach.
        if any(
            _anchor(q).time > _anchor(p).time + 0.02
            and abs(z.time - end.time) < 0.02
            and _center(z) == _center(end)
            for q, z in proposals
        ):
            continue
        p.air_path = [end]
        p.inferred_rail = True
    _paired_rises(views, paths)
    pairs = defaultdict(list)
    for p in paths:
        m = _anchor(p)
        if m.air == "S" and m.air_height in (None, 80) and not p.air_path:
            pairs[m.time].append(p)
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        left, right = sorted(pair, key=lambda p: _anchor(p).lane)
        a, b = _anchor(left), _anchor(right)
        if a.width != b.width or a.lane + b.lane + a.width != 16:
            continue
        trail = _mirrored_curve(high, a)
        if trail:
            left.air_path = trail
            right.air_path = [
                Action(q.time, 16 - q.lane - q.width, q.width, True) for q in trail
            ]
            left.inferred_rail = right.inferred_rail = True


def split_center(m, stack):
    """Keep both arms of a confirmed fork independently editable.

    A short hold under the visible EX accounts for the extra ground
    judgment. Its exact duration cannot be observed inside a video frame.
    """
    offset = 5 / HZ
    dt, x, w, z, _ = m.air_curve[0]
    root = replace(
        m,
        kind="exhold",
        air="",
        air_confidence=0,
        air_height=None,
        air_curve=(),
        hold_stack=stack,
        confidence=0.62,
        stem_confidence=0,
    )
    end = replace(
        m,
        time=m.time + offset,
        kind="h_end",
        hold_stack=stack,
        air_confidence=0.62,
        confidence=0.62,
        inferred_duration=True,
        air_curve=((dt - offset, 16 - x - w, w, z, True),),
    )
    return root, end


def _climb_height(v, pair, stop, dest):
    # A high fan can leave the camera long before its actual end. Fit the
    # visible portion on both sides, at the duration implied by the HUD.
    z = np.arange(10, 30.5, 0.5)
    scores = []
    for m, x in zip(pair, (dest, 16 - dest), strict=True):
        dst = np.column_stack((np.full_like(z, stop), np.full_like(z, x), z))
        value = evidence.line_score(
            v, m.time, _center(m), 1 + m.air_height / 20, dst, count=60
        )
        score = value[:, 0] + 0.23 * value[:, 1]
        score[(value[:, 4] < 0.35) | (value[:, 1] < 0.82)] = 0
        scores.append(score)
    winner = np.argmax(np.mean(scores, axis=0))
    if z[winner] >= 13 and min(s[winner] for s in scores) > 0.94:
        return round((z[winner] - 1) * 20)


def climbing_forks(views, markers, bpm):
    """Fit a split center between two lower, symmetric rising posts."""
    for center in list(markers):
        if (
            center.kind != "ex"
            or center.air != "S"
            or center.air_curve
            or center.exterior
            or not center.air_height
            or _center(center) != 8
        ):
            continue
        t = center.time
        sides = [
            q
            for q in markers
            if abs(q.time - t) < 0.012
            and q.air == "S"
            and q.width == center.width
            and not q.air_curve
            and not q.exterior
            and q.air_height is not None
            and q.air_height < center.air_height
            and q.stem_confidence > 0.8
        ]
        if len(sides) != 2:
            continue
        a, b = sorted(sides, key=_center)
        if (
            _center(a) >= 8
            or _center(a) + _center(b) != 16
            or a.air_height != b.air_height
        ):
            continue
        next_hit = min(
            (q.time for q in markers if q.time > t + 0.03), default=views.times[-1]
        )
        if not 1.3 < next_hit - t < 8:
            continue
        hits = counter.sequence(views)
        if counter.layers(views.times, hits, t, next_hit) != 4:
            continue
        first, last = np.searchsorted(views.times, [t + 0.48, next_hit - 0.06])
        jumps = np.flatnonzero(np.diff(hits[first:last]) > 1.5) + first + 1
        if len(jumps) < 4:
            continue
        times = views.times[jumps] - t
        period = np.median(np.diff(times))
        unit = 60 / bpm / max(1, round(60 / bpm / period))
        if abs(period - unit) > 0.025:
            continue
        dt = float((round(times[-1] / unit) + 1) * unit)
        if dt > next_hit - t + 0.025:
            continue
        outer = _climb_height(views, (a, b), t + dt, _center(a))
        inner = _climb_height(views, (center, center), t + dt, _center(a))
        if not outer or not inner:
            continue
        for q, lane, height in (
            (a, a.lane, outer),
            (b, b.lane, outer),
            (center, a.lane, inner),
        ):
            q.air_curve = ((t + dt - q.time, lane, q.width, height, True),)
            q.air_confidence = 0.62
        markers.extend(split_center(center, max(q.hold_stack for q in markers) + 1))
        markers.sort(key=lambda m: (m.time, m.lane))


def _slant(field, stamps, rows, m, duration, width, z0, z1):
    # Invert the green-line projection at a known image row. This keeps
    # a steep ascent measurable after its far end has left the camera.
    v = field.base / field.slope
    depth = field.judge_y + v
    y = rows + v - 0.15
    delay = (m.time - stamps) / field.seconds
    h0 = z0 - 1
    dz = z1 - z0
    den = 1 + 0.9888 * delay - 0.01 * h0
    slope = 0.9888 * duration / field.seconds - 0.01 * dz
    u = (depth - 50.1 * h0 - y * den) / (y * slope + 50.1 * dz)
    q = delay + u * duration / field.seconds
    pitch = field.slope * depth / np.maximum(0.58, 1 + 0.9943 * q - 0.00858 * (h0 + u * dz))
    x = _center(m) - 8
    edge = (8 - width / 2) if m.lane else width / 2 - 8
    return u, field.cx + pitch * (x + u * (edge - x)), q


def _side_samples(v, m, dt):
    # Use an approximate high ray to find the stripe. The fit uses
    # actual subpixel centroids, rather than the coarse height estimate.
    idx = np.flatnonzero((v.times > m.time - 0.36) & (v.times < m.time + 0.092))
    ii, y = np.meshgrid(idx, np.arange(5, 125, 2), indexing="ij")
    u, x, q = _slant(v.field, v.times[ii], y * 3 + 120, m, dt, 1, 5, 24)
    mask = (q > -0.1) & (u > 0.013) & (u < 0.37) & (x > 155) & (x < 1124)
    ii, y, x = ii[mask], y[mask], x[mask]
    cols = np.rint((x - 129.5) / 4).astype(int)[:, None] + np.arange(-6, 7)
    green = np.maximum(0, v.signal[ii[:, None], y[:, None], cols].astype("f") - 12)
    count = (green > 0).sum(1)
    ok = (count >= 2) & (count <= 8) & (green.max(1) > 40) & (green[:, 0] == 0) & (green[:, -1] == 0)
    center = (green * (cols * 4 + 129.5)).sum(1) / np.maximum(1, green.sum(1))
    ok &= abs(center - x) < 16
    if ok.sum() < 44 or np.unique(ii[ok]).size < 4 or np.ptp(y[ok]) < 41:
        return
    return v.times[ii[ok]], y[ok] * 3 + 120, center[ok]


def _shared_climb(v, heads, dt):
    samples = [_side_samples(v, m, dt) for m in heads]
    if any(sample is None for sample in samples):
        return

    def residual(values):
        errors = []
        for m, (t, y, observed) in zip(heads, samples, strict=True):
            _, x, _ = _slant(v.field, t, y, m, dt, *values)
            errors.append(x - observed)
        return np.concatenate(errors)

    # The starts may be misclassified several levels too high because
    # the rail is already rising in the first usable sample.
    fitted = least_squares(
        residual, [1.0, 5.0, 24.0], bounds=([0.25, 2, 12], [6, 8, 48]), loss="soft_l1", f_scale=1.1
    )
    if not fitted.success:
        return
    size, start, end = fitted.x
    width = round(size)
    z0 = round(start * 2) / 2
    z1 = round(end)
    if not 1 <= width < min(m.width for m in heads) or abs(size - width) > 0.32 or abs(z0 - start) > 0.20:
        return
    if z1 < 14 or z1 > 44:
        return
    for m, (t, y, obs) in zip(heads, samples, strict=True):
        _, x, _ = _slant(v.field, t, y, m, dt, width, z0, z1)
        if np.median(abs(x - obs)) > 1.55 or np.mean(abs(x - obs) < 3.2) < 0.8:
            return
    return width, round((z0 - 1) * 20), (z1 - 1) * 20


def alternating_climbs(view, paths):
    """Infer alternating rises ending at the next beat in a measured phrase."""
    rows = sorted(
        (
            p
            for p in paths
            if not p.points
            and p.head.air == "S"
            and not p.head.exterior
            and not p.head.inferred_duration
            and not p.head.air_curve
            and not p.head.timeline
            and p.head.width >= 2
            and p.head.lane in (0, 16 - p.head.width)
        ),
        key=lambda p: p.head.time,
    )
    run = []
    for left, right in pairwise(rows):
        a, b = left.head, right.head
        delta = b.time - a.time
        if (
            left.air_path
            or a.stem_confidence < 0.77
            or not 0.12 < delta < 0.62
            or bool(a.lane) == bool(b.lane)
        ):
            run = []
            continue
        if run and abs(delta - run[0][1]) > 0.006:
            run = []
        run.append((left, delta))
        if len(run) < 3:
            continue
        # Wait until the last exposure in this phrase.
        if not right.air_path or not any(not p.control for p in right.air_path):
            continue
        step = float(np.mean([dt for _, dt in run]))
        fit = _shared_climb(view, [p.head for p, _ in run], step)
        if fit:
            width, start, stop = fit
            for p, _ in run:
                m = p.head
                p.air_height = start
                p.air_path = [Action(m.time + step, 16 - width if m.lane else 0, width, True, stop)]
                p.inferred_rail = True
        run = []
