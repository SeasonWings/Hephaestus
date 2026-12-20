"""Link magenta action bars on a second projection to visible green AIR rails."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .projection import COL, HZ
from .vision import cap_crop, predict

LEFT, RIGHT = np.triu_indices(16)
WIDTHS = RIGHT - LEFT + 1


@dataclass
class Action:
    time: float
    lane: int
    width: int
    control: bool = False
    height: int = 80

    @property
    def key(self):
        """Identify an observed node independently of BPM quantization and height corrections."""
        return f"{self.time:.6f}/{self.lane}/{self.width}/{int(self.control)}"


def bar_candidates(view, scale):
    """Find pink or violet horizontal lips, including bars interrupted by an arrow."""
    count = view.shape[1] // COL
    cell = cv2.resize(view, (count, len(view)), interpolation=cv2.INTER_AREA).astype("f")
    b, g, r = np.moveaxis(cell, 2, 0)
    m = np.minimum(b, r)
    d = np.maximum(0, m - g)
    color = d * 0.72 + m * 0.4
    delta = round(7 * scale)
    q = np.maximum(
        0, color - 0.26 * np.roll(color, delta, axis=0) - 0.22 * np.roll(color, -delta, axis=0)
    )
    q[(d < 24) | (m < 96)] = 0.0
    y = find_peaks(q.max(1), height=48, distance=max(1, round(11 * scale)))[0]
    a = cv2.dilate(q, np.ones((5, 1), np.uint8))[y]
    s = np.pad(a.cumsum(1), ((0, 0), (1, 0)))
    left, right, widths = LEFT, RIGHT, WIDTHS
    if count != 16:
        left, right = np.triu_indices(count)
        keep = right - left < 16
        left, right = left[keep], right[keep]
        widths = right - left + 1
    ok = (s[:, right + 1] - s[:, left]) / widths > 38
    ok &= (a[:, right] > 18) & (a[:, left] > 18)
    t, j = np.nonzero(ok)
    return y[t], left[j], widths[j]


def _pink_cap(view, t, lane, width):
    """Check a weak candidate for a solid pink rectangle at the expected bounds."""
    region = view[max(0, t - 10) : t + 11]
    pink = cv2.min(region[:, :, 0], region[:, :, 2])
    mask = (pink > 164) & (cv2.subtract(pink, region[:, :, 1]) > 66)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for x, y, w, h, area in boxes[1:]:
        if (
            4 <= h <= 11
            and area / w > 3.6
            and abs(y + h / 2 - 10) <= 4
            and abs(x - 2 - lane * COL) <= 3
            and abs(w + 4 - width * COL) <= 4
        ):
            return True
    return False


def actions(view, scale=1.0):
    y, x, w = bar_candidates(view, scale)
    if not len(y):
        return []
    probs = predict("bars", cap_crop(view, y, x, w, scale))
    proposals = [
        (float(max(a, b)), i, bool(a < b))
        for i, (_, a, b) in enumerate(probs)
        if a > 0.32 or b > 0.5 or (a > 0.0005 and a > b and _pink_cap(view, y[i], x[i], w[i]))
    ]
    chosen = []
    for _, i, control in sorted(proposals, reverse=True):
        if any(
            abs(y[i] - t) < 10
            and (abs(x[i] - a) + abs(x[i] + w[i] - a - b) <= 1 or 2 * x[i] + w[i] == 2 * a + b)
            for t, a, b, _ in chosen
        ):
            continue
        chosen.append((y[i], x[i], w[i], control))
    bars = []
    for t, a, b, d in sorted(chosen):
        # A wide box enclosing a chord is a competing interpretation of its bars.
        inside = [
            (x, w) for y, x, w, _ in chosen if abs(y - t) < 10 and x >= a and x + w <= a + b and w < b
        ]
        if len(inside) >= 2 and len({lane for x, w in inside for lane in range(x, x + w)}) == b:
            continue
        bars.append(Action(float(t / HZ), int(a), int(b), d))
    return bars


def _center(m):
    return m.lane + m.width / 2


def _ink(img):
    b, g, r = cv2.split(img)
    green = cv2.subtract(g, cv2.max(b, r))
    # Red decoration sometimes lies directly over the green stem.
    red = cv2.subtract(r, cv2.max(b, g))
    stripe = cv2.subtract(red, cv2.blur(red, (17, 1)))
    return cv2.max(green, stripe)


def _rail(view, start, end, avoid=None):
    # Check that the bar is reached by a green line. A floating pink
    # graphic with no support along its route should not add a judgement.
    distance = end.time - start.time
    if distance < 0.038 or abs(_center(end) - _center(start)) > 3 + distance * 36:
        return None
    steps = min(330, max(5, round(distance * 55)))
    times = np.linspace(start.time + 0.016, end.time - 0.016, steps)
    img = view[np.rint(times * HZ).astype(int).clip(0, len(view) - 1)]
    green = _ink(img) if img.ndim == 3 else img
    green = cv2.resize(green, (128, len(times)), interpolation=cv2.INTER_AREA).astype("f")
    if np.mean(green.max(1) > 17) < 0.57:
        return None
    positions = np.arange(128)
    if avoid is not None:
        # Discount an already assigned rail, then look for a second supported ridge.
        for previous in avoid:
            green[np.abs((positions + 0.5) / 8 - previous[:, None]) < 0.55] *= 0.16
    radius = 18 if end.height == 0 else 8
    moves = np.arange(-radius, radius + 1)[:, None]
    index = (positions[None] + moves).clip(0, 127)
    penalty = 0.038 * np.abs(moves) + 0.003 * moves**2
    if end.height == 0:
        penalty = 0.022 * np.abs(moves) + 0.0008 * moves**2
    score = 0.13 * np.abs(positions - 8 * _center(start))
    trace = []
    for row in green:
        candidate = score[index] + penalty
        choice = np.argmin(candidate, axis=0)
        trace.append(index[choice, positions])
        score = candidate[choice, positions] + 1.0 - np.minimum(1, row / (28 if end.height == 0 else 50))
    cost = score + (0.24 if end.height == 0 else 0.13) * np.abs(positions - 8 * _center(end))
    j = int(cost.argmin())
    coords = []
    value = cost[j] / len(times)
    for pred in reversed(trace):
        coords.append((j + 0.5) / 8)
        j = pred[j]
    coords.reverse()
    if value > 0.61 or abs(coords[-1] - _center(end)) > 2.0 or abs(coords[0] - _center(start)) > 2.6:
        return None
    line = np.array([(t - start.time, x) for t, x in zip(times, coords)], np.float32)
    line[:, 0] *= 11
    curve = cv2.approxPolyDP(line, 0.45, False).reshape(-1, 2)
    middle = []
    for dx, center in curve[1:-1]:
        t = float(dx) / 11
        if 0.03 < t < distance - 0.03:
            width = round(start.width + (end.width - start.width) * t / distance)
            lane = max(0, min(16 - width, round(float(center) - width * 0.5)))
            middle.append(Action(start.time + t, lane, width, True))
    return value, middle, np.array(coords)


def _alternate(view, start, end, centers, others=()):
    n = min(330, max(5, round((end.time - start.time) * 55)))
    avoid = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(centers)), centers)
    masks = [avoid] + [
        np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(row)), row) for row in others
    ]
    result = _rail(view, start, end, masks)
    if result is None:
        return None
    cost, turns, other = result
    if cost > 0.48 or np.mean(np.abs(other - avoid) > 0.85) < 0.25:
        return None
    if abs(other[0] - _center(start)) > 1.1 or abs(other[-1] - _center(end)) > 1.5:
        return None
    return turns, other


def _quiet_end(view, start, scale):
    """A fixed green stem may end on a translucent violet cap without a hit."""
    first = round(start.time * HZ) + round(18 * scale)
    mid = round(_center(start) * COL)
    strip = view[first:, mid - 3 : mid + 4].astype(np.int16)
    if len(strip) < 36:
        return None
    b, g, r = np.moveaxis(strip, 2, 0)
    rail = (g - np.maximum(b, r)).max(1) > 17
    gap = np.flatnonzero(
        np.convolve(rail.astype(np.int16), np.ones(21, dtype=np.int16), mode="valid") == 0
    )
    if not len(gap) or gap[0] < 16 or np.mean(rail[: gap[0]]) < 0.75:
        return None
    y = int(first + gap[0])
    band = view[y : y + round(23 * scale), start.lane * COL : (start.lane + start.width) * COL].astype(
        np.int16
    )
    b, g, r = np.moveaxis(band, 2, 0)
    violet = (np.minimum(b, r) - g).mean(1)
    if violet.max() < 32 or (b - r).mean(1).max() < 17 or b.mean(1).max() < 140:
        return None
    # The translucent tail can have a second, blended image 1 frame earlier.
    strong = np.flatnonzero(violet > max(25, 0.6 * violet.max()))
    return Action(float((y + np.median(strong)) / HZ), start.lane, start.width, True)


def _landings(ground, view, pending, scale):
    """Link a high rail to a pink action that resolves sharply on the ground."""
    if not pending:
        return
    y, x, w = bar_candidates(ground, scale)
    eligible = np.zeros(len(y), bool)
    for head, _ in pending:
        dt = y / HZ - head.time
        eligible |= (dt > 0.055) & (dt < 1.0) & (np.abs(x + w * 0.5 - _center(head)) < 3 + dt * 16)
    if not eligible.any():
        return
    y, x, w = y[eligible], x[eligible], w[eligible]
    probs = predict("bars", cap_crop(ground, y, x, w, scale))
    # Reject shadows and pink arrows without a well-defined action bar.
    selected = []
    for i in np.argsort(-probs[:, 1]):
        if probs[i, 1] < 0.70:
            break
        bar = Action(float(y[i] / HZ), int(x[i]), int(w[i]), height=0)
        if any(abs(a.time - bar.time) < 0.012 and abs(_center(a) - _center(bar)) < 1.0 for a in selected):
            continue
        selected.append(bar)
    if not selected:
        return
    cost = np.full((len(pending), len(selected) + len(pending)), len(pending) + 1.0)
    trails = {}
    for i, (head, _) in enumerate(pending):
        first = min((a.time for a in selected if a.time > head.time + 0.055), default=np.inf)
        for j, bar in enumerate(selected):
            dt = bar.time - head.time
            if not 0.055 < dt < 1.0 or bar.time - first > 0.06 or abs(bar.width - head.width) > 2:
                continue
            track = _rail(view, head, bar)
            if not track:
                continue
            value, turns, _ = track
            distance = abs(_center(head) - _center(bar))
            cost[i, j] = value + 0.30 * dt + 0.08 * abs(bar.width - head.width) + 0.002 * distance**2
            trails[i, j] = turns
    for i, j in zip(*linear_sum_assignment(cost)):
        if (i, j) in trails and cost[i, j] < 0.90:
            head, path = pending[i]
            path.air_path.extend(trails[i, j])
            path.air_path.append(selected[j])


def link(view, paths, scale=1.0, ground=None, *, bars=None, tracking=None):
    if bars is None:
        bars = actions(view, scale)
    if tracking is None:
        tracking = view
    active = []
    for path in paths:
        m = path.points[-1] if path.points else path.head
        if m.air in ("S", "H") and not path.air_path:
            active.append((m, path, m.air))
    unresolved = []
    # Retire old paths at sustained gaps, even when another rail later appears
    # at the same position. Ongoing actions can be sources only once per chord.
    chroma = _ink(view[::8]).astype("f")[:, ::3]
    if tracking is not view:
        chroma = np.maximum(chroma, tracking[::8, ::3])
    green = (chroma - 0.55 * cv2.blur(chroma, (9, 1))).max(1) > 22
    gaps = np.flatnonzero(np.convolve(green.astype(int), np.ones(7), mode="same") == 0) * 8 / HZ
    i = 0
    while i < len(bars):
        j = i + 1
        while j < len(bars) and bars[j].time - bars[i].time < 0.016:
            j += 1
        group = bars[i:j]
        i = j
        time = group[0].time
        last = np.searchsorted(gaps, time - 0.135)
        limit = gaps[last - 1] - 0.055 if last else -np.inf
        eligible = [
            k
            for k, (m, _, _) in enumerate(active)
            if limit <= m.time < time - 0.025 and not getattr(m, "control", False)
        ]
        # Maximize supported assignments before comparing their total cost.
        # A missing outer action must not make an entire chord snap one lane over.
        costs = np.full((len(group), len(eligible) + len(group)), len(group) + 1.0)
        routes = {}
        for col, k in enumerate(eligible):
            start, path, kind = active[k]
            for row, end in enumerate(group):
                route = _rail(view if kind == "H" else tracking, start, end)
                if not route:
                    continue
                cost, turns, centers = route
                dx = abs(_center(start) - _center(end))
                dw = abs(start.width - end.width)
                duration = end.time - start.time
                # End-to-end displacement is weak evidence on a long winding rail.
                geometry = (min(0.36, 0.018 * dx**2) + 0.012 * dw) / max(1, (duration / 0.75) ** 2)
                cost += 0.19 * np.log1p(duration) + geometry
                if kind == "H" and (dw or dx):
                    cost += 0.03
                if end.control:
                    cost += 0.13
                if cost >= 0.94:
                    continue
                costs[row, col] = cost
                routes[row, col] = turns, centers
        rows, cols = linear_sum_assignment(costs)
        pairs = {row: col for row, col in zip(rows, cols) if (row, col) in routes}
        assigned = set(pairs.values())
        updates = {}
        for row, col in pairs.items():
            end = group[row]
            k = eligible[col]
            start, path, kind = active[k]
            turns, centers = routes[row, col]
            path.air_path.extend(turns)
            path.air_path.append(end)
            updates[k] = (end, path, kind)
            if end.control:
                continue
            # Two AIR-SLIDEs may converge on one action, then separate again.
            for other in range(len(eligible)):
                if other in assigned or (row, other) not in routes:
                    continue
                idx = eligible[other]
                origin, second, family = active[idx]
                if family != "S" or abs(origin.time - start.time) > 0.012:
                    continue
                if abs(_center(origin) - _center(start)) < 0.3 and not isinstance(origin, Action):
                    continue
                alternate = _alternate(tracking, origin, end, centers)
                if alternate is None:
                    continue
                next_turns, _ = alternate
                second.air_path.extend(next_turns)
                second.air_path.append(end)
                assigned.add(other)
                updates[idx] = (end, second, family)
                break
        extra_routes = []
        for row, end in enumerate(group):
            if end.control or row in pairs:
                continue
            # Only distinct rails which actually depart from the same visible
            # long-note cap justify a second, coincident ground parent.
            extra = None
            for other, col in sorted(
                pairs.items(), key=lambda r: abs(_center(active[eligible[r[1]]][0]) - _center(end))
            ):
                start, path, kind = active[eligible[col]]
                if getattr(start, "kind", "") not in ("s_end", "h_end") or kind != "S":
                    continue
                if group[other].control or abs(_center(group[other]) - _center(end)) < 1.25:
                    continue
                if end.time - start.time < 0.15:
                    continue
                _, centers = routes[other, col]
                claimed = [
                    routes[r, c][1]
                    for r, c in pairs.items()
                    if r != other and abs(active[eligible[c]][0].time - start.time) < 0.016
                ]
                claimed.extend(line for t, line in extra_routes if abs(t - start.time) < 0.016)
                alternate = _alternate(tracking, start, end, centers, claimed)
                if alternate is None:
                    continue
                turns, parallel = alternate
                if abs(parallel[0] - centers[0]) > 0.80 or abs(parallel[0] - _center(start)) > 1.0:
                    continue
                if abs(parallel[-1] - _center(end)) > 1.0:
                    continue
                extra_routes.append((start.time, parallel))
                extra = replace(path, air_path=[*turns, end], inferred_parent=True)
                paths.append(extra)
                active.append((end, extra, kind))
                break
            if extra is None:
                unresolved.append(end)
        for k, value in updates.items():
            active[k] = value
    for start, path, kind in active:
        if not path.air_path and kind == "H":
            tail = _quiet_end(view, start, scale)
            if tail:
                path.air_path.append(tail)
    if ground is not None:
        _landings(
            ground, view, [(m, p) for m, p, kind in active if kind == "S" and not p.air_path], scale
        )
    return unresolved
