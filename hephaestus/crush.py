"""Track violet AIR-CRUSH faces separately from pink AIR-ACTION bars."""

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    time: float
    lane: int
    width: int
    height: int  # In 0.05 UGC units relative to the ground.
    timeline: int = 0

    def __post_init__(self):
        if not (
            np.isfinite(self.time)
            and self.time >= 0
            and isinstance(self.lane, int)
            and isinstance(self.width, int)
            and 0 <= self.lane < self.lane + self.width <= 16
            and isinstance(self.height, int)
            and 0 <= self.height < 36 * 36
            and isinstance(self.timeline, int)
            and self.timeline >= 0
        ):
            raise ValueError("AIR-CRUSH 的时间、位置或高度无效。")


_KERNEL = np.ones((3, 6), np.uint8)


def _stack_faces(t, frame, *, translucent=False):
    """Rejoin wide faces interrupted by foreground stems and bright seams."""
    area = frame[115:690]
    b, g, r = cv2.split(area)
    if translucent:
        # Upper layers can be tinted by the background. Use the weaker
        # response only to fit a series, never as a new single key.
        mask = cv2.inRange(area, (98, 8, 36), (255, 178, 224))
        cv2.bitwise_and(mask, cv2.compare(cv2.subtract(r, b), 27, cv2.CMP_LT), dst=mask)
        channels = [(r, g, 16), (b, g, 43)]
        opening, closing = 6, 17
    else:
        mask = cv2.inRange(area, (122, 25, 50), (255, 142, 188))
        channels = [(b, r, 37), (r, g, 11), (b, g, 65)]
        opening, closing = 9, 28
    for a, c, limit in channels:
        cv2.bitwise_and(mask, cv2.compare(cv2.subtract(a, c), limit, cv2.CMP_GT), dst=mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, opening), "u1"))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, closing), "u1"))
    _, _, bounds, centers = cv2.connectedComponentsWithStats(mask)
    for (x, y, w, h, n), (_, cy) in zip(bounds[1:], centers[1:]):
        if n < w * h * 0.38 or y < 6:
            continue
        if translucent:
            if w < 12 or not 3 <= h <= 58 or not 0.9 <= w / h <= 99:
                continue
        elif w < 24 or not 3 <= h <= 65 or w / h > 98:
            continue
        if x + w < 389 and y < 220:
            continue
        cols = np.arange(x + w * 0.15, x + w * 0.85, max(1, w / 14)).astype(int)
        if g[y - 6 : y + 3, cols].max(0).mean() >= 105:
            yield t, x + w * 0.5 - 2, round(cy) + 114, w, h


def translucent_faces(t, frame):
    row = list(_stack_faces(t, frame, translucent=True))
    return row if len(row) > 1 else ()


def faces(t, frame, stacks=None):
    """Find a violet face with bright bevels along both of its long edges."""
    im = frame[120:690, 90:1190]
    b, g, r = cv2.split(im)
    mask = cv2.inRange(im, (134, 25, 54), (255, 148, 190))
    cv2.bitwise_and(mask, cv2.compare(cv2.subtract(b, r), 54, cv2.CMP_GT), dst=mask)
    cv2.bitwise_and(mask, cv2.compare(cv2.subtract(r, g), 20, cv2.CMP_GT), dst=mask)
    cv2.bitwise_and(mask, cv2.compare(cv2.subtract(b, g), 85, cv2.CMP_GT), dst=mask)
    if stacks is not None and cv2.countNonZero(mask) >= 290:
        wide = list(_stack_faces(t, frame))
        if len(wide) >= 3:
            stacks.extend(wide)
    cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL, dst=mask)
    if not cv2.countNonZero(mask):
        return
    _, _, boxes, centers = cv2.connectedComponentsWithStats(mask)
    for (x, y, w, h, area), (cx, cy) in zip(boxes[1:], centers[1:]):
        if not (
            7 <= w <= 770 and 3 <= h < 73 and 0.5 < w / h < 44 and area > w * h * 0.52 and 4 < y < 564 - h
        ):
            continue
        if x + w < 305 and y < 220:
            continue
        xs = np.arange(x + w * 0.21, x + w * 0.79, max(1, w / 12)).astype(int)
        edge = g[y - 4 : y + 3, xs].max(0)
        lower = g[y + h - 2 : y + h + 6, xs].max(0)
        if (
            edge.mean() < 133
            or lower.mean() < 128
            or np.mean(edge > 155) < 0.4
            or np.mean(lower > 146) < 0.45
        ):
            continue
        yield t, cx + 90, cy + 120, w, h


def _votes(frame, g):
    # A wrong height produces a drift in both estimated time and span as the
    # cap approaches the judgement line. Vote only for integer lane boundaries.
    st, x, y, w, h = frame.T
    d = g.judge_y + g.base / g.slope
    a = y + g.base / g.slope
    levels = np.arange(0, 10.25, 0.25)
    pitch = g.slope * d * (a[:, None] + 4.3) / (d - 49.3 * levels[None, :])
    mid = (x[:, None] - g.cx) / pitch + 8
    raw = w[:, None] / pitch + 0.25
    width = np.rint(raw)
    lane = np.rint(mid - width / 2)
    dx = mid - (lane + width / 2)
    dw = raw - width
    ticks = (
        st[:, None]
        + g.seconds * ((d - 49.3 * levels[None, :]) / a[:, None] - 1 + 0.0077 * levels[None, :])
        - 0.0033
        - (levels[None, :] - 3) * 0.00021
    )
    ratio = h[:, None] / a[:, None] / pitch * 1000
    eligible = (
        (width >= 1)
        & (width <= 16)
        & (lane >= 0)
        & (lane + width <= 16)
        & (abs(dx) < 0.225)
        & (abs(dw) < 0.315)
        & (ticks > st[:, None] - 0.036)
        & (ticks < st[:, None] + 0.48)
        & (ratio > 0.36)
        & (ratio < 2.25)
    )
    ii, jj = np.where(eligible)
    score = np.exp(
        -0.5
        * ((dx[ii, jj] / 0.123) ** 2 + (dw[ii, jj] / 0.21) ** 2 + ((ratio[ii, jj] - 1.025) / 0.33) ** 2)
    )
    choices = defaultdict(list)
    for i, j, s in zip(ii, jj, score):
        shape = (int(lane[i, j]), int(width[i, j]), int(j) * 5)
        choices[shape].append((ticks[i, j], i, s))
    for shape, observations in choices.items():
        observations.sort()
        for n, (first, _, _) in enumerate(observations):
            if n and first - observations[n - 1][0] < 0.002:
                continue
            b = n + 1
            while b < len(observations) and observations[b][0] < first + 0.012:
                b += 1
            if b - n < 3:
                continue
            ts, ids, s = np.array(observations[n:b]).T
            ids = ids.astype(int)
            if np.ptp(st[ids]) < 0.06 or len(set(st[ids])) < 3:
                continue
            time = float((np.average(ts, weights=s) + np.median(ts)) * 0.5)
            strength = float(np.dot(s, np.exp(-0.5 * ((ts - time) / 0.004) ** 2)))
            if strength >= 1.25 and time >= 0:
                yield strength, time, *shape, ids.tolist()


def _cascade(anchor, raw, g):
    """A stepped, concentric stack may occlude its own lower faces.

    Require separate measured edges at two or more successive levels and
    consistent time increments. Never extrapolate through missing levels.
    """
    t, l, w, z = anchor.time, anchor.lane, anchor.width, anchor.height
    if w < 5 or z < 40 or z % 20:
        return []
    v = g.base / g.slope
    d = g.judge_y + v
    st, x, y, width, _ = raw[(raw[:, 0] > t - 0.46) & (raw[:, 0] < t + 0.03)].T
    center = l + w / 2
    out = []
    for i in range(1, min((w - 1) // 2, z // 20, 5) + 1):
        level = z / 20 - i
        pitch = g.slope * d * (y + v + 4.3) / (d - 49.3 * level)
        dt = (
            st
            + g.seconds * ((d - 49.3 * level) / (y + v) - 1 + 0.0077 * level)
            - 0.0033
            - (level - 3) * 0.00021
            - t
        )
        ok = (
            (abs((x - g.cx) / pitch + 8 - center) < 0.30)
            & (abs(width / pitch + 0.25 - (w - 2 * i)) < 0.38)
            & (abs(dt) < 0.016 * i)
        )
        if len(set(st[ok])) < 2:
            break
        shift = float(np.median(dt[ok]))
        if np.sum(abs(dt[ok] - shift) < 0.004) < 2 or (
            out and abs(shift / i - (out[-1].time - t) / (i - 1)) > 0.003
        ):
            break
        out.append(Box(t + shift, l + i, w - i * 2, z - 20 * i))
    return out if len(out) >= 2 else []


def _divisions(boxes, row):
    # A continuous highlight can hide seams between adjacent short faces.
    # Keep a measured partition if its seams recur at another height.
    width, count = Counter(q.width for q in row).most_common(1)[0]
    if count < 0.8 * len(row):
        return
    first = next(q for q in row if q.width == width)
    levels = defaultdict(set)
    for item in boxes:
        if (
            abs(first.time - item.time) < 0.043
            and first.lane <= item.lane
            and item.lane + item.width <= first.lane + first.width
        ):
            levels[round(item.height / 20)].add((item.lane, item.width))
    for level, parts in levels.items():
        if len(parts) < 3 or sum(w for _, w in parts) != first.width:
            continue
        order = sorted(parts)
        if any(x + w != y for (x, w), (y, _) in itertools.pairwise(order)):
            continue
        if any(others & parts for z, others in levels.items() if z != level):
            return order


def _combine_stacks(boxes, wide):
    # Keep independent adjacent bars. Use the wider exposure only when it
    # repeatedly resolves a vertical stack, or when no normal face survived.
    episodes = []
    for box in wide:
        if not episodes or box.time - episodes[-1][0].time > 0.046:
            episodes.append([])
        episodes[-1].append(box)
    for episode in episodes:
        groups = defaultdict(list)
        for box in episode:
            groups[2 * box.lane + box.width].append(box)
        for row in groups.values():
            levels = defaultdict(list)
            for box in row:
                levels[round(box.height / 20)].append(box)
            if len(levels) < 3 or max(levels) - min(levels) > 2 * len(levels):
                continue
            widths = Counter(b.width for b in row)
            if max(widths) < 2:
                continue
            if max(widths.values()) < 3:
                slope = np.corrcoef([b.width for b in row], [b.height for b in row])[0, 1]
                if abs(slope) < 0.89:
                    continue
            partition = _divisions(boxes, row)
            for level, options in levels.items():
                # The last exposure of a missed action can briefly duplicate
                # the evidence at the same displayed level.
                best = min(options, key=lambda q: (abs(q.height - 20 * level), -q.time))
                overlap = [
                    p
                    for p in boxes
                    if abs(p.time - best.time) < 0.026
                    and abs(p.height - best.height) < 13
                    and max(p.lane, best.lane) < min(p.lane + p.width, best.lane + best.width)
                ]
                if partition and best.width == sum(x[1] for x in partition):
                    for lane, width in partition:
                        if not any(q.lane == lane and q.width == width for q in overlap):
                            boxes.append(Box(best.time, lane, width, best.height))
                    continue
                if overlap:
                    if len(levels) < 5 or any(
                        p.width >= best.width
                        or p.lane < best.lane
                        or p.lane + p.width > best.lane + best.width
                        for p in overlap
                    ):
                        continue
                    for p in overlap:
                        boxes.remove(p)
                boxes.append(best)


def detect(observations, field, markers, *, stacks=()):
    if len(stacks):
        result = list(detect(observations, field, markers))
        _combine_stacks(result, detect(stacks, field, []))
        return tuple(sorted(result, key=lambda b: (b.time, b.lane, b.height, b.width)))
    if not len(observations):
        return ()
    frame = np.asarray(observations, dtype=float)
    matches = []
    assigned = set()
    for s, t, l, w, z, ids in sorted(_votes(frame, field), reverse=True):
        n = len(set(ids) - assigned)
        if n < 3 or s * n / len(ids) < 1.25:
            continue
        if any(
            abs(old[1] - t) < 0.015 and (l, w) == old[2:4] and abs(old[4] - z) < 12 for old in matches
        ):
            continue
        matches.append((s, t, l, w, z, len(ids)))
        assigned.update(ids)
    boxes = []
    for s, t, l, w, z, n in matches:
        if not (
            (s >= 2.9 and n >= 4)
            or (s >= 1.47 and any(abs(mt - t) < 0.029 and ms > 2.7 and mt != t for ms, mt, *_ in matches))
        ):
            continue
        # Opposite caps on the same row remove a quarter-level ambiguity.
        if z % 20:
            for _, mt, ml, mw, mz, _ in matches:
                if (
                    w == mw
                    and ml + l + w == 16
                    and ml != l
                    and abs(mz - z) == 5
                    and not mz % 20
                    and abs(t - mt) < 0.013
                ):
                    t, z = mt, mz
                    break
        near = min(
            (m.time for m in markers if abs(m.time - t) < 0.004), key=lambda u: abs(u - t), default=t
        )
        boxes.append(Box(float(near), l, w, z))
    for anchor in boxes.copy():
        for box in _cascade(anchor, frame, field):
            if not any(
                abs(box.time - b.time) < 0.024
                and abs(b.height - box.height) < 12
                and abs(b.lane - box.lane) <= 1
                for b in boxes
            ):
                boxes.append(box)
    return tuple(sorted(set(boxes), key=lambda b: (b.time, b.lane, b.height, b.width)))
