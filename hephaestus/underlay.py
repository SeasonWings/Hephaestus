"""Find sustained HOLDs behind overlapping SLIDE bodies and short keys."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import binary_closing, median_filter
from scipy.signal import find_peaks

from .airscroll import direction
from .edges import Marker
from .projection import COL, HZ


def _runs(strip):
    # Purple at the ends, warm gold in the middle. A short object crossing
    # a field-wide HOLD momentarily hides some of the surface.
    b, g, r = np.moveaxis(strip[::6, 6::8].astype("f"), 2, 0)
    cover = ((r > 36) & (b + g > 30)).mean(1)
    present = binary_closing(cover > 0.65, np.ones(33))
    edges = np.flatnonzero(np.diff(np.r_[False, present, False].astype("i1")))
    warm = (r > 79) & (g > 50) & (g > b + 9) & (r > b + 14)
    for i, j in edges.reshape(-1, 2):
        if j - i < 300 or cover[i:j].mean() < 0.83:
            continue
        core = warm[int(i + 0.24 * (j - i)) : int(i + 0.76 * (j - i)), 4:-4]
        if core.mean() > 0.60:
            yield int(i * 6), int(j * 6)


def _edges(strip, start, stop):
    # A true cap has a short highlight across the full row. A split leaves
    # dark notches at the same position on its upper and lower lip.
    lo, hi = max(0, start - 140), min(len(strip), stop + 140)
    b, g, r = np.moveaxis(strip[lo:hi, 8:249:8].astype("f"), 2, 0)
    score = np.percentile(np.minimum(g * 1.1, np.maximum(b, r)) + 0.45 * g, 20, axis=1)
    base = median_filter(score, 13)
    diff = score - (np.roll(base, 10) + np.roll(base, -10)) * 0.5
    for i in find_peaks(diff, height=58, distance=32)[0]:
        if score[i] < 240 or i < 15 or i + 31 >= len(score):
            continue
        y = lo + int(i)
        cap = strip[y - 6 : y + 4, 6:250].astype("f")
        b1, g1, r1 = np.moveaxis(cap, 2, 0)
        gold = np.median(np.max(np.minimum(g1, r1) - b1, axis=0))
        bright = cap.max((0, 2))
        seams = [bright[x - 8 : x - 4].min() < 186 for x in (64, 128, 192)]
        width = 4 if all(seams) else 8 if seams == [False, True, False] else 16
        blue, green, red = np.median(strip[y + 11 : y + 31, 10:246:2], axis=(0, 1))
        yield y, diff[i], gold, width, blue > 140 and red > 105 and blue > green + 14


def _time(markers, y):
    time = (y - 2) / HZ
    near = [m.time for m in markers if abs(m.time - time) < 0.013]
    return min(near, key=lambda t: abs(t - time), default=time)


def _heads(strip, start, stop):
    rows = list(_edges(strip, start, stop))
    if len(rows) < 2:
        return
    y, strength, gold, width, purple = rows[0]
    end = rows[-1][0]
    if strength < 175 or not purple or abs(start - y) > 0.35 * HZ or abs(end - stop) > 0.15 * HZ:
        return
    kind = "exhold" if gold > 130 or (width < 16 and gold > 110) else "hold"
    bars = [y]
    for row, score, value, span, lit in rows[1:-1]:
        if width != 16 or span != 16 or end - row < 2 * HZ:
            continue
        if kind == "exhold":
            # Simultaneous stacked EX headers have their own yellow lips.
            if row - bars[-1] > 0.65 * HZ:
                break
            if value > 130 and row - bars[-1] > 0.13 * HZ:
                bars.append(row)
        elif lit and score > 130 and row - bars[-1] > 0.5 * HZ:
            bars.append(row)
    return kind, width, bars, end


def _visible_caps(strip, start, stop, markers):
    """On a saturated HOLD the white bevel disappears. Use the blue lip
    and which side of it has an incoming cyan centerline instead."""
    blue, green, red = np.moveaxis(strip[start:stop].astype("i2"), -1, 0)
    mask = np.uint8((blue > 126) & (blue - green > 65) & (blue - red > 96))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 16), "u1"))
    _, _, boxes, centers = cv2.connectedComponentsWithStats(mask)
    rows = defaultdict(list)
    for (x, y, w, h, area), (_, cy) in zip(boxes[1:], centers[1:]):
        if not 2 <= h <= 9 or w < 22 or area < w * h * 0.57:
            continue
        lane = round((x - 5) / COL)
        width = round((w + 9) / COL)
        if abs(lane * COL + 5 - x) > 4 or abs(width * COL - w - 9) > 6 or lane < 0 or lane + width > 16:
            continue
        at = round(cy + 3)
        if at < 30 or at + 30 >= len(blue) or green[at : at + 5, x : x + w].mean() < 123:
            continue
        col = round((lane + width / 2) * COL)
        span = max(24, width * COL // 2)
        sl = np.s_[at - 26 : at + 27, max(0, col - span) : min(256, col + span)]
        cyan = (np.minimum(blue[sl], green[sl]) - red[sl]).max(1)
        before = (cyan[:19] > 46).sum()
        after = (cyan[-19:] > 46).sum()
        if max(before, after) < 8 or min(before, after) > 4:
            continue
        time = _time(markers, start + at)
        kind = "slide" if after > before else "s_end"
        rows[time, kind].append(Marker(time, lane, width, kind, 0.69))
    for (time, kind), group in rows.items():
        for m in group:
            if any(
                abs(q.time - time) < 0.012
                and q.lane == m.lane
                and q.width == m.width
                and q.kind in ("slide", "exslide", "s_step", "s_end")
                for q in markers
            ):
                continue
            markers.append(m)
            # A wide EX with an embedded arrow can be fused with the blue
            # cap on the other half. Require a separate yellow edge there.
            if m.width == 8 and m.lane in (0, 8) and kind == "slide":
                lane = 8 - m.lane
                i = round(time * HZ) - start
                area = np.s_[i - 9 : i + 3, lane * COL + 10 : (lane + 8) * COL - 10]
                gold = np.minimum(green[area], red[area]) - blue[area]
                if gold.max(0).mean() > 110 and not any(
                    abs(q.time - time) < 0.014 and q.lane == lane and q.width == 8 for q in markers
                ):
                    markers.append(Marker(time, lane, 8, "ex", 0.69))
        if len(group) >= 2 and kind == "s_end":
            a = min(q.lane for q in group)
            b = max(q.lane + q.width for q in group)
            if sum(m.width for m in group) == b - a:
                markers[:] = [
                    q
                    for q in markers
                    if not (
                        q.kind == "s_end"
                        and not q.air
                        and abs(q.time - time) < 0.014
                        and q.lane == a
                        and q.width == b - a
                    )
                ]


def _straight_airs(high, start, stop, markers):
    for m in markers:
        if m.kind not in ("tap", "ex", "s_end", "h_end") or m.air or not start < m.time * HZ < stop:
            continue
        i = round(m.time * HZ)
        col = round((m.lane + m.width / 2) * COL)
        band = high[i + 5 : min(i + 2 * HZ, stop), col - 3 : col + 3].astype("i2")
        if len(band) < 90:
            continue
        b, g, r = np.moveaxis(band, 2, 0)
        trail = (g - np.maximum(b, r)).max(1)
        pink = (np.minimum(b, r) - g).max(1)
        ends = np.flatnonzero(pink > 85)
        if not len(ends):
            continue
        n = int(ends[0])
        if n >= 80 and np.mean(trail[:n] > 17) > 0.85 and np.mean(trail[:n]) > 38:
            m.air = "H"
            m.air_confidence = 0.75


def _short_surfaces(strip):
    # A shorter full-width EX-HOLD can be obscured by narrow SLIDEs.
    # Demand one unbroken top edge, a warm core and two purple fades.
    samples = strip.reshape(-1, 16, 16, 3)[:, :, 4:13:4].mean(2, dtype="f")
    b, g, r = np.moveaxis(samples, 2, 0)
    light = g * 0.6 + (r + b) * 0.2
    white = np.partition(light, 4, axis=1)[:, 4]
    diff = white - np.minimum(np.roll(white, 8), np.roll(white, -8))
    peak = find_peaks(diff, height=63, distance=18)[0]
    peak = peak[(peak >= 26) & (peak < len(strip) - 26) & (white[peak] > 102)]
    purple = (b > 31) & (b > g + 8) & (r > 43)
    upper = (b > 85) & (b > g + 16) & (r > 82)
    warm = (r > 68) & (g > 45) & (g > b + 15) & (r > b + 26) & (abs(r - g) < 105)
    active = (r > 45) & (r + b + g > 98)
    for i in peak:
        if white[i] < 145 or diff[i] < 97 or upper[i + 9 : i + 21].mean() < 0.69:
            continue
        if (np.max(r[i - 7 : i + 2], axis=0) > 170).mean() < 0.6:
            continue
        if strip[i - 9 : i + 5, 6:-6].max(axis=(0, 2)).min() < 180:
            continue
        for j in peak[(peak > i + 135) & (peak < i + 2450)]:
            n = j - i
            edge = purple[j - 26 : j - 10].mean()
            if edge < 0.60:
                continue
            lit = np.mean(active[i:j:4])
            core = warm[i + round(n * 0.29) : i + round(n * 0.68) : 4].mean()
            if core < 0.55 or lit < 0.83:
                continue
            if np.min(cv2.blur(active[i:j:4].mean(1, dtype="f")[:, None], (1, 9))) < 0.22:
                continue
            yield int(i), int(j)
            break


def _short_holds(strip, markers, group):
    additions = []
    last = -1
    for i, j in _short_surfaces(strip):
        if i <= last:
            continue
        start, end = _time(markers, i), _time(markers, j)
        row = [m for m in markers if abs(m.time - start) < 0.014]
        if any(m.kind in ("hold", "exhold") or (m.kind == "exslide" and m.width < 16) for m in row):
            continue
        group += 1
        last = j
        full = [m for m in row if m.width == 16]
        if len(full) == 1 and full[0].kind == "exslide" and not full[0].stream:
            # A shared lip can be swallowed by the cap classifier. Keep
            # independent EX+SLIDE overlays when both were actually found.
            head = full[0]
            head.kind = "exhold"
            head.hold_stack = group
        else:
            additions.append(Marker(start, 0, 16, "exhold", 0.72, hold_stack=group))
        tail = next(
            (
                q
                for q in markers
                if q.width == 16 and abs(q.time - end) < 0.013 and q.kind == "h_end" and not q.hold_stack
            ),
            None,
        )
        if tail is not None:
            tail.hold_stack = group
        else:
            additions.append(Marker(end, 0, 16, "h_end", 0.72, hold_stack=group))
    markers.extend(additions)


def recover(strip, high, markers, views):
    additions = []
    group = 0
    for start, stop in _runs(strip):
        run = _heads(strip, start, stop)
        if not run:
            continue
        kind, width, ys, tail = run
        end = _time(markers, tail)
        if width == 16 and high is not None:
            _visible_caps(strip, start, stop, markers)
            _straight_airs(high, start, stop, markers)
        for lane in range(0, 16, width):
            same = [q for q in markers if (q.lane, q.width) == (lane, width)]
            existing = [q for q in same if q.kind == "h_end" and abs(q.time - end) < 0.016]
            for y in ys:
                t = _time(markers, y)
                found = next(
                    (q for q in same if q.kind.endswith("hold") and abs(q.time - t) < 0.015), None
                )
                if found:
                    if existing:
                        group += 1
                        found.hold_stack = group
                        existing.pop().hold_stack = group
                    continue
                # Repeated bright EX caps may be the base of an independent
                # arrow at the same time as the underlying HOLD starts.
                if kind == "exhold" and width == 16 and len(ys) > 1:
                    candidate = Marker(t, lane, width, "ex", 0.7)
                    tilt = direction(views, candidate)
                    if tilt:
                        candidate.air, candidate.air_confidence = tilt
                        overlaps = [
                            q
                            for q in same
                            if abs(q.time - t) < 0.013 and q.kind in ("ex", "exslide", "h_end")
                        ]
                        for q in overlaps:
                            if q in markers:
                                markers.remove(q)
                        additions.append(candidate)
                group += 1
                head = Marker(t, lane, width, kind, 0.71, hold_stack=group)
                additions.append(head)
                if existing:
                    existing.pop().hold_stack = group
                else:
                    additions.append(Marker(end, lane, width, "h_end", 0.71, hold_stack=group))
    markers.extend(additions)
    _short_holds(strip, markers, group)
    markers.sort(key=lambda m: (m.time, m.lane))
