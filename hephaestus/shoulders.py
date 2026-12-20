"""Resolve arrows and stacked key faces on the two outer shoulders."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from . import airscroll, airview
from .edges import Marker
from .projection import HZ


def isoutside(m):
    return m.lane < 0 or m.lane + m.width > 16


def ordered(markers):
    """Sequences of adjacent caps, including diagonal entries near a clipped edge."""
    candidates = []
    for m in markers:
        if (
            m.width <= 8
            and not m.air_curve
            and m.kind in ("tap", "ex", "damage", "s_end", "h_end", "flick")
        ):
            candidates.append(m)
    for sign in (-1, 1):

        def pos(m, d=sign):
            return m.lane if d > 0 else -m.lane - m.width

        bycolumn = defaultdict(list)
        for m in candidates:
            bycolumn[pos(m)].append(m)
        paths = []
        for a in candidates:
            for b in bycolumn.get(pos(a) + a.width, ()):
                dt = b.time - a.time
                if not 0.011 < dt < 0.04:
                    continue
                seq = [a, b]
                for _ in range(46):
                    m = seq[-1]
                    step = (m.time - a.time) / (len(seq) - 1)
                    t = m.time + step
                    same = [q for q in bycolumn[pos(m) + m.width] if abs(q.time - t) < 0.006]
                    if not same:
                        break
                    seq.append(min(same, key=lambda q: abs(q.time - t)))
                if len(seq) >= 5 and any(isoutside(m) for m in seq):
                    paths.append(seq)
        seen = set()
        for seq in sorted(paths, key=lambda x: -len(x)):
            if any(id(a) in seen for a in seq):
                continue
            seen.update(map(id, seq))
            ends = [m for m in seq if m.kind != "damage" and m.air in ("UL", "UR", "DL", "DR")]
            if not ends:
                continue
            common, n = Counter(m.air for m in ends).most_common(1)[0]
            if common[1] != ("R" if sign > 0 else "L"):
                continue
            if len(seq) > 9 and all(m.kind == "s_end" for m in seq):
                if n < 0.58 * len(seq):
                    continue
            elif n < 2 or n != len(ends) or any(not m.air for m in seq if m.kind != "damage"):
                continue
            times = np.array([q.time for q in seq])
            period, start = np.polyfit(np.arange(len(times)), times, 1)
            if np.max(abs(start + period * np.arange(len(times)) - times)) > 0.0045:
                continue
            yield sign, common, seq, float(period), float(start)


def true_blue(ground, t, lane, width, lo=42):
    j = round(t * HZ)
    if not 6 <= j < len(ground) - 7:
        return False
    sample = ground[j - 5 : j + 7, (lane + 16) * 16 : (lane + 16 + width) * 16].astype("i2")
    z = sample.reshape(12, width, 16, 3)[:, :, 4:-4]
    delta = (z[:, :, :, 0] - z[:, :, :, 1:].max(3)).mean(2)
    return bool(np.median(delta.max(0)) > lo and (delta.max(0) > 35).mean() > 0.54)


def directed(f, ms):
    chains = []
    for sign, tag, seq, dt, t in ordered(ms):
        if len(seq) >= 10 and all(m.kind == "s_end" for m in seq):
            for m in seq:
                if (
                    isoutside(m)
                    and m.air in ("UL", "UR", "DL", "DR")
                    and m.air != tag
                    and m.air_confidence < 0.76
                ):
                    m.air = tag
                    m.air_confidence = 0.60
            continue
        outer = [m for m in seq if m.kind == "damage" and isoutside(m)]
        if not outer:
            continue
        if len(outer) < 3 or any(
            m.lane < 0 < m.lane + m.width or m.lane < 16 < m.lane + m.width for m in outer
        ):
            continue
        for m in outer:
            if m.air != tag:
                m.air = tag
                m.air_confidence = 0.57
        side = -1 if outer[0].lane < 0 else 1
        if any((m.lane < 0) != (side < 0) for m in outer):
            continue
        chains.append((outer, sign, tag, dt, side))

    def offset(m, sign, side):
        pos = m.lane + 16 if side < 0 else m.lane - 16
        return pos if sign == 1 else 16 - pos - m.width

    for group, sign, tag, dt, side in chains:
        own = {offset(m, sign, side): m for m in group}
        for pair, s2, t2, step, w in chains:
            if (
                side == w
                or sign != s2
                or tag != t2
                or abs(dt - step) > 0.0024
                or abs(group[0].time - pair[0].time) > 1.2
            ):
                continue
            other = {offset(m, sign, w): m for m in pair}
            common = own.keys() & other.keys()
            if len(common) < 3 or any(own[q].width != other[q].width for q in common):
                continue
            widths = {j: m.width for j, m in (own | other).items()}
            start = 0
            for j in sorted(widths):
                if start != j:
                    break
                start += widths[j]
            if start != 16:
                continue
            ids = {q: i for i, q in enumerate(sorted(widths))}
            gap = float(np.median([dt, step]))
            first = float(np.median([m.time - gap * ids[j] for j, m in own.items()]))
            for j, wd in widths.items():
                if j in own:
                    continue
                t = first + gap * ids[j]
                lane = (16 if side > 0 else -16) + (j if sign == 1 else 16 - j - wd)
                if any(
                    abs(m.time - t) < 0.008 and max(lane, m.lane) < min(lane + wd, m.lane + m.width)
                    for m in ms
                ):
                    continue
                if t < 0 or t * HZ >= len(f):
                    continue
                if not true_blue(f, t, lane, wd, 17) and abs(lane + wd / 2 - 8) < 22:
                    continue
                ms.append(Marker(t, lane, wd, "damage", 0.48, tag, 0.54, exterior=True))


def fill(f, ms):
    groups = []
    for m in sorted(ms, key=lambda q: q.time):
        if not groups or m.time - groups[-1][0].time > 0.007:
            groups.append([])
        groups[-1].append(m)
    for row in groups:
        arrows = sorted(
            [
                m
                for m in row
                if m.kind != "damage" and m.air in ("UC", "UL", "UR", "DC") and not m.air_curve
            ],
            key=lambda q: q.lane,
        )
        if len(arrows) < 2 or any(m.lane + m.width != n.lane for m, n in pairwise(arrows)):
            continue
        t = float(np.median([m.time for m in arrows]))
        if all(m.air == "DC" for m in arrows):
            wd = arrows[0].width
            if (
                len(arrows) < 3
                or arrows[0].lane != 0
                or 16 % wd
                or wd * len(arrows) != 16
                or any(m.width != wd for m in arrows)
            ):
                continue
            if any(m.air_curve for m in row if isoutside(m)):
                continue
            present = [m for m in row if m.kind == "damage" and m.width == wd and isoutside(m)]
            if len(present) < 16 // wd or not all(
                any(m.lane * side >= 8 for m in present) for side in (-1, 1)
            ):
                continue
            for side in [-1, 1]:
                for x in range(0, 16, wd):
                    lane = -x - wd if side < 0 else x + 16
                    m = next((v for v in present if v.lane == lane), None)
                    if not m:
                        if not true_blue(f, t, lane, wd, 18):
                            continue
                        m = Marker(t, lane, wd, "damage", 0.64, exterior=True)
                        ms.append(m)
                    m.air = "DR" if side < 0 else "DL"
                    m.air_confidence = 0.57
            continue
        if any(m.air[0] != "U" for m in arrows):
            continue
        tag, c = Counter(m.air for m in arrows).most_common(1)[0]
        if len(arrows) == 2 and c == 1:
            if not any(isoutside(m) for m in arrows):
                continue
            tag = next((m.air for m in arrows if not isoutside(m)), None)
            if not tag:
                continue
        elif c < len(arrows):
            continue
        left = arrows[0].lane
        right = arrows[-1].lane + arrows[-1].width
        for side, edge in [(-1, left), (1, right)]:
            lane = -16 if side < 0 else max(16, edge)
            width = 16 + min(0, edge) if side < 0 else 32 - lane
            if not 8 <= width <= 16:
                continue
            same = [
                m
                for m in row
                if m.kind == "damage" and max(lane, m.lane) < min(lane + width, m.lane + m.width)
            ]
            if len(same) > 1 or (
                same and (same[0].width < 0.59 * width or same[0].air_curve or same[0].stream)
            ):
                continue
            if not true_blue(f, t, lane, width, 46):
                continue
            if not (edge == lane + width if side < 0 else edge == lane):
                continue
            anchor = arrows[0 if side < 0 else -1]
            if isoutside(anchor) and anchor.air != tag:
                anchor.air = tag
                anchor.air_confidence = 0.58
            if not same:
                m = Marker(t, lane, width, "damage", 0.64, exterior=True)
                ms.append(m)
            else:
                m = same[0]
                m.lane = lane
                m.width = width
            m.air = tag
            m.air_confidence = 0.58


def yellow(f):
    img = f.reshape(len(f), 48, 16, 3)[:, :, 3:13:2].astype("i2")
    b, g, r = np.moveaxis(img, 3, 0)
    lit = ((np.minimum(g, r) > 165) & (np.minimum(g, r) > b + 42) & (g > r - 48)).mean(2)
    white = ((g > 160) & (r > 160)).mean(2)

    sharp = white - maximum_filter1d(np.roll(white, 7, axis=0), 5, axis=0)
    strength = lit * (0.35 + 0.65 * sharp.clip(0, 1))
    active = strength[:, np.r_[0:16, 32:48]].sum(1)
    cand = find_peaks(active, height=1.25, distance=11)[0]
    for j in cand:
        if j < 11 or j + 11 >= len(f):
            continue
        score = lit[j - 3 : j + 4].max(0)
        span = np.where(score > 0.49)[0]
        if len(span) < 4 or span[0] >= 16 and span[-1] < 32:
            continue
        support = np.mean(white[j - 6 : j - 4][:, span])
        if support > 0.31:
            continue
        yield int(j), float(active[j]), span


def tip(v, t, lane, wd):
    """Which tilt explains the pink moving face across independent frames?"""
    lev = np.linspace(1.0, 5.0, 25)
    values = []
    for sign in (-1, 0, 1):
        i, x, y, p, _ = airview.project(
            v, np.full_like(lev, t), lane + wd / 2 + sign * (lev - 1) * 0.58, lev
        )
        z = airview.sample(
            v,
            i[:, :, None],
            x[:, :, None] + p[:, :, None] * np.linspace(-wd * 0.36, wd * 0.36, 21),
            y[:, :, None],
        )
        q = np.maximum(0, -z.astype("f"))
        values.append(float(np.mean(q[:, :10])))
    if max(values) > 34 and np.ptp(values) > 3.4:
        return ["DL", "DC", "DR"][int(np.argmax(values))]


def grip(f, j, x0, x1):
    """Look for a simultaneous orange release at the two exposed edges."""
    part = f[j + 110 : j + 4 * HZ, :, :]
    n = len(part)
    if n < 65:
        return
    xs = []
    for a, b in [(x0, x0 + 4), (x1 - 4, x1)]:
        roi = part[:, (a + 16) * 16 + 5 : (b + 16) * 16 - 5, :].astype("i2")
        blue, green, red = np.moveaxis(roi, 2, 0)
        warm = ((red - green > 31) & (green - blue > 38) & (red > 143)).mean(1)
        xs.append(warm)
    score = np.minimum(*xs)
    peaks = find_peaks(score, distance=12, height=0.74)[0]
    if not len(peaks):
        return
    last = peaks[0]
    stop = last + j + 110
    if last < 35 or stop + 15 >= len(f):
        return
    pos = (x0 + 16) * 16 + 12
    before = f[j + 30 : stop - 5, pos : pos + 24].astype("i2")
    if np.median(before[:, :, 2] - before[:, :, 0]) < 7:
        return
    return float((stop + 2) / HZ)


def gold(f, ms, v, origin, serial):
    ex = []
    for m in ms:
        if m.kind == "ex" and isoutside(m) and m.width >= 8 and m.air in ("UC", "UL", "UR"):
            z = airscroll._directions(v, replace(m, time=m.time + origin))
            if z and z[0][0] > 0.12 and z[0][1] > 0.65 and z[0][0] > z[1][0] + 0.05:
                m.air = z[0][2]
    drop = set()
    for j, s, col in yellow(f):
        if s < 3.28:
            continue
        t = (j + 1.65) / HZ
        row = [m for m in ms if abs(m.time - t) < 0.012]
        seen = [m for m in row if m.kind == "ex" and isoutside(m)]
        group = np.split(col, np.flatnonzero(np.diff(col) > 1) + 1)
        boxes = []
        hold = False
        for piece in group:
            x = int(piece[0]) - 16
            r = int(piece[-1]) - 15
            if 0 <= x < r <= 16 or r - x < 8:
                continue
            if r - x <= 16:
                boxes.append((x, r - x))
            elif x + r == 16 and len(piece) % 2 == 0 and len(piece) <= 32:
                boxes.extend([(x, len(piece) // 2), (8, len(piece) // 2)])
        if (
            not seen
            and any(m.kind == "exhold" and m.width == 16 for m in row)
            and col[0] < 12
            and col[-1] >= 36
            and tip(v, t + origin, -8, 16) == "DR"
            and tip(v, t + origin, 8, 16) == "DL"
        ):
            boxes = [(-8, 16), (8, 16)]
        if not seen and any(m.kind == "exslide" for m in row) and len(col) >= 26:
            radius = int(max(24 - col[0], col[-1] - 23))
            if 16 < radius <= 24:
                boxes = [(8 - radius, 16), (radius - 8, 16)]
                hold = grip(f, j, 8 - radius, radius + 8)

        for x, wd in boxes:
            existing = [m for m in seen if m.lane == x or m.lane + m.width == x + wd]
            accepted = any(m.lane == x and m.width == wd for m in existing)
            if accepted:
                for q in existing:
                    if q.width > wd and not q.air_curve and q.air not in ("H", "S"):
                        drop.add(id(q))
                continue
            if existing:
                if len(existing) == 1 and abs(existing[0].width - wd) == 1 and not existing[0].air_curve:
                    existing[0].width = wd
                    existing[0].lane = x
                continue
            if any(m.kind in ("tap", "flick", "exhold") and m.lane == x and m.width == wd for m in row):
                continue
            if not hold:
                m = Marker(float(t), x, int(wd), "ex", 0.7, exterior=True)
                z = airscroll._directions(v, replace(m, time=m.time + origin))
                if z and z[0][0] > 0.098 and z[0][1] > 0.61:
                    m.air = z[0][2]
                    m.air_confidence = 0.62
                elif wd == 16 and any(a.kind == "exhold" for a in row):
                    m.air = tip(v, t + origin, x, wd) or ""
                    m.air_confidence = 0.62
                ex.append(m)
            else:
                serial += 1
                ex.extend(
                    [
                        Marker(float(t), x, wd, "exhold", 0.68, exterior=True, stream=serial),
                        Marker(hold, x, wd, "h_end", 0.64, exterior=True, stream=serial),
                    ]
                )
    return ex, drop, serial


def dedup(ms, v, origin):
    reject = set()

    def origin_m(m):
        return replace(m, time=m.time + origin)

    for m in ms:
        if not isoutside(m) or m.air_curve:
            continue
        if (
            m.kind == "tap"
            and m.confidence < 0.74
            and not m.stream
            and any(
                q.kind == "tap"
                and not q.exterior
                and (m.lane == q.lane or m.lane + m.width == q.lane + q.width)
                and abs(m.time - q.time) < 0.009
                and q.confidence > 0.92
                and q.air == m.air
                and q.width < m.width <= q.width + 3
                for q in ms
            )
        ):
            reject.add(id(m))
        if (
            m.kind == "tap"
            and m.air in ("UR", "UL")
            and m.air_confidence < 0.61
            and any(
                q.kind == "s_end"
                and q.air
                and q.width >= 2 * m.width
                and q.lane <= m.lane
                and q.lane + q.width >= m.lane + m.width
                and 0.012 < q.time - m.time < 0.046
                for q in ms
            )
        ):
            m.air = ""
            m.air_confidence = 0.0
        if m.kind == "s_end" and m.air == "UC":
            d = -1 if m.lane < 0 else 1
            want = "UL" if d < 0 else "UR"
            if all(
                any(
                    q.width == m.width
                    and q.lane == m.lane - d * m.width * i
                    and q.air == want
                    and abs(q.time - m.time) < 0.008
                    for q in ms
                )
                for i in [1, 2, 3]
            ):
                m.air = want
                m.air_confidence = 0.63
        if m.kind not in ("ex", "damage"):
            continue
        if (m.kind == "ex" and m.air != "DC") or (m.kind == "damage" and m.air):
            continue
        for d in (-1, 1):

            def left(u, direction=d):
                return u.lane if direction > 0 else 16 - u.lane - u.width

            if m.kind == "damage":
                want = "UR" if d < 0 else "UL"
            if m.kind == "ex":
                want = "DR" if d > 0 else "DL"
            row = [m]
            for j in range(4):
                last = row[-1]
                cand = [
                    q
                    for q in ms
                    if (
                        (q.kind == "ex" and m.kind == "ex")
                        or (q.kind in ("s_end", "h_end") and m.kind == "damage")
                    )
                    and left(q) + q.width == left(last)
                    and q.air == want
                    and 0.011 < last.time - q.time < 0.032
                ]
                if not cand:
                    break
                row.append(cand[0])
            if (
                len(row) < (4 if m.kind == "damage" else 3)
                or np.ptp(np.diff([q.time for q in row])) > 0.009
            ):
                continue
            if m.kind == "damage":
                scores = airscroll._directions(v, origin_m(m))
                if not scores or scores[0][2] != want or scores[0][0] < 0.012:
                    continue
            m.air = want
            m.air_confidence = 0.54
    return reject


def _blue_faces(ground):
    """Measure the dark-to-light lip even where the HUD hides an end bevel."""
    cells = ground[:, 7::16].astype("f")
    for i in (6, 8, 9):
        cells += ground[:, i::16]
    cells *= 0.25
    top, bottom = cells[:-5], cells[5:]

    def blue(v):
        return v[:, :, 0] - np.maximum(v[:, :, 1], v[:, :, 2])

    contrast = np.minimum.reduce(
        [
            1.6 * blue(top),
            blue(bottom),
            bottom[:, :, 0] - top[:, :, 0],
            bottom[:, :, 0] - 94,
            175 - top[:, :, 0],
            150 - bottom[:, :, 2],
        ]
    )
    return np.pad(contrast, ((3, 2), (0, 0)), constant_values=-50)


def _inner_bevels(f, j, cells):
    rim = f[j - 5 : j + 6].min(2)
    columns = np.arange(1, 22) * 16
    peaks = rim[:, columns[:, None] + np.arange(-4, 0)].max(2).astype("f")
    base = rim[:, columns[:, None] + np.arange(-12, -6)].mean(2)
    edge = np.sort(peaks - np.maximum(57, base), axis=0)[-7:].mean(0)
    ink = cells[: len(edge)]
    valid = (edge > 41) & ((ink > 41) | ((ink > 27) & (edge > 65)))
    if np.count_nonzero(valid[:16]) > 3:
        return []
    return [int(i + 1) for i in np.flatnonzero(valid) if i >= 5]


def _walls(ground):
    score = _blue_faces(ground)
    strength = np.clip(score / 52, 0, 0.97)
    energy = strength[:, :16].sum(1) + strength[:, -16:].sum(1)
    rows = []
    for j in find_peaks(energy, height=8.2, distance=16)[0]:
        if j < 6 or j + 6 >= len(ground):
            continue
        line = score[j - 2 : j + 3].max(0)
        if max(line[:4].max(), line[-4:].max()) < 42:
            continue
        left = _inner_bevels(ground, j, line)
        right = _inner_bevels(ground[:, ::-1], j, line[::-1])
        if not left or not right or max(left[0], right[0]) > 16:
            continue
        pair = []
        lsize = max(w for w in left if w <= 16)
        rsize = max(w for w in right if w <= 16)
        if max(np.mean(line[:lsize] > 36), np.mean(line[-rsize:] > 36)) >= 0.62:
            pair = [(-16, lsize), (32 - rsize, rsize)]
        shared = sorted(set(left) & set(right))
        doubled = None
        if len(shared) >= 2:
            size, stop = shared[:2]
            if 1 < stop - size < size <= 16:
                doubled = size, stop - size
        if pair or doubled:
            rows.append((j, pair, doubled))

    for j, pair, doubled in rows:
        # Two blue faces may overlap. Require the second seam on BOTH
        # sides and the same separation on another row of different width.
        if doubled:
            size, dx = doubled
            if any(
                9 < abs(j - k) < HZ / 4
                and other
                and other[1] == dx
                and other[0] != size
                for k, _, other in rows
            ):
                pair = [(x, size) for x in (-16, -16 + dx, 32 - size - dx, 32 - size)]
        if pair:
            yield float(j / HZ), pair


def blue_walls(ground, ms):
    exterior = [m for m in ms if m.kind == "damage" and isoutside(m)]
    if not exterior or len(ground) < 12:
        return set()
    drop = set()
    for t, spans in _walls(ground):
        known = [m for m in exterior if abs(m.time - t) < 0.012]
        if any(
            sum(
                m.lane < x + size and m.lane + m.width > x and m.width < size
                for m in known
            )
            >= 2
            for x, size in spans
        ):
            continue
        for m in known:
            if (m.lane, m.width) in spans or m.air or m.stream:
                continue
            if (
                any(
                    abs(x - m.lane) + abs(x + size - m.lane - m.width) <= 1
                    for x, size in spans
                )
                or len(spans) == 4
                and any(
                    m.lane == x and m.lane + m.width == y + size
                    for x, _ in spans
                    for y, size in spans
                )
            ):
                drop.add(id(m))
        for x, size in spans:
            if not any((m.lane, m.width) == (x, size) for m in known):
                ms.append(Marker(t, x, size, "damage", 0.63, exterior=True))
    return drop


def _blue_seam(f):
    # The side facing the camera is white, with a dark blue fill. A
    # vertical average rejects individual highlights in the background.
    rim = np.maximum(f[:, 1::16].min(2), f[:, 2::16].min(2)).astype("f")
    mid = (f[:, 7::16].astype("f") + f[:, 8::16]) * 0.5
    edge = uniform_filter1d(rim, 6, axis=0)
    body = uniform_filter1d(mid.min(2), 6, axis=0)
    blue = uniform_filter1d(mid[:, :, 0] - mid[:, :, 1:].max(2), 6, axis=0)
    return np.minimum(np.minimum(edge - 63, edge - body), blue * 1.7), body, blue


def _small_faces(f):
    left, body, blue = _blue_seam(f)
    right = _blue_seam(f[:, ::-1])[0][:, ::-1]
    for x in (*range(16), *range(27, 48)):
        for j in find_peaks(left[:, x], height=35, distance=10)[0]:
            if not 7 <= j < len(f) - 7:
                continue
            a = left[j - 2 : j + 3].max(0)
            b = right[j - 2 : j + 3].max(0)
            for y in range(max(x, 32) if x >= 16 else x, min(48, x + 6)):
                if b[y] < 34 or max(a[x], b[y]) < 62:
                    continue
                if y > x and max(a[x + 1 : y + 1].max(), b[x:y].max()) > 0.8 * min(
                    a[x], b[y]
                ):
                    continue
                color = blue[j - 2 : j + 3, x : y + 1].max(0)
                if color.mean() < 36 or color.min() < 14:
                    continue
                if body[j - 2 : j + 2, x : y + 1].min(0).mean() <= 84:
                    yield float(j / HZ), x - 16, y - x + 1
                    break


def blue_steps(ground, ms):
    # Follow small moving caps by their own peaks. Several can occur
    # between two peaks of the brightest pixel of the entire frame.
    small = [m for m in ms if m.kind == "damage" and m.exterior and m.width <= 6]
    if len(small) < 2:
        return
    found = []
    for t, x, width in _small_faces(ground):
        near = [m for m in small if abs(t - m.time) < 0.148]
        if len(near) < 2 or not any(
            min(abs(m.lane - x), abs(16 - m.lane - m.width - x)) <= 6 for m in near
        ):
            continue
        if any(
            abs(t - m.time) < 0.022 and m.lane < x + width and m.lane + m.width > x
            for m in near
        ):
            continue
        if width == 1 and any(
            abs(t - m.time) < 0.007 and m.lane + m.width == x and m.width > 1
            for m in near
        ):
            continue
        found.append(Marker(t, x, width, "damage", 0.61, exterior=True))

    # The avatar may cover the far left seam. Only accept the opposite
    # width when its inner edge is independently visible in the same row.
    for m in small + found:
        if m.lane + m.width != 32 or m.air:
            continue
        j = round(m.time * HZ)
        if j < 7 or j + 7 >= len(ground):
            continue
        if any(
            q.lane < -16 + m.width and abs(q.time - m.time) < 0.013
            for q in small + found
        ):
            continue
        edge = ground[j - 7 : j + 8, : m.width * 16][:, ::-1]
        if _blue_seam(edge)[0][4:11, 0].max() > 61:
            found.append(Marker(m.time, -16, m.width, "damage", 0.60, exterior=True))
    ms.extend(found)


def refine(ground, local, output, views, origin, serial):
    """Refit the last side caps after both long strands and blue keys are known."""
    if views is None or not output:
        return output, serial
    pool = local + output
    n = len(pool)
    directed(ground, pool)
    fill(ground, pool)
    extra, drop, serial = gold(ground, pool, views, origin, serial)
    drop.update(dedup(pool, views, origin))
    drop.update(blue_walls(ground, pool))
    blue_steps(ground, pool)
    return [m for m in output + pool[n:] + extra if id(m) not in drop], serial
