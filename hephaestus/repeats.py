"""Separate repeated short crossings from the long SLIDE arcs beneath them."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import chords, contours, counter
from .edges import Marker
from .paths import _center
from .projection import COL, HZ


def _phrases(markers):
    groups = []
    for m in markers:
        if m.exterior or m.timeline or m.stream or m.inferred_duration or m.confidence < 0.22:
            continue
        if not (m.kind in ("s_end", "s_step") or m.kind.endswith("slide") or m.air in ("S", "H")):
            continue
        if not groups or m.time - groups[-1][0].time > 0.022:
            groups.append([])
        groups[-1].append(m)
    current = []
    for i, group in enumerate(groups):
        lifted = sorted((m for m in group if m.air in ("S", "H")), key=lambda m: m.lane)
        pure = [m for m in group if m.kind == "s_step" and not m.air]
        if len(lifted) == 2 and len(pure) == 1 and len(group) == 3:
            q = pure[0]
            a, b = lifted
            if (
                q.lane in (0, 16 - q.width)
                and a.kind == b.kind == "s_end"
                and a.width == b.width
                and a.lane + a.width == b.lane
                and (not current or (current[0][0].lane, current[0][0].width) == (q.lane, q.width))
            ):
                current.append((q, lifted))
                continue
        if len(current) >= 3 and i > len(current):
            first = groups[i - len(current) - 1]
            roots = [m for m in first if m.kind.endswith("slide")]
            starts = [m for m in first if m.air == "S"]
            if (
                len(first) == 3
                and len(roots) == 1
                and len(starts) == 2
                and len(group) == 4
                and all(m.kind == "s_end" for m in group)
            ):
                yield roots[0], sorted(starts, key=lambda m: m.lane), current, group
        current = []


def _arc(strip, a, b):
    dt = b.time - a.time
    if not 0.18 < dt < 2.5:
        return
    # A weak prior steers the walk past the shorter, brighter diagonals.
    direction = 1 if a.lane == 0 else -1
    prior = [
        replace(a, time=a.time + dt * u, lane=a.lane + direction * (16 - a.width) * np.sin(np.pi * u))
        for u in np.linspace(0, 1, 17)
    ]
    stroke = contours.measure(strip, a, b, prior=prior, weight=0.18)
    if not stroke:
        return
    t, x = stroke.times, stroke.x
    guess = np.interp(t, [q.time for q in prior], [_center(q) for q in prior])
    near = abs(x - guess)
    ok = (stroke.strength > 0.23) & (near < 2.5)
    if near.mean() > 0.8 or ok.mean() < 0.65 or ok.sum() < 9:
        return
    grid = np.arange(1, round(dt * HZ)) / HZ
    return np.interp(grid, t[ok] - a.time, x[ok], left=_center(a), right=_center(b))


def _arcs(strip, chain, timing):
    group = defaultdict(list)
    cases = []
    for a, b in pairwise(chain):
        ticks = timing.stamp(b) - timing.stamp(a)
        samples = _arc(strip, a, b)
        if samples is None:
            return
        group[ticks].append(samples)
        cases.append((a, ticks))
    shapes = {}
    for ticks, rows in group.items():
        n = min(map(len, rows))
        y = np.median(np.stack([row[:n] for row in rows]), 0)
        a = replace(chain[0], time=0.0)
        b = replace(a, time=ticks / (timing.bpm * 8))
        t = np.arange(1, n + 1)[6:-7] / HZ
        x = y[6:-7]
        knots = contours.fit(a, b, t, x, np.full_like(x, a.width))
        nodes = contours._relax([a, *knots, b], t, x, np.ones_like(x))
        shapes[ticks] = nodes[1:-1]
    return [(a.time + float(q.time), q.lane, q.width) for a, d in cases for q in shapes[d]]


def _corner(strip, a, tails, timing):
    # Score both arms up to the final lip. An identical start and a
    # different terminal width need not have the same departure time.
    tick = timing.stamp(tails[0])
    terminal = timing.recording_time(tick)
    dt = terminal - a.time
    if not 0.12 < dt < 1.2:
        return
    start = timing.stamp(a)
    lags = np.arange(5, min(round(dt * timing.bpm * 8 * 0.41), 155), 5)
    if not len(lags):
        return
    lanes = np.arange(17 - a.width)
    z, cols = np.meshgrid(lags, lanes)
    pos = cols.ravel() + a.width / 2
    split = (tick - z.ravel() - start) / (tick - start)
    rows = np.arange(round((a.time + 0.36 * dt) * HZ), round((terminal - 0.005) * HZ))
    if rows[0] < 0 or rows[-1] >= len(strip):
        return
    blue, green, red = np.moveaxis(strip[rows].astype("f"), 2, 0)
    light = np.minimum(blue, green) - 0.25 * red
    edge = light - 0.4 * cv2.blur(light, (12, 1))
    u = (rows / HZ + 0.001 - a.time) / dt
    lead = np.minimum(1, u[None, :] / split[:, None])
    tail = np.maximum(0, (u[None, :] - split[:, None]) / (1 - split[:, None]))
    values = []
    for b in tails:
        x = _center(a) + (pos[:, None] - _center(a)) * lead + (_center(b) - pos[:, None]) * tail
        pixel = x * COL - 0.5
        j = np.arange(len(rows))
        left = np.floor(pixel).astype(int).clip(0, strip.shape[1] - 2)
        values.append(edge[j, left] * (left + 1 - pixel) + edge[j, left + 1] * (pixel - left))
    support = np.average(np.minimum(*values), axis=1, weights=np.linspace(0.7, 2.0, len(rows)))
    j = np.argmax(support)
    if support[j] < 82 or abs(pos[j] - _center(a)) < 4:
        return
    return float(timing.recording_time(tick - int(z.ravel()[j])) - a.time), int(cols.ravel()[j]), a.width


def _crossing(strip, high, bars, timing, scale, pair, tails, lo, hi):
    acts = sorted([q for q in bars if lo.time + 0.04 < q.time < hi.time - 0.04], key=lambda q: q.lane)
    if len(acts) != 2 or any(abs(q.level - 5) > 0.32 for q in acts):
        return
    tick = round(np.mean([timing.tick(q.time) for q in acts]) / 120) * 120
    time = timing.recording_time(tick)
    if max(abs(time - q.time) for q in acts) > 0.015:
        return
    y = round(time * HZ)
    cell = strip[y - 8 : y + 7, lo.lane * COL + 4 : (lo.lane + lo.width) * COL - 4].astype("i2")
    if not cell.size or np.max((cell[:, :, 2] - cell[:, :, 0]).mean(1)) < 33:
        return
    press = Marker(time, lo.lane, lo.width, "tap", 0.61)
    corner = _corner(strip, press, tails, timing)
    if not corner:
        return
    rails = []
    for m, q in zip(pair, acts):
        fit = chords._support(high, replace(m, time=lo.time), q._replace(time=time), scale)
        if not fit or fit[0] < 0.50:
            return
        rails.append(((time - lo.time, q.lane, q.width, 80, False),))
    return press, corner, rails


def recover(strip, high, markers, bars, clock, scale):
    serial = max((m.stream for m in markers), default=0)
    removed = set()
    new = []

    def quant(m):
        tick = round(clock.tick(m.time) / 120) * 120
        return replace(m, time=clock.recording_time(tick))

    def source(m, curve):
        return replace(m, air="S", air_height=80, air_curve=curve, air_confidence=0.7)

    for head, starts, groups, last in _phrases(markers):
        if any(m.air_curve or m.height_edits for m in starts + last) or head.width % 2:
            continue
        if any((q.lane, q.width) != (head.lane, head.width) for q, _ in groups):
            continue
        # The long arcs arrive on the near side, the two short strokes
        # on the far side of the last chord.
        ends = sorted(map(quant, last), key=lambda m: abs(_center(m) - _center(head)))
        if any(q.width != head.width for q in ends) or ends[0].lane != head.lane:
            continue
        chain = [quant(head), *[quant(x) for x, _ in groups], ends[0]]
        if any(
            abs(a.time - b.time) > 0.021 for a, b in zip(chain, [head, *[q for q, _ in groups], ends[0]])
        ):
            continue
        launches = [starts, *[arms for _, arms in groups]]
        tails = [*launches[1:], sorted(ends[2:], key=lambda m: m.lane)]
        data = []
        for pair, landing, (a, b) in zip(launches, tails, pairwise(chain)):
            result = _crossing(strip, high, bars, clock, scale, pair, landing, a, b)
            if not result:
                break
            data.append(result)
        if len(data) != len(tails):
            continue
        turns = _arcs(strip, chain, clock)
        if not turns:
            continue
        a = chain[0]
        new.extend(source(replace(m, time=a.time), curve) for m, curve in zip(starts, data[0][2]))
        for terminal in ends[:2]:
            serial += 1
            ctrl = tuple((t - a.time, x, w) for t, x, w in turns)
            new.append(replace(a, stream=serial, recovered_controls=ctrl))
            new.extend(replace(c, stream=serial) for c in chain[1:-1])
            new.append(replace(terminal, stream=serial))
        for i, ((m, corner, _), landing) in enumerate(zip(data, tails)):
            if not any(
                q.kind in ("tap", "ex")
                and q.lane == m.lane
                and q.width == m.width
                and abs(q.time - m.time) < 0.012
                for q in markers
            ):
                new.append(m)
            for j, tail in enumerate(landing):
                serial += 1
                new.append(replace(m, kind="slide", stream=serial, recovered_controls=(corner,)))
                end = replace(tail, time=chain[i + 1].time, stream=serial)
                if i + 1 < len(data):
                    end = source(end, data[i + 1][2][j])
                new.append(end)
        # Discard weak fragments only if they duplicate one of the
        # observed endpoints. Keep all unrelated simultaneous notes.
        for q in markers:
            if q.confidence >= 0.22 or q.stream or q.timeline or q.kind not in ("slide", "s_end"):
                continue
            if any(
                abs(q.time - m.time) < 0.021
                and q.kind == m.kind
                and max(q.lane, m.lane) < min(q.lane + q.width, m.lane + m.width)
                for m in new
            ):
                removed.add(id(q))
        removed.update(map(id, [head, *starts, *last]))
        for stem, arms in groups:
            removed.update(map(id, [stem, *arms]))
    if removed:
        markers[:] = [m for m in markers if id(m) not in removed] + new
        markers.sort(key=lambda m: (m.time, m.lane))


def _wide_rows(markers):
    by_width = defaultdict(list)
    for m in markers:
        if (
            not m.exterior
            and not m.timeline
            and not m.air
            and 6 <= m.width <= 12
            and m.kind in ("slide", "exslide", "s_end", "s_step")
        ):
            by_width[m.width].append(m)
    for row in by_width.values():
        current = []
        for i, (a, b) in enumerate(pairwise(row)):
            if a.lane != b.lane or not 0.17 < b.time - a.time < 0.91:
                continue
            if i and a.time - row[i - 1].time < 0.015:
                continue
            if current:
                p, q = current[-1]
                if (
                    a.lane == p.lane
                    or a.lane + p.lane + a.width != 16
                    or abs(a.time - 2 * q.time + p.time) > 0.014
                    or abs(b.time - a.time - q.time + p.time) > 0.01
                ):
                    if len(current) >= 3:
                        yield current
                    current = []
            current.append((a, b))
        if len(current) >= 3:
            yield current


def _shared_pattern(strip, pairs, views):
    """Fit a single pulse pattern in the frame of alternating left/right blocks."""
    times = np.array([m.time for pair in pairs for m in pair])
    ix = np.arange(len(times))
    step, t = np.polyfit(ix, times, 1)
    if max(abs(times - (t + step * ix))) > 0.005:
        return
    start = float(t - 0.00038)
    width = pairs[0][0].width
    samples = []
    for j, (a, b) in enumerate(pairs):
        # Normalize each occurrence to half a 384-unit measure. The
        # median suppresses crossing keys present in just one repetition.
        y = (start + step * (2 * j + np.arange(192) / 192)) * HZ
        row = np.floor(y).astype(int)
        if row[0] < 0 or row[-1] + 1 >= len(strip):
            return
        u = (y - row)[:, None, None]
        image = strip[:, a.lane * COL : (a.lane + width) * COL]
        samples.append(image[row] * (1 - u) + image[row + 1] * u)
    median = np.median(samples, axis=0)
    blue, green, red = np.moveaxis(median, 2, 0)
    active = gaussian_filter1d((blue > 60).mean(0), 1.8) > 0.57
    runs = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    runs = runs[runs[:, 1] - runs[:, 0] >= 7]
    if len(runs) < 3 or len(runs) % 2 == 0 or np.ptp(runs[:, 1] - runs[:, 0]) > 9:
        return
    centers = np.rint(runs.mean(1) * 2 / COL) / 2
    size = round(float(np.median(runs[:, 1] - runs[:, 0]) / COL))
    if size < 1 or centers[0] < size / 2 or abs(centers[-1] + centers[0] - width) > 0.1:
        return
    if np.any(np.diff(centers) < size) or np.any(centers % 1 != size % 2 / 2):
        return
    offsets = (centers - size / 2).astype(int)
    middle = len(centers) // 2
    count = counter.sequence(views)
    if count is None:
        return
    ends = times[1::2]
    pulses = np.interp(ends + 0.06, views.times, count) - np.interp(ends - 0.024, views.times, count)
    if np.mean(abs(pulses - len(runs)) < 0.3) < 0.6:
        return
    # During a jump the gaps between narrow stripes light up as a single
    # band. A physical step has its own blue lip on the center stripe.
    gaps = (centers[1:] + centers[:-1]) * COL / 2
    columns = np.rint(gaps[:, None] + np.arange(-5, 6)).astype(int)
    value = blue[:, columns].mean((1, 2))
    spans = np.flatnonzero(np.diff(np.r_[False, value < 125, False])).reshape(-1, 2)
    col = round(centers[middle] * COL)
    lip = np.minimum(blue - green, blue - red)[:, col - 6 : col + 6].mean(1)
    peaks = find_peaks(lip, height=95, distance=14)[0]
    sides = np.rint(centers[[0, -1]] * COL).astype(int)
    blocks = []
    for a, b in spans:
        if b - a < 5:
            continue
        if not a or b == len(value):
            return
        split = blue[a + 1 : b - 1, sides].mean() > 117
        left = round((a - 1) + (125 - value[a - 1]) / (value[a] - value[a - 1])) + 1 if a > 7 else 2
        right = round((b - 1) + (125 - value[b - 1]) / (value[b] - value[b - 1]))
        judged = bool(np.any(abs(peaks - right) <= 3))
        if right <= left or right >= 190 or (blocks and left <= blocks[-1][1] + 4):
            return
        blocks.append((left, right, split, judged))
    if (
        len(blocks) < 3
        or blocks[0][0] != 2
        or not any(z[3] for z in blocks)
        or not any(z[2] for z in blocks)
        or not any(not z[2] for z in blocks)
    ):
        return
    # No individual occurrence may be missing the recurrent pattern.
    if any(np.mean(abs(image[:, :, :2] - median[:, :, :2])) > 38 for image in samples):
        return
    return start, float(step), offsets.tolist(), size, blocks


def _continuation(strip, left, tail):
    if tail is None:
        return []
    # Recover the short contraction at the start of the outgoing curve.
    x = round(_center(left) - tail.width / 2)
    if not 0 <= x <= 16 - tail.width:
        return
    p = Marker(left.time + 4 / HZ, x, tail.width, "control", 0)
    track = contours.measure(strip, p, tail)
    if track is None or track.strength.mean() < 0.35:
        return
    return [p, *contours.fit(p, tail, track.times, track.x, np.full_like(track.x, tail.width))]


def patterned_crossings(strip, markers, views):
    serial = max((m.stream for m in markers), default=0)
    for pairs in list(_wide_rows(markers)):
        first, last = pairs[0][0], pairs[-1][1]
        if not first.kind.endswith("slide") or first.stream or last.kind != "s_end":
            continue
        pattern = _shared_pattern(strip, pairs, views)
        if not pattern:
            continue
        t, step, offsets, width, blocks = pattern
        n = len(offsets)
        # Remove only conflicting fragments inside the measured pulses.
        # Other simultaneous keys and unrelated long notes keep their IDs.
        conflict = []
        for j, (a, b) in enumerate(pairs):
            conflict.extend(
                q
                for q in markers
                if not q.exterior
                and not q.timeline
                and a.time - 0.009 <= q.time <= b.time + 0.009
                and q.kind in ("slide", "exslide", "s_step", "s_end")
                and a.lane <= q.lane
                and q.lane + q.width <= a.lane + a.width
            )
        if any(q.air or q.inferred_duration or q.height_edits for q in conflict):
            continue
        streams = {q.stream for q in conflict if q.stream}
        if any(q.stream and q.kind.endswith("slide") and q.recovered_controls is None for q in conflict):
            continue
        extra = [q for q in markers if q.stream in streams and q not in conflict]
        if any(q.kind != "s_end" or abs(q.time - last.time - step) > 0.019 for q in extra):
            continue
        targets = [
            q
            for q in markers
            if q.kind == "s_end"
            and abs(q.time - last.time - step) < 0.016
            and q.confidence > 0.77
            and (not q.stream or q.stream in streams)
            and not q.exterior
            and not q.timeline
        ]
        if len(targets) > 1 or any(q.confidence > 0.77 and q not in targets for q in extra):
            continue
        tail = targets[0] if targets else None
        outgoing = _continuation(strip, last, tail)
        if outgoing is None:
            continue
        branch = None
        if tail is not None:
            # At a merge continue the strand already moving toward the exit.
            branch = 0 if _center(tail) > _center(last) else n - 1
        drop = set(map(id, conflict + extra + targets))
        markers[:] = [m for m in markers if id(m) not in drop]
        for arm in range(n):
            serial += 1
            controls = []
            head = replace(first, time=t, stream=serial, confidence=0.65)
            markers.append(head)
            for j, (a, b) in enumerate(pairs):
                start = t + 2 * j * step
                if j:
                    markers.append(replace(a, time=start, kind="s_step", stream=serial))
                for left, right, split, judged in blocks:
                    x = a.lane + offsets[arm if split else n // 2]
                    if left > 2:
                        controls.append((start - t + (left - 2) * step / 192, a.lane, a.width))
                    controls.append((start - t + left * step / 192, x, width))
                    if judged:
                        markers.append(
                            Marker(start + right * step / 192, x, width, "s_step", 0.69, stream=serial)
                        )
                    else:
                        controls.append((start - t + right * step / 192, x, width))
                    controls.append((start - t + (right + 2) * step / 192, a.lane, a.width))
                release = j == len(pairs) - 1 and arm != branch
                markers.append(
                    replace(b, time=start + step, kind="s_end" if release else "s_step", stream=serial)
                )
            if arm == branch:
                controls.extend((m.time - t, m.lane, m.width) for m in outgoing)
                markers.append(replace(tail, stream=serial))
            head.recovered_controls = tuple(controls)
        markers.sort(key=lambda m: (m.time, m.lane))
