"""Separate repeated short crossings from the long SLIDE arcs beneath them."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np

from . import chords, contours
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
