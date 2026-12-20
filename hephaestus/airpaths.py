"""Connect nonstandard AIR actions in (time, lane, height) space."""

import math
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from .air import Action, _center
from .airview import LANES as X
from .airview import LEVELS as Z
from .airview import project, sample, volume
from .edges import OVERLAP_ROWS, Marker
from .projection import COL, HZ


def _stroke(views, t, x, z, *, pink=False):
    g, tm = views[:2]
    shape = t.shape
    t = t.reshape(-1, 1)
    x = x.reshape(-1, 1)
    z = z.reshape(-1, 1) - 1
    ii = np.searchsorted(tm, t - 0.004) - np.arange(1, 17)
    ok = ii >= 0
    ii = ii.clip(0, len(tm) - 1)
    q = (t - tm[ii]) / g.seconds
    v = g.base / g.slope
    D = g.judge_y + v
    den = np.maximum(0.78, 1 + 0.996 * q - 0.014 * z + 0.016)
    pitch = g.slope * D / den
    yy = (D - 49.16 * z) / den - v
    xx = g.cx + 0.5 + pitch * (x - 8)
    valid = ok & (q > 0) & (q < 2.35) & (yy > 123) & (yy < 679)
    hit = sample(
        views,
        ii[:, :, None],
        xx[:, :, None] + pitch[:, :, None] * np.array([-0.09, 0, 0.09]),
        yy[:, :, None],
    )
    val = np.clip(-hit.min(2) if pink else hit.max(2), 0, 100) * valid
    return (val.sum(1) / np.maximum(3, valid.sum(1))).reshape(shape) / 100


def _convergence(views, t, origins):
    """Search for a common tip in the projection of several rising shafts.
    A short gesture is often too narrow to create a horizontal bar box.
    """
    x = np.arange(0.5, 16.0)
    z = np.arange(2.0, 10.1, 0.25)
    tx, zz = np.meshgrid(x, z)
    phase = np.linspace(0.15, 0.95, 17)
    px = origins[:, None, None, None] * (1 - phase) + tx[None, :, :, None] * phase
    py = 1 + (zz[None, :, :, None] - 1) * phase
    ts = t + np.arange(-0.005, 0.016, 0.002)
    data = volume(views, ts)
    xi = np.rint(4 * (px - 0.5)).astype(int)
    zi = np.rint(4 * (py - 1)).astype(int)
    hit = data[np.rint((phase * 0.005 + 0.005) / 0.002).astype(int), zi, xi]
    # A visible pink tip is needed to label the end as a judgement.
    t0, x0, z0 = np.meshgrid(ts, x, z, indexing="ij")
    lip = _stroke(views, t0, x0, z0, pink=True).max(0).T
    score = hit.mean((0, 3)) + 0.18 * lip
    i, j = np.unravel_index(score.argmax(), score.shape)
    if score[i, j] < 0.65 or hit[:, i, j, :].mean(1).min() < 0.45 or lip[i, j] < 0.17:
        return None
    return int(j), round(20 * (z[i] - 1))


def rising_fans(views, markers):
    layers = defaultdict(list)
    for m in markers:
        if m.kind in ("h_end", "s_end") and not m.inferred_duration and not m.air_curve and not m.stream:
            layers[m.time].append(m)
    for t, group in layers.items():
        if len(group) < 3 or not any(m.air == "S" for m in group):
            continue
        # Scoring both the wide union and the smaller caps would double
        # count the same physical shafts.
        chosen = []
        occupied = set()
        for m in sorted(group, key=lambda a: a.width):
            cols = set(range(m.lane, m.lane + m.width))
            if not cols & occupied:
                occupied.update(cols)
                chosen.append(m)
        if len(chosen) < 3:
            continue
        point = _convergence(views, t, np.array([_center(m) for m in chosen]))
        if point is None:
            continue
        lane, height = point
        for m in chosen:
            m.air = "S"
            m.air_height = 0
            m.stem_confidence = 0.86
            m.air_confidence = 0.80
            m.air_curve = ((0.005, lane, 1, height, False),)


def parallel_rails(views, markers, bars):
    """Recognize adjacent thin parallel rails under a shared SLIDE root.
    Confirm each lane with a luminous center, darker sides and a pink cap.
    """
    tips = []
    for b in bars:
        if b.width != 1 or b.confidence < 0.65:
            continue
        if not tips or b.time - tips[-1][0].time > 0.018:
            tips.append([])
        tips[-1].append(b)
    idx = max((m.stream for m in markers), default=0)
    for chord in tips:
        if len({b.lane for b in chord}) < 5 or np.ptp([b.level for b in chord]) > 0.51:
            continue
        t = float(np.median([b.time for b in chord]))
        z = float(np.median([b.level for b in chord]))
        if z == 5.0:
            continue
        # Trace backwards only as far as actual end caps. Spans or counter
        # totals alone never justify replicating the missing parents.
        origins = sorted(
            {
                m.time
                for m in markers
                if m.kind == "s_end"
                and m.air == "S"
                and not m.stream
                and 0.35 < t - m.time < 5
                and not m.inferred_duration
            },
            reverse=True,
        )
        for start in origins:
            roots = [
                m
                for m in markers
                if m.kind in ("slide", "exslide")
                and 0.04 < start - m.time < 1.2
                and not m.stream
                and m.width >= len(chord)
            ]
            if len(roots) != 1:
                continue
            head = roots[0]
            if any(
                head.time < m.time < start and m.kind in ("slide", "exslide", "s_step", "s_end")
                for m in markers
            ):
                continue
            xx = np.arange(head.lane, head.lane + head.width) + 0.5
            if not all(head.lane <= b.lane < head.lane + head.width for b in chord):
                continue
            xs, ts = np.meshgrid(xx, np.linspace(start, t, 30)[1:-1])
            zz = np.full_like(ts, z)
            left, green, right = [
                _stroke(views, ts, xs + offset, zz).mean(0) for offset in (-0.5, 0, 0.5)
            ]
            xs, ts = np.meshgrid(xx, np.linspace(t - 0.012, t + 0.012, 9))
            pink = _stroke(views, ts, xs, np.full_like(ts, z), pink=True).max(0)
            valid = (green > 0.36) & (green > 0.25 + 0.5 * (left + right)) & (pink > 0.34)
            if not valid.all():
                continue
            # The full-height shafts belong to the fine rails. A wide EX
            # below them still carries its own short upward arrow.
            for key in markers:
                if key.time == start and key.kind == "ex" and key.air == "S" and key.width > 1:
                    key.air = "UC"
                    key.air_height = None
                    key.stem_confidence = 0.0
            markers[:] = [
                m
                for m in markers
                if m is not head
                and not (
                    m.time == start
                    and m.kind == "s_end"
                    and head.lane <= m.lane
                    and m.lane + m.width <= head.lane + head.width
                )
            ]
            height = round(20 * (z - 1))
            for lane in range(head.lane, head.lane + head.width):
                idx += 1
                markers.extend(
                    [
                        replace(head, stream=idx),
                        Marker(
                            start,
                            lane,
                            1,
                            "s_end",
                            0.79,
                            "S",
                            0.85,
                            air_height=height,
                            stem_confidence=0.87,
                            stream=idx,
                            air_curve=((t - start, lane, 1, height, False),),
                        ),
                    ]
                )
            break


def _line_values(v, pairs):
    t1, x1, z1, t2, x2, z2 = np.array(pairs).T
    u = np.linspace(0.05, 0.95, 24)[None, :]
    t = t1[:, None] + u * (t2 - t1)[:, None]
    x = x1[:, None] + u * (x2 - x1)[:, None]
    z = z1[:, None] + u * (z2 - z1)[:, None]
    illum = _stroke(v, t, x, z, pink=True)
    return np.stack(
        [illum.mean(1), illum[:, :6].mean(1), illum[:, 6:18].mean(1), illum[:, -6:].mean(1)], 1
    )


def angled(v, ms, bars):
    if not bars:
        return
    # Some rails are pink. Check a line in 3D camera space at the level
    # measured on its cap. A shaft-like arrow alone does not establish a path.
    options = []
    for end in bars:
        if end.confidence < 0.54 or end.level == 5:
            continue
        for m in ms:
            if m.air != "UC" or m.width != end.width or m.air_curve or m.inferred_duration:
                continue
            if not 0.13 < end.time - m.time < 1.1 or abs(_center(m) - _center(end)) < 2:
                continue
            options.append((m, end))
    if not options:
        return
    used = set()
    pairs = [(m.time, _center(m), a.level, a.time, _center(a), a.level) for m, a in options]
    matrix = np.concatenate([_line_values(v, b) for b in np.array_split(pairs, 1 + len(pairs) // 96)])
    for i in np.argsort(-matrix[:, 0]):
        avg, first, mid, last = matrix[i]
        if avg < 0.35 or first < 0.16 or mid < 0.35 or last < 0.40:
            continue
        m, b = options[i]
        if b in used or m.air_curve or sum(m.time < e.time < b.time for e in bars) > 3:
            continue
        m.air = "S"
        m.air_height = round(20 * (b.level - 1))
        m.stem_confidence = 0.88
        m.air_curve = ((b.time - m.time, b.lane, b.width, m.air_height, False),)
        used.add(b)


def tight(ms, bars):
    for seq in rapid_trains(bars):
        if len(seq) < 9 or np.median(np.diff([a.time for a in seq])) > 0.039:
            continue
        q = seq[0]
        if any(a.air in ("S", "H") and q.time - 0.3 < a.time < q.time for a in ms):
            continue
        hs = [
            m
            for m in ms
            if 0.005 < q.time - m.time < 0.048 and m.air == "UC" and abs(_center(m) - _center(q)) < 5
        ]
        if not hs:
            continue
        m = min(hs, key=lambda h: (h.kind not in ("ex", "tap"), q.time - h.time))
        m.air = "S"
        m.air_height = round(20 * (q.level - 1))
        m.stem_confidence = 0.80
        m.air_curve = ((q.time - m.time, q.lane, q.width, m.air_height, False),)


def tiered(notes, bars):
    # Lock repeated stationary rails on their own plane before considering
    # moving sources. The same screen pixel can be visible at several depths.
    options = []
    for p in notes:
        m = p.points[-1] if p.points else p.head
        if m.air not in ("S", "H") or m.air_curve or m.inferred_duration:
            continue
        if m.air_height in (None, 80) or m.stem_confidence < 0.72:
            continue
        options.append((m, p))
    locked = set()
    following = {}
    for m, p in sorted(options, key=lambda q: q[0].time, reverse=True):
        z = 1 + m.air_height * 0.05
        limit = following.get((m.lane, m.width), float("inf"))
        following[m.lane, m.width] = m.time
        hits = []
        for a in bars:
            if a.time > limit - 0.005:
                break
            if a in locked or a.confidence < 0.6 or abs(z - a.level) > 0.25:
                continue
            if a.time < m.time + 0.04 or a.time - (hits[-1].time if hits else m.time) > (
                0.95 if hits else 1.7
            ):
                continue
            if (m.lane, m.width) != (a.lane, a.width):
                continue
            if any(abs(q.time - a.time) < 0.026 for q in hits):
                continue
            hits.append(a)
        if not hits or (
            len(hits) == 2 and hits[0].time - m.time > 0.36 and hits[1].time - hits[0].time > 0.30
        ):
            continue
        if len(hits) == 1:
            # Replace a biased standard-plane ghost only when a coincident
            # high-confidence bar agrees with the attachment itself.
            if (
                len(p.air_path)
                and sum(not q.control for q in p.air_path) == 1
                and abs(hits[0].time - p.air_path[-1].time) < 0.042
                and abs(z - 5) < 1.1
            ):
                locked.add(hits[0])
                p.air_height = m.air_height
                p.air_path = [
                    Action(hits[0].time, m.lane, m.width, height=round(20 * (hits[0].level - 1)))
                ]
            continue
        p.air_height = m.air_height
        p.air_path = [Action(a.time, m.lane, m.width, height=round(20 * (a.level - 1))) for a in hits]
        locked.update(hits)


def rapid_trains(bars):
    # High-density passages leave too few temporal samples to trace a
    # centerline between each pair. Group only resolved action times.
    visible = [b for b in bars if b.confidence > 0.50]
    if len(visible) < 6:
        return
    ts = np.array([b.time for b in visible])
    cuts = np.flatnonzero(np.diff(ts) > 0.092) + 1
    for i, j in pairwise([0, *cuts, len(ts)]):
        if j - i < 6:
            continue
        seq = visible[i:j]
        if np.ptp([v.level for v in seq]) < 1 or np.mean(np.diff(ts[i:j]) > 0.010) < 0.84:
            continue
        yield seq


def repeated_rows(strip, markers, bars):
    rows = defaultdict(list)
    for m in markers:
        if m.inferred_duration and m.air_height is not None:
            rows[round(m.time * HZ) - OVERLAP_ROWS].append(m)
    if not rows:
        return
    for m in markers.copy():
        k = round(m.time * HZ)
        if m.kind not in ("tap", "ex") or k in rows or m.width < 5:
            continue
        template = next(
            (
                g
                for t, g in reversed(list(rows.items()))
                if 0 < k - t < HZ * 1.6
                and len(g) >= 3
                and min(a.lane for a in g) == m.lane
                and max(a.lane + a.width for a in g) == m.lane + m.width
            ),
            None,
        )
        if not template:
            continue
        future = [b for b in bars if 0.06 < b.time - m.time < 1.2 and b.confidence > 0.55]
        if not any(
            sum(
                abs(b.time - a.time) < 0.019
                and b.lane == a.lane
                and b.width == a.width
                and any(abs(1 + h.air_height * 0.05 - b.level) < 0.31 for h in template)
                for b in future
            )
            >= 3
            for a in future
        ):
            continue
        if any(
            m.time < a.time < m.time + 1.2 and a.kind == "s_end" and not a.inferred_duration
            for a in markers
        ):
            continue
        b, g, r = np.moveaxis(strip[k + 2 : k + 8].astype("f"), 2, 0)
        if not len(g):
            continue
        green = g - np.maximum(b, r)
        if (
            np.mean(
                [
                    green[:, round(COL * _center(a)) - 4 : round(COL * _center(a)) + 4].max() > 40
                    for a in template
                ]
            )
            < 0.80
        ):
            continue
        for a in template:
            markers.append(replace(a, time=m.time + OVERLAP_ROWS / HZ, confidence=0.72))
        m.air = ""
        m.air_confidence = 0.0


def vertical_caps(strip, markers, bars):
    for q in rapid_trains(bars):
        counts = Counter((b.lane, b.width) for b in q)
        spans = {span for span, c in counts.items() if c >= 3}
        if len(spans) < 3:
            continue
        starts = defaultdict(dict)
        for m in markers:
            if 0 < q[0].time - m.time < 0.3 and m.kind == "s_end" and (m.lane, m.width) in spans:
                starts[m.time][m.lane, m.width] = m
        for t, src in starts.items():
            levels = [a.air_height for a in src.values() if a.air_height is not None]
            if len(levels) < 2:
                continue
            y = round(t * HZ)
            b, g, r = np.moveaxis(strip[y - 4 : y + 9].astype("f"), 2, 0)
            for x, w in sorted(spans - src.keys()):
                if not len(g):
                    continue
                green = (g - np.maximum(b, r))[:, x * COL : (x + w) * COL]
                if np.mean(green.max(0) > 50) < 0.32:
                    continue
                markers.append(
                    Marker(
                        t,
                        x,
                        w,
                        "s_end",
                        0.70,
                        "S",
                        0.84,
                        air_height=round(float(np.median(levels))),
                        stem_confidence=0.90,
                    )
                )


def dense_paths(paths, bars):
    # Re-estimate the already linked portion from independent multi-view bars.
    for seq in rapid_trains(bars):
        t, u = seq[0].time, seq[-1].time
        base = [(p, p.points[-1] if p.points else p.head) for p in paths]
        linked = [
            (p, m)
            for p, m in base
            if any(t - 0.17 < a.time < u + 0.016 and not a.control for a in p.air_path)
        ]
        if not linked:
            continue
        anchor = max(m.time for p, m in linked)
        if anchor >= t or any(abs(m.time - anchor) > 0.020 for p, m in linked):
            continue

        def action(b):
            return Action(b.time, b.lane, b.width, height=round(20 * (b.level - 1)))

        def update(p, events, t=t, u=u):
            before = [a for a in p.air_path if a.time < t - 0.027]
            after = [a for a in p.air_path if a.time > u + 0.025]
            p.air_path = before + events + after

        # On parallel vertical rails a nearby bar on a different lane
        # must never displace the next one on the same stem.
        spans = defaultdict(list)
        for b in seq:
            spans[b.lane, b.width].append(b)
        if (
            sum(len(v) for v in spans.values() if len(v) >= 3) >= len(seq) * 0.8
            and sum(len(v) >= 3 for v in spans.values()) >= 3
        ):
            group = [
                (p, m)
                for p, m in base
                if m.time < t
                and abs(m.time - anchor) < 0.02
                and len(spans[m.lane, m.width]) >= 3
                and (m.stem_confidence > 0.65 or m.air == "S")
            ]
            if len(group) < 2:
                continue
            levels = [m.air_height for p, m in group if m.air_height is not None]
            for p, m in group:
                if levels and np.ptp(levels) <= 20:
                    p.air_height = round(float(np.median(levels)))
                update(p, [action(b) for b in spans[m.lane, m.width]])
            continue
        if len({(m.lane, m.width) for p, m in linked}) != 1:
            continue
        if any(t + 0.02 < m.time < u - 0.02 and m.air in ("S", "H") for p, m in base):
            continue
        if len(linked) > 1 and len(seq) < 3 * len(linked):
            continue
        # One anchor can emit interleaved actions. Missing detections
        # must not change the parity of every subsequent observation.
        period = np.median(np.diff([b.time for b in seq]))
        chains = [[] for _ in linked]
        slot = 0
        for j, b in enumerate(seq):
            if j:
                slot += max(1, round((b.time - seq[j - 1].time) / period))
            chains[slot % len(linked)].append(action(b))
        for (p, m), events in zip(linked, chains):
            if events:
                update(p, events)


def recover_anchors(paths, orphans, bars):
    # Several overlapping slides can terminate in a fan of vertical AIRs.
    # Only restore a missing ground parent for a measured cap, when the
    # other rails at that instant agree on the start of the slide group.
    for seq in rapid_trains(bars):
        counts = Counter((b.lane, b.width) for b in seq)
        spans = {s for s, n in counts.items() if n >= 3}
        if len(spans) < 3 or sum(counts[s] for s in spans) < len(seq) * 0.8:
            continue
        for m in orphans.copy():
            if not (
                m.kind == "s_end" and (m.lane, m.width) in spans and 0.01 < seq[0].time - m.time < 0.32
            ):
                continue
            siblings = [
                p
                for p in paths
                if p.kind in ("slide", "exslide")
                and p.points[-1].time == m.time
                and (p.points[-1].lane, p.points[-1].width) in spans
                and not any(v.kind == "s_step" for v in p.points)
                and not p.inferred_parent
            ]
            if len(siblings) < 2 or len({p.head.time for p in siblings}) != 1:
                continue
            best = min(siblings, key=lambda p: abs(_center(m) - _center(p.points[-1])))
            paths.append(replace(best, points=[m], air_path=[], inferred_parent=True))
            orphans.remove(m)


def rapid_markers(markers, bars):
    """A staircase of short AIRs may cover the tails under a wider TAP or EX."""
    unused = set(range(len(bars)))
    extra = []
    for m in markers:
        if m.kind not in ("ex", "tap") or m.width < 5:
            continue
        match = [
            i
            for i, a in enumerate(bars)
            if i in unused
            and 0.002 < a.time - m.time < 0.037
            and m.lane <= a.lane
            and a.lane + a.width <= m.lane + m.width
            and a.width < m.width
            and a.confidence > 0.68
        ]
        if len({(bars[i].lane, bars[i].width) for i in match}) < 2 or not any(
            abs(bars[i].level - 5) > 0.35 for i in match
        ):
            continue
        for i in match:
            a = bars[i]
            if any(
                abs(other.time - a.time) < 0.018
                and (other.lane, other.width) == (a.lane, a.width)
                and other is not m
                and (other.inferred_duration or other.kind not in ("s_end", "s_step"))
                for other in markers
            ):
                continue
            extra.append(
                Marker(
                    m.time + OVERLAP_ROWS / HZ,
                    a.lane,
                    a.width,
                    "s_end",
                    0.8,
                    "S",
                    a.confidence,
                    inferred_duration=True,
                    air_height=round(20 * (a.level - 1)),
                    stem_confidence=1.0,
                )
            )
            unused.remove(i)
            m.air = ""
            m.air_confidence = 0.0
    markers.extend(extra)
    markers.sort(key=lambda a: (a.time, a.lane))


def short_actions(paths, bars):
    # Associate only the exact, recovered span with an immediately following
    # action. Ordinary AIR chains use a separate trajectory search.
    for p in paths:
        if not p.points or not p.points[-1].inferred_duration:
            continue
        m = p.points[-1]
        if m.air != "S" or m.air_height is None:
            continue
        a = next(
            (
                b
                for b in bars
                if (b.lane, b.width) == (m.lane, m.width)
                and abs(b.time - m.time) < 0.036
                and abs(20 * (b.level - 1) - m.air_height) < 5
            ),
            None,
        )
        if a:
            p.air_height = m.air_height
            p.air_path.append(Action(max(m.time + 1 / HZ, a.time), m.lane, m.width, height=m.air_height))


class Grid:
    def __init__(self, ob, rate=44.0):
        self.ob = ob
        self.rate = rate
        self.rows = {}

    def sample(self, start, stop):
        # Reuse only the recent slices consumed by nearby chords.
        while self.rows and next(iter(self.rows)) < (stop - 3) * self.rate:
            self.rows.pop(next(iter(self.rows)))
        ix = np.arange(math.ceil((start + 0.008) * self.rate), math.floor((stop - 0.008) * self.rate) + 1)
        missing = np.array([i for i in ix if i not in self.rows])
        if len(missing):
            for ids in np.array_split(missing, 1 + len(missing) // 75):
                self.rows.update(zip(ids, volume(self.ob, ids / self.rate)))
        if len(ix) == 0:
            return ix, None
        return ix / self.rate, np.stack([self.rows[int(i)] for i in ix])


def propagate(state, grid, axis):
    return np.minimum(
        np.minimum.accumulate(state - grid, axis) + grid,
        np.flip(np.minimum.accumulate(np.flip(state + grid, axis), axis), axis) - grid,
    )


def backwards(cube, end, origins):
    first = min(a[0].time for a in origins)
    times, g = cube.sample(first, end.time)
    if len(times) < 2:
        return []
    Xdist = X * 0.235
    Zdist = Z[:, None] * 0.20
    z = 1 + end.height * 0.05
    state = 0.52 * np.abs(X[None, :] - _center(end)) + 0.48 * np.abs(Z[:, None] - z)
    history = []
    for row in g[::-1]:
        state = propagate(propagate(state, Xdist, 1), Zdist, 0) + 1 - np.clip(row / 0.74, 0.0, 1.0)
        history.append(state)
    history.reverse()
    results = []
    for m, _, fixed in origins:
        i = np.searchsorted(times, m.time + 0.007)
        n = len(times) - i
        if n < 2:
            results.append(None)
            continue
        x0 = _center(m)
        reg = 0.32 * np.abs(Z - fixed) if fixed else (0.065 * np.abs(Z - 5) + 0.033 * np.abs(Z - z))
        cost = history[i] + 0.61 * np.abs(X - x0) + reg[:, None]
        u, v = np.unravel_index(cost.argmin(), cost.shape)
        avg = cost[u, v] / n
        track = []
        for j in range(i, len(times)):
            track.append((times[j], X[v], Z[u], g[j, u, v]))
            if j + 1 == len(times):
                break
            q = history[j + 1] + np.abs(Xdist - Xdist[v]) + np.abs(Zdist - Zdist[u])
            u, v = np.unravel_index(q.argmin(), q.shape)
        _, xs, zs, _ = np.array(track).T
        boundary = abs(xs[0] - x0) + abs(xs[-1] - _center(end))
        zerr = abs(zs[-1] - z) + (abs(zs[0] - fixed) if fixed else 0)
        results.append((track, float(avg), float(boundary), float(zerr)))
    return results


def _bend(cube, head, end, z0):
    """Test a single change of slope against a straight height interpolation.

    A strong climb and descent may have identical endpoints. In that case a
    smoothness prior alone can incorrectly flatten most of the airborne arc.
    """
    duration = end.time - head.time
    if duration < 0.14 or duration > 2.25:
        return None
    t, g = cube.sample(head.time, end.time)
    if len(t) < 5:
        return None
    phase = (t - head.time) / duration
    x = _center(head) + (_center(end) - _center(head)) * phase
    z1 = 1 + end.height / 20
    zi = z0 + (z1 - z0) * phase
    ix = np.rint(4 * x - 2).astype(int).clip(0, len(X) - 1)
    ti = np.arange(len(t))
    line = g[ti, np.rint((zi - 1) * 4).astype(int).clip(0, len(Z) - 1), ix].mean()
    if line > 0.83:
        return []
    slots = np.linspace(0.2, 0.8, 13)
    ahead = np.minimum(phase[None, :] / slots[:, None], 1)
    after = np.maximum((phase[None, :] - slots[:, None]) / (1.0 - slots[:, None]), 0)
    values = z0 + (Z[:, None, None] - z0) * ahead + (z1 - Z[:, None, None]) * after
    iz = np.rint((values - 1) * 4).astype(int).clip(0, len(Z) - 1)
    response = g[ti, iz, ix].mean(2)
    score = response - 0.08 * np.abs(slots - 0.5)
    i, j = np.unravel_index(score.argmax(), score.shape)
    if response[i, j] < max(0.39, line + 0.095):
        return [] if line > 0.54 else None
    u = slots[j]
    width = round(head.width + (end.width - head.width) * u)
    col = max(0, min(16 - width, round(head.lane + (end.lane - head.lane) * u)))
    return [Action(head.time + float(u) * duration, col, width, True, round(20 * (float(Z[i]) - 1)))]


def curves(tr, head, end, z0, cube):
    model = _bend(cube, head, end, z0)
    if model is not None:
        return model
    times, x, z, _ = np.array(tr).T
    dt = end.time - head.time
    zend = 1 + end.height * 0.05
    full_t = np.r_[head.time, times, end.time]
    x = np.r_[_center(head), x, _center(end)]
    z = np.r_[z0, z, zend]
    if dt < 0.14:
        return []
    chosen = []
    remain = [(0, len(x) - 1)]
    while remain:
        i, j = remain.pop()
        if j - i < 2:
            continue
        d = (full_t[i + 1 : j] - full_t[i]) / (full_t[j] - full_t[i])
        deviation = np.hypot(
            x[i + 1 : j] - (x[i] + d * (x[j] - x[i])), z[i + 1 : j] - (z[i] + d * (z[j] - z[i]))
        )
        k = int(np.argmax(deviation))
        if deviation[k] < 0.88:
            continue
        idx = i + k + 1
        chosen.append(idx)
        remain.extend([(i, idx), (idx, j)])
    out = []
    for k in sorted(chosen):
        w = round(head.width + (end.width - head.width) * (full_t[k] - head.time) / dt)
        p = min(16 - w, max(0, round(x[k] - w * 0.5)))
        out.append(Action(float(full_t[k]), p, w, True, round(20 * (z[k] - 1))))
    return out


def _partners(items):
    """Relative side of a pair of overlapping, equal-width parallel bars."""
    side = []
    for m, h in items:
        adjacent = [
            np.sign(a.lane - m.lane)
            for a, z in items
            if abs(a.time - m.time) < 0.017
            and abs(h - z) < 0.27
            and a.width == m.width
            and 0 < abs(a.lane - m.lane) <= m.width
        ]
        side.append(adjacent[0] if len(adjacent) == 1 else 0)
    return side


def _link_bars(ob, paths, bars):
    # lock the height of the first visible stem in complete paths as well
    for p in paths:
        m = p.points[-1] if p.points else p.head
        if p.air_path and m.air == "S" and m.air_height is not None and m.stem_confidence > 0.75:
            p.air_height = m.air_height
    if not any(abs(row[3] - 5.0) > 0.25 for row in bars):
        return
    raw = bars
    pending = []
    cube = Grid(ob)
    trains = [(seq[0].time, seq[-1].time) for seq in rapid_trains(bars)]
    assigned = [a for p in paths for a in p.air_path if not a.control]
    for t, x, w, z, conf in raw:
        if any(
            abs(t - m.time) < 0.020
            and abs(_center(m) - x - w * 0.5) < 0.6
            and abs(m.height / 20.0 + 1 - z) < 0.51
            for m in assigned
        ):
            continue
        if abs(z - 5) < 0.29 and not any(abs(y[3] - 5) > 0.3 and abs(y[0] - t) < 1 for y in raw):
            continue
        if conf < 0.5:
            continue
        pending.append((Action(t, x, w, False, round(20 * (z - 1))), conf))
    groups = []
    for m in pending:
        if not groups or m[0].time - groups[-1][0][0].time > 0.017:
            groups.append([])
        groups[-1].append(m)
    for group in groups:
        when = group[0][0].time
        # A bright stem can project across unrelated earlier TAPs. Once a
        # rapid passage has a supported incoming rail, do not activate a
        # second tentative source on a key with no visible AIR marker.
        ongoing = any(
            a - 0.017 <= when <= b + 0.017
            and any(
                p.air_path
                and a - 0.21 <= p.air_path[-1].time < when
                and (p.points[-1] if p.points else p.head).air in ("S", "H")
                for p in paths
            )
            for a, b in trains
        )
        origins = []
        owners = []
        priors = []
        for p in paths:
            tail = p.points[-1] if p.points else p.head
            tag = tail.air
            m = p.air_path[-1] if p.air_path else tail
            dt = when - m.time
            if dt < 0.045 or dt > (0.92 if p.air_path else 2.25):
                continue
            if p.air_path and m.control:
                continue
            if ongoing and not p.air_path and not tag:
                continue
            conf = tail.stem_confidence
            z = 1 + tail.air_height / 20 if tail.air_height is not None else 5.0
            if not p.air_path and tag not in ("H", "S") and (conf < 0.73 or tag not in ("", "UC")):
                continue
            if not any(abs(_center(e) - _center(m)) < 3 + dt * 48 for e, c in group):
                continue
            known = 1 + m.height * 0.05 if p.air_path else z if conf > 0.65 else 5.0
            origins.append((m, "S" if conf > 0.73 else tag, known))
            owners.append(p)
            priors.append(conf)
        if not origins:
            continue
        cost = np.full((len(group), len(origins) + len(group)), 1.9)
        choices = {}
        starts = _partners([(m, z) for m, _, z in origins])
        sides = _partners([(a, 1 + a.height * 0.05) for a, _ in group])
        for i, (end, conf) in enumerate(group):
            h1 = 1 + end.height / 20
            for j, hit in enumerate(backwards(cube, end, origins)):
                if hit is None:
                    continue
                m, kind, h0 = origins[j]
                tr, avg, dx, dz = hit
                start_score = priors[j]
                delta = abs(_center(end) - _center(m))
                width = abs(end.width - m.width)
                dt = end.time - m.time
                # Known end of a rail, or a new anchor made visible by a low shaft.
                q = 0.56 * avg + 0.31 * math.log1p(dt) + 0.028 * min(dx, 4) + 0.018 * min(dz, 5)
                q += 0.018 * width + 0.01 * min(delta, 10) + 0.014 * min(abs(h0 - h1), 5)
                if owners[j].air_path:
                    q += 0.11
                else:
                    q += 0.135 * (1 - start_score)
                direct = delta < 0.55 and abs(h0 - h1) < 0.55
                if starts[j] * sides[i] < 0:
                    q += 0.12
                elif direct:
                    q -= 0.19
                if abs(h0 - h1) < 0.31:
                    q -= 0.08
                if width == 0:
                    q -= 0.05
                if avg > 0.90 and not (direct and dt < 0.55):
                    continue
                if h1 == 5.0 and h0 == 5.0 and not owners[j].air_path and kind not in ("S", "H"):
                    continue
                if q >= 0.85:
                    continue
                cost[i, j] = q + 0.1 * (1 - conf)
                choices[i, j] = tr
        for i, j in zip(*linear_sum_assignment(cost)):
            if (i, j) not in choices:
                continue
            m, kind, h0 = origins[j]
            p = owners[j]
            end = group[i][0]
            tr = choices[i, j]
            if not p.air_path:
                p.air_height = round(20 * (h0 - 1))
            p.air_path.extend(curves(tr, m, end, h0, cube))
            p.air_path.append(end)


def quiet_end(ob, head):
    """Find a violet terminal or a clean cutoff on an unjudged, level rail."""
    if head.air_height in (None, 80) or head.stem_confidence < 0.75:
        return None
    level = 1 + head.air_height * 0.05
    lag = np.arange(-18, 1150, 2) / HZ
    ts = head.time + lag
    i, x, y, p, ok = project(ob, ts, np.full(len(ts), _center(head)), np.full(len(ts), level))
    q = sample(
        ob,
        i[:, :, None],
        x[:, :, None] + head.width * p[:, :, None] * np.linspace(-0.39, 0.39, 11),
        y[:, :, None],
    )
    denom = np.maximum(1, ok.sum(1))
    violet = (np.maximum(0, -q).mean(2) * ok).sum(1) / denom
    green = (np.maximum(0, q[:, :, 4:7]).max(2) * ok).sum(1) / denom
    origin = 9
    visible = green[origin:] > 15
    gap = np.flatnonzero(np.convolve(visible.astype(int), np.ones(10), mode="valid") == 0)
    if not len(gap):
        return None
    stop = int(gap[0])
    if stop > 6 and np.mean(visible[:stop]) < 0.65:
        return None
    end = origin + stop
    left = max(origin + 1, end - 1)
    peak = int(np.argmax(violet[left : end + 13]) + left)
    if 25 <= violet[peak] < 95 and np.max(green[: max(origin + 5, end)]) > 32:
        if stop <= 4 and (head.stem_confidence < 0.95 or level == 1):
            return None
        return Action(
            max(head.time + 0.003, float(ts[peak] - 0.003)), head.lane, head.width, True, head.air_height
        )
    if level == 1 and lag[end] > 0.09 and green[origin:end].mean() > 38 and head.stem_confidence > 0.78:
        # A glow can persist for a frame after the actual termination.
        lo = max(origin + 5, end - 17)
        search = np.arange(lo, end + 1)
        loss = green[search - 2] - green[search + 1]
        if loss.max() > 26:
            return Action(float(ts[search[loss.argmax()]]), head.lane, head.width, True, 0)
    return None


def _ground_curve(views, path):
    """Resolve the transition to or from height 1 in a single gesture.

    The same endpoints can describe an immediate lift, a straight ramp or
    a throw. Sample only the short gesture in 3D; an uncertain fit keeps
    the previous trace. This stage does not add or remove any judgement.
    """
    m = path.points[-1] if path.points else path.head
    end = path.air_path[-1]
    if m.air_curve or end.control or any(not a.control for a in path.air_path[:-1]):
        return
    if (path.air_height == 0) == (end.height == 0):
        return
    dt = end.time - m.time
    if not 0.10 < dt < 1.8:
        return
    z0, z1 = 1 + path.air_height / 20, 1 + end.height / 20
    t = np.linspace(0.0, 1.0, 30)[1:-1]
    data = volume(views, m.time + t * dt)
    if path.air_height == 0:
        # A low attachment can lead directly into a horizontal rail.
        ix = round(4 * _center(end) - 2)
        iz = round(4 * (z1 - 1))
        if iz < len(Z) and data[:, iz, ix].mean() > 0.58:
            path.air_path = [replace(end, time=m.time + 0.005, control=True), end]
        return
    # Fit horizontal position independently of the height apex. An arc
    # seen edge-on in the standard projection can otherwise look flat.
    phases = np.vstack(
        [t, t**2, 1 - (1 - t) ** 2, (1 - np.cos(np.pi * t)) * 0.5, np.ones_like(t), np.zeros_like(t)]
    )
    xx = _center(m) + (_center(end) - _center(m)) * phases
    shapes = [z0 + (z1 - z0) * t]
    for top in np.arange(z0, min(10.5, z0 + 4.1), 0.5):
        for peak in (0.05, 0.25, 0.4, 0.5, 0.6, 0.75):
            left = np.minimum(1, t / peak)
            right = np.maximum(0, (t - peak) / (1 - peak))
            shapes.extend(
                (
                    top - (top - z0) * (1 - left) ** 2 - (top - z1) * right**2,
                    z1 + (top - z1) * np.sqrt(1 - right**2) - (top - z0) * (1 - left) ** 2,
                    top - (top - z0) * (1 - left) - (top - z1) * right,
                )
            )
    xxid = np.rint(xx * 4 - 2).astype(int).clip(0, len(X) - 1)
    zzid = np.rint(4 * (np.array(shapes) - 1)).astype(int).clip(0, len(Z) - 1)
    support = data[np.arange(len(t)), zzid[:, None, :], xxid].mean(-1)
    i, j = np.unravel_index(support.argmax(), support.shape)
    if i == 0 or support[i, j] < max(0.36, support[0, 0] + 0.13):
        return
    controls = []
    for row in (1, 6, 12, 17, 22, 25, 27):
        w = round(m.width + (end.width - m.width) * t[row])
        lane = int(np.clip(round(xx[j, row] - w * 0.5), 0, 16 - w))
        controls.append(
            Action(float(m.time + t[row] * dt), lane, w, True, round(20 * (shapes[i][row] - 1)))
        )
    path.air_path = [*controls, end]


def connect(views, paths, bars):
    """Add height-aware actions, then check for a visible unjudged cutoff."""
    tiered(paths, bars)
    _link_bars(views, paths, bars)
    dense_paths(paths, bars)
    for path in paths:
        if path.air_path:
            _ground_curve(views, path)
            continue
        m = path.points[-1] if path.points else path.head
        if m.air != "S":
            continue
        end = quiet_end(views, m)
        if end is not None and end.time < views.times[-1]:
            path.air_height = m.air_height
            path.air_path.append(end)


def hidden_holds(strip, ms, bars):
    # A landing on top of a HOLD head hides its orange lip but leaves
    # a continuous yellow ribbon up to the independently visible AIR base.
    extra = []
    for m in ms:
        if m.kind != "h_end" or m.air != "S" or m.inferred_duration or m.width < 2 or m.width > 8:
            continue
        y = round(m.time * HZ)
        if y < 88 or y > len(strip):
            continue
        same = [
            a
            for a in ms
            if a.time < m.time - 0.008
            and (a.lane, a.width) == (m.lane, m.width)
            and a.kind in ("hold", "exhold", "h_end")
        ]
        if same and max(same, key=lambda a: a.time).kind in ("hold", "exhold"):
            continue
        left = m.lane * COL + 4
        right = (m.lane + m.width) * COL - 4
        lo = max(0, y - HZ * 2)
        pixels = strip[lo:y, left:right:3].astype("f")
        b, g, r = np.moveaxis(pixels, 2, 0)
        yellow = (g > 129) & (r > 160) & (g > b + 25) & (r > b + 25)
        # A slide can hide a HOLD of the same span. Require the independent
        # orange stripe and the two diverging slide tails beside this cap.
        shared = [
            a
            for a in ms
            if a.kind == "slide"
            and (a.lane, a.width) == (m.lane, m.width)
            and 0.1 < m.time - a.time < 1.8
        ]
        if shared and sum(a.kind == "s_end" and a.time == m.time and a.air == "S" for a in ms) >= 2:
            start = max(a.time for a in shared)
            inside = yellow[round(start * HZ) - lo + 8 : -8]
            if (
                inside.size
                and inside.mean() > 0.29
                and not any(a.time == start and (a.lane, a.width) == (m.lane, m.width) for a in extra)
            ):
                extra.append(Marker(start, m.lane, m.width, "hold", 0.73))
                continue
        wide = strip[lo:y, ::8]
        back = ((wide[:, :, 1] > 156) & (wide[:, :, 2] > 169)).mean(1)
        dense = back > 0.62
        if dense[-58:-8].mean() < 0.68:
            continue
        hits = [
            a
            for a in bars
            if a.level < 1.32
            and a.confidence > 0.59
            and 0.12 < m.time - a.time < 2
            and min(m.lane + m.width, a.lane + a.width) - max(a.lane, m.lane) >= 0.30 * m.width
        ]
        # An orange lower lip may remain visible in the middle of the light.
        orange = ((r - g > 60) & (g - b > 33) & (r > 101)).mean(1)
        bright = np.minimum(b, np.minimum(g, r)).mean(1)
        starts = np.flatnonzero((orange[:-6] > 0.5) & (bright[6:] > 96))
        places = [round(a.time * HZ) - lo for a in hits] + [i + 3 for i in starts]
        for i in sorted(places, reverse=True):
            if not 0 <= i < y - lo - 68:
                continue
            if yellow[i + 11 : -7].mean() < 0.74:
                continue
            if np.mean(dense[i:-8]) < 0.68:
                continue
            at = (lo + i) / HZ
            if any(
                abs(a.time - at) < 0.017
                and (m.lane, m.width) == (a.lane, a.width)
                and a.kind in ("hold", "exhold")
                for a in extra
            ):
                continue
            extra.append(Marker(float(at), m.lane, m.width, "hold", 0.70))
            break
    ms.extend(extra)
