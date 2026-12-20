"""Link visible SLIDE joints by tracing the cyan centerline, including crossings."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from . import counter, junctions
from .edges import OVERLAP_ROWS, Marker
from .projection import COL, HZ
from .steps import staircases, stroke


@dataclass
class PathNote:
    head: Marker
    kind: str
    points: list[Marker]
    no_line: bool = False
    air_path: list = field(default_factory=list)
    inferred_parent: bool = False
    shared_steps: bool = False
    air_height: int = 80
    inferred_rail: bool = False
    inferred_arrow: bool = False
    stacked: bool = False
    same_frame: bool = False


def _center(m):
    return m.lane + m.width / 2


@dataclass
class _Trace:
    source: Marker
    end: Marker
    cost: float
    hidden: bool
    rows: np.ndarray
    centers: np.ndarray
    support: np.ndarray
    evidence: float = -math.inf
    adjustment: float = 0.0


# Positions are eighths of a lane. Velocity is displacement in 10 ms.
_X = np.arange(128, dtype=np.float32)
_SPEED = np.array(
    [-16, -12, -10, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16], np.int16
)
_PREVIOUS = (_X[None, :] - _SPEED[:, None]).astype(np.int16)
_PENALTY = (np.abs(_SPEED[:, None]) * 0.007 + ((_PREVIOUS < 0) | (_PREVIOUS > 127)) * 35).astype("f")
_PREVIOUS = _PREVIOUS.clip(0, 127)
_INDEX = np.arange(len(_SPEED))[:, None]
_TURN = (_SPEED[:, None] * 0.095).astype("f")
_TURN_COST = np.abs(_TURN - _TURN.T)


def _ink(strip, rows):
    pixels = cv2.resize(strip[rows], (128, len(rows)), interpolation=cv2.INTER_AREA).astype("f")
    b, g, r = np.moveaxis(pixels, 2, 0)
    bg = np.minimum(b, g)
    bright = np.clip((bg - 86) / 105, 0, 1) * np.clip((bg - r - 32) / 132, 0, 1)
    contrast = np.maximum(0, bright - cv2.blur(bright, (7, 1)))
    ridge = np.clip(bright + 0.68 * contrast, 0, 1)
    ribbon = np.clip((b - r - 20) / 57, 0, 1) * np.clip((b - 54) / 53, 0, 1)
    return ridge, ribbon


def _routes(strip, head, ends):
    """One forward pass per source. Changing direction costs more than crossing."""
    t0 = round(head.time * HZ)
    rows = np.arange(t0 + 6, round(ends[-1].time * HZ) - 2, 6)
    rows = rows[(rows >= 0) & (rows < len(strip))]
    if not len(rows):
        return
    ridge, ribbon = _ink(strip, rows)
    distance = np.abs(_X + 0.5 - _center(head) * 8)
    state = np.broadcast_to(distance * (0.16 if head.width >= 7 else 0.26), _PENALTY.shape)
    history = []
    ix = 0
    for level, y in enumerate(rows):
        history.append(state)
        # The transition is min(previous + 0.095 * absolute velocity change).
        # A pair of cumulative minima replaces a quadratic search over velocities.
        left = np.minimum.accumulate(state - _TURN, axis=0) + _TURN
        right = np.minimum.accumulate((state + _TURN)[::-1], axis=0)[::-1] - _TURN
        state = np.minimum(left, right)[_INDEX, _PREVIOUS]
        state += _PENALTY + 1 - ridge[level] - 0.08 * ribbon[level]
        while ix < len(ends) and round(ends[ix].time * HZ) <= y + 10:
            end = ends[ix]
            ix += 1
            n = level + 1
            dx = _X + 0.5 - _center(end) * 8
            rest = (round(end.time * HZ) - y) / 6
            arrival = state + 0.18 * np.abs(dx + _SPEED[:, None] * rest) + 0.04 * np.abs(dx)
            v, x = divmod(int(arrival.argmin()), 128)
            score = float(arrival[v, x]) / n
            line = np.linspace(_center(head) * 8, _center(end) * 8, n + 2)[1:-1]
            linear = np.rint(line - 0.5).astype(int).clip(0, 127)
            step = np.arange(n)
            straight = ridge[step, linear].mean()
            blue = np.mean(ribbon[step, linear] > 0.24)
            if score > 0.95 and blue < 0.75:
                continue
            path = np.empty(n, np.int16)
            for k in range(n - 1, -1, -1):
                path[k] = x
                x = _PREVIOUS[v, x]
                v = int((history[k][:, x] + _TURN_COST[v]).argmin())
            strength = ridge[step, path]
            same = (head.lane, head.width) == (end.lane, end.width)
            hidden = bool(blue > 0.74 and straight < 0.18 and (same or np.mean(strength > 0.65) < 0.24))
            if hidden:
                score = min(score, 0.14 if same else 0.38)
                if same:
                    path = linear
                    strength = ridge[step, path]
            cost = (
                score
                + 0.40 * min(0.90, math.log1p(end.time - head.time))
                + 0.009 * abs(end.width - head.width)
            )
            cost += 0.002 * abs(_center(head) - _center(end)) - 0.1 * max(0, float(straight) - 0.75)
            yield _Trace(head, end, cost, hidden, rows[:n], (path + 0.5) / 8, strength)


def _all_routes(strip, heads, ends, ribbons=None):
    if not ends:
        return
    b, _, r = np.moveaxis(strip[::18, ::3], 2, 0)
    # NCL ribbons can have almost no green in the dim part of the gradient.
    ink = np.any((b > 66) & (b.astype("i2") - r > 23), axis=1)
    gaps = np.flatnonzero(np.convolve(ink.astype(int), np.ones(4), mode="same") == 0) * 18 / HZ
    if ribbons is not None and len(ribbons) >= 103:
        # A blue stage can keep the color gate open for minutes. Stop routes
        # across a sustained absence of both a band and a playable centerline.
        support = ribbons[:, :, :2].max(axis=(1, 2))
        empty = np.flatnonzero(maximum_filter1d(support, 103) < 25)
        gaps = np.union1d(gaps, (empty + 0.375) / 150)
    for head in heads:
        ix = np.searchsorted(gaps, head.time + 0.085)
        until = gaps[ix] + 0.07 if ix < len(gaps) else np.inf
        choices = []
        for end in ends:
            dt = end.time - head.time
            if dt <= 0.012:
                continue
            if dt > 0.68 and end.time > until:
                break
            if abs(_center(end) - _center(head)) <= 210 * dt + 5:
                choices.append(end)
        if choices:
            yield from _routes(strip, head, choices)


def _distinct(a, b):
    """Shared caps require separate physical ridges, or two supported NCL endpoints."""
    rows = a.rows
    other = np.interp(rows, b.rows, b.centers)
    apart = np.abs(a.centers - other) > 0.68
    support = (a.support > 0.45) & (np.interp(rows, b.rows, b.support) > 0.45)
    return np.mean(apart & support) > 0.16 or (a.hidden and b.hidden)


def _parallel_curves(strip, trace, occupied):
    """Check for two independent ridges sharing both caps.

    Ignore nearby ridges that already have a path. Requiring sustained evidence
    keeps a brief crossing or one broad highlight from duplicating a slide.
    """
    rows = trace.rows
    if trace.hidden or len(rows) < 9:
        return None
    b, g, r = np.moveaxis(strip[rows].astype("f"), 2, 0)
    signal = cv2.blur(np.minimum(b, g) - r, (3, 1))
    window = np.ones((1, 9), np.uint8)
    left = cv2.erode(signal, window, anchor=(8, 0))
    right = cv2.erode(signal, window, anchor=(0, 0))
    peak = (signal >= cv2.dilate(signal, window)) & (signal > 72) & (np.minimum(b, g) > 126)
    peak &= signal - np.maximum(left, right) > 16
    rr, xx = np.where(peak)
    if not len(rr):
        return None
    x = (np.arange(16 * COL) + 0.5) / COL
    dist = np.abs(x[xx] - trace.centers[rr])
    for other in occupied:
        if other is trace or other.rows[-1] < rows[0] or other.rows[0] > rows[-1]:
            continue
        center = np.interp(rows[rr], other.rows, other.centers, left=-100, right=-100)
        delta = np.abs(center - x[xx])
        dist[(delta < 1) & (delta < dist + 0.1)] = 100
    costs = np.full(peak.shape, 100.0, np.float32)
    costs[rr, xx] = dist
    ix = np.arange(len(rows))
    p = costs.argmin(1)
    valid = costs[ix, p] < 1.2
    costs[np.abs(x[None, :] - x[p, None]) < 0.35] = 100
    q = costs.argmin(1)
    twin = valid & (costs[ix, q] < max(4, trace.source.width * 1.2))
    ratio = twin.mean()
    n = max(1, len(rows) // 4)
    persistence = min(twin[:n].mean(), twin[-n:].mean())
    if not (
        (ratio > 0.60 and persistence > 0.40)
        or (trace.source.branch_confidence > 0.22 and ratio > 0.17 and persistence > 0.08)
        or (ratio > 0.28 and persistence > 0.20 and len(rows) >= 22)
    ):
        return None
    # Keep the original trace where the two lines meet. Bridge a short loss
    # of contrast, but do not fit the visible shape of the other lane.
    p0 = np.where(valid, x[p], trace.centers)
    p1 = np.where(twin, x[q], p0)
    a, b = np.minimum(p0, p1), np.maximum(p0, p1)
    # At a discontinuity one line can continue while the other jumps across it.
    reliable = np.flatnonzero(twin)
    inverse = False
    one, two = a.copy(), b.copy()
    for i, j in pairwise(reliable):
        if j - i <= 4:
            straight = min(abs(a[i] - a[j]), abs(b[i] - b[j]))
            crossed = min(abs(a[i] - b[j]), abs(b[i] - a[j]))
            # Prefer a single unbroken stroke over two identical jumps.
            if crossed < 0.8 and straight > 1.25:
                inverse = not inverse
        if inverse:
            one[j], two[j] = b[j], a[j]
        if 1 < j - i <= 4:
            one[i : j + 1] = np.linspace(one[i], one[j], j - i + 1)
            two[i : j + 1] = np.linspace(two[i], two[j], j - i + 1)
    return replace(trace, centers=one), replace(trace, centers=two)


def _separate_twins(strip, links):
    traces = [r for group in links.values() for r in group]
    incoming = Counter(id(tr.end) for tr in traces)
    for tr in traces:
        group = links[id(tr.source)]
        if (
            len(group) != 1
            or tr.source.kind == "s_step"
            or tr.end.kind != "s_end"
            or incoming[id(tr.end)] != 1
        ):
            continue
        pair = _parallel_curves(strip, tr, traces)
        if pair:
            group[:] = pair


def _connect_slides(strip, markers, ribbons=None, *, rank=False):
    heads = [m for m in markers if m.kind in ("slide", "exslide", "s_step")]
    ends = [m for m in markers if m.kind in ("s_step", "s_end")]
    n, d = len(heads), len(ends)
    links = defaultdict(list)
    if not n or not d:
        return links
    sources = {id(m): i for i, m in enumerate(heads)}
    targets = {id(m): j for j, m in enumerate(ends)}
    # A step can be unused (assigned to itself). If the tail is occluded,
    # allow a supported chain to stop at its last visible judgement.
    cost = np.full((n + d, n + d), 20.0)
    cost[n:, d:] = 0
    for i, m in enumerate(heads):
        if m.kind == "s_step":
            cost[i, targets[id(m)]] = 0
            cost[i, d:] = 0.50
        else:
            cost[i, d:] = 0
    for j, m in enumerate(ends):
        if m.kind != "s_step":
            cost[n:, j] = 0
    edges = {}
    routes = _all_routes(strip, heads, ends, ribbons)
    if rank and ribbons is not None and len(ribbons):
        routes = [path for path in routes if path.cost <= 1.10]
        if routes:
            _, observations = junctions.observations(routes, heads, ends, ribbons)
            scores = junctions.scores(observations)
            for path, value in zip(routes, scores):
                path.evidence = float(value)
                path.adjustment = 0.60 * (0.5 - expit(0.5 * value + 1))
    for trace in routes:
        if trace.cost >= 0.82 and trace.evidence < 0:
            continue
        i, j = sources[id(trace.source)], targets[id(trace.end)]
        edges[i, j] = trace
        # Rank whole chains by their measured strokes. A bonus for plausible
        # local spacing or width can redirect an entire long suffix at a
        # crossing. Only lock regular patterns in the dedicated pass where
        # the rest of the sequence supplies independent evidence.
        source_weight = 0.36 if trace.source.kind == "s_step" else 0.41
        end_weight = 0.36 if trace.end.kind == "s_step" else 0.41
        cost[i, j] = trace.cost - source_weight - end_weight + trace.adjustment
    matched = {}
    for i, j in zip(*linear_sum_assignment(cost)):
        if (i, j) in edges:
            trace = edges[i, j]
            links[id(trace.source)].append(trace)
            matched[id(trace.end)] = trace
    # A split or merge is possible only at a supported shared endpoint.
    for tr in sorted(edges.values(), key=lambda a: a.cost + a.adjustment):
        if (tr.cost > 0.77 and tr.evidence < 0) or tr.end.kind != "s_end":
            continue
        out = links[id(tr.source)]
        into = matched.get(id(tr.end))
        # One visible head can feed a group of distinct terminal lips.
        # Never duplicate an internal step sequence solely on a local score.
        if (
            tr.evidence > 2
            and tr.source.kind.endswith("slide")
            and (not into or not out)
            and not any(edge is tr for edge in out)
        ):
            out.append(tr)
            matched[id(tr.end)] = tr
            continue
        if out and into is None:
            # Branching after a step also copies the entire prefix. Require
            # evidence at the original head before duplicating those judgements.
            origin = tr.source
            while origin.kind == "s_step" and id(origin) in matched:
                origin = matched[id(origin)].source
            if tr.source.kind == "s_step" and origin.branch_confidence < 0.25:
                continue
            evidence = tr.source.branch_confidence > 0.3 and tr.end.confidence > 0.6
            simultaneous = abs(out[0].end.time - tr.end.time) <= 0.016
            distinct = all(_distinct(tr, other) for other in out)
            if (simultaneous and (distinct or evidence)) or (
                distinct and evidence and len(out) == 1 and tr.cost < 0.5
            ):
                out.append(tr)
                matched[id(tr.end)] = tr
        elif (
            (tr.source.kind != "s_step" or id(tr.source) in matched)
            and not out
            and into
            and (
                abs(tr.source.time - into.source.time) < 0.016
                or (tr.cost < 0.34 and tr.source.confidence > 0.8)
            )
            and _distinct(tr, into)
        ):
            out.append(tr)
    _separate_twins(strip, links)
    return links


def _widths(strip, trace, fraction):
    """Estimate both edges from the narrower side of a possibly overlapping ribbon."""
    a, b = trace.source, trace.end
    nominal = a.width + (b.width - a.width) * fraction
    c = trace.centers * COL
    blue, _, red = np.moveaxis(strip[trace.rows].astype(np.int16), 2, 0)
    ink = (blue > 52) & ((blue - red > 12) | (blue > 106))
    mask = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    dx = np.arange(16 * COL)[None, :] + 0.5 - c[:, None]
    left = np.where((mask == 0) & (dx < 0), -dx, 256).min(1)
    right = np.where((mask == 0) & (dx > 0), dx, 256).min(1)
    left = np.minimum(c, left)
    right = np.minimum(256 - c, right)
    observed = np.minimum(left, right) * 2 / COL
    # Overlap inflates the apparent size, so require both edges to agree
    # before widening a note. The visible glow ends just inside the boundary.
    reliable = (observed > 0.5) & (
        (observed + 0.85 < nominal) | ((observed > nominal + 1) & (np.abs(left - right) < 6))
    )
    width = np.where(reliable, observed + 0.28, nominal)
    width = median_filter(width, size=5, mode="nearest")
    return np.clip(width, 1, np.maximum(1, np.minimum(c, 256 - c) * 2 / COL))


def _controls(strip, trace):
    a, b = trace.source, trace.end
    dt = b.time - a.time
    if trace.hidden or dt < 0.040:
        return []
    seconds = trace.rows / HZ - a.time
    width = _widths(strip, trace, seconds / dt)
    centers = trace.centers
    valid = (seconds > 0.010) & (seconds < dt - 0.010)
    times = np.r_[0, seconds[valid], dt]
    x = np.r_[_center(a), centers[valid], _center(b)]
    widths = np.r_[a.width, width[valid], b.width]
    bounds = np.column_stack((x - 0.5 * widths, x + 0.5 * widths))
    # Fit in time, not perpendicular distance: a steep turn still matters
    # when its duration on the strip is short. Only real caps are judgements.
    chosen = []
    spans = [(0, len(times) - 1)]
    while spans:
        i, j = spans.pop()
        if j - i < 2:
            continue
        u = (times[i + 1 : j] - times[i]) / (times[j] - times[i])
        line = bounds[i] + u[:, None] * (bounds[j] - bounds[i])
        deviation = np.max(np.abs(bounds[i + 1 : j] - line), axis=1)
        k = int(deviation.argmax())
        if deviation[k] < 0.55:
            continue
        mid = i + k + 1
        chosen.append(mid)
        spans.extend(((i, mid), (mid, j)))
    output = []
    for k in sorted(chosen):
        w = round(float(widths[k]))
        col = min(16 - w, max(0, round(float(x[k] - w * 0.5))))
        output.append(Marker(a.time + float(times[k]), col, w, "control", 0.0))
    return output


def _pair_holds(strip, markers):
    slide_ends = defaultdict(list)
    for m in markers:
        if m.kind == "s_end":
            slide_ends[m.lane,m.width].append(m.time)
    groups = defaultdict(list)
    result = {}
    for m in reversed(markers):
        key = m.lane, m.width, m.hold_stack
        if m.kind == "h_end":
            groups[key].append(m)
        if m.kind in ("hold", "exhold") and groups[key]:
            end = groups[key][-1]
            if end.time <= m.time + 0.008:
                continue
            groups[key].pop()
            rows = np.linspace(round(m.time * HZ) + 4, round(end.time * HZ) - 4, 25).astype(int)
            ribbon = strip[rows.clip(0, len(strip) - 1), int(_center(m) * COL)]
            # A SLIDE ending at this same cap can hide the orange body.
            # Check both detected faces and require continuous color support.
            covered = (
                min(m.confidence,end.confidence)>0.9
                and any(abs(t-end.time)<0.009 for t in slide_ends[m.lane,m.width])
                and np.mean(ribbon[:,0]>87)>0.48
                and np.mean(ribbon.max(1)>70)>0.85
            )
            if m.hold_stack or np.mean(ribbon[:, 2] > 80) > 0.45 or covered:
                result[id(m)] = end
    return result


def _shared_steps(strip, notes):
    """Keep two synchronized slides attached through temporary one-cap merges.

    The shape is ambiguous at the instant of contact. Retain the previous
    lateral order unless the measured connecting strokes clearly favor a swap.
    """
    groups = defaultdict(list)
    simultaneous = defaultdict(list)
    for p in notes:
        if p.kind not in ("slide", "exslide") or p.head.stream or p.no_line:
            continue
        tail = p.points[-1]
        if tail.kind == "s_end":
            span = p.head.time, tail.time, p.head.width
            groups[span, tail.lane, tail.width].append(p)
            simultaneous[span].append(p)
    # Two strands can meet at a common step and end on opposite sides.
    # Do not combine unrelated pairs if a larger chord is present.
    separate_tails = [
        group
        for group in simultaneous.values()
        if len(group) == 2 and len({(p.points[-1].lane, p.points[-1].width) for p in group}) == 2
    ]
    for group in [*groups.values(), *separate_tails]:
        if len(group) != 2:
            continue
        pair = sorted(group, key=lambda p: p.head.lane)
        heads = [p.head for p in pair]
        if heads[0].lane == heads[1].lane:
            continue
        layers = defaultdict(list)
        for p in pair:
            for m in p.points[:-1]:
                if m.kind == "s_step":
                    layers[m.time].append(m)
        if len(layers) < 4 or {len(layer) for layer in layers.values()} != {1, 2}:
            continue
        tails = [p.points[-1] for p in pair]
        separate = (tails[0].lane, tails[0].width) != (tails[1].lane, tails[1].width)
        times = sorted(layers)
        gaps = np.diff([heads[0].time, *times, tails[0].time])
        if gaps.min() < 0.022 or gaps.max() > 0.18:
            continue
        if separate:
            # Permit one skipped pulse without inserting a judgement in the gap.
            beat = np.median(gaps)
            error = np.minimum(abs(gaps - beat), abs(gaps - 2 * beat))
            if error.max() > max(0.006, 0.11 * beat):
                continue
        elif gaps.max() > 1.5 * gaps.min():
            continue
        layers[tails[0].time] = tails
        active = heads
        chains = [[], []]
        support = []
        reverse = False
        for t in [*times, tails[0].time]:
            ends = sorted(layers[t], key=lambda m: m.lane)
            if len(ends) == 1:
                ends = ends * 2
            score = np.array([[stroke(strip, a, b) for b in ends] for a in active])
            margin = score.trace() - score[:, ::-1].trace()
            if abs(margin) > 0.23:
                reverse = margin < 0
            if reverse:
                ends.reverse()
                score = score[:, ::-1]
            for i in range(2):
                support.append(score[i, i])
                chains[i].append(ends[i])
            active = ends
        if separate:
            # A lone face might also be a missed detection on the other
            # strand. Require two distinct strokes into or out of the face.
            dual = np.asarray(support).reshape(-1, 2).min(axis=1) > 0.52
            sizes = [2, *(len({(m.lane, m.width) for m in layers[t]}) for t in times), 2]
            if any(
                size == 1 and not ((sizes[i] == 2 and dual[i]) or (sizes[i + 2] == 2 and dual[i + 1]))
                for i, size in enumerate(sizes[1:-1])
            ):
                continue
        if np.mean(support) >= 0.68 and np.mean(np.array(support) > 0.52) >= 0.72:
            for p, chain in zip(pair, chains):
                if not separate:
                    chain[-1] = p.points[-1]  # Keep any AIR attached to its original copy.
                p.points = chain
                p.shared_steps = True


def _shared_tails(strip, notes, views):
    """Recover sustained unison only with two incoming ridges and two hits per visible cap."""
    groups = defaultdict(list)
    for p in notes:
        if p.kind in ("slide", "exslide") and not (p.head.stream or p.shared_steps or p.no_line):
            end = p.points[-1]
            groups[end.lane, end.width].append(p)
    counts = None
    for span, group in groups.items():
        for p in group:
            tail = p.points[-1]
            if tail.kind != "s_end" or p.shared_steps:
                continue
            pair = [q for q in group if 0 <= tail.time - q.points[-1].time < 0.2]
            if len(pair) != 2 or any(q.shared_steps for q in pair):
                continue
            other = next(q for q in pair if q is not p)
            if other.points[-1].kind == "s_end" and other.points[-1].time != tail.time:
                continue
            starts, steps = [], []
            for q in pair:
                line = [q.head, *q.points]
                i = len(line) - 1
                while i and (line[i].kind == "control" or (line[i].lane, line[i].width) == span):
                    i -= 1
                starts.append((line[i], i))
                steps.extend(m for m in line[i + 1 :] if m.kind == "s_step")
            if len(steps) < 8:
                continue
            steps.sort(key=lambda m: m.time)
            (a, _), (b, _) = starts
            first = steps[0]
            if a.lane == b.lane or abs(a.time - b.time) > 0.016 or max(a.time, b.time) >= first.time:
                continue
            gaps = np.diff([m.time for m in steps] + [tail.time])
            if gaps.min() < 0.015 or gaps.max() > 0.15:
                continue
            if counts is None:
                counts = counter.sequence(views)
                if counts is None:
                    return
            lo, hi = first.time - 0.025, tail.time + 0.025
            before, after = np.interp([lo, hi], views.times, counts)
            extra = sum(q.kind in ("tap", "ex", "flick") and lo <= q.head.time <= hi for q in notes)
            if not 1.65 <= (after - before - extra) / len(steps) <= 2.4:
                continue
            entries = [next(_routes(strip, m, [first]), None) for m in (a, b)]
            if any(r is None or r.cost > 0.6 or r.support.mean() < 0.6 for r in entries):
                continue
            for q, (_, i), entry in zip(pair, starts, entries):
                end = q.points[-1]
                if end.kind == "s_step":
                    end = (
                        replace(tail, air="", air_confidence=0.0, air_curve=(), height_edits={})
                        if tail.air
                        else tail
                    )
                q.points = q.points[:i] + _controls(strip, entry) + steps + [end]
                q.shared_steps = True


def _join_covered_approaches(strip, notes):
    # A continuing branch can emerge from beneath a short key where other
    # branches terminate. Do not promote that weak secondary head to an
    # independent EX-SLIDE if a supported approach already passes through it.
    fans = defaultdict(list)
    shorts = set()
    for p in notes:
        if p.kind in ("ex", "tap", "flick"):
            shorts.add((p.head.time, p.head.lane, p.head.width))
        if (
            p.kind in ("slide", "exslide")
            and p.head.branch_confidence > 0.5
            and p.points[-1].kind == "s_end"
        ):
            fans[p.points[-1].time].append(p.head)
    for p in notes:
        m = p.head
        if p.kind not in ("slide", "exslide") or m.confidence > 0.70 or m.stream or p.no_line:
            continue
        if (m.time, m.lane, m.width) not in shorts or not any(z.kind == "s_step" for z in p.points):
            continue
        parents = fans.get(m.time, [])
        if len(parents) < 2 or len(set(map(id, parents))) != 1:
            continue
        origin = parents[0]
        bridge = next(_routes(strip, origin, [m]), None)
        if bridge is None or bridge.hidden or bridge.cost > 0.64 or bridge.support.mean() < 0.62:
            continue
        p.head = origin
        p.kind = origin.kind
        p.points = _controls(strip, bridge) + [Marker(m.time, m.lane, m.width, "control", 0.0), *p.points]
        p.shared_steps = True
    notes.sort(key=lambda p: (p.head.time, p.head.lane))


def fixed_groups(markers):
    streams = defaultdict(list)
    for m in markers:
        if m.stream:
            streams[m.stream].append(m)
    # Manual edits may invalidate a previously measured chord. In that case
    # return its markers to normal matching instead of re-creating deleted keys.
    return {
        idx: group
        for idx, group in streams.items()
        if group[0].kind in ("slide", "exslide")
        and group[-1].kind == "s_end"
        and all(m.kind == "s_step" for m in group[1:-1])
        and all(b.time > a.time for a, b in pairwise(group))
    }


def reconstruct(strip, markers, views=None, ribbons=None, *, rank=False):
    markers = sorted(markers, key=lambda m: (m.time, m.lane))
    fixed = fixed_groups(markers)
    jumps = staircases(strip, markers)
    joint_ids = {id(m) for chain in jumps for m in chain}
    jumps = {id(chain[0]): chain for chain in jumps}
    links = _connect_slides(
        strip,
        [
            m
            for m in markers
            if not m.inferred_duration and m.stream not in fixed and id(m) not in joint_ids
        ],
        ribbons,
        rank=rank,
    )
    covers = defaultdict(list)
    for m in markers:
        if m.kind in ("tap", "ex"):
            covers[round(m.time * HZ)].append(m)
    covered = defaultdict(list)
    for m in markers:
        if m.inferred_duration and m.kind == "s_end":
            candidates = covers[round(m.time * HZ) - OVERLAP_ROWS]
            if m.air_curve:
                # Split returns can project to either side of a common EX.
                cover = next((p for p in candidates if p.kind == "ex"), None)
            else:
                cover = min(
                    (p for p in candidates if p.lane <= m.lane and p.lane + p.width >= m.lane + m.width),
                    key=lambda p: (p.width, abs(_center(p) - _center(m))),
                    default=None,
                )
            if cover is not None:
                covered[id(cover)].append(m)
    holds = _pair_holds(strip, markers)
    notes = []
    used = set()
    represented = {
        (m.time, m.lane, m.width)
        for m in markers
        if links.get(id(m)) or id(m) in holds or m.kind in ("tap", "ex", "flick")
    }
    for m in markers:
        if m.kind in ("h_end", "s_end", "s_step"):
            continue
        used.add(id(m))
        if id(m) in jumps:
            points = []
            for a, b in pairwise(jumps[id(m)]):
                used.add(id(b))
                points.append(Marker(b.time - 2 / HZ, a.lane, a.width, "control", 0.0))
                points.append(b)
            notes.append(PathNote(m, m.kind, points, no_line=True))
            continue
        if m.stream in fixed:
            points = []
            for a, b in pairwise(fixed[m.stream]):
                used.add(id(b))
                # A locked ownership decision still permits a curved approach.
                if m.recovered_controls is not None:
                    points.extend(
                        Marker(m.time + dt, x, width, "control", 0.0)
                        for dt, x, width in m.recovered_controls
                        if a.time < m.time + dt < b.time
                    )
                elif not m.straight_fan and (b.time - a.time > 0.14 or b.air_curve):
                    trace = next(_routes(strip, a, [b]), None)
                    if trace is not None:
                        points.extend(_controls(strip, trace))
                points.append(b)
            notes.append(PathNote(m, m.kind, points))
            continue
        for tail in covered.get(id(m), ()):
            head = replace(
                m,
                kind="exslide" if m.kind == "ex" else "slide",
                air="",
                air_confidence=0,
                air_height=None,
                stem_confidence=0.0,
            )
            notes.append(PathNote(head, head.kind, [tail]))
            used.add(id(tail))
        if links.get(id(m)):
            pending = [(tr, [], tr.hidden) for tr in reversed(links[id(m)])]
            while pending:
                trace, prefix, hidden = pending.pop()
                end = trace.end
                shared = id(end) in used
                used.add(id(end))
                if shared and end.air and end.kind == "s_end":
                    # One visible arrow is emitted once unless separate rails are traced.
                    end = replace(end, air="", air_confidence=0)
                points = [*prefix, *_controls(strip, trace), end]
                if end.kind == "s_step" and links.get(id(end)):
                    pending.extend((tr, points, hidden) for tr in reversed(links[id(end)]))
                else:
                    notes.append(PathNote(m, m.kind, points, hidden))
        elif id(m) in holds:
            end = holds[id(m)]
            used.add(id(end))
            notes.append(PathNote(m, m.kind, [end]))
        else:
            kind = m.kind
            if kind in ("slide", "exslide", "hold", "exhold"):
                if (m.time, m.lane, m.width) in represented:
                    used.discard(id(m))
                    continue
                kind = "ex" if kind.startswith("ex") else "tap"
            notes.append(PathNote(m, kind, []))
    _shared_steps(strip, notes)
    if views is not None:
        _shared_tails(strip, notes, views)
    _join_covered_approaches(strip, notes)
    return notes, [m for m in markers if id(m) not in used]
