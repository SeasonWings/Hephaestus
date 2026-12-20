"""Estimate the number and 3-D path of rapid AIR-CRUSH actions.

For each proposed time of contact the measured screen position fixes the
altitude. Fit a single path to these independent observations, counting
physical frames instead of the number of overlapping detector responses.
"""

from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np

from . import counter
from .crush import Box
from .crush_runs import Run


def _samples(raw, t, before, after):
    lo, hi = np.searchsorted(raw[:, 0], (t - before, t + after))
    clip = raw[lo:hi]
    first = np.r_[0, np.flatnonzero(np.diff(clip[:, 0]) > 0.0002) + 1]
    return clip, first


def _project(raw, field, t, delay):
    # Inverse of the violet bevel projection in crush._votes.
    stamp, x, y, width, _ = raw.T
    horizon = field.base / field.slope
    depth = field.judge_y + horizon
    y = y + horizon
    base = stamp + field.seconds * (depth / y - 1) - 0.0033 + 3 * 0.00021 - t
    rate = field.seconds * (49.3 / y - 0.0077) + 0.00021
    height = (base - delay[:, None]) / rate
    scale = (depth - 49.3 * height) / (field.slope * depth * (y + 4.3))
    center = (x - field.cx) * scale + 8
    size = width * scale + 0.25
    return np.stack([center - size / 2, size, height], axis=-1)


def _votes(samples, points, first):
    dx = samples[..., 0] - points[..., 0, None]
    dw = samples[..., 1] - points[..., 1, None]
    dz = samples[..., 2] - points[..., 2, None]
    distance = ((dx + 0.5 * dw) / 0.23) ** 2 + (dw / 0.39) ** 2 + (dz / 0.122) ** 2
    strength = np.exp(-0.5 * distance)
    return np.maximum.reduceat(strength, first, axis=-1).sum(-1)


def _ends(samples, first, start):
    level = start[2]
    # The last action must map to a legal lane and an observed height.
    height = samples[:, :, 2]
    step, index = np.where(
        (abs(height - level) >= 1.78)
        & (height >= -0.22)
        & (height <= 10.22)
        & (np.arange(len(samples))[:, None] >= 3)
    )
    points = samples[step, index]
    x, width, z = np.rint(points).T
    ok = (
        (x >= 0)
        & (width >= 1)
        & (x + width <= 16)
        & (abs(points[:, 2] - z) < 0.227)
        & (abs(points[:, 1] - width) < 0.48)
        & (
            abs(z - level)
            >= np.maximum(
                2, np.where((z > level) & ((x != start[0]) | (width != start[1])), 0.39, 0.54) * step
            )
        )
        & (abs(z - level) <= 3 * step)
    )
    indices = np.unique(np.column_stack([step, x, width, z])[ok].astype(int), axis=0)
    for n in np.unique(indices[:, 0]):
        ends = indices[indices[:, 0] == n, 1:]
        votes = _votes(samples[n][None], ends, first)
        if votes.max() > 0.42:
            yield int(n), ends[votes > 0.42]


def _match(clip, first, field, head, period):
    start = np.array([head.lane, head.width, head.height / 20])
    samples = _project(clip, field, head.time, np.arange(14) * period)
    if _votes(samples[:1], start[None], first)[0] < 1.45:
        return
    best = None
    for n, ends in _ends(samples, first, start):
        # The number of intermediate actions is part of the hypothesis.
        # Missing every other step is evidence for a coarser interval.
        ramp = start + (ends[:, None] - start) * np.arange(1, n + 1)[None, :, None] / n
        evidence = _votes(samples[None, 1 : n + 1], ramp, first)
        scores = (
            np.minimum(1, evidence / 3.25)
            + 0.15 * (evidence > 1.1)
            - 0.46
            + 0.03 * np.minimum(evidence, 9)
            - 0.22 * (evidence < 0.55)
        ).sum(1)
        i = scores.argmax()
        if best is None or scores[i] > best[0]:
            best = float(scores[i]), tuple(map(int, ends[i])), n, evidence[i]
    return best


def _heads(raw, boxes, markers, field):
    # An illuminated stem may split the first face into narrow fragments.
    # Try the independent ground span if several frames support it.
    anchors = {
        (m.time, m.lane, m.width)
        for m in markers
        if m.air
        and not m.timeline
        and not m.exterior
        and not m.inferred_duration
        and m.kind in ("tap", "ex", "flick", "s_end", "h_end")
    }
    for b in boxes:
        if b.timeline or b.height % 20 or not 2 <= b.width <= 12:
            continue
        if any(
            abs(q.time - b.time) < 0.002
            and q.lane <= b.lane
            and q.lane + q.width >= b.lane + b.width
            and q.height != b.height
            for q in boxes
        ):
            continue
        if any(
            0.0025 < b.time - q.time < 0.039
            and abs(q.height - b.height) >= 12
            and abs(q.lane + q.width / 2 - b.lane - b.width / 2) <= 0.56
            for q in boxes
        ):
            continue
        attached = any(abs(t - b.time) < 0.008 and (x, w) == (b.lane, b.width) for t, x, w in anchors)
        yield b, attached
    for t, x, w in sorted(anchors):
        if not 2 <= w <= 12 or any(
            abs(t - b.time) < 0.006 and (x, w) == (b.lane, b.width) for b in boxes
        ):
            continue
        clip, first = _samples(raw, t, 0.41, 0.026)
        if len(clip) < 22:
            continue
        levels = np.column_stack([np.full(10, x), np.full(10, w), np.arange(10)])
        obs = _project(clip, field, t, np.zeros(1))
        support = _votes(obs, levels, first)
        if support.max() >= 2.75:
            yield Box(t, x, w, int(support.argmax()) * 20), True


def _rapid(raw, boxes, markers, field, clock):
    for head, attached in _heads(raw, boxes, markers, field):
        # At ground level repeated single taps can project into a short
        # vertical stack. The separate floor solver checks their cadence.
        if not head.height:
            continue
        if any(
            0 < head.time - q.time < 0.007
            and q.height > head.height
            and q.lane == head.lane
            and q.width == head.width
            for q in boxes
        ):
            continue
        clip, first = _samples(raw, head.time, 0.41, 0.125)
        if not 12 <= len(clip) <= 1300 or len(first) < 3:
            continue
        choices = []
        for tick in (5, 10):
            result = _match(clip, first, field, head, tick / (8 * clock.bpm))
            if result:
                choices.append((*result, tick))
        if not choices:
            continue
        score, (lane, width, z), n, votes, interval = max(choices, key=lambda q: q[0])
        if (
            score / n < 0.41
            or np.mean(votes > 1) < 0.65
            or np.mean(votes > 0.75) < 0.75
            or votes[-1] < 0.68
        ):
            continue
        if n >= 6 and score / n < 0.53:
            continue
        if n == 3 and (score < 1.48 or not attached and min(votes) < 1.2):
            continue
        if interval == 10 and clock.bpm < 230 and (n > 4 or score / n < 0.48 or lane == head.lane):
            continue
        # A single fragmented side or merged central band can also
        # explain several detections. Do not extrapolate through it.
        if not attached and (
            abs(z - head.height / 20) < 2.5 or width == 1 and head.width == 2 and lane != head.lane
        ):
            continue
        if (
            n < 4
            and head.width - width > 5
            or width >= 1.7 * head.width
            and head.width >= 6
            and lane + width / 2 == 8
        ):
            continue
        if (
            sum(
                abs(q.time - head.time) < 0.0025
                and q.lane <= head.lane + head.width / 2 <= q.lane + q.width
                for q in boxes
            )
            > 2
        ):
            continue
        start = round(clock.tick(head.time) / 5) * 5
        stop = float(clock.recording_time(start + n * interval))
        if stop > head.time:
            yield score, Run(head.time, head.lane, head.width, stop, lane, width, n, head.height, z * 20)


def _floor_heads(samples, first):
    points = np.rint(samples[0]).astype(int)
    x, width, z = points.T
    ok = (z == 0) & (width >= 1) & (width <= 8) & (x >= 0) & (x + width <= 16)
    points = np.unique(points[ok], axis=0)
    if not len(points):
        return []
    support = _votes(samples[0][None], points, first)
    return points[support >= 2.05].tolist()


def _phase(samples, start, ends):
    # In a tightly packed stack, several proposed actions can vote for a
    # single lip. Project each observation onto the fitted line and measure
    # how consistently the individual lips follow one regular spacing.
    n = len(samples) - 1
    top = samples[0]
    step = ends - start
    progress = (top[:, 2] - start[2])[None] / ((top[:, 2] - samples[-1, :, 2])[None] + step[:, 2, None])
    observed = top + (samples[-1] - top) * progress[:, :, None]
    expected = start + step[:, None] * progress[:, :, None]
    weight = np.exp(-0.5 * np.square((observed - expected) / [0.37, 0.59, 1]).sum(2))
    weight *= (progress >= -0.05) & (progress < 1.05)
    vector = (weight * np.exp(2j * np.pi * progress * n)).sum(1)
    support = weight.sum(1)
    return abs(vector) / np.maximum(1, support), support


def _expanding(samples, first, head, count):
    x, w, _ = head
    start = np.asarray(head)
    options = []
    for n in range(8, 26):
        tail = samples[n]
        lane, width, height = np.rint(tail).T
        ok = (
            (height >= 2)
            & (height <= 7)
            & (width >= w + 1)
            & (width <= 9)
            & (lane >= 0)
            & (lane + width <= 16)
            & (abs(lane - x) < 6)
            & (abs(height - tail[:, 2]) < 0.15)
        )
        ends = np.unique(np.column_stack([lane, width, height])[ok].astype(int), axis=0)
        if not len(ends):
            continue
        ends = ends[_votes(tail[None], ends, first) > 0.13]
        # A crowded outer edge can be easier to locate from the inner
        # stationary border and the side of the playfield.
        if x >= 8 and w < 16 - x <= 9:
            ends = np.vstack([ends, [[x, 16 - x, z] for z in range(2, 8)]])
        elif w < x + w <= 8:
            ends = np.vstack([ends, [[0, x + w, z] for z in range(2, 8)]])
        if not len(ends):
            continue
        ends = np.unique(ends, axis=0)
        line = start + (ends[:, None] - start) * np.arange(1, n + 1)[None, :, None] / n
        votes = _votes(samples[None, 1 : n + 1], line, first)
        phase, support = _phase(samples[: n + 1], start, ends)
        score = (
            0.35 * (np.minimum(votes, 6) ** 0.67 - 0.95).sum(1) + phase * 18 + np.minimum(5, support / 20)
        )
        score += min(n, 24) * 0.12 - max(0, n + 1 - count) * 1.5
        score += 0.25 * ((ends[:, 0] == 0) | (ends[:, 0] + ends[:, 1] == 16))
        for val, end, row in zip(score, ends, votes, strict=True):
            options.append((float(val), tuple(map(int, end)), n, np.mean(row > 1), np.mean(row > 0.65)))
    return sorted(options, key=lambda q: -q[0])


def _ramps(raw, markers, field, clock, times, hits):
    if hits is None:
        return
    step = 5 / (8 * clock.bpm)
    possible = []
    heads = {
        m.time
        for m in markers
        if m.kind in ("ex", "exslide", "s_end", "slide", "tap")
        and not m.exterior
        and not m.timeline
        and not m.inferred_duration
    }
    for t in sorted(heads):
        # The no-input HUD reports CRUSH misses about 0.27 s after the head.
        lo, hi = np.interp([t + 0.24, t + 0.39], times, hits)
        count = hi - lo
        if count < 10:
            continue
        clip, first = _samples(raw, t, 0.35, 0.08)
        if not 100 <= len(clip) <= 1050 or len(first) < 4:
            continue
        samples = _project(clip, field, t, np.arange(26) * step)
        bases = _floor_heads(samples, first)
        if len(bases) not in (1, 2):
            continue
        if len(bases) == 2 and bases[0][0] + bases[1][0] + bases[0][1] != 16:
            continue
        for head in bases:
            options = _expanding(samples, first, head, count / len(bases))
            if not options:
                continue
            peak, _, n, coverage, _ = options[0]
            if peak >= 15 and coverage >= 0.57 and count + 0.75 >= len(bases) * n:
                possible.append((t, head, options, count))
    # Resolve nearly tied outer levels from repetitions in the recording.
    common = Counter((opts[0][2], opts[0][1][2]) for _, _, opts, _ in possible if opts[0][0] > 18)
    for t, (x, w, _), opts, count in possible:

        def rank(q, x=x, w=w):
            value, (lane, width, z), n, _, seen = q
            fixed = lane == x or lane + width == x + w
            return value + 0.90 * min(3, common[n, z]) + 1.75 * seen + 2.65 * fixed

        value, (lane, width, z), n, _, _ = max(opts, key=rank)
        if abs(lane + width / 2 - x - w / 2) > 5:
            continue
        if n < 14 and (x == lane or x + w == lane + width) and lane != 0 and lane + width != 16:
            continue
        if value < 14.5 or value < 17 and common[n, z] < 2:
            continue
        if n >= 14 and count < n + 1:
            continue
        if common:
            (mode, level), votes = common.most_common(1)[0]
            if level == z and votes >= 3 and abs(mode - n) <= 1 and common[n, z] < votes / 2:
                n = mode
        yield Run(t, x, w, t + n * step, lane, width, n, 0, z * 20)


def _walls(boxes, markers, clock, times, hits):
    # A simultaneous descent can present a single merged face. Look for
    # mirrored terminals and a count divisible by the number of columns.
    if hits is None:
        return
    levels = defaultdict(list)
    for b in boxes:
        if b.height >= 60 and b.height % 20 == 0 and b.width >= 2 and not b.timeline:
            levels[b.height].append(b)
    for level, layer in sorted(levels.items(), reverse=True):
        ordered = sorted(layer, key=lambda m: m.time)
        breaks = np.flatnonzero(np.diff([b.time for b in ordered]) > 0.003) + 1
        for ids in np.split(np.arange(len(ordered)), breaks):
            if len(ids) < 2:
                continue
            row = sorted((ordered[i] for i in ids), key=lambda m: m.lane)
            a = row[0].time
            if (
                row[0].lane != 0
                or row[-1].lane + row[-1].width != 16
                or np.ptp([x.width for x in row]) > 1
            ):
                continue
            if any(b.lane < c.lane + c.width for c, b in pairwise(row)):
                continue
            # Repeating staircases can produce the same counter jump as
            # a continuous wall. Reject unrelated faces on the same row
            # and any upward continuation on either side of the chord.
            if any(
                b not in row and (abs(b.time - a) < 0.002 or abs(b.time - a) < 0.07 and b.height >= level)
                for b in boxes
            ):
                continue
            tiled = sum(b.width for b in row) == 16
            if len(row) > 2 and not tiled:
                continue
            if any(m.kind in ("s_end", "h_end") and m.air and abs(m.time - a) < 0.02 for m in markers):
                continue
            lo, hi = np.searchsorted(times, [a + 0.230, a + 0.386])
            if not 0 < lo < hi <= len(hits):
                continue
            total = round(float(hits[hi - 1] - hits[lo - 1]))
            if total < len(row) * 4 or not tiled and total < 40:
                continue
            if total >= 35:
                total -= sum(
                    a + 0.163 < m.time < a + 0.296 and m.kind in ("ex", "tap", "flick") and not m.air
                    for m in markers
                )
            n, rem = divmod(total, len(row))
            n -= 1
            if rem or not 3 <= n <= 32 or n > 9 and total < 40:
                continue
            lower = sum(
                a - 0.003 < z.time < a + 0.028 and z.height < level and z.width >= 2 for z in boxes
            )
            if n < 10 and lower < len(row) and not (len(row) == 2 and tiled and n >= 4):
                continue
            for b in row:
                yield Run(
                    b.time,
                    b.lane,
                    b.width,
                    b.time + n * 5 / (clock.bpm * 8),
                    b.lane,
                    b.width,
                    n,
                    level,
                    0,
                )


def _covers(run, b):
    """Only remove corresponding fragments, not simultaneous independent keys."""
    if b.timeline or b.time < run.time - 0.012 or b.time > run.end + 0.013:
        return False
    if (
        abs(b.height - run.height) <= 9
        and abs(b.time - run.time) < 0.01
        and (run.lane <= b.lane and b.lane + b.width <= run.lane + run.width)
    ):
        return True
    u = (b.height - run.height) / (run.end_height - run.height)
    if not -0.08 <= u <= 1.08:
        return False
    x = run.lane + u * (run.end_lane - run.lane)
    width = run.width + u * (run.end_width - run.width)
    return abs(width - b.width) < 1.05 and abs(x + width / 2 - b.lane - b.width / 2) < 0.85


def detect(raw, markers, boxes, field, clock, view):
    if len(raw) < 12:
        return []
    times = view.times
    hits = counter.sequence(view)
    fixed = []
    for run in _walls(boxes, markers, clock, times, hits):
        if not any(
            abs(r.time - run.time) < 0.012 and (r.lane, r.width) == (run.lane, run.width) for r in fixed
        ):
            fixed.append(run)
    fixed.extend(_ramps(raw, markers, field, clock, times, hits))
    out = []
    for score, run in sorted(_rapid(raw, boxes, markers, field, clock), key=lambda q: -q[0]):
        if any(o.time - 0.035 < run.time < o.end + 0.025 for o in fixed):
            continue
        if hits is not None:
            low, high = np.interp([run.time + 0.221, run.end + 0.35], times, hits)
            if high - low < run.steps * 0.44 and score < run.steps * 0.55:
                continue
        if any(
            _covers(o, run)
            or (
                abs(run.time - o.time) < 0.03
                and abs(run.lane - o.lane) + abs(run.width - o.width) <= 1
                and abs(run.height - o.height) < 30
            )
            for o in out
        ):
            continue
        out.append(run)
    return fixed + out


def _triplets(boxes, clock):
    """Find three distinct faces separated by one C2S tick each."""
    by_axis = defaultdict(list)
    for box in boxes:
        if not box.timeline and box.height in (0, 40, 80):
            by_axis[2 * box.lane + box.width].append((float(clock.tick(box.time)), box))
    for row in by_axis.values():
        row.sort(key=lambda item: item[0])
        for first, middle, last in zip(row, row[1:], row[2:]):
            t, a = first
            u, b = middle
            v, c = last
            if not (a.height in (0, 80) and b.height == 40 and c.height == 80 - a.height):
                continue
            if not (
                0.5 < u - t < 9.5
                and 0.5 < v - u < 9.5
                and abs(v - t - 10) < 4.5
                and abs(v - 2 * u + t) < 6.3
            ):
                continue
            # Projected adjacent faces can fuse into one wide strip.
            # Require the full envelope at both lower levels.
            if b.width == c.width == a.width:
                lanes = [c.lane]
            elif a.height == 80 and b.width == 2 * a.width and c.width == 3 * a.width:
                lanes = [c.lane, c.lane + a.width, c.lane + 2 * a.width]
            else:
                continue
            origin = float(np.median((t, u - 5, v - 10)))
            coarse = round(origin / 30) * 30
            start = coarse if abs(origin - coarse) <= 3 else round(origin / 5) * 5
            begin = float(clock.recording_time(start))
            end = float(clock.recording_time(start + 10))
            if begin < 0:
                continue
            yield (
                (a, b, c),
                [
                    Run(begin, a.lane, a.width, end, x, a.width, 2, a.height, c.height)
                    for x in lanes
                ],
            )


def connect_triplets(result):
    """Keep independent short notes unless the measured layers agree."""
    removed = set()
    added = []
    hits = None
    for faces, runs in _triplets(result.crushes, result.timing):
        if any(face in removed for face in faces):
            continue
        a = runs[0]
        if any(s.start < a.end and a.time < s.resume for s in result.scrolls):
            continue
        if any(r.contains(b) for r in result.runs for b in faces):
            continue
        if len(runs) > 1:
            # A fan introduces additional judgments. Confirm the burst
            # on the counter before inferring any hidden seams.
            if hits is None:
                hits = counter.sequence(result.views)
            if hits is None:
                continue
            before, after = np.interp([a.time + 0.22, a.end + 0.38], result.views.times, hits)
            if after - before < 8.5:
                continue
        removed.update(faces)
        added.extend(runs)
    if added:
        result.crushes = tuple(b for b in result.crushes if b not in removed)
        result.runs = tuple(
            sorted((*result.runs, *added), key=lambda r: (r.time, r.lane, r.end_lane))
        )


def action_faces(boxes, runs):
    """Keep the shared level-five face available for the incoming AIRs."""
    upper = set()
    for r in runs:
        if r.steps != 2:
            continue
        if r.height == 80:
            upper.add(Box(r.time, r.lane, r.width, r.height, r.timeline))
        if r.end_height == 80:
            upper.add(Box(r.end, r.end_lane, r.end_width, r.end_height, r.timeline))
    return tuple(sorted([*boxes, *upper], key=lambda b: (b.time, b.lane))) if upper else boxes


def recover(result, camera):
    if not camera.stack_faces and not camera.translucent_faces:
        return
    raw = np.asarray([*camera.crush_faces, *camera.stack_faces, *camera.translucent_faces], float)
    raw = raw[raw[:, 0].argsort()]
    runs = detect(raw, result.markers, result.crushes, result.field, result.timing, result.views)
    extra = [
        r
        for r in runs
        if not any(s.start < r.end and r.time < s.resume for s in result.scrolls)
        and not any(q.contains(r) for q in result.runs)
    ]
    if extra:
        result.crushes = tuple(b for b in result.crushes if not any(_covers(r, b) for r in extra))
        result.runs = tuple(sorted((*result.runs, *extra), key=lambda r: (r.time, r.lane)))
