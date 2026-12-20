"""Recover dense SLIDE sections where tracing a single centerline is ambiguous."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from .edges import Marker, attach_air
from .projection import COL, HZ


def _groups(ms):
    """Estimate a uniform note grid from visible layers, allowing missing bevels."""
    groups = defaultdict(list)
    for m in ms:
        if m.kind in ("slide", "exslide", "s_step", "s_end") and not m.stream and not m.inferred_duration:
            groups[m.time].append(m)
    times = sorted(groups)
    for i, t in enumerate(times):
        heads = [m for m in groups[t] if m.kind in ("slide", "exslide")]
        union = []
        # A single lower-confidence proposal may cover the entire chord.
        # Discard it only if the complete temporal layout also verifies.
        if len(heads) in (3, 5):
            wide = max(heads, key=lambda m: m.width)
            rest = sorted((m for m in heads if m is not wide), key=lambda m: m.lane)
            if (
                wide.lane == rest[0].lane
                and sum(m.width for m in rest) == wide.width
                and all(a.lane + a.width == b.lane for a, b in pairwise(rest))
                and all(m.confidence > wide.confidence for m in rest)
            ):
                heads = rest
                union = [wide]
        if (
            len(heads) not in (2, 4)
            or len({m.width for m in heads}) != 1
            or len({m.lane for m in heads}) != len(heads)
        ):
            continue
        if any(m.kind == "s_step" for m in groups[t]):
            continue
        x0, x1 = min(m.lane for m in heads), max(m.lane for m in heads)
        width = heads[0].width
        if x1 - x0 < width:
            continue
        for j in range(i + 1, len(times)):
            last = times[j]
            if last - t > 4:
                break
            if any("slide" in m.kind for m in groups[last]):
                break
            if j - i < 5:
                continue
            tails = [m for m in groups[last] if m.kind == "s_end"]
            if len(tails) < 2:
                continue
            if not (
                min(m.lane for m in tails) == x0 and max(m.lane + m.width for m in tails) == x1 + width
            ):
                continue
            layers = times[i : j + 1]
            pts = np.rint(np.subtract(layers, t) * HZ)
            if np.median(np.diff(pts)) > 72:
                continue
            for steps in range(len(pts) - 1, min(180, int(pts[-1] / 11)) + 1):
                spacing = pts[-1] / steps
                if len(pts) < steps * 0.63:
                    break
                if max(abs(pts - np.rint(pts / spacing) * spacing)) > max(2.5, spacing * 0.14):
                    continue
                yield heads, tails, steps, layers, union
                break


def _masks(strip, ys):
    q = strip[ys[:, None] + np.arange(-4, 6)].astype("f")
    arr = q.reshape(len(q), 10, 16, COL, 3).mean(3)
    b, g, r = np.moveaxis(arr, 3, 0)
    ink = (np.minimum(np.minimum(b, g), r).max(1) > 105) & ((b - r).max(1) > 78)
    # Bevel discontinuities at lane boundaries indicate caps hidden from one side.
    edges = np.zeros((len(ys), 17))
    val = np.linalg.norm(q[:, :, 2:] - q[:, :, :-2], axis=-1).mean(1)
    ix = COL * np.arange(1, 16)[:, None] + np.arange(-4, 3)
    edges[:, 1:-1] = val[:, ix].max(2)
    return ink, edges


def _required(layer, width):
    bounds = np.flatnonzero(np.diff(np.r_[False, layer, False]))
    return sum((r - l + width - 1) // width for l, r in bounds.reshape(-1, 2))


def _possible(layer, count, width):
    idx = np.flatnonzero(layer)
    if not len(idx):
        return []
    lo, hi = int(idx[0]), int(idx[-1] + 1 - width)
    if lo > hi:
        return []
    results = []
    choices = (
        [[lo, hi]] if count == 2 else [[lo, x, lo + hi - x, hi] for x in range(lo, (lo + hi) // 2 + 1)]
    )
    for lanes in choices:
        mask = np.zeros(16, bool)
        for x in lanes:
            mask[x : x + width] = True
        if np.array_equal(layer, mask):
            results.append(lanes)
    return results


def _local_cost(lanes, width, edges):
    other = np.where(edges > 43)[0]
    a = np.array(lanes)
    exposed = np.min(abs(other[:, None] - np.r_[a, a + width]), axis=1)
    inside = (other > a[0]) & (other < a[-1] + width)
    penalty = np.sum(inside & (exposed > 0)) * 0.82
    # Outer keys determine the width; avoid implausible overlap when bands are mostly apart.
    if len(lanes) > 2:
        penalty += 0.20 * abs((a[-1] - a[0]) / 3 - (a[1] - a[0]))
    return penalty


def _solve(strip, heads, tails, steps, ts):
    """Use one path through possible layouts. Preserve lane order at an exact tie.

    The number of visible caps can fall below the number of streams. Extra
    streams need evidence on at least two independent rows. Score the bevels,
    continuity of adjacent pairs and actual cyan pixels between rows together.
    """
    width = heads[0].width
    if len({m.kind for m in heads}) > 1:
        return
    frames = np.rint(np.linspace(ts[0] * HZ, ts[-1] * HZ, steps + 1)).astype(int)
    if frames[0] < 5 or frames[-1] + 6 > len(strip):
        return
    ink, edges = _masks(strip, frames)

    # Require a stable axis of symmetry, visible equal-width lanes and independent strokes.
    left = min(m.lane for m in heads)
    right = max(m.lane for m in heads) + width
    if any(not len(v) or v[0] + v[-1] + 1 != left + right for v in map(np.flatnonzero, ink[1:-1])):
        return
    needed = np.array([_required(a, width) for a in ink[1:-1]])
    n = max(len(heads), int(needed.max()))
    if n not in (2, 4) or (n > len(heads) and np.sum(needed == n) < 2):
        return
    if np.min(needed) == n and n == len(heads):
        return
    ink[0] = False
    for m in heads:
        ink[0, m.lane : m.lane + width] = True
    ink[-1] = False
    for m in tails:
        ink[-1, m.lane : m.lane + m.width] = True
    layers = [_possible(v, n, width) for v in ink]
    if not all(layers):
        return
    if n == len(heads):
        layers[0] = [sorted(m.lane for m in heads)]
    if n == len(tails) and all(m.width == width for m in tails):
        layers[-1] = [sorted(m.lane for m in tails)]
    result = []
    for i, opts in enumerate(layers):
        penalty = np.array([_local_cost(s, width, edges[i]) for s in opts])
        if i == 0:
            dp = penalty
            continue
        prev = np.array(layers[i - 1])
        nexts = np.array(opts)
        delta = abs(prev[:, None, :] - nexts[None, :, :])
        y0, y1 = frames[i - 1 : i + 1]
        samples = np.arange(y0 + 5, y1 - 4)
        if len(samples) < 2:
            return
        phase = (samples - y0) / (y1 - y0)
        u = (
            prev[:, None, :, None]
            + 0.5 * width
            + (nexts[None, :, :, None] - prev[:, None, :, None]) * phase
        )
        p = strip[samples, (u * COL).astype(int)].astype("f")
        evidence = np.clip((np.minimum(p[..., 0], p[..., 1]) - p[..., 2] - 38) / 101, 0, 1).mean(-1)
        key = dp[:, None] + 0.022 * delta.sum(-1) + 1.2 * (1 - evidence).sum(-1)
        if n > 2:
            sep = abs((prev[:, 0] - prev[:, 1])[:, None] - (nexts[:, 0] - nexts[:, 1])[None, :])
            key += 0.21 * sep
        result.append((key.argmin(0), evidence))
        dp = key.min(0) + penalty
    best = dp.argmin()
    states = [layers[-1][best]]
    strength = []
    for i in reversed(range(1, len(layers))):
        v, ev = result[i - 1]
        back = v[best]
        strength.extend(ev[back, best])
        states.append(layers[i - 1][back])
        best = back

    if np.mean(strength) < 0.61 or np.mean(np.array(strength) > 0.35) < 0.75:
        return
    return np.array(states[::-1]).T, frames


def recover_chords(strip, high, scale, ms):
    """Restore editable streams only where a run of mirrored caps has strong visual evidence."""
    idx = max((m.stream for m in ms), default=0)
    claimed = set()
    for heads, tails, steps, ts, union in _groups(ms):
        if any(id(m) in claimed for m in heads + tails):
            continue
        res = _solve(strip, heads, tails, steps, ts)
        if res is None:
            continue
        layout, frames = res
        new = []
        for row in layout:
            idx += 1
            for i, x in enumerate(row):
                kind = heads[0].kind if i == 0 else "s_end" if i == len(row) - 1 else "s_step"
                m = Marker(float(frames[i] / HZ), int(x), heads[0].width, kind, 0.83, stream=idx)
                new.append(m)
        attach_air(strip, high, new, scale)
        drop = {id(z) for z in heads + tails + union}
        claimed.update(drop)
        ms[:] = [
            m
            for m in ms
            if id(m) not in drop
            and not (ts[0] < m.time < ts[-1] and not m.stream and m.kind in ("s_step", "s_end"))
        ]
        ms.extend(new)
    ms.sort(key=lambda m: (m.time, m.lane))


def _single_streams(ms):
    groups = defaultdict(list)
    for p in ms:
        if p.kind in ("slide", "exslide", "s_step", "s_end") and not p.inferred_duration and not p.stream:
            groups[p.time].append(p)
    block = []
    for time, layer in sorted(groups.items()):
        heads = [p for p in layer if "slide" in p.kind]
        ends = [p for p in layer if p.kind == "s_end"]
        steps = [p for p in layer if p.kind == "s_step"]
        if block:
            if not 0.015 < time - block[-1].time < 0.15:
                block = []
            elif len(steps) == 1 and len(layer) == 1:
                block.append(steps[0])
                continue
            elif len(ends) == 1 and not steps and len(block) >= 4:
                block.append(ends[0])
                if np.ptp(np.diff([v.time for v in block])) < 0.009:
                    yield block
        block = heads if len(heads) == 1 and not steps else []


def _stepped(strip, pts):
    # NCL staircases keep each ribbon vertical until just before the next cap.
    # The dark gap in the direction of movement separates these from cyan sweeps.
    p = pts[:-1]
    start = np.array([m.time for m in p])
    duration = np.diff([m.time for m in pts])
    prev = np.array([m.width for m in p])
    center = np.array([m.lane + 0.5 * m.width for m in pts])
    move = np.diff(center)
    if np.mean(abs(move) > 0.5) < 0.7:
        return False
    phase = np.linspace(0.29, 0.69, 6)
    y = np.rint((start[:, None] + duration[:, None] * phase) * HZ).astype(int).clip(0, len(strip) - 1)
    x = center[:-1, None, None] + prev[:, None, None] * np.array([-0.44, -0.3, -0.15, 0, 0.15, 0.3, 0.44])
    ix = np.floor(x * COL).astype(int).clip(0, 255)
    values = strip[y[:, :, None], ix].astype("f")
    b, _, r = np.moveaxis(values, 3, 0)
    fill = ((b - r > 31) & (b > 68)).mean((1, 2))
    if fill.mean() < 0.67:
        return False
    outx = center[:-1, None, None] + np.sign(move)[:, None, None] * (
        prev[:, None, None] * 0.5 + np.array([0.23, 0.55, 0.88])
    )
    exterior = strip[y[:, :, None], np.floor(outx * COL).astype(int).clip(0, 255)]
    return np.mean(exterior.max(3).mean((1, 2)) < 45) > 0.74


def staircases(strip, markers):
    return [chain for chain in _single_streams(markers) if _stepped(strip, chain)]


def stroke(strip, a, b):
    """Strength of a direct blue stroke between two nearby judged caps."""
    start, end = round(a.time * HZ), round(b.time * HZ)
    y = np.arange(start + 5, end - 4)
    if len(y) < 3:
        return 0.0
    x = (a.lane + a.width / 2) + ((b.lane + b.width / 2) - (a.lane + a.width / 2)) * (y - start) / (
        end - start
    )
    cols = np.rint(x * COL - 0.5).astype(int)[:, None] + np.arange(-3, 4)
    bch, gch, rch = np.moveaxis(strip[y.clip(0, len(strip) - 1)[:, None], cols].astype(np.int16), 2, 0)
    strength = (np.minimum(bch, gch) - rch).max(1)
    return float(np.clip((strength - 60) / 115, 0, 1).mean())


def _fork_layers(ms):
    """Look for multiple distinct streams after a shared head or shared prefix."""
    layers = defaultdict(list)
    for m in ms:
        if not m.stream and m.kind in ("s_step", "s_end", "slide", "exslide") and not m.inferred_duration:
            layers[m.time].append(m)
    chain = []
    for _, layer in sorted(layers.items()):
        if chain:
            if all(m.kind == "s_step" for m in layer) and len(layer) <= 2:
                chain.append(layer)
                continue
            ends = [m for m in layer if m.kind == "s_end"]
            if len(chain) > 2 and len(ends) == 2:
                yield [*chain, ends]
        heads = [m for m in layer if m.kind in ("slide", "exslide")]
        chain = [heads] if len(heads) == 1 and heads[0].branch_confidence > 0.55 else []


def _covered_branch(strip, layers, first):
    # A translucent overlay may obscure the cap where two coincident
    # streams fan out. Both a blue lip and separate strokes are required.
    if first < 2 or first + 1 >= len(layers):
        return
    layer = layers[first - 1]
    m = layer[0]
    a, b = layers[first]
    if a.width != b.width or m.width != a.width or m.lane not in (a.lane, b.lane):
        return
    other = b if m.lane == a.lane else a
    extra = Marker(m.time, other.lane, m.width, "s_step", 0.65)
    y = round(m.time * HZ)
    band = strip[y - 3 : y + 4, extra.lane * COL : (extra.lane + extra.width) * COL].astype("f")
    if not len(band) or np.mean(band[:, :, 0] - band[:, :, 2] > 65) < 0.60:
        return
    now = max(stroke(strip, extra, z) - stroke(strip, m, z) for z in (a, b))
    if now > 0.35:
        layer.append(extra)


def recover_forks(strip, ms):
    """Lock two independently supported branches, including both copies of shared judgements."""
    idx = max((m.stream for m in ms), default=0)
    for layers in _fork_layers(ms):
        first = next(i for i, v in enumerate(layers) if len(v) == 2)
        if len(layers) - first < 3 or any(len(a) != 2 for a in layers[first:]):
            continue
        gaps = np.diff([a[0].time for a in layers])
        if np.ptp(gaps[1:]) > 0.012 or gaps[1] > 0.36:
            continue
        _covered_branch(strip, layers, first)
        tracks = [[layers[0][0]], [replace(layers[0][0])]]
        support = []
        for layer in layers[1:]:
            if len(layer) == 1:
                left, right = layer[0], replace(layer[0])
            else:
                left, right = layer
                a, b = tracks[0][-1], tracks[1][-1]
                direct = (stroke(strip, a, left), stroke(strip, b, right))
                cross = (stroke(strip, a, right), stroke(strip, b, left))
                if sum(cross) > sum(direct) + 0.15:
                    left, right = right, left
                    direct = cross
                support.extend(direct)
            tracks[0].append(left)
            tracks[1].append(right)
        if np.mean(support) < 0.52 or np.mean(np.array(support) > 0.35) < 0.75:
            continue
        ids = {id(m) for layer in layers for m in layer}
        ms[:] = [m for m in ms if id(m) not in ids]
        for chain in tracks:
            idx += 1
            for m in chain:
                m.stream = idx
            ms.extend(chain)
    ms.sort(key=lambda m: (m.time, m.lane))


def recover_repeats(strip, markers):
    # Two alternating lanes can briefly disappear behind another cue. Both
    # the timing pattern and the local cap texture must support a missing step.
    layers = defaultdict(list)
    for m in markers:
        if m.kind in ("s_step", "s_end", "slide", "exslide") and not m.stream and not m.inferred_duration:
            layers[m.time].append(m)
    cells = [layers[t] for t in sorted(layers)]
    added = []
    for i, layer in enumerate(cells):
        if len(layer) != 1 or layer[0].kind != "s_step" or i + 4 >= len(cells):
            continue
        a = layer[0]
        if a.time * HZ < 7:
            continue
        if len(cells[i + 1]) != 1:
            continue
        b = cells[i + 1][0]
        gap = (b.time - a.time) * HZ
        if b.kind != "s_step" or a.width != b.width or a.lane == b.lane or not 13 <= gap < 90:
            continue
        run = [a, b]
        samples = [0, 1]
        for cur in cells[i + 2 :]:
            if len(cur) != 1:
                break
            m = cur[0]
            dt = (m.time - run[-1].time) * HZ
            n = round(dt / gap)
            if n < 1 or n > 4 or abs(dt - gap * n) > max(2.8, n * 1.6):
                break
            j = samples[-1] + n
            if m.kind == "s_end":
                samples.append(j)
                run.append(m)
                break
            if m.kind != "s_step" or m.lane != (b.lane if j % 2 else a.lane) or m.width != a.width:
                break
            run.append(m)
            samples.append(j)
            gap = (m.time - a.time) * HZ / j
        if len(run) < 6 or samples[-1] + 1 == len(samples):
            continue

        def patch(y, x, width=a.width):
            return strip[y - 4 : y + 6, x * COL + 3 : (x + width) * COL - 3].astype("f")

        for j in range(1, samples[-1]):
            if j in samples:
                continue
            mid = a if j % 2 == 0 else b
            y = round(a.time * HZ + j * gap)
            if y < 7 or y + 9 >= len(strip) or any(abs(m.time * HZ - y) < 7 for m in added):
                continue
            ref = [
                patch(round(m.time * HZ), m.lane)
                for m in run
                if m.kind == "s_step" and m.lane == mid.lane
            ]
            if len(ref) < 2:
                continue
            expected = np.median(ref, 0)
            dif = [np.abs(patch(y + d, mid.lane) - expected).mean() for d in range(-2, 3)]
            best = np.argmin(dif)
            candidate = patch(y + best - 2, mid.lane)
            lip = (candidate[:, :, 0] - candidate[:, :, 2]).mean(1).max()
            bevel = candidate.min(2).mean(1).max()
            if dif[best] < 32 and lip > 55 and bevel > 92:
                added.append(Marker(float(y + best - 2) / HZ, mid.lane, mid.width, "s_step", 0.78))
    markers.extend(added)
    markers.sort(key=lambda m: (m.time, m.lane))


def emerging(strip, ms):
    """Find SLIDE heads under green rails, working back from visible AIR bases."""
    ls = defaultdict(list)
    for m in ms:
        if m.kind in ("slide", "exslide", "s_step", "s_end") and not m.inferred_duration:
            ls[round(m.time * HZ)].append(m)
    prev = 0
    answer = []
    for y, layer in sorted(ls.items()):
        low = max(prev + 6, y - 2 * HZ, 12)
        prev = y
        if y - low < 45 or any(m.kind != "s_end" or m.stream for m in layer):
            continue
        if any(m.air not in ("S", "H") for m in layer):
            continue
        # Find the beginning of a blue ribbon behind a green stem
        b, g, r = np.moveaxis(strip[low - 12 : y].astype("f"), 2, 0)
        cyan = ((np.minimum(b, g) - r > 56) & (b > 93)).any(1)
        quiet = np.flatnonzero(np.convolve(cyan, np.ones(10), "valid") == 0)
        if not len(quiet):
            continue
        k = quiet[-1] + 10
        if len(cyan) - k < 42 or np.mean(cyan[k:]) < 0.68:
            continue
        if any(
            m.kind in ("slide", "exslide", "s_step", "s_end") and abs(m.time * HZ - low + 12 - k) < 20
            for m in ms
        ):
            continue
        # measure lip spans near the first visible colored pixels
        qq = strip[max(0, low - 12 + k - 34) : low - 12 + k + 22].astype("f")
        offset = low - 12 + k + 22 - len(qq)
        v = qq.reshape(len(qq), 16, COL, 3)[:, :, 3:-3].mean(2)
        b, g, r = np.moveaxis(v, 2, 0)
        light = v.min(2)
        score = np.minimum(
            np.clip((b[:-4] - r[:-4] - 12) / 44, 0, 1), np.clip((light[4:] - light[:-4] - 17) / 50, 0, 1)
        ) * np.clip((b[4:] - 87) / 52, 0, 1)
        opts = []
        width = sum(m.width for m in layer)
        if width > 16:
            continue
        for l in range(17 - width):
            block = score[:, l : l + width]
            good = block.mean(1) * 0.7 + block.min(1) * 0.3
            best = int(good.argmax())
            if good[best] < 0.48 or np.sum(score[best] > 0.4) > width + 1:
                continue
            opts.append((float(good[best]), best + 2 + offset, l))
        if not opts:
            continue
        _, t, l = max(opts)
        if any(
            m.kind in ("slide", "exslide", "s_step", "s_end") and abs(m.time * HZ - t) < 19 for m in ms
        ):
            continue
        for a in sorted(layer, key=lambda m: m.lane):
            answer.append(Marker(float(t / HZ), l, a.width, "slide", 0.72))
            l += a.width
    return answer


def _parallel_flicks(f, ms):
    layers = defaultdict(list)
    for p in ms:
        if not p.inferred_duration and not p.stream:
            layers[round(p.time * HZ)].append(p)
    ts = sorted(layers)
    for i, b in enumerate(ts):
        ends = sorted([p for p in layers[b] if p.kind == "s_end"], key=lambda m: m.lane)
        if len(ends) != 2 or ends[0].width != ends[1].width:
            continue
        w = ends[0].width
        step = ends[1].lane - ends[0].lane
        if (step - w) % 2:
            continue
        if step < w * 1.5 or step > 8:
            continue
        found = []
        prev = b
        for y in reversed(ts[:i]):
            if prev - y > HZ * 0.63 or b - y > HZ * 15:
                break
            here = [p for p in layers[y] if p.kind == "flick" and p.width == step * 2]
            if len(here) == 1:
                found.append(here[0])
                prev = y
                continue
            if len(found) < 6 or prev - y > HZ * 0.52 or y < 10:
                continue
            candidates = []
            for p in layers[y]:
                if p.kind not in ("slide", "exslide", "ex", "tap"):
                    continue
                dst = p.lane + p.width * 0.5
                if not any(
                    q.kind in ("slide", "exslide", "ex", "tap") and q.lane + q.width * 0.5 == dst + step
                    for q in layers[y]
                ):
                    continue
                lanes = [round(dst - w * 0.5), round(dst + step - w * 0.5)]
                if lanes[0] < 0 or lanes[-1] + w > 16:
                    continue
                weight = _two_strokes(f, y, np.array(lanes) + 0.5 * w, 1)
                candidates.append((min(weight), lanes))
            if not candidates:
                continue
            weight, start = max(candidates)
            if weight < 0.32:
                continue
            ink = []
            for p in found:
                center = np.array([p.lane + 0.5 * step, p.lane + 1.5 * step])
                ink.append(
                    min(
                        np.maximum(
                            _two_strokes(f, round(p.time * HZ), center, 1),
                            _two_strokes(f, round(p.time * HZ), center, -1),
                        )
                    )
                )
            yield y, b, ends, start, found[::-1], np.array(ink[::-1]), layers
            break


def _two_strokes(strip, y, centers, side):
    if y < 20 or y + 20 >= len(strip):
        return np.zeros(len(centers))
    rows = y + side * np.arange(6, 20)
    xx = centers[:, None, None] * COL + np.arange(-23, 24)
    px = strip[rows[:, None], xx.astype(int).clip(0, 255)].astype("f")
    cyan = px[:, :, :, :2].min(-1) - px[:, :, :, 2]
    return np.clip((cyan.max(2) - 36) / 83, 0, 1).mean(1)


def paired_flick_runs(f, ms):
    """Measure the two parallel ribbons that continue under a row of FLICKs.
    A short EX can cover each narrower SLIDE head. Use the closing spans
    and independent cyan ridges to recover the two strands.
    """
    idx = max((m.stream for m in ms), default=0)
    for a, b, ends, start, found, ink, layers in _parallel_flicks(f, ms):
        if np.mean(ink) < 0.75 or np.mean(ink > 0.55) < 0.8:
            continue
        if any(
            m.stream or m.air and m.kind in ("s_end", "s_step") for m in ms if a < round(m.time * HZ) < b
        ):
            continue
        w = ends[0].width
        dx = ends[1].lane - ends[0].lane
        ss = [round(p.lane + (dx - w) / 2) for p in found]
        if min(ss) < 0 or max(ss) + dx + w > 16:
            continue
        ys = [round(p.time * HZ) for p in found]
        mark = {y: x for y, x in zip(ys, ss)}
        bad = {
            id(m)
            for m in layers[a]
            if m.kind in ("slide", "exslide") and m.lane + m.width * 0.5 in [x + w * 0.5 for x in start]
        }
        for y, x in mark.items():
            bad.update(
                id(m) for m in layers[y] if m.kind in ("s_step", "s_end") and x <= m.lane <= x + dx
            )
        ms[:] = [m for m in ms if id(m) not in bad]
        for j, head in enumerate(start):
            idx += 1
            ms.append(Marker(a / HZ, head, w, "slide", 0.78, stream=idx))
            ms.extend(
                Marker(p.time, x + j * dx, w, "s_step", 0.82, stream=idx) for p, x in zip(found, ss)
            )
            ends[j].stream = idx
        ms.sort(key=lambda m: (m.time, m.lane))


def paired_layers(f, ms):
    """Preserve two visible narrow caps under a single broad start.
    A simultaneous TAP also increments MISS, so explicit child spans
    take priority over estimating multiplicity from the counter.
    """
    by = defaultdict(list)
    for m in ms:
        if m.kind in ("slide", "exslide", "s_step", "s_end") and not m.stream and not m.inferred_duration:
            by[round(m.time * HZ)].append(m)
    ts = sorted(by)
    idx = max((m.stream for m in ms), default=0)
    for i, a in enumerate(ts):
        group = by[a]
        if any("slide" not in p.kind or p.stream for p in group):
            continue
        j = i + 1
        while j < len(ts) and all(p.kind == "s_step" for p in by[ts[j]]):
            j += 1
        if j >= len(ts) or j - i < 5:
            continue
        layers = ts[i + 1 : j + 1]
        tails = sorted([p for p in by[ts[j]] if p.kind == "s_end"], key=lambda m: m.lane)
        if (
            len(tails) != 2
            or tails[0].width != tails[1].width
            or tails[0].lane + tails[0].width != tails[1].lane
        ):
            continue
        x, w = tails[0].lane, tails[0].width
        anchors = [
            p
            for p in ms
            if round(p.time * HZ) == a
            and p.kind in ("ex", "exslide", "slide")
            and p.lane == x
            and p.width == 2 * w
        ]
        if not anchors or (len(group) > 1 and any(p.confidence > 0.7 for p in group)):
            continue
        if len(tails) != len(by[ts[j]]):
            continue
        times = np.diff(ts[i : j + 1])
        if times.min() < 15 or times.max() - times.min() > 7:
            continue
        seen = []
        for y in layers[:-1]:
            row = [p for p in by[y] if p.width == w and p.lane in (x, x + w)]
            if len(row) != 2 or row[0].lane == row[1].lane:
                break
            seen.append(sorted(row, key=lambda p: p.lane))
        if len(seen) != len(layers) - 1:
            continue
        seen.append(tails)
        direct = []
        swap = []
        for (left, right), (lo, hi) in pairwise(seen):
            direct.append(stroke(f, left, lo) + stroke(f, right, hi))
            swap.append(stroke(f, left, hi) + stroke(f, right, lo))
        if np.mean(np.maximum(swap, direct)) < 1.1:
            continue
        drop = {id(m) for m in group}
        keep = {id(m) for pair in seen for m in pair}
        drop.update(id(m) for y in layers[:-1] for m in by[y] if id(m) not in keep)
        ms[:] = [m for m in ms if id(m) not in drop]
        if any(m.kind == "exslide" for m in anchors) and not any(m.kind == "ex" for m in anchors):
            ms.append(Marker(a / HZ, x, 2 * w, "ex", 0.8))
        idx += 2
        ms.extend(Marker(a / HZ, x, w * 2, "slide", 0.8, stream=s) for s in [idx - 1, idx])
        flip = False
        for z, (lo, hi) in enumerate(seen):
            if z and swap[z - 1] > direct[z - 1] + 0.1:
                flip = not flip
            lo.stream, hi.stream = (idx, idx - 1) if flip else (idx - 1, idx)
        ms.sort(key=lambda p: (p.time, p.lane))


def _sweeps(ms):
    groups = defaultdict(list)
    for p in ms:
        if not p.stream and not p.inferred_duration and p.kind in ("slide", "exslide", "s_step", "s_end"):
            groups[round(p.time * HZ)].append(p)
    ts = sorted(groups)
    for j, ya in enumerate(ts):
        heads = groups[ya]
        if len(heads) < 3 or any("slide" not in m.kind for m in heads):
            continue
        w = Counter(p.width for p in heads).most_common(1)[0][0]
        src = sorted([p for p in heads if p.width == w], key=lambda p: p.lane)
        n = len(src)
        if not 3 <= n <= 8 or min(np.diff([p.lane for p in src])) < w:
            continue
        pos = []
        for y in ts[j + 1 :]:
            if y - ya > 4 * HZ or any("slide" in m.kind for m in groups[y]):
                break
            layer = sorted([m for m in groups[y] if m.width == w], key=lambda m: m.lane)
            if not layer or len(layer) > n:
                break
            pos.append(layer)
            if all(m.kind == "s_end" for m in layer) and len(layer) >= 3:
                break
        if len(pos) < 6 or len(pos[-1]) != n or not all(m.kind == "s_end" for m in pos[-1]):
            continue
        if any(len(s) > 1 and min(np.diff([m.lane for m in s])) < w for s in pos):
            continue
        gaps = np.diff([q[0].time for q in pos])
        if min(gaps) < 0.016 or max(gaps) > 0.12 or np.percentile(gaps, 85) > 1.3 * np.median(gaps):
            continue
        yield heads, src, pos, groups


def _line_strength(f, y, z, positions, ends, w):
    rows = np.arange(y + 4, z - 3)
    if len(rows) < 3:
        return None
    shift = np.arange(-2, 3) / 2
    frac = (rows - y + shift[:, None]) / (z - y)
    ix = np.array(positions)[:, None, None, None] + w * 0.5
    xx = ix + (np.array(ends)[None, :, None, None] + w * 0.5 - ix) * frac
    xp = np.rint(xx * COL - 0.5).astype(int)
    px = f[rows, xp].astype("f")
    b, g, r = px.transpose(4, 0, 1, 2, 3)
    ink = np.clip((np.minimum(b, g) - r - 39) / 130, 0, 1)
    score = ink.mean(-1).max(-1)
    return score


def synchronous_runs(strip, markers):
    """Match changing subsets of a large chord across all simultaneous strokes.
    A lane without a cap can continue through the layer. Its current column
    participates in the assignment but never emits an extra judgement.
    """
    stream = max((m.stream for m in markers), default=0)
    for heads, roots, layers, groups in _sweeps(markers):
        n = len(roots)
        width = roots[0].width
        order = np.arange(n)
        tracks = [[] for _ in roots]
        previous = [m.lane for m in roots]
        y = round(roots[0].time * HZ)
        touched = {id(m) for m in heads}
        support = []
        for layer in layers:
            u = round(layer[0].time * HZ)
            seen = {m.lane: m for m in layer}
            if len(layer) < n and not set(seen).issubset(previous):
                break
            current = sorted(seen) if len(layer) == n else previous
            score = _line_strength(strip, y, u, previous, current, width)
            if score is None:
                break
            left, right = linear_sum_assignment(-score)
            strength = score[left, right]
            if strength.mean() < 0.65 or (u - y > 90 and strength.min() < 0.52):
                break
            support.extend(strength)
            order = right[order]
            for path, j in zip(tracks, order):
                if current[j] in seen:
                    path.append(seen[current[j]])
            touched.update(id(q) for q in groups[u])
            previous = current
            y = u
        else:
            if np.mean(support) < 0.78:
                continue
            markers[:] = [m for m in markers if id(m) not in touched]
            for source, parts in zip(roots, tracks):
                stream += 1
                source.stream = stream
                markers.append(source)
                for m in parts[:-1]:
                    markers.append(replace(m, kind="s_step", air="", air_confidence=0.0, stream=stream))
                markers.append(replace(parts[-1], stream=stream))
    markers.sort(key=lambda m: (m.time, m.lane))


def _loop_layers(ms):
    layers = defaultdict(list)
    for m in ms:
        if m.kind in ("slide", "exslide", "s_end", "s_step") and not m.stream and not m.inferred_duration:
            layers[m.time].append(m)
    keys = sorted(layers)
    for i, t in enumerate(keys):
        for head in layers[t]:
            if head.kind not in ("slide", "exslide") or head.width < 3 or head.stream:
                continue
            seq = []
            for u in keys[i + 1 :]:
                if u - t > 4.0:
                    break
                layer = [
                    m
                    for m in layers[u]
                    if m.lane >= head.lane and m.lane + m.width <= head.lane + head.width and not m.stream
                ]
                if not layer:
                    continue
                if len(layer) == 1 and layer[0].kind == "s_end" and layer[0].width == head.width:
                    if len(seq) < 6:
                        break
                    singles = sum(len(a) == 1 for a in seq)
                    if singles < 3 or len(seq) - singles < 3:
                        break
                    input_times = [a[0].time for a in seq] + [u]
                    if np.ptp(np.diff(input_times)) > 0.008 or np.median(np.diff(input_times)) > 0.14:
                        break
                    yield head, seq, layer[0]
                    break
                if len(layer) > 2 or any(m.kind != "s_step" for m in layer):
                    break
                xbar = sum(m.lane + 0.5 * m.width for m in layer) / len(layer)
                if xbar != head.lane + 0.5 * head.width or layer[0].width != layer[-1].width:
                    break
                seq.append(sorted(layer, key=lambda m: m.lane))


def shared_loops(strip, ms):
    """Resolve two symmetric strands repeatedly sharing a cap. Work within
    each head's extent so another, disjoint chord may run simultaneously."""
    stream = max((p.stream for p in ms), default=0)
    for head, layers, tail in _loop_layers(ms):
        chain = [[head], [replace(head)]]
        seen = {id(head), id(tail)}
        support = []
        for layer in layers:
            left, right = layer[0], layer[-1]
            seen.update(map(id, layer))
            l, r = chain[0][-1], chain[1][-1]
            if (
                len(layer) == 2
                and stroke(strip, l, right) + stroke(strip, r, left)
                > stroke(strip, l, left) + stroke(strip, r, right) + 0.18
            ):
                left, right = right, left
            if l is not head and len(chain[0]) > 1:
                support.extend((stroke(strip, l, left), stroke(strip, r, right)))
            chain[0].append(left)
            chain[1].append(right if right is not left else replace(right))
        if np.mean(support) < 0.48:
            continue
        chain[0].append(tail)
        chain[1].append(replace(tail, air="", air_confidence=0.0))
        ms[:] = [m for m in ms if id(m) not in seen]
        for line in chain:
            stream += 1
            for m in line:
                m.stream = stream
            ms.extend(line)
    ms.sort(key=lambda m: (m.time, m.lane))
