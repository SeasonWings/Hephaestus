"""Ground markers in the inverse-perspective strip, shared by training and inference."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .projection import COL, HZ, WIDTH
from .vision import MODEL, air_crop, cap_crop, predict

KINDS = (
    "noise",
    "tap",
    "ex",
    "flick",
    "hold",
    "exhold",
    "h_end",
    "slide",
    "exslide",
    "s_step",
    "s_end",
    "damage",
)
ARROWS = ("", "UC", "UL", "UR", "DC", "DL", "DR", "H", "S")
TIMES = np.array([-30, -15, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 15, 30])
PIXELS = np.array([-5, -2, 0, 1, 3, 7, 12, 15, 19, 26])
BASE_SECONDS = 0.19315
OVERLAP_ROWS = 2
LEFT, RIGHT = np.triu_indices(16)


@dataclass
class Marker:
    time: float
    lane: int
    width: int
    kind: str
    confidence: float
    air: str = ""
    air_confidence: float = 0.0
    branch_confidence: float = 0.0
    inferred_duration: bool = False
    stream: int = 0
    air_height: int | None = None
    stem_confidence: float = 0.0
    air_curve: tuple[tuple[float, int, int, int, bool], ...] = ()
    height_edits: dict[str, int] = field(default_factory=dict)
    straight_fan: bool = False
    recovered_controls: tuple[tuple[float, int, int], ...] | None = None
    hold_stack: int = 0
    timeline: int = 0
    exterior: bool = False


def _edges(strip, scale):
    # The leading lip of each key is coloured; the opposite lip is bright.
    # A gradient gates the classifier, not a hard threshold on the note colour.
    cells = strip[:, 3::COL].astype("f")
    for offset in (6, 10, 12):
        cells += strip[:, offset::COL]
    cells *= 0.25
    light = cells.max(axis=2)
    white = cells.min(axis=2)
    delta = max(1, round(2 * scale))
    score = np.zeros_like(white)
    score[delta:-delta] = 0.6 * (white[2 * delta :] - white[: -2 * delta])
    outer = max(3, round(6 * scale))
    # FLICK has gray edges without a white gradient. Include a horizontal ridge.
    score[outer:-outer] += 0.5 * (
        light[outer + delta : -outer + delta]
        + light[outer - delta : -outer - delta]
        - light[2 * outer :]
        - light[: -2 * outer]
    )
    return score


def _local_peaks(score, scale):
    delta = max(1, round(2 * scale))
    max_score = cv2.dilate(score, np.ones((2 * delta + 1, 1), np.uint8))
    y, cells = np.nonzero((score >= max_score) & (score >= 23))
    return y, cells, score[y, cells]


def peaks(strip, scale):
    return _local_peaks(_edges(strip, scale), scale)


def cap_rows(score, scale):
    positive = score.clip(0)
    strength = 0.62 * positive.max(1) + 0.38 * np.partition(positive, -3)[:, -3:].mean(1)
    return find_peaks(strength, distance=max(1, round(9 * scale)), height=28)[0]


def sample(strip, y, lanes, right, scale):
    # Mirror the right endpoint so both boundaries share one classifier.
    xs = lanes[:, None] * COL + np.where(right[:, None], COL - 1 - PIXELS, PIXELS)
    ys = y[:, None] + np.rint(TIMES * scale).astype(int)
    return strip[ys.clip(0, len(strip) - 1)[:, :, None], xs.clip(0, strip.shape[1] - 1)[:, None, :]].reshape(
        len(y), -1
    )


def sample_air(strip, y, lanes, widths, scale):
    # A wider crop sees the orientation of the arrow as it lifts from the ground.
    xs = (lanes[:, None] + widths[:, None] * np.linspace(-0.65, 1.65, 19)) * COL
    ys = y[:, None] + np.rint(scale * np.array([-15, -6, -1, 2, 6, 11, 17, 23, 30, 40, 52, 68, 87, 112]))
    img = strip[
        ys.astype(int).clip(0, len(strip) - 1)[:, :, None], xs.astype(int).clip(0, WIDTH - 1)[:, None, :]
    ].copy()
    img *= ((xs >= 0) & (xs < WIDTH))[:, None, :, None]
    return img.reshape(len(y), -1)


@lru_cache(maxsize=2)
def weights(name):
    with np.load(MODEL / (name + ".npz"), allow_pickle=False) as a:
        return [(a["w" + str(i)], a["b" + str(i)]) for i in range(3)]


def probabilities(name, features):
    x = features.astype("f") / 255
    for i, (w, b) in enumerate(weights(name)):
        x = x @ w + b
        if i < 2:
            np.maximum(x, 0, out=x)
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def proposals(strip, scale, score=None):
    """Retain competing spans until the whole key can be classified."""
    if score is None:
        score = _edges(strip, scale)
    rows = cap_rows(score, scale)
    y, lanes, _ = _local_peaks(score, scale)
    if not len(rows) or not len(y):
        return None
    if len(rows) == 1:
        nearest = np.zeros_like(y)
    else:
        nearest = np.searchsorted(rows, y).clip(1, len(rows) - 1)
        nearer = np.abs(rows[nearest - 1] - y) < np.abs(rows[nearest] - y)
        nearest -= nearer.astype(int)
    valid = np.abs(rows[nearest] - y) <= round(5 * scale)
    count = score.shape[1]
    grid = np.zeros((len(rows), count, 2, len(KINDS) - 1), np.float32)
    for start in range(0, len(y), 4096):
        ix = slice(start, start + 4096)
        for side in (0, 1):
            patch = sample(strip, y[ix], lanes[ix], np.full(len(y[ix]), bool(side)), scale)
            values = probabilities("edges", patch)[:, 1:]
            keep = valid[ix]
            np.maximum.at(grid, (nearest[ix][keep], lanes[ix][keep], side), values[keep])
    lo, hi = LEFT, RIGHT
    if count != 16:
        lo, hi = np.triu_indices(count)
        keep = hi - lo < 16
        lo, hi = lo[keep], hi[keep]
    left = grid[:, lo, 0]
    right = grid[:, hi, 1]
    # Markers with obscured or differently coloured edges need a second chance.
    same = (left * right).max(-1)
    any_pair = left.max(-1) * right.max(-1)
    i, j = np.nonzero((same > 0.028**2) | (any_pair > 0.048**2))
    if not len(i):
        return None
    return rows[i], lo[j], hi[j] + 1 - lo[j], left[i, j], right[i, j]


def _split_end(strip, marker, scale):
    """Resolve a fused end cap only when distinct cyan tracks support the split."""
    if marker.kind != "s_end" or marker.width < 3:
        return [marker]
    center = round(marker.time * HZ)
    rows = center - np.rint(np.arange(6, 13) * scale).astype(int)
    if rows[-1] < 0:
        return [marker]
    lo = marker.lane
    hi = lo + marker.width
    traces = []
    for y in rows:
        b, g, r = strip[y].astype("f").T
        ridges = find_peaks(np.minimum(b, g) - r, height=97, prominence=28, distance=5)[0]
        ridges = (ridges + 0.5) / COL
        traces.append(ridges[(ridges > lo - 2) & (ridges < hi + 2)])
    count = max(range(2, 5), key=lambda n: sum(len(row) == n for row in traces))
    good = np.array([len(row) == count for row in traces])
    if good.sum() < 5:
        return [marker]
    tracks = np.vstack([row for row in traces if len(row) == count])
    rows = rows[good]
    if np.max(np.abs(np.diff(tracks, axis=0) / np.diff(rows)[:, None])) > 0.65:
        return [marker]
    centers = np.polyfit(center - rows, tracks, 1)[1]
    if np.min(np.diff(centers)) < 0.72:
        return [marker]
    width = round((centers[0] - lo) + (hi - centers[-1]))
    if not 1 <= width < marker.width:
        return [marker]
    starts = np.rint(centers - width / 2).astype(int)
    if (
        starts[0] != lo
        or starts[-1] + width != hi
        or np.max(np.diff(starts)) > width
        or np.any(np.diff(starts) <= 0)
    ):
        return [marker]
    return [replace(marker, lane=int(x), width=width, confidence=0.77) for x in starts]


def _hidden_heads(strip, y, x, w, prob, boundary, found):
    """Use both edges plus a sustained new ridge where a flash hid the key face."""
    by_time = defaultdict(list)
    for m in found:
        if m.kind not in ("h_end", "s_end"):
            by_time[round(m.time * HZ)].append(m)

    def occupied(t, lane, width):
        return any(m.lane < lane + width and lane < m.lane + m.width for m in by_time[t])

    options = []
    strong = (boundary[:, [1, 6, 7]].max(1) > 0.54) | (prob[:, 6:8].max(1) > 0.01)
    for i in np.flatnonzero(strong):
        t, lane, width = int(y[i]), int(x[i]), int(w[i])
        if t + 34 > len(strip) or occupied(t, lane, width):
            continue
        region = strip[t + 6 : t + 34, max(0, lane * COL - 3) : (lane + width) * COL + 3]
        b, g, r = np.moveaxis(region.astype(np.int16), 2, 0)
        ink = (np.minimum(b, g) - r > 90) & (np.minimum(b, g) > 115)
        if np.mean(ink.any(1)) < 0.5:
            continue
        ex = boundary[i, 7] + boundary[i, 1] + prob[i, 7] > boundary[i, 6] + prob[i, 6]
        j = 7 if ex else 6
        if max(boundary[i, j], prob[i, j]) < 0.1 and width < 6:
            continue
        rank = max(boundary[i, j], boundary[i, 1], prob[i, j]) - 0.023 * width
        options.append((rank, t, lane, width, KINDS[j + 1]))
    for _, t, lane, width, kind in sorted(options, reverse=True):
        if not occupied(t, lane, width):
            m = Marker(t / HZ, lane, width, kind, 0.68)
            found.append(m)
            by_time[t].append(m)


def _ridge_centers(strip, t, scale, side):
    """Extrapolate stable parallel ridges across the gap occupied by a cap."""
    rows = t + side * np.rint(np.arange(6, 14) * scale).astype(int)
    if min(rows) < 0 or max(rows) >= len(strip):
        return []
    b, g, r = np.moveaxis(strip[rows].astype("f"), 2, 0)
    strength = np.minimum(b, g) - r
    if np.sum(strength.max(1) > 80) < 5:
        return []
    peaks = [(find_peaks(z, height=76, prominence=21, distance=6)[0] + 0.5) / COL for z in strength]
    count = max(range(1, 6), key=lambda k: sum(len(a) == k for a in peaks))
    keep = np.array([len(a) == count for a in peaks])
    if keep.sum() < 5:
        return []
    xx = np.stack([a for a in peaks if len(a) == count])
    u = rows[keep] - t
    slopes, centers = np.polyfit(u, xx, 1)
    error = np.abs(xx - u[:, None] * slopes - centers).max(0)
    return [float(a) for a, e in zip(centers, error) if e < 0.22 and 0 < a < 16]


def _parallel_steps(strip, scale, found, y, x, w, p, q):
    """Recover partners at a seam and extrapolate covered ends of dense runs."""
    by_time = defaultdict(list)
    for m in found:
        by_time[round(m.time * HZ)].append(m)
    times = sorted(by_time)
    for t in times:
        group = by_time[t]
        steps = [m for m in group if m.kind == "s_step"]
        if not steps:
            continue
        centers = _ridge_centers(strip, t, scale, -1)
        if len(centers) <= len(steps):
            continue
        for m in steps:
            if min(abs(a - m.lane - m.width / 2) for a in centers) > 0.42:
                continue
            for cx in centers:
                lane = round(cx - m.width * 0.5)
                if not (
                    0 <= lane <= 16 - m.width
                    and 0 < abs(lane - m.lane) < m.width
                    and abs(lane + m.width * 0.5 - cx) < 0.42
                ):
                    continue
                if any(
                    abs(z.lane + z.width / 2 - cx) < 0.65 and z.kind in ("s_step", "s_end") for z in group
                ):
                    continue
                index = np.flatnonzero((y == t) & (x == lane) & (w == m.width))
                if len(index) and max(p[index[0], 8], q[index[0], 8]) > 0.16:
                    group.append(Marker(t / HZ, lane, m.width, "s_step", 0.66))
    # An outgoing pair with the same spacing at the next step can sit under
    # one larger EX. Do not split a head already identified as a shared origin.
    joints = [
        t for t in times if any(m.kind in ("s_step", "s_end", "slide", "exslide") for m in by_time[t])
    ]
    for t in times:
        group = by_time[t]
        j = np.searchsorted(joints, t)
        next_index = np.searchsorted(joints, t, side="right")
        if next_index < len(joints) and joints[next_index] - t < 310:
            following = [m for m in by_time[joints[next_index]] if m.kind == "s_step"]
            if len(following) >= 2 and len({m.width for m in following}) == 1:
                for m in list(group):
                    if m.kind != "exslide" or m.width < 5 or m.branch_confidence > 0.25:
                        continue
                    centers = _ridge_centers(strip, t, scale, 1)
                    here = [cx for cx in centers if m.lane + 0.6 <= cx <= m.lane + m.width - 0.6]
                    spacing = np.diff(sorted(z.lane + z.width / 2 for z in following))
                    if len(here) != len(following) or np.max(np.abs(np.diff(here) - spacing)) > 0.53:
                        continue
                    width = following[0].width
                    cols = [round(cx - width * 0.5) for cx in here]
                    if width >= m.width or min(cols) < m.lane or max(cols) + width > m.lane + m.width:
                        continue
                    group.remove(m)
                    if not any((z.lane, z.width) == (m.lane, m.width) for z in group):
                        group.append(Marker(m.time, m.lane, m.width, "ex", 0.73))
                    for lane in cols:
                        if not any(
                            (z.lane, z.width) == (lane, width) and z.kind in ("slide", "exslide")
                            for z in group
                        ):
                            group.append(Marker(m.time, lane, width, "slide", 0.65))
        if not j or t - joints[j - 1] >= 230 or any(z.kind in ("s_step", "s_end") for z in group):
            continue
        previous = [m for m in by_time[joints[j - 1]] if m.kind == "s_step"]
        if len(previous) != 1 or not any(m.kind in ("ex", "tap", "flick") for m in group):
            continue
        incoming = _ridge_centers(strip, t, scale, -1)
        if len(incoming) != 1 or _ridge_centers(strip, t, scale, 1):
            continue
        width = previous[0].width
        lane = round(incoming[0] - 0.5 * width)
        if any(
            m.lane <= lane and lane + width <= m.lane + m.width and m.kind in ("ex", "tap", "flick")
            for m in group
        ):
            group.append(Marker(t / HZ, lane, width, "s_end", 0.64))
    return [m for group in by_time.values() for m in group]


def _markers(strip, y, x, widths, prob, edges_l, edges_r, scale):
    # Lower the proposal threshold for long types whose other end will also be checked.
    minima = np.array([0.5, 0.5, 0.5, 0.32, 0.32, 0.10, 0.12, 0.12, 0.35, 0.06, 0.50])
    ok = prob[:, :-1] > minima
    boundary = np.sqrt(edges_l * edges_r)
    ok |= (boundary > 0.74) & (prob[:, :-1] > 0.065)
    # EX and regular are competing appearances within one long family.
    # A HOLD, SLIDE and short note can still occupy the same cell.
    for a, b in ((3, 4), (6, 7), (8, 9)):
        both = ok[:, a] & ok[:, b]
        ok[both, a] = prob[both, a] > prob[both, b]
        ok[both, b] = ~ok[both, a]
    choices = sorted(zip(*np.nonzero(ok)), key=lambda ij: float(prob[ij]), reverse=True)
    seen = set()
    found = []
    for i, j in choices:
        t = int(y[i])
        lane = int(x[i])
        width = int(widths[i])
        key = lane, width, j
        # A blended pair of frames can produce two identical caps 1/60 s apart.
        if any((q, key) in seen for q in range(t - 12, t + 13)):
            continue
        seen.add((t, key))
        m = Marker(t / HZ, lane, width, KINDS[j + 1], round(float(prob[i, j]), 4))
        if m.kind in ("slide", "exslide"):
            m.branch_confidence = round(float(prob[i, -1]), 4)
        found.append(m)
    # Strong outer bevels can describe two or more overlapping blue tails.
    # Use the approaching centerlines to recover their individual widths.
    _hidden_heads(strip, y, x, widths, prob, boundary, found)
    # A strong pair of edge estimates can enclose several parallel tails or steps.
    candidates = np.flatnonzero(
        (widths >= 3) & ((boundary[:, 9] > 0.74) | (boundary[:, 8] > 0.46) | (prob[:, 8] > 0.60))
    )
    for i in candidates:
        group = Marker(float(y[i] / HZ), int(x[i]), int(widths[i]), "s_end", 0.0)
        step = boundary[i, 9] <= 0.74
        if step and not any(
            m.kind == "s_step"
            and m.time == group.time
            and m.lane < group.lane + group.width
            and m.lane + m.width > group.lane
            for m in found
        ):
            continue
        j = 8 if step else 9
        kind = KINDS[j + 1]
        parts = _split_end(strip, group, scale)
        if len(parts) == 1:
            continue
        if (
            not step
            and boundary[i, 9] <= 0.90
            and not any((int(y[i]), (m.lane, m.width, j)) in seen for m in parts)
        ):
            continue
        found = [
            m
            for m in found
            if not (
                m.time == group.time
                and m.kind == kind
                and m.lane == group.lane
                and m.width == group.width
            )
        ]
        for part in parts:
            part.kind = kind
            if (int(y[i]), (part.lane, part.width, j)) not in seen:
                found.append(part)
                seen.add((int(y[i]), (part.lane, part.width, j)))
    return _parallel_steps(strip, scale, found, y, x, widths, prob, boundary)


def _under_short(strip, found):
    """A short key can cover the head of a second, visible blue trajectory."""
    starts = {round(m.time * HZ) for m in found if m.kind in ("slide", "exslide", "s_step")}
    extra = []
    for m in found:
        if m.kind not in ("ex", "flick") and not (m.kind == "tap" and m.width >= 6):
            continue
        t = round(m.time * HZ)
        if t in starts or t < 16 or t + 44 >= len(strip):
            continue
        mid = round((m.lane + m.width / 2) * COL)
        b, g, r = np.moveaxis(strip[t - 16 : t + 44].astype(np.int16), 2, 0)
        blue = np.minimum(b, g)
        ridge = (blue - r > 91) & (blue > 120)
        if np.any(ridge[:10, max(0, mid - 30) : mid + 30], axis=1).mean() > 0.45:
            continue
        # Require a new ridge continuing away from the center of the head.
        radius = np.arange(7, 44)[:, None] * 2.2 + 8
        follows = (np.abs(np.arange(WIDTH) - mid) < radius) & ridge[23:]
        if follows.any(1).mean() > 0.65 and follows[:9].any():
            kind = "exslide" if m.kind == "ex" else "slide"
            extra.append(Marker(m.time, m.lane, m.width, kind, 0.62))
    found.extend(extra)


def _under_rails(strip, high, found, scale, score):
    """Recover SLIDE tails hidden by simultaneous keys, using the second plane."""
    from .air import actions

    heads = np.array([round(m.time * HZ) for m in found if m.kind in ("slide", "exslide", "s_step")])
    if not len(heads):
        return
    rows = cap_rows(score, scale)
    rows = rows[score[rows].max(1) > 72]
    proposed = {}
    for bar in actions(high, scale):
        if bar.control:
            continue
        mid = round((bar.lane + bar.width / 2) * COL)
        end = round(bar.time * HZ)
        lo = max(0, end - 2 * HZ)
        if end - lo < 32:
            continue
        b, g, r = np.moveaxis(high[lo:end, mid - 3 : mid + 4].astype(np.int16), 2, 0)
        green = (g - np.maximum(b, r)).max(1) > 25
        count = np.r_[0, np.cumsum(green)]
        for y in rows[(rows > lo) & (rows < end - 32)]:
            k = y - lo
            if (count[-10] - count[k]) / (end - 10 - y) < 0.78 or green[k : k + 35].mean() < 0.7:
                continue
            if k > 170 and green[k - 170 : k - 100].mean() > 0.75:
                continue
            if not np.any((heads > y - 1600) & (heads < y - 9)):
                continue
            if any(abs(m.time * HZ - y) <= 12 and (m.lane + m.width / 2) * COL == mid for m in found):
                continue
            proposed[int(y), bar.lane, bar.width] = Marker(
                float(y / HZ), bar.lane, bar.width, "s_end", 0.60
            )
    if proposed:
        caps = list(proposed.values())
        attach_air(strip, high, caps, scale)
        found.extend(m for m in caps if m.air == "S" and m.air_confidence > 0.97)


def attach_air(strip, high, found, scale):
    targets = [m for m in found if m.kind not in ("slide", "exslide", "hold", "exhold", "s_step")]
    if not targets:
        return
    xy = np.array([(round(m.time * HZ), m.lane, m.width) for m in targets]).T
    if high is None:
        probs = probabilities("air", sample_air(strip, *xy, scale))
    else:
        probs = predict("arrows", air_crop(strip, high, *xy, scale))
    for m, p in zip(targets, probs):
        label = int(p.argmax())
        m.air_confidence = round(float(p[label]), 4)
        if p[label] > 0.5:
            m.air = ARROWS[label]


def _alternating_chords(strip, markers, rows):
    """Resolve rapid repeated chords that briefly share visible blue caps.

    Normal one-to-one assignment loses streams at a merged step. Only lock
    a cycle when the same complete chord returns, both masks repeat, and the
    intervening cyan pixels support a consistent motion for every stream.
    """
    roots, ends = defaultdict(list), defaultdict(list)
    for m in markers:
        if m.kind in ("slide", "exslide"):
            roots[m.time].append(m)
        elif m.kind == "s_end":
            ends[m.time].append(m)
    stream = 0
    for t, heads in roots.items():
        if len(heads) < 2 or len({m.width for m in heads}) != 1:
            continue
        width = heads[0].width
        heads = sorted(heads, key=lambda m: m.lane)
        lanes = [m.lane for m in heads]
        if min(np.diff(lanes)) < width:
            continue
        last = next(
            (
                u
                for u in sorted(ends)
                if t + 0.13 < u < t + 4 and sorted(m.lane for m in ends[u] if m.width == width) == lanes
            ),
            None,
        )
        if last is None:
            continue
        inside = [
            m for m in markers if t < m.time < last and m.kind in ("slide", "exslide", "s_step", "s_end")
        ]
        if len(inside) < 3 * len(lanes) or any(
            m.kind != "s_step" and m.confidence > 0.45 for m in inside
        ):
            continue
        ts = rows[(rows >= round(t * HZ) + 9) & (rows <= round(last * HZ) - 9)]
        if len(ts) < 6:
            continue
        # The white bevel distinguishes judgement bars from pure cyan bends.
        pixel = strip[ts[:, None] + np.arange(-3, 5)].reshape(len(ts), 8, 16, COL, 3).mean(3)
        b, g, r = np.moveaxis(pixel, 3, 0)
        blue = (np.minimum(np.minimum(b, g), r).max(1) > 105) & ((b - r).max(1) > 78)
        visible = np.stack([blue[:, x : x + width].mean(1) > 0.70 for x in lanes], axis=1)
        steps = ts[visible.any(1)]
        layout = visible[visible.any(1)]
        patterns, counts = np.unique(layout, axis=0, return_counts=True)
        if len(patterns) != 2 or min(counts) < 3 or not patterns[-1].all():
            continue
        full = layout.all(1)
        if np.median(np.diff(steps)) > 30 or np.mean(full[:-1] != full[1:]) < 0.85:
            continue
        centers = np.array(lanes) + width * 0.5
        reduced = centers[patterns[0]]
        samples = []
        for i, (y0, y1) in enumerate(pairwise(steps)):
            if full[i] == full[i + 1] or y1 - y0 < 9:
                continue
            y = np.arange(y0 + 4, y1 - 3)
            phase = (y - y0) / (y1 - y0)
            if not full[i]:
                phase = 1 - phase
            center = centers[:, None, None] + (reduced[None, :, None] - centers[:, None, None]) * phase
            pixel = strip[y, (center * COL).astype(int)].astype("f")
            ink = np.maximum(0, pixel[..., :2].min(-1) - pixel[..., 2])
            samples.append(ink.mean(2))
        if len(samples) < 4:
            continue
        weight = np.median(samples, axis=0)
        target = (weight - 2 * np.abs(centers[:, None] - reduced[None, :])).argmax(1)
        if len(set(target)) != len(reduced) or np.min(weight[np.arange(len(lanes)), target]) < 42:
            continue
        drop = {id(m) for m in inside}
        markers[:] = [m for m in markers if id(m) not in drop]
        for i, head in enumerate(heads):
            stream += 1
            tail = next(z for z in ends[last] if z.lane == head.lane and z.width == width)
            head.stream = tail.stream = stream
            for y, complete in zip(steps, full):
                lane = head.lane if complete else int(reduced[target[i]] - width * 0.5)
                markers.append(Marker(float(y / HZ), lane, width, "s_step", 0.86, stream=stream))


def _bright_caps(strip, scale, found):
    """Recover coloured lips against sustained light or yellow backgrounds.

    The original brightness gradient disappears when stacked long notes fill
    the field. Use the *change* from a saturated lip to a white bevel instead.
    """
    b, g, r = np.moveaxis(strip[::8, 4::8], 2, 0)
    wide = median_filter(((r > 136) & (g > 93)).mean(1), 9) > 0.58
    if not wide.any():
        return
    rows = np.flatnonzero(np.repeat(wide, 8)[: len(strip)])
    b, g, r = np.moveaxis(strip[rows].reshape(-1, 16, COL, 3)[:, :, 3:-3].mean(2, dtype="f"), 2, 0)
    tones = np.stack(
        (
            np.minimum(r - g, r - b) - np.maximum(0, g - 45) * 1.5,
            np.minimum(b - r, b - g) * 1.55,
            np.minimum(g - r, g - b),
            np.minimum(r, g) - b - np.abs(r - g) * 1.7,
            np.minimum(r - g, g - b) * 2.3,
        ),
        axis=-1,
    )
    white = np.minimum(np.minimum(b, g), r)
    after = white[np.minimum(len(rows) - 1, np.arange(len(rows)) + round(4 * scale))]
    tones *= np.clip((after - white)[:, :, None] / 98, 0, 1)
    cells = np.clip((tones.max(2) - 52) / 65, 0, 1)
    peaks = find_peaks(cells.max(1) + 0.2 * cells.sum(1), height=0.85, distance=8)[0]
    for i in peaks:
        y = int(rows[i] + 2)
        if y < 24 or y + 24 >= len(strip) or wide[max(0, y // 8 - 23) : y // 8 + 24].mean() < 0.70:
            continue
        scores = tones[max(0, i - 1) : i + 2].max(0)
        labels = np.where(scores.max(1) > 63, scores.argmax(1) + 1, 0)
        for x, end in pairwise(np.flatnonzero(np.diff(np.r_[0, labels, 0]))):
            tag = labels[x]
            if (
                not tag
                or end - x < 2
                or any(abs(m.time * HZ - y) < 11 and m.lane < end and x < m.lane + m.width for m in found)
            ):
                continue
            pixels = strip[y - 24 : y + 24, x * COL : end * COL].astype("f")
            b0, g0, r0 = np.moveaxis(pixels, 2, 0)
            cyan = (np.minimum(b0, g0) - r0).max(1)
            arrives = cyan[:18].mean() > 60
            leaves = cyan[-18:].mean() > 60
            bevel = pixels[24:30].min(2).mean(1).max()
            if bevel < 107:
                continue
            if tag == 1:
                kind = "tap"
            elif tag == 2 and (arrives or leaves):
                kind = ("s_step" if leaves else "s_end") if arrives else "slide"
            elif tag == 3:
                kind = "s_end" if arrives else "h_end"
            elif tag == 4 and bevel > 145 and end - x <= 8 and pixels[19:24].min(2).mean(1).min() > 20:
                kind = "exslide" if leaves else "ex"
            elif tag == 5 and bevel > 135:
                kind = "hold"
            else:
                continue
            found.append(Marker(y / HZ, int(x), int(end - x), kind, 0.68))


def _covered_arrows(strip, high, found, rows, scale):
    """Find narrow AIR bases protruding from a continuous red full-width TAP.

    An ordinary wide AIR fills the bar. A displaced base indicates a separate
    attachment. The covered start/end spacing is an estimate, recorded as such.
    """
    rows = rows[(rows >= 4) & (rows < len(strip) - 8)]
    # Preselect cheaply at the lane centers before checking for chord seams.
    old = strip[rows - 2, COL // 2 :: COL].astype(np.int16)
    rows = rows[np.mean(old[:, :, 2] - old[:, :, 1] > 55, axis=1) > 0.85]
    candidates = []
    for y in rows:
        b, g, r = np.moveaxis(strip[y - 4 : y].astype(np.int16), 2, 0)
        if np.min(np.median(r - g, axis=0)[8:-8]) < 30:
            continue
        if np.mean((r - b).max(0)[6:-6] > 80) < 0.90:
            continue
        b, g, r = np.moveaxis(strip[y + 3 : y + 7].astype(np.int16), 2, 0)
        green = (g - np.maximum(b, r)).max(0) > 9
        mask = cv2.morphologyEx(
            green[None, :].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 6), np.uint8)
        )[0]
        changes = np.diff(np.r_[0, mask.astype(int), 0])
        for start, end in zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0)):
            if end - start < 8:
                continue
            x = int(start // COL)
            width = max(2, int((end - 1) // COL + 1 - x))
            x = min(x, 16 - width)
            if width > 10 or any(
                abs(m.time * HZ - y) < 12 and (m.lane, m.width) == (x, width) and m.kind != "s_end"
                for m in found
            ):
                continue
            candidates.append(
                Marker(float((y + OVERLAP_ROWS) / HZ), x, width, "s_end", 0.8, inferred_duration=True)
            )
    attach_air(strip, high, candidates, scale)
    for m in candidates:
        if m.air not in ("UC", "H") or m.air_confidence < 0.75:
            continue
        time = (round(m.time * HZ) - OVERLAP_ROWS) / HZ
        # Keep a regular incoming slide if it already explains this end cap.
        previous = next(
            (
                z
                for z in found
                if z.kind == "s_end"
                and abs(z.time - time) < 0.02
                and (z.lane, z.width) == (m.lane, m.width)
            ),
            None,
        )
        if previous is not None:
            y = round(time * HZ)
            b, g, r = np.moveaxis(
                strip[max(0, y - 20) : y - 5, m.lane * COL : (m.lane + m.width) * COL].astype(np.int16),
                2,
                0,
            )
            if len(b) and np.mean((np.minimum(b, g) - r).max(1) > 85) > 0.45:
                continue
            found.remove(previous)
        base = next((a for a in found if a.time == time and a.kind == "tap" and a.width == 16), None)
        if base is None:
            base = Marker(time, 0, 16, "tap", 0.9)
            found.append(base)
        base.air = ""
        base.air_confidence = 0.0
        found.append(m)


def _flick_faces(strip, markers):
    # The row detector can suppress a neighbour when several short
    # flicks arrive a few pixels apart, but their grey faces stay separate.
    known = [m for m in markers if m.kind == "flick" and not m.exterior and not m.timeline]
    if len(known) < 2:
        return
    ys = np.unique([round(m.time * HZ) for m in known])
    groups = np.split(ys, np.flatnonzero(np.diff(ys) > HZ * 0.21) + 1)
    for group in groups:
        if len(group) < 2:
            continue
        lo = max(0, group[0] - 57)
        hi = min(len(strip), group[-1] + 58)
        b, g, r = cv2.split(strip[lo:hi])
        mask = ((np.minimum(g, b) > 100) & (r > 45) & (r < 200)).astype("u1")
        boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
        for x, y, width, h, n in boxes.tolist():
            if not (24 <= width <= 256 and 5 <= h <= 12 and n >= 0.60 * width * h):
                continue
            lane = round(x / COL)
            w = round(width / COL)
            time = (lo + y + h * 0.5) / HZ
            if w < 2 or abs(x - lane * COL) > 3 or abs(x + width - (lane + w) * COL) > 3 or lane + w > 16:
                continue
            if np.min(abs(group - (lo + y + h * 0.5))) > 46:
                continue
            if any(
                abs(m.time - time) < 0.023 and m.lane < lane + w and lane < m.lane + m.width
                for m in markers
            ):
                continue
            # A cyan center with neutral rims, distinct from a SLIDE lip.
            rgb = strip[lo + y + 1 : lo + y + h - 1, x : x + width].astype("f").mean(0)
            center = rgb[width // 3 : 2 * width // 3]
            side = rgb[[2, 3, -4, -3]]
            if np.mean(np.minimum(center[:, 0], center[:, 1]) - center[:, 2]) < 62:
                continue
            if np.mean(np.ptp(side, axis=1)) > 33 or np.mean(abs(center[:, 0] - center[:, 1])) > 27:
                continue
            markers.append(Marker(float(time), lane, w, "flick", 0.72))
    markers.sort(key=lambda m: (m.time, m.lane))


def detect(strip, seconds, air_strip=None):
    scale = seconds / BASE_SECONDS
    score = _edges(strip, scale)
    candidates = proposals(strip, scale, score)
    if candidates is None:
        return []
    y, x, widths, left, right = candidates
    prob = predict("caps", cap_crop(strip, y, x, widths, scale))
    found = _markers(strip, y, x, widths, prob, left, right, scale)
    _bright_caps(strip, scale, found)
    _under_short(strip, found)
    rows = cap_rows(score, scale)
    _alternating_chords(strip, found, rows)
    _flick_faces(strip, found)
    attach_air(strip, air_strip, found, scale)
    if air_strip is not None:
        _under_rails(strip, air_strip, found, scale, score)
        _covered_arrows(strip, air_strip, found, rows, scale)
    return sorted(found, key=lambda m: (m.time, m.lane))


def covered_down_arrows(strip, high, markers, bars, scale):
    """Look for a separate EX carrying a down arrow underneath an AIR action.

    A long-note head cannot own the arrow. Keep the original long note
    and recover a short parent only with independent directional evidence.
    """
    probes = {}
    for m in markers:
        if (
            m.kind not in ("exslide", "exhold")
            or m.width < 4
            or m.exterior
            or m.timeline
            or m.inferred_duration
            or m.air
            or m.air_curve
        ):
            continue
        if not any(
            abs(q.time - m.time) < 0.018
            and q.confidence > 0.5
            and q.lane < m.lane + m.width
            and q.lane + q.width > m.lane
            for q in bars
        ):
            continue
        if any(
            q.kind in ("tap", "ex", "flick", "h_end", "s_end")
            and abs(q.time - m.time) < 0.013
            and q.lane < m.lane + m.width
            and m.lane < q.lane + q.width
            for q in markers
        ):
            continue
        probes[m.time, m.lane, m.width] = Marker(m.time, m.lane, m.width, "ex", 0.66)
    pending = list(probes.values())
    attach_air(strip, high, pending, scale)
    added = [m for m in pending if m.air in ("DL", "DR") and m.air_confidence > 0.90]
    if added:
        markers.extend(added)
        markers.sort(key=lambda m: (m.time, m.lane))
