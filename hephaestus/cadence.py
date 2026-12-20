"""Use the measured lip cadence and the MISS counter to separate sub-frame chords."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

import av
import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from .counter import sequence
from .edges import Marker, attach_air
from .media import picture, read_frame
from .projection import COL, HZ
from .speed import accelerated
from .steps import stroke


def _missing_starts(f, ms):
    # Back-project the phase of a repeating chord only to a measured dark gap.
    rs = defaultdict(list)
    for m in ms:
        if m.kind == "s_step" and not m.stream:
            rs[m.time].append(m)
    times = sorted(rs)
    for i, u in enumerate(times[:-4]):
        group = rs[u]
        n = len(group)
        if n < 3 or i and times[i - 1] > u - 0.14 and len(rs[times[i - 1]]) >= n:
            continue
        if any(u - 0.4 < m.time < u + 0.01 and m.kind.endswith("slide") for m in ms):
            continue
        seq = times[i : i + 5]
        spans = [tuple(sorted((p.lane, p.width) for p in rs[t])) for t in seq]
        if not (
            spans[0] == spans[2] == spans[4]
            and spans[1] == spans[3]
            and len(spans[1]) == n
            and spans[0] != spans[1]
        ):
            continue
        dt = (seq[-1] - seq[0]) / 4
        if not 0.018 <= dt <= 0.12 or max(abs(np.diff(seq) - dt)) > 0.004:
            continue
        if any(x + w > y for row in spans[:2] for (x, w), (y, q) in pairwise(row)):
            continue
        start = max(0, round((u - 0.4) * HZ))
        val = f[start : round(u * HZ), ::4].max(2).mean(1)
        off = np.where(val < 20)[0]
        if not len(off):
            continue
        initial = (off[-1] + start + 1) / HZ
        gap = round((u - initial) / dt)
        if gap < 1 or gap > 6 or abs(u - gap * dt - initial) > 0.011:
            continue
        yield u, dt, gap, spans[:2]


def restore_starts(strip, markers, views, video):
    """Recover a chord ingress hidden by AIR-CRUSH or a brief speed change.

    The repeating positions only propose starts. The counter and the gold
    lips in a separate camera frame must confirm them before locking the
    lateral order. Shorter branches can finish while others continue.
    """
    if video is None:
        return
    for first, period, count, spans in list(_missing_starts(strip, markers)):
        start = first - period * count
        hits = sequence(views)
        if hits is None:
            return
        before, after = np.interp([start - 0.03, first + period * 3], views.times, hits)
        if after - before < len(spans[0]) * (count + 1):
            continue
        frame = read_frame(video, start - 0.09)
        maps = views.field.map(np.linspace(0.04, 0.155, 96) / views.field.seconds, 256)
        lifted = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
        blue, green, red = np.moveaxis(lifted.astype("i2"), 2, 0)
        columns = [round((x + w * 0.5) * COL) for x, w in spans[count % 2]]
        if np.max(np.min((np.minimum(red, green) - blue)[:, columns], axis=1)) < 88:
            continue
        hidden = [m for m in markers if m.kind == "s_step" and start - 0.012 < m.time < first - 0.012]
        if any(m.stream for m in hidden):
            continue
        tracks = [[] for _ in columns]
        for i in range(count):
            for path, (x, w) in zip(tracks, spans[(count - i) % 2]):
                path.append(Marker(start + i * period, x, w, "s_step" if i else "exslide", 0.7))
        live = tracks[:]
        layers = defaultdict(list)
        for m in markers:
            if first <= m.time <= first + 5 and m.kind in ("s_step", "s_end"):
                layers[m.time].append(m)
        last = first - period
        for t in sorted(layers):
            group = sorted(layers[t], key=lambda m: m.lane)
            if len(group) != len(live) or any(m.stream for m in group):
                break
            if (len(live) > 1 and abs(t - last - period) > 0.007) or t - last > 0.55:
                break
            if any(abs(p[-1].lane - m.lane) > max(4, m.width) for p, m in zip(live, group)):
                break
            for path, m in zip(live, group):
                path.append(m)
            live = [path for path in live if path[-1].kind != "s_end"]
            last = t
            if not live:
                break
        if live:
            continue
        stream = max((m.stream for m in markers), default=0)
        markers[:] = [m for m in markers if m not in hidden]
        for path in tracks:
            stream += 1
            for m in path:
                m.stream = stream
            markers.extend(path[:count])
        markers.sort(key=lambda m: (m.time, m.lane))


def windows(ms, t, m):
    groups = defaultdict(list)
    for p in ms:
        if p.kind in ("slide", "exslide", "s_step", "s_end") and not p.inferred_duration and not p.stream:
            groups[round(p.time * HZ)].append(p)
    times = sorted(groups)
    for i, ya in enumerate(times):
        heads = [v for v in groups[ya] if "slide" in v.kind]
        if not heads:
            continue
        candidates = []
        for j in range(i + 1, len(times)):
            yb = times[j]
            if yb - ya > 1860:
                break
            ends = [v for v in groups[yb] if v.kind == "s_end"]
            if ends and yb - ya > 110:
                left = np.searchsorted(t, ya / HZ - 0.04)
                right = np.searchsorted(t, yb / HZ + 0.045)
                if left >= len(m) or right >= len(m):
                    continue
                hits = m[right] - m[left]
                rate = hits * HZ / (yb - ya + 36)
                if rate > 62 and hits > 17:
                    candidates.append((ya, yb, heads, ends, hits, rate, groups))
            if any("slide" in v.kind and v.confidence > 0.62 for v in groups[yb]):
                break
        if candidates:
            yield max(candidates, key=lambda a: a[4] + a[5] * 0.08)


def trace(f, y0, y1, phase=2):
    p = f[y0 - 8 : y1 + 8].reshape(-1, 16, COL, 3)[:, :, 3:-3].mean(2, dtype="f")
    b, g, r = np.moveaxis(p, 2, 0)
    white = np.minimum(np.minimum(b, g), r)
    blue = np.minimum(b - r, 2 * (b - g))
    a = np.clip((blue - 10) / 90, 0, 1)
    shine = np.clip((np.roll(white, -4, axis=0) - white - 14) / 68, 0, 1)
    lit = np.clip((np.roll(white, -4, axis=0) - 47) / 64, 0, 1)
    strength = a * shine * lit
    return np.roll(strength, phase, 0)[8:-8]


def ridges(strip, a, b):
    profile = trace(strip, a, b)
    response = profile.mean(1)
    tops = find_peaks(response, height=0.15, distance=6)[0]
    if len(tops) < 10:
        return
    steps = np.diff(tops)
    base = np.median(steps)
    if base < 7 or base > 16:
        return
    # Regularity must be measured on the lips, not filled blindly from the HUD.
    periods = np.maximum(1, np.rint(steps / base))
    if np.mean(abs(steps - base * periods) < 3) < 0.84:
        return
    window = np.flatnonzero(response[tops] > max(0.2, np.percentile(response[tops], 75) * 0.42))
    if not len(window):
        return
    tops = tops[window[0] :]
    pos = np.r_[0, np.cumsum(np.rint(np.diff(tops) / base))]
    if len(pos) < 9:
        return
    spacing, offset = np.polyfit(pos, tops, 1)
    if np.max(np.abs(tops - pos * spacing - offset)) > 3.3 or b - a - tops[-1] > spacing * 1.4:
        return
    slots = np.arange(int(pos[-1]) + 1)
    rows = np.rint(slots * spacing + offset).astype(int)
    if min(rows) < 2 or max(rows) >= len(profile):
        return
    strength = maximum_filter1d(profile, 5, axis=0)[rows]
    return rows + a, strength, spacing


def cells(score, width, threshold=0.47):
    mask = score > threshold
    out = []
    for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
        if (b - a) % width:
            return []
        out.extend(range(a, b, width))
    return out


def measures(f, t, m, ms):
    for a, b, heads, ends, num, rate, layers in windows(ms, t, m):
        if len(ends) > 6 or len(heads) > 6 or min(a, len(f) - b) < 10:
            continue
        inside = [q for y, row in layers.items() if a < y < b for q in row]
        if len(inside) < 6:
            continue
        pulse = ridges(f, a, b)
        if not pulse:
            continue
        ys, signal, dt = pulse
        if ys[0] < a + 5 or b - ys[-1] < 0.64 * dt:
            continue
        widths = Counter(v.width for v in inside if v.kind == "s_step")
        if not widths:
            continue
        w = widths.most_common(1)[0][0]
        if not all(v.width == w for v in ends):
            continue
        # Total increments include held-note ticks. Only accept a number of
        # visible streams compatible with this independent estimate.
        value = np.interp([ys[0] / HZ - 0.048, ys[-1] / HZ + 0.03], t, m)
        avg = (value[1] - value[0]) / len(ys)
        n = round(avg / 2) * 2
        if n < 2 or abs(n - avg) > 0.8:
            continue
        yield a, b, heads, ends, ys, signal, w, n


def decode(f, t, m, ms):
    for a, b, heads, ends, ys, signal, w, n in measures(f, t, m, ms):
        end = sorted(q.lane for q in ends)
        raw = np.median(signal[1::2], 0), np.median(signal[2::2], 0)
        if n == 2 and len(end) == 2:
            even, odd = cells(raw[0], w), cells(raw[1], w)
            if not len(even) == len(odd) == 2 or set(even) & set(odd):
                continue
            p = f[a - 3 : a + 2].reshape(5, 16, COL, 3).mean(2)
            yellow = (p[:, :, 1:].min(-1) - p[:, :, 0]).max(0)
            start = cells(yellow, w, 35)
            if start != even:
                continue
            assign = [(a, x) for x in start]
            body = [odd if i % 2 == 0 else even for i in range(len(ys))]
        elif n == 2 * len(end) and len(end) > 1:
            # Each intermediate stream splits alternately into its two adjacent cells.
            if w % 2 or not np.all(np.diff(end) == w):
                continue
            left = [x - w // 2 for x in end]
            right = [x + w // 2 for x in end]
            if left[0] < 0 or right[-1] > 16 - w:
                continue
            if cells(signal[0], w) != end or cells(np.minimum(*raw), w) != [left[0], *right]:
                continue
            if not all(q.lane in end and q.width == w for q in heads):
                continue
            if not np.all(signal[1:, left[0] : right[-1] + w].mean(0) > 0.76):
                continue
            assign = [(a, x) for x in end for _ in range(2)]
            end = [x for y, x in assign]
            body = [end]
            for i in range(1, len(ys)):
                body.append([x for l, r in zip(left, right) for x in ((l, r) if i % 2 else (r, l))])
        elif n == 4 and len(end) == 1:
            center = end[0]
            axis = center + 0.5 * w
            idx = np.arange(min(center, int(16 - (axis + 0.5 * w))) + 1)
            outer = []
            for mask in signal:
                symmetric = np.minimum(mask[idx], mask[(2 * axis - idx - 1).astype(int)])
                visible = idx[symmetric > 0.32]
                if not len(visible):
                    break
                outer.append(int(visible[0]))
            if len(outer) != len(ys):
                continue
            if len(heads) == 1 and heads[0].lane == center and heads[0].width == w:
                assign = [(a, center)] * 4
                # The two inner voices follow the same pulse train even when
                # their seam momentarily disappears behind a moving outer cap.
                if outer[-1] == center:
                    outer = outer[:-1]
                    ys = ys[:-1]
            elif len(heads) == 2 and ys[0] - a > 42:
                # A second chord of heads may arrive after the first pair.
                before = [
                    q
                    for q in ms
                    if "slide" in q.kind
                    and not q.stream
                    and q.width == w
                    and a - 2 * HZ < q.time * HZ < a - 9
                ]
                if len(before) < 2 or abs(before[-1].time - before[-2].time) > 0.01:
                    continue
                candidates = sorted([*before[-2:], *heads], key=lambda m: m.lane)
                cols = [v.lane for v in candidates]
                if cols != cells(signal[0], w) or not np.all(np.diff(cols) == w):
                    continue
                assign = [(round(v.time * HZ), v.lane) for v in candidates]
                if any(
                    v.kind in ("s_end", "s_step") and min(y for y, x in assign) < round(v.time * HZ) < a
                    for v in ms
                ):
                    continue
            else:
                continue
            inner = [min(center, min(outer[j::2]) + w) for j in (0, 1)]
            body = []
            for j, x in enumerate(outer):
                q = max(x, inner[j % 2])
                body.append([x, q, 2 * center - q, 2 * center - x])
            end *= n
        else:
            continue
        yield a, b, w, assign, ys, body, end


def separate(f, ms, views, video=None, high=None, scale=1.0):
    count = sequence(views)
    if count is None:
        split_carriers(ms)
        return
    recover_stacks(ms, views, video, count)
    accelerated(ms, views, video, count)
    wide_chords(f, ms, views, count, high, scale)
    abrupt_steps(f, ms, views.times, count)
    idx = max((m.stream for m in ms), default=0)
    for a, b, w, origins, rows, body, tails in list(decode(f, views.times, count, ms)):
        earliest = min(y for y, x in origins)
        if any(earliest <= p.time * HZ <= b and p.stream for p in ms):
            continue
        source = {y for y, x in origins}
        start = [p for p in ms if round(p.time * HZ) in source and p.kind in ("slide", "exslide")]
        if not start:
            continue
        finish = {m.lane: m for m in ms if m.kind == "s_end" and round(m.time * HZ) == b and m.width == w}
        if any(x not in finish for x in tails):
            continue
        drop = {
            id(m)
            for m in ms
            if a <= round(m.time * HZ) <= b and m.kind in ("s_step", "s_end", "slide", "exslide")
        }
        drop.update(map(id, start))
        ms[:] = [m for m in ms if id(m) not in drop]
        overlays = {(round(m.time * HZ), m.lane, m.width) for m in ms if m.kind == "ex"}
        claimed = set()
        for (y, x), cols, z in zip(origins, zip(*body), tails, strict=True):
            idx += 1
            # A single broad EX may cover disjoint starts. Preserve a single
            # short carrier per measured span when separating the voices.
            if (y, x, w) not in overlays and any(
                m.kind == "exslide"
                and round(m.time * HZ) == y
                and m.lane <= x
                and x + w <= m.lane + m.width
                for m in start
            ):
                ms.append(Marker(y / HZ, x, w, "ex", 0.82))
                overlays.add((y, x, w))
            ms.append(Marker(y / HZ, x, w, "slide", 0.80, stream=idx))
            ms.extend(
                Marker(float(t / HZ), int(l), w, "s_step", 0.82, stream=idx)
                for t, l in zip(rows, cols, strict=True)
            )
            end = replace(finish[z], stream=idx)
            if z in claimed:
                end = replace(end, air="", air_confidence=0.0, air_height=None, stem_confidence=0.0)
            claimed.add(z)
            ms.append(end)
    ms.sort(key=lambda p: (p.time, p.lane))

    split_carriers(ms)
    _flick_jumps(f, high, ms, views.times, count, scale)


def split_carriers(ms):
    """Older recordings use an independent EX over an ordinary long note.
    Decide only with repeated, unambiguous examples from BOTH long families.
    """
    cells = {(m.time, m.lane, m.width) for m in ms if m.kind == "ex"}
    explicit = Counter()
    native = Counter()
    for m in ms:
        key = (m.time, m.lane, m.width)
        if m.kind in ("slide", "hold") and key in cells:
            explicit[m.kind] += 1
        elif m.kind in ("exslide", "exhold") and key not in cells and m.confidence > 0.8:
            native[m.kind] += 1
    if (
        min(explicit["slide"], explicit["hold"]) < 2
        or explicit["hold"] < native["exhold"]
        or 3 * explicit["slide"] <= native["exslide"]
    ):
        return
    for m in ms.copy():
        if m.kind != "exslide" or m.stream:
            continue
        m.kind = "slide"
        key = m.time, m.lane, m.width
        if key not in cells:
            ms.append(Marker(*key, "ex", m.confidence))
            cells.add(key)
    ms.sort(key=lambda p: (p.time, p.lane))


def _stacked_intervals(ms, t, m):
    for ya, yb, heads, ends, hits, rate, layers in windows(ms, t, m):
        if hits < 60 or len(heads) != 2 or len(ends) < 2 or len(ends) > len(heads) * 5 or yb - ya < 280:
            continue
        if len({v.width for v in heads}) != 1:
            continue
        seen = sum(ya < q < yb for q in layers)
        ix = np.flatnonzero((ya / HZ < t) & (t < yb / HZ))
        if len(ix) < 15:
            continue
        q = t[ix]
        diff = np.rint(np.diff(m[ix], prepend=m[ix[0]])).astype(int)
        mode = Counter(diff[diff > 0]).most_common(1)
        if not mode or mode[0][0] < 4 or mode[0][1] < 8:
            continue
        freq = int(mode[0][0])
        active = np.flatnonzero(diff >= freq)
        if len(active) < 14 or len(active) < seen * 2 or freq % len(heads):
            continue
        if np.mean(diff[active] <= freq + 1) < 0.75:
            continue
        times = q[active]
        dx, base = np.polyfit(np.arange(len(times)), times, 1)
        residue = times - (base + dx * np.arange(len(times)))
        if np.quantile(abs(residue), 0.9) > 0.026 or abs(base - ya / HZ) > 0.105:
            continue
        if freq > 16 or not 0.026 <= dx <= 0.22 or freq % len(ends):
            continue
        if ya / HZ + (len(active) - 1) * dx >= yb / HZ - 0.025:
            continue
        yield ya, yb, heads, ends, freq, len(active) - 1, dx


def _read_pose(image, ys, xs):
    # At a reversal the same cap can be drawn below the judgement line.
    b, g, r = np.moveaxis(image[ys[:, None], xs].astype("f"), 2, 0)
    blue = np.clip((np.minimum(b - r, 1.55 * (b - g)) - 58) / 85, 0, 1) * np.clip((b - 96) / 66, 0, 1)
    row = int(blue.sum(1).argmax())
    cells = (blue[row] > 0.5).reshape(16, 8).mean(1)
    left = np.flatnonzero(cells > 0.45)
    if len(left) < 3 or len(left) != left[-1] - left[0] + 1:
        return None
    energy = blue[max(row - 6, 0) : row + 7].mean(0)
    return (int(left[0]), int(left[-1] + 1)), energy


def _reversing(path, field, start, steps, period):
    """Distinguish the two superimposed width patterns directly in camera space.
    A positive/negative scroll pair can revisit exactly the same two depths
    for many successive judgements. The integrated strip cannot separate them.
    """
    ys = np.arange(round(field.judge_y) - 100, round(field.judge_y) + 25)
    xs = field.cx + (field.base + field.slope * ys[:, None]) * ((np.arange(16 * 8) + 0.5) / 8 - 8)
    xs = np.rint(xs).astype(int).clip(0, 1279)
    observed = defaultdict(list)
    with av.open(str(path)) as src:
        origin = (src.start_time or 0) / av.time_base
        src.seek(round((start + origin) * av.time_base), backward=True)
        for frame in src.decode(video=0):
            phase = (frame.time - origin - start) / period
            if phase < 0:
                continue
            if phase > steps:
                break
            pose = _read_pose(picture(frame), ys, xs)
            if pose is not None:
                bounds, signal = pose
                observed[bounds].append((phase, signal))
    order = sorted(observed, key=lambda k: len(observed[k]), reverse=True)
    if len(order) < 2 or len(observed[order[1]]) < 4:
        return None
    if sum(len(observed[k]) for k in order[:2]) < 0.84 * sum(map(len, observed.values())):
        return None
    poses = {}
    for left, right in order[:2]:
        phases, images = zip(*observed[left, right])
        phase = np.mean(np.cos(np.pi * np.array(phases)))
        if abs(phase) < 0.21:
            return None
        # A narrow notch within the outer lips reveals the second left
        # (or right) edge when two equal-width bars partly overlap.
        signal = np.median(images, 0)
        notch = int(np.argmin(signal[8 * (left + 1) : 8 * (right - 1)])) + 8 * (left + 1)
        seam = 0
        if signal[notch] < 0.38 and min(signal[notch - 5], signal[notch + 5]) > 0.62:
            seam = round(min(notch / 8 - left, right - notch / 8))
        w = right - left - seam
        if w < 1 or w < seam:
            return None
        poses[int(phase < 0)] = [(left, w), (left + seam, w)]
    if len(poses) != 2:
        return None
    return poses


def recover_stacks(ms, views, path, count):
    if path is None:
        return
    for a, b, heads, tails, n, steps, dt in list(_stacked_intervals(ms, views.times, count)):
        if any(m.stream for m in ms if a <= round(m.time * HZ) <= b):
            continue
        poses = _reversing(path, views.field, a / HZ, steps, dt)
        if not poses or not any(a[0] != b[0] for a, b in poses.values()):
            continue
        if any(m.air for m in tails):
            continue
        # The measured cadence must agree with the number of separate
        # starts and visible last caps. Keep ambiguity visible for review.
        idx = max((m.stream for m in ms), default=0)
        drop = {id(m) for m in heads + tails}
        ms[:] = [
            m
            for m in ms
            if id(m) not in drop
            and not (
                m.kind == "s_step"
                and a < round(m.time * HZ) < b
                and m.time <= a / HZ + dt * (steps + 0.3)
            )
        ]
        heads = sorted(heads, key=lambda m: m.lane)
        tails = sorted(tails, key=lambda m: m.lane)
        for j in range(n):
            idx += 1
            rank = j * len(heads) // n
            ms.append(replace(heads[rank], stream=idx))
            for i in range(1, steps + 1):
                x, w = poses[i % 2][rank]
                ms.append(Marker(float(a / HZ + i * dt), x, w, "s_step", 0.78, stream=idx))
            ms.append(replace(tails[j * len(tails) // n], stream=idx))
        ms.sort(key=lambda m: (m.time, m.lane))


def _wide_peaks(f):
    cells = f[:, 3::COL].astype("f")
    for offset in (6, 10, 12):
        cells += f[:, offset::COL]
    cells *= 0.25
    b, g, r = cells.transpose(2, 0, 1)
    q = (
        np.clip((b - 85) / 64, 0, 1)
        * np.clip((b - g - 16) / 72, 0, 1)
        * np.clip((b - r - 34) / 100, 0, 1)
    )
    peaks = find_peaks(q.mean(1), height=0.14, distance=16)[0]
    return peaks, q, cells


def _wide_groups(f, ms, t, m, evidence):
    peaks, q, cells = evidence
    # Start from periods in the actually visible blue faces.
    cuts = np.flatnonzero(np.diff(peaks) > 110) + 1
    for run in np.split(peaks, cuts):
        if len(run) < 8:
            continue
        d = np.diff(run)
        step = np.median(d)
        if step < 20 or step > 65 or (np.minimum(abs(d - step), abs(d - 2 * step)) <= 4).mean() < 0.65:
            continue
        lo, hi = run[0] - 360, run[-1] + 15
        if lo < 10 or hi >= len(f):
            continue
        ix = np.where((t * HZ >= run[0] - 10) & (t * HZ <= hi + 25))[0]
        if len(ix) < 5:
            continue
        diff = np.rint(np.diff(m[ix])).astype(int)
        rate = diff.sum() / len(run)
        hit = Counter(diff[diff > 0]).most_common(1)
        if not hit:
            continue
        n = int(hit[0][0])
        if n < 2 or n > 16 or n % 2 or not 0.70 * n <= rate <= 1.44 * n:
            continue
        # Require a common onset centered on all of the visible merged rows
        bounds = []
        for y in run:
            p = q[y]
            mask = np.flatnonzero(p > 0.25)
            if not len(mask):
                continue
            bounds.append((int(mask[0]), int(mask[-1]) + 1))
        if len(bounds) < 8:
            continue
        axis = round(float(np.median([a + b for a, b in bounds]))) / 2
        widths = np.array([b - a for a, b in bounds])
        if np.mean([abs(a + b - axis * 2) <= 2 for a, b in bounds]) < 0.8 or np.median(widths) < 6:
            continue
        sources = [
            p
            for p in ms
            if p.kind in ("ex", "slide", "exslide")
            and lo <= round(p.time * HZ) < run[0] - 3
            and abs(p.lane + p.width / 2 - axis) <= 1
            and p.width >= 6
            and p.width <= np.median(widths) + 0.5
            and 2 * p.width >= max(widths)
        ]
        if not sources:
            continue
        head = max(sources, key=lambda p: p.time)
        w = head.width
        axis = head.lane + w / 2
        if np.mean((widths >= w - 0.5) & (widths <= 2 * w + 0.5)) < 0.75:
            continue
        prior = peaks[(peaks > round(head.time * HZ) + 18) & (peaks < run[0] - 12)]
        if len(prior) == 1 and q[prior[0]].mean() > 0.34:
            run = np.r_[prior, run]
        yield run, head, axis, w, n, q, cells


def _mirrored_bodies(f, ms, t, m, evidence):
    for run, head, axis, w, n, q, cells in _wide_groups(f, ms, t, m, evidence):
        ya = round(head.time * HZ)
        if len(run) < 8 or run[0] - ya > 180 or head.stream:
            continue
        bounds = []
        for y in run:
            c = cells[y - 1 : y + 6]
            white = c.min(2).max(0)
            blue = c[:, :, 0].max(0)
            mask = (q[y - 1 : y + 6].max(0) > 0.2) | ((white > 90) & (blue > 110))
            hit = np.where(mask)[0]
            if not len(hit):
                break
            x = int(min(hit[0], 2 * axis - 1 - hit[-1]))
            if x < max(0, 2 * axis - 16) or x > axis - w / 2:
                break
            bounds.append([x, int(2 * axis - x - w)])
        if len(bounds) != len(run) or len(set(map(tuple, bounds))) < 2:
            continue
        # Detect a continuation after the last rapid cap.
        ys = run + 2
        following = [
            v
            for v in ms
            if v.kind == "s_end"
            and (v.lane, v.width) == (head.lane, head.width)
            and ys[-1] + 14 < v.time * HZ < ys[-1] + 4 * HZ
        ]
        after = cells[ys[-1] + 10 : ys[-1] + 55]
        ribbon = np.mean((after[:, :, 0] - after[:, :, 2]).max(1) > 74)
        if ribbon > 0.55:
            if not following:
                continue
            end = round(min(v.time for v in following) * HZ)
            band = cells[ys[-1] + 8 : end - 8]
            if np.mean((band[:, :, 0] - band[:, :, 2]).max(1) > 65) < 0.56:
                continue
            tail = [head.lane] * 2
        else:
            end = ys[-1]
            ys = ys[:-1]
            tail = bounds.pop()
        yield ya, head, n, ys, bounds, int(end), tail


def wide_chords(f, ms, views, count, high=None, scale=1.0):
    """A pair of wide caps may briefly merge, or each may represent more
    than one judgement. The HUD increments must agree with the measured
    cycle length. Never add a step without a visible lip.
    """
    if not any(v.width >= 6 and v.kind in ("slide", "exslide", "ex") for v in ms):
        return
    evidence = _wide_peaks(f)
    _resolve_widths(f, high, scale, ms, views, count, evidence)
    idx = max((m.stream for m in ms), default=0)
    for ya, head, voices, ys, layout, stop, tail in list(
        _mirrored_bodies(f, ms, views.times, count, evidence)
    ):
        if any(m.stream and ya - 12 <= m.time * HZ <= stop for m in ms):
            continue
        if any(m.air and m.kind == "s_end" and abs(m.time * HZ - stop) < 12 for m in ms):
            continue
        w = head.width
        # At a merge, keep the two incoming orders unless the cyan strokes
        # actually cross. Pairwise evidence is shared by coincident streams.
        a, b = head, head
        arms = [[], []]
        for y, cols in zip([*ys, stop], [*layout, tail], strict=True):
            kind = "s_end" if y == stop else "s_step"
            p, q = [Marker(float(y / HZ), x, w, kind, 0.80) for x in cols]
            if (
                p.lane != q.lane
                and a.lane != b.lane
                and stroke(f, a, q) + stroke(f, b, p) > stroke(f, a, p) + stroke(f, b, q) + 0.1
            ):
                p, q = q, p
            arms[0].append(p)
            arms[1].append(q)
            a, b = p, q
        ms[:] = [
            m
            for m in ms
            if not (
                m.kind in ("slide", "exslide", "s_step", "s_end")
                and (ya - 12 <= round(m.time * HZ) <= ys[-1] + 6 or abs(m.time * HZ - stop) < 10)
            )
        ]
        if head.kind == "exslide" and not any(
            m.kind == "ex" and abs(m.time - head.time) < 0.018 and m.lane == head.lane and m.width == w
            for m in ms
        ):
            ms.append(Marker(head.time, head.lane, w, "ex", head.confidence))
        for arm in arms:
            for _ in range(voices // 2):
                idx += 1
                ms.append(Marker(head.time, head.lane, w, "slide", 0.8, stream=idx))
                ms.extend(replace(m, stream=idx) for m in arm)
        ms.sort(key=lambda m: (m.time, m.lane))


def _vertical_cells(f, a, b, w):
    rows = np.linspace(a + 8, b - 8, 13).round().astype(int)
    data = f[rows].reshape(len(rows), 16, COL, 3)[:, :, 4:-4].mean(2)
    blue, green, red = np.moveaxis(data, 2, 0)
    fill = np.minimum((blue - red).mean(0) / 52, (green - red).mean(0) / 36)
    hit = cells(fill, w, 0.9)
    if not hit or len(hit) > 2:
        return []
    if np.mean((np.minimum(blue, green) - red).max(1) > 45) < 0.48:
        return []
    return hit * 2 if len(hit) == 1 else hit


def _abrupt_sections(strip, ms, times, count):
    by = defaultdict(list)
    for m in ms:
        if (
            not m.stream
            and not m.inferred_duration
            and m.kind in ("slide", "exslide", "s_step", "s_end", "flick")
        ):
            by[round(m.time * HZ)].append(m)
    ts = sorted(by)
    for i, a in enumerate(ts):
        roots = [v for v in by[a] if "slide" in v.kind]
        if len(roots) != 2 or roots[0].width != roots[1].width or a < 15:
            continue
        w = roots[0].width
        for j in range(i + 4, min(len(ts), i + 18)):
            b = ts[j]
            if b >= len(strip) - 18 or b - a > 2.0 * HZ:
                break
            tails = [v for v in by[b] if v.kind == "s_end" and v.width == w]
            if len(tails) != 2:
                continue
            inside = [v for u in ts[i + 1 : j] for v in by[u]]
            if not any(v.kind == "flick" for v in inside) or any(
                v.air and v.kind == "s_end" for v in inside
            ):
                continue
            bounds = ts[i : j + 1]
            gaps = np.diff(bounds)
            if gaps.min() < 33 or gaps.max() > gaps.min() + 10:
                continue
            tape = [_vertical_cells(strip, u, y, w) for u, y in pairwise(bounds)]
            if (
                not all(tape)
                or tape[0] != sorted(m.lane for m in roots)
                or tape[-1] != sorted(m.lane for m in tails)
            ):
                continue
            if not all(abs(x1 - x0) > 1 for first, nxt in pairwise(tape) for x0, x1 in zip(first, nxt)):
                continue
            increments = np.diff(np.interp((np.array(bounds) + 18) / HZ, times, count))
            if np.median(increments) < 3:
                continue
            yield roots, tails, inside, bounds, tape
            break


def abrupt_steps(f, ms, times, count):
    # A blue ribbon can jump directly to a distant column under a FLICK.
    # Keep the incoming and outgoing bevels on each side of the jump.
    idx = max((m.stream for m in ms), default=0)
    for heads, tails, between, rows, layout in _abrupt_sections(f, ms, times, count):
        if any(m.stream for m in heads + tails + between):
            continue
        remove = {id(m) for m in between if m.kind != "flick"}
        ms[:] = [m for m in ms if id(m) not in remove]
        for rank, (head, tail) in enumerate(
            zip(sorted(heads, key=lambda m: m.lane), sorted(tails, key=lambda m: m.lane))
        ):
            idx += 1
            head.stream = tail.stream = idx
            for i, t in enumerate(rows[1:-1]):
                ms.append(Marker((t - 2) / HZ, layout[i][rank], head.width, "s_step", 0.74, stream=idx))
                ms.append(
                    Marker((t + 1) / HZ, layout[i + 1][rank], head.width, "s_step", 0.74, stream=idx)
                )
    ms.sort(key=lambda m: (m.time, m.lane))


def _flick_sections(ms):
    layers = defaultdict(list)
    for m in ms:
        if not m.inferred_duration:
            layers[round(m.time * HZ)].append(m)
    ts = sorted(layers)
    for i, a in enumerate(ts):
        heads = [m for m in layers[a] if "slide" in m.kind]
        if len(heads) != 1 or heads[0].stream:
            continue
        root = heads[0]
        for j in range(i + 5, min(len(ts), i + 14)):
            t = ts[j]
            if t - a > 2.4 * HZ:
                break
            ends = [
                m for m in layers[t] if m.kind == "s_end" and (m.lane, m.width) == (root.lane, root.width)
            ]
            if len(ends) != 1:
                continue
            rows = ts[i : j + 1]
            dx = np.diff(rows)
            if dx.min() < 0.11 * HZ or dx.max() > dx.min() * 2.5:
                continue
            if any(p.stream for u in rows[1:-1] for p in layers[u]):
                continue
            markers = [next((p for p in layers[t] if p.kind == "flick"), None) for t in rows[1:-1]]
            if sum(a is not None for a in markers) < 0.7 * len(markers):
                continue
            yield root, ends[0], rows, markers, layers
            break


def _arrive(f, t, w):
    a = f[t - 12 : t - 4].astype("f")
    b, _g, r = a.transpose(2, 0, 1)
    mag = (b - r).mean(0)
    scores = np.convolve(mag, np.ones(COL * w) / (COL * w), mode="valid")[::16]
    pos = int(scores.argmax())
    return pos, round(float(scores[pos]))


def _depart(f, t, w):
    a = f[t + 10 : t + 30].astype("f")
    b, _g, r = a.transpose(2, 0, 1)
    mag = (b - 0.3 * r) * np.clip((b - r + 60) / 56, 0, 1)
    bands = mag.mean(0)
    score = np.convolve(bands, np.ones(COL * w) / (COL * w), mode="valid")[::16]
    return int(score.argmax()), round(float(score.max()))


def _flick_jumps(f, h, ms, times, m, scale):
    # A momentary switch under a FLICK can contain two real SLIDE judgements.
    # Require a continuous ribbon on both sides, independently visible extra
    # end caps and a matching number of hits in the counter sequence.
    idx = max((m.stream for m in ms), default=0)
    for root, end, rows, over, ls in _flick_sections(ms):
        if not any(m is root for m in ms) or rows[-1] + 32 >= len(f) or rows[0] < 12:
            continue
        w = root.width
        points = []
        stops = []
        heights = []
        for y, shield in zip(rows[1:-1], over):
            x, weight = _arrive(f, y, w)
            z, light = _depart(f, y, w)
            if weight < 45 or light < 45:
                break
            if shield:
                # The FLICK covers the centers of both caps. Its far edge
                # constrains the initial column of the new stroke.
                left, right = shield.lane - w * 0.5, shield.lane + shield.width - w * 0.5
                choice = round(right if x < z else left)
                if abs(choice - z) > 2.2 or not 0 <= choice <= 16 - w:
                    break
                z = choice
            else:
                # Estimate the point under an undetected lip from the initial slope.
                nxt = f[y + 10 : y + 26].reshape(16, 16, COL, 3)[:, :, 3:-3].mean(2)
                co = np.maximum(0, nxt[:, :, 0] - 0.4 * nxt[:, :, 2])
                u = np.arange(16) + 0.5
                co[:, abs(u - z - w * 0.5) > w] = 0
                center = (co @ u) / np.maximum(1.0, co.sum(1))
                z = int(np.clip(round(np.polyfit(np.arange(10, 26), center, 1)[1] - w * 0.5), 0, 16 - w))
            if abs(x - z) < w * 0.75:
                break
            inc = np.diff(np.interp([y - 24, y + 39], times * HZ, m))[0]
            heights.append(inc)
            frame = f[y - 5 : y + 7].reshape(12, 16, COL, 3)[:, :, 3:-3].mean(2)
            b, g, r = frame.transpose(2, 0, 1)
            green = (g - np.maximum(b, r)).max(0)
            for x2 in cells(green, w, 55):
                if abs(x2 - x) < w / 2 or any(
                    m.lane == x2 and m.width == w and m.kind != "s_end" for m in ls[y]
                ):
                    continue
                stops.append(Marker(y / HZ, x2, w, "s_end", 0.82))
            points.append((y, x, z))
        if len(points) != len(over) or len(stops) == 0:
            continue
        if np.median(heights) < (len(stops) + 1) * 1.60:
            continue
        attach_air(f, h, stops, scale)
        drop = {
            id(q) for y in rows[1:-1] for q in ls[y] if q.kind in ("s_step", "s_end", "slide", "exslide")
        }
        drop.update((id(root), id(end)))
        ms[:] = [m for m in ms if id(m) not in drop]
        for tail in [*stops, end]:
            idx += 1
            ms.append(replace(root, stream=idx))
            for y, x, z in points:
                ms.append(Marker((y - 2) / HZ, x, w, "s_step", 0.82, stream=idx))
                if y / HZ == tail.time:
                    break
                ms.append(Marker(y / HZ, z, w, "s_step", 0.82, stream=idx))
            tail.stream = idx
            ms.append(tail)
        ms.sort(key=lambda m: (m.time, m.lane))


def _variable_pairs(f, ms, t, m, evidence):
    # Candidate is a broad root leading to a dense sequence of shared
    # and split faces. Their support can alternate from full to narrow.
    bands = [q for q in ms if "slide" in q.kind and q.width >= 6 and not q.stream]
    if not bands or sum(q.kind == "s_step" for q in ms) < 18:
        return
    peaks, blue, pixels = evidence
    for run in np.split(peaks, np.flatnonzero(np.diff(peaks) > 110) + 1):
        if len(run) < 16:
            continue
        periods = np.diff(run)
        dt = np.median(periods)
        if dt < 13 or dt > 52 or np.mean(abs(periods - dt) < 4) < 0.77:
            continue
        current = [q for q in bands if 0 < run[0] - q.time * HZ < dt * 4.5]
        if len(current) != 1:
            continue
        head = current[0]
        y = round(head.time * HZ)
        axis = head.lane + head.width * 0.5
        if axis != round(axis):
            continue
        # Fit a single cadence, including occasional missing or obscured faces.
        steps = np.rint((run - y + 2) / dt)
        if min(steps) < 1:
            continue
        for _ in range(3):
            stride = ((run - y + 2) @ steps) / (steps @ steps)
            steps = np.rint((run - y + 2) / stride)
        bias = np.percentile(abs(run + 2 - y - steps * stride), 90)
        if (
            bias > 4
            or np.min(steps) < 1
            or np.ptp(steps) > len(run) * 1.30
            or len(set(steps)) < 0.90 * len(run)
        ):
            continue
        stop = round(y + (steps[-1] + 1) * stride)
        if stop + 25 >= len(f):
            continue
        ids = np.where((t * HZ >= y + 10) & (t * HZ <= stop + 20))[0]
        if len(ids) < 8:
            continue
        jump = np.diff(m[ids])
        hits = Counter(jump[jump > 0].round().astype(int)).most_common(1)
        if (
            not hits
            or hits[0][0] != 2
            or hits[0][1] < len(run) * 0.45
            or not 1.6 < jump.sum() / steps[-1] < 2.6
        ):
            continue
        sub = [
            p
            for p in ms
            if y + 5 < p.time * HZ < stop - 6 and p.kind in ("s_step", "s_end") and not p.stream
        ]
        if len(sub) < 0.85 * len(run):
            continue
        if any(p.stream for p in ms if y <= p.time * HZ <= stop):
            continue
        if any(
            p.kind == "s_end"
            and p.air
            and not any(
                key.kind in ("ex", "tap")
                and key.lane <= p.lane
                and key.lane + key.width >= p.lane + p.width
                and abs(key.time - p.time) < 0.055
                for key in ms
            )
            for p in sub
        ):
            continue
        mode = (
            Counter(p.width for p in sub if p.kind == "s_step").most_common(1)[0][0]
            if any(p.kind == "s_step" for p in sub)
            else 0
        )
        if not mode:
            continue
        bodies = []
        single = 0
        double = 0
        for i in range(1, int(steps[-1]) + 1):
            now = round(y + i * stride)
            arms = [p for p in sub if abs(p.time * HZ - now) < 6]
            pairs = [
                (a, b)
                for a in arms
                for b in arms
                if a.lane < b.lane and a.width == b.width and a.lane + b.lane + a.width == 2 * axis
            ]
            if pairs:
                a, b = max(pairs, key=lambda s: s[0].confidence + s[1].confidence)
                double += 1
                if (
                    a.width > mode * 1.5
                    and any(p.width == mode and p.lane == axis - mode for p in arms)
                    and b.lane + b.width - a.lane == 2 * mode
                ):
                    bodies.append((now, ((int(axis - mode), mode), (int(axis), mode))))
                    continue
                bodies.append((now, ((a.lane, a.width), (b.lane, b.width))))
                continue
            lone = [p for p in arms if p.lane + 0.5 * p.width == axis]
            if lone:
                a = max(lone, key=lambda q: q.confidence)
                single += 1
                bodies.append((now, ((a.lane, a.width),) * 2))
                continue
            bodies.append((now, None))
        if min(single, double) < len(bodies) * 0.15:
            continue
        seen = [v for v in bodies if v[1] is not None]
        if len(seen) < 0.8 * len(bodies):
            continue
        # A following bright chord can cover the final cap. Verify a
        # synchronous lip and an end to the rapid blue bevels there.
        rect = pixels[stop - 9 : stop + 8, head.lane : head.lane + head.width]
        if rect.min(2).mean(1).max() < 90 or np.mean(blue[stop + 9 : stop + 24]) > 0.13:
            continue
        yield head, seen, stop


def _resolve_widths(f, h, scale, ms, views, count, evidence):
    # In a width-changing SLIDE, one unbroken bar may represent two
    # identical steps. Fit the time grid, then read each visible width.
    for head, body, stop in _variable_pairs(f, ms, views.times, count, evidence):
        start = round(head.time * HZ)
        for key in ms:
            if key.kind not in ("ex", "tap") or key.air or not start < key.time * HZ < stop:
                continue
            cues = [
                p
                for p in ms
                if p.kind == "s_end"
                and p.air
                and abs(key.time - p.time) < 0.055
                and key.lane <= p.lane
                and key.lane + key.width >= p.lane + p.width
            ]
            if len(cues) > 1 and any(p.air in ("H", "S") for p in cues):
                key.air = "S"
                key.air_confidence = 0.62
        ms[:] = [
            p
            for p in ms
            if p is not head
            and not (start < round(p.time * HZ) <= stop + 5 and p.kind in ("s_step", "s_end"))
        ]
        final = Marker(stop / HZ, head.lane, head.width, "s_end", 0.72)
        attach_air(f, h, [final], scale)
        idx = max((p.stream for p in ms), default=0) + 1
        ms.extend((replace(head, stream=idx), replace(head, stream=idx + 1)))
        left = right = head
        for y, (one, two) in body:
            lo = Marker(y / HZ, *one, "s_step", 0.82)
            hi = Marker(y / HZ, *two, "s_step", 0.82)
            if (
                one != two
                and left.lane != right.lane
                and stroke(f, left, hi) + stroke(f, right, lo)
                > stroke(f, left, lo) + stroke(f, right, hi) + 0.12
            ):
                lo, hi = hi, lo
            lo.stream, hi.stream = idx, idx + 1
            ms.extend((lo, hi))
            left, right = lo, hi
        ms.extend(
            (replace(final, stream=idx), replace(final, stream=idx + 1, air="", air_confidence=0.0))
        )
        ms.sort(key=lambda p: (p.time, p.lane))
