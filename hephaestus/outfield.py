"""Follow keys outside the sixteen playable columns in the original camera."""

import itertools
from collections import defaultdict
from dataclasses import replace

import av
import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from . import (
    air,
    bundles,
    contours,
    counter,
    edges,
    fans,
    interlaced,
    sheets,
    shoulders,
    vision,
)
from .air import Action
from .airview import PREVIEW_HZ, PREVIEW_WIDTH
from .edges import Marker
from .media import picture
from .paths import PathNote, _center
from .projection import COL, HZ

PAD = 16
COLUMNS = 48
PROBE_RATE = HZ // 2
PROBES = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.5, 9.5, 12.5])


def _map(field, q, centers, high=True):
    horizon = field.base / field.slope
    y = (field.judge_y + horizon) / (1 + q) - horizon
    x = field.cx + (field.base + y * field.slope)[:, None] * (centers - 8)
    if high:
        # The visible green shaft and the pink cap are not at the same
        # camera depth. A phase shift alone distorts fast lateral motion.
        depth = field.judge_y + horizon
        rail_y = (depth - 200.46) / (0.96 + 0.988765 * q) - horizon + 0.145
        pitch = field.slope * depth / (0.965677 + 0.994302 * q)
        rail_x = field.cx - 0.012 + pitch[:, None] * (centers - 8)
        y = np.column_stack((y, 0.75 * (y + horizon) - horizon - 8, rail_y))
        y = np.repeat(y, len(centers), axis=1)
        x = np.hstack((x, x, rail_x))
    else:
        y = np.broadcast_to(y[:, None], x.shape)
    # Neither the character panel nor its avatar is a sample of the track.
    good = (x > 5) & (x < 1275) & (y > 120) & (y < 660)
    good &= ~((x < 310) & (y < 337)) & ~((x < 395) & (y < 239)) & ~((x < 180) & (y > 428))
    x[~good] = -2
    return (*cv2.convertMaps(x.astype("f"), y.astype("f"), cv2.CV_16SC2), good)


class Probe:
    """Look for a key's aligned bright bevel on both shoulders during the normal scan."""

    def __init__(self, field, duration):
        self.field = field
        self.last = -1
        self.grid = {}
        self.length = int(np.ceil((duration + 0.1) * PROBE_RATE))
        self.count = np.zeros((self.length, 2 * len(PROBES)), "uint16")
        self.pixels = np.zeros((*self.count.shape, 3), "f")

    def add(self, t, img):
        if t < 0 or t - self.last < 0.0295:
            return
        self.last = t
        tick = round(t * PROBE_RATE)
        offset = round(self.field.seconds * PROBE_RATE * 0.18)
        part = tick + offset
        if part >= self.length:
            return
        phase = round((tick - t * PROBE_RATE) * 8)
        if phase not in self.grid:
            scale = self.field.seconds * PROBE_RATE
            q = (np.arange(offset, round(2.5 * scale)) + phase / 8) / scale
            self.grid[phase] = _map(self.field, q, np.r_[-PROBES, 16 + PROBES], high=False)
        x, y, valid = self.grid[phase]
        n = min(len(x), self.length - part)
        cv2.accumulate(cv2.remap(img, x[:n], y[:n], cv2.INTER_LINEAR), self.pixels[part : part + n])
        self.count[part : part + n] += valid[:n]

    def windows(self):
        avg = self.pixels / np.maximum(self.count, 1)[:, :, None]
        return regions(avg.astype("u1"), self.field.seconds)


def regions(samples, seconds):
    # A colored lip followed by a white bevel at three or more positions.
    # A single point often coincides with the painted lane border.
    white = samples.min(2).astype("i2")
    chroma = samples.max(2) - white
    delta = max(1, round(2 * seconds / 0.19315))
    steps = (white[delta:] - white[:-delta] > 95) & (white[delta:] > 120) & (chroma[:-delta] > 85)
    spread = cv2.dilate(steps.astype("u1"), np.ones((3, 1), "u1"))
    hits = np.flatnonzero(spread.sum(1) >= 3) / PROBE_RATE
    # The first partial window lacks a stable frame count.
    hits = hits[hits > 2.5 * seconds]
    if not len(hits):
        return []
    windows = []
    for events in np.split(hits, np.flatnonzero(np.diff(hits) > 6) + 1):
        start = max(0, int(np.floor(events[0])) - 4)
        stop = min(int(np.ceil(len(samples) / PROBE_RATE)), int(np.ceil(events[-1])) + 12)
        if windows and start <= windows[-1][1]:
            start = windows.pop()[0]
        windows.append((start, stop))
    return windows


def unfold(path, source, field, start, stop):
    """Average only visible samples. Far rails enter the camera before near ones."""
    first = round(start * HZ)
    size = min(round(source.duration * HZ), round(stop * HZ)) - first
    pitch = field.seconds * HZ
    near = max(1, int(0.045 * pitch) + 1)
    rail_near = max(1, round(0.0345 * pitch))
    rail_far = round(2.05 * pitch)
    dt = np.arange(min(near, rail_near), round(2.6 * pitch) + 1)
    centers = (np.arange(COLUMNS * COL) + 0.5) / COL - PAD
    grids = {}
    pos = 0
    tail = np.zeros((len(dt), COLUMNS * COL * 3, 3), "f")
    norm = np.zeros(tail.shape[:2], "f")
    result = np.zeros((size, *tail.shape[1:]), "u1")

    def flush(n):
        result[pos : pos + n] = np.rint(tail[:n] / np.maximum(norm[:n], 1e-5)[:, :, None])
        for buf in (tail, norm):
            buf[:-n] = buf[n:]
            buf[-n:] = 0

    with av.open(str(path)) as container:
        container.streams.video[0].cctx.thread_count = 3
        seek = max(0, start - dt[-1] / HZ - 0.1)
        if seek > 0:
            container.seek(round((seek + source.origin) * av.time_base))
        for frame in container.decode(video=0):
            t = frame.time - source.origin
            instant = round(t * HZ)
            tick = instant - first + int(dt[0])
            if tick + len(dt) <= pos:
                continue
            if tick >= size:
                break
            if tick > pos:
                flush(min(tick - pos, len(dt)))
                pos = tick
            phase = round((instant - t * HZ) * 8)
            if phase not in grids:
                q = (dt + phase / 8) / pitch
                x, y, valid = _map(field, q, centers)
                weight = np.clip((2.5 - q) / 1.6, 0.22, 1.0).astype("f")[:, None] * valid
                # Thin green lines at the far end are narrower than the codec's
                # chroma cells. Favor nearby frames on this plane alone.
                weight[dt < near] = 0
                light = np.clip((1.95 - q) / 1.5, 0.11, 1.0).astype("f")
                light[(dt < rail_near) | (dt >= rail_far)] = 0
                weight[:, -len(centers) :] = light[:, None] * valid[:, -len(centers) :]
                grids[phase] = x, y, cv2.merge([weight] * 3), weight
            x, y, weights, weight = grids[phase]
            skip = pos - tick
            data = cv2.remap(picture(frame), x[skip:], y[skip:], cv2.INTER_LINEAR)
            cv2.accumulateProduct(data.astype("f"), weights[skip:], tail[: len(data)])
            norm[: len(data)] += weight[skip:]
    flush(min(size - pos, len(dt)))
    return np.hsplit(result, 3)


def outside(m):
    return m.lane < 0 or m.lane + m.width > 16


def partition(markers):
    """Keep the expanded coordinates out of the compact sixteen-lane image index."""
    streams = {m.stream for m in markers if m.stream and (m.exterior or outside(m))}
    outer, local = [], []
    for m in markers:
        (outer if m.exterior or outside(m) or m.stream in streams else local).append(m)
    return outer, local


def rebuild(markers, paths, orphan):
    """Restore measured side tracks, respecting edits to every judged cap."""
    groups = defaultdict(list)
    for m in markers:
        if m.stream:
            groups[m.stream].append(m)
        elif m.kind in ("tap", "ex", "flick", "damage"):
            groups[id(m)].append(m)
        else:
            orphan.append(m)
    for group in groups.values():
        group.sort(key=lambda p: p.time)
        a, b = group[0], group[-1]
        points = []
        if a.kind.endswith("slide"):
            if b.kind != "s_end" or any(m.kind != "s_step" for m in group[1:-1]):
                orphan.extend(group)
                continue
            points = [
                Marker(a.time + dt, x, width, "control", 0)
                for dt, x, width in a.recovered_controls or ()
                if a.time < a.time + dt < b.time
            ]
        elif a.kind.endswith("hold"):
            if len(group) != 2 or b.kind != "h_end" or (a.lane, a.width) != (b.lane, b.width):
                orphan.extend(group)
                continue
        elif len(group) != 1 or a.kind not in ("tap", "ex", "flick", "damage"):
            orphan.extend(group)
            continue
        if any(q.time <= p.time for p, q in itertools.pairwise(group)):
            orphan.extend(group)
            continue
        points.extend(group[1:])
        points.sort(key=lambda q: q.time)
        note = PathNote(a, a.kind, points)
        if b.air in ("S", "H") and b.air_curve:
            note.air_height = 80 if b.air_height is None else b.air_height
            note.air_path = [Action(b.time + dt, x, wd, ctrl, z) for dt, x, wd, z, ctrl in b.air_curve]
        paths.append(note)
    paths.sort(key=lambda p: (p.head.time, p.head.lane))


def caps(ground, sky, scale):
    """Apply the same mirrored edge and cap classifiers to both sides."""
    result = []
    step = 5 * HZ
    for start in range(0, len(ground), step):
        lo = max(0, start - 80)
        batch = ground[lo : start + step + 80]
        if len(batch) < 50:
            continue
        candidates = edges.proposals(batch, scale)
        if candidates is None:
            continue
        y, x, widths, left, right = candidates
        y = y + lo
        keep = (start <= y) & (y < start + step) & ((x < PAD) | (x + widths > PAD + 16))
        if not keep.any():
            continue
        y, x, widths = y[keep], x[keep], widths[keep]
        scores = vision.predict("caps", vision.cap_crop(ground, y, x, widths, scale))
        confidence = np.sqrt(left[keep] * right[keep])
        limits = np.array([0.52, 0.52, 0.61, 0.39, 0.39, 0.28, 0.25, 0.25, 0.57, 0.09, 0.40])
        for i in np.flatnonzero(np.any(scores[:, :-1] > limits, axis=1)):
            j = int(scores[i, :-1].argmax())
            prob = float(scores[i, j])
            if prob <= limits[j] or (prob < 0.22 and confidence[i, j] < 0.12):
                continue
            result.append(Marker(y[i] / HZ, int(x[i]), int(widths[i]), edges.KINDS[j + 1], prob))
    edges.attach_air(ground, sky, result, scale)
    selected = []
    for m in sorted(result, key=lambda m: -m.confidence):
        m.lane -= PAD
        if any(
            abs(n.time - m.time) < 0.018
            and m.kind == n.kind
            and abs(m.lane - n.lane) + abs(m.lane + m.width - n.lane - n.width) <= 1
            for n in selected
        ):
            continue
        selected.append(replace(m, time=float(m.time), exterior=True))
    return sorted(selected, key=lambda p: (p.time, p.lane))


def preview(ground, rails, offset):
    """Retain the measured ground and standard-height AIR planes, without the overlap."""
    start = offset * HZ
    stop = min(start + HZ * 90, len(ground))
    size = PREVIEW_WIDTH, max(1, round((stop - start) * PREVIEW_HZ / HZ))
    return np.stack(
        [cv2.resize(plane[start:stop], size, interpolation=cv2.INTER_AREA) for plane in (ground, rails)]
    )


def recover(path, source, field, windows, markers, views, traces=()):
    additions = []
    colors = []
    removed = set()
    serial = max((m.stream for m in markers), default=0)
    scale = field.seconds / edges.BASE_SECONDS
    for start, stop in windows:
        for left in range(start, stop, 90):
            origin = max(start, left - 6)
            ground, sky, rails = unfold(path, source, field, origin, min(stop, left + 102))
            if views is not None and views.wide is not None and len(ground) > (left - origin) * HZ:
                views.wide[left] = preview(ground, rails, left - origin)
            candidates = caps(ground, sky, scale)
            if not candidates:
                continue
            times = [
                (m, replace(m, time=m.time - origin))
                for m in markers
                if origin <= m.time < origin + len(ground) / HZ
            ]
            new, used, serial = _wide_section(
                ground,
                sky,
                scale,
                [q for _, q in times],
                candidates,
                _bars(sky, scale),
                serial,
                rails,
                views,
                origin,
            )
            active = [m for m in new if left <= origin + m.time < left + 90]
            colors.extend(interlaced.parallel(path, source, field, rails, origin, active))
            for m, q in times:
                if left <= m.time < left + 90 and id(q) not in used and q.air_curve != m.air_curve:
                    m.air, m.air_curve, m.air_height = q.air, q.air_curve, q.air_height
                    m.air_confidence = q.air_confidence
            heads = {m.stream: m.time for m in new if m.stream and m.kind.endswith(("slide", "hold"))}
            additions.extend(
                replace(m, time=m.time + origin)
                for m in new
                if left <= origin + heads.get(m.stream, m.time) < left + 90
            )
            removed.update(id(m) for m, q in times if id(q) in used and left <= m.time < left + 90)
    markers[:] = [m for m in markers if id(m) not in removed]
    markers.extend(additions)
    markers.sort(key=lambda m: (m.time, m.lane))
    return interlaced.merge(traces, colors, markers, field)


def _bars(sky, scale):
    actions = []
    for i in range(0, len(sky), HZ * 4):
        lo = max(0, i - 84)
        batch = sky[lo : i + HZ * 4 + 84]
        if len(batch) < 40:
            continue
        for mark in air.actions(batch, scale):
            if i <= round(mark.time * HZ) + lo < i + 4 * HZ:
                actions.append(replace(mark, lane=mark.lane - PAD, time=mark.time + lo / HZ))
    return actions


def _vertical(sky, m):
    """A quiet end has no action. Verify a continuous shaft and a simultaneous cutoff."""
    t = round(m.time * HZ)
    x = round((_center(m) + PAD) * COL)
    cells = sky[t : t + 2 * HZ, max(0, x - 3) : x + 3]
    if len(cells) < 48 or not cells.shape[1]:
        return
    b, g, r = np.moveaxis(cells.astype("i2"), 2, 0)
    visible = (g - np.maximum(b, r)).max(1) > 20
    gaps = np.flatnonzero(np.convolve(visible[5:], np.ones(22), mode="valid") == 0)
    if not len(gaps):
        return
    last = gaps[0] + 5
    if last >= 38 and visible[5:last].mean() > 0.85:
        return Action((t + int(last) + 4) / HZ, m.lane, m.width, True)


def _air_routes(sky, candidates, actions, scale):
    for a in candidates:
        if a.air not in ("S", "H"):
            continue
        start = _center(a)
        found = []
        for b in actions:
            dt = b.time - a.time
            if not 0.04 < dt < 1.65 or abs(_center(b) - start) > 6 + 55 * dt:
                continue
            s = contours.measure(sky, a, b, sky=True, pad=PAD, scale=scale)
            if s is None or (s.strength > 0.28).mean() < 0.74:
                continue
            gap = abs(s.x[0] - start) + abs(s.x[-1] - _center(b))
            if gap > 2.1 or abs(np.diff(s.x)).max() > 1.4:
                continue
            q = float(np.mean(s.strength)) - 0.11 * gap - 0.045 * dt
            found.append((q, s, b))
        if not found:
            stop = _vertical(sky, a)
            if stop is not None:
                a.air_curve = ((stop.time - a.time, a.lane, a.width, 80, True),)
                a.air_height = 80
            continue
        _, s, end = max(found, key=lambda p: p[0])
        x, width = contours.project([a, end], s.times)
        controls = []
        if np.quantile(abs(s.x - x), 0.8) >= 0.12:
            controls = contours.fit(a, end, s.times, s.x, width, extended=True)
        a.air_curve = tuple((p.time - a.time, p.lane, p.width, 80, True) for p in controls) + (
            (end.time - a.time, end.lane, end.width, 80, end.control),
        )
        a.air_height = 80
        a.air = "S"


def _same(a, b):
    return abs(a.time - b.time) < 0.012 and a.lane == b.lane and a.width == b.width


def _arrow_rows(ground, caps, local):
    """Fill missing lips in a contiguous row of arrows extending past the rim."""
    for a in local:
        if not a.kind.endswith("slide") or a.width > 6:
            continue
        cover = next(
            (q for q in local if q.kind in ("tap", "ex") and _same(q, a) and q.air in ("UR", "UL")), None
        )
        if cover is None:
            continue
        step = a.width if cover.air == "UR" else -a.width
        j = round(a.time * HZ)
        if j < 7:
            continue
        slots = []
        lane = a.lane + step
        while -PAD <= lane and lane + a.width <= 16 + PAD:
            x = (lane + PAD) * COL
            img = ground[j - 6 : j + 9, x + 3 : x + a.width * COL - 3]
            b, g, r = np.moveaxis(img.astype("i2"), 2, 0)
            if (g - np.maximum(b, r)).mean(1).max() < 65 or img.min(2).mean(1).max() < 110:
                break
            slots.append(lane)
            lane += step
        if len(slots) < 2:
            continue
        for x in slots:
            if x >= 0 and x + a.width <= 16:
                continue
            b = Marker(a.time, x, a.width, "s_end", 0.67, cover.air, 0.72, exterior=True)
            if not any(_same(b, m) and m.kind == "s_end" for m in caps):
                caps.append(b)


def _short_branches(caps, local):
    # Some simultaneous off-field arrows share a cap inside the playfield.
    # A separate, clearly visible arrow is required for every branch.
    row = [m for m in caps if m.kind == "s_end" and m.air and m.air_confidence > 0.67]
    selected = []
    for m in row:
        heads = [
            a
            for a in local
            if a.kind.endswith("slide")
            and abs(a.time - m.time) < 0.008
            and a.width == m.width
            and (
                (_center(a) - 8) * (_center(m) - 8) > 0
                or (
                    abs(_center(a) - 8) <= a.width / 2
                    and m.air == ("UR" if _center(m) > 8 else "UL")
                    and any(
                        q.kind == "s_end" and abs(q.time - a.time) < 0.008 and q.air == m.air for q in local
                    )
                )
            )
        ]
        if not heads:
            continue
        a = min(heads, key=lambda n: abs(_center(m) - _center(n)))
        if any(_same(b, m) for _, b in selected):
            continue
        selected.append((a, m))
    return selected


def _holds(caps):
    tails = {}
    for m in reversed(caps):
        key = m.lane, m.width
        if m.kind == "h_end":
            tails[key] = m
        elif m.kind.endswith("hold") and key in tails:
            tail = tails.pop(key)
            if tail.time - m.time > 0.012:
                yield m, tail


def _clipped(full, small):
    if abs(full.time - small.time) > 0.012 or small.stream or not outside(full):
        return False
    return (
        small.lane == max(0, full.lane)
        and small.lane + small.width == min(16, full.lane + full.width)
        and (full.kind == small.kind or {full.kind, small.kind} <= {"ex", "tap"})
    )


def _branches(ground, local, scale):
    """Recover two mirrored sheets ending on the green edges of a wide chord."""
    b, g, r = np.moveaxis(ground[:, ::4].astype("i2"), 2, 0)
    green = g - np.maximum(b, r) > 32
    white = np.minimum(np.minimum(b, r), g) > 132
    bright = green.mean(1)
    peaks = find_peaks(bright, height=0.43, distance=25)[0]
    for j in peaks:
        lo = max(0, j - 5)
        rim = green[lo : j + 8].any(0)
        span = np.flatnonzero(rim)
        if not len(span) or span[0] >= PAD * 4 - 5 or span[-1] <= (PAD + 16) * 4 + 5:
            continue
        right = round((span[-1] + 1) / 4 - PAD)
        left = round(span[0] / 4 - PAD)
        if abs(left + right - 16) > 2 or right <= 23:
            continue
        time = (lo + int(white[lo : j + 10].sum(1).argmax()) - 2) / HZ
        starts = [
            a
            for a in local
            if a.kind.endswith("slide")
            and abs(_center(a) - 8) < 0.1
            and a.width <= 8
            and 0.2 < time - a.time < 2.1
        ]
        if not starts:
            continue
        a = max(starts, key=lambda a: a.time)
        steps = [m for m in local if m.kind == "s_step" and a.time < m.time < time]
        on_left = [m for m in steps if _center(m) < 8]
        on_right = [m for m in steps if _center(m) > 8]
        split = bool(on_left and on_right)
        reach = right - 16
        tail = Marker(time, reach, 16, "s_end", 0.71, "UC", 0.72)
        trace = contours.measure(ground, a, tail, pad=PAD, scale=scale)
        if trace is None:
            continue
        t = trace.times
        rows = np.rint((t - 0.001 * scale) * HZ).astype(int)
        body = ground[rows]
        blue, green0, red = cv2.split(body.astype("i2"))
        cyan = (blue > 118) & (green0 > 95) & (blue - red > 42) & (green0 - red > 18)
        if (cyan.sum(1) > 2 * COL).mean() < 0.60:
            continue
        center = any(abs(m.time - time) < 0.014 and m.kind == "s_end" and m.width == 16 for m in local)
        if not split:
            branches = sheets.diverging(ground, a, tail, scale, center)
            if branches:
                yield a, time, branches
                continue
        if split:
            half = abs(trace.x - 8)
            boundary = min(8 - on_left[-1].lane - on_left[-1].width, on_right[-1].lane - 8)
            width = np.clip((half - boundary) * 2, a.width, 16)
        else:
            # While two sheets still coincide, use their joint envelope.
            # Once its width exceeds a single legal ribbon the excess is
            # the separation of their centers.
            continuous = cv2.morphologyEx(cyan.astype("u1"), cv2.MORPH_CLOSE, np.ones((1, 9), "u1"))
            mid = continuous.shape[1] // 2
            extent = np.minimum.accumulate(continuous[:, mid:], axis=1).sum(1)
            other = np.minimum.accumulate(continuous[:, :mid][:, ::-1], axis=1).sum(1)
            radius = (extent + other) / (2 * COL)
            radius = median_filter(radius, size=9, mode="nearest") + 0.35
            late = (trace.strength > 0.50) & (trace.x > 8.5) & (t > a.time + 0.55 * (time - a.time))
            radius = np.maximum.accumulate(np.maximum(radius, np.where(late, trace.x, 0)))
            radius = np.minimum(radius, reach + 8)
            if np.median(radius[: len(t) // 3]) > 7:
                continue
            width = np.clip(2 * radius, a.width, 16)
            half = np.maximum(radius - 8, 0)
        if np.max(half) < 1.0:
            continue
        branches = []
        for sign in (-1, 1):
            b = replace(tail, lane=sign * reach)
            mids = (on_left if sign < 0 else on_right) if split else []
            chain = [a, *mids, b]
            controls = []
            for u, v in itertools.pairwise(chain):
                use = (t > u.time + 0.005) & (t < v.time - 0.005)
                if use.sum() > 3:
                    controls.extend(
                        contours.fit(u, v, t[use], 8 + sign * half[use], width[use], extended=True)
                    )
            branches.append((chain, controls))
        if center:
            b = replace(tail, lane=0)
            branches.append(([a, b], contours.fit(a, b, t, np.full(len(t), 8.0), width)))
        yield a, time, branches


def _arcs(ground, local, wide, scale):
    """Fit broad arcs and short cross-field spans with measured endpoints."""
    heads = [m for m in local + wide if m.kind.endswith("slide")]
    tails = [m for m in local + wide if m.kind == "s_end"]
    reserved = set()
    for a in sorted(heads, key=lambda m: m.time):
        choices = []
        for b in tails:
            dt = b.time - a.time
            if id(b) in reserved or not 0.06 <= dt <= 2.4:
                continue
            if a.width != b.width or abs(_center(b) - _center(a)) > 5 + 108 * dt:
                continue
            if not outside(a) and not outside(b) and (a.width < 6 or dt < 0.35):
                continue
            trace = contours.measure(ground, a, b, scale=scale, pad=PAD)
            if trace is None or (trace.strength > 0.28).mean() < 0.78:
                continue
            x = trace.x
            if not outside(a) and not outside(b) and x.min() > -0.25 and x.max() < 16.25:
                continue
            slope = np.diff(x)
            # The approach must agree with the center on both caps. A fork
            # can occupy opposite halves of a wide cap for nearly its entire span.
            first = np.polyfit(trace.times[:6] - a.time, x[:6], 1)[1]
            last = np.polyfit(trace.times[-6:] - b.time, x[-6:], 1)[1]
            gap = abs(first - _center(a)) + abs(last - _center(b))
            if gap > max(1.7, a.width * 0.60):
                continue
            penalty = 0.07 * dt + 0.17 * gap + 0.35 * abs(np.diff(slope)).mean()
            joints = [
                m
                for m in local
                if m.kind == "s_step"
                and a.time < m.time < b.time
                and m.width == a.width
                and abs(np.interp(m.time, trace.times, x) - _center(m)) < 0.75
            ]
            # A common step with a second head is a junction. A return to
            # the original lane maintains the two physical strands.
            returning = a.lane == b.lane and any(_same(m, c) for m in joints for c in heads)
            if abs(slope).max() > 1.55 and not returning:
                continue
            if returning:
                penalty -= 0.40
            choices.append((float(trace.strength.mean() - penalty), b, trace, joints))
        if not choices:
            continue
        _, b, s, mids = max(choices, key=lambda q: q[0])
        reserved.add(id(b))
        if a.width >= 6 and outside(a) and outside(b):
            other = contours.measure(ground, a, b, scale=scale, pad=PAD, avoid=s)
            if other is not None:
                gap = abs(s.x - other.x)
                if (abs(gap - a.width / 2) < 0.43).mean() > 0.68 and (other.strength > 0.25).mean() > 0.6:
                    # Twin half-width strands leave and return to one common face.
                    shift = np.median(other.x - s.x)
                    x = np.where(s.strength > other.strength, s.x, other.x - shift)
                    for dx in (0.0, shift):
                        width = np.full_like(x, a.width * 0.5)
                        pts = contours.fit(a, b, s.times, x + dx, width, extended=True)
                        yield [a, b], pts
                    continue
        chain = [a, *mids, b]
        controls = []
        for c, d in itertools.pairwise(chain):
            segment = contours.measure(ground, c, d, scale=scale, pad=PAD) if mids else s
            if segment is not None:
                controls.extend(
                    contours.fit(
                        c, d, segment.times, segment.x, np.full_like(segment.x, a.width), extended=True
                    )
                )
        yield chain, controls


def _wide_section(ground, sky, scale, local, candidates, actions, serial, rails, views, origin):
    """Return editable measured keys and the compact observations they supersede."""
    used = set()
    output = []

    def commit(chain, controls):
        nonlocal serial
        serial += 1
        used.update(id(m) for m in chain)
        head = replace(chain[0], exterior=True, stream=serial, air="", air_curve=(), height_edits={})
        if head.kind.endswith("slide"):
            head.recovered_controls = tuple((m.time - head.time, m.lane, m.width) for m in controls)
        output.extend([head, *(replace(m, exterior=True, stream=serial) for m in chain[1:])])

    _blue_caps(ground, candidates)
    _arrow_rows(ground, candidates, local)
    candidates.sort(key=lambda p: (p.time, p.lane))
    _air_routes(sky, candidates, actions, scale)
    fans.taper(rails, local, candidates, PAD)
    bundles.connect(rails, candidates, PAD, 0.0)
    output.extend(fans.rising(ground, origin, local, views))
    output.extend(fans.shoulders(ground, rails, candidates))
    output.extend(fans.crossed(ground, sky, rails, origin, local, views))
    for original, overlay, link in fans.split_chord(ground, rails, local, actions, PAD):
        used.add(id(original))
        output.append(overlay)
        commit(link, [])
    for m, point in fans.floor_stems(ground, local):
        m.air, m.air_height, m.air_curve = "S", 0, (point,)
        m.air_confidence = 0.61
    parallel = list(fans.parallels(sky, rails, local, candidates))
    for a, curve in parallel:
        tail = replace(a, air="S", air_height=0, air_curve=curve, air_confidence=0.60, exterior=True)
        if a.kind == "damage":
            output.append(tail)
            used.update(id(m) for m in candidates if _same(a, m))
        elif not a.air_curve:
            a.air, a.air_height, a.air_curve, a.air_confidence = "S", 0, curve, 0.60
        else:
            # Independent departing tracks require distinct attachments.
            holds = [
                m
                for m in local
                if m.kind.endswith("hold") and m.lane == a.lane and m.width == a.width and m.time < a.time
            ]
            ends = [m for m in local if m.kind == "h_end" and _same(a, m)]
            if ends and holds:
                head = max(holds, key=lambda p: p.time)
                # When both ground families and a pair of mirror rays
                # coincide, the counter can resolve one more unison layer.
                if a.kind == "s_end" and a.width == 16 and views is not None and curve[0][1] == 0:
                    roots = [m for m in local if m.kind.endswith("slide") and _same(m, head)]
                    rays = sum(m is a for m, _ in parallel)
                    extra = sum(
                        m.kind == "s_end" and m.width < a.width and abs(m.time - a.time) < 0.01
                        for m in local
                    )
                    n = counter.layers(
                        views.times, counter.sequence(views), head.time + origin, a.time + origin
                    )
                    if roots and rays >= 4 and n == rays + extra + 1:
                        # The other SLD and the two narrower caps are kept
                        # for the ordinary 16-lane reconstruction.
                        commit([replace(roots[0]), tail], [])
                        commit(
                            [
                                replace(head),
                                replace(
                                    ends[0], air="UC", air_confidence=0.56, air_curve=(), air_height=None
                                ),
                            ],
                            [],
                        )
                        continue
                commit([head, replace(tail, kind="h_end")], [])
                used.add(id(ends[0]))
    for a, b in _holds(candidates):
        commit([a, b], [])
    for branches, originals in sheets.crossing_fans(ground, local, candidates, PAD):
        for chain, controls in branches:
            commit(chain, controls)
        used.update(id(m) for m in originals)
    for chain, controls in sheets.layered_taper(ground, local, views, origin, PAD):
        commit(chain, controls)
    for group, tails in sheets.cascade(ground, local, candidates, scale, PAD):
        for chain, controls in group:
            commit(chain, controls)
        used.update(id(tail) for tail in tails)
    for chain, controls in sheets.lobes(ground, local, scale, PAD):
        commit(chain, controls)
    for a, b, lip, controls in sheets.sweeps(ground, local, candidates, scale, PAD):
        if id(a) in used:
            continue
        commit([a, b], controls)
        if lip.kind == "s_end":
            used.add(id(lip))
        for m in local:
            if (
                m.kind == "s_end"
                and abs(m.time - b.time) < 0.007
                and m.stream == a.stream
                and (a.stream or abs(_center(m) - _center(b)) < 2.3)
            ):
                used.add(id(m))
    for a, stop, branches in _branches(ground, local, scale):
        for chain, controls in branches:
            commit(chain, controls)
        for m in local + candidates:
            if (
                a.time <= m.time <= stop + 0.01
                and m.kind in ("slide", "exslide", "s_step", "s_end")
                and (abs(m.time - stop) < 0.085 or m.kind != "s_end")
            ):
                used.add(id(m))
    for a, b in _masked_wings(ground, local, PAD):
        commit([a, b], [])
    for a, b in _level_pair(ground, candidates):
        commit([a, b], [])
    for overlay, roots, tail in _opposite(ground, local, candidates, PAD):
        if any(id(q) in used for q in roots):
            continue
        head = roots[0] if roots else replace(overlay, kind="exslide", air="")
        commit([head, tail], [])
        used.update(id(m) for m in candidates if m.kind == "s_end" and _same(m, tail))
    for a, b in _short_branches(candidates, local):
        if id(b) in used:
            continue
        if not any(m.kind == "s_end" and abs(m.time - a.time) < 0.008 for m in local):
            used.add(id(a))
        time = a.time + 2 / HZ
        # The visible bar keeps its absolute camera time when the parent
        # needs a short nonzero slide to express a simultaneous branch.
        curve = tuple((b.time + dt - time, *rest) for dt, *rest in b.air_curve if b.time + dt > time)
        terminal = replace(b, time=time, inferred_duration=True, air_curve=curve)
        commit([a, terminal], [])
        used.add(id(b))
    free = [m for m in local if id(m) not in used]
    extra = [m for m in candidates if id(m) not in used]
    # An EX-HOLD head may cover an equally wide SLIDE end. Its
    # involvement in a ground hold cannot consume that separate endpoint.
    caps_and_holds = [m for m in candidates if id(m) not in used or m.kind == "exhold"]
    for a, b in sheets.rim_links(ground, free, caps_and_holds, scale, PAD):
        commit([a, b], [])
    free = [m for m in free if id(m) not in used]
    extra = [m for m in extra if id(m) not in used]
    for chain, controls in _arcs(ground, free, extra, scale):
        commit(chain, controls)
    for m in candidates:
        if id(m) not in used and m.kind in ("tap", "ex", "damage", "flick"):
            output.append(m)
    for m in local:
        if (m.lane == 0 or m.lane + m.width == 16) and any(_clipped(o, m) for o in output):
            used.add(id(m))
    remaining = [m for m in local if id(m) not in used]
    output, serial = shoulders.refine(ground, remaining, output, views, origin, serial)
    return output, used, serial


def _blue_caps(ground, candidates):
    """Resolve dark damage caps by both bevels in the outer strips."""
    low = ground.min(2)
    col = np.arange(COLUMNS) * COL
    mid = low[:, col + 8].astype("f")

    def edges_at(i, j):
        sides = np.maximum(low[:, col + i], low[:, col + j]).astype("f")
        return np.minimum(sides - 66, cv2.blur(sides - mid, (1, 5)))

    left, right = edges_at(1, 2), edges_at(13, 14)
    peaks = find_peaks(np.maximum(left, right).max(1), distance=9, height=53)[0]
    for row in peaks:
        if row < 9 or row + 10 >= len(ground):
            continue
        a = left[row - 2 : row + 3].max(0)
        b = right[row - 2 : row + 3].max(0)
        for x in np.flatnonzero(a > 42):
            for y in np.flatnonzero(b > 42):
                if y < x or y - x >= 16 or (x >= PAD and y < PAD + 16):
                    continue
                confidence = min(a[x], b[y])
                if y > x and max(a[x + 1 : y + 1].max(), b[x:y].max()) > confidence * 0.78:
                    continue
                body = ground[row - 6 : row + 7, x * COL + 6 : (y + 1) * COL : COL]
                blue, green, red = np.moveaxis(body.astype("i2"), 2, 0)
                dark = (np.minimum(blue - green, blue - red) > 24) & (blue > 54)
                if np.mean(dark.mean(0) > 0.40) < 0.72 or np.minimum(blue, red).mean(1).max() > 103:
                    continue
                lane, width = int(x) - PAD, int(y - x + 1)
                if not any(
                    abs(m.time * HZ - row) < 8 and m.lane < lane + width and m.lane + m.width > lane
                    for m in candidates
                ):
                    candidates.append(Marker(float(row / HZ), lane, width, "damage", 0.78, exterior=True))
                break


def _split_row(ground, a, pad):
    # An EX lip and an opposing green slide terminal can be
    # simultaneous even when their widths have no overlap.
    j = round(a.time * HZ)
    if j < 7 or j + 9 >= len(ground):
        return
    img = ground[j - 5 : j + 8]
    b, g, r = np.moveaxis(img.astype("i2"), 2, 0)
    green = g - np.maximum(b, r)
    white = img.min(2)
    valid = (green.max(0) > 58) & (white.max(0) > 118)
    segments = np.flatnonzero(valid)
    if not len(segments):
        return
    for part in np.split(segments, np.flatnonzero(np.diff(segments) > 5) + 1):
        x = round(int(part[0]) / COL) - pad
        right = round((int(part[-1]) + 1) / COL) - pad
        width = right - x
        if x >= 0 and right <= 16:
            continue
        if (x + width / 2 - 8) * (_center(a) - 8) >= 0 or not 1 <= width <= 16:
            continue
        if len(part) < COL * width * 0.64:
            continue
        gpeak = green[:, part].mean(1)
        if gpeak.max() < 65 or np.argmax(gpeak) > 7:
            continue
        if white[:, part].mean(1).max() < 130:
            continue
        yield x, width


def _opposite(f, ms, ca, pad):
    allkeys = ms + ca
    for a in allkeys:
        if a.kind != "ex" or a.air not in ("DR", "DC", "DL") or a.width > 5:
            continue
        near = [
            m
            for m in allkeys
            if m.kind == "ex"
            and m.air in ("DL", "DR")
            and 0.012 < a.time - m.time < 0.085
            and abs(_center(m) - _center(a)) < 7
        ]
        roots = [m for m in ms if m.kind.endswith("slide") and _same(a, m)]
        if not (roots or near):
            continue
        for x, wd in _split_row(f, a, pad):
            left = x + wd / 2 < 8
            direct = "UR" if left else "UL"
            yield (
                a,
                roots,
                Marker(a.time + 2 / HZ, x, wd, "s_end", 0.68, direct, 0.62, inferred_duration=True),
            )


def _masked_wings(ground, local, pad):
    for a in local:
        if not a.kind.endswith("slide") or a.stream or _center(a) != 8 or a.width < 5:
            continue
        if not any(q.kind == "ex" and q.air == "UC" and _same(a, q) for q in local):
            continue
        j = round(a.time * HZ)
        if j < 8 or j + 10 >= len(ground):
            continue
        test = (a.lane + pad) * COL
        distance = min(test // COL, 16)
        if distance < 6:
            continue
        ends = test - 1 - np.arange(distance) * COL - COL // 2
        image = ground[j - 4 : j + 9].astype("i2")
        b, g, r = np.moveaxis(image, 2, 0)
        signal = g - np.maximum(b, r)
        # Both sides must have a green trailing lip followed by a
        # purple overlay hiding the outer part of the arrow.
        hot = np.minimum(signal[:, ends], signal[:, signal.shape[1] - 1 - ends])
        edges = hot.max(0) > 58
        spread = np.minimum.accumulate(edges).sum()
        if spread < 2 or spread >= distance:
            continue
        violation = np.minimum(b, r) - g
        violet = np.minimum(violation[:, ends], violation[:, signal.shape[1] - 1 - ends]).max(0)
        # The pale back edge can still be distinguished under the bright overlay.
        shadow = np.median(g[10:13], axis=0)
        behind = np.minimum(shadow[ends], shadow[::-1][ends])
        if (violet[spread:] > 12).mean() < 0.67:
            continue
        if (behind[spread:] > 122).mean() < 0.70:
            continue
        reach = int(spread + np.minimum.accumulate(behind[spread:] > 122).sum())
        if reach <= spread + 2:
            continue
        for x in (a.lane - reach, a.lane + a.width):
            yield a, Marker(a.time + 2 / HZ, x, reach, "s_end", 0.62, "UC", 0.58, inferred_duration=True)


def _level_pair(ground, caps):
    times = sorted({round(m.time * HZ) for m in caps if m.kind == "damage" and m.width >= 6})
    used = -60
    for j in times:
        if j < 7 or j + 10 > len(ground) or j - used < 8:
            continue
        b, g, r = np.moveaxis(ground[j - 6 : j + 7, 8::COL].astype("i2"), 2, 0)
        blue = (b - r).max(0) > 99
        mid = len(blue) // 2
        bright = np.minimum(np.minimum(b, g), r).max(0) > 122
        span = min(
            16,
            int(np.minimum.accumulate(bright[mid:]).sum()),
            int(np.minimum.accumulate(bright[mid - 1 :: -1]).sum()),
        )
        if span <= 9 or span > 16:
            continue
        # Find equal violet anchors bordering the blue two-key chord.
        magenta = np.minimum(b, r) - g
        tone = magenta.max(0)
        widths = []
        for iv in (tone[mid:], tone[:mid][::-1]):
            peak = np.flatnonzero(iv[:span] > 24)
            if not len(peak) or peak[-1] != span - 1:
                break
            widths.append(span - int(peak[0]))
        if len(widths) < 2 or widths[0] != widths[1] or widths[0] > 4:
            continue
        width = span - widths[0]
        if width <= 8 or np.mean(blue[mid - width : mid + width]) < 0.91:
            continue
        used = j
        for x, y in ((8 - width, 8 - span), (8, 8 + width)):
            yield (
                Marker(j / HZ, x, width, "slide", 0.63),
                Marker((j + 2) / HZ, y, widths[0], "s_end", 0.59, inferred_duration=True),
            )
