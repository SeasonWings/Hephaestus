"""Local velocity estimation for otherwise unreadable rapid SLIDE crossings."""

from collections import defaultdict
from itertools import pairwise

import av
import cv2
import numpy as np
from scipy.signal import find_peaks

from . import counter, volume
from .edges import Marker
from .media import picture
from .paths import _center, fixed_groups
from .projection import COL, HZ


def _inactive(ms, t, m):
    groups = defaultdict(list)
    for p in ms:
        if p.inferred_duration or p.stream:
            continue
        groups[round(p.time * HZ)].append(p)
    rows = sorted(groups)
    for y, y1 in pairwise(rows):
        if y1 - y < 270:
            continue
        heads = [p for p in groups[y] if "slide" in p.kind]
        if len(heads) < 2:
            continue
        a, b = np.interp([y, y1], t * HZ, m)
        if b - a < 30 or (b - a) * HZ / (y1 - y) < 46:
            continue
        yield y, y1, heads, b - a


def _rectify(path, a, b, g):
    grid = g.map(np.arange(0, 2.21, 1 / 180), 128)
    info = []
    with av.open(str(path)) as src:
        origin = (src.start_time or 0) / av.time_base
        start = max(0.0, (a - 16) / HZ)
        src.seek(round((origin + start) * av.time_base), backward=True)
        for frame in src.decode(video=0):
            at = frame.time - origin
            if at < start:
                continue
            if at > (b - 4) / HZ:
                break
            info.append((at, cv2.remap(picture(frame), *grid, cv2.INTER_LINEAR)))
    if len(info) < 8:
        return None
    t = np.array([q[0] for q in info])
    raw = np.stack([q[1] for q in info])
    col = raw.reshape(len(t), -1, 16, 8, 3)[:, :, :, 1:7].mean(3, dtype="f")
    blue, gg, r = col.transpose(3, 0, 1, 2)
    # strength of a visible blue bevel in perspective space
    bevel = np.clip(np.minimum((blue - r - 30) / 140, (blue - gg - 12) / 90), 0, 1) * np.clip(
        (blue - 86) / 68, 0, 1
    )
    return t, bevel, raw


def _velocity(t, bevel, a, b, g):
    best = None
    pos = np.arange(bevel.shape[1])
    for speed in np.arange(0.5, 3.51, 0.125):
        k = g.seconds * HZ / (180 * speed)
        y = np.rint(t[:, None] * HZ + pos[None, :] * k).astype(int) - a
        use = (y >= 0) & (y < b - a) & (pos >= 6)
        ids = y[use].ravel()
        matrix = bevel[use].mean(1)
        counts = np.bincount(ids, minlength=b - a)
        score = np.bincount(ids, weights=matrix, minlength=b - a) / np.maximum(1, counts)
        response = cv2.GaussianBlur(score[:, None], (1, 5), 0.7).ravel()
        peaks = find_peaks(response, height=0.09, distance=6)[0]
        result = sum(np.maximum(0, response[peaks] - 0.075) ** 1.6)
        if best is None or result > best[0]:
            best = (result, speed, peaks)
    return best


def _integrate(ts, raw, a, b, g, speed):
    rows = np.arange(a, b) / HZ
    data = np.zeros((len(rows), 128, 3), "f")
    norm = np.zeros(len(rows))
    for time, im in zip(ts, raw):
        q = (rows - time) / g.seconds * speed
        ix = np.where((q > 0.035) & (q < 2.2))[0]
        val = q[ix] * 180
        k0 = val.astype(int)
        data[ix] += im[k0] * (1 - val[:, None, None] % 1) + im[k0 + 1] * (val[:, None, None] % 1)
        norm[ix] += 1
    return np.rint(data / np.maximum(1, norm)[:, None, None]).astype("uint8")


def _crossings(path, ms, t, m, g):
    for a, b, heads, total in _inactive(ms, t, m):
        if b - a > 4 * HZ or any(p.stream and a <= p.time * HZ <= b for p in ms):
            continue
        data = _rectify(path, a, b, g)
        if data is None:
            continue
        ts, bevel, raw = data
        score, speed, peaks = _velocity(ts, bevel, a, b, g)
        if speed < 1.25 or len(peaks) < 12 or score < 1.0 or peaks[0] > 70:
            continue
        spacing = np.median(np.diff(peaks))
        if not 12 < spacing < 60:
            continue
        index = np.rint(peaks / spacing)
        for _ in range(3):
            spacing = peaks @ index / (index @ index)
            index = np.rint(peaks / spacing)
        length = int(index[-1])
        if (
            len(set(index)) < 0.82 * length
            or np.mean(abs(peaks - index * spacing) < 3) < 0.72
            or length < 10
        ):
            continue
        times = np.rint(np.arange(1, length + 1) * spacing).astype(int)
        if times[-1] + 4 >= b - a or times[0] < 5 or np.min(np.diff(times)) < 9:
            continue
        strip = _integrate(ts, raw, a, b, g, speed)
        cells = (
            strip[times[:, None] + np.arange(-4, 3)].reshape(len(times), 7, 16, 8, 3)[:, :, :, 1:-1].mean(3)
        )
        tone = cells[:, :, :, 0] - cells[:, :, :, 1]
        layout = np.median(tone.max(1), 0)
        live = layout > max(54, 0.48 * layout.max())
        ranges = np.flatnonzero(np.diff(np.r_[False, live, False])).reshape(-1, 2)
        if len(ranges) < 2 or not np.array_equal(live, live[::-1]):
            continue
        width = int(min(right - left for left, right in ranges))
        lanes = []
        for left, right in ranges:
            if right - left > 2 * width:
                lanes = []
                break
            lanes.append(int(left))
            if right - left > width:
                lanes.append(int(right - width))
        if len(lanes) != 4 or not 0.8 < len(lanes) * length / total < 1.18:
            continue
        widest = max(heads, key=lambda h: h.width)
        starts = sorted([widest.lane, 16 - widest.lane - widest.width])
        if starts[1] < starts[0] + widest.width:
            continue
        if any(
            not any(abs(p.lane - x) <= 1 and abs(p.width - widest.width) <= 1 for p in heads)
            for x in starts
        ):
            continue
        # The same four active spans can be four static lanes or two crossings.
        # Verify both lateral paths in each pair from the local projection.
        ev = []
        for y0, y1 in pairwise(times):
            y = np.arange(y0 + 3, y1 - 2)
            p = (y - y0) / (y1 - y0)
            for x0, x1 in zip(lanes[::2], lanes[1::2]):
                for phase in (p, 1 - p):
                    x = x0 + width * 0.5 + (x1 - x0) * phase
                    v = strip[y, (x * 8).astype(int)].astype(float)
                    ev.append(np.mean(v[:, :2].min(1) - v[:, 2]))
        if np.mean(np.array(ev) > 44) < 0.7:
            continue
        yield heads, starts, widest.width, a + times, lanes, width


def accelerated(ms, views, video, count):
    """Reproject only a short, otherwise empty passage when the counter
    continues to jump. Keep the local speed for detection only; UGC timing
    and scroll commands remain independent of this measurement.
    """
    if video is None:
        return
    idx = max((p.stream for p in ms), default=0)
    for heads, starts, w, ys, lanes, width in _crossings(video, ms, views.times, count, views.field):
        ids = {id(h) for h in heads}
        ms[:] = [m for m in ms if id(m) not in ids]
        for j in range(len(lanes)):
            idx += 1
            ms.append(Marker(heads[0].time, starts[j // 2], w, "slide", 0.74, stream=idx))
            for i, y in enumerate(ys):
                col = lanes[j ^ (i % 2)]
                kind = "s_end" if i == len(ys) - 1 else "s_step"
                ms.append(Marker(float(y / HZ), col, width, kind, 0.80, stream=idx))
    ms.sort(key=lambda m: (m.time, m.lane))


def _ripples(f, ms, times, count):
    if count is None:
        return
    groups = defaultdict(list)
    for m in ms:
        if m.kind.endswith("slide"):
            groups[round(m.time * HZ / 2)].append(m)
    for heads in groups.values():
        if len(heads) != 2 or _center(heads[0]) == _center(heads[1]):
            continue
        if any(m.timeline for m in heads):
            continue
        start = heads[0].time
        end = min((m.time for m in ms if m.time > start + 0.055), default=len(f) / HZ)
        if end - start < 1.7 or end - start > 24:
            continue
        if counter.layers(times, count, start, end) != len(heads):
            continue
        x = f[round(start * HZ) : round(end * HZ) : 6]
        b = x[:, :, 0]
        metric = np.median(b[:, ::12], axis=1)
        central = x[:, 124:132, 1].max(1)
        strong = (metric > 122) & (central > 92)
        if strong.mean() < 0.41:
            continue
        yield heads, end


def _profile(t, frames):
    # At extreme scroll rates the observation is concentrated in one
    # video frame. Estimate the envelope directly near the judgment row.
    left = frames[:, :, 6:30, 0].mean(2)
    right = frames[:, :, -30:-6, 0].mean(2)
    level = np.median(frames[:, :, 50:70, 0], axis=2)
    contrast = (left + right) * 0.5 / level.clip(55)
    near = contrast[:, 7:38].mean(1)
    far = contrast[:, 128:164].mean(1)
    return level, near, far


def _spectral(t, a, b):
    # Compare the two sides of Nyquist using the additional phases
    # visible at greater camera depths.
    freq = 1 / np.mean(np.diff(t))
    omega = np.linspace(0.25, 0.75, 1001) * freq
    ang = np.exp(-2j * np.pi * omega[:, None] * (t - t[0]))

    def centered(x):
        return x - np.mean(x)

    if np.ptp(a) < 0.08 or np.ptp(b) < 0.08:
        return
    ca = ang @ centered(a)
    cb = ang @ centered(b)
    phase = np.angle(cb * ca.conj())
    peak = abs(ca) / np.linalg.norm(centered(a)) / np.sqrt(len(a))
    valid = (phase > 0.02) & (phase < 1.30)
    j = np.argmax(peak * valid)

    if not valid[j] or peak[j] < 0.49:
        return
    # A power optimum on the longer time baseline, refined by interpolation.
    ff = np.arange(omega[j] - 0.06, omega[j] + 0.06, 0.0005)
    vals = np.exp(-2j * np.pi * ff[:, None] * (t - t[0])) @ centered(a)
    ix = abs(vals).argmax()
    period = 1 / ff[ix]
    time = t[0] - np.angle(vals[ix]) / (2 * np.pi) * period

    rate = (145.5 - 22.0) / HZ * (2 * np.pi * ff[ix]) / phase[j]
    if not 4 < rate < 256:
        return
    return time, period, rate


def _rapid_pair(heads, end, t, frames):
    level, near, far = _profile(t, frames)
    start = heads[0].time
    b = level[:, :40].mean(1)
    # An abrupt simultaneous cutoff in the near and far planes
    # identifies the hidden tail. The converged outer arms make the
    # transition from the entrance to the ripple section visible.
    last = np.flatnonzero((b[:-1] > 115) & (b[1:] < 42) & (t[:-1] > start + 1.5) & (t[:-1] < end + 0.05))
    if not len(last):
        return
    v = last[-1] + 1
    energy = abs(near[1:v] - near[: v - 1])
    i0 = v - 2
    while i0 > 2 and b[i0] > 120:
        i0 -= 1

    if v - i0 < 36:
        return
    active = np.flatnonzero((energy > 0.12) & (np.arange(v - 1) > i0 + 2))

    if len(active) < 8:
        return
    j = active[0]
    if v - j < 28 or t[j] - start < 0.24:
        return
    piv = slice(j + 3, v)
    if np.max(np.diff(t[piv])) > 0.055:
        return
    wave = _spectral(t[piv], near[piv], far[piv])
    if not wave:
        return
    ref, period, rate = wave
    step = period / 2
    onset = ref + round((t[j] - ref) / period) * period - 0.001
    stop = t[v] - np.median(np.diff(t)) * 0.5
    cycles = round((stop - onset) / step)
    if abs(onset + step * cycles - stop) > 0.4 * step or cycles < 16:
        return
    # At each crest the two physical bands have the same width. Select
    # the nearest legal width which keeps both endpoints on the lane grid.
    image = frames[piv, 7:45]
    edge = np.median(image[:, :, :, 0], axis=1)
    green = np.median(image[:, :, :, 1], axis=1)
    extent = np.median(edge[:, 50:70], axis=1)
    distance = np.argmax(np.minimum(edge, edge[:, ::-1])[:, 5:64] > extent[:, None] * 0.21, axis=1)
    r = 8 - (np.argmax(green[:, 109:128], axis=1) + 109.5) / COL
    dims = []
    for mask in (near[piv] > np.percentile(near[piv], 82), near[piv] < np.percentile(near[piv], 18)):
        peak = round(2 * float(np.median(r[mask]))) / 2
        width = 16 - 2 * (np.median(distance[mask]) + 5) / COL
        size = round(width / 2 + peak) * 2
        wd = size - round(2 * peak)
        if peak < 0.48 or peak > 1.5 or not 8 <= wd <= 16 or abs(wd - width) > 1.35 or wd + 2 * peak > 16:
            return
        dims.append((peak, wd))
    if dims[0][1] <= dims[1][1]:
        return
    pairs = []
    for i, m in enumerate(sorted(heads, key=lambda a: a.lane)):
        controls = [Marker(float(onset), 0, 16, "control", 0)]
        for u in range(1, cycles + 1):
            radius, width = dims[u % 2]
            sign = 1 if i == u % 2 else -1
            kind = "s_end" if u == cycles else "control"
            controls.append(
                Marker(float(onset + step * u), round(8 + sign * radius - width / 2), width, kind, 0.66)
            )
        pairs.append(([m, controls[-1]], controls[:-1]))
    return pairs, float(rate)


def rapid_scroll(path, source, field, strip, markers, views, scrolls):
    """Revisit long coincident stems whose outline oscillates faster than the capture rate."""
    from .lettering import Scroll

    if views is None:
        return scrolls
    counts = counter.sequence(views)
    serial = max((m.stream for m in markers), default=0)
    changes = list(scrolls)
    for heads, stop in _ripples(strip, markers, views.times, counts):
        start = heads[0].time
        if any(m.stream in {p.stream for p in heads if p.stream} and m.kind == "s_step" for m in markers):
            continue
        grid = field.map(np.arange(190) / HZ / field.seconds, 16 * COL)
        frames = []
        with av.open(str(path)) as reader:
            reader.streams.video[0].cctx.thread_count = 2
            reader.seek(round(max(0, start - 0.6 + source.origin) * av.time_base))
            for frame in reader.decode(video=0):
                t = frame.time - source.origin
                if t < start:
                    continue
                if t > stop + 0.10:
                    break
                frames.append((t, cv2.remap(picture(frame), *grid, cv2.INTER_LINEAR)))
        if len(frames) < 45:
            continue
        recovered = _rapid_pair(
            heads, stop, np.array([q[0] for q in frames]), np.stack([q[1] for q in frames])
        )
        if recovered is None:
            continue
        pairs, rate = recovered
        changes.append(Scroll(pairs[0][1][0].time, pairs[0][1][0].time, pairs[0][0][-1].time, 1, rate))
        for (head, tail), controls in pairs:
            if head.stream:
                markers[:] = [m for m in markers if m is head or m.stream != head.stream]
            serial += 1
            head.stream = tail.stream = serial
            head.timeline = tail.timeline = len(changes) + 1
            head.recovered_controls = tuple((m.time - head.time, m.lane, m.width) for m in controls)
            markers.append(tail)
    if len(changes) != len(scrolls):
        markers.sort(key=lambda m: (m.time, m.lane))
    return tuple(changes)


def _fast_cap(t, f, approx):
    # At extreme speed a blue end cap can cross the whole camera in
    # two frames. Measure its depth directly before fitting the release.
    keep = np.flatnonzero(abs(t - approx) < 0.36)
    if len(keep) < 2:
        return
    b, g, r = np.moveaxis(f[keep].astype("f"), 3, 0)
    strength = np.maximum(0, np.minimum(b - r, b - g) - 37)
    value = strength.mean(2)
    peak = value.max(1)
    ids = np.flatnonzero(peak > 24)
    if len(ids) < 2 or np.any(np.diff(ids) != 1):
        return
    row = peak[ids, None] * 0.62
    weight = value[ids] * (value[ids] > row)
    y = (weight @ np.arange(weight.shape[1])) / weight.sum(1)
    if np.any(np.diff(y) > -3) or np.ptp(y) < 70:
        return
    stamps = t[keep[ids]]
    period = np.median(np.diff(t))
    if not 0.003 < period < 0.078:
        return
    cadence = round(1 / period)
    clock = np.rint((stamps - stamps[0]) * cadence) / cadence
    if np.any(np.diff(clock) <= 0):
        return
    speed = -np.polyfit(clock, y, 1)[0] / HZ
    speed = round(float(speed) * 2) / 2
    if not 3 <= speed <= 18:
        return
    contact = stamps + y / (HZ * speed)
    if np.ptp(contact) > 0.003:
        return
    face = strength[ids, np.rint(y).astype(int)]
    columns = face.reshape(len(face), 16, 8)[:, :, 1:7].mean((0, 2))
    if (columns > 28).sum() < 15:
        return
    return float(np.mean(contact)), speed


def _shade(frames, phase, m):
    # Equal ground surfaces are dimmer beneath the AIR cover. Compare
    # mirrored samples to locate its edge, independent of the green center.
    light = frames.mean((1, 3))
    if m.lane:
        light = light[:, ::-1]
    x = (np.arange(64) + 0.5) / 8
    left, right = light[:, 63::-1], light[:, 64:]
    mask = (right > 40) & (left > 28) & (x > 0.18) & (phase[:, None] > 0.13) & (phase[:, None] < 0.9)
    if mask.sum() < len(frames) * 8:
        return
    shadow = np.clip((right - left) / (1 + right), 0, 0.245)
    errors = []
    for width in range(2, 17, 2):
        half = (m.width + (width - m.width) * phase) / 3
        edge = (m.width / 2 - 8) * (1 - phase) + half
        expected = 0.245 * (x > abs(edge[:, None]))
        errors.append(np.mean(abs(shadow - expected)[mask]))
    idx = np.argsort(errors)
    if errors[idx[0]] < 0.052 and errors[idx[1]] - errors[idx[0]] > 0.004:
        return 2 * (int(idx[0]) + 1)


def _sweep(t, frames, a, stop, speed, heads):
    duration = stop - a.time
    if not 1.2 < duration < 6.8:
        return
    rows = np.arange(25, min(160, frames.shape[1]), 2)
    if len(rows) < 32:
        return
    mid = frames[:, rows].astype("f")
    phase = (t[:, None] - a.time + rows / (HZ * speed)) / duration
    use = (phase > 0.12) & (phase < 0.9)
    if use.sum() < 20 * len(rows):
        return
    x = (np.arange(128) + 0.5) / 8
    light = mid[:, :, :, 1] - 0.33 * mid[:, :, :, 2]
    for m in heads:
        sign = 1 if m.lane >= 8 else -1
        start = abs(m.lane + m.width / 2 - 8)
        prediction = start + (4 - start) * phase
        wing = np.where(sign * (x - 8) > 0.8, light, 0)
        centers = sign * (x[wing.argmax(2)] - 8)
        if np.mean((abs(centers[use] - prediction[use]) < 0.2) & (wing.max(2)[use] > 140)) < 0.86:
            return
    # The ground HOLD becomes visible in the last part of the sweep.
    tone = mid[:, :, :, 2] - mid[:, :, :, 0]
    late = tone[(phase > 0.80) & (phase < 0.95)]
    if len(late) < 16:
        return
    band = np.median(late, 0).reshape(16, 8).mean(1)
    begin = heads[0].lane
    if not 1 <= begin <= 6 or np.mean(band[begin + 1 : 15 - begin]) < 14 or np.mean(band[:begin]) > -20:
        return
    return _shade(mid, phase.mean(1), a)


def _green(view, a, stop, speed):
    which = (view.times > a.time) & (view.times < stop)
    # Re-time the camera in distance units for the green plane.
    moving = view._replace(times=(view.times[which] - a.time) * speed, signal=view.signal[which])
    if len(moving.times) < 20:
        return False
    target = np.array([[(stop - a.time) * speed, 8, 5]])
    score = volume.line_score(moving, 0, a.lane + a.width / 2, 5, target, count=320)[0]
    return score[0] > 0.79 and score[1] > 0.86 and score[4] > 0.075


def _sustains(view, hits, start, stop):
    times = view.times
    selected = (times >= start + 0.15) & (times <= stop - 0.04)
    ticks = np.flatnonzero(selected & (np.diff(hits, prepend=hits[0]) > 0.5))
    if len(ticks) < 6:
        return False
    groups = np.split(ticks, np.flatnonzero(np.diff(times[ticks]) > 0.071) + 1)
    amounts = [hits[g[-1]] - hits[g[0] - 1] for g in groups]
    tip = np.diff(np.interp([stop - 0.018, stop + 0.071], times, hits))[0]
    return len(groups) >= 6 and np.mean(abs(np.array(amounts) - 4) < 0.25) > 0.73 and abs(tip - 3) < 0.25


def accelerated_sweep(result):
    """Revisit a wide closing chord when both SLIDE ends are uncertain."""
    from . import stops
    from .lettering import Scroll

    view = result.views
    markers = result.markers
    groups = fixed_groups(markers)
    for a in list(markers):
        if (
            a.kind not in ("ex", "tap")
            or a.air != "S"
            or a.air_height != 80
            or a.air_curve
            or a.timeline
            or a.exterior
            or a.inferred_duration
            or a.lane not in (0, 16 - a.width)
        ):
            continue
        chains = [
            ms
            for ms in groups.values()
            if abs(ms[0].time - a.time) < 0.009
            and ms[0].recovered_controls
            and not ms[0].exterior
            and not ms[0].timeline
        ]
        if len(chains) != 2 or any(
            len(ms) != 2 or ms[-1].air or ms[-1].timeline or ms[-1].confidence > 0.70 for ms in chains
        ):
            continue
        heads = sorted((ms[0] for ms in chains), key=lambda q: q.lane)
        left, right = heads
        if left.width != right.width or left.lane + left.width != 8 or right.lane != 8 or left.width >= 8:
            continue
        if a.width != left.lane:
            continue
        guess = chains[0][-1].time
        if abs(guess - chains[1][-1].time) > 0.018 or not 1.5 < guess - a.time < 7:
            continue
        streams = {m.stream for m in heads}
        if any(
            m is not a and a.time - 0.015 <= m.time <= guess + 0.01 and m.stream not in streams
            for m in markers
        ):
            continue
        if any(q.start < guess + 0.2 and a.time < q.resume for q in result.scrolls):
            continue
        hits = counter.sequence(view)
        if hits is None:
            continue
        raw = stops._frames(result.file, result.source, result.field, max(0, a.time - 0.35), guess + 0.32)
        if not raw:
            continue
        t, frames = raw
        found = _fast_cap(t, frames, guess)
        if not found:
            continue
        stop, speed = found
        if not _sustains(view, hits, a.time, stop) or not _green(view, a, stop, speed):
            continue
        width = _sweep(t, frames, a, stop, speed, heads)
        if not width:
            continue
        # Verify the gold starts on the frame just before they accelerate.
        idx = np.searchsorted(t, a.time - 0.005) - 1
        if idx < 0:
            continue
        y = round((a.time - t[idx]) * HZ)
        band = frames[idx, max(0, y - 4) : y + 4].astype("f")
        if not len(band):
            continue
        b, g, r = np.moveaxis(band, 2, 0)
        gold = (np.minimum(r, g) - b).reshape(len(band), 16, 8)[:, :, 2:6].mean(2).max(0)
        if min(gold[left.lane : 8 + right.width]) < 80:
            continue
        group = len(result.scrolls) + 2
        a.timeline = group
        a.air_curve = ((stop - a.time, 8 - width // 2, width, 80, True),)
        for ms in chains:
            head, tail = ms
            head.timeline = tail.timeline = group
            head.kind = "exslide"
            head.time = a.time
            head.recovered_controls = ()
            tail.time = stop
            tail.lane = 0 if head.lane < 8 else 8
            tail.width = 8
        for time, kind in [(a.time, "exhold"), (stop, "h_end")]:
            markers.append(Marker(time, left.lane, 2 * left.width, kind, 0.70, timeline=group))
        markers.sort(key=lambda m: (m.time, m.lane))
        result.scrolls += (Scroll(a.time, a.time, stop, 1.0, speed),)
