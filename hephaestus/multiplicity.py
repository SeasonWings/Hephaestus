"""Estimate SLIDE multiplicity at the two faces of a shared cap."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import expit

from . import counter, vision, volume
from .edges import Marker
from .projection import COL, HZ

# Relative times nearer the attachment have finer resolution.
RATE = 300
DELTA = np.r_[np.arange(-6, 50, 2), np.arange(50, 130, 4)]
XPOS = (np.arange(96) + 0.5) / 6 - 8
CENTERS = (np.arange(32) + 0.5) / 2


def evidence(small, items):
    ticks, lane, wide, direction = np.array(items).T
    n = len(items)
    # Interpolate relative columns for each patch. The fourth channel
    # identifies the cap and direction unambiguously.
    u = ticks[:, None] * 0.5 + direction[:, None] * DELTA - 0.25
    x = lane + 0.5 * wide
    xl = (x[:, None] + XPOS) * 8 - 0.5
    batch = []
    for i in range(0, n, 96):
        p = slice(i, i + 96)
        rows = np.rint(u[p]).astype("i4").clip(0, len(small) - 1)
        mat = small[rows]
        cols = np.rint(xl[p]).astype("i4")
        patch = mat[
            np.arange(len(mat))[:, None, None],
            np.arange(48)[None, :, None],
            cols[:, None, :].clip(0, 127),
        ]
        patch *= ((cols >= 0) & (cols < 128))[:, None, :, None]
        mask = np.zeros(patch.shape[:3], dtype="u1")
        z = np.where(abs(XPOS) < wide[p, None] * 0.5, 172, 38) + 28 * direction[p, None]
        mask[:] = z[:, None, :]
        mask[:, :4] = 0
        batch.append(np.concatenate((patch, mask[..., None]), axis=-1))
    return np.concatenate(batch)


def shrink(strip):
    return cv2.resize(strip[: len(strip) // 2 * 2], (128, len(strip) // 2), interpolation=cv2.INTER_AREA)


def key(m, direction):
    return round(m.time * HZ), m.lane, m.width, direction


def estimate(strip, markers):
    items = sorted(
        {
            key(m, -1 if m.kind == "s_end" else 1)
            for m in markers
            if m.kind in ("slide", "exslide", "s_end") and not m.exterior
        }
    )
    if not items:
        return {}
    model = vision._session("multiplicity")
    small = shrink(strip)
    out = {}
    for j in range(0, len(items), 48):
        keys = items[j : j + 48]
        x = evidence(small, keys).transpose(0, 3, 1, 2).astype("f") / 255
        a, heat = model.run(None, {"image": np.ascontiguousarray(x)})
        b, reverse = model.run(None, {"image": np.ascontiguousarray(x[:, :, :, ::-1])})
        probabilities = expit((a + b) / 2)
        masks = expit((heat + reverse[:, :, :, ::-1]) / 2)
        out.update((item, (p, m)) for item, p, m in zip(keys, probabilities, masks))
    return out


def _cutoff(t, frames, start, n):
    if n < 4 or n > 16 or 16 % n:
        return
    # Isolate an evenly spaced row of independent ridges before the cutoff.
    w = 16 // n
    x = (np.arange(n) + 0.5) * w - 8
    end = []
    rows = []
    for dt, image in zip(t, frames):
        if dt < start + 0.45:
            continue
        _, g, r = np.moveaxis(np.median(image[8:76], 0), 1, 0)
        power = g - 0.3 * r
        peaks = find_peaks(power, distance=6, prominence=16, height=132)[0]
        if len(peaks) < n:
            continue
        peaks = np.sort(peaks[np.argsort(-power[peaks])[:n]])
        if np.min(power[peaks]) < 128 or np.median(power[peaks]) < 158:
            continue
        pts = (peaks + 0.5) / COL
        ratio, mid = np.polyfit(x, pts, 1)
        if abs(mid - 8) > 0.14 or ratio < 0.62 or ratio > 1.026:
            continue
        if np.max(abs(pts - mid - ratio * x)) > 0.145:
            continue
        end.append(start + (dt - start) / ratio)
        rows.append(dt)
    if len(rows) < 4:
        return
    i = np.searchsorted(t, rows[-1])
    if i + 1 >= len(t) or np.median(frames[i + 1, :90, :, 0]) > 42:
        return
    a = np.asarray(end)[-4:]
    if np.std(a) > 0.033 or abs(np.median(a) - t[i]) > 0.050:
        return
    return float(np.clip(np.median(a), t[i], t[i + 1]))


def expand_chord(path, source, views, markers, predictions):
    """Require three independent observations before replacing a wide merged cap."""
    from .media import picture

    roots = {
        m.time: m
        for m in markers
        if m.kind.endswith("slide") and m.width == 16 and not m.exterior and not m.timeline
    }
    if not roots:
        return
    count = counter.sequence(views)
    if count is None:
        return
    serial = max((m.stream for m in markers), default=0)
    for start, a in roots.items():
        end = min((m.time for m in markers if m.time > start + 0.066), default=source.duration)
        if not 0.82 < end - start < 8:
            continue
        n = counter.layers(views.times, count, start, end)
        if n < 4 or n > 16 or 16 % n:
            continue
        cohort = [m for m in markers if abs(m.time - start) < 0.016 and m.kind.endswith("slide")]
        if len(cohort) >= n or any(m.width < 14 or m.air_curve or m.height_edits for m in cohort):
            continue
        if key(a, 1) not in predictions:
            continue
        votes, _ = predictions[key(a, 1)]
        if votes[min(n - 2, len(votes) - 1)] < 0.28:
            continue
        # Sample the unaveraged image before the disappearance of the band.
        grid = views.field.map(np.arange(80) / HZ / views.field.seconds, 16 * COL)
        frames = []
        with av.open(str(path)) as reader:
            reader.streams.video[0].cctx.thread_count = 2
            reader.seek(round(max(0, end - 2 + source.origin) * av.time_base))
            for frame in reader.decode(video=0):
                t = frame.time - source.origin
                if t < max(start + 0.16, end - 1.35):
                    continue
                if t > end + 0.10:
                    break
                frames.append((t, cv2.remap(picture(frame), *grid, cv2.INTER_LINEAR)))
        if not frames:
            continue
        onset = min(m.time for m in cohort)
        cutoff = _cutoff(np.array([q[0] for q in frames]), np.stack([q[1] for q in frames]), onset, n)
        if cutoff is None:
            continue
        # The blended plane can contain later, narrower ghost tails.
        # Remove only old automatic routes that started on this chord.
        streams = {m.stream for m in cohort if m.recovered_controls and m.stream}
        if any(m.stream and m.stream not in streams for m in cohort):
            continue
        remove = set(map(id, cohort))
        for z in markers:
            if z.stream in streams:
                remove.add(id(z))
            if abs(z.time - start) < 0.02 and z.lane == a.lane and z.width == a.width:
                if z.kind in ("tap", "ex"):
                    z.time = onset
                if z.kind.endswith("hold") and not any(
                    q.kind == "h_end" and q.width == z.width and start < q.time < end + 0.025
                    for q in markers
                ):
                    remove.add(id(z))
        markers[:] = [m for m in markers if id(m) not in remove]
        for pos in range(0, 16, 16 // n):
            serial += 1
            markers.append(Marker(onset, 0, 16, a.kind, 0.74, stream=serial, recovered_controls=()))
            markers.append(Marker(cutoff, pos, 16 // n, "s_end", 0.72, stream=serial))
    markers.sort(key=lambda m: (m.time, m.lane))


def _intervals(ms, ev):
    starts = defaultdict(list)
    ends = defaultdict(list)
    for m in ms:
        if m.stream or m.exterior or m.inferred_duration or m.timeline or m.height_edits or m.air_curve:
            continue
        if m.kind.endswith("slide"):
            starts[round(m.time * HZ / 2)].append(m)
        elif m.kind == "s_end":
            ends[round(m.time * HZ / 2)].append(m)
    for i, roots in starts.items():
        for a in roots:
            if a.width < 2 or a.width > 7 or key(a, 1) not in ev or ev[key(a, 1)][0][0] < 0.55:
                continue
            for j, tails in ends.items():
                if j - i < 50 or j - i > 720:
                    continue
                overlaps = [m for m in roots if m.lane < a.lane + a.width and m.lane + m.width > a.lane]
                if a is not max(overlaps, key=lambda m: m.width):
                    continue
                if any(m.lane + m.width > a.lane + a.width or m.lane < a.lane for m in overlaps):
                    continue
                if any(
                    m.kind in ("s_step", "s_end", "slide", "exslide")
                    and m.lane < a.lane + a.width
                    and m.lane + m.width > a.lane
                    and i + 4 < round(m.time * HZ / 2) < j - 5
                    for m in ms
                ):
                    continue
                faces = [m for m in tails if m.lane < a.lane + a.width and m.lane + m.width > a.lane]
                if not faces:
                    continue
                b = next((m for m in faces if m.lane == a.lane and m.width == a.width), None)
                if b is None:
                    if len(overlaps) < 2 or len(faces) < 2:
                        continue
                    if (
                        min(m.lane for m in faces) > a.lane
                        or max(m.lane + m.width for m in faces) < a.lane + a.width
                    ):
                        continue
                    b = replace(faces[0], lane=a.lane, width=a.width)
                yield a, overlaps, b, faces


def _templates(total, base):
    # Compare temporal changes of the luminous axes and blue envelopes.
    x = (np.arange(total * 16 + 36) + 0.5) / 16 - 1.125
    period = np.arange(64) / 64
    bands = []
    for mode in [0, 1, 2]:
        n = total - base + 1 if mode == 1 else 1
        width = base if mode == 1 else total - 1
        stretch = 1 if mode == 1 else 0.5
        centerline = []
        attenuation = []
        for lag in [0, 1] if mode == 2 else [0]:
            sweep = 2 * abs((period + lag) % (2 if mode == 2 else 1) / (2 if mode == 2 else 1) - 0.5)
            if mode == 1:
                sweep = 1 - sweep
            offset = sweep[:, None] * stretch
            for j in range(n):
                center = (total - n + 1) / 2 + j
                for sign in [-1, 1]:
                    d = abs(x[None, :] - center - sign * offset)
                    centerline.append(np.exp(-0.5 * (d / 0.135) ** 2))
                    attenuation.append(expit((width / 2 - d - 0.08) / 0.083))
        glow = np.max(centerline, 0)
        shape = np.sum(attenuation, 0)
        bands.append(np.stack((glow, shape), 0))
    return np.stack(bands, 0)


def _guess(f, a, b, roots):
    x0 = a.lane
    total = a.width
    base = min(m.width for m in roots)
    if total < 3 or base < 2:
        return
    start = a.time
    duration = b.time - start
    time = (np.arange(1024) + 0.5) / 1024
    left = x0 * 16 - 18
    right = (x0 + total) * 16 + 18
    cols = np.arange(left, right)
    valid = (cols >= 0) & (cols < 256)
    t = np.rint((start + time * duration) * HZ).astype(int)
    if t[0] < 0 or t[-1] >= len(f):
        return
    frame = f[t[:, None], cols[None, :].clip(0, 255)]
    blue, g, r = np.moveaxis(frame.astype("f"), 2, 0)
    val = np.stack((g - 0.17 * r, np.minimum(blue, g) - r))
    signal = val - gaussian_filter1d(val, 36, axis=1)
    window = np.hanning(len(t))
    observed = 2 * np.fft.rfft(signal * window[None, :, None], axis=1) / len(t)
    strength = np.linalg.norm(observed[:, :, valid], axis=(0, 2)) / np.sqrt(valid.sum() * 2)
    i = np.argmax(strength[1:]) + 1
    if not 8 <= i < 128 or strength[i] < 1.85:
        return
    wave = _templates(total, base)
    amps = np.fft.rfft(wave, axis=2) / wave.shape[2]
    q = observed[:, i, :] * np.exp(-1j * np.pi * i / 1024)
    # Compare first and second harmonic of the same spatial pattern.
    pick = amps[:, :, 1, :]
    phase = (np.arange(-18, 19)) / 96
    vals = []
    for mode in range(len(pick)):
        w = 0.3 * pick[mode, 1] + pick[mode, 0] * 1.3
        h = 0.3 * amps[mode, 1, 2, :] + amps[mode, 0, 2, :] * 1.3

        def corr(z, l):
            a = (z[0] * 0.75 + z[1] * 0.25)[valid]
            c = l[valid]
            return np.sum(a * c.conj()) / max(np.linalg.norm(a) * np.linalg.norm(c), 1.0e-6)

        c0 = corr(q, w)
        c1 = corr(observed[:, 2 * i, :] * np.exp(-2j * np.pi * i / 1024), h)
        rot = np.exp(2j * np.pi * phase)
        rating = np.real(c0 * rot + 0.22 * c1 * rot**2)
        sel = int(rating.argmax())
        vals.append((rating[sel], phase[sel]))
    match = int(np.argmax([q[0] for q in vals]))
    return i, round(float(strength[i]), 1), match, np.round(vals, 3)


def _evidence(f, a, b, roots, counterdata):
    shape = _guess(f, a, b, roots)
    if not shape:
        return
    count, intensity, mode, detail = shape
    dt = b.time - a.time
    if intensity < 3.1 or not 18 < count / dt < 74:
        return
    quality, phase = detail[mode]
    if quality < (0.225 if mode == 2 else 0.3) or abs(phase) > 0.156:
        return
    if mode == 2 and (intensity > 9 or a.width != 3 or count % 2 or roots != [a]):
        return
    if mode != 1 and len(roots) > 1:
        return
    n0 = min(m.width for m in roots) if mode == 1 else a.width
    if mode == 1 and (a.lane < 1 or a.lane + a.width >= 16):
        return
    voices = 2 * (a.width - n0 + 1) if mode != 2 else 4
    if counterdata is not None:
        t, c = counterdata
        pulse = np.diff(c)[(t[1:] > a.time + 0.056) & (t[1:] < a.time + 0.155)]
        if not len(pulse) or sum(pulse) < voices - 0.3:
            return
    return count, mode, n0, phase, quality


def _voices(a, b, shape, tails, clk):
    count, mode, wd, phase, _ = shape
    dt = b.time - a.time
    period = dt / count
    offset = phase * period + 0.001
    grid = False
    if clk.snap_window > 0 and mode != 1:
        first = round(clk.tick(a.time) / 30) * 30
        last = round(clk.tick(b.time) / 30) * 30
        margin = (
            0.009
            if any(
                start < a.time < start + size or start < b.time < start + size
                for start, size, _, _ in clk.frame_shift
            )
            else 0.004
        )
        if max(abs(clk.tick(a.time) - first), abs(clk.tick(b.time) - last)) < margin * clk.bpm * 8:
            grid = True
            a = replace(a, time=clk.recording_time(first))
            b = replace(b, time=clk.recording_time(last))
            origin = first
            timebase = clk.bpm * 8
            offset = 0.0
            dt = (last - first) / timebase
            period = dt / count
    slim = any(m.width == wd - 1 for m in tails)
    for x0 in range(a.lane, a.lane + a.width - wd + 1):
        for sign in (-1, 1):
            for delay in [0, 1] if mode == 2 else [0]:
                head = replace(a, lane=x0, width=wd)
                controls = []

                def add(k, x, w, controls=controls):
                    when = clk.recording_time(origin + float(k) * timebase) if grid else a.time + float(k)
                    if a.time + 0.001 < when < b.time - 0.001:
                        controls.append(Marker(when, x, w, "control", 0))

                if mode == 1:
                    for j in range(count):
                        add((j + 0.5) * period + offset, x0 + sign * (-1) ** j, wd)
                    end = replace(b, lane=x0, width=wd)
                else:
                    w0 = wd - 1

                    def pos(s, x0=x0):
                        return x0 + int(s > 0)

                    add(min(period * 0.24, 0.003), pos(sign), w0)
                    last = sign
                    for j in range(1 + delay, count, 1 if mode == 0 else 2):
                        last = -last
                        add(period * j + offset, pos(last), w0)
                    if slim:
                        end = replace(b, lane=pos(-last), width=w0)
                    else:
                        add(
                            dt - min(period * 0.2, 0.003),
                            pos(-last),
                            w0,
                        )
                        end = replace(b, lane=x0, width=wd)
                yield head, controls, end


def oscillations(strip, markers, views, predictions, clock):
    """Decode rapidly alternating coincident strands from the spatial phase of the ripple."""
    count = counter.sequence(views)
    if count is None:
        return
    serial = max((m.stream for m in markers), default=0)
    taken = set()
    extra = []
    for a, roots, b, tails in _intervals(markers, predictions):
        if any(id(m) in taken or m.air or m.timeline for m in roots + tails):
            continue
        proposal = _evidence(strip, a, b, roots, (views.times, count))
        if not proposal:
            continue
        expanded = list(_voices(a, b, proposal, tails, clock))
        if not expanded:
            continue
        for head, controls, end in expanded:
            serial += 1
            head.stream = end.stream = serial
            head.recovered_controls = tuple((m.time - head.time, m.lane, m.width) for m in controls)
            extra.extend((head, end))
        taken.update(map(id, roots + tails))
    if taken:
        markers[:] = [m for m in markers if id(m) not in taken] + extra
        markers.sort(key=lambda m: (m.time, m.lane))
        bridge_ripples(strip, markers, views, clock, count)


def _gaps(markers):
    rows = []
    recognized = set()
    for m in markers:
        if m.timeline or m.exterior or not (m.kind.endswith("slide") or m.kind in ("s_end", "s_step")):
            continue
        if not rows or m.time - rows[-1][0].time > 0.025:
            rows.append([])
        rows[-1].append(m)
        if (
            m.stream
            and m.recovered_controls
            and len(m.recovered_controls) >= 9
            and 2 <= m.width <= 6
            and all(abs(x - m.lane) <= 1 for _, x, _ in m.recovered_controls)
        ):
            recognized.add(m.stream)
    if len(recognized) < 2:
        return
    anchors = [m.time for m in markers if m.stream in recognized]
    for left, right in pairwise(rows):
        if any(q.stream in recognized and q.kind.endswith("slide") for q in left):
            continue
        if not 0.17 < right[0].time - left[0].time < 1.33 or not any(
            abs(t - left[0].time) < 1.43 for t in anchors
        ):
            continue
        starts = [q for q in left if q.kind.endswith("slide") and not q.stream]
        ends = [q for q in right if q.kind in ("s_end", "s_step") and not q.stream]
        if len(starts) > 1 or len(ends) > 1 or not (starts or ends):
            continue
        sample = (starts or ends)[0]
        if not 2 <= sample.width <= 6:
            continue
        a = starts[0] if starts else Marker(left[0].time, sample.lane, sample.width, "slide", 0.62)
        b = ends[0] if ends else Marker(right[0].time, sample.lane, sample.width, "s_end", 0.62)
        if a.air or b.air in ("S", "H") or a.lane != b.lane or a.width not in (b.width, b.width + 1):
            continue
        yield a, b, starts + ends


def bridge_ripples(strip, markers, views, clock, count):
    """Find a missing boundary between measured ripples, including a skipped frame."""
    extra = []
    removed = set()
    serial = max(m.stream for m in markers)
    for a, b, sources in _gaps(markers):
        first = round(clock.tick(a.time) / 60) * 60
        last = round(clock.tick(b.time) / 60) * 60
        start, end = clock.recording_time(first), clock.recording_time(last)
        if max(abs(start - a.time), abs(end - b.time)) > 0.015:
            continue
        if a.width != b.width:
            a = replace(a, width=b.width, kind="slide", confidence=0.59)
        duration = (last - first) / (clock.bpm * 8)
        # A phase jump can spoil the FFT if the beginning and end of the
        # image are on different clocks. Check both sides of the gap.
        for t in (start, end - duration):
            head = replace(a, time=t)
            shape = _evidence(strip, head, replace(b, time=t + duration), [head], (views.times, count))
            if shape and shape[1] != 1 and shape[0] >= 12 and (last - first) % shape[0] == 0:
                break
        else:
            continue
        a = replace(a, time=start)
        b = replace(b, time=end, kind="s_end")
        for i, (head, controls, tail) in enumerate(_voices(a, b, shape, [b], clock)):
            serial += 1
            head.stream = tail.stream = serial
            head.recovered_controls = tuple((m.time - head.time, m.lane, m.width) for m in controls)
            if i:
                tail.air = ""
                tail.air_confidence = 0.0
                tail.air_height = None
            extra.extend((head, tail))
        removed.update(map(id, sources))
    if extra:
        markers[:] = [m for m in markers if id(m) not in removed] + extra
        markers.sort(key=lambda m: (m.time, m.lane))


def _fan_centers(strip, start, end, origin=8):
    """Read the narrow end of a fan where the individual crests separate."""
    detections = defaultdict(list)
    for u in np.arange(0.86, 0.981, 0.014):
        j = round((start + (end - start) * u) * HZ)
        if not 1 <= j < len(strip) - 1:
            return
        _, green, red = strip[j - 1 : j + 2].mean(0).T
        light = green - 0.33 * red
        peaks = find_peaks(light, prominence=18, height=158, distance=6)[0]
        if 2 <= len(peaks) <= 16 and np.median(light[peaks]) >= 175:
            detections[len(peaks)].append(origin + ((peaks + 0.5) / COL - origin) / u)
    samples = max(detections.values(), key=len, default=[])
    if len(samples) < 5:
        return
    centers = np.rint(2 * np.median(samples, 0)) / 2
    error = np.abs(samples - centers).mean(0)
    if (
        error.mean() > 0.145
        or error.max() > 0.215
        or (origin == 8 and np.any(centers + centers[::-1] != 16))
        or np.diff(centers).min() < 1
        or centers[0] < 0.5
        or centers[-1] > 15.5
    ):
        return
    # Verify the straight approaches all the way through the merged body.
    u = np.linspace(0.11, 0.87, 88)
    rows = np.rint(HZ * (start + u * (end - start))).astype(int)
    x = np.rint((origin + (centers - origin) * u[:, None]) * COL - 0.5).astype(int)
    pixels = strip[rows[:, None], x]
    if ((pixels[:, :, :2].min(2) > 148).mean(0) < 0.87).any():
        return
    return centers


def _fan_rows(markers):
    table = defaultdict(list)
    for m in markers:
        if (m.kind.endswith("slide") or m.kind in ("s_step", "s_end")) and not (
            m.exterior or m.timeline or m.inferred_duration
        ):
            table[round(m.time * 250)].append(m)
    previous = []
    for _, row in sorted(table.items()):
        starts = [m for m in row if m.kind.endswith("slide")]
        tails = [m for m in row if m.kind == "s_end"]
        when = float(np.median([m.time for m in row]))
        if previous:
            first = previous[0]
            # The two ends of a bloom can look like independent heads.
            if (
                len(starts) == 1
                and when - first.time < 0.028
                and not tails
                and _same_position(starts[0], first)
            ):
                previous.extend(starts)
                continue
            if (
                0.175 < when - first.time < 3.1
                and (len(tails) >= 2 or (starts and not tails))
                and not any(m.kind == "s_step" for m in row)
            ):
                yield previous, tails, starts, when
        previous = starts


def _same_position(a, b):
    return a.lane == b.lane and a.width == b.width


def linear_fans(strip, markers, views):
    """Separate shared heads before solving general SLIDE connections."""
    serial = max((m.stream for m in markers), default=0)
    count = counter.sequence(views)
    removed = set()
    extra = []
    for heads, tails, following, end in _fan_rows(markers):
        a = heads[0]
        if a.width < 5 or any(q.straight_fan for q in heads):
            continue
        blended = all(m.recovered_controls is not None for m in heads)
        if not blended and any(not _same_position(a, m) for m in heads):
            continue
        if abs(a.lane + a.width * 0.5 - 8) > 0.61:
            continue
        centers = _fan_centers(strip, a.time, end)
        if centers is None:
            continue
        voices = len(centers)
        width = a.width
        kind = a.kind
        if blended:
            # The specular flare can shorten a full-width EX head at one edge.
            if width < 14 or max(m.lane + m.width for m in heads) < 15:
                continue
            y = round(a.time * HZ)
            band = strip[max(0, y - 6) : y + 6]
            # The simultaneous AIR arrows can darken the middle. Look
            # for lit bevels at both shoulders and across the inner columns.
            bright = band[:, :, :2].max((0, 2)).reshape(16, COL) > 175
            if min(bright[0].mean(), bright[-1].mean()) < 0.8 or bright.mean() < 0.8:
                continue
            width = 16
            if (
                np.max(((band[:, :, 0] < 149) & (band[:, :, 1] > 168) & (band[:, :, 2] > 181)).mean(1))
                > 0.43
            ):
                kind = "exslide"
        if width % 2:
            continue
        by_x = {m.lane + m.width * 0.5: m for m in tails}
        if len(by_x) != len(tails) or any(x not in centers for x in by_x):
            continue
        if count is not None:
            votes = np.diff(count[(views.times >= a.time + 0.05) & (views.times < end - 0.018)])
        else:
            votes = np.empty(0)
        if not tails:
            # A second cap masks the cut. Require both image and counter
            # confirmation before supplying the hidden release row.
            if (
                not following
                or np.any(np.diff(centers) != 2)
                or np.any(centers % 1)
                or np.sum(abs(votes - voices) < 0.2) < 3
                or centers[0] - 1 < following[0].lane
                or centers[-1] + 1 > following[0].lane + following[0].width
            ):
                continue
            ends = [Marker(end, int(x - 1), 2, "s_end", 0.67) for x in centers]
        else:
            if voices < 4:
                continue
            if len(tails) != voices:
                if (
                    len(tails) < voices / 2
                    or np.any(centers % 1 != 0.5)
                    or not all(q.air == "S" and q.width == 1 for q in tails)
                ):
                    continue
                ends = [
                    by_x.get(x) or Marker(end, int(x), 1, "s_end", 0.66, "S", 0.59, air_height=80)
                    for x in centers
                ]
            else:
                ends = [by_x[x] for x in centers]
            if (
                voices % 2
                and 8 in by_x
                and by_x[8].air == "H"
                and np.sum(abs(votes - voices - 1) < 0.2) >= 3
                and by_x[8].width == 2 * min(q.width for q in tails)
            ):
                ends.append(by_x[8])
        streams = {m.stream for m in heads + tails if m.stream}
        if streams and any(m not in heads and m not in tails for m in markers if m.stream in streams):
            continue
        removed.update(map(id, heads + tails))
        for q in ends:
            serial += 1
            extra.append(
                Marker(
                    a.time,
                    8 - width // 2,
                    width,
                    kind,
                    min(a.confidence, 0.73),
                    stream=serial,
                    straight_fan=True,
                )
            )
            extra.append(replace(q, stream=serial))
    if removed:
        markers[:] = [m for m in markers if id(m) not in removed] + extra
        markers.sort(key=lambda m: (m.time, m.lane))


def _breathing_pair(strip, a, b, clock):
    """Separate two symmetric bands that alternate between a pinch and a split."""
    lo, hi = round(a.time * HZ) + 15, round(b.time * HZ) - 15
    if lo < 0 or hi >= len(strip) or hi - lo < HZ // 2:
        return
    side = 8 * COL
    f = strip[lo:hi]
    blue, green, red = np.moveaxis(np.minimum(f[:, :side], f[:, ::-1][:, :side]).astype("f"), 2, 0)
    power = green - 0.35 * red - 0.12 * blue
    crest = (power.argmax(1) + 0.5) / COL
    # Positive displacement measures the left boundary when the two
    # centers coincide. Negative displacement measures their separation
    # when the outer boundaries remain on the field edges.
    edge = ((blue > 91) & (blue > 0.8 * red)).argmax(1) / COL - 0.22
    signal = np.where(crest < 7.65, crest - 8, np.maximum(0, edge))
    good = np.where(crest < 7.65, power.max(1) > 142, power[:, -4:].max(1) > 127)
    if good.mean() < 0.72:
        return
    idx = np.arange(len(signal))
    smooth = median_filter(np.interp(idx, idx[good], signal[good]), 9)
    peaks = find_peaks(abs(smooth), height=1, prominence=1.7, distance=42)[0]
    if not 2 <= len(peaks) <= 25 or not np.any(smooth[peaks] < -1.0):
        return
    t = (np.arange(lo, hi) + 0.5) / HZ
    tips = []
    for j in peaks:
        section = slice(max(0, j - 28), j + 29)
        tx, y = t[section] - t[j], smooth[section]

        def error(params, times=tx, data=y):
            h, u, p, q = params
            return h + (times - u) * np.where(times < u, p, q) - data

        sign = np.sign(smooth[j])
        fit = least_squares(error, [smooth[j], 0, 31 * sign, -31 * sign], loss="soft_l1", f_scale=0.12)
        h, u, p, q = fit.x
        if h * p <= 0 or h * q >= 0 or not 1 < abs(h) < 7.72:
            return
        tips.append((t[j] + u, h, p, q))
    times, height, up, down = np.array(tips).T
    knots = np.column_stack((times, times - height / down)).ravel()
    knots[1:-1:2] = (knots[1:-1:2] + times[1:] - height[1:] / up[1:]) / 2
    values = np.where(height < 0, np.rint(height * 2) / 2, np.rint(height))
    values = np.r_[0, np.column_stack((values, np.zeros_like(values))).ravel()]
    if np.min(np.diff(np.r_[a.time, knots])) < 0.025 or knots[-1] > b.time + 0.031:
        return

    def residual(q):
        return np.interp(t[good], np.r_[a.time, q], values) - signal[good]

    fit = least_squares(
        residual, knots, loss="soft_l1", f_scale=0.124, bounds=(knots - 0.025, knots + 0.025)
    )
    grid = [clock.recording_time(round(clock.tick(time) / 60) * 60) for time in fit.x]
    if np.mean(abs(residual(grid))) > 0.21 or any(y <= x for x, y in pairwise([a.time, *grid])):
        return
    if grid[-1] > b.time + 0.005:
        return
    left = [
        (float(time - a.time), int(max(0, v)), int(16 - abs(v) * 2))
        for time, v in zip(grid, values[1:], strict=True)
        if time < b.time - 0.003
    ]
    return tuple(left), tuple((dt, 16 - x - w, w) for dt, x, w in left)


def _step_pair(strip, head, steps, end):
    """A fixed centerline under another ribbon with many near-instant jumps."""
    if len(steps) < 9 or any(m.width < 6 or m.air or m.stream for m in steps):
        return
    intervals = [head, *steps, end]
    gaps = np.diff([m.time for m in intervals])
    if min(gaps) < 0.04 or max(gaps) > 0.21:
        return
    support = []
    widths = []
    controls = []
    for a, b in pairwise(intervals):
        sample = strip[round(a.time * HZ) + 8 : round(b.time * HZ) - 9]
        if len(sample) < 4:
            return
        blue, green, red = sample.mean(0).T
        signal = green - 0.4 * red
        if a is head:
            lit = np.flatnonzero(blue > 63)
            if not len(lit):
                return
            left = round(lit[0] / COL)
            width = round((lit[-1] + 1 - lit[0]) / COL)
            if not 0 <= left < left + width <= 16 or abs(left + width / 2 - 8) < 0.5:
                return
            controls.append((0.005, left, width))
        else:
            left, width = a.lane, a.width
            u = ((a.time + b.time) / 2 - head.time) / (end.time - head.time)
            grad = gaussian_filter1d(blue, 2.25, order=1)
            edges = (grad - grad[::-1]) / 2
            x = np.arange(1, 8)[:, None] * (1 - u) + np.linspace(-0.15, 0.43, 14)
            widths.append(edges[np.rint(x * COL - 0.5).astype(int)].max(1).clip(min=0))
        i = int((left + width / 2) * COL)
        if abs(i - 8 * COL) >= COL / 2:
            peaks = [signal[p - 3 : p + 3].max() - signal[[p - 7, p + 7]].mean() for p in (i, 8 * COL)]
            support.append(min(peaks) > 18)
        if (left, width) != (b.lane, b.width):
            controls.append((b.time - head.time - 0.003, left, width))
    if len(support) < 7 or np.mean(support) < 0.82:
        return
    # The extra edges expand symmetrically from one of the seven centered
    # integer spans. Demand a measurable lead over the next best fit.
    scores = np.mean(widths, 0)
    best = np.argsort(scores)
    if scores[best[-1]] < 4 or scores[best[-1]] < 1.10 * scores[best[-2]]:
        return
    lane = int(best[-1] + 1)
    return tuple(controls), ((0.003, lane, 16 - 2 * lane),)


def shared_bands(strip, markers, views, clock):
    """Keep coincident full-field caps editable as two independent paths."""
    visual = [m for m in markers if m.kind.endswith("slide") or m.kind in ("s_end", "s_step")]
    serial = max((m.stream for m in markers), default=0)
    extra = []
    hits = None
    for i, a in enumerate(visual):
        if not a.kind.endswith("slide") or a.width != 16 or a.stream or a.exterior or a.timeline:
            continue
        steps = []
        for b in visual[i + 1 :]:
            if b.time < a.time + 0.01:
                continue
            if b.time - a.time > 7 or b.stream or b.exterior or b.timeline:
                break
            if b.kind == "s_step":
                if steps and abs(b.time - steps[-1].time) < 0.01:
                    if b.confidence > steps[-1].confidence:
                        steps[-1] = b
                else:
                    steps.append(b)
                continue
            if b.kind != "s_end" or b.width != 16 or b.air_curve or b.time - a.time < 0.48:
                break
            if steps:
                curves = _step_pair(strip, a, steps, b)
            else:
                if hits is None:
                    hits = counter.sequence(views)
                if counter.layers(views.times, hits, a.time, b.time) != 2:
                    break
                curves = _breathing_pair(strip, a, b, clock)
            if curves:
                serial += 1
                a.stream = b.stream = serial
                for q in steps:
                    q.stream = serial
                a.recovered_controls = curves[0]
                serial += 1
                other = replace(b, stream=serial, confidence=0.66)
                if b.air in ("H", "S"):
                    other.air = ""
                    other.air_confidence = 0
                    other.air_height = None
                extra.extend(
                    [replace(a, stream=serial, recovered_controls=curves[1], confidence=0.66), other]
                )
            break
    if extra:
        markers.extend(extra)
        markers.sort(key=lambda m: (m.time, m.lane))


def _taper(strip, start, stop, lane):
    """Measure both outside edges where the AIR stem obscures the centerline."""
    phase = np.linspace(0.16, 0.86, 49)
    y = np.rint((start + phase * (stop - start)) * HZ).astype(int)
    x = lane * COL
    # Work from the unlit edge towards the center on both sides.
    blue = strip[y, :, 0].astype(float)
    side = np.minimum(blue, blue[:, ::-1])
    light = side[:, x + 4 : x + COL].mean(1)
    if np.median(light) < 45:
        return
    band = side[:, x - COL - 5 : x + COL]
    present = band > np.maximum(10, 0.14 * light[:, None])
    edge = (x - COL - 5 + 0.5 + present.argmax(1)) / COL
    choices = np.arange(0.25, 1.01, 0.125)
    model = (lane - 1) + np.minimum(1, phase / choices[:, None])
    loss = np.mean(np.minimum(abs(edge - model), 0.5), 1)
    j = loss.argmin()
    if loss[j] > 0.12 or np.ptp(np.quantile(edge, [0.05, 0.95])) < 0.45:
        return
    return float(choices[j])


def nested_starts(strip, markers, views, bars):
    """Separate a red TAP inside a blue cap before a full-width changeover."""
    rows = defaultdict(list)
    for m in markers:
        rows[m.time].append(m)
    serial = max((m.stream for m in markers), default=0)
    count = None
    for t, row in rows.items():
        heads = [
            m
            for m in row
            if m.kind == "tap"
            and m.air == "S"
            and m.air_height == 80
            and m.stem_confidence > 0.92
            and 2 * m.lane + m.width == 16
            and 2 <= m.width <= 10
        ]
        if len(heads) != 1:
            continue
        a = heads[0]
        if any(
            m.exterior
            or m.stream
            or m.timeline
            or m.air_curve
            or m.height_edits
            or m.kind not in ("tap", "slide", "hold")
            or m.lane < a.lane - 1
            or m.lane + m.width > a.lane + a.width + 1
            or (m is not a and m.air)
            for m in row
        ):
            continue
        outer = {(m.lane, m.width) for m in row if m.kind == "slide" and m.confidence > 0.65}
        if not {(a.lane - 1, a.width + 1), (a.lane, a.width + 1)} <= outer:
            continue
        # The blue lip must continue on both sides of the inner TAP.
        y = round(t * HZ)
        if y < 2:
            continue
        line = strip[y - 2 : y + 2].astype(float)
        if (
            min(
                (line[:, x + 3 : x + COL - 3, 0] - line[:, x + 3 : x + COL - 3, 2]).mean(1).max()
                for x in ((a.lane - 1) * COL, (a.lane + a.width) * COL)
            )
            < 75
        ):
            continue
        stops = [
            u
            for u, group in rows.items()
            if 0.36 < u - t < 3.6
            and len(group) >= 2
            and all(q.kind == "exslide" and q.width == 16 and q.stream for q in group)
            and any(
                abs(b.time - u) < 0.009
                and 2 * b.lane + b.width == 16
                and b.width < a.width
                and abs(b.level - 5) < 0.12
                and b.confidence > 0.9
                for b in bars
            )
        ]
        if len(stops) != 1:
            continue
        u = stops[0]
        if any(t < stamp < u for stamp in rows):
            continue
        if count is None:
            count = counter.sequence(views)
        if count is None:
            return
        ts = views.times
        i, j = np.searchsorted(ts, [t + 0.1, u - 0.02])
        diff = np.diff(count[i:j])
        if np.sum(abs(diff - 2) < 0.1) < 3:
            continue
        bend = _taper(strip, t, u, a.lane)
        if bend is None:
            continue
        serial += 1
        controls = (((u - t) * bend, a.lane, a.width),) if bend < 1 else ()
        start = Marker(
            t, a.lane - 1, a.width + 2, "slide", 0.76, stream=serial, recovered_controls=controls
        )
        end = Marker(u, a.lane, a.width, "s_end", 0.69, stream=serial)
        markers[:] = [m for m in markers if m.time != t] + [a, start, end]
        markers.sort(key=lambda m: (m.time, m.lane))


def edge_fans(strip, markers, views, bars):
    """Separate a wide edge head into rays with individually visible tips."""
    rows = defaultdict(list)
    heads = []
    for m in markers:
        if m.exterior or m.timeline or m.stream or m.inferred_duration or m.air_curve or m.height_edits:
            continue
        if m.kind == "s_end":
            rows[m.time].append(m)
        elif (
            m.kind.endswith("slide")
            and m.branch_confidence > 0.90
            and m.confidence > 0.9
            and m.width >= 3
            and m.lane in (0, 16 - m.width)
            and m.recovered_controls is None
        ):
            heads.append(m)
    serial = max((m.stream for m in markers), default=0)
    for end, row in rows.items():
        tips = sorted([m for m in row if m.width == 1], key=lambda m: m.lane)
        n = len(tips)
        if (
            n < 3
            or tips[0].lane not in (0, 16 - n)
            or any(b.lane != a.lane + 1 for a, b in pairwise(tips))
        ):
            continue
        side = tips[0].lane
        candidates = [
            m
            for m in heads
            if 0.23 < end - m.time < 3.25 and (m.lane == 0) == (side == 0) and m.width >= n
        ]
        if not candidates:
            continue
        a = max(candidates, key=lambda m: m.time)
        origin = a.lane + a.width / 2
        if origin == 8:
            continue
        centers = _fan_centers(strip, a.time, end, origin)
        if centers is None or not np.array_equal(centers, np.arange(side, side + n) + 0.5):
            continue
        # Only accept a single common cap when its entire width supports
        # the same AIR action, with a coherent green rail between the two.
        shared = [m for m in row if (m.lane, m.width, m.air) == (side, n, "S") and m.air_height == 80]
        if len(row) != n + len(shared) or len(shared) > 1:
            continue
        tail = None
        if shared:
            bar = next(
                (
                    q
                    for q in sorted(bars, key=lambda q: q.time)
                    if 0.16 < q.time - end < 2.5
                    and (q.lane, q.width) == (side, n)
                    and abs(q.level - 5) < 0.16
                    and q.confidence > 0.8
                ),
                None,
            )
            if bar is None:
                continue
            mid = side + n / 2
            strength = volume.line_score(views, end, mid, 5.0, np.array([[bar.time, mid, 5.0]]))[0]
            if strength[0] < 0.68 or strength[1] < 0.80:
                continue
            tail = bar.time
        elif any(m.air for m in tips):
            continue
        # Reject an extra EXSLIDE hypothesis only when a complete, high
        # confidence EX parent at that exact position already owns its AIR.
        drop = set(map(id, [a, *row]))
        if shared:
            for p in markers:
                if (
                    p.kind != "exslide"
                    or p.confidence > 0.65
                    or p.air
                    or p.timeline
                    or p.stream
                    or p.exterior
                    or p.inferred_duration
                    or p.recovered_controls is not None
                    or not a.time < p.time < end
                ):
                    continue
                if any(m.kind in ("s_step", "s_end") and p.time < m.time < end for m in markers):
                    continue
                if any(
                    m.time == p.time
                    and m.kind == "ex"
                    and m.air
                    and m.confidence > 0.92
                    and _same_position(m, p)
                    for m in markers
                ):
                    drop.add(id(p))
        markers[:] = [m for m in markers if id(m) not in drop]
        heads.remove(a)
        for i, m in enumerate(tips):
            serial += 1
            head = replace(a, straight_fan=True, stream=serial, recovered_controls=())
            if tail is not None:
                # The last distinct one-column pose sits just before
                # the common tip. Keep one C2S tick between the two.
                head.recovered_controls = ((end - a.time - 2 / HZ, m.lane, 1),)
                if not i:
                    m = replace(shared[0], air_curve=((float(tail - end), side, n, 80, False),))
                else:
                    m = replace(
                        shared[0], air="UC", air_height=None, stem_confidence=0, air_confidence=0.66
                    )
            markers.extend([head, replace(m, stream=serial)])
        markers.sort(key=lambda m: (m.time, m.lane))
