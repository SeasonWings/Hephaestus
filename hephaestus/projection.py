"""Project perspective ground pixels to (predicted judgement time, logical column)."""

from dataclasses import dataclass

import av
import cv2
import numpy as np

from .media import picture, read_frame

HZ = 600
COL = 16
WIDTH = COL * 16
# Priors for the full-screen cabinet capture, at 1280 x 720.
CENTER = 639.86
SLOPE = 0.067503
BASE = 3.8707


@dataclass
class Field:
    cx: float
    base: float
    slope: float
    judge_y: float
    seconds: float
    fit_px: float
    tracks: int

    def map(self, q, width, air=False):
        y = (self.judge_y + self.base / self.slope) / (q + 1) - self.base / self.slope
        pitch = self.base + self.slope * y
        x = self.cx + pitch[:, None] * ((np.arange(width) + 0.5) * 16 / width - 8)
        if air:
            # Separate plane at the standard AIR-ACTION height.
            y = 0.75 * (y + self.base / self.slope) - self.base / self.slope - 8
        return cv2.convertMaps(
            x.astype("f"), np.broadcast_to(y[:, None], x.shape).astype("f"), cv2.CV_16SC2
        )


def calibrate(path, source, speed):
    frame = read_frame(path, 0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rows = gray[660:676, 280:1000].mean(1)
    yj = 660 + int(np.argmax(rows))
    if rows.max() < 135:
        # Some recordings start before the track appears.
        frame = read_frame(path, min(4.0, source.duration * 0.5))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows = gray[660:676, 280:1000].mean(1)
        yj = 660 + int(np.argmax(rows))
    if rows.max() < 105:
        raise ValueError("没有检测到固定判定线，检查画幅和视频开场。")
    # Estimate the middle of the bright band, not its brightest edge.
    yj = float(np.average(np.arange(660, 676), weights=np.maximum(rows - 0.75 * rows.max(), 0)))
    xdata, design = [], []
    for u in np.arange(-8, 9, 2):
        ys = np.arange(165, 646, 3)
        x0 = np.rint(CENTER + u * (BASE + ys * SLOPE)).astype(int)
        roi = gray[ys[:, None], x0[:, None] + np.arange(-4, 5)].astype(float)
        good = (roi.max(1) - np.median(roi, axis=1) > 6) & (np.abs(roi.argmax(1) - 4) <= 2)
        xdata.extend((x0 + roi.argmax(1) - 4)[good])
        design.extend((1.0, u, u * y) for y in ys[good])
    cx, base, slope, rms = CENTER, BASE, SLOPE, -1.0
    if len(xdata) > 220:
        fit = np.linalg.lstsq(design, xdata, rcond=None)[0]
        if abs(fit[0] - cx) < 2 and abs(fit[1] - base) < 0.4 and abs(fit[2] - slope) < 0.001:
            cx, base, slope = map(float, fit)
            rms = float(np.mean((np.asarray(design) @ fit - xdata) ** 2) ** 0.5)
    field = Field(cx, base, slope, yj, 0.1931 * 9 / (speed or 9), rms, 0)
    velocities = _estimate_velocity(path, source, field)
    if len(velocities) >= 12:
        med = np.median(velocities)
        subset = velocities[np.abs(velocities - med) < med * 0.035]
        if len(subset) >= 10:
            field.seconds = float(np.median(subset))
            field.tracks = len(subset)
    return field


def _estimate_velocity(path, source, field):
    # In inverse perspective q, steady ground movement is translation.
    grid = field.map(np.arange(820) / 320 + 0.08, 40)
    ratios = []
    with av.open(str(path)) as f:
        f.streams.video[0].cctx.thread_count = 3
        for part in (0.1, 0.42, 0.75):
            pos = source.duration * part
            f.seek(round((source.origin + pos) * av.time_base))
            previous = None
            old = pos
            for frame in f.decode(video=0):
                now = frame.time - source.origin
                if now < pos:
                    continue
                if now > pos + 1.6:
                    break
                warped = cv2.remap(picture(frame), *grid, cv2.INTER_LINEAR)
                # Vertical contrast suppresses fixed lane separators.
                signal = cv2.Sobel(warped, cv2.CV_32F, 0, 1, ksize=1)
                if previous is not None and 0.006 < now - old < 0.085:
                    score = cv2.matchTemplate(previous, signal[:640], cv2.TM_CCORR_NORMED).ravel()
                    k = int(np.argmax(score))
                    if 3 < k < len(score) - 1 and score[k] > 0.58:
                        a, b, c = map(float, score[k - 1 : k + 2])
                        dx = 0.5 * (a - c) / (a - 2 * b + c) if a + c < 2 * b else 0
                        val = (now - old) * 320 / (k + dx)
                        if 0.09 < val < 0.65:
                            ratios.append(val)
                old, previous = now, signal
    return np.asarray(ratios)


class FrameMotion:
    """Detect an isolated one-tick capture skip from moving key edges."""

    def __init__(self, field):
        self.field = field
        self.previous = None
        self.last = None
        self.steps = []
        self.pulse_grid = None

    def add(self, time, plane):
        # Sample the ground only, before fusing adjacent frames. A difference
        # along the time axis suppresses the permanent lane borders.
        rows = round(1.94 * self.field.seconds * HZ)
        sample = plane[:rows, 2:WIDTH:4].max(2).astype("f")
        now = sample[2:] - sample[:-2]
        if self.last is not None:
            hop = round((time - self.last) * HZ)
            height = len(now) - hop - 13
            if 8 <= hop <= 26 and height >= 40:
                score = cv2.matchTemplate(self.previous, now[:height], cv2.TM_CCORR_NORMED)[:, 0]
                best = int(score.argmax())
                nominal = score[hop - 1 : hop + 2].max()
                self.steps.append((time, best - hop, float(score[best]), float(nominal)))
        self.last = time
        self.previous = now

    def cadence(self):
        """Resolve repeating short/long exposure intervals in nominal 30 FPS captures.

        A one-tick displaced frame increases apparent motion on entry
        and decreases it on exit. A held offset leaves motion unchanged.
        Only a sustained alternating pattern warrants decoding again.
        """
        if len(self.steps) < 180:
            return {}
        times, off, peak, normal = np.asarray(self.steps).T
        if abs(np.median(np.diff(times)) - 1 / 30) > 0.0004:
            return {}
        jump = HZ // 60
        shifted = (abs(abs(off) - jump) <= 1.5) & (peak > 0.36) & (normal < 0.2)
        opposite = shifted[:-1] & shifted[1:] & (off[:-1] * off[1:] < 0)
        if opposite.mean() < 0.085:
            return {}
        stable = (abs(off) <= 1.5) & (normal > 0.33)
        modes = np.rint(off / jump)
        strength = np.where(shifted | stable, peak, 0)
        matrix = np.array([[0, 1], [-1, 0]])
        trace = np.empty((len(times), 2), np.int8)
        score = np.array([1.0, 0.0])
        for i in range(len(times)):
            value = score[:, None] + (matrix == modes[i]) * strength[i]
            trace[i] = value.argmax(0)
            score = value.max(0)
            score[1] -= 0.042
        state = np.empty(len(times), np.int8)
        state[-1] = score.argmax()
        for i in range(len(times) - 1, 0, -1):
            state[i - 1] = trace[i, state[i]]
        # Do not continue a guessed correction across a long blank section.
        support = np.convolve(opposite.astype("i2"), np.ones(19, "i2"), "same")
        state[:-1][support < 2] = 0
        if state.mean() < 0.10 or np.min(np.diff(times + state / 60)) < 0.004:
            return {}
        return {float(t): jump for t, active in zip(times, state) if active}

    def shifts(self, duration, markers, clock):
        isolated = self.correction(duration)
        if isolated:
            return (isolated,)
        if len(self.steps) < 13:
            return ()
        measured = np.unique(
            [
                m.time
                for m in markers
                if m.kind != "damage"
                and m.confidence > 0.66
                and not m.exterior
                and not m.inferred_duration
                and not m.timeline
            ]
        )
        if len(measured) < 72:
            return ()
        # A weak isolated frame match can still be corroborated locally,
        # even when a later tempo change rules out a global beat lattice.
        local = self.correction(duration, measured, clock.bpm)
        if local:
            return (local,)
        # Infer the dominant phase without changing the user's BPM. Small
        # tempo-estimation errors can accumulate to an entire game frame.
        x = measured - clock.downbeat
        candidates = []
        for bpm in {clock.bpm, round(clock.bpm), round(clock.bpm, 1)}:
            if bpm <= 0 or abs(bpm - clock.bpm) > 0.10:
                continue
            base = 15 / bpm
            raw = x - base * np.rint(x / base)
            options = np.arange(-0.022, 0.023, 0.0005)
            deviation = abs(raw[:, None] - options)
            main = (np.minimum(deviation, base - deviation) < 0.0025).mean(0)
            idx = int(np.argmax(main - 0.22 * abs(options)))
            candidates.append((main[idx], base, options[idx]))
        score, base, delta = max(candidates)
        if score < 0.43:
            return ()
        residual = x - delta - base * np.rint((x - delta) / base)
        phase = delta + np.median(residual[abs(residual) < 0.003]) - 0.00032

        # Fit three possible timing states. Transitions must compensate for
        # the loss of several consistent key fronts to discourage brief noise.
        shifts = np.array([-1 / 60, 0, 1 / 60])
        distance = (x - phase)[:, None] + shifts
        errors = abs(distance - base * np.rint(distance / base))
        emission = np.clip(1 - (errors / 0.0039) ** 2, 0, 1)
        emission[:, 1] += 0.04
        history = np.empty((len(x), 3), int)
        values = np.array([0.0, 2.0, 0.0])
        penalty = 5.0 * abs(np.arange(3)[:, None] - np.arange(3))
        for j, row in enumerate(emission):
            prev = values[:, None] - penalty
            history[j] = np.argmax(prev, 0)
            values = prev.max(0) + row
        path = np.empty(len(x), int)
        path[-1] = values.argmax()
        for j in range(len(x) - 1, 0, -1):
            path[j - 1] = history[j, path[j]]
        if (errors[np.arange(len(x)), path] < 0.0028).mean() < 0.72:
            return ()

        # Temporal regularity alone is insufficient. Confirm the changes
        # in frame-to-frame optical motion, allowing sparse uncovered gaps.
        t, off, cert, normal = np.asarray(self.steps).T
        changes = []
        verified = 0
        duration = self.field.seconds * 1.5
        for j in np.flatnonzero(np.diff(path)):
            before, after = shifts[path[j]], shifts[path[j + 1]]
            if abs(after - before) > 0.018:
                return ()
            middle = (measured[j] + measured[j + 1]) / 2
            ids = np.flatnonzero(
                (abs(off - (after - before) * HZ) <= 1.1)
                & (cert > 0.45)
                & (normal < 0.17)
                & (t >= measured[j] - 0.35)
                & (t < measured[j + 1])
            )
            if len(ids):
                middle = t[ids[np.argmin(abs(t[ids] + 0.1 - middle))]] + 0.12
                verified += 1
            start = float(middle - duration / 2)
            if changes and start < changes[-1][0] + duration:
                return ()
            changes.append((start, duration, float(before), float(after)))
        if verified < 0.72 * len(changes):
            return ()
        if len(changes) >= 2 and abs(phase) < 0.0045:
            self.pulse_grid = (round(15 / base, 3), float(phase))
        return tuple(changes)

    @staticmethod
    def _consistent(measured, bpm, time, shift):
        period = 15 / bpm
        means = []
        for side in (-1, 1):
            dt = measured - time
            window = dt[(side * dt > 0.32) & (side * dt < 5.6)]
            if len(window) < 16:
                return False
            phase = np.exp(2j * np.pi * window / period).mean()
            if abs(phase) < 0.56:
                return False
            means.append(phase)
        offset = np.angle(means[0] / means[1]) * period / (2 * np.pi)
        return abs(offset - shift) < 0.003

    def correction(self, duration, measured=None, bpm=None):
        if len(self.steps) < 13:
            return None
        t, jump, peak, normal = np.asarray(self.steps).T
        # Real speed changes affect successive frames. Require normal motion
        # directly around the skip and reject recordings with repeated jitter.
        if measured is None:
            reliable = (peak > 0.70) & (normal < 0.12)
        else:
            reliable = (peak > 0.32) & (normal < 0.17) & (peak - normal > 0.24)
        candidates = np.flatnonzero((abs(abs(jump) - HZ / 60) <= 1) & reliable)
        found = []
        for i in candidates:
            if i < 6 or i + 6 >= len(t) or t[i + 6] - t[i - 6] > 0.45:
                continue
            region = slice(i - 6, i + 7)
            if np.sum((abs(jump[region]) < 2) & (peak[region] > 0.43)) < 11:
                continue
            if np.sum(abs(jump[region]) > 5) != 1:
                continue
            if measured is not None and not self._consistent(measured, bpm, t[i], np.sign(jump[i]) / 60):
                continue
            found.append(i)
        if len(found) != 1:
            return None
        i = found[0]
        shift = float(np.sign(jump[i]) / 60)
        # The fused projection spans the next fraction of a second. Keep the
        # longer side fixed and interpolate across that short transition.
        prefix = -shift if t[i] < duration / 2 else 0.0
        return float(t[i]), float(self.field.seconds * 1.5), prefix, prefix + shift


def scan(
    path,
    source,
    field,
    progress=lambda *_: None,
    *,
    both=False,
    title_samples=None,
    camera=None,
    sides=None,
    motion=None,
    corrections=None,
):
    """Integrate only the next fraction of a second from each frame."""
    count = int(np.ceil((source.duration + field.seconds * 2.6) * HZ))
    width = WIDTH * (2 if both else 1)
    flat = np.zeros((count, width, 3), dtype=np.uint8)
    dt = np.arange(1, 1 + round(field.seconds * 2.32 * HZ))
    q = dt / HZ / field.seconds
    keep = q > 0.045
    first = int(np.argmax(keep)) + 1
    q = q[keep]
    weights = np.clip((2.5 - q) / 1.6, 0.16, 1.0).astype("f")
    # Sum only the overlapping portion, never store every decoded frame.
    tail = np.zeros((len(q), width, 3), np.float32)
    norm = np.zeros(len(q), np.float32)
    grids = {}
    pos = 0
    counter_samples = []
    last_t = None
    gaps = []
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        stream.cctx.thread_count = 5
        for i, frame in enumerate(f.decode(video=0)):
            t = frame.time - source.origin
            if last_t is not None and t - last_t > max(2.2 / (source.fps or 30), 0.065):
                gaps.append([round(last_t, 4), round(t, 4)])
            last_t = t
            tick = round(t * HZ) + first
            if corrections:
                tick += corrections.get(t, 0)
            if tick < pos or tick + len(q) > count:
                continue
            if i % 24 == 0:
                progress(min(1.0, t / source.duration), "展开轨道")
            step = tick - pos
            if step > 0:
                take = min(step, len(q))
                flat[pos : pos + take] = np.rint(
                    tail[:take] / np.maximum(norm[:take], 1e-6)[:, None, None]
                ).astype(np.uint8)
                tail[:-take] = tail[take:]
                tail[-take:] = 0
                norm[:-take] = norm[take:]
                norm[-take:] = 0
                pos = tick
            img = picture(frame)
            if camera is not None:
                camera.add(t, img)
            if sides is not None:
                sides.add(t, img)
            if title_samples is not None and t < 55 and t >= len(title_samples) * 0.4:
                title_samples.append(img[79:97, 1000:1228].copy())
            if t > source.duration - 8 and i % 3 == 0:
                counter_samples.append(img[:23, 385:896].copy())
            phase = round((round(t * HZ) - t * HZ) * 8)
            if phase not in grids:
                times = q + phase / (8 * HZ * field.seconds)
                maps = field.map(times, WIDTH)
                if both:
                    high = field.map(times, WIDTH, air=True)
                    # Keep pixels that would sample the HUD out of the action plane.
                    high[0][high[0][:, :, 1] < 119] = -1
                    maps = tuple(np.hstack(pair) for pair in zip(maps, high))
                grids[phase] = maps
            data = cv2.remap(img, *grids[phase], cv2.INTER_LINEAR)
            if motion is not None:
                motion.add(t, data)
            tail += data * weights[:, None, None]
            norm += weights
    # Future offscreen events beyond the recording cannot be confirmed.
    return flat[: round(source.duration * HZ)], counter_samples, gaps
