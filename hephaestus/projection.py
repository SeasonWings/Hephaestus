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
            tail += data * weights[:, None, None]
            norm += weights
    # Future offscreen events beyond the recording cannot be confirmed.
    return flat[: round(source.duration * HZ)], counter_samples, gaps
