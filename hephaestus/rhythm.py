"""Estimate the main beat grid and map verified local tempo changes."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from .media import RATE
from .projection import HZ


@dataclass
class Timing:
    bpm: float
    downbeat: float  # first reliable visual bar, in source seconds
    lag: float  # visual time minus the corresponding audio transient
    bar_support: int
    fit_ratio: float
    audio_strength: float
    snap_window: float = 0.0045  # legacy projects used the same grid everywhere

    frame_shift: tuple[tuple[float, float, float, float], ...] = ()
    tempo: tuple[tuple[int, float], ...] = ()  # additional (tick, BPM) pairs
    use_tempo: bool = True

    def __post_init__(self):
        windows = self.frame_shift or ()
        if windows and isinstance(windows[0], (float, int)):
            windows = (windows,)
        previous = None
        for t, span, before, after in windows:
            if (
                not np.isfinite([t, span, before, after]).all()
                or span <= 0.04
                or max(abs(before), abs(after)) > 0.02
            ):
                raise ValueError("录屏时间修正参数无效。")
            if previous and (previous[0] > t or previous[1] != before):
                raise ValueError("相邻录屏时间修正不连续。")
            previous = t + span, after
        self.frame_shift = tuple(map(tuple, windows))
        previous = 0
        if not isinstance(self.tempo, (tuple, list)) or type(self.use_tempo) is not bool:
            raise ValueError("局部 BPM 设置无效。")
        for tick, bpm in self.tempo:
            if not (
                type(tick) is int
                and tick > previous
                and isinstance(bpm, (int, float))
                and 10 <= bpm <= 1000
            ):
                raise ValueError("局部 BPM 的位置或拍速无效。")
            previous = tick
        self.tempo = tuple(map(tuple, self.tempo))

    def changes(self):
        """Yield UGC ticks, playback times and the tempo starting at each change."""
        if not self.use_tempo:
            return
        last, rate, seconds = 0, self.bpm, self.origin + self.lag
        for tick, bpm in self.tempo:
            seconds += (tick - last) / (8 * rate)
            yield tick, seconds, bpm
            last, rate = tick, bpm

    def _offset(self, value, inverse):
        for t, span, before, after in self.frame_shift:
            if inverse:
                t, span = t + before, span + after - before
            if value <= t + span:
                return before + (after - before) * max(0.0, (value - t) / span)
        return self.frame_shift[-1][-1] if self.frame_shift else 0.0

    @property
    def origin(self):
        # Keep all source PCM. Move sample zero earlier by less than a full bar.
        period = 240 / self.bpm
        beat = self.downbeat - self.lag
        return beat - np.ceil(beat / period) * period

    def tick(self, visual_time):
        """Map the observation in the source recording to a chart tick."""
        visual_time += self._offset(visual_time, False)
        if not self.tempo or not self.use_tempo:
            return (visual_time - self.lag - self.origin) * self.bpm * 8
        base, at, rate = 0, self.origin + self.lag, self.bpm
        for tick, seconds, bpm in self.changes():
            if visual_time < seconds:
                break
            base, at, rate = tick, seconds, bpm
        return base + (visual_time - at) * rate * 8

    def recording_time(self, tick):
        """Invert the capture correction for the video and strip overlays."""
        value = self.time(tick)
        return value - self._offset(value, True)

    def stamp(self, marker, *, measured=False):
        raw = self.tick(marker.time)
        # A rapid off-field fan can move many columns within a few ms.
        if not self.snap_window or measured or getattr(marker, "exterior", False):
            return round(raw)
        rate = self.bpm
        if self.tempo and self.use_tempo:
            rate = next((bpm for tick, bpm in reversed(self.tempo) if raw >= tick), rate)
        return quantize(raw, rate, self.snap_window)

    def time(self, tick):
        """Absolute playback time of an exported UGC tick."""
        if not self.tempo or not self.use_tempo:
            return self.origin + tick / (self.bpm * 8) + self.lag
        base, at, rate = 0, self.origin + self.lag, self.bpm
        for change, seconds, bpm in self.changes():
            if tick < change:
                break
            base, at, rate = change, seconds, bpm
        return at + (tick - base) / (rate * 8)


def bar_candidates(strip):
    # A measure line is thin, with contrast across most of the track.
    val = strip[:, 4::10].max(axis=2).astype("f")
    sharp = val[3:-3] - (val[:-6] + val[6:]) * 0.5
    brightness = np.partition(sharp, 6, axis=1)[:, 6]
    pk = signal.find_peaks(brightness, distance=round(0.09 * HZ), height=9)[0]
    pk = pk[pk > 2.25 * HZ]
    return (pk + 3) / HZ, np.minimum(1, brightness[pk] / 32)


def _phase(times, weights, period):
    centered = np.remainder(times - times[0], period)
    dist = np.abs(centered[:, None] - centered[None, :])
    dist = np.minimum(dist, period - dist)
    support = np.sum(np.maximum(0, 1 - (dist / 0.035) ** 2) * weights[None, :], axis=1)
    return times[int(support.argmax())]


def bar_grid(times, weights, override=None):
    if len(times) < 5:
        raise ValueError("有效小节线过少，需手动指定 BPM 和首拍。")
    if override:
        bpm = override
    else:
        # Compute a weighted phase histogram for each possible tempo. Penalize
        # hypotheses that only explain every other bar or invent extra bars.
        candidates = np.arange(65.0, 361.0, 0.1)
        bins = 80
        periods = 240 / candidates
        hist = np.zeros((len(periods), bins), dtype=float)
        idx = np.arange(len(periods))[:, None]
        offsets = np.floor(times[None, :] / periods[:, None] * bins).astype(int) % bins
        np.add.at(hist, (idx, offsets), weights[None, :])
        smoothed = ndimage.gaussian_filter1d(hist, 1.0, axis=1, mode="wrap")
        score = smoothed.max(1) * np.sqrt(periods)
        bpm = round(float(candidates[score.argmax()]), 1)
    period = 240 / bpm
    phase = _phase(times, weights, period)
    for tol in (0.046, 0.016, 0.009):
        bars = np.rint((times - phase) / period)
        mask = np.abs(times - phase - period * bars) <= tol
        if mask.sum() < 4:
            break
        if not override:
            gradient = np.polyfit(bars[mask], times[mask], 1, w=weights[mask])[0]
            fitted = 240 / gradient
            # Prefer common decimal tempos if the drift is below ~4ms per song.
            bpm = next(
                (round(fitted, d) for d in (0, 1, 2) if abs(round(fitted, d) - fitted) < 0.005),
                round(fitted, 3),
            )
            period = 240 / bpm
        phase = float(np.median(times[mask] - period * bars[mask]))
    expected = np.rint((times - phase) / period)
    ok = np.abs(times - phase - expected * period) < 0.012
    n = int(ok.sum())
    anchor = phase + period * expected[ok].min() if n else phase
    ratio = min(1.0, n * period / (times[-1] - times[0] + period))
    return float(bpm), float(anchor), n, round(float(ratio), 4)


def audio_onsets(pcm):
    # Stream FFT blocks rather than materializing a spectrogram for the whole song.
    n, hop = 1536, 240
    samples = np.mean(pcm, axis=1, dtype="f")
    windows = np.lib.stride_tricks.sliding_window_view(samples, n)[::hop]
    win = np.hanning(n).astype("f")
    out = []
    for i in range(0, len(windows) - 1, 256):
        m = np.abs(np.fft.rfft(windows[i : i + 257] * win, axis=1))
        out.append(np.maximum(np.diff(np.log1p(2 * m), axis=0), 0).mean(axis=1))
    x = np.concatenate(out)
    x = np.maximum(x - ndimage.median_filter(x, 31), 0)
    t = np.arange(len(x)) * hop / RATE + (n * 0.5 + hop) / RATE
    return t, x


def audio_lag(pcm, bpm, anchor):
    if pcm is None or len(pcm) < RATE:
        return 0.0, 0.0
    t, x = audio_onsets(pcm)
    # Use eighth notes to disambiguate the peak; the pre-roll supplies a coarse
    # prior when a subdivision would otherwise shift alignment by a whole note.
    period = 30 / bpm
    angle = np.sum(x * np.exp(2j * np.pi * (t - anchor) / period))
    strength = abs(angle) / max(1e-8, float(x.sum()))
    lag = -np.angle(angle) * period / (2 * np.pi)
    if strength < 0.075:
        return 0.0, round(float(strength), 4)
    return round(float(lag), 5), round(float(strength), 4)


def _key_phase(markers, bpm, anchor):
    """Estimate the offset from the rendered bar texture to the fronts of keys."""
    # Give one vote per time so that a wide chord or coincident fork cannot
    # move the metronome. The 30-tick subdivision covers most moving sections.
    times = np.unique(
        [
            m.time
            for m in markers
            if m.confidence > 0.71 and m.kind != "damage" and not m.inferred_duration and not m.exterior
        ]
    )
    if len(times) < 48:
        return None
    ticks = (times - anchor) * bpm * 8
    residual = (ticks - 30 * np.rint(ticks / 30)) / (bpm * 8)
    phase = np.clip(np.median(residual), -0.0028, 0.0028)
    keep = abs(residual - phase) < 0.00185
    if keep.mean() < 0.34:
        return None
    # The color transition is slightly behind the geometric edge.
    return float(np.mean(residual[keep])) - 0.00038


def estimate(strip, pcm, markers, bpm=None, downbeat=None, lag=None):
    times, w = bar_candidates(strip)
    if markers:
        good = (times > markers[0].time - 4) & (times < markers[-1].time + 2)
        times, w = times[good], w[good]
    if len(times) < 5 and bpm and (downbeat is not None or markers):
        anchor = downbeat if downbeat is not None else markers[0].time
        n, ratio = 0, 0.0
    else:
        bpm, anchor, n, ratio = bar_grid(times, w, bpm)
    if downbeat is not None:
        anchor = downbeat
    if markers:
        length = 240 / bpm
        anchor += round((markers[0].time - anchor) / length) * length
    phase = _key_phase(markers, bpm, anchor) if markers and downbeat is None else None
    if phase is not None:
        anchor += phase
    computed, strength = audio_lag(pcm, bpm, anchor)
    snap = 0.00175 if phase is not None or downbeat is not None else 0.0
    return Timing(bpm, round(anchor, 6), computed if lag is None else lag, n, ratio, strength, snap)


def regular_grid(clock, markers):
    """Allow two rows of observation jitter only on stable, auto-fit grids.

    A release just past a half-beat boundary creates a second judgment at
    almost the same instant in the player. Do not widen the window in
    sections with irregular timing or sub-frame exterior caps.
    """
    if clock.snap_window != 0.00175 or clock.fit_ratio < 0.8:
        return
    ticks = np.array(
        [
            clock.tick(m.time)
            for m in markers
            if not m.exterior and not m.inferred_duration and not m.timeline
        ]
    )
    if len(ticks) < 48:
        return
    residual = abs(ticks - 30 * np.rint(ticks / 30)) / (clock.bpm * 8)
    if np.mean(residual <= clock.snap_window) >= 0.8:
        clock.snap_window = 0.0035


def quantize(tick, bpm, window=0.0045):
    """Use musical subdivisions only if the fit is better than the observation jitter."""
    for grid in (480, 240, 160, 120, 96, 80, 60, 48, 40, 30, 20, 15):
        snapped = round(tick / grid) * grid
        if abs(tick - snapped) <= min(grid * 0.32, bpm * 8 * window):
            return snapped
    return round(tick)
