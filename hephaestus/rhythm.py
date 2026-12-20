"""Constant-tempo inference for the baseline capture profile."""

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

    @property
    def origin(self):
        # Keep all source PCM. Move sample zero earlier by less than a full bar.
        period = 240 / self.bpm
        beat = self.downbeat - self.lag
        return beat - np.ceil(beat / period) * period

    def tick(self, visual_time):
        return (visual_time - self.lag - self.origin) * self.bpm * 8

    def time(self, tick):
        return self.origin + tick / (self.bpm * 8) + self.lag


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
    computed, strength = audio_lag(pcm, bpm, anchor)
    return Timing(bpm, round(anchor, 6), computed if lag is None else lag, n, ratio, strength)


def quantize(tick, bpm):
    """Use musical subdivisions only if the fit is better than the observation jitter."""
    for grid in (480, 240, 160, 120, 96, 80, 60, 48, 40, 30, 20, 15):
        snapped = round(tick / grid) * grid
        if abs(tick - snapped) <= min(grid * 0.32, bpm * 8 * 0.0045):
            return snapped
    return round(tick)
