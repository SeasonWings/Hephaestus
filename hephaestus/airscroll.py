"""Estimate the upward AIR texture phase independently of note times and speed."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .airview import sample

# HITOMIRI's AirGeometry width factors and OriginalField shader. For a V-shaped
# texture the distance to the center of the arrow affects the phase at each UV.
_WIDTH = np.array(
    [0, 0.4, 0.5, 0.63, 0.69, 0.7, 0.7, 0.73, 0.75, 0.765, 0.78, 0.795, 0.81, 0.825, 0.84, 0.855, 0.87]
)
_PERIOD = 2 * (0.5 + 0.58778525229 * 192 / 233 - 0.28125)
_GAME_FREQUENCY = 3.125 / _PERIOD


@dataclass(frozen=True)
class ArrowClock:
    frequency: float
    phase: float
    coherence: float

    def __post_init__(self):
        if not (
            2.47 <= self.frequency <= 2.53 and -0.5 <= self.phase <= 0.5 and 0 <= self.coherence <= 1
        ):
            raise ValueError("AIR 动画参数无效。")

    def scroll(self, timing):
        # The binding of the chart time origin can change after the user edits BPM or offset.
        phase = self.phase - self.frequency * (timing.origin + timing.lag)
        cycles = (0.155 - phase + 0.5) % 1 - 0.5
        return self.frequency / _GAME_FREQUENCY, cycles / _GAME_FREQUENCY


def _signal(views, m, ix, s, u, shift, down=False):
    field, times = views[:2]
    horizon = field.base / field.slope
    d = field.judge_y + horizon
    height = (s * 233 + (16 if shift else 0)) / 58.25
    radius = _WIDTH[m.width] * m.width / 2
    slope = (0.58778525229 - 0.27876825792 * max(m.width - 8, 0) / 8) * radius * 64 / 233
    center = (-1 if down else 1) * shift / 900 * radius
    x = m.lane + m.width / 2 - 8 + shift / 64 * s + u * radius + center * (1 - np.abs(u))
    den = 1 + (m.time - times[ix, None, None]) / field.seconds - 0.0077 * height
    px = field.cx + field.slope * d * x / den
    py = (d - 49.3 * height) / den - horizon
    green = sample(views, ix[:, None, None], px, py)
    if down:
        green = -green
    signal = np.clip((green.astype("f") - 10) / 75, 0, 1)
    return signal, slope


def fast_direction(views, marker, start):
    """Score projected arrow faces over the available high-speed frames."""
    delay = marker.time - views.times
    ix = np.flatnonzero((delay >= -0.003) & (delay < 2.3 * views.field.seconds) & (views.times >= start))
    if not len(ix):
        return
    s = np.linspace(0.073, 0.97, 19)[:, None]
    u = np.linspace(-1.65, 1.65, 29)[None]
    region = abs(u[0]) < 0.98
    weight = np.exp(-delay[ix] / views.field.seconds)
    scores = []
    for down, labels in ((False, ("UL", "UC", "UR")), (True, ("DR", "DC", "DL"))):
        for shift, label in zip((-150, 0, 150), labels, strict=True):
            v, _ = _signal(views, marker, ix, s, u, shift, down)
            # Neighboring arrows can project onto the same spot. Require
            # a stronger matching color on the face than on its flanks.
            energy = v[:, :, region].mean((1, 2)) - 0.6 * v[:, :, ~region].mean((1, 2))
            scores.append((float(np.average(energy, weights=weight)), label))
    scores.sort(reverse=True)
    strength, tag = scores[0]
    if strength > 0.025 and strength - scores[1][0] > 0.005:
        return tag, min(0.85, 0.48 + 1.7 * strength)


def _directions(views, m):
    # A wide arrow may overlap both adjacent lanes. Correct tilt makes the
    # moving green texture coherent across its whole face, including the V.
    a, b = np.searchsorted(views.times, [m.time - 0.34, m.time - 0.04])
    if b - a < 5:
        return
    ix = np.arange(a, b)
    s = np.linspace(0.06, 0.98, 24, dtype="f")[:, None]
    u = np.linspace(-0.94, 0.94, 15, dtype="f")[None, :]
    results = []
    for shift, tag in ((-150, "UL"), (0, "UC"), (150, "UR")):
        q, slope = _signal(views, m, ix, s, u, shift)
        wave = (1 - s - slope * abs(u)) / _PERIOD + 2.5 * views.times[ix, None, None]
        z = abs((q * np.exp(2j * np.pi * wave)).sum())
        results.append((z / q.size, z / max(0.1, q.sum()), tag))
    return sorted(results, reverse=True)


def direction(views, m):
    values = _directions(views, m)
    if not values:
        return
    strength, coherence, tag = values[0]
    if strength > 0.09 and coherence > 0.56:
        return tag, round(float(coherence), 4)


def recover(views, markers):
    """Recover a moving arrow missed on a covered cap. Claim its footprint once."""
    candidates = []
    active = [m for m in markers if m.air in ("UL", "UC", "UR", "H", "S")]
    for m in markers:
        if m.kind not in ("h_end", "ex", "tap", "s_end") or m.width < 3:
            continue
        if m.air and (m.air not in ("UL", "UC", "UR") or m.air_confidence > 0.9):
            continue
        if not m.air and m.kind in ("tap", "s_end"):
            continue
        evidence = _directions(views, m)
        if not evidence:
            continue
        power, coherence, tag = evidence[0]
        if tag == m.air or power < 0.13 or coherence < 0.61 or power - evidence[1][0] < 0.04:
            continue
        candidates.append((power, coherence, tag, m))
    for _, c, tag, m in sorted(candidates, key=lambda v: -v[0]):
        if any(
            other is not m
            and abs(other.time - m.time) < 0.065
            and m.lane < other.lane + other.width
            and other.lane < m.lane + m.width
            for other in active
        ):
            continue
        m.air = tag
        m.air_confidence = round(float(c), 4)
        active.append(m)


def shared_tails(views, paths):
    """Test both tilted arrow faces when two measured SLIDEs share a tail."""
    grouped = defaultdict(list)
    for p in paths:
        if p.kind.endswith("slide") and p.points and not p.air_path:
            m = p.points[-1]
            if m.kind == "s_end" and m.width <= 7:
                grouped[m.time, m.lane, m.width].append(p)
    s = np.linspace(0.41, 0.965, 18, dtype="f")[:, None]
    u = np.linspace(-0.76, 0.76, 9, dtype="f")[None, :]
    for group in grouped.values():
        if len(group) != 2:
            continue
        active, other = sorted(group, key=lambda p: not p.points[-1].air)
        m = active.points[-1]
        if m.air not in ("UL", "UR") or other.points[-1].air:
            continue
        a, b = np.searchsorted(views.times, [m.time - 0.35, m.time - 0.025])
        if b - a < 4:
            continue
        left, right = (
            _signal(views, m, np.arange(a, b), s, u, shift)[0].mean(2) for shift in (-150, 150)
        )
        # The green texture scrolls in phase on both arrows. This rejects a
        # nearby unrelated arrow, a single stem or a stationary bright patch.
        if (
            min(left.mean(), right.mean()) < 0.16
            or min(left.std(), right.std()) < 0.09
            or np.minimum(left, right).sum() < 0.81 * np.maximum(left, right).sum()
        ):
            continue
        other.points[-1] = replace(
            other.points[-1], air="UR" if m.air == "UL" else "UL", air_confidence=0.8
        )
        other.inferred_arrow = True


def estimate(views, markers):
    if views is None:
        return None
    times = views.times
    s = np.linspace(0.04, 0.96, 24, dtype="f")[:, None]
    u = np.linspace(-0.84, 0.84, 11, dtype="f")[None, :]
    samples = []
    instants = []
    for m in markers:
        if m.air not in ("UC", "UL", "UR"):
            continue
        a, b = np.searchsorted(times, [m.time - 0.385, m.time - 0.017])
        if b - a < 3:
            continue
        ix = np.arange(a, b)
        shift = {"UL": -150, "UC": 0, "UR": 150}[m.air]
        signal, slope = _signal(views, m, ix, s, u, shift)
        wave = np.exp(2j * np.pi * (1 - s - slope * np.abs(u)) / _PERIOD)
        z = (signal * wave).sum((1, 2)) / np.maximum(18, signal.sum((1, 2)))
        samples.extend(z)
        instants.extend(times[ix])
    if len(samples) < 36 or np.ptp(instants) < 8:
        return None
    # A small frequency search covers slowly drifting capture clocks. Half-second
    # outliers and arrows belonging to a different scroll group lose coherence.
    grid = np.linspace(2.483, 2.517, 171)
    support = np.abs(samples).sum()
    if support < 20:
        return None
    z = np.asarray(samples) @ np.exp(2j * np.pi * np.outer(instants, grid))
    i = np.abs(z).argmax()
    coherence = float(abs(z[i]) / support)
    if coherence < 0.58:
        return None
    return ArrowClock(float(grid[i]), float(np.angle(z[i]) / (2 * np.pi)), min(1.0, coherence))
