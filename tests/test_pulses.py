"""Repeated width changes and quiet landings in the projected recording."""

from dataclasses import replace

import numpy as np

from hephaestus import air_landing, airjoin, paths, pulses
from hephaestus.crush import Box
from hephaestus.edges import Marker
from hephaestus.elevation import ElevatedBar
from hephaestus.paths import PathNote
from hephaestus.projection import COL, HZ
from hephaestus.rhythm import Timing


def test_two_measured_width_patterns_restore_full_overlays_and_an_obscured_head(monkeypatch):
    clock = Timing(150, 0, 0, 20, 1, 1)
    phase = np.linspace(0, 1, 361)
    left = np.array([0, 5, 2, 4, 2, 4, 1, 4, 2, 4, 1, 4, 1])
    edge = np.r_[left, left[-2::-1]]
    x = np.interp((phase + 0.62 / 360).clip(max=1), np.linspace(0, 1, len(edge)), edge)
    pixel = (np.arange(8 * COL) + 0.5) / COL
    warmth = 178 / (1 + np.exp((pixel[None, :] - x[:, None] - 0.42) * 12))
    grid = np.zeros((2000, 16 * COL, 3), "u1")
    markers = []
    bars = []
    for i in range(3):
        t = 0.4 + i
        end = t + 0.6
        y = round(t * HZ)
        grid[y : y + 361, :, 2] = np.hstack([warmth, warmth[:, ::-1]])
        if i == 2:
            markers.extend([Marker(end, 0, 16, tag, 1) for tag in ("s_end", "h_end")])
            continue
        markers.extend(
            [
                Marker(t, 0, 16, "ex", 1, "S", 1, air_height=80),
                Marker(t + 0.006, 4, 8, "slide", 0.7, stream=i + 1),
                Marker(end, 0, 8, "s_end", 0.7, stream=i + 1),
                Marker(end, 0, 7, "h_end", 1),
                Marker(end, 9, 7, "h_end", 1),
            ]
        )
        bars.append(ElevatedBar(end, 6, 4, 5, 1))
    monkeypatch.setattr(pulses.airscroll, "fast_direction", lambda *_: ("UC", 0.9))
    dark = np.zeros_like(grid)
    pulses.recover(None, dark, markers, bars, clock)
    assert not any(m.kind == "exhold" for m in markers)
    pulses.recover(None, grid, markers, bars, clock)
    slides = [m for m in markers if m.kind == "exslide"]
    assert len(slides) == 3
    for m in slides:
        assert [l for _, l, _ in m.recovered_controls] == edge[1:-1].tolist()
        assert all(2 * l + size == 16 for _, l, size in m.recovered_controls)
    holds = paths._pair_holds(grid, markers)
    assert len(holds) == 3
    assert [m.air for m in markers if m.kind == "ex"] == ["S", "S", "UC"]
    assert len([m for m in markers if m.air_curve and not m.air_curve[-1][-1]]) == 2


def test_a_missing_stem_blocks_the_whole_pair_of_quiet_landings(monkeypatch):
    heads = [
        Marker(0.4, lane, 4, "ex", 1, "S", 1, air_height=80, stem_confidence=1) for lane in (2, 6)
    ]
    tips = [Marker(0.72, lane, 4, "tap", 1) for lane in (4, 8)]
    group = [PathNote(m, "ex", []) for m in heads]

    def signal(v, t, x, z):
        u = (t - 0.4) / 0.32
        target = 4 + 2 * u
        dist = abs(x - target)
        if v:
            dist = np.minimum(dist, abs(x - target - 4))
        return np.exp(-3 * dist**2 - 1.5 * (z - (5 - 4 * u**2)) ** 2), np.full_like(t, 8)

    monkeypatch.setattr(air_landing.volume, "line_values", signal)
    air_landing.paired_taps(False, group, [*heads, *tips])
    assert not any(p.air_path for p in group)
    air_landing.paired_taps(True, group, [*heads, *tips])
    for p, tip in zip(group, tips, strict=True):
        last = p.air_path[-1]
        assert all(m.control for m in p.air_path)
        assert (last.lane, last.time, last.height) == (tip.lane, tip.time, 0)


def test_four_rays_are_only_attached_at_the_common_crush():
    t = 0.35
    end = 0.75
    group = [
        PathNote(Marker(t, i, 4, "ex", 1, "S", 1, air_height=80, stem_confidence=1), "ex", [])
        for i in (0, 4, 8, 12)
    ]
    box = Box(end, 6, 4, 80)
    grid = np.zeros((640, 16 * COL, 3), "u1")
    y = np.arange(200, 452)
    u = (y / HZ + 0.0071 - t) / (end - t)
    for start, pivot in ((2, 0.65), (6, 2)):
        q = np.interp(u, [0, 0.45, 0.56, 1], [start, pivot, pivot, 8])
        for x in (q, 16 - q):
            j = np.rint(x * COL - 0.5).astype(int)
            grid[y[:, None], j[:, None] + np.arange(-2, 3), 1] = 220
    airjoin.folding_arms(grid, group, [replace(box, height=40)], 1)
    assert not any(p.air_path for p in group)
    airjoin.folding_arms(grid, group, [box], 1)
    for p in group:
        last = p.air_path[-1]
        assert (last.time, last.lane, last.width, last.control) == (end, 6, 4, True)
    for a, b in zip(group[0].air_path, group[3].air_path, strict=True):
        assert a.lane + b.lane + a.width == 16
