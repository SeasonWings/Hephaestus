"""Regression cases for frame-derived speed changes and hidden slide layers."""

from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from hephaestus import repeats, stops, ugc
from hephaestus.crush_runs import Run
from hephaestus.edges import Marker
from hephaestus.lettering import Scroll
from hephaestus.paths import reconstruct
from hephaestus.projection import COL, HZ
from hephaestus.rhythm import Timing


def test_observed_speed_preserves_depth_and_crush_heights_on_its_own_timeline():
    clock = Timing(139.2, 0, 0, 70, 1, 1)
    scroll = Scroll(1, 1.25, 2, 1, 0, [(1, 0.3), (1.25, 0.06), (1.6, 0.06), (1.7, 0.2), (2, 0)])
    knots = scroll.knots(clock)
    assert knots[1][1] == 0 and knots[2][1] < 0 and knots[-1][1] == 1
    for ((a, rate), (b, _)), ((_, y), (_, z)) in zip(
        pairwise(knots), pairwise(scroll.travel), strict=True
    ):
        assert (b - a) * rate == pytest.approx(y - z)
    with pytest.raises(ValueError):
        replace(scroll, travel=((1, 0.3), (1, 0.1), (2, 0)))
    stack = Run(1.92, 0, 16, 2, 0, 16, 4, 100, 20, 2)
    with pytest.raises(ValueError):
        replace(stack, end_height=-1)
    body, _ = ugc.serialize(
        {"title": "Reverse", "difficulty": "MASTER"},
        clock,
        [],
        False,
        [],
        [],
        runs=[stack],
        scrolls=[scroll],
    )
    local = body.split("@USETIL\t2")[1].split("@USETIL\t0")[0]
    assert ":CGG" + ugc.encode_height(100) + "0N," in local
    assert ">cGG" + ugc.encode_height(20) in local
    assert "\t0.0000000\n" in body and "\t-" in body


def test_stopped_gold_seam_requires_a_pause_a_retreat_and_a_measured_return():
    times = 1.001 + np.arange(60) / 60
    end = times[0] + 1
    frames = np.zeros((60, 310, 128, 3), "u1")
    depth = np.interp(np.arange(60), [0, 24, 42, 60], [60, 60, 180, 0])
    for image, y in zip(frames, depth, strict=True):
        i = round(y)
        image[i - 3 : i + 3] = (8, 205, 245)
        image[:, 31:33] = image[:, 95:97] = 0
    scroll, ids, y, velocity = stops._profile(times, frames, end)
    assert stops._caps(frames, ids, y) == [(0, 4), (4, 8), (12, 4)]
    assert velocity == pytest.approx(1, abs=0.02) and any(rate < 0 for _, rate in scroll.knots())
    assert stops._profile(times[24:], frames[24:], end) is None
    assert stops._profile(times, frames[::-1], end) is None
    markers = [Marker(0.5, 0, 2, "tap", 1), Marker(end, 0, 16, "ex", 1)]
    moving = [(t, 0, 1.0, 0.9) for t in times]
    assert not list(stops._intervals(markers, moving))
    stationary = [(t, -10, 1.0, 0.1) for t in times[:25]]
    assert len(list(stops._intervals(markers, stationary))) == 1


def test_alternating_shared_pulses_recover_three_owners_only_when_counter_agrees(monkeypatch):
    step = 192 / HZ
    image = np.zeros((1500, 16 * COL, 3), "u1")
    markers = []
    for j in range(3):
        x = (j % 2) * 8
        row = 180 + 384 * j
        start = row / HZ
        markers.extend(
            [
                Marker(start, x, 8, "s_step" if j else "slide", 1),
                Marker(start + step, x, 8, "s_end" if j == 2 else "s_step", 1),
            ]
        )
        crop = image[row : row + 192, x * COL : (x + 8) * COL]
        crop[:] = (240, 210, 30)
        for a, b, split in [
            (4, 46, False),
            (58, 70, True),
            (82, 96, False),
            (106, 138, True),
            (150, 182, True),
        ]:
            crop[a:b] = 0
            for i in (0, 3, 6) if split else (3,):
                crop[a:b, i * COL : (i + 2) * COL] = (240, 210, 30)
        crop[92:97, 3 * COL : 5 * COL] = (237, 50, 18)
    tap = Marker(0.5, 2, 3, "tap", 1)
    ends = [m.time + 0.017 for m in markers[1::2]]
    markers.insert(1, tap)
    times = np.arange(180) / 60
    view = SimpleNamespace(times=times)
    count = np.searchsorted(ends, times)
    monkeypatch.setattr(repeats.counter, "sequence", lambda _: count)
    repeats.patterned_crossings(image, markers, view)
    assert len(markers) == 7
    count *= 3
    repeats.patterned_crossings(image, markers, view)
    assert any(q is tap for q in markers)
    notes, lost = reconstruct(image, markers)
    slides = [p for p in notes if p.kind == "slide"]
    assert not lost and len(slides) == 3
    assert all(sum(m.kind == "s_step" for m in p.points) == 7 for p in slides)
    assert {m.lane for p in slides for m in p.points if m.width == 2} == {0, 3, 6, 8, 11, 14}


def test_radial_beams_keep_their_own_air_tails_after_converging(monkeypatch):
    from hephaestus import layers
    from hephaestus.air import Action
    from hephaestus.paths import PathNote

    strip = np.zeros((1500, COL * 16, 3), "u1")
    heads = [Marker(0.25, x, 2, "slide", 1) for x in range(0, 16, 2)]
    ends = [Marker(2.25, x, 2, "s_end", 1, "S", 1) for x in range(0, 16, 2)]
    paths = [
        PathNote(h, "slide", [b], air_path=[Action(3.5, 14 - b.lane, 2, True)])
        for h, b in zip(heads, ends, strict=True)
    ]
    paths.append(replace(paths[0], head=heads[-1]))
    times = np.arange(120) / 30
    count = 8 * np.searchsorted(np.arange(0.34, 2.30, 0.15), times)
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: count)
    view = SimpleNamespace(times=times)
    layers.restore(strip, paths, view)
    assert len(paths) == 9
    t = (np.arange(1200) + 0.5) / 1200
    x = (np.arange(16 * COL) + 0.5) / COL
    for r in (1, 3, 5, 7):
        radius = np.maximum(0, r - 14 * np.minimum(t, 1 - t))
        stroke = abs(abs(x - 8) - radius[:, None]) < 0.13
        strip[150:1350][stroke] = (243, 234, 21)
    layers.restore(strip, paths, view)
    assert sorted(p.head.lane for p in paths) == list(range(0, 16, 2))
    assert sorted(p.points[-1].lane for p in paths) == list(range(0, 16, 2))
    for p in paths:
        assert all(q.lane == 7 and q.kind == "control" for q in p.points[:-1])
        assert p.air_path[-1].lane == 14 - p.points[-1].lane
