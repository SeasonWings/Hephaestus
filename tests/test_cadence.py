"""Synthetic checks for sub-frame SLIDEs and supporting counter evidence."""

from types import SimpleNamespace

import cv2
import numpy as np

from hephaestus import cadence, steps, ugc
from hephaestus.edges import Marker
from hephaestus.paths import reconstruct
from hephaestus.rhythm import Timing


def test_broad_merged_caps_require_consistent_visual_and_counter_evidence():
    strip = np.zeros((1210, 256, 3), np.uint8)
    pulse = np.arange(500, 935, 35)
    groups = []
    for i, y in enumerate(pulse):
        x = 2 if i < 5 else 0
        strip[y - 2 : y + 2, x * 16 : (16 - x) * 16] = (240, 80, 12)
        strip[y + 2 : y + 4, x * 16 : (16 - x) * 16] = 230
        groups.append((x, 8 - x))
    times = np.arange(0, 2, 1 / 30)
    counts = np.searchsorted(pulse, times * 600)
    root = Marker((pulse[0] - 35) / 600, 4, 8, "ex", 0.91)
    ms = [root]
    cadence.wide_chords(strip, ms, SimpleNamespace(times=times), counts)
    assert ms == [root]
    cadence.wide_chords(strip, ms, SimpleNamespace(times=times), 2 * counts)
    tracks, _ = reconstruct(strip, ms)
    slides = [p for p in tracks if p.kind == "slide"]
    assert len(slides) == 2
    for i, layer in enumerate(groups):
        assert sorted(p.points[i].lane for p in slides) == list(layer)


def test_two_rapid_caps_at_a_jump_survive_grid_snapping():
    f = np.zeros((640, 256, 3), np.uint8)
    times = np.arange(0, 1.1, 1 / 30)
    frame_numbers = [120, 180, 240, 300, 360]
    lanes = [(4, 8), (0, 12), (6, 6), (2, 10)]
    ms = [Marker(0.2, x, 4, "slide", 0.96) for x in lanes[0]]
    for j, cols in enumerate(lanes):
        y = frame_numbers[j]
        for x in cols:
            f[y : y + 60, x * 16 : (x + 4) * 16] = (239, 189, 8)
        if j:
            ms.append(Marker(y / 600, cols[0], 4, "s_step", 0.67))
    ms.append(Marker(0.4, 9, 3, "flick", 0.99))
    ms.extend(Marker(0.6, x, 4, "s_end", 0.9) for x in lanes[-1])
    counts = np.searchsorted(frame_numbers, times * 600) * 5
    cadence.abrupt_steps(f, ms, times, counts)
    notes, unused = reconstruct(f, ms)
    assert not unused
    assert len([p for p in notes if p.kind == "flick"]) == 1
    slides = [p for p in notes if p.kind == "slide"]
    assert len(slides) == 2
    issues = []
    _, events = ugc.serialize(
        {"title": "jump", "difficulty": "MASTER"}, Timing(150, 0, 0, 1, 1, 0), slides, False, issues, ms
    )
    assert not issues
    for event in events:
        keys = event["children"]
        assert len(keys) == 7
        assert [keys[i + 1]["tick"] - keys[i]["tick"] for i in (0, 2, 4)] == [6] * 3


def test_ex_overlay_needs_repeated_evidence_from_both_families():
    key = Marker(1.0, 2, 4, "exslide", 0.85)
    marks = [key]
    for i in range(3):
        marks.extend([Marker(0.1 * i, 0, 4, "slide", 1), Marker(0.1 * i, 0, 4, "ex", 1)])
    cadence.split_carriers(marks)
    assert key.kind == "exslide"
    for i in range(3):
        marks.extend([Marker(0.1 * i, 8, 2, "hold", 1), Marker(0.1 * i, 8, 2, "ex", 1)])
    cadence.split_carriers(marks)
    assert key.kind == "slide"
    assert [(m.lane, m.width) for m in marks if m.time == 1 and m.kind == "ex"] == [(2, 4)]


def test_simultaneous_taps_do_not_multiply_visible_parallel_steps():
    strip = np.zeros((1000, 256, 3), np.uint8)
    ms = [Marker(0.75, 4, 8, "exslide", 0.9)]
    times = np.arange(0, 1.6, 1 / 30)
    rows = 450 + np.arange(1, 11) * 34
    for i, y in enumerate(rows):
        for x in (4, 8):
            ms.append(Marker(y / 600, x, 4, "s_step" if y != rows[-1] else "s_end", 0.98))
            cv2.line(strip, ((x + 2) * 16, int(y) - 34), ((14 - x) * 16, int(y)), (248, 235, 8), 5)
            strip[y - 2 : y + 2, x * 16 : (x + 4) * 16] = (230, 83, 21)
        ms.extend([Marker(y / 600, x, 2, "tap", 1.0) for x in (0, 2)])
    steps.paired_layers(strip, ms)
    # The count includes two other simultaneous ground keys on every row.
    cadence.wide_chords(strip, ms, SimpleNamespace(times=times), 4 * np.searchsorted(rows, times * 600))
    notes, _ = reconstruct(strip, ms)
    slides = [p for p in notes if p.kind == "slide"]
    assert len(slides) == 2 and sum(p.kind == "tap" for p in notes) == 20
    assert {tuple(m.lane for m in p.points) for p in slides} == {(4, 8) * 5, (8, 4) * 5}


def test_partial_chord_keeps_idle_track_and_its_next_crossing():
    strip = np.zeros((450, 256, 3), np.uint8)
    lanes = [1, 6, 11]
    ms = [Marker(0.2, x, 2, "slide", 0.9) for x in lanes]
    active = lanes.copy()
    for j in range(1, 8):
        t = 120 + 32 * j
        new = active.copy()
        if j == 2:
            new[1], new[2] = new[2], new[1]
        for x, z in zip(active, new):
            cv2.line(strip, ((x + 1) * 16, t - 32), ((z + 1) * 16, t), (245, 230, 10), 6)
        active = new
        for x in lanes:
            if j == 1 and x != 11:
                continue
            ms.append(Marker(t / 600, x, 2, "s_end" if j == 7 else "s_step", 0.98))
    steps.synchronous_runs(strip, ms)
    notes, unused = reconstruct(strip, ms)
    assert not unused
    assert [p.points[-1].lane for p in notes] == [1, 11, 6]
    assert [sum(q.kind == "s_step" for q in p.points) for p in notes] == [5, 5, 6]
