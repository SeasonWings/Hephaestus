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


def test_piecewise_beat_clock_is_invertible_and_can_be_disabled():
    clock = Timing(
        120, 0, 0, 10, 0.8, 0, frame_shift=((3.0, 0.3, 0.0, 0.01),), tempo=[[1920, 150], [3840, 120]]
    )
    assert clock.time(1920) == pytest.approx(2)
    assert clock.time(3840) == pytest.approx(3.6)
    for t in [0.15, 1.9, 2.1, 3.05, 3.25, 3.9, 7.3]:
        assert clock.recording_time(clock.tick(t)) == pytest.approx(t)
    scroll = Scroll(1.8, 2, 4.1, 1, 0.75, ((1.8, 1.3), (2.21, 0.9), (3.22, 0.54), (4.1, 0)))
    knots = scroll.knots(clock)
    integral = sum(
        (clock.time(clock.tick(b)) - clock.time(clock.tick(a))) * rate
        for (a, rate), (b, _) in pairwise(knots)
    )
    assert integral == pytest.approx(1.3)
    data = {"title": "Clock", "difficulty": "MASTER"}
    body, _ = ugc.serialize(data, clock, [], False, [])
    assert "@BPM\t1'0\t150" in body and "@BPM\t2'0\t120" in body
    clock.use_tempo = False
    assert clock.time(3840) == pytest.approx(4)
    assert ugc.serialize(data, clock, [], False, [])[0].count("@BPM\t") == 1
    with pytest.raises(ValueError):
        replace(clock, tempo=((1920, 140), (1920, 130)))


def test_local_tempo_needs_an_independent_grid_between_two_sequences():
    from hephaestus import slow_sections

    clock = Timing(120, 0, 0, 30, 0.6, 1)
    step = 60 / 125
    rows = [2 + step * np.arange(0, 5), 2 + step * np.arange(16, 21)]
    notes = [Marker(2 + j * step / 4, 2, 3, "tap", 1) for j in range(20, 55)]
    slow_sections._tempo(clock, rows, [replace(m, time=m.time + 0.013) for m in notes])
    assert not clock.tempo
    slow_sections._tempo(clock, rows, notes)
    assert clock.tempo == ((1920, 125), (11520, 120))
    early = Marker(2.241, 1, 3, "hold", 1)
    offset = Marker(2.488, 1, 3, "h_end", 1)
    flick = Marker(2.243, 4, 3, "flick", 1)
    slow_sections._snap(clock, [early, offset, flick])
    assert early.time == pytest.approx(2.24) and offset.time == 2.488 and flick.time == 2.243


def test_flicks_on_adjacent_lanes_do_not_suppress_each_other():
    from hephaestus import edges

    strip = np.zeros((520, 16 * COL, 3), "u1")
    markers = [Marker(0.4, 0, 4, "flick", 1), Marker(0.42, 9, 4, "flick", 1)]
    strip[242:250, 4 * COL + 1 : 9 * COL - 1] = (138, 138, 138)
    strip[242:250, 5 * COL : 8 * COL] = (205, 209, 79)
    strip[238:246, 13 * COL : 16 * COL] = (223, 202, 50)
    for _ in range(2):
        edges._flick_faces(strip, markers)
    assert len(markers) == 3
    assert (markers[1].time, markers[1].lane, markers[1].width) == (246 / HZ, 4, 5)


def test_optical_travel_distinguishes_slow_frames_from_nominal_scroll():
    from hephaestus import drift

    rng = np.random.default_rng(42)
    scene = rng.integers(0, 255, (970, 128, 3), dtype=np.uint8)
    times = np.arange(26) / 30

    def measure(hop):
        frames = np.stack([scene[i : i + 320] for i in range(0, len(times) * hop, hop)])
        return drift._travel(times, frames)

    assert measure(20) is None
    observed = measure(12)
    assert np.max(abs(observed - times * 0.6)) < 0.001


def test_measured_mirrored_staircase_needs_two_moving_edges():
    from hephaestus import drift

    image = np.zeros((180, 16 * COL, 3), "u1")
    for i in range(6):
        lane = 12 - 2 * i
        image[30 * i : 30 * i + 15, lane * COL : (lane + 4) * COL] = (211, 184, 30)
        image[30 * i + 15 : 30 * i + 30, (lane - 2) * COL : (lane + 4) * COL] = (211, 184, 30)
    a, b = (1, 12, 4), (1.3, 0, 4)
    assert drift._steps(np.zeros_like(image), a, b, 4) is None
    left, right = drift._steps(image, a, b, 4)
    assert left[1][1:] == (10, 2) and right[0][1:] == (14, 2)
    assert all(a[0] < x[0] < b[0] for x in left + right)


def test_edge_rays_converge_before_one_shared_air_action(monkeypatch):
    from hephaestus import multiplicity
    from hephaestus.elevation import ElevatedBar

    head = Marker(0.1, 8, 8, "exslide", 1, branch_confidence=1)
    tips = [Marker(1.1, x, 1, "s_end", 1) for x in range(12, 16)]
    shared = Marker(1.1, 12, 4, "s_end", 1, "S", 1, air_height=80)
    image = np.zeros((1200, 256, 3), "u1")
    rows = np.arange(60, 660)
    for m in tips:
        x = (12 + (m.lane + 0.5 - 12) * (rows - 60) / HZ) * COL
        mask = abs(np.arange(256) + 0.5 - x[:, None]) < 1.4
        image[60:660][mask] = (225, 220, 36)
    markers = [head, *tips, shared]
    bar = ElevatedBar(1.6, 12, 4, 5, 0.99)
    monkeypatch.setattr(multiplicity.volume, "line_score", lambda *args: [[0.95, 0.99]])
    multiplicity.edge_fans(image, markers, None, [])
    assert markers == [head, *tips, shared]
    multiplicity.edge_fans(image, markers, None, [bar])
    paths, lost = reconstruct(image, markers)
    assert not lost and len(paths) == 4
    assert {p.points[0].lane for p in paths} == {12, 13, 14, 15}
    ends = [p.points[-1] for p in paths]
    assert all((m.lane, m.width) == (12, 4) for m in ends)
    assert sorted(m.air for m in ends) == ["S", "UC", "UC", "UC"]
    assert [m.air_curve for m in ends if m.air_curve] == [((0.5, 12, 4, 80, False),)]


def test_two_visible_exposures_measure_a_rapid_terminal_before_the_faded_strip_end():
    from hephaestus import speed

    stamps = np.arange(24) / 30
    frames = np.zeros((len(stamps), 318, 128, 3), "u1")
    frames[9, 246:255] = (220, 80, 36)
    assert speed._fast_cap(stamps, frames, 0.46) is None
    frames[10, 86:95] = (220, 80, 36)
    end, rate = speed._fast_cap(stamps, frames, 0.46)
    assert rate == 8 and end == pytest.approx(0.3 + 250 / 4800)


@pytest.mark.parametrize("level", [0, 2])
def test_violet_votes_count_each_frame_once_and_recover_a_short_rising_stack(level):
    from hephaestus import crush_depth
    from hephaestus.airview import Views
    from hephaestus.crush import Box
    from hephaestus.projection import Field

    g = Field(640, 3.87, 0.0675, 666, 0.193, 0, 70)
    stamps = np.arange(90) / 30
    view = Views(g, stamps, np.empty((0, 192, 256)), np.empty((0, 6)))
    timing = Timing(150, 0, 0, 30, 1, 1)
    horizon = g.base / g.slope
    depth = g.judge_y + horizon
    data = []
    for t in stamps[21:31]:
        for j in range(5):
            x = 0
            w = 6 - j
            h = level + j
            q = (
                1
                + (1 + j * 5 / (8 * timing.bpm) - t + 0.0033 + (h - 3) * 0.00021) / g.seconds
                - 0.0077 * h
            )
            y = (depth - 49.3 * h) / q - horizon
            pitch = g.slope * depth * (y + horizon + 4.3) / (depth - 49.3 * h)
            data.append((t, g.cx + pitch * (x + w / 2 - 8), y, pitch * (w - 0.25), 8))
    head = Box(1.0, 0, 6, 20 * level)
    detections = np.asarray(data)
    same_frame = np.repeat(detections[-5:], 4, axis=0)
    assert not crush_depth.detect(same_frame, [], [head], g, timing, view)
    runs = crush_depth.detect(detections, [], [head], g, timing, view)
    if not level:
        # Repeated floor caps need separate cadence evidence for a CRUSH train.
        assert not runs
        return
    assert len(runs) == 1 and runs[0].steps == 4
    assert (runs[0].height, runs[0].end_height, runs[0].end_width) == (40, 120, 2)
    assert runs[0].end == pytest.approx(1 + 20 / (8 * timing.bpm))
    assert crush_depth._covers(runs[0], head)
    assert not crush_depth._covers(runs[0], replace(head, lane=8))


def test_intersection_body_stays_narrow_between_two_wide_slide_lips():
    from hephaestus import mirrors

    a = Marker(0.3, 0, 5, "s_step", 1)
    b = Marker(0.425, 2, 5, "s_step", 1)
    f = np.zeros((390, 16 * COL, 3), "u1")
    f[180:255, 2 * COL : 5 * COL] = (240, 213, 40)
    nodes = mirrors._flats(f, [a, b], 0.004)
    assert nodes[0] is a and nodes[-1] is b
    assert [(m.lane, m.width, m.kind) for m in nodes[1:-1]] == [(2, 3, "control")] * 2
    assert mirrors._flats(f, [a, replace(b, lane=9)], 0.004) is None


def test_rapid_wall_ignores_a_later_row_of_separate_ascending_keys():
    from hephaestus import crush_depth
    from hephaestus.crush import Box

    clock = Timing(180, 0, 0, 17, 1, 0)
    times = np.arange(120) / 30
    rises = 50 * (times > 1.28)
    boxes = [Box(1, x, 4, 80) for x in (0, 12)]
    assert len(list(crush_depth._walls(boxes, [], clock, times, rises))) == 2
    assert not list(crush_depth._walls(boxes + [Box(1.04, 0, 4, 100)], [], clock, times, rises))


def test_crush_triplets_require_a_measured_midpoint_and_preserve_the_air_anchor():
    from types import SimpleNamespace

    from hephaestus import crush_depth
    from hephaestus.crush import Box

    tm = Timing(150, 0, 0, 20, 1, 0)
    period = 5 / (8 * tm.bpm)
    boxes = tuple(Box(1 + i * period, 2, 4, z) for i, z in enumerate((0, 40, 80)))
    result = SimpleNamespace(
        timing=tm, crushes=(boxes[0], boxes[-1]), runs=(), scrolls=(), views=None
    )
    crush_depth.connect_triplets(result)
    assert not result.runs
    other = Box(1 + period, 10, 2, 40)
    result.crushes = (*boxes, other)
    crush_depth.connect_triplets(result)
    assert result.crushes == (other,)
    (run,) = result.runs
    assert run.steps == 2 and run.height == 0 and run.end_height == 80
    assert list(run.positions())[-1] == pytest.approx((1 + 2 * period, 2, 4))
    faces = crush_depth.action_faces(result.crushes, result.runs)
    assert len(faces) == 2 and faces[1].height == 80 and faces[1].lane == 2


def test_merged_crush_fan_needs_independent_counter_support(monkeypatch):
    from types import SimpleNamespace

    from hephaestus import crush_depth
    from hephaestus.crush import Box

    tm = Timing(150, 0, 0, 20, 1, 0)
    v = SimpleNamespace(times=np.arange(60) / 30)
    boxes = tuple(
        Box(1 + i * 5 / (8 * tm.bpm), 6 - 2 * i, 4 + 4 * i, 80 - 40 * i) for i in range(3)
    )
    result = SimpleNamespace(timing=tm, crushes=boxes, runs=(), scrolls=(), views=v)
    monkeypatch.setattr(crush_depth.counter, "sequence", lambda v: 3 * (v.times > 1.3))
    crush_depth.connect_triplets(result)
    assert not result.runs and result.crushes == boxes
    monkeypatch.setattr(crush_depth.counter, "sequence", lambda v: 9 * (v.times > 1.3))
    crush_depth.connect_triplets(result)
    assert not result.crushes
    assert [r.end_lane for r in result.runs] == [2, 6, 10]
    assert all(r.steps == 2 and r.width == r.end_width == 4 for r in result.runs)
    assert crush_depth.action_faces(result.crushes, result.runs) == (boxes[0],)
