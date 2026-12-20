"""Export and independent full-path checks, with no song prerequisites."""

import json
from dataclasses import replace

import numpy as np
import pytest

from hephaestus import decoration, ugc
from hephaestus.air import Action
from hephaestus.edges import Marker
from hephaestus.paths import PathNote
from hephaestus.rhythm import Timing
from tools.hitomiri import trajectories

META = {"title": "Outer lanes", "difficulty": "MASTER"}
TIME = Timing(120, 0, 0, 5, 1, 0)


def test_extended_caps_actions_and_decoration_roundtrip_without_clipping():
    head = Marker(1, -16, 12, "slide", 1)
    end = Marker(1.25, 20, 12, "s_end", 1, air="S")
    path = PathNote(head, head.kind, [end], air_path=[Action(1.5, -4, 8, False, 60)])
    trace = decoration.Trace("A", [(0.5, -31, 0), (0.75, 63, 80)])
    text, rows = ugc.serialize(META, TIME, [path], False, [], traces=[trace])
    assert "@FLAG\tEXFIELD\tTRUE" in text
    assert text.splitlines()[-6:] == [
        "#0'960:s0C0",
        "#240>saC",
        "#0'1200:SaC28N",
        "#240>sC81O",
        "#0'480:C0100AN,0",
        "#240>cl128",
    ]
    assert rows[0]["lane"] == -16
    assert rows[0]["air_path"][0]["lane"] == -4
    with pytest.raises(ValueError):
        ugc.serialize(META, TIME, [replace(path, air_path=[Action(2, 26, 7)])], False, [])
    with pytest.raises(ValueError):
        ugc.serialize(META, TIME, [replace(path, head=replace(head, lane=-17))], False, [])


def test_outside_air_control_preserves_center_with_and_without_thinning():
    m = Marker(1, 0, 4, "ex", 1, air="S")
    path = PathNote(m, m.kind, [], air_path=[Action(1.5, -12, 8, True), Action(2, 3, 2)])
    for narrow in (True, False):
        text, rows = ugc.serialize(META, TIME, [path], False, [], narrow_rails=narrow)
        assert "@FLAG\tEXFIELD\tFALSE" in text
        point = next(q for q in rows[0]["air_path"] if q["tick"] == 1440)
        assert point["control"] and point["lane"] + point["width"] / 2 == -8
        assert point["width"] == (0 if narrow else 8)


def test_exact_area_at_crossing_penalizes_duplicate_and_missing_paths():
    # The common width grows from zero to two, then shrinks to zero.
    a = np.array([[0, -1, 2, 5], [1, 1, 2, 5]], float)
    b = np.array([[0, 1, 2, 3], [1, -1, 2, 7]], float)
    assert trajectories.outside(a)
    assert trajectories.intersection(a, b) == pytest.approx([1, 1, 1, 1, 1, 1])
    metrics = trajectories.geometry([a, b], [b, b])
    summary = trajectories.summarize([{"test": metrics}])["test"]
    assert summary["dice"] == pytest.approx(0.75)
    assert summary["over99"] == 1
    assert trajectories.geometry([a], [])["overlap"] == 0
    assert json.loads(json.dumps(summary)) == summary


def test_steady_hold_skips_the_crossing_neighbor_and_stops_before_next_anchor():
    from hephaestus import steady

    high = np.zeros((1200, 256, 3), "u1")
    high[60:1080, 101:107, 1] = 120
    for row in (300, 540, 900):
        high[row - 3 : row + 4, 82:126] = (230, 98, 235)
    bars = [Action(0.5, 5, 3), Action(0.7, 6, 3), Action(0.9, 5, 3), Action(1.5, 5, 3)]
    a = Marker(0.1, 5, 3, "tap", 1, "H")
    b = replace(a, time=1.2)
    first = PathNote(a, a.kind, [], air_path=[bars[0], Action(0.65, 6, 3, True), bars[1]])
    second = PathNote(b, b.kind, [], air_path=[bars[3]])
    steady.refine(high, [first, second], bars)
    assert first.air_path == [bars[0], bars[2]]
    assert second.air_path == [bars[3]]
    assert ugc.air_kind(first) == "H"


def test_outer_assembly_retains_the_measured_controls_and_respects_a_deleted_tail():
    from hephaestus import outfield

    head = Marker(0.5, 1, 3, "slide", 0.8, stream=7, recovered_controls=((0.15, -7, 3),))
    step = Marker(0.8, -5, 4, "s_step", 0.8, stream=7)
    end = Marker(
        1,
        2,
        6,
        "s_end",
        0.8,
        "S",
        stream=7,
        air_height=0,
        air_curve=((0.01, 22, 4, 80, True), (1.0, 28, 4, 180, False)),
    )
    center = Marker(0.6, 4, 4, "tap", 1)
    outside, local = outfield.partition([head, center, step, end])
    assert local == [center]
    paths, lost = [], []
    outfield.rebuild(outside, paths, lost)
    assert len(paths) == 1 and not lost
    assert [(n.kind, n.lane) for n in paths[0].points] == [("control", -7), ("s_step", -5), ("s_end", 2)]
    assert paths[0].air_path[-1] == Action(2, 28, 4, False, 180)
    outfield.rebuild([head, step], paths, lost)
    assert len(paths) == 1 and lost == [head, step]


def test_converging_side_strokes_preserve_separate_initial_heights():
    import cv2

    from hephaestus import panels
    from hephaestus.decoration import LEVEL_SCALE, RATE, ROWS, TOP

    side = np.zeros((ROWS, RATE * 8, 3), dtype=np.uint8)
    start = RATE
    end = 7 * RATE
    for h in range(6, 11):
        cv2.line(side, (start, TOP - h * LEVEL_SCALE), (end, TOP), (15, 20, 205), 3)
    image = np.zeros((ROWS * 2, RATE * 8, 5), dtype=np.uint8)
    image[:, :, :3] = np.vstack((side, side))
    lines = panels.enhance(image, [])
    left = [n for n in lines if n.points[0][1] == 1]
    assert len(lines) == 10 and {p.points[0][2] for p in left} == {120, 140, 160, 180, 200}
    assert all(abs(line.points[-1][0] - 7) < 0.06 and line.points[-1][2] == 0 for line in lines)
    assert not panels.enhance(np.zeros_like(image), [])


def test_plain_gray_fade_is_not_a_foreground_wedge():
    from hephaestus import ornaments
    from hephaestus.projection import Field

    field = Field(640, 3.87, 0.0675, 666.5, 0.1931, 0.2, 96)
    image = np.full((720, 1280, 3), 43, "u1")
    assert ornaments._rim(image, field) is None
    y = np.arange(120, 300)
    x = np.rint(640 + (y + field.base / field.slope) * 1.75).astype(int)
    image[y[:, None], x[:, None] + np.arange(-8, 9)] = 170
    assert ornaments._rim(image, field) == pytest.approx(1.75, abs=0.02)


def test_wide_rapid_tails_keep_measured_time_even_near_a_coarser_beat():
    first = Marker(1.002, 0, 4, "slide", 1, exterior=True)
    paths = [
        PathNote(first, "slide", [Marker(t, lane, 3, "s_end", 1, exterior=True)])
        for t, lane in [(1.502, -8), (1.519, -11)]
    ]
    _, events = ugc.serialize(META, TIME, paths, False, [])
    assert [row["children"][-1]["tick"] for row in events] == [1442, 1458]
    assert [row["tick"] for row in events] == [962, 962]


def test_two_symmetric_crests_can_both_leave_the_field_without_outer_caps():
    from hephaestus import sheets
    from hephaestus.projection import COL, HZ

    first = Marker(0.1, 4, 4, "slide", 1)
    last = Marker(0.7, 4, 4, "s_end", 1)
    plane = np.zeros((HZ, 48 * COL, 3), "u1")
    for j in range(60, 421):
        radius = 5 * np.sin((j - 60) * np.pi / 360)
        for x0 in (6 - radius, 6 + radius):
            x = round((16 + x0) * COL)
            plane[j, x - 2 : x + 2] = (235, 228, 70)
    pairs = list(sheets.lobes(plane, [first, last], 1, 16))
    assert len(pairs) == 2
    assert min(q.lane for q in pairs[0][1]) == -6
    assert max(q.lane + q.width for q in pairs[1][1]) == 18
    plane[:, : 22 * COL] = 0
    assert not list(sheets.lobes(plane, [first, last], 1, 16))


def test_isolated_capture_skip_has_inverse_review_time_and_rejects_speed_changes():
    from hephaestus.projection import Field, FrameMotion

    field = Field(640, 3.87, 0.0675, 666.5, 0.1931, 0.2, 96)
    pattern = np.random.default_rng(81).integers(0, 256, (1000, 256, 3), dtype="u1")

    def motion(jumps):
        tracker = FrameMotion(field)
        row = 0
        for frame in range(25):
            row += 30 if frame in jumps else 20
            tracker.add(10 + frame / 30, pattern[row : row + 235])
        return tracker.correction(15)

    assert motion({9, 10, 11}) is None
    fixed = replace(TIME, frame_shift=motion({10}))
    assert fixed.tick(11) == TIME.tick(11 + 1 / 60)
    for t in (10.2, 10.4, 10.8):
        assert fixed.recording_time(fixed.tick(t)) == pytest.approx(t)


def test_cyan_fan_uses_existing_parents_and_refuses_a_missing_arm():
    import cv2

    from hephaestus import chords

    high = np.zeros((810, 256, 3), "u1")
    parents = []
    bars = []
    for i, x in enumerate((0, 6, 12)):
        origin = Marker(0.1, x, 4, "slide", 1)
        tail = Marker(0.3, 0, 16, "s_end", 1, air="S" if i == 0 else "")
        parents.append(PathNote(origin, "slide", [tail]))
        bars.append(Action(1.1, x, 4, True))
        if x < 12:
            cv2.line(high, (128, 176), ((x + 2) * 16, 656), (123, 154, 0), 6)
    chords.shared(high, parents, bars, 1)
    assert not any(p.air_path for p in parents)
    cv2.line(high, (128, 176), (224, 656), (123, 154, 0), 6)
    chords.shared(high, parents, bars, 1)
    assert [p.air_path for p in parents] == [[a] for a in bars]
    assert not any(p.inferred_parent for p in parents)


def test_sub_tick_exterior_jumps_count_once_even_without_shared_area():
    from collections import defaultdict

    a = np.array([[1, 0, 2, 1], [1.0001, -4, 2, 1]], float)
    b = a.copy()
    b[:, 0] += 0.003
    gt = defaultdict(list, slide=[a])
    got = defaultdict(list, slide=[b, b])
    stats = trajectories.evaluate(gt, got)
    assert stats["slide_outside"]["overlap"] == 0
    assert stats["slide_outside_endpoints"] == {"expected": 1, "predicted": 2, "matched": 1}


def test_repeated_phase_changes_require_camera_motion_and_keep_video_seek_invertible():
    from hephaestus.projection import Field, FrameMotion

    clocks = FrameMotion(Field(640, 3.87, 0.0675, 666, 0.193, 0, 64))
    notes = []
    for i in range(160):
        t = 1 + i * 0.125
        notes.append(Marker(t - (1 / 60 if 44 <= i < 96 else 0), 2, 4, "tap", 1))
    clocks.steps = [(frame / 30, 0, 0.9, 0.9) for frame in range(645)]
    assert not clocks.shifts(21.5, notes, TIME)
    for t, step in [(6.34, 10), (12.8, -10)]:
        for i in [0, 1]:
            frame = round(t * 30) + i
            clocks.steps[frame] = (frame / 30, step, 0.91, 0)
    shifts = clocks.shifts(21.5, notes, TIME)
    assert len(shifts) == 2
    corrected = replace(TIME, frame_shift=shifts)
    assert corrected.tick(10 - 1 / 60) == pytest.approx(TIME.tick(10))
    for t in [1.0, 6.42, 9.0, 12.96, 18.1]:
        assert corrected.recording_time(corrected.tick(t)) == pytest.approx(t)


def test_observed_action_supersedes_a_quiet_hold_release():
    from hephaestus import steady

    high = np.zeros((800, 256, 3), "u1")
    high[60:360, 100:108, 1] = 122
    high[356:365, 82:126] = (211, 44, 228)
    note = PathNote(Marker(0.1, 5, 3, "tap", 1, "H"), "tap", [], air_path=[Action(0.605, 5, 3, True)])
    steady.refine(high, [note], [Action(0.6, 5, 3)])
    assert note.air_path == [Action(0.6, 5, 3)]


def test_subpixel_turn_refines_time_without_moving_caps_or_chasing_a_blank_strip():
    from hephaestus import contours

    a = Marker(0.12, 3, 2, "slide", 1)
    b = Marker(0.72, 5, 2, "s_end", 1)
    bend = Marker(0.437, 9, 2, "control", 1)
    plane = np.zeros((600, 256, 3), "u1")
    assert contours.correct(plane, [a, bend, b]) == [a, bend, b]
    for i in range(72, 432):
        x = round(np.interp(i / 600 + 0.001, [0.12, 0.419, 0.72], [4, 10, 6]) * 16)
        plane[i, x - 15 : x + 15] = (175, 75, 35)
        plane[i, x - 2 : x + 2] = (246, 238, 103)
    start, turn, end = contours.correct(plane, [a, bend, b])
    assert start is a and end is b
    assert (turn.lane, turn.width) == (9, 2)
    assert turn.time == pytest.approx(0.419, abs=0.001)


def test_wide_review_keeps_ground_and_rail_planes_without_the_analysis_overlap(tmp_path):
    from hephaestus import airview, outfield
    from hephaestus.projection import Field

    views = airview.Views(
        Field(640, 3.87, 0.0675, 666, 0.19, 0, 64),
        np.arange(3) / 30,
        np.zeros((3, 192, 256), "i1"),
        np.empty((0, 6)),
    )
    path = tmp_path / "motion.npz"
    views.save(path)
    assert not airview.Views.load(path, views.field).wide
    ground = np.zeros((606, 768, 3), "u1")
    ground[600:] = 13
    pair = outfield.preview(ground, ground + 21, 1)
    views._replace(wide={7: pair}).save(path)
    saved = airview.Views.load(path, views.field).wide[7]
    assert saved.shape == (2, 2, 288, 3)
    assert np.all(saved[0] == 13) and np.all(saved[1] == 34)
    views._replace(wide={7: pair[:, :, :-1]}).save(path)
    with pytest.raises(ValueError, match="越界"):
        airview.Views.load(path, views.field)


def test_dimmer_rail_reaches_its_own_crush_pair_without_inventing_air_actions():
    from hephaestus import strands
    from hephaestus.crush import Box

    paths = [PathNote(Marker(0.1, x, 2, "tap", 1, "S", 0.97, air_height=80), "tap", []) for x in (0, 6)]
    high = np.zeros((810, 256, 3), "u1")
    for row in range(56, 537):
        x = 1 + 4 * (1 - abs(row - 296) / 240)
        for position, intensity in [(x, 148), (x + 6, 242)]:
            i = round(position * 16)
            high[row, i - 3 : i + 3] = (45, intensity, 21)
    boxes = [Box(t, x, 2, 80) for t, x in [(0.5, 10), (0.5, 4), (0.9, 6), (0.9, 0)]]
    strands.recover(high, paths, [], [], boxes, 1)
    assert [p.air_path for p in paths] == [
        [Action(0.5, 4, 2, True), Action(0.9, 0, 2, True)],
        [Action(0.5, 10, 2, True), Action(0.9, 6, 2, True)],
    ]


def test_air_stems_can_share_one_shaft_only_if_the_green_line_is_visible():
    from hephaestus import strands

    high = np.zeros((610, 256, 3), "u1")
    paths = [PathNote(Marker(0.1, x, 2, "tap", 1, "S", 0.97, air_height=80), "tap", []) for x in (0, 6)]
    end = Action(0.5, 3, 2)
    strands.recover(high, paths, [end], [], [], 1)
    assert not any(p.air_path for p in paths)
    high[60:297, 61:67] = (23, 180, 41)
    strands.recover(high, paths, [end], [], [], 1)
    for p in paths:
        turn, last = p.air_path
        assert last == end and turn.control and turn.lane == 3
        assert p.head.time < turn.time < 0.11


@pytest.mark.parametrize("automatic", [False, True])
def test_subframe_reversals_use_video_edges_and_respect_manual_timing(automatic):
    from hephaestus import sweeps
    from hephaestus.elevation import ElevatedBar

    clock = replace(TIME, bpm=150)
    a = Marker(0.8004, 1, 4, "ex", 0.99, "S", 0.99, air_height=80)
    times = a.time + np.arange(53) * 3.75 / clock.bpm
    centers = np.arange(53) % 2 * 8 + 3
    bar = ElevatedBar(float(times[-1]), 1, 4, 5, 0.99)

    def projected(delay):
        x = np.interp(np.arange(1500) / 600 + delay, times, centers)
        strip = np.zeros((len(x), 256, 3), "u1")
        distance = np.arange(256)[None, :] + 0.5 - x[:, None] * 16
        strip[:, :, 1] = (185 * np.exp(-(distance**2) / 75)).astype("u1")
        return strip

    high = projected(0.0071)
    sweeps.rapid(high, [a], [bar], 1, lambda *_: (projected(0), 0), clock, align=automatic)
    assert [q[1] for q in a.air_curve] == [9, 1] * 26
    assert [q[-1] for q in a.air_curve] == [True] * 51 + [False]
    assert clock.downbeat == pytest.approx(0.0004 if automatic else 0)
    assert clock.origin == pytest.approx(0)


def test_same_frame_slide_uses_a_single_source_unit_and_preserves_marker_ids():
    from hephaestus import strands

    head = Marker(0.5, 6, 4, "slide", 1)
    end = Marker(0.5, 6, 4, "s_end", 0.8, "DL", 0.99)
    notes = [PathNote(head, "tap", [])]
    orphan = [end]
    strands.under_caps(None, None, notes, orphan, [], 1, 120)
    _, events = ugc.serialize(META, TIME, notes, False, [], [head, end])
    assert len(events) == 1 and not orphan
    assert events[0]["kind"] == "slide" and events[0]["air"] == "DL"
    assert events[0]["children"][0]["tick"] - events[0]["tick"] == 5
    assert events[0]["inferred_duration"] and events[0]["marker_ids"] == [0, 1]


def test_periodic_exposure_correction_requires_repeated_opposite_steps():
    from hephaestus.projection import FrameMotion

    motion = FrameMotion(None)
    assert not motion.cadence()
    motion.steps = [(i / 30, 10 if i == 30 else 0, 0.95, 0 if i == 30 else 0.95) for i in range(300)]
    assert not motion.cadence()
    for timing in [(0, 0, 1), (1, 0, 1)]:
        shift = np.array([timing[i % 3] for i in range(300)])
        step = shift - np.roll(shift, 1)
        motion.steps = [(i / 30, 10 * d, 0.94, 0.04 if d else 0.94) for i, d in enumerate(step)]
        adjusted = motion.cadence()
        assert all(adjusted.get(i / 30, 0) == 10 * shift[i] for i in range(12, 288))


def test_weak_frame_displacement_also_needs_consistent_local_note_phase():
    from hephaestus.projection import Field, FrameMotion

    motion = FrameMotion(Field(640, 3.87, 0.0675, 666, 0.193, 0, 64))
    motion.steps = [
        (i / 30, 10 if i == 180 else 0, 0.41 if i == 180 else 0.91, 0.08 if i == 180 else 0.91)
        for i in range(480)
    ]
    marks = [Marker(i / 8, 0, 2, "tap", 1) for i in range(120)]
    assert not motion.shifts(16, marks, TIME)
    corrected = [replace(m, time=m.time + 1 / 60) if m.time < 6 else m for m in marks]
    windows = motion.shifts(16, corrected, TIME)
    assert len(windows) == 1 and windows[0][2:] == (-1 / 60, 0)


def test_clipped_stair_direction_is_repaired_only_when_travel_and_arrows_agree():
    from hephaestus import shoulders

    markers = [
        Marker(0.2 + j * 0.02, 24 - j * 3, 3, "s_end", 1, "UR" if j < 3 else "UL", 0.65, exterior=True)
        for j in range(12)
    ]
    conflicting = [replace(q, air="UR" if j >= 3 else "UL") for j, q in enumerate(markers)]
    shoulders.directed(None, markers)
    shoulders.directed(None, conflicting)
    assert all(q.air == "UL" for q in markers)
    assert conflicting[0].air == "UL" and conflicting[-1].air == "UR"


def test_directional_shaft_releases_before_an_unrelated_elevated_action():
    from hephaestus import steady

    high = np.zeros((900, 256, 3), "u1")
    high[60:353, 100:108, 1] = 165
    high[354:364, 82:126] = (232, 42, 227)
    a = Marker(0.1, 5, 3, "ex", 1, "H", 0.99)
    end = Action(0.6, 5, 3)
    p = PathNote(
        a, a.kind, [], air_path=[end, Action(0.93, 11, 3, True, 135), Action(1.2, 10, 5, False, 120)]
    )
    steady.refine(high, [p], [end])
    assert p.air_path == [end] and ugc.air_kind(p) == "H"
