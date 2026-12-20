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
    near = a.copy()
    near[:, 1] += 0.08
    matched = trajectories.geometry([a], [near])
    assert matched["over95"] == 1 and matched["over99"] == 0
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
    from hephaestus import airview, project, strands
    from hephaestus.crush import Box
    from hephaestus.projection import Field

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

    # A local edit must not bypass the second-pass solver that found
    # the turn. Preserve both the original marker identities and sibling.
    markers = [p.head for p in paths]
    markers[0].height_edits = {paths[0].air_path[0].key: 160}
    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 36)
    view = airview.Views(field, np.arange(52) / 30, np.zeros((52, 192, 256), "i1"), np.empty((0, 5)))
    result, _, _ = project.assemble(np.zeros_like(high), high, field.seconds, markers, view, boxes=boxes)
    assert result[0].head is markers[0]
    assert result[0].air_path == [Action(0.5, 4, 2, True, 160), Action(0.9, 0, 2, True)]
    assert result[1].air_path == paths[1].air_path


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


def test_quiet_hold_release_in_a_crush_stack_needs_extinction():
    from hephaestus import project, steady
    from hephaestus.crush import Box

    high = np.zeros((690, 256, 3), "u1")
    high[120:270, 37:43, 1] = 190
    high[120:405, 213:219, 1] = 190
    boxes = [Box(0.516, x, 4, 80) for x in (0, 12)]
    a = Marker(0.2, 1, 3, "ex", 1, "H", 1, air_height=80, stem_confidence=1)
    b = replace(a, lane=12)
    markers = [a, b, Marker(0.5, 2, 6, "ex", 1, "DC", 1)]
    steady.capped_stems(high, markers, boxes, [], 1)
    assert not b.air_curve
    paths, _, _ = project.assemble(np.zeros_like(high), None, 0.193, markers)
    assert ugc.air_kind(paths[0]) == "H"
    assert paths[0].air_path == [Action(0.5, 1, 3, True)]


def test_narrowing_crush_fan_needs_a_mirrored_run_and_unique_matching_cap():
    from hephaestus.crush_runs import Run, trailing_rails

    row = [Marker(0.1, x, 4, "s_end", 1, "UC", 1) for x in (0, 12)]
    left = Run(0.1, 0, 4, 2.1, 7, 2, 36)
    right = replace(left, lane=12)
    trailing_rails([left], row)
    assert row[0].air == "UC"
    trailing_rails([left, right], [*row, replace(row[1])])
    assert row[0].air == "S" and row[0].air_curve == ((2, 7, 2, 80, True),)
    assert row[1].air == "UC"


def test_accelerating_flicks_get_a_common_unjudged_air_release():
    from hephaestus import airview, steady
    from hephaestus.projection import Field

    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 36)
    times = np.arange(93) / 30
    frames = np.zeros((len(times), 192, 256), "i1")
    view = airview.Views(field, times, frames, np.empty((0, 5)))
    horizon = field.base / field.slope
    for i, t in enumerate(times):
        if 1.9 < t < 2.5:
            y = (666 + horizon - 4 * 50.1) / (0.96 + 2 * (2.5 - t) / field.seconds) - horizon
            frames[i, max(0, round((y - 120) / 3)) :, 126:130] = 90
    high = np.zeros((1850, 256, 3), "u1")
    for row in range(115, 1560):
        u = min(1, max(0, (row - 116) / 180))
        for start in (2, 6):
            x = round((start + (8 - start) * u) * 16)
            high[row, x - 3 : x + 3, 1] = 185
    left = Marker(0.2, 0, 4, "ex", 1, "S", 1, air_height=80, stem_confidence=1)
    heads = [left, replace(left, lane=4)]
    flicks = [Marker(0.5 + j / 12, 5 - j, 6 + j * 2, "flick", 1) for j in range(6)]
    steady.covered(np.zeros_like(high), high, [*heads, *flicks], [], view)
    for m in heads:
        dt, lane, width, z, control = m.air_curve[-1]
        assert dt == pytest.approx(2.3, abs=0.012)
        assert (lane, width, z, control) == (0, 16, 80, True)


def test_rising_fork_requires_four_sustains_and_evidence_on_both_sides(monkeypatch):
    from hephaestus import airview, rails
    from hephaestus.project import assemble
    from hephaestus.projection import Field

    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 90)
    times = np.arange(96) / 30
    frames = np.zeros((len(times), 192, 256), "i1")
    v = airview.Views(field, times, frames, np.empty((0, 5)))
    keys = [
        Marker(0.5, x, 4, "ex", 1, "S", 1, air_height=h, stem_confidence=1)
        for x, h in ((0, 20), (6, 80), (12, 20))
    ]
    hits = np.searchsorted(np.arange(0.625, 2.5, 0.125), times)
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: 4 * hits)
    rails.climbing_forks(v, keys, 120)
    assert not any(k.air_curve for k in keys)
    # Paint the visible part of a four-ray fan in perspective. The
    # high end leaves the frame before the count finishes incrementing.
    depth = field.judge_y + field.base / field.slope
    u = np.linspace(0, 1, 3401)
    q = (0.5 + 2 * u - times[:, None]) / field.seconds
    for sign in (-1, 1):
        for z, x in ((1 + 18 * u, 6), (4 + 10 * u, 6 * u)):
            y = (depth - 50.1 * z) / np.maximum(0.74, 1 - 0.01 * z + 0.9888 * q) - field.base / field.slope
            pitch = field.slope * depth / np.maximum(0.74, 1 - 0.00858 * z + 0.9943 * q)
            j = np.rint((y - 120) / 3).astype(int)
            i = np.rint((640 + sign * pitch * x - 129.5) / 4).astype(int)
            a, b = np.where((q > 0) & (q < 2.21) & (j >= 0) & (j < 192) & (i >= 0) & (i < 256))
            frames[a, j[a, b], i[a, b]] = 112
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: 3 * hits)
    rails.climbing_forks(v, keys, 120)
    assert not any(k.air_curve for k in keys)
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: 4 * hits)
    rails.climbing_forks(v, keys, 120)
    paths, orphan, _ = assemble(np.zeros((1900, 256, 3), "u1"), None, field.seconds, keys)
    assert not orphan and len(paths) == 4
    assert sorted(p.air_path[-1].lane for p in paths) == [0, 0, 12, 12]
    assert all(p.air_path[-1].control and p.air_path[-1].time == pytest.approx(2.5) for p in paths)


def test_outer_damage_walls_need_inner_edges_and_repeating_split_seams():
    from hephaestus import shoulders

    f = np.zeros((620, 768, 3), "u1")
    for j, width in ((80, 12), (176, 9), (245, 10), (450, 12)):
        for side in (f, f[:, ::-1]):
            ends = [width] if j == 80 else [width, width + 3]
            side[j - 5 : j, 0 : ends[-1] * 16] = (104, 34, 26)
            side[j : j + 6, 0 : ends[-1] * 16] = (224, 133, 90)
            for end in ends:
                side[j - 5 : j + 6, end * 16 - 3 : end * 16] = (230, 230, 230)
    known = [Marker(80 / 600, 20, 12, "damage", 0.9, exterior=True)]
    shoulders.blue_walls(f, known)
    assert sorted((m.lane, m.width) for m in known if m.time < 0.25) == [
        (-16, 12),
        (20, 12),
    ]
    assert sorted(m.lane for m in known if m.width == 9) == [-16, -13, 20, 23]
    assert sorted(m.lane for m in known if m.width == 10) == [-16, -13, 19, 22]
    assert not any(m.lane == -13 and m.time > 0.6 for m in known)


def test_narrow_outer_seam_suppressed_without_nearby_damage():
    from hephaestus import shoulders

    f = np.zeros((600, 768, 3), "u1")
    x = (16 + 29) * 16
    f[236:245, x : x + 48] = (103, 30, 22)
    f[236:245, x + 1 : x + 3] = (221, 222, 224)
    f[236:245, x + 45 : x + 47] = (221, 222, 224)
    # Only the inner edge of the opposite chip is visible.
    f[236:245, 32:48] = (103, 30, 22)
    f[236:245, 45:47] = (221, 222, 224)
    known = [
        Marker(0.1, 24, 3, "damage", 1, exterior=True),
        Marker(0.2, 21, 3, "damage", 1, exterior=True),
    ]
    shoulders.blue_steps(f, known)
    assert len(known) == 2
    known.extend([replace(known[0], time=0.35), replace(known[1], time=0.29)])
    shoulders.blue_steps(f, known)
    assert sorted((m.lane, m.width) for m in known[4:]) == [(-16, 3), (29, 3)]


def test_shared_full_width_caps_require_both_a_split_ridge_and_a_double_count(monkeypatch):
    from types import SimpleNamespace

    from hephaestus import multiplicity

    f = np.zeros((1380, 256, 3), "u1")
    times = np.arange(138) / 60
    count = np.floor(times * 6)
    view = SimpleNamespace(times=times)
    head = Marker(0.25, 0, 16, "exslide", 1)
    end = Marker(2.0, 0, 16, "s_end", 1)
    keys = [head, end]
    for j in range(150, 1201):
        pos = np.interp((j + 0.5) / 600, np.arange(1, 8) * 0.25, [0, 5, 0, -6, 0, 5, 0])
        left = int(max(pos, 0) * 16)
        right = round(16 * 16 - left - 2 * max(-pos, 0) * 16)
        f[j, left:right] = (174, 123, 0)
        x = round(16 * (8 + min(pos, 0)))
        f[j, x - 2 : x + 2] = (255, 254, 0)
    f = np.maximum(f, f[:, ::-1])
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: count)
    multiplicity.shared_bands(f, keys, view, TIME)
    assert len(keys) == 2
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: count * 2)
    multiplicity.shared_bands(f, keys, view, TIME)
    starts = [m for m in keys if m.kind == "exslide"]
    assert len(starts) == 2 and starts[0].stream != starts[1].stream
    assert sorted(m.recovered_controls[2][1:] for m in starts) == [(0, 4), (12, 4)]


def test_steady_center_under_a_fast_stair_keeps_its_own_width_and_no_steps():
    from hephaestus import multiplicity
    from hephaestus.project import assemble

    f = np.zeros((1200, 256, 3), "u1")
    head = Marker(0.2, 0, 16, "slide", 1)
    end = Marker(1.6, 0, 16, "s_end", 1)
    steps = [Marker(0.2 + i * 0.1, 0 if i % 2 else 6, 10, "s_step", 1) for i in range(1, 14)]
    keys = [head, *steps, end]
    for y in range(120, 960):
        k = (y - 120) // 60
        x = 0 if k % 2 else 6
        center = (x + 5) * 16
        f[y, x * 16 : (x + 10) * 16, 0] = 95
        f[y, center - 3 : center + 3, 1] = 227
        edge = round(16 * 6 * (960 - y) / 840)
        f[y, edge : 256 - edge, 0] += 120
    multiplicity.shared_bands(f, keys, None, TIME)
    assert not head.stream
    f[120:960, 125:131, 1] = 245
    multiplicity.shared_bands(f, keys, None, TIME)
    assert len(keys) == 17
    ps, lost, _ = assemble(f, None, 0.193, keys)
    assert not lost and len(ps) == 2
    assert sorted(sum(m.kind == "s_step" for m in p.points) for p in ps) == [0, 13]
    stationary = next(p for p in ps if len(p.points) == 2)
    assert (stationary.points[0].lane, stationary.points[0].width) == (6, 4)


def test_unjudged_twin_arms_arc_toward_a_measured_down_chord():
    from hephaestus import airview, returns
    from hephaestus.projection import Field

    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 90)
    times = np.arange(96) / 30
    frames = np.zeros((len(times), 192, 256), "i1")
    view = airview.Views(field, times, frames, np.empty((0, 5)))
    high = np.zeros((1920, 256, 3), "u1")
    phases = np.linspace(0, 1, 3001)
    dx = 7 * (1 - np.maximum(0, 1 - phases / 0.38) ** 2)
    lift = np.interp(phases, [0, 0.35, 0.64, 1], [0, 0, 2, -4])
    start, stop = 1.7, 2.4
    flight = start + (stop - start) * phases
    for sign in (-1, 1):
        ground = np.rint(600 * (flight - 0.0071)).astype(int)
        x = np.rint((8 + sign * dx) * 16).astype(int)
        high[ground[:, None], x[:, None] + np.arange(-3, 3), 1] = 192
        # Rasterize against the perspective camera used by the volume sampler.
        q = (flight - times[:, None]) / field.seconds
        depth = field.judge_y + field.base / field.slope
        denom = np.maximum(0.78, 1 + 0.996 * q - 0.014 * (4 + lift) + 0.016)
        y = (depth - 49.16 * (4 + lift)) / denom - field.base / field.slope
        x = field.cx + 0.5 + sign * field.slope * depth * dx / denom
        j = np.rint((y - 120) / 3).astype(int)
        i = np.rint((x - 129.5) / 4).astype(int)
        s, k = np.where((q > 0) & (q < 2.35) & (j >= 1) & (j < 191) & (i >= 1) & (i < 255))
        frames[s[:, None], j[s, k, None], i[s, k, None] + np.arange(-1, 2)] = 104

    release = Marker(start, 0, 16, "s_end", 1, "S", 1, air_height=80)
    paths = [PathNote(Marker(0.1, x, 6, "slide", 1), "slide", [release]) for x in (0, 10)]
    chord = [Marker(stop, x, 8, "ex", 1, "DC", 1) for x in (0, 8)]
    hits = np.floor(times * 6) * 2
    returns.split_landings(view, high, paths, chord[:1], hits)
    assert not any(p.air_path for p in paths)
    returns.split_landings(view, high, paths, chord, hits)
    assert sorted(p.air_path[-1].lane for p in paths) == [0, 14]
    for p in paths:
        assert max(q.height for q in p.air_path) > 100
        assert p.air_path[-1].height == 0 and p.air_path[-1].time == pytest.approx(stop)
        assert all(q.control for q in p.air_path)
