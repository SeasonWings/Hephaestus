"""Local geometric regressions. Synthetic charts and camera samples only."""

import itertools
from dataclasses import replace

import cv2
import numpy as np
import pytest

from hephaestus import (
    airscroll,
    cadence,
    crush,
    crush_runs,
    decoration,
    lettering,
    rails,
    rays,
    ribbon,
    ugc,
    underlay,
)
from hephaestus.air import Action
from hephaestus.airview import Views
from hephaestus.edges import Marker
from hephaestus.paths import PathNote, reconstruct
from hephaestus.project import _saved_marker
from hephaestus.projection import BASE, CENTER, COL, HZ, SLOPE, Field
from hephaestus.rhythm import Timing
from tools.hitomiri.measure import counts, direct, summarize

META = {"title": "Frame comparison", "difficulty": "MASTER"}
TIME = Timing(120, 0, 0, 5, 1, 0)
FIELD = Field(CENTER, BASE, SLOPE, 666.5, 0.1932, 0.25, 120)


def test_decoration_never_creates_a_judgement_or_changes_the_clock():
    head = Marker(0.5, 2, 2, "slide", 1)
    end = Marker(1, 4, 2, "s_end", 1, "UC")
    paths = [PathNote(head, "slide", [end])]
    ground = decoration.Trace("A", [(0.5, 1, 0), (0.6, 2, 20), (0.75, 19, 80)])
    ray = decoration.Trace("1", [(0.5, 16, 0), (0.5001, 29, 120)])
    normal, events = ugc.serialize(META, TIME, paths, False, [])
    synced, again = ugc.serialize(
        META,
        TIME,
        paths,
        False,
        [],
        traces=[ground, ray],
        arrow_clock=airscroll.ArrowClock(2.5, 0.2, 0.9),
    )
    assert events == again
    assert "@TIL\t1\t0'0\t1\n@USETIL\t1" in synced
    assert [s for s in normal.splitlines() if s.startswith("#")] == [
        s for s in synced.splitlines() if s.startswith("#")
    ][:3]
    assert synced.splitlines()[-5:] == [
        "#0'480:CG100AN,0",
        "#95>cG20K",
        "#240>cP128",
        "#0'480:CN2001N,0",
        "#5>cU13C",
    ]


def test_crush_uses_one_hit_even_when_faces_overlap_in_time():
    a = crush.Box(0.5, 0, 4, 80)
    b = replace(a, time=0.501)
    c = replace(a, height=60)
    text, _ = ugc.serialize(META, TIME, [], False, [], crushes=[a, b, c])
    assert text.splitlines()[-4:] == [
        "#0'480:CG428ZN,1920",
        "#5>cG428",
        "#0'480:CG41OZN,1920",
        "#5>cG41O",
    ]
    with pytest.raises(ValueError):
        replace(a, lane=13)
    with pytest.raises(ValueError):
        decoration.Trace("N", [(0, 1, 0), (1, 1, 0)])
    with pytest.raises(ValueError):
        decoration.Trace("1", [(0, 1, 0), (0, 2, 0)])


def test_discrete_air_height_requires_consistent_motion():
    # Project a purple action into independent views of the same trajectory.
    d = FIELD.judge_y + BASE / SLOPE
    ts = np.arange(0.745, 1.0, 1 / 30)
    z = 4
    den = 1 + (1.0 - ts) / FIELD.seconds - 0.0077 * z
    pitch = SLOPE * d / den
    x = CENTER - 3 * pitch
    y = (d - 49.3 * z) / den - BASE / SLOPE - 4
    observations = np.column_stack([ts, x, y, 3.75 * pitch, (y + BASE / SLOPE) * pitch / 1000])
    assert not crush.detect(observations[:2], FIELD, [])
    boxes = crush.detect(observations, FIELD, [])
    assert len(boxes) == 1 and abs(boxes[0].time - 1) < 0.008
    assert (boxes[0].lane, boxes[0].width, boxes[0].height) == (3, 4, 80)


def test_lateral_line_has_physical_height_and_rejects_incoherent_background():
    plane = np.zeros((decoration.ROWS, 240, 5), np.uint8)
    signal = np.zeros(plane.shape[:2], np.uint8)
    cv2.line(signal, (15, 100), (220, 148), 255, 2)
    plane[signal != 0, :3] = (20, 45, 220)
    traces = list(decoration.decode(plane, signal, -1))
    assert len(traces) == 1 and traces[0].color == "1"
    start, end = traces[0].points[0], traces[0].points[-1]
    assert start[1] == end[1] == 1 and abs(start[2] - 100) <= 2 and abs(end[2] - 40) <= 2
    plane[:, :, 3] = 60
    assert not list(decoration.decode(plane, signal, -1))


def test_raised_color_triple_is_tied_to_a_measured_action():
    from hephaestus.elevation import ElevatedBar

    top = np.zeros((2 * HZ, 16 * COL, 3), np.uint8)
    for x, c in [(56, (236, 130, 7)), (64, (230, 15, 130)), (72, (236, 130, 7))]:
        cv2.line(top, (x, 300), (x, 780), c, 3)
    m = Marker(0.5, 0, 8, "ex", 1, "S")
    assert not list(rays.raised(top, [m], [], FIELD))
    lines = list(rays.raised(top, [m], [ElevatedBar(1.3, 0, 8, 5.0, 0.99)], FIELD))
    assert [x.color for x in lines] == ["7", "A", "7"]
    assert all(l.points[-1][0] == 1.3 and l.points[-1][2] == 80 for l in lines)
    assert m.air_curve[-1][-1] is False and all(a[-1] for a in m.air_curve[:-1])


def test_weak_background_does_not_create_a_slide_across_a_gap():
    strip = np.zeros((2 * HZ, 256, 3), np.uint8)
    strip[:, :, 0] = 94
    cap = [Marker(0.1, 3, 2, "slide", 0.97), Marker(1.8, 3, 2, "s_end", 0.97)]
    response = np.zeros((300, 128, 3), np.uint8)
    notes, orphans = reconstruct(strip, cap, ribbons=response)
    assert notes[0].kind == "tap" and orphans == [cap[-1]]


def test_expansion_only_moves_unjudged_control_points_outside_the_field():
    band = np.zeros((HZ, 256, 3), np.uint8)
    for y in range(60, 540):
        dx = round(92 * np.sin((y - 60) * np.pi / 480))
        band[y, max(0, 96 - 2 * dx) : 160 + 2 * dx] = (150, 100, 40)
        for x in (128 - dx, 128 + dx):
            band[y, x - 2 : x + 2] = (255, 255, 0)
    m = Marker(0.1, 6, 4, "exslide", 1, branch_confidence=0.9)
    tail = Marker(0.9, 6, 4, "s_end", 1, "UC")
    paths = [PathNote(m, m.kind, [tail])]
    ribbon.expand_pairs(band, paths)
    assert len(paths) == 2 and sum(bool(p.points[-1].air) for p in paths) == 1
    assert any(c.lane < 0 for c in paths[0].points)
    raw, events = ugc.serialize(META, TIME, paths, False, [])
    assert raw.count(":xM4U") == 1 and len(events) == 2
    with pytest.raises(ValueError):
        ugc.xy(replace(m, lane=-1))


def test_symmetric_weave_recovers_intersections_without_extra_steps():
    strip = np.zeros((900, 256, 3), np.uint8)
    periods = 24
    for i in range(120, 600):
        pos = abs(2 * ((i - 120) % 20) / 20 - 1)
        for x in (round(128 - pos * 104), round(128 + pos * 104)):
            strip[i, x - 4 : x + 4] = (235, 215, 10)
    paths = [
        PathNote(Marker(0.05, l, 3, "slide", 1), "slide", [Marker(0.2, l, 3, "s_end", 1)])
        for l in (3, 10)
    ]
    paths.append(PathNote(Marker(1.0, 0, 16, "ex", 1), "ex", []))
    ribbon.bridge_crossings(strip, paths)
    for p in paths[:2]:
        assert len(p.points) == periods + 1
        assert all(q.kind == "control" for q in p.points[1:-1])
        assert p.points[-1].time == 1.0 and p.shared_steps
    assert all(a.lane + b.lane == 13 for a, b in zip(paths[0].points[1:-1], paths[1].points[1:-1]))


def test_ribbon_fit_preserves_step_identity_and_measured_reversals():
    data = np.zeros((180, 128, 3), np.uint8)
    head = Marker(0.1, 1, 2, "slide", 1)
    step = Marker(0.5, 1, 2, "s_step", 1)
    end = Marker(0.9, 1, 2, "s_end", 1)
    for i in range(15, 136):
        x = round(16 + 11 * np.sin((i - 15) * np.pi / 60) ** 2)
        data[i, x - 2 : x + 2, 0] = 250
        data[i, x - 8 : x + 8, 1] = 255
        data[i, :, 2] = 30
    note = PathNote(head, "slide", [step, end])
    ribbon.refine([note], data)
    assert [q for q in note.points if q.kind != "control"] == [step, end]
    assert any(x.kind == "control" and x.lane >= 2 for x in note.points)
    assert len(ribbon.observe(np.zeros((3, 256, 3), np.uint8))) == 0


def test_no_mirrored_rail_if_only_one_green_stroke_is_visible():
    top = np.zeros((2 * HZ, 256, 3), np.uint8)
    top[300:620, 27:37, 1] = 135
    notes = [PathNote(Marker(0.5, l, 4, "tap", 1, "S", 1, air_height=80), "tap", []) for l in (0, 12)]
    views = Views(FIELD, np.arange(60) / 30, np.zeros((60, 192, 256), np.int8), np.empty((0, 6)))
    rails.refine(views, top, notes)
    assert not any(n.air_path for n in notes)
    top[300:620, 219:229, 1] = 135
    rails.refine(views, top, notes)
    assert all(n.inferred_rail and n.air_path[-1].control for n in notes)


def test_frame_scores_ignore_matching_black_area_and_distinguish_pixel_tolerance():
    raw = np.zeros((720, 1280, 3), np.uint8)
    empty = direct(raw)[:, :, 0]
    raw[410:420, 600:618, 1] = 150
    a = direct(raw)[:, :, 0]
    b = direct(np.roll(raw, 5, 1))[:, :, 0]
    summary = summarize(
        [{"counts": {"a": counts(a, b), "b": counts(empty, empty), "c": counts(a, empty)}}]
    )
    assert summary["a"]["dice"] < 0.8 and summary["a"]["f1_6"] == 1
    assert summary["b"]["dice"] is None and summary["c"]["f1_6"] == 0


def test_covered_start_uses_both_preceding_gold_lips_and_repeated_chord_order(monkeypatch):
    image = np.zeros((2 * HZ, 256, 3), np.uint8)
    image[300:800] = (150, 140, 70)
    group = []
    for i in range(3, 12):
        for x in (1, 6, 11):
            group.append(Marker(0.5 + 0.04 * i, x + i % 2, 3, "s_end" if i == 11 else "s_step", 0.99))
    times = np.arange(60) / 30
    views = Views(FIELD, times, np.empty(0), np.empty((0, 6)))
    monkeypatch.setattr(cadence, "sequence", lambda v: np.maximum(0, v.times - 0.5) * 100)
    frame = np.zeros((720, 1280, 3), np.uint8)
    monkeypatch.setattr(cadence, "read_frame", lambda *_: frame)
    cadence.restore_starts(image, group, views, "unused")
    assert len(group) == 27
    frame[:] = (0, 201, 226)
    cadence.restore_starts(image, group, views, "unused")
    assert len(group) == 36
    for i, x in enumerate([1, 6, 11], 1):
        path = [m for m in group if m.stream == i]
        assert path[0].kind == "exslide" and path[-1].kind == "s_end"
        assert [m.lane for m in path] == [x + j % 2 for j in range(12)]


def test_warm_underlay_binds_its_own_tail_and_preserves_a_short_key():
    flat = np.zeros((HZ * 2, 256, 3), np.uint8)
    flat[241:840] = (180, 50, 132)
    flat[310:760] = (9, 133, 189)
    flat[237:244] = flat[837:844] = (211, 249, 251)
    marker = Marker(0.9, 4, 4, "tap", 0.96)
    marks = [marker, Marker(0.63, 0, 16, "h_end", 0.8)]
    underlay.recover(flat, None, marks, None)
    paths, orphans = reconstruct(flat, marks)
    held = next(q for q in paths if q.kind == "exhold")
    assert held.points[-1].time == pytest.approx(1.4, abs=0.012)
    assert marker in [p.head for p in paths] and len(orphans) == 1
    assert orphans[0].time == 0.63


def test_profile_switches_back_for_normal_notes_and_purple_actions():
    change = lettering.Scroll(0.2, 0.5, 1.25, 0.5, 0.05)
    trace = decoration.Trace("3", [(0.6, 2, 0), (0.92, 7, 0)], timeline=2)
    slow = Marker(0.38, 4, 2, "tap", 0.9, timeline=2)
    normal = replace(slow, time=1.8, timeline=0)
    raw, events = ugc.serialize(
        META,
        TIME,
        [PathNote(m, m.kind, []) for m in [slow, normal]],
        False,
        [],
        scrolls=(change,),
        traces=[trace],
        crushes=[crush.Box(1.9, 5, 3, 40)],
    )
    assert "@TIL\t2\t0'480\t0.0500000" in raw
    assert [s.split()[-1] for s in raw.splitlines() if s.startswith("@USETIL")] == [
        "0",
        "2",
        "0",
        "2",
        "0",
    ]
    assert events[0]["timeline"] == 2 and "timeline" not in events[1]
    with pytest.raises(ValueError):
        ugc.serialize(META, TIME, [], False, [], traces=[trace])


def test_coherent_vertical_stack_preserves_visible_partitions():
    starts = [crush.Box(0.5, x, 4, 60) for x in (0, 4, 8, 12)]
    starts.append(crush.Box(0.504, 4, 4, 40))
    crush._combine_stacks(starts, [crush.Box(0.50, 0, 16, z) for z in (60, 40, 20)])
    assert len(starts) == 12 and all(s.width == 4 for s in starts)
    assert {s.lane for s in starts if s.height == 40} == {0, 4, 8, 12}


def test_restoring_a_stream_rejects_a_reversed_control_time():
    row = {
        "time": 0.3,
        "lane": 4,
        "width": 3,
        "kind": "slide",
        "confidence": 0.87,
        "stream": 1,
        "recovered_controls": [[0.1, 4, 3], [0.08, 5, 3]],
    }
    with pytest.raises(ValueError):
        _saved_marker(row)


def test_regular_crush_faces_on_a_pink_axis_become_one_scored_run():
    high = np.zeros((900, 256, 3), np.uint8)
    # Eight equally spaced intervals. The regular head observation is also
    # present at the end, and must not reappear as a separate playable box.
    for y in range(300, 541, 30):
        high[y - 4 : y + 5, 98:158] = (241, 204, 231)
        high[y - 3 : y + 4, 98:158] = (188, 64, 103)
    head = crush.Box(0.5, 6, 4, 80)
    end = replace(head, time=0.9)
    boxes, runs = crush_runs.detect(high, (head, end))
    assert len(boxes) == 2 and not runs
    high[300:540, 125:131] = (164, 56, 192)
    boxes, runs = crush_runs.detect(high, (head, end))
    assert not boxes and len(runs) == 1
    assert len(list(runs[0].positions())) == 9
    raw, _ = ugc.serialize(META, TIME, [], False, [], runs=runs)
    assert raw.splitlines()[-2:] == ["#0'480:CM4280N,48", "#384>cM428"]


def test_constant_red_background_is_ignored_but_brief_red_strokes_survive():
    views = np.zeros((2 * decoration.ROWS, 900, 5), np.uint8)
    views[100, :, :3] = [36, 30, 105]
    views[100, 220:270, 2] = 230
    marks = [
        decoration.Trace("1", [(t / 300, 1, 100), ((t + 24) / 300, 1, 100)]) for t in range(0, 800, 80)
    ]
    keep = decoration._remove_borders(marks, views)
    assert keep == [marks[3]]


def test_hitomiri_width_controls_leave_real_air_actions_and_tail_unchanged():
    note = PathNote(
        Marker(0.25, 0, 8, "ex", 1, "S"),
        "ex",
        [],
        air_path=[
            Action(0.58, 2, 4, True, 90),
            Action(0.72, 8, 5, True, 110),
            Action(1.25, 8, 6, False, 100),
            Action(1.75, 12, 4, True, 140),
        ],
    )
    base, old = ugc.serialize(META, TIME, [note], False, [])
    compact, changed = ugc.serialize(META, TIME, [note], False, [], narrow_rails=True)
    assert [s for s in base.splitlines() if ">c" not in s] == [
        s for s in compact.splitlines() if ">c" not in s
    ]
    before = old[0]["air_path"]
    after = changed[0]["air_path"]
    assert before[-1] == after[-1]
    edited = [p for p in after if not p.get("render_only")]
    assert [p["node"] for p in edited] == [p["node"] for p in before]
    assert [p["lane"] + p["width"] / 2 for p in edited] == [p["lane"] + p["width"] / 2 for p in before]
    assert all(b["tick"] > a["tick"] for a, b in itertools.pairwise(after))
    assert len(after) > len(before) and edited[0]["width"] == 0 and edited[1]["width"] == 1
