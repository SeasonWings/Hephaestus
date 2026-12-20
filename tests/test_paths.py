"""Synthetic video evidence for joint assignment and long AIR export."""

from itertools import pairwise
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hephaestus import air
from hephaestus.edges import Marker
from hephaestus.paths import PathNote, reconstruct
from hephaestus.rhythm import Timing
from hephaestus.ugc import serialize
from tools.evaluate import slide_shape
from tools.labels import Label, air_reference

CYAN = (255, 245, 5)
GREEN = (30, 190, 24)


def strip():
    return np.zeros((900, 256, 3), np.uint8)


def test_crossing_slides_follow_both_ridges():
    view = strip()
    marks = []
    for x, z in ((1, 13), (13, 1)):
        cv2.line(view, ((x + 1) * 16, 120), ((z + 1) * 16, 420), CYAN, 4)
        marks.extend([Marker(0.2, x, 2, "slide", 0.95), Marker(0.7, z, 2, "s_end", 0.95)])
    paths, orphans = reconstruct(view, marks)
    assert not orphans
    assert [(p.head.lane, p.points[-1].lane) for p in paths] == [(1, 13), (13, 1)]
    assert all(c.kind == "control" for p in paths for c in p.points[:-1])


def test_straight_dim_ncl_stays_independent():
    view = strip()
    view[120:691, 32:64] = (95, 35, 18)
    cv2.line(view, (192, 120), (145, 690), CYAN, 5)
    marks = [Marker(0.2, 2, 2, "slide", 1), Marker(1.15, 2, 2, "s_end", 1)]
    paths, orphans = reconstruct(view, marks)
    assert not orphans and len(paths) == 1 and paths[0].no_line
    assert paths[0].points == [marks[1]]


def test_fork_has_two_tails_but_an_unconnected_step_cannot_steal_one():
    view = strip()
    m = Marker(0.20, 7, 2, "slide", 0.99)
    ends = [Marker(0.70, x, 2, "s_end", 0.99) for x in (1, 13)]
    for e in ends:
        cv2.line(view, (128, 120), ((e.lane + 1) * 16, 420), CYAN, 4)
    loose = Marker(0.19, 0, 1, "s_step", 0.90)
    paths, orphans = reconstruct(view, [m, loose, *ends])
    assert orphans == [loose]
    assert sorted(p.points[-1].lane for p in paths) == [1, 13]


def test_two_slides_with_one_terminal_arrow_do_not_duplicate_it():
    view = strip()
    tail = Marker(0.7, 7, 2, "s_end", 0.99, "UL", 0.99)
    marks = [Marker(0.2, x, 2, "slide", 0.99) for x in (1, 13)]
    for m in marks:
        cv2.line(view, ((m.lane + 1) * 16, 120), (128, 420), CYAN, 4)
    paths, _ = reconstruct(view, [*marks, tail])
    assert len(paths) == 2 and all(p.kind == "slide" for p in paths)
    assert sum(p.points[-1].air == "UL" for p in paths) == 1
    assert tail.air == "UL"


def test_air_chord_uses_all_supported_actions(monkeypatch):
    view = strip()
    paths = []
    bars = []
    for x in range(0, 12, 2):
        head = Marker(0.2, x, 2, "tap", 1, "S", 1)
        paths.append(PathNote(head, "tap", []))
        bars.append(air.Action(0.55, x + 2, 2))
        cv2.line(view, ((x + 3) * 16, 120), ((x + 3) * 16, 330), GREEN, 5)
    monkeypatch.setattr(air, "actions", lambda *_: bars)
    assert not air.link(view, paths)
    assert [p.air_path[-1] for p in paths] == bars


def test_separate_air_rails_can_merge_into_one_action(monkeypatch):
    view = strip()
    paths = []
    bar = air.Action(0.7, 6, 4)
    for x in (4, 8):
        head = Marker(0.2, x, 4, "ex", 1, "S", 1)
        paths.append(PathNote(head, "ex", []))
        cv2.line(view, ((x + 2) * 16, 120), (128, 420), GREEN, 4)
    monkeypatch.setattr(air, "actions", lambda *_: [bar])
    assert not air.link(view, paths)
    assert all(p.air_path[-1] == bar for p in paths)


def test_extra_parent_requires_an_independent_rail(monkeypatch):
    view = strip()
    bars = [air.Action(0.9, x, 2) for x in (3, 11)]
    monkeypatch.setattr(air, "actions", lambda *_: bars)
    for count, bar in enumerate(bars, 1):
        cv2.line(view, (128, 180), ((bar.lane + 1) * 16, 540), GREEN, 6)
        head = Marker(0.10, 6, 4, "hold", 1)
        tail = Marker(0.30, 6, 4, "h_end", 1, "S", 1)
        paths = [PathNote(head, "hold", [tail])]
        air.link(view, paths)
        assert len(paths) == count
        assert sum(p.inferred_parent for p in paths) == count - 1


def test_stationary_violet_end_does_not_create_an_air_action(monkeypatch):
    view = strip()
    cv2.line(view, (80, 120), (80, 410), GREEN, 6)
    view[413:426, 48:112] = (226, 96, 162)
    head = Marker(0.2, 3, 4, "tap", 1, "H", 1)
    path = PathNote(head, "tap", [])
    monkeypatch.setattr(air, "actions", lambda *_: [])
    air.link(view, [path])
    assert len(path.air_path) == 1 and path.air_path[0].control
    assert abs(path.air_path[0].time - 0.7) < 0.01


def test_unjudged_tail_and_stationary_air_slide_keep_their_types():
    paths = []
    for i, kind in enumerate(("H", "S")):
        m = Marker(0.5, i * 4, 4, "tap", 1, kind, 1)
        paths.append(PathNote(m, "tap", [], air_path=[air.Action(1.0, m.lane, 4, True)]))
    text, events = serialize(
        {"title": "x", "difficulty": "MASTER"}, Timing(120, 0, 0, 1, 1, 0), paths, False, []
    )
    assert "#0'480:HG4N\n#480>c\n" in text
    assert "#0'480:SK428N\n#480>cK428\n" in text
    assert [e["air"] for e in events] == ["H", "S"]


def test_shared_ex_long_head_has_only_one_carrier():
    head = Marker(0.5, 6, 4, "exslide", 1)
    forks = [PathNote(head, "exslide", [Marker(1.0, x, 4, "s_end", 1)]) for x in (0, 12)]
    text, _ = serialize(
        {"title": "x", "difficulty": "MASTER"}, Timing(120, 0, 0, 1, 1, 0), forks, False, []
    )
    assert text.count("#0'480:xM4U") == 1
    assert text.count("#0'480:sM40") == 2


def test_same_endpoints_are_insufficient_for_a_shape_match():
    m = Marker(0.2, 0, 2, "slide", 1)
    p = PathNote(m, "slide", [Marker(1.0, 0, 2, "s_end", 1)])
    expected = Label(
        0.2,
        0,
        2,
        "slide",
        end=1.0,
        end_lane=0,
        end_width=2,
        joints=[(0.6, 10, 2, False), (1.0, 0, 2, True)],
    )
    assert slide_shape([expected], [p], 0)["matched"] == 0
    p.points.insert(0, Marker(0.6, 10, 2, "control", 1))
    assert slide_shape([expected], [p], 0)["matched"] == 1


def test_air_labels_distinguish_continuations_from_new_arrows(tmp_path):
    file = tmp_path / "timeline.c2s"
    file.write_text(
        "RESOLUTION 384\nBPM 0 0 120\n"
        "TAP 0 0 0 4\nASC 0 0 0 4 TAP 5 48 4 4 5 DEF\n"
        "ASD 0 48 4 4 ASC 5 48 4 4 5 DEF\n"
        "CHR 0 96 4 4 UP\nAHX 0 96 4 4 CHR 96 DEF\n",
        "utf8",
    )
    slide, hold = air_reference(file)
    assert slide.joints == [(0.25, 4, 4, False), (0.5, 4, 4, True)]
    assert hold.parent == "CHR" and hold.joints == [(1.0, 4, 4, False)]


def test_last_visible_step_preserves_chain_when_terminal_is_covered():
    view = strip()
    points = [
        Marker(0.10, 2, 2, "slide", 1),
        Marker(0.24, 7, 2, "s_step", 1),
        Marker(0.50, 12, 2, "s_step", 1),
    ]
    for a, b in pairwise(points):
        cv2.line(
            view,
            ((a.lane + 1) * 16, round(a.time * 600)),
            ((b.lane + 1) * 16, round(b.time * 600)),
            CYAN,
            4,
        )
    paths, orphans = reconstruct(view, points)
    assert not orphans
    assert [m for m in paths[0].points if m.kind != "control"] == points[1:]


def test_two_supported_curves_share_both_caps():
    view = strip()
    head = Marker(0.15, 6, 4, "slide", 1)
    tail = Marker(0.85, 6, 4, "s_end", 1, "UC", 1)
    for direction in (-1, 1):
        rows = np.arange(90, 511)
        x = 128 + direction * 48 * np.sin((rows - 90) * np.pi / 420)
        cv2.polylines(view, [np.column_stack((x, rows)).astype("i4")], False, CYAN, 3)
    paths, _ = reconstruct(view, [head, tail])
    assert len(paths) == 2
    assert sum(bool(p.points[-1].air) for p in paths) == 1
    assert any(m.lane < 5 for p in paths for m in p.points)
    assert any(m.lane > 7 for p in paths for m in p.points)


def test_alternating_chords_keep_separate_parents_through_shared_steps():
    # Three streams move into a single visible cap, then return to their lanes.
    from hephaestus.edges import _alternating_chords

    view = strip()
    rows = np.arange(120, 301, 20)
    markers = []
    for j, y in enumerate(rows[1:-1], 1):
        for lane in (2, 6, 10):
            x = (lane + 2) * 16
            left, right = (x, 128) if j % 2 == 0 else (128, x)
            cv2.line(view, (left, y), (right, y + 20), CYAN, 5)
    # The game's blue key face is drawn on top of the moving ribbons.
    for j, y in enumerate(rows):
        kind = "slide" if j == 0 else "s_end" if j == len(rows) - 1 else "s_step"
        keys = [2, 6, 10] if j % 2 == 0 or kind == "s_end" else [6]
        for lane in keys:
            x = lane * 16
            view[y - 3 : y, x : x + 64] = (220, 60, 20)
            view[y : y + 4, x : x + 64] = 235
            markers.append(Marker(y / 600, lane, 4, kind, 1))
    _alternating_chords(view, markers, rows)
    paths, _ = reconstruct(view, markers)
    assert len(paths) == 3
    for path in paths:
        assert path.head.stream and path.head.lane == path.points[-1].lane
        assert len(path.points) == len(rows) - 1
        assert all(m.lane == 6 for m in path.points[:-1:2])


def test_covered_arrow_spacing_survives_quantization():
    view = strip()
    root = Marker(0.25, 0, 16, "tap", 1)
    tail = Marker(0.25 + 2 / 600, 1, 2, "s_end", 0.85, "UC", 0.9, inferred_duration=True)
    paths, orphans = reconstruct(view, [root, tail])
    assert not orphans
    errors = []
    _, events = serialize(
        {"title": "x", "difficulty": "MASTER"}, Timing(176, 0, 0, 1, 1, 0), paths, False, errors
    )
    note = next(e for e in events if e["kind"] == "slide")
    assert not errors and note["air"] == "UC" and note["inferred_duration"]
    assert note["children"][0]["tick"] - note["tick"] == 5


def test_ground_landing_does_not_use_standard_air_height():
    head = Marker(0.5, 4, 2, "tap", 1, "S", 1)
    path = PathNote(head, "tap", [], air_path=[air.Action(1.0, 2, 2, height=0)])
    raw, events = serialize(
        {"title": "x", "difficulty": "MASTER"}, Timing(120, 0, 0, 1, 1, 0), [path], False, []
    )
    assert "#0'480:SK228N\n#480>sI200" in raw
    assert events[0]["air_path"][-1]["height"] == 0


def test_short_covered_slide_and_first_action_survive_a_slow_c2s_grid():
    head = Marker(1.0, 0, 12, "exslide", 1.0)
    end = Marker(1.0 + 2 / 600, 2, 3, "s_end", 0.9, "S", 0.9, inferred_duration=True)
    note = PathNote(head, "exslide", [end], air_height=40, air_path=[air.Action(1.010, 2, 3, height=40)])
    _, events = serialize(
        {"title": "slow", "difficulty": "MASTER"}, Timing(86, 0, 0, 1, 1, 0), [note], False, []
    )
    event = events[0]
    ticks = [event["tick"], event["children"][0]["tick"], event["air_path"][0]["tick"]]
    assert np.diff(np.rint(np.array(ticks) / 5)).tolist() == [1, 1]


def test_ordinary_hold_under_explicit_ex_is_flagged():
    hold = PathNote(Marker(0.25, 4, 4, "hold", 1), "hold", [Marker(0.75, 4, 4, "h_end", 1)])
    ex = PathNote(Marker(0.25, 4, 4, "ex", 1), "ex", [])
    issues = []
    _, events = serialize(
        {"title": "t", "difficulty": "MASTER"}, Timing(120, 0, 0, 1, 1, 0), [hold, ex], False, issues
    )
    assert events[0]["ex_overlap"] and len(issues) == 1
    assert [v["kind"] for v in events] == ["hold", "ex"]


@pytest.mark.parametrize("tail", [(7, 7), (1, 13)])
def test_pair_resumes_through_shared_steps(tail):
    view = strip()
    markers = []
    layout = [(1, 13), (4, 10), (7, 7), (4, 10), (1, 13), (4, 10), tail]
    for i, xs in enumerate(layout):
        t = 0.1 + i * 0.085
        tag = "exslide" if i == 0 else "s_end" if i == len(layout) - 1 else "s_step"
        for x in sorted(set(xs)):
            markers.append(Marker(t, x, 2, tag, 1))
        if i:
            for u, v in zip(layout[i - 1], xs):
                cv2.line(
                    view,
                    ((u + 1) * 16, round((t - 0.085) * 600)),
                    ((v + 1) * 16, round(t * 600)),
                    CYAN,
                    5,
                )
    paths, orph = reconstruct(view, markers)
    assert not orph
    assert len(paths) == 2
    for i, path in enumerate(paths):
        assert [m.lane for m in [path.head, *path.points] if m.kind != "control"] == [
            row[i] for row in layout
        ]


@pytest.mark.parametrize("simultaneous", [False, True])
def test_converging_steps_require_counter_evidence_for_both_judgements(monkeypatch, simultaneous):
    view = strip()
    markers = []
    for x in (1, 13):
        markers.append(Marker(0.1, x, 2, "slide", 1))
        cv2.line(view, ((x + 1) * 16, 60), (128, 240), CYAN, 4)
    cv2.line(view, (128, 240), (128, 780), CYAN, 4)
    times = np.arange(240, 780, 18) / 600
    markers.extend(Marker(t, 7, 2, "s_step", 1) for t in times)
    markers.append(Marker(1.3, 7, 2, "s_end", 1))
    camera = SimpleNamespace(times=np.arange(45) / 30)
    hits = np.searchsorted(times, camera.times) * (2 if simultaneous else 1)
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: hits)
    notes, orphan = reconstruct(view, markers, camera)
    assert not orphan
    rows = [[m.time for m in p.points if m.kind == "s_step"] for p in notes]
    if simultaneous:
        assert rows == [times.tolist(), times.tolist()]
        assert all(p.points[-1].kind == "s_end" for p in notes)
    else:
        assert sorted(t for row in rows for t in row) == times.tolist()


def test_late_fork_cannot_copy_unrelated_earlier_judgements():
    view = strip()
    head = Marker(0.1, 7, 2, "slide", 1)
    step = Marker(0.3, 7, 2, "s_step", 1)
    tails = [Marker(0.6, x, 2, "s_end", 1) for x in (2, 12)]
    cv2.line(view, (128, 60), (128, 180), CYAN, 5)
    for tail in tails:
        cv2.line(view, (128, 180), ((tail.lane + 1) * 16, 360), CYAN, 5)
    notes, orphan = reconstruct(view, [head, step, *tails])
    assert len(notes) == 1
    assert len(orphan) == 1 and orphan[0] in tails
    head.branch_confidence = 0.95
    split, unresolved = reconstruct(view, [head, step, *tails])
    assert len(split) == 2 and not unresolved


def test_crossing_step_keeps_ownership_when_widths_swap():
    # At the crossing each strand adopts the other's original width.
    # Preferring the closest span would invert all following judgements.
    view = strip()
    marks = []
    for left, width, target, end_width in ((6, 2, 7, 4), (7, 4, 6, 2)):
        x = (left + width // 2) * 16
        z = (target + end_width // 2) * 16
        cv2.line(view, (x, 100), (z, 208), (244, 223, 16), 3)
        cv2.line(view, (z, 208), (z, 468), (244, 223, 16), 3)
        marks.append(Marker(100 / 600, left, width, "slide", 1.0))
        marks.extend(Marker(y / 600, target, end_width, "s_step", 1.0) for y in (208, 338))
        marks.append(Marker(468 / 600, target, end_width, "s_end", 1.0))
    notes, orphans = reconstruct(view, marks)
    assert not orphans
    assert [(p.head.lane, [m.lane for m in p.points if m.kind == "s_step"]) for p in notes] == [
        (6, [7, 7]),
        (7, [6, 6]),
    ]
