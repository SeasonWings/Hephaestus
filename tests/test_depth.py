"""SLIDE ownership and calibrated AIR heights. Uses only synthetic evidence."""

from itertools import pairwise

import cv2
import numpy as np
import pytest

from hephaestus import air, airpaths, elevation, steps, ugc
from hephaestus.airview import CameraSamples, Views, project
from hephaestus.edges import Marker
from hephaestus.paths import PathNote, reconstruct
from hephaestus.project import assemble
from hephaestus.projection import BASE, CENTER, SLOPE, Field
from hephaestus.rhythm import Timing
from tools.evaluate import chain_metrics, height_metrics
from tools.labels import AirLabel, Label


def _cap(strip, y, x, width):
    strip[y - 3 : y + 1, x * 16 : (x + width) * 16] = (236, 106, 35)
    strip[y + 1 : y + 4, x * 16 : (x + width) * 16] = 243


def test_merged_chord_retains_four_owners_and_individual_judgements():
    strip = np.zeros((450, 256, 3), np.uint8)
    layout = [
        (4, 6, 6, 8),
        (2, 4, 8, 10),
        (4, 6, 6, 8),
        (1, 3, 9, 11),
        (4, 6, 6, 8),
        (0, 2, 10, 12),
        (4, 6, 6, 8),
        (1, 3, 9, 11),
        (4, 6, 6, 8),
    ]
    ys = np.arange(len(layout)) * 38 + 60
    for (a, b), (ya, yb) in zip(pairwise(layout), pairwise(ys)):
        for x, z in zip(a, b):
            cv2.line(strip, ((x + 2) * 16, int(ya)), ((z + 2) * 16, int(yb)), (251, 245, 10), 6)
    ms = []
    for i, (layer, y) in enumerate(zip(layout, ys)):
        for x in layer:
            _cap(strip, y, x, 4)
        kind = "slide" if not i else "s_end" if i == len(layout) - 1 else "s_step"
        for x in (layer[0], layer[-1]):
            ms.append(Marker(y / 600, x, 4, kind, 0.92))
    steps.recover_chords(strip, None, 1.0, ms)
    ps, orph = reconstruct(strip, ms)
    assert not orph
    assert len(ps) == 4
    assert len({p.head.stream for p in ps}) == 4
    assert [tuple(m.lane for m in [p.head, *p.points]) for p in ps] == list(zip(*layout))


def test_missing_repeated_step_requires_actual_bevel():
    f = np.zeros((360, 256, 3), np.uint8)
    marks = []
    for i in range(10):
        x = 4 if i % 2 else 8
        y = 50 + 30 * i
        if i != 6:
            _cap(f, y, x, 4)
        if i not in (3, 6):
            marks.append(Marker(y / 600, x, 4, "s_step", 0.98))
    steps.recover_repeats(f, marks)
    assert [round(m.time * 600) for m in marks] == [50 + 30 * i for i in range(10) if i != 6]


def test_delayed_fork_keeps_shared_prefix_and_two_independent_arms():
    f = np.zeros((500, 256, 3), np.uint8)
    rows = [(6,), (6,), (4, 8), (2, 10), (0, 12)]
    ms = []
    for i, lanes in enumerate(rows):
        y = 80 + 60 * i
        if i:
            for x, z in zip(rows[i - 1] * 2 if len(rows[i - 1]) == 1 else rows[i - 1], lanes):
                cv2.line(f, ((x + 2) * 16, y - 60), ((z + 2) * 16, y), (255, 230, 8), 8)
        for x in lanes:
            kind = "slide" if not i else "s_end" if i == 4 else "s_step"
            ms.append(Marker(y / 600, x, 4, kind, 0.95, branch_confidence=0.95 if not i else 0.0))
    steps.recover_forks(f, ms)
    notes, unused = reconstruct(f, ms)
    assert not unused
    assert [tuple(q.lane for q in p.points) for p in notes] == [(6, 4, 2, 0), (6, 8, 10, 12)]
    assert notes[0].points[0] is not notes[1].points[0]


def test_ncl_staircase_inserts_nonjudged_jumps_only():
    f = np.zeros((400, 256, 3), np.uint8)
    ms = []
    for i, lane in enumerate([0, 3, 6, 9, 12, 0, 3]):
        y = 42 + 25 * i
        kind = "slide" if i == 0 else "s_end" if i == 6 else "s_step"
        ms.append(Marker(y / 600, lane, 2, kind, 1.0))
        if i < 6:
            f[y : y + 23, lane * 16 : (lane + 2) * 16] = (176, 128, 14)
    paths, orphans = reconstruct(f, ms)
    assert not orphans and len(paths) == 1 and paths[0].no_line
    assert paths[0].points[1::2] == ms[1:]
    assert all(m.kind == "control" for m in paths[0].points[::2])


def test_sequence_metric_rejects_wrong_owner_even_at_the_right_lanes():
    truth = Label(
        0.2,
        2,
        3,
        "slide",
        end=1.0,
        end_lane=8,
        end_width=3,
        joints=[(0.4, 4, 3, True), (1.0, 8, 3, True)],
    )
    step = Marker(0.4, 4, 3, "s_step", 1)
    paths = [
        PathNote(Marker(0.2, x, 3, "slide", 1), "slide", [step, Marker(1.0, 8, 3, "s_end", 1)])
        for x in [5, 2]
    ]
    assert chain_metrics([truth], paths[:1], 0.0)["matched"] == 0
    assert chain_metrics([truth], paths, 0.0)["matched"] == 1


def test_camera_consensus_locates_pink_bars_at_different_heights(tmp_path):
    field = Field(CENTER, BASE, SLOPE, 667, 0.19315, 0.1, 10)
    samples = CameraSamples(field, 2.2)
    for t in np.arange(0, 2.2, 1 / 60):
        image = np.zeros((720, 1280, 3), np.uint8)
        for when, cx, z in [(1.0, 3.0, 2.0), (1.9, 13.0, 7.0)]:
            u = (when - t) / field.seconds
            if not 0 < u < 2:
                continue
            # Cabinet-space bar lips. The detector must recover the time and
            # height from the different motion seen in the earlier frames.
            den = 1 + u - 0.0126 * (z - 1) + 0.019
            x = 641 + 49 * (cx - 8) / den
            y = (724.35 - 51.45 * (z - 1)) / den - 57.35
            w = 49 / den
            cv2.rectangle(
                image,
                (round(x - w), round(y - 0.15 * w)),
                (round(x + w), round(y + 0.15 * w)),
                (238, 32, 240),
                -1,
            )
        samples.add(t, image)
    data = samples.finish()
    file = tmp_path / "motion.npz"
    data.save(file)
    restored = Views.load(file, field)
    _, _, _, _, valid = project(restored, [0.01], [7.0], [4.0])
    assert valid.sum() <= 1
    rows = elevation.hypotheses(restored)
    for time, x, level in [(1.0, 2, 2.0), (1.9, 12, 7.0)]:
        assert any(
            abs(t - time) < 0.025 and lane == x and w == 2 and abs(height - level) <= 0.3
            for t, lane, w, height in rows
        )


def test_action_suppression_keeps_separate_tiers_and_overlapping_neighbours():
    rows = np.array([[1.0, 3, 3, 3.0], [1.002, 3, 3, 3.0], [1.001, 4, 3, 3.0], [1.0, 3, 3, 7.0]])
    scores = np.array([[6.0, 0.0], [4.0, 0.0], [6.0, 0.0], [7.0, 0.0]])
    assert sorted((a.lane, a.level) for a in elevation.post(rows, scores)) == [
        (3, 3.0),
        (3, 7.0),
        (4, 3.0),
    ]


def test_dense_vertical_rails_keep_their_own_stems():
    heads = [
        Marker(0.1, x, 2, "tap", 1.0, "S", 1.0, air_height=50, stem_confidence=1.0) for x in (1, 6, 12)
    ]
    paths = [PathNote(m, "tap", [], air_path=[air.Action(0.2, m.lane, 2)]) for m in heads]
    bars = [
        elevation.ElevatedBar(0.2 + i * 0.03, heads[i % 3].lane, 2, 2 + i * 0.5, 0.97) for i in range(12)
    ]
    airpaths.dense_paths(paths, bars)
    for p in paths:
        assert p.air_height == 50 and len(p.air_path) == 4
        assert [a.lane for a in p.air_path] == [p.head.lane] * 4
        assert [a.height for a in p.air_path] == [
            round(20 * (b.level - 1)) for b in bars if b.lane == p.head.lane
        ]


def test_stationary_air_with_varying_height_exports_as_slide_and_preserves_manual_edits():
    m = Marker(
        0.5, 4, 2, "tap", 1.0, "S", 1.0, air_curve=((0.25, 4, 2, 130, True), (0.5, 4, 2, 0, False))
    )
    m.height_edits = {"start": 20, air.Action(0.75, 4, 2, True).key: 140}
    paths, _, _ = assemble(np.zeros((800, 256, 3), np.uint8), None, 0.193, [m])
    raw, events = ugc.serialize(
        {"title": "height", "difficulty": "MASTER"}, Timing(120, 0, 0, 1, 1, 0), paths, False, [], [m]
    )
    assert ":SK20KN" in raw and ">cK23W" in raw and ">sK200" in raw
    assert events[0]["air_height"] == 20 and events[0]["marker_ids"] == [0]
    assert [v["height"] for v in events[0]["air_path"]] == [140, 0]
    assert ugc.encode_height(1295) == "ZZ"
    with pytest.raises(ValueError):
        ugc.encode_height(1296)


def test_height_and_parent_are_required_independently():
    gt = AirLabel("S", 0.1, 3, 2, "TAP", [(0.5, 8, 3, True)], start_height=4.0, heights=[7.0])
    p = PathNote(
        Marker(0.1, 5, 2, "tap", 1.0, "S"),
        "tap",
        [],
        air_path=[air.Action(0.5, 8, 3, height=120)],
        air_height=60,
    )
    scores = height_metrics([gt], [p], 0)
    assert scores["alt_action"]["matched"] == 1 and scores["alt_linked"]["matched"] == 0
    p.head.lane = 3
    p.air_path[0].height = 100
    assert height_metrics([gt], [p], 0)["alt_action"]["matched"] == 0
    p.air_path = [air.Action(0.3, 6, 2, True, height=0), air.Action(0.5, 8, 3, height=120)]
    scores = height_metrics([gt], [p], 0.0)
    assert scores["alt_linked"]["matched"] == 1 and scores["alt_profile"]["matched"] == 0
