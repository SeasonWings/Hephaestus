"""Independent observations for overlapped ground notes and high rails."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hephaestus import airview, edges, layers, profiles, returns, rhythm, ugc
from hephaestus.air import Action
from hephaestus.edges import Marker
from hephaestus.elevation import ElevatedBar
from hephaestus.paths import PathNote
from hephaestus.projection import Field
from hephaestus.rhythm import Timing


def test_stable_grid_avoids_an_extra_sustain_at_a_nearby_release():
    clock = Timing(120, 0, 0, 70, 0.96, 1, snap_window=0.00175)
    caps = [Marker(i / 4, 2, 4, "tap", 1) for i in range(54)]
    tail = Marker(1.0027, 2, 4, "h_end", 1)
    assert clock.stamp(tail) > 960
    irregular = replace(clock, fit_ratio=0.43)
    rhythm.regular_grid(irregular, caps)
    assert irregular.stamp(tail) > 960
    rhythm.regular_grid(clock, caps)
    assert clock.stamp(tail) == 960
    assert clock.stamp(replace(tail, exterior=True)) > 960


def test_saturated_straight_keeps_both_edges_and_a_locked_bend():
    image = np.zeros((450, 256, 3), "u1")
    image[60:360, 0:128] = (248, 190, 80)
    start = Marker(0.1, 0, 8, "slide", 1)
    end = Marker(0.6, 0, 8, "s_end", 1)
    hidden = Marker(0.19, 0, 1, "control", 0)
    paths = [
        PathNote(start, "slide", [hidden, end]),
        PathNote(replace(start, recovered_controls=((0.09, 0, 1),)), "slide", [hidden, end]),
    ]
    profiles.ground(None, paths, image, 1)
    assert paths[0].points == [end] and paths[1].points == [hidden, end]


@pytest.mark.parametrize("observed", [2, 3])
def test_only_drop_a_redundant_connection_if_all_pulses_agree(monkeypatch, observed):
    times = np.arange(60) / 30
    hits = observed * np.searchsorted([0.3, 0.475, 0.725], times)
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: hits)
    a, b = [Marker(0.2, x, 3, "slide", 1) for x in (1, 10)]
    c, d = [Marker(0.7, x, 4, "s_end", 1) for x in (1, 8)]
    paths = [PathNote(a, "slide", [c]), PathNote(a, "slide", [d]), PathNote(b, "slide", [d])]
    layers.restore(np.zeros((700, 256, 3), "u1"), paths, SimpleNamespace(times=times))
    assert len(paths) == observed
    assert paths[0].head is a and paths[0].points[-1] is c
    assert paths[-1].head is b and paths[-1].points[-1] is d


def test_high_end_needs_the_same_sustain_count_before_and_during_the_climb(monkeypatch):
    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 72)
    times = np.arange(240) / 30
    signal = np.zeros((len(times), 192, 256), "i1")
    signal[(times > 2.5) & (times < 4.5), :, 126:130] = 105
    view = airview.Views(field, times, signal, np.empty((0, 6)))
    head = Marker(0.5, 0, 8, "exslide", 1, branch_confidence=0.98)
    b = Marker(2.5, 7, 2, "s_end", 1, "S", 0.98, air_height=80)
    branch = PathNote(head, head.kind, [b], air_path=[Action(4.325, 7, 2, True, 260)], inferred_rail=True)
    remain = [
        PathNote(Marker(0.5, 9 + x, 2, "slide", 1), "slide", [Marker(7, 9 + x, 2, "s_end", 1)])
        for x in (0, 2)
    ]
    paths = [branch, *remain]
    image = np.zeros((4500, 256, 3), "u1")
    clock = Timing(120, 0, 0, 16, 1, 1)
    pre = np.searchsorted(np.arange(0.75, 2.5, 0.25), times) * 6
    flight = np.searchsorted(np.arange(2.75, 4.5, 0.25), times)
    late = np.searchsorted(np.arange(4.75, 7, 0.25), times) * 2
    for n, expect in [(4, 3), (6, 6)]:
        monkeypatch.setattr("hephaestus.counter.sequence", lambda _, n=n: pre + n * flight + late)
        layers.restore(image, paths, view, timing=clock)
        assert len(paths) == expect
    active = [p for p in paths if p.air_path]
    assert len(active) == 4
    assert all(p.air_path[-1].time == pytest.approx(4.5) and p.stacked for p in active)


def test_down_arrow_under_a_bar_uses_a_separate_short_parent_once(monkeypatch):
    head = Marker(0.3, 0, 6, "exslide", 1, stream=7)
    keys = [head, replace(head, stream=9)]

    def classify(ground, sky, candidates, scale):
        for m in candidates:
            m.air, m.air_confidence = "DL", 0.98

    monkeypatch.setattr(edges, "attach_air", classify)
    edges.covered_down_arrows(None, None, keys, [], 1)
    assert len(keys) == 2
    bar = ElevatedBar(0.302, 4, 4, 5, 0.87)
    for _ in range(2):
        edges.covered_down_arrows(None, None, keys, [bar], 1)
    assert len(keys) == 3 and not head.air
    assert [(k.kind, k.air, k.stream) for k in keys if k.air] == [("ex", "DL", 0)]


def test_open_edge_rail_ends_silently_on_the_hold_only_with_camera_evidence():
    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 70)
    times = np.arange(60) / 30
    signal = np.zeros((len(times), 192, 256), "i1")
    view = airview.Views(field, times, signal, np.empty((0, 6)))
    hi = np.zeros((1200, 256, 3), "u1")
    head = Marker(0.4, 0, 4, "s_end", 1, "S", 1, air_height=80, stem_confidence=0.98)
    p = PathNote(Marker(0.1, 2, 4, "slide", 1), "slide", [head])
    other = PathNote(Marker(1.1, 0, 5, "hold", 1), "hold", [Marker(1.7, 0, 5, "h_end", 1)])
    for y in range(238, 590):
        x = round(32 - (y - 238) / 29)
        hi[y, x - 3 : x + 3, 1] = 192
    returns.edge_landings(view, hi, [p, other], 1)
    assert not p.air_path
    u = np.linspace(0, 1, 3001)
    t = (0.4 + 0.7 * u - times[:, None]) / field.seconds
    delta = 4 * (1 - np.maximum(0, (u - 0.52) / 0.48) ** 2)
    depth = field.judge_y + field.base / field.slope
    y = (
        (depth - 50.1 * delta) / np.maximum(0.74, 1 - 0.01 * delta + 0.9888 * t)
        - field.base / field.slope
        + 0.15
    )
    pitch = field.slope * depth / np.maximum(0.74, 1 - 0.00858 * delta + 0.9943 * t)
    j = np.rint((y - 120) / 3).astype(int)
    i = np.rint((640 - pitch * (6 + u) - 129.5) / 4).astype(int)
    frame, step = np.where((t > 0) & (t < 2.2) & (j >= 0) & (j < 192) & (i >= 0) & (i < 256))
    signal[frame, j[frame, step], i[frame, step]] = 115
    returns.edge_landings(view, hi, [p, other], 1)
    assert ugc.air_kind(p) == "S" and p.air_path[-1].time == pytest.approx(1.1)
    assert p.air_path[-1].height == 0 and all(a.control for a in p.air_path)


def _accelerated_fan():
    g = Field(640, 3.87, 0.0675, 666, 0.193, 0, 90)
    times = np.arange(180) / 60
    v = airview.Views(g, times, np.zeros((len(times), 192, 256), "i1"), np.empty((0, 6)))
    x0 = 1
    w = 6
    speed = 2.5
    ends = np.array([7, 3, 8, 0, 5, 9, 2, 6, 1, 10, 4, 0])
    pulse = 1 + np.arange(1, len(ends) + 1) * 0.0625
    t = times[(times >= 0.985) & (times < 1.98)]
    row = np.arange(398)
    field_time = t[:, None] + row[None, :] * g.seconds / 180 / speed
    columns = (np.arange(128) + 0.5) / 8
    motion = np.interp(field_time, [1, *pulse], [x0, *ends])
    source = np.zeros((len(t), 398, 128, 3), "u1")
    mask = (
        ((field_time >= 1) & (field_time < 1.75))[:, :, None]
        & (columns >= motion[:, :, None])
        & (columns < motion[:, :, None] + w)
    )
    source[mask] = [187, 152, 30]
    faces = []
    for j, (moment, x) in enumerate(zip(pulse, ends)):
        ids = (columns >= x) & (columns < x + w)
        support = (abs(field_time - moment + 0.002) < 0.003)[:, :, None] & ids
        source[support] = (35, 255, 20)
        height = 3 + (j % 3)
        k = g.base / g.slope
        depth = g.judge_y + k
        # A diagonal colored patch near each release, in the camera coordinate system.
        h = np.linspace(0.05, 0.92, 120)[:, None]
        offset = np.linspace(-1.8, 1.8, 55)[None, :]
        down = j % 2
        z = 4 * h + 0.27
        for ix in np.flatnonzero((times >= moment - 0.06) & (times < moment)):
            den = 1 + (moment - times[ix]) * speed / g.seconds - 0.0077 * z
            scale = g.slope * depth / den
            screen = (x + w / 2 - 8 + 2.32 * h + offset) * scale + 640
            y = (depth - 49.3 * z) / den - k
            r = np.rint((y - 120) / 3).astype(int)
            c = np.rint((screen - 129.5) / 4).astype(int)
            v.signal[ix, r.clip(0, 191), c.clip(0, 255)] = -116 if down else 116
        for stamp in t[(moment > t) & (moment < t + 0.13)]:
            q = (moment - stamp) * speed / g.seconds
            y = (depth - 49.3 * height) / (1 + q - 0.0077 * height) - k
            pitch = g.slope * depth * (y + k + 4.3) / (depth - 49.3 * height)
            faces.append((stamp, g.cx + pitch * (x + w / 2 - 8), y, pitch * (2 - 0.25), 8))
    count = (times[:, None] >= pulse).astype(int) @ np.arange(12, 0, -1)
    return v, count, (t, None, source), faces, ends


def test_accelerated_shared_stack_separates_releases_arrows_and_violet_faces(monkeypatch):
    from hephaestus import cascades
    from hephaestus.paths import reconstruct

    view, count, pack, faces, ends = _accelerated_fan()
    coarse = Marker(1, 1, 6, "exslide", 0.94, stream=1, recovered_controls=())
    last = Marker(1.97, 2, 4, "s_end", 0.60, stream=1)
    markers = [coarse, last]
    clock = Timing(120, 0, 0, 70, 1, 1)
    monkeypatch.setattr("hephaestus.counter.sequence", lambda _: count)
    # No release reconstruction on a flat strip, even with identical HUD pulses.
    t, _, data = pack
    monkeypatch.setattr(cascades.speed, "_rectify", lambda *args: (t, None, np.zeros_like(data)))
    assert cascades.recover(None, view, markers, clock, (), (), faces) == ((), ())
    assert markers == [coarse, last]
    monkeypatch.setattr(cascades.speed, "_rectify", lambda *args: pack)
    scrolls, boxes = cascades.recover(None, view, markers, clock, (), (), faces)
    assert len(scrolls) == 1 and scrolls[0].knots() == [(1, 2.5), (1.75, 1)]
    assert [b.height for b in boxes] == [60, 80, 100] * 4
    assert all(b.timeline == 2 and b.width == 2 for b in boxes)
    caps = [m for m in markers if m.kind == "s_end"]
    assert [m.lane for m in caps] == list(ends)
    assert [m.air for m in caps] == ["UR", "DL"] * 6
    notes, lost = reconstruct(np.zeros((1800, 256, 3), "u1"), markers)
    assert not lost and sorted(len(p.points) for p in notes) == list(range(1, 13))
    body, records = ugc.serialize(
        {"title": "Clipped caps", "difficulty": "MASTER"},
        clock,
        notes,
        False,
        [],
        markers,
        crushes=boxes,
        scrolls=scrolls,
    )
    assert all(r["timeline"] == 2 for r in records)
    assert body.count(":C") == 12 and body.rsplit("@USETIL", 1)[1].strip() == "0"
    assert body.index("@USETIL\t2") < body.index(":C") < body.rindex("@USETIL\t0")


def test_vertical_airslide_tracks_a_hidden_dip_and_rejects_continuing_strokes(monkeypatch):
    def ray(times, x, keep):
        z = np.interp(times, [0.4, 0.72, 1.0], [6.0, 7.0, 1.0])
        lines = np.zeros((len(times), len(airview.LEVELS), len(airview.LANES)), "f")
        idx = np.rint(4 * (z - 1)).astype(int)
        rows = np.flatnonzero((times < 1) | keep)
        lines[rows, idx[rows], np.searchsorted(airview.LANES, x)] = 1
        return lines

    head = Marker(0.4, 0, 4, "ex", 1, "S", 0.99, air_height=100, stem_confidence=0.98)
    rail = PathNote(head, "ex", [])
    key = PathNote(Marker(1, 0, 4, "tap", 1), "tap", [])
    action = Action(1, 12, 4, False)
    claimed = PathNote(replace(head, lane=12), "ex", [], air_path=[action])
    paths = [rail, key, claimed, PathNote(replace(key.head, lane=12), "tap", [])]
    monkeypatch.setattr(returns, "volume", lambda keep, times: ray(times, 2, keep))
    returns.vertical_landings(True, paths)
    assert not rail.air_path
    returns.vertical_landings(False, paths)
    assert rail.air_height == 100 and rail.inferred_rail
    assert all(p.control for p in rail.air_path) and max(p.height for p in rail.air_path) >= 115
    assert rail.air_path[-1] == Action(1, 0, 4, True, 0)
    assert claimed.air_path == [action]


def test_repeated_edge_climbs_fit_the_visible_part_but_preserve_the_next_judged_action():
    from hephaestus import rails
    from hephaestus.volume import _geometry

    g = Field(640, 3.87, 0.0675, 666, 0.193, 0, 70)
    times = np.arange(90) / 30
    signal = np.zeros((len(times), 192, 256), "i1")
    view = airview.Views(g, times, signal, np.empty((0, 6)))
    heads = [
        Marker(0.6 + j / 4, x, 4, "ex", 1, "S", 1, air_height=100, stem_confidence=0.92)
        for j, x in enumerate([0, 12, 0, 12, 0])
    ]
    paths = [PathNote(m, "ex", []) for m in heads]
    end = Action(2.1, 0, 4, False)
    paths[-1].air_path = [end]
    rails.alternating_climbs(view, paths)
    assert not any(p.air_path for p in paths[:-1])
    # Forward project rays to a level above the highest sampled camera row.
    u = np.linspace(0.01, 0.45, 1200)
    for m in heads[:-1]:
        q = (m.time + u / 4 - times[:, None]) / g.seconds
        y, pitch = _geometry(g, q, 4 + 19 * u)
        x = g.cx + pitch * (6 + 1.5 * u) * (1 if m.lane else -1)
        rows = np.rint((y - 120) / 3).astype(int)
        columns = np.rint((x - 129.5) / 4).astype(int)
        frames, steps = np.where(
            (q > 0) & (q < 2.1) & (rows >= 0) & (rows < 192) & (columns > 2) & (columns < 253)
        )
        for dx in [-2, -1, 0, 1, 2]:
            signal[frames, rows[frames, steps], columns[frames, steps] + dx] = 107
    rails.alternating_climbs(view, paths)
    assert paths[-1].air_path == [end]
    for p in paths[:-1]:
        assert p.inferred_rail and p.air_height == 80
        assert p.air_path == [Action(p.head.time + 0.25, 15 if p.head.lane else 0, 1, True, 460)]


def test_drop_to_an_unclaimed_bar_keeps_the_initial_high_plateau():
    from hephaestus.volume import _geometry

    g = Field(640, 3.87, 0.0675, 666, 0.193, 0, 70)
    times = np.arange(60) / 30
    signal = np.zeros((len(times), 192, 256), "i1")
    view = airview.Views(g, times, signal, np.empty((0, 6)))
    m = Marker(0.45, 0, 4, "ex", 1, "S", 1, air_height=160, stem_confidence=0.97)
    path = PathNote(m, "ex", [])
    bar = ElevatedBar(1.45, 0, 4, 5, 0.97)
    returns.elevated_actions(view, [path], [bar])
    assert not path.air_path
    u = np.linspace(0, 1, 3800)
    q = (m.time + u - times[:, None]) / g.seconds
    y, pitch = _geometry(g, q, 8 - 4 * np.maximum(0, (u - 0.72) / 0.28))
    j = np.rint((y - 120) / 3).astype(int)
    i = np.rint((g.cx - pitch * 6 - 129.5) / 4).astype(int)
    frame, step = np.where((q > 0) & (q < 2.2) & (j >= 0) & (j < 192) & (i >= 0) & (i < 256))
    signal[frame, j[frame, step], i[frame, step]] = 115
    returns.elevated_actions(view, [path], [bar])
    assert path.air_height == 160
    plateau, action = path.air_path
    assert plateau.control and plateau.height == 160
    assert plateau.time == pytest.approx(1.17, abs=0.024)
    assert action == Action(1.45, 0, 4, False, 80)
