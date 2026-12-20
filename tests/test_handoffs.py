"""Projection and ownership tests for consecutive AIR launches."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from hephaestus import airview, handoffs, tiers, ugc
from hephaestus.air import Action
from hephaestus.edges import Marker
from hephaestus.elevation import ElevatedBar
from hephaestus.paths import PathNote
from hephaestus.projection import COL, HZ, Field
from hephaestus.rhythm import Timing
from hephaestus.volume import _geometry


def _view():
    field = Field(640, 3.87, 0.0675, 666, 0.193, 0, 70)
    times = np.arange(90) / 30
    return airview.Views(field, times, np.zeros((len(times), 192, 256), "i1"), np.empty((0, 6)))


def test_landings_start_new_parents_only_on_their_own_up_arrows(monkeypatch):
    clock = Timing(150, 0, 0, 10, 1, 0)
    head = Marker(0.4, 0, 4, "ex", 1, "S", 1, air_height=80, stem_confidence=1)
    last = Marker(1.2, 0, 4, "tap", 1, "UC", 1)
    keys = [head, last]
    bars = [ElevatedBar(0.8, 10, 4, 1, 1), ElevatedBar(1.2, 0, 4, 1, 1)]
    v = _view()
    image = np.zeros((1200, 256, 3), "u1")
    # Preserve the original marker list when the apparent action is from
    # a different moving rail and the camera cannot see a new launch.
    monkeypatch.setattr(handoffs.airscroll, "fast_direction", lambda *args: None)
    handoffs.recover(v, image, keys, bars, clock)
    assert keys == [head, last] and not head.air_curve
    monkeypatch.setattr(handoffs.airscroll, "fast_direction", lambda *args: ("UC", 0.88))
    handoffs.recover(v, image, keys, bars, clock)
    assert keys == [head, last]
    # Fit a continuous pair of independent arcs. Each has its own high
    # start and a single action back on the floor.
    for j in range(2):
        u = np.linspace(0, 1, 1801)
        distance = (0.4 + 0.4 * (j + u) - v.times[:, None]) / v.field.seconds
        base = np.where(u <= 0.5, 5, 1)
        level = base + (7 - base) * np.maximum(0, 1 - (2 * u - 1) ** 2) ** 0.64
        x = 2 + np.clip(16 * (u - 0.5) + 5, 0, 10)
        y, pitch = _geometry(v.field, distance, level - 1)
        px = v.field.cx + pitch * ((x if not j else 14 - x) - 8)
        ix = np.rint((px - 129.5) / 4).astype(int)
        iy = np.rint((y - 120) / 3).astype(int)
        f, k = np.where(
            (distance > 0) & (distance < 2.2) & (ix > 1) & (ix < 254) & (iy >= 0) & (iy < 192)
        )
        for offset in (-1, 0, 1):
            v.signal[f, iy[f, k], ix[f, k] + offset] = 110
    handoffs.recover(v, image, keys, bars, clock)
    assert [m.air for m in keys] == ["S", "S", "UC"]
    assert keys[1].lane == 10 and keys[1].time == pytest.approx(0.8)
    for start, end in pairwise(keys):
        assert [p[1:] for p in start.air_curve if not p[-1]] == [(end.lane, 4, 0, False)]
        assert max(p[3] for p in start.air_curve) > 100


def test_a_paired_sweep_needs_separate_complementary_green_lines():
    high = np.zeros((1000, 256, 3), "u1")
    a = Marker(0.2, 0, 4, "s_end", 1, "S")
    b = Action(1.2, 12, 4, False)
    yy = np.arange(120, 721)
    q = (yy - 120) / HZ

    def draw(centers):
        x = np.rint(centers * COL - 0.5).astype(int)
        high[yy[:, None], x[:, None] + np.arange(-1, 2), 1] = 212

    draw(2 + 12 * q * q)
    assert not handoffs._double(high, a, b, 0)
    draw(14 - 12 * (1 - q) ** 2)
    arcs = handoffs._double(high, a, b, 0)
    assert len(arcs) == 2
    for arc in arcs:
        assert arc[-1] is b and all(m.control for m in arc[:-1])
    assert arcs[0][0].time > arcs[1][0].time


def test_tier_disappearance_and_camera_speed_are_measured_independently():
    v = _view()
    g = v.field
    horizon = g.base / g.slope
    depth = g.judge_y + horizon
    z = 3
    p = g.slope * depth / (1 - 0.0077 * z)
    x = round((g.cx - 4 * p - 129.5) / 4)
    y = round(((depth - 49.3 * z) / (1 - 0.0077 * z) - horizon - 120) / 3)
    v.signal[15:27, y, x] = 90
    assert tiers._release(v, 0.5, 2, 4, z) == pytest.approx((26.5) / 30)
    assert tiers._release(v, 0.5, 10, 4, z) is None
    bars = []
    doors = [(1, 2, 4, z), (1, 10, 4, z)]
    for stop, lane, width, level in doors:
        for dt in (0.025, 0.05, 0.075):
            den = 1.018 - 0.0123 * level + 2 * dt / g.seconds
            pitch = g.slope * depth / den
            cy = (depth - 51.35 * level) / den - horizon
            bars.append(
                (
                    stop - dt,
                    g.cx + 1 + pitch * (lane - 8),
                    cy - 5,
                    pitch * width,
                    10,
                    cy,
                )
            )
    assert tiers._scale(v._replace(boxes=np.array(bars)), doors) == 2
    assert tiers._scale(v._replace(boxes=np.array(bars[:3])), doors) is None


def test_short_tips_remain_quiet_and_do_not_extend_existing_air(monkeypatch):
    clock = Timing(150, 0, 0, 30, 1, 1)
    anchor = Marker(1, 0, 4, "ex", 1, "S", 1, air_height=160, stem_confidence=1)
    paths = [
        PathNote(replace(anchor, lane=x, time=t), "ex", []) for t in (1.0, 1.18) for x in (0, 4)
    ]
    active = PathNote(replace(anchor, lane=8), "ex", [], air_path=[Action(1.3, 8, 4, False, 80)])
    monkeypatch.setattr(tiers, "_glint", lambda *_: np.ones(15))
    tiers.high_tips(None, [*paths, active], clock)
    assert not any(p.air_path for p in paths)
    monkeypatch.setattr(tiers, "_glint", lambda *_: np.r_[np.ones(7), np.zeros(8)])
    tiers.high_tips(None, [*paths, active], clock)
    assert active.air_path == [Action(1.3, 8, 4, False, 80)]
    body, events = ugc.serialize(
        {"title": "Glint", "difficulty": "MASTER"}, clock, paths, False, []
    )
    assert body.count("#5>c") == 4
    assert all(ev["air_path"][0]["control"] and ev["air_path"][0]["height"] == 160 for ev in events)


def test_repeated_actions_belong_to_their_individual_launches(monkeypatch):
    clock = Timing(150, 0, 0, 24, 1, 1)
    heads = [
        Marker(t, x, 4, "ex", 1, "S", 1, air_height=80)
        for t, x in zip((0.4, 0.7, 1.0, 1.3), (8, 4, 7, 5), strict=True)
    ]
    heads[2].air = "UC"
    heads[2].air_height = None
    bars = [ElevatedBar(m.time + 0.3, 6, 4, 5, 0.98) for m in heads]
    view = _view()
    handoffs.recover(view, None, heads, bars, clock)
    assert not any(m.air_curve for m in heads)
    assert heads[2].air == "UC"

    def signal(_, t, x, z):
        i = int((t[0, 0] - 0.4) / 0.3)
        source = heads[i]
        u = np.minimum((t - source.time) / 0.1, 1)
        line = 8 + (source.lane - 6) * (1 - u)
        return np.exp(-80 * (line - x) ** 2), np.ones_like(t)

    monkeypatch.setattr(handoffs.evidence, "line_values", signal)
    handoffs.recover(view, None, heads, bars, clock)
    for m, b in zip(heads, bars, strict=True):
        assert m.air == "S" and m.air_height == 80
        assert len(m.air_curve) == 2
        turn, end = m.air_curve
        assert turn[0] == pytest.approx(0.1)
        assert turn[1:] == (6, 4, 80, True)
        assert m.time + end[0] == pytest.approx(b.time)
        assert end[1:] == (6, 4, 80, False)


def test_mirrored_fans_require_flick_faces_and_growing_crests_on_both_sides(
    monkeypatch,
):
    from hephaestus import air_fans

    clock = Timing(150, 0, 0, 24, 1, 1)
    grid = np.zeros((1200, 16 * COL, 3), "u1")
    high = np.zeros_like(grid)
    keys = [Marker(0.4, x, 4, "ex", 1, "S", 1, air_height=80) for x in (4, 8)]
    for t, size in ((0.8, 3), (1.2, 4)):
        for x, direction in [(8 - size, "DL"), (8, "DR")]:
            keys.append(Marker(t, x, size, "ex", 1, direction, 1))
        for x, direction in [(4 - size, "UL"), (10 + size, "UR")]:
            keys.append(Marker(t + 0.025, x, 2, "flick", 1, direction, 1))
        y = round(t * HZ)
        for left in (6 - size, 8 + size):
            grid[y + 4 : y + 10, left * COL : (left + 2) * COL] = 155
    keys.extend(Marker(1.6, x, 4, "hold", 1) for x in (4, 8))
    # Use a real elevated strip and require support in the camera as well.
    for step, columns in enumerate(((4,), (3.5, 2.5), (3.5, 2.5, 1.5))):
        start = round((0.4 + step * 0.4) * HZ)
        for center in columns:
            for c in (center, 16 - center):
                x = round(c * COL)
                high[start : start + 240, x - 2 : x + 2, 1] = 206
    view = _view()
    air_fans.recover(view, grid, high, keys, clock)
    assert not any(m.air_curve for m in keys)
    monkeypatch.setattr(air_fans.volume, "line_values", lambda v, t, x, z: (np.ones_like(t), None))
    partial = grid.copy()
    partial[:, : 8 * COL] = 0
    air_fans.recover(view, partial, high, keys, clock)
    assert not any(m.air_curve for m in keys)
    air_fans.recover(view, grid, high, keys, clock)
    rails = [m for m in keys if m.air_curve]
    assert len(rails) == 6
    assert [m.kind for m in rails] == ["ex", "ex", "flick", "flick", "flick", "flick"]
    for m in rails:
        assert all(a[-1] for a in m.air_curve)
        assert m.time + m.air_curve[-1][0] == pytest.approx(1.6)
    assert sorted(m.air_curve[-1][1] for m in rails) == [4, 5, 6, 8, 9, 10]
    air_fans.recover(view, grid, high, keys, clock)
    assert len([m for m in keys if m.air_curve]) == 6


def test_stationary_action_before_the_stem_window_needs_a_matching_repeat():
    clock = Timing(150, 0, 0, 10, 1, 1)
    m = Marker(0.4, 0, 4, "tap", 1, "S", 1, air_height=80, stem_confidence=1)
    n = replace(m, time=0.8, lane=12)
    tail = replace(m, time=1.2, kind="s_end")
    bars = [ElevatedBar(key.time + 0.025, key.lane, key.width, 5, 1) for key in (m, n, tail)]
    tiers.short_holds([m, tail], bars)
    assert m.air == "S" and not m.air_curve
    tiers.short_holds([m, n, tail], bars)
    assert tail.air == "S" and not tail.air_curve
    paths = []
    for key in (m, n):
        assert key.air == "H"
        [(dt, x, size, height, quiet)] = key.air_curve
        paths.append(
            PathNote(key, "tap", [], air_path=[Action(key.time + dt, x, size, quiet, height)])
        )
    _, events = ugc.serialize({"title": "Release", "difficulty": "MASTER"}, clock, paths, False, [])
    assert all(
        e["air"] == "H"
        and e["air_path"][0]["tick"] - e["tick"] == 30
        and not e["air_path"][0]["control"]
        for e in events
    )


def test_two_visible_arms_share_an_airhold_without_adding_an_extra_tap():
    from hephaestus import layers

    v = _view()
    a = Marker(0.3, 8, 6, "slide", 0.92)
    missing = replace(a, lane=2)
    tip = Marker(0.9, 6, 4, "s_end", 1, "H", 1, air_height=80)
    arm = PathNote(
        a,
        "slide",
        [Marker(0.5, 6, 4, "control", 1), tip],
        air_path=[Action(1.1, 6, 4, False), Action(1.3, 6, 4, False)],
    )
    paths = [arm, PathNote(missing, "tap", [])]
    grid = np.zeros((1600, COL * 16, 3), "u1")
    stamps = np.array([0.38, 0.52, 0.68, 0.82, 1.18, 1.38])
    hits = np.searchsorted(stamps, v.times) * 2
    y = np.arange(round(0.3 * HZ), round(0.5 * HZ) + 1)
    x = np.rint((11 - 3 * (y / HZ - 0.3) / 0.2) * COL - 0.5).astype(int)
    offsets = np.arange(-2, 3)
    grid[y[:, None], x[:, None] + offsets] = (226, 212, 50)
    layers._shared_release(grid, grid, paths, [], v, hits)
    assert paths[1].kind == "tap"
    grid[y[:, None], 255 - x[:, None] + offsets] = (226, 212, 50)
    layers._shared_release(grid, grid, paths, [], v, hits // 2)
    assert paths[1].kind == "tap"
    layers._shared_release(grid, grid, paths, [], v, hits)
    assert len(paths) == 2
    assert [p.head for p in paths] == [a, missing]
    assert all(p.kind == "slide" and p.stacked and p.points[-1] is tip for p in paths)
    assert paths[1].air_path == arm.air_path and paths[1].air_path is not arm.air_path


def test_tap_inside_a_slide_requires_two_blue_edges_and_counted_sustains(monkeypatch):
    from hephaestus import multiplicity

    v = _view()
    a = Marker(0.5, 6, 4, "tap", 1, "S", 1, air_height=80, stem_confidence=1)
    ends = [Marker(1.5, 0, 16, "exslide", 1, stream=i) for i in (2, 3)]
    markers = [a, Marker(0.5, 5, 5, "slide", 0.8), Marker(0.5, 6, 5, "slide", 0.8), *ends]
    bars = [ElevatedBar(1.5, 7, 2, 5, 1)]
    grid = np.zeros((1200, COL * 16, 3), "u1")
    y = np.arange(310, 890)
    edge = np.minimum(6, 5 + (y - 300) / 450)
    visible = np.abs((np.arange(16 * COL) + 0.5) / COL - 8) < (8 - edge[:, None])
    grid[y, :, 0] = visible * 140
    grid[298:302, 5 * COL : 6 * COL, 0] = 210
    counts = np.searchsorted([0.69, 0.86, 1.03, 1.2, 1.37], v.times) * 2
    monkeypatch.setattr(multiplicity.counter, "sequence", lambda view: counts)
    multiplicity.nested_starts(grid, markers, v, bars)
    assert len(markers) == 5
    grid[298:302, 10 * COL : 11 * COL, 0] = 210
    multiplicity.nested_starts(grid, markers, v, bars)
    assert a in markers and all(m in markers for m in ends)
    pair = [m for m in markers if m.stream > 3]
    assert [(m.kind, m.lane, m.width) for m in pair] == [("slide", 5, 6), ("s_end", 6, 4)]
    assert pair[0].recovered_controls == ((0.75, 6, 4),)


def test_a_shared_center_release_mirrors_each_turn_before_reaching_the_edge(monkeypatch):
    from hephaestus import layers, returns

    v = _view()
    head = Marker(0.25, 0, 16, "exslide", 1)
    tail = Marker(0.85, 6, 4, "s_end", 1, "S", 1, air_height=80)
    landing = [Marker(1.45, x, 8, "ex", 1, "DC", 1) for x in (0, 8)]
    tracks = [PathNote(head, "exslide", [tail])]
    grid = np.zeros((1200, 16 * COL, 3), "u1")
    ts = np.arange(460, 730)
    f = (ts / HZ - tail.time + 0.0071) / 0.6
    left = np.interp(f, [0, 0.125, 0.375, 0.5], [8, 7, 3, 2])
    for x in (left, 16 - left):
        col = np.rint(x * COL - 0.5).astype(int)
        grid[ts[:, None], col[:, None] + np.arange(-2, 3), 1] = 221
    hits = 2 * np.searchsorted([0.32, 0.45, 0.60, 0.75], v.times)
    monkeypatch.setattr(returns.evidence, "line_values", lambda v, t, x, z: (np.ones_like(x), None))
    layers._shared_release(grid, grid, tracks, landing, v, hits)
    assert len(tracks) == 2
    a, b = (p.air_path for p in tracks)
    assert [m.lane for m in a[:3]] == [5, 1, 0]
    for x, y in zip(a, b, strict=True):
        assert x.lane + y.lane + x.width == 16
        assert replace(x, lane=y.lane) == y
        assert x.control
