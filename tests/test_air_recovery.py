"""Ownership and height checks for occluded or overlapping AIR notes."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from hephaestus import air_landing, air_owners, air_repeats, gold_sweeps
from hephaestus.air import Action
from hephaestus.edges import Marker
from hephaestus.elevation import ElevatedBar
from hephaestus.paths import PathNote
from hephaestus.rhythm import Timing


def test_tap_inside_paired_holds_requires_an_independent_stem():
    a = Marker(0.5, 4, 4, "ex", 1, "H", 1, air_height=80, stem_confidence=1)
    left = replace(a, lane=0)
    tap = replace(a, time=0.61, stem_confidence=0)
    buttons = [a, left, tap]
    bars = [ElevatedBar(0.95, x, 4, 5, 1) for x in (0, 4)]
    air_owners.remove_shadows(buttons, bars[1:])
    assert tap.air == "H"
    air_owners.remove_shadows(buttons, bars)
    assert tap.kind == "ex" and tap.air == "" and tap.air_height is None
    assert a.air == left.air == "H"


def test_new_anchor_takes_the_last_action_only_with_continuous_support(monkeypatch):
    first = PathNote(
        Marker(0.3, 0, 6, "ex", 1, "S"),
        "ex",
        [],
        air_path=[Action(0.65, 2, 2, False), Action(0.72, 7, 2, True), Action(1.6, 7, 2, False)],
    )
    next_head = PathNote(
        Marker(0.85, 5, 6, "ex", 1, "S"),
        "ex",
        [],
        air_path=[Action(1.596, 5, 6, True)],
        inferred_rail=True,
    )
    notes = [first, next_head]
    monkeypatch.setattr(
        air_owners.evidence, "line_values", lambda v, t, x, z: (np.ones_like(t), None)
    )
    air_owners.resolve(notes, None, [])
    assert len(first.air_path) == 3 and next_head.inferred_rail
    monkeypatch.setattr(
        air_owners.evidence, "line_values", lambda v, t, x, z: (np.exp(-20 * (x - 8) ** 2), None)
    )
    air_owners.resolve(notes, None, [])
    assert first.air_path == [Action(0.65, 2, 2, False)]
    assert next_head.air_path == [Action(1.6, 7, 2, False)] and not next_head.inferred_rail


def test_repeated_low_arcs_expose_only_the_measured_actions(monkeypatch):
    clock = Timing(150, 0, 0, 16, 1, 1)
    head = Marker(0.4, 7, 4, "ex", 1, "S", 1, air_height=80)
    bars = [ElevatedBar(0.8, 6, 4, 3, 1), ElevatedBar(1.2, 5, 4, 3, 1)]

    def signal(_, t, x, z):
        i = np.clip(np.floor((t - 0.4) / 0.4), 0, 1)
        u = (t - 0.4) / 0.4 - i
        start = 9 - i
        position = start + np.interp(u, [0, 0.25, 0.75, 1], [0, 2, -2, -1])
        level = 6 - np.where((i == 0) & (u < 0.5), 1, 3) * abs(1 - 2 * u) ** 2
        return np.exp(-2.5 * (x - position) ** 2 - 1.5 * (z - level) ** 2), None

    monkeypatch.setattr(air_repeats.volume, "line_values", signal)
    air_repeats.recover(None, [head], bars[:1], clock)
    assert not head.air_curve
    air_repeats.recover(None, [head], bars, clock)
    assert all(a[0] < b[0] for a, b in pairwise(head.air_curve))
    assert [(round(dt, 3), x, w, z) for dt, x, w, z, quiet in head.air_curve if not quiet] == [
        (0.4, 6, 4, 40),
        (0.8, 5, 4, 40),
    ]
    assert max(q[3] for q in head.air_curve) >= 95


def test_uncounted_landing_tracks_lateral_motion_and_preserves_existing_owners(monkeypatch):
    head = Marker(0.4, 6, 4, "ex", 1, "S", 1, air_height=80, stem_confidence=1)
    end = Marker(1.0, 5, 6, "ex", 1, "DC")
    line = PathNote(head, "ex", [])
    markers = [head, end]

    def signal(_, t, x, z):
        u = (t - 0.4) / 0.6
        center = 8 - 2 * np.sin(np.pi * u)
        height = 5 - 4 * u**4
        return np.exp(-2 * (x - center) ** 2 - 1.5 * (z - height) ** 2), np.full_like(t, 8)

    monkeypatch.setattr(air_landing.volume, "line_values", signal)
    air_landing.recover(None, [line], markers, [])
    assert line.inferred_rail and line.air_path
    assert all(m.control for m in line.air_path)
    assert min(m.lane for m in line.air_path) == 4
    last = line.air_path[-1]
    assert (last.time, last.width, last.height) == (1.0, 4, 0)
    original = line.air_path
    air_landing.recover(None, [line], markers, [])
    assert line.air_path is original


def test_measured_alternation_distinguishes_a_centered_stem_from_a_folding_one(monkeypatch):
    def signal(_, t, x, z):
        sample = np.rint((t - 0.3) / 0.025).astype(int)
        side = np.where((sample % 4) < 2, 7.5, 8.5)
        active = (sample >= 12) & (sample < 108)
        target = np.where(active, side, 8)
        level = 9.25 - (t - 0.3)
        return np.exp(-30 * (target - x) ** 2 - 1.5 * (level - z) ** 2), None

    monkeypatch.setattr(
        gold_sweeps.volume, "line_values", lambda v, t, x, z: (np.ones_like(t), None)
    )
    assert gold_sweeps._zigzag(None, 0.3, 3.3, 0.025, 2) is None
    monkeypatch.setattr(gold_sweeps.volume, "line_values", signal)
    peak, curve = gold_sweeps._zigzag(None, 0.3, 3.3, 0.025, 2)
    assert peak == 160
    assert curve[-1] == (pytest.approx(3), 7, 2, 80, False)
    assert {x for dt, x, w, z, c in curve if w == 3} == {6, 7}
    assert all(m[-1] for m in curve[:-1])
