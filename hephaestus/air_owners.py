"""Disambiguate neighboring AIR starts and resolve shared actions."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import volume as evidence
from .paths import _center


def _mirrored(ps, bars):
    groups = defaultdict(list)
    for p in ps:
        if not p.kind.endswith("slide") or not p.points or p.head.exterior:
            continue
        a = p.points[-1]
        if _center(a) == 8 and not (a.air_curve or a.exterior or a.timeline):
            groups[a.time, a.width].append(p)
    for row in groups.values():
        if len(row) != 2:
            continue
        first, second = sorted(row, key=lambda q: -len(q.air_path))
        line = first.air_path
        if len(line) < 3 or second.air_path or second.points[-1].air not in ("", "UC", "S"):
            continue
        if first.air_height != 80 or any(m.height != 80 for m in line):
            continue
        end = line[-1]
        if end.control or abs(_center(end) - 8) < 1 or any(not q.control for q in line[:-1]):
            continue
        bounds = [
            (b.lane, b.width)
            for b in bars
            if abs(b.time - end.time) < 0.012 and abs(b.level - 5) < 0.1 and b.confidence > 0.7
        ]
        if (16 - end.lane - end.width, end.width) not in bounds:
            continue
        yield first, second


def _reroute(ps):
    flight = [q for q in ps if q.air_path and not q.head.exterior and not q.head.timeline]
    for p in flight:
        hits = [m for m in p.air_path if not m.control]
        if len(hits) < 2:
            continue
        prev, end = hits[-2:]
        if end.time - prev.time < 0.24 or end.height != 80:
            continue
        for q in flight:
            a = q.points[-1] if q.points else q.head
            if a.air != "S" or a.air_curve or q.air_height != 80 or q is p:
                continue
            if (
                not prev.time + 0.018 < a.time < end.time - 0.12
                or abs(q.air_path[-1].time - end.time) > 0.025
            ):
                continue
            if not q.air_path[-1].control or any(not m.control for m in q.air_path):
                continue
            if abs(_center(a) - _center(end)) > 0.25:
                continue
            yield p, q, prev, end


def remove_shadows(ms, bars):
    """A tap drawn through a pair of active holds may inherit their green stem."""
    for m in ms:
        if (
            m.air != "H"
            or m.stem_confidence > 0.1
            or m.air_curve
            or m.timeline
            or m.stream
            or m.exterior
            or m.kind not in ("ex", "tap")
        ):
            continue
        nearby = [
            q
            for q in ms
            if q.air == "H"
            and q.stem_confidence > 0.95
            and q.width == m.width
            and q.air_height == 80
            and not q.air_curve
            and not q.exterior
            and not q.timeline
            and 0.037 < m.time - q.time < 0.20
        ]
        twins = [
            q
            for q in nearby
            if q.lane == m.lane
            and any(v.time == q.time and abs(v.lane - q.lane) == q.width for v in nearby)
        ]
        if len(twins) != 1:
            continue
        a = twins[0]
        obs = [
            b
            for b in bars
            if (a.lane, a.width) == (b.lane, b.width)
            and a.time < b.time < a.time + 0.63
            and b.confidence > 0.75
            and abs(b.level - 5) < 0.1
        ]
        if len(obs) != 1 or obs[0].time < m.time + 0.12:
            continue
        end = obs[0].time
        if not any(
            abs(b.time - end) < 0.008
            and b.width == a.width
            and abs(b.lane - a.lane) == a.width
            and b.confidence > 0.75
            and abs(b.level - 5) < 0.1
            for b in bars
        ):
            continue
        m.air = ""
        m.air_confidence = 0.65
        m.air_height = None


def resolve(ps, view, bars):
    """Only assign a second rail if its green stroke and pink lip agree."""
    for p, q in _mirrored(ps, bars):
        a = p.points[-1]
        b = p.air_path[-1]
        src = p.air_path
        if abs(p.head.time - q.head.time) > 0.01 or _center(p.head) + _center(q.head) != 16:
            continue
        if not 0.16 < b.time - a.time < 2 or q.inferred_parent:
            continue
        shape = [a, *src]
        t = np.linspace(a.time + 0.012, b.time - 0.012, 80)
        x = np.interp(t, [m.time for m in shape], [_center(m) for m in shape])
        if np.max(abs(x - 8)) < 2.5:
            continue
        pairs = []
        for centers in (x, 16 - x):
            power, _ = evidence.line_values(view, t, centers, np.full_like(t, 5))
            pairs.append(
                power.mean() > 0.56 and min(h.mean() for h in np.array_split(power, 4)) > 0.37
            )
        if all(pairs):
            q.air_path = [replace(m, lane=16 - m.lane - m.width) for m in src]
            q.air_height = 80
            q.shared_steps = True
    # A later quiet line may be missing the action claimed by a distant stem.
    for p, q, prev, end in _reroute(ps):
        a = q.points[-1] if q.points else q.head
        if len(q.air_path) != 1 or abs(_center(a) - _center(prev)) <= 1.5:
            continue
        if p.air_path[-1] != end or prev.height != 80:
            continue
        u = np.linspace(0.05, 0.96, 80)

        def energy(m, end=end, u=u):
            t = m.time + (end.time - m.time) * u
            x = _center(m) + (_center(end) - _center(m)) * u
            response, _ = evidence.line_values(view, t, x, np.full_like(u, 5))
            return response

        present = energy(a)
        prior = energy(prev)
        if (
            min(row.mean() for row in np.array_split(present, 4)) < 0.28
            or present.mean() - prior.mean() < 0.26
        ):
            continue
        p.air_path = p.air_path[: p.air_path.index(prev) + 1]
        q.air_path = [end]
        q.inferred_rail = False
