"""Separate long stationary SLIDEs behind a moving double layer."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import contours, counter, steps
from .edges import Marker
from .paths import _center
from .projection import HZ


def _stationary(f):
    """Long steady cyan ridge above a broad ribbon, possibly covered by several moving paths."""
    im = f[::4]
    centers = []
    for x in np.arange(4.0, 12.25, 0.5):
        if x == 8:
            continue
        p = round(x * 16)
        sig = im[:, p - 10 : p + 10].astype("i2")
        blue, g, r = np.moveaxis(sig, 2, 0)
        y = np.minimum(blue, g) - 0.4 * r
        peak = y[:, 7:13].max(1)
        sides = np.maximum(y[:, :3].mean(1), y[:, -3:].mean(1))
        stable = (peak > 170) & (peak > sides + 31)
        active = uniform_filter1d(stable.astype("f"), 52) > 0.62
        runs = np.diff(np.r_[0, active, 0])
        for a, b in zip(np.where(runs == 1)[0], np.where(runs == -1)[0]):
            if b - a < 2.4 * (HZ // 4):
                continue
            band = im[a:b, :, 0]
            w = round(min(x, 16 - x) * 2)
            region = band[:, round((x - w / 2 + 1) * 16) : round((x + w / 2 - 1) * 16)]
            pct = (region > 58).mean(1)
            if np.median(pct) < 0.78:
                continue
            centers.append((a / (HZ // 4), b / (HZ // 4), x, w, np.mean(stable[a:b])))
    return centers


def _branches(f, a, b, until, avoid):
    time = np.arange(0, until - 0.015, 1 / HZ) + a.time
    u = (time - a.time) / (until * 0.86)
    x = _center(a) + (_center(b) - _center(a)) * (1 - np.maximum(0, 1 - u) ** 2.45)
    img = f[np.rint((time - 0.001) * HZ).astype(int)]
    signal, power = contours.signal(img, False)
    dx = (np.arange(signal.shape[1]) + 0.5) / 16
    pts = np.argmax(signal - 0.16 * abs(dx - x[:, None]) - 0.64 * (abs(dx[None, :] - avoid) < 0.44), axis=1)
    loc = np.arange(len(time))
    value = signal[loc, pts]
    cols = (pts[:, None] + np.arange(-6, 7)).clip(0, 255)
    data = power[loc[:, None], cols]
    mass = np.maximum(0, data - np.maximum(data[:, 0], data[:, -1])[:, None]) ** 1.4
    mid = (mass * cols).sum(1) / np.maximum(0.01, mass.sum(1))
    obs = (np.where(mass.sum(1) > 1, mid, pts) + 0.5) / 16
    valid = (value > 0.24) & (abs(obs - x) < 1.88) & (abs(obs - avoid) > 0.48) & (u > 0.026)
    t = time[valid]
    z = obs[valid]
    return t - a.time, z


def _profile(f, chains, x):
    spans = [b.time - a.time for chain in chains for a, b in pairwise(chain) if a.lane != b.lane]
    if len(spans) < 3 or not 0.11 < min(spans) < 1.3:
        return
    span = min(spans)
    groups = []
    for chain in chains:
        for a, b in pairwise(chain):
            if a.lane == b.lane:
                continue
            t, z = _branches(f, a, b, span, x)
            if len(t) < 12:
                return
            group = (a, b, t, z)
            groups.append(group)
    grid = np.arange(0.012, span - 0.003, 1 / HZ)
    seq = []
    for a, b, t, z in groups:
        signed = np.sign(b.lane - a.lane)
        offset = (z - _center(a)) * signed
        y = np.interp(grid, t, offset, left=0, right=abs(_center(a) - _center(b)))
        if a.width != b.width:
            y -= 0.5 * (b.width - a.width) * signed
        seq.append(y)
    return grid, np.array(seq)


def _wedge(f, m, tail, x, guess):
    samples = np.arange(round(m.time * HZ) + 8, round(guess * HZ) + 16, 2)
    if len(samples) < 18 or samples[0] < 0 or samples[-1] >= len(f):
        return None, 0.0, 0.0
    vals = f[samples].astype("f")
    _, g, r = np.moveaxis(vals, 2, 0)
    light = g - 0.33 * r
    times = samples / HZ + 0.001
    knots = np.arange(guess - 0.088, guess + 0.061, 0.0005)
    z = _center(m)
    sc = []
    for end in [_center(tail), x]:
        progress = np.minimum(1, (times - m.time) / (knots[:, None] - m.time))
        center = z + (end - z) * progress
        col = (16 * center - 0.5).clip(0, 254.99)
        l = col.astype(int)
        j = np.arange(len(samples))
        val = light[j, l] * (l + 1 - col) + light[j, l + 1] * (col - l)
        sc.append(np.mean(np.maximum(val - 75, 0), 1))
    score = np.mean(sc, 0)
    i = np.argmax(score)
    return float(knots[i]), score[i], score[i] - np.median(score)


def _moves(f, chains, center):
    profile = _profile(f, chains, center)
    if profile is None:
        return
    grid, ys = profile
    count = max(abs(p.lane - q.lane) for chain in chains for p, q in pairwise(chain))
    levels = np.arange(1, count + 1)
    estimates = []
    for y in ys:
        pred = np.interp(levels[:-1], np.maximum.accumulate(y), grid, right=np.nan)
        last = np.flatnonzero(y >= count - 0.047)
        estimates.append(np.r_[pred, grid[last[0]] if len(last) else np.nan])
    if count < 4 or np.isnan(estimates).all(0).any():
        return
    times = np.nanmedian(estimates, axis=0)
    times[-3:-1] = np.nanquantile(np.asarray(estimates)[:, -3:-1], 0.78, axis=0)
    return times


def recover(f, ms, v, clock):
    out = []
    drop = set()
    serial = max((m.stream for m in ms), default=0)
    if not any(m.kind == "s_step" and not m.stream for m in ms):
        return
    for low, high, x, width, score in _stationary(f):
        if score < 0.80:
            continue
        roots = [m for m in ms if m.kind.endswith("slide") and 0.02 < low - m.time < 1.31]
        ends = [m for m in ms if m.kind == "s_end" and 0.23 < m.time - high < 3.94]
        if len(roots) != 1 or not ends:
            continue
        a = roots[0]
        tail = ends[0]
        core = next((m for m in ms if m.kind == "s_end" and abs(m.time - high) < 0.16), None)
        if not core:
            continue
        turn = next(
            (
                m
                for m in ms
                if m.kind == "s_step"
                and core.time < m.time < tail.time
                and (m.lane, m.width) == (tail.lane, tail.width)
            ),
            None,
        )
        if not turn:
            continue
        block = [
            m
            for m in ms
            if a.time <= m.time <= turn.time and m.kind in ("s_end", "s_step", "slide", "exslide")
        ]
        heads = [m for m in block if m.kind.endswith("slide")]
        if len(heads) < 3 or any(
            m.stream or m.timeline or m.exterior or m.air_curve or id(m) in drop for m in block + [tail]
        ):
            continue
        if len({m.time for m in heads}) != len(heads) or _center(a) == x or a.width >= width:
            continue
        cap = []
        for _, nxt in pairwise(heads):
            stop = next(
                (m for m in block if m.kind in ("s_step", "s_end") and abs(m.time - nxt.time) < 0.006), None
            )
            if stop:
                cap.append(stop)
            else:
                break
        if len(cap) != len(heads) - 2:
            continue
        cap.extend([core, turn])
        paths = [
            [h, *[m for m in block if h.time < m.time < e.time and m.kind == "s_step"], e]
            for h, e in zip(heads, cap)
        ]
        if any(m.air for p in paths for m in p[:-1]):
            continue
        if (
            any(p[0].time >= p[-1].time for p in paths)
            or heads[-1].time >= core.time
            or len(paths[0]) != 2
            or len(paths[-1]) != 2
            or cap[0].time <= low + 0.1
            or len({id(m) for p in paths for m in p}) != len(block)
        ):
            continue
        cnt = counter.sequence(v)
        if cnt is None:
            continue

        def increments(start, end, layers, counts=cnt):
            pulses = np.diff(counts[(v.times > start + 0.068) & (v.times < end - 0.018)])
            return np.sum(abs(pulses - layers) < 0.05)

        # One broad layer beneath a doubled foreground. Require HUD
        # evidence on entry, during the overlap and after the release.
        if (
            increments(a.time, cap[0].time, 3) < 3
            or increments(cap[0].time, core.time, 3) < 3
            or increments(turn.time, tail.time, 2) < 3
        ):
            continue
        bend, q, margin = _wedge(f, a, cap[0], x, low)
        if q < 75 or margin < 23:
            continue
        when = clock.recording_time(round(clock.tick(bend) / 15) * 15)
        vel = _moves(f, paths[1:-1], x)
        if vel is None or not np.isfinite(vel).all() or np.diff(vel).min() <= 0:
            continue
        if not a.time < when < cap[0].time or not when < core.time < turn.time:
            continue
        wide = Marker(when, round(x - width / 2), width, "control", 0)
        if min(steps.stroke(f, replace(wide, time=core.time), turn), steps.stroke(f, turn, tail)) < 0.56:
            continue
        serial += 1
        shape = (
            (when - a.time, wide.lane, width),
            (core.time - a.time, wide.lane, width),
            (turn.time - a.time, turn.lane, turn.width),
        )
        out.extend((replace(a, stream=serial, recovered_controls=shape), replace(tail, stream=serial)))
        for i, p in enumerate(paths):
            ctrl = []
            if i == 0:
                ctrl = [(when - a.time, p[-1].lane, p[-1].width)]
            elif i == len(paths) - 1:
                ctrl = [(core.time - p[0].time, p[0].lane, p[0].width)]
            else:
                for m, b in pairwise(p):
                    di = int(np.sign(b.lane - m.lane))
                    for j in range(abs(b.lane - m.lane)):
                        ctrl.append((float(m.time + vel[j] - p[0].time), m.lane + di * (j + 1), b.width))
            for j in range(2):
                serial += 1
                end = replace(p[-1], kind="s_end", stream=serial)
                if j and end.air:
                    end.air = "UC" if end.air in ("H", "S") else ""
                    end.air_confidence = 0.58 if end.air else 0.0
                    end.air_curve = ()
                    end.air_height = None
                out.extend(
                    [
                        replace(p[0], stream=serial, recovered_controls=tuple(ctrl)),
                        *[replace(m, stream=serial) for m in p[1:-1]],
                        end,
                    ]
                )
        drop.update(map(id, block + [tail]))
    if out:
        ms[:] = sorted([m for m in ms if id(m) not in drop] + out, key=lambda q: (q.time, q.lane))
