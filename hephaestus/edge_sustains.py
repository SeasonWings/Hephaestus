"""Join interrupted edge ribbons and recover their high, stationary AIR stem."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from . import volume as evidence
from .paths import _center, fixed_groups
from .projection import COL, HZ


def _column(v, t, a):
    levels = np.arange(1, 12.01, 0.25)
    centers = _center(a) + np.arange(-1, 1.1, 0.5)
    tt, xx, zz = np.broadcast_arrays(
        t[:, None, None], centers[None, :, None], levels[None, None, :]
    )
    val, _ = evidence.line_values(v, tt, xx, zz)
    return centers, levels, val


def _diving(view, a, stop, clock):
    # Search the observed side columns for a near-ground interval and
    # a stationary raised section. These two cues constrain parallax.
    step = 60 / clock.bpm / 16
    if not 0.009 < step < 0.06:
        return
    t = np.arange(a.time, stop + 1.12, step)
    if len(t) > 1600:
        return
    centers, levels, val = _column(view, t, a)
    body = (t > a.time + 0.55) & (t < stop - 0.085)
    weights = val[body]
    floor = weights[:, :, 0].mean(0)
    height_bins = weights[:, :, 12:36].mean(0)
    hangs = height_bins.max(1)
    i = (floor + hangs).argmax()
    x = centers[i]
    width = a.width - int((x - a.width / 2) % 1 != 0)
    if x - width / 2 < 0 or x + width / 2 > 16 or width < 1 or floor[i] < 0.16 or hangs[i] < 0.12:
        return
    light = val[:, i]
    best = light.max(1)
    if np.mean(best[body] > 0.52) < 0.80:
        return
    # Observe the two transitions into and out of the top of the camera.
    edge = light[:, 34:].max(1)
    entry = np.flatnonzero((edge > 0.12) & (t < a.time + 1.75) & (t > a.time + 0.23))
    exit = np.flatnonzero((edge > 0.12) & (t > stop - 0.18) & (t < stop + 0.93))
    if not len(entry) or not len(exit):
        return
    j, k = entry[0], exit[-1]
    if k + 3 >= len(best) or np.mean(best[k + 3 :] > 0.18) > 0.15:
        return
    # A luminous line can fill neighboring height bins. Estimate its
    # center within the local mode; ignore remote responses from arrows.
    imax = light.argmax(1)
    window = np.maximum(0, 1 - abs(imax[:, None] - np.arange(len(levels))) / 4)
    strength = light**2 * window
    z = (strength @ levels) / np.maximum(strength.sum(1), 1e-6)
    keep = (best > 0.09) & (np.arange(len(t)) >= j) & (np.arange(len(t)) <= k)
    z = np.interp(t, t[keep], z[keep])
    filled = median_filter(z, 3)
    z = np.where(abs(z - filled) > 0.94, filled, z)
    z = np.round(z * 4) / 4
    # Narrow stationary rails near the floor broaden around the middle
    # of their excursion. Confirm a regular rise and return from the two
    # bounding heights before snapping the turning points to the grid.
    contrast = light[:, 4] - light[:, 0]
    z[contrast < -0.71] = 1.0
    peaks = find_peaks(contrast, height=0.24, distance=3)[0]
    for row in np.split(peaks, np.where(np.diff(peaks) != 4)[0] + 1):
        if len(row) < 4 or np.mean(contrast[row[:-1] + 2] < -0.19) < 0.78:
            continue
        first = row[0] - 2
        last = row[-1] + 2
        if first < j or last > k or contrast[first] > -0.16 or contrast[last] > -0.16:
            continue
        z[first : last + 1] = np.interp(
            np.arange(first, last + 1),
            np.arange(first, last + 1, 2),
            np.resize([1.0, 2.0], len(row) * 2 + 1),
        )
    center = median_filter(z, 11)
    stable = (center > 3) & (abs(center - z) <= 0.25) & (median_filter(abs(center - z), 9) <= 0.25)
    z[stable] = center[stable]
    # Extrapolate a short, unobservable terminal segment beyond the
    # last directly sampled height. Do not make it a judgment.
    peak = round(float(levels[-1])) + 3
    z[:j] = peak
    z[k + 1 :] = peak

    # Keep only slope changes; all intermediate nodes are silent.
    visible = [
        (i, float(alt))
        for i, alt in enumerate(z[: k + 2])
        if i == 0 or i == k + 1 or abs(z[i + 1] + z[i - 1] - 2 * z[i]) > 0.13
    ]
    line = [(float(0.14 * step), round(x - width / 2), width, round((peak - 1) * 20), True)]
    for r, alt in visible[1:]:
        line.append(
            (float(t[r] - a.time), round(x - width / 2), width, round((alt - 1) * 20), True)
        )
    return (peak - 1) * 20, tuple(line)


def _chains(ms):
    groups = sorted(fixed_groups(ms).values(), key=lambda r: r[0].time)
    for i, g in enumerate(groups):
        a, b = g[0], g[-1]
        if len(g) != 2 or b.time - a.time < 1 or len(a.recovered_controls or []) < 10:
            continue
        if b.lane not in (0, 16 - b.width) or not 1 < a.width <= 4:
            continue
        starts = [
            q
            for q in ms
            if q.kind == "s_end"
            and q.air == "S"
            and not q.air_curve
            and (q.air_height is None or q.air_height >= 180)
            and 0.005 < a.time - q.time < 0.065
            and (q.lane, q.width) == (a.lane, a.width)
        ]
        if len(starts) != 1:
            continue
        key = starts[0]
        heads = [
            m
            for m in ms
            if m.kind == "slide"
            and not m.stream
            and 0.056 < key.time - m.time < 0.32
            and m.width == key.width
            and abs(m.lane - key.lane) <= 2
        ]
        if (
            len(heads) != 1
            or heads[0].timeline
            or heads[0].exterior
            or key.exterior
            or key.stream
            or key.timeline
        ):
            continue
        chain = [g]
        for nxt in groups[i + 1 :]:
            prev = chain[-1][-1]
            r = nxt[0]
            tail = nxt[-1]
            if not (
                0 < r.time - prev.time < 1.45
                and len(nxt) == 2
                and r.width == b.width == tail.width
                and r.lane == tail.lane == b.lane
                and tail.time - r.time > 1
            ):
                break
            chain.append(nxt)
        if len(chain) >= 2:
            yield heads[0], key, chain


def recover(view, strip, ms, clock):
    for root, top, chain in _chains(ms):
        end = chain[-1][-1]
        x = end.lane
        y = end.width
        valid = True
        # The synthetic head or end of a chunk can lie on top of a
        # separate edge trill. Check the uninterrupted cyan stem.
        for g, h in pairwise(chain):
            start = g[-1].time
            stop = h[0].time
            strip0 = strip[round(start * HZ) : round(stop * HZ), x * COL : (x + y) * COL]
            b, m, r = np.moveaxis(strip0.astype(float), 2, 0)

            if len(strip0) == 0 or np.mean((np.minimum(b, m) - r).max(1) > 75) < 0.8:
                valid = False
        if not valid:
            continue
        fitted = _diving(view, top, end.time, clock)
        if not fitted:
            continue
        controls = [(top.time - root.time, top.lane, top.width)]
        for g in chain:
            a = g[0]
            for dt, l, w in a.recovered_controls or ():
                if w != end.width:
                    continue
                controls.append((a.time - root.time + dt, l, w))
        if (
            any(t[0] + 0.002 >= u[0] for t, u in pairwise(controls))
            or root.time + controls[-1][0] > end.time - 0.002
        ):
            continue
        top.air_height, top.air_curve = fitted
        serial = end.stream
        head = replace(root, recovered_controls=tuple(controls), stream=serial, confidence=0.7)
        remove = {id(m) for pair in chain for m in pair if m is not end}
        ms[:] = [m for m in ms if id(m) not in remove] + [head]
        ms.sort(key=lambda m: (m.time, m.lane))
