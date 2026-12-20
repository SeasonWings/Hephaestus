"""Validate a stationary AIR path against the expanded height-five strip."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from . import air, elevation, strands, vision, volume
from .air import Action
from .edges import BASE_SECONDS, Marker
from .paths import _center, _pair_holds
from .projection import COL, HZ


def _span(m):
    return m.lane, m.width


def _actions(high, head, observed):
    """Follow a vertical shaft through action bars, including overlapping chords."""
    start = round(head.time * HZ)
    x, width = _span(head)
    if start < 0 or start + 24 >= len(high) or x < 0 or x + width > 16:
        return []
    pixels = high[start : start + 6 * HZ, x * COL : (x + width) * COL]
    center = width * COL // 2
    b, g, r = np.moveaxis(pixels[:, center - 3 : center + 3].astype("i2"), 2, 0)
    rail = (g - np.maximum(b, r)).max(1)
    lit = rail > 18
    # Brief occlusion by a pink bar is common. Only retire the shaft after
    # a longer gap and allow the last bar to occupy the start of that gap.
    gaps = np.flatnonzero(np.convolve(lit[3:].astype("f"), np.ones(47), mode="valid") <= 2)
    length = int(gaps[0] + 5) if len(gaps) else len(pixels)
    if length < 17:
        return []
    b, g, r = np.moveaxis(pixels[: length + 63, 2:-2].astype("i2"), 2, 0)
    color = np.minimum(b, r)
    signal = color - g
    pink = (signal > 31) & (color > 135)
    candidates = []
    nearby = [a for a in observed if 0.02 < a.time - head.time < (length + 63) / HZ]
    for a in nearby:
        if _span(a) != _span(head):
            continue
        j = round((a.time - head.time) * HZ)
        around = pink[j - 3 : j + 4]
        if len(around) and (a.control or around.mean(1).max() >= 0.57):
            candidates.append(a)

    # A chord may split a real action into shorter visible bars. Recover the
    # wider bar only when both ends are lit and no equal-width neighbor
    # already explains the missing lip.
    for j in find_peaks(pink.mean(1), distance=16, height=0.86, prominence=0.62)[0]:
        if j < 23 or np.median(b[j] - r[j]) > 20 or signal[j].mean() < 80:
            continue
        if min(pink[j, :4].mean(), pink[j, -4:].mean()) < 0.75:
            continue
        t = (j + start) / HZ
        overlap = [
            a for a in nearby if abs(a.time - t) < 0.016 and a.lane < x + width and x < a.lane + a.width
        ]
        if overlap and not any(a.width == width for a in overlap):
            candidates.append(Action(t, x, width))
    path = []
    prev = 0
    for a in sorted(candidates, key=lambda p: p.time):
        j = round((a.time - head.time) * HZ)
        if j - prev < 13:
            continue
        if (
            lit[prev + 4 : j - 4].mean() < 0.39
            or lit[5 : j - 5].mean() < 0.57
            or (rail[5 : j - 5] > 35).mean() < 0.28
        ):
            break
        path.append(a)
        prev = j + 7
        if a.control:
            break
    return path


def refine(high, paths, actions):
    """Prefer a complete same-column sequence to spurious side excursions."""
    following = defaultdict(list)
    heads = []
    for p in paths:
        head = p.points[-1] if p.points else p.head
        if head.air not in ("H", "S"):
            continue
        following[_span(head)].append(head.time)
        if head.height_edits or head.air_curve or head.air_height not in (None, 80):
            continue
        if head.inferred_duration or (head.air != "H" and any(a.height != 80 for a in p.air_path)):
            continue
        heads.append((head, p))

    for m, p in heads:
        end = min((t for t in following[_span(m)] if t > m.time + 0.04), default=np.inf)
        proposed = [a for a in _actions(high, m, actions) if a.time < end - 0.007]
        if not proposed:
            continue
        previous = p.air_path
        if any(q.height != 80 for q in previous):
            # A later elevated action can steal a completed HOLD when the
            # action plane has a gap. Require a verified stationary prefix
            # and actual extinction of its green post before detaching it.
            if m.air_confidence < 0.85 or previous[-1].time - proposed[-1].time < 0.17:
                continue
            if any(
                not any(
                    abs(a.time - q.time) < 0.018
                    and _span(a) == _span(q)
                    and a.height == 80
                    and a.control == q.control
                    for a in previous
                )
                for q in proposed
            ):
                continue
            x = round((m.lane + m.width / 2) * COL)
            y = round(proposed[-1].time * HZ)
            blue, green, red = np.moveaxis(high[y + 12 : y + 84, x - 4 : x + 4].astype("i2"), 2, 0)
            if len(green) < 55 or np.mean((green - np.maximum(blue, red)).max(1) > 17) > 0.13:
                continue
            p.air_path = proposed
            p.air_height = 80
            continue
        if previous:
            steady = all(_span(q) == _span(m) for q in previous)
            confirmed_end = (
                steady
                and len(proposed) == len(previous)
                and previous[-1].control
                and not proposed[-1].control
                and abs(proposed[-1].time - previous[-1].time) < 0.024
            )
            if steady and len(proposed) <= len(previous) and not confirmed_end:
                continue
            if (
                m.air == "S"
                and not previous[-1].control
                and _span(previous[-1]) != _span(m)
                and abs(proposed[-1].time - previous[-1].time) < 0.018
            ):
                # A neighboring vertical stem must not steal a measured
                # lateral branch that arrived at its own pink bar.
                continue
            if m.air == "S" and (len(proposed) == 1 and proposed[0].time < previous[-1].time - 0.018):
                continue
        p.air_path = proposed
        p.air_height = 80


def patch(strip, high, start, lane, width, end):
    """A fixed-duration window at the arrow and a length-normalized body."""
    dy = np.r_[
        np.arange(-5, 46, 3) / HZ,
        np.linspace(0.077, max(0.082, min(1.3, end - start - 0.03)), 23),
    ]
    rows = HZ * (start + dy)
    radius = min(32, width * COL // 2 + 6)
    cols = (lane + width / 2) * COL - 0.5 + np.linspace(-radius, radius, 36)
    xx = np.broadcast_to(cols.astype("f"), (len(rows), len(cols)))
    first = max(0, int(rows.min()) - 2)
    stop = min(len(strip), int(rows.max()) + 4)
    yy = np.broadcast_to(rows[:, None].astype("f") - first, xx.shape)
    maps = cv2.convertMaps(xx, yy, cv2.CV_16SC2)
    return np.dstack([cv2.remap(img[first:stop], *maps, cv2.INTER_LINEAR) for img in (strip, high)])


def _yellow(f, a, b):
    rows = np.arange(
        round(a.time * HZ) + 8,
        round(b.time * HZ) - 7,
        max(1, round((b.time - a.time) * 5)),
    )
    if len(rows) < 16 or rows[0] < 0 or rows[-1] >= len(f):
        return 0
    blue, g, r = np.moveaxis(
        f[rows, a.lane * COL + 4 : (a.lane + a.width) * COL - 4 : 4].astype("i2"), 2, 0
    )
    gold = (r > 132) & (g > 80) & (r - blue > 14) & (g - blue > 5)
    return float(gold.mean())


def _start(f, m):
    j = round(m.time * HZ)
    lo = max(0, j - 1400)
    block = f[lo : j - 24, m.lane * COL + 5 : (m.lane + m.width) * COL - 5 : 3]
    if j < 64 or not len(block):
        return
    b, g, r = np.moveaxis(block.astype("i2"), 2, 0)
    lum = block.min(2).mean(1)
    bright = find_peaks(lum, distance=10, prominence=72, height=118)[0]
    for i in reversed(bright):
        if i < 7 or len(block) - i < 33:
            continue
        body = block[i + 6 :]
        yellow = (r > 123) & (g > 71) & (r - b > 15) & (g - b > 5)
        amber = yellow[i + 6 :]
        if np.median(amber.mean(0)) < 0.26 or np.median(amber.mean(0)) < 0.6 * amber.mean():
            continue
        if (body[:, :, 2] > 72).mean() < 0.74:
            continue
        if (
            amber.mean() < 0.64
            and np.mean((b[i - 6 : i + 4] < 121) & (r[i - 6 : i + 4] > 125) & (g[i - 6 : i + 4] > 114))
            < 0.10
        ):
            continue
        return float((lo + i - 2) / HZ)


def _underlays(f, h, ms, bars):
    """Look behind a short key for an orange band ending at an observed AIR."""
    existing = set(map(id, _pair_holds(f, ms).values()))
    for m in ms:
        if (
            m.kind != "h_end"
            or id(m) in existing
            or m.air not in ("H", "S")
            or m.air_curve
            or m.height_edits
        ):
            continue
        prev = [
            z
            for z in ms
            if z.kind in ("h_end", "hold", "exhold", "ex", "tap")
            and _span(z) == _span(m)
            and 0.05 < m.time - z.time < 2.7
        ]
        if prev and prev[-1].kind in ("hold", "exhold"):
            continue
        if not _actions(h, m, bars):
            continue
        direct = next(
            (
                z
                for z in reversed(prev)
                if z.kind in ("ex", "tap") and m.time - z.time < 1 and _yellow(f, z, m) > 0.5
            ),
            None,
        )
        origin = direct.time if direct else _start(f, m)
        if origin is None:
            continue
        prev = [z for z in ms if _span(z) == _span(m) and abs(z.time - origin) < 0.02]
        if any(z.kind in ("hold", "exhold") for z in prev):
            continue
        a = next((z for z in prev if z.kind in ("tap", "ex")), None)
        yield Marker(a.time if a else origin, m.lane, m.width, "hold" if a else "exhold", 0.70)


def _trains(f, h, ms, bars):
    """Require three repeated actions, a prior HOLD and a simultaneous chord."""
    tracks = defaultdict(list)
    for q in bars:
        if not q.control:
            tracks[_span(q)].append(q)
    for (x, wd), row in tracks.items():
        if len(row) < 3:
            continue
        for q, r, u in zip(row, row[1:], row[2:]):
            dt = (u.time - q.time) / 2
            if not 0.11 < dt < 0.74 or abs(r.time - q.time - dt) > 0.012:
                continue
            t = q.time - dt
            near = [m for m in ms if abs(m.time - t) < 0.025]
            if not near or any(_span(m) == (x, wd) and (m.air or m.kind.endswith("end")) for m in near):
                continue
            earlier = [
                m
                for m in ms
                if _span(m) == (x, wd)
                and m.kind in ("hold", "exhold", "h_end")
                and t - 1.45 < m.time < t - 0.04
            ]
            if not earlier or earlier[-1].kind == "h_end":
                continue
            head = earlier[-1]
            if any(z.kind == "h_end" and _span(z) == (x, wd) and t < z.time < t + 0.7 for z in ms):
                continue
            tail = Marker(float(t), x, wd, "h_end", 0.64, "H", 0.68)
            if _yellow(f, head, tail) < 0.33:
                continue
            if len(_actions(h, tail, bars)) >= 3:
                yield tail


def with_observations(actions, bars):
    """The action-plane detector can lose a wide bar behind a second chord."""
    result = list(actions)
    for b in bars:
        if b.confidence < 0.60 or abs(b.level - 5) > 0.22:
            continue
        if not any(
            abs(q.time - b.time) < 0.019 and abs(q.lane + q.width / 2 - b.lane - b.width / 2) < 0.55
            for q in result
        ):
            result.append(Action(float(b.time), int(b.lane), int(b.width)))
    return sorted(result, key=lambda q: q.time)


def classify(strip, high, markers, scale, observed=(), views=None):
    """Only change an automatic label at import, never override a saved edit."""
    bars = with_observations(air.actions(high, scale), observed)
    if not bars:
        return
    heat = volume.estimate(views) if views is not None else None
    if heat is not None:
        volume.stems(heat, strip, high, markers, scale, bars)
    extra = list(_underlays(strip, high, markers, bars))
    extra.extend(_trains(strip, high, markers, bars))
    if extra:
        markers.extend(extra)
        markers.sort(key=lambda m: (m.time, m.lane))
    targets = [
        m
        for m in markers
        if m.air in ("H", "S", "UC")
        and m.air_height in (None, 80)
        and not m.air_curve
        and not m.height_edits
    ]
    if not targets:
        return
    chosen = []
    images = []
    for m in targets:
        path = _actions(high, m, bars)
        if not path and heat is not None and m.air in ("H", "S"):
            # A wide crossing or a simultaneous CAP can occlude the post.
            # Require a multi-view observation of the stem and both ends.
            end = next(
                (
                    a
                    for a in bars
                    if _span(a) == _span(m)
                    and not a.control
                    and 0.07 < a.time - m.time < 1.4
                    and volume.supported(heat, m, a)
                ),
                None,
            )
            if end is not None:
                path = [end]
        if not path or path[-1].time < m.time + 0.05:
            continue
        chosen.append((m, path))
        images.append(patch(strip, high, m.time, m.lane, m.width, path[-1].time))
    if not images:
        return
    model = vision._session("steady")
    batch = np.stack(images).transpose(0, 3, 1, 2).astype("f") / 255
    scores = [
        model.run(None, {"image": np.ascontiguousarray(x)})[0][:, 0] for x in (batch, batch[:, :, :, ::-1])
    ]
    predictions = np.mean(scores, axis=0)
    for (m, _), value in zip(chosen, predictions):
        # The arrow's existing prediction stays in force for ambiguous stems.
        if m.air == "UC" and value < 5:
            continue
        if abs(value) < 3.0:
            continue
        m.air = "H" if value > 0 else "S"
        m.air_confidence = round(float(1 / (1 + np.exp(-abs(value)))), 4)
        m.air_height = 80
    # Repeated stationary phrases are useful when one arrow is hidden
    # behind a chord. Never override a strong stationary-class prediction.
    for (m, sequence), value in zip(chosen, predictions):
        if m.air != "S" or abs(value) >= 3.0:
            continue
        similar = [
            q.air
            for q, other in chosen
            if q is not m
            and q.kind == m.kind
            and q.width == m.width
            and len(sequence) == len(other)
            and q.air in ("H", "S")
            and all(
                a.control == b.control and abs((a.time - m.time) - (b.time - q.time)) < 0.020
                for a, b in zip(sequence, other)
            )
        ]
        if len(similar) >= 3 and all(x == "H" for x in similar):
            m.air = "H"
            m.air_height = 80
            m.air_confidence = 0.64

    _hold_sequences(chosen)
    prefer_rails(chosen)


def _hold_sequences(chosen):
    # A sensor dropout can affect the head much more than the following
    # bars. Require three measured actions and two confident repetitions.
    for m, sequence in chosen:
        if (
            len(sequence) < 3
            or m.air not in ("UC", "S")
            or m.air_confidence >= 0.96
            or any(a.control for a in sequence)
        ):
            continue
        peers = [
            q
            for q, other in chosen
            if q is not m
            and q.kind == m.kind
            and q.width == m.width
            and q.air_confidence > 0.96
            and q.air in ("H", "S")
            and len(other) >= len(sequence)
            and abs(q.time - m.time) < 42
            and all(
                not b.control and abs((a.time - m.time) - (b.time - q.time)) < 0.017
                for a, b in zip(sequence, other)
            )
        ]
        if len(peers) >= 2 and all(q.air == "H" for q in peers):
            m.air = "H"
            m.air_height = 80
            m.air_confidence = 0.62


def prefer_rails(chosen):
    """Disambiguate flat rails only at import, never override saved marker edits.

    One-sided evidence: many stationary AIR-SLIDEs with few HOLDs is
    informative. A run of HOLDs does not rule out an isolated AIR-SLIDE.
    """
    stationary = [
        m
        for m, actions in chosen
        if m.air in ("S", "H")
        and not actions[-1].control
        and not m.inferred_duration
        and not m.exterior
        and not m.height_edits
        and not m.air_curve
        and m.air_height in (None, 80)
    ]
    rails = sum(m.air == "S" for m in stationary)
    if rails < 8 or rails < 3 * (len(stationary) - rails):
        return
    for m in stationary:
        if m.air == "H":
            m.air = "S"
            m.air_height = 80
            # The two families can have indistinguishable silhouettes.
            m.air_confidence = min(m.air_confidence, 0.61)


def _green_center(high):
    # At the vanishing axis a straight rail remains at x=8 on both planes.
    band = high[::5, COL * 8 - 7 : COL * 8 + 7].astype("i2")
    green = band[:, :, 1] - np.maximum(band[:, :, 0], band[:, :, 2])
    light = green[:, 4:10].max(1)
    active = (light > 37) & (light - np.maximum(green[:, 1], green[:, -2]) > 9)
    edge = np.diff(np.r_[0, uniform_filter1d(active.astype("f"), 17) > 0.4, 0])
    hz = HZ / 5
    for i, j in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
        if i > 0 and j - i >= 0.82 * hz and active[i:j].mean() > 0.84:
            yield float(i / hz), float(j / hz)


def _center_release(view, approx, *, flat=False):
    g = view.field
    h = g.base / g.slope
    start, stop = np.searchsorted(view.times, [approx - 0.52, approx + 0.31])
    times = view.times[start:stop]
    center = view.signal[start:stop, :, 126:130].max(2)
    top = np.where(center > 33, np.arange(192), 192).min(1) * 3 + 120
    visible = (center[:, 69:] > 33).any(1)
    # Detect a clean cutoff. At constant scroll speed 1/(y+horizon)
    # is affine in time. Its slope identifies height independently of time.
    for ix in np.flatnonzero((top > 187) & (top < 500))[::-1]:
        j = ix
        while j > 0 and 124 < top[j - 1] < top[j]:
            j -= 1
        if ix - j < 3 or top[ix] - top[j] < 55:
            continue
        y = 1 / (top[j : ix + 1] + h)
        t = times[j : ix + 1]
        fit = np.polyfit(y, t, 1)
        z = (g.judge_y + h + fit[0] * 0.9888 / g.seconds) / 50.1
        end = fit[1] - (1 - 0.01 * z) * g.seconds / 0.9888
        if flat:
            # The approach establishes a height-five rail. Fit the speed
            # at the release itself, which can differ from the approach.
            z = 4
            end = np.polyval(fit, (1 - 0.01 * z) / (g.judge_y + h - 50.1 * z))
        if (
            (flat or 5.7 <= z <= 10.7)
            and abs(end - approx) < 0.22
            and np.std(np.polyval(fit, y) - t) < 0.004
            and np.any((times >= end - 0.014) & (times <= end + 0.034) & ~visible)
        ):
            return float(end), round(z * 2) * 10


def _flick_merge(high, markers, view, first, last, scale):
    """Trace separate green arms into one centered, widening flick run."""
    flicks = [
        m
        for m in markers
        if m.kind == "flick"
        and _center(m) == 8
        and first - 0.034 < m.time < last - 0.03
    ]
    if len(flicks) < 4 or abs(flicks[0].time - first) > 0.055:
        return False
    if (
        len({m.width for m in flicks}) < 4
        or min(np.diff([m.width for m in flicks])) < 0
    ):
        return False
    joint = flicks[0].time
    heads = [
        m
        for m in markers
        if m.air == "S"
        and m.air_height == 80
        and m.stem_confidence > 0.9
        and not m.air_curve
        and not m.exterior
        and not m.width % 2
        and 0.09 < joint - m.time < 0.78
    ]
    if (
        len({_center(m) for m in heads}) < 2
        or np.ptp([m.time for m in heads]) > 0.012
        or len({m.width for m in heads}) != 1
        or heads[0].width > flicks[0].width
    ):
        return False
    stop = _center_release(view, last, flat=True)
    if not stop or stop[0] <= flicks[-1].time - 0.016:
        return False
    meet = Action(joint, 8 - heads[0].width // 2, heads[0].width, True)
    end = Action(stop[0], flicks[-1].lane, flicks[-1].width, True)
    curves = []
    for m in heads:
        hit = strands._trace(high, m, meet, scale)
        if not hit or hit[0] < 0.55:
            return False
        curves.append([*strands._fit(m, meet, *hit[1:]), end])
    for m, curve in zip(heads, curves, strict=True):
        m.air_curve = tuple((q.time - m.time, q.lane, q.width, 80, True) for q in curve)
        m.air_confidence = 0.62
    return True


def _gold_edge(f, time, lane, width):
    y = round(time * HZ)
    first = max(0, y - 6)
    roi = f[first : y + 7, lane * COL + 3 : (lane + width) * COL - 3].astype("i2")
    gold = (np.minimum(roi[:, :, 1], roi[:, :, 2]) > 191) & (roi[:, :, 0] < 167)
    hits = np.flatnonzero(gold.mean(1) > 0.72)
    return float((first + hits[-1] + 1) / HZ) if len(hits) else None


def _shadow(strip, start, stop):
    """Measure a narrowing shadow against the blue surface of a wider SLIDE."""
    src = strip[round(start * HZ) : round((stop - 0.12) * HZ)]
    if len(src) < HZ:
        return
    visible = []
    contact = []
    for side in (-1, 1):
        inside = src[:, 8 * COL + side * np.arange(8, 14), :2].mean(1)
        outside = src[:, 8 * COL + side * np.arange(20, 25), :2].mean(1)
        visible.append(
            (outside[:, 0] > 66)
            & (outside[:, 0] > inside[:, 0] + 15)
            & (inside[:, 0] > 28)
        )
        contact.append(outside[:, 1] - inside[:, 1])
    if np.mean((visible[0] & visible[1])[HZ // 5 :]) < 0.52:
        return
    # The green lip passes the inner columns before both shadow edges emerge.
    change = (contact[0][: HZ // 6] + contact[1][: HZ // 6]) / 2
    onset = np.flatnonzero((change > 6) & np.logical_and(*visible)[: len(change)])
    dip = np.argmin(change)
    rise = onset[onset > dip]
    if change[dip] < -14 and len(rise) and dip > 5:
        return float(dip / HZ), float(rise[0] / HZ)


def covered(strip, high, markers, bars, view):
    """Reconnect centered vertical rails partly concealed by wider simultaneous keys."""
    scale = view.field.seconds / BASE_SECONDS
    for first, last in _green_center(high):
        if any(
            m.air in ("S", "H") and _center(m) == 8 and abs(m.time - first) < 0.35
            for m in markers
        ):
            continue
        if any(_center(t) == 8 and first + 0.19 < t.time < last - 0.056 for t in bars):
            continue
        end = next(
            (
                z
                for z in bars
                if abs(z.time - last) < 0.035
                and _center(z) == 8
                and abs(z.level - 5) < 0.25
                and z.confidence > 0.65
            ),
            None,
        )
        # The approaching post enters this plane before its ground cap.
        t0 = first + 0.16 * scale
        if end:
            existing = next(
                (
                    m
                    for m in markers
                    if m.kind in ("s_end", "h_end", "tap", "ex")
                    and not m.air
                    and _center(m) == 8
                    and m.width == end.width
                    and abs(m.time - t0) < 0.046
                ),
                None,
            )
            if existing:
                time = existing.time
            else:
                broad = next(
                    (
                        m
                        for m in markers
                        if m.kind.endswith(("slide", "hold"))
                        and m.lane < end.lane
                        and m.lane + m.width > end.lane + end.width
                        and abs(m.time - t0) < 0.041
                    ),
                    None,
                )
                if not broad:
                    continue
                time = _gold_edge(strip, broad.time, end.lane, end.width)
                if time is None:
                    continue
            probe = Marker(time, int(end.lane), int(end.width), "ex", 0.66, air="S")
            elevation.estimate_stems(view, [probe], [])
            if probe.air_height != 80 or probe.stem_confidence < 0.91:
                continue
            m = existing or probe
            m.air = "S"
            m.air_height = 80
            m.air_confidence = 0.61
            dt = end.time - time
            seq = []
            if m.width == 4 and dt > 1.1:
                change = _shadow(strip, time, end.time)
                if change:
                    seq = [
                        (change[0], m.lane, m.width, 80, True),
                        (change[1], 7, 2, 80, True),
                    ]
            m.air_curve = (*seq, (float(dt), m.lane, m.width, 80, False))
            if existing is None:
                markers.append(m)
        elif last - first > 1.2:
            if _flick_merge(high, markers, view, first, last, scale):
                continue
            stop = _center_release(view, last)
            if not stop:
                continue
            m = next(volume._caps(strip, high, scale, [(t0, 8)]), None)
            if not m or m.air != "S" or m.confidence < 0.67 or m.air_confidence < 0.85:
                continue
            elevation.estimate_stems(view, [m], [])
            if not m.air_height or m.air_height < 110 or m.stem_confidence < 0.85:
                continue
            t, height = stop
            m.air_curve = ((float(t - m.time), m.lane, m.width, height, True),)
            m.air_confidence = 0.61
            markers.append(m)
    markers.sort(key=lambda m: (m.time, m.lane))


def _cap_at_release(high, m, caps):
    """A stack of CRUSH faces can hide the last few frames of a steady rail."""
    x = round(_center(m) * COL)
    start = round(m.time * HZ)
    if x < 4 or x + 4 >= high.shape[1] or start < 0:
        return
    for b in caps:
        if not 0.105 < b.time - m.time < 2.5:
            continue
        if not (
            b.lane <= m.lane
            and m.lane + m.width <= b.lane + b.width
            and b.width <= m.width + 3
        ):
            continue
        stop = round(b.time * HZ)
        if stop + 42 > len(high):
            continue
        row = high[start + 6 : stop + 42, x - 4 : x + 5].astype("i2")
        ink = row[:, :, 1] - np.maximum(row[:, :, 0], row[:, :, 2])
        bright = ink[:, 2:-2].max(1)
        lit = bright > 22
        if lit[:-68].mean() < 0.80 or lit[-29:].mean() > 0.10:
            continue
        contrast = bright - np.maximum(ink[:, 0], ink[:, -1])
        if np.mean(contrast[:-68] > 6) >= 0.53:
            return b


def capped_stems(high, markers, boxes, bars, scale):
    """Distinguish a quiet stationary end from a later action on a different stem."""
    caps = [b for b in boxes if b.height == 80]
    if not caps:
        return
    found = []
    for m in markers:
        if (
            m.air not in ("S", "H")
            or m.exterior
            or m.air_curve
            or m.air_height not in (None, 80)
            or m.stem_confidence < 0.8
        ):
            continue
        cap = _cap_at_release(high, m, caps)
        if not cap or any(
            m.time + 0.02 < b.time <= cap.time + 0.017
            and abs(b.level - 5) < 0.25
            and b.confidence >= 0.6
            and _span(m) == _span(b)
            for b in bars
        ):
            continue
        found.append((m, cap.time))

    # Resolve only a weakly classified member of an otherwise consistent
    # family of stationary, unjudged ends. Leave moving SLIDEs alone.
    holds = sum(m.air == "H" and m.air_confidence > 0.9 for m, _ in found)
    coherent = holds >= 3 and not any(
        m.air == "S" and m.air_confidence >= 0.9 for m, _ in found
    )
    for m, stop in found:
        if coherent and m.air == "S" and m.air_confidence < 0.9:
            m.air = "H"
            m.air_confidence = 0.62
        if m.air != "H" or air._quiet_end(high, m, scale):
            continue
        # Prefer the coincident ground judgment over a displaced face from
        # the middle of the stack. Do not add a judged AIR action.
        hits = [q.time for q in markers if q.air and abs(q.time - stop) < 0.018]
        if hits:
            stop = min(hits, key=lambda t: abs(t - stop))
        m.air_height = 80
        m.air_curve = ((stop - m.time, m.lane, m.width, 80, True),)
        m.air_confidence = min(m.air_confidence, 0.64)
