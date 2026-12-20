"""Resolve wide AIR chords by projection onto independent image planes."""

from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .edges import Marker
from .projection import COL, HZ


def _lift(views, t, centers):
    """Fit the vertical speed of a whole fan using the camera, not the flat strip."""
    field = views.field
    lo, hi = np.searchsorted(views.times, (t - 0.33, t + 0.38))
    if hi - lo < 9:
        return None
    times = views.times[lo:hi][None, :, None]
    rows = np.arange(8, 184, 8)[None, None, :]
    horizon = field.base / field.slope
    depth = field.judge_y + horizon
    pitch = depth * field.slope
    height = 120 + 3 * rows + horizon
    rates = np.arange(4, 72, 0.25)[:, None, None]
    # Invert perspective at each sampled camera row. All rays move at
    # the same rate; fixed scenery cannot support them at multiple depths.
    z = (depth - height * (1 + (t - times) / field.seconds)) / (
        49.6 + height * (1 / (rates * field.seconds) - 0.009)
    )
    scale = pitch / np.maximum(80, depth - 49.6 * z) * height
    x = field.cx + scale[..., None] * (centers - 8)
    ix = np.rint((x - 129.5) / 4).astype("i4")
    val = views.signal[lo:hi][np.arange(hi - lo)[None, :, None, None], rows[..., None], ix.clip(0, 255)]
    visible = (ix >= 1) & (ix < 254) & ((z > 0.15) & (z < 11))[..., None]
    energy = (val.clip(0, 80) * visible).sum((1, 2, 3)) / visible.sum((1, 2, 3)).clip(min=1)
    best = int(energy.argmax())
    if energy[best] < 34 or energy[best] < 1.6 * np.median(energy):
        return None
    return float(rates[best, 0, 0])


def _anchor(ground, row, width):
    """Find an actual dark key under the opening of the rays."""
    crop = ground[row - 5 : row + 6]
    intensity = crop.min(2).max(0)
    left = np.arange(0, len(intensity) - COL * width + 1, COL)
    right = left + COL * width
    strength = np.minimum(
        np.maximum(intensity[left + 1], intensity[left + 2]),
        np.maximum(intensity[right - 2], intensity[right - 3]),
    )
    for idx in np.argsort(-strength.astype("i2")):
        if strength[idx] < 121:
            break
        b, g, r = np.moveaxis(crop[:, left[idx] + 5 : right[idx] : 4].astype("i2"), 2, 0)
        if (b - np.maximum(g, r) > 20).mean() > 0.13:
            return int(idx) - 16


def rising(ground, start, local, views):
    """A radial fan has uniform pitch at its origin and moves upwards on many lanes."""
    if views is None:
        return
    used = -HZ
    for offset in range(0, len(ground), 3000):
        b, g, r = np.moveaxis(ground[offset : offset + 3000].astype("i2"), 2, 0)
        signal = g - np.maximum(b, r)
        peaks = (signal > 27) & (signal == maximum_filter1d(signal, 13, axis=1))
        for i in np.flatnonzero(peaks.sum(1) >= 12):
            row = offset + i
            if row < 8 or row - used < HZ // 3:
                continue
            ix = find_peaks(signal[i], height=24, prominence=19, distance=9)[0]
            if len(ix) < 12:
                continue
            x = (ix + 0.5) / COL - 16
            gap = round(2 * np.median(np.diff(x))) / 2
            if not 1 <= gap <= 3:
                continue
            n = round(max(8 - x.min(), x.max() - 8) / gap)
            centers = 8 + np.arange(-n, n + 1) * gap
            hit = np.min(abs(x - centers[:, None]), axis=1) < 0.27
            if n < 6 or hit.mean() < 0.71 or n * gap + gap > 24:
                continue
            width = int(2 * gap)
            lane = _anchor(ground, row, width)
            if lane is None:
                continue
            t = float(row / HZ)
            rate = _lift(views, start + t, centers)
            if rate is None:
                continue
            # Beyond the vanishing point the video cannot identify a release
            # directly. Only extend to a visible full-width chord nearby.
            stop = min(
                (m.time for m in local if m.width == 16 and 12 < (m.time - t) * rate < 24),
                default=t + 13 / rate,
            )
            height = round((stop - t) * rate * 2) * 10
            used = row
            for center in centers:
                left = round(float(center) - width / 2)
                curve = ((1 / HZ, left, width, 0, True), (float(stop - t), left, width, height, True))
                yield Marker(
                    t,
                    lane,
                    width,
                    "damage",
                    0.70,
                    "S",
                    0.70,
                    air_height=0,
                    air_curve=curve,
                    exterior=True,
                )


def _endpoints(sky):
    """Mirrored horizontal bars continuing into the outer lanes."""
    for start in range(0, len(sky), 3 * HZ):
        lo = max(0, start - 20)
        part = sky[lo : start + 3 * HZ + 20]
        b, g, r = np.moveaxis(part.astype("i2"), 2, 0)
        mask = (np.minimum(b, r) - g > 38) & (b > 142) & (r > 110)
        for y in find_peaks(mask.mean(1), height=0.13, distance=16, prominence=0.08)[0]:
            if not start <= y + lo < start + 3 * HZ:
                continue
            sl = mask[max(0, y - 2) : y + 3].any(0).astype("u1")
            spans = cv2.morphologyEx(sl[None], cv2.MORPH_CLOSE, np.ones((1, 8), "u1"))[0]
            for a, z in np.flatnonzero(np.diff(np.r_[0, spans, 0])).reshape(-1, 2):
                if not (a < 16 * COL - 12 and z <= 23 * COL and 3.8 * COL < z - a <= 14.5 * COL):
                    continue
                right = slice(len(sl) - z, len(sl) - a)
                if sl[right].mean() < 0.72:
                    continue
                quiet = np.median(b[y, a:z] - r[y, a:z]) > 24
                yield float((y + lo) / HZ), float((a + z) / (2 * COL) - 16), (z - a) / COL, bool(quiet)


def parallels(sky, rails, local, outer):
    for finish, center, span, quiet in _endpoints(sky):
        if quiet:
            heads = [
                m
                for m in local
                if m.width >= 6
                and m.kind in ("s_end", "h_end")
                and m.air in ("S", "H")
                and 0.26 < finish - m.time < 5
            ]
        else:
            heads = [
                m
                for m in outer
                if m.kind == "damage" and 0.11 < finish - m.time < 1.8 and (m.lane <= -12 or m.lane >= 24)
            ]
        heads.sort(key=lambda m: -m.time)
        seen = set()
        for a in heads:
            if a.time in seen:
                continue
            seen.add(a.time)
            frac = np.linspace(0.07, 0.96, 90)
            times = a.time + frac * (finish - a.time)
            image = rails[np.rint(times * HZ).astype(int).clip(0, len(rails) - 1)]
            b, g, r = cv2.split(image.astype("f"))
            ink = np.clip((g - np.maximum(b, r) - 9) / 38, 0, 1)
            ink = cv2.dilate(ink, np.ones((1, 3), "u1"))

            def scores(x, dist, frac=frac, ink=ink):
                frames = len(ink)
                pos = x[:, None] + frac * dist
                col = np.rint((pos + 16) * COL - 0.5).astype(int).clip(0, ink.shape[1] - 1)
                left = ink[np.arange(frames), col].mean(1)
                right = ink[np.arange(frames), ink.shape[1] - 1 - col].mean(1)
                return np.minimum(left, right)

            if quiet:
                # Look for a set of parallel rays joining opposite shoulders.
                matches = []
                for n in range(3, min(9, a.width // 2 + 1)):
                    x = a.lane + a.width - np.arange(n) - 0.5
                    central = round(center - x.mean())
                    for dx in range(central - 2, central + 3):
                        if dx >= 0 or x.max() + dx > 1 or x.min() + dx < -15.5:
                            continue
                        strength = scores(x, dx)
                        if strength.min() > 0.60 and strength.mean() > 0.80:
                            matches.append((strength.sum(), x, dx))
                if not matches:
                    continue
                _, roots, delta = max(matches, key=lambda v: v[0])
                width = 1
            else:
                # The overlapping action bars may have been detected as one.
                width = a.width
                if abs(center) > 0.35 or width > span - 1:
                    continue
                radius = round((span - width) / 2)
                if radius < 1:
                    continue
                candidates = np.arange(-radius, radius + 0.5, 0.5)
                hot = scores(candidates, 0)
                roots = candidates[hot > 0.83]
                if len(roots) < 3 or np.ptp(roots) < 2 or np.min(np.diff(roots)) < 0.85:
                    continue
                delta = 0
            for x in roots:
                for mirror in (False, True):
                    first = float(16 - x if mirror else x)
                    last = first - delta if mirror else first + delta
                    lane = round(first - width / 2)
                    end = round(last - width / 2)
                    if quiet:
                        parent = a
                    else:
                        pos = (
                            max(a.lane, 16 - a.width - a.lane)
                            if mirror
                            else min(a.lane, 16 - a.width - a.lane)
                        )
                        parent = replace(a, lane=pos)
                    # There is a horizontal separation at floor level before
                    # the upright section reaches the green rail.
                    if quiet:
                        yield (
                            parent,
                            (
                                (1.5 / HZ, lane, width, 0, True),
                                (3.0 / HZ, lane, width, 80, True),
                                (finish - a.time, end, width, 80, True),
                            ),
                        )
                    else:
                        yield (
                            parent,
                            (
                                (0.004, lane, width, 80, True),
                                (finish - a.time, end, width, 80, False),
                            ),
                        )
            break


def floor_stems(ground, local):
    """A level-one shaft can start below a simultaneous down arrow or HOLD end."""
    for m in local:
        if m.kind not in ("tap", "ex") or m.air_curve or m.air not in ("S", "DC", "UC", ""):
            continue
        if not any(
            n.kind == "h_end" and abs(m.time - n.time) < 0.012 and (m.lane, m.width) == (n.lane, n.width)
            for n in local
        ):
            continue
        start = round(m.time * HZ)
        mid = round((m.lane + m.width / 2 + 16) * COL)
        b, g, r = np.moveaxis(ground[start : start + 7 * HZ, mid - 20 : mid + 20].astype("i2"), 2, 0)
        if b.shape[1] != 40 or len(b) < HZ // 2:
            continue
        color = g - np.maximum(b, r)
        coverage = (color > 22).sum(1)
        lit = color[:, 17:23].max(1) > 22
        # A broad new arrow can obscure the line before the first dark row.
        quiet = np.flatnonzero(np.convolve(lit, np.ones(31), mode="valid") < 2)
        if not len(quiet):
            continue
        end = quiet[0]
        wide = np.flatnonzero(coverage[24:end] > 21)
        if len(wide):
            end = min(end, int(wide[0]) + 24)
        if end < HZ * 0.4 or lit[14:end].mean() < 0.91:
            continue
        if np.median(coverage[14:end]) > 11 or np.median(color[14:end, 18:22]) < 38:
            continue
        yield m, (float(end / HZ), m.lane, m.width, 0, True)


def shoulders(ground, rails, caps):
    """A complete chord can have another pair of short shafts behind the HUD."""
    for a in caps:
        if (
            a.air != "S"
            or len(a.air_curve) != 1
            or not a.air_curve[0][-1]
            or a.lane + a.width / 2 != 0
            or a.width % 2 != 0
        ):
            continue
        b = next(
            (
                m
                for m in caps
                if m.air == "S"
                and m.width == a.width
                and abs(m.time - a.time) < 0.008
                and m.lane + m.width / 2 == 16
                and len(m.air_curve) == 1
            ),
            None,
        )
        if b is None or not b.air_curve[0][-1]:
            continue
        dt = (a.air_curve[0][0] + b.air_curve[0][0]) / 2
        if abs(a.air_curve[0][0] - b.air_curve[0][0]) > 0.016 or not 0.065 < dt < 0.6:
            continue
        row = round(a.time * HZ)
        sample = rails[row + 6 : row + round((dt + 0.05) * HZ)]
        if len(sample) < dt * HZ:
            continue
        width = 16 - a.width // 2
        x = round((48 - width / 2) * COL)
        blue, green, red = np.moveaxis(sample[:, x - 4 : x + 4].astype("i2"), 2, 0)
        lit = (green - np.maximum(blue, red)).max(1) > 22
        if lit[: round(dt * HZ) - 13].mean() < 0.77 or lit[round(dt * HZ) + 3 :].mean() > 0.22:
            continue
        for lane in (-16, 32 - width):
            face = ground[max(0, row - 5) : row + 6, (lane + 16) * COL : (lane + 16 + width) * COL]
            if (face[:, :, 1].astype("i2") - face[:, :, 2] > 22).sum() < 24:
                continue
            if not any(m.lane == lane and abs(m.time - a.time) < 0.012 and m.air_curve for m in caps):
                yield Marker(
                    a.time,
                    lane,
                    width,
                    "damage",
                    0.69,
                    "S",
                    0.61,
                    air_height=80,
                    air_curve=((dt, lane, width, 80, True),),
                    exterior=True,
                )


def _angles(views, when):
    """Search the slopes of crossing rays at a common instant in the camera."""
    field = views.field
    lo, hi = np.searchsorted(views.times, (when - field.seconds * 2.35, when + 0.005))
    if hi - lo < 5:
        return []
    horizon = field.base / field.slope
    depth = horizon + field.judge_y
    q = (when - views.times[lo:hi]) / field.seconds
    columns = np.arange(-15.5, 31.55, 0.36)
    slopes = np.arange(0.1, 0.78, 0.002)
    results = []
    for x0, sign in ((-15.5, 1), (31.5, -1)):
        dx = sign * (columns - x0)
        levels = slopes[:, None, None] * dx
        scale = 1 + q[None, :, None] - 0.009 * levels
        y = (depth - 50 * levels) / scale - horizon
        x = field.cx + field.slope * depth * (columns - 8) / scale
        ix = np.rint((x - 129.5) / 4).astype("i4")
        iy = np.rint((y - 120) / 3).astype("i4")
        visible = (ix > 0) & (ix < 255) & (iy > 1) & (iy < 191) & (dx > 4)
        values = views.signal[lo:hi][np.arange(hi - lo)[None, :, None], iy.clip(0, 191), ix.clip(0, 255)]
        response = (values.clip(0, 85) * visible).sum((1, 2)) / visible.sum((1, 2)).clip(min=1)
        results.append(response)
    peaks = find_peaks(np.minimum(*results), height=24, prominence=5, distance=12)[0]
    return slopes[peaks]


def crossed(ground, sky, rails, start, local, views):
    """Fit both the higher crossing rays and the bent rails in the playfield."""
    from . import contours
    from .air import Action

    for stop, x, wd, quiet in _endpoints(sky):
        if quiet or abs(x) > 0.4 or views is None:
            continue
        heads = [
            m
            for m in local
            if m.air == "S"
            and not m.air_curve
            and m.kind in ("ex", "tap")
            and 0.1 < stop - m.time < 1.2
            and abs(m.width - wd) < 0.5
        ]
        if len(heads) < 4:
            continue
        row = max(heads, key=lambda a: sum(abs(q.time - a.time) < 0.008 for q in heads))
        chord = sorted([m for m in heads if abs(m.time - row.time) < 0.008], key=lambda m: m.lane)
        width = row.width
        if width * len(chord) != 16 or any(m.lane != width * i for i, m in enumerate(chord)):
            continue
        j = round(row.time * HZ)
        patch = ground[max(0, j - 3) : j + 7, np.r_[0:COL, -COL:0]].astype("i2")
        b, g, r = np.moveaxis(patch, 2, 0)
        if (g - np.maximum(b, r) > 20).sum() < 10:
            continue
        slopes = _angles(views, row.time + start)
        if len(slopes) < 3 or width * len(slopes) > 16:
            continue
        # Extrapolate the hidden ends in the measured chord's lane spacing.
        heights = [round(float(s * (47.5 - width * (i + 0.5)))) for i, s in enumerate(slopes)]
        if np.ptp(np.diff(heights)) > 1:
            continue
        for i, level in enumerate(heights):
            for origin, dest in ((31, -16 + width * i), (-16, 32 - width * (i + 1))):
                curve = (
                    (0.004, dest, width, level * 20, True),
                    (stop - row.time, dest, width, level * 20, True),
                )
                yield Marker(
                    row.time,
                    origin,
                    1,
                    "damage",
                    0.61,
                    "S",
                    0.62,
                    air_height=0,
                    air_curve=curve,
                    exterior=True,
                )
        if len(chord) != 4:
            continue
        # The outer two shafts can leave the camera on one side. Sample
        # the brighter of the two mirrored tracks, then verify the approach.
        sample = rails[j : round(stop * HZ) + 1].astype("i2")
        b, g, r = np.moveaxis(sample, 2, 0)
        green = (g - np.maximum(b, r)).clip(0, 255).astype("u1")
        light = np.zeros_like(sample, dtype="u1")
        light[:, :, 1] = np.maximum(green, green[:, ::-1])
        for index, pair in enumerate(((chord[0], chord[3]), (chord[1], chord[2]))):
            a = replace(pair[1], time=0)
            end = Action(stop - j / HZ, 32 - width if index == 0 else 16 - width // 2, width, index == 0)
            s = contours.measure(light, a, end, pad=16, scale=0, sky=True, prior=[a, end], weight=0.05)
            if s is None or np.mean(s.strength > 0.28) < 0.68 or np.max(abs(np.diff(s.x))) > 1.7:
                continue
            if abs(s.x[-1] - end.lane - width / 2) > 1.0:
                continue
            controls = contours.fit(a, end, s.times, s.x, np.full_like(s.x, width), extended=True)
            for m in pair:

                def lane(col, mirror=m.lane < 8, size=width):
                    return 16 - col - size if mirror else col

                m.air_curve = tuple((q.time, lane(q.lane), width, 80, True) for q in controls) + (
                    (stop - m.time, lane(end.lane), width, 80, end.control),
                )
                m.air_height = 80


def _taper_radius(stroke, use, u, width, radius, times, extent, last, step):
    gap = min(extent) - width / 2
    target = extent - gap * np.clip(times / 0.45, 0, 1)

    def curve(t, model):
        knee, bend = model
        return width / 2 + (radius - width / 2) * np.maximum(1 - t / knee, 0) / (1 + bend * t)

    def error(model):
        return np.r_[
            curve(u[use], model) - stroke.x[use],
            (curve(times, model) - target) * 0.4,
            (model[0] - last + step / 2) / step,
        ]

    fit = least_squares(error, [last, 2], bounds=([0.1, 0], [1, 12]), loss="soft_l1", f_scale=0.28)
    if np.median(abs(error(fit.x))) > 0.32:
        return None
    r = curve(u, fit.x)
    r[use] = stroke.x[use]
    return np.minimum.accumulate(r)


def taper(rails, local, outer, pad):
    """Measure the shrinking width after two rails merge into a single green line."""
    from . import contours
    from .air import Action
    from .paths import _center

    for a in outer:
        if not a.air_curve or a.air != "S" or a.width != 16 or _center(a) < 17:
            continue
        dt, lane, width, height, quiet = a.air_curve[-1]
        if width >= 8 or lane + width / 2 != 8 or height != 80 or not 0.38 < dt < 3:
            continue
        b = next(
            (
                m
                for m in outer
                if m.air == "S"
                and m.width == a.width
                and abs(m.time - a.time) < 0.008
                and m.air_curve
                and abs(m.air_curve[-1][0] - dt) < 0.006
                and m.air_curve[-1][1:] == a.air_curve[-1][1:]
                and m.lane == 16 - a.width - a.lane
            ),
            None,
        )
        if b is None:
            continue

        # A taper is ambiguous in isolation. A regular row of narrowing
        # damage pairs provides a second, independent width observation.
        edges = {}
        for m in local + outer:
            if m.kind != "damage" or m.lane < 8 or not a.time < m.time < a.time + dt:
                continue
            row = round((m.time - a.time) * 100)
            if row not in edges or m.lane < edges[row].lane:
                edges[row] = m
        guides = [edges[i] for i in sorted(edges)]
        if len(guides) < 8:
            continue
        times = np.array([(m.time - a.time) / dt for m in guides])
        extent = np.array([m.lane - 8 for m in guides])
        if min(extent) > width / 2 + 2 or np.ptp(extent) < 4 or (np.diff(extent) > 0).sum() > 1:
            continue
        if (
            sum(
                any(
                    p.kind == "damage" and abs(p.time - m.time) < 0.008 and p.lane + p.width == 16 - m.lane
                    for p in local + outer
                )
                for m in guides
            )
            < len(guides) * 0.70
        ):
            continue
        step = np.median(np.diff(times))
        last = times[int(np.argmin(extent))]
        if not 0.35 < last < 1 - step:
            continue
        end = Action(a.time + dt, lane, width, quiet)
        stroke = contours.measure(rails, a, end, pad=pad, scale=0, sky=True)
        if stroke is None:
            continue
        use = (stroke.strength > 0.2) & (stroke.x > 8.32)
        u = (stroke.times - a.time) / dt
        if use.sum() < 15 or np.max(abs(np.diff(stroke.x[use]))) > 1.42:
            continue
        if np.quantile(abs(stroke.x[u > 0.6] - 8), 0.85) > 0.27:
            continue
        # Continue the observed approach into the coincident segment.
        # The body reaches the stationary width as the guides level off.
        radius = _center(a)
        r = _taper_radius(stroke, use, u, width, radius, times, extent, last, step)
        if r is None:
            continue
        # Place integer knots at the measured crossing times instead of
        # rounding the width independently at a fixed time interval.
        samples = np.arange(radius - 1, width / 2, -1)
        at = np.interp(samples, r[::-1], u[::-1]) * dt
        if np.min(np.diff(at)) < 0.002 or at[-1] >= dt * (last + step):
            continue
        for m in (a, b):
            knots = []
            for t, x in zip(at, samples):
                w = min(16, round(2 * x))
                pos = round(max(8, x) - w / 2)
                if m is b:
                    pos = 16 - pos - w
                knots.append((float(t), pos, w, 80, True))
            m.air_curve = (*knots, (float(dt * (last + step)), lane, width, 80, True), m.air_curve[-1])


def split_chord(ground, rails, local, actions, pad):
    """Two exterior EX faces can share a short central SLIDE end beneath an AIR pair."""
    for m in local:
        if (
            m.kind != "s_end"
            or m.air != "S"
            or m.air_curve
            or m.stream
            or m.lane * 2 + m.width != 16
            or m.width > 6
        ):
            continue
        j = round(m.time * HZ)
        if j < 8 or j + 12 >= len(ground):
            continue
        # Recover the full extent from the yellow faces, checking both
        # the color and the bright trailing edge across each shoulder.
        samples = ground[j - 6 : j + 8, COL // 2 :: COL].astype("i2")
        b, g, r = np.moveaxis(samples, 2, 0)
        faces = ((np.minimum(g, r) - b).max(0) > 32) & (samples.min(2).max(0) > 98)
        mid = len(faces) // 2
        reach = min(16, mid)
        while reach > 9:
            if (
                faces[mid - reach : mid + reach].mean() > 0.82
                and faces[mid - reach]
                and faces[mid + reach - 1]
            ):
                break
            reach -= 1
        if reach <= 9:
            continue
        for end in actions:
            dt = end.time - m.time
            if end.control or end.width != m.width or not 0.1 < dt < 0.7 or end.lane >= m.lane:
                continue
            other = next(
                (
                    q
                    for q in actions
                    if not q.control
                    and q.width == end.width
                    and q.lane + end.lane + end.width == 16
                    and abs(q.time - end.time) < 0.009
                ),
                None,
            )
            if other is None:
                continue
            # Require two distinct, moving rays. Long shafts at the rims
            # may be unrelated to a bright chord on the ground plane.
            u = np.linspace(0.15, 0.70, 52)
            ix = np.rint((m.time + dt * u) * HZ).astype(int)
            cols = (pad + 8 + (end.lane - m.lane) * u) * COL - 0.5
            xs = np.rint(cols[:, None] + np.arange(-3, 4)).astype(int)

            def supported(x, rows=ix):
                blue, green, red = np.moveaxis(rails[rows[:, None], x].astype("i2"), 2, 0)
                return (np.max(green - np.maximum(blue, red), 1) > 20).mean() > 0.80

            if not (supported(xs) and supported(rails.shape[1] - 1 - xs)):
                continue
            for lane, bar in ((8 - reach, end), (8, other)):
                head = Marker(m.time, lane, reach, "exslide", 0.69, exterior=True)
                overlay = replace(head, kind="ex", air="UC", air_confidence=0.68)
                arrival = m.time + 2 / HZ
                tail = replace(
                    m,
                    time=arrival,
                    air_height=0,
                    inferred_duration=True,
                    exterior=True,
                    air_curve=(
                        (2 / HZ, m.lane, m.width, 80, True),
                        (bar.time - arrival, bar.lane, bar.width, 80, False),
                    ),
                )
                yield m, overlay, [head, tail]
            break
