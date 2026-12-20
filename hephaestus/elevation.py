"""Triangulate visible AIR actions and classify projected evidence in several views."""

from typing import NamedTuple

import numpy as np
from scipy.special import expit, softmax

from .airview import LEVELS, project, sample, stem_features
from .vision import _session


class ElevatedBar(NamedTuple):
    time: float
    lane: int
    width: int
    level: float
    confidence: float


def _seeds(g, raw, timestep=0.010):
    """Vote for coherent height, time and horizontal center across separated frames."""
    t, x, _, w, h, yy = raw.T
    D = g.judge_y + g.base / g.slope
    Y = yy + g.base / g.slope
    c = (x + 0.5 * w - g.cx - 1.0) / (g.slope * Y)
    width = w / (g.slope * Y)
    q = D / Y
    base = t + g.seconds * (q - 1.018)
    rate = g.seconds * (0.0123 - 51.35 / Y)
    # hypotheses sorted by support
    options = []
    for h0 in np.arange(0, 11.501, 0.25):
        s = 1 - 51.35 * h0 / D
        tt = base + rate * h0
        P = g.slope * Y / s
        center = c * s + 8
        mid = np.rint(center * 2)
        nw = width * s
        good = (
            (mid >= 1)
            & (mid <= 31)
            & (abs(center * 2 - mid) < 0.43)
            & (nw > 0.48)
            & (nw < 16.3)
            & (P >= 12)
            & (P < 57)
            & (tt >= t - 0.016)
            & (tt < t + 0.55)
            & (h / P > 0.112)
            & (h / P < 0.77)
        )
        ids = np.where(good)[0]
        if not len(ids):
            continue
        for shift in (0.0, 0.5):
            grp = (np.floor(tt[ids] / timestep + shift) * 32 + mid[ids]).astype("i4")
            order = grp.argsort()
            sorted_ids = ids[order]
            limits = np.flatnonzero(np.diff(np.r_[-999999, grp[order], -999999]))
            for j in np.flatnonzero(np.diff(limits) >= 3):
                sel = sorted_ids[limits[j] : limits[j + 1]]
                if np.ptp(t[sel]) < 0.056:
                    continue
                if np.std(nw[sel]) > max(1.2, 0.2 * nw[sel].mean()):
                    continue
                if len(np.unique(t[sel])) < 3:
                    continue
                options.append((len(sel), float(np.ptp(t[sel])), h0, sel))
    used = np.zeros(len(t), bool)
    info = []
    for n, _, h0, group in sorted(options, key=lambda t: (t[0], t[1]), reverse=True):
        sel = group[~used[group]]
        if len(sel) < 3 or len(sel) < 0.42 * n:
            continue
        rr = rate[sel]
        b = base[sel]
        ht = -(rr - rr.mean()) @ (b - b.mean()) / max(1.0e-9, np.sum((rr - rr.mean()) ** 2))
        ht = np.clip(ht, h0 - 0.29, h0 + 0.29)
        hh = np.clip(ht + 1, 1, 13)
        if abs(hh - round(hh)) < 0.15:
            hh = round(hh)
        hh = round(hh, 1)
        dh = hh - 1
        s = 1 - 51.35 * dh / D
        mid = round(2 * (np.median(c[sel] * s) + 8))
        if mid < 1 or mid > 31:
            continue
        at = np.median(b + dh * rr)
        wid0 = np.percentile(width[sel] * s, 72) + 0.20
        wid = int(max(1, round((wid0 - (mid % 2)) / 2) * 2 + mid % 2))
        wid = max(1, min(wid, mid, 32 - mid))
        left = (mid - wid) // 2
        used[sel] = True
        info.append((float(at), left, wid, hh))
    return info


def focus(ob, T, X, W, Z):
    i, x, y, p, valid = project(ob, T, X + W * 0.5, Z, 15)
    # target heights, corrected perspective of the pink bevel
    k = Z[:, None]
    y += np.where(k > 5, 0.0029 * (k - 5) ** 2, -0.02) * p
    dy = (
        y[:, :, None, None]
        + p[:, :, None, None] * np.array([-0.56, -0.08, 0.055, 0.55])[None, None, :, None]
    )
    dx = (
        x[:, :, None, None]
        + (W[:, None] * p)[:, :, None, None] * np.array([-0.30, 0, 0.30])[None, None, None, :]
    )
    v = np.maximum(0, -sample(ob, i[:, :, None, None], dx, dy)).astype("f")
    q = v.mean(3)
    middle = 0.5 * (q[:, :, 1] + q[:, :, 2])
    delta = middle - 0.38 * (q[:, :, 0] + q[:, :, 3])
    count = valid.sum(1)
    # The central peak should consistently be sharper than both shoulders.
    score = (delta * valid).sum(1) / np.maximum(1, count)
    return np.where(count < 3, 0, score)


def refine(ob, candidates):
    if not len(candidates):
        return np.zeros((0, 5))
    t, x, w, z = np.asarray(candidates).T
    g = ob[0]
    sec = g.seconds
    # for each proposed cluster examine correlated hypotheses for time and height
    delta, lag = np.meshgrid(np.arange(-4, 5) * 0.16, np.arange(-2, 3) * 0.0034)
    slope = sec * (
        0.0126
        - 51.45
        / (g.judge_y + g.base / g.slope)
        * (1.75 - 0.056 * (z - 1))
        / np.maximum(0.28, 1 - 0.071 * (z - 1))
    )
    heights = np.clip(z[:, None] + delta.ravel(), 1, 11.5)
    ts = t[:, None] + slope[:, None] * (heights - z[:, None]) + lag.ravel()
    score = np.concatenate(
        [
            focus(ob, T.ravel(), X.ravel(), W.ravel(), Z.ravel())
            for T, X, W, Z in zip(
                *[
                    np.array_split(a, len(t) // 100 + 1)
                    for a in (
                        ts,
                        np.broadcast_to(x[:, None], ts.shape),
                        np.broadcast_to(w[:, None], ts.shape),
                        heights,
                    )
                ]
            )
        ]
    ).reshape(len(t), -1)
    # favor integer native levels when focus ties
    score -= abs(heights - np.rint(heights)) * 5.0
    a = np.arange(len(t))
    b = np.argmax(score, axis=1)
    level = heights[a, b]
    finalz = np.where(abs(level - np.rint(level)) < 0.18, np.rint(level), np.rint(level * 10) / 10)
    finalt = ts[a, b] + slope * (finalz - level)
    res = np.column_stack((finalt, x, w, finalz, score[a, b]))
    return res


def bounds(ob, refined):
    t, _x, _w, z, _score = refined.T
    i, c, y, p, ok = project(ob, t, np.full(len(t), 8.0), z, 15)
    y += np.where(z > 5, 0.0029 * (z - 5) ** 2, -0.02)[:, None] * p

    def prob(ys):
        return np.maximum(
            0,
            -sample(
                ob,
                i[:, :, None],
                c[:, :, None] + p[:, :, None] * (np.arange(0.125, 16, 0.25) - 8),
                ys[:, :, None],
            ),
        )

    mid = (prob(y - 0.07 * p).astype("f") + prob(y + 0.05 * p)) * 0.5
    shoulder = (prob(y - 0.52 * p).astype("f") + prob(y + 0.55 * p)) * 0.5
    response = ((mid - 0.52 * shoulder) * ok[:, :, None]).sum(1) / np.maximum(1, ok.sum(1))[:, None]
    # Average cue response inside each cell and penalize seams in the interior.
    cell = response.reshape(-1, 16, 4).mean(2)
    return response, cell


def refit(ob, res, iterations=2):
    if not len(res):
        return res
    g, tm, _im = ob[:3]
    v = g.base / g.slope
    D = g.judge_y + v
    t, x, w, z, _score = res.T.copy()
    t.copy(), z.copy()
    for it in range(iterations):
        ii, c, y, p, valid = project(ob, t, x + w / 2, z)
        # detect subpixel pink center and convert back into time-height constraint
        # Use integer image rows for fitting the observed centers.
        last = np.rint((y - 120) / 3)
        yu = last[:, :, None] + np.arange(-10, 11)
        observed = yu * 3 + 120
        xx = c[:, :, None] + (w[:, None] * p)[:, :, None] * np.linspace(-0.34, 0.34, 7)
        val = sample(ob, ii[:, :, None, None], xx[:, :, None, :], observed[:, :, :, None]).astype("f")
        mag = np.maximum(0, -val).mean(3)
        msk = np.abs(observed - y[:, :, None]) <= 0.38 * p[:, :, None]
        W = (mag * msk) ** 1.5
        ok = valid & (np.max(mag * msk, 2) > 34)
        dy = np.sum(W * observed, 2) / np.maximum(1, np.sum(W, 2))
        # Height/time equation for each camera view.
        ratio = 1 / np.maximum(20, dy + v)
        rates = g.seconds * (0.0126 - 51.45 * ratio)
        t0 = tm[ii] + g.seconds * (D * ratio - 1.019)
        weight = np.maximum(0, (np.max(mag * msk, 2) - 30) / 80) * ok
        # center surface is slightly forward of the reference plane
        wt = np.maximum(weight.sum(1), 1e-6)
        meanrate = np.sum(rates * weight, 1) / wt
        k = rates - meanrate[:, None]
        prior = (0.0009**2) * wt
        hh = 1 + (np.sum(-weight * t0 * k, 1) + prior * (z - 1)) / (
            np.sum(weight * k * k, 1) + prior + 1.0e-13
        )
        hh = np.clip(hh, np.maximum(1, z - 0.30), np.minimum(z + 0.30, 11.5))
        head = np.clip(hh, 1, 11.5)
        when = np.sum(weight * (t0 + rates * (head - 1)[:, None]), 1) / wt
        t = np.where(wt > 1, when, t)
        z = np.where(wt > 1, head, z)
    rounded = np.where(abs(z - np.rint(z)) < 0.22, np.rint(z), np.round(z, 1))
    nt = t + meanrate * (rounded - z)
    finalscore = focus(ob, nt, x, w, rounded)
    return np.column_stack((nt, x, w, rounded, finalscore))


def hypotheses(ob):
    """Refine each motion-consistent cluster, then test competing seam positions."""
    # Reject weak and diffuse votes before testing alternative lateral bounds.
    raw = _seeds(ob.field, ob.boxes)
    if not raw:
        return np.empty((0, 4))
    res = refine(ob, raw)
    ids = np.flatnonzero(res[:, 4] > 28)
    if not len(ids):
        return np.empty((0, 4))
    rows = res[ids]
    refitres = np.vstack([refit(ob, q, 2) for q in np.array_split(rows, 1 + len(rows) // 128)])
    # recover independent positions at the measured and refined heights
    t, x, w, z, score = refitres.T
    t0, _x0, _w0, z0, s0 = rows.T
    use = score > s0 - 6
    z = np.where(use, z, z0)
    t = np.where(use, t, t0)
    score = np.maximum(score, s0)
    x2 = x + 0.5 * w
    # cluster near-identical candidates before evaluating visual features
    selected = []
    for i in np.argsort(-score):
        if score[i] < 31:
            continue
        if any(
            abs(t[i] - t[j]) < 0.009
            and abs(z[i] - z[j]) < 0.26
            and abs(x2[i] - x2[j]) < 0.6
            and abs(w[i] - w[j]) <= 1
            for j in selected
        ):
            continue
        selected.append(i)
    if not selected:
        return np.empty((0, 4))
    sel = np.stack([t, x, w, z, score], axis=1)[selected]
    _response, cell = bounds(ob, sel)
    out = []
    for j, (t, x, w, z, score) in enumerate(sel):
        a = int(x)
        b = int(x + w)
        if score < 32:
            continue
        mask = cell[j] > max(18, score * 0.39)
        mask0 = np.flatnonzero(mask)
        if not len(mask0):
            continue
        center = mask0[np.argmin(abs(mask0 + 0.5 - (x + 0.5 * w)))]
        if abs(center + 0.5 - (x + 0.5 * w)) > 0.5 * w + 0.5:
            continue
        L = R = int(center)
        while L > 0 and mask[L - 1]:
            L -= 1
        while R < 15 and mask[R + 1]:
            R += 1
        R += 1
        spans = {(a, b), (L, R)}
        # Real bar edges can be partially covered by a slanted arrow.
        for l, r in spans.copy():
            if l < r:
                spans.update([(l - 1, r), (l + 1, r), (l, r - 1), (l, r + 1)])
        for l, r in sorted(spans):
            if not 0 <= l < r <= 16 or r <= L or l >= R:
                continue
            if cell[j, l:r].mean() < 22:
                continue
            if cell[j, l:r].min() < -2:
                continue
            out.append((t, l, r - l, z))
    return np.array(out, dtype="f") if out else np.empty((0, 4))


def features(ob, rows):
    """Magenta, green, dispersion and near/far contrast around the whole bar."""
    t, x, w, z = rows.T
    ii, xc, y, p, valid = project(ob, t, x + 0.5 * w, z)
    y += np.where(z > 5, 0.0029 * (z - 5) ** 2, -0.02)[:, None] * p
    offsets = np.array(
        [
            -1.4,
            -1.0,
            -0.80,
            -0.65,
            -0.54,
            -0.43,
            -0.32,
            -0.24,
            -0.16,
            -0.08,
            0,
            0.08,
            0.16,
            0.24,
            0.32,
            0.44,
            0.56,
            0.7,
            1.0,
            1.4,
        ],
        dtype="f",
    )
    edge = np.array([-0.57, -0.34, -0.18, -0.08, -0.01, 0.06, 0.13, 0.24, 0.36, 0.58], dtype="f")
    left = -0.5 * w[:, None] + edge[None, :]
    dx = np.hstack((left, w[:, None] * np.linspace(-0.41, 0.41, 12, dtype="f")[None, :], -left[:, ::-1]))
    ax = xc[:, :, None, None] + p[:, :, None, None] * dx[:, None, None, :]
    ay = y[:, :, None, None] + p[:, :, None, None] * offsets[None, None, :, None]
    q = sample(ob, ii[:, :, None, None], ax, ay).astype("f")
    mask = valid[:, :, None, None]
    length = np.maximum(1, valid.sum(1))[:, None, None]
    # average across views, variation with camera distance
    mag = np.maximum(0, -q) * mask
    mean = mag.sum(1) / length
    green = (np.maximum(q, 0) * mask).sum(1) / length
    dispersion = np.sqrt(np.maximum(0, (mag * mag).sum(1) / length - mean * mean))
    contrast = (mag * np.sign(np.arange(16)[None, :, None, None] - 0.5 * (length[:, None] - 1))).sum(
        1
    ) / length
    feats = np.stack([mean, green, dispersion, contrast + 96], axis=-1)
    return np.rint(feats).clip(0, 255).astype("uint8")


def detect_score(arr):
    def pred(q):
        return _session("alt_bars").run(
            None, {"image": np.ascontiguousarray(q.transpose(0, 3, 1, 2), dtype="f") / 128.0}
        )[0]

    return np.concatenate(
        [0.5 * (pred(q) + pred(q[:, :, ::-1])) for q in np.array_split(arr, 1 + len(arr) // 256)]
    )


def post(candidates, reg, threshold=0.40):
    pp = expit(reg[:, 0])
    final = []
    for i in np.argsort(-pp):
        if pp[i] < threshold:
            break
        t, x, w, z = candidates[i].tolist()
        x, w = int(x), int(w)
        z2 = round(np.clip(z + 0.25 * float(reg[i, 1]), 1.0, 11.5), 1)
        if abs(z2 - round(z2)) < 0.16:
            z2 = round(z2)
        t = max(0.0, t - 0.022 * (z2 - z))
        if any(
            abs(t - t1) < (0.026 if x == a and w == b else 0.020)
            and abs(z2 - z1) < 0.53
            and abs(x + 0.5 * w - a - 0.5 * b) < 0.55 * max(w, b)
            # Strong equal-width neighbours on the same plane may overlap;
            # suppress jitter of a single lip without conflating the pair.
            and not (
                w == b
                and x != a
                and min(pp[i], confidence) > 0.52
                and max(pp[i], confidence) > 0.86
                and abs(t - t1) < 0.009
                and abs(z2 - z1) < 0.24
            )
            for t1, a, b, z1, confidence in final
        ):
            continue
        final.append(ElevatedBar(float(t), x, w, float(z2), float(pp[i])))
    return sorted(final)


def observe(views):
    if views is None or not len(views.boxes):
        return []
    candidates = hypotheses(views)
    if not len(candidates):
        return []
    outputs = []
    for batch in np.array_split(candidates, 1 + len(candidates) // 160):
        outputs.append(detect_score(features(views, batch)))
    return post(candidates, np.concatenate(outputs))


def estimate_stems(views, markers, bars):
    """Estimate the initial height from the profile of the vertical green shaft."""
    active = [a.time for a in bars if abs(a.level - 5.0) > 0.25]
    near = np.asarray(active)
    candidates = [
        m
        for m in markers
        if m.kind not in ("slide", "exslide", "s_step", "hold", "exhold")
        and (m.air in ("S", "H") or np.any((near > m.time + 0.04) & (near < m.time + 2.25)))
    ]
    if not candidates:
        return
    times = np.array([m.time for m in candidates])
    x = np.array([m.lane + m.width * 0.5 for m in candidates])
    for ids in np.array_split(np.arange(len(times)), 1 + len(times) // 60):
        inp = stem_features(views, times[ids], x[ids])
        logits = _session("stems").run(None, {"image": inp})[0][:, 0]
        prob = softmax(np.pad(logits, ((0, 0), (0, 1))), axis=1)
        for i, p in zip(ids, prob):
            m = candidates[i]
            peak = int(np.argmax(p[:-1]))
            level = float(LEVELS[peak])
            # A quarter-level uncertainty at a common integer height should
            # not introduce a spurious rise or fall in a stationary AIR.
            if abs(level - round(level)) <= 0.251:
                level = round(level)
            confidence = float(1 - p[-1])
            if confidence > 0.65 and p[peak] > 0.15:
                # Presence of a rail and certainty about its height differ.
                # Keep the nominal plane when two separate modes compete.
                mass = p[max(0, peak - 1) : min(len(LEVELS), peak + 2)].sum()
                if mass < 0.55 * confidence or (abs(level - 5.0) > 0.5 and p[16] > 0.65 * p[peak]):
                    continue
                m.air_height = round(20 * (level - 1))
                m.stem_confidence = round(confidence, 5)
