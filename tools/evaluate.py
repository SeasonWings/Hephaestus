"""One-to-one checks on named recording sets. No reference is passed into detection."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from hephaestus import __version__
from hephaestus.edges import MODEL
from hephaestus.project import assemble, identify
from hephaestus.ugc import air_kind
from tools.labels import (
    air_reference,
    camera_views,
    chart_index,
    datasets,
    recording_path,
    upper_strip,
)


def measure(expected, predicted):
    """Match type + interval + lateral bounds; one-to-one, no credit for duplicates."""
    a, b = defaultdict(list), defaultdict(list)
    for group, rows in ((a, expected), (b, predicted)):
        for key, times in rows:
            group[key].append(times)
    errors = []
    for kind in a.keys() & b.keys():
        delta = np.abs(np.asarray(a[kind])[:, None, :] - np.asarray(b[kind])[None, :, :]).max(2)
        row, col = linear_sum_assignment(np.where(delta <= 0.020, delta, 1000.0))
        errors.extend(delta[i, j] * 1000 for i, j in zip(row, col) if delta[i, j] <= 0.020)
    return {
        "expected": len(expected),
        "predicted": len(predicted),
        "matched": len(errors),
        "p95_matched_ms": round(float(np.percentile(errors, 95)), 3) if errors else None,
    }


def _sample_curve(start, points):
    values = np.asarray([start, *points], float)
    times, x, width = values.T
    grid = np.linspace(times[0], times[-1], 18)[1:-1]
    return np.stack([np.interp(grid, times, edge) for edge in (x, x + width)], axis=-1)


def slide_shape(truth, paths, lead):
    """Require both original endpoint tests and <= 1 lane mean boundary error."""
    groups = defaultdict(list)
    n = 0
    for m in truth:
        if m.kind not in ("slide", "exslide"):
            continue
        n += 1
        key = (m.kind, m.lane, m.width, m.end_lane, m.end_width)
        line = _sample_curve((m.time, m.lane, m.width), [p[:3] for p in m.joints])
        groups[key].append((m.time + lead, m.end + lead, line))
    found = defaultdict(list)
    count = 0
    for p in paths:
        if p.kind not in ("slide", "exslide"):
            continue
        count += 1
        m, end = p.head, p.points[-1]
        key = (p.kind, m.lane, m.width, end.lane, end.width)
        line = _sample_curve((m.time, m.lane, m.width), [(q.time, q.lane, q.width) for q in p.points])
        found[key].append((m.time, end.time, line))
    errors = []
    for key in groups.keys() & found.keys():
        a, b = groups[key], found[key]
        cost = np.full((len(a), len(b)), 1000.0)
        for i, (start, end, curve) in enumerate(a):
            for j, (p, q, predicted) in enumerate(b):
                if max(abs(start - p), abs(end - q)) <= 0.020:
                    delta = float(np.abs(curve - predicted).max(1).mean())
                    if delta <= 1:
                        cost[i, j] = delta
        ix = linear_sum_assignment(cost)
        errors.extend(cost[ix][cost[ix] <= 1].tolist())
    return {
        "expected": n,
        "predicted": count,
        "matched": len(errors),
        "mean_matched_lane_error": round(float(np.mean(errors)), 4) if errors else None,
    }


PARENTS = {
    "ex": "CHR",
    "tap": "TAP",
    "damage": "MNE",
    "flick": "FLK",
    "hold": "HLD",
    "exhold": "HLD",
    "slide": "SLD",
    "exslide": "SLD",
}


def _height_match(expected, predicted):
    """Match detected action geometry in physical units without rounding to bins."""
    groups, found = defaultdict(list), defaultdict(list)
    for bucket, events in ((groups, expected), (found, predicted)):
        for key, times, height in events:
            bucket[key].append((*times, height))
    errors = []
    for key in groups.keys() & found.keys():
        gap = np.abs(np.array(groups[key])[:, None, :] - np.array(found[key])[None, :, :])
        dt = gap[:, :, :-1].max(-1)
        dh = gap[:, :, -1]
        ok = (dt <= 0.020) & (dh <= 0.25)
        row, col = linear_sum_assignment(np.where(ok, dh + dt, 1000.0))
        errors.extend(float(dh[i, j]) for i, j in zip(row, col) if ok[i, j])
    return {
        "expected": len(expected),
        "predicted": len(predicted),
        "matched": len(errors),
        "exact_height": sum(v < 0.0001 for v in errors),
        "matched_height_mae": round(float(np.mean(errors)), 4) if errors else None,
    }


def _height_profiles(expected, predicted):
    """Both ends and the judgement flag must agree, including initial and terminal levels."""
    groups, found = defaultdict(list), defaultdict(list)
    for dst, events in ((groups, expected), (found, predicted)):
        for key, times, levels in events:
            samples = np.interp(np.linspace(times[0], times[-1], 18), times, levels)
            dst[key].append((times[0], times[-1], samples))
    errors = []
    for key in groups.keys() & found.keys():
        a, b = groups[key], found[key]
        cost = np.full((len(a), len(b)), 1000.0)
        for i, (start, end, z) in enumerate(a):
            for j, (p, q, levels) in enumerate(b):
                if max(abs(start - p), abs(end - q)) > 0.020:
                    continue
                gap = np.abs(z - levels)
                if max(gap[0], gap[-1]) <= 0.25 and gap[1:-1].mean() <= 0.75:
                    cost[i, j] = gap[1:-1].mean()
        inds = linear_sum_assignment(cost)
        errors.extend(cost[inds][cost[inds] <= 0.75].tolist())
    return {
        "expected": len(expected),
        "predicted": len(predicted),
        "matched": len(errors),
        "matched_height_mae": round(float(np.mean(errors)), 4) if errors else None,
    }


def height_metrics(refs, paths, lead):
    """Score nonstandard AIR-SLIDEs separately from the usual height 5 plane."""
    truth, found = defaultdict(list), defaultdict(list)

    def add(bucket, t, x, w, height, joints):
        if height != 5.0:
            bucket["alt_start"].append(((x, w), (t,), height))
        for u, a, b, z, judged in joints:
            if judged:
                bucket["all_action_height"].append(((a, b), (u,), z))
                if z != 5.0:
                    bucket["alt_action"].append(((a, b), (u,), z))
                    bucket["alt_linked"].append(((a, b, x, w), (u, t), z))
        u, a, b, z, judged = joints[-1]
        if z != 5.0:
            bucket["alt_end"].append(((x, w, a, b, judged), (t, u), z))
        heights = [height, *(q[3] for q in joints)]
        if any(h != 5.0 for h in heights):
            bucket["alt_profile"].append(((x, w, a, b, judged), [t, *(q[0] for q in joints)], heights))

    for m in refs:
        if m.kind == "S" and m.joints:
            add(
                truth,
                m.time + lead,
                m.lane,
                m.width,
                m.start_height,
                [(t + lead, x, w, h, d) for (t, x, w, d), h in zip(m.joints, m.heights)],
            )
        elif m.kind == "H":
            for t, x, w, d in m.joints:
                if d:
                    truth["all_action_height"].append(((x, w), (t + lead,), 5.0))
    for p in paths:
        if not p.air_path:
            continue
        m = p.points[-1] if p.points else p.head
        add(
            found,
            m.time,
            m.lane,
            m.width,
            1 + getattr(p, "air_height", 80) / 20.0,
            [(a.time, a.lane, a.width, 1 + a.height / 20.0, not a.control) for a in p.air_path],
        )
    result = {
        k: _height_match(truth[k], found[k])
        for k in ("alt_start", "alt_action", "alt_linked", "alt_end", "all_action_height")
    }
    result["alt_profile"] = _height_profiles(truth["alt_profile"], found["alt_profile"])
    return result


def air_metrics(refs, paths, lead, classifier):
    """Match only attachments that can actually be emitted, with parent and action timing."""
    truth, found = defaultdict(list), defaultdict(list)
    for m in refs:
        start = (m.kind, m.lane, m.width)
        t = m.time + lead
        truth["air_parent"].append(((*start, m.parent), (t,)))
        if m.joints:
            u, x, w, judge = m.joints[-1]
            truth["air_end"].append(((*start, x, w, judge), (t, u + lead)))
        for u, x, w, judge in m.joints:
            if judge:
                truth["air_action"].append(((m.lane, m.width, x, w), (t, u + lead)))
    for path in paths:
        kind = classifier(path)
        if not kind:
            continue
        m = path.points[-1] if path.points else path.head
        start = (kind, m.lane, m.width)
        found["air_parent"].append(((*start, PARENTS[path.kind]), (m.time,)))
        if path.air_path:
            a = path.air_path[-1]
            found["air_end"].append(((*start, a.lane, a.width, not a.control), (m.time, a.time)))
        for a in path.air_path:
            if not a.control:
                found["air_action"].append(((m.lane, m.width, a.lane, a.width), (m.time, a.time)))
    return {name: measure(truth[name], found[name]) for name in ("air_parent", "air_end", "air_action")}


def transcribe(flat, seconds, high):
    views = camera_views(flat) if high is not None and getattr(flat, "filename", None) else None
    markers, bars = identify(
        flat, high, seconds, views, recording_path(flat) if views is not None else None
    )
    paths, _, _ = assemble(flat, high, seconds, markers, views, bars)
    return markers, paths


def score(flat, seconds, reference, lead, high=None, refs=None):
    markers, paths = transcribe(flat, seconds, high)
    return compare(markers, paths, reference, lead, refs)


def chain_metrics(reference, paths, lead):
    """Full ordered judged SLIDEs with at least one internal step. Controls are not steps."""
    expected, found = [], []
    for m in reference:
        if m.kind not in ("slide", "exslide") or not any(j[-1] for j in m.joints[:-1]):
            continue
        points = [(t + lead, x, w) for t, x, w, d in m.joints[:-1] if d]
        points.append((m.end + lead, m.end_lane, m.end_width))
        expected.append(
            (
                (m.kind, m.lane, m.width, *[(x, w) for t, x, w in points]),
                (m.time + lead, *[t for t, x, w in points]),
            )
        )
    for p in paths:
        if p.kind not in ("slide", "exslide") or not any(q.kind == "s_step" for q in p.points[:-1]):
            continue
        points = [q for q in p.points[:-1] if q.kind == "s_step"] + [p.points[-1]]
        found.append(
            (
                (p.kind, p.head.lane, p.head.width, *[(q.lane, q.width) for q in points]),
                (p.head.time, *[q.time for q in points]),
            )
        )
    return measure(expected, found)


def compare(markers, paths, reference, lead, refs=None, classifier=air_kind):
    result = {}
    for category, kinds in (
        ("short", {"tap", "ex", "damage", "flick"}),
        ("hold", {"hold", "exhold"}),
        ("slide", {"slide", "exslide"}),
    ):
        truth, found = [], []
        for n in reference:
            if n.kind not in kinds:
                continue
            key = (n.kind, n.lane, n.width)
            times = (n.time + lead,)
            if n.end:
                key += (n.end_lane, n.end_width)
                times += (n.end + lead,)
            truth.append((key, times))
        for path in paths:
            if path.kind not in kinds:
                continue
            n = path.head
            key = (path.kind, n.lane, n.width)
            times = (n.time,)
            if path.points:
                end = path.points[-1]
                key += (end.lane, end.width)
                times += (end.time,)
            found.append((key, times))
        result[category] = measure(truth, found)
    result["air_start"] = measure(
        [((n.air, n.lane, n.width), (n.time + lead,)) for n in reference if n.air],
        [((n.air, n.lane, n.width), (n.time,)) for n in markers if n.air],
    )
    if refs is not None:
        result["slide_shape"] = slide_shape(reference, paths, lead)
        true_steps = [
            ((m.kind, m.lane, m.width, x, w), (m.time + lead, t + lead))
            for m in reference
            for t, x, w, judge in m.joints[:-1]
            if judge
        ]
        found_steps = [
            ((p.kind, p.head.lane, p.head.width, m.lane, m.width), (p.head.time, m.time))
            for p in paths
            for m in p.points[:-1]
            if m.kind == "s_step"
        ]
        result["slide_step"] = measure(true_steps, found_steps)
        result["slide_owner"] = measure(
            [(key[1:], times) for key, times in true_steps],
            [(key[1:], times) for key, times in found_steps],
        )
        result["slide_step_position"] = measure(
            [(key[-2:], times[-1:]) for key, times in true_steps],
            [(key[-2:], times[-1:]) for key, times in found_steps],
        )
        result.update(air_metrics(refs, paths, lead, classifier))
        result.update(height_metrics(refs, paths, lead))
        result["slide_chain"] = chain_metrics(reference, paths, lead)
    return result


def summarize(results):
    summary = {}
    for key in next(iter(results.values()))["metrics"]:
        rows = [r["metrics"][key] for r in results.values()]
        gt, pred, tp = (sum(r[s] for r in rows) for s in ("expected", "predicted", "matched"))
        summary[key] = {
            "expected": gt,
            "predicted": pred,
            "matched": tp,
            "precision": tp / pred if pred else None,
            "recall": tp / gt if gt else None,
            "f1": 2 * tp / (gt + pred) if gt + pred else None,
        }
    return summary


def evaluate(option, split, inference=transcribe, classifier=air_kind):
    source = chart_index()
    records = json.loads((MODEL / "vision.json").read_text("utf8"))
    training = set(records["train"]) | set(
        json.loads((MODEL / "training.json").read_text("utf8"))["references"]
    )
    keys = set(records[split])
    depth = json.loads((MODEL / "height.json").read_text("utf8"))
    tuning = set(records["development"] + records["motion_dev"] + records["height_dev"])
    used = tuning | training | set(depth["train"] + depth["validation"])
    blind = split in ("height_final", "step_transfer")
    if blind and (keys & used or set(records["height_final"]) & set(records["step_transfer"])):
        raise RuntimeError("training/evaluation overlap")
    if blind:
        tests = records["height_final"] + records["step_transfer"]
        known = set().union(
            *(
                records[k]
                for k in (
                    "train",
                    "development",
                    "holdout",
                    "reserve",
                    "motion_dev",
                    "confirmation",
                    "pcheck",
                    "height_dev",
                    "height_check",
                    "step_check",
                    "step_final",
                )
            )
        )
        songs = lambda refs: {int(source[k]["chartId"].split("_")[0]) for k in refs}
        if len(songs(tests)) != len(tests) or songs(tests) & songs(known):
            raise RuntimeError("A song occurs in multiple evaluation or calibration groups")
    category = (
        "diagnostic_recheck"
        if split == "step_transfer"
        else "held_out_air"
        if split == "height_final"
        else "training"
        if split == "train"
        else "development"
        if split.endswith(("_dev", "_check")) or split == "development"
        else "regression"
    )
    report = {
        "version": __version__,
        "split": split,
        "purpose": category,
        "description": "Video only, before beat quantization. Exact type, lane, width and times within 20 ms. All long ground notes require both endpoints. Alignment uses one global reference offset per song. AIR start retains the original per-marker definition. AIR parent includes exported family/direction and ground family, AIR end requires family, start, end and judgement flag, AIR action requires exact parent and action spans/times. Slide shape also requires mean maximum edge error <= 1 lane over 16 interior samples. Slide owner checks both times and both spans without requiring the EX flag. Slide chain requires all ordered judgements of a SLIDE with at least one internal step. alt_* excludes the usual height 5 and uses +/- 0.25 level. alt_linked additionally requires anchor time and span. alt_profile checks both endpoint heights, terminal judgement, and up to 0.75 mean height error at 16 interior samples.",
        "results": {},
    }
    for ref, flat, truth, shift, contrast, k in datasets(option, subset=None, refs=keys):
        markers, paths = inference(flat, k, upper_strip(flat))
        refs = air_reference(option / source[ref]["c2s"])
        result = compare(markers, paths, truth, shift, refs, classifier)
        print(ref, round(shift, 4), {name: r["matched"] for name, r in result.items()}, flush=True)
        report["results"][ref] = {"offset": shift, "alignment_contrast": contrast, "metrics": result}
    missing = keys - set(report["results"])
    if missing:
        raise ValueError("Missing prepared recordings: " + ", ".join(sorted(missing)))
    report["summary"] = summarize(report["results"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/holdout.json"))
    parser.add_argument(
        "--split",
        choices=[
            "train",
            "holdout",
            "development",
            "reserve",
            "motion_dev",
            "confirmation",
            "pcheck",
            "height_dev",
            "height_check",
            "step_check",
            "height_final",
            "step_final",
            "step_transfer",
        ],
        default="holdout",
    )
    args = parser.parse_args()
    report = evaluate(args.option, args.split)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf8")
    print(report["summary"])
