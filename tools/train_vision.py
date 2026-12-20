"""Train the bounded CPU recognizers from verified local C2S/video pairs."""

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from hephaestus.air import bar_candidates
from hephaestus.edges import ARROWS, BASE_SECONDS, KINDS, _edges, cap_rows, proposals
from hephaestus.projection import HZ
from hephaestus.vision import MIRROR_AIR, MODEL, air_crop, cap_crop
from tools.labels import air_reference, chart_index, datasets, upper_strip
from tools.prepare import ROOT

SPLITS = json.loads((MODEL / "vision.json").read_text("utf8"))
FLIP = torch.tensor(MIRROR_AIR)
FAMILIES = ("caps", "arrows", "bars")


def _arrows(flat, high, notes, offset, scale, augment):
    rows = cap_rows(_edges(flat, scale), scale)
    unique = {}
    for m in notes:
        if m.kind in ("slide", "exslide", "hold", "exhold", "s_step") or not 0 <= m.lane <= 16 - m.width:
            continue
        t = round((m.time + offset) * HZ)
        row = rows[np.argmin(np.abs(rows - t))]
        if abs(row - t) > 12:
            continue
        key = (row, m.lane, m.width)
        if m.air or key not in unique:
            unique[key] = ARROWS.index(m.air)
    y, x, w = np.array(list(unique)).T
    target = np.array(list(unique.values()))
    if augment:
        # Jitter the positive samples by 1-2 scan rows (1.7-3.3 ms).
        pos = np.flatnonzero(target)
        shift = np.random.default_rng(17).choice([-2, -1, 1, 2], size=len(pos))
        y = np.r_[y, y[pos] + shift]
        x, w, target = (np.r_[v, v[pos]] for v in (x, w, target))
    return air_crop(flat, high, y, x, w, scale), target


def _spans(family, flat, high, notes, offset, scale, chart):
    bars = family == "bars"
    if bars:
        y, x, w = bar_candidates(high, scale)
        target = np.zeros(len(y), np.int64)
    else:
        y, x, w, _, _ = proposals(flat, scale)
        target = np.zeros((len(y), len(KINDS)), np.uint8)
    by_span = defaultdict(list)
    for i, span in enumerate(zip(x, w)):
        by_span[span].append(i)

    def locate(t, lane, width):
        indices = by_span[lane, width]
        if not indices:
            return None
        distance = np.abs(y[indices] - t)
        j = np.argmin(distance)
        return indices[j] if distance[j] <= (13 if bars else 12) else None

    if bars:
        for m in air_reference(chart):
            for j, (t, a, b, judge) in enumerate(m.joints):
                if not judge and j < len(m.joints) - 1:
                    continue
                idx = locate(round((t + offset) * HZ), a, b)
                if idx is not None:
                    target[idx] = 1 if judge else 2
    else:
        for m in notes:
            idx = locate((m.time + offset) * HZ, m.lane, m.width)
            if idx is not None:
                kind = KINDS.index(m.kind) - 1
                if m.kind in ("slide", "exslide") and target[idx, kind]:
                    target[idx, -1] = 1
                target[idx, kind] = 1
    return cap_crop(high if bars else flat, y, x, w, scale), target


def samples(option, family, development=False):
    keys = SPLITS["development" if development else "train"]
    keys = [k for k in keys if k not in SPLITS[family].get("excluded", [])]
    charts = chart_index()
    evaluation = (
        SPLITS["holdout"]
        + SPLITS["reserve"]
        + SPLITS["motion_dev"]
        + SPLITS["confirmation"]
        + SPLITS["pcheck"]
    )
    if set(keys) & set(evaluation) or set(SPLITS["train"]) & set(SPLITS["development"]):
        raise ValueError("Training and evaluation recordings overlap")
    result = {}
    for key, flat, notes, offset, _, seconds in datasets(option, subset=None, refs=keys):
        if charts[key]["split"] == "holdout":
            raise ValueError("Reserved pair in training data")
        high = upper_strip(flat)
        scale = seconds / BASE_SECONDS
        if family == "arrows":
            pair = _arrows(flat, high, notes, offset, scale, not development)
        else:
            pair = _spans(family, flat, high, notes, offset, scale, option / charts[key]["c2s"])
        result[key] = pair
    if set(keys) != set(result):
        raise ValueError("Missing projections: " + str(set(keys) - set(result)))
    return [torch.from_numpy(np.concatenate([result[k][i] for k in keys])) for i in (0, 1)]


def network(family):
    layers = []
    channels = 8 if family == "arrows" else 3
    config = {
        "caps": ([(16, 1), (20, 2), (28, 1), (36, 2), (48, 2)], 112, 12, 5),
        "arrows": ([(12, 1), (20, 2), (32, 2), (48, 2)], 64, 9, 4),
        "bars": ([(12, 1), (16, 2), (24, 2), (32, 2)], 48, 3, 5),
    }
    blocks, hidden, classes, columns = config[family]
    for out, stride in blocks:
        layers.extend(
            [
                nn.Conv2d(channels, out, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out),
                nn.ReLU(inplace=True),
            ]
        )
        channels = out
    layers.extend(
        [
            nn.Flatten(),
            nn.Linear(3 * columns * channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.14 if family == "caps" else 0.15),
            nn.Linear(hidden, classes),
        ]
    )
    return nn.Sequential(*layers).to(memory_format=torch.channels_last)


@torch.inference_mode()
def development_score(model, family, images, target):
    model.eval()
    scores = []
    for x in images.split(256):
        batch = x.permute(0, 3, 1, 2).float() / 255
        mirrored = model(batch.flip(3))
        if family == "arrows":
            mirrored = mirrored[:, FLIP]
        scores.append((model(batch) + mirrored) * 0.5)
    logits = torch.cat(scores)
    if family == "caps":
        output = logits > 0
        correct = (output & target.bool()).sum(0)
        count = output.sum(0) + target.sum(0)
        groups = ([0, 1, 2], [3, 4], [5], [6, 7], [8], [9], [11])
        f1 = [round(2 * int(correct[i].sum()) / max(int(count[i].sum()), 1), 4) for i in groups]
        return sum(f1[:6]) + 0.2 * f1[6]
    pred = logits.argmax(1)
    if family == "arrows":
        return (
            2
            * int(((pred == target) & (target > 0)).sum())
            / max(1, int((target > 0).sum() + (pred > 0).sum()))
        )
    matrix = np.bincount((3 * target + pred).numpy(), minlength=9).reshape(3, 3)
    f1 = (2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))).round(4)
    return f1[1] + 0.4 * f1[2]


def export(model, example, path):
    model.eval()
    probe = example[:3].permute(0, 3, 1, 2).float() / 255
    torch.onnx.export(
        model,
        probe[:1].contiguous(),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["image"],
        output_names=["scores"],
        dynamic_axes={"image": {0: "count"}, "scores": {0: "count"}},
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": probe.numpy()})[0]
    np.testing.assert_allclose(actual, model(probe).detach().numpy(), rtol=0.0001, atol=0.0001)


def train(option, family, output):
    caps, bars = family == "caps", family == "bars"
    torch.set_num_threads(5 if caps else 3 if bars else 4)
    torch.manual_seed(SPLITS[family]["seed"])
    images, target = samples(option, family)
    vx, vy = samples(option, family, True)
    model = network(family)
    print(family, len(target), len(vy), flush=True)
    epochs = SPLITS[family]["epochs"]
    steps = len(target)
    if caps:
        batch, decay, jitter = 256, 0.01, 0.21
        weights = torch.tensor([1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 1.3, 3.0])
    elif bars:
        batch, decay, jitter = 224, 0.012, 0.14
        weights = torch.tensor([1.0, 1.0, 2.0])
        positives = torch.where(target > 0)[0]
        negatives = torch.where(target == 0)[0]
        steps = 2 * len(positives) + min(18000, len(negatives))
    else:
        batch, decay, jitter = 192, 0.015, 0.24
        counts = torch.bincount(target).float()
        weights = (counts.mean() / counts).clamp(0.15, 10) ** 0.32
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.003,
        epochs=epochs,
        steps_per_epoch=(steps + batch - 1) // batch,
        pct_start=0.14 if bars else 0.13,
    )
    best = -1
    for epoch in range(epochs):
        model.train()
        if bars:
            sampled = negatives[torch.randperm(len(negatives))[:18000]]
            subset = torch.cat([positives, positives, sampled])
            ids = subset[torch.randperm(len(subset))]
        else:
            ids = torch.randperm(len(target))
        for i in ids.split(batch):
            x, y = images[i], target[i]
            if caps:
                if torch.rand(1).item() > 0.5:
                    x = x.flip(2)
            else:
                flipped = torch.rand(len(i)) < 0.5
                x[flipped] = x[flipped].flip(2)
                if not bars:
                    y[flipped] = FLIP[y[flipped]]
            x = x.permute(0, 3, 1, 2).float() / 255
            x *= torch.rand(len(i), 1, 1, 1) * jitter + (0.90 if caps else 0.93 if bars else 0.88)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            if caps:
                loss = F.binary_cross_entropy_with_logits(pred, y.float(), pos_weight=weights) * 12
            else:
                loss = F.cross_entropy(pred, y, weight=weights)
            loss.backward()
            if caps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            schedule.step()
        score = development_score(model, family, vx, vy)
        if score > best:
            best = score
            state = copy.deepcopy(model.state_dict())
        print(f"{family} epoch {epoch + 1}/{epochs}  selection score {score:.5f}", flush=True)
    model.load_state_dict(state)
    export(model, vx, output / (family + ".onnx"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/trained")
    parser.add_argument("--model", choices=FAMILIES, nargs="+", default=FAMILIES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.model:
        train(args.option, name, args.output)
