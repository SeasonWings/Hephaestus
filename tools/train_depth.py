"""Fit the AIR action and initial-height heads from calibrated local video pairs."""

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from hephaestus.airview import stem_features
from hephaestus.edges import MODEL, detect
from hephaestus.elevation import features, hypotheses
from tools.labels import air_reference, camera_views, chart_index, datasets, upper_strip


def bar_targets(rows, refs, offset):
    gt = np.array(
        [
            (t + offset, x, w, h)
            for m in refs
            for (t, x, w, judged), h in zip(m.joints, m.heights)
            if judged
        ]
    )
    if not len(gt):
        return np.zeros(len(rows), bool), np.zeros(len(rows))
    t, x, w, z = rows[:, :4].T
    dt = np.abs(t[:, None] - gt[None, :, 0])
    dh = np.abs(z[:, None] - gt[None, :, 3])
    same = (x[:, None] == gt[None, :, 1]) & (w[:, None] == gt[None, :, 2])
    near = (dt <= 0.022) & (dh <= 0.53) & same
    nearest = np.argmin(dt * 20 + dh + 100 * (~near), axis=1)
    return near.any(1), (gt[nearest, 3] - z).astype("f")


def extract(option, keys):
    index = chart_index()
    samples = {}
    for k, flat, _, offset, _, seconds in datasets(option, None, keys):
        refs = air_reference(option / index[k]["c2s"])
        views = camera_views(flat)
        rows = hypotheses(views)
        bar_images = np.concatenate(
            [features(views, b) for b in np.array_split(rows, 1 + len(rows) // 160)]
        )
        hits, residual = bar_targets(rows, refs, offset)
        labels = np.column_stack([hits, np.clip(residual, -0.5, 0.5)]).astype("f")
        # Sample all ground anchors before any height-dependent filtering.
        markers = detect(flat, seconds, upper_strip(flat))
        pts = sorted(
            {
                (m.time, m.lane, m.width, m.air)
                for m in markers
                if m.kind not in ("slide", "exslide", "s_step", "exhold", "hold")
            }
        )
        levels = []
        for t, x, w, _ in pts:
            heights = (
                a.start_height
                for a in refs
                if abs(a.time + offset - t) < 0.019
                and a.lane == x
                and a.width == w
                and a.kind in ("S", "H")
            )
            levels.append(next(heights, 0.0))
        ts = np.array([m[0] for m in pts])
        center = np.array([m[1] + 0.5 * m[2] for m in pts])
        stems = np.concatenate(
            [
                stem_features(views, ts[i], center[i])
                for i in np.array_split(np.arange(len(ts)), 1 + len(ts) // 60)
            ]
        )
        samples[k] = (bar_images, labels, stems, np.array(levels))
        print(k, len(rows), int(hits.sum()), len(pts), sum(z > 0 for z in levels), flush=True)
    return samples


def batch(samples, keys):
    x, y, stems, h = [torch.from_numpy(np.concatenate([samples[k][i] for k in keys])) for i in range(4)]
    labels = ((h.float() - 1) * 4).round().long().clip(0, 40)
    labels[h == 0] = 41
    return (x.permute(0, 3, 1, 2), y), (stems, labels)


def export(model, example, target):
    model.eval()
    torch.onnx.export(
        model,
        example[:2],
        str(target),
        opset_version=17,
        dynamo=False,
        input_names=["image"],
        output_names=["scores"],
        dynamic_axes={"image": {0: "n"}, "scores": {0: "n"}},
    )
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    test = example[:13].contiguous()
    output = session.run(None, {"image": test.numpy()})[0]
    np.testing.assert_allclose(output, model(test).detach().numpy(), atol=1e-4, rtol=1e-4)


def net():
    m = []
    inc = 4
    for c, stride in [(12, 1), (18, 2), (24, 2), (36, 2)]:
        m += [
            nn.Conv2d(inc, c, 3, stride, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        ]
        inc = c
    return nn.Sequential(
        *m,
        nn.Flatten(),
        nn.Linear(36 * 3 * 4, 64),
        nn.ReLU(inplace=True),
        nn.Dropout(0.12),
        nn.Linear(64, 2),
    ).to(memory_format=torch.channels_last)


def loss(z, targets):
    y = targets[:, 0]
    v = F.binary_cross_entropy_with_logits(z[:, 0], y, pos_weight=y.new_tensor(2.1))
    reg = F.smooth_l1_loss(z[:, 1] * 0.25, targets[:, 1], beta=0.10, reduction="none")
    return v + (reg * y).sum() / y.sum().clamp(min=1.0) * 0.64


@torch.no_grad()
def score(network, arr, ty):
    network.eval()
    ps = []
    for x in arr.split(256):
        x = x.float() / 128.0
        p = (network(x) + network(x.flip(3))) * 0.5
        ps.append(p)
    output = torch.cat(ps)
    yes = output[:, 0] > 0
    target = ty[:, 0] > 0.5
    tp = (yes & target).sum().item()
    return 2 * tp / (yes.sum().item() + target.sum().item()), float(
        torch.mean(torch.abs(ty[target, 1] - output[target, 1] * 0.25))
    )


def train_bars(train, dev, target, cfg):
    torch.set_num_threads(4)
    torch.manual_seed(cfg["bar_seed"])
    x, ty = train
    vx, vy = dev
    print("train", x.size(), ty[:, 0].sum().item(), "dev", vx.size(), vy[:, 0].sum().item())
    model = net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015)
    epochs = cfg["epochs"]
    bs = 192
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=epochs, steps_per_epoch=math.ceil(len(x) / bs), pct_start=0.12
    )
    best = -1.0
    start = time.time()
    for ep in range(epochs):
        model.train()
        for i in torch.randperm(len(x)).split(bs):
            inp = x[i].to(memory_format=torch.channels_last).float() / 128.0
            use = torch.rand(len(i)) < 0.5
            inp[use] = inp[use].flip(3)
            inp *= torch.rand((len(i), 1, 1, 1)) * 0.16 + 0.92
            opt.zero_grad(set_to_none=True)
            err = loss(model(inp), ty[i])
            err.backward()
            opt.step()
            sched.step()
        a, b = score(model, vx, vy)
        print(ep + 1, round(time.time() - start, 1), round(a, 4), round(b, 4), flush=True)
        if a - 0.3 * b > best:
            best = a - 0.3 * b
            weights = deepcopy(model.state_dict())
    model.load_state_dict(weights)
    export(model, vx[:16].float() / 128.0, target)


def make():
    return nn.Sequential(
        nn.Conv1d(10, 24, 5, padding=2),
        nn.BatchNorm1d(24),
        nn.SiLU(),
        nn.Conv1d(24, 24, 5, padding=2),
        nn.BatchNorm1d(24),
        nn.SiLU(),
        nn.Conv1d(24, 16, 5, dilation=2, padding=4),
        nn.BatchNorm1d(16),
        nn.SiLU(),
        nn.Conv1d(16, 1, 1),
    )


def predict(m, x):
    logits = m(x).squeeze(1)
    return F.pad(logits, (0, 1), value=0)


def forward(m, x, y):
    scores = predict(m, x)
    target = torch.exp(-0.8 * (torch.arange(42)[None, :] - y[:, None]) ** 2)
    target[:, 41] = (y == 41).float()
    target[y == 41, :41] = 0.0
    target /= target.sum(1, keepdim=True)
    return F.cross_entropy(scores, target)


def test(m, x, y):
    m.eval()
    with torch.no_grad():
        res = torch.cat([predict(m, b) for b in x.split(256)])
        prob = res.softmax(1)
        peak = prob[:, :41].argmax(1)
        pos = prob[:, -1] < 0.35
        ok = (y < 41) & pos & ((peak - y).abs() <= 1)
        gt = y < 41
        match = 2 * ok.sum().item() / max(1, (pos.sum() + gt.sum()).item())
        alt = float((ok & (y != 16)).sum())
        return match, alt, (int(ok.sum()), int(pos.sum()), int(gt.sum()), int((gt & (y != 16)).sum()))


def train_stems(train, dev, target, cfg):
    torch.set_num_threads(3)
    torch.manual_seed(cfg["stem_seed"])
    x, y = train
    vx, vy = dev
    m = make()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    pos = torch.where(y < 41)[0]
    neg = torch.where(y == 41)[0]
    n = 3 * len(pos) + min(7200, len(neg))
    print(len(x), len(pos), len(vx), len(vy), n)
    epochs = cfg["epochs"]
    bs = 160
    sd = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=epochs, steps_per_epoch=math.ceil(n / bs), pct_start=0.15
    )
    best = 0
    for ep in range(epochs):
        tr = torch.cat([pos, pos, pos, neg[torch.randperm(len(neg))[:7200]]])
        m.train()
        for ix in tr[torch.randperm(len(tr))].split(bs):
            a = x[ix]
            b = y[ix]
            use = (torch.rand(len(ix)) < 0.65) & (b > 7) & (b <= 34)
            if use.any():
                shift = torch.randint(-11, 12, (int(use.sum()),))
                delta = (b[use] + shift).clip(4, 36) - b[use]
                q = (torch.arange(41)[None, :] - delta[:, None]).clip(0, 40)
                a[use] = torch.gather(a[use], 2, q[:, None, :].expand(-1, 10, -1))
                b[use] += delta
            a *= torch.rand(len(ix), 1, 1) * 0.24 + 0.88
            opt.zero_grad(set_to_none=True)
            loss = forward(m, a, b)
            loss.backward()
            opt.step()
            sd.step()
        sc, alt, ct = test(m, vx, vy)
        print(ep, round(sc, 4), alt, ct, flush=True)
        metric = sc + alt / max(1, ct[3]) * 0.35
        if metric > best:
            best = metric
            weights = deepcopy(m.state_dict())
    m.load_state_dict(weights)
    export(m, vx, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((MODEL / "height.json").read_text("utf8"))
    split = json.loads((MODEL / "vision.json").read_text("utf8"))
    keys = cfg["train"] + cfg["validation"]
    if set(keys) & set(split["height_final"] + split["step_final"] + split["step_transfer"]) or len(
        set(keys)
    ) != len(keys):
        raise ValueError("Overlapping AIR training, validation or final evaluation sets")
    samples = extract(args.option, keys)
    if set(keys) - samples.keys():
        raise ValueError(f"Missing recordings: {sorted(set(keys) - samples.keys())}")
    train = batch(samples, cfg["train"])
    dev = batch(samples, cfg["validation"])
    args.out.mkdir(exist_ok=True, parents=True)
    train_bars(train[0], dev[0], args.out / "alt_bars.onnx", cfg)
    train_stems(train[1], dev[1], args.out / "stems.onnx", cfg)


if __name__ == "__main__":
    main()
