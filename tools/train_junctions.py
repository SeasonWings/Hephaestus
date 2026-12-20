"""Train the three small edge scorers. Runtime recognition has no chart lookup."""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as fn
from torch import nn

from hephaestus import junctions, media, paths, project, projection, ribbon
from hephaestus.airview import CameraSamples, Views
from tools.labels import reference
from tools.train_steady import SAMPLES, layers


def samples(k, args):
    chart, offset, ground, high = layers(k, args.data, args.option_root, args.cache)
    file = args.cache / k / "motion.npz"
    raw = args.data / SAMPLES["clips"][k]["source"]
    source = media.probe(raw)
    field = projection.calibrate(raw, source, SAMPLES["clips"][k]["speed"])
    if not file.is_file():
        collector = CameraSamples(field, source.duration)
        projection.scan(raw, source, field, camera=collector)
        views = collector.finish()
        views.save(file)
    else:
        views = Views.load(file, field)
    rb = ribbon.observe(ground)
    markers, _ = project.identify(ground, high, field.seconds, views, raw, ribbons=rb)
    markers = sorted(markers, key=lambda m: (m.time, m.lane))
    fixed = paths.fixed_groups(markers)
    steps = {id(m) for group in paths.staircases(ground, markers) for m in group}
    active = [
        m for m in markers if not m.inferred_duration and m.stream not in fixed and id(m) not in steps
    ]
    heads = [m for m in active if m.kind in ("slide", "exslide", "s_step")]
    tails = [m for m in active if m.kind in ("s_step", "s_end")]
    traces = [a for a in paths._all_routes(ground, heads, tails, rb) if a.cost <= 1.10]
    if not traces:
        return None
    positive = valid(chart, offset, heads, tails)
    pairs, x = junctions.observations(traces, heads, tails, rb)
    y = np.array([int(tuple(pair) in positive) for pair in pairs])
    print(k, len(pairs), y.sum(), flush=True)
    return {"x": x, "y": y}


def valid(chart, lead0, heads, tails):
    positive = set()
    for m in reference(chart):
        if not m.kind.endswith("slide") or not m.joints:
            continue
        nodes = [
            (m.time + lead0, m.lane, m.width),
            *((u + lead0, x, w0) for u, x, w0, hit in m.joints if hit),
        ]

        def sel(arr, node, step):
            t, x, wd = node
            return [
                (abs(a.time - t), n)
                for n, a in enumerate(arr)
                if abs(a.time - t) < 0.023
                and a.lane == x
                and a.width == wd
                and ((a.kind == "s_step") == step)
            ]

        for j, (a, b) in enumerate(pairwise(nodes)):
            h = sel(heads, a, j > 0)
            e = sel(tails, b, j + 2 < len(nodes))
            if h and e:
                positive.add((min(h)[1], min(e)[1]))
    return positive


def arrays(data):
    return tuple(np.concatenate([d[f] for d in data.values()]) for f in ("x", "y"))


def normalized(x, mu, std):
    return np.clip((x - mu) / std, -5, 5)


def estim(train, val, seed, num=32):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    x, y = arrays(train)
    vx, vy = arrays(val)
    x = x.astype("f")
    vx = vx.astype("f")
    mu = x.mean(0)
    std = x.std(0).clip(0.1)
    x = torch.tensor(normalized(x, mu, std))
    z = torch.tensor(y).float()
    vx = torch.tensor(normalized(vx, mu, std))
    vy = torch.tensor(vy).float()
    model = nn.Sequential(
        nn.Linear(x.shape[1], 80),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(80, 40),
        nn.ReLU(),
        nn.Dropout(0.06),
        nn.Linear(40, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.018)
    bs = 768
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=num, steps_per_epoch=math.ceil(len(x) / bs), pct_start=0.12
    )
    best = 100
    for ep in range(num):
        model.train()
        for ix in torch.randperm(len(x)).split(bs):
            out = model(x[ix])[:, 0]
            l = fn.binary_cross_entropy_with_logits(out, z[ix])
            opt.zero_grad()
            l.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            model.eval()
            pred = model(vx)[:, 0]
            quality = fn.binary_cross_entropy_with_logits(pred, vy).item()

            if quality < best:
                best = quality
                epoch = ep
                saved = {name: val.detach().numpy().copy() for name, val in model.state_dict().items()}
                saved.update(mu=mu, std=std)
    print("Selected epoch", epoch + 1, "validation loss", best, flush=True)
    return saved


def train(args):
    cv2.setNumThreads(1)
    tr = {k: v for k in SAMPLES["train"] if (v := samples(k, args)) is not None}
    val = {k: v for k in SAMPLES["validation"] if (v := samples(k, args)) is not None}
    ensemble = [estim(tr, val, seed) for seed in (12514, 12959, 12814)]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "junctions.npz",
        **{f"{i}_{name}": value for i, m in enumerate(ensemble) for name, value in m.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/trajectory"))
    parser.add_argument("--out", type=Path, default=Path(".cache/trajectory-models"))
    train(parser.parse_args())
