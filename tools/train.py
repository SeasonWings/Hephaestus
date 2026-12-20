"""Train two patch classifiers on aligned recording/C2S pairs, entirely on CPU."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hephaestus.edges import (
    ARROWS,
    BASE_SECONDS,
    HZ,
    KINDS,
    MODEL,
    peaks,
    sample,
    sample_air,
)
from tools.labels import datasets
from tools.prepare import ROOT

PATCHES = ROOT / ".cache/patches"


def extract(option):
    rng = np.random.default_rng(1457)
    PATCHES.mkdir(parents=True, exist_ok=True)
    verified = json.loads((ROOT / "data/videos/matches.json").read_text("utf8"))
    for key, flat, notes, offset, contrast, k in datasets(option):
        if key in ("C04", "E16") or contrast < 80:
            print(key, "development / weak alignment", contrast, flush=True)
            continue
        if not any(v["ref"] == key and v["status"] == "matched" for v in verified.values()):
            continue
        scale = k / BASE_SECONDS
        lefts = np.zeros((len(flat), 16), np.uint8)
        rights = np.zeros_like(lefts)
        air = []
        for n in notes:
            y = round((n.time + offset) * HZ)
            if n.lane < 0 or n.lane + n.width > 16 or not 0 <= y < len(flat):
                continue
            lefts[max(0, y - 4) : y + 5, n.lane] = KINDS.index(n.kind)
            rights[max(0, y - 4) : y + 5, n.lane + n.width - 1] = KINDS.index(n.kind)
            air.append((y, n.lane, n.width, ARROWS.index(n.air)))
        y, x, _strength = peaks(flat, scale)
        labels = np.concatenate((lefts[y, x], rights[y, x]))
        y, x = np.tile(y, 2), np.tile(x, 2)
        right = np.arange(len(y)) >= len(y) // 2
        pos = np.flatnonzero(labels)
        neg = np.flatnonzero(labels == 0)
        sel = np.concatenate((pos, rng.choice(neg, min(len(neg), len(pos) * 3), replace=False)))
        pixel = sample(flat, y[sel], x[sel], right[sel], scale)
        yy, xx, ww, aa = np.asarray(air).T
        air_x = sample_air(flat, yy, xx, ww, scale)
        print(key, round(offset, 4), round(contrast, 2), len(pos), "/", 2 * len(air), flush=True)
        np.savez(
            PATCHES / (key + ".npz"),
            edges=pixel,
            edge_labels=labels[sel],
            air=air_x,
            air_labels=aa,
            offset=offset,
            contrast=contrast,
        )


def train(epochs):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy

    torch.set_num_threads(4)
    torch.manual_seed(1314)
    records = json.loads((ROOT / "data/videos/matches.json").read_text("utf8"))
    matched = {r["ref"] for r in records.values() if r["status"] == "matched"}
    files = sorted(f for f in PATCHES.glob("*.npz") if f.stem in matched and f.stem not in ("C04", "E16"))
    if not files:
        raise ValueError("No verified training patches. Run preparation and provide --option.")
    roles = json.loads((ROOT / "data/videos/index.json").read_text("utf8"))
    assert {f.stem for f in files} <= {
        v["ref"] for v in roles.values() if v["split"] == "train_candidate"
    }
    MODEL.mkdir(exist_ok=True)
    for name, label, classes in [("edges", "edge_labels", KINDS), ("air", "air_labels", ARROWS)]:
        x = torch.from_numpy(np.concatenate([np.load(f)[name] for f in files]))
        y = torch.from_numpy(np.concatenate([np.load(f)[label] for f in files])).long()
        print(name, x.shape, Counter(y.tolist()), flush=True)
        width = 96 if name == "edges" else 128
        net = nn.Sequential(
            nn.Linear(x.shape[1], width),
            nn.ReLU(),
            nn.Linear(width, 64),
            nn.ReLU(),
            nn.Linear(64, len(classes)),
        )
        batches = (len(y) + 511) // 512
        opt = torch.optim.AdamW(net.parameters(), weight_decay=0.002)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=0.004, epochs=epochs, steps_per_epoch=batches
        )
        counts = torch.bincount(y, minlength=len(classes)).float()
        weights = (counts.sum() / counts.clamp(min=1)) ** 0.35
        weights[0] *= 1.5
        for epoch in range(epochs):
            correct = 0
            net.train()
            for s in torch.randperm(len(y)).split(512):
                xx, yy = x[s].float() / 255.0, y[s]
                xx *= torch.rand(len(s), 1) * 0.18 + 0.91
                out = net(xx)
                loss = cross_entropy(out, yy, weight=weights)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
                correct += int((out.argmax(1) == yy).sum())
            if epoch % 4 == 0 or epoch + 1 == epochs:
                print(name, epoch + 1, "training", round(correct / len(y), 4), flush=True)
        arrays = {f"w{i}": l.weight.detach().numpy().T.copy() for i, l in enumerate(net[::2])}
        arrays.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(net[::2])})
        np.savez(MODEL / (name + ".npz"), **arrays)
    (MODEL / "training.json").write_text(
        json.dumps({"seed": 1314, "epochs": epochs, "references": [f.stem for f in files]}, indent=2)
        + "\n",
        "utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--option", type=Path, help="Read-only bin/option root. Omit to reuse extracted patches."
    )
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.option:
        extract(args.option)
    train(args.epochs)
