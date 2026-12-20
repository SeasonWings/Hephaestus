"""Fit the two fixed HUD rasterizations from reviewed single-digit crops."""

import argparse
import json
from pathlib import Path

import numpy as np

from hephaestus.counter import COLUMNS, normalize
from tools.prepare import CACHE


def train(records):
    banks = []
    for ref, columns in records.items():
        path = next(
            p for p in CACHE.glob("*.json") if json.loads(p.read_text("utf8"))["recording"]["ref"] == ref
        )
        with np.load(path.with_suffix(".views.npz"), allow_pickle=False) as data:
            samples = data["digits"]
        centers = np.zeros((len(COLUMNS), 10, 54), "f")
        for i, (x, classes) in enumerate(zip(COLUMNS, columns, strict=True)):
            for value, frames in enumerate(classes):
                if frames:
                    centers[i, value] = normalize(samples[frames, 1:10, x : x + 6]).mean(0)
        # Not every leading digit occurs in a short song.
        means = centers[2:].mean(0)
        missing = np.linalg.norm(centers, axis=-1) < 0.1
        centers[missing] = np.broadcast_to(means, centers.shape)[missing]
        banks.append(centers / np.linalg.norm(centers, axis=-1, keepdims=True))
    return np.array(banks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(Path(__file__).with_name("hud_digits.json").read_text("utf8"))
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "digits.npz", banks=train(records))
