"""Match the recording inventory with read-only C2S and end-of-recording HUD checks."""

import argparse
import hashlib
import json
from pathlib import Path

import av

from hephaestus.hud import counters
from hephaestus.media import picture
from tools.prepare import ROOT


def load(path):
    return path.read_text("utf8")


def ending(path):
    samples = []
    with av.open(str(path)) as f:
        last = f.duration / av.time_base
        f.seek(round(max(0, last - 4) * av.time_base))
        for i, frame in enumerate(f.decode(video=0)):
            if i % 3 == 0:
                samples.append(picture(frame)[:23, 385:896].copy())
    return counters(samples)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--option", type=Path, required=True)
    selector = ap.add_mutually_exclusive_group()
    selector.add_argument("--motion", action="store_true", help="Audit the separate dense SLIDE set")
    selector.add_argument("--pcheck", action="store_true", help="Audit the extra parent association set")
    selector.add_argument("--alt", action="store_true", help="Audit height and dense-step recordings")
    args = ap.parse_args()
    target = next((ROOT / "outputs").glob("*/Hephaestus-MATE-pairs.json"))
    output = ROOT / "data" / "recordings.json"
    report = []
    missing = []
    sources = (("videos", target), ("supplement", ROOT / "tools" / "supplement.json"))
    if args.motion or args.pcheck or args.alt:
        name = "motion" if args.motion else "pcheck" if args.pcheck else "alt"
        sources = ((name, ROOT / "tools" / (name + ".json")),)
        output = ROOT / "data" / name / "recordings.json"
    for directory, manifest in sources:
        folder = ROOT / "data" / directory
        idx = json.loads(load(folder / "index.json"))
        matches = json.loads(load(folder / "matches.json"))
        for chart in json.loads(load(manifest))["charts"]:
            got = False
            for video in chart["videos"]:
                ident = video["videoId"]
                info = idx.get(ident, {})
                if info.get("status") != "ok":
                    continue
                got = True
                matched = matches.get(ident, {})
                path = folder / info["file"]
                counts = ending(path)
                total = sum(counts.get(tag, 0) for tag in ("miss", "jc", "attack"))
                with path.open("rb") as file:
                    sha = hashlib.file_digest(file, "sha256").hexdigest()
                c2s = args.option / chart["c2s"]
                checksum = hashlib.sha256(c2s.read_bytes()).hexdigest()
                confirmed = (
                    matched.get("status") == "matched"
                    and matched["sha256"] == sha == info["sha256"]
                    and checksum == chart["sha256"]
                )
                result = dict(
                    **info,
                    folder=directory,
                    title=chart["title"],
                    difficulty=chart["difficulty"],
                    chartId=chart["chartId"],
                    expected=chart["total"],
                    hud=counts,
                    preview=matched,
                    hash_and_preview=confirmed,
                    count_agreement=total == chart["total"],
                )
                report.append(result)
                print(
                    info["ref"],
                    counts,
                    chart["total"],
                    "OK" if confirmed and total == chart["total"] else "check",
                    flush=True,
                )
            if not got:
                missing.append(
                    {
                        "ref": chart["ref"],
                        "title": chart["title"],
                        "difficulty": chart["difficulty"],
                        "targets": [v["watchUrl"] for v in chart["videos"]],
                    }
                )
    output.write_text(
        json.dumps({"recordings": report, "missing": missing}, ensure_ascii=False, indent=2), "utf8"
    )
    print(len(report), "recordings", sum(r["count_agreement"] for r in report), "counts agree")


if __name__ == "__main__":
    main()
