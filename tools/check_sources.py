"""Compare decoded recordings with public YouTube previews and local chart digests."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np
import requests
from acquire import ROOT


def visual_match(path, preview):
    target = cv2.imdecode(np.frombuffer(preview, np.uint8), cv2.IMREAD_GRAYSCALE)
    if target is None or target.shape != (720, 1280):
        raise ValueError("no 16:9 HD preview")
    ref = cv2.resize(target[150:645, 330:950], (64, 49), interpolation=cv2.INTER_AREA)
    # A sparse signature locates the preview even with a different pre-roll.
    best = (-1.0, -1.0)
    with av.open(str(path)) as f:
        v = f.streams.video[0]
        v.cctx.thread_count = 4
        for frame in f.decode(video=0):
            if frame.width != 1280 or frame.height != 720:
                frame = frame.reformat(width=1280, height=720, format="yuv420p")
            plane = frame.planes[0]
            gray = np.frombuffer(plane, np.uint8).reshape(720, plane.line_size)
            small = cv2.resize(gray[150:645, 330:950], (64, 49), interpolation=cv2.INTER_AREA)
            cc = float(cv2.matchTemplate(small, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
            if cc > best[0]:
                best = (cc, frame.time)
    return round(best[0], 5), round(best[1], 5), round(float(ref.std()), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--option", type=Path, required=True, help="Read-only bin/option root")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--videos", type=Path, default=ROOT / "data/videos")
    args = ap.parse_args()
    mf = args.manifest or next((ROOT / "outputs").glob("*/Hephaestus-MATE-pairs.json"))
    charts = {c["ref"]: c for c in json.loads(mf.read_text("utf8"))["charts"]}
    idx = json.loads((args.videos / "index.json").read_text("utf8"))
    out = args.videos / "matches.json"
    records = json.loads(out.read_text("utf8")) if out.exists() else {}
    for vid, item in idx.items():
        if item["status"] != "ok":
            continue
        c = charts[item["ref"]]
        v = next(v for v in c["videos"] if v["videoId"] == vid)
        path = args.videos / item["file"]
        chart_hash = hashlib.sha256((args.option / c["c2s"]).read_bytes()).hexdigest()
        with path.open("rb") as media:
            actual = hashlib.file_digest(media, "sha256").hexdigest()
        if (
            records.get(vid, {}).get("sha256") == actual
            and chart_hash == c["sha256"]
            and records[vid]["status"] == "matched"
        ):
            continue
        best = None
        for frame in (2, 3, 1):
            try:
                resp = requests.get(f"https://i.ytimg.com/vi/{vid}/maxres{frame}.jpg", timeout=15)
                resp.raise_for_status()
                score, pos, std = visual_match(path, resp.content)
            except (requests.RequestException, ValueError, av.FFmpegError) as e:
                print(item["ref"], type(e).__name__, str(e)[:120], flush=True)
                continue
            if best is None or (std >= 12 and (score > best[0] or best[2] < 12)):
                best = score, pos, std, frame
            if score >= 0.85 and std >= 12:
                break
        if best is None:
            records.pop(vid, None)
            out.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf8")
            continue
        score, pos, std, frame = best
        ok = score >= 0.85 and std >= 12 and chart_hash == c["sha256"] and actual == item["sha256"]
        records[vid] = {
            "ref": c["ref"],
            "chart": c["chartId"],
            "split": c["split"],
            "speed": v["speed"],
            "source": item["source"],
            "sha256": actual,
            "preview": frame,
            "previewTime": pos,
            "similarity": score,
            "previewStd": std,
            "chartHashMatches": chart_hash == c["sha256"],
            "status": "matched" if ok else "review",
        }
        out.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf8")
        print(c["ref"], score, pos, records[vid]["status"], flush=True)


if __name__ == "__main__":
    main()
