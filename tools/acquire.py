"""Fetch public chart recordings in the pairing manifest. No account access."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import av
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]


def inspect_media(path: Path, expected: float | None = None) -> dict:
    """Require both streams, verify the tail is decodable and reject trailers."""
    with av.open(str(path)) as clip:
        v = clip.streams.video[0]
        a = clip.streams.audio[0]
        duration = clip.duration / av.time_base
        if expected and abs(expected - duration) > 3:
            raise ValueError(f"duration mismatch: {duration:.2f} vs {expected}")
        frame = next(clip.decode(video=0))
        clip.seek(int(max(0, duration - 2) * av.time_base))
        last = max(f.time for f in clip.decode(video=0) if f.time is not None)
        if last < duration - 1:
            raise ValueError("video ends before audio")
        clip.seek(0)
        next(clip.decode(audio=0))
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        return {
            "width": frame.width,
            "height": frame.height,
            "fps": round(float(v.average_rate), 4),
            "duration": round(duration, 4),
            "sample_rate": a.cctx.sample_rate,
            "bytes": path.stat().st_size,
            "sha256": digest,
        }


def fetch(url: str, out: Path, log: Path) -> tuple[bool, str]:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--ignore-config",
        "--no-playlist",
        "--no-progress",
        "--socket-timeout",
        "25",
        "--retries",
        "2",
        "--extractor-retries",
        "1",
        "--no-overwrites",
        "--continue",
        "--ffmpeg-location",
        ff,
        "--merge-output-format",
        "mp4",
        "--js-runtimes",
        "node",
        "-f",
        (
            "bv[height=720][vcodec^=avc1]+ba[ext=m4a]/b[height=720][ext=mp4]/"
            "bv[height>=720][height<=1080][ext=mp4]+ba[ext=m4a]/b[height>=720][ext=mp4]"
        ),
        "-o",
        str(out.with_suffix(".%(ext)s")),
        url,
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # Persist only a short outcome. CDN request URLs may contain expiring credentials.
    result = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "No response"
    result = re.sub(r"https?://\S+", "[link]", result)[:260]
    if "Sign in to confirm" in proc.stdout or "LOGIN_REQUIRED" in proc.stdout:
        result = "Sign-in required"
    elif "412" in result or "429" in result:
        result = "Rate limited"
    ok = proc.returncode == 0 and out.is_file()
    with log.open("a", encoding="utf8") as fp:
        print(out.stem, "OK" if ok else result, file=fp)
    return ok, result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "videos")
    ap.add_argument("--mirrors", type=Path, default=ROOT / "tools" / "mirrors.json")
    ap.add_argument("--source", choices=("auto", "youtube", "mirror"), default="auto")
    ap.add_argument("--ref", nargs="+", help="Subset, e.g. C02 C04")
    ap.add_argument("--speed", type=float, choices=(8, 9))
    args = ap.parse_args()
    mf = args.manifest or next((ROOT / "outputs").glob("*/Hephaestus-MATE-pairs.json"), None)
    if not mf:
        ap.error("use --manifest path/to/Hephaestus-MATE-pairs.json")
    manifest = json.loads(mf.read_text("utf8"))
    mirrors = (
        {m["video_id"]: m for m in json.loads(args.mirrors.read_text("utf8"))}
        if args.mirrors.exists()
        else {}
    )
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "index.json"
    results = json.loads(index.read_text("utf8")) if index.exists() else {}
    blocked = {}
    selected = set()
    for chart in manifest["charts"]:
        ref = chart["ref"]
        if args.ref and ref not in args.ref:
            continue
        for v in chart["videos"]:
            if args.speed and args.speed != v["speed"]:
                continue
            vid = v["videoId"]
            if not re.fullmatch(r"[\w-]{11}", vid) or not re.fullmatch(r"\d+_\d+", chart["chartId"]):
                raise ValueError(f"Invalid ID for {ref}")
            out = args.out / f"{chart['chartId']}_{v['speed']:.1f}_{vid}.mp4"
            options = []
            m = mirrors.get(vid)
            if args.source != "youtube" and m and re.fullmatch(r"BV[A-Za-z0-9]{10}", m["bvid"]):
                options.append(("mirror", "https://www.bilibili.com/video/" + m["bvid"] + "/"))
            if args.source != "mirror":
                options.append(("youtube", "https://www.youtube.com/watch?v=" + vid))
            if not options and not out.is_file():
                continue
            selected.add(vid)
            detail = {
                "ref": ref,
                "split": chart["split"],
                "videoId": vid,
                "file": out.name,
                "chart": chart["c2s"],
                "speed": v["speed"],
            }
            prev = results.get(vid, {})
            if out.is_file() and prev.get("status") == "ok" and prev.get("bytes") == out.stat().st_size:
                continue
            why = "no matching source"
            url = prev.get("source") or (m["url"] if m else v["watchUrl"])
            if not out.is_file():
                for kind, url in options:
                    if kind in blocked:
                        why = blocked[kind]
                        continue
                    print(ref, out.name, kind, flush=True)
                    ok, why = fetch(url, out, args.out / "transfer.log")
                    if ok:
                        break
                    if why in ("Sign-in required", "Rate limited"):
                        blocked[kind] = why
                    print(" ", why, flush=True)
                if out.exists():
                    time.sleep(1)
            if out.is_file():
                try:
                    expected = m["duration"] if "bilibili.com" in url and m else None
                    detail.update(inspect_media(out, expected), status="ok", source=url)
                    print(" ", ref, "OK", detail["height"], detail["duration"], flush=True)
                except (av.FFmpegError, ValueError, IndexError, StopIteration) as err:
                    detail.update(status="review", reason=str(err), source=url)
                    print(" ", ref, "review", str(err), flush=True)
            else:
                detail.update(status="unavailable", reason=why)
            results[vid] = detail
            tmp = index.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf8")
            tmp.replace(index)
    ok = [r for r in results.values() if r["status"] == "ok"]
    print(
        f"{len(ok)} validated recordings / {len({v['ref'] for v in ok})} charts, {len(results) - len(ok)} outstanding"
    )
    if not selected:
        ap.error("no selected recordings in this source")
    if any(results[vid]["status"] != "ok" for vid in selected):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
