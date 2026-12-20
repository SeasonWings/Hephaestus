import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from .project import analyze, new_directory


def main():
    # A windowed Windows executable may inherit a GBK pipe, or no standard
    # streams at all. Use UTF-8 for machine-readable output and diagnostics.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description="Hephaestus · 把固定视角谱面内录转为 UGC v9 草稿")
    ap.add_argument("video", nargs="?", type=Path, help="视频或工程 analysis.json")
    ap.add_argument("--gui", action="store_true", help="打开桌面界面")
    ap.add_argument("-o", "--out", type=Path, help="输出目录，必须为空")
    ap.add_argument("--bpm", type=float, help="手动指定恒定 BPM")
    ap.add_argument("--downbeat", type=float, help="任一小节首拍的过线时间，单位秒")
    ap.add_argument("--lag-ms", type=float, help="视觉减音频的时间差，单位毫秒")
    ap.add_argument("--validator", type=Path, help="PenguinTools.CLI.exe 的位置")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-traces", action="store_true", help="不写入自动识别的无判定装饰线")
    ap.add_argument("--no-crush", action="store_true", help="不写入估计的 AIR-CRUSH 判定块")
    ap.add_argument(
        "--hitomiri", action="store_true", help="同步 HITOMIRI 的上箭头并收窄未按住的 AIR-SLIDE 亮带"
    )
    ap.add_argument("--keep-air-width", action="store_true", help="沿用原本的 AIR-SLIDE 控制点宽度")
    args = ap.parse_args()
    if args.gui or args.video is None:
        from .studio import launch

        return launch(args.video)

    def progress(f, msg):
        if not args.quiet:
            print(f"\r{f:.0%}  {msg}      ", file=sys.stderr, end="", flush=True)

    try:
        p = analyze(
            args.video,
            progress,
            bpm=args.bpm,
            downbeat=args.downbeat,
            lag=args.lag_ms / 1000 if args.lag_ms is not None else None,
        )
        if args.no_traces:
            p.include_traces = False
        if args.no_crush:
            p.include_crush = False
        if args.hitomiri:
            p.sync_arrows = p.arrow_clock is not None
            p.narrow_rails = True
        if args.keep_air_width:
            p.narrow_rails = False
        out = args.out or new_directory("outputs", p.file)
        report = p.export(out, args.validator or shutil.which("PenguinTools.CLI.exe"))
        progress(1, "完成")
        print(
            json.dumps(
                {
                    "out": str(out.resolve()),
                    "title": p.metadata["title"],
                    "difficulty": p.metadata["difficulty"],
                    "level": p.metadata["level"],
                    "timing": report["timing"],
                    "counters": p.counts,
                    "notes": Counter(n["kind"] for n in report["events"]),
                    "traces": len(p.traces) if p.include_traces else 0,
                    "crushes": p.crush_count if p.include_crush else 0,
                    "arrow_sync": p.sync_arrows and p.arrow_clock is not None,
                    "narrow_rails": p.narrow_rails,
                    "status": report["status"],
                    "issues": len(report["issues"]),
                    "validator_ok": report["validation"]["ok"] if report["validation"] else None,
                },
                ensure_ascii=False,
            )
        )
        if report["validation"] and not report["validation"]["ok"]:
            return 2
    except (OSError, ValueError, RuntimeError) as err:
        print(f"\n分析失败。{err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
