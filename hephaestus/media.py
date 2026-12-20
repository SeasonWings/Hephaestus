"""Video and audio share container presentation time; do not assume a frame rate."""

import wave
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

RATE = 48_000
SIZE = (1280, 720)


@dataclass
class Recording:
    width: int
    height: int
    duration: float
    fps: float
    audio_rate: int
    origin: float


def probe(path: Path) -> Recording:
    with av.open(str(path)) as f:
        if not f.streams.video or not f.duration:
            raise ValueError("文件缺少视频或有效时长。")
        v = f.streams.video[0]
        w, h = v.cctx.width, v.cctx.height
        if abs(w / h - 16 / 9) > 0.025 or h < 480:
            raise ValueError("需要 16:9 横屏完整轨道内录，建议 720p 以上。")
        if f.duration / av.time_base > 600:
            raise ValueError("请使用单曲视频（最长 10 分钟）。")
        return Recording(
            w,
            h,
            f.duration / av.time_base,
            float(v.average_rate or 0),
            f.streams.audio[0].cctx.sample_rate if f.streams.audio else 0,
            (f.start_time or 0) / av.time_base,
        )


def picture(frame):
    if (frame.width, frame.height) != SIZE:
        frame = frame.reformat(width=SIZE[0], height=SIZE[1], format="bgr24")
    return frame.to_ndarray(format="bgr24")


def read_frame(path, seconds):
    with av.open(str(path)) as f:
        pts = max(0, seconds) + (f.start_time or 0) / av.time_base
        f.seek(round(pts * av.time_base), backward=True)
        prev = None
        for frame in f.decode(video=0):
            if frame.time >= pts:
                if prev is not None and pts - prev.time < frame.time - pts:
                    frame = prev
                return picture(frame)
            prev = frame
        if prev is None:
            raise ValueError("所选位置没有可解码的画面。")
        return picture(prev)


def audio_pcm(path, recording):
    if not recording.audio_rate:
        return None
    pcm = np.zeros((round(recording.duration * RATE), 2), np.float32)
    with av.open(str(path)) as f:
        resample = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        cursor = 0

        def place(block):
            nonlocal cursor
            start = round((block.time - recording.origin) * RATE) if block.pts is not None else cursor
            cursor = start + block.samples
            a, b = max(0, start), min(len(pcm), cursor)
            if b > a:
                pcm[a:b] = block.to_ndarray().T[a - start : b - start]

        for frame in f.decode(audio=0):
            for block in resample.resample(frame):
                place(block)
        for block in resample.resample(None):
            place(block)
    return pcm


def export_wav(file: Path, pcm, pad: int):
    peak = max(float(np.max(pcm)), -float(np.min(pcm)))
    gain = min(1.0, (10 ** (-1 / 20)) / max(peak, 1e-9))
    with wave.open(str(file), "wb") as out:
        out.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframesraw(bytes(4 * pad))
        for i in range(0, len(pcm), RATE * 10):
            out.writeframesraw(np.rint(pcm[i : i + RATE * 10] * (gain * 32767)).astype("<i2").tobytes())
    return gain
