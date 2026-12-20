"""Frame-accurate review of the user's recording with an audio-driven clock."""

import av
import numpy as np
from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QElapsedTimer,
    QIODevice,
    QObject,
    QTimer,
    Signal,
)
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

from .media import RATE, picture
from .rhythm import quantize


def preview_audio(project, start, mode):
    """Generate optional guide clicks only in the playback buffer."""
    timing = project.timing
    first = round((start - timing.lag) * RATE)
    pcm = project.pcm[max(first, 0) :]
    if first < 0:
        pcm = np.pad(pcm, ((-first, 0), (0, 0)))
    if mode == 0:
        return pcm
    if mode == 1:
        points = np.arange(timing.origin, project.source.duration, 60 / timing.bpm)
    else:
        ticks = {
            quantize(timing.tick(m.time), timing.bpm)
            for m in project.markers
            if m.kind not in ("damage", "s_step", "s_end", "h_end")
        }
        points = [timing.origin + t / (8 * timing.bpm) for t in ticks]
    dst = pcm * 0.72
    times = np.arange(round(RATE * 0.025)) / RATE
    click = np.sin(2 * np.pi * 1450 * times) * np.exp(-170 * times) * 0.34
    for t in points:
        i = round(t * RATE) - first
        if 0 <= i < len(dst) - len(click):
            dst[i : i + len(click)] += click[:, None]
    return dst


class Player(QObject):
    changed = Signal(float)
    playing = Signal(bool)
    frame = Signal(QImage)

    def __init__(self, parent):
        super().__init__(parent)
        self.project = None
        self.decoder = self.sink = self.buffer = None
        self.current = self.next = None
        self.position = 0.0
        self.speed = 1.0
        self.guide = 0
        self.wall = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._advance)

    def close(self):
        self.pause()
        if self.decoder:
            self.decoder.close()
        self.decoder = self.project = None
        self.current = self.next = None

    def load(self, project):
        self.close()
        self.project = project
        self.decoder = av.open(str(project.file))
        self.decoder.streams.video[0].cctx.thread_count = 3
        self.position = 0.0
        self.seek(max(0, project.markers[0].time - 0.28) if project.markers else 0.0)

    def _draw(self, seconds, *, snap=False):
        target = seconds + self.project.source.origin
        if (
            self.current is None
            or self.current.time > target + 0.0001
            or target - self.current.time > 0.85
        ):
            self.decoder.seek(max(0, round(target * av.time_base)))
            self.frames = self.decoder.decode(video=0)
            self.current = None
            self.next = next(self.frames, None)
        moved = False
        while self.next and (self.next.time <= target + 0.0001 or self.current is None):
            self.current = self.next
            self.next = next(self.frames, None)
            moved = True
        if moved:
            a = picture(self.current)
            self.frame.emit(
                QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format.Format_BGR888).copy()
            )
        if snap and self.current is not None:
            seconds = max(0.0, self.current.time - self.project.source.origin)
        self.position = seconds
        self.changed.emit(seconds)

    def seek(self, seconds):
        if self.project is None:
            return
        was_playing = self.timer.isActive()
        self.pause()
        self._draw(max(0.0, min(float(seconds), self.project.source.duration - 0.001)))
        if was_playing:
            self.play()

    def step(self, delta):
        if self.project is None:
            return
        self.pause()
        if delta > 0:
            if self.next:
                self._draw(self.next.time - self.project.source.origin, snap=True)
        elif self.current:
            self._draw(max(0.0, self.current.time - self.project.source.origin - 0.001), snap=True)

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self):
        p = self.project
        if p is None or self.timer.isActive():
            return
        if self.position >= p.source.duration - 0.04:
            self.seek(0)
        self.start = self.position
        if p.pcm is not None:
            fmt = QAudioFormat()
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            fmt.setChannelCount(2)
            fmt.setSampleRate(round(RATE * self.speed))
            device = QMediaDevices.defaultAudioOutput()
            if not device.isNull() and device.isFormatSupported(fmt):
                pcm = preview_audio(p, self.start, self.guide)
                # The output buffer only holds quantized samples. The source stays floating point.
                data = QByteArray()
                for i in range(0, len(pcm), RATE * 8):
                    data.append(
                        (pcm[i : i + RATE * 8] * 22000).clip(-32767, 32767).astype("<i2").tobytes()
                    )
                self.buffer = QBuffer(self)
                self.buffer.setData(data)
                self.buffer.open(QIODevice.OpenModeFlag.ReadOnly)
                self.sink = QAudioSink(device, fmt, self)
                self.sink.start(self.buffer)
        self.wall.restart()
        self.timer.start()
        self.playing.emit(True)

    def _advance(self):
        dt = self.wall.elapsed() / 1000
        if self.sink and self.sink.processedUSecs() > 0 and not self.buffer.atEnd():
            dt = self.sink.processedUSecs() / 1e6
        sec = self.start + dt * self.speed
        if sec >= self.project.source.duration:
            self.pause()
            return
        self._draw(sec)

    def pause(self):
        if self.timer.isActive():
            self.timer.stop()
            self.playing.emit(False)
        if self.sink:
            self.sink.stop()
            self.sink.deleteLater()
            self.sink = None
        if self.buffer:
            self.buffer.close()
            self.buffer.deleteLater()
            self.buffer = None
