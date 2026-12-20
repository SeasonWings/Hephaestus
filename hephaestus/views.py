"""Read-only video, editable marker canvas and a shared source-time ruler."""

from itertools import pairwise

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from .airview import PREVIEW_HZ
from .decoration import PALETTE as TRACE_PALETTE
from .projection import HZ

PALETTE = {
    "tap": "#ff697d",
    "ex": "#ffdc68",
    "flick": "#58f1e7",
    "damage": "#ba8bfa",
    "hold": "#ffa65e",
    "exhold": "#ffdc68",
    "h_end": "#ffb473",
    "slide": "#4caeff",
    "exslide": "#ffdc68",
    "s_step": "#82c8ff",
    "s_end": "#78b9ff",
}
KINDS = {
    "tap": "TAP",
    "ex": "EX TAP",
    "flick": "FLICK",
    "damage": "DAMAGE",
    "hold": "HOLD",
    "exhold": "EX HOLD",
    "h_end": "HOLD 尾",
    "slide": "SLIDE",
    "exslide": "EX SLIDE",
    "s_step": "SLIDE 节点",
    "s_end": "SLIDE 尾",
}


def stamp(sec):
    value = max(0, round(sec * 1000))
    return f"{value // 60000:02}:{value // 1000 % 60:02}.{value % 1000:03}"


def logo(size):
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 40, size / 40)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#ff9963"))
    p.drawRoundedRect(QRectF(0, 0, 40, 40), 10, 10)
    p.translate(20, 20)
    p.shear(-0.2, 0)
    for x, y, w, h in [(-10, -11, 5.8, 22), (4, -11, 5.8, 22), (-7, -2.6, 15, 5.2)]:
        p.fillRect(QRectF(x, y, w, h), QColor("#201916"))
    p.end()
    return pix


class Film(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setMinimumSize(320, 180)

    def show_frame(self, image):
        self.image = image
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#080b10"))
        if self.image.isNull():
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w = min(float(self.width()), self.height() * 16 / 9)
        h = w * 9 / 16
        p.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), self.image)


class Timeline(QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(58)
        self.wave = np.empty(0)
        self.duration = 1.0
        self.time = 0.0
        self.flags = []
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_source(self, project):
        self.duration = project.source.duration
        if project.pcm is not None:
            x = project.pcm[:, 0]
            hop = max(1, len(x) // 4000)
            self.wave = np.abs(x[: len(x) // hop * hop].reshape(-1, hop)).max(axis=1)
        else:
            self.wave = np.zeros(1)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#111720"))
        w = self.width()
        cur = w * self.time / self.duration
        if len(self.wave):
            for i in range(0, w, 2):
                height = float(self.wave[min(len(self.wave) - 1, int(i * len(self.wave) / w))])
                a = min(17, 1 + int(height * 17))
                p.setPen(QColor("#ffae7b" if i <= cur else "#546780"))
                p.drawLine(i, 31 - a, i, 31 + a)
        p.setPen(QColor("#f5c26b"))
        for t in self.flags:
            x = round(w * t / self.duration)
            p.drawLine(x, 3, x, 7)
        p.setPen(QPen(QColor("#ff9760"), 2))
        p.drawLine(round(cur), 0, round(cur), self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ff9760"))
        p.drawPolygon(QPolygonF([QPointF(cur - 5, 0), QPointF(cur + 5, 0), QPointF(cur, 7)]))

    def mousePressEvent(self, e):
        self.seek.emit(e.position().x() / self.width() * self.duration)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.mousePressEvent(e)


class Track(QWidget):
    select = Signal(int)
    seek = Signal(float)
    add = Signal(float, int)

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(288)
        self.project = None
        self.time = 0.0
        self.selected = -1
        self.pps = 250.0
        self.layer = 0
        self.margin = 42
        self.hits = []
        self.paths = []
        self.owners = {}
        self.flights = {}
        self.setToolTip("单击选择标记或跳转，双击添加 TAP。滚轮移动，Ctrl + 滚轮缩放。")

    def set_layer(self, mode):
        self.layer = mode
        self.update()

    @property
    def wide(self):
        return self.layer in (3, 5, 6)

    @property
    def airborne(self):
        return self.layer in (1, 6)

    def scene(self):
        return self.height() * 0.38, (self.width() - self.margin - 10) / (48 if self.wide else 16)

    @property
    def left(self):
        return self.margin + (16 * self.scene()[1] if self.wide else 0)

    def set_paths(self, events):
        # The review layer uses the exact ticks and widths that will be written.
        def point(m):
            return (
                self.project.timing.recording_time(m["tick"]),
                m["lane"],
                m["width"],
                m.get("control", False),
                m.get("height", 80),
            )

        self.paths = []
        self.owners.clear()
        self.flights.clear()
        for event in events:
            ids = event.get("marker_ids", [-1])
            if "slide" in event["kind"] and ids[0] >= 0:
                for i in ids[1:]:
                    if i >= 0:
                        owners = self.owners.setdefault(i, [])
                        if ids[0] not in owners:
                            owners.append(ids[0])
            ground = [point(event), *map(point, event["children"])]
            if len(ground) > 1:
                color = "#5ebeff" if "slide" in event["kind"] else "#ffb15e"
                self.paths.append((ground, color, False, event["no_line"], ids))
            if event.get("air_path"):
                if ids[-1] >= 0:
                    self.flights[ids[-1]] = event
                curve = [(*ground[-1][:-1], event.get("air_height", 80)), *map(point, event["air_path"])]
                color = "#ffc171" if event.get("inferred_parent") else "#69ffc9"
                self.paths.append((curve, color, True, False, [ids[-1]]))
        self.update()

    def draw_paths(self, p, top, bottom, pitch):
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setClipRect(QRectF(self.margin, 0, self.width() - self.margin - 10, self.height()))
        if self.layer in (2, 3) and getattr(self.project, "include_traces", False):
            for trace in self.project.traces:
                if trace.points[-1][0] < top or trace.points[0][0] > bottom:
                    continue
                color = QColor(TRACE_PALETTE[trace.color])
                color.setAlpha(200)
                p.setPen(QPen(color, 1.7))
                for a, b in pairwise(trace.points):
                    if b[0] < top or a[0] > bottom:
                        continue
                    p.drawLine(
                        QPointF(self.left + a[1] * pitch / 2, (a[0] - top) * self.pps),
                        QPointF(self.left + b[1] * pitch / 2, (b[0] - top) * self.pps),
                    )
        if self.layer in (2, 3) and getattr(self.project, "include_crush", False):
            for run in self.project.runs:
                if run.end < top or run.time > bottom:
                    continue
                p.setPen(QPen(QColor("#ff70c4"), 1.8))
                p.drawLine(
                    QPointF(self.left + (run.lane + run.width / 2) * pitch, (run.time - top) * self.pps),
                    QPointF(
                        self.left + (run.end_lane + run.end_width / 2) * pitch, (run.end - top) * self.pps
                    ),
                )
                p.setPen(QPen(QColor("#c28aff"), 2))
                for time, lane, width in run.positions():
                    if top <= time <= bottom:
                        x = self.left + lane * pitch
                        y = (time - top) * self.pps
                        p.drawLine(QPointF(x + 1, y), QPointF(x + width * pitch - 1, y))
            p.setPen(QPen(QColor("#c28aff"), 3))
            for box in self.project.crushes:
                if top <= box.time <= bottom:
                    y = (box.time - top) * self.pps
                    x = self.left + box.lane * pitch
                    p.drawLine(QPointF(x + 1, y), QPointF(x + box.width * pitch - 1, y))
        labels = []
        foreground = []
        background = []
        for path in self.paths:
            points, _, air, _, ids = path
            if self.layer in (4, 5) and air:
                continue
            if points[0][0] <= bottom and points[-1][0] >= top and (not self.airborne or air):
                if self.selected >= 0 and self.selected in ids:
                    foreground.append(path)
                elif self.layer != 0:
                    background.append(path)
        # A pile of translucent ribbons can completely cover the selection.
        for i, (points, color, air, hidden, _) in enumerate(background + foreground):
            focus = i >= len(background)
            if self.layer >= 4:
                color = "#ffb274"
            if focus:
                color = "#fff39f"
            line = QColor(color)
            fill = QColor(color)
            fill.setAlpha(95 if focus else 16 if foreground else 40)
            if foreground and not focus:
                line.setAlpha(150)
            for a, b in pairwise(points):
                if b[0] < top or a[0] > bottom:
                    continue
                ax, bx = self.left + a[1] * pitch, self.left + b[1] * pitch
                ay, by = (a[0] - top) * self.pps, (b[0] - top) * self.pps
                aw, bw = a[2] * pitch, b[2] * pitch
                if self.layer >= 4 or (self.layer == 3 and air and focus):
                    p.setPen(QPen(line, 1.35 if focus else 1))
                    p.drawLine(QPointF(ax, ay), QPointF(bx, by))
                    p.drawLine(QPointF(ax + aw, ay), QPointF(bx + bw, by))
                elif not air:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(fill)
                    p.drawPolygon(
                        QPolygonF(
                            [QPointF(ax, ay), QPointF(ax + aw, ay), QPointF(bx + bw, by), QPointF(bx, by)]
                        )
                    )
                if not hidden:
                    p.setPen(
                        QPen(
                            line,
                            3 if focus else 1.8,
                            Qt.PenStyle.DashLine if self.airborne else Qt.PenStyle.SolidLine,
                        )
                    )
                    p.drawLine(QPointF(ax + aw / 2, ay), QPointF(bx + bw / 2, by))
                if air and not b[3]:
                    p.fillRect(QRectF(bx, by - 2, bw, 4), QColor("#ff79cb"))
                elif b[3]:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(line)
                    p.drawEllipse(QPointF(bx + bw / 2, by), 2.3, 2.3)
                if air and (b[4] != 80 or focus) and (not b[3] or focus or b is points[-1]):
                    txt = f"h{1 + b[4] / 20:g}"
                    width = p.fontMetrics().horizontalAdvance(txt) + 7
                    box = QRectF(min(self.width() - width - 3, bx + bw / 2 + 4), by - 17, width, 14)
                    if not any(box.intersects(rect) for rect, _ in labels):
                        labels.append((box, txt))
        for box, txt in labels:
            p.fillRect(box, QColor("#101c27"))
            p.setPen(QColor("#82ffce"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, txt)
        p.restore()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#10151e"))
        proj = self.project
        if not proj:
            return
        anchor, pitch = self.scene()
        top = self.time - anchor / self.pps
        bottom = self.time + (self.height() - anchor) / self.pps
        x0 = self.left
        w = 16 * pitch
        if self.wide:
            p.fillRect(QRectF(self.margin, 0, 3 * w, self.height()), QColor("#1b1c2d"))
        p.fillRect(QRectF(x0, 0, w, self.height()), QColor("#070b11"))

        def draw_strip(strip, origin, hz, x, width):
            a = max(0, int((top - origin) * hz))
            b = min(len(strip), int((bottom - origin) * hz) + 1)
            if b <= a:
                return
            data = np.ascontiguousarray(strip[a:b])
            image = QImage(
                data.data, data.shape[1], len(data), data.strides[0], QImage.Format.Format_BGR888
            )
            y = (origin + a / hz - top) * self.pps
            p.drawImage(QRectF(x, y, width, (b - a) * self.pps / hz), image)

        if self.layer not in (2, 3):
            strip = proj.air_strip if self.airborne else proj.strip
            if strip is not None:
                p.setOpacity(0.91 if self.layer else 0.65)
                draw_strip(strip, 0, HZ, x0, w)
                p.setOpacity(1.0)
            if self.wide and proj.views and proj.views.wide:
                for origin, pair in proj.views.wide.items():
                    draw_strip(pair[int(self.airborne)], origin, PREVIEW_HZ, self.margin, 3 * w)
        p.setFont(QFont("Consolas", 8))
        for i in range(-16, 33) if self.wide else range(17):
            p.setPen(QColor("#425167" if i % 4 == 0 else "#242d39"))
            if self.wide and i in (0, 16):
                p.setPen(QPen(QColor("#9d95e5"), 1.5))
            p.drawLine(QPointF(x0 + i * pitch, 0), QPointF(x0 + i * pitch, self.height()))
        timing = proj.timing
        step = 60 / timing.bpm
        first = int(np.floor((top - timing.downbeat) / step))
        beat = round((timing.downbeat - timing.origin - timing.lag) * timing.bpm * 8)
        for i in range(first, first + int((bottom - top) / step) + 2):
            t = timing.recording_time(beat + i * 480)
            y = (t - top) * self.pps
            p.setPen(QColor("#596a80" if i % 4 == 0 else "#253344"))
            p.drawLine(QPointF(x0, y), QPointF(x0 + w, y))
            if i % 4 == 0 or step * self.pps > 32:
                p.setPen(QColor("#aab9ce" if i % 4 == 0 else "#748397"))
                p.drawText(QPointF(2, y + 4), f"{t:.1f}")
        if self.layer or self.selected >= 0:
            self.draw_paths(p, top, bottom, pitch)
        p.save()
        p.setClipRect(QRectF(self.margin, 0, self.width() - self.margin - 10, self.height()))
        self.hits = []
        tags = []
        selected = None
        for i, m in enumerate(proj.markers):
            if not top - 0.05 <= m.time <= bottom + 0.05:
                continue
            x = x0 + m.lane * pitch + 1
            y = (m.time - top) * self.pps
            rect = QRectF(x, y - 4, max(2, m.width * pitch - 2), 8)
            if rect.right() <= self.margin or rect.left() >= self.width() - 10:
                continue
            self.hits.append((i, rect))
            color = QColor(PALETTE[m.kind])
            p.setPen(Qt.PenStyle.NoPen)
            if self.layer in (2, 3):
                p.setBrush(color)
                p.drawRoundedRect(rect, 2, 2)
            elif self.layer in (0, 4, 5):
                p.setPen(QPen(color, 1.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(rect, 2, 2)
            if m.air or i in self.flights:
                flight = self.flights.get(i)
                height = flight.get("air_height", 80) if flight else 80
                tag = flight["air"] if flight else m.air
                text = tag if height == 80 else f"{tag} h{1 + height / 20:g}"
                tw = p.fontMetrics().horizontalAdvance(text) + 6
                box = QRectF(min(x, self.width() - tw - 6), y - 22, tw, 14)
                tags.append((i, box, text))
            if m.confidence < 0.76:
                p.fillRect(QRectF(self.width() - 6, y - 4, 4, 8), QColor("#fbba69"))
            if i == self.selected:
                selected = rect
        occupied = []
        for _, box, text in sorted(tags, key=lambda v: v[0] != self.selected):
            if any(box.intersects(rect) for rect in occupied):
                continue
            occupied.append(box)
            p.fillRect(box, QColor("#101c27"))
            p.setPen(QColor("#fa84cb" if text.startswith("D") else "#82ffce"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()
        p.setPen(QPen(QColor("#ff985d"), 1.6))
        p.drawLine(QPointF(0, anchor), QPointF(self.width(), anchor))
        if selected is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawRect(selected.adjusted(-1, -3, 1, 3))

    def select_at(self, point):
        if not self.margin <= point.x() < self.width() - 10:
            return False
        matches = [
            (abs(rect.center().y() - point.y()), i)
            for i, rect in self.hits
            if rect.adjusted(0, -4, 0, 4).contains(point)
        ]
        if matches:
            # Repeated clicks on a shared cap select the individual streams.
            near = min(matches)[0]
            row = [i for d, i in matches if d < near + 0.5]
            self.select.emit(
                row[(row.index(self.selected) + 1) % len(row)] if self.selected in row else row[0]
            )
            return True
        return False

    def mousePressEvent(self, e):
        if self.select_at(e.position()):
            return
        # A click seeks on the time ruler. Leave the grid fixed for double-clicks.
        if e.position().x() < self.margin:
            self.seek.emit(self.time + (e.position().y() - self.scene()[0]) / self.pps)

    def mouseDoubleClickEvent(self, e):
        if self.select_at(e.position()):
            return
        anchor, pitch = self.scene()
        lane = int(np.floor((e.position().x() - self.left) / pitch))
        low, high = (-16, 32) if self.wide else (0, 16)
        if low <= lane < high:
            self.add.emit(self.time + (e.position().y() - anchor) / self.pps, lane)

    def wheelEvent(self, e):
        step = e.angleDelta().y() / 120
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.pps = max(75, min(1100, self.pps * 1.2**step))
            self.update()
        else:
            self.seek.emit(self.time - step * 65 / self.pps)
