"""Desktop review and correction of video-only transcription drafts."""

import shutil
import sys
from bisect import bisect_left
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
)

from . import __version__, ugc
from .edges import Marker
from .player import Player
from .project import analyze, new_directory
from .views import KINDS, Film, Timeline, Track, logo, stamp

THEME = """
QWidget {background:#10141b;color:#e6edf7;font-size:13px}
QFrame#bar { background:#151b24;border-bottom:1px solid #303845 }
QFrame#panel,QFrame#card { background:#171e29;border:1px solid #2c3747;border-radius:10px }
QFrame#card { border:1px dashed #526177; border-radius:18px }
QLabel { background:transparent }
QLabel#brand { font-family:'Segoe UI'; font-size:21px; font-weight:700; color:#fbf7f3 }
QLabel#title { font-size:26px;font-weight:600; color:#f3f6fb }
QLabel#group { font-size:14px;font-weight:600; color:#f0f4fa; }
QLabel#hint {color:#92a2bb;font-size:12px}
QLabel#status {color:#ffc38a;font-size:12px}
QLabel#time {font-family:'Consolas';font-size:14px; color:#d4ddeb}
QPushButton { color:#dae4ef; background:#232e3e;border:1px solid #344358;
              font-weight:500; border-radius:6px; min-height:30px; padding:1px 12px }
QPushButton:hover { background:#344259; border-color:#526985 }
QPushButton:pressed { background:#1c2532 }
QPushButton#accent { color:#241b15; background:#ffac72; border-color:#ffc798; font-weight:650 }
QPushButton#accent:hover { background:#ffc597 }
QPushButton#danger { color:#ff9c9c; border-color:#664249;background:transparent }
QPushButton:disabled,QPushButton#accent:disabled { color:#596577; background:#1c2431;border-color:#252c36 }
QLineEdit,QComboBox,QAbstractSpinBox { color:#edf3fa; background:#0e141d;
       border:1px solid #354258; border-radius:5px; min-height:28px; padding:1px 5px; selection-background-color:#955329 }
QLineEdit:focus,QComboBox:focus,QAbstractSpinBox:focus {border:1px solid #f4a26f}
QComboBox QAbstractItemView {background:#1b2533;selection-background-color:#3a4b60;color:white}
QMenu { background:#181f2b; border:1px solid #354258; padding:4px }
QMenu::item { padding:7px 12px; border-radius:4px }
QMenu::item:selected { background:#354b62; color:white }
QSplitter::handle {background:#10141b}
QScrollArea {border:none}
QScrollBar:vertical { background:transparent; width:9px; margin:0 }
QScrollBar::handle:vertical { background:#435165; border-radius:4px; min-height:34px }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent}
QTableWidget,QListWidget { background:#131a24; border:0; alternate-background-color:#161f2b;
   selection-background-color:#354b62; selection-color:white; outline:none }
QTableWidget::item {padding-left:6px}
QListWidget::item {padding:7px}
QHeaderView::section { color:#a8b9ce;background:#1e2836;border:0; padding:6px; font-weight:500; }
QTabWidget::pane {border:1px solid #2b3545;background:#131a24}
QTabBar::tab {border:0;padding:8px 16px;color:#9aaac1;background:#131a24}
QTabBar::tab:selected {color:#ffd1ad;background:#1c2532;border-bottom:2px solid #ffac72}
QProgressBar {background:#2b3546;border:0;border-radius:4px;min-height:8px;max-height:8px}
QProgressBar::chunk {background:#ffad73;border-radius:4px}
"""


def label(text, role="hint"):
    item = QLabel(text)
    item.setObjectName(role)
    return item


def button(text, slot, role=None):
    b = QPushButton(text)
    if role:
        b.setObjectName(role)
    b.clicked.connect(slot)
    return b


def container(kind=QVBoxLayout, role="panel", margin=12, gap=8):
    w = QFrame()
    if role:
        w.setObjectName(role)
    layout = kind(w)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(gap)
    return w, layout


def numeric(a, b, decimals=0, step=1):
    obj = QDoubleSpinBox() if decimals else QSpinBox()
    if decimals:
        obj.setDecimals(decimals)
    obj.setRange(a, b)
    obj.setSingleStep(step)
    obj.setKeyboardTracking(False)
    return obj


def combo(choices):
    c = QComboBox()
    for value, text in choices.items():
        c.addItem(text, value)
    return c


def choose(c, value):
    c.setCurrentIndex(max(0, c.findData(value)))


class Job(QThread):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation

    def update(self, n, text):
        if self.isInterruptionRequested():
            raise InterruptedError
        self.progress.emit(n, text)

    def run(self):
        try:
            result = self.operation(self.update)
            if self.isInterruptionRequested():
                raise InterruptedError
            self.done.emit(result)
        except InterruptedError:
            self.failed.emit("")
        except Exception as e:  # noqa: BLE001 - forward worker errors to the GUI thread
            self.failed.emit(str(e) or type(e).__name__)


def review(p):
    paths, errors = p.build()
    _, events = ugc.serialize(
        p.metadata,
        p.timing,
        paths,
        p.pcm is not None,
        errors,
        p.markers,
        scrolls=p.scrolls,
        narrow_rails=p.narrow_rails,
    )
    return sorted(errors, key=lambda item: item["time"]), events


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = None
        self.job = None
        self.undo_stack = []
        self.dirty = False
        self.player = Player(self)
        self.setAcceptDrops(True)
        self.setWindowTitle("Hephaestus   /   谱面转录")
        self.setWindowIcon(QIcon(logo(96)))
        screen = QApplication.primaryScreen().availableGeometry()
        self.setMinimumSize(1050, 640)
        self.resize(min(1490, screen.width() - 40), min(930, screen.height() - 56))
        main, layout = container(role="", margin=0, gap=0)
        self.setCentralWidget(main)
        top, head = container(QHBoxLayout, "bar", 13, 14)
        brand = QLabel()
        brand.setPixmap(logo(36))
        head.addWidget(brand)
        head.addWidget(label("Hephaestus", "brand"))
        head.addWidget(label("谱面转录"))
        head.addSpacing(14)
        self.filename = label("")
        head.addWidget(self.filename, 1)
        self.state = label("", "status")
        head.addWidget(self.state)
        self.open_btn = button("打开文件", self.browse)
        self.save_btn = button("导出 UGC", self.save, "accent")
        self.save_btn.setEnabled(False)
        head.addWidget(self.open_btn)
        head.addWidget(self.save_btn)
        layout.addWidget(top)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.stack.addWidget(self.welcome())
        self.stack.addWidget(self.busy_view())
        self.stack.addWidget(self.workbench())
        self.player.frame.connect(self.film.show_frame)
        self.player.changed.connect(self.move_time)
        self.player.playing.connect(lambda p: self.play_btn.setText("暂停" if p else "播放"))
        for key, fun in [("Ctrl+O", self.browse), ("Ctrl+S", self.save), ("Ctrl+Z", self.undo)]:
            action = QAction(self)
            action.setShortcut(key)
            action.triggered.connect(fun)
            self.addAction(action)

    def welcome(self):
        page, v = container(role="", margin=28)
        v.addStretch()
        box, col = container(role="card", margin=44, gap=16)
        box.setMaximumWidth(700)
        box.setMinimumWidth(615)
        mark = label("")
        mark.setPixmap(logo(64))
        col.addWidget(mark, 0, Qt.AlignmentFlag.AlignCenter)
        col.addWidget(label("拖入谱面确认视频", "title"), 0, Qt.AlignmentFlag.AlignCenter)
        col.addWidget(
            label("固定视角内录   /   MP4、MKV、WebM   /   建议 720p 以上"),
            0,
            Qt.AlignmentFlag.AlignCenter,
        )
        col.addSpacing(12)
        out = button("选择视频或已保存的工程", self.browse, "accent")
        out.setMinimumSize(248, 42)
        col.addWidget(out, 0, Qt.AlignmentFlag.AlignCenter)
        col.addSpacing(10)
        col.addWidget(
            label("本地分析    ·    可编辑草稿    ·    UGC v9 与 WAV"), 0, Qt.AlignmentFlag.AlignCenter
        )
        v.addWidget(box, 0, Qt.AlignmentFlag.AlignCenter)
        v.addStretch()
        v.addWidget(
            label(f"HEPHAESTUS   {__version__}      /      16 列常规轨道预览版"),
            0,
            Qt.AlignmentFlag.AlignCenter,
        )
        return page

    def busy_view(self):
        page, v = container(role="", margin=30)
        v.addStretch()
        card, l = container(margin=30, gap=18)
        card.setFixedWidth(560)
        self.stage = label("分析中", "title")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.percentage = label("0%", "time")
        self.cancel_btn = button("取消分析", self.cancel)
        l.addWidget(self.stage)
        l.addWidget(self.progress)
        l.addWidget(self.percentage)
        l.addWidget(self.cancel_btn, 0, Qt.AlignmentFlag.AlignLeft)
        v.addWidget(card, 0, Qt.AlignmentFlag.AlignCenter)
        v.addStretch()
        return page

    def workbench(self):
        page, v = container(role="", margin=12, gap=9)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(11)
        left, l = container(margin=10)
        l.addWidget(label("原始视频", "group"))
        self.film = Film()
        l.addWidget(self.film, 7)
        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(155)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["过线时间", "类型", "左列", "宽度", "AIR", "置信度"])
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.currentCellChanged.connect(self.table_change)
        self.issues = QListWidget()
        self.issues.currentRowChanged.connect(self.jump_issue)
        self.tabs.addTab(self.table, "标记")
        self.tabs.addTab(self.issues, "待复核")
        l.addWidget(self.tabs, 4)
        split.addWidget(left)
        middle, ml = container(margin=10)
        row = QHBoxLayout()
        row.addWidget(label("展开轨道", "group"))
        row.addStretch()
        self.layer = QComboBox()
        self.layer.addItems(["地面与识别", "空中投影", "识别轨迹", "48 列越界轨迹", "俯视校对"])
        self.layer.setToolTip(
            "俯视校对将导出边界与中心线叠在原片上。识别到越界时可切换 48 列地面、空中校对。"
            "空中底图按高度 5 展开，其他高度存在视差。"
        )
        row.addWidget(self.layer)
        ml.addLayout(row)
        self.track = Track()
        ml.addWidget(self.track, 1)
        self.track.select.connect(self.select)
        self.track.seek.connect(self.player.seek)
        self.track.add.connect(self.add)
        self.layer.currentIndexChanged.connect(self.track.set_layer)
        options = QHBoxLayout()
        self.traces_enabled = QCheckBox("装饰线")
        self.traces_enabled.setToolTip("在识别轨迹中显示并导出无判定的装饰线。")
        self.crush_enabled = QCheckBox("AIR-CRUSH")
        self.crush_enabled.setToolTip("显示并导出紫色判定块。重叠处层数和高度为估计值，会影响判定。")
        self.arrow_sync = QCheckBox("HITOMIRI 箭头")
        self.narrow = QCheckBox("收窄 AIR 亮带")
        self.narrow.setToolTip(
            "为 HITOMIRI 无输入回放增加无判定控制点，收窄 AIR-SLIDE 的亮带。保留判定位置与高度。"
        )
        self.arrow_sync.setToolTip("使用独立的动画时间线。音符仍以正常速度滚动，判定时间不变。")
        for option in (self.traces_enabled, self.crush_enabled):
            options.addWidget(option)
            option.toggled.connect(self.export_options)
        ml.addLayout(options)
        preview = QHBoxLayout()
        for option in (self.arrow_sync, self.narrow):
            preview.addWidget(option)
            option.toggled.connect(self.export_options)
        ml.addLayout(preview)
        ml.addWidget(label("双击加键    滚轮移动    Ctrl + 滚轮缩放"))
        split.addWidget(middle)
        split.addWidget(self.sidebar())
        split.setSizes([716, 396, 300])
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 2)
        v.addWidget(split, 1)
        bar, transport = container(QHBoxLayout, margin=10, gap=8)
        self.play_btn = button("播放", self.player.toggle, "accent")
        self.play_btn.setMinimumWidth(72)
        transport.addWidget(button("上一帧", lambda: self.player.step(-1)))
        transport.addWidget(self.play_btn)
        transport.addWidget(button("下一帧", lambda: self.player.step(1)))
        self.speed = QComboBox()
        self.speed.addItems(["1.0×", "0.5×"])
        self.speed.currentIndexChanged.connect(self.set_rate)
        transport.addWidget(self.speed)
        self.guide = QComboBox()
        self.guide.addItems(["原音", "节拍器", "键音校对"])
        self.guide.setToolTip("叠加拍点或识别到的地面键起音，仅用于试听。")
        self.guide.currentIndexChanged.connect(self.set_guide)
        transport.addWidget(self.guide)
        self.time = label("00:00.000", "time")
        transport.addWidget(self.time)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.player.seek)
        transport.addWidget(self.timeline, 1)
        self.duration = label("00:00.000", "time")
        transport.addWidget(self.duration)
        v.addWidget(bar)
        return page

    def sidebar(self):
        panel, l = container(margin=11)
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(380)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        l.addWidget(scroll)
        w, v = container(role="", margin=6, gap=10)
        scroll.setWidget(w)

        def section(name):
            v.addWidget(label(name, "group"))
            form = QFormLayout()
            form.setContentsMargins(0, 0, 2, 0)
            form.setVerticalSpacing(6)
            form.setHorizontalSpacing(10)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            v.addLayout(form)
            return form

        self.summary = label("")
        self.summary.setWordWrap(True)
        form = section("曲目信息")
        self.title = QLineEdit()
        self.artist = QLineEdit()
        self.diff = combo({"": "待确认", **{s: s for s in ugc.DIFFICULTY}})
        self.level = QLineEdit()
        self.level.setPlaceholderText("例如 12+")
        self.constant = QLineEdit()
        self.constant.setPlaceholderText("定数可留空")
        self.constant.setToolTip("只有在已知真实谱面定数时才填写。空值不写 @CONST。")
        self.attribute = QLineEdit()
        self.attribute.setPlaceholderText("WE 属性")
        self.attribute.setMaxLength(1)
        form.addRow("曲名", self.title)
        form.addRow("艺术家", self.artist)
        form.addRow("难度", self.diff)
        both = QHBoxLayout()
        both.addWidget(self.level)
        both.addWidget(self.constant)
        both.addWidget(self.attribute)
        form.addRow("等级", both)
        self.diff.currentIndexChanged.connect(self.grade)
        v.addWidget(self.summary)
        form = section("节拍与对齐")
        self.bpm = numeric(10, 1000, 3, 0.5)
        self.beat = numeric(0, 600, 4, 0.01)
        self.lag = numeric(-2000, 2000, 2, 1)
        self.lag.setToolTip("视觉过线时刻减去对应音频拍点的时间差。正值表示画面更晚。")
        form.addRow("BPM", self.bpm)
        self.local_tempo = QCheckBox("采用检测到的局部 BPM")
        self.local_tempo.hide()
        self.local_tempo.toggled.connect(self.tempo_change)
        form.addRow(self.local_tempo)
        form.addRow("首拍 / 秒", self.beat)
        form.addRow("偏移 / ms", self.lag)
        self.align_info = label("")
        self.align_info.setWordWrap(True)
        v.addWidget(self.align_info)
        for box in (self.bpm, self.beat, self.lag):
            box.valueChanged.connect(self.timing_change)
        self.title.textEdited.connect(self.mark_dirty)
        self.artist.textEdited.connect(self.mark_dirty)
        self.level.textEdited.connect(self.mark_dirty)
        self.constant.textEdited.connect(self.mark_dirty)
        self.attribute.textEdited.connect(self.mark_dirty)
        form = section("标记校对")
        self.at = numeric(0, 600, 4, 0.001)
        self.kind = combo(KINDS)
        self.air = combo(
            {
                "": "无",
                "UC": "上",
                "UL": "左上",
                "UR": "右上",
                "DC": "下",
                "DL": "左下",
                "DR": "右下",
                "H": "AIR-HOLD",
                "S": "AIR-SLIDE",
            }
        )
        self.lane = numeric(-16, 31)
        self.lane.setValue(0)
        self.lane.setToolTip("普通轨道为 0 到 15 列。使用外侧区域时，UGC 会自动启用 EXFIELD。")
        self.width_box = numeric(1, 16)
        self.lane.valueChanged.connect(lambda x: self.width_box.setMaximum(min(16, 32 - x)))
        form.addRow("时间 / 秒", self.at)
        form.addRow("键型", self.kind)
        form.addRow("左列", self.lane)
        form.addRow("宽度", self.width_box)
        form.addRow("AIR", self.air)
        self.height_node = QComboBox()
        self.height_value = numeric(1, 65.75, 2, 0.05)
        self.height_value.setToolTip("显示高度 5 为常规 AIR，高度 1 贴地。以 0.05 为单位写入 UGC。")
        self.height_node.currentIndexChanged.connect(self.select_height)
        form.addRow("高度节点", self.height_node)
        form.addRow("AIR 高度", self.height_value)
        self.origin_button = button("", self.goto_origin)
        form.addRow(self.origin_button)
        self.origin_button.hide()

        def toggle_height():
            for w in (self.height_node, self.height_value):
                form.setRowVisible(w, self.air.currentData() == "S")

        self.air.currentIndexChanged.connect(toggle_height)
        toggle_height()
        actions = QGridLayout()
        self.apply_btn = button("应用修改", self.apply, "accent")
        actions.addWidget(self.apply_btn, 0, 0)
        actions.addWidget(
            button("此处加键", lambda: self.add(self.player.position, self.lane.value())), 0, 1
        )
        actions.addWidget(button("撤销", self.undo), 1, 0)
        actions.addWidget(button("删除标记", self.remove, "danger"), 1, 1)
        v.addLayout(actions)
        v.addWidget(button("重新检查连接", self.refresh))
        note = label("草稿使用恒定 BPM 和 4/4 拍。装饰线、独立变速和扩展列需要额外校对。")
        note.setWordWrap(True)
        v.addWidget(note)
        v.addStretch()
        return panel

    def grade(self):
        we = self.diff.currentData() == "WORLD'S END"
        self.attribute.setVisible(we)
        self.constant.setVisible(not we)
        self.level.setPlaceholderText("星数 1–5" if we else "例如 12+")
        self.mark_dirty()

    def mark_dirty(self, *_):
        if self.project:
            self.dirty = True
            self.state.setText("未导出修改")

    def tempo_change(self, enabled):
        if self.project:
            self.project.timing.use_tempo = enabled
            self.track.update()
            self.mark_dirty()

    def timing_change(self, *_):
        if self.project:
            timing = self.project.timing
            # The numeric widgets display fewer decimals than the measured
            # clock. Never round an unrelated field when changing one value.
            source = self.sender()
            if source is self.bpm:
                if timing.tempo:
                    self.local_tempo.setChecked(False)
                    end = timing.tempo[-1][0]
                    timing.tempo = (*timing.tempo[:-1], (end, self.bpm.value()))
                timing.bpm = self.bpm.value()
            elif source is self.lag:
                timing.lag = self.lag.value() / 1000
            elif source is self.beat:
                timing.downbeat = self.beat.value()
            self.track.update()
            self.mark_dirty()

    def set_rate(self, i):
        was = self.player.timer.isActive()
        self.player.pause()
        self.player.speed = 1.0 if i == 0 else 0.5
        if was:
            self.player.play()

    def set_guide(self, mode):
        was = self.player.timer.isActive()
        self.player.pause()
        self.player.guide = mode
        if was:
            self.player.play()

    def move_time(self, seconds):
        self.time.setText(stamp(seconds))
        self.timeline.time = self.track.time = seconds
        self.timeline.update()
        self.track.update()
        if self.project and self.project.markers and not self.player.timer.isActive():
            markers = self.project.markers
            selected = self.track.selected
            if selected < 0 or abs(markers[selected].time - seconds) > 0.025:
                i = bisect_left(markers, seconds, key=lambda m: m.time)
                if i == len(markers) or (i and seconds - markers[i - 1].time < markers[i].time - seconds):
                    i -= 1
                self.select(i, False)

    def confirm_discard(self):
        return (
            not self.dirty
            or QMessageBox.question(
                self,
                "放弃修改",
                "修改尚未导出，要放弃这些修改吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.job:
            e.acceptProposedAction()

    def dropEvent(self, e):
        path = e.mimeData().urls()[0].toLocalFile()
        if path:
            self.open(Path(path))

    def browse(self):
        if self.job:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "打开录屏或工程", "", "视频或工程 (*.mp4 *.mkv *.mov *.webm *.avi analysis.json)"
        )
        if path:
            self.open(Path(path))

    def open(self, path):
        if self.job or not self.confirm_discard():
            return

        def run(progress):
            project = analyze(path, progress)
            # An all-MISS capture is the confirmation-video workflow. Apply
            # the visual preset only on import, never on a saved project.
            counts = project.counts
            if (
                project.directory is None
                and counts.get("miss", 0) > 0
                and not counts.get("jc", 0)
                and not counts.get("attack", 0)
            ):
                project.sync_arrows = project.arrow_clock is not None
                project.narrow_rails = True
            progress(0.96, "检查长条和空中轨迹")
            return project, review(project)

        self.start_job(run, self.loaded, "打开 " + Path(path).name, True)

    def start_job(self, fn, callback, title, cancellable):
        self.player.pause()
        self.stack.setCurrentIndex(1)
        self.open_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.cancel_btn.setVisible(cancellable)
        self.cancel_btn.setEnabled(True)
        self.update_progress(0, title)
        self.job = Job(fn, self)
        self.job.progress.connect(self.update_progress)
        self.job.done.connect(callback)
        self.job.failed.connect(self.failure)
        self.job.finished.connect(self.finish_job)
        self.job.start()

    def update_progress(self, f, msg):
        self.progress.setValue(int(100 * f))
        self.stage.setText(msg[:36])
        self.percentage.setText(f"{f:.0%}")

    def finish_job(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.stack.setCurrentIndex(2 if self.project else 0)
        self.open_btn.setEnabled(True)
        self.save_btn.setEnabled(self.project is not None)

    def failure(self, msg):
        if msg:
            QMessageBox.warning(self, "无法完成操作", msg)

    def cancel(self):
        if self.job:
            self.job.requestInterruption()
            self.cancel_btn.setEnabled(False)

    def loaded(self, result):
        project, items = result
        self.project = None
        self.undo_stack.clear()
        md = project.metadata
        self.filename.setText(project.file.name[:55])
        self.filename.setToolTip(str(project.file))
        self.title.setText(md["title"])
        self.artist.setText(md["artist"])
        choose(self.diff, md["difficulty"])
        self.grade()
        self.level.setText(md["level"])
        self.constant.setText(str(md.get("chart_constant") or ""))
        self.attribute.setText(md.get("we_attribute", ""))
        self.bpm.setValue(project.timing.bpm)
        self.local_tempo.setVisible(bool(project.timing.tempo))
        self.local_tempo.setChecked(project.timing.use_tempo)
        self.local_tempo.setToolTip(
            "，".join(f"第 {tick} tick 起 {bpm:g} BPM" for tick, bpm in project.timing.tempo)
        )
        self.beat.setValue(project.timing.downbeat)
        self.lag.setValue(project.timing.lag * 1000)
        self.at.setMaximum(project.source.duration)
        self.traces_enabled.setText(f"装饰线 ({len(project.traces)})")
        self.traces_enabled.setEnabled(bool(project.traces))
        self.traces_enabled.setChecked(bool(project.traces) and project.include_traces)
        self.crush_enabled.setText(f"AIR-CRUSH ({project.crush_count})")
        self.crush_enabled.setEnabled(bool(project.crush_count))
        self.crush_enabled.setChecked(bool(project.crush_count) and project.include_crush)
        self.arrow_sync.setEnabled(project.arrow_clock is not None)
        self.arrow_sync.setChecked(project.arrow_clock is not None and project.sync_arrows)
        self.narrow.setChecked(project.narrow_rails)
        self.project = project
        ms = project.counts.get("miss", "—")
        jc = project.counts.get("jc", 0)
        self.summary.setText(
            f"速度 {md['speed'] or '—'}    镜像 {md['mirror']}    {project.source.fps:.2f} fps\n末段 HUD    MISS {ms}    JC {jc}"
        )
        self.align_info.setText(
            f"小节线吻合率 {project.timing.fit_ratio:.0%}    {project.timing.bar_support} 个锚点"
        )
        self.state.setText("待复核草稿")
        self.track.selected = -1
        self.track.project = project
        if project.views and project.views.wide:
            if self.layer.count() == 5:
                self.layer.addItems(["48 列地面校对", "48 列空中校对"])
        else:
            if self.layer.currentIndex() >= 5:
                self.layer.setCurrentIndex(1 if self.track.airborne else 4)
            while self.layer.count() > 5:
                self.layer.removeItem(5)
        self.timeline.set_source(project)
        self.duration.setText(stamp(project.source.duration))
        self.fill_table()
        self.show_review(items)
        self.player.load(project)
        self.tabs.setCurrentIndex(0)
        if project.markers:
            self.select(0, False)
        self.dirty = False

    def export_options(self):
        if self.project is not None:
            self.project.include_traces = self.traces_enabled.isChecked()
            self.project.include_crush = self.crush_enabled.isChecked()
            self.project.sync_arrows = self.arrow_sync.isChecked()
            self.project.narrow_rails = self.narrow.isChecked()
            self.track.update()
            self.dirty = True

    def fill_table(self):
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(self.project.markers))
        for i, m in enumerate(self.project.markers):
            for j, value in enumerate(
                [stamp(m.time), KINDS[m.kind], m.lane, m.width, m.air or "—", f"{m.confidence:.0%}"]
            ):
                cell = QTableWidgetItem(str(value))
                if j >= 2:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, cell)
        self.table.setUpdatesEnabled(True)
        self.table.blockSignals(False)
        self.tabs.setTabText(0, f"标记  {len(self.project.markers)}")

    def show_review(self, result):
        issues, events = result
        self.track.set_paths(events)
        if self.track.selected >= 0:
            self.update_connections(self.track.selected)
        self.show_issues(issues)

    def show_issues(self, items):
        self.issues.blockSignals(True)
        self.issues.clear()
        self.issue_times = [i["time"] for i in items]
        for item in items:
            self.issues.addItem(stamp(item["time"]) + "     " + item["reason"])
        self.issues.blockSignals(False)
        self.tabs.setTabText(1, f"待复核  {len(items)}")
        self.timeline.flags = self.issue_times
        self.timeline.update()

    def jump_issue(self, index):
        if not self.project or index < 0:
            return
        pos = self.issue_times[index]
        if self.project.markers:
            i = min(
                range(len(self.project.markers)), key=lambda j: abs(self.project.markers[j].time - pos)
            )
            self.select(i, False)
        self.player.pause()
        self.player.seek(pos)

    def table_change(self, i, *_):
        if i >= 0:
            self.select(i)

    def select(self, i, seek=True):
        if not self.project or not 0 <= i < len(self.project.markers):
            return
        m = self.project.markers[i]
        if not self.track.wide and (m.lane < 0 or m.lane + m.width > 16):
            mode = {4: 5, 1: 6}.get(self.layer.currentIndex(), 3)
            self.layer.setCurrentIndex(mode if mode < self.layer.count() else 3)
        self.track.selected = i
        self.track.update()
        self.table.blockSignals(True)
        self.table.selectRow(i)
        self.table.blockSignals(False)
        self.at.setValue(m.time)
        self.lane.setValue(m.lane)
        self.width_box.setValue(m.width)
        choose(self.kind, m.kind)
        choose(self.air, m.air)
        self.update_connections(i)
        if seek:
            self.player.pause()
            self.player.seek(m.time)

    def update_connections(self, index):
        m = self.project.markers[index]
        owners = self.track.owners.get(index, [])
        self.origin_button.setVisible(m.kind in ("s_step", "s_end"))
        self.origin_button.setEnabled(bool(owners))
        if len(owners) > 1:
            self.origin_button.setText(f"定位起点  ·  {len(owners)} 个可选")
            self.origin_button.setToolTip("多条 SLIDE 共用这个节点。点击选择要检查的起点。")
        elif owners:
            start = self.project.markers[owners[0]]
            self.origin_button.setText(f"定位起点  {stamp(start.time)}  ·  左列 {start.lane}")
            self.origin_button.setToolTip("同一位置有多条轨迹时，可重复点选轨道上的节点切换。")
        else:
            self.origin_button.setText("尚未连接到 SLIDE")
            self.origin_button.setToolTip("")
        flight = self.track.flights.get(index, {})
        if flight.get("air") == "S":
            choose(self.air, "S")
        self.height_node.blockSignals(True)
        self.height_node.clear()
        start = m.air_height if m.air_height is not None else 80
        self.height_node.addItem("起点", ("start", flight.get("air_height", start)))
        for node in flight.get("air_path", []):
            if node.get("render_only"):
                continue
            tag = "控制" if node["control"] else "判定"
            self.height_node.addItem(
                f"{tag}  {stamp(node['video_time'])}", (node["node"], node["height"])
            )
        self.height_node.blockSignals(False)
        self.select_height()

    def select_height(self):
        if self.height_node.currentIndex() >= 0 and self.track.selected >= 0:
            key, z = self.height_node.currentData()
            m = self.project.markers[self.track.selected]
            self.height_value.setValue(1 + m.height_edits.get(key, z) / 20)

    def goto_origin(self):
        owners = self.track.owners.get(self.track.selected)
        if not owners:
            return
        if len(owners) == 1:
            self.select(owners[0])
            return
        menu = QMenu(self)
        for i, index in enumerate(owners, 1):
            m = self.project.markers[index]
            menu.addAction(f"起点 {i}　{stamp(m.time)}　左列 {m.lane}　宽 {m.width}").setData(index)
        menu.triggered.connect(lambda choice: self.select(choice.data()))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.origin_button.mapToGlobal(self.origin_button.rect().bottomLeft()))

    def checkpoint(self):
        self.undo_stack.append((self.project.markers.copy(), self.track.selected))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def edited(self, i):
        self.fill_table()
        self.track.set_paths([])
        self.show_issues([])
        self.tabs.setTabText(1, "需重新检查")
        self.tabs.setCurrentIndex(0)
        self.track.selected = -1
        self.track.update()
        if self.project.markers:
            self.select(min(i, len(self.project.markers) - 1))
        self.mark_dirty()

    def put(self, m, index=None):
        self.checkpoint()
        markers = self.project.markers
        if index is not None:
            markers.pop(index)
        markers.append(m)
        markers.sort(key=lambda v: (v.time, v.lane))
        self.edited(next(i for i, item in enumerate(markers) if item is m))

    def add(self, time, lane):
        if self.project and 0 <= time <= self.project.source.duration:
            limit = 32 if lane >= 16 else 16
            self.put(Marker(time, lane, min(2, limit - lane), "tap", 1.0))

    def apply(self):
        if self.track.selected >= 0:
            original = self.project.markers[self.track.selected]
            same = self.kind.currentData() == original.kind
            time = self.at.value()
            if abs(time - original.time) < 0.00005:
                time = original.time
            unchanged = same and (time, self.lane.value(), self.width_box.value()) == (
                original.time,
                original.lane,
                original.width,
            )
            tag = self.air.currentData()
            edits = original.height_edits.copy() if unchanged and tag == "S" else {}
            if tag == "S" and self.height_node.currentIndex() >= 0:
                key, prior = self.height_node.currentData()
                value = round(20 * (self.height_value.value() - 1))
                if (key == "start" or unchanged) and (value != prior or key in edits):
                    edits[key] = value
            if unchanged and tag == "S" and edits != original.height_edits:
                index = self.track.selected
                if (
                    original.air == "S"
                    or self.track.flights.get(index, {}).get("air") == "S"
                ):
                    # Editing a height must preserve the detected cap and
                    # the ordering of any coincident ground markers.
                    self.checkpoint()
                    self.project.markers[index] = replace(original, height_edits=edits)
                    self.edited(index)
                    return
            self.put(
                replace(
                    original,
                    time=time,
                    lane=self.lane.value(),
                    width=self.width_box.value(),
                    kind=self.kind.currentData(),
                    confidence=1.0,
                    air=tag,
                    air_confidence=1.0,
                    branch_confidence=original.branch_confidence if same else 0.0,
                    inferred_duration=original.inferred_duration
                    and same
                    and abs(original.time - time) < 0.0005,
                    stream=original.stream if same else 0,
                    straight_fan=original.straight_fan if same else False,
                    recovered_controls=original.recovered_controls
                    if unchanged
                    else None,
                    air_curve=original.air_curve
                    if unchanged and tag == original.air and tag in ("S", "H")
                    else (),
                    air_height=original.air_height if tag in ("S", "H") else None,
                    stem_confidence=original.stem_confidence if tag == "S" else 0.0,
                    height_edits=edits,
                ),
                self.track.selected,
            )

    def remove(self):
        i = self.track.selected
        if i >= 0:
            self.checkpoint()
            self.project.markers.pop(i)
            self.edited(i)

    def undo(self):
        if not self.job and self.undo_stack:
            self.project.markers, i = self.undo_stack.pop()
            self.edited(max(0, i))

    def sync(self):
        md = dict(self.project.metadata)
        md.update(
            title=self.title.text().strip(),
            artist=self.artist.text().strip(),
            difficulty=self.diff.currentData(),
            level=self.level.text().strip(),
            we_attribute=self.attribute.text().strip(),
            chart_constant=None,
        )
        value = self.constant.text().strip()
        if value and md["difficulty"] != "WORLD'S END":
            try:
                constant = float(value)
                if not 0 < constant < 100:
                    raise ValueError
                md["chart_constant"] = round(constant, 2)
            except ValueError:
                QMessageBox.warning(self, "检查定数", "谱面定数请填正数，例如 12.6。未知时请留空。")
                return False
        if md["difficulty"] == "WORLD'S END" and md["level"] not in ("1", "2", "3", "4", "5"):
            QMessageBox.warning(self, "检查星数", "WORLD'S END 的星数需为 1 到 5。")
            return False
        self.project.metadata = md
        return True

    def refresh(self):
        if self.job or not self.project:
            return
        if not self.sync():
            return
        self.start_job(lambda _: review(self.project), self.show_review, "重新检查连接", False)

    def save(self):
        if self.job or not self.project:
            return
        self.player.pause()
        folder = QFileDialog.getExistingDirectory(
            self, "选择保存位置，将新建一个谱面目录", str(self.project.file.parent)
        )
        if not folder:
            return
        if not self.sync():
            return
        p = self.project
        dest = new_directory(folder, p.file)

        def work(progress):
            progress(0.18, "连接轨迹并写出 UGC")
            report = p.export(dest, shutil.which("PenguinTools.CLI.exe"))
            progress(0.99, "完成")
            return dest, report

        self.start_job(work, self.saved, "导出草稿", False)

    def saved(self, res):
        out, report = res
        self.dirty = False
        self.state.setText("已导出草稿")
        self.show_review((report["issues"], report["events"]))
        msg = QMessageBox(self)
        msg.setWindowTitle("导出完成")
        msg.setText(f"已写出 {len(report['events'])} 个地面对象。仍有 {len(report['issues'])} 处待复核。")
        msg.setInformativeText(str(out))
        show = msg.addButton("打开文件夹", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("关闭", QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() == show:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

    def keyPressEvent(self, e):
        if (
            self.project
            and not self.job
            and not isinstance(self.focusWidget(), (QLineEdit, QDoubleSpinBox, QSpinBox))
        ):
            if e.key() == Qt.Key.Key_Space:
                self.player.toggle()
                return
            if e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                self.player.step(-1 if e.key() == Qt.Key.Key_Left else 1)
                return
        super().keyPressEvent(e)

    def closeEvent(self, e):
        if self.job:
            self.cancel()
            e.ignore()
            return
        if not self.confirm_discard():
            e.ignore()
            return
        self.player.close()
        e.accept()


def launch(video=None):
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Hephaestus")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyle("Fusion")
    app.setStyleSheet(THEME)
    win = Studio()
    win.show()
    if video:
        QTimer.singleShot(0, lambda: win.open(video))
    return app.exec()
