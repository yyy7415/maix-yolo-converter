from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..guides import GUIDE_CONTENT_VERSION, GuideProgress, GuideRegistry, GuideSpec


class CoachMarkOverlay(QWidget):
    previousRequested = Signal()
    nextRequested = Signal()
    pauseRequested = Signal()
    skipRequested = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("CoachMarkOverlay")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._target: QWidget | None = None
        self._target_rect = QRect()
        self._watched_widgets: list[QWidget] = []
        self._watched_scroll_areas: list[QAbstractScrollArea] = []
        self._geometry_pending = False

        self.card = QFrame(self)
        self.card.setObjectName("CoachMarkCard")
        self.card.setMaximumWidth(460)
        self.card_layout = QVBoxLayout(self.card)
        self.card_layout.setContentsMargins(20, 18, 20, 18)
        self.card_layout.setSpacing(10)
        self.content_scroll = QScrollArea()
        self.content_scroll.setObjectName("CoachContentScroll")
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content_widget = QWidget()
        self.content_widget.setObjectName("CoachContent")
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(10)
        self.counter = QLabel(""); self.counter.setObjectName("CoachCounter")
        self.title = QLabel(""); self.title.setObjectName("CoachTitle"); self.title.setWordWrap(True)
        self.body = QLabel(""); self.body.setObjectName("CoachBody"); self.body.setWordWrap(True)
        self.note = QLabel(""); self.note.setObjectName("CoachNote"); self.note.setWordWrap(True)
        self.content_layout.addWidget(self.counter)
        self.content_layout.addWidget(self.title)
        self.content_layout.addWidget(self.body)
        self.content_layout.addWidget(self.note)
        self.content_scroll.setWidget(self.content_widget)
        self.card_layout.addWidget(self.content_scroll)
        self.buttons = QHBoxLayout()
        self.pause_button = QPushButton("暂停"); self.pause_button.clicked.connect(self.pauseRequested)
        self.skip_button = QPushButton("跳过教程"); self.skip_button.clicked.connect(self.skipRequested)
        self.previous_button = QPushButton("上一步"); self.previous_button.clicked.connect(self.previousRequested)
        self.next_button = QPushButton("下一步"); self.next_button.setObjectName("PrimaryButton"); self.next_button.clicked.connect(self.nextRequested)
        self.buttons.addWidget(self.pause_button); self.buttons.addWidget(self.skip_button); self.buttons.addStretch(1)
        self.buttons.addWidget(self.previous_button); self.buttons.addWidget(self.next_button)
        self.card_layout.addLayout(self.buttons)
        self.hide()

    def show_step(self, target: QWidget | None, guide: GuideSpec, index: int) -> None:
        step = guide.steps[index]
        self._watch_target(target)
        self.counter.setText(f"{guide.title}  ·  {index + 1}/{len(guide.steps)}")
        self.title.setText(step.title)
        self.body.setText(step.body)
        self.note.setText(step.note)
        self.note.setVisible(bool(step.note))
        self.previous_button.setEnabled(index > 0)
        self.next_button.setText("完成教程" if index == len(guide.steps) - 1 else "下一步")
        self.setGeometry(self.parentWidget().rect())
        self.raise_(); self.show(); self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._schedule_geometry()

    def _watch_target(self, target: QWidget | None) -> None:
        self._clear_target_watch()
        self._target = target
        if target is None:
            return
        target.installEventFilter(self)
        self._watched_widgets.append(target)
        parent = target.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                viewport = parent.viewport()
                viewport.installEventFilter(self)
                self._watched_widgets.append(viewport)
                parent.horizontalScrollBar().valueChanged.connect(self._schedule_geometry)
                parent.verticalScrollBar().valueChanged.connect(self._schedule_geometry)
                self._watched_scroll_areas.append(parent)
            parent = parent.parentWidget()

    def _clear_target_watch(self) -> None:
        for widget in self._watched_widgets:
            try:
                widget.removeEventFilter(self)
            except RuntimeError:
                pass
        for area in self._watched_scroll_areas:
            try:
                area.horizontalScrollBar().valueChanged.disconnect(self._schedule_geometry)
                area.verticalScrollBar().valueChanged.disconnect(self._schedule_geometry)
            except (RuntimeError, TypeError):
                pass
        self._watched_widgets.clear()
        self._watched_scroll_areas.clear()

    def _schedule_geometry(self, *_args) -> None:
        if self._geometry_pending:
            return
        self._geometry_pending = True
        QTimer.singleShot(0, self._update_geometry)

    def _visible_target_rect(self) -> QRect:
        if self._target is None or not self._target.isVisible():
            return QRect()
        top_left = self.mapFromGlobal(self._target.mapToGlobal(self._target.rect().topLeft()))
        target_rect = QRect(top_left, self._target.size()).adjusted(-6, -6, 6, 6)
        visible_bounds = self.rect()
        parent = self._target.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                viewport = parent.viewport()
                viewport_top_left = self.mapFromGlobal(viewport.mapToGlobal(viewport.rect().topLeft()))
                visible_bounds = visible_bounds.intersected(QRect(viewport_top_left, viewport.size()))
            parent = parent.parentWidget()
        return target_rect.intersected(visible_bounds)

    def _update_geometry(self) -> None:
        self._geometry_pending = False
        margin = 12
        self._target_rect = self._visible_target_rect()
        width = min(460, max(320, self.width() - 2 * margin))
        max_height = max(180, self.height() - 2 * margin)
        self.card.resize(width, max_height)
        content_width = max(220, width - 2 * self.card_layout.contentsMargins().left())
        self.content_widget.setFixedWidth(content_width)
        self.content_widget.adjustSize()
        chrome_height = (
            self.card_layout.contentsMargins().top() + self.card_layout.contentsMargins().bottom()
            + self.buttons.sizeHint().height() + self.card_layout.spacing()
        )
        content_height = min(self.content_widget.sizeHint().height(), max(96, max_height - chrome_height))
        self.content_scroll.setFixedHeight(content_height)
        card_height = min(max_height, chrome_height + content_height)
        self.card.resize(width, card_height)

        bounds = self.rect().adjusted(margin, margin, -margin, -margin)
        gap = 18
        if self._target_rect.isValid():
            candidates = (
                QRect(self._target_rect.left(), self._target_rect.bottom() + gap, width, card_height),
                QRect(self._target_rect.left(), self._target_rect.top() - card_height - gap, width, card_height),
                QRect(self._target_rect.right() + gap, self._target_rect.top(), width, card_height),
                QRect(self._target_rect.left() - width - gap, self._target_rect.top(), width, card_height),
            )
            chosen = next((candidate for candidate in candidates if bounds.contains(candidate)), None)
        else:
            chosen = None
        if chosen is None:
            x = (self.width() - width) // 2
            y = (self.height() - card_height) // 2
        else:
            x, y = chosen.x(), chosen.y()
        x = min(max(bounds.left(), x), max(bounds.left(), bounds.right() - width + 1))
        y = min(max(bounds.top(), y), max(bounds.top(), bounds.bottom() - card_height + 1))
        self.card.move(x, y)
        self.update()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched in self._watched_widgets and event.type() in {
            QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide,
            QEvent.Type.LayoutRequest,
        }:
            self._schedule_geometry()
        return super().eventFilter(watched, event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath(); path.setFillRule(Qt.FillRule.OddEvenFill); path.addRect(self.rect())
        if self._target_rect.isValid():
            path.addRoundedRect(self._target_rect, 8, 8)
        painter.fillPath(path, QColor(3, 8, 15, 205))
        if self._target_rect.isValid():
            painter.setPen(QPen(QColor("#2dd4bf"), 3)); painter.drawRoundedRect(self._target_rect, 8, 8)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event); self._schedule_geometry()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._clear_target_watch()
        super().hideEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in {Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            self.nextRequested.emit(); return
        if event.key() == Qt.Key.Key_Left:
            self.previousRequested.emit(); return
        if event.key() == Qt.Key.Key_Escape:
            self.pauseRequested.emit(); return
        super().keyPressEvent(event)


class GuidanceController(QObject):
    progressChanged = Signal(str, object)
    guideFinished = Signal(str, str)

    def __init__(
        self, root: QWidget, registry: GuideRegistry,
        progress_values: dict[str, dict], save_progress: Callable[[GuideProgress], None],
        navigate: Callable[[str], None], resolve_anchor: Callable[[str, str], QWidget | None],
    ) -> None:
        super().__init__(root)
        self.root = root
        self.registry = registry
        self.progress_values = progress_values
        self.save_progress_callback = save_progress
        self.navigate = navigate
        self.resolve_anchor = resolve_anchor
        self.overlay = CoachMarkOverlay(root)
        self.overlay.previousRequested.connect(self.previous)
        self.overlay.nextRequested.connect(self.next)
        self.overlay.pauseRequested.connect(self.pause)
        self.overlay.skipRequested.connect(self.skip)
        root.installEventFilter(self)
        self.current_guide: GuideSpec | None = None
        self.current_index = 0

    def progress(self, guide_id: str) -> GuideProgress:
        return GuideProgress.from_dict(guide_id, self.progress_values.get(guide_id))

    def start(self, guide_id: str, restart: bool = False) -> None:
        guide = self.registry.get(guide_id)
        progress = self.progress(guide_id)
        if restart or progress.completed or progress.content_version != GUIDE_CONTENT_VERSION:
            index = 0
        else:
            index = min(progress.step_index, max(0, len(guide.steps) - 1))
        self.current_guide = guide; self.current_index = index
        self._persist("in_progress")
        self._show_current()

    def _show_current(self) -> None:
        if self.current_guide is None:
            return
        step = self.current_guide.steps[self.current_index]
        self.overlay.hide()
        self.navigate(step.page_id)
        QTimer.singleShot(30, self._show_after_navigation)

    def _show_after_navigation(self) -> None:
        if self.current_guide is None:
            return
        step = self.current_guide.steps[self.current_index]
        target = self.resolve_anchor(step.page_id, step.anchor)
        if target is not None:
            parent = target.parentWidget()
            while parent is not None:
                if isinstance(parent, QScrollArea):
                    parent.ensureWidgetVisible(target, 30, 30); break
                parent = parent.parentWidget()
        guide = self.current_guide
        index = self.current_index

        def show_target() -> None:
            if self.current_guide is guide and self.current_index == index:
                self.overlay.show_step(target, guide, index)

        QTimer.singleShot(0, show_target)

    def previous(self) -> None:
        if self.current_guide is None or self.current_index <= 0:
            return
        self.current_index -= 1; self._persist("in_progress"); self._show_current()

    def next(self) -> None:
        if self.current_guide is None:
            return
        if self.current_index >= len(self.current_guide.steps) - 1:
            self._finish("completed"); return
        self.current_index += 1; self._persist("in_progress"); self._show_current()

    def pause(self) -> None:
        if self.current_guide is None:
            return
        self._persist("in_progress"); self.overlay.hide(); self.current_guide = None

    def skip(self) -> None:
        if self.current_guide is not None:
            self._finish("skipped")

    def _finish(self, status: str) -> None:
        guide_id = self.current_guide.guide_id if self.current_guide else ""
        self._persist(status)
        self.overlay.hide(); self.current_guide = None
        self.guideFinished.emit(guide_id, status)

    def _persist(self, status: str) -> None:
        if self.current_guide is None:
            return
        progress = GuideProgress(
            self.current_guide.guide_id, self.current_index, status, GUIDE_CONTENT_VERSION,
        )
        self.progress_values[progress.guide_id] = progress.to_dict()
        self.save_progress_callback(progress)
        self.progressChanged.emit(progress.guide_id, progress)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self.root and event.type() in {QEvent.Type.Resize, QEvent.Type.Show}:
            self.overlay.setGeometry(self.root.rect())
            if self.overlay.isVisible():
                QTimer.singleShot(0, self.overlay._update_geometry)
        return super().eventFilter(watched, event)
