from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QTimer, Signal, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget


def icon(name: str) -> QIcon:
    resource = files("maix_yolo_converter.presentation.assets.icons").joinpath(f"{name}.svg")
    return QIcon(str(resource))


def refresh_style(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


class NextActionBanner(QFrame):
    actionRequested = Signal()
    learnMoreRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("NextActionBanner")
        self._guide_id = ""
        self._compact = False
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(14, 12, 14, 12)
        self._layout.setHorizontalSpacing(12)
        self._layout.setVerticalSpacing(8)
        self._text_layout = QVBoxLayout(); self._text_layout.setSpacing(3)
        self.title_label = QLabel("下一步")
        self.title_label.setObjectName("NextActionTitle")
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("NextActionDetail")
        self.detail_label.setWordWrap(True)
        self._text_layout.addWidget(self.title_label); self._text_layout.addWidget(self.detail_label)
        self.learn_button = QPushButton("为什么")
        self.learn_button.setObjectName("QuietButton")
        self.learn_button.clicked.connect(lambda: self.learnMoreRequested.emit(self._guide_id))
        self.action_button = QPushButton("继续")
        self.action_button.setObjectName("PrimaryButton")
        self.action_button.clicked.connect(self.actionRequested)
        self._reflow(False)

    def set_action(self, title: str, detail: str, action_text: str, guide_id: str = "", enabled: bool = True) -> None:
        self.title_label.setText(title)
        self.detail_label.setText(detail)
        self.action_button.setText(action_text)
        self.action_button.setEnabled(enabled)
        self._guide_id = guide_id
        self.learn_button.setVisible(bool(guide_id))

    def apply_viewport_width(self, width: int) -> None:
        self._reflow(width < 760)

    def _reflow(self, compact: bool) -> None:
        if compact == self._compact and self._layout.indexOf(self.action_button) >= 0:
            return
        self._compact = compact
        self._layout.removeItem(self._text_layout)
        self._layout.removeWidget(self.learn_button)
        self._layout.removeWidget(self.action_button)
        if compact:
            self._layout.addLayout(self._text_layout, 0, 0, 1, 2)
            self._layout.addWidget(self.learn_button, 1, 0)
            self._layout.addWidget(self.action_button, 1, 1)
            self._layout.setColumnStretch(0, 1)
            self._layout.setColumnStretch(1, 1)
            self._layout.setContentsMargins(12, 10, 12, 10)
        else:
            self._layout.addLayout(self._text_layout, 0, 0)
            self._layout.addWidget(self.learn_button, 0, 1)
            self._layout.addWidget(self.action_button, 0, 2)
            self._layout.setColumnStretch(0, 1)
            self._layout.setColumnStretch(1, 0)
            self._layout.setContentsMargins(14, 12, 14, 12)
        self.setProperty("compactDensity", compact)
        refresh_style(self)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.apply_viewport_width(event.size().width())


class WrappedLabelController(QObject):
    """Keeps wrapped labels tall enough after text, style, and width changes."""

    _AUTO_WRAP_OBJECTS = {
        "PageSubtitle",
        "CardSubtitle",
        "HintText",
        "HelpLine",
        "WorkspacePreview",
        "AnalysisSummary",
        "FindingDetail",
        "RecommendationWarning",
        "HomeMetricValue",
        "ModuleDescription",
        "EmptyStateDescription",
        "ContextPageDescription",
    }
    _LABEL_EVENTS = {
        QEvent.Type.Resize,
        QEvent.Type.Show,
        QEvent.Type.FontChange,
        QEvent.Type.StyleChange,
        QEvent.Type.ContentsRectChange,
        QEvent.Type.LayoutRequest,
    }

    def __init__(self, root: QWidget) -> None:
        super().__init__(root)
        self.root = root
        self._labels: set[QLabel] = set()
        self._refresh_pending = False
        self._watch_tree(root)

    def _watch_tree(self, widget: QWidget) -> None:
        widget.installEventFilter(self)
        if isinstance(widget, QLabel):
            if widget.objectName() in self._AUTO_WRAP_OBJECTS and not widget.wordWrap():
                widget.setWordWrap(True)
            if widget.wordWrap():
                self._configure_label(widget)
        for child in widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
            self._watch_tree(child)

    def _configure_label(self, label: QLabel) -> None:
        if label in self._labels:
            return
        self._labels.add(label)
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        label.destroyed.connect(lambda _=None, item=label: self._labels.discard(item))
        self._schedule_refresh()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.ChildAdded:
            child = event.child()
            if isinstance(child, QWidget):
                QTimer.singleShot(0, lambda item=child: self._watch_tree(item))
        if isinstance(watched, QLabel):
            if watched.wordWrap() and watched not in self._labels:
                self._configure_label(watched)
            if watched in self._labels and event.type() in self._LABEL_EVENTS:
                self._schedule_refresh()
        elif event.type() == QEvent.Type.LayoutRequest:
            self._schedule_refresh()
        return super().eventFilter(watched, event)

    def _schedule_refresh(self) -> None:
        if self._refresh_pending:
            return
        self._refresh_pending = True
        QTimer.singleShot(0, self.refresh_all)

    def refresh_all(self) -> None:
        self._refresh_pending = False
        for label in tuple(self._labels):
            try:
                width = label.width()
                if width <= 0:
                    continue
                required = label.heightForWidth(width)
                if required < 0:
                    required = label.sizeHint().height()
                required = max(label.fontMetrics().height(), required)
                if label.minimumHeight() != required:
                    label.setMinimumHeight(required)
                    label.updateGeometry()
            except RuntimeError:
                self._labels.discard(label)


class DropLineEdit(QLineEdit):
    fileDropped = Signal(str)

    def __init__(self, suffixes: tuple[str, ...], *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.suffixes = suffixes
        self.setAcceptDrops(True)
        self.setPlaceholderText("拖入 .onnx / .pt，或点击右侧按钮选择")
        self.setAccessibleName("模型文件")

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            path = Path(event.mimeData().urls()[0].toLocalFile())
            if path.suffix.lower() in self.suffixes:
                self.setProperty("dragActive", True)
                refresh_style(self)
                event.acceptProposedAction()
                return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.setProperty("dragActive", False)
        refresh_style(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        path = event.mimeData().urls()[0].toLocalFile()
        self.setProperty("dragActive", False)
        refresh_style(self)
        self.setText(path)
        self.fileDropped.emit(path)
        event.acceptProposedAction()


class ModuleCard(QFrame):
    activated = Signal(object)

    def __init__(self, title: str, description: str, icon_name: str, payload: object, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.payload = payload
        self.setObjectName("ModuleCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(16, 16, 16, 16)
        self._layout.setSpacing(14)

        self._glyph = QLabel()
        self._glyph.setObjectName("ModuleIcon")
        self._glyph.setPixmap(icon(icon_name).pixmap(28, 28))
        self._glyph.setFixedSize(48, 48)
        self._glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self._glyph)

        text = QVBoxLayout()
        text.setSpacing(4)
        heading = QLabel(title)
        heading.setObjectName("ModuleTitle")
        detail = QLabel(description)
        detail.setObjectName("ModuleDescription")
        detail.setWordWrap(True)
        text.addWidget(heading)
        text.addWidget(detail)
        self._layout.addLayout(text, 1)

        arrow = QLabel("›")
        arrow.setObjectName("ModuleArrow")
        self._layout.addWidget(arrow)
        self.setAccessibleName(f"打开{title}")

    def apply_density(self, compact: bool) -> None:
        margins = (12, 12, 12, 12) if compact else (16, 16, 16, 16)
        self._layout.setContentsMargins(*margins)
        self._layout.setSpacing(10 if compact else 14)
        side = 44 if compact else 48
        self._glyph.setFixedSize(side, side)
        self.setProperty("compactDensity", compact)
        refresh_style(self)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self.payload)
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.activated.emit(self.payload)
            event.accept()
            return
        super().keyPressEvent(event)


class CollapsibleContextPanel(QFrame):
    toggled = Signal(bool)

    def __init__(self, content: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ContextPanelShell")
        self._content = content
        self._expanded = True
        self._manual_choice: bool | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.toggle_button = QPushButton("收起")
        self.toggle_button.setObjectName("ContextToggle")
        self.toggle_button.setAccessibleName("展开或收起上下文面板")
        self.toggle_button.clicked.connect(self._toggle_by_user)
        layout.addWidget(self.toggle_button)
        layout.addWidget(content, 1)
        self.set_expanded(True)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def _toggle_by_user(self) -> None:
        self._manual_choice = not self._expanded
        self.set_expanded(self._manual_choice)

    def apply_window_width(self, width: int) -> None:
        if self._manual_choice is None:
            self.set_expanded(width >= 1440)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self._content.setVisible(expanded)
        self.toggle_button.setText("收起" if expanded else "状态")
        self.setFixedWidth(352 if expanded else 52)
        self.toggled.emit(expanded)


class EmptyState(QFrame):
    def __init__(self, title: str, description: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("EmptyState")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        title_label = QLabel(title)
        title_label.setObjectName("EmptyStateTitle")
        description_label = QLabel(description)
        description_label.setObjectName("EmptyStateDescription")
        description_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(description_label)
