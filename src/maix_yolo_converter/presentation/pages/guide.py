from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from ...guides import GUIDE_CONTENT_VERSION, GuideProgress, GuideRegistry, GuideSpec


class GuidePage(QWidget):
    guideRequested = Signal(str)
    navigateRequested = Signal(str, str)

    def __init__(self, registry: GuideRegistry, progress_values: dict[str, dict], parent=None) -> None:
        super().__init__(parent)
        self.registry = registry
        self.progress_values = progress_values
        self.current: GuideSpec | None = None
        self.setObjectName("WorkspacePage")
        root = QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        title = QLabel("使用指南"); title.setObjectName("PageTitle")
        subtitle = QLabel("按任务或错误现象搜索。教程只导航和高亮，不会执行任何任务。")
        subtitle.setObjectName("PageSubtitle"); subtitle.setWordWrap(True)
        self.search_edit = QLineEdit(); self.search_edit.setObjectName("GuideSearchInput")
        self.search_edit.setPlaceholderText("搜索：异常帧、OOM、续训、找不到 best.pt、合并训练集…")
        self.search_edit.textChanged.connect(self._refresh_list)
        root.addWidget(title); root.addWidget(subtitle); root.addWidget(self.search_edit)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget(); self.list.setObjectName("GuideList"); self.list.setMinimumWidth(220)
        self.list.currentItemChanged.connect(self._selection_changed)
        splitter.addWidget(self.list)
        detail_scroll = QScrollArea(); detail_scroll.setWidgetResizable(True); detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        detail = QWidget(); detail_layout = QVBoxLayout(detail); detail_layout.setContentsMargins(18, 4, 8, 8); detail_layout.setSpacing(12)
        self.category = QLabel(""); self.category.setObjectName("HomeEyebrow")
        self.guide_title = QLabel("选择一个教程"); self.guide_title.setObjectName("PageTitle"); self.guide_title.setWordWrap(True)
        self.summary = QLabel("从左侧选择教程查看步骤。"); self.summary.setObjectName("PageSubtitle"); self.summary.setWordWrap(True)
        self.flow = QFrame(); self.flow.setObjectName("HomeStatusCard"); self.flow_layout = QGridLayout(self.flow)
        self.steps_host = QWidget(); self.steps_layout = QVBoxLayout(self.steps_host); self.steps_layout.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        self.start_button = QPushButton("开始带我操作"); self.start_button.setObjectName("PrimaryButton"); self.start_button.clicked.connect(self._start)
        self.go_button = QPushButton("带我去当前步骤"); self.go_button.clicked.connect(self._go_current)
        actions.addWidget(self.start_button); actions.addWidget(self.go_button); actions.addStretch(1)
        detail_layout.addWidget(self.category); detail_layout.addWidget(self.guide_title); detail_layout.addWidget(self.summary)
        detail_layout.addWidget(self.flow); detail_layout.addWidget(self.steps_host); detail_layout.addLayout(actions); detail_layout.addStretch(1)
        detail_scroll.setWidget(detail); splitter.addWidget(detail_scroll); splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)
        self._refresh_list("")

    def _progress(self, guide_id: str) -> GuideProgress:
        return GuideProgress.from_dict(guide_id, self.progress_values.get(guide_id))

    @staticmethod
    def _status_text(progress: GuideProgress) -> str:
        if progress.completed and progress.content_version < GUIDE_CONTENT_VERSION:
            return "有更新"
        return {"completed": "已完成", "skipped": "已跳过", "in_progress": "进行中", "not_started": "未开始"}[progress.status]

    def _refresh_list(self, query: str) -> None:
        current_id = self.current.guide_id if self.current else ""
        self.list.clear()
        for guide in self.registry.search(query):
            progress = self._progress(guide.guide_id)
            item = QListWidgetItem(f"{guide.title}\n{guide.category} · {self._status_text(progress)}")
            item.setData(Qt.ItemDataRole.UserRole, guide.guide_id); item.setToolTip(guide.summary)
            self.list.addItem(item)
            if guide.guide_id == current_id:
                self.list.setCurrentItem(item)
        if self.list.count() and self.list.currentRow() < 0:
            self.list.setCurrentRow(0)

    def _selection_changed(self, current, _previous) -> None:
        if current is None:
            return
        self.current = self.registry.get(str(current.data(Qt.ItemDataRole.UserRole)))
        self._render_current()

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()
            elif item.layout(): GuidePage._clear_layout(item.layout())

    def _render_current(self) -> None:
        if self.current is None:
            return
        progress = self._progress(self.current.guide_id)
        self.category.setText(f"{self.current.category} · {self._status_text(progress)}")
        self.guide_title.setText(self.current.title); self.summary.setText(self.current.summary)
        self._clear_layout(self.flow_layout)
        for index, text in enumerate(self.current.flow):
            value = QLabel(f"{index + 1}. {text}"); value.setObjectName("HomeMetricValue"); value.setWordWrap(True)
            self.flow_layout.addWidget(value, index // 3, index % 3)
        self.flow.setVisible(bool(self.current.flow))
        self._clear_layout(self.steps_layout)
        for index, step in enumerate(self.current.steps):
            card = QFrame(); card.setObjectName("Card"); layout = QVBoxLayout(card)
            heading = QLabel(f"{index + 1}. {step.title}"); heading.setObjectName("CardTitle")
            body = QLabel(step.body); body.setObjectName("HintText"); body.setWordWrap(True)
            layout.addWidget(heading); layout.addWidget(body)
            if step.note:
                note = QLabel(step.note); note.setObjectName("RecommendationWarning"); note.setWordWrap(True); layout.addWidget(note)
            self.steps_layout.addWidget(card)
        self.start_button.setText("重新学习" if progress.completed else ("继续教程" if progress.status == "in_progress" else "开始带我操作"))
        self.go_button.setEnabled(bool(self.current.steps))

    def _start(self) -> None:
        if self.current:
            self.guideRequested.emit(self.current.guide_id)

    def _go_current(self) -> None:
        if self.current and self.current.steps:
            progress = self._progress(self.current.guide_id)
            step = self.current.steps[min(progress.step_index, len(self.current.steps) - 1)]
            self.navigateRequested.emit(step.page_id, step.anchor)

    def update_progress(self, _guide_id: str, progress: GuideProgress) -> None:
        self.progress_values[progress.guide_id] = progress.to_dict()
        self._refresh_list(self.search_edit.text())

    def show_guide(self, guide_id: str) -> None:
        self.search_edit.clear()
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == guide_id:
                self.list.setCurrentRow(row); return
