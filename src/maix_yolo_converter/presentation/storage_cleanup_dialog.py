from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from ..storage_cleanup import CleanupPlan, CleanupProgress, CleanupResult


def format_bytes(value: int) -> str:
    size = float(max(0, value))
    unit = "B"
    for candidate in ("KB", "MB", "GB", "TB"):
        if size < 1024:
            break
        size /= 1024
        unit = candidate
    return f"{size:.2f} {unit}"


class StorageCleanupDialog(QDialog):
    startRequested = Signal(list)
    cancelRequested = Signal()
    openReportRequested = Signal(str)
    openDataRootRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("清理项目缓存")
        self.setMinimumSize(680, 520)
        self.resize(760, 620)
        self.plan: CleanupPlan | None = None
        self.running = False
        self.checkboxes: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        title = QLabel("项目缓存与暂存清理")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        self.summary = QLabel("正在后台扫描可安全清理的内容...")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        notice = QLabel("不会删除模型、有效数据集、训练权重、历史记录或转换产物。")
        notice.setObjectName("HintText")
        notice.setWordWrap(True)
        layout.addWidget(notice)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.items_widget = QWidget()
        self.items_layout = QVBoxLayout(self.items_widget)
        self.items_layout.addStretch(1)
        self.scroll.setWidget(self.items_widget)
        layout.addWidget(self.scroll, 1)

        self.progress_label = QLabel("扫描中...")
        self.progress_label.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress)

        actions = QHBoxLayout()
        self.open_report_btn = QPushButton("打开清理报告")
        self.open_report_btn.setVisible(False)
        self.open_report_btn.clicked.connect(lambda: self.openReportRequested.emit(self.open_report_btn.property("reportPath") or ""))
        self.open_root_btn = QPushButton("打开数据目录")
        self.open_root_btn.setVisible(False)
        self.open_root_btn.clicked.connect(self.openDataRootRequested.emit)
        actions.addWidget(self.open_report_btn)
        actions.addWidget(self.open_root_btn)
        actions.addStretch(1)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self._cancel_or_close)
        self.start_btn = QPushButton("开始安全清理")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._start)
        actions.addWidget(self.cancel_btn)
        actions.addWidget(self.start_btn)
        layout.addLayout(actions)

    def set_plan(self, plan: CleanupPlan) -> None:
        self.plan = plan
        self.cancel_btn.setEnabled(True)
        while self.items_layout.count():
            child = self.items_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.checkboxes.clear()
        for item in plan.items:
            card = QFrame()
            card.setObjectName("SubtleCard")
            card_layout = QVBoxLayout(card)
            checkbox = QCheckBox(f"{item.title}    预计释放 {format_bytes(item.reclaimable_bytes)}")
            checkbox.setChecked(item.default_selected)
            checkbox.stateChanged.connect(self._refresh_selection)
            details = QLabel(f"{item.file_count} 个文件。{item.description}")
            details.setObjectName("HintText")
            details.setWordWrap(True)
            card_layout.addWidget(checkbox)
            card_layout.addWidget(details)
            self.items_layout.addWidget(card)
            self.checkboxes[item.item_id] = checkbox
        self.items_layout.addStretch(1)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress_label.setText("扫描完成，请确认清理项目。")
        self._refresh_selection()

    def _selected_ids(self) -> list[str]:
        return [item_id for item_id, checkbox in self.checkboxes.items() if checkbox.isChecked()]

    def _refresh_selection(self) -> None:
        if self.plan is None:
            return
        selected = set(self._selected_ids())
        amount = sum(item.reclaimable_bytes for item in self.plan.items if item.item_id in selected)
        self.summary.setText(f"已选择 {len(selected)} 项，预计释放约 {format_bytes(amount)}。实际释放量以磁盘统计为准。")
        self.start_btn.setEnabled(bool(selected) and not self.running)

    def _start(self) -> None:
        selected = self._selected_ids()
        if selected:
            self.set_running(True)
            self.startRequested.emit(selected)

    def set_running(self, running: bool) -> None:
        self.running = running
        for checkbox in self.checkboxes.values():
            checkbox.setEnabled(not running)
        self.start_btn.setEnabled(False if running else bool(self._selected_ids()))
        self.cancel_btn.setText("取消清理" if running else "关闭")
        if running:
            self.progress.setRange(0, 0)
            self.progress_label.setText("正在清理，请勿启动训练、转换或模型下载任务...")

    def set_progress(self, value: CleanupProgress) -> None:
        self.progress.setRange(0, max(1, value.total_items))
        self.progress.setValue(min(value.processed_items, max(1, value.total_items)))
        name = Path(value.current_path).name if value.current_path else ""
        self.progress_label.setText(
            f"{value.current_item}\n当前：{name or value.current_path}\n已释放：{format_bytes(value.released_bytes)}"
        )

    def set_result(self, result: CleanupResult) -> None:
        self.running = False
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        state = "已取消" if result.cancelled else "清理完成"
        failures = f"，{len(result.failures)} 项失败" if result.failures else ""
        self.summary.setText(f"{state}：实际释放 {format_bytes(result.released_bytes)}{failures}。")
        self.progress_label.setText("清理报告已保存。")
        self.start_btn.setVisible(False)
        self.cancel_btn.setText("关闭")
        self.cancel_btn.setEnabled(True)
        self.open_report_btn.setProperty("reportPath", result.report_path)
        self.open_report_btn.setVisible(True)
        self.open_root_btn.setVisible(True)

    def set_error(self, message: str) -> None:
        self.running = False
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.summary.setText(f"清理失败：{message}")
        self.progress_label.setText("未完成的安全项目不会被继续删除。")
        self.cancel_btn.setText("关闭")
        self.cancel_btn.setEnabled(True)

    def _cancel_or_close(self) -> None:
        if self.running or self.plan is None:
            self.cancelRequested.emit()
            self.cancel_btn.setEnabled(False)
            self.progress_label.setText("正在等待当前原子操作安全结束...")
        else:
            self.accept()

    def reject(self) -> None:
        if self.running or self.plan is None:
            self._cancel_or_close()
            return
        super().reject()
