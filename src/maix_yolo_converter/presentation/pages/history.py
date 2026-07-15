from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...history import HistoryRecord, HistoryRegistry
from ..widgets import NextActionBanner


TYPE_LABELS = {"dataset": "数据集", "training": "训练", "conversion": "转换"}


class HistoryPage(QWidget):
    datasetRequested = Signal(str)
    trainingRequested = Signal(object)
    conversionRequested = Signal(object)
    bestModelRequested = Signal(str, str)
    continueTrainingRequested = Signal(object)
    datasetExpansionRequested = Signal(object)
    guideRequested = Signal(str)

    def __init__(self, registry: HistoryRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.registry = registry
        self.records: list[HistoryRecord] = []
        layout = QVBoxLayout(self); layout.setContentsMargins(24, 20, 24, 20); layout.setSpacing(12)
        title = QLabel("历史记录"); title.setObjectName("PageTitle")
        subtitle = QLabel("关闭软件后仍可继续使用已导出的数据集、训练结果和转换产物。")
        subtitle.setObjectName("PageSubtitle")
        layout.addWidget(title); layout.addWidget(subtitle)
        self.next_action_banner = NextActionBanner()
        self.next_action_banner.set_action("选择要继续的成果", "数据集可训练或扩充，训练记录可续训或转换 best.pt。", "定位历史记录", "storage_history")
        self.next_action_banner.learnMoreRequested.connect(self.guideRequested)
        layout.addWidget(self.next_action_banner)
        tools = QHBoxLayout()
        self.filter_combo = QComboBox(); self.filter_combo.addItem("全部记录", "all")
        self.filter_combo.addItem("数据集", "dataset"); self.filter_combo.addItem("训练", "training"); self.filter_combo.addItem("转换", "conversion")
        self.filter_combo.currentIndexChanged.connect(self.refresh)
        refresh_btn = QPushButton("刷新"); refresh_btn.clicked.connect(self.refresh)
        import_btn = QPushButton("导入历史目录"); import_btn.clicked.connect(self._import_root)
        tools.addWidget(self.filter_combo); tools.addWidget(refresh_btn); tools.addWidget(import_btn); tools.addStretch(1)
        layout.addLayout(tools)
        self.table = QTableWidget(0, 5)
        self.table.setObjectName("history_table"); self.table.setProperty("guideAnchor", "history_table")
        self.table.setHorizontalHeaderLabels(["记录名称", "类型", "完成时间", "状态", "主要产物"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(self._reuse)
        self.next_action_banner.actionRequested.connect(self.table.setFocus)
        layout.addWidget(self.table, 1)
        actions = QGridLayout(); actions.setHorizontalSpacing(8); actions.setVerticalSpacing(8)
        reuse_btn = QPushButton("继续使用"); reuse_btn.setObjectName("PrimaryButton"); reuse_btn.clicked.connect(self._reuse)
        best_btn = QPushButton("best.pt 用于转换"); best_btn.clicked.connect(self._use_best)
        continue_btn = QPushButton("从 best.pt 继续训练"); continue_btn.setObjectName("history_continue_training"); continue_btn.setProperty("guideAnchor", "history_continue_training"); continue_btn.clicked.connect(self._continue_training)
        expand_btn = QPushButton("扩充数据集"); expand_btn.setObjectName("history_expand_dataset"); expand_btn.setProperty("guideAnchor", "history_expand_dataset"); expand_btn.clicked.connect(self._expand_dataset)
        rename_btn = QPushButton("重命名"); rename_btn.clicked.connect(self._rename)
        open_btn = QPushButton("打开目录"); open_btn.clicked.connect(self._open_folder)
        hide_btn = QPushButton("从列表隐藏"); hide_btn.clicked.connect(self._hide)
        buttons = (reuse_btn, expand_btn, continue_btn, best_btn, rename_btn, open_btn, hide_btn)
        for index, button in enumerate(buttons):
            actions.addWidget(button, index // 4, index % 4)
        actions.setColumnStretch(3, 1); layout.addLayout(actions)
        self.refresh()

    def refresh(self) -> None:
        selected_type = str(self.filter_combo.currentData() or "all")
        records = self.registry.scan()
        by_yaml = {str(Path(item.data_yaml).resolve()).casefold(): item for item in records if item.task_type == "dataset" and item.data_yaml}
        self.records = [item for item in records if selected_type == "all" or item.task_type == selected_type]
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            type_label = TYPE_LABELS.get(record.task_type, record.task_type)
            lineage = ""
            if record.task_type == "dataset" and record.dataset_mode.startswith("incremental"):
                type_label = "数据集（增量）"
                lineage = "基础数据集 → 增量版本"
            elif record.task_type == "training" and record.data_yaml:
                dataset = by_yaml.get(str(Path(record.data_yaml).resolve()).casefold())
                if dataset and dataset.dataset_mode.startswith("incremental"):
                    lineage = "基础数据集 → 增量版本 → 训练记录"
            values = [record.display_name, type_label, record.completed_at, "已完成", record.primary_artifact or record.output_dir]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value)); item.setToolTip(f"{lineage}\n{value}" if lineage else str(value))
                if column == 0: item.setData(Qt.ItemDataRole.UserRole, record.record_id)
                self.table.setItem(row, column, item)
        if self.records: self.table.selectRow(0)

    def _selected(self) -> HistoryRecord | None:
        row = self.table.currentRow()
        return self.records[row] if 0 <= row < len(self.records) else None

    def _reuse(self, *_args) -> None:
        record = self._selected()
        if not record: return
        if record.task_type == "dataset":
            if Path(record.data_yaml).is_file(): self.datasetRequested.emit(record.data_yaml)
            else: QMessageBox.warning(self, "文件不存在", f"data.yaml 已移动或删除：\n{record.data_yaml}")
        elif record.task_type == "training": self.trainingRequested.emit(record)
        else: self.conversionRequested.emit(record)

    def _use_best(self) -> None:
        record = self._selected()
        if record and record.best_pt and Path(record.best_pt).is_file(): self.bestModelRequested.emit(record.best_pt, record.yolo_type)
        else: QMessageBox.information(self, "没有可用权重", "所选记录没有可用的 best.pt。")

    def _continue_training(self) -> None:
        record = self._selected()
        if record and record.task_type == "training": self.continueTrainingRequested.emit(record)
        else: QMessageBox.information(self, "请选择训练记录", "只有已完成训练记录可以继续训练。")

    def _expand_dataset(self) -> None:
        record = self._selected()
        if record and record.task_type == "dataset" and Path(record.data_yaml).is_file():
            self.datasetExpansionRequested.emit(record)
        else:
            QMessageBox.information(self, "请选择数据集", "请选择一个 data.yaml 仍然存在的数据集记录。")

    def _rename(self) -> None:
        record = self._selected()
        if not record: return
        name, ok = QInputDialog.getText(self, "重命名记录", "记录名称", text=record.display_name)
        if ok and name.strip(): self.registry.rename(record.record_id, name); self.refresh()

    def _open_folder(self) -> None:
        record = self._selected()
        if record and Path(record.output_dir).is_dir(): os.startfile(record.output_dir)  # type: ignore[attr-defined]
        elif record: QMessageBox.warning(self, "目录不存在", record.output_dir)

    def _hide(self) -> None:
        record = self._selected()
        if record: self.registry.hide(record.record_id); self.refresh()

    def _import_root(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择历史成果所在目录")
        if path: self.registry.import_legacy(Path(path)); self.refresh()
