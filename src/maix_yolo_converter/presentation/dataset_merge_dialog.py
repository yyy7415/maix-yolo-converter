from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout,
)

from ..dataset_merge import DatasetMergePlan, DatasetMergeProgress, DatasetMergeService
from ..history import HistoryRecord
from .storage_cleanup_dialog import format_bytes
from .workers import DatasetMergePlanWorker, DatasetMergeWorker


class DatasetMergeDialog(QDialog):
    appendImagesRequested = Signal(object)
    merged = Signal(object, object)

    def __init__(self, service: DatasetMergeService, base_record: HistoryRecord, parent=None) -> None:
        super().__init__(parent)
        self.service = service
        self.base_record = base_record
        self.plan: DatasetMergePlan | None = None
        self.thread: QThread | None = None
        self.worker: DatasetMergePlanWorker | DatasetMergeWorker | None = None
        self.auto_merge = False
        self.setWindowTitle("扩充已有数据集")
        self.setMinimumSize(720, 560)
        self.resize(800, 640)

        layout = QVBoxLayout(self)
        title = QLabel("扩充已有 YOLO 数据集"); title.setObjectName("SectionTitle")
        subtitle = QLabel("基础数据集保持只读。可以继续标注新图片，或直接合并另一个 data.yaml。")
        subtitle.setWordWrap(True); subtitle.setObjectName("HintText")
        layout.addWidget(title); layout.addWidget(subtitle)

        form = QFormLayout()
        self.base_edit = QLineEdit(base_record.data_yaml); self.base_edit.setReadOnly(True)
        addition_row = QHBoxLayout()
        self.addition_edit = QLineEdit(); self.addition_edit.setPlaceholderText("选择新增数据集的 data.yaml")
        browse = QPushButton("选择 data.yaml"); browse.clicked.connect(self._browse_addition)
        addition_row.addWidget(self.addition_edit, 1); addition_row.addWidget(browse)
        form.addRow("基础数据集", self.base_edit); form.addRow("新增数据集", addition_row)
        layout.addLayout(form)

        annotation_snapshot = Path(base_record.output_dir) / "annotation_project.json"
        self.append_btn = QPushButton("添加并标注新图片")
        self.append_btn.setEnabled(annotation_snapshot.is_file())
        self.append_btn.setToolTip(
            "从基础数据集项目快照创建工作副本" if annotation_snapshot.is_file()
            else "基础数据集缺少 annotation_project.json，只能合并另一个 YOLO 数据集"
        )
        self.append_btn.clicked.connect(lambda: self.appendImagesRequested.emit(self.base_record))
        self.scan_btn = QPushButton("扫描并预检合并")
        self.scan_btn.setObjectName("PrimaryButton"); self.scan_btn.clicked.connect(self._scan)
        route_actions = QHBoxLayout(); route_actions.addWidget(self.append_btn); route_actions.addWidget(self.scan_btn); route_actions.addStretch(1)
        layout.addLayout(route_actions)

        self.summary = QLabel("请选择新增 data.yaml 后执行预检。")
        self.summary.setWordWrap(True); self.summary.setObjectName("WorkspacePreview")
        layout.addWidget(self.summary)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        self.details.setPlaceholderText("类别映射、重复图片和冲突详情")
        layout.addWidget(self.details, 1)
        self.progress = QProgressBar(); self.progress.setVisible(False)
        self.progress_label = QLabel(""); self.progress_label.setWordWrap(True)
        layout.addWidget(self.progress); layout.addWidget(self.progress_label)

        actions = QHBoxLayout(); actions.addStretch(1)
        self.cancel_btn = QPushButton("关闭"); self.cancel_btn.clicked.connect(self._cancel_or_close)
        self.merge_btn = QPushButton("生成增量数据集"); self.merge_btn.setObjectName("PrimaryButton")
        self.merge_btn.setEnabled(False); self.merge_btn.clicked.connect(self._merge)
        actions.addWidget(self.cancel_btn); actions.addWidget(self.merge_btn); layout.addLayout(actions)

    def _browse_addition(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择新增数据集 data.yaml", "", "YAML (data.yaml *.yaml *.yml)")
        if path:
            self.addition_edit.setText(path); self.plan = None; self.merge_btn.setEnabled(False)

    def begin_with_addition(self, data_yaml: str | Path, auto_merge: bool = False) -> None:
        self.addition_edit.setText(str(data_yaml))
        self.auto_merge = auto_merge
        QTimer.singleShot(0, self._scan)

    def _set_running(self, running: bool, text: str = "") -> None:
        self.scan_btn.setEnabled(not running); self.append_btn.setEnabled(not running and self.append_btn.toolTip().startswith("从"))
        self.merge_btn.setEnabled(not running and self.plan is not None and not self.plan.has_blockers)
        self.addition_edit.setEnabled(not running)
        self.progress.setVisible(running)
        if running:
            self.progress.setRange(0, 0); self.cancel_btn.setText("取消"); self.progress_label.setText(text)
        else:
            self.cancel_btn.setText("关闭")

    def _start_worker(self, worker) -> None:
        self.thread = QThread(self); self.worker = worker; worker.moveToThread(self.thread)
        self.thread.started.connect(worker.run); worker.progress.connect(self._progress)
        worker.failed.connect(self._failed); worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_finished)
        self.thread.start()

    def _scan(self) -> None:
        addition = Path(self.addition_edit.text().strip())
        if not addition.is_file():
            QMessageBox.warning(self, "缺少新增数据集", "请选择有效的新增 data.yaml。")
            return
        self.plan = None; self._set_running(True, "正在扫描图片、标签和类别...")
        worker = DatasetMergePlanWorker(self.service, Path(self.base_record.data_yaml), addition)
        worker.finished.connect(self._plan_ready); worker.finished.connect(lambda _value: self.thread.quit() if self.thread else None)
        self._start_worker(worker)

    def _plan_ready(self, plan: DatasetMergePlan) -> None:
        self.plan = plan
        copy_text = format_bytes(plan.estimated_copy_bytes)
        self.summary.setText(
            f"基础 {len(plan.base.images)} 张 + 新增唯一图片 {len(plan.addition_train) + len(plan.addition_val)} 张，"
            f"跳过重复 {plan.duplicate_images} 张。\n"
            f"最终 train/val：{plan.final_train_images}/{plan.final_val_images}，类别 {len(plan.unified_names)} 个，"
            f"预计新增占用 {copy_text}。"
        )
        mapping = [
            f"{index}: {name} → {plan.addition_class_map[index]}: {plan.unified_names[plan.addition_class_map[index]]}"
            for index, name in enumerate(plan.addition.names)
        ]
        conflicts = [f"[阻止] {item.reason}\n  基础：{item.base_image}\n  新增：{item.addition_image}" for item in plan.conflicts]
        self.details.setPlainText("类别映射：\n" + "\n".join(mapping) + ("\n\n冲突：\n" + "\n".join(conflicts) if conflicts else "\n\n未发现阻断冲突。"))
        self._set_running(False)
        if self.auto_merge and not plan.has_blockers:
            self.auto_merge = False
            QTimer.singleShot(0, self._merge)

    def _merge(self) -> None:
        if self.plan is None or self.plan.has_blockers:
            return
        self._set_running(True, "正在生成版本化组合数据集...")
        worker = DatasetMergeWorker(self.service, self.plan, (self.base_record.record_id,))
        worker.finished.connect(self._merge_finished); worker.finished.connect(lambda _value: self.thread.quit() if self.thread else None)
        self._start_worker(worker)

    def _merge_finished(self, result) -> None:
        self.progress.setRange(0, 100); self.progress.setValue(100)
        self.progress_label.setText(f"合并完成：{result.output_dir}")
        self.merged.emit(result, self.base_record)
        self._set_running(False)

    def _progress(self, value: DatasetMergeProgress) -> None:
        self.progress.setVisible(True); self.progress.setRange(0, max(1, value.total)); self.progress.setValue(value.processed)
        self.progress_label.setText(f"{value.stage} {value.processed}/{value.total}  {value.current_file}")

    def _failed(self, message: str) -> None:
        self._set_running(False); self.summary.setText(f"预检或合并失败：{message}")
        QMessageBox.warning(self, "增量数据集失败", message)

    def _thread_finished(self) -> None:
        self.thread = None; self.worker = None

    def _cancel_or_close(self) -> None:
        if self.thread and self.thread.isRunning():
            if self.worker: self.worker.cancel()
            self.cancel_btn.setEnabled(False); self.progress_label.setText("正在安全取消...")
        else:
            self.accept()

    def reject(self) -> None:
        if self.thread and self.thread.isRunning():
            self._cancel_or_close(); return
        super().reject()
