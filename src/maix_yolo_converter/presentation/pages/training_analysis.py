from __future__ import annotations

from pathlib import Path

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from ...training_analysis import TrainingRunSnapshot, snapshot_training_run
from ...workspace_manager import WorkspaceManager


class MetricChart(QChartView):
    def __init__(self, title: str, keys: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.keys = keys
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setMinimumHeight(260)

    def update_snapshot(self, snapshot: TrainingRunSnapshot, smooth: bool = False) -> None:
        chart = QChart()
        chart.setTitle(self.title)
        metrics = snapshot.metrics
        if not metrics or not metrics.epochs:
            self.setChart(chart)
            return
        axis_x = QValueAxis(); axis_x.setTitleText("epoch")
        axis_y = QValueAxis()
        chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
        values_seen: list[float] = []
        for key, label in self.keys:
            values = metrics.series.get(key, [])
            if not values:
                continue
            series = QLineSeries(); series.setName(label)
            plotted = values
            if smooth and len(values) >= 3:
                plotted = [sum(values[max(0, index - 2):index + 1]) / len(values[max(0, index - 2):index + 1]) for index in range(len(values))]
            for epoch, value in zip(metrics.epochs, plotted):
                if value == value and abs(value) != float("inf"):
                    series.append(epoch, value); values_seen.append(value)
            chart.addSeries(series); series.attachAxis(axis_x); series.attachAxis(axis_y)
        if metrics.epochs:
            axis_x.setRange(min(metrics.epochs), max(metrics.epochs) or 1)
        if values_seen:
            low, high = min(values_seen), max(values_seen)
            pad = max((high - low) * .08, .01)
            axis_y.setRange(low - pad, high + pad)
        chart.legend().setVisible(True)
        self.setChart(chart)


class TrainingAnalysisPage(QWidget):
    installDependenciesRequested = Signal()
    continueTrainingRequested = Signal(object)
    bestModelAvailable = Signal(str, str, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(10)
        self.dependency_banner = QFrame(); self.dependency_banner.setObjectName("DependencyBanner")
        dependency_layout = QHBoxLayout(self.dependency_banner)
        self.dependency_text = QLabel("正在检查增强分析依赖…"); self.dependency_text.setWordWrap(True)
        self.install_button = QPushButton("一键安装分析依赖"); self.install_button.clicked.connect(self.installDependenciesRequested)
        dependency_layout.addWidget(self.dependency_text, 1); dependency_layout.addWidget(self.install_button)
        self.dependency_banner.hide(); layout.addWidget(self.dependency_banner)

        self.tabs = QTabWidget(); self.tabs.setObjectName("AnalysisTabs")
        self.tabs.addTab(self._build_monitor_tab(), "实时监控")
        self.tabs.addTab(self._build_result_tab(), "成果分析")
        self.tabs.addTab(self._build_gallery_tab(), "训练图片")
        self.tabs.addTab(self._build_history_tab(), "运行历史")
        layout.addWidget(self.tabs)
        self._run_dir: Path | None = None
        self._workspace_root: Path | None = None
        self._yolo_type = "yolov8"
        self._last_snapshot: TrainingRunSnapshot | None = None
        self.timer = QTimer(self); self.timer.setInterval(1500); self.timer.timeout.connect(self.refresh)

    def _build_monitor_tab(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        controls = QHBoxLayout(); controls.addStretch(1)
        self.smooth_check = QCheckBox("平滑曲线")
        self.smooth_check.setToolTip("使用最近 3 个 epoch 的移动平均，仅改变显示，不修改原始数据。")
        self.smooth_check.toggled.connect(self._redraw_charts)
        controls.addWidget(self.smooth_check); layout.addLayout(controls)
        metrics = QGridLayout()
        self.metric_labels: dict[str, QLabel] = {}
        for index, (key, title) in enumerate([("epoch", "当前 epoch"), ("time", "训练耗时"), ("precision", "Precision"), ("recall", "Recall"), ("map50", "mAP50"), ("map5095", "mAP50-95")]):
            card = QFrame(); card.setObjectName("MetricCard"); card_layout = QVBoxLayout(card)
            name = QLabel(title); name.setObjectName("MetricName")
            value = QLabel("-"); value.setObjectName("MetricValue")
            card_layout.addWidget(name); card_layout.addWidget(value)
            metrics.addWidget(card, 0, index); self.metric_labels[key] = value
        layout.addLayout(metrics)
        charts = QHBoxLayout()
        self.loss_chart = MetricChart("训练 / 验证 Loss", [("train_box_loss", "train box"), ("val_box_loss", "val box"), ("train_cls_loss", "train cls"), ("val_cls_loss", "val cls"), ("train_dfl_loss", "train dfl"), ("val_dfl_loss", "val dfl")])
        self.metrics_chart = MetricChart("检测指标", [("precision", "Precision"), ("recall", "Recall"), ("map50", "mAP50"), ("map5095", "mAP50-95")])
        charts.addWidget(self.loss_chart); charts.addWidget(self.metrics_chart); layout.addLayout(charts)
        return page

    def _build_result_tab(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        self.analysis_summary = QLabel("训练完成或选择历史运行后显示分析结果。")
        self.analysis_summary.setObjectName("AnalysisSummary"); self.analysis_summary.setWordWrap(True)
        layout.addWidget(self.analysis_summary)
        self.epoch_recommendation = QLabel(""); self.epoch_recommendation.setObjectName("WorkspacePreview"); self.epoch_recommendation.setWordWrap(True)
        self.continue_button = QPushButton("从 best.pt 继续训练"); self.continue_button.setEnabled(False)
        self.continue_button.clicked.connect(lambda: self.continueTrainingRequested.emit(self._run_dir) if self._run_dir else None)
        action_row = QHBoxLayout(); action_row.addWidget(self.epoch_recommendation, 1); action_row.addWidget(self.continue_button)
        layout.addLayout(action_row)
        self.findings_layout = QVBoxLayout(); layout.addLayout(self.findings_layout); layout.addStretch(1)
        return page

    def _build_gallery_tab(self) -> QWidget:
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget(); self.gallery_layout = QGridLayout(host); self.gallery_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(host); return scroll

    def _build_history_tab(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        self.history_table = QTableWidget(0, 7)
        self.history_table.setHorizontalHeaderLabels(["运行", "最佳 epoch", "Precision", "Recall", "mAP50", "mAP50-95", "风险"])
        self.history_table.horizontalHeader().setStretchLastSection(True)
        self.history_table.cellDoubleClicked.connect(self._open_history_row)
        layout.addWidget(self.history_table); return page

    def set_dependency_status(self, status: dict[str, bool]) -> None:
        missing = [name for name, available in status.items() if not available]
        self.dependency_banner.setVisible(bool(missing))
        self.install_button.setEnabled(bool(missing))
        self.dependency_text.setText("缺少增强分析依赖：" + ", ".join(missing) + "。基础 CSV 分析仍可用，可一键安装完整绘图依赖。" if missing else "分析依赖已就绪")

    def set_installing(self, installing: bool) -> None:
        self.install_button.setEnabled(not installing)
        if installing: self.dependency_text.setText("正在当前 Python 环境安装 numpy、matplotlib、Pillow，详情见任务日志…")

    def watch_run(self, run_dir: Path, workspace_root: Path | None, yolo_type: str) -> None:
        self._run_dir, self._workspace_root, self._yolo_type = run_dir, workspace_root, yolo_type
        self.refresh(); self.timer.start()

    def finish_run(self, run_dir: Path, workspace_root: Path | None, yolo_type: str) -> None:
        self.timer.stop(); self._run_dir, self._workspace_root, self._yolo_type = run_dir, workspace_root, yolo_type
        self.refresh(); self.tabs.setCurrentIndex(1)
        best = run_dir / "weights" / "best.pt"
        self.bestModelAvailable.emit(str(best) if best.is_file() else "", yolo_type, run_dir)

    def refresh(self) -> None:
        if not self._run_dir: return
        try: snapshot = snapshot_training_run(self._run_dir)
        except (OSError, ValueError): return
        self._apply_snapshot(snapshot); self._refresh_history()

    def _apply_snapshot(self, snapshot: TrainingRunSnapshot) -> None:
        self._last_snapshot = snapshot
        metrics = snapshot.metrics
        self.metric_labels["epoch"].setText(str(metrics.epoch_count if metrics else 0))
        times = metrics.series.get("time", []) if metrics else []
        clean_times = [value for value in times if value == value]
        self.metric_labels["time"].setText(f"{clean_times[-1] / 60:.1f} min" if clean_times else "-")
        for key in ("precision", "recall", "map50", "map5095"):
            values = metrics.series.get(key, []) if metrics else []
            clean = [value for value in values if value == value]
            self.metric_labels[key].setText(f"{clean[-1]:.3f}" if clean else "-")
        self.loss_chart.update_snapshot(snapshot, self.smooth_check.isChecked()); self.metrics_chart.update_snapshot(snapshot, self.smooth_check.isChecked())
        self._clear_layout(self.findings_layout)
        if snapshot.analysis:
            summary = snapshot.analysis.summary
            self.analysis_summary.setText(f"最佳 epoch：{summary.best_epoch or '-'}    最佳 mAP50-95：{summary.best_map5095 if summary.best_map5095 is not None else '-'}\n{snapshot.analysis.disclaimer}")
            for finding in snapshot.analysis.findings:
                card = QFrame(); card.setObjectName("FindingCard"); card.setProperty("severity", finding.severity)
                card_layout = QVBoxLayout(card)
                title = QLabel(finding.title); title.setObjectName("FindingTitle")
                detail = QLabel(f"证据：{finding.evidence}\n影响：{finding.impact}\n建议：{finding.suggestion}    置信度：{finding.confidence}")
                detail.setWordWrap(True); detail.setObjectName("FindingDetail")
                card_layout.addWidget(title); card_layout.addWidget(detail); self.findings_layout.addWidget(card)
        recommendation = snapshot.recommendation
        if recommendation:
            self.epoch_recommendation.setText(
                f"轮数建议：{recommendation.minimum}–{recommendation.maximum}，推荐 {recommendation.recommended}；"
                f"早停 patience={recommendation.patience}。依据：{recommendation.rationale}"
            )
        self.continue_button.setEnabled(bool((snapshot.run_dir / "weights" / "best.pt").is_file() and metrics and metrics.epoch_count))
        self._clear_layout(self.gallery_layout)
        if not snapshot.images:
            self.gallery_layout.addWidget(QLabel("暂无训练图片，训练框架生成图片后会自动显示。"), 0, 0)
        for index, path in enumerate(snapshot.images):
            card = QFrame(); card.setObjectName("GalleryCard"); card_layout = QVBoxLayout(card)
            image = QLabel(); image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pixmap = QPixmap(str(path)); image.setPixmap(pixmap.scaled(360, 230, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            caption = QLabel(path.name); caption.setAlignment(Qt.AlignmentFlag.AlignCenter); caption.setToolTip(str(path))
            card_layout.addWidget(image); card_layout.addWidget(caption); self.gallery_layout.addWidget(card, index // 2, index % 2)

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()

    def _redraw_charts(self) -> None:
        if self._last_snapshot:
            self.loss_chart.update_snapshot(self._last_snapshot, self.smooth_check.isChecked())
            self.metrics_chart.update_snapshot(self._last_snapshot, self.smooth_check.isChecked())

    def _refresh_history(self) -> None:
        if not self._workspace_root: return
        runs = WorkspaceManager().training_runs(self._workspace_root, self._yolo_type)  # type: ignore[arg-type]
        self.history_table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            try: snapshot = snapshot_training_run(run)
            except (OSError, ValueError): snapshot = None
            summary = snapshot.analysis.summary if snapshot and snapshot.analysis else None
            risk = ", ".join(f.title for f in snapshot.analysis.findings if f.severity in {"high", "medium"}) if snapshot and snapshot.analysis else "-"
            values = [run.name, summary.best_epoch if summary else "-", summary.final_precision if summary else "-", summary.final_recall if summary else "-", summary.final_map50 if summary else "-", summary.final_map5095 if summary else "-", risk or "正常"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(f"{value:.3f}" if isinstance(value, float) else str(value)); item.setData(Qt.ItemDataRole.UserRole, str(run)); self.history_table.setItem(row, column, item)

    def _open_history_row(self, row: int, _column: int) -> None:
        item = self.history_table.item(row, 0)
        if item: self.finish_run(Path(item.data(Qt.ItemDataRole.UserRole)), self._workspace_root, self._yolo_type)
