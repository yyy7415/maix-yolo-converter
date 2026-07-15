from __future__ import annotations

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from ..state import PAGE_BY_ID, PageId
from ..widgets import ModuleCard, NextActionBanner


class HomePage(QScrollArea):
    pageRequested = Signal(object)
    guideRequested = Signal(str)
    environmentSetupRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkspacePage")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content = QWidget()
        self._content.setObjectName("HomeScrollContent")
        self._content.setMinimumWidth(0)
        self._content.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._layout = QVBoxLayout(self._content)
        self._layout.setContentsMargins(24, 24, 24, 24)
        self._layout.setSpacing(18)
        layout = self._layout
        self.setWidget(self._content)
        self._compact_density = False
        self._task_columns = 0

        eyebrow = QLabel("WORKFLOW OVERVIEW")
        eyebrow.setObjectName("HomeEyebrow")
        title = QLabel("今天要处理什么？")
        title.setObjectName("HomeTitle")
        subtitle = QLabel("从任务入口开始，或按 Ctrl+K 搜索任意功能。")
        subtitle.setObjectName("HomeSubtitle")
        layout.addWidget(eyebrow)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        beginner_row = QHBoxLayout()
        self.beginner_button = QPushButton("新手开始")
        self.beginner_button.setObjectName("home_beginner_button")
        self.beginner_button.setProperty("guideAnchor", "home_beginner_button")
        self.beginner_button.clicked.connect(self.environmentSetupRequested)
        guide_button = QPushButton("浏览全部教程")
        guide_button.clicked.connect(lambda: self.pageRequested.emit(PageId.GUIDE))
        beginner_row.addWidget(self.beginner_button); beginner_row.addWidget(guide_button); beginner_row.addStretch(1)
        layout.addLayout(beginner_row)

        self._recommended_page = PageId.ANNOTATION
        self.next_action = NextActionBanner()
        self.next_action.set_action("从标注新数据开始", "没有历史成果时，先把原始图片变成可训练的 YOLO 数据集。", "打开数据集标注", "quick_start")
        self.next_action.actionRequested.connect(lambda: self.pageRequested.emit(self._recommended_page))
        self.next_action.learnMoreRequested.connect(self.guideRequested)
        layout.addWidget(self.next_action)

        status = QFrame()
        status.setObjectName("HomeStatusCard")
        self._status_layout = QGridLayout(status)
        self._status_layout.setContentsMargins(18, 16, 18, 16)
        self.model_value = self._status_item(self._status_layout, 0, "当前模型", "未选择")
        self.stage_value = self._status_item(self._status_layout, 1, "任务状态", "就绪")
        self.device_value = self._status_item(self._status_layout, 2, "目标设备", "未选择")
        layout.addWidget(status)

        environment = QFrame(); environment.setObjectName("HomeStatusCard")
        environment_layout = QHBoxLayout(environment); environment_layout.setContentsMargins(18, 14, 18, 14)
        environment_text = QVBoxLayout()
        environment_title = QLabel("设备与工具链"); environment_title.setObjectName("HomeMetricLabel")
        self.environment_value = QLabel("未检测"); self.environment_value.setObjectName("HomeMetricValue"); self.environment_value.setWordWrap(True)
        environment_text.addWidget(environment_title); environment_text.addWidget(self.environment_value)
        self.environment_button = QPushButton("环境准备")
        self.environment_button.setObjectName("home_environment_setup")
        self.environment_button.clicked.connect(self.environmentSetupRequested)
        environment_layout.addLayout(environment_text, 1); environment_layout.addWidget(self.environment_button)
        layout.addWidget(environment)

        recent = QFrame(); recent.setObjectName("HomeStatusCard")
        self._recent_layout = QVBoxLayout(recent); self._recent_layout.setContentsMargins(18, 14, 18, 14)
        recent_title = QLabel("最近完成"); recent_title.setObjectName("HomeMetricLabel")
        self.recent_value = QLabel("暂无历史记录")
        self.recent_value.setObjectName("HomeMetricValue"); self.recent_value.setWordWrap(True)
        self._recent_layout.addWidget(recent_title); self._recent_layout.addWidget(self.recent_value)
        layout.addWidget(recent)

        workflow = QFrame(); workflow.setObjectName("home_workflow"); workflow.setProperty("guideAnchor", "home_workflow")
        self._workflow_layout = QGridLayout(workflow); self._workflow_layout.setContentsMargins(14, 12, 14, 12)
        for index, text in enumerate(("1  标注与审核", "2  导出数据集", "3  训练 best.pt", "4  转换并部署")):
            value = QLabel(text); value.setObjectName("HomeMetricValue"); value.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._workflow_layout.addWidget(value, 0, index)
        layout.addWidget(workflow)

        task_host = QFrame(); task_host.setObjectName("home_task_grid"); task_host.setProperty("guideAnchor", "home_task_grid")
        self._task_host = task_host
        self._task_grid = QGridLayout(task_host)
        self._task_grid.setHorizontalSpacing(14)
        self._task_grid.setVerticalSpacing(14)
        self._task_cards: list[ModuleCard] = []
        tasks = (
            (PageId.CONVERT, "开始模型转换", "导入模型并完成设备部署流水线"),
            (PageId.NODES, "解析与节点", "检索 ONNX 节点并回填输出"),
            (PageId.ANNOTATION, "自动标注数据集", "识别目标、复核检测框并生成 YOLO 数据集"),
            (PageId.TRAINING, "训练模型", "配置数据集、参数并查看训练结果"),
            (PageId.SETTINGS, "环境与后端", "管理 Python、Docker 和命令模板"),
            (PageId.PREVIEW, "检查命令", "转换或训练前确认命令与安全状态"),
            (PageId.LOGS, "查看任务日志", "定位解析、训练和转换问题"),
        )
        for index, (page_id, card_title, description) in enumerate(tasks):
            descriptor = PAGE_BY_ID[page_id]
            card = ModuleCard(card_title, description, descriptor.icon, page_id)
            card.activated.connect(self.pageRequested)
            self._task_cards.append(card)
        layout.addWidget(task_host)
        layout.addStretch(1)
        self.apply_viewport_size(self.viewport().width(), self.viewport().height())

    def apply_viewport_size(self, width: int, height: int) -> None:
        compact = width < 1000 or height < 800
        columns = 2 if width >= 760 else 1
        if compact != self._compact_density:
            self._compact_density = compact
            margin = 16 if compact else 24
            self._layout.setContentsMargins(margin, margin, margin, margin)
            self._layout.setSpacing(12 if compact else 18)
            self._status_layout.setContentsMargins(*(12, 10, 12, 10) if compact else (18, 16, 18, 16))
            self._recent_layout.setContentsMargins(*(12, 10, 12, 10) if compact else (18, 14, 18, 14))
            self._workflow_layout.setContentsMargins(*(10, 8, 10, 8) if compact else (14, 12, 14, 12))
            spacing = 10 if compact else 14
            self._task_grid.setHorizontalSpacing(spacing)
            self._task_grid.setVerticalSpacing(spacing)
            self._content.setProperty("compactDensity", compact)
            for card in self._task_cards:
                card.apply_density(compact)
        if columns != self._task_columns:
            self._task_columns = columns
            for card in self._task_cards:
                self._task_grid.removeWidget(card)
            for index, card in enumerate(self._task_cards):
                self._task_grid.addWidget(card, index // columns, index % columns)
            for column in range(2):
                self._task_grid.setColumnStretch(column, 1 if column < columns else 0)
        self.next_action.apply_viewport_width(max(0, width - self._layout.contentsMargins().left() - self._layout.contentsMargins().right()))
        self._content.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.apply_viewport_size(self.viewport().width(), self.viewport().height())

    @staticmethod
    def _status_item(layout: QGridLayout, column: int, title: str, value: str) -> QLabel:
        box = QFrame()
        box.setObjectName("HomeMetric")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(14, 10, 14, 10)
        label = QLabel(title)
        label.setObjectName("HomeMetricLabel")
        value_label = QLabel(value)
        value_label.setObjectName("HomeMetricValue")
        value_label.setWordWrap(True)
        box_layout.addWidget(label)
        box_layout.addWidget(value_label)
        layout.addWidget(box, 0, column)
        return value_label

    def update_summary(self, model: str, stage: str, device: str) -> None:
        self.model_value.setText(model or "未选择")
        self.stage_value.setText(stage or "就绪")
        self.device_value.setText(device or "-")

    def update_environment(self, status: str, ready: bool = False) -> None:
        self.environment_value.setText(status or "未检测")
        self.environment_button.setText("重新检查环境" if ready else "环境准备")

    def update_recent(self, records) -> None:
        if not records:
            self.recent_value.setText("暂无历史记录")
            self._recommended_page = PageId.ANNOTATION
            self.next_action.set_action("从标注新数据开始", "没有历史成果时，先把原始图片变成可训练的 YOLO 数据集。", "打开数据集标注", "quick_start")
            return
        self.recent_value.setText("\n".join(f"{item.display_name}  ·  {item.completed_at}" for item in records[:3]))
        latest = records[0]
        if latest.task_type == "dataset":
            self._recommended_page = PageId.TRAINING
            self.next_action.set_action("训练刚生成的数据集", "数据集已经可用，下一步准备对应 YOLO 权重并开始训练。", "前往模型训练", "training")
        elif latest.task_type == "training":
            self._recommended_page = PageId.CONVERT
            self.next_action.set_action("转换训练得到的 best.pt", "训练结果已保存，确认目标设备和校准集后生成部署模型。", "前往模型转换", "conversion")
        else:
            self._recommended_page = PageId.HISTORY
            self.next_action.set_action("查看或复用最近成果", "转换已完成，可以从历史记录再次转换、定位产物或扩充数据集。", "打开历史记录", "storage_history")
