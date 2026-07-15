from __future__ import annotations

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import QApplication, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QTableWidget, QVBoxLayout, QWidget

from ...recommender import RecommendationResult
from ..widgets import refresh_style


class RecommendationItem(QFrame):
    locateRequested = Signal(int)

    def __init__(self, order: int, role: str, tensor: str, node_index: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("RecommendationItem")
        self.setProperty("order", order)
        self.setAccessibleName(f"推荐节点 {order}：{role}")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 11, 12, 11)
        layout.setSpacing(12)

        number = QLabel(f"{order:02d}")
        number.setObjectName("RecommendationNumber")
        number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        number.setFixedSize(38, 38)
        layout.addWidget(number)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        role_label = QLabel(role)
        role_label.setObjectName("RecommendationRole")
        tensor_label = QLabel(tensor)
        tensor_label.setObjectName("RecommendationTensor")
        tensor_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        tensor_label.setToolTip(tensor)
        text_layout.addWidget(role_label)
        text_layout.addWidget(tensor_label)
        layout.addLayout(text_layout, 1)

        copy_button = QPushButton("复制")
        copy_button.setObjectName("CompactButton")
        copy_button.setAccessibleName(f"复制推荐节点 {order}")
        copy_button.clicked.connect(lambda: QApplication.clipboard().setText(tensor))
        locate_button = QPushButton("定位")
        locate_button.setObjectName("CompactButton")
        locate_button.setAccessibleName(f"定位推荐节点 {order}")
        locate_button.clicked.connect(lambda: self.locateRequested.emit(node_index))
        layout.addWidget(copy_button)
        layout.addWidget(locate_button)


class NodesPage(QWidget):
    searchChanged = Signal(str)
    selectionChanged = Signal()
    copyRequested = Signal()
    replaceRequested = Signal()
    appendRequested = Signal()
    recommendRequested = Signal()
    locateRecommended = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkspacePage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        self._compact_layout = False

        self._heading = QGridLayout()
        self._heading_text = QVBoxLayout()
        self._heading_text.setSpacing(3)
        title = QLabel("ONNX 节点工作台")
        title.setObjectName("PageTitle")
        subtitle = QLabel("确认部署输出、理解推荐角色，并精确定位模型图节点。")
        subtitle.setObjectName("PageSubtitle")
        self._heading_text.addWidget(title)
        self._heading_text.addWidget(subtitle)
        self.recommend_button = QPushButton("生成官方推荐")
        self.recommend_button.setObjectName("PrimaryButton")
        self.recommend_button.clicked.connect(self.recommendRequested)
        layout.addLayout(self._heading)

        self.recommendation_panel = QFrame()
        self.recommendation_panel.setObjectName("RecommendationPanel")
        recommendation_layout = QVBoxLayout(self.recommendation_panel)
        recommendation_layout.setContentsMargins(16, 14, 16, 14)
        recommendation_layout.setSpacing(10)
        self._summary = QGridLayout()
        self._summary.setHorizontalSpacing(10)
        self._summary.setVerticalSpacing(4)
        self.recommendation_title = QLabel("尚未生成输出方案")
        self.recommendation_title.setObjectName("RecommendationTitle")
        self.recommendation_meta = QLabel("解析 ONNX 后点击“生成官方推荐”")
        self.recommendation_meta.setObjectName("RecommendationMeta")
        self.recommendation_meta.setWordWrap(True)
        self.recommendation_count = QLabel("0 / 0")
        self.recommendation_count.setObjectName("RecommendationCount")
        recommendation_layout.addLayout(self._summary)
        self.recommendation_items = QVBoxLayout()
        self.recommendation_items.setSpacing(7)
        recommendation_layout.addLayout(self.recommendation_items)
        self.recommendation_warning = QLabel()
        self.recommendation_warning.setObjectName("RecommendationWarning")
        self.recommendation_warning.setWordWrap(True)
        self.recommendation_warning.hide()
        recommendation_layout.addWidget(self.recommendation_warning)
        layout.addWidget(self.recommendation_panel)

        toolbar = QFrame()
        toolbar.setObjectName("NodeToolbar")
        self._toolbar_layout = QGridLayout(toolbar)
        self._toolbar_layout.setContentsMargins(10, 8, 10, 8)
        self._toolbar_layout.setHorizontalSpacing(8)
        self._toolbar_layout.setVerticalSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索节点、算子、input 或 output")
        self.search_edit.setAccessibleName("搜索 ONNX 节点")
        self.copy_button = QPushButton("复制当前 outputs")
        self.replace_button = QPushButton("覆盖 output_names")
        self.append_button = QPushButton("追加 output_names")
        layout.addWidget(toolbar)

        self.table = QTableWidget(0, 6)
        self.table.setObjectName("NodeTable")
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setHorizontalHeaderLabels(["状态", "#", "name", "op_type", "inputs", "outputs"])
        modes = (QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.Stretch)
        for column, mode in enumerate(modes):
            self.table.horizontalHeader().setSectionResizeMode(column, mode)
        layout.addWidget(self.table, 4)

        detail_header = QLabel("节点检查器")
        detail_header.setObjectName("SectionLabel")
        layout.addWidget(detail_header)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setObjectName("DetailText")
        self.detail.setMaximumHeight(160)
        self.detail.setPlaceholderText("选择任意节点查看 Inputs、Outputs 与 Attributes")
        layout.addWidget(self.detail, 1)

        self.search_edit.textChanged.connect(self.searchChanged)
        self.table.itemSelectionChanged.connect(self.selectionChanged)
        self.copy_button.clicked.connect(self.copyRequested)
        self.replace_button.clicked.connect(self.replaceRequested)
        self.append_button.clicked.connect(self.appendRequested)
        self.apply_viewport_size(self.width(), self.height())

    def apply_viewport_size(self, width: int, height: int) -> None:
        compact = width < 1000 or height < 700
        if compact == self._compact_layout and self._toolbar_layout.indexOf(self.search_edit) >= 0:
            return
        self._compact_layout = compact
        for widget in (
            self.recommend_button, self.recommendation_title, self.recommendation_meta,
            self.recommendation_count, self.search_edit, self.copy_button,
            self.replace_button, self.append_button,
        ):
            self._heading.removeWidget(widget)
            self._summary.removeWidget(widget)
            self._toolbar_layout.removeWidget(widget)
        self._heading.removeItem(self._heading_text)
        if compact:
            self._heading.addLayout(self._heading_text, 0, 0)
            self._heading.addWidget(self.recommend_button, 1, 0, alignment=Qt.AlignmentFlag.AlignLeft)
            self._summary.addWidget(self.recommendation_title, 0, 0)
            self._summary.addWidget(self.recommendation_count, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)
            self._summary.addWidget(self.recommendation_meta, 1, 0, 1, 2)
            self._toolbar_layout.addWidget(self.search_edit, 0, 0, 1, 3)
            self._toolbar_layout.addWidget(self.copy_button, 1, 0)
            self._toolbar_layout.addWidget(self.replace_button, 1, 1)
            self._toolbar_layout.addWidget(self.append_button, 1, 2)
            self._toolbar_layout.setColumnStretch(0, 1)
            self._toolbar_layout.setColumnStretch(1, 1)
            self._toolbar_layout.setColumnStretch(2, 1)
        else:
            self._heading.addLayout(self._heading_text, 0, 0)
            self._heading.addWidget(self.recommend_button, 0, 1)
            self._heading.setColumnStretch(0, 1)
            self._summary.addWidget(self.recommendation_title, 0, 0)
            self._summary.addWidget(self.recommendation_meta, 0, 1)
            self._summary.addWidget(self.recommendation_count, 0, 2)
            self._summary.setColumnStretch(1, 1)
            self._toolbar_layout.addWidget(self.search_edit, 0, 0)
            self._toolbar_layout.addWidget(self.copy_button, 0, 1)
            self._toolbar_layout.addWidget(self.replace_button, 0, 2)
            self._toolbar_layout.addWidget(self.append_button, 0, 3)
            self._toolbar_layout.setColumnStretch(0, 1)
        self.setProperty("compactDensity", compact)
        refresh_style(self)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.apply_viewport_size(event.size().width(), event.size().height())

    def _clear_recommendation_items(self) -> None:
        while self.recommendation_items.count():
            item = self.recommendation_items.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
                item.widget().deleteLater()

    def clear_recommendation(self) -> None:
        self._clear_recommendation_items()
        self.recommendation_title.setText("尚未生成输出方案")
        self.recommendation_meta.setText("解析 ONNX 后点击“生成官方推荐”")
        self.recommendation_count.setText("0 / 0")
        self.recommendation_warning.hide()

    def set_recommendation(self, result: RecommendationResult, device: str, yolo_type: str) -> None:
        self._clear_recommendation_items()
        matched = len(result.output_names)
        expected = result.expected_count or matched
        self.recommendation_title.setText(f"{result.scheme or '输出节点方案'}")
        self.recommendation_meta.setText(f"{device} · {yolo_type} · {result.reason}")
        self.recommendation_count.setText(f"{matched} / {expected}")
        self.recommendation_count.setProperty("complete", bool(expected and matched == expected))
        refresh_style(self.recommendation_count)
        roles = result.roles or []
        for index, (tensor, node_index) in enumerate(zip(result.output_names, result.matched_nodes), start=1):
            role = roles[index - 1] if index <= len(roles) else f"推荐输出节点 {index}"
            card = RecommendationItem(index, role, tensor, node_index)
            card.locateRequested.connect(self.locateRecommended)
            self.recommendation_items.addWidget(card)
        self.recommendation_warning.setText(result.warning)
        self.recommendation_warning.setVisible(bool(result.warning))
