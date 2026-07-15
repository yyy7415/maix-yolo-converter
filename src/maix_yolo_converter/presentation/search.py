from __future__ import annotations

from PySide6.QtCore import QEvent, Signal, Qt
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from .state import FeatureEntry, FeatureRegistry


class FeatureSearchDialog(QDialog):
    featureSelected = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("FeatureSearchDialog")
        self.setWindowTitle("查找功能")
        self.setModal(True)
        self.resize(620, 440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)

        title = QLabel("查找功能")
        title.setObjectName("SearchTitle")
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("FeatureSearchInput")
        self.search_edit.setPlaceholderText("搜索功能或问题，例如：异常帧、OOM、续训、Docker、best.pt")
        self.search_edit.setAccessibleName("功能搜索")
        self.results = QListWidget()
        self.results.setObjectName("FeatureSearchResults")
        self.empty_label = QLabel("没有匹配功能")
        self.empty_label.setObjectName("SearchEmpty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setVisible(False)
        hint = QLabel("↑↓ 选择   Enter 打开   Esc 关闭")
        hint.setObjectName("SearchHint")

        layout.addWidget(title)
        layout.addWidget(self.search_edit)
        layout.addWidget(self.results, 1)
        layout.addWidget(self.empty_label)
        layout.addWidget(hint)

        self.search_edit.textChanged.connect(self._refresh_results)
        self.search_edit.returnPressed.connect(self._activate_current)
        self.search_edit.installEventFilter(self)
        self.results.itemActivated.connect(self._activate_item)
        self._refresh_results("")

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self.search_edit and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                count = self.results.count()
                if count:
                    delta = 1 if event.key() == Qt.Key.Key_Down else -1
                    self.results.setCurrentRow((self.results.currentRow() + delta) % count)
                return True
            if event.key() == Qt.Key.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(watched, event)

    def open_search(self) -> None:
        self.search_edit.clear()
        self._refresh_results("")
        self.show()
        self.raise_()
        self.activateWindow()
        self.search_edit.setFocus()

    def _refresh_results(self, query: str) -> None:
        self.results.clear()
        matches = FeatureRegistry.search(query)
        for entry in matches:
            item = QListWidgetItem(f"{entry.title}\n{entry.description}")
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setSizeHint(item.sizeHint().expandedTo(item.sizeHint() + self._item_padding()))
            self.results.addItem(item)
        self.results.setVisible(bool(matches))
        self.empty_label.setVisible(not matches)
        if matches:
            self.results.setCurrentRow(0)

    @staticmethod
    def _item_padding():
        from PySide6.QtCore import QSize

        return QSize(0, 24)

    def _activate_current(self) -> None:
        item = self.results.currentItem()
        if item is not None:
            self._activate_item(item)

    def _activate_item(self, item: QListWidgetItem) -> None:
        entry: FeatureEntry = item.data(Qt.ItemDataRole.UserRole)
        self.featureSelected.emit(entry)
        self.accept()
