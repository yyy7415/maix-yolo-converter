from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QCheckBox, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ..widgets import EmptyState


class OutputPage(QWidget):
    def __init__(self, title: str, subtitle: str, card_title: str, empty_title: str, empty_description: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkspacePage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(14)

        heading = QLabel(title)
        heading.setObjectName("PageTitle")
        description = QLabel(subtitle)
        description.setObjectName("PageSubtitle")
        layout.addWidget(heading)
        layout.addWidget(description)

        card = QFrame()
        card.setObjectName("Card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 16, 16, 16)
        toolbar = QHBoxLayout()
        card_heading = QLabel(card_title)
        card_heading.setObjectName("CardTitle")
        toolbar.addWidget(card_heading, 1)
        self.auto_scroll = QCheckBox("自动滚动")
        self.auto_scroll.setChecked(True)
        copy_button = QPushButton("复制全部")
        clear_button = QPushButton("清空")
        copy_button.clicked.connect(self.copy_all)
        clear_button.clicked.connect(self.clear)
        toolbar.addWidget(self.auto_scroll)
        toolbar.addWidget(copy_button)
        toolbar.addWidget(clear_button)
        card_layout.addLayout(toolbar)

        self.stack = QStackedWidget()
        self.empty_state = EmptyState(empty_title, empty_description)
        self.editor = QPlainTextEdit()
        self.editor.setObjectName("ConsoleText")
        self.editor.setReadOnly(True)
        self.editor.textChanged.connect(self._sync_state)
        self.stack.addWidget(self.empty_state)
        self.stack.addWidget(self.editor)
        card_layout.addWidget(self.stack, 1)
        layout.addWidget(card, 1)
        self._sync_state()

    def _sync_state(self) -> None:
        has_text = bool(self.editor.toPlainText())
        self.stack.setCurrentWidget(self.editor if has_text else self.empty_state)
        if has_text and self.auto_scroll.isChecked():
            cursor = self.editor.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.editor.setTextCursor(cursor)

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.editor.toPlainText())

    def clear(self) -> None:
        self.editor.clear()
