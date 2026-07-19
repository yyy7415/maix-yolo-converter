from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget


DialogLevel = Literal["information", "warning", "critical"]


@dataclass(frozen=True)
class DialogRequest:
    key: str
    title: str
    message: str
    level: DialogLevel = "warning"
    action_text: str = ""
    on_action: Callable[[], None] | None = None
    is_stale: Callable[[], bool] | None = None


class DialogPresenter(QObject):
    """Serialize required-action dialogs and always present them on the GUI thread."""

    requested = Signal(object)

    def __init__(self, owner: QWidget) -> None:
        super().__init__(owner)
        self.owner = owner
        self._queue: deque[DialogRequest] = deque()
        self._keys: set[str] = set()
        self._cancelled: set[str] = set()
        self._active: tuple[DialogRequest, QMessageBox] | None = None
        self.requested.connect(self._enqueue, Qt.ConnectionType.QueuedConnection)

    def present(
        self,
        key: str,
        title: str,
        message: str,
        *,
        level: DialogLevel = "warning",
        action_text: str = "",
        on_action: Callable[[], None] | None = None,
        is_stale: Callable[[], bool] | None = None,
    ) -> None:
        self.requested.emit(DialogRequest(key, title, message, level, action_text, on_action, is_stale))

    def cancel(self, key: str) -> None:
        self._cancelled.add(key)
        self._queue = deque(item for item in self._queue if item.key != key)
        self._keys.discard(key)
        if self._active and self._active[0].key == key:
            self._active[1].close()

    def cancel_prefix(self, prefix: str) -> None:
        keys = [key for key in self._keys if key.startswith(prefix)]
        for key in keys:
            self.cancel(key)

    @property
    def active_key(self) -> str:
        return self._active[0].key if self._active else ""

    @Slot(object)
    def _enqueue(self, request: DialogRequest) -> None:
        if request.key in self._cancelled:
            self._cancelled.discard(request.key)
            return
        if request.key in self._keys:
            return
        if request.is_stale and request.is_stale():
            return
        self._keys.add(request.key)
        self._queue.append(request)
        self._show_next()

    def _show_next(self) -> None:
        if self._active:
            return
        while self._queue:
            request = self._queue.popleft()
            if request.is_stale and request.is_stale():
                self._keys.discard(request.key)
                continue
            break
        else:
            return
        self._restore_owner()
        parent = QApplication.activeModalWidget() or self.owner
        box = QMessageBox(parent)
        box.setWindowTitle(request.title)
        box.setText(request.message)
        box.setIcon({
            "information": QMessageBox.Icon.Information,
            "warning": QMessageBox.Icon.Warning,
            "critical": QMessageBox.Icon.Critical,
        }[request.level])
        action_button = None
        if request.action_text:
            action_button = box.addButton(request.action_text, QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Close)
        self._active = (request, box)

        def finished(_result: int) -> None:
            clicked_action = action_button is not None and box.clickedButton() is action_button
            self._keys.discard(request.key)
            self._active = None
            box.deleteLater()
            if clicked_action and request.on_action and not (request.is_stale and request.is_stale()):
                QTimer.singleShot(0, request.on_action)
            QTimer.singleShot(0, self._show_next)

        box.finished.connect(finished)
        box.open()
        self._focus(box)
        QTimer.singleShot(0, lambda: self._focus(box))

    def _restore_owner(self) -> None:
        window = self.owner.window()
        if window.isMinimized():
            window.showNormal()
        if not window.isVisible():
            window.show()
        window.raise_()
        window.activateWindow()

    @staticmethod
    def _focus(widget: QWidget) -> None:
        if not widget.isVisible():
            return
        widget.raise_()
        widget.activateWindow()
        widget.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
