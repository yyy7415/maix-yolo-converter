from __future__ import annotations

import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from maix_yolo_converter.presentation.notifications import DialogPresenter


def _app():
    return QApplication.instance() or QApplication([])


def test_required_dialog_is_queued_and_visible_promptly():
    app = _app()
    owner = QWidget(); owner.show()
    presenter = DialogPresenter(owner)
    presenter.present("missing-toolchain", "需要处理", "请选择设备工具链")
    QTest.qWait(50); app.processEvents()
    assert presenter.active_key == "missing-toolchain"
    assert presenter._active is not None and presenter._active[1].isVisible()
    presenter._active[1].close(); app.processEvents(); owner.close()


def test_worker_thread_requests_are_marshaled_and_duplicates_coalesce():
    app = _app()
    owner = QWidget(); owner.show()
    presenter = DialogPresenter(owner)

    def emit_twice():
        presenter.present("worker-failure", "失败", "后台任务失败")
        presenter.present("worker-failure", "失败", "后台任务失败")

    worker = threading.Thread(target=emit_twice); worker.start(); worker.join()
    QTest.qWait(50); app.processEvents()
    assert presenter.active_key == "worker-failure"
    assert not presenter._queue
    presenter._active[1].close(); app.processEvents(); owner.close()


def test_cancelled_queued_dialog_does_not_reopen():
    app = _app()
    owner = QWidget(); owner.show()
    presenter = DialogPresenter(owner)
    presenter.present("stale", "过期", "不应显示")
    presenter.cancel("stale")
    QTest.qWait(30); app.processEvents()
    assert presenter.active_key == ""
    owner.close()
