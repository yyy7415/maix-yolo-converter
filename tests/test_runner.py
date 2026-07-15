from pathlib import Path
from unittest.mock import Mock

import maix_yolo_converter.runner as runner_module
from maix_yolo_converter.runner import CommandRunner


def test_windows_shell_runner_uses_utf8_code_page(monkeypatch):
    proc = Mock()
    proc.stdout = iter([])
    proc.wait.return_value = 0
    proc.poll.return_value = 0
    popen = Mock(return_value=proc)
    monkeypatch.setattr(runner_module.subprocess, "Popen", popen)
    monkeypatch.setattr(runner_module.os, "name", "nt")

    assert CommandRunner().run("first && second", Path.cwd()) == 0

    args, kwargs = popen.call_args
    assert args[0].startswith("chcp 65001>nul && first && second")
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
