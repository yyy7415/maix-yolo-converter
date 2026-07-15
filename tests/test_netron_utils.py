from pathlib import Path

import pytest

from unittest.mock import Mock

import maix_yolo_converter.netron_utils as netron_utils
from maix_yolo_converter.netron_utils import NetronLaunchPlan, build_netron_launch_plan, launch_netron


def test_build_netron_cli_plan(tmp_path: Path):
    model = tmp_path / "model.onnx"
    model.write_text("x", encoding="utf-8")
    plan = build_netron_launch_plan(model, r"C:\missing\python.exe", netron_cli="netron", port=8088)
    assert plan.mode == "cli"
    assert plan.command[:2] == ["netron", str(model)]
    assert plan.url == "http://localhost:8088"


def test_build_netron_missing_module(tmp_path: Path):
    model = tmp_path / "model.onnx"
    model.write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="netron"):
        build_netron_launch_plan(model, r"C:\missing\python.exe", netron_cli=None, port=8088)


def test_build_netron_python_plan_uses_main_and_precedes_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = tmp_path / "model.pt"
    model.write_text("x", encoding="utf-8")
    monkeypatch.setattr(netron_utils, "python_has_module", lambda *_: True)

    plan = build_netron_launch_plan(model, "selected-python", netron_cli="other-netron", port=8088)

    assert plan.mode == "python"
    assert plan.command[:3] == ["selected-python", "-c", "import netron; netron.main()"]
    assert "-m" not in plan.command


def test_launch_netron_waits_until_ready_before_opening(monkeypatch: pytest.MonkeyPatch):
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(netron_utils.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(netron_utils, "is_port_free", Mock(side_effect=[True, False]))
    browser_open = Mock()
    monkeypatch.setattr(netron_utils.webbrowser, "open", browser_open)
    monkeypatch.setattr(netron_utils.time, "sleep", Mock())

    result = launch_netron(NetronLaunchPlan(["netron"], "http://localhost:8088", "cli"))

    assert result is proc
    browser_open.assert_called_once_with("http://localhost:8088")


def test_launch_netron_reports_early_exit(monkeypatch: pytest.MonkeyPatch):
    proc = Mock()
    proc.poll.return_value = 1
    proc.stdout.read.return_value = "startup failed"
    monkeypatch.setattr(netron_utils.subprocess, "Popen", Mock(return_value=proc))

    with pytest.raises(RuntimeError, match="startup failed"):
        launch_netron(NetronLaunchPlan(["netron"], "http://localhost:8088", "cli"))


def test_launch_netron_reports_timeout(monkeypatch: pytest.MonkeyPatch):
    proc = Mock()
    proc.poll.return_value = None
    proc.communicate.return_value = ("not ready", None)
    monkeypatch.setattr(netron_utils.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(netron_utils, "is_port_free", Mock(return_value=True))

    with pytest.raises(RuntimeError, match="启动超时"):
        launch_netron(
            NetronLaunchPlan(["netron"], "http://localhost:8088", "cli"),
            startup_timeout=0,
        )
    proc.terminate.assert_called_once()
