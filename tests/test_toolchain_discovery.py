from __future__ import annotations

from pathlib import Path

from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.env_utils import DockerContainer
from maix_yolo_converter.storage import ProjectStorageLayout
from maix_yolo_converter.toolchain_discovery import ToolchainDiscoveryService


def _runner(outputs):
    values = iter(outputs)
    return lambda _command, _timeout: next(values)


def test_arbitrary_pulsar_container_is_discovered_by_capability(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    container = DockerContainer("id", "objective_poitra", "pulsar2:7.0", "Up 2 minutes")
    service = ToolchainDiscoveryService(
        layout, AppSettings(data_root=str(layout.root)),
        containers=lambda: [container], mounts=lambda _name: [],
        runner=_runner(((0, "/opt/pulsar2/pulsar2"), (0, "Pulsar2 7.0"), (0, "build --target_hardware VALUE"))),
    )
    report = service.discover("MaixCAM2")
    status = service.to_status(report)
    assert report.state == "compatible"
    assert status.container == "objective_poitra"
    assert status.version == "Pulsar2 7.0"
    assert not status.mount_safe
    assert "本地镜像创建" in status.detail


def test_configured_container_with_managed_mount_is_ready(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    name = "custom-compatible"
    settings = AppSettings(data_root=str(layout.root), toolchain_containers={"MaixCAM": "default", "MaixCAM2": name})
    container = DockerContainer("id", name, "pulsar2:9.2", "Up 1 minute")
    service = ToolchainDiscoveryService(
        layout, settings, containers=lambda: [container],
        mounts=lambda _name: [(str(layout.docker_workspace / "pulsar2"), "/workspace/data")],
        runner=_runner(((0, "/opt/pulsar2/pulsar2"), (0, "Pulsar2 9.2"), (0, "--target_hardware TARGET AX620E"))),
    )
    status = service.to_status(service.discover("MaixCAM2"))
    assert status.ready
    assert status.state == "verified"
    assert status.mount_safe


def test_unselected_device_has_non_blocking_state(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    service = ToolchainDiscoveryService(layout, AppSettings(data_root=str(layout.root)), containers=lambda: [])
    report = service.discover("MaixCAM", selected=False)
    assert report.state == "unselected"
    assert "不影响" in report.detail
