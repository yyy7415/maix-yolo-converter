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


def test_adopted_stopped_container_is_started_automatically(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(
        data_root=str(layout.root), prepared_devices=["MaixCAM2"],
        toolchain_containers={"MaixCAM": "unused", "MaixCAM2": "saved-pulsar"},
    )
    stopped = DockerContainer("id", "saved-pulsar", "pulsar2:7.0", "Exited (0)")
    calls: list[str] = []
    service = ToolchainDiscoveryService(
        layout, settings, containers=lambda: [stopped],
        starter=lambda name: calls.append(name) or (True, "started"),
    )
    result = service.activate_adopted_containers()
    assert calls == ["saved-pulsar"]
    assert result["MaixCAM2"][0] is True


def test_local_image_without_container_creates_managed_container(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root), preferred_device="MaixCAM2")
    created: list[tuple[str, str, Path, str]] = []
    service = ToolchainDiscoveryService(
        layout, settings, containers=lambda: [], images=lambda: ["pulsar2:6.0", "pulsar2:9.1"],
        creator=lambda name, image, source, destination: created.append((name, image, Path(source), destination)) or (True, "created"),
    )
    result = service.activate_adopted_containers()
    assert created == [(
        settings.maixcam2_docker_container,
        "pulsar2:9.1",
        layout.docker_workspace / "pulsar2",
        "/workspace/data",
    )]
    assert result["MaixCAM2"][0] is True


def test_unrelated_local_image_is_never_started_or_created(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root), preferred_device="MaixCAM2")
    created: list[str] = []
    service = ToolchainDiscoveryService(
        layout, settings, containers=lambda: [], images=lambda: ["ubuntu:24.04"],
        creator=lambda *_args: created.append("created") or (True, ""),
    )
    assert service.activate_adopted_containers() == {}
    assert created == []
