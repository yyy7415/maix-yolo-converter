from __future__ import annotations

import time
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal

from .config import AppSettings, Device
from .env_utils import (
    DockerContainer, create_app_container_from_image, docker_bind_mounts,
    list_docker_containers, list_docker_images, start_docker_container,
)
from .setup_models import ToolchainStatus
from .storage import ProjectStorageLayout
from .toolchain_validation import CommandRunner, ToolchainValidationResult, validate_toolchain_container


CapabilityState = Literal["verified", "compatible", "first_conversion", "unsupported", "missing", "unselected"]


@dataclass(frozen=True)
class ToolchainCandidate:
    device: Device
    container: str
    image: str
    running: bool
    validation: ToolchainValidationResult
    configured: bool = False
    mount_safe: bool = False
    mount_detail: str = ""


@dataclass(frozen=True)
class ToolchainCapabilityReport:
    device: Device
    state: CapabilityState
    candidate: ToolchainCandidate | None = None
    detail: str = ""

    @property
    def usable(self) -> bool:
        return self.state in {"verified", "first_conversion"}


class ToolchainDiscoveryService:
    """Find Docker toolchains by capability, independently of container names."""

    def __init__(
        self,
        layout: ProjectStorageLayout,
        settings: AppSettings,
        *,
        containers: Callable[[], list[DockerContainer]] = list_docker_containers,
        mounts: Callable[[str], list[tuple[str, str]]] = docker_bind_mounts,
        starter: Callable[[str], tuple[bool, str]] = start_docker_container,
        images: Callable[[], list[str]] = list_docker_images,
        creator: Callable[[str, str, str | Path, str], tuple[bool, str]] = create_app_container_from_image,
        runner: CommandRunner | None = None,
    ) -> None:
        self.layout = layout
        self.settings = settings
        self._containers = containers
        self._mounts = mounts
        self._starter = starter
        self._images = images
        self._creator = creator
        self._runner = runner

    def discover_all(self, selected: Iterable[Device] = ()) -> dict[Device, ToolchainCapabilityReport]:
        selected_set = set(selected)
        containers = self._containers()
        return {
            device: self.discover(device, containers, selected=(not selected_set or device in selected_set))
            for device in ("MaixCAM", "MaixCAM2")
        }

    def activate_adopted_containers(self) -> dict[Device, tuple[bool, str]]:
        """Start only containers already adopted by the application."""
        results: dict[Device, tuple[bool, str]] = {}
        adopted = set(self.settings.prepared_devices) | set(self.settings.toolchain_validations)
        if self.settings.preferred_device in {"MaixCAM", "MaixCAM2"}:
            adopted.add(self.settings.preferred_device)
        for device in ("MaixCAM", "MaixCAM2"):
            if device not in adopted:
                continue
            name = self._configured_name(device)
            containers = self._containers()
            container = next((item for item in containers if item.name == name), None)
            if container is None:
                image = self._candidate_image(device)
                if not image:
                    continue
                if any(item.running and item.image == image for item in containers):
                    continue
                mount_name = "tpu_mlir" if device == "MaixCAM" else "pulsar2"
                destination = "/workspace" if device == "MaixCAM" else "/workspace/data"
                results[device] = self._creator(
                    name, image, self.layout.docker_workspace / mount_name, destination,
                )
                continue
            if container.running:
                continue
            results[device] = self._starter(name)
        return results

    def _candidate_image(self, device: Device) -> str:
        images = self._images()
        validation = dict(self.settings.toolchain_validations.get(device) or {})
        recorded = str(validation.get("image") or "")
        if recorded and recorded in images:
            return recorded
        if device == "MaixCAM2":
            matches = [item for item in images if "pulsar2" in item.casefold()]
        else:
            matches = [item for item in images if any(token in item.casefold() for token in ("tpuc_dev", "tpu_mlir"))]
        return sorted(matches, key=self._image_version_key, reverse=True)[0] if matches else ""

    @staticmethod
    def _image_version_key(image: str) -> tuple[int, ...]:
        matches = re.findall(r"\d+", image.rpartition(":")[2])
        return tuple(int(value) for value in matches) if matches else (0,)

    def discover(
        self,
        device: Device,
        containers: list[DockerContainer] | None = None,
        *,
        selected: bool = True,
    ) -> ToolchainCapabilityReport:
        if not selected:
            return ToolchainCapabilityReport(device, "unselected", detail="未选择，不影响当前任务")
        configured = self._configured_name(device)
        ordered = sorted(
            containers if containers is not None else self._containers(),
            key=lambda item: (item.name != configured, not item.running, item.name.casefold()),
        )
        failures: list[str] = []
        compatible: list[ToolchainCandidate] = []
        for container in ordered:
            if not container.running:
                continue
            validation = validate_toolchain_container(
                device, container.name, container.image, runner=self._runner,
            )
            mount_safe, mount_detail = self._mount_status(device, container.name)
            candidate = ToolchainCandidate(
                device, container.name, container.image, container.running, validation,
                configured=container.name == configured, mount_safe=mount_safe, mount_detail=mount_detail,
            )
            if not validation.ready:
                failures.append(f"{container.name}：{validation.detail}")
                continue
            if candidate.configured and candidate.mount_safe:
                state: CapabilityState = "verified" if validation.capability_state == "verified" else "first_conversion"
                return ToolchainCapabilityReport(device, state, candidate, validation.detail)
            compatible.append(candidate)
        if compatible:
            candidate = sorted(compatible, key=lambda item: (not item.mount_safe, item.container.casefold()))[0]
            action = "可直接采用" if candidate.mount_safe else "需从本地镜像创建应用专用容器"
            return ToolchainCapabilityReport(
                device, "compatible", candidate,
                f"发现 {candidate.validation.detected_version}，容器 {candidate.container}，{action}",
            )
        detail = "未找到兼容工具链"
        if failures:
            detail += "；" + "；".join(failures[:3])
        return ToolchainCapabilityReport(device, "missing", detail=detail)

    def to_status(self, report: ToolchainCapabilityReport) -> ToolchainStatus:
        candidate = report.candidate
        if candidate is None:
            return ToolchainStatus(report.device, False, detail=report.detail, state=report.state)
        validation = candidate.validation
        ready = report.state in {"verified", "first_conversion"}
        return ToolchainStatus(
            report.device, ready, "docker", validation.detected_version,
            candidate.container, candidate.image, report.detail or validation.detail,
            validation.compatibility, time.strftime("%Y-%m-%dT%H:%M:%S%z") if ready else "",
            validation.fingerprint, report.state, candidate.mount_safe, candidate.mount_detail,
            validation.evidence, validation.executable,
        )

    def _configured_name(self, device: Device) -> str:
        return str(self.settings.toolchain_containers.get(device) or (
            self.settings.maixcam_docker_container if device == "MaixCAM" else self.settings.maixcam2_docker_container
        ))

    def _mount_status(self, device: Device, container: str) -> tuple[bool, str]:
        expected = "/workspace" if device == "MaixCAM" else "/workspace/data"
        root = self.layout.root.resolve()
        for source, destination in self._mounts(container):
            if destination.rstrip("/") != expected:
                continue
            try:
                resolved = Path(source).resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                return False, f"{expected} 未绑定到应用数据目录"
            return True, f"{expected} → {resolved}"
        return False, f"缺少安全挂载 {expected}"
