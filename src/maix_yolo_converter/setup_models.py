from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from .annotation.capabilities import AnnotationCapabilitySnapshot
from .runtime_modules import PythonModuleSnapshot
from .config import Device


SetupStage = Literal[
    "probe", "python", "download", "verify", "docker", "complete", "cancelled", "failed"
]


@dataclass(frozen=True)
class PythonCandidate:
    path: Path
    source: str
    version: str = ""
    architecture_bits: int = 0
    valid: bool = False
    detail: str = ""
    runtime_ready: bool = False
    missing_modules: tuple[str, ...] = ()
    torch_version: str = ""
    cuda_available: bool = False
    cuda_devices: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolchainStatus:
    device: Device
    ready: bool
    backend: str = ""
    version: str = ""
    container: str = ""
    image: str = ""
    detail: str = ""
    compatibility: str = ""
    validated_at: str = ""
    fingerprint: str = ""
    state: str = "missing"
    mount_safe: bool = False
    mount_detail: str = ""
    evidence: tuple[str, ...] = ()
    executable: str = ""


@dataclass(frozen=True)
class EnvironmentSnapshot:
    windows_version: str
    system_drive: str
    python: PythonCandidate | None
    conversion_environment_ready: bool
    conversion_environment_path: Path
    docker_installed: bool
    docker_running: bool
    docker_version: str = ""
    docker_data_path: str = ""
    docker_data_free_bytes: int | None = None
    wsl2_ready: bool = False
    gpu_summary: str = ""
    conversion_environment_mode: str = ""
    toolchains: dict[Device, ToolchainStatus] = field(default_factory=dict)
    annotation_capabilities: AnnotationCapabilitySnapshot | None = None
    issues: tuple[str, ...] = ()
    gui_python_path: Path = Path()
    training_python_path: Path = Path()
    runtime_modules: PythonModuleSnapshot | None = None
    stage_status: dict[str, str] = field(default_factory=dict)

    def toolchain_ready(self, device: Device) -> bool:
        status = self.toolchains.get(device)
        return bool(status and status.ready)


@dataclass(frozen=True)
class ToolchainManifest:
    device: Device
    version: str
    image: str
    image_digest: str
    configured_image: str
    container_name: str
    mount_target: str
    download_bytes: int
    expanded_bytes: int
    minimum_free_bytes: int
    official_guide: str
    sources: tuple[str, ...] = ()
    offline_filename: str = ""
    offline_sha256: str = ""
    sha256_url: str = ""
    validation_commands: tuple[str, ...] = ()


@dataclass(frozen=True)
class SetupPlanItem:
    device: Device
    action: Literal["reuse", "create", "pull", "download", "import"]
    description: str
    download_bytes: int
    expanded_bytes: int
    container: str
    source_container: str = ""
    source_image: str = ""


@dataclass(frozen=True)
class SetupPlan:
    selected_devices: tuple[Device, ...]
    items: tuple[SetupPlanItem, ...]
    total_download_bytes: int
    required_free_bytes: int
    data_root: Path
    docker_data_path: str
    blockers: tuple[str, ...] = ()

    @property
    def requires_download(self) -> bool:
        return any(item.download_bytes > 0 for item in self.items)


@dataclass(frozen=True)
class SetupProgress:
    stage: SetupStage
    message: str
    device: Device | None = None
    completed_bytes: int = 0
    total_bytes: int = 0
    current_item: str = ""


@dataclass(frozen=True)
class SetupResult:
    success: bool
    prepared_devices: tuple[Device, ...]
    statuses: dict[Device, ToolchainStatus]
    log_path: Path | None = None
    cancelled: bool = False
    error: str = ""


class SetupCancelled(RuntimeError):
    pass


class SetupCancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise SetupCancelled("用户已取消环境准备")


ProgressCallback = Callable[[SetupProgress], None]
