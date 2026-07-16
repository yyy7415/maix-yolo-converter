from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .annotation.capabilities import AnnotationCapabilityProbe
from .config import AppSettings, Device
from .env_utils import docker_container, list_docker_containers
from .python_environment import (
    PythonEnvironmentService,
    discover_python_candidates,
    inspect_python,
    select_best_python_candidate,
)
from .python_compat import PYTHON_REQUIREMENT_LABEL
from .setup_models import EnvironmentSnapshot, PythonCandidate, ToolchainStatus
from .storage import ProjectStorageLayout


def _run(command: list[str], timeout: float = 12.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return proc.returncode, (proc.stdout or proc.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, str(exc)


def docker_data_location() -> str:
    candidates = (
        Path(os.environ.get("APPDATA", "")) / "Docker" / "settings-store.json",
        Path(os.environ.get("APPDATA", "")) / "Docker" / "settings.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in (
            "CustomWslDistroDir", "customWslDistroDir", "dataFolder",
            "diskImageLocation", "wslDiskPath", "WslEngineDataRoot",
        ):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    local_app_data = Path(os.environ.get("LOCALAPPDATA", ""))
    default_wsl_disk = local_app_data / "Docker" / "wsl"
    if default_wsl_disk.exists():
        return str(default_wsl_disk)
    code, output = _run(["docker", "info", "--format", "{{.DockerRootDir}}"])
    return output if code == 0 else ""


def _free_bytes(path: str) -> int | None:
    candidate = Path(path)
    if not candidate.is_absolute() or not candidate.exists():
        return None
    try:
        return shutil.disk_usage(candidate).free
    except OSError:
        return None


def _system_drive() -> str:
    return os.environ.get("SystemDrive", "C:").rstrip("\\/").upper()


def _on_system_drive(path: str | Path, system_drive: str) -> bool:
    drive = Path(path).drive.upper() if str(path) else ""
    return bool(drive and drive == system_drive.upper())


def _fast_container_check(device: Device, container: str) -> tuple[bool, str]:
    command = (
        "command -v model_transform.py >/dev/null && command -v run_calibration.py >/dev/null && command -v model_deploy.py >/dev/null"
        if device == "MaixCAM"
        else "test -x /opt/pulsar2/pulsar2"
    )
    code, output = _run(["docker", "exec", container, "sh", "-lc", command], timeout=5)
    return code == 0, output


class EnvironmentProbe:
    def __init__(self, layout: ProjectStorageLayout, settings: AppSettings) -> None:
        self.layout = layout
        self.settings = settings

    def probe(self) -> EnvironmentSnapshot:
        selected_path = self.settings.conversion_python_executable or sys.executable
        selected_source = str(self.settings.setup_state.get("runtime", {}).get("conversion_python_source") or "当前 GUI")
        selected_python = inspect_python(selected_path, selected_source)
        if selected_python.runtime_ready:
            python = selected_python
        else:
            candidates = discover_python_candidates(
                self.layout,
                self.settings.conversion_python_executable or self.settings.python_executable,
            )
            python = select_best_python_candidate((selected_python, *candidates))
        conversion_ready = bool(python and python.runtime_ready)
        environment_mode = str(self.settings.setup_state.get("runtime", {}).get("conversion_environment_mode") or "managed")
        docker_installed = bool(shutil.which("docker"))
        docker_code, docker_version = _run(["docker", "version", "--format", "{{.Server.Version}}"])
        docker_running = docker_installed and docker_code == 0
        wsl_code, wsl_text = _run(["wsl.exe", "-l", "-v"]) if os.name == "nt" else (-1, "")
        wsl_text = wsl_text.replace("\x00", "")
        wsl_ready = wsl_code == 0 and any(line.rstrip().endswith("2") for line in wsl_text.splitlines())
        data_path = docker_data_location() if docker_running else ""
        system_drive = _system_drive()
        issues: list[str] = []
        if python is None:
            issues.append(f"缺少 {PYTHON_REQUIREMENT_LABEL}")
        if not conversion_ready:
            issues.append("转换环境依赖不完整")
        if not docker_installed:
            issues.append("未安装 Docker Desktop")
        elif not docker_running:
            issues.append("Docker Desktop 尚未启动")
        if os.name == "nt" and not wsl_ready:
            issues.append("未确认 WSL2 可用")
        if _on_system_drive(self.layout.root, system_drive):
            issues.append(f"应用数据目录位于系统盘 {system_drive}，大文件准备已被阻止")
        if data_path and _on_system_drive(data_path, system_drive):
            issues.append(f"Docker 大文件位于系统盘 {system_drive}，请先迁移 Docker disk image")
        containers = list_docker_containers() if docker_running else []
        toolchains = {
            "MaixCAM": self._toolchain_status("MaixCAM", containers),
            "MaixCAM2": self._toolchain_status("MaixCAM2", containers),
        }
        annotation_python = self.settings.python_executable or (
            str(python.path) if python is not None and python.cuda_available else ""
        )
        annotation_capabilities = AnnotationCapabilityProbe(
            self.layout,
            annotation_python,
            grounding_model=self.settings.annotation_grounding_model,
            sam2_model=self.settings.annotation_sam2_model,
            clip_model=self.settings.annotation_clip_model,
            cache_dir=Path(self.settings.annotation_cache_dir),
            clip_required=False,
            vision_api_configured=bool(
                self.settings.vision_api_enabled
                and self.settings.vision_api_base_url
                and self.settings.vision_api_model
            ),
        ).probe()
        gpu_code, gpu = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
        return EnvironmentSnapshot(
            windows_version=platform.platform(),
            system_drive=system_drive,
            python=python,
            conversion_environment_ready=conversion_ready,
            conversion_environment_path=Path(selected_path),
            docker_installed=docker_installed,
            docker_running=docker_running,
            docker_version=docker_version if docker_running else "",
            docker_data_path=data_path,
            docker_data_free_bytes=_free_bytes(data_path),
            wsl2_ready=wsl_ready,
            gpu_summary=gpu.replace("\n", "；") if gpu_code == 0 else "未检测到 NVIDIA GPU（纯转换不受影响）",
            conversion_environment_mode=environment_mode,
            toolchains=toolchains,
            annotation_capabilities=annotation_capabilities,
            issues=tuple(issues),
        )

    def _toolchain_status(self, device: Device, containers) -> ToolchainStatus:
        configured = self.settings.toolchain_containers.get(device, "")
        legacy = self.settings.maixcam_docker_container if device == "MaixCAM" else self.settings.maixcam2_docker_container
        names = tuple(dict.fromkeys(name for name in (configured, legacy) if name))
        for name in names:
            container = docker_container(name, containers)
            if container is None:
                continue
            ready, detail = _fast_container_check(device, name)
            if ready:
                version = "tpu_mlir 1.28.1" if device == "MaixCAM" else "Pulsar2 6.0 / AX620E"
                return ToolchainStatus(device, True, "docker", version, name, container.image, "已验证并可复用")
            return ToolchainStatus(device, False, "docker", container=name, image=container.image, detail=detail or "容器存在，但工具验证失败")
        # Upgrades and portable installs may encounter compatible containers created by older versions.
        for container in containers:
            identity = f"{container.name} {container.image}".casefold()
            hints = ("tpu", "mlir", "sophgo", "maix") if device == "MaixCAM" else ("pulsar", "axera", "ax620")
            if not any(hint in identity for hint in hints):
                continue
            ready, _detail = _fast_container_check(device, container.name)
            if ready:
                version = "tpu_mlir 1.28.1" if device == "MaixCAM" else "Pulsar2 6.0 / AX620E"
                return ToolchainStatus(device, True, "docker", version, container.name, container.image, "发现兼容现有容器，可直接采用")
        return ToolchainStatus(device, False, detail="未找到兼容工具链")


def environment_ready_for(snapshot: EnvironmentSnapshot, devices: tuple[Device, ...]) -> bool:
    return (
        snapshot.python is not None
        and snapshot.conversion_environment_ready
        and snapshot.docker_running
        and all(snapshot.toolchain_ready(device) for device in devices)
    )
