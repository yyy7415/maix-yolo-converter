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
from .python_environment import (
    PythonEnvironmentService,
    discover_python_candidates,
    inspect_python,
    select_best_python_candidate,
)
from .python_compat import PYTHON_REQUIREMENT_LABEL
from .setup_models import EnvironmentSnapshot, PythonCandidate, ToolchainStatus
from .storage import ProjectStorageLayout
from .toolchain_discovery import ToolchainDiscoveryService
from .runtime_modules import MODULE_GROUPS, probe_python_modules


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
        module_snapshot = probe_python_modules(python.path, MODULE_GROUPS) if python is not None else None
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
        reports = ToolchainDiscoveryService(
            self.layout, self.settings,
            runner=lambda command, timeout: _run(command, timeout),
        ).discover_all() if docker_running else {}
        toolchains = {
            device: ToolchainDiscoveryService(self.layout, self.settings).to_status(reports[device])
            if device in reports else ToolchainStatus(device, False, detail="Docker 未就绪", state="missing")
            for device in ("MaixCAM", "MaixCAM2")
        }
        training_path = Path(self.settings.python_executable) if self.settings.python_executable else Path()
        training_modules = (
            probe_python_modules(training_path, ("training", "annotation", "analysis"))
            if training_path.is_file() else None
        )
        optional_missing = "可选能力未准备"
        stage_status = {
            "PT 解析": "可用" if module_snapshot and module_snapshot.ready("pt") else "缺少 Python 模块",
            "ONNX 解析/导出": "可用" if module_snapshot and module_snapshot.ready("onnx") else "缺少 Python 模块",
            "训练": "可用" if training_modules and training_modules.ready("training") else optional_missing,
            "训练分析": "可用" if training_modules and training_modules.ready("analysis") else optional_missing,
            "自动标注": "可用" if training_modules and training_modules.ready("annotation") else optional_missing,
            "MaixCAM 转换": self._device_stage_text("MaixCAM", toolchains["MaixCAM"]),
            "MaixCAM2 转换": self._device_stage_text("MaixCAM2", toolchains["MaixCAM2"]),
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
            conversion_environment_path=python.path if python is not None else Path(selected_path),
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
            gui_python_path=Path(sys.executable),
            training_python_path=training_path,
            runtime_modules=module_snapshot,
            stage_status=stage_status,
        )

    def _device_stage_text(self, device: Device, status: ToolchainStatus) -> str:
        if self.settings.preferred_device in {"MaixCAM", "MaixCAM2"} and self.settings.preferred_device != device:
            return "未选择，不影响当前任务"
        labels = {
            "unselected": "未选择，不影响当前任务",
            "compatible": status.detail or "发现兼容工具链，待采用",
            "first_conversion": "兼容，首次转换时最终验证",
            "verified": "可用",
            "unsupported": "工具链不兼容",
            "missing": "缺少设备工具链",
        }
        return labels.get(status.state, "可用" if status.ready else "缺少设备工具链")


def environment_ready_for(snapshot: EnvironmentSnapshot, devices: tuple[Device, ...]) -> bool:
    return (
        snapshot.python is not None
        and snapshot.conversion_environment_ready
        and snapshot.docker_running
        and all(snapshot.toolchain_ready(device) for device in devices)
    )
