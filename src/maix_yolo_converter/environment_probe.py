from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .config import AppSettings, Device
from .setup_models import EnvironmentSnapshot, PythonCandidate, ToolchainStatus
from .storage import ProjectStorageLayout
from .environment_service import EnvironmentProbeService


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
        """Compatibility adapter backed by the canonical v20 probe."""
        snapshot = EnvironmentProbeService(self.layout, self.settings).probe()
        return self._to_legacy(snapshot)

    @staticmethod
    def _to_legacy(snapshot) -> EnvironmentSnapshot:
        python = None
        selected = next((item for item in snapshot.python_candidates if item.get("path") == snapshot.selected_python), None)
        if selected:
            python = PythonCandidate(
                Path(selected.get("path", "")), str(selected.get("source", "")),
                str(selected.get("version", "")), int(selected.get("architecture_bits") or 0),
                bool(selected.get("valid")), str(selected.get("detail", "")),
                bool(selected.get("runtime_ready")), tuple(selected.get("missing_modules") or ()),
                str(selected.get("torch_version", "")), bool(selected.get("cuda_available")),
                tuple(selected.get("cuda_devices") or ()),
            )
        toolchains: dict[Device, ToolchainStatus] = {}
        for device in ("MaixCAM", "MaixCAM2"):
            raw = dict(snapshot.toolchains.get(device) or {})
            allowed = {field for field in ToolchainStatus.__dataclass_fields__}
            toolchains[device] = ToolchainStatus(**{key: value for key, value in raw.items() if key in allowed})
        conversion_modules = snapshot.legacy_conversion_modules
        training_modules = snapshot.legacy_training_modules
        training_path = Path(str(snapshot.roles.get("training", {}).get("executable") or ""))
        selected_python_path = Path(snapshot.selected_python or "")
        annotation = snapshot.legacy_annotation
        return EnvironmentSnapshot(
            windows_version=platform.platform(), system_drive=_system_drive(), python=python,
            conversion_environment_ready=bool(conversion_modules and conversion_modules.ready("gui") and conversion_modules.ready("pt")),
            conversion_environment_path=selected_python_path,
            docker_installed=bool(snapshot.docker.get("installed")), docker_running=bool(snapshot.docker.get("running")),
            docker_version=str(snapshot.docker.get("version") or ""), docker_data_path=str(snapshot.docker.get("data_path") or ""),
            docker_data_free_bytes=snapshot.docker.get("free_bytes"), wsl2_ready=bool(snapshot.docker.get("wsl2")),
            gpu_summary="；".join(str(item) for item in (python.cuda_devices if python else ())),
            conversion_environment_mode=str(snapshot.roles.get("conversion", {}).get("mode") or ""),
            toolchains=toolchains, annotation_capabilities=annotation,
            issues=tuple(issue.message for issue in snapshot.issues),
            gui_python_path=Path(sys.executable), training_python_path=training_path,
            runtime_modules=conversion_modules, stage_status={
                key: {"available": "available", "missing_dependency": "缺少 Python 模块", "missing_toolchain": "缺少设备工具链", "compatible_pending": "兼容待采用", "optional_unprepared": "可选能力未准备", "unselected": "未选择，不影响当前任务"}.get(value, "检测失败")
                for key, value in snapshot.stages.items()
            },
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
