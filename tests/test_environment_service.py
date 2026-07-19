from __future__ import annotations

from pathlib import Path

from maix_yolo_converter.annotation.capabilities import (
    AnnotationCapabilitySnapshot, AnnotationCapabilityStatus,
)
from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.environment_models import ProbePolicy
from maix_yolo_converter.environment_probe import EnvironmentProbe
from maix_yolo_converter.environment_service import EnvironmentProbeService
from maix_yolo_converter.runtime_modules import MODULE_GROUPS, ModuleStatus, PythonModuleSnapshot
from maix_yolo_converter.setup_models import PythonCandidate, ToolchainStatus
from maix_yolo_converter.storage import ProjectStorageLayout
from maix_yolo_converter.toolchain_discovery import ToolchainCapabilityReport
from maix_yolo_converter.toolchain_validation import ToolchainValidationResult


def _modules(executable: str) -> PythonModuleSnapshot:
    groups = {
        name: tuple(ModuleStatus(item, True, "1.0") for item in items)
        for name, items in MODULE_GROUPS.items()
    }
    return PythonModuleSnapshot(executable, "3.13.1", 64, groups)


def _annotation(python: str) -> AnnotationCapabilitySnapshot:
    statuses = {
        name: AnnotationCapabilityStatus(name, "not_required", name, model_path="")
        for name in ("grounding_dino", "sam2", "clip", "translation")
    }
    return AnnotationCapabilitySnapshot(python, capabilities=statuses)


def test_probe_has_one_serializable_snapshot_and_no_side_effects(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    python = tmp_path / "python.exe"; python.write_bytes(b"fake")
    candidate = PythonCandidate(python, "test", "3.13.1", 64, True, "运行依赖完整", True)
    starter_calls: list[str] = []

    class FakeToolchain:
        def __init__(self, *_args, **_kwargs):
            pass

        def activate_adopted_containers(self):
            starter_calls.append("activate")

        def discover_all(self):
            validation = ToolchainValidationResult(True, "Pulsar2 9.0", "compatible", "ok", "fp", "first_conversion")
            return {
                "MaixCAM": ToolchainCapabilityReport("MaixCAM", "missing", detail="未准备"),
                "MaixCAM2": ToolchainCapabilityReport("MaixCAM2", "compatible", detail="兼容待采用"),
            }

        def to_status(self, report):
            return ToolchainStatus(report.device, report.state == "verified", "docker", "Pulsar2 9.0", "custom", "pulsar2:9", report.detail, state=report.state)

    def runner(command, _timeout):
        if command[:2] == ["docker", "version"]:
            return 0, "27.0"
        if command[:2] == ["wsl.exe", "-l"]:
            return 0, "NAME STATE VERSION\nUbuntu Running 2"
        return 1, ""

    service = EnvironmentProbeService(
        layout, AppSettings(data_root=str(layout.root)), runner=runner,
        python_discoverer=lambda *_args: [candidate],
        module_probe=lambda *_args: _modules(str(python)),
        toolchain_factory=FakeToolchain,
        annotation_factory=lambda *_args, **_kwargs: type("FakeAnnotation", (), {"probe": lambda self: _annotation(str(python))})(),
    )
    snapshot = service.probe(ProbePolicy(allow_start_adopted_container=False, persist_snapshot=True))
    assert starter_calls == []
    assert snapshot.stage("PT 解析") == "available"
    assert snapshot.stage("MaixCAM2 转换") == "compatible_pending"
    snapshot_path = service.snapshot_path
    assert snapshot_path
    assert snapshot_path.is_file()
    restored = service.load_last()
    assert restored is not None and restored.probe_id == snapshot.probe_id
    assert restored.system["platform"]
    assert "legacy_annotation" not in snapshot_path.read_text(encoding="utf-8")
    legacy = EnvironmentProbe._to_legacy(snapshot)
    assert legacy.stage_status["PT 解析"] == "available"
    assert legacy.toolchains["MaixCAM2"].state == "compatible"


def test_probe_policy_allows_only_explicit_adopted_activation(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root), prepared_devices=["MaixCAM2"])
    calls: list[str] = []

    class FakeToolchain:
        def __init__(self, *_args, **kwargs):
            self.settings = kwargs

        def activate_adopted_containers(self):
            calls.append("activate")

        def discover_all(self):
            return {"MaixCAM": ToolchainCapabilityReport("MaixCAM", "missing"), "MaixCAM2": ToolchainCapabilityReport("MaixCAM2", "missing")}

        def to_status(self, report):
            return ToolchainStatus(report.device, False, state=report.state)

    runner = lambda command, _timeout: (0, "27.0") if command[:2] == ["docker", "version"] else (1, "")
    service = EnvironmentProbeService(
        layout, settings, runner=runner,
        python_discoverer=lambda *_args: [], toolchain_factory=FakeToolchain,
        annotation_factory=lambda *_args, **_kwargs: type("FakeAnnotation", (), {"probe": lambda self: _annotation("")})(),
    )
    service.probe(ProbePolicy(allow_start_adopted_container=True, persist_snapshot=False))
    assert calls == ["activate"]


def test_preferred_device_marks_other_toolchain_unselected_without_docker(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root), preferred_device="MaixCAM2")
    service = EnvironmentProbeService(
        layout, settings,
        runner=lambda *_args: (-1, "docker missing"),
        python_discoverer=lambda *_args: [],
        annotation_factory=lambda *_args, **_kwargs: type("FakeAnnotation", (), {"probe": lambda self: _annotation("")})(),
    )
    snapshot = service.probe(ProbePolicy(persist_snapshot=False))
    assert snapshot.stage("MaixCAM 转换") == "unselected"
    assert snapshot.stage("MaixCAM2 转换") == "missing_toolchain"
