from __future__ import annotations

from pathlib import Path
import hashlib
from dataclasses import replace

import os
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from maix_yolo_converter.config import AppSettings, load_runtime_settings, load_settings
from maix_yolo_converter.env_utils import DockerContainer
from maix_yolo_converter.setup_models import EnvironmentSnapshot, PythonCandidate, ToolchainStatus
from maix_yolo_converter.storage import ProjectStorageLayout
from maix_yolo_converter.toolchain_setup import ToolchainManifestRegistry, ToolchainSetupService
from maix_yolo_converter.python_environment import PythonEnvironmentService


def _snapshot(layout: ProjectStorageLayout, *, maixcam=False, maixcam2=False, docker_path="R:\\DockerData"):
    return EnvironmentSnapshot(
        windows_version="Windows 11", system_drive="C:",
        python=PythonCandidate(Path("Q:/Python311/python.exe"), "test", "3.11.9", 64, True, "可用"),
        conversion_environment_ready=True, conversion_environment_path=layout.converter_env,
        docker_installed=True, docker_running=True, docker_version="27.0",
        docker_data_path=docker_path, docker_data_free_bytes=80 * 2**30, wsl2_ready=True,
        toolchains={
            "MaixCAM": ToolchainStatus("MaixCAM", maixcam, "docker", "tpu_mlir 1.28.1", "existing-tpu" if maixcam else ""),
            "MaixCAM2": ToolchainStatus("MaixCAM2", maixcam2, "docker", "Pulsar2 6.0", "existing-pulsar" if maixcam2 else ""),
        },
    )


def test_v16_to_v18_adds_portable_setup_fields(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    path = tmp_path / "settings.yaml"
    path.write_text("settings_version: 16\npython_executable: Z:\\missing\\python.exe\ndata_root: maix_yolo_data\n", encoding="utf-8")
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.python_executable == ""
    assert settings.conversion_python_executable == ""
    assert settings.environment_setup_completed is False
    assert settings.toolchain_containers["MaixCAM"]
    assert settings.toolchain_containers["MaixCAM2"]
    assert settings.toolchain_validations == {}


def test_v17_to_v18_adds_toolchain_validation_records(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    path.write_text("settings_version: 17\ntoolchain_versions:\n  MaixCAM: custom\n", encoding="utf-8")
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.toolchain_versions["MaixCAM"] == "custom"
    assert settings.toolchain_validations == {}


def test_v17_to_v18_preserves_custom_conversion_templates(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        "settings_version: 17\n"
        "templates:\n"
        "  pt_export_ultralytics: custom-export {input_model}\n"
        "  maixcam_docker: custom-converter {docker_onnx_path}\n",
        encoding="utf-8",
    )
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.templates.pt_export_ultralytics == "custom-export {input_model}"
    assert settings.templates.maixcam_docker == "custom-converter {docker_onnx_path}"


def test_runtime_settings_move_under_selected_data_root(tmp_path: Path, monkeypatch):
    project = tmp_path / "portable-app"; project.mkdir()
    data_root = tmp_path / "data-drive" / "maix_yolo_data"
    (project / "settings.yaml").write_text(
        f"settings_version: 16\ndata_root: '{data_root}'\ntheme_mode: day\n", encoding="utf-8",
    )
    monkeypatch.setenv("MAIX_YOLO_PROJECT_ROOT", str(project))
    monkeypatch.setenv("MAIX_YOLO_DATA_ROOT", str(data_root))
    settings, path = load_runtime_settings(project)
    assert path == data_root / "config" / "settings.yaml"
    assert path.is_file()
    assert settings.settings_version == 22
    assert settings.theme_mode == "day"


def test_setup_plan_uses_existing_local_image_without_download(tmp_path: Path, monkeypatch):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root), conversion_python_executable=str(tmp_path / "python.exe"))
    service = ToolchainSetupService(layout, settings)
    monkeypatch.setattr("maix_yolo_converter.toolchain_setup.list_docker_images", lambda: ["pulsar2:9.0"])
    snapshot = _snapshot(layout, maixcam2=False)
    item = service.build_plan(("MaixCAM2",), snapshot).items[0]
    assert item.action == "create"
    assert item.source_image == "pulsar2:9.0"
    assert item.download_bytes == 0


def test_setup_plan_starts_configured_stopped_container(tmp_path: Path, monkeypatch):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root), toolchain_containers={"MaixCAM": "saved", "MaixCAM2": "saved2"})
    service = ToolchainSetupService(layout, settings)
    monkeypatch.setattr("maix_yolo_converter.toolchain_setup.list_docker_images", lambda: [])
    monkeypatch.setattr(
        "maix_yolo_converter.toolchain_setup.docker_container",
        lambda name: DockerContainer("id", name, "pulsar2:7.0", "Exited (0)") if name == "saved2" else None,
    )
    item = service.build_plan(("MaixCAM2",), _snapshot(layout)).items[0]
    assert item.action == "reuse"
    assert item.container == "saved2"


def test_toolchain_manifest_is_fixed_and_hashable():
    registry = ToolchainManifestRegistry()
    maixcam = registry.get("MaixCAM")
    maixcam2 = registry.get("MaixCAM2")
    assert maixcam.image == "sophgo/tpuc_dev:v3.2"
    assert maixcam.image_digest.startswith("sha256:")
    assert maixcam.version == "tpu-mlir 1.28.1"
    assert maixcam2.version == "Pulsar2 6.0"
    assert "AX620E" in " ".join(maixcam2.validation_commands) or maixcam2.mount_target == "/workspace/data"
    assert len(registry.manifest_hash) == 64


def test_plan_only_prepares_selected_device(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    monkeypatch.setattr("maix_yolo_converter.toolchain_setup.list_docker_images", lambda: [])
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    service = ToolchainSetupService(layout, AppSettings(data_root=str(layout.root)))
    snapshot = replace(_snapshot(layout), system_drive="Z:")
    plan = service.build_plan(("MaixCAM",), snapshot)
    assert not plan.blockers
    assert [item.device for item in plan.items] == ["MaixCAM"]
    assert plan.items[0].action == "pull"
    assert all(item.device != "MaixCAM2" for item in plan.items)


def test_plan_reuses_existing_container_without_download(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    service = ToolchainSetupService(layout, AppSettings(data_root=str(layout.root)))
    plan = service.build_plan(("MaixCAM",), _snapshot(layout, maixcam=True))
    assert plan.items[0].action == "reuse"
    assert plan.total_download_bytes == 0


def test_plan_uses_local_image_for_compatible_unmanaged_container(tmp_path: Path):
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    service = ToolchainSetupService(layout, AppSettings(data_root=str(layout.root)))
    snapshot = _snapshot(layout, maixcam2=False)
    from maix_yolo_converter.setup_models import ToolchainStatus
    snapshot = replace(snapshot, toolchains={
        "MaixCAM": snapshot.toolchains["MaixCAM"],
        "MaixCAM2": ToolchainStatus(
            "MaixCAM2", False, "docker", "Pulsar2 7.0", "objective_poitra", "pulsar2:7.0",
            "发现兼容容器", "compatible", state="compatible", mount_safe=False,
        ),
    })
    plan = service.build_plan(("MaixCAM2",), snapshot)
    assert plan.items[0].action == "create"
    assert plan.items[0].source_image == "pulsar2:7.0"
    assert plan.total_download_bytes == 0


def test_plan_blocks_system_drive_storage(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAIX_YOLO_DATA_ROOT", raising=False)
    layout = ProjectStorageLayout.from_project(tmp_path, "C:/managed")
    service = ToolchainSetupService(layout, AppSettings(data_root=str(layout.root)))
    plan = service.build_plan(("MaixCAM2",), _snapshot(layout, docker_path="C:\\DockerDesktopWSL"))
    assert any("系统盘" in issue for issue in plan.blockers)


def test_requirements_lock_integrity_is_enforced(tmp_path: Path):
    lock = tmp_path / "requirements-converter.lock"
    lock.write_text("demo==1.0\n", encoding="utf-8")
    lock.with_name(lock.name + ".sha256").write_text("0" * 64 + "  requirements-converter.lock\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256"):
        PythonEnvironmentService._verify_lock(lock)


def test_distribution_launcher_and_templates_have_no_developer_paths():
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "launcher" / "MaixYoloConverterLauncher.cs",
        root / "start_converter.ps1", root / "start_converter.bat",
        root / "settings.yaml",
    ]
    text = "\n".join(path.read_text(encoding="utf-8-sig") for path in files)
    assert "Q:\\DeveloperOnly\\Conda" not in text
    assert "R:\\DeveloperOnly\\Project" not in text
    assert "C:\\Users\\Example\\DeveloperOnly" not in text
    assert "MAIX_YOLO_PYTHON" in text
    assert ".conda" in text and "environments.txt" in text
    assert "--diagnose-python" in text
    assert "-0p" in text and '"-3 -c' in text
    assert "PythonCore\\3.11" not in text
    assert "envs\\converter" in text or '"envs", "converter"' in text


def test_shipped_conversion_lock_matches_sidecar():
    root = Path(__file__).resolve().parents[1]
    lock = root / "requirements-converter.lock"
    expected = (root / "requirements-converter.lock.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == expected


def test_setup_dialog_has_no_default_device_and_four_steps(tmp_path: Path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    settings = AppSettings(data_root=str(layout.root))
    from maix_yolo_converter.presentation.setup_wizard import EnvironmentSetupDialog

    monkeypatch.setattr(EnvironmentSetupDialog, "_start_probe", lambda self: None)
    dialog = EnvironmentSetupDialog(layout, settings, layout.settings_file)
    dialog.resize(820, 620); dialog.show(); app.processEvents()
    assert dialog.stack.count() == 4
    assert not dialog.maixcam_check.isChecked()
    assert not dialog.maixcam2_check.isChecked()
    assert dialog.width() >= 820 and dialog.height() >= 620
    dialog.close()


def test_setup_dialog_paints_before_environment_probe_starts(tmp_path: Path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    layout = ProjectStorageLayout.from_project(tmp_path).ensure()
    observed = []

    def record_probe(self):
        observed.append((self.isVisible(), self.probe_summary.toPlainText()))

    from maix_yolo_converter.presentation.setup_wizard import EnvironmentSetupDialog
    monkeypatch.setattr(EnvironmentSetupDialog, "_start_probe", record_probe)
    dialog = EnvironmentSetupDialog(layout, AppSettings(data_root=str(layout.root)), layout.settings_file)
    dialog.open()
    assert dialog.isVisible()
    QTest.qWait(30); app.processEvents()
    assert observed and observed[0][0]
    assert "正在检测" in observed[0][1]
    dialog.close()
