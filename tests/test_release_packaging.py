from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_public_release_metadata_and_license_are_consistent():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    package = (ROOT / "src" / "maix_yolo_converter" / "__init__.py").read_text(encoding="utf-8")
    project_version = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject).group(1)
    package_version = re.search(r'__version__\s*=\s*"([^"]+)"', package).group(1)
    assert project_version == package_version == "0.2.3"
    assert 'requires-python = ">=3.10"' in pyproject
    assert '"PySide6>=6.11.1"' in pyproject
    assert '"onnx>=1.22.0"' in pyproject
    assert 'license = { file = "LICENSE" }' in pyproject
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in license_text
    assert "Version 3, 19 November 2007" in license_text
    for name in ("THIRD_PARTY_NOTICES.md", "SECURITY.md", "CHANGELOG.md"):
        assert (ROOT / name).is_file()


@pytest.mark.skipif(os.name != "nt", reason="The release builder targets Windows")
def test_release_stage_is_small_and_contains_no_models_or_data(tmp_path: Path):
    release_root = tmp_path / "release"
    result = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(ROOT / "scripts" / "build_release.ps1"),
            "-Version", "0.2.3", "-ReleaseRoot", str(release_root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    stage = release_root / "stage"
    manifest = json.loads((stage / "release-manifest.json").read_text(encoding="utf-8-sig"))
    assert manifest["version"] == "0.2.3"
    assert manifest["includes_python"] is False
    assert manifest["includes_models"] is False
    assert manifest["includes_toolchains"] is False
    assert (stage / "MaixYoloConverter.exe").stat().st_size < 256 * 1024
    assert (stage / "src" / "maix_yolo_converter" / "main.py").is_file()
    assert not list(stage.rglob("*.egg-info"))
    assert sum(path.stat().st_size for path in stage.rglob("*") if path.is_file()) < 5 * 1024 * 1024
    forbidden = {".pt", ".onnx", ".mlir", ".cvimodel", ".axmodel", ".npz", ".jpg"}
    assert not [path for path in stage.rglob("*") if path.is_file() and path.suffix.lower() in forbidden]
    png_files = [
        path.relative_to(stage).as_posix()
        for path in stage.rglob("*.png")
    ]
    assert png_files == ["src/maix_yolo_converter/presentation/assets/app_icon.png"]


def test_installer_enforces_non_system_drive_and_release_workflow_is_guarded():
    installer = (ROOT / "installer" / "MaixYoloConverter.iss").read_text(encoding="utf-8")
    assert "GetDriveType" in installer
    assert "CompareText(Drive, SystemDrive) <> 0" in installer
    assert "PrepareToInstall" in installer
    assert "PrivilegesRequired=lowest" in installer
    assert "recursesubdirs" in installer

    workflow_path = ROOT / ".github" / "workflows" / "release.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    triggers = workflow["on"] if "on" in workflow else workflow[True]
    assert "push" in triggers and "workflow_dispatch" in triggers
    jobs = workflow["jobs"]
    assert jobs["compatibility"]["strategy"]["matrix"]["python-version"] == ["3.10", "3.11", "3.12", "3.13", "3.14"]
    commands = "\n".join(
        step.get("run", "")
        for job in jobs.values()
        for step in job["steps"]
    )
    assert "privacy_scan.ps1" in commands
    assert "python -m pytest" in commands
    assert "test_installer.ps1" in commands
    assert "--prerelease" in commands


def test_windows_ci_runs_full_validation_and_installer_smoke():
    workflow_path = ROOT / ".github" / "workflows" / "ci.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert jobs["compatibility"]["strategy"]["matrix"]["python-version"] == ["3.10", "3.11", "3.12", "3.13", "3.14"]
    assert jobs["package"]["needs"] == "compatibility"
    commands = "\n".join(
        step.get("run", "")
        for job in jobs.values()
        for step in job["steps"]
    )
    for required in (
        "requirements-converter.lock", "python -m pytest", "compileall",
        "pip check", "privacy_scan.ps1", "build_installer.ps1", "test_installer.ps1",
    ):
        assert required in commands
