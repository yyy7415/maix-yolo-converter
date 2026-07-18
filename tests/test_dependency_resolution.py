from __future__ import annotations

import json
from pathlib import Path

import pytest

from maix_yolo_converter.dependency_resolution import (
    BINARY_PIP_FLAGS,
    DependencyResolutionRequest,
    build_binary_install_command,
    write_resolved_environment_manifest,
)
from maix_yolo_converter.annotation.dependencies import annotation_install_args


def test_requirements_template_uses_ranges_not_patch_locks():
    root = Path(__file__).resolve().parents[1]
    lines = (root / "requirements-converter.lock").read_text(encoding="utf-8").splitlines()
    requirements = [line for line in lines if line and not line.startswith("#") and not line.startswith("--")]
    assert requirements
    assert all("==" not in line for line in requirements)


def test_binary_install_command_for_requirements_file_contains_wheel_guards(tmp_path: Path):
    request = DependencyResolutionRequest(
        Path("Q:/Python314/python.exe"), requirements_file=tmp_path / "requirements-converter.lock"
    )
    command = build_binary_install_command(request)
    assert command[:3] == [str(request.python_executable), "-m", "pip"]
    assert command[3] == "install"
    assert all(flag in command for flag in BINARY_PIP_FLAGS)
    assert command[-2:] == ["-r", str(request.requirements_file)]


def test_binary_install_command_rejects_ambiguous_request():
    with pytest.raises(ValueError):
        build_binary_install_command(DependencyResolutionRequest(Path("python.exe")))


def test_annotation_install_command_uses_binary_only_resolution():
    args = annotation_install_args()
    assert "--only-binary=:all:" in args
    assert "--prefer-binary" in args
    assert "torch>=2.7.1" in args
    assert "torchvision>=0.22.1" in args


def test_resolved_manifest_is_atomic_and_records_packages(tmp_path: Path):
    manifest = write_resolved_environment_manifest(
        tmp_path, Path(__file__).resolve().parents[1] / "does-not-run-python.exe", "a" * 64,
        ("numpy==2.5.1", "torch==2.13.0+cpu"),
    )
    assert manifest.path.is_file()
    assert not manifest.path.with_suffix(".json.tmp").exists()
    payload = json.loads(manifest.path.read_text(encoding="utf-8"))
    assert payload["resolution_mode"] == "dynamic-wheel"
    assert payload["template_sha256"] == "a" * 64
    assert payload["packages"] == ["numpy==2.5.1", "torch==2.13.0+cpu"]
