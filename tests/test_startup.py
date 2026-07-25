from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from maix_yolo_converter import bootstrap


def test_fast_runtime_probe_does_not_import_torch() -> None:
    commands: list[list[str]] = []
    original = bootstrap.subprocess.run

    def fake_run(command, **_kwargs):
        commands.append(command)
        payload = {
            "python": command[0],
            "version": "3.14.2",
            "bits": 64,
            "missing_modules": [],
            "torch_version": "",
            "cuda_available": False,
            "cuda_devices": [],
            "basic_valid": True,
            "runtime_ready": True,
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    bootstrap.subprocess.run = fake_run
    try:
        result = bootstrap.inspect_runtime(Path(sys.executable), include_accelerator=False)
    finally:
        bootstrap.subprocess.run = original

    assert result["runtime_ready"]
    assert commands
    assert "import torch" not in commands[0][-1]


def test_full_runtime_probe_keeps_accelerator_detection_for_setup() -> None:
    commands: list[list[str]] = []
    original = bootstrap.subprocess.run

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "python": command[0],
                "version": "3.14.2",
                "bits": 64,
                "missing_modules": [],
                "torch_version": "2.11",
                "cuda_available": True,
                "cuda_devices": ["GPU"],
                "basic_valid": True,
                "runtime_ready": True,
            }),
            stderr="",
        )

    bootstrap.subprocess.run = fake_run
    try:
        bootstrap.inspect_runtime(Path(sys.executable), include_accelerator=True)
    finally:
        bootstrap.subprocess.run = original

    assert "import torch" in commands[0][-1]


def test_fast_startup_reuses_cached_accelerator_metadata() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        config = root / "config"
        config.mkdir()
        config.joinpath("bootstrap.json").write_text(
            json.dumps({
                "conversion_python": sys.executable,
                "torch_version": "2.11.0+cu128",
                "cuda_available": True,
                "cuda_devices": ["RTX"],
            }),
            encoding="utf-8",
        )
        merged = bootstrap.merge_cached_accelerator(
            root,
            Path(sys.executable),
            {
                "python": sys.executable,
                "runtime_ready": True,
                "torch_version": "",
                "cuda_available": False,
                "cuda_devices": [],
            },
        )

    assert merged["torch_version"] == "2.11.0+cu128"
    assert merged["cuda_available"] is True
    assert merged["cuda_devices"] == ["RTX"]


def test_application_icon_assets_are_packaged() -> None:
    root = Path(__file__).parents[1]
    assets = root / "src" / "maix_yolo_converter" / "presentation" / "assets"
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")

    assert (assets / "app_icon.png").stat().st_size > 10_000
    assert (assets / "app_icon.ico").stat().st_size > 10_000
    assert '"app_icon.png", "app_icon.ico"' in pyproject
