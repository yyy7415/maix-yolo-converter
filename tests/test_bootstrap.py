from __future__ import annotations

import json
from pathlib import Path

import pytest

from maix_yolo_converter import bootstrap
from maix_yolo_converter.config import AppSettings, _apply_bootstrap_runtime


def _runtime(path: Path, *, cuda: bool = True) -> dict[str, object]:
    return {
        "python": str(path), "version": "3.11.15", "bits": 64,
        "basic_valid": True, "runtime_ready": True, "missing_modules": [],
        "torch_version": "2.5.1+cu121", "cuda_available": cuda,
        "cuda_devices": ["NVIDIA GeForce RTX 4060 Laptop GPU"] if cuda else [],
    }


@pytest.mark.parametrize(
    ("version", "bits", "expected"),
    [
        ((3, 10), 64, False),
        ((3, 11), 64, True),
        ((3, 12), 64, True),
        ((3, 13), 64, True),
        ((3, 14), 64, True),
        ((4, 0), 64, True),
        ((3, 14), 32, False),
    ],
)
def test_supported_python_version_boundary(version, bits, expected):
    assert bootstrap._is_supported_python(version, bits) is expected


def test_complete_existing_runtime_is_adopted_without_creating_venv(tmp_path: Path, monkeypatch):
    base = tmp_path / "conda" / "python.exe"
    data = tmp_path / "data"
    calls: dict[str, object] = {}
    monkeypatch.setattr(bootstrap, "inspect_runtime", lambda path: _runtime(Path(path)))
    monkeypatch.setattr(bootstrap, "persist_runtime", lambda root, info, mode, source, lock_hash="": calls.update(persist=(root, mode, source)))
    monkeypatch.setattr(bootstrap, "_launch", lambda python, project, root, mode, source, info: calls.update(launch=(python, mode, source)))

    class ForbiddenWindow:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("完整环境不应进入 venv 创建界面")

    monkeypatch.setattr(bootstrap, "BootstrapWindow", ForbiddenWindow)
    result = bootstrap.main([
        "--project-root", str(tmp_path), "--data-root", str(data),
        "--base-python", str(base), "--source", "Conda environments.txt",
    ])
    assert result == 0
    assert calls["persist"][1] == "adopted"
    assert calls["launch"][0] == base
    assert calls["launch"][1] == "adopted"


def test_dry_run_reports_reuse_without_writing_or_launching(tmp_path: Path, monkeypatch, capsys):
    base = tmp_path / "python.exe"
    monkeypatch.setattr(bootstrap, "inspect_runtime", lambda path: _runtime(Path(path)) if Path(path) == base else {"runtime_ready": False})
    monkeypatch.setattr(bootstrap, "persist_runtime", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("dry-run 不应写配置")))
    monkeypatch.setattr(bootstrap, "_launch", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("dry-run 不应启动 GUI")))
    result = bootstrap.main([
        "--project-root", str(tmp_path), "--data-root", str(tmp_path / "data"),
        "--base-python", str(base), "--dry-run",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["action"] == "reuse_existing"
    assert payload["selected"] == str(base)


def test_bootstrap_runtime_autofills_cuda_training_path_but_never_overwrites(tmp_path: Path):
    python = tmp_path / "conda" / "python.exe"
    python.parent.mkdir(); python.write_bytes(b"python")
    settings_path = tmp_path / "data" / "config" / "settings.yaml"
    settings_path.parent.mkdir(parents=True)
    (settings_path.parent / "bootstrap.json").write_text(json.dumps({
        "conversion_python": str(python), "environment_mode": "adopted",
        "source": "Conda environments.txt", "python_version": "3.11.15",
        "torch_version": "2.5.1+cu121", "cuda_available": True,
        "cuda_devices": ["RTX 4060"], "validated_at": "now",
    }), encoding="utf-8")
    settings = AppSettings(python_executable="")
    assert _apply_bootstrap_runtime(settings, settings_path)
    assert settings.conversion_python_executable == str(python)
    assert settings.python_executable == str(python)
    assert settings.setup_state["runtime"]["conversion_environment_mode"] == "adopted"

    existing = AppSettings(python_executable=str(tmp_path / "custom-python.exe"))
    _apply_bootstrap_runtime(existing, settings_path)
    assert existing.python_executable.endswith("custom-python.exe")
