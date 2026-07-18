from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import maix_yolo_converter.pt_inspection as inspection
from maix_yolo_converter.inspect_pt_model import RESULT_PREFIX
from maix_yolo_converter.pt_inspection import PtInspectionError, PtInspectionService
from maix_yolo_converter.runtime_modules import MODULE_GROUPS, ModuleStatus, PythonModuleSnapshot


def _snapshot(python: Path, missing: set[str] | None = None) -> PythonModuleSnapshot:
    missing = missing or set()
    return PythonModuleSnapshot(
        str(python), "3.13.7", 64,
        {"pt": tuple(ModuleStatus(item, item.import_name not in missing, "9.9") for item in MODULE_GROUPS["pt"])},
    )


def test_pt_inspection_uses_configured_python_and_supports_unicode_path(tmp_path: Path, monkeypatch):
    python = tmp_path / "Python Env" / "python.exe"; python.parent.mkdir(); python.write_bytes(b"")
    model = tmp_path / "扑克牌 模型.pt"; model.write_bytes(b"pt")
    monkeypatch.setattr(inspection, "probe_python_modules", lambda *_args, **_kwargs: _snapshot(python))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        payload = {"ok": True, "info": {
            "path": str(model), "names": ["card"], "nc": 1, "stride": [32],
            "task": "detect", "yolo_type": "yolov8", "raw_keys": [], "summary": {},
        }}
        return SimpleNamespace(returncode=0, stdout=RESULT_PREFIX + json.dumps(payload), stderr="")

    monkeypatch.setattr(inspection.subprocess, "run", run)
    result = PtInspectionService(python, tmp_path).inspect(model)
    assert calls[0][0][0] == str(python)
    assert calls[0][0][-1] == str(model)
    assert result.names == ["card"]


def test_pt_inspection_blocks_before_load_when_dill_is_missing(tmp_path: Path, monkeypatch):
    python = tmp_path / "python.exe"; python.write_bytes(b"")
    model = tmp_path / "model.pt"; model.write_bytes(b"pt")
    monkeypatch.setattr(inspection, "probe_python_modules", lambda *_args, **_kwargs: _snapshot(python, {"dill"}))
    monkeypatch.setattr(inspection.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("must not load model"))
    with pytest.raises(PtInspectionError) as caught:
        PtInspectionService(python, tmp_path).inspect(model)
    assert caught.value.failure.missing_modules == ("dill",)
    assert caught.value.failure.repairable is True


def test_pt_inspection_does_not_auto_install_unknown_model_module(tmp_path: Path, monkeypatch):
    python = tmp_path / "python.exe"; python.write_bytes(b"")
    model = tmp_path / "model.pt"; model.write_bytes(b"pt")
    monkeypatch.setattr(inspection, "probe_python_modules", lambda *_args, **_kwargs: _snapshot(python))
    payload = {
        "ok": False, "error_kind": "missing_module", "missing_module": "private_training_package",
        "message": "No module named private_training_package",
    }
    monkeypatch.setattr(inspection.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(
        returncode=2, stdout=RESULT_PREFIX + json.dumps(payload), stderr="",
    ))
    with pytest.raises(PtInspectionError) as caught:
        PtInspectionService(python, tmp_path).inspect(model)
    assert caught.value.failure.repairable is False
    assert "不会自动安装" in str(caught.value)
