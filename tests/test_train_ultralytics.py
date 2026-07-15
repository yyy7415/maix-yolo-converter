from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from maix_yolo_converter.train_ultralytics import build_parser, main, run_training


def test_train_wrapper_passes_all_parameters_and_windows_paths(tmp_path: Path):
    model = tmp_path / "model files" / "yolov8n.pt"
    data = tmp_path / "data files" / "data.yaml"
    project = tmp_path / "training outputs"
    model.parent.mkdir(); model.write_bytes(b"model")
    data.parent.mkdir(); data.write_text("path: .\n", encoding="utf-8")
    calls = {}

    class FakeYOLO:
        def __init__(self, path, task):
            calls["init"] = (path, task)

        def train(self, **kwargs):
            calls["train"] = kwargs
            return SimpleNamespace(save_dir=project / "001")

    args = build_parser().parse_args([
        "--model", str(model), "--data", str(data), "--imgsz", "320",
        "--epochs", "7", "--batch", "16", "--device", "0,1",
        "--workers", "12", "--patience", "8", "--project", str(project), "--name", "001",
    ])
    run_training(args, FakeYOLO)

    assert calls["init"] == (str(model.resolve()), "detect")
    assert calls["train"] == {
        "data": str(data.resolve()), "imgsz": 320, "epochs": 7, "batch": 16,
        "device": "0,1", "workers": 12, "patience": 8, "project": str(project.resolve()),
        "name": "001", "exist_ok": True,
    }


def test_train_wrapper_returns_nonzero_with_chinese_summary(tmp_path: Path, capsys):
    rc = main([
        "--model", str(tmp_path / "missing.pt"), "--data", str(tmp_path / "missing.yaml"),
        "--imgsz", "320", "--epochs", "1", "--batch", "1", "--device", "cpu",
        "--workers", "0", "--patience", "5", "--project", str(tmp_path), "--name", "001",
    ])
    assert rc == 1
    assert "训练模型不存在" in capsys.readouterr().err
