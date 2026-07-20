from pathlib import Path

from tests.helpers import create_yolo26_like_onnx, create_yolov8_like_onnx
from maix_yolo_converter.config import AppSettings, DEFAULT_PT_EXPORT_ULTRALYTICS, DEFAULT_PT_EXPORT_YOLOV5, load_settings
from maix_yolo_converter.onnx_utils import parse_onnx
from maix_yolo_converter.yolo_infer import infer_yolo_type_from_onnx
from maix_yolo_converter.yolo_infer import infer_yolo_type_from_text


def test_settings_v4_python_fields(tmp_path: Path):
    path = tmp_path / "settings.yaml"
    path.write_text("settings_version: 2\nconda_env: joker\ntemplates: {}\n", encoding="utf-8")
    settings = load_settings(path)
    assert settings.settings_version == 22
    assert settings.theme_mode == "night"
    assert settings.python_executable == ""
    assert settings.conversion_python_executable == ""
    assert settings.available_conda_envs == []


def test_pt_export_templates_use_python_executable():
    s = AppSettings()
    assert "{python_executable}" in s.templates.pt_export_yolov5
    assert "{python_executable}" in s.templates.pt_export_ultralytics
    assert s.templates.pt_export_yolov5 == DEFAULT_PT_EXPORT_YOLOV5
    assert s.templates.pt_export_ultralytics == DEFAULT_PT_EXPORT_ULTRALYTICS


def test_infer_yolo_type_from_onnx_yolo26(tmp_path: Path):
    info = parse_onnx(create_yolo26_like_onnx(tmp_path / "model.onnx"))
    assert infer_yolo_type_from_onnx(info) == "yolo26"


def test_infer_yolo_type_from_onnx_yolov8_structure(tmp_path: Path):
    info = parse_onnx(create_yolov8_like_onnx(tmp_path / "best.onnx"))
    assert infer_yolo_type_from_onnx(info) == "yolov8"


def test_infer_yolo_type_from_text_does_not_accept_yolo12():
    assert infer_yolo_type_from_text("exported yolov12 model") is None
