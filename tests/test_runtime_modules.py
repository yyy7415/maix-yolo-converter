from maix_yolo_converter.runtime_modules import MODULE_GROUPS, requirements_for_groups


def test_module_groups_cover_all_application_stages():
    assert {"gui", "onnx", "pt", "training", "analysis", "annotation", "optional"} <= set(MODULE_GROUPS)
    pt = {item.import_name for item in MODULE_GROUPS["pt"]}
    assert {"torch", "torchvision", "ultralytics", "dill", "PIL", "cv2", "yaml"} <= pt
    annotation = {item.import_name for item in MODULE_GROUPS["annotation"]}
    assert {"transformers", "safetensors", "ctranslate2", "sentencepiece"} <= annotation


def test_conversion_requirements_are_deduplicated_by_import_name():
    items = requirements_for_groups(("gui", "onnx", "pt"))
    names = [item.import_name for item in items]
    assert len(names) == len(set(names))
    assert "PySide6.QtCharts" in names
