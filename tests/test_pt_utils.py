from pathlib import Path

from maix_yolo_converter.pt_utils import _extract_metadata, infer_yolo_type, infer_yolo_type_from_model, parse_pt


class FakeModel:
    names = {0: "cat", 1: "dog"}
    nc = 2
    stride = [8, 16, 32]
    task = "detect"
    yaml = {"backbone": "yolov8"}


class FakeStructuredModel:
    def __init__(self, module_names, yaml=None):
        self.yaml = yaml or {}
        self._modules = [type(name, (), {"__module__": "ultralytics.nn.modules.block"})() for name in module_names]

    def modules(self):
        yield self
        yield from self._modules


def test_extract_metadata_from_mock_checkpoint():
    metadata, keys = _extract_metadata({"model": FakeModel(), "epoch": 1})
    assert "model" in keys
    assert metadata["names"] == {0: "cat", 1: "dog"}
    assert metadata["nc"] == 2
    assert metadata["task"] == "detect"


def test_infer_yolo_type_from_filename_and_metadata():
    assert infer_yolo_type("best_yolo11n.pt") is None
    assert infer_yolo_type("best.pt", {"yaml": {"backbone": [["-1", 1, "C2f", [128]]]}}) == "yolov8"
    assert infer_yolo_type("model_yolo26.pt") is None


def test_infer_yolo_type_from_structure_not_path():
    assert infer_yolo_type(r"R:\fixtures\yolov8\best.pt", {}) is None


def test_infer_yolo_type_from_mock_model_structures():
    assert infer_yolo_type_from_model(FakeStructuredModel(["Conv", "C2f", "Detect"]))[0] == "yolov8"
    assert infer_yolo_type_from_model(FakeStructuredModel(["Conv", "C3", "Detect"], {"anchors": [[10, 13]]}))[0] == "yolov5"
    assert infer_yolo_type_from_model(FakeStructuredModel(["Conv", "C3k2", "C2PSA", "Detect"]))[0] == "yolo11"
    assert infer_yolo_type_from_model(FakeStructuredModel(["Conv", "one2one_cv2", "one2one_cv3", "Detect"]))[0] == "yolo26"


def test_parse_pt_mock_checkpoint(tmp_path: Path):
    import torch

    path = tmp_path / "best_yolov5.pt"
    torch.save({"names": {0: "cat", 1: "dog"}, "nc": 2, "stride": [8, 16, 32], "task": "detect"}, path)
    info = parse_pt(path)
    assert info.names == ["cat", "dog"]
    assert info.nc == 2
    assert info.stride == [8.0, 16.0, 32.0]
    assert info.task == "detect"
    assert info.yolo_type is None
