from __future__ import annotations

from pathlib import Path

from maix_yolo_converter.compatibility import (
    model_type_selection_errors,
    validate_onnx_conversion,
    validate_prepared_graph_outputs,
)
from maix_yolo_converter.onnx_utils import NodeInfo, OnnxInfo, TensorInfo


def _node(index: int, name: str, op_type: str, output: str) -> NodeInfo:
    return NodeInfo(index, name, op_type, [], [output])


def _yolov8_info(graph_outputs: list[str] | None = None) -> OnnxInfo:
    outputs = graph_outputs or ["output0"]
    nodes = [
        _node(0, "/model.22/cv2.0/cv2.0.2/Conv", "Conv", "box_head"),
        _node(1, "/model.22/cv3.0/cv3.0.2/Conv", "Conv", "class_head"),
        _node(2, "/model.22/dfl/conv/Conv", "Conv", "dfl"),
        _node(3, "/model.22/Concat_1", "Concat", "classes"),
        _node(4, "/model.22/Concat_2", "Concat", "boxes"),
        _node(5, "/model.22/Concat_3", "Concat", "output0"),
    ]
    return OnnxInfo(
        Path("best.onnx"),
        [TensorInfo("images", [1, 3, 480, 640], "FLOAT")],
        [TensorInfo(name, [1, 35, 6300], "FLOAT") for name in outputs],
        outputs,
        nodes,
        "pytorch",
        ["ai.onnx:17"],
    )


def _yolo26_info(scales: int = 3) -> OnnxInfo:
    nodes: list[NodeInfo] = []
    index = 0
    for branch in (2, 3):
        for scale in range(scales):
            name = (
                f"/model.23/one2one_cv{branch}.{scale}/"
                f"one2one_cv{branch}.{scale}.2/Conv"
            )
            nodes.append(_node(index, name, "Conv", f"{name}_output_0"))
            index += 1
    return OnnxInfo(
        Path("yolo26.onnx"),
        [TensorInfo("images", [1, 3, 480, 640], "FLOAT")],
        [TensorInfo("output0", [1, 35, 6300], "FLOAT")],
        ["output0"],
        nodes,
        "pytorch",
        ["ai.onnx:17"],
    )


def test_pt_model_type_mismatch_is_blocking() -> None:
    errors = model_type_selection_errors(
        "yolo26", "yolov8", "结构包含 C2f 检测头",
    )

    assert len(errors) == 1
    assert "模型类型不匹配" in errors[0]
    assert "YOLO26" in errors[0]
    assert "YOLOv8" in errors[0]


def test_yolov8_selected_as_yolo26_is_rejected_before_conversion() -> None:
    result = validate_onnx_conversion(
        _yolov8_info(), "yolo26", "MaixCAM2", "output0", "graph",
    )

    assert not result.compatible
    assert result.detected_yolo_type == "yolov8"
    assert any("模型类型不匹配" in error for error in result.errors)


def test_maixcam2_yolov8_uses_official_three_output_contract() -> None:
    result = validate_onnx_conversion(
        _yolov8_info(), "yolov8", "MaixCAM2", "output0", "graph",
    )

    assert result.compatible
    assert result.recommendation.output_names == ["classes", "boxes", "output0"]
    assert result.recommendation.expected_count == 3


def test_maixcam2_rejects_manual_output0_for_yolov8() -> None:
    result = validate_onnx_conversion(
        _yolov8_info(), "yolov8", "MaixCAM2", "output0", "manual",
    )

    assert not result.compatible
    assert any("手动 output_names" in error for error in result.errors)


def test_maixcam2_yolo26_requires_all_six_one2one_outputs() -> None:
    complete = validate_onnx_conversion(
        _yolo26_info(), "yolo26", "MaixCAM2", "", "auto",
    )
    incomplete = validate_onnx_conversion(
        _yolo26_info(scales=2), "yolo26", "MaixCAM2", "", "auto",
    )

    assert complete.compatible
    assert len(complete.recommendation.output_names) == 6
    assert not incomplete.compatible
    assert any("必须使用官方 6 输出节点方案" in error for error in incomplete.errors)
    assert any("已阻止回退" in error for error in incomplete.errors)


def test_prepared_maixcam2_graph_must_exactly_match_selected_outputs() -> None:
    selected = ["classes", "boxes", "output0"]
    valid = validate_prepared_graph_outputs(
        _yolov8_info(selected), "yolov8", "MaixCAM2", selected,
    )
    invalid = validate_prepared_graph_outputs(
        _yolov8_info(["output0"]), "yolov8", "MaixCAM2", selected,
    )

    assert valid == []
    assert any("正式图输出与所选官方节点不一致" in error for error in invalid)
