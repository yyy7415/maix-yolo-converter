from pathlib import Path

import onnx
from onnx import TensorProto, helper

from maix_yolo_converter.onnx_utils import NodeInfo, OnnxInfo, TensorInfo, parse_onnx
from maix_yolo_converter.recommender import recommend_outputs
from tests.helpers import create_yolo26_like_onnx, create_yolov8_like_onnx


def test_recommend_yolov8_official_nodes_for_both_devices(tmp_path: Path):
    info = parse_onnx(create_yolov8_like_onnx(tmp_path / "yolov8.onnx"))

    maixcam = recommend_outputs(info, "yolov8", "MaixCAM")
    maixcam2 = recommend_outputs(info, "yolov8", "MaixCAM2")

    assert maixcam.output_names == [
        "/model.22/dfl/conv/Conv_output_0",
        "/model.22/Sigmoid_output_0",
    ]
    assert maixcam.scheme == "方案二"
    assert maixcam2.output_names == [
        "/model.22/Concat_1_output_0",
        "/model.22/Concat_2_output_0",
        "output0",
    ]
    assert maixcam2.scheme == "方案一"

    maixcam_fallback = recommend_outputs(info, "yolov8", "MaixCAM", scheme="方案一")
    assert maixcam_fallback.output_names == maixcam2.output_names
    assert maixcam_fallback.scheme == "方案一"


def test_recommend_yolo11_uses_model_23_structure(tmp_path: Path):
    path = create_yolov8_like_onnx(tmp_path / "yolo11.onnx")
    model = onnx.load(str(path))
    for node in model.graph.node:
        node.name = node.name.replace("/model.22", "/model.23")
        for index, value in enumerate(node.input):
            node.input[index] = value.replace("/model.22", "/model.23")
        for index, value in enumerate(node.output):
            node.output[index] = value.replace("/model.22", "/model.23")
    onnx.save(model, str(path))
    info = parse_onnx(path)

    maixcam = recommend_outputs(info, "yolo11", "MaixCAM")
    maixcam2 = recommend_outputs(info, "yolo11", "MaixCAM2")

    assert maixcam.output_names == [
        "/model.23/dfl/conv/Conv_output_0",
        "/model.23/Sigmoid_output_0",
    ]
    assert maixcam2.output_names == [
        "/model.23/Concat_output_0",
        "/model.23/Concat_1_output_0",
        "/model.23/Concat_2_output_0",
    ]


def test_recommend_yolo26_only_uses_six_terminal_one2one_convs(tmp_path: Path):
    path = create_yolo26_like_onnx(tmp_path / "yolo26.onnx")
    model = onnx.load(str(path))
    inner = helper.make_node(
        "Conv", inputs=["images"], outputs=["/model.23/one2one_cv2.0/inner/Conv_output_0"],
        name="/model.23/one2one_cv2.0/inner/Conv",
    )
    model.graph.node.insert(0, inner)
    onnx.save(model, str(path))

    result = recommend_outputs(parse_onnx(path), "yolo26", "MaixCAM")

    assert len(result.output_names) == 6
    assert all(".2/Conv_output_0" in name for name in result.output_names)
    assert "inner" not in result.output_text


def test_yolov5_prefers_three_graph_outputs():
    outputs = [TensorInfo(f"detect_{index}", [1, 3, 1, 1], "FLOAT") for index in range(3)]
    nodes = [NodeInfo(index, f"/model.24/m.{index}/Conv", "Conv", ["x"], [output.name]) for index, output in enumerate(outputs)]
    info = OnnxInfo(Path("yolov5.onnx"), [], outputs, [o.name for o in outputs], nodes)

    result = recommend_outputs(info, "yolov5", "MaixCAM")

    assert result.output_names == ["detect_0", "detect_1", "detect_2"]
    assert result.scheme == "graph outputs"


def test_yolov5_falls_back_to_three_detect_convs():
    nodes = [
        NodeInfo(index, f"/model.24/m.{index}/Conv", "Conv", ["x"], [f"head_{index}"])
        for index in range(3)
    ]
    info = OnnxInfo(Path("yolov5.onnx"), [], [], [], nodes)

    result = recommend_outputs(info, "yolov5", "MaixCAM2")

    assert result.output_names == ["head_0", "head_1", "head_2"]
    assert result.scheme == "Detect Conv 回退"
    assert result.warning


def test_incomplete_yolov8_does_not_return_partial_nodes(tmp_path: Path):
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 224, 320])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 56, 1470])
    node = helper.make_node("Conv", ["images"], ["/model.22/dfl/conv/Conv_output_0"], name="/model.22/dfl/conv/Conv")
    final = helper.make_node("Identity", ["/model.22/dfl/conv/Conv_output_0"], ["output0"])
    path = tmp_path / "incomplete.onnx"
    onnx.save(helper.make_model(helper.make_graph([node, final], "incomplete", [x], [y])), str(path))

    result = recommend_outputs(parse_onnx(path), "yolov8", "MaixCAM")

    assert result.output_names == []
    assert result.expected_count == 2
    assert "仅匹配到 1 个" in result.warning
