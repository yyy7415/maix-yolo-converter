from pathlib import Path

from tests.helpers import create_tiny_onnx
from maix_yolo_converter.onnx_utils import filter_nodes, infer_input_hw, parse_onnx


def test_parse_onnx_inputs_outputs(tmp_path: Path):
    path = create_tiny_onnx(tmp_path / "tiny.onnx")
    info = parse_onnx(path)
    assert info.inputs[0].name == "images"
    assert info.inputs[0].shape == [1, 3, 224, 320]
    assert info.outputs[0].name == "output0"
    assert info.candidate_output_names == ["output0"]
    assert infer_input_hw(info, 1, 1) == (320, 224)


def test_parse_onnx_nodes_and_search(tmp_path: Path):
    path = create_tiny_onnx(tmp_path / "tiny.onnx")
    info = parse_onnx(path)
    assert len(info.nodes) == 2
    assert info.nodes[0].name == "copy_input"
    assert info.nodes[1].op_type == "Relu"
    assert filter_nodes(info.nodes, "detect relu") == [info.nodes[1]]
    assert filter_nodes(info.nodes, "output0") == [info.nodes[1]]
