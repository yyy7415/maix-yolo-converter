from pathlib import Path

import onnx
from onnx import TensorProto, helper

from maix_yolo_converter.onnx_scheme1 import prepare_three_scale_scheme1_onnx
from maix_yolo_converter.onnx_utils import parse_onnx
from maix_yolo_converter.recommender import recommend_outputs


def create_terminal_head_onnx(path: Path) -> Path:
    image = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 224, 320])
    final = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 56, 1470])
    nodes = []
    terminal_outputs = []
    for branch in (2, 3):
        for scale in range(3):
            output = f"/model.22/cv{branch}.{scale}/cv{branch}.{scale}.2/Conv_output_0"
            nodes.append(helper.make_node(
                "Conv", ["images"], [output],
                name=f"/model.22/cv{branch}.{scale}/cv{branch}.{scale}.2/Conv",
            ))
            terminal_outputs.append(output)
    dfl = "/model.22/dfl/conv/Conv_output_0"
    sigmoid = "/model.22/Sigmoid_output_0"
    nodes.extend([
        helper.make_node("Conv", [terminal_outputs[0]], [dfl], name="/model.22/dfl/conv/Conv"),
        helper.make_node("Sigmoid", [terminal_outputs[3]], [sigmoid], name="/model.22/Sigmoid"),
        helper.make_node("Concat", [dfl, sigmoid], ["output0"], name="/model.22/Concat_3", axis=1),
    ])
    onnx.save(helper.make_model(helper.make_graph(nodes, "head", [image], [final])), str(path))
    return path


def test_scheme1_copy_adds_three_scale_outputs_without_modifying_source(tmp_path: Path):
    source = create_terminal_head_onnx(tmp_path / "source.onnx")
    before = source.read_bytes()
    target = tmp_path / "output" / "model.onnx"

    prepared = prepare_three_scale_scheme1_onnx(source, target)
    result = recommend_outputs(parse_onnx(target), "yolov8", "MaixCAM", scheme="方案一")

    assert prepared is not None
    assert source.read_bytes() == before
    assert result.output_names == [
        "/maix_scheme1/scale_0/Concat_output_0",
        "/maix_scheme1/scale_1/Concat_output_0",
        "/maix_scheme1/scale_2/Concat_output_0",
    ]
    assert "output0" not in result.output_names
