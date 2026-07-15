from pathlib import Path

import onnx
from onnx import TensorProto, helper


def create_tiny_onnx(path: Path) -> Path:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 224, 320])
    mid = helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, 3, 224, 320])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 25200, 85])
    node1 = helper.make_node("Identity", inputs=["images"], outputs=["hidden"], name="copy_input")
    node2 = helper.make_node("Relu", inputs=["hidden"], outputs=["output0"], name="detect_head")
    graph = helper.make_graph([node1, node2], "tiny", [x], [y], value_info=[mid])
    model = helper.make_model(graph, producer_name="tests")
    onnx.save(model, str(path))
    return path


def create_yolo26_like_onnx(path: Path) -> Path:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 224, 320])
    outputs = []
    nodes = []
    names = [
        "/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0",
        "/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0",
        "/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0",
        "/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0",
        "/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0",
        "/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0",
    ]
    prev = "images"
    for idx, out in enumerate(names):
        nodes.append(helper.make_node("Conv", inputs=[prev], outputs=[out], name=out.removesuffix("_output_0")))
        outputs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 1, 1, 1]))
        prev = out
    graph = helper.make_graph(nodes, "yolo26", [x], outputs)
    model = helper.make_model(graph, producer_name="tests")
    onnx.save(model, str(path))
    return path


def create_yolov8_like_onnx(path: Path) -> Path:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 480, 640])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 56, 6300])
    nodes = [
        helper.make_node("Conv", inputs=["images"], outputs=["/model.22/cv2.0/Conv_output_0"], name="/model.22/cv2.0/Conv"),
        helper.make_node("Reshape", inputs=["/model.22/cv2.0/Conv_output_0"], outputs=["/model.22/Reshape_output_0"], name="/model.22/Reshape"),
        helper.make_node("Conv", inputs=["images"], outputs=["/model.22/cv2.1/Conv_output_0"], name="/model.22/cv2.1/Conv"),
        helper.make_node("Reshape", inputs=["/model.22/cv2.1/Conv_output_0"], outputs=["/model.22/Reshape_1_output_0"], name="/model.22/Reshape_1"),
        helper.make_node("Conv", inputs=["images"], outputs=["/model.22/cv2.2/Conv_output_0"], name="/model.22/cv2.2/Conv"),
        helper.make_node("Reshape", inputs=["/model.22/cv2.2/Conv_output_0"], outputs=["/model.22/Reshape_2_output_0"], name="/model.22/Reshape_2"),
        helper.make_node("Concat", inputs=["/model.22/Reshape_output_0", "/model.22/Reshape_1_output_0", "/model.22/Reshape_2_output_0"], outputs=["/model.22/Concat_output_0"], name="/model.22/Concat"),
        helper.make_node("Conv", inputs=["images"], outputs=["/model.22/cv3.0/Conv_output_0"], name="/model.22/cv3.0/Conv"),
        helper.make_node("Conv", inputs=["images"], outputs=["/model.22/cv3.1/Conv_output_0"], name="/model.22/cv3.1/Conv"),
        helper.make_node("Conv", inputs=["images"], outputs=["/model.22/cv3.2/Conv_output_0"], name="/model.22/cv3.2/Conv"),
        helper.make_node("Concat", inputs=["/model.22/cv3.0/Conv_output_0", "/model.22/cv3.1/Conv_output_0", "/model.22/cv3.2/Conv_output_0"], outputs=["/model.22/Concat_1_output_0"], name="/model.22/Concat_1"),
        helper.make_node("Softmax", inputs=["/model.22/Concat_output_0"], outputs=["/model.22/dfl/Softmax_output_0"], name="/model.22/dfl/Softmax"),
        helper.make_node("Conv", inputs=["/model.22/dfl/Softmax_output_0"], outputs=["/model.22/dfl/conv/Conv_output_0"], name="/model.22/dfl/conv/Conv"),
        helper.make_node("Sigmoid", inputs=["/model.22/cv3.2/Conv_output_0"], outputs=["/model.22/Sigmoid_output_0"], name="/model.22/Sigmoid"),
        helper.make_node("Concat", inputs=["/model.22/dfl/conv/Conv_output_0"], outputs=["/model.22/Concat_2_output_0"], name="/model.22/Concat_2"),
        helper.make_node("Concat", inputs=["/model.22/Concat_2_output_0", "/model.22/Sigmoid_output_0"], outputs=["output0"], name="/model.22/Concat_3"),
    ]
    graph = helper.make_graph(nodes, "yolov8_like", [x], [y])
    model = helper.make_model(graph, producer_name="tests")
    onnx.save(model, str(path))
    return path
