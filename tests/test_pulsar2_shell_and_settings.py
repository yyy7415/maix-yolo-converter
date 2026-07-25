from __future__ import annotations

from pathlib import Path
import tarfile
import tempfile

import onnx
from onnx import TensorProto, helper

from maix_yolo_converter.config import (
    CURRENT_SETTINGS_VERSION,
    DEFAULT_MAIXCAM2_DOCKER_TEMPLATE,
    PREVIOUS_DEFAULT_MAIXCAM2_DOCKER_TEMPLATE,
    _migrate_settings_data,
)
from maix_yolo_converter.toolchain_validation import validate_toolchain_container
from maix_yolo_converter.workflow import (
    ConversionRequest,
    docker_input_sync_commands,
    pulsar2_config,
    prepare_onnx_outputs,
    write_pulsar2_calibration_archive,
)


def test_pulsar2_validation_preserves_image_environment_with_non_login_shell() -> None:
    commands: list[list[str]] = []
    outputs = iter((
        "/opt/pulsar2/pulsar2",
        "version: 7.0\ncommit: 6b1bcdf8",
        "--target_hardware AX650 AX620E --input --output_dir",
    ))

    def runner(command: list[str], timeout: float) -> tuple[int, str]:
        commands.append(command)
        assert timeout == 30.0
        return 0, next(outputs)

    result = validate_toolchain_container(
        "MaixCAM2", "maix-yolo-pulsar2-v7", "pulsar2:7.0", runner=runner,
    )

    assert result.ready
    assert result.detected_version == "Pulsar2 7.0"
    assert result.capability_state == "verified"
    assert result.executable == "/opt/pulsar2/pulsar2"
    assert commands
    assert all(command[4] == "-c" for command in commands)


def test_maixcam_validation_keeps_login_shell() -> None:
    commands: list[list[str]] = []
    outputs = iter((
        "/usr/local/bin/model_transform.py",
        "tpu_mlir 1.28.1",
        "--processor cv181x",
    ))

    def runner(command: list[str], _timeout: float) -> tuple[int, str]:
        commands.append(command)
        return 0, next(outputs)

    result = validate_toolchain_container("MaixCAM", "maixcam", runner=runner)

    assert result.ready
    assert all(command[4] == "-lc" for command in commands)


def test_v22_migrates_only_the_previous_default_pulsar2_template() -> None:
    migrated, changed = _migrate_settings_data({
        "settings_version": 21,
        "templates": {"maixcam2_docker": PREVIOUS_DEFAULT_MAIXCAM2_DOCKER_TEMPLATE},
    })

    assert changed
    assert migrated["settings_version"] == CURRENT_SETTINGS_VERSION == 22
    assert migrated["templates"]["maixcam2_docker"] == DEFAULT_MAIXCAM2_DOCKER_TEMPLATE
    assert " bash -c " in DEFAULT_MAIXCAM2_DOCKER_TEMPLATE
    assert " bash -lc " not in DEFAULT_MAIXCAM2_DOCKER_TEMPLATE


def test_v22_preserves_custom_pulsar2_template() -> None:
    custom = "docker exec custom sh -c 'custom-pulsar2-command'"

    migrated, changed = _migrate_settings_data({
        "settings_version": 21,
        "templates": {"maixcam2_docker": custom},
    })

    assert changed
    assert migrated["settings_version"] == CURRENT_SETTINGS_VERSION
    assert migrated["templates"]["maixcam2_docker"] == custom


def test_pulsar2_docker_sync_includes_calibration_archive_and_both_configs() -> None:
    commands = docker_input_sync_commands(
        "pulsar2-container",
        "/workspace/data/maix_yolo_converter",
        Path("model.onnx"),
        Path("test.jpg"),
        None,
        "/workspace/data/maix_yolo_converter/model.onnx",
        "/workspace/data/maix_yolo_converter/test.jpg",
        "/workspace/data/maix_yolo_converter/calib",
        (
            (Path("output/calibration.tar"), "/workspace/data/maix_yolo_converter/calibration.tar"),
            (Path("output/npu_config.json"), "/workspace/data/maix_yolo_converter/npu_config.json"),
            (Path("output/vnpu_config.json"), "/workspace/data/maix_yolo_converter/vnpu_config.json"),
        ),
    )

    assert len(commands) == 6
    assert commands[-3].endswith("pulsar2-container:/workspace/data/maix_yolo_converter/calibration.tar")
    assert "npu_config.json" in commands[-2]
    assert commands[-2].endswith("pulsar2-container:/workspace/data/maix_yolo_converter/npu_config.json")
    assert "vnpu_config.json" in commands[-1]
    assert commands[-1].endswith("pulsar2-container:/workspace/data/maix_yolo_converter/vnpu_config.json")


def test_pulsar2_config_uses_ax620e_modes_and_container_calibration_path() -> None:
    request = ConversionRequest(
        Path("model.onnx"), "MaixCAM2", "yolov8", 640, 480, "card",
        calib_dir=Path("calib"), calib_count=8, input_name="images",
    )

    config = pulsar2_config(
        request, "boxes,scores,output0", "NPU2",
        "/workspace/data/maix_yolo_converter/calibration.tar", 2,
    )

    assert config["model_type"] == "ONNX"
    assert config["npu_mode"] == "NPU2"
    assert config["quant"]["input_configs"][0]["calibration_dataset"].startswith("/workspace/")
    assert config["quant"]["input_configs"][0]["calibration_size"] == 2
    assert config["input_processors"][0]["tensor_layout"] == "NCHW"
    assert config["input_processors"][0]["src_layout"] == "NHWC"


def test_pulsar2_calibration_archive_contains_only_supported_images() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        calib = root / "calib"
        output = root / "output"
        calib.mkdir()
        output.mkdir()
        (calib / "one.jpg").write_bytes(b"jpeg-one")
        (calib / "two.png").write_bytes(b"png-two")
        (calib / "ignored.CR2").write_bytes(b"raw")
        request = ConversionRequest(
            Path("model.onnx"), "MaixCAM2", "yolov8", 640, 480, "card",
            calib_dir=calib, calib_count=2,
        )

        archive, size = write_pulsar2_calibration_archive(output, request)

        assert size == 2
        with tarfile.open(archive, "r") as stream:
            members = stream.getnames()
        assert len(members) == 2
        assert all(name.lower().endswith((".jpg", ".png")) for name in members)


def test_prepare_onnx_outputs_promotes_internal_tensors_to_graph_outputs() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source.onnx"
        target = root / "prepared.onnx"
        graph = helper.make_graph(
            [
                helper.make_node("Relu", ["images"], ["hidden"], name="relu"),
                helper.make_node("Sigmoid", ["hidden"], ["output0"], name="sigmoid"),
            ],
            "test",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 4, 4])],
            [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 4, 4])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.save(model, source)

        prepare_onnx_outputs(source, target, ["images"], ["hidden", "output0"])

        prepared = onnx.load(target)
        assert [item.name for item in prepared.graph.output] == ["hidden", "output0"]
