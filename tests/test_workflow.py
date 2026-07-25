from pathlib import Path

import json
import pytest
from unittest.mock import Mock

from maix_yolo_converter.config import AppSettings, ToolTemplates
from maix_yolo_converter.env_utils import DockerContainer
import maix_yolo_converter.workflow as workflow
from maix_yolo_converter.workflow import ConversionRequest, ConverterService, assert_safe_docker_workdir, build_variables, preflight_conversion, preview_docker_sync_commands
from tests.helpers import create_tiny_onnx, create_yolov8_like_onnx


def test_workflow_mock_maixcam_package(tmp_path: Path, monkeypatch):
    onnx_path = create_tiny_onnx(tmp_path / "tiny.onnx")
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    (calib_dir / "sample.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "model_transform.py",
        "run_calibration.py": "run_calibration.py",
        "model_deploy.py": "model_deploy.py",
        "pulsar2": "MISSING",
    })
    settings = AppSettings(
        output_dir=str(tmp_path / "outputs"),
        maixcam_backend="native",
        templates=ToolTemplates(maixcam="python -c \"from pathlib import Path; Path(r'{cvimodel_path}').write_text('x')\""),
    )
    req = ConversionRequest(
        input_model=onnx_path,
        device="MaixCAM",
        yolo_type="yolov5",
        input_width=320,
        input_height=224,
        labels_text="cat,dog",
        calib_dir=calib_dir,
        run_commands=True,
    )
    result = ConverterService(settings).convert(req)
    assert result.success
    assert result.mud_path.exists()
    assert (result.output_dir / "labels.txt").exists()
    assert (result.output_dir / "conversion_params.json").exists()
    assert "type = cvimodel" in result.mud_path.read_text(encoding="utf-8")


def test_workflow_dry_maixcam2_package(tmp_path: Path, monkeypatch):
    onnx_path = create_yolov8_like_onnx(tmp_path / "tiny.onnx")
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    (calib_dir / "sample.jpg").write_bytes(b"test image")
    monkeypatch.setattr(
        workflow,
        "prepare_onnx_outputs",
        lambda source, target, _inputs, _outputs: (
            target.write_bytes(source.read_bytes()) and target
        ),
    )
    monkeypatch.setattr(workflow, "validate_prepared_graph_outputs", lambda *_args: [])
    settings = AppSettings(output_dir=str(tmp_path / "outputs"))
    req = ConversionRequest(
        input_model=onnx_path,
        device="MaixCAM2",
        yolo_type="yolov8",
        input_width=640,
        input_height=480,
        labels_text="cat",
        calib_dir=calib_dir,
        run_commands=False,
    )
    result = ConverterService(settings).convert(req)
    assert result.success
    assert result.mud_path.exists()
    assert (result.output_dir / "npu_config.json").exists()
    assert (result.output_dir / "vnpu_config.json").exists()
    assert (result.output_dir / "tiny_npu.axmodel").exists()
    assert (result.output_dir / "tiny_vnpu.axmodel").exists()
    mud = result.mud_path.read_text(encoding="utf-8")
    assert "type = axmodel" in mud
    assert "model_npu = tiny_npu.axmodel" in mud
    assert "model_vnpu = tiny_vnpu.axmodel" in mud


class RecordingRunner:
    def __init__(self):
        self.commands = []

    def run(self, command: str, cwd: Path, on_log=None) -> int:
        self.commands.append(command)
        if on_log:
            on_log(f"$ {command}\n")
        return 0

    def cancel(self) -> None:
        pass


class ValidationFallbackRunner(RecordingRunner):
    def run(self, command: str, cwd: Path, on_log=None) -> int:
        self.commands.append(command)
        if "dfl/conv/Conv_output_0" in command:
            if on_log:
                on_log("npz compare FAILED.\nRuntimeError: f32_blobs_compare model_validate\n")
            return 1
        return 0


class ExactSigmoidRetryRunner(RecordingRunner):
    def __init__(self, cvimodel: Path):
        super().__init__()
        self.cvimodel = cvimodel

    def run(self, command: str, cwd: Path, on_log=None) -> int:
        self.commands.append(command)
        if "--excepts /model.22/Sigmoid_output_0_Sigmoid" in command:
            self.cvimodel.parent.mkdir(parents=True, exist_ok=True)
            self.cvimodel.write_bytes(b"cvimodel")
            return 0
        if "dfl/conv/Conv_output_0" in command:
            if on_log:
                on_log("npz compare FAILED.\nRuntimeError: f32_blobs_compare model_validate\n")
            return 1
        if on_log:
            on_log("""
[/model.22/Concat_1_output_0_Concat] CLOSE [PASSED]
[/model.22/Sigmoid_output_0_Sigmoid] NOT_SIMLIAR [FAILED]
    cosine_similarity = 0.995499
    euclidean_similarity = 0.904496
[/model.22/Concat_2_output_0_Concat] CLOSE [PASSED]
[output0_Concat] SIMILAR [PASSED]
184 compared
183 passed
1 failed
npz compare FAILED.
""")
        return 1


def test_workflow_docker_syncs_inputs_before_convert_and_outputs_after(tmp_path: Path, monkeypatch):
    onnx_path = create_yolov8_like_onnx(tmp_path / "tiny.onnx")
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    test_img = calib_dir / "test.jpg"
    test_img.write_bytes(b"fake image")
    settings = AppSettings(
        output_dir=str(tmp_path / "outputs"),
        maixcam_backend="docker",
        maixcam_docker_container="my_tpu_env",
        templates=ToolTemplates(maixcam_docker="docker exec {maixcam_docker_container} bash -lc \"echo convert {docker_onnx_path} {docker_test_image} {docker_calib_dir} {docker_cvimodel_path}\""),
    )
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "MISSING",
        "run_calibration.py": "MISSING",
        "model_deploy.py": "MISSING",
        "pulsar2": "MISSING",
    })
    monkeypatch.setattr(
        workflow,
        "docker_container",
        lambda _name: DockerContainer("id", "my_tpu_env", "test/image", "Up 1 minute"),
    )
    monkeypatch.setattr(workflow, "docker_bind_mounts", lambda _name: [])
    monkeypatch.setattr(
        workflow,
        "docker_exec_check",
        lambda _name, commands, **_kwargs: {command: f"/usr/bin/{command}" for command in commands},
    )
    runner = RecordingRunner()
    req = ConversionRequest(
        input_model=onnx_path,
        device="MaixCAM",
        yolo_type="yolov8",
        input_width=320,
        input_height=224,
        labels_text="cat",
        calib_dir=calib_dir,
        test_image=test_img,
        run_commands=True,
    )
    result = ConverterService(settings, runner=runner).convert(req)
    assert result.success
    joined = "\n".join(runner.commands)
    assert "docker cp" in joined
    assert "tiny.onnx" in joined
    assert "test.jpg" in joined
    assert "rm -rf /workspace &&" not in joined
    assert "rm -rf /workspace/data" not in joined
    assert "rm -rf / " not in joined
    assert "/workspace/maix_yolo_converter" in joined
    assert ":/workspace/maix_yolo_converter/calib/" in joined
    convert_index = next(i for i, c in enumerate(runner.commands) if "echo convert" in c)
    first_cp_index = next(i for i, c in enumerate(runner.commands) if c.startswith("docker cp"))
    output_cp_index = max(i for i, c in enumerate(runner.commands) if c.startswith("docker cp"))
    assert first_cp_index < convert_index < output_cp_index


def test_resolve_test_image_falls_back_to_first_calib_image(tmp_path: Path):
    from maix_yolo_converter.workflow import resolve_test_image

    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    img = calib_dir / "first.png"
    img.write_bytes(b"x")
    settings = AppSettings(default_test_image=str(tmp_path / "missing.jpg"))
    req = ConversionRequest(
        input_model=tmp_path / "model.onnx",
        device="MaixCAM",
        yolo_type="yolov8",
        input_width=320,
        input_height=224,
        labels_text="cat",
        calib_dir=calib_dir,
        test_image=None,
    )
    assert resolve_test_image(req, settings) == img


def test_docker_workdir_safety_guard_blocks_mount_roots():
    for path in ["", "/", "/workspace", "/workspace/", "/workspace/data", "/workspace/data/"]:
        try:
            assert_safe_docker_workdir(path)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"unsafe docker workdir was accepted: {path}")
    assert_safe_docker_workdir("/workspace/maix_yolo_converter")
    assert_safe_docker_workdir("/workspace/data/maix_yolo_converter")


def test_preview_docker_sync_commands_are_staged_and_safe(tmp_path: Path):
    onnx_path = create_tiny_onnx(tmp_path / "tiny.onnx")
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    img = calib_dir / "img.jpg"
    img.write_bytes(b"x")
    settings = AppSettings(output_dir=str(tmp_path / "outputs"), maixcam_backend="docker")
    req = ConversionRequest(
        input_model=onnx_path,
        device="MaixCAM",
        yolo_type="yolov8",
        input_width=320,
        input_height=224,
        labels_text="cat",
        calib_dir=calib_dir,
        test_image=img,
        run_commands=False,
    )
    out = tmp_path / "preview"
    variables = build_variables(req, settings, out, onnx_path, None, out / "tiny.mud")
    inputs, outputs = preview_docker_sync_commands(req, settings, out, onnx_path, variables)
    joined = "\n".join(inputs + outputs)
    assert "rm -rf /workspace &&" not in joined
    assert "rm -rf /workspace/data" not in joined
    assert "rm -rf / " not in joined
    assert "/workspace/maix_yolo_converter" in joined
    assert "docker cp" in joined
    assert any("tiny.cvimodel" in command for command in outputs)


def test_maixcam2_docker_sync_includes_pulsar2_config_files(tmp_path: Path):
    onnx_path = create_tiny_onnx(tmp_path / "tiny.onnx")
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    npu = output_dir / "npu_config.json"
    vnpu = output_dir / "vnpu_config.json"
    npu.write_text("{}", encoding="utf-8")
    vnpu.write_text("{}", encoding="utf-8")
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    image = calib_dir / "sample.jpg"
    image.write_bytes(b"x")
    settings = AppSettings(output_dir=str(output_dir), maixcam2_backend="docker")
    request = ConversionRequest(
        input_model=onnx_path, device="MaixCAM2", yolo_type="yolov8",
        input_width=640, input_height=480, labels_text="cat",
        calib_dir=calib_dir, test_image=image, run_commands=False,
    )
    variables = build_variables(request, settings, output_dir, onnx_path, None, output_dir / "model.mud")
    commands = workflow.docker_input_sync_commands(
        "maix-yolo-pulsar2-v7", str(variables["docker_workdir"]), onnx_path, image, calib_dir,
        str(variables["docker_onnx_path"]), str(variables["docker_test_image"]), str(variables["docker_calib_dir"]),
        ((npu, str(variables["docker_npu_config_path"])), (vnpu, str(variables["docker_vnpu_config_path"]))),
    )
    assert any("npu_config.json" in command for command in commands)
    assert any("vnpu_config.json" in command for command in commands)


def test_preflight_blocks_missing_auto_backend_before_commands(tmp_path: Path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    calib = tmp_path / "calib"
    calib.mkdir()
    (calib / "sample.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "MISSING", "run_calibration.py": "MISSING", "model_deploy.py": "MISSING", "pulsar2": "MISSING",
    })
    monkeypatch.setattr(workflow, "docker_container", lambda _name: None)
    req = ConversionRequest(model, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    result = preflight_conversion(req, AppSettings(maixcam_backend="auto"))

    assert result.backend is None
    assert any("Docker 容器不存在" in error for error in result.errors)


def test_preflight_uses_unified_adopted_container_mapping(tmp_path: Path, monkeypatch):
    model = tmp_path / "model.onnx"; model.write_bytes(b"x")
    calib = tmp_path / "calib"; calib.mkdir(); (calib / "sample.jpg").write_bytes(b"x")
    seen = []
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "MISSING", "run_calibration.py": "MISSING",
        "model_deploy.py": "MISSING", "pulsar2": "MISSING",
    })
    monkeypatch.setattr(workflow, "docker_container", lambda name: seen.append(name) or DockerContainer("id", name, "pulsar2:8", "Up"))
    monkeypatch.setattr(workflow, "docker_bind_mounts", lambda _name: [])
    monkeypatch.setattr(workflow, "docker_exec_check", lambda _name, _commands, **_kwargs: {"pulsar2": "/opt/pulsar2/pulsar2"})
    settings = AppSettings(
        maixcam2_backend="docker", maixcam2_docker_container="legacy-default",
        toolchain_containers={"MaixCAM": "tpu", "MaixCAM2": "adopted-pulsar"},
    )
    result = preflight_conversion(ConversionRequest(model, "MaixCAM2", "yolov8", 640, 480, "cat", calib_dir=calib), settings)
    assert result.backend == "docker"
    assert seen == ["adopted-pulsar"]


def test_preflight_blocks_empty_calibration_directory(tmp_path: Path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    calib = tmp_path / "calib"
    calib.mkdir()
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "tool", "run_calibration.py": "tool", "model_deploy.py": "tool", "pulsar2": "MISSING",
    })
    req = ConversionRequest(model, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    result = preflight_conversion(req, AppSettings(maixcam_backend="native"))

    assert any("没有支持的图片" in error for error in result.errors)


def test_preflight_warns_for_small_calibration_set(tmp_path: Path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    calib = tmp_path / "calib"
    calib.mkdir()
    for index in range(3):
        (calib / f"{index}.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "tool", "run_calibration.py": "tool", "model_deploy.py": "tool", "pulsar2": "MISSING",
    })
    req = ConversionRequest(model, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib, calib_count=100)

    result = preflight_conversion(req, AppSettings(maixcam_backend="native"))

    assert not result.errors
    assert len(result.warnings) == 1
    assert "仅 3 张" in result.warnings[0]


def test_maixcam_validation_failure_retries_official_scheme_one(tmp_path: Path, monkeypatch):
    onnx_path = create_yolov8_like_onnx(tmp_path / "yolov8.onnx")
    calib = tmp_path / "calib"
    calib.mkdir()
    for index in range(10):
        (calib / f"{index}.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "tool", "run_calibration.py": "tool", "model_deploy.py": "tool", "pulsar2": "MISSING",
    })
    settings = AppSettings(
        output_dir=str(tmp_path / "outputs"),
        output_mode="custom",
        maixcam_backend="native",
        templates=ToolTemplates(maixcam="convert --output_names '{output_names}'"),
    )
    runner = ValidationFallbackRunner()
    req = ConversionRequest(
        onnx_path, "MaixCAM", "yolov8", 320, 224, "cat",
        calib_dir=calib, output_names_source="auto",
    )

    result = ConverterService(settings, runner=runner).convert(req)
    params = json.loads(result.params_path.read_text(encoding="utf-8"))

    assert len(runner.commands) == 2
    assert "/model.22/dfl/conv/Conv_output_0" in runner.commands[0]
    assert "/model.22/Concat_1_output_0" in runner.commands[1]
    assert params["output_scheme"] == "方案一"
    assert params["output_names_source"] == "recommended_fallback"
    assert len(params["conversion_attempts"]) == 2
    assert params["request"]["output_names"].endswith("output0")


def test_pt_export_applies_official_nodes_after_onnx_parse(tmp_path: Path, monkeypatch):
    pt_path = tmp_path / "model.pt"
    pt_path.write_bytes(b"weights")
    exported_onnx = create_yolov8_like_onnx(tmp_path / "exported.onnx")
    calib = tmp_path / "calib"
    calib.mkdir()
    for index in range(10):
        (calib / f"{index}.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "tool", "run_calibration.py": "tool", "model_deploy.py": "tool", "pulsar2": "MISSING",
    })
    monkeypatch.setattr(workflow, "probe_python_modules", lambda *_args, **_kwargs: type(
        "ReadyModules", (), {"missing": lambda self, _group: ()}
    )())
    monkeypatch.setattr(
        workflow,
        "find_newest_file",
        lambda _root, suffix: exported_onnx if suffix == ".onnx" else None,
    )
    settings = AppSettings(
        output_dir=str(tmp_path / "outputs"), output_mode="custom", maixcam_backend="native",
        templates=ToolTemplates(pt_export_ultralytics="export", maixcam="convert {output_names}"),
    )
    runner = RecordingRunner()
    req = ConversionRequest(pt_path, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    result = ConverterService(settings, runner=runner).convert(req)
    params = json.loads(result.params_path.read_text(encoding="utf-8"))

    assert runner.commands[0] == "export"
    assert "/model.22/dfl/conv/Conv_output_0" in runner.commands[1]
    assert "/model.22/Sigmoid_output_0" in runner.commands[1]
    assert "output0" not in runner.commands[1]
    assert params["output_scheme"] == "方案二"
    assert params["output_names_source"] == "recommended"


def test_scheme_one_retries_with_exact_sigmoid_exclusion(tmp_path: Path, monkeypatch):
    onnx_path = create_yolov8_like_onnx(tmp_path / "yolov8.onnx")
    calib = tmp_path / "calib"
    calib.mkdir()
    for index in range(10):
        (calib / f"{index}.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "tool", "run_calibration.py": "tool", "model_deploy.py": "tool", "pulsar2": "MISSING",
    })
    output_root = tmp_path / "outputs"
    settings = AppSettings(
        output_dir=str(output_root), output_mode="custom", maixcam_backend="native",
        templates=ToolTemplates(maixcam=(
            "model_transform.py --output_names '{output_names}' --test_input image "
            "--tolerance 0.99,0.99 --mlir model.mlir && "
            "model_deploy.py --tolerance 0.85,0.45 --model {cvimodel_path}"
        )),
    )
    expected_model = output_root / "yolov8_MaixCAM_test" / "yolov8.cvimodel"
    runner = ExactSigmoidRetryRunner(expected_model)
    monkeypatch.setattr(workflow, "create_output_dir", lambda *_args: expected_model.parent.mkdir(parents=True) or expected_model.parent)
    request = ConversionRequest(onnx_path, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    result = ConverterService(settings, runner=runner).convert(request)
    params = json.loads(result.params_path.read_text(encoding="utf-8"))

    assert result.model_artifacts == [expected_model]
    assert len(runner.commands) == 3
    third = runner.commands[2]
    assert third.count("--excepts") == 1
    assert "--excepts /model.22/Sigmoid_output_0_Sigmoid" in third
    assert "--tolerance 0.99,0.99" in third
    assert "--tolerance 0.85,0.45" in third
    assert len(params["conversion_attempts"]) == 3
    assert params["conversion_attempts"][2]["excluded_nodes"] == ["/model.22/Sigmoid_output_0_Sigmoid"]


def test_non_validation_failure_does_not_retry_scheme_one(tmp_path: Path, monkeypatch):
    onnx_path = create_yolov8_like_onnx(tmp_path / "yolov8.onnx")
    calib = tmp_path / "calib"
    calib.mkdir()
    for index in range(10):
        (calib / f"{index}.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "tool", "run_calibration.py": "tool", "model_deploy.py": "tool", "pulsar2": "MISSING",
    })

    class OtherFailureRunner(RecordingRunner):
        def run(self, command: str, cwd: Path, on_log=None) -> int:
            self.commands.append(command)
            if on_log:
                on_log("Docker daemon disconnected\n")
            return 1

    runner = OtherFailureRunner()
    settings = AppSettings(
        output_dir=str(tmp_path / "outputs"), output_mode="custom", maixcam_backend="native",
        templates=ToolTemplates(maixcam="convert {output_names}"),
    )
    req = ConversionRequest(onnx_path, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    with pytest.raises(RuntimeError, match="设备模型转换失败"):
        ConverterService(settings, runner=runner).convert(req)

    assert len(runner.commands) == 1


def test_preflight_blocks_docker_mount_into_model_directory(tmp_path: Path, monkeypatch):
    model_dir = tmp_path / "model_data"
    model_dir.mkdir()
    model = model_dir / "model.onnx"
    model.write_bytes(b"x")
    calib = tmp_path / "calib"
    calib.mkdir()
    (calib / "sample.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "MISSING", "run_calibration.py": "MISSING", "model_deploy.py": "MISSING", "pulsar2": "MISSING",
    })
    monkeypatch.setattr(workflow, "docker_container", lambda _name: DockerContainer("id", "my_tpu_env", "image", "Exited (1)"))
    monkeypatch.setattr(workflow, "docker_bind_mounts", lambda _name: [(str(model_dir), "/workspace")])
    start = Mock()
    monkeypatch.setattr(workflow, "start_docker_container", start)
    req = ConversionRequest(model, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    result = preflight_conversion(req, AppSettings(maixcam_backend="docker"))

    assert any("受保护目录" in error for error in result.errors)
    start.assert_not_called()


def test_preflight_starts_safe_stopped_container(tmp_path: Path, monkeypatch):
    model_dir = tmp_path / "model_data"
    model_dir.mkdir()
    model = model_dir / "model.onnx"
    model.write_bytes(b"x")
    calib = tmp_path / "calib"
    calib.mkdir()
    (calib / "sample.jpg").write_bytes(b"x")
    monkeypatch.setattr(workflow, "check_toolchain_commands", lambda: {
        "model_transform.py": "MISSING", "run_calibration.py": "MISSING", "model_deploy.py": "MISSING", "pulsar2": "MISSING",
    })
    monkeypatch.setattr(workflow, "docker_container", lambda _name: DockerContainer("id", "my_tpu_env", "image", "Exited (1)"))
    monkeypatch.setattr(workflow, "docker_bind_mounts", lambda _name: [(str(tmp_path / "docker_workspace"), "/workspace")])
    start = Mock(return_value=(True, ""))
    monkeypatch.setattr(workflow, "start_docker_container", start)
    monkeypatch.setattr(workflow, "docker_exec_check", lambda *_args, **_kwargs: {
        "model_transform.py": "/opt/model_transform.py",
        "run_calibration.py": "/opt/run_calibration.py",
        "model_deploy.py": "/opt/model_deploy.py",
    })
    req = ConversionRequest(model, "MaixCAM", "yolov8", 320, 224, "cat", calib_dir=calib)

    result = preflight_conversion(req, AppSettings(maixcam_backend="docker"))

    assert result.backend == "docker"
    assert not result.errors
    assert result.notices == ["已自动启动 Docker 容器：maix-yolo-maixcam-v3-2"]
    start.assert_called_once_with("maix-yolo-maixcam-v3-2")
