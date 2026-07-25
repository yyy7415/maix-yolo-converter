from __future__ import annotations

import json
import re
import shutil
import tarfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import onnx

from .compatibility import validate_onnx_conversion, validate_prepared_graph_outputs
from .config import AppSettings, Device, YoloType
from .conversion_diagnostics import TransformValidationDiagnostic, parse_transform_validation
from .env_utils import (
    check_toolchain_commands,
    docker_bind_mounts,
    docker_container,
    docker_exec_check,
    start_docker_container,
)
from .mud import MudSpec, parse_labels, write_mud
from .onnx_utils import OnnxInfo, infer_input_hw, parse_onnx
from .onnx_scheme1 import prepare_three_scale_scheme1_onnx
from .recommender import RecommendationResult, recommend_outputs
from .runner import CommandRunner
from .templates import quote_path, render_template
from .storage import ProjectStorageLayout, StoragePolicy
from .workspace_manager import WorkspaceManager
from .runtime_modules import probe_python_modules

LogCallback = Callable[[str], None]


@dataclass
class ConversionRequest:
    input_model: Path
    device: Device
    yolo_type: YoloType
    input_width: int
    input_height: int
    labels_text: str
    calib_dir: Path | None = None
    calib_count: int = 100
    output_names: str = ""
    input_name: str = ""
    test_image: Path | None = None
    run_commands: bool = True
    resolved_backend: str | None = None
    output_names_source: str = "auto"


@dataclass
class ConversionResult:
    output_dir: Path
    mud_path: Path
    params_path: Path
    log_path: Path
    model_artifacts: list[Path]
    commands: list[str]
    success: bool


@dataclass(frozen=True)
class ConversionAttempt:
    attempt: int
    scheme: str
    output_names: str
    exit_code: int | None
    excluded_nodes: list[str] = field(default_factory=list)
    diagnostic: TransformValidationDiagnostic | None = None


@dataclass(frozen=True)
class ConversionPreflightResult:
    backend: str | None
    errors: list[str]
    notices: list[str]
    warnings: list[str] = field(default_factory=list)


def _safe_stem(path: Path) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem)


def create_output_dir(base: str | Path, model: Path, device: Device) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(base) / f"{_safe_stem(model)}_{device}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def model_names(request: ConversionRequest) -> dict[str, str]:
    stem = _safe_stem(request.input_model)
    return {
        "stem": stem,
        "cvimodel": f"{stem}.cvimodel",
        "axmodel": f"{stem}.axmodel",
        "npu_axmodel": f"{stem}_npu.axmodel",
        "vnpu_axmodel": f"{stem}_vnpu.axmodel",
    }


def build_variables(
    request: ConversionRequest,
    settings: AppSettings,
    output_dir: Path,
    onnx_path: Path,
    onnx_info: OnnxInfo | None,
    mud_path: Path,
) -> dict[str, object]:
    names = model_names(request)
    def docker_path(path: Path | str | None, workdir: str) -> str:
        if not path:
            return ""
        p = Path(path)
        return f"{workdir}/{p.name}"

    docker_base_workdir = settings.maixcam2_docker_workdir if request.device == "MaixCAM2" else settings.maixcam_docker_workdir
    docker_workdir = f"{docker_base_workdir.rstrip('/')}/maix_yolo_converter"
    docker_calib_dir = f"{docker_workdir}/calib"
    maixcam_backend = request.resolved_backend if request.device == "MaixCAM" and request.resolved_backend else settings.maixcam_backend
    maixcam2_backend = request.resolved_backend if request.device == "MaixCAM2" and request.resolved_backend else settings.maixcam2_backend
    device_backend = maixcam2_backend if request.device == "MaixCAM2" else maixcam_backend
    input_name = request.input_name or (onnx_info.primary_input.name if onnx_info and onnx_info.primary_input else "images")
    if onnx_info and onnx_info.primary_input:
        input_shape = onnx_info.primary_input.shape_text
    else:
        input_shape = f"[[1,3,{request.input_height},{request.input_width}]]"
    output_names = request.output_names
    if not output_names and onnx_info:
        output_names = ",".join(onnx_info.candidate_output_names)
    variables: dict[str, object] = {
        "model_name": names["stem"],
        "input_model": quote_path(request.input_model),
        "onnx_path": quote_path(onnx_path),
        "output_dir": quote_path(output_dir),
        "input_name": input_name,
        "input_shape": input_shape,
        "output_names": output_names,
        "input_width": request.input_width,
        "input_height": request.input_height,
        "labels": request.labels_text,
        "calib_dir": quote_path(request.calib_dir) if request.calib_dir else "",
        "calib_count": request.calib_count,
        "mud_path": quote_path(mud_path),
        "device": request.device,
        "conda_env": settings.conda_env,
        "python_executable": quote_path(settings.conversion_python_executable or settings.python_executable),
        "mean": settings.default_mean,
        "scale": settings.default_scale,
        "test_image": quote_path(request.test_image or settings.default_test_image),
        "yolov5_export_py": quote_path(settings.yolov5_export_py),
        "mlir_path": quote_path(output_dir / f"{names['stem']}.mlir"),
        "calibration_table": quote_path(output_dir / "calibration_table"),
        "cvimodel_path": quote_path(output_dir / names["cvimodel"]),
        "npu_output_dir": quote_path(output_dir / "pulsar2_npu"),
        "vnpu_output_dir": quote_path(output_dir / "pulsar2_vnpu"),
        "npu_config_path": quote_path(output_dir / "npu_config.json"),
        "vnpu_config_path": quote_path(output_dir / "vnpu_config.json"),
        "npu_axmodel_path": quote_path(output_dir / names["npu_axmodel"]),
        "vnpu_axmodel_path": quote_path(output_dir / names["vnpu_axmodel"]),
        "maixcam_backend": maixcam_backend,
        "maixcam2_backend": maixcam2_backend,
        "device_backend": device_backend,
        "maixcam_docker_container": settings.toolchain_containers.get("MaixCAM") or settings.maixcam_docker_container,
        "maixcam2_docker_container": settings.toolchain_containers.get("MaixCAM2") or settings.maixcam2_docker_container,
        "pulsar2_cmd": settings.maixcam2_docker_pulsar2_cmd,
        "docker_workdir": docker_workdir,
        "docker_output_dir": docker_workdir,
        "docker_onnx_path": docker_path(onnx_path, docker_workdir),
        "docker_calib_dir": docker_calib_dir,
        "docker_calibration_archive": f"{docker_workdir}/calibration.tar",
        "docker_test_image": docker_path(request.test_image or settings.default_test_image, docker_workdir),
        "docker_mlir_path": f"{docker_workdir}/{names['stem']}.mlir",
        "docker_calibration_table": f"{docker_workdir}/calibration_table",
        "docker_cvimodel_path": f"{docker_workdir}/{names['cvimodel']}",
        "docker_npu_output_dir": f"{docker_workdir}/pulsar2_npu",
        "docker_vnpu_output_dir": f"{docker_workdir}/pulsar2_vnpu",
        "docker_npu_config_path": f"{docker_workdir}/npu_config.json",
        "docker_vnpu_config_path": f"{docker_workdir}/vnpu_config.json",
    }
    return variables


def find_newest_file(root: Path, suffix: str) -> Path | None:
    files = list(root.rglob(f"*{suffix}"))
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def image_count_in_dir(path: Path | None) -> int:
    if not path or not path.exists() or not path.is_dir():
        return 0
    return sum(1 for child in path.rglob("*") if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES)


def first_image_in_dir(path: Path | None) -> Path | None:
    if not path or not path.exists() or not path.is_dir():
        return None
    for child in sorted(path.iterdir()):
        if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES:
            return child
    for child in sorted(path.rglob("*")):
        if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES:
            return child
    return None


def prepare_onnx_outputs(
    source: Path,
    target: Path,
    input_names: list[str],
    output_names: list[str],
) -> Path:
    if not input_names:
        raise RuntimeError("ONNX 裁剪失败：没有可用输入节点")
    if not output_names:
        raise RuntimeError("ONNX 裁剪失败：没有可用输出节点")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".tmp.onnx")
    try:
        onnx.utils.extract_model(
            str(source), str(temporary), input_names, output_names, check_model=True,
        )
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _paths_overlap(left: Path, right: Path) -> bool:
    try:
        left = left.resolve()
        right = right.resolve()
        return left == right or left.is_relative_to(right) or right.is_relative_to(left)
    except OSError:
        return False


def docker_workdir_safety_error(container: str, workdir: str, protected_path: Path) -> str | None:
    assert_safe_docker_workdir(workdir)
    normalized = workdir.rstrip("/")
    for source, destination in docker_bind_mounts(container):
        mount_point = destination.rstrip("/")
        if normalized != mount_point and not normalized.startswith(mount_point + "/"):
            continue
        relative = normalized[len(mount_point):].lstrip("/")
        projected = Path(source) / Path(relative.replace("/", "\\"))
        if _paths_overlap(projected, protected_path):
            return (
                f"Docker 容器 {container} 的 {destination} 绑定到受保护目录 {source}，"
                f"临时工作目录会落到 {projected}。为防止写入或清理模型目录，已阻断转换。"
                "请重建容器，并将 /workspace 绑定到所选数据根下的独立 docker_workspace 目录。"
            )
    return None


def preflight_conversion(request: ConversionRequest, settings: AppSettings, auto_start: bool = True) -> ConversionPreflightResult:
    errors: list[str] = []
    notices: list[str] = []
    warnings: list[str] = []
    if request.input_model.suffix.lower() == ".pt":
        conversion_python = settings.conversion_python_executable or settings.python_executable
        module_snapshot = probe_python_modules(conversion_python, ("pt",))
        missing_modules = module_snapshot.missing("pt")
        if missing_modules:
            names = "、".join(item.import_name for item in missing_modules)
            errors.append(
                f"PT 转换 Python 依赖不完整：缺少 {names}；"
                f"实际 Python：{module_snapshot.executable or conversion_python}"
            )
    if request.device == "MaixCAM":
        if not request.calib_dir:
            errors.append("MaixCAM INT8 转换必须选择校准图片目录")
        elif not request.calib_dir.exists() or not request.calib_dir.is_dir():
            errors.append(f"校准图片目录不存在：{request.calib_dir}")
        elif not first_image_in_dir(request.calib_dir):
            errors.append(f"校准目录内没有支持的图片：{request.calib_dir}")
        else:
            available = image_count_in_dir(request.calib_dir)
            effective = min(available, request.calib_count)
            if effective < 10:
                warnings.append(
                    f"INT8 校准有效图片仅 {effective} 张（目录 {available} 张，请求 {request.calib_count} 张）；"
                    "转换可以继续，但量化精度可能明显下降"
                )

    preference = settings.maixcam2_backend if request.device == "MaixCAM2" else settings.maixcam_backend
    native_tools = ["pulsar2"] if request.device == "MaixCAM2" else ["model_transform.py", "run_calibration.py", "model_deploy.py"]
    native_status = check_toolchain_commands()
    native_ok = all(native_status.get(tool) != "MISSING" for tool in native_tools)
    if preference == "native" or (preference == "auto" and native_ok):
        if not native_ok:
            missing = ", ".join(tool for tool in native_tools if native_status.get(tool) == "MISSING")
            errors.append(f"原生 {request.device} 工具链不可用，缺少命令：{missing}")
            return ConversionPreflightResult(None, errors, notices, warnings)
        return ConversionPreflightResult("native", errors, notices, warnings)

    container_name = docker_container_for_request(request, settings)
    base = settings.maixcam2_docker_workdir if request.device == "MaixCAM2" else settings.maixcam_docker_workdir
    workdir = f"{base.rstrip('/')}/maix_yolo_converter"
    current = docker_container(container_name)
    if current is None:
        errors.append(f"Docker 容器不存在：{container_name}；原生工具链也不可用")
        return ConversionPreflightResult(None, errors, notices, warnings)
    safety_error = docker_workdir_safety_error(container_name, workdir, request.input_model.parent)
    if safety_error:
        errors.append(safety_error)
        return ConversionPreflightResult(None, errors, notices, warnings)
    if not current.running:
        if not auto_start:
            errors.append(f"Docker 容器未运行：{container_name}")
            return ConversionPreflightResult(None, errors, notices, warnings)
        started, detail = start_docker_container(container_name)
        if not started:
            errors.append(f"Docker 容器启动失败：{container_name}；{detail}")
            return ConversionPreflightResult(None, errors, notices, warnings)
        notices.append(f"已自动启动 Docker 容器：{container_name}")
    docker_tools = ["pulsar2"] if request.device == "MaixCAM2" else native_tools
    statuses = docker_exec_check(container_name, docker_tools)
    missing = [f"{tool}: {statuses.get(tool, 'MISSING')}" for tool in docker_tools if statuses.get(tool, "MISSING").startswith(("MISSING", "ERROR"))]
    if missing:
        errors.append(f"Docker 容器 {container_name} 工具链不可用：{'；'.join(missing)}")
        return ConversionPreflightResult(None, errors, notices, warnings)
    return ConversionPreflightResult("docker", errors, notices, warnings)


def resolve_test_image(request: ConversionRequest, settings: AppSettings) -> Path | None:
    if request.test_image and request.test_image.exists():
        return request.test_image
    default = Path(settings.default_test_image) if settings.default_test_image else None
    if default and default.exists():
        return default
    return first_image_in_dir(request.calib_dir)


def docker_container_for_request(request: ConversionRequest, settings: AppSettings) -> str:
    adopted = str(settings.toolchain_containers.get(request.device) or "").strip()
    if adopted:
        return adopted
    return settings.maixcam2_docker_container if request.device == "MaixCAM2" else settings.maixcam_docker_container


def quote_docker_cp_path(path: Path | str) -> str:
    text = str(path)
    escaped = text.replace('"', '\\"')
    return f'"{escaped}"'


def assert_safe_docker_workdir(workdir: str) -> None:
    normalized = workdir.rstrip("/")
    forbidden = {"", "/", "/workspace", "/workspace/data"}
    if normalized in forbidden:
        raise RuntimeError(f"Docker 工作目录不安全，拒绝清理挂载根目录：{workdir}")
    if not normalized.endswith("/maix_yolo_converter"):
        raise RuntimeError(f"Docker 工作目录必须使用 maix_yolo_converter 子目录：{workdir}")


def run_checked(runner: CommandRunner, command: str, cwd: Path, log: LogCallback, error: str) -> None:
    rc = runner.run(command, cwd, log)
    if rc != 0:
        raise RuntimeError(f"{error}，退出码 {rc}")


def is_model_transform_validation_failure(output: str) -> bool:
    text = output.lower()
    validation_markers = ("npz compare failed", "not_simliar [failed]", "f32_blobs_compare", "model_validate")
    return any(marker in text for marker in validation_markers)


def _same_outputs(left: str, right: str) -> bool:
    normalize = lambda value: [item.strip() for item in value.split(",") if item.strip()]
    return normalize(left) == normalize(right)


def validation_key_for_output(info: OnnxInfo, output_name: str) -> str:
    for node in info.nodes:
        if output_name in node.outputs:
            return f"{output_name}_{node.op_type}"
    return output_name


def inject_model_transform_excepts(command: str, tensor_key: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_./:-]+", tensor_key):
        raise ValueError(f"不安全的 model_transform 排除节点：{tensor_key}")
    marker = " --test_input "
    if marker not in command:
        raise ValueError("转换模板缺少 model_transform --test_input，无法安全加入 --excepts")
    return command.replace(marker, f" --excepts {tensor_key}{marker}", 1)


def docker_input_sync_commands(
    container: str,
    workdir: str,
    onnx_path: Path,
    test_image: Path | None,
    calib_dir: Path | None,
    docker_onnx_path: str,
    docker_test_image: str,
    docker_calib_dir: str,
    config_files: tuple[tuple[Path, str], ...] = (),
) -> list[str]:
    assert_safe_docker_workdir(workdir)
    commands = [f'docker exec {container} bash -lc "rm -rf {workdir} && mkdir -p {workdir} {docker_calib_dir}"']
    commands.append(f"docker cp {quote_docker_cp_path(onnx_path)} {container}:{docker_onnx_path}")
    if test_image:
        commands.append(f"docker cp {quote_docker_cp_path(test_image)} {container}:{docker_test_image}")
    if calib_dir:
        commands.append(f"docker cp {quote_docker_cp_path(str(calib_dir) + '/.')} {container}:{docker_calib_dir}/")
    for local_path, docker_path in config_files:
        commands.append(f"docker cp {quote_docker_cp_path(local_path)} {container}:{docker_path}")
    return commands


def docker_output_sync_commands(
    container: str,
    request: ConversionRequest,
    output_dir: Path,
    variables: dict[str, object],
) -> list[str]:
    commands: list[str] = []
    if request.device == "MaixCAM2":
        for docker_dir, local_dir in [
            (variables["docker_npu_output_dir"], output_dir / "pulsar2_npu"),
            (variables["docker_vnpu_output_dir"], output_dir / "pulsar2_vnpu"),
        ]:
            commands.append(f"docker cp {container}:{docker_dir}/. {quote_docker_cp_path(local_dir)}")
    else:
        for docker_path in [
            variables["docker_cvimodel_path"],
            variables["docker_mlir_path"],
            variables["docker_calibration_table"],
            f"{variables['docker_output_dir']}/{variables['model_name']}_top_outputs.npz",
        ]:
            commands.append(f"docker cp {container}:{docker_path} {quote_docker_cp_path(output_dir)}")
    return commands


def preview_docker_sync_commands(
    request: ConversionRequest,
    settings: AppSettings,
    output_dir: Path,
    onnx_path: Path,
    variables: dict[str, object],
) -> tuple[list[str], list[str]]:
    container = docker_container_for_request(request, settings)
    workdir = str(variables["docker_workdir"])
    test_image = resolve_test_image(request, settings) or request.test_image
    docker_test_image = f"{workdir}/{test_image.name}" if test_image else str(variables["docker_test_image"])
    config_files = (
        (
            (output_dir / "calibration.tar", str(variables["docker_calibration_archive"])),
            (output_dir / "npu_config.json", str(variables["docker_npu_config_path"])),
            (output_dir / "vnpu_config.json", str(variables["docker_vnpu_config_path"])),
        )
        if request.device == "MaixCAM2" else ()
    )
    inputs = docker_input_sync_commands(
        container,
        workdir,
        onnx_path,
        test_image,
        None if request.device == "MaixCAM2" else request.calib_dir,
        str(variables["docker_onnx_path"]),
        docker_test_image,
        str(variables["docker_calib_dir"]),
        config_files,
    )
    outputs = docker_output_sync_commands(container, request, output_dir, variables)
    return inputs, outputs


def sync_inputs_to_docker(
    runner: CommandRunner,
    request: ConversionRequest,
    settings: AppSettings,
    output_dir: Path,
    onnx_path: Path,
    variables: dict[str, object],
    log: LogCallback,
) -> list[str]:
    container = docker_container_for_request(request, settings)
    workdir = str(variables["docker_workdir"])
    assert_safe_docker_workdir(workdir)
    test_image = resolve_test_image(request, settings)
    if test_image:
        request.test_image = test_image
        variables["docker_test_image"] = f"{workdir}/{test_image.name}"
    if not onnx_path.exists():
        raise RuntimeError(f"Docker 同步失败：ONNX 文件不存在：{onnx_path}")
    if not test_image or not test_image.exists():
        raise RuntimeError("Docker 同步失败：测试图片不存在；请选择测试图片，或提供包含图片的校准目录")
    if not request.calib_dir or not request.calib_dir.exists() or not request.calib_dir.is_dir():
        raise RuntimeError("Docker 同步失败：校准图片目录不存在")
    if not first_image_in_dir(request.calib_dir):
        raise RuntimeError(f"Docker 同步失败：校准目录内没有图片：{request.calib_dir}")

    docker_calib_dir = str(variables["docker_calib_dir"])
    config_files: tuple[tuple[Path, str], ...] = ()
    if request.device == "MaixCAM2":
        config_files = (
            (output_dir / "calibration.tar", str(variables["docker_calibration_archive"])),
            (output_dir / "npu_config.json", str(variables["docker_npu_config_path"])),
            (output_dir / "vnpu_config.json", str(variables["docker_vnpu_config_path"])),
        )
        missing_configs = [str(path) for path, _docker_path in config_files if not path.is_file()]
        if missing_configs:
            raise RuntimeError("Docker 同步失败：Pulsar2 配置不存在：" + "、".join(missing_configs))
    commands = docker_input_sync_commands(
        container,
        workdir,
        onnx_path,
        test_image,
        None if request.device == "MaixCAM2" else request.calib_dir,
        str(variables["docker_onnx_path"]),
        str(variables["docker_test_image"]),
        docker_calib_dir,
        config_files,
    )
    sync_description = "ONNX、测试图、校准包和 Pulsar2 配置" if request.device == "MaixCAM2" else "ONNX、测试图和校准集"
    log(f"\n[Docker 同步] 正在同步 {sync_description} 到容器...\n")
    for command in commands:
        run_checked(runner, command, Path.cwd(), log, "Docker 输入文件同步失败")
    return commands


def sync_outputs_from_docker(
    runner: CommandRunner,
    request: ConversionRequest,
    settings: AppSettings,
    output_dir: Path,
    variables: dict[str, object],
    log: LogCallback,
) -> list[str]:
    container = docker_container_for_request(request, settings)
    commands = docker_output_sync_commands(container, request, output_dir, variables)
    if request.device == "MaixCAM2":
        for docker_dir, local_dir in [
            (variables["docker_npu_output_dir"], output_dir / "pulsar2_npu"),
            (variables["docker_vnpu_output_dir"], output_dir / "pulsar2_vnpu"),
        ]:
            local_dir.mkdir(parents=True, exist_ok=True)
    log("\n[Docker 同步] 正在复制输出文件回本地...\n")
    for command in commands:
        run_checked(runner, command, Path.cwd(), log, "Docker 输出文件复制失败")
    return commands


def write_sample_script(path: Path, request: ConversionRequest, mud_name: str) -> None:
    cls_map = {"yolov5": "YOLOv5", "yolov8": "YOLOv8", "yolo11": "YOLO11", "yolo26": "YOLO26"}
    cls = cls_map[request.yolo_type]
    text = f'''from maix import camera, display, image, nn, app

# Copy this script with {mud_name} and model artifacts to /root/models on your device.
detector = nn.{cls}(model="/root/models/{mud_name}", dual_buff=True)
cam = camera.Camera(detector.input_width(), detector.input_height(), detector.input_format())
disp = display.Display()

while not app.need_exit():
    img = cam.read()
    objs = detector.detect(img, conf_th=0.5, iou_th=0.45)
    for obj in objs:
        img.draw_rect(obj.x, obj.y, obj.w, obj.h, color=image.COLOR_RED)
        msg = f"{{detector.labels[obj.class_id]}}: {{obj.score:.2f}}"
        img.draw_string(obj.x, obj.y, msg, color=image.COLOR_RED)
    disp.show(img)
'''
    path.write_text(text, encoding="utf-8")


def write_pulsar2_calibration_archive(output_dir: Path, request: ConversionRequest) -> tuple[Path, int]:
    if not request.calib_dir or not request.calib_dir.is_dir():
        raise RuntimeError("Pulsar2 校准目录不存在")
    images = [
        path for path in sorted(request.calib_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ][:max(1, request.calib_count)]
    if not images:
        raise RuntimeError(f"Pulsar2 校准目录内没有支持的图片：{request.calib_dir}")
    archive = output_dir / "calibration.tar"
    with tarfile.open(archive, "w") as stream:
        for index, image in enumerate(images):
            stream.add(image, arcname=f"images/{index:04d}_{image.name}", recursive=False)
    return archive, len(images)


def pulsar2_config(
    request: ConversionRequest,
    output_names: str,
    npu_mode: str,
    calibration_dataset: str | None = None,
    calibration_size: int | None = None,
) -> dict[str, object]:
    outputs = [x.strip() for x in output_names.split(",") if x.strip()]
    return {
        "model_type": "ONNX",
        "npu_mode": npu_mode,
        "quant": {
            "input_configs": [
                {
                    "tensor_name": request.input_name or "images",
                    "calibration_dataset": calibration_dataset or str(request.calib_dir or ""),
                    "calibration_size": calibration_size or request.calib_count,
                    "calibration_mean": [0, 0, 0],
                    "calibration_std": [255, 255, 255],
                }
            ],
            "calibration_method": "MinMax",
        },
        "input_processors": [
            {
                "tensor_name": request.input_name or "images",
                "tensor_format": "RGB",
                "tensor_layout": "NCHW",
                "src_format": "RGB",
                "src_dtype": "U8",
                "src_layout": "NHWC",
                "csc_mode": "NoCSC",
            }
        ],
        "output_processors": [{"tensor_name": name, "dst_perm": [0, 1, 2]} for name in outputs],
        "compiler": {"check": 0},
    }


def write_pulsar2_configs(
    output_dir: Path,
    request: ConversionRequest,
    output_names: str,
    calibration_dataset: str | None = None,
    calibration_size: int | None = None,
) -> tuple[Path, Path]:
    npu = output_dir / "npu_config.json"
    vnpu = output_dir / "vnpu_config.json"
    npu.write_text(json.dumps(pulsar2_config(
        request, output_names, "NPU2", calibration_dataset, calibration_size,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    vnpu.write_text(json.dumps(pulsar2_config(
        request, output_names, "NPU1", calibration_dataset, calibration_size,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    return npu, vnpu


def collect_maixcam2_artifacts(output_dir: Path, request: ConversionRequest, dry_run: bool) -> list[Path]:
    names = model_names(request)
    result: list[Path] = []
    for mode, filename in [("npu", names["npu_axmodel"]), ("vnpu", names["vnpu_axmodel"] )]:
        target = output_dir / filename
        if not target.exists():
            compiled = output_dir / f"pulsar2_{mode}" / "compiled.axmodel"
            newest = find_newest_file(output_dir / f"pulsar2_{mode}", ".axmodel") if (output_dir / f"pulsar2_{mode}").exists() else None
            source = compiled if compiled.exists() else newest
            if source and source.exists():
                shutil.copy2(source, target)
            elif dry_run:
                target.write_text(f"mock {mode} axmodel\n", encoding="utf-8")
        if target.exists():
            result.append(target)
    return result


class ConverterService:
    def __init__(self, settings: AppSettings, runner: CommandRunner | None = None, history_registry=None) -> None:
        self.settings = settings
        self.runner = runner or CommandRunner()
        self.history_registry = history_registry

    def cancel(self) -> None:
        self.runner.cancel()

    def convert(self, request: ConversionRequest, on_log: LogCallback | None = None) -> ConversionResult:
        on_log = on_log or (lambda line: None)
        preflight = ConversionPreflightResult(request.resolved_backend, [], [])
        if request.run_commands:
            preflight = preflight_conversion(request, self.settings, auto_start=True)
            if preflight.errors:
                raise RuntimeError("转换前检查未通过：\n- " + "\n- ".join(preflight.errors))
            request.resolved_backend = preflight.backend
        layout = ProjectStorageLayout.current()
        policy = StoragePolicy((layout.root, layout.project_root))
        managed_root = policy.assert_write_path(self.settings.workspace_root_dir, "转换工作区")
        if self.settings.output_mode == "model_workspace":
            output_dir = WorkspaceManager(self.settings.workspace_directory_name, managed_root).allocate_conversion(
                request.input_model, request.device, request.yolo_type,
            ).run_dir
        else:
            output_base = policy.assert_write_path(self.settings.output_dir, "转换输出目录")
            output_dir = create_output_dir(output_base, request.input_model, request.device)
        log_path = output_dir / "command.log"
        log_file = log_path.open("w", encoding="utf-8")

        def log(line: str) -> None:
            log_file.write(line); log_file.flush(); on_log(line)

        commands: list[str] = []
        artifacts: list[Path] = []
        conversion_attempts: list[ConversionAttempt] = []
        output_scheme = ""
        output_names_source = request.output_names_source
        export_device = "not_applicable"
        success = False
        try:
            for notice in preflight.notices:
                log(f"[转换前检查] {notice}\n")
            for warning in preflight.warnings:
                log(f"[转换前检查][风险] {warning}\n")
            onnx_path = request.input_model
            onnx_info: OnnxInfo | None = None
            mud_path = output_dir / f"{_safe_stem(request.input_model)}.mud"
            if request.input_model.suffix.lower() == ".pt":
                placeholder_onnx = output_dir / f"{_safe_stem(request.input_model)}.onnx"
                export_template = self.settings.templates.pt_export_yolov5 if request.yolo_type == "yolov5" else self.settings.templates.pt_export_ultralytics
                variables = build_variables(request, self.settings, output_dir, placeholder_onnx, None, mud_path)
                export_cmd = render_template(export_template, variables)
                commands.append(export_cmd)
                if request.run_commands:
                    export_lines: list[str] = []

                    def export_log(line: str) -> None:
                        export_lines.append(line)
                        log(line)

                    rc = self.runner.run(export_cmd, Path.cwd(), export_log)
                    if rc != 0: raise RuntimeError(f"PT 导出 ONNX 失败，退出码 {rc}")
                    for line in export_lines:
                        if line.startswith("[EXPORT_DEVICE]"):
                            export_device = line.partition("=")[2].strip() or "unknown"
                onnx_path = find_newest_file(output_dir, ".onnx") or placeholder_onnx

            if onnx_path.exists():
                onnx_info = parse_onnx(onnx_path)
                auto_w, auto_h = infer_input_hw(onnx_info, request.input_width, request.input_height)
                if (request.input_width, request.input_height) == (0, 0):
                    request.input_width, request.input_height = auto_w, auto_h
                log(f"ONNX 输入: {[asdict(i) for i in onnx_info.inputs]}\n")
                log(f"ONNX 输出候选: {onnx_info.candidate_output_names}\n")
                if request.device == "MaixCAM" and request.yolo_type in {"yolov8", "yolo11"}:
                    prepared = prepare_three_scale_scheme1_onnx(onnx_path, output_dir / onnx_path.name)
                    if prepared:
                        onnx_path = prepared.path
                        onnx_info = parse_onnx(onnx_path)
                        log(
                            "[ONNX 兼容] 已在本次输出副本中增加官方方案一所需的三尺度原始检测头；"
                            f"源模型未修改。输出：{prepared.output_names}\n"
                        )
            else:
                log(f"ONNX 文件暂不存在，仍将按模板运行：{onnx_path}\n")

            selected_recommendation: RecommendationResult | None = None
            if onnx_info:
                compatibility = validate_onnx_conversion(
                    onnx_info,
                    request.yolo_type,
                    request.device,
                    request.output_names,
                    output_names_source,
                )
                for notice in compatibility.notices:
                    log(f"[模型兼容性] {notice}\n")
                if compatibility.errors:
                    for error in compatibility.errors:
                        log(f"[模型兼容性][阻止转换] {error}\n")
                    raise RuntimeError(
                        "模型兼容性检查未通过：\n- "
                        + "\n- ".join(compatibility.errors)
                    )
                selected_recommendation = compatibility.recommendation
                may_replace = not request.output_names or output_names_source in {
                    "auto", "graph", "recommended", "recommended_fallback",
                }
                if may_replace and selected_recommendation.output_names:
                    request.output_names = selected_recommendation.output_text
                    output_names_source = "recommended"
                    output_scheme = selected_recommendation.scheme
                    log(
                        f"[输出节点] 已自动应用官方{output_scheme}：{request.output_names}\n"
                    )
                elif not request.output_names:
                    if request.device == "MaixCAM2":
                        raise RuntimeError(
                            "MaixCAM2 必须完整匹配当前模型的官方输出节点，"
                            "不能回退到 graph outputs/output0。"
                        )
                    request.output_names = ",".join(onnx_info.candidate_output_names)
                    output_names_source = "graph"
                    log(f"[输出节点] 官方推荐不完整，回退 graph outputs：{request.output_names}\n")
                elif selected_recommendation.output_names and _same_outputs(request.output_names, selected_recommendation.output_text):
                    output_scheme = selected_recommendation.scheme

            if request.device == "MaixCAM2" and onnx_info and request.output_names:
                selected_outputs = [name.strip() for name in request.output_names.split(",") if name.strip()]
                graph_outputs = [item.name for item in onnx_info.outputs]
                if selected_outputs != graph_outputs:
                    input_names = [item.name for item in onnx_info.inputs]
                    prepared_path = output_dir / f"{onnx_path.stem}_maixcam2.onnx"
                    onnx_path = prepare_onnx_outputs(onnx_path, prepared_path, input_names, selected_outputs)
                    onnx_info = parse_onnx(onnx_path)
                    log(
                        "[ONNX 兼容] 已为 MaixCAM2 裁剪正式图输出："
                        f"{selected_outputs}；源模型未修改。\n"
                    )
                prepared_errors = validate_prepared_graph_outputs(
                    onnx_info, request.yolo_type, request.device, selected_outputs,
                )
                if prepared_errors:
                    for error in prepared_errors:
                        log(f"[ONNX 兼容][阻止转换] {error}\n")
                    raise RuntimeError(
                        "ONNX 输出验证未通过：\n- "
                        + "\n- ".join(prepared_errors)
                    )

            variables = build_variables(request, self.settings, output_dir, onnx_path, onnx_info, mud_path)
            output_names = str(variables["output_names"])
            if request.device == "MaixCAM2":
                calibration_archive, calibration_size = write_pulsar2_calibration_archive(output_dir, request)
                calibration_dataset = (
                    str(variables["docker_calibration_archive"])
                    if variables["device_backend"] == "docker" else str(calibration_archive)
                )
                write_pulsar2_configs(
                    output_dir, request, output_names, calibration_dataset, calibration_size,
                )
            if variables["device_backend"] == "docker":
                docker_sync_commands = sync_inputs_to_docker(self.runner, request, self.settings, output_dir, onnx_path, variables, log) if request.run_commands else []
                commands.extend(docker_sync_commands)
                variables = build_variables(request, self.settings, output_dir, onnx_path, onnx_info, mud_path)
            output_names = str(variables["output_names"])
            if request.device == "MaixCAM2":
                command_template = self.settings.templates.maixcam2_docker if variables["device_backend"] == "docker" else self.settings.templates.maixcam2
            else:
                command_template = self.settings.templates.maixcam_docker if variables["device_backend"] == "docker" else self.settings.templates.maixcam
            convert_cmd = render_template(command_template, variables)
            commands.append(convert_cmd)

            if request.run_commands:
                if request.device == "MaixCAM" and variables["device_backend"] == "docker":
                    log(
                        "\n[环境说明] tpu-mlir 容器使用 CPU PyTorch 执行 ONNX/MLIR 转换；"
                        "Transformers 对容器 Torch 版本的提示不代表本次 ONNX 转换失败。\n"
                    )
                attempt_lines: list[str] = []

                def attempt_log(line: str) -> None:
                    attempt_lines.append(line)
                    log(line)

                log(f"\n[转换尝试 1] {output_scheme or '自定义输出节点'}\n")
                rc = self.runner.run(convert_cmd, Path.cwd(), attempt_log)
                validation_output = "".join(attempt_lines)
                validation_failed = is_model_transform_validation_failure(validation_output)
                if rc != 0 and not validation_failed:
                    # Some Windows console processes flush their final traceback after
                    # the last line callback. The command log is flushed synchronously.
                    log_file.flush()
                    validation_failed = is_model_transform_validation_failure(
                        log_path.read_text(encoding="utf-8", errors="replace")
                    )
                if rc != 0:
                    log(
                        f"[失败诊断] scheme={output_scheme or 'custom'}；"
                        f"model_transform_validation={validation_failed}\n"
                    )
                first_diagnostic = parse_transform_validation(validation_output) if validation_failed else None
                conversion_attempts.append(ConversionAttempt(
                    attempt=1,
                    scheme=output_scheme or "custom",
                    output_names=str(variables["output_names"]),
                    exit_code=rc,
                    diagnostic=first_diagnostic,
                ))
                can_fallback = (
                    rc != 0
                    and request.device == "MaixCAM"
                    and request.yolo_type in {"yolov8", "yolo11"}
                    and output_scheme == "方案二"
                    and onnx_info is not None
                    and validation_failed
                )
                if can_fallback:
                    fallback = recommend_outputs(onnx_info, request.yolo_type, request.device, scheme="方案一")
                    if fallback.output_names:
                        log(
                            "\n[自动回退] 官方方案二在 model_transform 浮点一致性校验中失败；"
                            "保持校验阈值不变，改用量化更稳定的官方方案一重试。\n"
                        )
                        request.output_names = fallback.output_text
                        output_names_source = "recommended_fallback"
                        output_scheme = fallback.scheme
                        variables = build_variables(request, self.settings, output_dir, onnx_path, onnx_info, mud_path)
                        retry_cmd = render_template(command_template, variables)
                        commands.append(retry_cmd)
                        retry_lines: list[str] = []

                        def retry_log(line: str) -> None:
                            retry_lines.append(line)
                            log(line)

                        log(f"\n[转换尝试 2] {output_scheme}\n")
                        rc = self.runner.run(retry_cmd, Path.cwd(), retry_log)
                        retry_output = "".join(retry_lines)
                        if rc != 0 and not is_model_transform_validation_failure(retry_output):
                            log_file.flush()
                            retry_output = log_path.read_text(encoding="utf-8", errors="replace")
                        sigmoid_output = selected_recommendation.output_names[1] if selected_recommendation and len(selected_recommendation.output_names) > 1 else ""
                        sigmoid_key = validation_key_for_output(onnx_info, sigmoid_output) if sigmoid_output else ""
                        selected_keys = [validation_key_for_output(onnx_info, name) for name in fallback.output_names]
                        retry_diagnostic = parse_transform_validation(retry_output, sigmoid_key, selected_keys)
                        conversion_attempts.append(ConversionAttempt(
                            attempt=2,
                            scheme=output_scheme,
                            output_names=str(variables["output_names"]),
                            exit_code=rc,
                            diagnostic=retry_diagnostic,
                        ))
                        if rc != 0 and retry_diagnostic.can_exclude_sigmoid:
                            log(
                                "\n[精确校验排除] 方案一的三个实际输出均已通过 0.99,0.99；"
                                f"仅中间节点 {sigmoid_key} 因近零数值失败。将保持全部 tolerance 不变，"
                                "仅排除此中间节点并执行最后一次重试。\n"
                            )
                            except_cmd = inject_model_transform_excepts(retry_cmd, sigmoid_key)
                            commands.append(except_cmd)
                            log("\n[转换尝试 3] 方案一 + 精确排除中间 Sigmoid\n")
                            rc = self.runner.run(except_cmd, Path.cwd(), log)
                            conversion_attempts.append(ConversionAttempt(
                                attempt=3,
                                scheme=output_scheme,
                                output_names=str(variables["output_names"]),
                                exit_code=rc,
                                excluded_nodes=[sigmoid_key],
                            ))
                if rc != 0:
                    raise RuntimeError(f"设备模型转换失败，退出码 {rc}")
                if variables["device_backend"] == "docker":
                    commands.extend(sync_outputs_from_docker(self.runner, request, self.settings, output_dir, variables, log))
            else:
                conversion_attempts.append(ConversionAttempt(
                    attempt=1,
                    scheme=output_scheme or "custom",
                    output_names=str(variables["output_names"]),
                    exit_code=None,
                ))

            output_names = str(variables["output_names"])

            labels = parse_labels(request.labels_text or self.settings.default_labels)
            names = model_names(request)
            if request.device == "MaixCAM2":
                artifacts = collect_maixcam2_artifacts(output_dir, request, dry_run=not request.run_commands)
                mud_spec = MudSpec(
                    device=request.device,
                    yolo_type=request.yolo_type,
                    model_file=names["npu_axmodel"],
                    model_vnpu_file=names["vnpu_axmodel"],
                    labels=labels,
                    mean=self.settings.default_mean,
                    scale=self.settings.default_scale,
                    anchors=self.settings.yolov5_anchors,
                )
            else:
                generated = find_newest_file(output_dir, ".cvimodel") or (output_dir / names["cvimodel"])
                if not generated.exists() and not request.run_commands:
                    generated.write_text("mock cvimodel\n", encoding="utf-8")
                if generated.exists(): artifacts.append(generated)
                mud_spec = MudSpec(
                    device=request.device,
                    yolo_type=request.yolo_type,
                    model_file=generated.name,
                    labels=labels,
                    mean=self.settings.default_mean,
                    scale=self.settings.default_scale,
                    anchors=self.settings.yolov5_anchors,
                )
            write_mud(mud_path, mud_spec)
            (output_dir / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
            write_sample_script(output_dir / "run_detector.py", request, mud_path.name)

            params = {
                "request": {
                    "input_model": str(request.input_model), "device": request.device, "yolo_type": request.yolo_type,
                    "input_width": request.input_width, "input_height": request.input_height,
                    "calib_dir": str(request.calib_dir or ""), "calib_count": request.calib_count,
                    "output_names": output_names, "input_name": str(variables["input_name"]),
                },
                "output_scheme": output_scheme or "custom",
                "output_names_source": output_names_source,
                "conversion_attempts": [asdict(attempt) for attempt in conversion_attempts],
                "export_device": export_device,
                "commands": commands,
                "artifacts": [str(p) for p in artifacts],
            }
            params_path = output_dir / "conversion_params.json"
            params_path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
            if onnx_path.exists() and onnx_path.parent != output_dir:
                shutil.copy2(onnx_path, output_dir / onnx_path.name)
            success = True
            log(f"\n转换完成：{output_dir}\n")
            if self.history_registry is not None:
                try:
                    self.history_registry.create_success(
                        "conversion",
                        f"{request.input_model.stem} · 转换 · {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        output_dir,
                        train_model=str(request.input_model),
                        device=request.device,
                        yolo_type=request.yolo_type,
                        primary_artifact=str(mud_path),
                        parameters=params["request"],
                    )
                except Exception as exc:
                    (output_dir / "history_warning.txt").write_text(str(exc), encoding="utf-8")
            return ConversionResult(output_dir, mud_path, params_path, log_path, artifacts, commands, success)
        finally:
            if not success:
                try: (output_dir / "FAILED").write_text("See command.log\n", encoding="utf-8")
                except Exception: pass
            log_file.close()

