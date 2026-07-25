from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .storage import DATA_ROOT_NAME, ProjectStorageLayout

Device = Literal["MaixCAM", "MaixCAM2"]
YoloType = Literal["yolov5", "yolov8", "yolo11", "yolo26"]
Backend = Literal["auto", "native", "docker"]
ThemeMode = Literal["night", "day"]
SUPPORTED_YOLO_TYPES: list[YoloType] = ["yolov5", "yolov8", "yolo11", "yolo26"]
ULTRALYTICS_YOLO_TYPES: set[YoloType] = {"yolov8", "yolo11", "yolo26"}
CURRENT_SETTINGS_VERSION = 22
OLD_DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_CLIP_MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"


def default_annotation_cache_dir() -> str:
    return str(ProjectStorageLayout.current().annotation_models)


def default_yolo_model_cache_dir() -> str:
    return str(ProjectStorageLayout.current().yolo_models)

DEFAULT_ANCHORS = "10,13, 16,30, 33,23, 30,61, 62,45, 59,119, 116,90, 156,198, 373,326"
DEFAULT_LABELS = "person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow"

DEFAULT_PT_EXPORT_YOLOV5 = (
    "{python_executable} {yolov5_export_py} "
    "--weights {input_model} --include onnx --img {input_height} {input_width} "
    "--project {output_dir} --name exported --exist-ok"
)

DEFAULT_PT_EXPORT_ULTRALYTICS = (
    "{python_executable} -m maix_yolo_converter.export_ultralytics "
    "{input_model} {input_width} {input_height} {output_dir}"
)

DEFAULT_TRAIN_YOLOV5 = (
    "{python_executable} {yolov5_train_py} "
    "--weights {train_model} --data {data_yaml} --img {imgsz} "
    "--epochs {epochs} --batch-size {batch} --device {train_device} "
    "--workers {workers} --project {train_project} --name {train_name}"
)

OLD_DEFAULT_TRAIN_ULTRALYTICS = (
    "{python_executable} -m ultralytics train task=detect "
    "model={train_model} data={data_yaml} imgsz={imgsz} epochs={epochs} "
    "batch={batch} device={train_device} workers={workers} "
    "project={train_project} name={train_name}"
)
PREVIOUS_DEFAULT_TRAIN_ULTRALYTICS = (
    "{python_executable} -m maix_yolo_converter.train_ultralytics "
    "--model {train_model} --data {data_yaml} --imgsz {imgsz} --epochs {epochs} "
    "--batch {batch} --device {train_device} --workers {workers} "
    "--project {train_project} --name {train_name}"
)
DEFAULT_TRAIN_ULTRALYTICS = (
    "{python_executable} -m maix_yolo_converter.train_ultralytics "
    "--model {train_model} --data {data_yaml} --imgsz {imgsz} --epochs {epochs} "
    "--batch {batch} --device {train_device} --workers {workers} --patience {patience} "
    "--project {train_project} --name {train_name}"
)

DEFAULT_MAIXCAM_TEMPLATE = (
    "model_transform.py --model_name {model_name} --model_def {onnx_path} "
    "--input_shapes {input_shape} --mean \"{mean}\" --scale \"{scale}\" "
    "--keep_aspect_ratio --pixel_format rgb --channel_format nchw "
    "--output_names \"{output_names}\" --test_input {test_image} "
    "--test_result {output_dir}/{model_name}_top_outputs.npz "
    "--mlir {mlir_path} && "
    "run_calibration.py {mlir_path} --dataset {calib_dir} --input_num {calib_count} "
    "-o {calibration_table} && "
    "model_deploy.py --mlir {mlir_path} --quantize INT8 --quant_input "
    "--calibration_table {calibration_table} --processor cv181x "
    "--test_input {test_image} --test_reference {output_dir}/{model_name}_top_outputs.npz "
    "--tolerance 0.85,0.45 --model {cvimodel_path}"
)

DEFAULT_MAIXCAM2_TEMPLATE = (
    "pulsar2 build --target_hardware AX620E --input {onnx_path} "
    "--output_dir {npu_output_dir} --config {npu_config_path} && "
    "pulsar2 build --target_hardware AX620E --input {onnx_path} "
    "--output_dir {vnpu_output_dir} --config {vnpu_config_path}"
)

DEFAULT_MAIXCAM_DOCKER_TEMPLATE = (
    "docker exec {maixcam_docker_container} bash -lc \"mkdir -p {docker_output_dir} && "
    "model_transform.py --model_name {model_name} --model_def {docker_onnx_path} "
    "--input_shapes {input_shape} --mean '{mean}' --scale '{scale}' "
    "--keep_aspect_ratio --pixel_format rgb --channel_format nchw "
    "--output_names '{output_names}' --test_input {docker_test_image} "
    "--test_result {docker_output_dir}/{model_name}_top_outputs.npz "
    "--mlir {docker_mlir_path} && "
    "run_calibration.py {docker_mlir_path} --dataset {docker_calib_dir} --input_num {calib_count} "
    "-o {docker_calibration_table} && "
    "model_deploy.py --mlir {docker_mlir_path} --quantize INT8 --quant_input "
    "--calibration_table {docker_calibration_table} --processor cv181x "
    "--test_input {docker_test_image} --test_reference {docker_output_dir}/{model_name}_top_outputs.npz "
    "--tolerance 0.85,0.45 --model {docker_cvimodel_path}\""
)

PREVIOUS_DEFAULT_MAIXCAM2_DOCKER_TEMPLATE = (
    "docker exec {maixcam2_docker_container} bash -lc \"mkdir -p {docker_output_dir}/pulsar2_npu {docker_output_dir}/pulsar2_vnpu && "
    "cd {docker_output_dir} && "
    "{pulsar2_cmd} build --target_hardware AX620E --input {docker_onnx_path} "
    "--output_dir {docker_npu_output_dir} --config {docker_npu_config_path} && "
    "{pulsar2_cmd} build --target_hardware AX620E --input {docker_onnx_path} "
    "--output_dir {docker_vnpu_output_dir} --config {docker_vnpu_config_path}\""
)

DEFAULT_MAIXCAM2_DOCKER_TEMPLATE = (
    "docker exec {maixcam2_docker_container} bash -c \"mkdir -p {docker_output_dir}/pulsar2_npu {docker_output_dir}/pulsar2_vnpu && "
    "cd {docker_output_dir} && "
    "{pulsar2_cmd} build --target_hardware AX620E --input {docker_onnx_path} "
    "--output_dir {docker_npu_output_dir} --config {docker_npu_config_path} && "
    "{pulsar2_cmd} build --target_hardware AX620E --input {docker_onnx_path} "
    "--output_dir {docker_vnpu_output_dir} --config {docker_vnpu_config_path}\""
)


class ToolTemplates(BaseModel):
    pt_export_yolov5: str = DEFAULT_PT_EXPORT_YOLOV5
    pt_export_ultralytics: str = DEFAULT_PT_EXPORT_ULTRALYTICS
    train_yolov5: str = DEFAULT_TRAIN_YOLOV5
    train_ultralytics: str = DEFAULT_TRAIN_ULTRALYTICS
    maixcam: str = DEFAULT_MAIXCAM_TEMPLATE
    maixcam2: str = DEFAULT_MAIXCAM2_TEMPLATE
    maixcam_docker: str = DEFAULT_MAIXCAM_DOCKER_TEMPLATE
    maixcam2_docker: str = DEFAULT_MAIXCAM2_DOCKER_TEMPLATE


class AppSettings(BaseModel):
    settings_version: int = CURRENT_SETTINGS_VERSION
    data_root: str = Field(default_factory=lambda: str(ProjectStorageLayout.current().root))
    theme_mode: ThemeMode = "night"
    conda_env: str = ""
    # Training/SAM2 may use a CUDA environment selected independently.
    python_executable: str = ""
    conversion_python_executable: str = ""
    available_conda_envs: list[str] = Field(default_factory=list)
    environment_setup_completed: bool = False
    preferred_device: str = ""
    prepared_devices: list[Device] = Field(default_factory=list)
    toolchain_versions: dict[str, str] = Field(default_factory=dict)
    toolchain_validations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    toolchain_containers: dict[str, str] = Field(default_factory=lambda: {
        "MaixCAM": "maix-yolo-maixcam-v3-2",
        "MaixCAM2": "maix-yolo-maixcam2-v6-0",
    })
    toolchain_manifest_hash: str = ""
    setup_state: dict[str, Any] = Field(default_factory=dict)
    environment_snapshot_schema: int = 1
    environment_snapshot_path: str = ""
    environment_probe_policy: dict[str, bool] = Field(default_factory=lambda: {
        "allow_start_adopted_container": True,
        "allow_network": False,
        "allow_install": False,
        "allow_create": False,
        "allow_pull": False,
    })
    environment_last_probe_at: str = ""
    environment_state: dict[str, Any] = Field(default_factory=dict)
    environment_actions: list[dict[str, Any]] = Field(default_factory=list)
    deep_probe_protocol_version: int = 1
    deep_probe_last_at: str = ""
    deep_probe_status: str = "not_requested"
    deep_probe_report_path: str = ""
    deep_probe_helper_version: str = ""
    deep_probe_privilege_result: dict[str, Any] = Field(default_factory=dict)
    deep_probe_fingerprint: str = ""
    deep_probe_policy: dict[str, Any] = Field(default_factory=lambda: {
        "request_elevation": True,
        "allow_network": False,
        "allow_install": False,
        "allow_container_mutation": False,
        "allow_system_mutation": False,
        "timeout_seconds": 60.0,
    })
    yolov5_export_py: str = "export.py"
    yolov5_train_py: str = "train.py"
    output_dir: str = Field(default_factory=lambda: str(ProjectStorageLayout.current().outputs))
    output_mode: Literal["model_workspace", "custom"] = "model_workspace"
    workspace_directory_name: str = "maix_yolo_workspace"
    workspace_root_dir: str = Field(default_factory=lambda: str(ProjectStorageLayout.current().workspaces))
    default_train_epochs: int = 100
    default_train_batch: int = 16
    default_train_imgsz: int = 640
    default_train_device: str = "0"
    default_train_workers: int = 8
    default_train_patience: int = 10
    epoch_advisor_enabled: bool = True
    onboarding_completed: bool = False
    guide_progress: dict[str, dict[str, Any]] = Field(default_factory=dict)
    guide_content_version: int = 3
    yolo_model_cache_dir: str = Field(default_factory=default_yolo_model_cache_dir)
    yolo_download_mirror_template: str = ""
    default_yolo_models: dict[str, str] = Field(default_factory=lambda: {
        "yolov5": "yolov5s.pt",
        "yolov8": "yolov8n.pt",
        "yolo11": "yolo11n.pt",
        "yolo26": "yolo26n.pt",
    })
    offline_augmentation_default: bool = False
    annotation_cache_dir: str = Field(default_factory=default_annotation_cache_dir)
    annotation_hf_endpoint: str = "https://huggingface.co"
    annotation_grounding_model: str = "IDEA-Research/grounding-dino-tiny"
    annotation_clip_model: str = DEFAULT_CLIP_MODEL
    annotation_sam2_model: str = "facebook/sam2.1-hiera-small"
    annotation_sequence_gap_seconds: float = 2.0
    annotation_tile_size: int = 1024
    annotation_tile_overlap: float = 0.25
    annotation_candidate_box_threshold: float = 0.20
    annotation_box_threshold: float = 0.35
    annotation_text_threshold: float = 0.25
    annotation_nms_iou: float = 0.50
    annotation_similarity_threshold: float = 0.25
    vision_api_enabled: bool = False
    vision_api_base_url: str = ""
    vision_api_model: str = ""
    vision_api_timeout: int = 60
    vision_api_concurrency: int = 1
    default_input_width: int = 320
    default_input_height: int = 224
    maixcam_input_width: int = 320
    maixcam_input_height: int = 224
    maixcam2_input_width: int = 640
    maixcam2_input_height: int = 480
    default_mean: str = "0,0,0"
    default_scale: str = "0.00392156862745098,0.00392156862745098,0.00392156862745098"
    default_calib_count: int = 100
    default_test_image: str = "image.jpg"
    default_labels: str = DEFAULT_LABELS
    yolov5_anchors: str = DEFAULT_ANCHORS
    maixcam_backend: Backend = "auto"
    maixcam_docker_container: str = "maix-yolo-maixcam-v3-2"
    maixcam_docker_workdir: str = "/workspace"
    maixcam2_backend: Backend = "auto"
    maixcam2_docker_container: str = "maix-yolo-maixcam2-v6-0"
    maixcam2_docker_workdir: str = "/workspace/data"
    maixcam2_docker_pulsar2_cmd: str = "/opt/pulsar2/pulsar2"
    templates: ToolTemplates = Field(default_factory=ToolTemplates)


def default_settings_path(base_dir: Path | None = None) -> Path:
    return (base_dir or Path.cwd()) / "settings.yaml"


def _migrate_settings_data(data: dict[str, Any], project_root: Path | None = None) -> tuple[dict[str, Any], bool]:
    version = int(data.get("settings_version") or 1)
    changed = False
    # Legacy defaults predate project-scoped storage (v15). Newer migrations
    # must not replay these assignments because users may have customized
    # command templates in v15-v17.
    if version < 15:
        templates = dict(data.get("templates") or {})
        templates["maixcam"] = DEFAULT_MAIXCAM_TEMPLATE
        templates["maixcam2"] = DEFAULT_MAIXCAM2_TEMPLATE
        templates["pt_export_yolov5"] = DEFAULT_PT_EXPORT_YOLOV5
        templates["pt_export_ultralytics"] = DEFAULT_PT_EXPORT_ULTRALYTICS
        templates.setdefault("train_yolov5", DEFAULT_TRAIN_YOLOV5)
        if not templates.get("train_ultralytics") or templates.get("train_ultralytics") in {OLD_DEFAULT_TRAIN_ULTRALYTICS, PREVIOUS_DEFAULT_TRAIN_ULTRALYTICS}:
            templates["train_ultralytics"] = DEFAULT_TRAIN_ULTRALYTICS
        templates.setdefault("maixcam_docker", DEFAULT_MAIXCAM_DOCKER_TEMPLATE)
        templates.setdefault("maixcam2_docker", DEFAULT_MAIXCAM2_DOCKER_TEMPLATE)
        data["templates"] = templates
        data.setdefault("maixcam_input_width", 320)
        data.setdefault("maixcam_input_height", 224)
        data.setdefault("maixcam2_input_width", 640)
        data.setdefault("maixcam2_input_height", 480)
        data.setdefault("python_executable", "")
        data.setdefault("available_conda_envs", [])
        data.setdefault("yolov5_train_py", "train.py")
        data.setdefault("default_train_epochs", 100)
        data.setdefault("default_train_batch", 16)
        data.setdefault("default_train_imgsz", 640)
        data.setdefault("default_train_device", "0")
        data.setdefault("default_train_workers", 8)
        data.setdefault("default_train_patience", 10)
        data.setdefault("epoch_advisor_enabled", True)
        data.setdefault("yolo_model_cache_dir", default_yolo_model_cache_dir())
        data.setdefault("yolo_download_mirror_template", "")
        data.setdefault("default_yolo_models", {
            "yolov5": "yolov5s.pt", "yolov8": "yolov8n.pt",
            "yolo11": "yolo11n.pt", "yolo26": "yolo26n.pt",
        })
        data.setdefault("offline_augmentation_default", False)
        data.setdefault("annotation_cache_dir", default_annotation_cache_dir())
        if not data.get("annotation_hf_endpoint") or data.get("annotation_hf_endpoint") == "https://hf-mirror.com":
            data["annotation_hf_endpoint"] = "https://huggingface.co"
        data.setdefault("annotation_grounding_model", "IDEA-Research/grounding-dino-tiny")
        if not data.get("annotation_clip_model") or data.get("annotation_clip_model") == OLD_DEFAULT_CLIP_MODEL:
            data["annotation_clip_model"] = DEFAULT_CLIP_MODEL
        data.setdefault("annotation_sam2_model", "facebook/sam2.1-hiera-small")
        data.setdefault("annotation_sequence_gap_seconds", 2.0)
        data.setdefault("annotation_tile_size", 1024)
        data.setdefault("annotation_tile_overlap", 0.25)
        data.setdefault("annotation_candidate_box_threshold", 0.20)
        data.setdefault("annotation_box_threshold", 0.35)
        data.setdefault("annotation_text_threshold", 0.25)
        data.setdefault("annotation_nms_iou", 0.50)
        data.setdefault("annotation_similarity_threshold", 0.25)
        data.setdefault("vision_api_enabled", False)
        data.setdefault("vision_api_base_url", "")
        data.setdefault("vision_api_model", "")
        data.setdefault("vision_api_timeout", 60)
        data.setdefault("vision_api_concurrency", 1)
        data.setdefault("maixcam_backend", "auto")
        data.setdefault("maixcam_docker_container", "maix-yolo-maixcam-v3-2")
        data.setdefault("maixcam_docker_workdir", "/workspace")
        data.setdefault("maixcam2_backend", "auto")
        data.setdefault("maixcam2_docker_container", "maix-yolo-maixcam2-v6-0")
        data.setdefault("maixcam2_docker_workdir", "/workspace/data")
        data.setdefault("maixcam2_docker_pulsar2_cmd", "/opt/pulsar2/pulsar2")
        data.setdefault("theme_mode", "night")
        data.setdefault("output_mode", "model_workspace")
        data.setdefault("workspace_directory_name", "maix_yolo_workspace")
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 15:
        layout = ProjectStorageLayout.from_project(project_root or Path.cwd())
        data["data_root"] = str(layout.root)
        data["output_dir"] = str(layout.outputs)
        data["yolo_model_cache_dir"] = str(layout.yolo_models)
        data["annotation_cache_dir"] = str(layout.annotation_models)
        data["workspace_root_dir"] = str(layout.workspaces)
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 16:
        data.setdefault("onboarding_completed", False)
        data.setdefault("guide_progress", {})
        data.setdefault("guide_content_version", 3)
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 17:
        legacy_python = str(data.get("python_executable") or "").strip()
        if legacy_python and not Path(legacy_python).is_file():
            legacy_python = ""
        layout = ProjectStorageLayout.from_project(project_root or Path.cwd(), data.get("data_root"))
        converter_python = layout.converter_env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        data["python_executable"] = legacy_python
        data.setdefault("conversion_python_executable", str(converter_python) if converter_python.is_file() else "")
        data.setdefault("environment_setup_completed", False)
        data.setdefault("preferred_device", "")
        data.setdefault("prepared_devices", [])
        data.setdefault("toolchain_versions", {})
        data.setdefault("toolchain_containers", {
            "MaixCAM": str(data.get("maixcam_docker_container") or "maix-yolo-maixcam-v3-2"),
            "MaixCAM2": str(data.get("maixcam2_docker_container") or "maix-yolo-maixcam2-v6-0"),
        })
        data.setdefault("toolchain_manifest_hash", "")
        data.setdefault("setup_state", {})
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 18:
        data.setdefault("toolchain_validations", {})
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 19:
        # v19 records capability evidence and actual adopted image/container in
        # toolchain_validations; old validation entries remain readable.
        data.setdefault("toolchain_validations", {})
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 20:
        layout = ProjectStorageLayout.from_project(project_root or Path.cwd(), data.get("data_root"))
        data.setdefault("environment_snapshot_schema", 1)
        data.setdefault("environment_snapshot_path", str(layout.config / "environment_snapshot.json"))
        data.setdefault("environment_probe_policy", {
            "allow_start_adopted_container": True,
            "allow_network": False, "allow_install": False,
            "allow_create": False, "allow_pull": False,
        })
        data.setdefault("environment_last_probe_at", "")
        data.setdefault("environment_state", {})
        data.setdefault("environment_actions", [])
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 21:
        data.setdefault("deep_probe_protocol_version", 1)
        data.setdefault("deep_probe_last_at", "")
        data.setdefault("deep_probe_status", "not_requested")
        data.setdefault("deep_probe_report_path", "")
        data.setdefault("deep_probe_helper_version", "")
        data.setdefault("deep_probe_privilege_result", {})
        data.setdefault("deep_probe_fingerprint", "")
        data.setdefault("deep_probe_policy", {
            "request_elevation": True,
            "allow_network": False,
            "allow_install": False,
            "allow_container_mutation": False,
            "allow_system_mutation": False,
            "timeout_seconds": 60.0,
        })
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    if version < 22:
        templates = dict(data.get("templates") or {})
        if templates.get("maixcam2_docker") == PREVIOUS_DEFAULT_MAIXCAM2_DOCKER_TEMPLATE:
            templates["maixcam2_docker"] = DEFAULT_MAIXCAM2_DOCKER_TEMPLATE
            data["templates"] = templates
        data["settings_version"] = CURRENT_SETTINGS_VERSION
        changed = True
    return data, changed


def _resolve_managed_paths(settings: AppSettings, project_root: Path) -> AppSettings:
    layout = ProjectStorageLayout.from_project(project_root, settings.data_root)
    settings.data_root = str(layout.root)
    for name, fallback in (
        ("output_dir", layout.outputs),
        ("yolo_model_cache_dir", layout.yolo_models),
        ("annotation_cache_dir", layout.annotation_models),
        ("workspace_root_dir", layout.workspaces),
    ):
        value = Path(str(getattr(settings, name))).expanduser()
        setattr(settings, name, str((value if value.is_absolute() else project_root / value).resolve() if value else fallback))
    raw_snapshot_path = str(settings.environment_snapshot_path or "").strip()
    snapshot_path = Path(raw_snapshot_path).expanduser() if raw_snapshot_path else layout.config / "environment_snapshot.json"
    resolved_snapshot = (snapshot_path if snapshot_path.is_absolute() else layout.config / snapshot_path).resolve()
    try:
        resolved_snapshot.relative_to(layout.root.resolve())
    except ValueError:
        # Environment snapshots are application-managed state and must stay
        # below the selected data root.  Ignore stale/legacy absolute paths
        # instead of writing outside the project.
        resolved_snapshot = (layout.config / "environment_snapshot.json").resolve()
    settings.environment_snapshot_path = str(resolved_snapshot)
    raw_deep_path = str(settings.deep_probe_report_path or "").strip()
    if raw_deep_path:
        deep_path = Path(raw_deep_path).expanduser()
        resolved_deep = (deep_path if deep_path.is_absolute() else layout.config / deep_path).resolve()
        try:
            resolved_deep.relative_to(layout.root.resolve())
        except ValueError:
            resolved_deep = (layout.config / "deep_probe" / "last_result.json").resolve()
        settings.deep_probe_report_path = str(resolved_deep)
    return settings


def load_settings(path: Path | None = None) -> AppSettings:
    path = path or default_settings_path()
    if not path.exists():
        settings = _resolve_managed_paths(AppSettings(), path.parent.resolve())
        save_settings(settings, path)
        return settings
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data, changed = _migrate_settings_data(dict(data), path.parent.resolve())
    settings = _resolve_managed_paths(AppSettings.model_validate(data), path.parent.resolve())
    if changed:
        save_settings(settings, path)
    return settings


def runtime_settings_path(project_root: Path | None = None, data_root: str | Path | None = None) -> Path:
    root = (project_root or Path(os.environ.get("MAIX_YOLO_PROJECT_ROOT") or Path.cwd())).resolve()
    return ProjectStorageLayout.from_project(root, data_root).settings_file


def load_runtime_settings(project_root: Path | None = None) -> tuple[AppSettings, Path]:
    """Load machine settings from the managed data root, importing legacy root YAML once."""
    root = (project_root or Path(os.environ.get("MAIX_YOLO_PROJECT_ROOT") or Path.cwd())).resolve()
    legacy = root / "settings.yaml"
    configured_root: str | Path | None = None
    if legacy.is_file():
        try:
            configured_root = (yaml.safe_load(legacy.read_text(encoding="utf-8-sig")) or {}).get("data_root")
        except (OSError, yaml.YAMLError, AttributeError):
            configured_root = None
    target = runtime_settings_path(root, configured_root)
    if target.is_file():
        settings = load_settings(target)
        _apply_bootstrap_runtime(settings, target)
        return settings, target
    if legacy.is_file():
        settings = load_settings(legacy)
        target = runtime_settings_path(root, settings.data_root)
        _apply_bootstrap_runtime(settings, target)
        save_settings(settings, target)
        return settings, target
    settings = load_settings(target)
    _apply_bootstrap_runtime(settings, target)
    save_settings(settings, target)
    return settings, target


def _apply_bootstrap_runtime(settings: AppSettings, settings_path: Path) -> bool:
    """Adopt a launcher-validated runtime without overwriting an existing training environment."""
    payload: dict[str, Any] = {}
    bootstrap = settings_path.parent / "bootstrap.json"
    if bootstrap.is_file():
        try:
            loaded = json.loads(bootstrap.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, json.JSONDecodeError):
            payload = {}
    conversion_python = os.environ.get("MAIX_YOLO_CONVERSION_PYTHON", "").strip() or str(payload.get("conversion_python") or "").strip()
    if not conversion_python or not Path(conversion_python).is_file():
        return False
    mode = os.environ.get("MAIX_YOLO_ENVIRONMENT_MODE", "").strip() or str(payload.get("environment_mode") or "adopted")
    source = os.environ.get("MAIX_YOLO_PYTHON_SOURCE", "").strip() or str(payload.get("source") or "")
    cuda_available = os.environ.get("MAIX_YOLO_CUDA_AVAILABLE", "") == "1" or bool(payload.get("cuda_available"))
    changed = settings.conversion_python_executable != conversion_python
    settings.conversion_python_executable = conversion_python
    if not settings.python_executable and cuda_available:
        settings.python_executable = conversion_python
        changed = True
    state = dict(settings.setup_state)
    runtime_state = {
        "conversion_environment_mode": mode,
        "conversion_python_source": source,
        "python_version": str(payload.get("python_version") or ""),
        "torch_version": os.environ.get("MAIX_YOLO_TORCH_VERSION", "") or str(payload.get("torch_version") or ""),
        "cuda_available": cuda_available,
        "cuda_devices": payload.get("cuda_devices") or [],
        "validated_at": str(payload.get("validated_at") or ""),
    }
    if state.get("runtime") != runtime_state:
        state["runtime"] = runtime_state
        settings.setup_state = state
        changed = True
    if changed:
        save_settings(settings, settings_path)
    return changed


def save_settings(settings: AppSettings, path: Path | None = None) -> None:
    path = path or default_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = settings.model_dump(mode="json")
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

