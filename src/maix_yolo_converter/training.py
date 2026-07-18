from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .config import AppSettings, YoloType
from .runner import CommandRunner
from .templates import quote_path, render_template
from .training_analysis import TrainingAnalysis, collect_training_images, snapshot_training_run
from .workspace_manager import WorkspaceManager
from .storage import ProjectStorageLayout, StoragePolicy
from .dependency_resolution import BINARY_PIP_FLAGS

LogCallback = Callable[[str], None]


@dataclass(frozen=True)
class TrainingPreflightResult:
    errors: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    environment: dict[str, object] = field(default_factory=dict)
    repair_action: str = ""


def training_repair_args(action: str) -> list[str]:
    if action == "install_ultralytics":
        return [
            "-m", "pip", "install", *BINARY_PIP_FLAGS, "--upgrade",
            "ultralytics>=8.3.169", "dill>=0.3.8",
        ]
    if action == "install_cuda_torch":
        return [
            "-m", "pip", "install", *BINARY_PIP_FLAGS, "--upgrade", "torch", "torchvision", "torchaudio",
            "--index-url", "https://download.pytorch.org/whl/cu121",
        ]
    return []


@dataclass
class TrainingContinuation:
    parent_run: Path
    source_checkpoint: Path
    source_epoch: int
    parent_completed_epochs: int
    target_total_epochs: int
    parent_record_id: str = ""

    @property
    def additional_epochs(self) -> int:
        return self.target_total_epochs - self.source_epoch


@dataclass(frozen=True)
class TrainingRunEpochProgress:
    local_completed_epochs: int
    local_best_epoch: int
    prior_source_epoch: int
    completed_epochs: int
    best_epoch: int


@dataclass
class TrainingRequest:
    data_yaml: Path
    train_model: Path | str
    yolo_type: YoloType
    imgsz: int = 640
    epochs: int = 100
    batch: int = 16
    train_device: str = "0"
    workers: int = 8
    patience: int = 10
    train_project: Path | str = "runs/detect"
    train_name: str = "train"
    run_command: bool = True
    managed_workspace: bool = False
    continuation: TrainingContinuation | None = None


@dataclass
class TrainingResult:
    output_dir: Path
    command: str
    log_path: Path
    best_pt: Path | None
    last_pt: Path | None
    artifacts: list[Path]
    success: bool
    analysis: TrainingAnalysis | None = None
    images: list[Path] = field(default_factory=list)
    workspace_root: Path | None = None


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value) or "train"


def build_training_variables(request: TrainingRequest, settings: AppSettings) -> dict[str, object]:
    return {
        "python_executable": quote_path(settings.python_executable),
        "conda_env": settings.conda_env,
        "data_yaml": quote_path(request.data_yaml),
        "train_model": quote_path(request.train_model),
        "imgsz": request.imgsz,
        "epochs": request.epochs,
        "batch": request.batch,
        "train_device": request.train_device,
        "workers": request.workers,
        "patience": request.patience,
        "train_project": quote_path(request.train_project),
        "train_name": request.train_name,
        "yolov5_train_py": quote_path(settings.yolov5_train_py),
    }


def render_training_command(request: TrainingRequest, settings: AppSettings) -> str:
    template = settings.templates.train_yolov5 if request.yolo_type == "yolov5" else settings.templates.train_ultralytics
    command = render_template(template, build_training_variables(request, settings))
    if request.managed_workspace:
        if request.yolo_type == "yolov5" and "--exist-ok" not in command:
            command += " --exist-ok"
        elif (
            request.yolo_type != "yolov5"
            and "exist_ok=" not in command
            and "maix_yolo_converter.train_ultralytics" not in command
        ):
            command += " exist_ok=True"
    return command


def find_training_artifacts(project: str | Path, name: str) -> tuple[Path | None, Path | None, list[Path]]:
    root = Path(project) / name
    candidates = [root]
    if not root.exists():
        candidates = list(Path(project).glob(f"{name}*")) if Path(project).exists() else []
    if not candidates:
        return None, None, []
    run_dir = max(candidates, key=lambda p: p.stat().st_mtime)
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    standard = [best, last, run_dir / "results.csv", run_dir / "args.yaml", run_dir / "results.png", run_dir / "confusion_matrix.png", run_dir / "confusion_matrix_normalized.png"]
    artifacts = [p for p in standard if p.exists()]
    artifacts.extend(path for path in collect_training_images(run_dir) if path not in artifacts)
    return best if best.exists() else None, last if last.exists() else None, artifacts


def requested_cuda_indices(device: str) -> list[int] | None:
    value = device.strip().lower()
    if value == "cpu":
        return None
    if value.startswith("cuda:"):
        value = value.split(":", 1)[1]
    parts = [part.strip() for part in value.split(",")]
    if parts and all(part.isdigit() for part in parts):
        return [int(part) for part in parts]
    return []


def preflight_training_result(
    request: TrainingRequest,
    settings: AppSettings,
    environment: dict[str, object] | None = None,
) -> TrainingPreflightResult:
    from .env_utils import test_python_environment

    issues: list[str] = []
    notices: list[str] = []
    if not Path(settings.python_executable).exists():
        issues.append(f"Python 不存在：{settings.python_executable}")
    if not request.data_yaml.exists():
        issues.append(f"data.yaml 不存在：{request.data_yaml}")
    model_path = Path(request.train_model)
    explicit_path = isinstance(request.train_model, Path) or model_path.is_absolute() or len(model_path.parts) > 1
    if explicit_path and model_path.suffix.lower() in {".pt", ".yaml", ".yml"} and not model_path.exists():
        issues.append(f"训练模型/配置不存在：{model_path}")
    if request.yolo_type == "yolov5" and not Path(settings.yolov5_train_py).exists():
        issues.append(f"YOLOv5 train.py 不存在：{settings.yolov5_train_py}")
    env = environment or test_python_environment(settings.python_executable)
    if request.yolo_type != "yolov5" and env.get("ultralytics") != "OK":
        issues.append("当前 Python 无法导入 ultralytics")
    repair_action = "install_ultralytics" if request.yolo_type != "yolov5" and env.get("ultralytics") != "OK" else ""
    cuda_indices = requested_cuda_indices(request.train_device)
    if cuda_indices is not None:
        if env.get("torch") != "OK":
            issues.append("当前 Python 无法导入 torch，不能使用 GPU 训练")
            repair_action = repair_action or "install_cuda_torch"
        elif not bool(env.get("cuda_available")):
            issues.append(
                f"训练设备为 {request.train_device}，但当前 Torch 无法使用 CUDA"
                f"（torch={env.get('torch_version', '-')}, CUDA build={env.get('cuda_build') or '-'}）"
            )
            repair_action = repair_action or "install_cuda_torch"
        elif not cuda_indices:
            issues.append(f"无法识别训练设备：{request.train_device}；请填写 0、0,1、cuda:0 或 cpu")
        else:
            count = int(env.get("cuda_device_count") or 0)
            invalid = [index for index in cuda_indices if index >= count]
            if invalid:
                issues.append(f"GPU 索引不存在：{invalid}；当前仅检测到 {count} 张 GPU")
            else:
                devices = env.get("cuda_devices") or []
                notices.append(f"训练将使用 CUDA GPU：{devices}")
    else:
        notices.append("已明确选择 CPU 训练")
    return TrainingPreflightResult(issues, notices, env, repair_action)


def preflight_training(
    request: TrainingRequest,
    settings: AppSettings,
    ultralytics_available: bool | None = None,
) -> list[str]:
    environment = None
    if ultralytics_available is not None:
        environment = {
            "ultralytics": "OK" if ultralytics_available else "MISSING",
            "torch": "OK",
            "cuda_available": True,
            "cuda_device_count": 1,
            "cuda_devices": ["GPU 0"],
        }
    return preflight_training_result(request, settings, environment).errors


class TrainingService:
    def __init__(self, settings: AppSettings, runner: CommandRunner | None = None, history_registry=None) -> None:
        self.settings = settings
        self.runner = runner or CommandRunner()
        self.history_registry = history_registry

    def cancel(self) -> None:
        self.runner.cancel()

    def prepare_request(self, request: TrainingRequest) -> tuple[Path, Path | None]:
        layout = ProjectStorageLayout.current()
        policy = StoragePolicy((layout.root, layout.project_root))
        managed_root = policy.assert_write_path(self.settings.workspace_root_dir, "训练工作区")
        if request.continuation is not None and not request.managed_workspace:
            location = WorkspaceManager(self.settings.workspace_directory_name, managed_root).allocate_continuation(
                request.continuation.parent_run, request.yolo_type
            )
            request.train_project = location.run_dir.parent
            request.train_name = location.run_dir.name
            request.managed_workspace = True
            return location.run_dir, location.workspace_root
        if request.managed_workspace:
            run_dir = policy.assert_write_path(Path(request.train_project) / request.train_name, "训练输出目录")
            root = WorkspaceManager(self.settings.workspace_directory_name, managed_root).find_existing_workspace(run_dir)
            return run_dir, root
        if self.settings.output_mode == "model_workspace":
            anchor = request.data_yaml.parent if request.data_yaml.exists() else Path.cwd()
            location = WorkspaceManager(self.settings.workspace_directory_name, managed_root).allocate_training(request.train_model, request.yolo_type, anchor)
            request.train_project = location.run_dir.parent
            request.train_name = location.run_dir.name
            request.managed_workspace = True
            return location.run_dir, location.workspace_root
        run_dir = policy.assert_write_path(Path(request.train_project) / request.train_name, "训练输出目录")
        run_dir.mkdir(parents=True, exist_ok=True)
        request.managed_workspace = True
        return run_dir, None

    def train(self, request: TrainingRequest, on_log: LogCallback | None = None) -> TrainingResult:
        on_log = on_log or (lambda line: None)
        if request.run_command:
            preflight = preflight_training_result(request, self.settings)
            if preflight.errors:
                raise RuntimeError("训练前检查未通过：\n- " + "\n- ".join(preflight.errors))
        record_dir, workspace_root = self.prepare_request(request)
        command = render_training_command(request, self.settings)
        log_path = record_dir / "training.log"
        log_file = log_path.open("w", encoding="utf-8")
        success = False

        def log(line: str) -> None:
            log_file.write(line)
            log_file.flush()
            on_log(line)

        try:
            if request.run_command:
                rc = self.runner.run(command, Path.cwd(), log)
                if rc != 0:
                    raise RuntimeError(f"训练失败，退出码 {rc}")
            else:
                log(f"$ {command}\n")
            best, last, artifacts = find_training_artifacts(request.train_project, request.train_name)
            snapshot = snapshot_training_run(record_dir)
            if snapshot.analysis:
                snapshot.analysis.write_json(record_dir / "analysis.json")
                artifacts.append(record_dir / "analysis.json")
            request_data = asdict(request)
            request_data.update({"data_yaml": str(request.data_yaml), "train_model": str(request.train_model), "train_project": str(request.train_project)})
            if request.continuation:
                request_data["continuation"] = {
                    **asdict(request.continuation),
                    "parent_run": str(request.continuation.parent_run),
                    "source_checkpoint": str(request.continuation.source_checkpoint),
                }
            params = {
                "request": request_data,
                "command": command,
                "best_pt": str(best or ""),
                "last_pt": str(last or ""),
                "artifacts": [str(p) for p in artifacts],
            }
            (record_dir / "training_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
            success = True
            log(f"\n训练完成记录目录：{record_dir}\n")
            if best:
                log(f"best.pt：{best}\n")
            if self.history_registry is not None:
                try:
                    self.history_registry.create_success(
                        "training",
                        f"{Path(request.data_yaml).parent.name} · 训练 · {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        record_dir,
                        data_yaml=str(request.data_yaml),
                        train_model=str(request.train_model),
                        best_pt=str(best or ""),
                        yolo_type=request.yolo_type,
                        primary_artifact=str(best or last or log_path),
                        parameters=params["request"],
                        parent_record_id=request.continuation.parent_record_id if request.continuation else "",
                        parent_run=str(request.continuation.parent_run) if request.continuation else "",
                        source_checkpoint=str(request.continuation.source_checkpoint) if request.continuation else "",
                        source_epoch=request.continuation.source_epoch if request.continuation else 0,
                        actual_epochs=snapshot.metrics.epoch_count if snapshot.metrics else 0,
                        target_total_epochs=request.continuation.target_total_epochs if request.continuation else (snapshot.metrics.epoch_count if snapshot.metrics else request.epochs),
                        additional_epochs=request.continuation.additional_epochs if request.continuation else 0,
                    )
                except Exception as exc:
                    (record_dir / "history_warning.txt").write_text(str(exc), encoding="utf-8")
            return TrainingResult(record_dir, command, log_path, best, last, artifacts, success, snapshot.analysis, snapshot.images, workspace_root)
        finally:
            if not success:
                try:
                    (record_dir / "FAILED").write_text("See training.log\n", encoding="utf-8")
                except Exception:
                    pass
            log_file.close()


def inspect_training_run_epochs(parent_run: Path, params: dict | None = None) -> TrainingRunEpochProgress:
    if params is None:
        params_path = parent_run / "training_params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"父运行缺少 training_params.json：{parent_run}")
        params = json.loads(params_path.read_text(encoding="utf-8"))
    request = dict(params.get("request") or {})
    previous = request.get("continuation") or {}
    try:
        prior_source_epoch = max(0, int(previous.get("source_epoch") or 0))
    except (TypeError, ValueError):
        prior_source_epoch = 0
    snapshot = snapshot_training_run(parent_run)
    local_completed = snapshot.metrics.epoch_count if snapshot.metrics else 0
    local_best = snapshot.analysis.summary.best_epoch if snapshot.analysis else None
    local_best = int(local_best or local_completed)
    return TrainingRunEpochProgress(
        local_completed_epochs=local_completed,
        local_best_epoch=local_best,
        prior_source_epoch=prior_source_epoch,
        completed_epochs=prior_source_epoch + local_completed,
        best_epoch=prior_source_epoch + local_best,
    )


def build_training_continuation(parent_run: Path, target_total_epochs: int, parent_record_id: str = "") -> tuple[TrainingContinuation, dict]:
    params_path = parent_run / "training_params.json"
    if not params_path.is_file(): raise FileNotFoundError(f"父运行缺少 training_params.json：{parent_run}")
    params = json.loads(params_path.read_text(encoding="utf-8")); request = dict(params.get("request") or {})
    best = Path(params.get("best_pt") or parent_run / "weights" / "best.pt")
    if not best.is_file(): raise FileNotFoundError(f"父运行缺少 best.pt：{best}")
    progress = inspect_training_run_epochs(parent_run, params)
    completed = progress.completed_epochs
    source_epoch = progress.best_epoch
    if source_epoch <= 0: raise ValueError("无法从 results.csv 确定 best.pt 的来源 epoch")
    if target_total_epochs <= source_epoch:
        raise ValueError(f"目标总轮数必须大于 best.pt 来源轮数 {source_epoch}")
    continuation = TrainingContinuation(parent_run.resolve(), best.resolve(), source_epoch, completed, target_total_epochs, parent_record_id)
    return continuation, request
